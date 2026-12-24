//! DanZero Q 网络 WASM SIMD 内核（手写线性内存 ABI，**无 wasm-bindgen**）
//!
//! 网络结构与 `src/core/ai_danzero/DanZeroModel.ts` 严格一致（6 层全连接）：
//!   layer0: 567 -> 512, tanh（前 513 维为局面状态、后 54 维为候选动作编码）
//!   layer1..4: 512 -> 512, tanh
//!   layer5: 512 -> 1, linear（无激活）
//!
//! 权重布局：float32 小端、无文件头、行主序 W（out×in，y = W @ x + b），
//! 按 W0,b0,W1,b1,...,W5,b5 交错排列（与 `danzero_weights_meta.json` 一致）。
//!
//! ABI（全部使用线性内存裸指针，JS 侧用 Float32Array 视图读写）：
//!   dz_alloc(bytes) -> ptr                        分配 4 字节对齐缓冲（初始化时一次性调用）
//!   dz_init(weights_ptr, weights_len) -> i32      绑定权重（len 必须为 TOTAL_FLOATS）
//!   dz_predict_batch(state_ptr, actions_ptr, count, out_ptr) -> i32
//!                                                 共享状态的批量前向（actions 为 count×54 连续排列）
//!   dz_predict_single(input_ptr, out_ptr) -> i32  单条 567 维特征前向（= 状态 + 单动作）
//!   dz_total_floats() -> u32                      权重 float32 总数（自检用）
//!
//! 数值口径：SIMD 以 f32 累加（4 路），与 JS 侧 f64 累加的差异在 1e-6 量级（验收门槛 1e-4）。
//! 构建：见同目录 build.sh（`-C target-feature=+simd128`，不用 relaxed SIMD）。

#![allow(clippy::missing_safety_doc)]

use std::arch::wasm32::*;
use std::sync::atomic::{AtomicUsize, Ordering};

pub const INPUT_DIM: usize = 567;
pub const STATE_DIM: usize = 513;
pub const ACTION_DIM: usize = 54;
pub const HIDDEN_DIM: usize = 512;
pub const TOTAL_FLOATS: usize = 1_341_953;

// 各层权重 / 偏置在权重数组中的 float32 起始下标（与 DanZeroModel.ts 的 DANZERO_LAYER_SPECS 一致）
const W0: usize = 0;
const B0: usize = 290_304;
const W1: usize = 290_816;
const B1: usize = 552_960;
const W2: usize = 553_472;
const B2: usize = 815_616;
const W3: usize = 816_128;
const B3: usize = 1_078_272;
const W4: usize = 1_078_784;
const B4: usize = 1_340_928;
const W5: usize = 1_341_440;
const B5: usize = 1_341_952;

static WEIGHTS_PTR: AtomicUsize = AtomicUsize::new(0);
static WEIGHTS_LEN: AtomicUsize = AtomicUsize::new(0);

/// 4 路 SIMD 点积：a[0..n] · b[0..n]（n 任意；尾部标量收尾）。
/// `v128_load` 允许非 16 字节对齐地址（首层行宽 567 不是 4 的倍数，行首仅 4 字节对齐）。
#[inline(always)]
unsafe fn dot4(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc = f32x4_splat(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let va = v128_load(a.add(i) as *const v128);
        let vb = v128_load(b.add(i) as *const v128);
        acc = f32x4_add(acc, f32x4_mul(va, vb));
        i += 4;
    }
    let mut sum = f32x4_extract_lane::<0>(acc)
        + f32x4_extract_lane::<1>(acc)
        + f32x4_extract_lane::<2>(acc)
        + f32x4_extract_lane::<3>(acc);
    while i < n {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

/// 向量化 exp：exp(x) = 2^k · exp(r)，k = nearest(x/ln2)，r = x − k·ln2 ∈ [−ln2/2, ln2/2]
/// 6 阶泰勒多项式（f32 相对误差 ~1e-7）
#[inline(always)]
fn exp4(x: v128) -> v128 {
    const INV_LN2: f32 = 1.442_695_1;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let kf = f32x4_nearest(f32x4_mul(x, f32x4_splat(INV_LN2)));
    let r = f32x4_sub(
        f32x4_sub(x, f32x4_mul(kf, f32x4_splat(LN2_HI))),
        f32x4_mul(kf, f32x4_splat(LN2_LO)),
    );
    // exp(r) ≈ 1 + r(1 + r(1/2 + r(1/6 + r(1/24 + r(1/120 + r/720)))))
    let mut p = f32x4_splat(1.0 / 720.0);
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0 / 120.0));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0 / 24.0));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0 / 6.0));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(0.5));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0));
    let ki = i32x4_trunc_sat_f32x4(kf);
    let scale = i32x4_shl(i32x4_add(ki, i32x4_splat(127)), 23);
    f32x4_mul(p, scale)
}

/// 向量化 tanh：tanh(x) = (e^{2x} − 1) / (e^{2x} + 1)；先限幅到 [-8, 8]（tanh(8) 与 1 差 ~2e-7）
#[inline(always)]
fn tanh4(x: v128) -> v128 {
    let xc = f32x4_pmin(f32x4_pmax(x, f32x4_splat(-8.0)), f32x4_splat(8.0));
    let e = exp4(f32x4_mul(xc, f32x4_splat(2.0)));
    f32x4_div(f32x4_sub(e, f32x4_splat(1.0)), f32x4_add(e, f32x4_splat(1.0)))
}

/// 16 字节对齐的 512 维隐藏层缓冲（v128 存取要求）
#[repr(align(16))]
struct AlignedHidden([f32; HIDDEN_DIM]);

/// 首层共享状态投影：proj[j] = b0[j] + W0[j, 0..513] · state[0..513]
unsafe fn state_projection(w: &[f32], state: *const f32, proj: &mut AlignedHidden) {
    let w0 = w.as_ptr().add(W0);
    let b0 = w.as_ptr().add(B0);
    for j in 0..HIDDEN_DIM {
        let row = w0.add(j * INPUT_DIM);
        proj.0[j] = *b0.add(j) + dot4(row, state, STATE_DIM);
    }
}

/// 通用 tanh 全连接层：out[j] = tanh(b[j] + w[j] · x)，每 4 行一组做 SIMD tanh + 对齐写回
#[inline(always)]
unsafe fn matvec_tanh(
    w_rows: *const f32,
    row_stride: usize,
    x: *const f32,
    in_dim: usize,
    b: *const f32,
    out: *mut f32,
) {
    let mut j = 0usize;
    while j < HIDDEN_DIM {
        let z0 = *b.add(j) + dot4(w_rows.add(j * row_stride), x, in_dim);
        let z1 = *b.add(j + 1) + dot4(w_rows.add((j + 1) * row_stride), x, in_dim);
        let z2 = *b.add(j + 2) + dot4(w_rows.add((j + 2) * row_stride), x, in_dim);
        let z3 = *b.add(j + 3) + dot4(w_rows.add((j + 3) * row_stride), x, in_dim);
        v128_store(out.add(j) as *mut v128, tanh4(f32x4(z0, z1, z2, z3)));
        j += 4;
    }
}

/// 单个候选动作的完整前向（状态投影已知）：返回 Q 值
unsafe fn forward_one(w: &[f32], proj: &AlignedHidden, action: *const f32) -> f32 {
    let mut a = AlignedHidden([0.0f32; HIDDEN_DIM]);
    let mut b = AlignedHidden([0.0f32; HIDDEN_DIM]);

    // layer0：proj[j] + W0[j, 513..567] · action[0..54]，再过 tanh
    let w0 = w.as_ptr().add(W0);
    let mut j = 0usize;
    while j < HIDDEN_DIM {
        let z0 = proj.0[j] + dot4(w0.add(j * INPUT_DIM + STATE_DIM), action, ACTION_DIM);
        let z1 = proj.0[j + 1] + dot4(w0.add((j + 1) * INPUT_DIM + STATE_DIM), action, ACTION_DIM);
        let z2 = proj.0[j + 2] + dot4(w0.add((j + 2) * INPUT_DIM + STATE_DIM), action, ACTION_DIM);
        let z3 = proj.0[j + 3] + dot4(w0.add((j + 3) * INPUT_DIM + STATE_DIM), action, ACTION_DIM);
        v128_store(a.0.as_mut_ptr().add(j) as *mut v128, tanh4(f32x4(z0, z1, z2, z3)));
        j += 4;
    }

    // layer1..layer4：512 -> 512 tanh
    for &(w_off, b_off) in &[(W1, B1), (W2, B2), (W3, B3), (W4, B4)] {
        matvec_tanh(
            w.as_ptr().add(w_off),
            HIDDEN_DIM,
            a.0.as_ptr(),
            HIDDEN_DIM,
            w.as_ptr().add(b_off),
            b.0.as_mut_ptr(),
        );
        std::mem::swap(&mut a, &mut b);
    }

    // layer5：512 -> 1 线性输出
    *w.as_ptr().add(B5) + dot4(w.as_ptr().add(W5), a.0.as_ptr(), HIDDEN_DIM)
}

#[inline]
fn weights_ready() -> bool {
    WEIGHTS_PTR.load(Ordering::SeqCst) != 0 && WEIGHTS_LEN.load(Ordering::SeqCst) == TOTAL_FLOATS
}

fn weights_ptr() -> *const f32 {
    WEIGHTS_PTR.load(Ordering::SeqCst) as *const f32
}

/// 权重 float32 总数（JS 侧自检）
#[no_mangle]
pub extern "C" fn dz_total_floats() -> u32 {
    TOTAL_FLOATS as u32
}

/// 线性内存分配（4 字节对齐）；初始化阶段一次性调用，返回 0 表示失败
#[no_mangle]
pub extern "C" fn dz_alloc(bytes: usize) -> *mut u8 {
    let size = if bytes == 0 { 4 } else { bytes };
    let layout = match std::alloc::Layout::from_size_align(size, 4) {
        Ok(layout) => layout,
        Err(_) => return std::ptr::null_mut(),
    };
    unsafe { std::alloc::alloc(layout) }
}

/// 绑定权重：把线性内存里的 float32 权重数组登记给内核（len 必须 = 1,341,953）
#[no_mangle]
pub extern "C" fn dz_init(weights_ptr_arg: *const f32, weights_len: usize) -> i32 {
    if weights_ptr_arg.is_null() {
        return -1;
    }
    if weights_len != TOTAL_FLOATS {
        return -2;
    }
    if (weights_ptr_arg as usize) % 4 != 0 {
        return -3;
    }
    WEIGHTS_PTR.store(weights_ptr_arg as usize, Ordering::SeqCst);
    WEIGHTS_LEN.store(weights_len, Ordering::SeqCst);
    0
}

/// 共享状态的批量前向：state(513) × actions(count×54) → out(count)
#[no_mangle]
pub extern "C" fn dz_predict_batch(
    state_ptr: *const f32,
    actions_ptr: *const f32,
    count: usize,
    out_ptr: *mut f32,
) -> i32 {
    if !weights_ready() {
        return -1;
    }
    if state_ptr.is_null() || out_ptr.is_null() {
        return -2;
    }
    if count == 0 {
        return 0;
    }
    if actions_ptr.is_null() {
        return -3;
    }
    unsafe {
        let w = std::slice::from_raw_parts(weights_ptr(), TOTAL_FLOATS);
        let mut proj = AlignedHidden([0.0f32; HIDDEN_DIM]);
        state_projection(w, state_ptr, &mut proj);
        let out = std::slice::from_raw_parts_mut(out_ptr, count);
        for index in 0..count {
            let action = actions_ptr.add(index * ACTION_DIM);
            out[index] = forward_one(w, &proj, action);
        }
    }
    0
}

/// 单条 567 维特征前向：input(567) → out(1)（= 状态 513 + 单动作 54，与批量路径同一实现）
#[no_mangle]
pub extern "C" fn dz_predict_single(input_ptr: *const f32, out_ptr: *mut f32) -> i32 {
    if !weights_ready() {
        return -1;
    }
    if input_ptr.is_null() || out_ptr.is_null() {
        return -2;
    }
    unsafe {
        let w = std::slice::from_raw_parts(weights_ptr(), TOTAL_FLOATS);
        let mut proj = AlignedHidden([0.0f32; HIDDEN_DIM]);
        state_projection(w, input_ptr, &mut proj);
        let action = input_ptr.add(STATE_DIM);
        *out_ptr = forward_one(w, &proj, action);
    }
    0
}
