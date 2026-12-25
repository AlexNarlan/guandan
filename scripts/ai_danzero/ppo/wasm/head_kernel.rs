//! PPO 残差策略头（top-2 候选重排头）WASM SIMD 内核（手写线性内存 ABI，**无 wasm-bindgen**）
//!
//! 网络结构与 `scripts/ai_danzero/ppo/head_io.py` 导出的 PPOH 权重一致：
//!   input(623) = state(513) + a1(54) + a2(54) + q1 + q2
//!   layer0: 623 -> 512, tanh
//!   layer1: 512 -> 512, tanh
//!   layer2: 512 -> 512, tanh
//!   layer3: 512 -> 256, tanh
//!   layer4: 256 -> 2,   linear（残差 f）
//!   logits = Q / tau + f
//!
//! 权重布局：float32 小端、无文件头，按 PPOH 的层顺序交错排列
//!   W0,b0,W1,b1,...,W4,b4（行主序 W 为 out×in），共 976,642 个 float32。
//!
//! ABI（全部使用线性内存裸指针，JS 侧用 Float32Array 视图读写）：
//!   rh_alloc(bytes) -> ptr                           分配 4 字节对齐缓冲（初始化时一次性调用）
//!   rh_init(weights_ptr, weights_len, tau) -> i32    绑定权重与温度 τ（len 必须 = TOTAL_FLOATS）
//!   rh_forward(state_ptr, a1_ptr, a2_ptr, q1, q2, out_ptr) -> i32
//!                                                  单条前向，写出 2 个 logits（Q/τ + f）
//!   rh_total_floats() -> u32                         权重 float32 总数（自检用）
//!
//! 数值口径：SIMD 4 路 f32 累加 + 与 DanZero 内核同款多项式 exp/tanh（f32 相对误差 ~1e-7）；
//! 构建：见同目录 build.sh（`-C target-feature=+simd128`，不用 relaxed SIMD）。

#![allow(clippy::missing_safety_doc)]

use std::arch::wasm32::*;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

pub const STATE_DIM: usize = 513;
pub const ACTION_DIM: usize = 54;
pub const INPUT_DIM: usize = 623;
pub const HIDDEN_DIM: usize = 512;
pub const OUT_HIDDEN_DIM: usize = 256;
pub const OUTPUT_DIM: usize = 2;
pub const TOTAL_FLOATS: usize = 976_642;

// 各层权重 / 偏置在权重数组中的 float32 起始下标（与 PPOH 顺序一致）
const W0: usize = 0;
const B0: usize = 318_976;
const W1: usize = 319_488;
const B1: usize = 581_632;
const W2: usize = 582_144;
const B2: usize = 844_288;
const W3: usize = 844_800;
const B3: usize = 975_872;
const W4: usize = 976_128;
const B4: usize = 976_640;

static WEIGHTS_PTR: AtomicUsize = AtomicUsize::new(0);
static WEIGHTS_LEN: AtomicUsize = AtomicUsize::new(0);
static TAU_BITS: AtomicU32 = AtomicU32::new(0);

/// 4 路 SIMD 点积：a[0..n] · b[0..n]（n 任意；尾部标量收尾）。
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
/// 6 阶泰勒多项式（f32 相对误差 ~1e-7，与 DanZero 内核同款）。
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

/// 向量化 tanh：tanh(x) = (e^{2x} − 1) / (e^{2x} + 1)；先限幅到 [-8, 8]。
#[inline(always)]
fn tanh4(x: v128) -> v128 {
    let xc = f32x4_pmin(f32x4_pmax(x, f32x4_splat(-8.0)), f32x4_splat(8.0));
    let e = exp4(f32x4_mul(xc, f32x4_splat(2.0)));
    f32x4_div(f32x4_sub(e, f32x4_splat(1.0)), f32x4_add(e, f32x4_splat(1.0)))
}

/// 16 字节对齐的 623 维输入缓冲（state+a1+a2+q1+q2）
#[repr(align(16))]
struct AlignedInput([f32; INPUT_DIM]);

/// 16 字节对齐的 512 维隐藏层缓冲
#[repr(align(16))]
struct AlignedH512([f32; HIDDEN_DIM]);

/// 16 字节对齐的 256 维隐藏层缓冲
#[repr(align(16))]
struct AlignedH256([f32; OUT_HIDDEN_DIM]);

/// 通用 tanh 全连接层：out[j] = tanh(b[j] + w[j] · x)，一次处理 4 行以复用 x 的 SIMD 加载。
/// out_dim 必须是 4 的倍数；x/out 必须 16 字节对齐；同一行内累加顺序与 dot4 完全一致。
#[inline(always)]
unsafe fn matvec_tanh(
    w_rows: *const f32,
    row_stride: usize,
    x: *const f32,
    in_dim: usize,
    b: *const f32,
    out: *mut f32,
    out_dim: usize,
) {
    let mut j = 0usize;
    while j < out_dim {
        let w0 = w_rows.add(j * row_stride);
        let w1 = w0.add(row_stride);
        let w2 = w1.add(row_stride);
        let w3 = w2.add(row_stride);
        let mut a0 = f32x4_splat(0.0);
        let mut a1 = f32x4_splat(0.0);
        let mut a2 = f32x4_splat(0.0);
        let mut a3 = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 4 <= in_dim {
            let vx = v128_load(x.add(i) as *const v128);
            a0 = f32x4_add(a0, f32x4_mul(vx, v128_load(w0.add(i) as *const v128)));
            a1 = f32x4_add(a1, f32x4_mul(vx, v128_load(w1.add(i) as *const v128)));
            a2 = f32x4_add(a2, f32x4_mul(vx, v128_load(w2.add(i) as *const v128)));
            a3 = f32x4_add(a3, f32x4_mul(vx, v128_load(w3.add(i) as *const v128)));
            i += 4;
        }
        let mut s0 = f32x4_extract_lane::<0>(a0)
            + f32x4_extract_lane::<1>(a0)
            + f32x4_extract_lane::<2>(a0)
            + f32x4_extract_lane::<3>(a0);
        let mut s1 = f32x4_extract_lane::<0>(a1)
            + f32x4_extract_lane::<1>(a1)
            + f32x4_extract_lane::<2>(a1)
            + f32x4_extract_lane::<3>(a1);
        let mut s2 = f32x4_extract_lane::<0>(a2)
            + f32x4_extract_lane::<1>(a2)
            + f32x4_extract_lane::<2>(a2)
            + f32x4_extract_lane::<3>(a2);
        let mut s3 = f32x4_extract_lane::<0>(a3)
            + f32x4_extract_lane::<1>(a3)
            + f32x4_extract_lane::<2>(a3)
            + f32x4_extract_lane::<3>(a3);
        while i < in_dim {
            let xv = *x.add(i);
            s0 += *w0.add(i) * xv;
            s1 += *w1.add(i) * xv;
            s2 += *w2.add(i) * xv;
            s3 += *w3.add(i) * xv;
            i += 1;
        }
        let z0 = *b.add(j) + s0;
        let z1 = *b.add(j + 1) + s1;
        let z2 = *b.add(j + 2) + s2;
        let z3 = *b.add(j + 3) + s3;
        v128_store(out.add(j) as *mut v128, tanh4(f32x4(z0, z1, z2, z3)));
        j += 4;
    }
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
pub extern "C" fn rh_total_floats() -> u32 {
    TOTAL_FLOATS as u32
}

/// 线性内存分配（4 字节对齐）；初始化阶段一次性调用，返回空指针表示失败
#[no_mangle]
pub extern "C" fn rh_alloc(bytes: usize) -> *mut u8 {
    let size = if bytes == 0 { 4 } else { bytes };
    let layout = match std::alloc::Layout::from_size_align(size, 4) {
        Ok(layout) => layout,
        Err(_) => return std::ptr::null_mut(),
    };
    unsafe { std::alloc::alloc(layout) }
}

/// 绑定权重与温度 τ：weights_len 必须 = 976,642，tau 必须有限且非零
#[no_mangle]
pub extern "C" fn rh_init(weights_ptr_arg: *const f32, weights_len: usize, tau: f32) -> i32 {
    if weights_ptr_arg.is_null() {
        return -1;
    }
    if weights_len != TOTAL_FLOATS {
        return -2;
    }
    if (weights_ptr_arg as usize) % 4 != 0 {
        return -3;
    }
    if !tau.is_finite() || tau == 0.0 {
        return -4;
    }
    WEIGHTS_PTR.store(weights_ptr_arg as usize, Ordering::SeqCst);
    WEIGHTS_LEN.store(weights_len, Ordering::SeqCst);
    TAU_BITS.store(tau.to_bits(), Ordering::SeqCst);
    0
}

/// 单条前向：state(513) + a1(54) + a2(54) + q1,q2 → out(2) = Q/τ + f(...)
#[no_mangle]
pub extern "C" fn rh_forward(
    state_ptr: *const f32,
    a1_ptr: *const f32,
    a2_ptr: *const f32,
    q1: f32,
    q2: f32,
    out_ptr: *mut f32,
) -> i32 {
    if !weights_ready() {
        return -1;
    }
    if state_ptr.is_null() || a1_ptr.is_null() || a2_ptr.is_null() || out_ptr.is_null() {
        return -2;
    }
    let tau = f32::from_bits(TAU_BITS.load(Ordering::SeqCst));
    unsafe {
        let w = std::slice::from_raw_parts(weights_ptr(), TOTAL_FLOATS);

        // 拼装 623 维输入：state(513) | a1(54) | a2(54) | q1 | q2
        let mut input = AlignedInput([0.0f32; INPUT_DIM]);
        let inp = input.0.as_mut_ptr();
        std::ptr::copy_nonoverlapping(state_ptr, inp, STATE_DIM);
        std::ptr::copy_nonoverlapping(a1_ptr, inp.add(STATE_DIM), ACTION_DIM);
        std::ptr::copy_nonoverlapping(a2_ptr, inp.add(STATE_DIM + ACTION_DIM), ACTION_DIM);
        *inp.add(STATE_DIM + ACTION_DIM * 2) = q1;
        *inp.add(STATE_DIM + ACTION_DIM * 2 + 1) = q2;

        let mut h_a = AlignedH512([0.0f32; HIDDEN_DIM]);
        let mut h_b = AlignedH512([0.0f32; HIDDEN_DIM]);
        let mut out_hidden = AlignedH256([0.0f32; OUT_HIDDEN_DIM]);

        // layer0: 623 -> 512 tanh
        matvec_tanh(
            w.as_ptr().add(W0),
            INPUT_DIM,
            inp,
            INPUT_DIM,
            w.as_ptr().add(B0),
            h_a.0.as_mut_ptr(),
            HIDDEN_DIM,
        );
        // layer1: 512 -> 512 tanh
        matvec_tanh(
            w.as_ptr().add(W1),
            HIDDEN_DIM,
            h_a.0.as_ptr(),
            HIDDEN_DIM,
            w.as_ptr().add(B1),
            h_b.0.as_mut_ptr(),
            HIDDEN_DIM,
        );
        // layer2: 512 -> 512 tanh
        matvec_tanh(
            w.as_ptr().add(W2),
            HIDDEN_DIM,
            h_b.0.as_ptr(),
            HIDDEN_DIM,
            w.as_ptr().add(B2),
            h_a.0.as_mut_ptr(),
            HIDDEN_DIM,
        );
        // layer3: 512 -> 256 tanh
        matvec_tanh(
            w.as_ptr().add(W3),
            HIDDEN_DIM,
            h_a.0.as_ptr(),
            HIDDEN_DIM,
            w.as_ptr().add(B3),
            out_hidden.0.as_mut_ptr(),
            OUT_HIDDEN_DIM,
        );
        // layer4: 256 -> 2 linear（残差 f）
        let w4 = w.as_ptr().add(W4);
        let b4 = w.as_ptr().add(B4);
        let hidden = out_hidden.0.as_ptr();
        let f0 = *b4 + dot4(w4, hidden, OUT_HIDDEN_DIM);
        let f1 = *b4.add(1) + dot4(w4.add(OUT_HIDDEN_DIM), hidden, OUT_HIDDEN_DIM);

        let out = std::slice::from_raw_parts_mut(out_ptr, OUTPUT_DIM);
        out[0] = q1 / tau + f0;
        out[1] = q2 / tau + f1;
    }
    0
}
