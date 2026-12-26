# 掼蛋 AI（gdv3）v3 总结与 v4 迭代规划

- 文档日期：2026-12-26
- 仓库：`github.com/AlexNarlan/guandan`（本地 `/Users/pengsilin/Downloads/gdv3`）
- **v3.0 代码基线**：`1c7bac4`（tag `v3.0`，`feat(ui): 默认搜索参数 30/6、取消选牌、固定牌桌布局与并发数设置`）
- v3 起点：`a030baf`（2026-12-24 树搜索阶段总结基线）；v3 期间共 **27 个提交**（`a030baf..1c7bac4`）
- 文档提交：本文件提交在 `1c7bac4` 之后，`main = origin/main`
- 当前校验：`npx tsc --noEmit` ✅；默认 `npx vitest run` ✅ **44 files / 561 tests**
- 关联文档：
  - `~/Downloads/gdv3-项目总结报告-2026-12-24.md`（v2 / 树搜索阶段总结）
  - `~/Downloads/gdv3-与rlcard-guandan实测报告-2026-12-26.md`
  - `~/Downloads/gdv3-规则对齐与通用接口-400局-2026-12-26.md`
  - `~/Downloads/gdv3-新大师-窗口40-阈值6-vs-rlcard-danzero-400.md`
  - `~/Downloads/gdv3-新大师-30-5-30-6-vs-旧大师-400.md`
  - `~/Downloads/gdv3-强化学习试跑报告-2026-12-25.md`
  - 仓库内协议说明：`scripts/ai_danzero/AGENT_PROTOCOL.md`
  - 旧运行逻辑白皮书：`docs/SYSTEM_LOGIC_SPEC.md`（已滞后，v4 需同步/重写）

---

## 0. 摘要（TL;DR）

### 0.1 v3 做成了什么

| 方向 | 结果 |
|---|---|
| **规则对齐** | 补齐 9/10 张炸弹（`MAX_BOMB_SIZE` 8→10，`BOMB_TIER` 扩为 `4<5<同花顺<6<7<8<9<10<天王炸`）、连对两逢人配限制、还贡级牌限制、`evaluateAll({keepNonBomb})` 跨引擎兼容；`rule_parity.py` 300 例语义差异 0、还贡/选贡/炸弹链 0 差异 |
| **通用对外接口** | 新增 `gd-agent-v1` JSONL 协议：`externalAgentCli.ts`、`gd_agent_client.py`、`rlcard_external.py`、`arena.py`、`compareArenaPairs.py`、`AGENT_PROTOCOL.md`；支持 `ours:hard|danzero|search|quick`、`rlcard:*`、`ext:*`，同 seed 换座配对、8 路并行、断点续跑、配对差 CI |
| **新大师线上化** | `danzeroSearch`「新大师 · 树搜索」接入 App：IndexedDB 权重缓存 + WASM SIMD 内核 + JS 回退、`WorkerPool` 多核（1/2/4 核）、异步回合驱动、失败时降级为困难档启发式并兜底；设置面板新增可持久化“并发数”，与测速共用 |
| **搜索默认参数** | 根据同 seed 对照实验，balanced 默认改回 **`rolloutTotalCards=30` / `endgameFatalThreshold=6`**；`deep` 仍保留已验收的 40 窗口；`speed` 无 rollout |
| **评测基础设施** | rlcard 真实环境桥接、整场（过 A）headless harness、rollout 改判/equity/adaptive/K 扫描、记录存档与配对差脚本；`v2 困难 vs rlcard DanZero` 400 局确认 25.0%（说明启发式档打不过 DanZero） |
| **强化学习预研** | DanZero+ 残差头 PPO 端到端管线（TS/WASM actor + Python learner、WASM SIMD head forward 12.6×、checkpoint/暂停/恢复/止损演练）；4 次 1 万/5 万局试跑无崩溃，但尚未取得显著收益 |
| **UI/UX** | 隐藏单牌“单张”按钮、新增【取消】按钮、固定东西座位与中央出牌区域布局、修复并发数显示=1/重启归 1 的问题；桌面浏览器实测验证通过 |

### 0.2 关键实测数字（统一看这里，避免混用口径）

| 实验 | 局数/配对 | 结果 | 说明 |
|---|---:|---:|---|
| v2 困难（启发式 hard） vs `rlcard:danzero` | 400 局 / 200 对，seed 4000–4199 | **25.0%** [21.1, 28.9]，deal 39.7% | `gd-agent-v1` 新接口，规则已对齐；0 异常/0 规则不匹配 |
| 新大师 30/5 vs `rlcard:danzero` | 400 局 / 200 对，seed 4000–4199 | **59.8%** [55.1, 64.4]，deal 51.3%，22.0s/局 | 新大师 balanced/tactical，WASM |
| 新大师 40/6 vs `rlcard:danzero` | 400 局 / 200 对，seed 4000–4199 | **64.5%** [60.0, 69.0]，deal 52.7%，43.6s/局 | 相对 30/5 配对差 **+4.75pp** [-1.17, +10.67]（跨 0），耗时约 2× |
| 新大师 30/5 vs 旧大师（纯 NN） | 400 局 / 200 对，seed 4000–4199 | **61.5%** [57.1, 65.9]，24.37s/局 | 同 seed 三臂对照 |
| 新大师 30/6 vs 旧大师 | 400 局 / 200 对 | **60.8%** [56.2, 65.3]，24.04s/局 | 30/6−30/5 = −0.75pp [-4.83, +3.33]（跨 0） |
| 新大师 40/6 vs 旧大师 | 400 局 / 200 对 | **60.5%** [56.1, 64.9]，48.53s/局 | 40/6−30/6 = −0.25pp [-5.43, +4.93]（跨 0）；窗口 30→40 无收益、延迟翻倍 |
| 新大师 balanced vs 启发式 hard（历史内部基线） | 2000 局配对 | **63.9%** [61.8, 66.0]，净分 +0.748 | 旧 H6/H7 对照；非同牌流，不与 rlcard 数字直接合并 |
| rollout K 扫描（vs 旧大师+H6/H7） | 800 局/臂 | K16 51.2% / K32 51.5% / K64 52.1% | K32/K64 相对 K16 均不显著；CPU/局 1.86×/3.46×，保持 K=16 |
| equity / adaptive 整场对照 | 400 场 × 3 臂 | equity0 60.0% / equity1 59.5% / eq+adaptive 60.5% | 配对差均跨 0；adaptive CPU +12.1%，暂不默认开启 |
| 接口一致性：v2 困难 vs base7 | 100 局（新接口）/ 200 局（旧桥） | 68.0% / 69.0% | 新协议未破坏 v2 困难档实力 |
| base 模式桥接决策一致性 | 逐步对比 | **1029 / 1033 = 99.6%** | 我方 `DanZeroAgent` vs rlcard `DanzeroAgent`；桥接基本公平 |
| PPO 残差头试跑 A–D | 10k / 50k 单局；400 对评估 | 均无显著正收益；`entropy=0.05` 显著退化 −1.07pp | 详见 §1.4；当前不建议直接开 300 万局盲训 |

### 0.3 v4 一句话方向

> **v4 = 更强（搜索/模型）、更快（rollout 吞吐与延迟）、更可信（rlcard 桥接与评测）、更可发布（构建/CI/文档/UI e2e）。**

优先级建议：
1. **先锁工程基线与搜索吞吐**（构建修复、CI、文档同步；profile `encodeState`/rollout，目标吞吐 ≥1.5×）。
2. **用更大样本确认默认参数**：30/6 vs 30/5、40/6 vs 30/6，≥1000 对；在吞吐没提升前不把 40 窗口设为默认。
3. **补齐 rlcard 桥接的已知近似**（进贡、leading、legal 使用），再把它作为主评测对手。
4. **模型侧从 SL 热身开始**（搜索/rollout 标签监督残差头），再做 2 候选 PPO；不要再盲扫 entropy/长训。
5. **UI 移动端 + e2e 回归**，把桌面已验证的布局稳定性扩展到手机横屏/矮屏。

---

## 1. v3 工作盘点

### 1.1 规则对齐（commit `55cf1d4` 及前置桥接提交）

相对 `rlcard-guandan-main` 的对齐项：

1. **9/10 张炸弹**：引擎上限 8→10（8 张自然牌 + 2 张逢人配）；`BOMB_TIER` 增加 `NINE=7`、`TEN=8`，天王炸上升为 `JOKER=9`；同步 `CardEvaluator`、`HintEngine`、`ai_v2/{adapter,decompose,belief}`、`ai/HandDecomposer`、rlcard 桥接。
2. **连对两逢人配**：两张逢人配不能凭空组成非级牌点数的对子；只有该点数本身是当前级牌时才合法；同步 `evaluateAll`、`HintEngine`、`decompose`。
3. **还贡限制**：所有花色级牌（含逢人配）均不可还；无 ≤10 非级牌时按 rlcard 放开为“除逢人配外全部牌可选”（`defaultChooseReturnCard` 仍选最小牌）。
4. **跨引擎多解兼容**：rlcard 允许“888 + 两张逢人配”声明为三带二；我方核心保持“禁止炸弹降级”，对外桥接解析对端动作/桌面牌时使用 `evaluateAll(cards, level, { keepNonBomb: true })` 按声明类型精确映射。
5. **双贡标准规则**：头游还牌→大贡者、二游还牌→小贡者（commit `d4b47fe` 移除“大贡者优先挑牌”地方变体，旧行为仅保留 `priorityPick` 开关）。

审计工具与结果（`scripts/ai_danzero/ruleProbeCli.ts` + `rule_parity.py`，300 例，seed 20261226）：

- 合法动作：`semantic_mismatched_cases=0`、`extra=0`；`compat_missing: fullHouse=1`（唯一 888+两逢人配兼容例）；其余 `enum_missing` 是 `HintEngine` 只枚举代表牌张组合导致的枚举差异（`evaluateAll` 均接受），不是规则差异；
- 还贡 `0/300`、选贡 `0/300`、炸弹链比较 `0/23` 差异；
- 已知保留差异（文档化）：① `HintEngine` 代表组合 vs 全量等价组合（跨引擎对局直接使用环境提供的完整 `legal`，不影响公平性）；② 双贡同点贡牌时我方按“头游下家进头游”，rlcard 标注简化规则“头游拿末游贡牌”（在 rlcard 环境中进贡流转由 rlcard 执行，不影响本次 AI 选择）。

### 1.2 通用对外协议 `gd-agent-v1` 与 arena（commit `99160eb`、`068b75a`、`0f1849b`）

- **协议服务端**：`scripts/ai_danzero/externalAgentCli.ts` → 打包 `out/externalAgent.mjs`；`--agent hard|danzero|search|quick`；JSONL 请求 `hello / reset / decide / tribute / return / quit`；`search` 支持运行时 `--rollout-total N`、`--fatal-threshold N`（仅影响该进程，不改引擎默认值）；`hello` 返回 `searchParams` 便于确认。
- **Python 客户端**：`gd_agent_client.py`（仅标准库，实现 `gd-agent-v1`）。
- **rlcard 适配器**：`rlcard_external.py` 把 rlcard 玩家状态映射为 canonical state（只含公开信息+自己手牌），返回动作按“牌张多重集+类型”映射回 rlcard actions；进/还贡转发给我方 `chooseTribute` / `chooseReturn`；每副牌前 `reset()`；规则不匹配直接报错，不静默兜底。
- **通用竞技场**：`arena.py`：
  - 选手规格 `ours:<mode>`（支持 `?tier=balanced&rolloutTotal=30&fatalThreshold=6&equity=1` 等查询参数）、`rlcard:<name>`（`random / base1..base8 / danzero / perfectdan / ...`）、`ext:<command>`；
  - `--games 400`（偶数）或 `--pairs 200`；每对同 seed 交换 seats 0/2 与 1/3；`--workers N` 多进程；每 worker 写 `.partN.json`，同 `--out` 重跑自动断点续跑；
  - 汇总整场胜率、配对均值 95%CI、单局（deal）胜率、座位分组、耗时、逐局记录。
- **配对差分析**：`compareArenaPairs.py` 按 pair 均值聚类计算配对差 ±95% CI 与翻转对，供同 seed 对照臂使用。
- **已知近似（v4 要修）**：`rlcard_external.py` 目前未传 `tribute` 跨局信息；`playHistory.leading` 未精确重建；`search/quick` 会按我方引擎重算合法动作而不是直接使用 rlcard `legal`。`base` 模式直接使用 rlcard actionList，所以逐决策一致性 99.6% 可作为桥接公平性的锚点。

### 1.3 新大师搜索与线上化

#### 1.3.1 搜索参数当前状态（`DanZeroSearchEngine.searchParametersForTier`）

| 参数 | speed | balanced（线上默认） | deep |
|---|---:|---:|---:|
| samples / depth / topM | 12 / 2 / 3 | 24 / 3 / 3 | 36 / 4 / 3 |
| nodeBudget / budgetMs / rowBudget | 2400 / 12ms / 32 | 4800 / 28ms / 64 | 7200 / 46ms / 128 |
| endgame / endgameTotalCards / endgameMinSeatCards | false / 20 / 5 | false / 20 / 5 | true / 20 / 5 |
| endgameFatalThreshold | 6 | 6 | 6 |
| tacticalQCloseMargin | 0.02 | 0.02 | 0.02 |
| rolloutTotalCards | 无 | **30** | **40** |
| rolloutWorlds / Candidates / MinWorlds / MarginSE | — | 16 / 3 / 16 / 1.5 | 16 / 3 / 16 / 1.5 |
| rolloutMaxActions / rolloutBudgetMs | — | 200 / 1200ms | 250 / 1800ms |

- `speed` 自动禁用 rollout 层；JS 后端也会自动禁用 rollout 层（只走 NN/搜索）。
- `endgameFatalThreshold=6` 保留理由：5→6 实验未测出收益，但覆盖“钢板 / 三连对 6 张一手出完”，作为稳健下限保留。
- **30→40 窗口结论**：对旧大师无收益（配对差 −0.25~−1.00pp，CI 跨 0），对 rlcard DanZero 只有正向点估计（+4.75pp，CI 跨 0）且延迟约 2×，因此 balanced 改回 30；`deep` 仍保留 40 作为显式深算档。

#### 1.3.2 线上接入与运行时

- 新档位 `danzeroSearch`（`新大师 · DanZero (树搜索)`）在 `App.tsx` 中接入：资源加载期间/失败时回退困难档启发式；就绪后重建花名册为 `DanZeroSearchAgent`。
- 资源：`onlineMaster.ts` 权重走 IndexedDB 缓存（`loadWeightBuffer`）+ WASM 内核 `?url` 异步实例化；任何失败回退 JS 后端，不中断游戏。
- 多核：`WorkerPool` 向 worker 下发权重与内核（worker 内同样 WASM 优先/JS 回退）；`dispose()` 拒绝在途请求；AI 搜索异常时销毁池、解绑花名册、主线程内联重试一次，再用公开合法候选兜底。
- **并发数设置（v3 末期修复）**：
  - 统一状态 `searchCores`（1/2/4，默认 `pickOnlineCoreCount()`：逻辑核 ≥4 用 2 核，否则 1 核）；持久化 `localStorage['gdv3.onlineMasterCores']`；
  - 设置面板 AI 难度说明下方显示“并发数”（仅 `danzeroSearch` 档），测速面板“并发数”共用同一状态；变更后重建 `WorkerPool`，重开设置/刷新页面保持；
  - 之前的 bug 根因：测速面板局部 `useState(1)`（卸载重置）只影响测速临时池，不影响新大师实际池；且仅改 `poolRef` 不触发重渲染导致文案滞后。现由 `onlinePoolCores` state 驱动顶部“N 核并行”显示。
- 线上默认 balanced/tactical，WASM Q 网络；`DanZeroSearchEngine` 每步搜索延迟与整场耗时见 §0.2。

### 1.4 DanZero+ 残差头 PPO 预研（v3 附加线）

- 工程链路：`scripts/ai_danzero/ppo/`：
  - 基座 DanZero Q 网络（567→512×4→1）+ top-2 候选重排；残差策略头 `logits = Q/τ + f`（623 = state 513 + a1 54 + a2 54 + q1 + q2 → 512×3→256→2，零初始化，约 976k 参数）；
  - head WASM SIMD 内核：forward 0.051ms vs JS 0.637ms（**12.6×**）；
  - TS/WASM actor → PPOD 样本 → Python/PyTorch learner（Adam lr=1e-4、epochs=2、batch=2048、clip=0.2、value_coef=0.5）；支持 checkpoint 原子写、PAUSE/STOP/SIGINT/kill -9/预算/止损/断点续训，6 场景真实演练通过；
  - 评估：贪心 argmax 头 vs 基座，同描述符/同发牌配对，指标 meanΔ equity + 95%CI + divergence。
- 4 次试跑（10k×2、50k×2，8 workers 端到端约 27.1–27.25 eps/s）：
  - A（10k, entropy=0.05）：贪心评估 **−1.07pp**（显著负）→ 高熵把残差头推成反 Q 偏置；
  - B（10k, entropy=0）：+0.30pp（不显著），但熵塌缩、仅 1–2% 决策重排；
  - C（50k, entropy=0）：+0.21pp（不显著），无退化，divergence 1.35%；
  - D（50k, entropy=0.001）：−0.38pp（不显著），探索更健康但改动多、方差大。
- 结论：`entropy_coef=0.05` 有害；`0` 安全但探索塌缩；`0.001` 折中未显示收益。**当前不建议直接开 300 万局盲训**；更优路径是先用搜索/rollout 标签做残差头 SL 热身，再跑 2 候选 PPO（详见 §5）。

### 1.5 UI/UX 现状

已具备：五档难度（简单/普通/困难/大师/新大师）、智能理牌多方案 + 锁定、智能提示循环、智能选牌、还贡/挑牌流程与桌面交接展示、记牌器、监控模式（AI 明牌，可暂停/切理牌视角）、对局导出、音效、移动端横屏/矮屏适配样式。

v3 末期改动（commit `1c7bac4`，桌面 Chrome 1280×800 实测 + UX 自动化验证）：

1. **单牌隐藏“单张”标签按钮**：仅 `group.cards.length > 1` 渲染牌型标签按钮；单牌只保留锁头，点牌面即可选择。
2. **新增【取消】按钮**：位于【出牌】左侧；清空普通出牌选中集合，还贡选牌阶段清空 `flow.selectedId`；无选中时禁用。
3. **固定牌桌布局**：
   - 座位 `.seat__previous` 固定高度（桌面 28px / 矮屏 22px），无记录时 `visibility:hidden` 占位；`.seat__activity` 固定高度（54px / 36px）；
   - 中央 `.table-check__previous` 固定高度（56px / 40px），`.table-check__current` 固定最小高度（128px / 92px）；长内容不换行、超长省略，防止上轮出现/消失导致东西座位与中央舞台上下浮动；
   - UX 实测连续多步：东西座位 y=282.5px 恒定、中央 stage y=129px 恒定、上一轮区 h=56px、当前出牌区 h=128px。
4. **并发数**：见 §1.3.2；已修“改 4 后过一会又变 1”和“顶部仍显示 2 核并行”的 bug，并持久化。

### 1.6 工程质量与文档

- 单测：默认 `npx vitest run` **44 files / 561 tests** 通过；`npx tsc --noEmit` 通过。
- 另有 `scripts/**/*.test.ts` 的基准/诊断脚本（不在默认 vitest 配置内，按需用独立 config 或手动运行）。
- 产物：`scripts/ai_danzero/out/`（打包 JS，已 gitignore）；实验 JSON/报告在 `~/Downloads`；`.ux-evidence/` 为本地 UI 证据（已 gitignore）。
- 已知环境问题：当前机器 `npm run build` 在 Vite CSS 压缩阶段报 `Cannot find module '../lightningcss.darwin-arm64.node'`（依赖原生绑定缺失，环境问题；`vite dev`、`tsc`、`vitest` 正常）。v4 必须修复并加 CI，否则无法可靠发布。
- 文档滞后：`README.md` 仍是 Vite + React 模板；`docs/SYSTEM_LOGIC_SPEC.md` 描述的是较早版本的 `BasicBot/NoviceAI/MediumAI/ExpertAI/candidates` 等模块，与当前 `ai_v2`/`ai_danzero` 架构不一致，v4 需重写或标注版本。
- 安全：`git remote -v` 的 URL 内嵌了 GitHub PAT；v4 开始前应轮换该 token，并改用 credential helper / SSH，不要把 token 写入 `.git/config`。

---

## 2. 当前系统架构（v3 基线）

### 2.1 目录与模块职责

| 路径 | 职责 |
|---|---|
| `src/core/{types,Deck,CardEvaluator,GameRound,TributeManager,TributeFlow,TrickHistory,RoundExport,CardCounter}.ts` | 纯规则引擎：牌型/炸弹档/逢人配、双队升级与过 A、进还贡、牌墩历史、记牌器、导出；不依赖 UI |
| `src/core/ai/{HandDecomposer}.ts`、`src/core/{HintEngine,SmartHint,SmartSelect,PatternSorter}.ts` | 智能理牌拆牌、提示/智能选牌/分组展示；`HintEngine` 只枚举代表牌张组合 |
| `src/core/ai_v2/` | 启发式 AI（easy/normal/hard）：adapter 只读 Observation/legal、Belief、decompose、decision、simulator、search、tribute、difficulty；`tunedParams.json` 为调优基线 |
| `src/core/ai_danzero/` | NN/树搜索：`DanZeroModel`（567→512×4→1）、`DanZeroEncoder`、`DanZeroAgent`（纯 argmax）、`DanZeroSearchEngine` + `DanZeroSearchAgent`（PIMC/搜索/rollout）、`MatchEquity`、`onlineMaster`、WASM `wasm/{kernel.rs,build.sh,danzero_kernel.wasm,kernel.ts}` |
| `src/workers/` | `WorkerPool`（1/2/4 核分块、全局 deadline/rowBudget、worker wasm 内核下发、dispose 取消在途）、`searchWorker.ts` |
| `src/components/`、`src/App.tsx`、`src/App.css` | React 牌桌 UI：`GameBoard`、`PlayerHand`、`CardComponent`、`CardCounter`、`TributeDialog`、`SearchBenchmarkPanel`；五档 AI、异步回合、并发数设置、监控/观战、导出 |
| `scripts/ai-v2/` | 启发式 AI 的基准、消融、调参脚本（`m3..m6`） |
| `scripts/ai_danzero/` | 树搜索实验/基准（e3/e4/e5、rollout gate、whole-match、multicore、qCalibration 等）、`externalAgentCli` / `gd_agent_client.py` / `rlcard_external.py` / `arena.py` / `ruleProbeCli` / `rule_parity.py`、`compareArenaPairs.py`、`compareDuelArms.py`、`compareWholeMatchArms.py` |
| `scripts/ai_danzero/ppo/` | PPO 残差头：TS/WASM actor（`actorCore`/`actorCli`）、`headRuntime`/`headWasm`、Python learner（`ppo_loop.py`/`train_ppo.py`）、`residual_head.py`、checkpoint/止损/演练脚本 |
| `public/models/` | 线上权重 `danzero_weights.bin` 等静态资源 |
| `docs/` | `SYSTEM_LOGIC_SPEC.md`（旧版逻辑白皮书，需同步）、本文件 |

### 2.2 运行时调用链

- **人类操作**：按钮/牌点击 → `CardEvaluator`（`evaluateAll`）→ `SmartHint`/`SmartSelect`（推荐）→ `GameRound.validatePlay/play` 落子；【取消】只清空选中/还贡候选，不触发出牌。
- **AI 三档启发式**：`App` 定时器 → `observeRound` 只读 Observation → `HeuristicAgent` → `legalActions` → `GameRound`；进/还贡 `chooseTribute/chooseReturn`。
- **大师（纯 NN）**：`DanZeroAgent` 批量前向 Q 取 argmax；`loadDanZeroModel` 指数缓存；`danzero` 档位。
- **新大师（树搜索）**：`danzeroSearch` → 加载权重/WASM/`WorkerPool` → `DanZeroSearchAgent.chooseActionAsync` → 多世界采样/树搜索（`decideSearchWithPool`）→ 残局窗口 `runRolloutLayer`（当前主线程单线程；JS 后端禁用）→ 返回动作后统一校验与落子；全链路有取消、同局/同座位校验与内联重试兜底。
- **对外协议**：`externalAgentCli`（JSONL stdin/stdout）← `gd_agent_client.py` / `rlcard_external.py` → `arena.py` 并行调度 → 汇总 JSON / `compareArenaPairs.py` 配对差。
- **PPO 预研**：`actor.mjs` 生成 PPOD → `ppo_loop.py`/`train_ppo.py` 更新残差头 → checkpoint → `eval.mjs` 以贪心配对评估；当前未接入 App 默认档位。

---

## 3. 评测数据资产与口径

### 3.1 结果文件（均在 `~/Downloads`，除非另注）

- rlcard 实战：`gdv3-v2hard-vs-rlcard-danzero-400.json`、`gdv3-newmaster-w30-f5-vs-rlcard-danzero-400.json`、`gdv3-newmaster-w40-f6-vs-rlcard-danzero-400.json`；v2 困难 vs base7 100 局结果见 `~/Downloads/gdv3-规则对齐与通用接口-400局-2026-12-26.md`（旧桥 200 局见 `gdv3-与rlcard-guandan实测报告-2026-12-26.md`）。
- 对旧大师三臂：`gdv3-newmaster-w30-f5-vs-oldmaster-400.json`、`gdv3-newmaster-w30-f6-vs-oldmaster-400.json`、`gdv3-newmaster-w40-f6-vs-oldmaster-400.json`。
- 配对差：`gdv3-newmaster-pairdiff-30-5-vs-40-6.json`、`gdv3-newmaster-pairdiff-{30-5-vs-30-6,30-5-vs-40-6,30-6-vs-40-6}-oldmaster.json`。
- 记录存档与 PPO：`~/Downloads/gdv3-records/wholematch-p200-vs-old-eq1.jsonl.gz`（4310 局）；`~/Downloads/gdv3-rl-pilot{50k-ent0,50k-ent001}/` 等；`~/Downloads/gdv3-baseline-2026-12-24.txt`（§0–§30 含原始命令/输出）。

### 3.2 评测口径与注意事项

- 跨引擎对局统一用 `arena.py`：每对同 seed 交换 0/2 与 1/3 座位；400 局 = 200 对；8 workers；WASM；balanced/tactical；运行时参数覆盖只影响该进程。
- **不同报告不能直接混用**：早期 24 局/200 局旧桥结果混入规则对齐/新接口/seed 差异；例如“新大师 vs rlcard DanZero 53% → 64.5%”并非纯阈值收益，同 seed 30/5→40/6 的纯差值是 +4.75pp（CI 跨 0）。
- 统计上“400 局”通常只能稳定检测 ~5pp 级差异；检测 ±0.5~1pp 需要 ≥1000–1900 对（PPO 报告估算：配对 SD≈0.078 时 400 对 CI≈±0.76pp，检测 +0.5pp 约需 1900 对）。
- 当前所有结论以“胜率 + 配对差 95%CI + 耗时”为主；整场/单局/座位分组/配对翻转都应保留在结果 JSON 中，避免只报胜率单指标。

---

## 4. 已知问题与技术债（按优先级）

### P0 — 进入 v4 前 / 第一周必须处理

| ID | 问题 | 证据 / 影响 | v4 动作 |
|---|---|---|---|
| P0-1 | 生产构建失败 | `npm run build` 报 `lightningcss.darwin-arm64.node` 缺失；无 CI | 修复依赖安装/锁文件（干净 `npm ci` 验证），加 `tsc + vitest + vite build` CI；确认 GitHub Actions/目标环境可复现 |
| P0-2 | 搜索 rollout 成本高 | 8 路整场 22–24s/局；窗口 30→40 约 2×（43.6/48.5s）；旧总结指出瓶颈在 `encodeState`，rollout 层当前主线程单线程 | 先 profile `encodeState`/rollout/NN 行数，做批量/缓存/并行优化；目标吞吐 ≥1.5× 后再重评窗口 |
| P0-3 | 默认参数统计证据不足 | 30/5 vs 30/6 vs 40/6 各 400 局，配对差 CI 全跨 0；40/6 对 rlcard 仅 +4.75pp 不显著且延迟翻倍 | 用 ≥1000 对（优先 1000–1600 对）复验 30/6 vs 30/5、40/6 vs 30/6；预注册主指标（整场胜率+配对差+耗时）；再锁定默认 |
| P0-4 | rlcard 桥接已知近似 | `tribute` 未传、`playHistory.leading` 未精确重建、search 重算 legal 而非使用环境 legal；可能影响 search/quick 的表现与公平性 | 补齐 canonical state 映射；search 优先采用环境 legal/对端声明类型；加桥接一致性回归（base 99.6% 锚点保持） |
| P0-5 | 仓库安全与发布卫生 | remote URL 内嵌 PAT；README 仍是模板；`SYSTEM_LOGIC_SPEC.md` 与当前代码不一致；`package.json` version 0.0.0、无版本 tag/发布说明 | 轮换 PAT + credential helper/SSH；重写 README/架构文档；版本号与 v4 tag；清理过期说明 |

### P1 — v4 迭代核心

| ID | 问题 | 证据 / 影响 | v4 动作 |
|---|---|---|---|
| P1-1 | PPO/模型侧尚未产生收益 | 4 次试跑：entropy=0.05 显著负；ent=0 安全但无显著收益、探索塌缩；ent=0.001 无收益；400 对检测小效应样本不足 | 先用搜索/rollout 标签做 SL 热身（top-2 候选分类/偏好），再跑 2 候选 PPO；固定 entropy 方案并做 ≥400 对（目标效应检测用 1900 对）；无收益不开长训 |
| P1-2 | 搜索候选/终局覆盖有限 | 当前 NN top1 + Top3 候选、rollout 仅残局窗口（`rolloutTotalCards`）、无超残局精确解；窗口扩大成本高 | 评估候选强制并入（突破 Top3 覆盖）、总余牌 ≤12 的精确 PIMC/穷举层（无 NN 或轻量）、candidate 覆盖消融；先离线证明再上线 |
| P1-3 | int8 只验证保真度、无加速内核 | 旧 Phase 8：low-rank 不可行（−0.300）；int8 per-channel argmax 94.8%、权重对拼 CI 跨 0，但未做 int8 SIMD | 若 rollout/NN 吞吐成为瓶颈，做 int8 SIMD 内核并复验 Q 排序/胜率；否则暂缓 |
| P1-4 | UI 回归仅桌面验证 | 布局稳定性在 Chrome 1280×800 实测；矮屏/手机横屏的固定高度、设置面板增高、五个操作按钮宽度未系统复验；无提交到仓库的 UI e2e | 增加可重复的浏览器 e2e 脚本（或 Playwright）覆盖桌面+移动横屏；检查并发数/监控/进贡/导出；布局断言做进测试 |
| P1-5 | 评测脚本与产物分散 | 结果和报告主要在 `~/Downloads`，提交中只有脚本；复现依赖本机路径/venv/rlcard 路径 | v4 建立 `scripts/ai_danzero/README`/`BENCHMARKS.md` 或统一报告目录；固定命令、seed、提交哈希、结果 JSON 的归档规则；可选轻量汇总脚本生成 Markdown 表 |
| P1-6 | 真机并发/性能未系统验证 | 已确认并发数持久化与 UI 文案 `N 核并行`，并重建 `WorkerPool`；尚未用浏览器 profiling 验证 1/2/4 核实际 worker 数/CPU/耗时曲线 | e2e 或调试钩子记录 `activeCoreCount`/worker 数；测 1/2/4 核 p50/p95 与耗电/发热，给默认核数建议（当前默认 2 核） |

### P2 — 清理与体验优化

- 清理 `scripts/ai_danzero/__pycache__`、`scripts/.DS_Store` 等残留（已 gitignore 的不用管）；统一 `.gitignore`。
- 设置面板“并发数”在 AI 难度下与测速面板各有一个入口（共用同一状态）；可考虑合并视觉层级或说明“同一设置”，避免误解。
- `HintEngine` 仅枚举代表牌张组合（跨引擎已用环境 legal 规避）；内部提示/智能选牌若需更多等价选择，可做去重策略而非全量枚举。
- 监控模式、观战、暂停、历史两手展示在移动端仍需视觉回归。
- 旧 `docs/SYSTEM_LOGIC_SPEC.md` 引用的 `BasicBot/NoviceAI/MediumAI/ExpertAI/candidates/controller` 等模块已不在当前 `src/core` 树中；需要重写为 `ai_v2 + ai_danzero` 版本，或明确标注历史版本。

---

## 5. v4 目标与验收指标（建议）

> 原则：先固化可复现基线，再做“可证伪”的提升；每个决定级结论都以同 seed 配对 + 95%CI + 耗时/成本同时呈现。

### 5.1 定量目标

| 维度 | v3 基线 | v4 建议目标 |
|---|---|---|
| 代码健康 | `tsc`/`vitest` 561 绿；`vite build` 失败 | `npm ci && npm run build` 绿；CI（typecheck + test + build）全绿；测试数继续增长 |
| 搜索默认参数 | balanced = 30/6；40/6 仅显式深算 | 用 ≥1000 对复验后锁定 30/6；若 40/6 无显著收益则保持 30，不因“感觉更强”调大窗口 |
| 搜索强度 | 新大师 30/5 vs rlcard DanZero 59.8%；40/6 64.5%（n.s.） | 默认参数相对 30/5 非劣（配对差下界 > −2pp）；挑战 30/6 vs rlcard DanZero ≥65%（≥1000 对、CI 下界明显 >50%） |
| 搜索速度 | 8 路整场 22–24s/局；30→40 约 2×；rollout p95 约 742ms（K16 扫描） | rollout/编码吞吐 ≥1.5×；同配置整场耗时 ≤15s/局（或 CPU/局 −40%）；单步残局 p95 目标 ≤600ms（需实测确认） |
| 模型/RL | 残差头 PPO 试跑无显著正收益；C 臂 +0.21pp（400 对） | 完成 SL 热身 + 2 候选 PPO 闭环；至少保持不退化；以 ≥400 对筛选、≥1900 对确认 +0.5pp 级效应；产出可回滚的权重与评估报告 |
| 规则/协议 | 300 例语义差异 0；桥接有 3 项近似 | 1000 例语义差异 0；rlcard 桥接补齐 tribute/leading/legal；arena 新增对手/seed 可复现；CI smoke |
| UI/UX | 桌面 1280×800 通过 4 项验证 | 桌面 + 手机横屏/矮屏自动化通过；单牌/取消/布局/并发/监控/进贡无回归；e2e 脚本入库 |
| 发布 | 无 tag（本次补 v3.0）、无 CI、README 模板 | `v4.0` tag + 发布说明 + 更新后的 README/架构文档；敏感 token 轮换完成 |

### 5.2 工作流（Workstreams）

#### W1 — 搜索性能与参数（P0，最先做）

- 任务：
  1. **Profile**：拆 `encodeState`、NN 前向、rollout 续打、候选生成的 CPU 占比；记录单步 p50/p95 与整场耗时。
  2. **优化**：减少重复编码/缓存状态特征；WASM 行预算与批量前向调优；评估把 rollout 层并行到 WorkerPool（注意主线程与多核的预算一致性）；必要时做 int8 SIMD。
  3. **参数复验**：`30/6 vs 30/5`、`40/6 vs 30/6` ≥1000 对；固定 seed 区间与对手；输出配对差 CI、耗时、CPU/局。
  4. **候选/终局层**：评估 top 候选强制并入、总余牌 ≤12 精确 PIMC 小层；先离线给净分收益与延迟。
- 交付物：性能报告 + 优化 PR + ≥1000 对参数报告 + 默认参数决定记录。
- 验收：吞吐 ≥1.5×；默认参数非劣；`deep` 明确保留策略；所有测试绿。

#### W2 — 模型与 PPO（P1，第二优先，和 W1 可并行）

- 任务：
  1. **SL 热身**：用当前搜索/rollout 改判结果构造 top-2 标签（偏好/回归到真实升级分/equity），训练残差头；离线 400 对评估。
  2. **2 候选 PPO**：固定 `entropy_coef`（从 0 或极小值起步，结合 KL/熵监控），避免再出现 0.05 反 Q 偏置；保持 checkpoint/暂停/恢复/止损演练通过。
  3. **评估规模**：小效应检测用 ≥1900 对；与基座、旧大师、搜索版分别比较；记录 divergence/重排率。
  4. **部署路径**：WASM head 已可用；如达标，设计 opt-in 档位/配置开关，不覆盖旧大师与新大师默认。
- 交付物：SL 头权重 + PPO 训练曲线 + 配对评估报告 +（可选）线上 opt-in 集成 PR。
- 验收：评估不退化；有统计学意义的提升或明确“当前方案不成立”的止损结论。

#### W3 — 规则、协议与跨引擎评测（P0/P1）

- 任务：
  1. 修复 `rlcard_external.py`：传 `tribute` 信息、重建 `leading`、尽量使用环境 `legal`（至少 search/quick 校验一致）；保持 base 99.6% 决策一致性。
  2. 把 `rule_parity.py` 扩展为 1000 例并加入 CI smoke（不依赖外部 rlcard 时可跳过并明确标记）；把已知差异写入协议文档。
  3. `arena.py`/`compareArenaPairs.py` 增加对手套件（base7/danzero/旧大师/hard/PPO 头）与结果归档；输出统一 Markdown 表。
- 交付物：桥接修复 PR、协议文档更新、CI parity smoke、基准报告模板。
- 验收：0 语义差异；新接口对 base7 结果与旧桥一致；arena 重跑可复现。

#### W4 — UI/UX 与交互（P1）

- 任务：
  1. 用浏览器 e2e（建议 Playwright；当前项目尚未引入，需要评估依赖）覆盖：五档切换、并发数持久化/生效、单牌无标签、取消按钮、上轮/当前出牌布局稳定、进贡/还贡、监控/暂停、导出、移动横屏矮屏。
  2. 复查矮屏设置面板高度/滚动、操作栏 5 按钮（智能理牌/提示/不出/取消/出牌）在窄屏的溢出；固定高度在移动端的实际视觉验收。
  3. 评估将测速面板“并发数”与设置面板“并发数”合并为单一设置入口（或保留双入口但标注同步关系）。
- 交付物：e2e 脚本与截图证据、移动端回归结论、必要样式修复。
- 验收：桌面 + 移动横屏全部通过；不引入布局回归。

#### W5 — 工程化与发布（P0）

- 任务：
  1. 修复 `lightningcss` 原生绑定缺失（干净 `npm ci` 验证；必要时锁定/重建依赖），确保 `npm run build` 可复现。
  2. 增加 CI（GitHub Actions）：typecheck、vitest、build；可缓存 node_modules；至少覆盖 `main` 和 PR。
  3. 重写 `README.md`（项目定位、启动、测试、架构入口、协议/实验说明链接）；更新或替换 `SYSTEM_LOGIC_SPEC.md`。
  4. 版本管理：`package.json` 版本号；v4 发布 tag/Changelog；轮换 GitHub PAT 并改用 credential helper/SSH。
  5. 统一打包脚本（externalAgent/ruleProbe/rlcardBridge/actor/eval）为 npm script，避免手工 `node -e` 长命令。
- 交付物：CI 绿、clean build 通过、新 README/文档、发布说明、token 处理完成。
- 验收：新机器 clone 后按 README 可在 10 分钟内跑通 dev/test/build。

### 5.3 里程碑（建议节奏，可按实际调整）

| 里程碑 | 时间（建议） | 内容 | 退出条件 |
|---|---|---|---|
| **M0 基线冻结** | 0.5–1 天 | 本次已完成 v3.0 tag/总结；补轮换 token、CI 骨架、构建修复、README/文档入口 | `npm ci && npm run build` 绿；CI 绿；v3.0 tag 可回溯 |
| **M1 搜索吞吐 + 参数复验** | 1 周 | W1 profile/优化；protocol 桥接修复并行；1000 对 30/6 vs 30/5、40/6 vs 30/6 | 吞吐 ≥1.5×；默认参数报告；桥接近似修复合并 |
| **M2 模型预研闭环** | 2–3 周 | SL 热身 → 2 候选 PPO；至少 400 对筛选、必要时 1900 对确认；W3 测试/CI 完善；W4 e2e/移动端 | 模型结论可证伪；e2e 入库；测试绿 |
| **M3 v4.0 发布** | 3–4 周 | 决定默认档（搜索/模型/并发）；更新文档与报告；发布 tag/Changelog | v4.0 tag；GitHub main 与 CI 绿；发布说明完整 |

### 5.4 主要风险与止损

- **统计噪声**：400 局不足以判定 <5pp 差异；v4 所有参数/模型决定必须预设样本量与主指标，禁止看多个中间点后挑选显著。
- **延迟/移动端体验**：搜索越强越慢；窗口/世界数/精确终局层都必须给延迟预算；线上默认不能超过交互可接受范围。
- **RL 训练成本**：本机 8 workers 约 27 eps/s；300 万局约 30.6 小时，若方向未验证不要启动；SL 热身先用监督信号低成本验证。
- **桥接偏差**：rlcard 与 canonical state 的差异会污染对手评估；必须先修 P0-4 再扩大对局；保留 base 99.6% 一致性与规则审计作为护栏。
- **规则/牌型回归**：9/10 炸弹与逢人配多解会影响 encoder/decoder/搜索候选；每次规则相关改动都跑 `rule_parity` + 全量单测 + rlcard smoke。
- **安全**：禁止把 PAT 写进仓库文件或本总结；轮换后确认 `.git/config` 不再含 token。

---

## 6. 复现命令与资产速查

### 6.1 本地开发 / 测试 / 构建

```bash
cd /Users/pengsilin/Downloads/gdv3

# 类型检查 + 默认单测（44 files / 561 tests）
npx tsc --noEmit
npx vitest run

# 开发服务器（Vite base 为 /guandan/，端口按实际输出）
npm run dev

# 生产构建（当前环境会因 lightningcss 原生绑定缺失失败，见 P0-1）
npm run build
```

### 6.2 打包对外智能体与规则探针（产物在 gitignore 的 out/）

```bash
cd /Users/pengsilin/Downloads/gdv3
node -e "import('./scripts/ai_danzero/bundleNodeWorker.ts').then(async m=>{
  for (const [s,d] of [['externalAgentCli.ts','externalAgent.mjs'],['ruleProbeCli.ts','ruleProbe.mjs'],['rlcardBridgeCli.ts','rlcardBridge.mjs']]) {
    const p = await m.bundleNodeEntry(s, d);
    const fs = await import('node:fs');
    fs.copyFileSync(p, 'scripts/ai_danzero/out/' + d);
  }
})"

# 确认 search 默认参数（应输出 rolloutTotalCards=30, endgameFatalThreshold=6）
printf '%s\n' '{"cmd":"hello"}' '{"cmd":"quit"}' | node scripts/ai_danzero/out/externalAgent.mjs --agent search | head -1
```

### 6.3 规则审计 / 跨引擎对局 / 配对差

```bash
cd /Users/pengsilin/Downloads/gdv3

# 规则对齐审计（需 rlcard-guandan-main 与 Python venv；示例 300 例）
PYTHONPATH=~/Downloads/rlcard-guandan-main ~/.venvs/gdv3-rl/bin/python \
  scripts/ai_danzero/rule_parity.py --cases 300 --returnable-cases 300 --seed 20261226

# 新大师 30/6 vs rlcard DanZero，400 局 = 200 对，8 路并行，断点续跑
PYTHONPATH=~/Downloads/rlcard-guandan-main ~/.venvs/gdv3-rl/bin/python \
  scripts/ai_danzero/arena.py \
  --agent-a 'ours:search?tier=balanced&rolloutTotal=30&fatalThreshold=6' \
  --agent-b rlcard:danzero \
  --games 400 --workers 8 --seed 4000 \
  --out /Users/pengsilin/Downloads/gdv3-newmaster-w30-f6-vs-rlcard-danzero-400.json

# 同 seed 配对差（两份 arena 结果）
python scripts/ai_danzero/compareArenaPairs.py \
  /Users/pengsilin/Downloads/gdv3-newmaster-w30-f5-vs-rlcard-danzero-400.json \
  /Users/pengsilin/Downloads/gdv3-newmaster-w30-f6-vs-rlcard-danzero-400.json \
  --label-base 30/5 --label-new 30/6
```

- `arena.py` 选手规格：`ours:<mode>`、`rlcard:<name>`、`ext:<command>`；`--pairs N` 与 `--games 2N` 二选一。
- `search` 运行时覆盖：`--rollout-total N` / `--fatal-threshold N`（进程级；引擎默认值不受影响）。
- 运行时路径依赖：`rlcard-guandan-main` 在 `~/Downloads/rlcard-guandan-main`（可用 `RLCARD_REPO` 覆盖），Python venv 为 `~/.venvs/gdv3-rl`；v4 应把这类路径写入统一 README 并尽量提供脚本内检查/提示。

### 6.4 PPO 预研

- 入口：`scripts/ai_danzero/ppo/`（`ppo_loop.py`、`train_ppo.py`、`actorCli.ts`、`evalCli.ts`、`step1_checks.py`、`stop_loss_check.py`）。
- 已有运行目录：`~/Downloads/gdv3-rl-pilot`、`~/Downloads/gdv3-rl-pilot50k-ent0`、`~/Downloads/gdv3-rl-pilot50k-ent001`；结论详见 `~/Downloads/gdv3-强化学习试跑报告-2026-12-25.md` 与 `~/Downloads/PPO plan.md`。
- 复现训练前先读 `scripts/ai_danzero/ppo/step1_checks.py` 和运行报告中的命令；注意 venv/torch/Python 版本（当前环境 PyTorch 2.16 + Python 3.15 在 `torch.no_grad()` 跑 LSTM 需兼容处理，报告中有说明）。

---

## 7. v4 启动清单（Definition of Done）

### 立即（M0）
- [x] v3 代码与文档上传 GitHub（`main`、tag `v3.0`）
- [ ] 轮换 GitHub PAT，移除 remote URL 中的 token（改用 credential helper / SSH）
- [ ] 修复 `npm ci && npm run build`（lightningcss 原生绑定）
- [ ] 加 CI：`tsc --noEmit` + `vitest run` + `vite build`
- [ ] 重写 README（项目定位/启动/测试/架构/协议/实验入口）；给 `SYSTEM_LOGIC_SPEC.md` 加版本标注或重写
- [ ] 把本文件与 v3 报告索引放到 GitHub 可发现位置

### v4 迭代过程中
- [ ] W1 吞吐 ≥1.5×；1000 对参数复验；锁定默认 30/6
- [ ] W3 rlcard 桥接 3 项近似修复；1000 例 parity 0 语义差异；base 99.6% 锚点保持
- [ ] W2 SL 热身 + 2 候选 PPO 闭环；给出可证伪结论
- [ ] W4 桌面 + 移动端 e2e 入库；并发数 1/2/4 真实性能数据
- [ ] 每次决定级实验：记录 commit、seed、参数、结果 JSON、配对差 CI、耗时

### 发布 v4.0
- [ ] 默认档位与默认参数有实验依据；回滚路径明确
- [ ] 全量测试/构建/CI 绿；文档与报告同步
- [ ] `v4.0` tag + 发布说明 + GitHub main
- [ ] 清理无用的临时脚本/产物路径依赖；检查 `.gitignore`

---

## 8. 建议的 v4 第一周执行顺序

1. **Day 1**：修构建（重装/锁定 lightningcss）、加 CI、轮换 PAT、更新 README 入口；确认 `npm ci && npm run build` 成功。
2. **Day 2–3**：W1 profile：给 `encodeState`/rollout/NN/候选生成打点，产出 p50/p95 与整场耗时分解；确认瓶颈后再选优化（缓存、批量、并行、int8）。
3. **Day 3–4**：修 `rlcard_external.py` 的 tribute/leading/legal；跑 `rule_parity.py --cases 1000` + 小规模 arena 对照，确认 0 语义差异和 base 99.6% 锚点。
4. **Day 4–5**：启动 `30/6 vs 30/5`、`40/6 vs 30/6` 的 ≥1000 对复验（可后台并行），同时准备 SL 标签导出脚本。
5. **Day 5**：评审 M1 数据，决定是否开始 SL 热身；W4 e2e 脚本骨架（桌面 + 手机横屏）。

---

## 附录 A：v3 提交与报告索引

- v3 起点：`a030baf`（2026-12-24 阶段总结 HEAD）
- v3 基线：`1c7bac4`（tag `v3.0`，本次上传）
- v3 期间 27 个提交（`git log --oneline a030baf..1c7bac4`）：
  - 搜索/评测/线上：`a030baf`、`70d2bd3`、`91ce847`、`c594b16`、`f318c0c`、`6510951`、`71e5506`、`e0686fb`、`ad1cecd`、`385a39c`
  - PPO：`ebdca00`、`c712051`、`6fdbe5c`、`733dd7a`、`d6ab715`、`d4b47fe`、`e94af52`、`6e83397`、`71b88d0`
  - rlcard/规则/协议/默认值/UI：`07062a1`、`c25bba2`、`2467495`、`55cf1d4`、`99160eb`、`9876ba9`、`068b75a`、`0f1849b`、`1c7bac4`
- 相关报告：
  - `~/Downloads/gdv3-项目总结报告-2026-12-24.md`（v2 树搜索阶段）
  - `~/Downloads/gdv3-与rlcard-guandan实测报告-2026-12-26.md`
  - `~/Downloads/gdv3-规则对齐与通用接口-400局-2026-12-26.md`
  - `~/Downloads/gdv3-新大师-窗口40-阈值6-vs-rlcard-danzero-400.md`
  - `~/Downloads/gdv3-新大师-30-5-30-6-vs-旧大师-400.md`
  - `~/Downloads/gdv3-强化学习试跑报告-2026-12-25.md`
  - `~/Downloads/PPO plan.md`、`~/Downloads/掼蛋 AI 树搜索改造：实施方案（Mac 实测校准版）.md`
- 仓库内文档：`scripts/ai_danzero/AGENT_PROTOCOL.md`、`docs/SYSTEM_LOGIC_SPEC.md`（待同步）、本文件。

---

## 附录 B：当前默认值/开关速查

- 规则：`MAX_BOMB_SIZE=10`；`BOMB_TIER = NONE(0), FOUR(1), FIVE(2), STRAIGHT_FLUSH(3), SIX(4), SEVEN(5), EIGHT(6), NINE(7), TEN(8), JOKER(9)`；级牌单张/对子/三张/三带二按 15，连续牌型按自然点数；逢人配=红桃级牌。
- 新大师 balanced：samples 24、depth 3、topM 3、nodeBudget 4800、budgetMs 28、rowBudget 64、fatal 6、rollout 窗口 30 / worlds 16 / candidates 3 / minWorlds 16 / marginSE 1.5 / maxActions 200 / budget 1200ms；tacticalQCloseMargin 0.02；WASM 优先。
- 新大师 deep：samples 36、depth 4、nodeBudget 7200、budgetMs 46、rowBudget 128、fatal 6、rollout 窗口 40 / worlds 16 / candidates 3 / minWorlds 16 / marginSE 1.5 / maxActions 250 / budget 1800ms。
- 线上并发：`searchCores ∈ {1,2,4}`，默认 `pickOnlineCoreCount()`（逻辑核 ≥4 → 2，否则 1）；`localStorage['gdv3.onlineMasterCores']` 持久化；变更重建 `WorkerPool`，UI 显示实际核数。
- 对外协议：`gd-agent-v1` JSONL；`--agent hard|danzero|search|quick`；`search` 可用 `--rollout-total` / `--fatal-threshold` 覆盖；`arena.py` 输出含整场/单局/座位/耗时/逐局记录；`compareArenaPairs.py` 输出 pair 聚类 CI。
- 构建环境：Vite base `/guandan/`；权重 `public/models/danzero_weights.bin`；WASM `src/core/ai_danzero/wasm/danzero_kernel.wasm`；本地 venv `~/.venvs/gdv3-rl`；rlcard 仓库 `~/Downloads/rlcard-guandan-main`。

---

## 附录 C：文档维护约定

- 每次改变默认参数/规则/协议，必须同步更新本文件对应表格与 `AGENT_PROTOCOL.md`（如涉及）。
- 实验报告至少包含：日期、commit、对手/环境、seed 范围、局数/对数、参数差异、胜率+CI、配对差+CI、耗时、异常/规则不匹配数、结果 JSON 路径、复现命令。
- 对外发布前检查：`git status` 干净、`tsc`/`vitest`/`build` 绿、README 与实际入口一致、无 token/个人信息、报告与代码版本对应。