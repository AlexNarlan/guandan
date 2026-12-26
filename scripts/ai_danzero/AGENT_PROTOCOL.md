# 通用对外智能体协议（gd-agent-v1）与跨引擎竞技场

本目录提供一套与具体棋牌平台解耦的对外比赛接口：

- **协议实现**：`externalAgentCli.ts` → 打包为 `out/externalAgent.mjs`
  （`node out/externalAgent.mjs --agent hard|danzero|search|quick`；
  search 默认 balanced 参数为 `rolloutTotalCards=30`、`endgameFatalThreshold=6`；
  实验期可用 `--rollout-total N`、`--fatal-threshold N` 运行时覆盖搜索参数，不改引擎默认值）
- **通用 Python 客户端**：`gd_agent_client.py`（只依赖标准库，实现 `gd-agent-v1`）
- **rlcard 适配器**：`rlcard_external.py`（把 rlcard-guandan 的玩家状态/动作映射到本协议）
- **通用并行竞技场**：`arena.py`（任意两个选手对战、座位互换配对、并行、断点续跑）
- **规则对齐审计**：`ruleProbeCli.ts` + `rule_parity.py`

## 1. 协议（JSONL，stdin/stdout 每行一个 JSON）

启动后向 stdin 写请求，stdout 读一行响应：

| 请求 | 响应 |
|---|---|
| `{"cmd":"hello"}` | `{"ok":true,"protocol":"gd-agent-v1","agent":"hard"}` |
| `{"cmd":"reset"}` | `{"ok":true}`（重建智能体状态，新一局/新一副牌） |
| `{"cmd":"decide","state":{...}}` | `{"ok":true,"action":"pass"}` 或 `{"ok":true,"action":{"type":"pair","cards":["S3","S3"]}}` |
| `{"cmd":"tribute","request":{"hand":[...],"level":"5","options":[...]}}` | `{"ok":true,"card":"S3"}` |
| `{"cmd":"return","request":{"hand":[...],"level":"5","options":[...]}}` | `{"ok":true,"card":"S3"}` |
| `{"cmd":"quit"}` | `{"ok":true}` 后退出 |

### canonical state

座位：环境绝对座号 `0..3`，轮转顺序 `0→1→2→3→0`，`0/2` 一队、`1/3` 一队。

```json
{
  "seat": 0,
  "level": "5",
  "teamLevels": ["5", "2"],
  "hand": ["S3", "HT", "JS"],
  "handCounts": [27, 27, 27, 27],
  "lastPlay": null,
  "canPass": false,
  "legal": [{"cards": ["S3"], "type": "single"}],
  "finished": [],
  "playHistory": [
    {"seat": 0, "cards": ["S3"], "remaining": 26, "leading": true},
    {"seat": 1, "cards": null, "remaining": 27, "leading": false}
  ]
}
```

- **牌面记法**：`S/H/C/D` + `2..9/T/J/Q/K/A`；小王 `JS`（Small Joker）、大王 `JB`（Big Joker）。
- `legal` 可由对局平台提供（推荐，保证双方规则一致）；省略时由我方引擎 `legalCombos` 生成。
- `teamLevels`、`finished`、`playHistory`、`lastPlay.type`、`legal[].type` 为可选字段。
- `type` 取值：`single | pair | triple | fullHouse | straight | consecutivePairs | steelPlate | bomb | straightFlush | jokerBomb`。
- `decide` 返回值中的 `cards` 为多集合语义（与顺序无关）；同时带 `type` 以便区分“同牌面多解释”。

## 2. rlcard 适配器与竞技场

`arena.py` 的选手规格：

- `ours:<mode>`：我方智能体（`hard` = 启发式困难档 tunedParams + hard；`danzero`；`search`；`quick`）。
  支持查询参数，如 `ours:search?tier=balanced&equity=1`、`ours:hard?tuned=src/core/ai_v2/tunedParams.json`；
  搜索参数运行时覆盖：`ours:search?rolloutTotal=30&fatalThreshold=5`（对应 `--rollout-total` / `--fatal-threshold`）。
- `rlcard:<name>`：rlcard 内置智能体（`random` / `base1..base8` / `danzero` / `perfectdan` / `danzero_plus` / `dmc`）。
- `ext:<command>`：任意实现 `gd-agent-v1` 的外部智能体命令（shell 词法拆分，每座位一个进程）。

示例（400 局 = 200 对，每对同 seed 交换座位，8 路并行）：

```bash
cd /Users/pengsilin/Downloads/gdv3
PYTHONPATH=~/Downloads/rlcard-guandan-main ~/.venvs/gdv3-rl/bin/python \
  scripts/ai_danzero/arena.py \
  --agent-a ours:hard --agent-b rlcard:danzero \
  --games 400 --workers 8 --seed 4000 \
  --out /Users/pengsilin/Downloads/gdv3-v2hard-vs-rlcard-danzero-400.json
```

- 每个 worker 独立启动一套智能体进程；结果按 pair 写入 `<out>.part<N>.json`，同一命令重跑自动跳过已完成对局（断点续跑）。
- 最终 `<out>` 含：整场胜率、配对均值 95%CI、单局（deal）胜率、座位分组、每局耗时与逐局记录。
- rlcard 适配器也会转发进/还贡选择（调用我方 `chooseTribute` / `chooseReturn`），不再使用 rlcard 默认贪心。

## 3. 规则对齐（相对 rlcard-guandan-main）

已对齐 / 补齐：

1. **9/10 张炸弹**：引擎上限从 8 提升到 10（8 张自然牌 + 2 张逢人配），炸弹档位
   `4 < 5 < 同花顺 < 6 < 7 < 8 < 9 < 10 < 天王炸` 全链路支持（`CardEvaluator`、`HintEngine`、
   `decompose`、`Belief`、`HandDecomposer`、桥接/适配器），移除旧的 9/10 张占位兜底。
2. **连对中的两逢人配**：两张逢人配不能凭空组成非级牌点数的对子；只有该点数本身就是当前级牌
   （两逢人配组成级牌对）时才合法。已同步 `evaluateAll`、`HintEngine`、`decompose`。
3. **还贡牌**：所有花色的级牌（含逢人配）均不可还；极端情况（没有 ≤10 的非级牌）按 rlcard
   放开为“除逢人配外全部牌可选”（`defaultChooseReturnCard` 仍选最小牌）。
4. **逢人配多解的跨引擎兼容**：rlcard 允许“888 + 两张逢人配”同时声明为三带二（而同一组牌
   也可解释为 5 张炸弹）。我方产品核心规则保持“禁止炸弹降级”；对外接口在解析**对端**动作/
   桌面牌时通过 `evaluateAll(cards, level, { keepNonBomb: true })` 按对端声明类型精确映射。

审计（`rule_parity.py`）覆盖：随机手牌 + 随机关卡（含跟牌）的合法动作集、还贡集合、选贡归属、
炸弹链大小比较；结论：**我方合法动作无 extra（不会给出对端非法动作）；rlcard 动作全部被我方
引擎接受（补集仅为 HintEngine 未逐一枚举的等价牌张组合，非规则差异）；还贡/选贡/大小比较 0 差异**。
