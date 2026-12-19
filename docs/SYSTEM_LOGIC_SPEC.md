# 当前系统实际运行逻辑与规则白皮书（SYSTEM_LOGIC_SPEC）

> 本文档为「纯代码逆向梳理」结果：只描述**当前源码真实执行的分支、阈值与优先级**，不写"理想规则"。
> 每条核心逻辑后以方括号标注实际生效的文件与函数：`[文件名: 函数名]`。
> 梳理范围：`src/`（`core/`、`core/ai/`、`components/`、`utils/`、`App.tsx`、`App.css` 仅作交互样式说明）。不含 `dist/`、测试文件内部实现细节（仅在第 11 章做索引）。

---

## 目录

1. 系统总览与模块分工
2. 牌与牌型规则（CardEvaluator）
3. 单局状态机、双队升级与提前终局（GameRound）
4. 进贡 / 还贡与人类交互状态机（TributeManager / TributeFlow）
5. 理牌算法（HandDecomposer / PatternSorter）
6. 提示（HintEngine / SmartHint）与智能选牌（SmartSelect）
7. AI 决策体系（BasicBot / NoviceAI / MediumAI / ExpertAI / controller / candidates）
8. 前端交互链路（App / GameBoard / PlayerHand / TributeDialog / CardCounter）
9. 关键阈值与参数速查表
10. 梳理中发现的疑似逻辑矛盾 / 待优化点
11. 附录：文件职责与导出 API 索引

---

## 1. 系统总览与模块分工

### 1.1 分层结构

| 层 | 文件 | 实际职责 |
| --- | --- | --- |
| 基础类型 | `core/types.ts` | `Card`、`Rank`、`Level`、`PatternKind`、`BOMB_TIER`、`LEVEL_CARD_VALUE=15`、`SMALL_JOKER_VALUE=16`、`BIG_JOKER_VALUE=17`、`WILD_SUIT='hearts'` 等常量与类型 `[types.ts: BOMB_TIER / LEVEL_CARD_VALUE 等]` |
| 牌堆 | `core/Deck.ts` | 两副 108 张牌构造、Fisher-Yates 洗牌、轮流发牌（每人 27 张 + 随机明牌）、`sortHand` 基础排序、座位/队伍/对家/下家、展示格式化 `[Deck.ts: createDeck / dealCards / sortHand / nextSeat / partnerOf]` |
| 规则引擎 | `core/CardEvaluator.ts` | 牌型穷举识别（含逢人配多重解释）、牌力排序、大小比较 `[CardEvaluator.ts: evaluateAll / evaluate / evaluateAs / compareHands / canBeat / canCardsBeat]` |
| 单局状态机 | `core/GameRound.ts` | 出牌/跟牌/Pass 校验、牌墩流转、接风、名次、提前终局、升级与双队级数、事件日志、`determineFirstLead`、`selectTributeCard` `[GameRound.ts: GameRound]` |
| 进贡管理 | `core/TributeManager.ts` | 抗贡判定、进贡牌张转移、还贡牌池、默认/可注入还贡与优先挑牌策略、预览、完成结算 `[TributeManager.ts: beginTribute / completeTribute / previewReturnCards / returnableCards]` |
| 进贡状态机 | `core/TributeFlow.ts` | 人类可交互三阶段（return/priority/summary）状态机 `[TributeFlow.ts: createTributeFlow / selectTributeFlowCard / confirmTributeFlow]` |
| 理牌算法 | `core/ai/HandDecomposer.ts` | 手牌多套拆解方案、最优拆牌（AI 估值用）、智能还贡/挑牌策略 `[HandDecomposer.ts: decomposeHand / decomposeHandVariants / chooseSmartReturnCard / chooseSmartPriorityCard]` |
| 牌型整理转换 | `core/PatternSorter.ts` | **仅**把 `HandDecomposition` 转为界面分组（`decompositionToGroups`）、分组锁定键（`groupCardsKey`）；另有一份运行时未使用的 `sortHandByPattern` `[PatternSorter.ts: decompositionToGroups / groupCardsKey / sortHandByPattern]` |
| 提示引擎 | `core/HintEngine.ts` | 枚举所有能压过桌面的合法牌组候选 `[HintEngine.ts: collectCombos / collectHintPlays / findHintPlays]` |
| 智能提示 | `core/SmartHint.ts` | 在 HintEngine 候选上叠加拆牌方案保护与 AI 式排序 `[SmartHint.ts: findSmartHintPlays]` |
| 智能选牌 | `core/SmartSelect.ts` | 桌面有牌且未选牌时，点击一张牌自动凑出能压的组合 `[SmartSelect.ts: smartSelectForCard]` |
| 记牌器 | `core/CardCounter.ts` | 用「已出明牌 + 自己手牌」做减法统计外面剩余张数 `[CardCounter.ts: computeRemainingCards]` |
| 极简 Bot | `core/BasicBot.ts` | 初级 AI 的决策本体 `[BasicBot.ts: decideBasicBot]` |
| 候选生成器 | `core/ai/candidates.ts` | 供中/高级 AI 使用的带 `kind/length/bombTier` 候选枚举 `[candidates.ts: nonBombCandidatesOfKind / bombCandidates / candidateBeats]` |
| 中/高级 AI | `core/ai/MediumAI.ts`、`ExpertAI.ts` | 中级规则+启发式；高级记牌器倒推+Pass 负向推理+PIMC 推演 `[MediumAI.ts: decideMediumAI]`、`[ExpertAI.ts: decideExpertAI]` |
| AI 适配层 | `core/ai/controller.ts` | 构建只读观测 `AIPlayerObservation`、按难度分发、`GuanDanAI` 类（延迟外置在 App） `[controller.ts: buildAIPlayerObservation / decideAI / GuanDanAI.takeTurn]` |
| 前端 | `App.tsx`、`components/*` | React 状态、AI 定时器、理牌/提示/选牌/进贡/结算交互 `[App.tsx: App]`、`[PlayerHand.tsx: PlayerHand]`、`[GameBoard.tsx: GameBoard]`、`[TributeDialog.tsx: TributeDialog]` |
| 工具 | `utils/handLayout.ts`、`utils/sound.ts` | 手牌自适应排版纯函数、WebAudio 合成音效 `[handLayout.ts: computeHandLayout]`、`[sound.ts: playSound]` |

### 1.2 运行时核心调用链（一句话版）

- **人类出牌/提示/智能选牌**：`App.tsx` 的按钮/牌点击 → `CardEvaluator`（牌型）→ `SmartHint` / `SmartSelect`（推荐）→ `GameRound.validatePlay/play`（真正落子）。
- **智能理牌（界面分组）**：`App.tsx` 计算派生值 → `HandDecomposer.decomposeHandVariants`（**算法本体**）→ `PatternSorter.decompositionToGroups`（**只做展示分组排序/组内排序**）→ `PlayerHand` 渲染分组与锁定按钮。
- **AI 行动**：`App.tsx` 的 800ms 定时器 → `GuanDanAI.takeTurn` → `buildAIPlayerObservation` → `decideAI`（按难度）→ `tryApplyDecision`（`GameRound.validatePlay/play/pass`），失败时回退到 `decideNoviceAI` → 再回退到 Pass / 最小单张。
- **续局**：结算面板「再来一局」→ `App.handleNextRound` → `dealCards` → `createTributeFlow`（内部 `beginTribute` + 可能的 `previewReturnCards` / `completeTribute`）→ 人类交互（若有）→ `confirmTributeFlow` → `beginCeremony` 创建新 `GameRound` 并展示 2.8s 交接牌面。

### 1.3 座位、队伍与出牌顺序

- 座位枚举与顺序：`SEATS = ['north','east','south','west']`，`nextSeat` 按此循环（北→东→南→西→北）`[Deck.ts: SEATS / nextSeat]`。
- 队伍：`north/south` 为 `northSouth`，`east/west` 为 `eastWest`；`partnerOf` 给出对家 `[Deck.ts: teamOf / partnerOf]`。
- 人类固定为 `south`（`App.tsx` 常量 `HUMAN_SEAT`）`[App.tsx: HUMAN_SEAT]`。

---
## 2. 牌与牌型规则（CardEvaluator）

### 2.1 基础定义

- 一副牌由 2 副标准扑克组成共 108 张：普通点数 13 种 × 4 花色 × 2 副 + 小王 2 张 + 大王 2 张，`id` 形如 `spades-A-0` / `smallJoker-1` `[Deck.ts: createDeck]`。
- 点数自然值：`2→2 … 10→10, J→11, Q→12, K→13, A→14` `[CardEvaluator.ts: naturalValue]`。
- **有效点数**（点数类牌型与单张比较用）：小王 `16`、大王 `17`、**当前级牌 `15`**（高于 A）、其余取自然值 `[CardEvaluator.ts: effectiveRankValue]`。注意级牌 `15` 仅用于点数类牌型；连续牌型中按自然点数比较（见 2.4）。
- **逢人配**：仅当 `card.suit === 'hearts' && card.rank === level`（王无花色且级牌必为普通点数）判定为逢人配 `[CardEvaluator.ts: isWildCard]`。

### 2.2 `evaluateAll(cards, level)` 的总入口约束

`evaluateAll` 先做三项统一校验，再按张数进入不同判定分支，最后按牌力排序返回全部合法解释 `[CardEvaluator.ts: evaluateAll]`：

1. 张数为 0 或 `> 8` → 返回 `[]`（`MAX_HAND_SIZE = 8`）。
2. 存在重复 `card.id` → 返回 `[]`。
3. 将输入拆为 `wilds`（逢人配）与 `others`（非逢人配），按 `cards.length` 分支：

| 张数 | 调用的判定器（按调用顺序） |
| --- | --- |
| 1 | `evaluateSingle` |
| 2 | `buildSameRankHand('pair')` |
| 3 | `buildSameRankHand('triple')` |
| 4 | `evaluateJokerBomb` → `buildSameRankHand('bomb')` |
| 5 | `buildSameRankHand('bomb')` → `evaluateFullHouse` → `buildSequenceHands(STRAIGHT_RULE)` → `buildSequenceHands(STRAIGHT_FLUSH_RULE)` |
| 6 | `buildSameRankHand('bomb')` → `buildSequenceHands(CONSECUTIVE_PAIRS_RULE)` → `buildSequenceHands(STEEL_PLATE_RULE)` |
| 7、8 | `buildSameRankHand('bomb')` |

`evaluate` 返回排序后的第一项（最强解释）；`evaluateAs(cards, level, kind)` 返回排序后第一个 `hand.kind === kind` 的解释；`canCardsBeat(cards, previous, level)` 判断是否存在任一解释能 `canBeat` `[CardEvaluator.ts: evaluate / evaluateAs / canCardsBeat]`。

### 2.3 各牌型判定细则（含逢人配）

#### 2.3.1 单张 `single`
任意单张合法（含逢人配本身、大小王）；`value = effectiveRankValue(rank, level)`（因此单张逢人配按级牌 15 计）`[CardEvaluator.ts: evaluateSingle]`。

#### 2.3.2 对子 `pair` / 三张 `triple` / 普通炸弹 `bomb`（`buildSameRankHand`）
- 若 `others.length === 0`（全是逢人配）：直接按**级牌本身**成牌，`value = 15`，`wildAssignments = []`（逢人配未被"当作别的牌"，就是级牌）`[CardEvaluator.ts: buildSameRankHand]`。
- 若 `others` 存在不同点数 → 返回 `[]`。
- 若 `others` 同为王：只允许 `kind === 'pair' && wilds.length === 0`，即"两张相同的真王"成对子；王不能成三张/炸弹，逢人配不能当王 `[CardEvaluator.ts: buildSameRankHand]`。
- 否则（普通点数 `R`）：合法，`value = effectiveRankValue(R, level)`，`wildAssignments` 把全部逢人配分配为 `R`。
- 炸弹等级 `bombTierForSize`：4→`FOUR(1)`、5→`FIVE(2)`、6→`SIX(4)`、7→`SEVEN(5)`、8→`EIGHT(6)`，其它为 `NONE`（实际只会有 4~8）`[CardEvaluator.ts: bombTierForSize]`。

#### 2.3.3 天王炸 `jokerBomb`
恰好 4 张、点数种类恰好 2 种、且 `smallJoker×2 && bigJoker×2`；`value = 17`，`bombTier = JOKER(7)`；逢人配不参与（`counts.size !== 2` 直接失败）`[CardEvaluator.ts: evaluateJokerBomb]`。

#### 2.3.4 三带二 `fullHouse`（恰好 5 张）
枚举 `tripleRank ∈ NORMAL_RANKS`（三张不能为王），`pairRank ∈ ['smallJoker','bigJoker', ...NORMAL_RANKS]`，`tripleRank !== pairRank`。约束：
1. `others` 中出现的所有点数必须 ∈ `{tripleRank, pairRank}`；
2. `tripleHave ≤ 3`、`pairHave ≤ 2`；
3. **若 `pairHave === 0` 则要求 `pairRank === level`**（即"纯逢人配凑出的对子"只能按当前级牌成对，避免对子点数任意膨胀）；
4. 若 `pairNeed > 0` 且 `pairRank` 是王 → 跳过（逢人配不能当王）；
5. 必须 `tripleNeed + pairNeed === wilds.length`（逢人配张数被完全用尽，不能多也不能少）。
合法时 `value = effectiveRankValue(tripleRank, level)`、`bombTier = NONE` `[CardEvaluator.ts: evaluateFullHouse]`。

> 实际推论：3 张逢人配 + 一对 99 时，`tripleRank` 可为任意 `NORMAL_RANKS ≠ '9'`（因为 `tripleHave=0, pairHave=2, tripleNeed=3, pairNeed=0`），多解释中按牌力排序取有效点数最大者（级牌 15 的三张）为最强解释。同理 `pairHave=0` 的"全逢人配对子"只在 `pairRank === level` 时成立（如 333 + 两张逢人配 → `333 带 55`，打 5 时）。

#### 2.3.5 顺子 `straight` / 连对 `consecutivePairs` / 钢板 `steelPlate` / 同花顺 `straightFlush`（`buildSequenceHands`）
统一规则：
- `others` 中出现王 → 直接 `[]`（连续牌型不含王）；
- 张数必须严格等于 `windowLength × copiesPerRank`：顺子 5 张（窗口长 5、每点 1 张）、连对 6 张（窗口长 3、每点 2 张）、钢板 6 张（窗口长 2、每点 3 张）、同花顺 5 张（窗口长 5、每点 1 张）；
- 同花顺额外要求：`others` 的非空花色种类 ≤ 1（全为逢人配时 `flushSuit = hearts`）；缺口处逢人配按 `flushSuit` 补位；
- 枚举窗口起点 `start = 1 … 14 - windowLength + 1`（A 可作 1 或 14；即顺子/同花顺 A2345 ~ 10JQKA、连对 AA2233 ~ QQKKAA、钢板 AAA222 ~ KKKAAA）；
- 对每张非逢人配牌：其可占序列位置为 `A: [1,14]`，其余 `[自然值]`，过滤到窗口 `[start, end]` 内必须**恰好 1 个**位置（否则该窗口不合法）；同位置计数不得超过 `copiesPerRank`；
- 按窗口计算各位置缺口 `deficit`，要求 `总缺口 === wilds.length`（逢人配必须恰好补满，不多不少）；
- 合法时：`value = end`（序列最大牌的自然序列位置；A 作 14 时为 14），`mainRank = seqValueToRank(end)`（1/14 都记为 `A`），`bombTier = NONE`（同花顺为 `STRAIGHT_FLUSH(3)`）`[CardEvaluator.ts: buildSequenceHands]`。

### 2.4 牌力排序与大小比较矩阵

#### 2.4.1 多重解释排序（`compareEvaluatedStrength`，用于 `evaluateAll` 排序）
1. `bombTier` 降序；
2. `value` 降序；
3. `PATTERN_KIND_RANK` 降序：`single 0 < pair 1 < triple 2 < fullHouse 3 < straight 4 < consecutivePairs 5 < steelPlate 6 < bomb 7 < straightFlush 8 < jokerBomb 9`。
（仅在前两项完全相同时兜底）`[CardEvaluator.ts: compareEvaluatedStrength / PATTERN_KIND_RANK]`。

#### 2.4.2 两手牌比较（`compareHands`）
- `a.bombTier !== b.bombTier` → 比较 `bombTier`（**任何更高等级炸弹可压低等级炸弹与非炸弹**）；
- 双方 `bombTier > 0` 且同级 → 比较 `value`（相等返回 0）；
- 双方均非炸弹：`kind` 或 `length` 不同 → 返回 `null`（不可比较）；否则比较 `value`。
`canBeat(candidate, previous)` 等价 `compareHands(candidate, previous) === 1` `[CardEvaluator.ts: compareHands / canBeat]`。

#### 2.4.3 实际大小矩阵（当前实现）

| 维度 | 实际规则 | 出处 |
| --- | --- | --- |
| 炸弹等级 | `NONE(0) < 4张炸(1) < 5张炸(2) < 同花顺(3) < 6张炸(4) < 7张炸(5) < 8张炸(6) < 天王炸(7)` | `[types.ts: BOMB_TIER]` |
| 炸弹同级点数 | 普通炸弹比较 `effectiveRankValue`（级牌=15 > A=14 > … > 2）；同花顺比较序列 `value`（5~14，10JQKA 最大 14） | `[CardEvaluator.ts: compareHands]`、`[CardEvaluator.ts: buildSameRankHand]`、`[CardEvaluator.ts: buildSequenceHands]` |
| 单张 | 按 `effectiveRankValue`：小王 16 / 大王 17 / 级牌 15 / A 14 / … / 2 | `[CardEvaluator.ts: evaluateSingle]` |
| 对子 / 三张 / 三带二 | 按 `effectiveRankValue`（三带二取三张点数）；对子/三张/炸弹中的级牌按 15 计 | `[CardEvaluator.ts: buildSameRankHand]`、`[CardEvaluator.ts: evaluateFullHouse]` |
| 顺子 / 连对 / 钢板 / 同花顺 | 按序列最大牌自然位置 `end` 比较（A2345→5、10JQKA→14、AA2233→3、KKKAAA→14）；**级牌在连续牌型中按自然点数** | `[CardEvaluator.ts: buildSequenceHands]` |
| 跟牌兼容性 | 非炸弹必须同 `kind` 且同 `length` 才能比较；炸弹可压任何非炸弹 | `[CardEvaluator.ts: compareHands]` |

> 注意：`value` 相同的非炸弹且同 kind 同 length 视为相等（返回 0，不算压过）`[CardEvaluator.ts: compareHands]`。

### 2.5 引擎层"取哪种解释"的约定（与 AI/提示共用）

- 领出：`GameRound.resolvePlay` 未指定 `kind` 时取 `evaluateAll(...)[0]`（最强解释）`[GameRound.ts: resolvePlay]`。
- 跟牌：取 `winners[winners.length - 1]`，即**能压过桌面牌的最弱解释**（例如可当三带二也可当炸弹的牌，不会不必要地当炸弹打出）`[GameRound.ts: resolvePlay]`。
- 指定 `kind`：`evaluateAs(picked, level, kind)`，失败即非法；满足后仍需 `canBeat` 桌面牌 `[GameRound.ts: resolvePlay]`。
- `HintEngine`、`SmartHint`、`SmartSelect` 与引擎保持同一取法约定 `[HintEngine.ts: collectHintPlays]`、`[SmartHint.ts: findSmartHintPlays]`。

---
## 3. 单局状态机、双队升级与提前终局（GameRound）

### 3.1 构造与初始化
- `new GameRound({ level, roundNumber?, hands, firstLead, teamLevels? })`：校验四家手牌必须存在（缺失抛错）、所有 `card.id` 全局不重复（重复抛错）；每家用 `Deck.sortHand(cards, level)` 重新排序后存入内部数组；`teamLevels` 缺省为 `{ northSouth: level, eastWest: level }`；当前行动者 `turn = firstLead` `[GameRound.ts: constructor]`。

### 3.2 出牌校验 `resolvePlay`（`validatePlay` 与 `play` 共用）
校验顺序（任一步失败返回对应 `IllegalMoveReason` 与 message）`[GameRound.ts: resolvePlay / checkTurn / pickFromHand]`：
1. `checkTurn`：`roundResult` 已存在 → `roundFinished`；该座位已在 `finished` → `playerFinished`；`seat !== turn` → `notYourTurn`；
2. `cards.length === 0` → `emptyPlay`；
3. `pickFromHand`：按 `card.id` 从手牌取真实牌，出现重复 id 或不在手牌 → `cardsNotInHand`；
4. 若传入 `options.kind`：`evaluateAs(picked, level, kind)`，无该解释 → `invalidPattern`；若桌面有牌且 `!canBeat(forced, lastPlay)` → `cannotBeat`；否则返回 `{ ok: true, hand: forced }`；
5. 未指定 `kind`：`evaluateAll(picked, level)` 为空 → `invalidPattern`；
   - 领出（`lastPlay === null`）→ 取 `interpretations[0]`（最强解释）；
   - 跟牌 → `winners = interpretations.filter(h => canBeat(h, lastPlay))`，为空 → `cannotBeat`，否则取 `winners[winners.length - 1]`（能压过的最弱解释）。

### 3.3 出牌/Pass/接风/牌墩流转
- `play(seat, cards, options?)`：先 `resolvePlay`，失败抛 `IllegalMoveError`；从手牌按 id 移除牌；记录 `lastPlay = hand`、`lastPlayer = seat`、`passes = 0`；写入 `play` 事件（`leading = 出牌前 lastPlay === null`，`remaining`）；若该玩家手牌为 0：压入 `finished`、写入 `finish` 事件（`position = finished.length`）、调用 `checkRoundEnd()`；**若本局因此结束立即 `return`（不再推进 turn）**；否则 `turn = nextActiveSeat(seat)` `[GameRound.ts: play / nextActiveSeat]`。
- `pass(seat)`：仅 `lastPlay !== null` 允许（领出 Pass 抛 `mustLead`）；`passes += 1` 并写入 `pass` 事件；令 `activeCount = 4 - finished.length`、`trickWinner = lastPlayer`、`winnerFinished = finished.includes(trickWinner)`：
  - `passesNeeded = winnerFinished ? activeCount : activeCount - 1`；
  - 若 `passes >= passesNeeded`：本墩结束：
    - `winnerFinished` 时：若对家尚未出完 → `leader = 对家` 且 `jiefeng = true`；否则（理论上不会发生）`leader = nextActiveSeat(trickWinner)`、`jiefeng = false`；
    - 否则 `leader = trickWinner`；
    - 清空 `lastPlay/lastPlayer/passes`，`turn = leader`，写入 `trickEnd` 事件；
  - 否则 `turn = nextActiveSeat(seat)` `[GameRound.ts: pass]`。
- `nextActiveSeat(from)`：从 `nextSeat(from)` 起循环跳过 `finished` 中的座位 `[GameRound.ts: nextActiveSeat]`。

### 3.4 名次、提前终局与升级
`checkRoundEnd` 在每次有人出完牌后被调用 `[GameRound.ts: checkRoundEnd / finishRound]`：
- 当 `finished.length === 2`：若 `teamOf(first) === teamOf(second)`（双下）→ 立即 `finishRound()`；否则继续到第 3 人出完；
- 当 `finished.length >= 3` → 立即 `finishRound()`（剩余唯一未出完者为末游）。

`finishRound` 生成 `RoundResult`：
- `first = order[0]`、`second = order[1]`、`winningTeam = teamOf(first)`；
- **双下**（`order.length === 2`）：`isDoubleDown = true`、`upgrade = 3`、`third = null`、`fourth = null`、`lastPlace = 所有不属于 winningTeam 的座位（按 SEATS 顺序，共 2 人）`；
- **非双下**（`order.length === 3`）：`third = order[2]`、`fourth = SEATS 中唯一不在 order 的座位`、`upgrade = teamOf(third) === winningTeam ? 2 : 1`（一三名升 2、一四名升 1）、`lastPlace = [fourth]`；
- `tributeModeForNextRound = isDoubleDown ? 'double' : 'single'`；
- `finishingOrder = order`（双下 2 人、其余 3 人）`[GameRound.ts: finishRound]`。

`advanceLevel(level, upgrade)`：`index = NORMAL_RANKS.indexOf(level)`；`targetIndex = index + upgrade`；若 `targetIndex >= 13`（越过 A）→ `{ level: 'A', passedA: true }`；否则 `{ level: NORMAL_RANKS[targetIndex], passedA: false }` `[GameRound.ts: advanceLevel]`。

`advanceTeamLevels(teamLevels, winningTeam, upgrade)`：**只推进胜方自己的级数**（败方保持不变）；返回 `{ teamLevels: 新双队级数, activeLevel: 胜方升级后的级数, passedA }`；`applyRoundResultToLevels` 只是其薄封装 `[GameRound.ts: advanceTeamLevels / applyRoundResultToLevels]`。
- 结算时 `winnerLevelBefore = 胜方本局前级数`，`nextLevel = activeLevel`，`teamLevelsAfter = 新双队级数`，`passedA` 来自 `advanceLevel` `[GameRound.ts: finishRound]`。
- **运行时没有"打过 A 即整场结束"的判断**：`passedA` 只用于结算面板文案与 `advanceLevel` 把级数钳在 `'A'`，下一局仍可继续打 `'A'` `[App.tsx: ResultOverlay / handleNextRound]`、`[GameRound.ts: advanceLevel]`。

### 3.5 事件日志与展示
- `RoundEvent` 类型：`play`（含 `cards/hand/remaining/leading`）、`pass`、`trickEnd`（`winner/leader/jiefeng`）、`finish`（`position`）、`roundEnd`（`result`）`[GameRound.ts: RoundEvent]`。
- `describeHand` 生成可读牌型名（"单张 7""三带二 带 7""5 张炸 9""同花顺 顶 9"等）`[GameRound.ts: describeHand]`；`formatRoundEvent / renderRoundLog` 用于测试/调试输出 `[GameRound.ts: formatRoundEvent / renderRoundLog]`。
- App 不直接使用 `formatRoundEvent`，而是消费 `events` 增量更新 `activities/banner/result` `[App.tsx: advanceState]`。

### 3.6 首局明牌与续局领出人
- `dealCards(level, rng)`：洗牌后 `markedIndex = min(107, floor(rng()*108))` 选明牌，返回 `markedCard` 与持有者 `markedCardOwner`；牌按 `index % 4` 轮流发给 `SEATS`（北→东→南→西）；发完对每家 `sortHand` `[Deck.ts: dealCards]`。
- App 首局：`firstLead = deal.markedCardOwner`，直接用 `GameRound` 开局 `[App.tsx: startFirstRound]`。
- `determineFirstLead({...})`（**运行时未被 App 调用，仅导出与测试/一致性校验使用**）：首局返回 `markedCardOwner`；续局无进贡或 `tribute.resisted` → `previousResult.first`；单贡 → 进贡者（必须 ∈ `lastPlace`）；双贡 → 比较两条 `offerings` 的 `effectiveRankValue(card.rank, level)`，大者先出，相等 → `nextSeat(previousResult.first)` `[GameRound.ts: determineFirstLead]`。
- `selectTributeCard(hand, level)`：跳过逢人配，取 `effectiveRankValue` 最大的一张；全为逢人配返回 `null` `[GameRound.ts: selectTributeCard]`（被 TributeManager 使用）。
- 运行时的续局首出人由 `TributeManager.beginTribute` 计算的 `context.firstLead` 提供，并由 `completeTribute` 透传 `settlement.firstLead`（与 `determineFirstLead` 在上述分支上保持一致）`[TributeManager.ts: beginTribute / completeTribute]`。

### 3.7 手牌基础排序 `sortHand`（用于发牌/GameRound 初始手牌顺序）
分组优先级（升序）：`逢人配 0 → 其他级牌 1 → 大王 2 → 小王 3 → 其余 4 + (14 - 自然值)`（即 A 在前、2 在后）；同组按花色 `♠ > ♥ > ♣ > ♦ > 无花色`，最后按 `id` 字符串升序 `[Deck.ts: cardGroupPriority / sortHand]`。
> App 的「理牌·按大小」模式不使用该函数，而使用 `sortHandByNatural`（大王 17、小王 16、其余按 `naturalValue`，级牌/逢人配也按自然点数）`[App.tsx: sortHandByNatural]`。

---
## 4. 进贡 / 还贡与人类交互状态机（TributeManager / TributeFlow）

### 4.1 抗贡判定
`canResistTribute(previousResult, hands)`：统计 `previousResult.lastPlace` 所有座位手中的 `bigJoker` 张数之和，`>= 2` 即抗贡成功（同一人双大王或两人各一张均算）`[TributeManager.ts: canResistTribute]`。

### 4.2 第一阶段 `beginTribute(input)`（只做进贡转移，不改入参）
输入：`previousResult`、`hands`（新一局发好的四家手牌）、`level`；内部复制四家手牌 `[TributeManager.ts: beginTribute]`。

1. `mode = previousResult.tributeModeForNextRound`；`first = previousResult.first`；`second = previousResult.second`；`givers = [...previousResult.lastPlace]`。
2. 若 `canResistTribute` → 返回 `{ resisted: true, firstLead: first, returnSeats: [], tributeExchanges: [], hands(原样复制) }`。
3. **单贡**（要求 `givers.length === 1`，否则抛错）：
   - `tributeCard = selectTributeCard(givers[0] 手牌, level)`（除逢人配外有效点数最大的一张；全逢人配抛错）；
   - 从末游移除 → 加入头游；
   - 返回 `firstLead: giver`、`returnSeats: [first]`、`tributeExchanges: [{ kind:'tribute', from:giver, to:first, card }]`。
4. **双贡**（要求 `givers.length === 2`，否则抛错）：
   - 两人各取 `selectTributeCard` 得 `cardA/cardB`；比较 `effectiveRankValue(cardA) / (cardB)`；
   - **大牌进贡者 `bigGiver` 判定**：值不等取较大者；值相等时若 `givers` 中有人等于 `nextSeat(first)` → 该人为 `bigGiver`，否则回退为 `giverA`（`givers[0]`）；`smallGiver` 为另一人；
   - 大牌进给 `first`（头游），小牌进给 `second`（二游）；
   - 返回 `firstLead: bigGiver`、`returnSeats: [first, second]`、两条 `tributeExchanges`（顺序：先大牌→头游，后小牌→二游）、`bigGiver/smallGiver` 字段 `[TributeManager.ts: beginTribute]`。

### 4.3 还贡牌池与合法性
- `isReturnableCard(card, level)`：非王（`rank` 非王且 `suit !== null`）、非逢人配、且 `naturalValue(card.rank) <= 10` `[TributeManager.ts: isReturnableCard]`。
  > 注意：判定用的是**自然点数**而不是有效点数，因此"非红桃的当前级牌"（如打 5 时的 ♠5）在自然值 ≤10 时属于合法还贡牌，尽管其有效点数为 15。
- `returnableCards(hand, level)`：先取所有 `isReturnableCard` 的牌；若为空（极端情况全手 >10 或仅逢人配）则降级：`nonWild = 非逢人配`，`pool = nonWild.length > 0 ? nonWild : [...hand]`，取 `pool` 中 `effectiveRankValue` 最小者（可能多张同值）`[TributeManager.ts: returnableCards]`。

### 4.4 默认策略（初级 AI 与未注入策略时生效）
- `defaultChooseReturnCard(hand, level)`：候选池规则与 `returnableCards` 同源（合法 ≤10 优先，否则非逢人配，否则全手）；按 `effectiveRankValue` 升序、`id` 升序取第一张 `[TributeManager.ts: defaultChooseReturnCard]`。
- `defaultChoosePriorityCard(options, level)`：按 `effectiveRankValue` 降序、`id` 升序取第一张（即点数更大的还牌）`[TributeManager.ts: defaultChoosePriorityCard]`。

### 4.5 可注入策略接口 `TributeChoiceStrategies`
```
chooseReturnCard?: (hand, level) => Card | null
choosePriorityCard?: (options, level, hand?) => Card   // hand = 进贡大牌者当前手牌（已扣进贡牌、尚未收入还牌）
```
`[TributeManager.ts: TributeChoiceStrategies]`

### 4.6 预览 `previewReturnCards(context, strategy)`
不修改状态：遍历 `context.returnSeats`，用 `strategy.chooseReturnCard ?? defaultChooseReturnCard` 求每人的还贡牌（跳过返回 null 的座位）`[TributeManager.ts: previewReturnCards]`（供人类「双贡优先挑选」前预先生成两位赢家的还牌）。

### 4.7 完成结算 `completeTribute(context, choices, strategy)`
`[TributeManager.ts: completeTribute]`：
1. 复制 `context.hands`（不修改入参）。
2. `context.resisted` → 直接返回抗贡结算（`exchanges: []`、`firstLead: context.firstLead`、`summary` 含抗贡文案）。
3. `resolveReturn(seat)`：若 `choices.returnCards[seat]` 显式指定：必须在该座位手牌中（否则抛"手中没有"），且必须 ∈ `returnableCards(hand, level)`（否则抛"不符合还贡规则"）；未指定则调用 `chooseReturnCard(hand, level)`（无牌抛错，不在手牌抛错）。
4. **单贡**：`giver = givers[0]`；`returnCard = resolveReturn(first)`；从 `first` 取出 → 给 `giver`；`exchanges = [tribute, return]`；`tributeInfo.offerings = [{ from: giver, card: tributeCard }]`；`summary` 文案含"单贡/还贡/进贡者获得首圈出牌权"。
5. **双贡**：`returnByFirst = resolveReturn(first)`、`returnBySecond = resolveReturn(second)`，先从两位赢家手牌各自取出；`priorityPool = [returnByFirst, returnBySecond]`；
   - 若 `choices.priorityCard` 显式指定：必须在 `priorityPool` 中（否则抛错）；
   - 否则 `choosePriorityCard(priorityPool, level, hands[bigGiver])`（第三参为进贡大牌者当前手牌），并校验结果在池中；
   - 归属：`preferred` 给进贡大牌者 `bigGiver`，剩余 `leftover` 给进贡小牌者 `smallGiver`；
   - `exchanges` 顺序固定为：`[大贡→头游, 小贡→二游, 还贡→bigGiver, 还贡→smallGiver]`；`firstLead = context.firstLead`（= bigGiver）；`summary` 含双贡/还贡/优先选择权说明 `[TributeManager.ts: completeTribute]`。
6. `settleTribute(input)` = `completeTribute(beginTribute(input), {}, input.strategy ?? {})` 一步式结算 `[TributeManager.ts: settleTribute]`。

### 4.8 人类交互状态机 `TributeFlow`
接口：`TributeFlowState` 字段 `roundNumber/level/humanSeat/context/stage/settlement/options/optionSources/aiReturns/strategy/selectedId` `[TributeFlow.ts: TributeFlowState]`。

`createTributeFlow(init)`（`init = { previousResult, hands, level, roundNumber, humanSeat, strategy? }`）`[TributeFlow.ts: createTributeFlow]`：
1. `context = beginTribute({ previousResult, hands, level })`；`base` 记录 `strategy` 等；
2. `context.resisted` → `completeTribute(context, {}, strategy)` 直接进入 `summary`；
3. **人类需要还贡**（`context.returnSeats.includes(humanSeat)`）→ `stage: 'return'`，`options = returnableCards(context.hands[humanSeat], level)`；
4. **人类是双贡进贡大牌者**（`context.mode === 'double' && context.bigGiver === humanSeat`）→ `aiReturns = previewReturnCards(context, strategy)`；按 `context.returnSeats` 顺序收集非空还牌与对应来源座位，`stage: 'priority'`，`options/optionSources/aiReturns` 入状态；
5. 其余全 AI 情况 → `completeTribute(context, {}, strategy)` 进入 `summary`。

> 人类不可能既是收贡方又是进贡方，因此每局至多一次人类决策 `[TributeFlow.ts: 文件头注释]`。

- `selectTributeFlowCard(flow, cardId)`：`summary` 或无此候选直接返回原状态；否则设置 `selectedId` `[TributeFlow.ts: selectTributeFlowCard]`。
- `confirmTributeFlow(flow, strategy?)`：未选择 → 原样返回；构造 `choices`：
  - `return` 阶段：`{ returnCards: { [humanSeat]: selected } }`；
  - `priority` 阶段：`{ returnCards: flow.aiReturns, priorityCard: selected }`；
  - 结算策略：`strategy ?? flow.strategy`（**未显式传入时沿用创建流程时注入的 AI 策略**）；返回 `stage: 'summary'` 的新状态并清空 options/selectedId `[TributeFlow.ts: confirmTributeFlow]`。
- 辅助：`incomingTributeOf(flow)` 找 `kind === 'tribute' && to === humanSeat` 的记录；`describeExchanges(settlement)` 生成"N → N（进贡/还贡）牌"的文本行 `[TributeFlow.ts: incomingTributeOf / describeExchanges]`。

### 4.9 与 App 的接线（运行时策略）
- `App.handleNextRound`：`nextLevel = previous.nextLevel`；`pendingTeamLevelsRef = previous.teamLevelsAfter`；重新 `dealCards(nextLevel, Math.random)`；调用 `createTributeFlow({ previousResult, hands: deal.hands, level: nextLevel, roundNumber, humanSeat: 'south', strategy })`；
  - `strategy` 仅在**当前难度 ≠ 'novice'** 时注入 `{ chooseReturnCard: chooseSmartReturnCard, choosePriorityCard: chooseSmartPriorityCard }`；初级 AI 不注入（走默认策略）`[App.tsx: handleNextRound]`。
- `nextFlow.stage === 'summary'` → 直接 `beginCeremony(nextFlow)`；否则 `setFlow(nextFlow)` 等待人类选牌 `[App.tsx: handleNextRound]`。
- 人类确认后 `handleTributeConfirm` 调 `confirmTributeFlow(flow)`（不传 strategy，因此沿用 `flow.strategy`），若进入 `summary` → `beginCeremony(next)` `[App.tsx: handleTributeConfirm]`。
- `beginCeremony(flowState)`：`settlement` 为空 → `setFlow(flowState)` 兜底；否则用 `settlement.hands / settlement.firstLead / flowState.level / roundNumber` 构造新 `GameRound`（`teamLevels = pendingTeamLevelsRef.current ?? { 两队均为 flowState.level }`），清空 flow/selected/lockedGroups/toast/hintNote，设置 `ceremony`（交接牌面展示数据）并 `commit(next)`，播放 `play` 音效 `[App.tsx: beginCeremony]`。
- 交接展示停留 `CEREMONY_MS = 2800ms` 后自动 `setCeremony(null)`；期间可点【立即开始】`handleSkipShowcase` 提前跳过 `[App.tsx: CEREMONY_MS / useEffect(ceremony) / handleSkipShowcase]`。

---
## 5. 理牌算法（HandDecomposer / PatternSorter）

### 5.1 `PatternSorter` 到底管什么（与 `HandDecomposer` 的职责边界）

| 能力 | 实际状态 | 说明与出处 |
| --- | --- | --- |
| `sortHandByPattern(cards, level)` | **存在但运行时未被 UI 调用**（仅单测引用） | 自带一套贪心提取（逢人配置顶单独成组 → 天王炸 → 同花顺 → 炸弹 → 钢板 → 三连对 → 顺子 → 三张/对子/单张），且**完全不使用逢人配参与组合** `[PatternSorter.ts: sortHandByPattern]` |
| `decompositionToGroups(decomposition, level)` | **UI 智能理牌实际使用的唯一转换器** | 把 `HandDecomposer` 产出的 `HandDecomposition.groups` 做展示排序（`GROUP_PRIORITY`：天王炸0 → 同花顺1 → 炸弹2 → 钢板3 → 三连对4 → 顺子5 → 三带二6 → 三张7 → 对子8 → 单张9；同级按 `value` 降序、组张数升序），组内用 `sortForDisplay`（有效点数降序 → 花色 ♠♥♣♦/无花色 → id 升序），返回 `{ label, kind, cards, isBomb }[]` `[PatternSorter.ts: decompositionToGroups / sortForDisplay]` |
| `groupCardsKey(cards)` | 锁定组标识 | 组内 `card.id` 排序后 `|` 拼接；只关心"哪些牌成一组"，与顺序无关 `[PatternSorter.ts: groupCardsKey]` |
| `patternGroupLabel(kind, length)` | 标签生成 | 天王炸/同花顺/`${length}炸`/钢板/三连对/顺子/三带二/三张/对子/单张 `[HandDecomposer.ts: patternGroupLabel]` |

**结论**：算法全部在 `HandDecomposer`；`PatternSorter` 负责"分组展示排序 + 组内排序 + 锁定键"，不产生拆牌决策。

### 5.2 `HandDecomposer` 通用管线与评分函数

#### 5.2.1 内部工作状态 `BuildState`
`{ level, byRank(Map<NormalRank, Card[]>), wilds, smallJokers, bigJokers, groups }`；`createState` 把逢人配、大小王从 `byRank` 中分离 `[HandDecomposer.ts: createState]`。

#### 5.2.2 评分对象 `DecompScore`
每次计算 `scoreWorkingGroups(groups, remainingWilds, level)`：
- `wildsWasted` = 各组 `wastedWilds` 之和；其中 `wastedWildsOf(kind, value, wildsUsed)`：仅当 `kind ∈ {pair, triple}` 且 `value <= 10` 时把 `wildsUsed` 全部计为浪费，其它情况 0 `[HandDecomposer.ts: wastedWildsOf]`；
- `bombValue` = Σ 炸弹组 `bombTier * 100 + value`（`bombTier > 0` 的组，含同花顺/天王炸）`[HandDecomposer.ts: scoreWorkingGroups]`；
- `handCount = groups.length + remainingWilds`（未用掉的逢人配各自成 1 手）；
- `levelSequencePenalty = levelSequencePenaltyOf(groups, level)`：对 `straight / consecutivePairs / steelPlate` 组中**非逢人配的当前级牌张数** `k`，每组合计 `min(1.6, k * 0.5)` 再求和 `[HandDecomposer.ts: levelSequencePenaltyOf]`；
- `cost = handCount + 1.2 * wildsWasted + levelSequencePenalty`。

`isBetterScore(a, b)`：`cost` 更小 → `bombValue` 更大 → `handCount` 更小 `[HandDecomposer.ts: isBetterScore]`。

`isBetterDecomposition(candidate, current)`（用于多模式择优）：
1. `cost = handCount + 1.2*wildsWasted + levelSequencePenalty` 更小；
2. 否则 `bombValue` 更大；
3. 否则 `handCount` 更小；
4. 否则分组签名（每组 id 排序拼接、组间排序拼接）字典序更小者胜（确定性兜底）`[HandDecomposer.ts: isBetterDecomposition / decompositionSignature]`。

### 5.3 `runMode(hand, level, style, preservedRanks)` 的实际执行顺序
`[HandDecomposer.ts: runMode]`：

1. `state = createState(hand, level)`；`skipRanks = new Set(preservedRanks)`；若 `style.avoidLevelSequences` 则 `skipRanks.add(level)`。
2. **同花顺/天王炸阶段**：
   - `style.straightFlush === 'first'`：`exhaustStraightFlushes(state, skipRanks)`（**始终允许逢人配补缺口**）→ `extractJokerBomb(state)`；
   - 否则（`afterBombs`）：只先 `extractJokerBomb(state)`。
3. **炸弹与连续牌型阶段**：
   - `bombsFirst: true`：`extractNaturalBombs` → 若 `straightFlush !== 'first'` 再 `exhaustStraightFlushes` → `exhaustNaturalSequences(order, skipRanks)`；
   - `bombsFirst: false`：`exhaustNaturalSequences` → `extractNaturalBombs` → 若 `straightFlush !== 'first'` 再 `exhaustStraightFlushes`。
4. 若 `wildSequences`：`exhaustWildSequences(order, skipRanks)`（用逢人配补连续牌型，见 5.3.3）。
5. 若 `refineLeftovers`：`refineLeftoversWithMinimalPlan(state)`（见 5.3.7）。
6. `groupLeftovers(state)`（剩余同点数按张数成炸弹/三张/对子/单张；王各自成对/单）。
7. 若 `fullHouseFirst`：`mergeFullHouses(skipRanks)` → `attachWildsGreedily` → `mergeFullHouses(skipRanks)`；否则：`attachWildsGreedily` → `mergeFullHouses(skipRanks)`。
8. `finalizeWorkingGroups`（用 `evaluateAs(cards, level, kind) ?? evaluate(...)` 校验并回填真实牌型；失败降级为单张）→ `buildDecomposition(working, level, 剩余逢人配数, style.label)`（计算 `handCount/bombValue/wildsWasted/levelSequencePenalty` 与每组展示字段）`[HandDecomposer.ts: finalizeWorkingGroups / buildDecomposition]`。

#### 5.3.1 同花顺提取
- `findStraightFlushCandidates(state, maxWilds, skipRanks)`：遍历 4 花色 × 窗口起点 1~10（A2345~10JQKA）。窗口内某点数取该花色在 `byRank` 中的第一张；缺牌 → `missing += 1`；若找到自然牌但该点数 ∈ `skipRanks` → 整窗口作废（缺口处仍可用逢人配补）；`missing > maxWilds` 作废 `[HandDecomposer.ts: findStraightFlushCandidates]`。
- `extractStraightFlush` 排序：`missing` 升序 → 花色顺序（`SUITS = ['spades','hearts','clubs','diamonds']`）→ `end` 降序；取第一个，按 id 精确移除自然牌，从 `state.wilds` 取前 `missing` 张补入，生成同花顺组 `value = end`、`bombTier = STRAIGHT_FLUSH`、`wildsUsed = missing` `[HandDecomposer.ts: extractStraightFlush]`。
- `exhaustStraightFlushes`：`while (extractStraightFlush(state, true, skipRanks))` 循环至无候选 `[HandDecomposer.ts: exhaustStraightFlushes]`。

#### 5.3.2 炸弹与自然连续牌型
- `extractJokerBomb`：`smallJokers.length >= 2 && bigJokers.length >= 2` 时取 2 小王 + 2 大王成天王炸（`value 17`，`JOKER`），多余王留待后续成对/单 `[HandDecomposer.ts: extractJokerBomb]`。
- `extractNaturalBombs`：按 `NORMAL_RANKS` 顺序（2→A），某点数张数 ≥ 4 时**整组全部取出**（例如 8 张同点数直接 8 炸，不拆）；`bombTierForSize`、`value = effectiveRankValue`；**不理会 `skipRanks`** `[HandDecomposer.ts: extractNaturalBombs]`。
- `extractNaturalSequence(kind, skipRanks)`（不使用逢人配，找到一组即返回 true）：
  - 钢板：`start = 1..13`（最低起点优先），两点数各需 ≥3 张，取各 3 张，`value = start+1`；
  - 三连对：`start = 1..12`，三点数各需 ≥2 张，取各 2 张，`value = start+2`；
  - 顺子：`start = 1..10`，五点数各需 ≥1 张，取各 1 张，`value = start+4`；
  - 窗口任一 rank 在 `skipRanks` 中则跳过该窗口 `[HandDecomposer.ts: extractNaturalSequence]`。
- `exhaustNaturalSequences`：`loop` 中按 `order` 逐个 `extractNaturalSequence`，任一成功则从头再循环，全部失败退出 `[HandDecomposer.ts: exhaustNaturalSequences]`。

#### 5.3.3 逢人配补连续牌型
`findBestWildSequence(state, kind, skipRanks)`：`windowLength`（顺子 5 / 连对 3 / 钢板 2）、`copies`（1/2/3）、`minNaturals`（顺子 3，其余 4）、`maxStart = 15 - windowLength`；对每个起点：窗口内任一 rank ∈ `skipRanks` → 跳过；`have = min(copies, 该点数现有张数)`；`missing = Σ(copies - have)`；`naturals = Σhave`；要求 `missing > 0 && missing <= wilds.length` 且 `naturals >= minNaturals`；仅当 `missing < best.missing`（严格更小）才替换 → 取缺口最少的方案，缺口相同保留起点更小者 `[HandDecomposer.ts: findBestWildSequence]`。

`exhaustWildSequences(state, order, skipRanks)`：`while (wilds.length > 0)`：遍历 `order` 找各类最优方案，取 `missing` 最小者（相同保留 `order` 中更靠前类型）；无方案退出；从各点数取 `picks` 并 `wilds.splice(0, missing)` 组成一组，`value = start + (顺子4/连对2/钢板1)`、`wildsUsed = missing` `[HandDecomposer.ts: exhaustWildSequences]`。

#### 5.3.4 剩余牌分组、三带二合并、逢人配分配
- `groupLeftovers`：按 `NORMAL_RANKS` 顺序，剩余同点数按张数成为 `bomb(≥4) / triple(3) / pair(2) / single(1)`；大小王按 2 张成对、余 1 成单（王不与逢人配组合）`[HandDecomposer.ts: groupLeftovers]`。
- `mergeFullHouses(preserveRanks)`：循环把 `triple`（按 value 升序）+ `pair`（按 value 升序）合成 `fullHouse`，跳过：同一组、同点数、王对子、`preserveRanks` 中的对子点数、以及 `evaluateAs(cards, level, 'fullHouse')` 失败者；合并后 `value/mainRank` 取三张的 `[HandDecomposer.ts: mergeFullHouses]`。
- `upgradeWithWild(group, wild)`：`triple(3张) + wild → bomb(4)`；`bomb(<8张) + wild → 更大炸弹`；`pair → triple`（王对子返回 null）；`single → pair`（王单返回 null）；非上述 kind 返回 null；pair/triple 的 `wastedWilds` 按 `wastedWildsOf` 计算 `[HandDecomposer.ts: upgradeWithWild]`。
- `attachWildsGreedily(state)`：逐个逢人配（`wild = state.wilds[0]`）：枚举所有组的 `upgradeWithWild`，用 `isBetterScore` 选最优升级；同时把"逢人配单独成单张（value = 15、mainRank = level、wildsUsed = 1、wastedWilds = 0）"作为兜底候选一起比较；落选/不升级时逢人配单独成单 `[HandDecomposer.ts: attachWildsGreedily]`。

#### 5.3.5 `refineLeftoversWithMinimalPlan(state)`（炸弹/同花顺优先的二次理牌）
把 `state` 中此刻剩余的所有牌（`byRank` 全部 + `wilds` + `smallJokers` + `bigJokers`）收集为 `rest`；清空这些牌池；调用 `decomposeHand(rest, state.level)`（即经典 4 模式的"手数最少"求解器），把其 `groups` 逐组转回 `WorkingGroup` 追加到 `state.groups`（`mainRank/bombTier/wildsUsed` 原样，`wastedWilds = wastedWildsOf(...)`）`[HandDecomposer.ts: refineLeftoversWithMinimalPlan]`。
> 之后 `groupLeftovers`/`attachWildsGreedily` 因牌池为空而空转，`mergeFullHouses` 仍可能把二次结果里的 `triple + pair` 再合成 `fullHouse`（取决于 `fullHouseFirst` 的调用次序，见 5.3 第 7 步）。

#### 5.3.6 其他辅助
- `highValueCardIds(decomposition)`：收集 `HIGH_VALUE_KINDS = ['bomb','straightFlush','jokerBomb','steelPlate','consecutivePairs','straight']` 各组里的全部牌 id（智能提示/智能选牌保护用）`[HandDecomposer.ts: HIGH_VALUE_KINDS / highValueCardIds]`。
- `preservedControlRanks(hand, level, playedCards)`：用 `computeRemainingCards(playedCards, hand, level)` 找 `remaining === 0` 且自己持有、非王的点数集合（残局断张控制牌）`[HandDecomposer.ts: preservedControlRanks]`。

### 5.4 AI 评估用拆牌：`decomposeHand(hand, level)`
仅使用 `AI_PLAN_STYLES` 4 套样式，逐一 `runMode` 后用 `isBetterDecomposition` 取最优；结果按 `cacheKey = level + '#' + 排序后的 id 列表` 缓存在 `DECOMP_CACHE`（上限 4000，满则 `clear()` 后写入）`[HandDecomposer.ts: decomposeHand / AI_PLAN_STYLES]`：

| 样式 label | straightFlush | bombsFirst | sequenceOrder | wildSequences | fullHouseFirst | avoidLevelSequences |
| --- | --- | --- | --- | --- | --- | --- |
| 手数最少 | first | true | 默认（钢板→三连对→顺子） | true | false | false |
| 顺子/钢板优先 | first | false | 默认 | true | false | true |
| 逢人配留炸弹 | first | true | 默认 | false | false | false |
| 连对/三带二优先 | first | true | 默认 | true | true | false |

> `DEFAULT_SEQUENCE_ORDER = ['steelPlate','consecutivePairs','straight']` `[HandDecomposer.ts: DEFAULT_SEQUENCE_ORDER]`。

### 5.5 界面智能理牌：`decomposeHandVariants(hand, level, maxPlans=3, context?)`
最多 `MAX_PLAN_VARIANTS = 5` 套；结果缓存键含手牌 + 可选残局剩余行（`#dyn:remaining,...`），上限 4000 `[HandDecomposer.ts: decomposeHandVariants / loadVariants / variantsCacheKey]`。

**方案顺序与生成逻辑**（`buildDecompositionVariants`）`[HandDecomposer.ts: buildDecompositionVariants]`：

1. **方案 1「手数最少」**：直接 `decomposeHand(hand, level)`，强制加入（`pushPlan(..., true)`）。
2. 预先计算**方案 3 候选「残局动态推荐」**：`preserved = preservedControlRanks(hand, level, context?.playedCards ?? [])`；对 `DYNAMIC_PLAN_STYLES`（3 套）`runMode(hand, level, style, preserved)` 后按 `compareDecompositions`（即 `isBetterDecomposition`）排序；取第一套与方案 1 签名不同的作为 `dynamicChoice`（若全部相同则取第一套/方案 1）；记下 `dynamicSignature`。
   - `DYNAMIC_PLAN_STYLES`：① `bombsFirst:false`、`sequenceOrder: ['straight','consecutivePairs','steelPlate']`、`wildSequences:true`、`fullHouseFirst:false`、`avoidLevelSequences:true`；② `bombsFirst:true`、默认 order、`wildSequences:true`、`fullHouseFirst:true`、`avoidLevelSequences:true`；③ `bombsFirst:false`、默认 order、`wildSequences:false`、`fullHouseFirst:false`、`avoidLevelSequences:true`。三套都把 `preserved ∪ {level}` 放进 `skipRanks` `[HandDecomposer.ts: DYNAMIC_PLAN_STYLES / runMode]`。
3. **方案 2「炸弹/同花顺最多」**：`BOMB_PLAN_STYLES`（5 套，全部 `refineLeftovers: true`、`bombsFirst: true`；`straightFlush` 取 `first`/`afterBombs`；`sequenceOrder` 取默认或 `[]`；`wildSequences` 4 套 `false`、1 套 `true`）→ 按 `compareBombDecompositions` 排序（炸弹组数降序 → `bombValue` 降序 → `handCount` 升序 → `isBetterDecomposition`）；挑选第一套"签名既不与已用重复、也不等于 `dynamicSignature`"的；否则退而求"不与已用重复"；再否则第一套/方案 1。随后 `pushWithFallback(bombChoice, '炸弹/同花顺最多', minimal, avoidForBomb={dynamicSignature})`：
   - 若 `bombChoice` 签名未与已用/规避签名冲突 → 直接加入；
   - 否则依次尝试 `splitVariant(minimal, 0..3)`，找到签名合法的拆牌备选并以「炸弹/同花顺最多」标签加入；都失败才强制加入 `bombChoice` `[HandDecomposer.ts: pushWithFallback / compareBombDecompositions]`。
4. **方案 3「残局动态推荐」**：若 `dynamicSignature` 未被占用 → 加入；否则尝试 `splitVariant(dynamicChoice, 0..3)` 以「残局动态推荐」标签加入首个签名未占用的拆牌备选；仍不行强制加入 `dynamicChoice`。
5. **方案 4/5**：按顺序遍历 `EXTRA_PLAN_STYLES`（`连对/三带二优先`、`顺子/钢板优先`、`三带二优先`、`逢人配留炸弹`、`顺子优先`、`点数优先`，各带自己的 `bombsFirst/sequenceOrder/wildSequences/fullHouseFirst/avoidLevelSequences` 配置）→ `pushPlan(runMode(...))`（非强制：签名重复则跳过）；若仍不足 `maxPlans`，对 `[...plans]` 逐个生成 `splitVariant(source, 0..3)` 以「拆牌备选」补齐 `[HandDecomposer.ts: EXTRA_PLAN_STYLES / splitVariant]`。

`splitVariant(source, level, variantIndex)`：取 `source.groups` 中张数 ≥2 的组，按"非炸弹优先、张数多优先"排序，取第 `variantIndex % 可拆组数` 个组，把该组内每张牌拆成 `single` 组；其它组原样保留；新方案 `label='拆牌备选'`、`handCount = groups.length`、`bombValue` 重新累计 `[HandDecomposer.ts: splitVariant]`。

`decomposeHandVariants` 输出 `loadVariants(...).slice(0, limit)`，其中 `limit = clamp(floor(maxPlans), 1, 5)`；空手牌返回 `[{ ...EMPTY_DECOMPOSITION, level }]`（label 为空串）`[HandDecomposer.ts: decomposeHandVariants]`。

### 5.6 智能还贡 / 优先挑牌的字典序比较键
- `chooseSmartReturnCard(hand, level)`：候选池 `returnableCards(hand, level)`；对每张候选 `card`：
  - `base = decomposeHand(hand, level)`；`after = decomposeHand(hand 去掉 card, level)`；
  - `group = base.groups` 中包含该牌的组；`breaksStructure = (group 存在 且 (isBomb 或 kind ∈ {straight, consecutivePairs, steelPlate})) ? 1 : 0`；
  - `bombValueLoss = max(0, base.bombValue - after.bombValue)`；
  - `hub = sequenceHubScore(remaining, card.rank)`：还出后剩余手牌里，`own ± 1`、`own ± 2`（`own` = 自然值；`own - d === 1` 时映射为 A=14 查询）存在对应序列点数的命中个数；
  - 比较键（升序，越靠前越优先被还出）：`[breaksStructure, bombValueLoss, after.handCount, hub, effectiveRankValue(card.rank, level)]`，完全相同按 `card.id` 升序 `[HandDecomposer.ts: chooseSmartReturnCard / sequenceHubScore]`。
- `chooseSmartPriorityCard(options, level, hand = [])`：`base = decomposeHand(hand, level)`；对每张候选 `card`：`after = decomposeHand([...hand, card], level)`；比较键（升序）：`[after.handCount - base.handCount, -(after.bombValue - base.bombValue), -effectiveRankValue(card.rank, level)]`，再按 `card.id` 升序；`options` 为空抛错 `[HandDecomposer.ts: chooseSmartPriorityCard]`。

---
## 6. 提示（HintEngine / SmartHint）与智能选牌（SmartSelect）

### 6.1 `HintEngine.collectHintPlays(hand, level, lastPlay)`
1. `profileHand` 把逢人配 / 大小王 / 普通点数分离 `[HintEngine.ts: profileHand]`。
2. `collectCombos(profile)` 枚举"结构上可能的牌组"（按牌 id 集合去重，逢人配统一取 `wilds.slice(0, n)`）`[HintEngine.ts: collectCombos]`：
   - 单张：每张手牌各一个；
   - 对子 `pairParts`：点数有 ≥2 张取 2 张；有 1 张且有 ≥1 逢人配则取"1 张 + 1 逢人配"；≥2 逢人配可成"双双逢人配（级牌对）"；两张小王 / 两张大王各成对子；
   - 三张 `tripleParts`：点数取最多 3 张 + 补足所需逢人配（`wildsUsed <= wilds.length`）；≥3 逢人配可成"级牌三张"；
   - 三带二：所有 `triple × pair`（`triple.rank !== pair.rank`，总逢人配 ≤ 持有数）；
   - 顺子：`start 1..10`，每点数取该点数第一张优先，缺牌用逢人配补（`missing <= wilds.length`）；
   - 连对：`start 1..12`，每点最多取 2 张、缺则补逢人配；
   - 钢板：`start 1..13`，每点最多取 3 张、缺则补逢人配；
   - 普通炸弹：各点数 `size = 4..min(8, 张数 + 逢人配数)` 组合；另 `wilds.length >= 4` 时组合纯逢人配炸弹 `4..min(8, wilds)`；
   - 天王炸：2 小王 + 2 大王；
   - 同花顺：4 花色 × `start 1..10`，同花色自然牌 + 缺牌用逢人配补（缺口优先级：同花色取 `byRank` 中第一张）。
3. 对每个组合用 `evaluateAll` 解释：领出取 `interpretations[0]`；跟牌取 `winners[winners.length - 1]`；无合法解释/压不过则丢弃 `[HintEngine.ts: collectHintPlays]`。
4. 按 `compareHintPlays` 排序：`isBomb` 升序（非炸弹优先）→ `bombTier` 升序 → `value` 升序 → `wildsUsed` 升序 → `length` 升序 → `KIND_ORDER` 升序（single0 pair1 triple2 fullHouse3 straight4 consecutivePairs5 steelPlate6 bomb7 straightFlush8 jokerBomb9）→ 牌 id 拼接字符串升序 `[HintEngine.ts: compareHintPlays / KIND_ORDER]`。
5. `findHintPlays` 在此基础上按 `comboKey = kind|length|bombTier|value` 去重 `[HintEngine.ts: findHintPlays / comboKey]`；`hintPlayKey(play)` 暴露该键。

### 6.2 智能提示 `SmartHint.findSmartHintPlays(hand, level, lastPlay, decomposition?)`
`[SmartHint.ts: findSmartHintPlays]`：
1. `plan = decomposition ?? decomposeHand(hand, level)`（App 传入 `mergedPlan`，含用户锁定组）。
2. `orderedHand = orderFreeCardsFirst(hand, plan)`：把不属于 `highValueCardIds(plan)` 的牌排在前面，保护牌排后面（便于凑出避开高价值组合的等价牌组）`[SmartHint.ts: orderFreeCardsFirst]`。
3. `raw = collectSmartCandidates(hand, orderedHand, level, lastPlay)`：分别对原始顺序与自由牌优先顺序跑 `collectHintPlays`，按 `kind#排序id串` 合并去重 `[SmartHint.ts: collectSmartCandidates]`。
4. 对每个候选计算 `analyzeBreak(cards, plan)` `[SmartHint.ts: analyzeBreak]`：
   - 遍历 `plan.groups`，`overlap = 候选牌与该组共有牌数`；`overlap === 0` 跳过；**恰好完整打出整组**（`overlap === group.cards.length && cards.length === group.cards.length`）不算破坏；
   - 炸弹组（`isBomb || kind ∈ {straightFlush, jokerBomb}`）→ `penalty = max(penalty, 2)`、`hardBreak = true`；
   - 钢板 / 三连对 → `penalty = max(penalty, 1)`、`hardBreak = true`；
   - 顺子 / 三带二 → `penalty = max(penalty, 1)`（不置 hardBreak）；
   - 三张 / 对子 → `penalty = max(penalty, 1)`；单张不产生破坏。
5. **硬性过滤**：先收集 `safeByKind` = 所有"非炸弹且非 hardBreak"候选的 `hand.kind`；然后剔除"`hardBreak` 且其 `kind` 已存在安全方案"的候选（普通炸弹永远保留；非 hardBreak 永远保留）`[SmartHint.ts: findSmartHintPlays]`。
6. 排序：`lastPlay ? compareFollowHints : compareLeadHints` `[SmartHint.ts: compareFollowHints / compareLeadHints]`：
   - 跟牌：`isBomb` 升序 →（都是炸弹时）`bombTier` 升序 → `penalty` 升序 → `wildsUsed` 升序 → `compareTail`（`value` 升序 → `KIND_WEIGHT` 升序 → `length` 升序 → 牌 id 串升序）；
   - 领出：`isBomb` 升序 →（都是炸弹时）`bombTier` 升序 → `penalty` 升序 → 控制牌标记 `value >= 14 ? 1 : 0` 升序（先出非控制牌）→ `wildsUsed` 升序 → `value` 升序 → `KIND_WEIGHT` 升序 → **`length` 降序**（同条件下先出张数多的）→ 牌 id 串升序。
7. 按 `hintPlayKey` 去重（同 `kind|length|bombTier|value` 只留排序最靠前的具体组合）`[SmartHint.ts: findSmartHintPlays]`。
8. `smartHintLabel(play)`：`play.label || patternGroupLabel(...)` `[SmartHint.ts: smartHintLabel]`。

> App 使用：`findSmartHintPlays(latest.round.handOf(HUMAN_SEAT), latest.level, latest.round.lastValidMove, mergedPlan)`，连续点击【提示】按 `hintCursorRef` 取模循环推荐 `[App.tsx: handleHint]`。

### 6.3 智能选牌 `SmartSelect.smartSelectForCard(input)`
输入 `{ hand, level, lastPlay, clickedCardId, decomposition? }`；触发条件（在 App）：`smartSelectOn && selected.size === 0 && latestLastPlay !== null` `[App.tsx: handleToggleCard]`。
算法 `[SmartSelect.ts: smartSelectForCard]`：
1. 找点击牌 `clicked`（不在手牌返回 null）；`plan = decomposition ?? decomposeHand(hand, level)`；`protectedIds = highValueCardIds(plan)`。
2. `orderedHand`：按 `protectedIds.has(id) ? 1 : 0` 升序稳定排序（自由牌在前，保证凑组合优先用非高价值牌）。
3. `candidates = collectHintPlays(orderedHand, level, lastPlay)`；为空返回 null。
4. 过滤"涉及点击牌点数"的候选 `involvesClickedRank`：包含 `clicked.id`，或（点击牌不是逢人配时）包含同点数其它牌。
5. **第一轮**：若桌面是炸弹（`lastPlay.bombTier > NONE`）→ 取涉及点击点数且 `bombTier > NONE` 的候选；否则取涉及点击点数且 `bombTier === NONE && kind === lastPlay.kind && length === lastPlay.length` 的候选。
6. 若第一轮为空且桌面不是炸弹 → **第二轮**：取涉及点击点数且 `bombTier > NONE` 的炸弹候选。
7. 仍为空返回 null（App 回退为普通单张点选）。
8. 候选打分排序键（升序）：`protectedCount`（候选里属于保护牌的张数，越少越好）→ `containsClicked`（包含真正点击的那张优先）→ `wildsUsed` 升序 → `hand.value` 升序 → `hand.length` 升序 → 牌 id 串升序；取第一个返回 `{ cards, hand }`。

---
## 7. AI 决策体系（BasicBot / NoviceAI / MediumAI / ExpertAI / controller / candidates）

### 7.1 观测接口与合规边界
- `AIPlayerObservation`（全部只读、`Object.freeze`）：`level`、`self`、`partner`、`hand`、`handCounts`（四家剩余张数，含自己）、`playedCards`（已打出明牌历史）、`passHistory`（公开 Pass 记录 `{ player, faced, facedBy }`）、`lastPlay`、`lastMoveBy` `[ai/types.ts: AIPlayerObservation]`。
- `buildAIPlayerObservation(round, seat)`：`handCounts` 取 `round.handSizeOf`；`hand = Object.freeze([...round.handOf(seat)])`；`playedCards = playedCardsFromEvents(round.events)`；`passHistory` 由 `collectPassHistory(events)` 重建：遇到 `play` 记录 `lastPlay/lastPlayer`；遇到 `pass` 且 `lastPlay` 非空则记录 `{ player, faced: lastPlay, facedBy: lastPlayer }`；遇到 `trickEnd` 清空 `lastPlay/lastPlayer` `[controller.ts: buildAIPlayerObservation / collectPassHistory]`。
- 所有策略函数签名只接收 `AIPlayerObservation`，不接收 `GameRound` `[ai/types.ts: AIStrategy]`。

### 7.2 控制器 `GuanDanAI` 与 App 调度
- `decideAI(observation, difficulty, expertOptions?)`：`novice → decideNoviceAI`、`medium → decideMediumAI`、`expert → decideExpertAI` `[controller.ts: decideAI]`。
- `tryApplyDecision(round, seat, decision)`：`pass` 仅在 `lastValidMove !== null` 时执行 `round.pass`；`play` 用 `decision.kind ? { kind } : undefined` 走 `validatePlay` 成功才 `round.play` `[controller.ts: tryApplyDecision]`。
- `GuanDanAI.takeTurn(round)`：`currentTurn !== this.seat` 抛错；`observation = observe(round)`；`decision = decideAI(...)`；`tryApplyDecision` 成功直接返回；否则**兜底 1** 用 `decideNoviceAI(observation)` 再试；仍失败则**兜底 2**：桌面有牌 → `round.pass`；无牌 → 按 `effectiveRankValue` 最小的一张 `round.play(seat, [smallest])`（不指定 kind）`[controller.ts: GuanDanAI.takeTurn]`。
- App 中：`agentsRef` 预先为 `north/east/west` 各建一个 `new GuanDanAI(seat, 'medium')`（**不传 `expertOptions`**）；AI 回合由 `useEffect([game, difficulty, ceremony])` 的 `setTimeout(AI_DELAY_MS = 800)` 触发，每次触发前 `agent.setDifficulty(difficulty)`，调用 `agent.takeTurn(latest.round)` 后 `commit(advanceState(latest))`；`game.result` 非空或 `ceremony` 存在或当前轮到南家时不调度 AI；若 `game.result` 非空（含还贡阶段仍是上一局结果）AI 不行动 `[App.tsx: useEffect(AI) / AI_DELAY_MS]`。
- **没有独立的"AI 进贡决策"入口**：AI 的还贡 / 双贡挑牌完全通过 `TributeManager` 注入策略实现（`chooseSmartReturnCard` / `chooseSmartPriorityCard` 或默认策略，见第 4 章）`[App.tsx: handleNextRound]`、`[TributeManager.ts: TributeChoiceStrategies]`。

### 7.3 初级 AI（NoviceAI）＝ 极简 Bot（BasicBot）
`decideNoviceAI(observation)` 直接 `decideBasicBot({ hand, level, lastPlay })` `[NoviceAI.ts: decideNoviceAI]`。`decideBasicBot`：空手牌 → Pass；无 `lastPlay` → `decideLead`；否则 `decideFollow` `[BasicBot.ts: decideBasicBot]`。

#### 7.3.1 候选生成（BasicBot 内部）
- 单张：每张手牌 1 个候选；`wildsUsed = isWildCard ? 1 : 0` `[BasicBot.ts: singleCandidates]`；
- 对子：普通点数有 ≥2 张取 2 张；单张 + 1 逢人配（`wildsUsed=1`）；≥2 逢人配成"级牌对"；对小王 / 对大王 `[BasicBot.ts: pairCandidates]`；
- 三张：点数取最多 3 张 + 补逢人配（`need <= wilds.length`）；不生成"全逢人配三张" `[BasicBot.ts: tripleCandidates]`；
- 三带二：`triple × pair` 组合（`triple.rank !== pair.rank`、`wildsUsed` 总和 ≤ 逢人配数），合并时按 `wildsUsed` 重新分配逢人配 `[BasicBot.ts: fullHouseCandidates / mergeCandidates]`；
- 顺子：`start 1..10`，每点数取第一张、缺牌补逢人配 `[BasicBot.ts: straightCandidates]`；
- 连对：`start 1..12`，每点取最多 2 张、缺则补逢人配 `[BasicBot.ts: consecutivePairsCandidates]`；
- 钢板：`start 1..13`，每点取最多 3 张、缺则补逢人配 `[BasicBot.ts: steelPlateCandidates]`；
- 炸弹 `bombCandidates`：普通点数 `size = 4..min(8, 张数+逢人配数)`（`wildsUsed = size - min(张数, size)`）；同花顺 4 花色 × `start 1..10`（同花色自然牌 + 缺牌逢人配）；天王炸（2 小 + 2 大）`[BasicBot.ts: bombCandidates]`。

#### 7.3.2 领出 `decideLead`
候选 = 所有 `single + pair`；排序：`value` 升序 → `wildsUsed` 升序 → 张数降序（同点数优先出对子）；取第一个；无候选 Pass `[BasicBot.ts: decideLead]`。
> 注意：BasicBot 领出**不会**出三带二 / 顺子 / 连对 / 钢板 / 炸弹。

#### 7.3.3 跟牌 `decideFollow`
1. 桌面是炸弹（`lastPlay.bombTier > NONE`）：`bombs = bombCandidates.filter(bombBeats(lastPlay, bomb))`；`bombBeats` 定义：`bomb.tier > lastPlay.bombTier`，或 `tier` 相等且 `bomb.value > lastPlay.value`；用 `chooseBest` 选一个，无则 Pass `[BasicBot.ts: decideFollow / bombBeats]`。
2. 桌面非炸弹：`sameKind = nonBombCandidatesOfKind(lastPlay.kind).filter(c => c.value > lastPlay.value)`；`chooseBest(sameKind)` 有则出。
3. 否则只考虑"**能一手走完的炸弹**"：`bombCandidates.filter(bomb => bomb.cards.length === hand.length && bombBeats(lastPlay, bomb))`，有则出，否则 Pass `[BasicBot.ts: decideFollow]`。

`chooseBest(candidates, handSize)` 排序：`cards.length === handSize ? 0 : 1` 升序（能一次出完优先）→ `tier` 升序 → `value` 升序 → `wildsUsed` 升序；取第一个 `[BasicBot.ts: chooseBest]`。

---
### 7.4 中级 AI（MediumAI）
入口：`decideMediumAI(observation)`：空手牌 → Pass；无 `lastPlay` → `chooseLead`；否则 `chooseFollow` `[MediumAI.ts: decideMediumAI]`。

#### 7.4.1 共用工具
- `remainingHandCount(hand, cards, level) = decomposeHand(手牌去掉 cards, level).handCount` `[MediumAI.ts: remainingHandCount]`。
- `collectLeadChoices(observation)`：`decomposeHand(observation.hand, level)` 的每个 `group` 映射为 `PlayCandidate`（`kind/length/value/bombTier/wildsUsed/mainRank`），再经 `rankLeadChoices` 排序 `[MediumAI.ts: collectLeadChoices]`。
- `rankLeadChoices` 排序键（升序）：`control = (bombTier > NONE || value >= 14) ? 1 : 0` → `wildsUsed` 升序 → `value` 升序 → `kindWeight`（single 0、pair 1、straight/consecutivePairs/steelPlate/triple 2、fullHouse 3、其它 9）→ **张数降序** `[MediumAI.ts: rankLeadChoices]`。
- `collectFollowChoices(observation)`：桌面为炸弹 → `sameKind: []`、`bombs: bombCandidates.filter(bombBeats(lastPlay))`；桌面非炸弹 → `sameKind = nonBombCandidatesOfKind(lastPlay.kind).filter(c => c.length === lastPlay.length && c.value > lastPlay.value)`、`bombs = bombCandidates.filter(bombBeats)` `[MediumAI.ts: collectFollowChoices]`。
- `structureBreakPenalty(candidate, decomposition)`：对 `decomposeHand` 的每个组算交集张数 `overlap`；`overlap === 0` 跳过；若"候选张数 === 组张数 且 overlap === 组张数"视为完整打出该组，不算破坏；否则：`group.isBomb` → `breaksBomb`；`kind ∈ {straight, consecutivePairs, steelPlate, fullHouse}` → `breaksStructure`；最终返回 `breaksBomb ? 2 : breaksStructure ? 1 : 0` `[MediumAI.ts: structureBreakPenalty]`。
- `findWholeHandFinish(observation)`：`hand.length <= 8` 且 `evaluateAll(hand)` 非空才有候选；若有 `lastPlay` 需存在能压过的解释并取 `winners[winners.length - 1]`（最弱能压），否则取 `interpretations[0]`（最强）；返回 `cards = 整手手牌` 的候选 `[MediumAI.ts: findWholeHandFinish]`。

#### 7.4.2 领出 `chooseLead`
1. 若 `hand.length <= 8` 且 `evaluateAll(hand, level)` 非空 → 直接以 `all[0]`（最强解释）**一次出完整手牌**（带 `kind`）`[MediumAI.ts: chooseLead]`。
2. `choices = collectLeadChoices(observation)`；为空（理论上非空手牌不会）→ 回退 `decideBasicBot({ hand, level, lastPlay: null })`。
3. `nonBomb = choices.filter(bombTier === NONE)`；`pool = nonBomb.length > 0 ? nonBomb : choices`；出 `pool[0]`（即 `rankLeadChoices` 排序第一：优先非控制牌、少用逢人配、点数最小的孤立单/对/组合）`[MediumAI.ts: chooseLead]`。

#### 7.4.3 跟牌 `chooseFollow` 决策树
`[MediumAI.ts: chooseFollow]`:
1. **能一手走完优先**：`finish = findWholeHandFinish(observation)` 非空 → 直接出整手（即使桌面是对家牌也走完）。
2. **不压队友**：`observation.lastMoveBy === observation.partner` → Pass。
3. 计算威胁：`opponents = 非自己、非对家的座位`；`activeOpponents = opponents.filter(handSize > 0)`；`danger5 = 任一 activeOpponent handSize <= 5`；`danger6 = 任一 activeOpponent handSize <= 6`。
4. `decomposition = decomposeHand(hand, level)`；`choices = collectFollowChoices(observation)`（null → Pass）。
5. **同牌型跟牌分支**（`choices.sameKind.length > 0`）：
   - 先为每个候选算 `penalty = structureBreakPenalty(candidate, decomposition)`；
   - **若 `danger5`**（对手 ≤5 张，阻击）：排序 `breaksBomb`（`penalty >= 2`）升序 → `value` **降序**（顶大牌）→ `wildsUsed` 升序 → `penalty` 升序；取 `top`；`finishesSoon = remainingHandCount(hand, top.cards, level) <= 1`；若 `top.penalty < 2 || finishesSoon` → 出 `top`；否则**不返回**，继续往下（落入后续代码块，见下）；
   - **否则（非 danger5）**：排序 `penalty` 升序 → `wildsUsed` 升序 → `value` 升序 → `length` 升序；取 `best`；`breaksBomb = best.penalty >= 2`；`finishesSoon = remainingHandCount(...) <= 1`；若 `!breaksBomb || finishesSoon` → 出 `best`；否则**不返回**，继续往下；
   - **紧随其后的第二段重复评估块**（无论从 danger5 还是非 danger5 落下来都会执行）：再次按"非 danger5 排序键"（`penalty → wildsUsed → value → length`）排序取 `best2`，再次判断 `!breaksBomb || finishesSoon`，满足则出 `best2`；否则才继续进入炸弹分支。
   > 实际效果：danger5 下若首选候选"会拆炸弹且不能很快走完"，会用非 danger5 的口径再选一次（可能选出 `penalty < 2` 的另一候选直接打出）；只有两次都判定会拆炸弹且非冲刺才不跟同牌型。
6. **炸弹分支**（`choices.bombs.length > 0`）：对每个炸弹算 `remaining = remainingHandCount(...)`；排序 `bombTier` 升序 → `value` 升序 → `wildsUsed` 升序 → `remaining` 升序；若 `danger6` → 出排序第一的炸弹；否则若存在 `remaining <= 1` 的"冲刺炸弹" → 出第一个这样的炸弹 `[MediumAI.ts: chooseFollow]`。
7. 其余情况 → **Pass**。

> 阈值汇总：`danger5`（对手 ≤5 张）触发"顶大牌卡死"排序；`danger6`（对手 ≤6 张）才允许用炸弹；`remainingHandCount <= 1` 视为"两手内（含本手）可走完"的冲刺条件 `[MediumAI.ts: chooseFollow]`。

---
### 7.5 高级 AI（ExpertAI）：中级基线 + 记牌器倒推 + Pass 负向推理 + PIMC 推演

#### 7.5.1 入口 `decideExpertAI(observation, options)` 的提前返回（短路）
`[ExpertAI.ts: decideExpertAI]` 按顺序：
1. 空手牌 → `{ type:'pass' }`。
2. 先算 `medium = decideMediumAI(observation)`。
3. **桌面牌属于对家**（`observation.lastPlay && lastMoveBy === partner`）→ 直接返回 `medium`（不做推演）。
4. **中级已能一手走完**（`medium.type === 'play' && medium.cards.length === hand.length`）→ 直接返回 `medium`。
5. **有对手进入"危险区"**（存在非自己、非对家座位，`0 < handCount <= 5`）→ 直接返回 `medium`（沿用中级顶牌卡死逻辑）。
6. 构造 `pimcOptions = buildPimcOptions(observation, medium)`；若 `!shouldRunPimc(observation, pimcOptions)` → 返回 `medium`。
7. 否则进行 PIMC 推演（见 7.5.4 ~ 7.5.7），若推演无有效样本 / 所有替代走法不够显著优于基线 → 返回 `medium`。

**可调参数（`ExpertAIOptions`，App 未传 → 全用默认值）** `[ExpertAI.ts: ExpertAIOptions / decideExpertAI]`：
- `samples`：`clamp(floor(samples ?? 48), 40, 60)`（默认 48 个采样世界，最少 40、最多 60）；
- `timeBudgetMs`：`clamp(timeBudgetMs ?? 120, 20, 250)`（默认 120ms，硬上限 250ms）；
- `switchThreshold`：`clamp(switchThreshold ?? 0.05, 0, 1)`（默认 0.05，即替代走法胜率需高出基线 ≥ 5 个百分点）；
- `usePassInference`：默认 `true`；
- `rng`：默认 `Math.random`。

#### 7.5.2 候选构建 `buildPimcOptions(observation, medium)`
`[ExpertAI.ts: buildPimcOptions / candidateFromDecision]`：
1. 把中级决策 `medium` 还原为候选 `mediumCandidate`（`play` 用 `evaluateAs(kind)` 或 `evaluate` 补全 `kind/length/value/bombTier/mainRank/wildsUsed`；`pass` 记为 `pass` 选项；若 `play` 无法还原 → 直接返回 `[]` 使 PIMC 关闭）。
2. **领出场景**（`!observation.lastPlay`）：在 `collectLeadChoices(observation)` 中依次追加候选，直到 `options.length >= 3` 为止（即最多 3 个选项，含中级基线）。
3. **跟牌场景**：先 `addPass()`（Pass 永远是候选）；`collectFollowChoices(observation)` 为空则返回现有选项；
   - `mediumKey = mediumCandidate 的 candidateKey`（若中级是 Pass 则为空串）；
   - `sameSorted`：`choices.sameKind` 按 `bombTier → wildsUsed → value → length` 升序排序；
   - `alt` = 第一个与中级不同的候选（`options.length < 4` 才加）；
   - `largest` = 反向（从大到小）第一个与中级不同的候选（`options.length < 4` 才加）；
   - `bestBomb` = `choices.bombs` 中按 `bombTier → value → wildsUsed` 升序的第一个（`options.length < 4` 才加）；
   - 最终 `options.slice(0, 4)`（**至多 4 个选项，且 `options[0]` 恒为中级基线**）。
`candidateKey` 定义见 `[candidates.ts: candidateKey]`：`kind|bombTier|排序后的牌id csv`。

#### 7.5.3 PIMC 触发条件 `shouldRunPimc(observation, options)`
`[ExpertAI.ts: shouldRunPimc]`：
- `options.length < 2` → false；
- 计算 `otherActive = 除自己外 handCount > 0 的座位`（**包含对家**）；`minOther = 这些座位手牌数的最小值`（无则 0）；
- 若 `minOther <= 12 || observation.hand.length <= 12` → **true**；
- 否则统计非 null 候选的 `candidate.kind` 去重数 `playKinds.size >= 2` → true，否则 false。

#### 7.5.4 记牌器倒推与采样
- `computeUnknownPool(observation)`：`createDeck()` 过滤掉 `playedCards` 与 `hand` 中已出现的 id → 未知牌池 `[ExpertAI.ts: computeUnknownPool]`。
- **Pass 负向推理约束 `buildPassConstraints(observation)`** `[ExpertAI.ts: buildPassConstraints]`：
  - 遍历 `observation.passHistory`：跳过 `seat === self` 的记录；跳过 `facedBy === null`；**跳过"面对队友出牌（`facedBy === partnerOf(seat)`）"的 Pass**（视为默契让路，不泄露牌力）；
  - 若 `faced.kind === 'single'` → 该座位 `singleThreshold = max(已有值, faced.value)`；
  - 若 `faced.kind === 'pair'` → `pairThreshold = max(已有值, faced.value)`；
  - 其它牌型的 Pass 不产生约束。
- **权重 `weightForConstraint(card, level, constraint)`** `[ExpertAI.ts: weightForConstraint]`：
  - 无约束 → 1；
  - `singleThreshold !== null && effectiveRankValue(card) > singleThreshold` → 权重 `× 0.15`；
  - `pairThreshold !== null && effectiveRankValue(card) > pairThreshold` → 权重 `× 0.35`；
  - 最终 `max(weight, 0.01)`。
- `drawWeightedCard`：无约束或只剩 1 张时按 `rng()` 等概率抽取；否则按权重轮盘赌 `roll = rng() * total` 依序扣减权重取第一个 `roll <= 0` 的牌 `[ExpertAI.ts: drawWeightedCard]`。
- `sampleOpponentHands(observation, pool, rng, usePassInference=true)` `[ExpertAI.ts: sampleOpponentHands]`：
  - `others = 除自己外全部座位`（**包含对家**）；`totalNeeded = Σ handCounts[seat]`；若 `pool.length === 0 && totalNeeded > 0` → 返回 null；
  - 采样顺序 `ordered`：有 Pass 约束的座位优先 → 其次手牌数升序；
  - 逐个座位按其手牌数抽牌（带该座位约束）；若牌池已抽空，则从 `pool` 轮回复制并生成合成 id `${base.id}#sampled-${n}` 补齐；
  - 返回 `Record<Seat, Card[]>`（自己座位为空数组）。

#### 7.5.5 轻量 Rollout 推演规则
`simulateFromCandidate(observation, sample, candidate, level)` `[ExpertAI.ts: simulateFromCandidate]`：
- 复制采样手牌，把 `hands[self]` 替换为 `observation.hand`；`SimState = { hands, profiles:{}, turn: self, lastPlay: observation.lastPlay, lastMoveBy: observation.lastMoveBy, passes: 0 }`（**注意 `passes` 固定从 0 开始**）；
- 若 `candidate === null`（Pass）→ `applyPassToState(state, self)`；否则 `applyPlayToState(...)`（移除牌、更新 `lastPlay/lastMoveBy/passes=0/turn=nextActiveSeat`），若出牌后自己手牌为空 → 立即返回 `{ winnerTeam: teamOf(self), selfRemaining: 0, oppRemaining: ... }`；
- 循环最多 **240 步**：取 `turn`；若该座位手牌空 → 跳到下一个有牌座位；若 `lastPlay === null` → `pickLead(profile, level)` 出牌；否则 `rolloutFollow(state, turn, level)`，返回 null 则 Pass；
- 每次有人出完牌（`state.hands[turn].length === 0`）→ 立即返回 `{ winnerTeam: teamOf(turn), selfRemaining, oppRemaining }`；
- 240 步仍未有人出完 → 兜底：`winnerTeam = selfTeamRemaining <= oppTeamRemaining ? selfTeam : teamOf(partnerOf(self))`（**由于 `teamOf(partnerOf(self)) === selfTeam`，该兜底实际恒判自己队胜**）。

**`pickLead(profile, level)`（推演用领出）** `[ExpertAI.ts: pickLead]`：
- 候选：`byRank` 中张数 `< 4` 的点数各取第一张（张数 ≥4 的炸弹点数跳过，除非后面全是炸弹时的兜底）；小王（value 16）、大王（value 17）、每张逢人配（value = 15）各作为候选；
- 若候选为空（手里只剩 ≥4 张同点数炸弹）：取 value 最小的炸弹，最多 8 张，按 `bomb` 出；没有则出 `hand[0]` 单张；
- 排序：`value` 升序 → `groupSize >= 2` 优先；取第一个 `best`；若 `best.groupSize >= 2 && best.rank 非王 && best.value < 15` → 从该点数取 2 张作为 `pair` 出（**三张会被当对子出**）；否则出 `best.card` 单张。

**`rolloutFollow(state, seat, level)`（推演用跟牌）** `[ExpertAI.ts: rolloutFollow]`：
- 桌面牌属于对家（`lastMoveBy === partnerOf(seat)`）→ 返回 null（Pass）；
- 计算 `danger5 / danger6`：遍历非自己、非对家的座位，有 `0 < 张数 <= 5` → danger5；有 `0 < 张数 <= 6` → danger6；
- 桌面是炸弹：`bombs = bombCandidates.filter(bombBeats)`，按 `bombTier → value → wildsUsed` 升序取第一个；仅当 `danger6 || profile.hand.length <= 7` 才出，否则 Pass；
- 桌面非炸弹：`sameKind = nonBombCandidatesOfKind(lastPlay.kind)`（`length === lastPlay.length && value > lastPlay.value`）；有候选时：`danger5` 下按 `value 降序 → wildsUsed 升序`，否则按 `wildsUsed 升序 → value 升序 → length 升序`，取第一个出；
- 否则考虑炸弹：`bombs` 按 `bombTier → value → wildsUsed` 升序取第一个；仅当 `danger6 || 剩余手牌数 <= 2` 才出，否则 Pass。

**`applyPassToState`** `[ExpertAI.ts: applyPassToState]`：`passes += 1`；`activeCount = 手牌 > 0 的座位数`；`winnerFinished = hands[lastMoveBy].length === 0`；`passesNeeded = winnerFinished ? activeCount : activeCount - 1`；达到则：`winnerFinished` 时 `leader = 对家有牌 ? 对家 : nextActiveSeat(lastMoveBy)`，否则 `leader = lastMoveBy`；清空 `lastPlay/lastMoveBy/passes`、`turn = leader`；未达到则 `turn = nextActiveSeat(seat)`。

#### 7.5.6 payoff 与选择
`[ExpertAI.ts: rolloutPayoff / decideExpertAI]`：
- 单次推演收益：`payoff = (winnerTeam === teamOf(self) ? 10000 : 0) - 10 * selfRemaining + oppRemaining`；其中 `oppRemaining = remainingOfOpponents(state, self)` 实为**除自己以外三家的剩余牌总和（包含对家）`[ExpertAI.ts: remainingOfOpponents]`**；
- 对每个采样世界、每个选项 `i` 推演直至 `nowMs() > deadline`（`timeUp` 只跳出内层，随后外层也 break）；统计 `counts[i]`、`totals[i]`（payoff 累加）、`wins[i]`（自己队胜局数）；
- 若 `counts[0] === 0`（基线没有任何推演）→ 返回 `medium`；
- `baselineWinRate = wins[0] / counts[0]`；在所有 `counts[i] > 0` 的选项中按"胜率更高；胜率相同（容差 1e-9）取 payoff 均值更高"选 `bestIndex`；
- 若 `bestIndex <= 0`（基线或没有任何选项更好）→ 返回 `medium`；
- **保守覆盖**：仅当 `bestWinRate - baselineWinRate >= switchThreshold - 1e-9` 才采用 `pimcOptions[bestIndex].decision`，否则返回 `medium` `[ExpertAI.ts: decideExpertAI]`。

#### 7.5.7 采样循环与预算
`decideExpertAI` 中：`pool = computeUnknownPool(observation)`；循环 `sampleCount` 次调用 `sampleOpponentHands(observation, pool, rng, usePassInference)`，返回 null 即停止；`samples.length === 0` → `medium`；随后对每个 sample 逐选项推演，超过 `budgetMs` 停止；因此实际推演次数受 `40~60` 世界 × 选项数 与 `120ms` 预算共同约束 `[ExpertAI.ts: decideExpertAI]`。

### 7.6 `candidates.ts` 与 BasicBot 候选的差异（中/高级 AI 使用）
- 结构相同的候选枚举：`singleCandidates / pairCandidates / tripleCandidates / fullHouseCandidates / straightCandidates / consecutivePairsCandidates / steelPlateCandidates / bombCandidates`，但每个候选显式带 `kind/length/mainRank/bombTier` `[candidates.ts: 各 *Candidates]`。
- 对子/三张/炸弹的逢人配用法与 BasicBot 基本一致；**三张不生成"全逢人配三张"**；**对子生成"全逢人配级牌对"** `[candidates.ts: pairCandidates / tripleCandidates]`。
- 三带二合并 `mergePairIntoFullHouse`：`cards = 非逢人配牌 + profile.wilds.slice(0, wildsUsed)`，`mainRank = triple.mainRank` `[candidates.ts: mergePairIntoFullHouse]`。
- `bombCandidates`：普通炸弹每个点数 `size = 4..min(8, 张数 + 逢人配数)`；同花顺 4 花色 × `start 1..10`（`value = start+4`、`bombTier = STRAIGHT_FLUSH`、`mainRank = seqRank(start+4)`）；天王炸 `bombTier = JOKER` `[candidates.ts: bombCandidates]`。
- `bombBeats(previous, bomb)` 与 BasicBot 同名函数逻辑一致；`candidateBeats(candidate, previous)`：炸弹 → `bombBeats`；桌面炸弹且候选非炸弹 → false；否则要求 `kind/length` 相同且 `value` 更大 `[candidates.ts: bombBeats / candidateBeats]`。
- `allNonBombCandidates` 汇总七类非炸弹候选（当前未被中/高级 AI 直接调用）`[candidates.ts: allNonBombCandidates]`。

---
## 8. 前端交互链路（App / GameBoard / PlayerHand / TributeDialog / CardCounter）

### 8.1 App 状态与派生数据（`App` 组件）`[App.tsx: App]`
**state**：
- `game: GameState | null`（`{ round, roundNumber, level, teamLevels, activities, banner, result, processedEvents }`），`gameRef` 同步保存最新值；
- `difficulty: AIDifficulty`（默认 `'medium'`）；`agentsRef` 三个 AI（北/东/西，初始 medium）；
- `selected: ReadonlySet<string>`（出牌选中牌 id）；`lockedGroups: readonly HandGroup[]`（被锁定的界面牌组）；
- `sortMode: 'natural' | 'plan'`（默认 `'plan'`）；`planIndex`（默认 0）；`planCount`（默认 3，设置项 1~5）；`smartSelectOn`（默认 true）；
- `toast`、`hintNote`、`flow: TributeFlowState | null`、`ceremony: TributeShowcaseData | null`、`soundOn`（初始 `!isMuted()`）；
- refs：`hintCursorRef`（提示循环游标）、`lastResultRef`（胜利音效去重）、`pendingTeamLevelsRef`（续局下局队伍级数）。

**每帧派生（按出现顺序）**：
1. `round = game.round`；`level = game.level`；`humanTurn = round && !round.isFinished && round.currentTurn === 'south' && ceremony === null`。
2. `tributePending = flow !== null && (flow.stage === 'return' || flow.stage === 'priority')`；
   - `displayLevel = tributePending ? flow.level : level`；
   - `hand = tributePending ? flow.context.hands.south : round.handOf('south')`（还贡/挑牌阶段底部手牌切换到新一局手牌）；
   - `strategyPlayedCards = tributePending ? [] : playedCardsFromEvents(round.events)`；
   - `lastPlay = round.lastValidMove`。
3. `handIds = Set(hand 的 id)`；`activeLockedGroups = lockedGroups.filter(组非空 且 组内所有牌仍在 handIds)`；`lockedCardIds = 这些组的牌 id`；`remainingHand = hand.filter(不在 lockedCardIds)`。
4. `plans = decomposeHandVariants(remainingHand, displayLevel, planCount, { playedCards: strategyPlayedCards })`；`safePlanIndex = min(planIndex, plans.length - 1)`（plans 为空取 0）；`activePlan = sortMode === 'plan' ? plans[safePlanIndex] ?? null : null`。
5. `unlockedGroups = activePlan ? decompositionToGroups(activePlan, displayLevel) : []`；`planGroups = sortMode === 'plan' ? [...activeLockedGroups, ...unlockedGroups] : undefined`（**锁定组固定排最左**）；`lockedGroupKeys = Set(activeLockedGroups.map(groupCardsKey))`；`displayedHand = planGroups ? planGroups.flatMap(g => g.cards) : sortHandByNatural(hand)`。
6. `mergedPlan`：`activePlan` 存在时把 `lockedGroups`（每个经 `lockedGroupToDecomposed` 用 `evaluateAs(cards, level, group.kind) ?? evaluate(...)` 还原为 `DecomposedGroup`）拼到 `activePlan.groups` 前面，`handCount = activePlan.handCount + 锁定组数`，`bombValue` 重算；供智能选牌/智能提示保护锁定牌组 `[App.tsx: mergedPlan / lockedGroupToDecomposed]`。
7. `selectedCards = hand.filter(selected 包含)`；`hintInfo = computeHint(selectedCards, displayLevel, lastPlay, humanTurn)`；`hintText = tributePending ? tributeHintText : hintNote ?? hintInfo.hint`；`hintTone` 同理（tributePending 时已选牌 → 'ok' 否则 'info'；普通时 hintNote 存在 → 'ok'）。
8. 牌桌展示派生：`boardTeamLevels = tributePending && game.result ? game.result.teamLevelsAfter : game.teamLevels`；`boardRoundNumber = tributePending ? flow.roundNumber : game.roundNumber`；`boardActivities = tributePending ? 全 idle : game.activities`；`boardHandCounts = tributePending ? flow.context.hands 各家长度 : round.handSizeOf(...)`；`boardBanner = tributePending ? '第 N 局 · 还贡选牌…/双贡优先挑选…' : game.banner`；`eligibleIds = tributePending && flow.stage === 'return' ? Set(flow.options 的 id) : undefined`；`playerSelectedIds = tributePending ? Set([flow.selectedId]) : selected`；`playerIsMyTurn = tributePending ? flow.stage === 'return' : humanTurn` `[App.tsx: render 派生]`。

`computeHint(selectedCards, level, lastPlay, humanTurn)` `[App.tsx: computeHint]`：
- 未选牌 → `humanTurn ? '点击手牌选中要出的牌（可多选）' : '等待其他玩家行动…'`，`tone:'info', valid:false`；
- `evaluateAll(selectedCards)` 为空 → `'所选的牌不是合法牌型'`，`warn`，false；
- 有 `lastPlay`：`winners = all.filter(canBeat)`；为空 → `${describeHand(all[0])} 大不过桌面上的牌`，`warn`，false；否则 `可出：${describeHand(winners[winners.length - 1])}`，`ok`，true；
- 无 `lastPlay`：`可出：${describeHand(all[0])}`，`ok`，true。

### 8.2 按钮 / 手势 → 函数 → 核心算法 真实调用链

| 触发 | App 函数 | 实际调用链与效果 |
| --- | --- | --- |
| 点击单张手牌（普通状态） | `handleToggleCard(cardId)` | 若 `!humanTurn` 直接返回；已选中 → 仅取消该张；若 `smartSelectOn && selected.size === 0 && latest.round.lastValidMove` → 先调 `smartSelectForCard({ hand: latestHand, level: latestLevel, lastPlay: latestLastMove, clickedCardId, decomposition: mergedPlan })`，返回结果则整组选中并写 `hintNote='智能选牌：…'`；否则回退单张加入 `selected`；均 `playSound('select')` `[App.tsx: handleToggleCard]` |
| 点击牌组标签 | `handleSelectGroup(cards)` | 若该组已全部选中 → 全部取消；否则 `selected = 该组全部 id`（不触发智能选牌）`[App.tsx: handleSelectGroup]` |
| 划牌（拖拽经过多张） | `handleRangeSelect(cardIds, select, baseSelectedIds)` | 以起划前快照为基准，对区间内 id 增/删；`PlayerHand` 只在 `isMyTurn && onRangeSelect` 存在时启用（还贡阶段 `onRangeSelect` 传 undefined 故禁用）`[App.tsx: handleRangeSelect]`、`[PlayerHand.tsx: handlePointerDown]` |
| 点击牌组锁头 | `handleToggleLockGroup(group)` | 用 `groupCardsKey` 判断是否已锁定，锁定则移除、未锁则追加到 `lockedGroups`；锁定组在下一帧被排除出 `remainingHand`，仅对剩余牌重新跑 `decomposeHandVariants` `[App.tsx: handleToggleLockGroup]` |
| 【智能理牌】 | `handleSort()` | 循环：`natural` → `plan(0)` → `plan(1)` … → `plan(n-1)` → `natural`；`planIndex` 改变后下一帧重新取 `plans[safePlanIndex]` 并经 `decompositionToGroups` 更新界面；方案数来自 `plans.length`（受 `planCount` 限制）`[App.tsx: handleSort]`、`[PlayerHand.tsx: onSort 按钮]` |
| 设置：方案上限 | `handlePlanCountChange(next)` | `clamp(1,5)` 写入 `planCount`；`planIndex >= clamped` 时归 0 `[App.tsx: handlePlanCountChange]` |
| 设置：AI 难度 | `setDifficulty` | 仅改 state；下一次 AI 回合 `agent.setDifficulty(difficulty)` 生效；还贡/挑牌策略在**点击「再来一局」时**按当时 `difficulty` 决定是否注入 `[App.tsx: useEffect(AI) / handleNextRound]` |
| 设置：音效 | `handleToggleSound` | `toggleMuted()`（读写 `localStorage['guandan-sound-muted']`），同步 `soundOn` `[App.tsx: handleToggleSound]`、`[sound.ts: toggleMuted]` |
| 设置：智能选牌 | `setSmartSelectOn(v => !v)` | 仅影响 `handleToggleCard` 是否尝试智能选牌 `[App.tsx: handleToggleCard]` |
| 【提示】 | `handleHint()` | 读 `gameRef`，要求轮到人类且未结束；`options = findSmartHintPlays(latest.round.handOf('south'), latest.level, latest.round.lastValidMove, mergedPlan)`；空 → `toast = lastValidMove ? '没有大过桌面的牌' : '没有可出的牌'`；否则用 `hintCursorRef` 取模选第 k 个 → 选中其 `cards`，`hintNote = '提示 k/N：标签（炸弹）'` `[App.tsx: handleHint]` |
| 【出牌】 | `handlePlay()` | `cardsToPlay = hand.filter(selected)`（当前帧手牌）；`latest.round.validatePlay('south', cardsToPlay)` 不合法 → `toast = message`；合法 → `latest.round.play(...)`（返回实际解释，触发 `play/finish/roundEnd` 事件）、按是否炸弹播 `bomb/play` 音效、清空 selected/hintNote、从 `lockedGroups` 剔除与已出牌有交集的组、`commit(advanceState(latest))` `[App.tsx: handlePlay]` |
| 【不出】 | `handlePass()` | 领出时 `lastValidMove === null` → `toast='领出时不能不出，必须出牌'`；否则 `latest.round.pass('south')`、`playSound('pass')`、清空选择、`commit(advanceState(latest))` `[App.tsx: handlePass]` |
| 点击【再来一局】（结算面板） | `handleNextRound()` | 见 4.9：`dealCards(nextLevel)` → `createTributeFlow(..., strategy)` → summary 则 `beginCeremony`，否则 `setFlow` 进入人类还贡/挑牌；同时清空选择/锁定/toast/hintNote、`planIndex=0`、`sortMode='plan'` `[App.tsx: handleNextRound]` |
| 还贡：点下方手牌 | `PlayerHand.onToggleCard = handleTributeHandSelect(cardId)` | 仅 `flow.stage === 'return'` 且 `cardId ∈ flow.options` 才调 `handleTributeSelect(cardId)` → `setFlow(selectTributeFlowCard(prev, cardId))` `[App.tsx: handleTributeHandSelect / handleTributeSelect]` |
| 挑牌：点中央还牌 | `TributeDialog onSelect(cardId)` → `handleTributeSelect(cardId)` | 若 `priority` 阶段且点击的就是已选中的牌 → 直接 `handleTributeConfirm()`（再点一次即确认）；否则 `selectTributeFlowCard` 更新 `selectedId` `[App.tsx: handleTributeSelect]` |
| 【确认还贡】/【优先挑选】 | `handleTributeConfirm()` | `next = confirmTributeFlow(flow)`；`next.stage === 'summary'` → `beginCeremony(next)`（新 `GameRound` + `ceremony` 展示 2800ms）；否则 `setFlow(next)` `[App.tsx: handleTributeConfirm]` |
| 【立即开始】 | `handleSkipShowcase()` | `setCeremony(null)`，立刻进入首轮出牌（`humanTurn`/AI 调度解除） `[App.tsx: handleSkipShowcase]` |
| 【重新开始】 | `handleRestart()` | `startFirstRound(1,'2', INITIAL_TEAM_LEVELS)` 重新发牌；清空 flow/ceremony/selected/lockedGroups/toast/hintNote；`sortMode='plan', planIndex=0` `[App.tsx: handleRestart]` |
| AI 回合 | `useEffect` 定时器 | 见 7.2 `[App.tsx: useEffect(AI)]` |

---
### 8.3 界面组件职责与还贡阶段布局
- `GameBoard` props：`level/teamLevels/roundNumber/currentTurn/lastPlay/lastMoveBy/activities/handCounts/finishedOrder/banner/soundOn/onToggleSound/difficulty/onDifficultyChange/planCount/onPlanCountChange/smartSelect/onToggleSmartSelect/onRestart/showcase/onSkipShowcase/tributePanel/playedCards/myHand/children` `[GameBoard.tsx: GameBoardProps]`。
  - 左上角设置按钮展开 `.settings-panel`：AI 难度下拉（`AI_DIFFICULTIES`：novice/medium/expert，标签 初级/中级/高级）、理牌方案上限下拉（1~5 套）、音效开关、智能选牌开关、重新开始按钮；`settingsOpen` 为组件内部 state（默认关）`[GameBoard.tsx: GameBoard]`。
  - `.table-felt` 内渲染北 / 东 / 西三个 `SeatPanel`（`.seat--active` 由 `currentTurn === seat` 决定，含出牌/不出/思考中提示）与中央 `.table-center`（南北/东西级数徽章、舞台、当前出牌、名次 chips、banner、局数/级牌/逢人配 chips）`[GameBoard.tsx: SeatPanel / GameBoard]`。
  - `.table-center__stage` 内容优先级：`tributePanel`（还贡/挑牌紧凑面板）→ `showcase`（进贡交接展示：逐行 `from ➜ to 进贡/还贡 + 牌` + 本局先出 + 【立即开始】）→ 常规 `.table-check`（桌面最大牌型/等待提示）；`tributePanel` 存在时隐藏"当前出牌"与名次 chips `[GameBoard.tsx: GameBoard]`。
  - 底部 `.hand-dock` 渲染 `children`（即 `PlayerHand`）`[GameBoard.tsx: GameBoard]`。
- `PlayerHand` props：`cards/level/selectedIds/isMyTurn/canPlay/canPass/canHint/hint/hintTone/sortLabel/groups/eligibleIds/lockedGroupKeys/onSelectGroup/onToggleLockGroup/onRangeSelect/onToggleCard/onPlay/onPass/onSort/onHint` `[PlayerHand.tsx: PlayerHandProps]`。
  - 工具条按钮：`提示`（disabled `!canHint`）、`{sortLabel}`（智能理牌，始终可点）、`不出`（disabled `!canPass`）、`出牌`（disabled `!canPlay`）；`sortLabel` 由 App 给出：`理牌 · 按大小` 或 `${activePlan.label || '智能理牌'} ${index+1}/${plans.length}` `[PlayerHand.tsx: PlayerHand]`、`[App.tsx: sortLabel]`。
  - 分组视图：按 `groups` 顺序渲染每组（锁定组在前），组下标签按钮点击 `onSelectGroup`（`disabled={!isMyTurn || !onSelectGroup}`），锁头按钮点击 `onToggleLockGroup`（`aria-pressed`）；无 `groups` 时按 `cards` 平铺 `[PlayerHand.tsx: PlayerHand]`。
  - 牌渲染：`CardComponent`（`size='lg'`，外层 `scale(layout.scale)`）；还贡态下 `eligibleIds` 存在时合规牌加 `card--eligible`（金色发光）且可点，不合规牌加 `card--ineligible`（置灰变暗、不可点、无 `onClick`）`[PlayerHand.tsx: renderCard]`。
  - 拖拽划牌：`onPointerDown` 起点记录 `startIdx/startSelected/baseSelected`，`pointermove` 用 `document.elementFromPoint` + `data-card-index` 定位并调用 `onRangeSelect(区间 id, !startSelected, baseSelected)`；`pointerup` 若移动过则 80ms 内抑制 click；仅当 `isMyTurn && onRangeSelect` 时启用 `[PlayerHand.tsx: handlePointerDown / cardIndexAtPoint]`。
  - 自适应布局：`ResizeObserver` 监听容器宽度 → `computeHandLayout(width-8, cards.length, groupCount, compact ? 66 : undefined)`；`compactViewport` 由 `matchMedia('(max-height: 560px)')` 决定 `[PlayerHand.tsx: useEffect / computeHandLayout]`。
  - `computeHandLayout`：`width = max(120, availableWidth)`；`gap = g>1 ? clamp(round(width*0.015), 6, 18) : 0`；`n <= g` 时按组均分宽度（必要时 gap 降为 4）；否则 `step = floor((width - (g-1)*gap - g*cardWidth) / (n-g))`：`step > PREFERRED_STEP(52)` → 取 52；`step < MIN_STEP(16)` → 先取 16 并按 `(width - (g-1)*gap - (n-g)*16)/g` 重算牌宽，若牌宽 `< 36` 再把 step 收窄为 12 重算，若牌宽 `< 24 && g > 1` 再把 gap 降为 4 重算；最终 `cardWidth = clamp(24, maxWidth)`、`step = clamp(4, cardWidth)`；`makeLayout` 内若总宽仍超容器，则按比例整体缩小并再减宽兜底 `[handLayout.ts: computeHandLayout / makeLayout]`。
- `TributeDialog`：`return` / `priority` 阶段返回紧凑中央面板 `.tribute-center`（不再是全屏遮罩）：
  - return：标题「还贡 · 请选一张牌还出」、已选牌、进贡来源与提示文案、`合法可选 N 张` + `【确认还贡】`（`disabled={!selectedCard}`）`[TributeDialog.tsx: TributeDialog]`；
  - priority：标题「双贡 · 优先挑选还牌」、说明、以 `flow.options` 渲染两张还牌（`card--eligible`、`selected` 高亮、来源 `seatLabel(optionSources[i]) 的还牌`）、`【优先挑选（牌名）】` `[TributeDialog.tsx: TributeDialog]`；
  - `summary`：仍为全屏 `.overlay` 弹窗（标题 抗贡成功/双贡明细/单贡明细 + `settlement.summary` + `describeExchanges` 列表 + 本局先出 + 【开始第 N 局】）`[TributeDialog.tsx: TributeDialog]`。
  - App 渲染方式：`return/priority` 时作为 `GameBoard` 的 `tributePanel` 传入（牌桌中央）；仅 `flow.stage === 'summary'` 时在 App 根部渲染全屏遮罩 `[App.tsx: tributePanel / render]`。
- 结算面板 `ResultOverlay`（`game.result && !flow` 时全屏遮罩）：标题（人类队胜 → 恭喜获胜！否则 惜败一局）、局数/级牌/双下或决出三游说明、名次列表（双下：头游/二游/末游（并列）两人；非双下：头游/二游/三游/末游）、胜方升级（`result.upgrade` 星数、`winnerLevelBefore → nextLevel`）、`passedA ? '成功过 A！' : 下一局全桌主牌：打 X`、`formatLevelStatus(teamLevelsAfter, nextLevel)`、下一局进贡提示（双贡/单贡）、按钮【再来一局】`handleNextRound` 与【重新开始（回到打 2）】`handleRestart` `[App.tsx: ResultOverlay]`。
- 还贡/挑牌阶段的底部手牌：App 在 `tributePending` 时把 `PlayerHand` 的 `level=displayLevel`、`cards=displayedHand`（新牌局手牌按当前 `sortMode/planIndex/锁定组` 实时理牌）、`selectedIds=playerSelectedIds`、`isMyTurn=(stage==='return')`、`canPlay/canPass/canHint=false`、`eligibleIds`（return 阶段为 `flow.options` id 集合）、`onSelectGroup/onRangeSelect=undefined`、`onToggleCard=handleTributeHandSelect`；`onSort/onToggleLockGroup` 保持可用 `[App.tsx: render PlayerHand 属性]`。
- 进贡交接展示 `TributeShowcaseData`：`{ exchanges, resisted, firstLead, roundNumber, summary }`；`beginCeremony` 设置后 `ceremony` 非空期间 `humanTurn` 为 false、AI 调度暂停；2800ms 定时或【立即开始】清空 `[App.tsx: beginCeremony / TributeShowcaseData]`。

### 8.4 记牌器（CardCounter）
- `computeRemainingCards(playedCards, ownHand, level)` `[CardCounter.ts: computeRemainingCards]`：
  - 用 `seenIds` 去重统计 `playedCards + ownHand` 中各点数张数（同 id 只计一次）；
  - 每点数总数 `total = 大小王 2 / 普通点数 8`；`seen = min(total, 计数)`；`remaining = total - seen`；
  - 行顺序：`bigJoker, smallJoker, A, K, Q, …, 2`；`highlighted = 大王/小王/A/K/当前级牌`；
  - App 在 `tributePending` 阶段传 `playedCards=[]`、`myHand=新牌局手牌`（即按新发牌统计），其余阶段传 `playedCardsFromEvents(round.events)` 与实际手牌 `[App.tsx: render GameBoard playedCards/myHand]`。
- `CardCounter` 组件：折叠开关按钮（显示「外面剩 total」）、展开 3 列 × 5 行网格，级牌加「级」标记，`remaining === 0` 行加 `card-counter__item--empty` 样式；初始展开状态由 `matchMedia('(max-height: 560px)')` 决定（矮屏默认折叠）`[CardCounter.tsx: CardCounter / initialOpen]`。

### 8.5 其他
- `CardComponent`：`faceDown` 渲染牌背；`isRed = 大王 或 花色 hearts/diamonds`；逢人配加 `card--wild` 与 `♛` 皇冠；`onClick` 存在时渲染 `<button>` 并加 `card--clickable`，否则 `<div>`；`aria-label` 形如 `♠A` / `♠A（逢人配）` `[CardComponent.tsx: CardComponent]`。
- 音效 `playSound(kind)`：`isMuted()` 或非浏览器环境（无 `window`/`AudioContext`）直接跳过；`select/play/pass/bomb/win` 分别用三角波/低频噪声+正弦/下滑音/噪声爆裂+低频/上行和弦合成；`localStorage['guandan-sound-muted'] === '1'` 表示静音 `[sound.ts: playSound / toggleMuted / isMuted]`。
- `App.css` 只承担视觉样式（牌桌、座位、牌面、中央舞台、`.tribute-center` 紧凑面板、`.card--eligible` 金色高亮、`.card--ineligible` 置灰等），不含业务规则。

---
## 9. 关键阈值与参数速查表

| 参数 | 值 | 位置 |
| --- | --- | --- |
| 牌数 / 每人张数 | 2 副 108 张 / 27 张 | `[Deck.ts: DECKS_IN_PLAY / CARDS_PER_PLAYER]` |
| 级牌有效值 / 小王 / 大王 | 15 / 16 / 17 | `[types.ts: LEVEL_CARD_VALUE / SMALL_JOKER_VALUE / BIG_JOKER_VALUE]` |
| 炸弹等级 | NONE 0 / 4炸 1 / 5炸 2 / 同花顺 3 / 6炸 4 / 7炸 5 / 8炸 6 / 天王炸 7 | `[types.ts: BOMB_TIER]` |
| 单次出牌最大张数 | 8 | `[CardEvaluator.ts: MAX_HAND_SIZE]` |
| 升级步长 | 双下 3 / 一三名 2 / 一四名 1 | `[GameRound.ts: finishRound]` |
| 级数序列 | `2,3,4,5,6,7,8,9,10,J,Q,K,A`（越过 A 钳为 A 且 `passedA=true`） | `[types.ts: NORMAL_RANKS]`、`[GameRound.ts: advanceLevel]` |
| 抗贡条件 | 败方（lastPlace）合计 ≥2 张大王 | `[TributeManager.ts: canResistTribute]` |
| 还贡牌条件 | 非王、非逢人配、`naturalValue <= 10` | `[TributeManager.ts: isReturnableCard]` |
| 拆牌评分 | `cost = handCount + 1.2*wildsWasted + levelSequencePenalty`；级牌进连续牌型罚 `min(1.6, k*0.5)`/组 | `[HandDecomposer.ts: scoreWorkingGroups / levelSequencePenaltyOf]` |
| 浪费逢人配判定 | `pair/triple` 且 `value <= 10` | `[HandDecomposer.ts: wastedWildsOf]` |
| 逢人配补连续牌型最少自然牌 | 顺子 3；连对/钢板 4 | `[HandDecomposer.ts: findBestWildSequence]` |
| 理牌方案上限 | 5（默认 `planCount = 3`） | `[HandDecomposer.ts: MAX_PLAN_VARIANTS]`、`[App.tsx: useState(3)]` |
| 拆牌缓存上限 | 4000（满即清空） | `[HandDecomposer.ts: DECOMP_CACHE_LIMIT]` |
| 中级 AI 威胁阈值 | `danger5`：对手 ≤5；`danger6`：对手 ≤6；冲刺判定 `remainingHandCount <= 1` | `[MediumAI.ts: chooseFollow]` |
| 中级 AI 一手走完判定 | `hand.length <= 8` 且整手可解释为合法牌型 | `[MediumAI.ts: chooseLead / findWholeHandFinish]` |
| 高级 AI 短路阈值 | 对手 ≤5 张 → 直接沿用中级；对家出牌 → 沿用中级；中级整手走完 → 沿用中级 | `[ExpertAI.ts: decideExpertAI]` |
| 高级 AI 采样世界数 | `clamp(samples ?? 48, 40, 60)` | `[ExpertAI.ts: decideExpertAI]` |
| 高级 AI 时间预算 | `clamp(timeBudgetMs ?? 120, 20, 250)` ms | `[ExpertAI.ts: decideExpertAI]` |
| 高级 AI 切换阈值 | `clamp(switchThreshold ?? 0.05, 0, 1)` | `[ExpertAI.ts: decideExpertAI]` |
| 高级 AI PIMC 触发 | 选项 ≥2 且（`minOther <= 12` 或 `自己手牌 <= 12` 或 候选题型种类 ≥2） | `[ExpertAI.ts: shouldRunPimc]` |
| Pass 负向推理权重 | 单张阈值：×0.15；对子阈值：×0.35；下限 0.01 | `[ExpertAI.ts: weightForConstraint]` |
| 推演最大步数 | 240 | `[ExpertAI.ts: simulateFromCandidate]` |
| 推演 payoff | 胜 +10000；每张自己剩牌 −10；加 `oppRemaining` | `[ExpertAI.ts: rolloutPayoff]` |
| AI 行动延迟 / 交接展示时长 | 800ms / 2800ms | `[App.tsx: AI_DELAY_MS / CEREMONY_MS]` |
| 手牌布局常量 | 基准 92×130；期望露出 52；最小露出 16；最小牌宽 24；矮屏牌宽上限 66 | `[handLayout.ts: 常量]`、`[PlayerHand.tsx: COMPACT_HAND_CARD_WIDTH]` |
| 记牌器强调点数 | 大王、小王、A、K、当前级牌 | `[CardCounter.ts: computeRemainingCards]` |

---
## 10. 梳理中发现的疑似逻辑矛盾 / 待优化点

> 以下仅为"代码事实与注释/直觉不一致"的观察，不代表已修改代码，按影响大致从高到低排列。

1. **高级 AI 推演兜底恒判自己队胜**：`simulateFromCandidate` 240 步未分胜负时 `winnerTeam = selfTeamRemaining <= oppTeamRemaining ? selfTeam : teamOf(partnerOf(self))`；由于 `teamOf(partnerOf(self)) === selfTeam` 恒成立，三元表达式后半支永远走不到，兜底恒为"自己队胜"，会轻微夸大 PIMC 胜率。`[ExpertAI.ts: simulateFromCandidate]`
2. **`oppRemaining` 名实不符**：`remainingOfOpponents(state, self)` 把**除自己外三家（含对家）**的剩牌全部相加，却在 `rolloutPayoff` 中作为 `oppRemaining` 加分项（`-10*selfRemaining + oppRemaining`）；对家剩牌越多反而给自己的 payoff 加分。`[ExpertAI.ts: remainingOfOpponents / rolloutPayoff]`
3. **推演起始 `passes = 0` 丢失真实连续 Pass 数**：`AIPlayerObservation` 未暴露 `consecutivePasses`，`SimState` 固定从 0 开始；若真实牌局桌面牌后已有人 Pass，推演会把"还需几家 Pass 才结束本墩"算错，可能高估/低估跟牌收益。`[ExpertAI.ts: simulateFromCandidate]`、`[controller.ts: buildAIPlayerObservation]`
4. **中级 AI 跟牌存在一段近乎重复的第二轮评估**：`chooseFollow` 在 `danger5` / 非 `danger5` 分支后还有一段同样的排序 + `breaksBomb || finishesSoon` 判断，导致 `danger5` 下若首选不合格，会用非 danger5 口径二次打分（可能越过"顶大牌"策略选出别的候选）。疑似早期复制粘贴残留。`[MediumAI.ts: chooseFollow]`
5. **智能理牌"策略互不相同"导致强制拆牌**：当某套策略结果与已用方案签名相同时，`pushWithFallback` / 方案 3 / 方案 4-5 会调用 `splitVariant` 把多张组（可能是顺子/三带二）强行拆成单张，却仍挂原策略标签（如「炸弹/同花顺最多」「残局动态推荐」）。例如炸弹优先结果与手数最少完全一致时，方案 2 会变成"拆掉顺子"的「炸弹/同花顺最多」，与"整洁好出"的目标冲突。`[HandDecomposer.ts: pushWithFallback / splitVariant / buildDecompositionVariants]`
6. **`PatternSorter.sortHandByPattern` 为运行时死代码**：UI 实际只用 `decompositionToGroups`；`sortHandByPattern` 自带一套不使用逢人配的旧理牌逻辑，容易造成"两套理牌算法"的维护混淆（仅测试引用）。`[PatternSorter.ts: sortHandByPattern]`
7. **`determineFirstLead` 与 `TributeManager.beginTribute` 双份首出人逻辑**：运行时只走 `TributeManager`（`context.firstLead`），`determineFirstLead` 仅测试/导出使用；两处平点规则目前一致但存在"改一处忘另一处"的漂移风险。`[GameRound.ts: determineFirstLead]`、`[TributeManager.ts: beginTribute]`
8. **还贡合法性使用自然点数而非有效点数**：`isReturnableCard` 用 `naturalValue <= 10`，导致非红桃的**当前级牌**（如打 5 时的 ♠5）属于合法还贡牌；AI 的 `chooseSmartReturnCard` 虽然把 `effectiveRankValue=15` 放在比较键最后，但在"拆牌结构收益"面前（如还掉级牌能凑顺子/降低手数）仍可能把级牌还出。是否符合规则预期需要确认。`[TributeManager.ts: isReturnableCard]`、`[HandDecomposer.ts: chooseSmartReturnCard]`
9. **三带二"全逢人配三张"可任选点数**：`evaluateFullHouse` 对 `tripleHave === 0`（3 张逢人配 + 普通对子）允许 `tripleRank` 取任意普通点数（仅排除对子点数），使 `evaluateAll` 产生大量等价解释；最强解释会把三张解释为当前级牌（value 15）。这会影响"跟牌取最弱能压解释"与 AI 候选评估，建议确认是否符合"逢人配不能凭空造出 3 张同点数"的规则预期。`[CardEvaluator.ts: evaluateFullHouse]`

10. **5 张逢人配的最强解释是同花顺而非 5 张炸**：`buildSameRankHand` 给纯逢人配 5 张炸弹 `bombTier = FIVE(2)`、`value = 15`；`buildSequenceHands` 给纯逢人配同花顺（`flushSuit = hearts`）`bombTier = STRAIGHT_FLUSH(3)`、`value` 最高可达 14。`compareEvaluatedStrength` 先比 `bombTier`，因此 5 张逢人配领出会被解释为 10JQKA 同花顺（等级 3）而不是 5 张级牌炸弹（等级 2）。`[CardEvaluator.ts: evaluateAll / buildSameRankHand / buildSequenceHands / compareEvaluatedStrength]`
11. **过 A 后无终局判定**：`advanceLevel` 把越过 A 的级数钳在 `'A'` 并标记 `passedA=true`，但 App 没有任何"整场结束/重开"分支，结算面板仍展示【再来一局】，可无限继续打 A 并反复 `passedA=true`。如需"过 A 即胜"需补终局规则。`[GameRound.ts: advanceLevel]`、`[App.tsx: ResultOverlay / handleNextRound]`
12. **`advanceLevel` 允许"跳级越过 A"直接判 `passedA`**：例如打 K（index 11）双下升 3 → `targetIndex = 14 >= 13` 直接 `{ level:'A', passedA:true }`，即从 K 升 3 级会被记为"已过 A"，而实际上并未打过 A 这一级。`[GameRound.ts: advanceLevel]`
13. **推演 `pickLead` 会把三张当对子出、且逢人配按 value 15 单张参与排序**：`pickLead` 对 `groupSize >= 2 && value < 15` 直接取 2 张成对（三张被拆对子）；逢人配以 `value=15` 的"单张候选"参与排序，可能在某些局面被推演当普通单张打出而不是用于凑炸弹/顺子。这会让 PIMC 的推演分布轻微偏离真实中级策略（中级领出用 `decomposeHand` 的完整牌组）。`[ExpertAI.ts: pickLead]`
14. **采样与"对手"口径混入对家**：`sampleOpponentHands` 的 `others` 包含对家；`remainingOfOpponents` 包含对家；`shouldRunPimc` 的 `minOther` 也包含对家。虽然不构成作弊（都是公开信息 + 自己手牌），但"对手快跑"触发阈值可能被对家少牌提前触发，与中级 `danger5/6`（仅统计对手）口径不一致。`[ExpertAI.ts: sampleOpponentHands / shouldRunPimc]`、`[MediumAI.ts: chooseFollow]`
15. **`TributeFlow` 的 `summary` 阶段实际几乎不会停留**：`confirmTributeFlow` 进入 `summary` 后，App 立即 `beginCeremony` 并 `setFlow(null)`，因此 `TributeDialog` 的 `summary` 全屏弹窗分支只在异常兜底时可见；当前"进贡明细"主要通过 `ceremony` 展示。`[App.tsx: handleTributeConfirm / beginCeremony]`、`[TributeDialog.tsx: TributeDialog]`
16. **`GameRound.play` 在提前终局时不会推进 `turn`**：出完牌导致双下/三游终局时提前 `return`，`currentTurn` 停留在刚出完牌的座位；由于 `round.isFinished` 为真、App 依赖 `result` 弹结算面板，暂无功能问题，但外部若读取 `currentTurn` 可能得到"已出完者"的座位。`[GameRound.ts: play]`
17. **中级 AI `findWholeHandFinish` 优先于"不压队友"**：桌面是对家牌但自己能一手走完时仍会出完（刻意注释为优先），可能影响"谁先出完"导致的双下/一三名升级差异，属于设计取舍，建议确认。`[MediumAI.ts: chooseFollow]`
18. **AI 候选生成中"全逢人配三张"缺省不一致**：`evaluateFullHouse` 允许 3 张逢人配当任意三张（含级牌三张），但 `BasicBot` 与 `candidates.ts` 的 `tripleCandidates` 都不生成"全逢人配三张"，因此 AI 不会主动出"三张逢人配"的三带二 / 三张，而人类引擎判定是允许的；属于能力差异而非错误。`[CardEvaluator.ts: evaluateFullHouse]`、`[candidates.ts: tripleCandidates]`、`[BasicBot.ts: tripleCandidates]`

---

## 11. 附录：文件职责与导出 API 索引

| 文件 | 关键导出（运行时被谁用） |
| --- | --- |
| `core/types.ts` | 全部类型/常量；被所有模块引用 |
| `core/Deck.ts` | `SEATS`、`SEAT_LABELS`、`TEAM_LABELS`、`teamOf`、`partnerOf`、`nextSeat`、`createDeck`、`mulberry32`、`shuffle`、`sortHand`、`dealCards`、`formatCard/formatCards/formatHand` |
| `core/CardEvaluator.ts` | `isWildCard`、`isJokerRank`、`naturalValue`、`effectiveRankValue`、`evaluateAll`、`evaluate`、`evaluateAs`、`compareHands`、`canBeat`、`canCardsBeat`、`MIN_BOMB_SIZE/MAX_BOMB_SIZE/MAX_HAND_SIZE` |
| `core/GameRound.ts` | `GameRound`（`validatePlay/play/pass/handOf/handSizeOf/events/result/...`）、`advanceLevel`、`advanceTeamLevels`、`applyRoundResultToLevels`、`formatLevelStatus`、`describeHand`、`determineFirstLead`、`selectTributeCard`、`formatRoundEvent`、`renderRoundLog`、`IllegalMoveError`、`INITIAL_TEAM_LEVELS`、`createMatchLevels` |
| `core/TributeManager.ts` | `canResistTribute`、`isReturnableCard`、`returnableCards`、`defaultChooseReturnCard`、`defaultChoosePriorityCard`、`beginTribute`、`previewReturnCards`、`completeTribute`、`settleTribute`、`TributeChoiceStrategies`、`TributeContext`、`TributeSettlement` |
| `core/TributeFlow.ts` | `createTributeFlow`、`selectTributeFlowCard`、`confirmTributeFlow`、`incomingTributeOf`、`describeExchanges`、`TributeFlowState` |
| `core/PatternSorter.ts` | `decompositionToGroups`（UI 用）、`groupCardsKey`（UI/PlayerHand 用）、`sortHandByPattern`（仅测试） |
| `core/CardCounter.ts` | `computeRemainingCards`、`playedCardsFromEvents`、`totalCardsOfRank` |
| `core/BasicBot.ts` | `decideBasicBot`、`BasicBot`（测试/仿真用） |
| `core/HintEngine.ts` | `collectHintPlays`、`findHintPlays`、`hintPlayKey` |
| `core/SmartHint.ts` | `findSmartHintPlays`、`smartHintLabel` |
| `core/SmartSelect.ts` | `smartSelectForCard` |
| `core/ai/HandDecomposer.ts` | `decomposeHand`、`decomposeHandVariants`、`chooseSmartReturnCard`、`chooseSmartPriorityCard`、`patternGroupLabel`、`highValueCardIds`、`HIGH_VALUE_KINDS`、`DecomposedGroup`、`HandDecomposition`、`DecomposeContext` |
| `core/ai/candidates.ts` | `profileHand`、各类 `*Candidates`、`nonBombCandidatesOfKind`、`allNonBombCandidates`、`bombBeats`、`candidateBeats`、`candidateKey`、`PlayCandidate` |
| `core/ai/NoviceAI.ts` | `decideNoviceAI` |
| `core/ai/MediumAI.ts` | `decideMediumAI`、`collectLeadChoices`、`collectFollowChoices`、`collectLegalCandidates`、`remainingHandCount` |
| `core/ai/ExpertAI.ts` | `decideExpertAI`、`computeUnknownPool`、`sampleOpponentHands`、`ExpertAIOptions` |
| `core/ai/controller.ts` | `buildAIPlayerObservation`、`decideAI`、`tryApplyDecision`、`GuanDanAI` |
| `core/ai/types.ts` | `AIDifficulty`、`AI_DIFFICULTIES`、`AI_DIFFICULTY_LABELS`、`AIPlayerObservation`、`AIDecision`、`AIStrategy`、`PublicPassRecord` |
| `core/ai/index.ts` | 上述 AI 能力统一出口（App 从 `./core/ai` 导入 `GuanDanAI`、`chooseSmartReturnCard`、`chooseSmartPriorityCard`、`AIDifficulty`） |
| `utils/handLayout.ts` | `computeHandLayout`、`BASE_HAND_CARD_WIDTH/HEIGHT`、`PREFERRED_STEP/MIN_STEP/MIN_CARD_WIDTH` |
| `utils/sound.ts` | `playSound`、`isMuted`、`setMuted`、`toggleMuted` |
| `components/*`、`App.tsx` | React 视图与交互编排（见第 8 章） |
| `src/**/__tests__/*.test.ts`、`utils/*.test.ts` | Vitest（`environment: 'node'`，`include: ['src/**/*.test.ts']`）；覆盖规则引擎、进贡、理牌变体、AI 策略与仿真锦标赛、提示/选牌、手牌布局、音效等 |

> 文档结束。本白皮书完全基于当前 `src/` 源码逐行梳理；如后续代码变更，请以源码为准并同步更新本文件。
