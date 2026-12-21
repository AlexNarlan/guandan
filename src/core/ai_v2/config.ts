/**
 * AI v2 全局参数。
 *
 * 规格要求所有可调参数集中在 AIConfig，不写死魔数。
 * M0 为空对象；M1 起按规格第 8 节逐步填入
 * （γ、master 阈值、wS/wM/wB、λ、ω、τ、κ、κ_bomb、π、ε、拆牌节点上限等）。
 */
export interface AIConfig {
  /** pWin 底数 γ（规格 2.2：pWin = γ^nBeat） */
  readonly gamma: number;
  /** isMaster 判定阈值（规格 2.3：pWin ≥ 阈值） */
  readonly masterThreshold: number;
  /** 炸弹类 pWin 的基准倍率（规格 2.2：0.95 × γ^更大炸弹数） */
  readonly bombWinBase: number;
  /** 软信息：对手对易压小牌 pass 时，其持有最小压牌的权重系数（规格 2，默认 0.6） */
  readonly passSoftenWeight: number;
  /** 软信息只对“小牌”生效：桌面牌（非炸弹）点数 ≤ 该值才应用 pass 权重（默认 10） */
  readonly softPassMaxPoint: number;

  // ---- 模块 B：手牌拆分与评估（规格 3.2 / 3.1） ----

  /** 小牌（非 master 非炸弹）组合的代价权重 wS */
  readonly wS: number;
  /** 大牌（master 非炸弹）组合的代价权重 wM */
  readonly wM: number;
  /** 炸弹类组合的代价权重 wB */
  readonly wB: number;
  /** 缺少夺回领出权资源的惩罚系数 λ */
  readonly lambda: number;
  /** 逢人配浪费（用在非炸弹、非同花顺、非长牌型里）的惩罚系数 ω */
  readonly omega: number;
  /** 孤立小单张（点数 ≤ isolatedSingleMaxPoint）的惩罚权重 */
  readonly isolatedSingleWeight: number;
  /** “小单张”的点数上限（默认 8） */
  readonly isolatedSingleMaxPoint: number;
  /** 拆牌 DFS 节点上限（默认 20000，超限返回当前最优） */
  readonly decomposeNodeLimit: number;
  /** 返回的最优拆法个数（默认 3） */
  readonly decomposeTopK: number;
  /** 拆牌缓存最大条目数（默认 512，FIFO 淘汰） */
  readonly decomposeCacheSize: number;

  // ---- 模块 C：出牌决策（规格 4.1 ~ 4.5） ----

  /** 残局搜索开关（M5 接入流水线；默认 false，M5 基准 / M6 困难档显式开启） */
  readonly useSearch: boolean;
  /** PIMC 采样世界数 K（默认 50：普通；简单 20 / 困难 100 由 M6 难度档覆盖） */
  readonly searchSamples: number;
  /** 搜索深度 D（根动作之后的 alpha-beta 层数，默认 3，最大由 searchMaxDepth 限制为 4） */
  readonly searchDepth: number;
  /** 搜索深度上限（规格：最大 4） */
  readonly searchMaxDepth: number;
  /** 每个节点保留的启发式排序前 M 个动作（默认 8） */
  readonly searchCandidateLimit: number;
  /** 单次决策的搜索时间预算（毫秒）；超时返回当前最优并降级到启发式 */
  readonly searchBudgetMs: number;
  /** 搜索随机源基础种子（与 Observation 指纹混合，保证同局面决策可复现） */
  readonly searchRngSeed: number;
  /**
   * 搜索切换阈值：搜索均值领先启发式首选不足该阈值时保留启发式首选
   * （抑制浅层搜索 / 采样噪声造成的无谓偏离；0 表示完全采用搜索结果）
   */
  readonly searchSwitchMargin: number;
  /**
   * 配对世界占比门槛：搜索最优相对基线动作的「逐世界胜负净占比」须 ≥ 该值才允许覆盖
   * （NetShare = (胜世界数 − 负世界数) / 采样数，范围 [-1,1]；默认 0.6，过滤只在少数采样世界占优的噪声覆盖）
   */
  readonly searchSwitchMinWorldShare: number;
  /** 覆盖基线动作所要求的最小搜索层数（默认 2：depth=1 只有 1 步前瞻，叶子噪声大，不允许覆盖基线） */
  readonly searchSwitchMinDepth: number;
  /** 根候选用完整 M3 启发式打分的手牌张数上限；超过则改用廉价启发式排序（节省预算） */
  readonly searchRootHeuristicMaxCards: number;
  /**
   * 终局估值权重：终局估值 = ±升级数 × 该权重。
   * 未终局叶子是「己方 HandScore 之和 − 对方之和」，量级可达数十；
   * 若终局直接用 ±1~±3 会被叶子值淹没（搜索可能为了“手牌好看”而回避终局），故放大到绝对主导。
   */
  readonly searchTerminalUpgradeWeight: number;

  // 4.1 局势上下文
  readonly threatUrgentCards: number; // 对手剩 ≤ 该值 → threatUrgentLevel
  readonly threatDangerCards: number;
  readonly threatWarningCards: number;
  readonly threatUrgentLevel: number;
  readonly threatDangerLevel: number;
  readonly threatWarningLevel: number;
  readonly partnerLowCards: number; // 对家剩 ≤ 该值 → partnerLow
  readonly endgameTotalCards: number; // 各家剩余张数之和 ≤ 该值 → endgame
  readonly endgameMinSeatCards: number; // 任一家剩余 ≤ 该值 → endgame

  // 4.2 硬规则阈值
  readonly h2OpponentCards: number; // H2：对手只剩该张数时禁止领出非 master 单张（默认 1）
  readonly h3OpponentCards: number; // H3：对手只剩该张数时不领非 master 对子（默认 2）
  readonly h4PartnerExceptionNextMaxCards: number; // H4 例外：下家剩余 ≤ 该值才允许压对家的大牌
  /** H4 适度松绑（过桥）：对家剩余张数 > 该值且对家出的是非 master 小牌时，允许我方非炸弹、非 master 较小牌型顺手过桥 */
  readonly h4PartnerBridgeMinCards: number;
  /** H4 过桥：我方总手数 ≤ 该值视为急需过桥（否则要求打出后减少自身小牌数 S） */
  readonly h4BridgeMaxOwnHands: number;
  readonly h7BombRestrictAboveHands: number; // H7：R_left > 该值时领出剔除炸弹类

  // 4.3 领出打分
  readonly leadSizeWeight: number; // cards(c) 权重
  readonly leadPowerPenalty: number; // 点数惩罚（点数越小越先出）
  readonly leadTypeBonusLong: number; // 顺子 / 木板 / 钢板 / 三带二 加分
  readonly leadTypeBonusPair: number; // 对子加分
  readonly leadMasterPenalty: number; // 还有小牌时先出大牌的惩罚
  readonly leadBombPenalty: number; // R_left 大时领出炸弹类的兜底惩罚
  readonly leadDefenseBonus: number; // 对手剩牌少时领多张牌型的加分
  readonly leadDefenseOpponentMaxCards: number; // “对手剩牌少”阈值
  readonly leadSupportOneBonus: number; // 对家剩 1 张时领低单张加分
  readonly leadSupportTwoBonus: number; // 对家剩 2 张时领低对子/低单张加分

  // 4.4 跟牌打分与 pass
  readonly followLeadValueTau: number; // τ：pWin(a) 换算成领出权价值
  readonly followBreakComboPenalty: number; // κ：被拆掉的组合数惩罚（默认 0.25，避免与 HandScore 差值双重重罚）
  readonly followBrokenHalfControlFactor: number; // 被拆组合剩余部分仍含 isMaster 控制牌时，该组合拆牌惩罚的倍率（默认 0.5 = 减半）
  readonly followBreakBombPenalty: number; // κ_bomb：拆掉炸弹的惩罚
  readonly followOvershootPenalty: number; // ε：点数超出最小可压的惩罚
  readonly followPartnerPenalty: number; // π：压对家牌的惩罚
  /** H4 过桥候选的 π 倍率（对家牌多且出非 master 小牌时降低压对家惩罚，让非控制小牌可顺手过桥） */
  readonly followPartnerBridgePenaltyMultiplier: number;
  readonly followThreatUrgentBonus: number; // 压住剩 ≤ threatUrgentCards 张对手的加分
  readonly followThreatWarningBonus: number; // 压住剩 ≤ followThreatMaxCards 张对手的加分
  readonly followThreatMaxCards: number;
  readonly followPassRiskFinish: number; // pass 风险：对手剩 ≤ followPassRiskMaxOpponentCards 张
  readonly followPassRiskMaxOpponentCards: number;
  readonly followPassRiskBigCombo: number; // pass 风险：对手刚出 ≥ followPassRiskBigComboMinSize 张牌
  readonly followPassRiskBigComboMinSize: number;
  /** pass 风险：对手高控牌型（单/对/三 达到 isMaster 或点数 ≥ 级牌）的基础失权风险加分 */
  readonly followPassRiskControlBonus: number;
  /** pass 风险：高控牌型达到 isMaster 时的额外加分（与基础相加） */
  readonly followPassRiskControlMasterBonus: number;
  readonly followCandidateLimit: number; // 候选预筛上限
  readonly followFullDecomposeMaxCards: number; // 候选评估：剩余手牌 ≤ 该值用完整 decompose，否则用 greedyDecompose 控制耗时
  readonly followPreselectInDecompBonus: number; // 预筛：属于最优拆法的加分
  readonly followPreselectBombPenalty: number; // 预筛：炸弹靠后
  readonly followPreselectBrokenPenalty: number; // 预筛：拆组合惩罚
  readonly followPreselectSizeBonus: number; // 预筛：张数加分
  readonly followPreselectPointPenalty: number; // 预筛：点数惩罚

  // 4.5 炸弹使用 allowBomb
  readonly bombAllowAfterHands: number; // 条件 a：炸后手数 ≤ 该值
  readonly bombAllowThreatCards: number; // 条件 b：对手出牌后剩 ≤ 该值
  readonly bombAllowDeficitMargin: number; // 条件 b：S_after ≤ M_after + B_after + 该值
  readonly bombAllowBigComboSize: number; // 条件 c：对手出 ≥ 该张数的大牌型
  readonly bombAllowMinSmallCards: number; // 条件 c：我方 S ≥ 该值
  readonly bombAllowMinBombs: number; // 条件 c：我方 B ≥ 该值
  readonly bombAllowBlockCards: number; // 条件 d：拦住剩 ≤ 该值的对手

  // ---- 4.6 团队配合与名次目标 ----

  /** 团队配合开关（默认 true）；false 时退化为 M3 的 Normal 行为（复盘对局基线用） */
  readonly teamCooperation: boolean;
  /** Normal 模式：对家剩余 ≤ 该值（且 >0）时进入保护模式 */
  readonly partnerProtectCards: number;
  /** 保护模式下压对家牌的 π 倍率 */
  readonly partnerProtectPiMultiplier: number;
  /** 保护模式（对家 3..partnerProtectCards 张）下领低单张 / 低对子的配合加分 */
  readonly partnerProtectSupportBonus: number;
  /** 对家估计手数 = ceil(对家剩余张数 / partnerCardsPerHand) */
  readonly partnerCardsPerHand: number;
  /** PartnerFirst：防守项（defense / threatBonus）权重倍率 */
  readonly partnerFirstDefenseMultiplier: number;
  /** PartnerFirst：炸弹使用惩罚（wB）倍率 */
  readonly partnerFirstBombPenaltyMultiplier: number;
  /** PartnerFirst：积极拦住剩余 ≤ 该值的对手（allowBomb 额外条件 e） */
  readonly partnerFirstBlockCards: number;
  /** OppFirst：supporter 的 π 倍率 */
  readonly oppFirstSupporterPiMultiplier: number;
  /** OppFirst：supporter 的 pass 加分（仅用于对家出牌；面对剩余对手的出牌不加分） */
  readonly oppFirstSupporterPassBonus: number;
  /** OppFirst：supporter 面对剩余对手的出牌时，抢回领出权（喂牌给 runner）的额外价值，按 pWin 计 */
  readonly oppFirstSupporterInterceptValue: number;
  /** OppFirst：supporter 为手数 ≤ 该值的 runner 用炸弹保住领出权（allowBomb 额外条件 f） */
  readonly oppFirstSupporterBombRunnerHands: number;
  /** OppFirst 的 runner："尽快减少手数"——每打出一张牌的加分（领出与跟牌） */
  readonly oppFirstRunnerShedBonus: number;
  /** Normal 保护模式：抢回领出权（好给对家喂牌）的额外价值，按 pWin 计 */
  readonly partnerProtectLeadValue: number;

  // ---- 模块 E：进贡与还贡（规格第 5 节） ----

  /** 还贡评分里孤立度的权重（returnScore = HandScore(hand - c) + 权重 × isolation(c)） */
  readonly returnIsolationWeight: number;
  /** isolation：手中没有同点数其他牌时的加分 */
  readonly isolationNoSameRankBonus: number;
  /** isolation：没有相邻点数（±1）其他牌时的加分 */
  readonly isolationNoNeighbourBonus: number;
  /** isolation：同花色 ±2 点内没有其他牌时的加分 */
  readonly isolationNoSuitNeighbourBonus: number;

  // ---- 模块 G：难度档 / 拟人化（规格第 7 节） ----

  /** 是否记牌（false = 不跟踪出牌历史，unseen 只按“牌库 − 自己手牌”粗略重建；简单档） */
  readonly counting: boolean;
  /** 失误率：以前 3 个候选里按该概率随机选一个非最优动作（简单 0.15 / 普通 0.05 / 困难 0） */
  readonly mistakeRate: number;
  /** 随机炸弹概率：达到概率时从合法炸弹里随机打出一手（简单档 0.20；其余 0） */
  readonly randomBombProb: number;
  /** 拟人化随机源种子（同种子 + 同局面 → 同决策；仅错误/随机炸弹使用） */
  readonly rngSeed: number;
  /** 思考延迟下界（毫秒，仅由 suggestedDelayMs 返回，不阻塞 AI 计算） */
  readonly thinkingDelayMinMs: number;
  /** 思考延迟上界（毫秒） */
  readonly thinkingDelayMaxMs: number;
}

export const DEFAULT_AI_CONFIG: Readonly<AIConfig> = Object.freeze({
  gamma: 0.75,
  masterThreshold: 0.5,
  bombWinBase: 0.95,
  passSoftenWeight: 0.6,
  softPassMaxPoint: 10,
  wS: 1.0,
  wM: 0.7,
  wB: 0.4,
  lambda: 0.8,
  omega: 0.5,
  isolatedSingleWeight: 0.2,
  isolatedSingleMaxPoint: 8,
  decomposeNodeLimit: 20000,
  decomposeTopK: 3,
  decomposeCacheSize: 512,
  useSearch: false,
  searchSamples: 50,
  searchDepth: 3,
  searchMaxDepth: 4,
  searchCandidateLimit: 8,
  searchBudgetMs: 110,
  searchRngSeed: 0,
  searchSwitchMargin: 0.05,
  searchSwitchMinWorldShare: 0.6,
  searchSwitchMinDepth: 2,
  searchRootHeuristicMaxCards: 12,
  searchTerminalUpgradeWeight: 100,
  threatUrgentCards: 1,
  threatDangerCards: 3,
  threatWarningCards: 6,
  threatUrgentLevel: 3,
  threatDangerLevel: 2,
  threatWarningLevel: 1,
  partnerLowCards: 3,
  endgameTotalCards: 28,
  endgameMinSeatCards: 4,
  h2OpponentCards: 1,
  h3OpponentCards: 2,
  h4PartnerExceptionNextMaxCards: 2,
  h4PartnerBridgeMinCards: 8,
  h4BridgeMaxOwnHands: 5,
  h7BombRestrictAboveHands: 2,
  leadSizeWeight: 1.0,
  leadPowerPenalty: 0.35,
  leadTypeBonusLong: 1.0,
  leadTypeBonusPair: 0.2,
  leadMasterPenalty: 4.0,
  leadBombPenalty: 6.0,
  leadDefenseBonus: 3.0,
  leadDefenseOpponentMaxCards: 3,
  leadSupportOneBonus: 4.0,
  leadSupportTwoBonus: 2.0,
  followLeadValueTau: 0.8,
  followBreakComboPenalty: 0.25,
  followBrokenHalfControlFactor: 0.5,
  followBreakBombPenalty: 3.0,
  followOvershootPenalty: 0.15,
  followPartnerPenalty: 2.0,
  followPartnerBridgePenaltyMultiplier: 0.25,
  followThreatUrgentBonus: 4.0,
  followThreatWarningBonus: 2.0,
  followThreatMaxCards: 3,
  followPassRiskFinish: 3.0,
  followPassRiskMaxOpponentCards: 2,
  followPassRiskBigCombo: 0.5,
  followPassRiskBigComboMinSize: 5,
  followPassRiskControlBonus: 0.7,
  followPassRiskControlMasterBonus: 0.3,
  followCandidateLimit: 12,
  followFullDecomposeMaxCards: 14,
  followPreselectInDecompBonus: 5.0,
  followPreselectBombPenalty: 50.0,
  followPreselectBrokenPenalty: 2.0,
  followPreselectSizeBonus: 1.0,
  followPreselectPointPenalty: 0.1,
  bombAllowAfterHands: 2,
  bombAllowThreatCards: 3,
  bombAllowDeficitMargin: 1,
  bombAllowBigComboSize: 5,
  bombAllowMinSmallCards: 4,
  bombAllowMinBombs: 2,
  bombAllowBlockCards: 2,
  teamCooperation: true,
  partnerProtectCards: 5,
  partnerProtectPiMultiplier: 1.5,
  partnerProtectSupportBonus: 1.5,
  partnerCardsPerHand: 2.2,
  partnerFirstDefenseMultiplier: 1.5,
  partnerFirstBombPenaltyMultiplier: 0.5,
  partnerFirstBlockCards: 2,
  oppFirstSupporterPiMultiplier: 2.0,
  oppFirstSupporterPassBonus: 0.5,
  oppFirstSupporterInterceptValue: 0.8,
  oppFirstSupporterBombRunnerHands: 3,
  oppFirstRunnerShedBonus: 0.3,
  partnerProtectLeadValue: 0.5,
  returnIsolationWeight: 0.3,
  isolationNoSameRankBonus: 1.0,
  isolationNoNeighbourBonus: 0.5,
  isolationNoSuitNeighbourBonus: 0.5,
  counting: true,
  mistakeRate: 0,
  randomBombProb: 0,
  rngSeed: 0,
  thinkingDelayMinMs: 500,
  thinkingDelayMaxMs: 1500,
});

/**
 * 从 JSON 加载 AIConfig（规格第 8 节：调参结果写成 JSON，AIConfig 可从 JSON 加载）。
 * - source 可以是 JSON 字符串或已解析对象（扁平键值，键必须是 AIConfig 的字段）；
 * - 缺省字段沿用 base（默认 DEFAULT_AI_CONFIG）；未知字段 / 类型不符 / 非有限数值一律抛错；
 * - 返回冻结的新配置对象（不修改 base）。
 */
export function loadAIConfig(
  source: string | Readonly<Record<string, unknown>>,
  base: AIConfig = DEFAULT_AI_CONFIG,
): Readonly<AIConfig> {
  let raw: unknown = source;
  if (typeof source === 'string') {
    try {
      raw = JSON.parse(source) as unknown;
    } catch (error) {
      throw new Error(`loadAIConfig: JSON 解析失败（${error instanceof Error ? error.message : String(error)}）`);
    }
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new Error('loadAIConfig: 配置必须是扁平的对象（参数名 → 数值/布尔）');
  }
  const baseRecord = base as unknown as Record<string, number | boolean>;
  const merged: Record<string, number | boolean> = { ...baseRecord };
  for (const [key, value] of Object.entries(raw as Record<string, unknown>)) {
    if (!Object.prototype.hasOwnProperty.call(baseRecord, key)) {
      throw new Error(`loadAIConfig: 未知参数 ${key}`);
    }
    const expectedType = typeof baseRecord[key];
    if (typeof value !== expectedType) {
      throw new Error(`loadAIConfig: 参数 ${key} 类型应为 ${expectedType}，实际为 ${typeof value}`);
    }
    if (expectedType === 'number' && !Number.isFinite(value as number)) {
      throw new Error(`loadAIConfig: 参数 ${key} 必须是有限数值`);
    }
    merged[key] = value as number | boolean;
  }
  return Object.freeze(merged as unknown as AIConfig);
}

/** 把 AIConfig（或参数子集）序列化为稳定顺序的 JSON 字符串（便于调参结果落盘 / 复现比对） */
export function serializeAIConfig(
  config: Partial<AIConfig>,
  keys?: readonly (keyof AIConfig)[],
): string {
  const source = config as unknown as Record<string, number | boolean>;
  const orderedKeys = (keys ?? (Object.keys(source) as (keyof AIConfig)[])).filter(
    (key) => Object.prototype.hasOwnProperty.call(source, key as string),
  );
  const out: Record<string, number | boolean> = {};
  for (const key of [...orderedKeys].sort()) {
    out[key as string] = source[key as string];
  }
  return `${JSON.stringify(out, null, 2)}\n`;
}

