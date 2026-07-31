# PatchTST 替代模型：面向截面选股的文献筛选与实验决策

更新：2026-07-26
范围：本备忘录讨论的是本项目的 **5 个交易日收益截面排序**，而不是一般的长时序点预测。目标是提高 RankIC、ICIR 及扣除单边 10bp 交易成本后的 Top-5 minus Bottom-5 收益，并最终作为 PPO 的滞后软先验/状态特征。它不构成投资建议。

## 先给结论

不要把 PatchTST 换成另一个在 LTSF 榜单更高的通用模型，就预期选股会提升。本项目已显示这一点：PatchTST 的 2024 验证 RankIC 为 0.0217（加入 F2 为 0.0228），均低于 F2 Ridge 的 0.0275；而且成本后价差较低。选股的瓶颈更像是 **截面关系、市场状态、标签/组合目标与非平稳性**，而不是单股票的 patch encoder 容量。

按“最值得做的下一项实验”排序：

1. **ModernTCN + 市场状态门控 + 组合/排序损失（首选）**：直接升级已经有增量信号的 TCN，但不把它当成单纯 MSE 预测器。先只替换时序编码器，保留 F2、标签、成本和评估协议。这是低风险、可归因的 PatchTST 替代。
2. **MASTER-lite（第二优先，须重做成严控实验）**：小型市场条件门控 + 每日截面 attention；它直接针对动态特征有效性和跨时间股票关联。不要直接复现全尺寸 MASTER，也不要将其论文结果外推到本数据。
3. **DoubleAdapt 包装器（第三优先，不是 encoder 替代）**：在已选好的 Ridge/TCN/MASTER-lite 上做按周或按月的因果滚动微调，用小型数据/参数适配器应对漂移；这是最贴近金融数据失败模式的路线。
4. **HIST-lite 或有元数据的 RSR（条件式）**：只有拿到点时、可审计的 sector/industry/供应链关系后才值得做。仅用 rolling correlation 的 RSR-lite 已做过一次，未击败当前 F2 Ridge 的经济指标。
5. **iTransformer、TimesNet 与 TimeMixer（基准，而非默认候选）**：可用于验证“PatchTST 的 tokenization 是否是问题”，但都没有解决跨股票排序；应作为共享输入、共享 loss 的小型 encoder ablation。
6. **TimesFM/MOMENT/Moirai 等时序基础模型（探索性）**：只可作为冻结表示或弱 ensemble；不应以 zero-shot 价格预测直接驱动选股。金融域的最新独立基准也显示其预测改进通常小且稀疏。
7. **HIGSTM/Stock-Mamba 等 Mamba-GNN（暂缓）**：有吸引力但新、复杂、尚缺项目内复现；在 50 股票、约 9 年日频数据上，比上述方案更容易把模型选择自由度变成过拟合。

## 为什么 LTSF SOTA 不是选股 SOTA

| 本项目问题 | PatchTST/常规 LTSF 的主要归纳偏置 | 选股真正需要的能力 |
| --- | --- | --- |
| 每日把 50 只股票排序 | 单条或变量序列的多步预测误差 | 同一日期资产之间的相对顺序 |
| 5 日收益，噪声和结构断裂很强 | 长历史局部 patch 与时间注意力 | 市场状态下信号是否仍有效 |
| Top-5/Bottom-5，交易有成本 | MSE/MAE，通常不关心尾部位置或换手 | Top/Bottom 尾部、换手、成本后价差 |
| PPO 最终做仓位 | 单一预测模型 | 分数、风险、交易成本与仓位控制分开验证 |

PatchTST 的贡献是 patch token 和 channel independence，以提升一般多变量预测/预训练效率；其论文并非截面股票排序论文。[Nie et al., 2022 / ICLR 2023](https://arxiv.org/abs/2211.14730)
反过来，RSR 明确指出股票预测应同时考虑排名目标与资产关系；这与本项目目标更同构。[Feng et al., 2019](https://arxiv.org/abs/1809.09441)

## 已深读/核验的直接相关模型

### A. 对本项目最有启发的股票选择模型

| 模型 | 论文与核心机制 | 与本项目的契合 | 主要风险 | 结论 |
| --- | --- | --- | --- | --- |
| **MASTER** | [Li et al., AAAI 2024](https://ojs.aaai.org/index.php/AAAI/article/view/27767)：市场信息门控做动态特征选择，交替做个股内与跨股、跨时间聚合；其标签本身是日内截面标准化的未来回报。 | 很高：F2 的 S&P 状态交互已经有正向结果，说明市场条件化值得保留；模型补上了 F2 Ridge 缺少的非线性交互。 | 原论文市场/特征/样本不同，完整 Transformer 参数过多；本项目的简化 attention 曾失败，不能先验认定会赢。 | **做 MASTER-lite，不做 full MASTER。** |
| **DoubleAdapt** | [Zhao et al., KDD 2023](https://arxiv.org/abs/2306.09862)：用数据适配器和模型适配器做增量预测，专门处理 concept drift；论文将 meta-validation 更新放在临时副本上以避免泄漏。 | 高：2024 每月 RankIC 不稳定且训练期跨多个市场状态，漂移比“再加一层注意力”更可信。 | 在线更新、标签可用时间和验证边界很容易泄漏；它是训练方案而非单一网络。 | **在固定 backbone 胜出后实施。** |
| **RSR** | [Feng et al., 2019](https://arxiv.org/abs/1809.09441)：时变关系图卷积 + ranking。 | 高：任务定义吻合。 | 原方法依赖行业、供应链等关系；相关性不是稳定的经济关系。 | **有点时元数据才升级。** |
| **HIST** | [Xu et al., 2021](https://arxiv.org/abs/2110.13716)：预定义概念、隐藏概念和个股信息三路聚合；隐藏概念能降低对人工关系图的依赖。 | 中高：可让模型学习“潜在行业/主题”。 | 概念数、图结构和调参自由度很多；论文用验证集累计收益选 k，必须避免过多选择。 | 在 MASTER-lite/DoubleAdapt 后作为研究路线。 |
| **TRA** | [Lin et al., KDD 2021](https://arxiv.org/abs/2106.12950)：多预测器 + 路由，为不同市场模式分配专家。 | 中：正面回应 regime change。 | 路由在有限日期样本上不稳定；现有矩阵估计只有约 420 个训练日期。 | 用 2 个受约束专家的小型版本才有意义。 |
| **HIGSTM** | [Yan et al., 2025](https://arxiv.org/abs/2503.11387)：Mamba、宏观引导的选择、动态/全局股票图。 | 概念上很高。 | 新预印本、实现复杂；需要同时学习分解、图和状态空间模型，无法清楚归因。 | 暂缓，除非前述小模型在多 seed 已稳定。 |
| **AlphaGAT** | [IJCAI 2025](https://www.ijcai.org/proceedings/2025/834)：CATimeMixer（TimeMixer + Conv1D + cross-asset attention）后接两阶段 RL 调仓。 | 高：它把多尺度时间特征、截面 attention 和动态配置串起来，是可比较的“端到端”方向。 | 很新；同时替换 encoder、截面层和 RL 训练，不能用来定位增益来源。 | **作为 M1 的远期对照，不作为下一次改动。** |

### B. 通用时间序列替代品：该如何定位

| 模型 | 原论文可支持的结论 | 对本项目的正确用法 | 不应作出的推论 |
| --- | --- | --- | --- |
| **ModernTCN** | 纯卷积、现代化 TCN 在一般时间序列任务取得强结果。[Luo & Wang, ICLR 2024](https://openreview.net/pdf?id=vpJMJerXHU) | 替换现有小 TCN encoder，输出每股 embedding，再接 F2/市场门控/排名头。 | 通用基准胜出不等于成本后选股胜出。 |
| **iTransformer** | 将变量作为 token 而不是时间点，强调跨变量依赖和任意 lookback 的利用。[Liu et al., ICLR 2024](https://arxiv.org/abs/2310.06625) | 对每只股票的 OHLCV/工程特征编码；或把“资产”作为变量做截面模块，二者须分开消融。 | 它本身不天然学习“每日资产排序”。 |
| **TimesNet** | 自适应多周期，把一维序列转成二维周期内/周期间变化。[Wu et al., ICLR 2023](https://mlanthology.org/iclr/2023/wu2023iclr-timesnet/) | 若验证集存在清晰的周/月周期，可作一个同参数预算基准。 | 股票日收益存在可利用的稳定周期。 |
| **TimeMixer** | 多尺度分解与混合，在一般短/长期预测中报告高效结果。[Wang et al., ICLR 2024](https://arxiv.org/abs/2405.14616) | 作为多尺度 feature extractor，尤其用于 5/20/60 日信号的融合。 | 其趋势/季节性分解必然适合高噪声日收益。 |
| **MOMENT** | 以 Time-series Pile 预训练的通用模型；论文也报告 zero-shot 短期预测仍有改进空间，传统方法有时更优。[Goswami et al., ICML 2024](https://arxiv.org/abs/2402.03885) | 冻结/轻量微调 embedding + 小排序头，严格比较是否减少样本需求。 | 预训练必然产生金融 alpha。 |
| **TimesFM / Moirai / Chronos** | 基础模型的目标是泛化预测，不是截面选股。金融专门基准发现预训练模型常居预测排名前列，但相对 random-walk 的显著优势很小且稀疏。[Noguer I Alonso & Franklin, 2026 preprint](https://arxiv.org/abs/2606.27100) | 作为外部预测分数的独立、冻结弱 learner 或 ensemble 成员。 | 用价格预测胜负替代成本后经济检验。 |

## 项目内证据：比论文排名更重要

所有数值都来自未动 2025 前的 2024 validation；不能当作跨市场普遍结论。

| 已有实验 | RankIC | 成本后 Top-Bottom 平均价差 | 决策含义 |
| --- | ---: | ---: | --- |
| F2 Ridge（现有稳定控制） | 0.0275 | 0.00548 | 当前需要击败的经济基准。 |
| PatchTST | 0.0217 | 0.00236 | 已拒绝作为 scorer。 |
| PatchTST + F2 | 0.0228 | 0.00301 | F2 不能修复其经济不足。 |
| 多 seed TCN + F2 | 0.0303（均值） | 0.00231（均值） | 有时序增量信号，但没有成本后稳定性。 |
| RSR-lite（rolling-correlation graph） | 0.0405 | 0.00199 | 比其 Ridge-F3 对照好，但仍明显低于 F2 Ridge 的价差；不能接入 PPO。 |

出处：`FEATURE_ITERATION_ROADMAP.md`、`runs/scorer_relational_ablation/relational_scorer_summary.json`。RSR-lite 是有价值的诊断，但不是原始 RSR 的完整复现：当前关系只有因果 rolling correlation，没有可靠的点时行业/供应链数据。

TimesFM 已生成 2016--2024 的冻结分数 bundle；早期外部 scorer PPO 运行的 2024 表现不强，而且发生在 P1 时序审计前，因此不能作为模型胜负证据。除非以当前 P1 协议重跑，不要用它否定或确认基础模型路线。

## 推荐的可归因实验序列

每一个候选都必须与 F2 Ridge 共享：资产池、2015--2023 训练、2024 验证、5 日标签、5 日边界 purge、单边 10bp 成本、Top-5/Bottom-5 构造和 **至少 3 个随机种子**。2025 不得用于 architecture/loss/model 选择。

1. **M0：ModernTCN-rank**
   - 用 ModernTCN 替换 `SmallTCNEncoder`；F2 静态特征拼接不变。
   - 只用当前组合：截面相关损失 + rank regression + Top-K pairwise/portfolio loss。
   - 先报告每 seed/月度 RankIC、ICIR、成本后价差、正价差期比例、Top-K 换手；不接 PPO。

2. **M1：Market-gated ModernTCN（MASTER-lite）**
   - 输入：M0 embedding、F2 的市场状态（只使用已被验证保留的 S&P momentum interaction）和当日全部 50 个资产 embedding。
   - 结构：一个低秩 FiLM/GLU 门控 + 一层 2--4 head 截面 attention；参数数目不超过 M0 的约 1.5 倍。
   - 关键消融：`no gate`、`gate only`、`attention only`、`gate + attention`。不可同时增加 F3/F4 新特征。

3. **M2：DoubleAdapt-lite**
   - 固定 M0 或 M1；以过去已成熟标签的滚动窗口做每月更新。
   - 仅适配最后的 feature/score head 或 LoRA/FiLM 参数，encoder 冻结；每次更新都记录可见的最后标签日期。
   - 使用 nested expanding validation 来选择更新间隔、窗口和适配率；不能在 2024 全年事后选择最佳设置。

4. **M3：关系模型（仅在有元数据时）**
   - 采用点时 GICS/行业或经过审计的供应链关系，外加隐藏概念支路；不能使用今天的行业映射回填历史。
   - 比较静态图、rolling-correlation 图、无图；若三者没有多 seed 的经济增益，停止该支线。

5. **只有通过后才进入 PPO**
   - 准入门槛：相对 F2 Ridge，在三 seed 平均下提高 RankIC，成本后价差没有实质下降，正期比例不下降，且换手可执行。
   - 先将分数作为 `selection_score_lag=1` 的小尺度 soft bias 或额外状态，不能立即硬 Top-K；随后在 frozen scorer、无 scorer 和同一 PPO seed 下做 matched ablation。

## 不建议作为下一步

- 直接把 PatchTST 换成大号 iTransformer/TimesNet/Mamba 后重调所有超参；这会同时改变容量、优化、特征与选择偏差，结果无法归因。
- 用 2025 或单一个最佳 seed 决定模型；本项目的 2025 历史路径已经接触过，不能描述成 pristine sealed test。
- 使用仅 OHLCV 的复杂 GNN 就声称实现了行业/供应链关系模型；这会混淆统计相关和经济关系。
- 把预测 MAE/MSE 或单日方向准确率当作最终胜负；以成本后尾部组合与稳定性为准。

## 阅读与筛选记录

本轮以原始论文页/会议页为主，深核模型问题定义、输入关系、训练目标、评估对象及限制；并与本地 `.research/literature_matrix.md` 中的 Gu--Kelly--Xiu、RIC-NN、ListMLE stock ranking、AlphaStock、TRA、HIST、MASTER、DoubleAdapt、DeepPocket 等矩阵交叉核对。文献足以形成优先级，但不构成对本数据的效果证明。

补充关键来源：

- [PatchTST](https://arxiv.org/abs/2211.14730)
- [MASTER（AAAI PDF）](https://ojs.aaai.org/index.php/AAAI/article/download/27767/27575)
- [RSR](https://arxiv.org/abs/1809.09441)
- [HIST](https://arxiv.org/abs/2110.13716)
- [DoubleAdapt](https://arxiv.org/abs/2306.09862)
- [iTransformer](https://arxiv.org/abs/2310.06625)
- [TimesNet](https://mlanthology.org/iclr/2023/wu2023iclr-timesnet/)
- [TimeMixer](https://arxiv.org/abs/2405.14616)
- [ModernTCN](https://openreview.net/pdf?id=vpJMJerXHU)
- [MOMENT](https://arxiv.org/abs/2402.03885)
- [HIGSTM](https://arxiv.org/abs/2503.11387)
- [Pretrained TSFMs for financial return forecasting](https://arxiv.org/abs/2606.27100)（2026 预印本，作为谨慎反证而非定论）
