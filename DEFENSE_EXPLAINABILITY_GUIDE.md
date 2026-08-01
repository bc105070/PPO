# FPPO 答辩与可解释性说明

这份说明用于回答代码审阅和答辩中最容易被追问的问题。它描述的是
P1 修正后的实现；最终数值应以对应 run 目录中的 manifest、`eval.csv`
和汇总表为准。

## 1. 项目到底研究什么

FPPO 不是在证明“深度强化学习一定能战胜传统投资组合”。核心问题是：

> 在没有未来信息、考虑交易成本与执行约束的条件下，如何把多资产配置
> 写成一个可信的强化学习问题，并判断 PPO 学到的行为是否稳定、可执行、
> 可复现。

因此，主要贡献应落在 MDP 定义、信息时序、财富会计、PPO 稳定性诊断和
受控消融，而不是只展示一条盈利曲线。

## 2. 一次决策的时间顺序

日期 `t` 的决策严格按以下顺序进行：

1. 状态窗口读取 `[t-win_len, t)`，最后一行是 `t-1`。
2. 外部 scorer 若启用，也只读取滞后一日后的 `t-1` 信号。
3. PPO 产生连续动作，并映射为现金、多头、空头和空头强度。
4. 目标仓位在日期 `t` 的收盘价执行，并受到成交量参与率约束。
5. 财富使用 `t -> t+1` 的收益更新。
6. `t+1` 的已实现收益仅用于奖励和事后诊断，不是日期 `t` 的模型输入。

最关键的答辩表述是：**决策信息结束于 `t-1`，执行发生于 `t`，结果在
`t+1` 实现。**

## 3. 动作如何变成可执行仓位

PPO 不直接输出最终股票权重，而是输出无约束连续动作。组合映射层将动作
拆成：

- 现金权重；
- 多头资产分布；
- 空头资产分布；
- 空头强度。

这个设计把“策略探索”和“金融可行性”分开：PPO 可以在连续空间学习，
而组合层负责现金边界、杠杆结构、归一化和多空约束。之后，执行层再依据
当前财富、价格、持仓和执行日成交量代理把目标仓位裁剪成实际成交仓位。

`eval.csv` 同时记录：

- `target_execution_gap_l1`：目标仓位与实际成交仓位的距离；
- `executed_gross_exposure`：实际总风险敞口；
- `executed_long_exposure` 和 `executed_short_exposure`；
- `executed_net_exposure`：实际净敞口。

这能区分“模型想买什么”和“市场约束后实际买到了什么”。

## 4. 财富和奖励为何这样计算

唯一的财富会计公式是：

```text
W[t+1] = W[t] * gross[t+1] - transaction_cost[t]
```

环境奖励是：

```text
r_env = net_log_wealth_change
        - cash_penalty
        - drawdown_penalty
        - lambda_turnover * L1_weight_change
```

训练奖励还可以减去空头目标违反项和多空重叠项：

```text
r_train = r_env - short_penalty - separation_penalty
```

交易成本已经进入 `W[t+1]`，不能在 log wealth reward 中再次扣除。P1
把训练、环境和回测都统一到 `reward.py`，避免三处公式漂移。

代码中的 `turnover` 是完整的 L1 权重变化，因为奖励直接使用这个量。
报告中的标准 one-way turnover 为：

```text
turnover_one_way = 0.5 * turnover_l1
```

答辩时必须说明使用的是哪一种口径，不能把两者混称。

## 5. Scorer 是否使用未来信息

需要区分“训练标签”和“推理输入”：

- Ridge、Frozen Blend 和 Hybrid 的外部分数在执行前整体滞后一日。
- Learned/Hybrid scorer 在训练时可用下一期收益计算辅助横截面排序损失。
- 下一期收益只作为训练监督标签，不进入策略或 scorer 的推理输入。
- 评估时模型只生成分数，不读取待预测收益。
- No-Scorer 是默认模式，且 bias scale 为零。

IC、RankIC 和 top-k 命中率是事后诊断，因为它们需要已实现收益。它们不能
被描述为决策时可见的变量。若 scorer 没有有效横截面变化，这些指标统一
记为零，避免把常数或随机占位分数解释成信号。

## 6. PPO 更新如何控制稳定性

实现保留 PPO 的 clipped objective、GAE、价值损失和熵正则，并记录：

- approximate KL；
- clip fraction；
- policy entropy；
- value explained variance；
- action noise scale；
- KL 拒绝更新次数。

P1 的 KL 保护发生在 optimizer step 之前。若候选 minibatch 已超过阈值，
该步不会修改模型参数。这比“先更新、再发现 KL 太大”更符合保护目的。

目前的主要证据仍是单 seed。即使训练日志稳定，也不能把单 seed 的排序
写成普遍结论；多 seed 均值、方差和置信区间仍是后续重要工作。

## 7. 如何解释某一天的决定

回测完成后运行：

```bash
python explain_decision.py \
  --run-dir runs/<run_name> \
  --date YYYY-MM-DD \
  --out runs/<run_name>/decision_YYYY-MM-DD.md
```

输出会列出：

- 决策日和收益实现日；
- 现金、总敞口、净敞口、多头和空头敞口；
- 最大多头与空头仓位；
- scorer 对动作的 L1 改变量；
- scorer 对每个 latent action 维度的平均绝对改变量；
- 固定策略输出时，直接 scorer 映射造成的目标权重 L1 改变量；
- 目标与实际执行差距；
- 交易成本及每个奖励分项；
- 明确标注哪些量是事后 outcome diagnostics。

这里的 scorer counterfactual 只隔离推理时的直接映射，不能隔离 scorer
参与训练后对策略参数造成的长期影响。这不是把神经网络变成完全透明的
线性模型，而是提供一个可审计的 decision-level accounting trail。

## 8. 如何证明实验可复现

每个训练和评估目录写入 manifest，包含：

- 完整命令和有效配置；
- Python、PyTorch、NumPy 和设备版本；
- 市场数据、scorer bundle、checkpoint 和结果文件 SHA-256；
- 核心源代码 SHA-256；
- 模型实际使用的资产顺序和 ticker；
- 信息时序、奖励定义和 turnover 口径。

训练开始与训练完成分别保留 `training_manifest_start.json` 和
`training_manifest.json`，防止退火后的最终配置覆盖初始超参数证据。

## 9. 必须主动承认的限制

- 股票池是固定的大盘股集合，存在 survivorship bias。
- 流动性约束使用执行日成交量代理，不是滞后 ADV 预测、订单簿或内生冲击模型。
- PPO 训练使用随机 64 步终止 episode，而年度回测是连续路径。
- 没有完整建模融券费、滑点不确定性和停牌等市场机制。
- 当前主要 RL 比较仍以单 seed 为主。
- 2025 已被早期无效实验观察过，因此只能称 holdout re-evaluation，
  不能称 pristine sealed test。
- scorer 在 2024 和 2025 的排名不稳定，不能宣称某种 scorer 普遍最优。

这些限制不是“项目失败”，而是结论的有效边界。答辩中主动说明边界通常
比用过强语言保护结果更可信。
