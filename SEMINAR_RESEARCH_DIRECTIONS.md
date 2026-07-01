# RL Seminar Research Directions for FPPO

Date: 2026-06-16

## 1. Project Background

This project is intended for a German university master's seminar in reinforcement learning. Therefore, the central contribution should not merely be "a trading model with good backtest performance." The stronger seminar framing is:

> How should portfolio management be formulated as a reinforcement learning problem, and how can PPO be made reliable in a realistic trading simulator?

The current codebase already implements a working PatchTST-PPO portfolio allocation system:

- State: market feature window, previous weights, wealth, drawdown, cash age, turnover, and previous cost diagnostics.
- Action: unconstrained actor output transformed into cash, long-side distribution, short-side distribution, and short intensity.
- Reward: net log-wealth change after trading costs, with cash, drawdown, turnover, and lightweight long/short separation shaping.
- Shorting remains available in the action space, but the default setup no longer forces a target short exposure; PPO should learn to short only when it improves the net reward.
- Transition: execute portfolio weights at time `t`, receive next-period return from `t -> t+1`, update wealth, drawdown, transaction costs, and environment state.
- Algorithm: PPO actor-critic with GAE, clipped policy objective, value loss, entropy bonus, and PatchTST market encoder.

The project runs end to end and produces agent/baseline backtests. The current
P1-corrected 2024 benchmark comparison is:

| Strategy | Total Return | Sharpe | Max Drawdown |
| --- | ---: | ---: | ---: |
| PPO, `lambda_turnover=0.0006` | 0.2160 | 2.0770 | -0.0571 |
| Buy-and-Hold | 0.2293 | 1.9217 | -0.0680 |
| Equal Weight | 0.2131 | 1.8675 | -0.0628 |
| Risk Parity | 0.1772 | 1.8102 | -0.0546 |
| Min-Vol | 0.1609 | 1.6593 | -0.0484 |

However, the strongest academic opportunity is not simply improving total return. The current diagnostic signals suggest algorithmic and environment-design questions:

- `sigma_stat` reaches the upper bound, suggesting exploration control is weak.
- `turnover_mean` is high, suggesting the learned policy trades aggressively.
- The simulator has transaction costs and market-impact proxy, but can still be made more realistic.
- Reward design strongly determines what PPO learns, so reward correctness is part of the algorithmic contribution.

## 2. Revised Seminar Focus

For a reinforcement learning seminar, the project should be framed around three questions:

1. Is the portfolio-management MDP correctly specified?
2. Is the trading simulator realistic enough to provide meaningful feedback to the agent?
3. Is PPO implemented and stabilized well enough for this noisy financial environment?

This makes the project less like a generic financial prediction exercise and more like a proper RL study.

## 3. Literature Anchor Points

| Paper | Relevance to This Seminar |
| --- | --- |
| Schulman et al. (2017), "Proximal Policy Optimization Algorithms" | Core PPO objective, clipping, stable policy updates. |
| Jiang et al. (2017), "A Deep Reinforcement Learning Framework for the Financial Portfolio Management Problem" | Classic portfolio-management MDP framing, portfolio vector memory, transaction-cost-aware reward. |
| Liu et al. (2020/2021), FinRL papers | Practical financial RL environment design, trading costs, modular train-test workflow. |
| Liu et al. (2022), FinRL-Meta | Benchmarking, market environments, realistic frictions, reproducibility concerns. |
| Nie et al. (2022), PatchTST | Justification for patch-based time-series representation, although not the main RL contribution. |
| Wang et al. (2023), CVaR risk-sensitive RL | Motivation for risk-aware objectives under downside risk. |
| Wang et al. (2024), OCE risk-sensitive RL | Broader risk-measure framing; useful as theoretical motivation. |

The reading list supports a seminar argument that combines portfolio-RL environment design, PPO correctness, and realistic financial feedback.

## 4. Three Algorithm-Centered Schemes

### Scheme A: Correct and Realistic Trading Simulator

Core idea: improve the environment transition and simulator so that the agent receives realistic feedback. In finance, the environment is not just a data iterator; it defines what "learning" means.

Possible implementation:

- Audit the time order:
  - state at time `t` uses only information up to `t`;
  - action is executed at `price[t]`;
  - reward is based on `returns[t+1]`.
- Make transaction costs scale consistently with wealth or notional exposure.
- Add a liquidity constraint:
  - cap trade size by a fraction of ADV;
  - penalize or reject infeasible trades.
- Add short-side realism:
  - borrow cost for short positions;
  - max short exposure;
  - optional no-shorting variant.
- Ensure portfolio weights drift correctly during holding periods, especially in baselines.
- Add simulator unit tests for wealth update, transaction cost, drawdown, and no-lookahead behavior.

Advantages:

- Very strong fit for an RL seminar because environment correctness is central to MDP design.
- Makes the project academically defensible even if performance changes.
- Produces clear before/after tests: same PPO, more realistic simulator.
- Reduces the risk that good backtest results come from unrealistic assumptions.

Disadvantages:

- May reduce the agent's headline return after more realistic frictions.
- Requires careful explanation of financial mechanics.
- Some realism choices, such as borrow cost or liquidity cap, require assumptions.

Best seminar framing:

> Building a realistic market simulator for PPO-based portfolio allocation.

Suggested research question:

> How do transaction costs, liquidity constraints, and short-selling frictions affect PPO portfolio policies?

Recommended experiments:

- Base simulator vs simulator with liquidity cap.
- Base simulator vs simulator with short borrow cost.
- Base simulator vs simulator with stricter transaction-cost scaling.
- Compare changes in return, Sharpe, drawdown, turnover, and cost rate.

### Scheme B: Reward Design and PPO Stability

Core idea: improve the reward and PPO training dynamics so that the learned policy is stable, less overactive, and better aligned with risk-adjusted performance.

Possible implementation:

- Add turnover penalty:
  - `wealth_next = wealth * gross_return - transaction_cost`.
  - `reward = net_log_wealth_change - drawdown_penalty - lambda_turnover * L1_weight_change`.
  - Transaction cost is already included in net wealth and must not be subtracted a second time.
- Add a volatility or downside-risk penalty over recent returns.
- Add reward normalization or clipping before GAE.
- Add entropy annealing:
  - high exploration early;
  - lower exploration later.
- Add `sigma_max` schedule or lower final `sigma_max`.
- Log PPO diagnostics:
  - approximate KL;
  - clip fraction;
  - policy entropy;
  - explained variance of value function.
- Add optional KL early stopping during PPO updates.

Advantages:

- Directly addresses current observed issues: high turnover and `sigma_stat = 1.0`.
- Algorithmically meaningful while still feasible.
- Easy to evaluate through ablation experiments.
- Keeps the current model architecture intact.

Disadvantages:

- Reward shaping can overfit if penalties are tuned only for one dataset.
- Reducing exploration too much can cause premature policy collapse.
- Risk penalties can lower total return while improving stability.

Best seminar framing:

> Stabilizing PPO for portfolio allocation through reward design and exploration control.

Suggested research question:

> Can reward shaping and PPO stabilization reduce excessive trading while preserving risk-adjusted performance?

Recommended experiments:

- Base PPO.
- PPO + turnover penalty.
- PPO + entropy annealing.
- PPO + lower `sigma_max`.
- PPO + turnover penalty + entropy/sigma schedule.

Primary metrics:

- Sharpe ratio.
- Max drawdown.
- Total return.
- Turnover.
- Transaction cost.
- Policy entropy / sigma.
- PPO approximate KL and clip fraction.

### Scheme C: PPO Correctness, Ablation, and MDP Validation

Core idea: verify that the PPO algorithm and MDP formulation are correct through controlled tests and ablations. This is less flashy than a new architecture, but very strong for a reinforcement learning seminar.

Possible implementation:

- Add unit tests for:
  - action-to-weight mapping;
  - cost calculation;
  - environment step;
  - done/reset behavior;
  - GAE shape and terminal masking;
  - PPO ratio/log-prob consistency.
- Add sanity-check environments:
  - zero-return market should not create wealth;
  - single asset with positive constant return should learn long exposure;
  - prohibit transaction costs and check if policy trades more.
- Add ablation variants:
  - without PatchTST, using a simple MLP encoder;
  - without shorting;
  - without transaction costs;
  - without drawdown penalty;
  - different random seeds.
- Add temporal train/test split or walk-forward split.

Advantages:

- Directly answers whether the algorithm implementation is credible.
- Excellent fit for a course focused on reinforcement learning.
- Helps separate model improvement from simulator artifacts.
- Reduces overclaiming from a single backtest.

Disadvantages:

- May feel more like engineering validation unless framed carefully.
- Requires multiple runs and careful tables.
- Does not necessarily produce a new best-performing agent.

Best seminar framing:

> Validating PPO and MDP design for portfolio management under realistic market frictions.

Suggested research question:

> Which parts of the PPO portfolio pipeline drive performance: the simulator, the reward, the action constraints, or the temporal encoder?

Recommended experiments:

- Base FPPO.
- FPPO without shorting.
- FPPO without transaction costs.
- FPPO without drawdown penalty.
- FPPO with simple MLP encoder instead of PatchTST.
- FPPO across 3 seeds.

## 5. Comparison of the Three Schemes

| Criterion | Scheme A: Simulator | Scheme B: Reward/PPO Stability | Scheme C: PPO/MDP Validation |
| --- | --- | --- | --- |
| Fit to RL seminar | Very High | Very High | Very High |
| Implementation difficulty | Medium | Medium | Medium |
| Academic defensibility | Very High | High | Very High |
| Chance of improving headline return | Uncertain | Medium | Uncertain |
| Chance of improving credibility | Very High | High | Very High |
| Main risk | More realism can reduce returns | Reward tuning can overfit | Many experiments needed |
| Best contribution type | Environment/MDP contribution | Algorithm-training contribution | Verification/ablation contribution |

## 6. Recommended Final Direction

I recommend combining Scheme A and Scheme B, with Scheme C as the evaluation backbone.

The cleanest seminar topic is:

> Simulator-Aware PPO for Portfolio Management under Market Frictions

Alternative title:

> Improving the MDP and Reward Design of PPO-Based Portfolio Allocation

Recommended research question:

> How do realistic market frictions and reward design choices affect the stability and performance of PPO in portfolio allocation?

Core contribution:

- Formalize the portfolio problem as an MDP.
- Improve simulator realism through transaction, liquidity, and short-selling frictions.
- Stabilize PPO with turnover-aware reward design and exploration control.
- Validate the algorithm through ablations and baseline comparisons.

## 7. Correctness-Preserving Legacy Comparison

The early GitHub-style FPPO run produced a much stronger wealth curve than the current stricter version. This does not automatically mean the old setup is better: the old setup also used looser simulator assumptions and fewer PPO/reward constraints. For the seminar, the clean question is therefore:

> Did the newer realism and stabilization constraints reduce performance, or did the old performance depend on less defensible execution assumptions?

To answer this without breaking the MDP foundation, the project now includes a correctness-preserving constraint ablation runner:

```bash
python run_constraint_ablation.py --out-dir runs/constraint_ablation_main
```

The runner keeps the following correctness fixes unchanged:

- no-lookahead state construction;
- GAE terminal masking;
- PPO ratio/log-prob formulation;
- wealth-scaled execution;
- current portfolio weights recomputed from shares, prices, and wealth;
- relative data paths and side-effect-free package imports.

It then compares four variants:

| Variant | Purpose |
| --- | --- |
| `current_default` | Current academically cleaner setup with realism, reward shaping, and PPO stabilizers. |
| `no_extra_penalty` | Turns off drawdown/turnover shaping, liquidity cap, and impact cost while preserving corrected execution. |
| `legacy_exploration` | Adds old-style high exploration: `sigma_max=1`, no sigma annealing, and no target-KL early stop. |
| `legacy_short_knobs` | Adds the old short controls: `s_min_frac=0.1` and `short_target_frac=0.1`. |

The output files are:

- `constraint_ablation_summary.csv`: numeric comparison of wealth, return, Sharpe, drawdown, turnover, cost, cash, short exposure, sigma, approximate KL, and clip fraction.
- `constraint_ablation_wealth.png`: direct wealth-curve comparison.
- `constraint_ablation_turnover_cost.png`: turnover and cumulative cost comparison.
- `constraint_ablation_decision_note.md`: automatic first-pass interpretation using the decision rules below.

Decision rules:

- If `no_extra_penalty` recovers most of the old performance, the main bottleneck is reward/realism constraints.
- If `legacy_exploration` recovers most of the old performance, PPO exploration or KL/annealing may be too conservative.
- If `legacy_short_knobs` recovers most of the old performance, old short-side constraints helped performance but need careful justification.
- If none recover the old performance, the old high wealth likely depended on old execution semantics, so it should not be used as the main academic result.

This experiment is useful for the report because it avoids the weakest argument, "the old curve was higher, so remove constraints." Instead, it frames the result as a controlled RL/MDP diagnosis: performance is evaluated only after preserving the mathematically correct transition and execution semantics.

This direction keeps the project algorithm-centered. The model architecture, including PatchTST, becomes a component, while the seminar contribution becomes the RL formulation and learning dynamics.

## 7. Proposed MDP Definition for the Report

### State

At time `t`, the state should contain:

- recent market feature window;
- previous portfolio weights;
- previous wealth;
- running peak wealth;
- drawdown;
- previous turnover;
- previous transaction-cost diagnostics;
- optional liquidity and volatility features.

### Action

The action is a continuous vector transformed into:

- cash allocation;
- long-side asset distribution;
- short-side asset distribution;
- short exposure intensity.

This is useful because PPO can emit unconstrained Gaussian actions while the portfolio layer enforces leverage and allocation constraints.

### Transition

The simulator maps:

```text
(state_t, action_t, market_{t+1}) -> state_{t+1}
```

The transition includes:

- execution at current prices;
- transaction cost and market-impact calculation;
- portfolio wealth update from next-period returns;
- drawdown and running peak update;
- done/reset logic.

### Reward

The wealth transition and base environment reward are:

```text
W_{t+1} = W_t * gross_{t+1} - transaction_cost_t
r_env_t = log(W_{t+1}) - log(W_t)
          - drawdown_penalty
          - cash_penalty
          - lambda_turnover * L1_weight_change
```

Transaction cost enters exactly once through `W_{t+1}`. The training objective
may additionally subtract:

- short exposure violations;
- long/short overlap.

The code reports both the reward's full L1 weight change and the conventional
one-way turnover, defined as half of the L1 change. This makes the reward
interpretable as risk- and friction-adjusted log-wealth growth without
double-counting execution cost.

## 8. Implementation Roadmap

### Step 1: Simulator Correctness

- Add tests for no-lookahead timing. Implemented in `tests/test_core_correctness.py`.
- Add tests for wealth update and transaction costs. Implemented in `tests/test_core_correctness.py`.
- Add zero-return sanity test. This confirms that the simulator does not create reward or wealth when all returns and costs are zero.
- Add single-rising-asset sanity test. This confirms that risky exposure receives higher reward than cash in the simplest positive-return market.
- Add liquidity-cap sanity test. This confirms that one-step share changes are capped by an ADV participation limit before wealth and reward are computed.
- Verify buy-and-hold drift and rebalanced baselines.
- Document the MDP in the report.

### Implemented Simulator Realism: Liquidity Cap

The simulator now includes an ADV participation limit through `--adv-participation-limit`.
The default value is `0.05`, meaning a single asset trade cannot execute more than 5% of current volume in one environment step.

Implementation logic:

- The policy still proposes a target portfolio weight.
- The simulator converts the target weight into target shares.
- The desired share change `dq` is clipped by `adv_participation_limit * volume[t]`.
- Actual executed shares are converted back into actual portfolio weights.
- Wealth, reward, turnover, transaction costs, and next state use the actual executed weights.

This is not treated as a full ablation experiment in the current seminar plan. Its role is methodological: it makes the environment transition more realistic, so the PPO reward is based on executable trading behavior rather than unconstrained target weights.

Literature motivation:

- Jiang et al. (2017) supports transaction-cost-aware portfolio RL.
- FinRL and FinRL-Meta support market frictions, liquidity, and realistic financial RL environments.
- ABIDES-Gym supports the broader idea that realistic market simulation is important for RL trading experiments.
- Patterson et al. (2023) supports careful environment and evaluation design before making empirical RL claims.

### Step 2: PPO Diagnostics

- Log entropy, approximate KL, clip fraction, and value explained variance. Implemented in `ppo_update()` and written to `logs.csv`.
- Add PPO KL early stopping through `--target-kl`. This prevents a PPO update from continuing once the approximate KL is already too large.
- Add turnover-aware reward shaping through `--lambda-turnover`. This directly penalizes excessive reallocation after the simulator computes actual executed weights.
- Training plots are generated by `reporting.make_report()`:
  - `plots/train_ppo_update_diagnostics.png` for `approx_kl` and `clip_fraction`;
  - `plots/train_entropy_value_fit.png` for `policy_entropy` and `value_explained_var`.
  - `plots/train_liquidity.png` for liquidity clipping and max ADV participation.
- Check whether policy updates are too aggressive or too noisy.
- Track `sigma_stat` over training.

Useful interpretation:

| Diagnostic | Meaning |
| --- | --- |
| `approx_kl` | Distance between old and updated policy; large values suggest unstable updates. |
| `clip_fraction` | Fraction of minibatch samples clipped by PPO; high values suggest overly aggressive updates. |
| `policy_entropy` | Randomness of the action distribution; useful for monitoring exploration. |
| `value_explained_var` | How much of return variance is explained by the value function. |
| `kl_early_stop_count` | Whether the PPO update was stopped early because approximate KL exceeded `target_kl`. |
| `pen_turnover_mean` | Reward penalty from portfolio reallocation; useful for checking whether turnover control is active. |

### Step 3: Market-Friction Ablation

- Add `cost_scale` to `Config`.
- Add CLI flag `--cost-scale`.
- Run the regular simulator with `--cost-scale 1`.
- Run the no-transaction-cost ablation with `--cost-scale 0`.
- Compare return, turnover, cost, drawdown, and PPO diagnostics.

P1-corrected comparison artifacts:

| Artifact | Purpose |
| --- | --- |
| `runs/cost_ablation_p1_fixed/summary/cost_ablation_panel.png` | Main report figure: wealth, drawdown, turnover, and cumulative cost. |
| `runs/cost_ablation_p1_fixed/summary/wealth_cost_ablation.png` | Clean wealth-only figure for slides. |
| `runs/cost_ablation_p1_fixed/summary/metrics_cost_ablation.png` | Compact metrics table as a figure. |
| `runs/cost_ablation_p1_fixed/summary/cost_ablation_summary.csv` | Numeric table for the written report. |

Current ablation result:

| Variant | Final Wealth | Total Return | Sharpe | Max Drawdown | Mean Turnover | Total Cost Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| With Costs | 1.2884 | 0.2884 | 1.9242 | -0.0920 | 0.2709 | 0.0019 |
| No Costs | 1.2904 | 0.2904 | 1.9356 | -0.0919 | 0.2709 | 0.0000 |

Recommended report placement:

- Use `cost_ablation_panel.png` as the main ablation figure in the Results section.
- Use the numeric table above or `metrics_cost_ablation.png` next to the figure.
- Keep zero-return and single-rising-asset sanity checks as a small validation table, not as large plots.
- Use PPO diagnostics as training-health plots, not as the headline result.

Example commands:

```bash
python run_fppo.py \
  --data-path data/market_2015_2025/train.csv \
  --test-data-path runs/scorer_ordered_p1_fixed/development_with_context.csv \
  --selection-score-path data/ppo_selection_scores.npz \
  --run-dir runs/cost_ablation_p1_fixed/with_costs \
  --backtest \
  --checkpoint runs/scorer_ordered_p1_fixed/trainable_hybrid/checkpoint.pt \
  --device cpu \
  --cost-scale 1

python run_fppo.py \
  --data-path data/market_2015_2025/train.csv \
  --test-data-path runs/scorer_ordered_p1_fixed/development_with_context.csv \
  --selection-score-path data/ppo_selection_scores.npz \
  --run-dir runs/cost_ablation_p1_fixed/no_costs \
  --backtest \
  --checkpoint runs/scorer_ordered_p1_fixed/trainable_hybrid/checkpoint.pt \
  --device cpu \
  --cost-scale 0

python run_ablation.py \
  --with-cost-dir runs/cost_ablation_p1_fixed/with_costs \
  --no-cost-dir runs/cost_ablation_p1_fixed/no_costs \
  --out-dir runs/cost_ablation_p1_fixed/summary
```

### Step 4: Reward and Exploration Improvements

- Add `lambda_turnover`. Implemented.
- Add PPO `target_kl` early stopping. Implemented.
- Disable forced short target by default. Implemented. Short exposure is now treated as a learned capability, not a required objective.
- Add entropy annealing and `sigma_max` schedule. Implemented.
- Scale execution by current wealth and recompute current weights from live shares before each trade. Implemented.
- Log sampled-vs-mean action mismatch diagnostics for short exposure, turnover, cash, and short intensity. Implemented.
- Add counterfactual mean-action reward decomposition. Implemented. This separates whether reward/cost/turnover discourage trading or whether the deterministic policy lacks directional exposure.
- Run base vs modified PPO.

Current implementation defaults:

| Parameter | New Default | Reason |
| --- | ---: | --- |
| `sigma_max` | `1.0` | Restores enough early exploration to test directional policies. |
| `sigma_max_final` | `0.7` | Retained as the implementation default pending multi-seed confirmation; the P1 single-seed study found a gain at 0.35 but does not justify a global default change. |
| `anneal_iters` | `200` | Slower annealing avoids shutting exploration down too early. |
| `target_kl` | `0.05` | Relaxed PPO update bound; still monitored by `approx_kl` and `clip_fraction`. |
| `short_target_frac` | `0.0` | Shorting remains a learned capability, not a forced objective. |

Interpretation: this is not a rollback of simulator realism. The transition remains wealth-scaled, no-lookahead, and liquidity-aware. The change is specifically an algorithmic one: PPO is allowed to explore more aggressively while diagnostics continue to monitor whether policy updates become unstable.

Historical full run with the relaxed PPO defaults:

> **P0 validity note:** the following run used an in-sample backtest and is
> retained only as development history. It must not be cited as out-of-sample
> evidence. The former P0 replacement is also superseded; use
> `runs/ppo_tuning_p1_fixed/` for the current corrected comparison.

| Strategy | Total Return | Sharpe | Max Drawdown |
| --- | ---: | ---: | ---: |
| Agent (`runs/fppo_relaxed_ppo_20260617`) | 0.3645 | 0.9688 | -0.1862 |
| Buy-and-Hold | 0.2796 | 0.8055 | -0.2012 |
| Equal Weight | 0.2843 | 0.7878 | -0.2029 |
| Risk Parity | 0.3952 | 1.1074 | -0.1537 |
| Min-Vol | 0.2489 | 0.8319 | -0.1461 |

Interpretation of this run:

- Relaxing PPO exploration substantially improves the current strict setup: final wealth rises to about `1.356`, compared with about `1.21` in the stricter reward-diagnostic run.
- The agent now beats buy-and-hold and equal-weight on return and Sharpe, but still does not beat risk parity.
- The remaining gap is not mainly caused by liquidity clipping, because liquidity diagnostics remain near zero.
- The next algorithmic target should be reducing unnecessary turnover and improving cross-sectional asset selection, not removing simulator correctness fixes.

Before making another PPO code change, the next diagnostic step is a compact tuning ablation:

```bash
python run_ppo_tuning_ablation.py \
  --out-dir runs/ppo_tuning_p1_fixed \
  --data-path data/market_2015_2025/train.csv \
  --test-data-path data/market_2015_2025/valid.csv
```

This runner compares:

| Variant | Purpose |
| --- | --- |
| `relaxed_default` | Current relaxed PPO reference. |
| `sigma_final_035` | Tests whether final exploration/noise should be lower. |
| `sigma_final_050` | Tests an intermediate final exploration level. |
| `turnover_0006` | Tests moderate turnover control. |
| `turnover_001` | Tests stronger turnover control. |
| `long_only_relaxed` | Tests whether shorting is necessary under the improved PPO schedule. |

The output artifacts are:

- `ppo_tuning_summary.csv` for metrics and training diagnostics.
- `ppo_tuning_wealth.png` for wealth-curve comparison.
- `ppo_tuning_turnover_drawdown.png` for turnover and drawdown comparison.
- `ppo_tuning_decision_note.md` for a first-pass interpretation.

P1-corrected PPO tuning result (`runs/ppo_tuning_p1_fixed`):

| Variant | Total Return | Sharpe | Max Drawdown | Eval Turnover |
| --- | ---: | ---: | ---: | ---: |
| `relaxed_default` | 0.2053 | 1.8951 | -0.0652 | 0.1097 |
| `sigma_final_035` | 0.2261 | 2.0693 | -0.0653 | 0.1257 |
| `sigma_final_050` | 0.2060 | 1.8737 | -0.0648 | 0.0625 |
| `turnover_0006` | 0.2160 | 2.0770 | -0.0571 | 0.1066 |
| `turnover_001` | 0.1947 | 1.8467 | -0.0601 | 0.1174 |
| `long_only_relaxed` | 0.1823 | 1.7260 | -0.0643 | 0.0627 |
| Risk Parity baseline | 0.1772 | 1.8102 | -0.0546 | n/a |

Decision:

- Treat `turnover_0006` and `sigma_final_035` as multi-seed follow-up
  candidates rather than immediately changing defaults from one seed.
- The intermediate sigma did not preserve the low-noise gain, and the stronger
  turnover penalty reduced performance.
- The long-only result no longer supports removing shorting from the action
  space.
- The corrected study no longer supports the earlier claim that risk parity
  dominates PPO on the 2024 development period.

That diagnosis is now implemented as a lightweight code path rather than only a future idea:

- `selection_bias_scale` adds a learned per-asset score as a bias to the long/short action logits while keeping the PatchTST encoder, PPO objective, and simulator unchanged.
- `selection_topk` optionally restricts the long side to the top-k scored assets without changing the environment transition.
- Training and backtest logs now record `selection_ic`, `topk_hit_rate`, `active_assets`, and `long_score_dispersion`, so asset-selection quality can be discussed directly in the seminar.
- `python run_selection_ablation.py --out-dir runs/selection_ablation_main --data-path /Users/luozijian/Desktop/PPO/train.csv` now runs the first controlled comparison between:
  - `current_default`
  - `selection_bias_only`
  - `selection_bias_topk5`

Interpretation rule:

- If `selection_bias_only` improves Sharpe or selection diagnostics without destabilizing turnover or drawdown, keep it as the next default candidate.
- If only `selection_bias_topk5` helps, frame it as a stronger sparsity prior rather than a general PPO improvement.
- If neither helps, the next step should be a larger representation change, not more PPO schedule tuning.

### Step 5: Ablation Experiments

Suggested ablation table:

| Variant | Purpose |
| --- | --- |
| Base FPPO | Current reference model |
| FPPO without Transaction Costs | Tests simulator friction through `--cost-scale 0` |
| FPPO + Turnover Reward | Implemented through `--lambda-turnover` |
| FPPO + Sigma Schedule | Tests exploration control |
| FPPO without Shorting | Tests action-space contribution |
| FPPO with MLP Encoder | Tests whether PatchTST matters |

Minimal experiment package for the seminar:

| Item | Status | Why It Is Included |
| --- | --- | --- |
| PPO diagnostics | Implemented | Standard PPO health check. |
| Zero-return sanity test | Implemented | Proves the environment does not generate artificial gains. |
| Single-rising-asset sanity test | Implemented | Proves the reward prefers the obvious correct action in a simple market. |
| No-cost vs cost ablation | Implemented with plots | Shows how market frictions affect the learned policy. |
| Multi-seed stability | Optional light extension | Recommended only for the final model if time allows. |

## 9. Suggested Report Structure

1. Introduction: portfolio allocation as sequential decision-making.
2. Related work: PPO, financial portfolio RL, market simulators, risk-aware RL.
3. MDP formulation: state, action, transition, reward, constraints.
4. Simulator design: transaction costs, market impact, liquidity, shorting.
5. PPO implementation: actor-critic, GAE, clipping, entropy, diagnostics.
6. Experiments: data, baselines, ablations, metrics.
7. Results: performance, turnover, drawdown, policy stability.
8. Discussion: what made PPO work or fail, limitations, future work.

## 10. P1-Corrected 2025 Holdout Re-evaluation

The P0 audit found execution-day information leakage in the external scorer and
an off-by-one error in performance metrics. P1 retains those corrections and
adds unified reward accounting, pre-step KL rejection, tied-rank handling, and
decision-level diagnostics. The trainable hybrid was selected from the
corrected 2024 scorer comparison, and all model artifacts were frozen before
the 2025 re-evaluation.

| Model | Total Return | Sharpe | Max Drawdown |
| --- | ---: | ---: | ---: |
| Trainable Hybrid PPO | 0.2385 | 1.1872 | -0.1845 |
| Ridge PPO | 0.2250 | 1.1657 | -0.1872 |
| Frozen Blend PPO | 0.2152 | 1.0656 | -0.2015 |
| Equal Weight | 0.1841 | 1.1189 | -0.1638 |
| Buy-and-Hold | 0.1692 | 1.0660 | -0.1626 |
| No-Scorer PPO | 0.1688 | 1.0593 | -0.1583 |
| Risk Parity | 0.1160 | 0.8352 | -0.1465 |
| Min-Vol | 0.0109 | 0.1489 | -0.1421 |

The development-selected trainable hybrid achieved the highest total return and
Sharpe in the P1 comparison, while Min-Vol had the smallest drawdown. The
defensible claim is still conditional: the result covers one holdout year and
one main RL seed, and it does not dominate every benchmark on every risk
measure.

Report artifacts:

- `runs/final_2025_p1_fixed/final_2025_summary.csv`
- `runs/final_2025_p1_fixed/final_2025_wealth.png`
- `runs/final_2025_p1_fixed/final_2025_metrics.png`
- `runs/final_2025_p1_fixed/frozen_manifest.json`
- `runs/final_2025_p1_fixed/DECISION_EXAMPLE_2025-06-02.md`

## 11. References and Links

- Schulman et al. (2017), "Proximal Policy Optimization Algorithms": https://arxiv.org/abs/1707.06347
- Jiang et al. (2017), "A Deep Reinforcement Learning Framework for the Financial Portfolio Management Problem": https://arxiv.org/abs/1706.10059
- Nie et al. (2022), "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers": https://arxiv.org/abs/2211.14730
- Liu et al. (2020), "FinRL: A Deep Reinforcement Learning Library for Automated Stock Trading in Quantitative Finance": https://arxiv.org/abs/2011.09607
- Liu et al. (2021), "FinRL: Deep Reinforcement Learning Framework to Automate Trading in Quantitative Finance": https://arxiv.org/abs/2111.09395
- Liu et al. (2022), "FinRL-Meta: Market Environments and Benchmarks for Data-Driven Financial Reinforcement Learning": https://arxiv.org/abs/2211.03107
- Wang et al. (2023), "Near-Minimax-Optimal Risk-Sensitive Reinforcement Learning with CVaR": https://arxiv.org/abs/2302.03201
- Wang et al. (2024), "Risk-Sensitive RL with Optimized Certainty Equivalents via Reduction to Standard RL": https://arxiv.org/abs/2403.06323
