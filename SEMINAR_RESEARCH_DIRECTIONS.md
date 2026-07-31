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
- Backtest market-time plots are generated by `validation.py`:
  - `validation_plots/policy_entropy.png` tracks policy-distribution entropy for each decision date;
  - `validation_plots/sigma_stat.png` tracks the mean action standard deviation for each decision date.
  These are exploration diagnostics, not sampled actions: evaluation still executes the deterministic mean action.
- Check whether policy updates are too aggressive or too noisy.
- Track `sigma_stat` over training.

Useful interpretation:

| Diagnostic | Meaning |
| --- | --- |
| `approx_kl` | Distance between old and updated policy; large values suggest unstable updates. |
| `clip_fraction` | Fraction of minibatch samples clipped by PPO; high values suggest overly aggressive updates. |
| `policy_entropy` | Randomness of the action distribution; useful for monitoring exploration. |
| Market-time `policy_entropy` / `sigma_stat` | Whether exploration uncertainty changes across dates; a flat curve is possible when the learned policy keeps a nearly global noise scale. |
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
- `python run_selection_ablation.py --out-dir runs/selection_ablation_main --data-path data/market_2015_2025/train.csv` runs the first controlled comparison between:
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

## 11. Expanding-Window and Multi-Seed Robustness Evaluation

The single 2025 re-evaluation is insufficient to establish that the observed
Hybrid-versus-Equal-Weight advantage is stable. The final experiment therefore
adds an expanding-window walk-forward protocol and repeats PPO training under
three random seeds.

| Test year | PPO training data | Scorer training data | Scorer validation data | Test data |
| --- | --- | --- | --- | --- |
| 2021 | 2015-2020 | 2015-2019 | 2020, with a five-day label embargo | 2021 |
| 2022 | 2015-2021 | 2015-2020 | 2021, with a five-day label embargo | 2022 |
| 2023 | 2015-2022 | 2015-2021 | 2022, with a five-day label embargo | 2023 |
| 2024 | 2015-2023 | 2015-2022 | 2023, with a five-day label embargo | 2024 |
| 2025 | 2015-2024 | 2015-2023 | 2024, with a five-day label embargo | 2025 |

For each fold, the F2 Ridge and Portfolio-TCN scorer is trained before the
test year. Its 75/25 blend is then frozen while Trainable Hybrid PPO is trained
with seeds 42, 43, and 44. Equal Weight is evaluated in the identical
simulator, with the same dates, transaction-cost model, and execution timing.
The fixed scorer seed isolates PPO-training randomness; scorer-seed uncertainty
is a separate, documented limitation.

The runner writes one paired circular block-bootstrap interval per
year-and-seed comparison. The primary outcome is the Hybrid-minus-Equal-Weight
return and Sharpe difference; the bootstrap interval is reported for terminal
wealth advantage. A confidence interval containing zero is reported as
inconclusive evidence, not as proof of no effect.

Run command:

```bash
python run_walk_forward_evaluation.py \
  --out-dir runs/walk_forward_hybrid_p1 \
  --folds 2021 2022 2023 2024 2025 \
  --ppo-seeds 42 43 44 \
  --skip-existing
```

### 11.1 Results

The completed protocol contains 15 seed-fold backtests. Hybrid PPO exceeded
Equal Weight in total return in 9 of 15 runs (60%), but exceeded it in Sharpe
ratio in 8 of 15 runs (53.3%). The mean return difference across all runs was
+0.0128, while the mean Sharpe difference was -0.0177. The return advantage
therefore did not translate into a consistent risk-adjusted advantage.

| Test year | Hybrid return, mean +/- SD | Equal Weight return | Hybrid Sharpe, mean +/- SD | Equal Weight Sharpe | Mean return difference | Seeds with terminal-wealth bootstrap CI entirely above zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 0.3313 +/- 0.0127 | 0.3617 | 2.1221 +/- 0.0710 | 2.5851 | -0.0304 | 0 / 3 |
| 2022 | -0.1754 +/- 0.0243 | -0.1214 | -0.5797 +/- 0.1009 | -0.4391 | -0.0540 | 0 / 3 |
| 2023 | 0.3578 +/- 0.0352 | 0.2775 | 2.4506 +/- 0.0794 | 2.0718 | +0.0802 | 2 / 3 |
| 2024 | 0.2351 +/- 0.0162 | 0.2011 | 1.8261 +/- 0.0706 | 1.7390 | +0.0340 | 0 / 3 |
| 2025 | 0.2183 +/- 0.0254 | 0.1841 | 1.1679 +/- 0.1163 | 1.1189 | +0.0341 | 0 / 3 |

The model underperformed Equal Weight in the 2021 and 2022 windows, and its
return advantage was positive in 2023--2025. The 2023 result provides the
clearest evidence of an advantage because two of three paired block-bootstrap
intervals excluded zero on the positive side. In 2024 and 2025, every
seed-level terminal-wealth interval included zero. The evidence is therefore
consistent with regime-dependent gains rather than a stable outperformance
claim.

The experiment uses a fixed scorer seed and varies only PPO seeds, so the
reported standard deviations quantify PPO-training randomness conditional on
the per-fold scorer. The 2025 fold remains an exposed corrected holdout
re-evaluation and was not used to select a new configuration.

Report artifacts:

- `runs/walk_forward_hybrid_p1/walk_forward_seed_summary.csv`
- `runs/walk_forward_hybrid_p1/walk_forward_fold_summary.csv`
- `runs/walk_forward_hybrid_p1/walk_forward_advantage.png`
- `runs/walk_forward_hybrid_p1/walk_forward_report.json`

## 12. PatchTST Market-State Encoder Improvement Plan

The canonical implementation and experiment record for this plan is the
M0--M4 section of `FEATURE_ITERATION_ROADMAP.md`. This section is the
report-facing rationale; status, gates, and run artifacts must be updated in
the iteration roadmap first.

### 12.1 Scope and fixed components

This work changes only the market-state encoder used by PPO. The following
components remain frozen throughout the study:

- the 75% Ridge + 25% Portfolio-TCN scorer, including its features, blend
  weights, lag, score files, and checkpoint;
- the scorer-to-action injection mechanism;
- the PPO objective, GAE, clipping, value loss, and deterministic evaluation
  rule;
- the portfolio action space and `knobs_to_weights()` mapping;
- the no-lookahead transition, wealth-scaled execution, transaction costs,
  market impact, and liquidity cap;
- all benchmark implementations and evaluation dates.

The scorer continues to answer **which assets should receive relatively higher
or lower scores**. PatchTST is responsible for **what market regime is present
and how the PPO policy should respond to that regime**. No PatchTST auxiliary
loss is allowed to update the frozen scorer.

### 12.2 Research question and falsification

Research question:

> Can a market-state-supervised PatchTST encoder provide PPO with a more useful
> representation of trend, volatility, and cross-asset dependence than the
> current reward-only encoder, while leaving the frozen stock scorer unchanged?

Expected mechanism:

```text
historical market window
        -> PatchTST market representation
        -> explicit regime auxiliary supervision
        -> more informative state embedding
        -> more state-sensitive PPO mean action and risk controls
        -> improved out-of-sample risk-adjusted performance
```

The hypothesis is rejected if representation diagnostics improve but PPO
performance does not improve across folds and seeds, or if any apparent gain
comes primarily from higher turnover, larger drawdown, or one isolated market
year.

### 12.3 Current encoder limitations

The current encoder:

1. flattens all asset features before temporal patching;
2. applies one Transformer over temporal patches;
3. pools all patches into one global vector;
4. learns primarily through the noisy PPO objective;
5. has no explicit requirement to preserve market trend, volatility, breadth,
   or correlation information.

This is a valid baseline, but it is closer to a temporal compressor than a
purpose-built market-state encoder. Increasing depth alone is not the first
choice because it adds capacity without improving the learning signal.

### 12.4 Target architecture

The implementation is split into two versions so that the first experiment is
small and attributable.

#### Version 1: auxiliary-supervised global PatchTST

```text
x: [batch, time, assets * features]
        -> leakage-safe window normalization
        -> existing PatchTST
        -> global embedding g
        -> PPO actor and critic
        -> training-only market auxiliary heads
```

The PatchTST `forward()` interface remains compatible with the existing PPO
pipeline. The auxiliary heads are used only during training and are not needed
to choose an action during evaluation.

Initial auxiliary targets:

| Target | Definition | Purpose |
| --- | --- | --- |
| Forward market return | Equal-weight market return over the next 5 trading days | Encourage trend/regime information |
| Forward realized volatility | Realized volatility of equal-weight market returns over the next 10 trading days | Encourage risk-state information |
| Forward average correlation | Mean pairwise asset-return correlation over the next 10 trading days | Encourage dependence/regime information |

All continuous targets are standardized using training-split statistics only.
Return uses Huber loss, while log-volatility and Fisher-transformed correlation
use mean-squared error. Targets are masked when their full future horizon would
cross an episode or dataset boundary.

The training objective is:

```text
L_total = L_PPO
        + lambda_return * L_market_return
        + lambda_vol * L_market_volatility
        + lambda_corr * L_market_correlation
```

Suggested initial coefficients after target standardization are:

```text
lambda_return = 0.02
lambda_vol    = 0.05
lambda_corr   = 0.02
```

These are development settings, not final defaults. Gradient logging must
confirm that the auxiliary loss affects PatchTST while leaving the scorer
gradient exactly zero.

#### Version 2: per-asset temporal encoding and cross-stock aggregation

Version 2 is attempted only if Version 1 shows that explicit market-state
supervision improves representation quality and at least one PPO outcome.

```text
x: [batch, time, assets, features]
        -> shared PatchTST applied to each asset
        -> asset embeddings E: [batch, assets, d_model]
        -> lightweight cross-stock attention
        -> global market embedding g
        -> concatenate portfolio state z
        -> PPO actor and critic
```

The shared temporal encoder gives every asset the same feature-extraction
rules. Cross-stock attention then models market breadth, co-movement, and
concentration without changing the frozen scorer. The scorer scores assets;
the new aggregation layer summarizes the market.

### 12.5 Leakage controls

Auxiliary labels contain future information and therefore require a strict
separation between **training targets** and **policy inputs**:

- future targets must never be added to `EnvState`, `x`, `z`, or checkpoint
  inference inputs;
- labels are created by a separate training-target builder indexed by decision
  time;
- labels are consumed only by the auxiliary loss after the policy state has
  been constructed;
- target standardization is fitted on the training split only;
- a target is invalid if its horizon crosses an episode, validation, embargo,
  or test boundary;
- evaluation loads the encoder but does not load or query future labels;
- the existing scorer lag and no-lookahead tests remain unchanged.

### 12.6 Implementation map

| File | Planned change |
| --- | --- |
| `config.py` | Add feature flags, auxiliary horizons, loss coefficients, normalization mode, and encoder version. Defaults preserve the current model. |
| `data.py` | Add a training-only market auxiliary-target builder with boundary masks and train-only normalization statistics. |
| `models.py` | Keep the current `PatchTST`; add optional `MarketAuxHeads` and, later, `PerAssetPatchTSTMarketEncoder`. |
| `ppo.py` | Compute masked auxiliary losses, route gradients only through PatchTST/auxiliary heads, and log each loss and gradient norm. |
| `runner.py` | Instantiate optional modules, version checkpoints, restore backward-compatible checkpoints, and keep scorer parameters frozen. |
| `reporting.py` | Plot auxiliary losses, prediction quality, embedding sensitivity, and PPO market-time diagnostics. |
| `tests/` | Add no-lookahead, boundary-mask, shape, gradient-routing, checkpoint, and deterministic-evaluation tests. |

New code paths must be optional. Existing checkpoints and the current
`PatchTST` path remain runnable without conversion. Experimental artifacts use
new run directories and do not overwrite the frozen scorer or existing final
runs.

### 12.7 Experiment matrix

The experiments are deliberately sequential:

| ID | Encoder variant | Purpose |
| --- | --- | --- |
| E0 | Current PatchTST + mean pooling | Frozen control |
| E1 | Current PatchTST + attention pooling | Test whether temporal pooling is the bottleneck |
| E2 | E1 + leakage-safe window normalization | Test sensitivity to regime/scale drift |
| E3 | E2 + auxiliary market-state losses | Test whether explicit representation supervision helps PPO |
| E4 | Per-asset PatchTST + cross-stock attention + accepted auxiliary losses | Test structured temporal/cross-sectional encoding |

Only one component is added at each step. The frozen scorer bundle, scorer
scores, PPO seed set, simulator, transaction-cost settings, and evaluation
dates must be identical across E0--E4.

Development protocol:

- use walk-forward folds ending before each evaluation year;
- use PPO seeds 42, 43, and 44;
- select architecture and coefficients using development folds only;
- do not use the already exposed 2025 result for iterative tuning;
- label any later 2025 evaluation as a confirmatory re-evaluation rather than
  a pristine holdout.

### 12.8 Evaluation metrics

Representation diagnostics:

- auxiliary target MAE/MSE and out-of-sample correlation;
- market-return direction accuracy;
- embedding variance across dates;
- embedding distance between low- and high-volatility regimes;
- correlation between market-time embedding changes and changes in PPO
  `mu_a`, cash weight, gross exposure, and short intensity.

PPO diagnostics:

- total return, Sharpe, Sortino, and max drawdown;
- turnover and transaction cost;
- `approx_kl`, `clip_fraction`, value explained variance, and policy entropy;
- sampled-versus-mean action gaps;
- variation of `mu_a` and `sigma_a` across market states.

Robustness evidence:

- mean and standard deviation across seeds;
- fold-level win rate against E0;
- paired block-bootstrap interval for terminal-wealth and Sharpe differences;
- comparison with Buy-and-Hold, Equal Weight, Risk Parity, and Min-Vol.

### 12.9 Decision rules

An encoder variant is promoted only if all of the following hold:

1. mean Sharpe improves over E0 in at least three of four development folds;
2. the average Sharpe difference across folds is positive;
3. max drawdown does not deteriorate by more than 2 percentage points on
   average;
4. mean turnover does not increase by more than 15% without a corresponding
   net-return improvement;
5. improvement is observed in at least two of three PPO seeds;
6. scorer outputs and scorer hashes remain identical to E0.

E3 is rejected if auxiliary prediction improves but PPO outcomes do not. E4 is
not implemented if E3 fails, because that would indicate that representation
complexity is unlikely to address the observed bottleneck.

### 12.10 Test plan

Required unit and integration tests:

- normalization uses only values inside the historical state window;
- auxiliary labels match manually calculated synthetic returns;
- future-horizon masks reject split and episode boundary crossings;
- auxiliary targets never appear in policy inputs;
- PatchTST and auxiliary heads receive non-zero gradients;
- frozen scorer parameters receive no gradients and retain identical hashes;
- disabling all new flags reproduces the current encoder output path;
- old checkpoints still load;
- deterministic backtest still uses `mu_a`;
- zero-return and single-rising-asset sanity tests still pass.

Before each experiment:

```bash
python -m pytest -q
```

### 12.11 Delivery sequence

Phase 1:

- implement representation probes for the current PatchTST;
- run E0 and measure whether embeddings and `mu_a` vary across regimes;
- establish a diagnostic baseline before changing the model.

Phase 2:

- implement E1 and E2 behind configuration flags;
- run the three-seed development comparison;
- retain only changes that pass the decision rules.

Phase 3:

- implement training-only auxiliary targets and E3;
- verify leakage masks and scorer-gradient isolation;
- run the same folds and seeds.

Phase 4:

- implement E4 only if E3 provides positive evidence;
- freeze the selected encoder configuration;
- run the final confirmatory evaluation and report uncertainty.

The minimum seminar-suitable contribution is E3: a correctness-preserving,
market-state-supervised PatchTST for PPO with a frozen stock scorer. E4 is an
optional architecture extension, not a prerequisite for completing the
seminar project.

### 12.12 Current Iteration Result

The first matched M3 experiment was completed with PPO seeds 42, 43, and 44.
The scorer, simulator, data split, score bundle, and PPO training protocol
were held fixed. M3's auxiliary targets were valid and its auxiliary loss was
active, while scorer residual diagnostics stayed at zero and all runs finished
without numerical instability. However, the portfolio result did not improve:

| Variant | Total return | Sharpe | Max drawdown | Evaluation turnover |
| --- | ---: | ---: | ---: | ---: |
| Matched M0 frozen-blend control | 0.25284 | 1.73679 | -0.08943 | 0.28357 |
| M2 per-window normalization, seed 42 | 0.24064 | 1.76140 | -0.08560 | 0.24283 |
| M3, seeds 42/43/44 mean +/- std | 0.20548 +/- 0.01675 | 1.51066 +/- 0.18134 | -0.08958 +/- 0.01189 | 0.26366 +/- 0.01015 |

This is a negative result for promoting M3, not a correctness failure. The
auxiliary market-state objectives learned information that did not translate
into better portfolio utility under the current PPO reward and action path.
Therefore the scorer remains unchanged, M3 stays available only behind its
feature flag as a documented diagnostic, and M4 is deferred. The next change
must first investigate target choice or auxiliary-loss scale with a small
diagnostic experiment rather than increasing encoder complexity.

### 12.13 M2.1 Scale-Aware Market-State Extension

M2.1 is an optional follow-up to M2, not a scorer modification. It combines
the normalized PatchTST temporal embedding with six train-standardized,
historical-only market summaries: recent trend, short and full-window
volatility, breadth, cross-sectional dispersion, and mean pairwise
correlation. This preserves the scale information that M2 deliberately removes
while keeping all normalization and market-state construction leakage-safe.

M2.1 is feature-flagged and does not change the default model. Its two-iteration
engineering smoke test completed with a saved training-only normalizer,
deterministic backtest, state-summary logging, and a frozen scorer. It will be
evaluated only after M2 receives seed-43/44 confirmation, using matched M0,
M2, and M2.1 runs on the development period.

That prerequisite is now met. On matched seeds 42, 43, and 44, M2 achieved
mean return `0.22063` versus `0.21667` for M0, mean Sharpe `1.63759` versus
`1.54975`, mean maximum drawdown `-0.08651` versus `-0.09378`, and mean
evaluation turnover `0.25382` versus `0.27587`. The effect is modest, so M2 is
not presented as a definitive performance breakthrough; it is a justified
stable baseline for evaluating whether M2.1's retained raw regime information
adds value.

The matched M2.1 seed-42 result did not pass that test. It achieved return
`0.23992` versus `0.24064` for M2, but its Sharpe decreased from `1.76140` to
`1.57910`, maximum drawdown worsened from `-0.08560` to `-0.10163`, and
evaluation turnover rose from `0.24283` to `0.28268`. The historical-only
state summaries were active and logged correctly, yet did not produce a strong
enough state-dependent risk response. M2.1 is therefore retained as a
documented negative architectural ablation, while M2 remains the selected
market-encoder path.

### 12.14 M2 + Frozen Scorer 2025 Corrected Re-evaluation

The final representative configuration combines M2 (per-window normalized
PatchTST), the frozen 75% Ridge / 25% Portfolio-TCN external score bundle, and
the correctness-preserving PPO simulator. The scorer artifact is fixed; it is
not retrained for the PPO seed. PPO seed 42 was selected on the 2024
development comparison as the representative M2 checkpoint with the highest
observed Sharpe. This is a development-selected representative seed, not a
seed chosen from 2025 performance. PPO seeds and scorer-training seeds are
therefore conceptually separate: seed sensitivity for PPO is assessed with
matched PPO seeds, while scorer-seed sensitivity would require a separate
scorer retraining study.

The deterministic 2025 backtest uses 32 pre-2025 rows only as causal state
context and scores the 249 realized trading transitions from 2025-01-02 to
2025-12-31. It produced the following result:

| Strategy | Total return | Sharpe | Max drawdown | Annual volatility |
| --- | ---: | ---: | ---: | ---: |
| M2 + frozen blend PPO (seed 42) | 21.58% | 1.165 | -17.65% | 18.43% |
| Buy-and-Hold | 16.92% | 1.066 | -16.26% | 16.04% |
| Equal Weight | 18.41% | 1.119 | -16.38% | 16.50% |
| Risk Parity | 11.60% | 0.835 | -14.65% | 14.57% |
| Min-Vol | 1.09% | 0.149 | -14.21% | 13.55% |

The agent's mean one-way turnover was `0.11288` and mean transaction-cost
rate was approximately `0.000007`. The liquidity participation cap did not
bind in this evaluation. This confirms an economically positive 2025
comparison for the development-selected representative checkpoint, but it does
not supersede the multi-seed and walk-forward uncertainty evidence. Because
2025 had been inspected in earlier project iterations, it must be reported as
a **corrected descriptive re-evaluation**, rather than as a pristine sealed
holdout. Reproducible artifacts are in
`runs/final_2025_m2_frozen_blend_seed42/`, including the evaluation manifest,
wealth plot, and per-strategy metrics.

## 13. References and Links

- Schulman et al. (2017), "Proximal Policy Optimization Algorithms": https://arxiv.org/abs/1707.06347
- Jiang et al. (2017), "A Deep Reinforcement Learning Framework for the Financial Portfolio Management Problem": https://arxiv.org/abs/1706.10059
- Nie et al. (2022), "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers": https://arxiv.org/abs/2211.14730
- Liu et al. (2020), "FinRL: A Deep Reinforcement Learning Library for Automated Stock Trading in Quantitative Finance": https://arxiv.org/abs/2011.09607
- Liu et al. (2021), "FinRL: Deep Reinforcement Learning Framework to Automate Trading in Quantitative Finance": https://arxiv.org/abs/2111.09395
- Liu et al. (2022), "FinRL-Meta: Market Environments and Benchmarks for Data-Driven Financial Reinforcement Learning": https://arxiv.org/abs/2211.03107
- Wang et al. (2023), "Near-Minimax-Optimal Risk-Sensitive Reinforcement Learning with CVaR": https://arxiv.org/abs/2302.03201
- Wang et al. (2024), "Risk-Sensitive RL with Optimized Certainty Equivalents via Reduction to Standard RL": https://arxiv.org/abs/2403.06323
