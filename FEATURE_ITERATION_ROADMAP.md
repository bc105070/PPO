# Stock Scorer Feature Iteration Roadmap

Last updated: 2026-06-20

## Objective

Build the stock scorer incrementally. Add one feature block at a time and keep
it only when it improves out-of-sample stock-ranking quality and economically
meaningful portfolio diagnostics.

The untouched 2025 test set must not be used for feature selection. All
iteration decisions are made using the 2024 validation set.

## Fixed Experimental Protocol

Keep these settings unchanged across feature experiments:

- Data universe: the same 50 stocks.
- Train period: 2015-01-02 to 2023-12-21.
- Validation period: 2024-01-02 to 2024-12-23.
- Test period: 2025-01-02 to 2025-12-31.
- Label: five-day forward cross-sectional return rank. Raw forward return is
  retained for economic evaluation.
- Initial models: ridge regression and the same two-layer MLP.
- Random seeds, optimizer, training epochs, and early-stopping rule.
- Transaction-cost assumption used for top-minus-bottom portfolios.
- No-lookahead checks and five-day boundary purge.

Do not change the model architecture and feature block in the same experiment.

## Feature Stages

### F0: Minimal Price and Volume Baseline

Features:

- one-day reversal;
- five-day momentum;
- twenty-day momentum;
- twenty-day realized volatility;
- twenty-day average intraday high-low range;
- twenty-day log-volume shock.

Purpose:

- establish whether the current OHLCV data contains usable cross-sectional
  ranking information;
- provide the simplest baseline for every later feature stage.

Status: `baseline complete; Ridge retained as control, MLP rejected`

Data artifact:

- `data/scorer_f0/train.npz`
- `data/scorer_f0/valid.npz`
- `data/scorer_f0/test.npz`
- `data/scorer_f0/feature_spec.json`

### F1: Market-Relative Features

Add:

- market-relative return;
- rolling market beta.

Purpose:

- distinguish stock-specific strength from broad market direction;
- test whether removing common market movement improves ranking.

Status: `provisionally retained under rank-target Ridge`

Validation result after aligning the supervised target with RankIC:

- F0-aligned Ridge RankIC: `0.0133`; after-cost spread: `0.00397`.
- F1 Ridge RankIC: `0.0211`; after-cost spread: `0.00383`.
- RankIC improves by about 58%.
- After-cost spread declines by about 3.5%.
- Mean turnover rises from `1.340` to `1.392`.

Decision:

- Provisionally retain the full F1 block because the large RankIC improvement
  comes with only a small economic deterioration.
- Reassess F1 after F2 and before opening the 2025 test set.

### F2: Macro Market State

Candidate state variables:

- S&P 500 momentum;
- VIX level;
- Treasury yield change;
- dollar index, gold, and crude oil only in a later F2b extension.

Purpose:

- condition stock scores on the current market regime;
- test whether the usefulness of stock-level signals changes with macro state.

Status: `selected S&P interaction block accepted`

Implementation result:

- Common macro values cannot affect cross-sectional ranking in a linear Ridge
  unless they interact with stock-specific signals.
- F2a therefore interacted S&P momentum, VIX level, and yield change with
  beta-adjusted momentum and rolling beta.
- Only the two S&P momentum interactions improved both RankIC and after-cost
  spread.
- VIX interactions reduced RankIC.
- Yield interactions improved RankIC but materially reduced portfolio spread.
- Dollar, gold, and oil were not added because the core macro ablation already
  showed that indiscriminate macro expansion is harmful.

Selected F2 artifact:

- `data/scorer_f2_selected/`
- `runs/scorer_f2_selected_rank_target/`

### F3: Cross-Asset Risk Structure

Add:

- average rolling stock correlation;
- first rolling PCA loading;
- optionally the first principal component variance share.

Purpose:

- represent common risk and changing correlation structure using a compact
  feature block;
- avoid introducing a full graph model before simple risk structure is tested.

Status: `pending F2`

### F4: Cross-Stock Interaction

Add one of:

- a small cross-stock attention layer;
- a relation-aware layer if reliable sector or company relation data becomes
  available.

Purpose:

- allow each stock score to depend explicitly on other stocks;
- test whether learned cross-sectional interaction adds value beyond engineered
  market and PCA features.

Status: `pending F3`

## Evaluation Metrics

Every stage records:

- Pearson IC;
- Spearman RankIC;
- IC mean and standard deviation;
- ICIR;
- top-minus-bottom return spread;
- spread after transaction costs;
- score turnover;
- top-k turnover;
- validation loss;
- stability across months and seeds.

## Acceptance Rule

Retain a new feature block only if:

- validation RankIC improves directionally and is not driven by one month;
- after-cost top-minus-bottom spread does not deteriorate materially;
- score turnover remains economically executable;
- the improvement is reasonably consistent across seeds;
- no-lookahead and split-boundary tests still pass.

If a stage fails, record the result and continue from the last accepted stage.
Do not silently combine failed feature blocks with later stages.

## Experiment Log

| Date | Stage | Feature set | Model | Seed(s) | RankIC | ICIR | After-cost spread | Turnover | Decision | Artifact |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 2026-06-20 | F0 | Minimal six features | Data preparation | N/A | N/A | N/A | N/A | N/A | Passed data checks | `data/scorer_f0/feature_spec.json` |
| 2026-06-20 | F0 | Minimal six features | Ridge | 42 | 0.0128 | 0.0467 | 0.00290 | 1.112 | Retain as weak control | `runs/scorer_f0/validation_summary.json` |
| 2026-06-20 | F0 | Minimal six features | Two-layer MLP | 42 | 0.0018 | 0.0088 | -0.00039 | 1.560 | Reject | `runs/scorer_f0/validation_summary.json` |
| 2026-06-20 | F1 | F0 + beta-adjusted momentum + rolling beta | Ridge | 42 | 0.0156 | 0.0559 | 0.00208 | 1.188 | Reject combined block | `runs/scorer_f1/decision_note.md` |
| 2026-06-21 | F0 | Minimal six features | Rank-target Ridge | 42 | 0.0141 | 0.0536 | 0.00381 | 1.332 | Replace return-target Ridge | `runs/scorer_f0_rank_target/decision_note.md` |
| 2026-06-21 | F1 | F0 + beta-adjusted momentum + rolling beta | Rank-target Ridge | 42 | 0.0211 | 0.0739 | 0.00383 | 1.392 | Provisionally retain | `runs/scorer_f1_rank_target/decision_note.md` |
| 2026-06-21 | F2 | F1 + selected S&P momentum interactions | Rank-target Ridge | 42 | 0.0275 | 0.0932 | 0.00548 | 1.344 | Accept selected block | `runs/scorer_f2_selected_rank_target/decision_note.md` |
| 2026-06-21 | F2 | Selected F2 | LightGBM regression | 42 | 0.0070 | 0.0344 | 0.00858 | 1.424 | Reject as default; high spread is unstable | `runs/scorer_tree_ablation/tree_scorer_summary.csv` |
| 2026-06-21 | F2 | Selected F2 | LightGBM LambdaRank | 42 | 0.0071 | 0.0308 | 0.00530 | 1.352 | Reject | `runs/scorer_tree_ablation/tree_scorer_summary.csv` |
| 2026-06-21 | F2 | Selected F2 | ExtraTrees | 42 | 0.0076 | 0.0373 | 0.00434 | 1.432 | Reject | `runs/scorer_tree_ablation/tree_scorer_summary.csv` |
| 2026-06-21 | F2 | Selected F2 | Ridge + ExtraTrees rank ensemble | 42 | 0.0199 | 0.0740 | 0.00445 | 1.316 | Reject; lower than Ridge | `runs/scorer_tree_ablation/tree_scorer_summary.csv` |
| 2026-06-21 | Temporal | 60-day causal sequence | PatchTST only | 42 | 0.0217 | 0.0743 | 0.00236 | 0.304 | Reject | `runs/scorer_temporal_ablation/decision_note.md` |
| 2026-06-21 | Temporal | 60-day sequence + selected F2 | PatchTST + F2 | 42 | 0.0228 | 0.0748 | 0.00301 | 0.392 | Reject | `runs/scorer_temporal_ablation/decision_note.md` |
| 2026-06-21 | Temporal | 60-day sequence + selected F2 | TCN + F2 | 42,43,44 | 0.0303 mean | 0.1151 mean | 0.00231 mean | 1.247 mean | Candidate only; unstable and economically weaker | `runs/scorer_temporal_ablation/multiseed_summary.csv` |
| 2026-06-21 | Temporal | Ridge + TCN rank blend | Fixed ensemble | 42,43,44 | 0.0308 mean | 0.1058 mean | 0.00412 mean | 1.243 mean | Reject as default | `runs/scorer_temporal_ablation/multiseed_summary.csv` |
| 2026-06-21 | Temporal | Selected F2 | Portfolio-aligned TCN | 42,43,44 | 0.0149 mean | 0.0548 mean | 0.00393 mean | 1.255 mean | Useful tail signal, not a standalone replacement | `runs/scorer_portfolio_tcn_ensemble/portfolio_tcn_ensemble_summary.csv` |
| 2026-06-21 | Temporal | F2 Ridge + Portfolio-TCN ensemble | 75/25 rank blend | 42,43,44 | 0.0251 | 0.0858 | 0.00607 | 1.288 | Best validation candidate; keep test sealed | `runs/scorer_portfolio_tcn_ensemble/portfolio_tcn_ensemble_summary.csv` |

## Current Decision

F0 training and validation are complete. Ridge is retained as the comparison
control because it has weak positive validation RankIC and positive after-cost
spread. It is not accepted as a stable final scorer: only 6 of 12 validation
months have positive RankIC. The two-layer MLP is rejected because it lowers
RankIC, increases turnover, and produces a negative after-cost spread.

The current accepted scorer is the rank-target Ridge using F0, F1, and the two
selected S&P momentum interaction features from F2. Do not add VIX, yield,
dollar, gold, or oil interactions by default.

The controlled tree-model comparison kept the feature set and validation period
fixed. Ridge remained strongest on RankIC, ICIR, after-cost spread stability,
and score turnover. LightGBM regression produced the largest mean after-cost
spread, but only 48% of rebalance periods were positive and its RankIC fell to
0.0070, indicating that a small number of concentrated outcomes raised the
average. LambdaRank, ExtraTrees, and the Ridge/ExtraTrees ensemble also failed
to exceed Ridge. This result suggests that the immediate bottleneck is not
simply missing nonlinear model capacity.

The temporal experiment found that the existing PatchTST architecture should
not be reused as the stock scorer. Both per-stock PatchTST variants remained
below Ridge. A smaller TCN showed potentially useful temporal information: two
of three seeds exceeded Ridge on RankIC and the three-seed mean rose to 0.0303.
However, its variance was high and its mean after-cost spread was less than
half the Ridge spread. Therefore Ridge remains the default scorer, PatchTST is
rejected for scorer integration, and TCN remains a research candidate that must
be stabilized and given a more top-of-ranking-aware objective before PPO use.

Do not integrate a temporal scorer into PPO yet. The next scorer experiment
should target TCN stability and top-k economic alignment, or proceed to the
compact F3 cross-asset risk block while retaining Ridge as the control.

The advanced ablation completed the Top-K loss, F3, residual TCN, and
cross-stock attention sequence. Top-K TCN with F2 was the only promising
architecture, but its three-seed mean after-cost spread was 0.00244 versus
0.00548 for Ridge, despite a higher mean RankIC of 0.0341. F3 and attention
were rejected. The neural scorer must not be connected to PPO until checkpoint
selection and the training objective are aligned with after-cost top/bottom
returns and the improvement survives multi-seed evaluation.

The follow-up Portfolio-TCN experiment implemented that alignment. Its loss now
includes differentiable long-short portfolio return after estimated turnover
cost, and checkpoint selection combines RankIC, after-cost spread, positive
period fraction, and turnover. This fixed the seed-44 failure mode, but the
standalone three-seed model still did not consistently beat Ridge. A 75% Ridge
and 25% multi-seed Portfolio-TCN rank blend achieved the strongest validation
spread, 0.00607 versus 0.00548 for Ridge, while reducing turnover from 1.344 to
1.288. RankIC declined slightly from 0.0275 to 0.0251. Treat this blend as the
next PPO-input candidate, not as final evidence: the 2025 test set remains
sealed and PPO integration should first expose the blended score as an
additional state feature rather than a hard Top-K trading rule.

The first PPO integration test used the frozen score as a soft action-logit
bias rather than a hard Top-K mask. On 2024 development data, both Ridge and
the 75/25 blend beat PPO without a scorer. Ridge achieved the highest total
return and Sharpe, while the blend reduced turnover and maximum drawdown
relative to Ridge. Therefore standalone scorer metrics are not sufficient to
choose the PPO scorer. A small bias-scale and PPO multi-seed stability test is
required before selecting the final integration.

The integration was subsequently corrected for PPO/scorer asset ordering and a
trainable hybrid residual scorer was tested. The hybrid combines PPO loss, a
one-day cross-sectional rank auxiliary loss, and an anchor penalty around the
frozen 75/25 score. It achieved 0.1762 total return versus 0.1958 for the
correctly aligned frozen blend. Its training RankIC was positive, but the 2024
five-day after-cost scorer spread remained negative and it increased turnover
and drawdown relative to the frozen blend. Keep the frozen blend as the current
candidate and treat hybrid joint training as a rejected first implementation,
not as the default.
