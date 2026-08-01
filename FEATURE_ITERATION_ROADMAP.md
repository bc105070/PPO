# Stock Scorer and PPO Market-Encoder Iteration Roadmap

Last updated: 2026-07-27

## Objective

Build the stock scorer and PPO market encoder incrementally. Add one isolated
change at a time and keep it only when it improves the corresponding
out-of-sample diagnostics and economically meaningful portfolio outcomes.

All scorer iteration decisions are made using the 2024 validation set. The
2025 historical evaluation has already been inspected during the corrected P1
workflow, so it is no longer a pristine sealed test and must not be used to
select the new ModernTCN architecture, gate, residual scale, loss weights, or
checkpoint. It may be reported only as a descriptive historical evaluation
after the full scorer specification is frozen.

## Fixed Experimental Protocol

Keep these settings unchanged across feature experiments:

- Data universe: the same 50 stocks.
- Train period: 2015-01-02 to 2023-12-21.
- Validation period: 2024-01-02 to 2024-12-23.
- Historical evaluation period: 2025-01-02 to 2025-12-31; descriptive only for
  newly designed scorer variants because this period has already been exposed.
- Label: five-day forward cross-sectional return rank. Raw forward return is
  retained for economic evaluation.
- Initial models: ridge regression and the same two-layer MLP.
- Random seeds, optimizer, training epochs, and early-stopping rule.
- Transaction-cost assumption used for top-minus-bottom portfolios.
- No-lookahead checks and five-day boundary purge.

Do not change the model architecture and feature block in the same experiment.

## Architecture Boundary

The stock scorer and the main PatchTST-PPO encoder are separate paths:

```text
main policy path:
market history -> PatchTST -> PPO actor/critic -> portfolio action

auxiliary selection path:
stock sequence + F2 features -> scorer -> lagged cross-sectional score
                                      -> soft PPO action bias / state feature
```

The completed F0--F4 and B-series experiments changed only the auxiliary
selection path. The new M-series experiment changes only the main PatchTST
market-state path. During M0--M4, the accepted 75% Ridge + 25%
Portfolio-TCN scorer, its feature pipeline, blend weights, lag, score bundle,
checkpoint, and scorer-to-action mechanism are frozen. The PPO objective,
portfolio action mapping, reward, transaction-cost model, and execution timing
also remain unchanged unless a later plan explicitly opens them as a separate
factor.

## Scorer Evolution To Date

The scorer was developed incrementally rather than starting from a neural
architecture:

1. **F0 Ridge established the control.** The minimal price/volume features
   produced weak but positive RankIC and after-cost spread. The two-layer MLP
   failed, showing that additional nonlinear capacity alone was not sufficient.
2. **The target was aligned with selection.** Training Ridge on the five-day
   forward cross-sectional rank improved the control relative to return-target
   regression.
3. **F1 and F2 improved the linear scorer.** Market-relative momentum and beta
   were added first. A controlled macro ablation then retained only the two
   S&P momentum interactions; VIX, yield, dollar, gold, and oil expansions were
   not retained. This produced the F2 Ridge control with RankIC `0.0275` and
   after-cost spread `0.00548`.
4. **Generic nonlinear alternatives were rejected.** LightGBM regression,
   LambdaRank, ExtraTrees, and a Ridge/tree ensemble did not jointly improve
   ranking quality, stability, and after-cost economics.
5. **Per-stock PatchTST was tested and rejected as a scorer.** PatchTST-only
   and PatchTST+F2 remained below the F2 Ridge control. This decision applies
   to the auxiliary scorer only; PatchTST remains the main PPO market encoder.
6. **Small TCN exposed complementary temporal signal.** The three-seed mean
   RankIC exceeded Ridge, but standalone after-cost spread and seed stability
   were weaker.
7. **Portfolio-aligned TCN and residual variants were tested.** Top-K and
   differentiable after-cost portfolio objectives improved alignment but did
   not make the standalone neural scorer consistently superior.
8. **A conservative ensemble was the best standalone candidate.** The
   75% Ridge / 25% Portfolio-TCN rank blend increased 2024 after-cost spread to
   `0.00607` and reduced turnover, while slightly lowering RankIC.
9. **PPO integration was audited separately.** An early jointly trainable
   hybrid residual was rejected before the P1 corrections. Under the
   authoritative P1 workflow, the corrected trainable hybrid led the 2024
   development comparison and the descriptive 2025 re-evaluation. The
   bootstrap advantage was not statistically decisive. This supports keeping
   the next architecture experiment isolated from PPO until its standalone
   scorer contribution is identified and frozen.
10. **Main-path PatchTST attention pooling did not pass its first screen.**
    Replacing equal patch averaging with a zero-initialized learned pooling
    query kept the PPO interface and initial output unchanged, but seed 42
    lowered 2024 after-cost return and Sharpe while increasing one-way
    turnover. Do not extend this variant to further seeds without a different
    pooling hypothesis.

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
- Reassess F1 using the 2024 validation evidence only; do not use the already
  exposed 2025 period to revisit this feature choice.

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

Status: `completed; rejected`

### F4: Cross-Stock Interaction

Add one of:

- a small cross-stock attention layer;
- a relation-aware layer if reliable sector or company relation data becomes
  available.

Purpose:

- allow each stock score to depend explicitly on other stocks;
- test whether learned cross-sectional interaction adds value beyond engineered
  market and PCA features.

Status: `initial attention and correlation-graph variants completed; not
accepted over F2 Ridge on after-cost economics`

## Next Architecture Stage: Ridge-Anchored Gated ModernTCN

### Research Question

Can a modern convolutional temporal encoder add stable information to the
accepted F2 Ridge ranking when its contribution is bounded and conditioned on
the same causal S&P 500 regime state already retained by the F2 ablation?

The experiment is falsified if the gated model raises RankIC but fails to
preserve after-cost spread, positive-period fraction, turnover, or multi-seed
stability relative to F2 Ridge and the ungated residual control.

### Expected Mechanism

The model keeps the accepted Ridge score as the stable path and learns only a
bounded temporal correction:

```text
F2 features ---------------------------> Ridge base score

60-day per-stock causal sequence
    -> ModernTCN
    -> concatenate same-date F2 features
    -> bounded residual score delta

causal 20-day S&P momentum state
    -> small gate network
    -> confidence g in [0, 1]

final score = ridge_score + residual_scale * g * tanh(delta)
```

ModernTCN is expected to improve the temporal representation relative to the
existing small TCN. The Ridge anchor prevents the neural branch from freely
discarding the accepted linear ranking. The market gate tests whether the
temporal residual should be trusted differently across market regimes.

The gate uses only the causal 20-day S&P momentum state already underlying the
two accepted F2 interactions: a rolling 252-day z-score, clipped to `[-3, 3]`
and scaled to `[-1, 1]`. VIX, yield, dollar, gold, oil, F3 features, graph
relations, and cross-stock attention are excluded from this experiment.

### Controlled Comparison Groups

| Group | Model | Purpose | Status |
| --- | --- | --- | --- |
| B0 | F2 rank-target Ridge | Accepted economic control | Existing |
| B1 | PatchTST + F2 | Existing temporal Transformer reference | Existing; rejected |
| B2 | Small TCN + F2 | Existing convolutional reference | Existing |
| B3 | ModernTCN + F2 | Isolate the encoder replacement | Seed 42 completed; reject continuation |
| B4 | F2 Ridge + bounded ModernTCN residual | Test whether the Ridge anchor stabilizes B3 | Planned |
| B5 | F2 Ridge + gated bounded ModernTCN residual | Test the incremental value of the market gate over B4 | Planned |

The comparisons are interpreted sequentially:

- `B3 vs B2`: effect of ModernTCN versus the existing small TCN.
- `B4 vs B3`: effect of retaining Ridge as an additive anchor.
- `B5 vs B4`: effect of market-conditioned gating.
- `B5 vs B0`: whether the complete candidate improves the accepted control.

No group adds cross-stock attention. That is a later experiment only if B5
first passes the standalone scorer gate.

### Locked Training Protocol

- Inputs: the existing 60-day causal sequence with the same five temporal
  channels, plus the selected F2 static features.
- Target: five-day forward cross-sectional return rank; raw forward return is
  retained only for economic evaluation and the differentiable portfolio term.
- Seeds: `42`, `43`, and `44`; report every seed and the intent-to-treat mean,
  not the best seed.
- Data: train through 2023-12-21 and select checkpoints only on 2024.
- Loss: keep the existing correlation, rank-regression, Top-K pairwise, and
  differentiable after-cost portfolio components unchanged across B3--B5.
- Checkpoint rule: keep the existing composite of RankIC, after-cost spread,
  positive-period fraction, and turnover unchanged across B3--B5.
- Costs: Top-5 minus Bottom-5 with one-way cost fixed at `10` bps.
- Residual: use the same fixed residual scale for B4 and B5. Do not tune it
  separately for the gated model.
- Gate: one small MLP ending in sigmoid; no attention, mixture of experts, or
  additional macro inputs in this stage.
- Information timing: all sequence, F2, Ridge, and gate inputs end at date
  `t`; any exported score is first tradable by PPO at `t+1` with
  `selection_score_lag=1`.

### Decision Gates

Proceed from B3 to B4 only if ModernTCN produces finite results for all three
seeds and improves either mean RankIC or after-cost spread over the small TCN
without a material deterioration in the other metric.

Proceed from B4 to B5 only if the Ridge anchor improves after-cost spread,
positive-period fraction, or turnover stability over standalone ModernTCN.

Accept B5 as the new standalone scorer candidate only if:

- three-seed mean RankIC is not below F2 Ridge;
- three-seed mean after-cost spread is at least the F2 Ridge value `0.00548`;
- positive-period fraction does not fall below the Ridge control;
- mean one-way turnover does not exceed Ridge by more than 10%;
- the improvement is not explained by a single validation month;
- no seed has negative full-year after-cost spread;
- all no-lookahead, boundary, asset-order, and score-lag checks pass.

If B5 fails, retain the existing frozen 75/25 Ridge / Portfolio-TCN blend and
record the gated experiment as rejected. Do not tune the gate against 2025.

### PPO Integration Gate

Standalone acceptance does not authorize immediate end-to-end training. After
B5 is frozen, run a matched PPO comparison with the main PatchTST-PPO unchanged:

```text
PatchTST-PPO without scorer
PatchTST-PPO + frozen F2 Ridge score
PatchTST-PPO + frozen 75/25 existing blend
PatchTST-PPO + frozen B5 score
```

Use the same PPO seeds, hyperparameters, bias scale, reward, costs, and
evaluation dates. Scores enter only as a lagged soft bias or state feature; no
hard Top-K mask and no jointly trainable scorer are allowed in this stage.

## Main-Path PatchTST Market Encoder: M0--M4

### Scope

This stage asks whether PatchTST can provide PPO with a better representation
of market trend, volatility, and cross-asset dependence. It does not modify or
retrain the scorer.

Locked components:

- the 75% Ridge + 25% Portfolio-TCN scorer;
- scorer features, blend weights, lag, score bundle, and checkpoint;
- scorer-to-action injection;
- PPO objective, GAE, clipping, value loss, and deterministic evaluation;
- action-to-weight mapping and short/cash controls;
- simulator timing, transaction costs, market impact, and liquidity cap;
- benchmark definitions and evaluation dates.

Every M-series run must record the scorer artifact hash. A scorer gradient,
parameter change, score change, or hash mismatch invalidates the experiment.

### Research Question

Can a market-state-supervised PatchTST encoder provide PPO with a more useful
representation than the current reward-only encoder, while leaving the frozen
stock scorer unchanged?

Expected mechanism:

```text
historical market window
    -> PatchTST market representation
    -> explicit regime auxiliary supervision
    -> more informative global state
    -> more state-sensitive PPO mean action and risk controls
    -> better out-of-sample risk-adjusted performance
```

Reject this mechanism if representation diagnostics improve but PPO outcomes
do not improve across folds and seeds, or if the gain is explained by higher
turnover, larger drawdown, or one isolated market year.

### Current Limitation

The current main-path PatchTST flattens asset features before temporal
patching, applies one Transformer over temporal patches, and pools them into a
single vector. It is trained mainly through the noisy PPO objective. It has no
explicit requirement to preserve trend, volatility, breadth, or correlation
information. Increasing model depth alone is therefore not the first
intervention.

### M-Series Architecture

#### M0: Frozen control

Keep the current PatchTST with mean pooling. Add representation probes only;
do not alter training behavior.

Measure:

- embedding variance across dates;
- embedding distance between low- and high-volatility regimes;
- sensitivity of PPO `mu_a`, cash, gross exposure, and short intensity to the
  embedding;
- market-time `policy_entropy` and `sigma_stat`.

#### M1: Attention pooling control

Use the existing zero-initialized attention pooling implementation as a
documented negative control. The completed seed-42 experiment reduced return
and Sharpe and increased turnover, so M1 remains rejected unless a new pooling
hypothesis is specified.

#### M2: Leakage-safe window normalization

Apply per-window normalization using only observations inside the historical
state window. Fit any persistent scale parameters using the training split
only. This stage tests whether regime and scale drift are limiting the market
representation.

#### M3: Auxiliary-supervised global PatchTST

Keep the existing global PatchTST/PPO interface and attach training-only
market-state heads:

```text
x: [batch, time, assets * features]
    -> leakage-safe normalization
    -> PatchTST
    -> global embedding g
    -> PPO actor/critic
    -> training-only auxiliary heads
```

Initial targets:

| Target | Definition | Loss | Purpose |
| --- | --- | --- | --- |
| Forward market return | Next five-day equal-weight market return | Huber | Trend/regime information |
| Forward realized volatility | Next ten-day equal-weight realized volatility | MSE on log-volatility | Risk-state information |
| Forward average correlation | Next ten-day mean pairwise asset-return correlation | MSE after Fisher transform | Dependence/regime information |

Targets are standardized with training-split statistics. Suggested initial
coefficients after standardization:

```text
L_total = L_PPO
        + 0.02 * L_market_return
        + 0.05 * L_market_volatility
        + 0.02 * L_market_correlation
```

These coefficients are development candidates, not final defaults. Gradient
logs must show non-zero PatchTST/auxiliary-head gradients and exactly zero
scorer gradients.

#### M4: Per-asset PatchTST plus cross-stock aggregation

M4 is attempted only if M3 improves representation quality and at least one
PPO outcome.

```text
x: [batch, time, assets, features]
    -> shared per-asset PatchTST
    -> asset embeddings [batch, assets, d_model]
    -> lightweight cross-stock attention
    -> global market embedding
    -> concatenate portfolio state
    -> PPO actor/critic
```

The shared temporal encoder learns the same extraction rule for every stock.
Cross-stock attention summarizes breadth, co-movement, and concentration. It
does not output stock scores and does not replace or update the frozen scorer.

### Auxiliary-Target Leakage Controls

- Future targets never enter `EnvState`, `x`, `z`, scorer inputs, or inference
  inputs.
- A separate training-target builder indexes labels by decision time.
- Labels are consumed only after the policy state and action distribution have
  been constructed.
- Standardization statistics are fitted on training data only.
- A target is masked if its horizon crosses an episode, embargo, validation,
  or test boundary.
- Backtest does not load or query future targets.
- Existing scorer-lag and no-lookahead tests remain mandatory.

### Implementation Map

| File | M-series change |
| --- | --- |
| `config.py` | Add optional encoder version, normalization, target horizons, and auxiliary coefficients. Defaults preserve M0. |
| `data.py` | Add training-only target construction, masks, and training-only normalization statistics. |
| `models.py` | Keep current `PatchTST`; add optional `MarketAuxHeads` and later `PerAssetPatchTSTMarketEncoder`. |
| `ppo.py` | Add masked auxiliary losses and gradient diagnostics without changing PPO formulas. |
| `runner.py` | Instantiate optional modules, version checkpoints, and assert that scorer parameters remain frozen. |
| `reporting.py` | Plot auxiliary quality, embedding sensitivity, and market-time policy diagnostics. |
| `tests/` | Add target, mask, no-lookahead, gradient-routing, checkpoint, and compatibility tests. |

All paths are controlled by feature flags. Existing checkpoints remain
loadable, and experimental runs use new directories rather than overwriting
the accepted scorer or previous final runs.

### Controlled Experiment Matrix

| ID | Main-path encoder | Scorer | Status / purpose |
| --- | --- | --- | --- |
| M0 | Current PatchTST + mean pooling | Frozen 75/25 blend | Control |
| M1 | Current PatchTST + attention pooling | Same frozen scorer | Completed seed-42 negative control |
| M2 | M0 + leakage-safe normalization | Same frozen scorer | Test distribution drift |
| M3 | Accepted M2 setting + auxiliary market-state losses | Same frozen scorer | Test explicit representation supervision |
| M4 | Per-asset PatchTST + cross-stock attention + accepted auxiliary losses | Same frozen scorer | Conditional structured encoder |

Only one factor is added at each stage. PPO seeds, score files, simulator,
costs, training length, and evaluation dates remain matched.

Development protocol:

- use expanding-window development folds ending before each evaluation year;
- run PPO seeds 42, 43, and 44;
- select architecture and coefficients without using the exposed 2025 result;
- report later 2025 results only as confirmatory re-evaluation, not as a
  pristine holdout.

### M-Series Metrics

Representation metrics:

- auxiliary MAE/MSE and out-of-sample prediction correlation;
- market-return direction accuracy;
- embedding variance and regime separation;
- association between embedding changes and PPO `mu_a`, cash, gross exposure,
  short intensity, and turnover.

Portfolio and PPO metrics:

- total return, Sharpe, Sortino, and max drawdown;
- turnover and transaction costs;
- `approx_kl`, `clip_fraction`, value explained variance, and policy entropy;
- sampled-versus-mean action gaps;
- `mu_a` and `sigma_a` variation across market regimes;
- fold/seed mean, standard deviation, win rate, and paired block-bootstrap
  intervals.

Baselines remain Buy-and-Hold, Equal Weight, Risk Parity, and Min-Vol. M0 is
the primary algorithmic control.

### M-Series Decision Gates

Promote a variant only if:

- mean Sharpe improves over M0 in at least three of four development folds;
- average Sharpe difference across folds is positive;
- average max drawdown does not deteriorate by more than 2 percentage points;
- turnover does not rise by more than 15% without a corresponding net-return
  improvement;
- the result appears in at least two of three PPO seeds;
- scorer scores, parameters, and hashes are identical to M0.

Reject M3 if auxiliary prediction improves but PPO outcomes do not. Do not
implement M4 if M3 fails, because that would be evidence against spending more
capacity on this representation route.

### M-Series Test Plan

- synthetic auxiliary labels match manual calculations;
- horizon masks reject episode and split crossings;
- future targets never appear in policy inputs;
- normalization uses only historical-window values;
- PatchTST and auxiliary heads receive gradients;
- the scorer receives no gradient and retains the same hash;
- disabling M-series flags reproduces the existing M0 path;
- old checkpoints load successfully;
- deterministic evaluation still executes `mu_a`;
- zero-return and single-rising-asset sanity tests remain green.

### Delivery Order

1. Implement M0 probes and establish whether the current embedding and
   `mu_a` already respond to market regimes.
2. Treat the completed M1 attention-pooling run as a negative control.
3. Implement and test M2 behind a feature flag.
4. Implement M3 auxiliary targets and gradient isolation.
5. Run matched folds and seeds; accept or reject M3 using the fixed gates.
6. Implement M4 only after positive M3 evidence.
7. Freeze the selected encoder and run the confirmatory evaluation.

The minimum seminar contribution is M3: a correctness-preserving,
market-state-supervised PatchTST for PPO with an unchanged frozen scorer. M4
is optional.

### M-Series Experiment Log

| Date | Stage | Encoder | PPO seed(s) | Return | Sharpe | One-way turnover | Decision | Artifact |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 2026-07-27 | M0 | Current PatchTST + mean pooling | 42 | 0.20532 | 1.89508 | 0.05485 | Retain as frozen main-path control | `runs/patch_pooling_ablation_seed42/` |
| 2026-07-27 | M1 | Current PatchTST + attention pooling | 42 | 0.20299 | 1.86693 | 0.08811 | Reject; lower return/Sharpe and materially higher turnover | `runs/patch_pooling_ablation_seed42/` |
| 2026-07-27 | M2 seed-42 | M0 + leakage-safe normalization | 42 | 0.24064 | 1.76140 | 0.24283 | Preliminary: lower return, better Sharpe, drawdown, and turnover; multi-seed required | `runs/patchtst_market_encoder_m2/seed42/` |
| 2026-07-27 | M0 multi-seed | Current PatchTST + mean pooling | 42,43,44 | 0.21667 +/- 0.03438 | 1.54975 +/- 0.20900 | 0.27587 +/- 0.01842 | Matched M2 control completed | `runs/patchtst_market_encoder_m0/`, `runs/scorer_ordered_p1_fixed/frozen_blend/` |
| 2026-07-27 | M2 multi-seed | M0 + leakage-safe normalization | 42,43,44 | 0.22063 +/- 0.02146 | 1.63759 +/- 0.11798 | 0.25382 +/- 0.01093 | Promote as the M2.1 baseline; modest but consistent mean risk-adjusted improvement | `runs/patchtst_market_encoder_m2/` |
| 2026-07-27 | M3 smoke | Per-window normalized PatchTST + auxiliary market-state heads | 42, 2 iterations | N/A | N/A | N/A | Engineering smoke passed; not a performance result | `runs/patchtst_market_encoder_m3_smoke/` |
| 2026-07-27 | M3 seed-42 | Per-window normalized PatchTST + auxiliary market-state heads | 42 | 0.21274 | 1.61714 | 0.25338 | Preliminary: reject for promotion at this seed; auxiliary loss reduced development Sharpe vs M2 | `runs/patchtst_market_encoder_m3/seed42/` |
| 2026-07-27 | M3 multi-seed | Per-window normalized PatchTST + auxiliary market-state heads | 42,43,44 | 0.20548 +/- 0.01675 | 1.51066 +/- 0.18134 | 0.26366 +/- 0.01015 | Reject for promotion: auxiliary loss learned, but PPO return and Sharpe did not improve over matched M0; keep as negative result | `runs/patchtst_market_encoder_m3/` |
| 2026-07-27 | M2.1 smoke | M2 + six train-normalized raw market-state summaries | 42, 2 iterations | N/A | N/A | N/A | Engineering smoke passed | `runs/patchtst_market_encoder_m21_smoke/` |
| 2026-07-27 | M2.1 seed-42 | M2 + six train-normalized raw market-state summaries | 42 | 0.23992 | 1.57910 | 0.28268 | Reject for promotion: return matched M2, but Sharpe fell and drawdown/turnover worsened | `runs/patchtst_market_encoder_m21/seed42/` |
| 2026-07-27 | M4 conditional | Per-asset PatchTST + cross-stock attention | 42,43,44 | N/A | N/A | N/A | Do not implement unless M3 passes | `runs/patchtst_market_encoder_m4/` |

### M-Series Matched Comparison Record

The following comparison uses the same data, frozen `ridge75_tcn25` score
bundle, scorer lag, simulator, training length, rollout length, and evaluation
period. The current matched M0 control is the existing frozen-blend run; the
older M0/M1 rows above belong to the earlier pooling-control experiment and
are retained for provenance rather than silently overwritten.

| Variant | Seeds | Total return | Sharpe | Max drawdown | Eval turnover | Interpretation |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| M0 matched control | 42,43,44 | 0.21667 +/- 0.03438 | 1.54975 +/- 0.20900 | -0.09378 +/- 0.00919 | 0.27587 +/- 0.01842 | Three-seed reference |
| M2 per-window normalization | 42,43,44 | 0.22063 +/- 0.02146 | 1.63759 +/- 0.11798 | -0.08651 +/- 0.00449 | 0.25382 +/- 0.01093 | Promote as M2.1 baseline; modest, consistent mean improvement |
| M3 per-window + auxiliary heads | 42,43,44 | 0.20548 +/- 0.01675 | 1.51066 +/- 0.18134 | -0.08958 +/- 0.01189 | 0.26366 +/- 0.01015 | Do not promote; lower mean return and Sharpe than M0 |

M3 engineering checks passed. The auxiliary loss was active on all three
seeds, with mean total auxiliary loss approximately `0.0229`, `0.0214`, and
`0.0227`, and valid-target fraction approximately `0.868`--`0.869`. The
scorer remained frozen (`scorer_res=0` throughout training), and all three
runs completed deterministic evaluation without NaNs. The negative result is
therefore not evidence of an implementation failure: the current auxiliary
targets and coefficients add a representation-learning objective, but the
learned market representation did not improve the policy objective under this
matched setup.

Decision: keep M2 and M3 behind feature flags, do not change the scorer, do
not implement M4 yet, and do not change the default encoder based on this
experiment. Any next market-encoder change must first address the mismatch
between auxiliary prediction quality and portfolio utility, preferably with a
small coefficient or target-design diagnostic rather than a larger network.

### M2.1: Scale-Aware Dual-Path PatchTST

M2 makes the temporal input invariant to each feature's level and scale within
the historical window. This is useful for distribution drift, but it can also
remove useful information about whether the market is currently calm, volatile,
correlated, or broad. M2.1 retains M2's normalized PatchTST path and appends a
small, separately standardized raw-regime summary to the PPO state:

```text
historical window only
    -> per-window normalized features -> PatchTST -> temporal-shape embedding
    -> raw return channel -> six market-state summaries -> train-fitted z-score
                                                        -> PPO actor / critic
```

The six summaries are: recent equal-weight trend, recent market volatility,
full-window market volatility, latest breadth, latest cross-sectional return
dispersion, and mean pairwise return correlation. They are calculated only
from feature channel zero (historical realized returns), never from `r_next`,
future labels, scorer outputs, or future prices. Their mean and standard
deviation are fit on training windows only and stored in the checkpoint for
evaluation.

M2.1 remains disabled by default through `market_state_stats_enabled=False`.
It leaves the scorer, score bundle, action mapping, reward, simulator, and PPO
loss unchanged. Its only policy change is to append six standardized market
regime values to the existing PatchTST-plus-portfolio state. Required evidence
before promotion is: M2 seed 43/44 confirmation, a matched M0/M2/M2.1 run,
and a check that cash, gross exposure, turnover, and policy sigma respond
plausibly to the logged market state rather than merely increasing risk.

The M2.1 engineering smoke test completed on 2026-07-27 with two training
iterations and an automatic development backtest. It wrote the state-summary
normalizer to the checkpoint, emitted state columns in both `logs.csv` and
`eval.csv`, generated `train_market_state_summary.png`, kept the frozen scorer
residual at zero, and passed all correctness tests.

M2 seed-43 and seed-44 confirmation is complete. Against matched M0 runs on
the same three PPO seeds, M2 had slightly higher mean return (`0.22063` versus
`0.21667`), higher mean Sharpe (`1.63759` versus `1.54975`), smaller mean
maximum drawdown (`-0.08651` versus `-0.09378`), and lower mean evaluation
turnover (`0.25382` versus `0.27587`). The evidence is modest rather than
decisive, but it is directionally consistent on all four pre-specified
portfolio measures. M2 is therefore promoted as the M2.1 baseline; the next
run is a seed-42 M0/M2/M2.1 architectural comparison, followed by seeds 43/44
only if M2.1 preserves this trade-off.

The matched M2.1 seed-42 run is complete. Its total return was effectively
unchanged from M2 (`0.23992` versus `0.24064`), but Sharpe fell from `1.76140`
to `1.57910`, maximum drawdown deteriorated from `-0.08560` to `-0.10163`, and
evaluation turnover rose from `0.24283` to `0.28268`. The logged market state
was numerically active, but its strongest policy association was recent trend
with turnover (Spearman `0.498`); cash and gross-exposure associations with
the volatility and correlation summaries were weak. Thus the simple
concatenation route does not yet create a useful regime-aware risk response.
M2.1 is rejected at seed 42 and will not consume seeds 43/44. M2 remains the
accepted main-path market encoder.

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
| 2026-07-27 | B3 | 60-day sequence + selected F2 | ModernTCN + F2 | 42 | 0.00303 | 0.01306 | 0.00351 | 1.400 | Reject: both RankIC and after-cost spread below F2 Ridge; early stopping after epoch 9. Do not continue to B4/B5. | `runs/scorer_modern_tcn_b3_seed42_live/advanced_scorer_summary.json` |
| 2026-07-26 | B4 planned | F2 Ridge anchor + ModernTCN residual | Ridge-anchored ModernTCN | 42,43,44 | N/A | N/A | N/A | N/A | Planned stability comparison | `runs/scorer_modern_tcn_b4_anchored/` |
| 2026-07-26 | B5 planned | B4 + causal S&P momentum gate | Ridge-anchored gated ModernTCN | 42,43,44 | N/A | N/A | N/A | N/A | Planned gate-increment comparison | `runs/scorer_modern_tcn_b5_gated/` |

## Current Decision

F0 training and validation are complete. Ridge is retained as the comparison
control because it has weak positive validation RankIC and positive after-cost
spread. It is not accepted as a stable final scorer: only 6 of 12 validation
months have positive RankIC. The two-layer MLP is rejected because it lowers
RankIC, increases turnover, and produces a negative after-cost spread.

The current accepted scorer is the rank-target Ridge using F0, F1, and the two
selected S&P momentum interaction features from F2. Do not add VIX, yield,
dollar, gold, or oil interactions by default.

The main PatchTST-PPO path was also checked separately from the scorer work.
On the fixed 2024 development evaluation with seed 42, attention pooling ended
with after-cost total return `0.20299`, Sharpe `1.86693`, and one-way turnover
`0.08811`, versus equal mean pooling at `0.20532`, `1.89508`, and `0.05485`.
Although attention pooling reduced maximum drawdown from `-0.06518` to
`-0.06058`, it failed the primary cost-adjusted return criterion and increased
turnover materially. Keep mean pooling as the main-path PatchTST default; do
not run additional attention-pooling seeds or alter the PPO/scorer path based
on this result. The full matched artifacts are in
`runs/patch_pooling_ablation_seed42/`.

The first ModernTCN encoder-replacement check (B3, seed 42) is rejected. Its
best selected 2024 checkpoint had RankIC `0.00303` and after-cost Top-5 minus
Bottom-5 spread `0.00351`, versus F2 Ridge's `0.02750` and `0.00548`. It was
stopped by the normal seven-epoch no-improvement rule at epoch 9; the separate
Ridge deterioration monitor did not fire because the last epoch rebounded
slightly. This is sufficient negative evidence not to spend additional runs on
B3 seeds 43/44 or progress to B4/B5 without a new, independently justified
design change.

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

At that point in the chronology, the temporal scorer was not yet eligible for
PPO integration. This led to the subsequent TCN-stability, Top-K alignment,
F3, residual, ensemble, and scorer-PPO experiments recorded below. For the new
B3--B5 work, the same rule is reinstated: do not integrate the new scorer into
PPO until its standalone contribution is frozen.

The advanced ablation completed the Top-K loss, F3, residual TCN, and
cross-stock attention sequence. Top-K TCN with F2 was the only promising
architecture, but its three-seed mean after-cost spread was 0.00244 versus
0.00548 for Ridge, despite a higher mean RankIC of 0.0341. F3 and attention
were rejected. The neural scorer must not be connected to PPO until checkpoint
selection and the training objective are aligned with after-cost top/bottom
returns and the improvement survives multi-seed evaluation.

The follow-up Portfolio-TCN experiment implemented that alignment. Its loss
includes differentiable long-short portfolio return after estimated turnover
cost, and checkpoint selection combines RankIC, after-cost spread, positive
period fraction, and turnover. The standalone three-seed model still did not
consistently beat Ridge. A 75% Ridge and 25% multi-seed Portfolio-TCN rank
blend achieved the strongest standalone 2024 validation spread, `0.00607`
versus `0.00548` for Ridge, while reducing turnover from `1.344` to `1.288`.
RankIC declined slightly from `0.0275` to `0.0251`. This remains the frozen
standalone scorer comparator for B3--B5; the exposed 2025 period cannot be used
to tune the new variants.

Earlier scorer-PPO integration results are historical and superseded by P1.
The authoritative P1 2024 development comparison is: no scorer return
`0.2053`, Ridge `0.2294`, frozen 75/25 blend `0.2528`, and corrected trainable
hybrid `0.2884`. The corrected trainable hybrid was selected for the P1
descriptive 2025 re-evaluation, where it returned `23.85%` with Sharpe `1.187`.
That result is not a pristine sealed test, and paired block-bootstrap intervals
for the Hybrid PPO advantage include zero. See `runs/P1_RESULT_VALIDITY.md`.

The P1 hybrid result does not remove the need for an isolated scorer test.
Because joint PPO training can improve portfolio return without demonstrating
that a new temporal encoder has better standalone selection ability, B3--B5
must be evaluated and frozen before any matched PatchTST-PPO comparison.

### Important Evidence: Trainable Hybrid Residual Five-Seed Walk-Forward Check

The completed P1 expanding-window evaluation ran PPO seeds `42--46` for each
of 2021--2025 while holding the external `ridge75_tcn25` scorer artifact at
seed 42. This is therefore a test of PPO/training randomness conditional on
the frozen external scorer, not a full scorer-seed sensitivity study.

The 2025 evaluation fold had positive after-cost return advantage over Equal
Weight in all five PPO seeds: `+5.21`, `+4.53`, `+0.51`, `+5.73`, and `+1.62`
percentage points (mean `+3.52` points). The corresponding paired 95%
circular-block bootstrap intervals each cross zero. Record this as **important
conditional seed-direction evidence**, not as statistical proof of broad
robustness. The same experiment lost in 2021 (4/5 seeds) and 2022 (5/5 seeds),
so its advantage is not stable across all observed market periods.

The primary visual record is
`runs/walk_forward_hybrid_p1/hybrid_vs_equal_weight_2025_seed_forest.png`.
It must be shown with its zero line and bootstrap intervals; plotting only the
five positive points would overstate the evidence. Full numerical records are
`runs/walk_forward_hybrid_p1/walk_forward_seed_summary.csv` and
`runs/walk_forward_hybrid_p1/walk_forward_fold_summary.csv`.
