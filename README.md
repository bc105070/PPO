# FPPO

PatchTST-PPO portfolio allocation project for a reinforcement-learning seminar.

The project focuses on whether the portfolio-management MDP, trading simulator,
reward, and PPO update are implemented correctly enough to support meaningful
financial RL experiments.

## Documents

- `README.md`: how to run the code and reproduce current artifacts.
- `SEMINAR_RESEARCH_DIRECTIONS.md`: seminar framing, MDP definition, ablation
  plan, and report-ready result notes.
- `papers/PAPER_EVIDENCE_MAP.md`: paper storage guide and claim-to-paper
  evidence mapping for seminar writing.
- `FEATURE_ITERATION_ROADMAP.md`: canonical F0--F4 scorer and M0--M4 PPO
  market-encoder iteration plan and experiment log.

Older process notes were merged into these two documents to keep the workspace
small and easier to navigate.

## Code Map

- `config.py`: shared configuration and numerical constants.
- `data.py`: market CSV loading and feature tensor construction.
- `env.py`: vectorized portfolio environment and reward/transition logic.
- `reward.py`: single-source wealth transition and reward decomposition.
- `uncertainty_analysis.py`: paired circular-block bootstrap for backtest comparisons.
- `walk_forward_evaluation.py`: leakage-safe expanding-window evaluation with PPO multi-seed summaries.
- `portfolio.py`: action-to-weight mapping and transaction-cost math.
- `ppo.py`: rollout buffer, GAE, rollout collection, and PPO update.
- `models.py`: PatchTST encoder and actor-critic networks.
- `runner.py`: training loop, checkpoint backtest, and CLI parsing.
- `baselines.py`: buy-and-hold, equal-weight, risk-parity, and min-vol baselines.
- `reporting.py`: training plots and evaluation metrics.
- `validation.py`: backtest comparison plots.
- `ablation.py`: cost-vs-no-cost ablation plots.
- `provenance.py`: run manifests, hashes, information timing, and asset order.
- `explain_decision.py`: readable audit note for one recorded portfolio decision.

## Long-Horizon Dataset

The original Notebook data downloader has been extracted into a reproducible
script. It downloads adjusted daily OHLCV for the fixed 50-stock universe plus
six macro series, writes the ticker mapping and data-quality report, and uses
absolute date boundaries with a five-day label purge:

```bash
python build_market_dataset.py \
  --start 2015-01-01 \
  --end 2026-01-01 \
  --train-end 2024-01-01 \
  --valid-end 2025-01-01 \
  --test-end 2026-01-01 \
  --label-horizon 5 \
  --out-dir data/market_2015_2025
```

The output includes `all_data.csv`, `train.csv`, `valid.csv`, `test.csv`,
`ticker_mapping.json`, and `data_quality_report.json`. The split files do not
contain warm-up overlap, so validation/test metrics cannot accidentally include
training-period dates. Sequence builders should obtain pre-boundary context
from `all_data.csv` and score only dates within the recorded split boundaries.

The complete mapping from these files to scorer training, PPO training,
development evaluation, and the corrected 2025 replay is documented in
[`DATA_SPLIT_AND_EVALUATION.md`](DATA_SPLIT_AND_EVALUATION.md).

The universe is a fixed list of current large-cap stocks rather than historical
point-in-time index constituents. The generated report records this
survivorship-bias limitation.

Downloads are cached per ticker under the output directory. If Yahoo rate-limits
a run, rerunning the same command reuses completed ticker files and requests
only the missing series.

An immediately usable governed split of the existing 2022-2024 master data is
available under `data/market_2022_2024_governed/`. It uses 2022-2023 for
training, the first half of 2024 for validation, and the second half of 2024 for
the untouched test period.

Prepare the minimal six-feature F0 stock-scorer dataset without modifying the
market CSV files:

```bash
python prepare_scorer_data.py \
  --source-dir data/market_2015_2025 \
  --out-dir data/scorer_f0 \
  --horizon 5
```

This writes compressed `train.npz`, `valid.npz`, and `test.npz` arrays plus
`feature_spec.json`. Features are normalized by date across stocks and use only
information available at or before that date.

Train the F0 Ridge and two-layer MLP scorers on train data and compare them only
on the 2024 validation period:

```bash
python run_supervised_scorer.py \
  --data-dir data/scorer_f0 \
  --out-dir runs/scorer_f0 \
  --device cpu
```

The default supervised target is the future five-day cross-sectional rank. Use
`--target return` only for the retained target-ablation baseline. The command
deliberately does not evaluate the untouched 2025 test split.

Train the same F0 models directly on the future cross-sectional rank target:

```bash
python run_supervised_scorer.py \
  --data-dir data/scorer_f0 \
  --out-dir runs/scorer_f0_rank_target \
  --target rank
```

For later feature-block experiments, keep the Ridge model fixed:

```bash
python prepare_scorer_data.py \
  --stage f1 \
  --source-dir data/market_2015_2025 \
  --out-dir data/scorer_f1

python run_supervised_scorer.py \
  --data-dir data/scorer_f1 \
  --out-dir runs/scorer_f1 \
  --ridge-only
```

F2a adds only six interactions between three core macro states
(S&P 500 trend, VIX level, and 10-year yield change) and the two F1 signals:

```bash
python prepare_scorer_data.py \
  --stage f2 \
  --source-dir data/market_2015_2025 \
  --out-dir data/scorer_f2
```

After the macro-group ablation, generate the selected F2 block containing only
the two S&P 500 state interactions:

```bash
python prepare_scorer_data.py \
  --stage f2_selected \
  --source-dir data/market_2015_2025 \
  --out-dir data/scorer_f2_selected
```

Compare Ridge against LightGBM regression, LightGBM LambdaRank, ExtraTrees, and
a rank-normalized Ridge/tree ensemble on the same fixed validation split:

```bash
python -m pip install lightgbm
python run_tree_scorer_ablation.py \
  --data-dir data/scorer_f2_selected \
  --out-dir runs/scorer_tree_ablation
```

The command does not evaluate the 2025 test set. It writes unified metrics,
feature importance, and comparison figures to the run directory.

Compare per-stock temporal representations against the same Ridge control:

```bash
python run_temporal_scorer.py \
  --source-dir data/market_2015_2025 \
  --scorer-data-dir data/scorer_f2_selected \
  --out-dir runs/scorer_temporal_ablation \
  --device cpu
```

This trains a shared per-stock PatchTST, PatchTST plus F2 features, and a small
TCN plus F2 features. Each sample uses only the 60 trading days ending at the
scoring date. Use `--models tcn_f2` for targeted multi-seed reruns. This command
does not read the 2025 holdout split.

## Smoke Test

Run a lightweight end-to-end test:

```bash
python run_fppo.py \
  --data-path data/train.csv \
  --test-data-path data/test.csv \
  --run-dir runs/fppo_smoke \
  --max-iters 1 \
  --rollout-len 2 \
  --batch-envs 2 \
  --ppo-epochs 1 \
  --minibatch-size 2 \
  --episode-length 4 \
  --device cpu
```

Run correctness tests:

```bash
python -m pytest -q
```

## Reproducibility And Decision Audit

Every training and evaluation run writes a JSON manifest containing the
effective configuration, command, runtime versions, data/checkpoint hashes,
core source hashes, model asset order, information timing, and reward
convention. The state window ends at `t-1`, execution occurs at the date-`t`
close, and wealth is realized from `t` to `t+1`.

Transaction cost is charged once in the wealth transition:

```text
W[t+1] = W[t] * gross[t+1] - transaction_cost[t]
```

The environment reward uses net log-wealth growth and subtracts only behavioral
penalties. `turnover` is the full L1 portfolio-weight change used by the
reward; `turnover_one_way` is half of that value and is the preferred economic
reporting convention.

Explain any recorded backtest decision with:

```bash
python explain_decision.py \
  --run-dir runs/example_backtest \
  --date 2025-06-02 \
  --out runs/example_backtest/decision_2025-06-02.md
```

The note separates decision-time information from realized next-period outcome
diagnostics and lists exposure, turnover, scorer influence, costs, and reward
components.

## Training And Backtest

Normal training uses `runner.train()` and then automatically runs a sequential
backtest plus baseline validation:

```bash
python run_fppo.py \
  --data-path data/train.csv \
  --test-data-path data/test.csv \
  --run-dir runs/fppo_train \
  --device cpu
```

Backtest an existing checkpoint without retraining:

```bash
python run_fppo.py \
  --data-path data/train.csv \
  --test-data-path data/test.csv \
  --run-dir runs/fppo_backtest \
  --backtest \
  --checkpoint runs/fppo_train_20260615_224859/checkpoint.pt \
  --device cpu
```

## Cost Ablation

The earlier cost-ablation example used an invalid in-sample protocol and is
archived. The authoritative corrected outputs are
`runs/cost_ablation_p1_fixed/`; their evidence boundary and reproducible
commands are recorded in `SEMINAR_RESEARCH_DIRECTIONS.md` and
`runs/P1_RESULT_VALIDITY.md`.

## Current Validation Focus

The project currently keeps the experiment package intentionally compact:

- PPO diagnostics: `approx_kl`, `clip_fraction`, `policy_entropy`,
  `value_explained_var`, `kl_early_stop_count`.
- Market-time exploration diagnostics: backtest `eval.csv` records
  `policy_entropy` and `sigma_stat` for every decision date, and validation
  writes `policy_entropy.png` and `sigma_stat.png`. These measure the
  uncertainty of the policy distribution at each date; the backtest still
  executes the deterministic mean action.
- Sanity tests: zero-return market and single-rising-asset market.
- Simulator realism: `--adv-participation-limit` caps each asset's one-step
  trade size as a fraction of current volume. The default is `0.05`; use `0` to
  disable the liquidity cap.
- PPO stability: `--lambda-turnover` penalizes excessive reallocation and
  `--target-kl` stops overly large PPO updates early. The default `target_kl`
  is intentionally relaxed (`0.05`) after old-vs-new ablation suggested that
  the previous PPO update limits were too conservative.
- Shorting is available in the action space, but the default configuration no
  longer forces a minimum short exposure. Use `--short-target-frac` only for
  explicit legacy short-target experiments.
- Execution realism: target shares are now scaled by current wealth, and
  current portfolio weights are recomputed from live shares plus prices before
  each trade.
- Train/eval diagnostics: logs now include sampled-vs-mean action summaries
  for short exposure, turnover, cash, and short intensity.
- Reward diagnostics: rollout logging now includes counterfactual mean-action
  reward decomposition, so sampled and deterministic policies can be compared
  on log return, costs, turnover penalty, and directional exposure.
- Asset-selection diagnostics: training and backtest logs now include
  `selection_ic`, `topk_hit_rate`, `active_assets`, and
  `long_score_dispersion`, plus dedicated validation plots.
- Market-state encoder experiments: use `--market-window-norm per_window` for
  leakage-safe historical-window normalization and
  `--market-aux-enabled` for training-only five-day market-return,
  ten-day volatility, and correlation auxiliary losses. These targets never
  enter the policy state, and the recommended M3 experiment uses
  `--selection-score-mode external` with the frozen `ridge75_tcn25` score.
- Exploration schedule: `sigma_max` and `ent_coef` are linearly annealed
  toward `--sigma-max-final` and `--ent-coef-final` over `--anneal-iters`.
  The default schedule now starts with higher exploration (`sigma_max=1.0`)
  and anneals more slowly to `sigma_max_final=0.7`, while still logging
  `approx_kl`, `clip_fraction`, and entropy for safety.
- PPO tuning ablation: `python run_ppo_tuning_ablation.py --data-path ...`
  compares relaxed default, alternative final sigma values, stronger turnover
  penalties, and a long-only relaxed variant. It writes
  `ppo_tuning_summary.csv`, `ppo_tuning_wealth.png`, and
  `ppo_tuning_turnover_drawdown.png`.
- Selection ablation: `python run_selection_ablation.py --data-path ...`
  compares the current default against a lightweight selection-bias head and
  a top-k long-mask variant. It writes `selection_ablation_summary.csv`,
  `selection_ablation_wealth.png`, and
  `selection_ablation_selection_metrics.png`.
- Market-friction ablation: `--cost-scale 1` vs `--cost-scale 0`.
- Baselines: buy-and-hold, equal weight, risk parity, and min-vol.

## Portfolio-Aligned Scorer

`portfolio_tcn_f2` extends the Top-K TCN with a differentiable long-short
portfolio objective after turnover cost. Its checkpoint criterion jointly
uses RankIC, after-cost spread, positive-period frequency, and turnover.

Evaluate a three-seed ensemble and conservative Ridge blends with:

```bash
python -m fppo.portfolio_tcn_ensemble \
  --source-dir fppo/data/market_2015_2025 \
  --f2-data-dir fppo/data/scorer_f2_selected \
  --run-dirs \
    fppo/runs/scorer_portfolio_tcn_seed42 \
    fppo/runs/scorer_portfolio_tcn_seed43 \
    fppo/runs/scorer_portfolio_tcn_seed44 \
  --out-dir fppo/runs/scorer_portfolio_tcn_ensemble
```

On the fixed 2024 validation period, the 75% Ridge and
25% Portfolio-TCN rank blend produced after-cost spread 0.00607 and turnover
1.288, compared with 0.00548 and 1.344 for Ridge. The 2025 test set has not
been evaluated.

Run the PPO integration comparison with:

```bash
python run_scorer_ppo_ablation.py \
  --data-path data/market_2015_2025/train.csv \
  --test-data-path data/market_2015_2025/valid.csv \
  --selection-score-path data/ppo_selection_scores.npz \
  --out-dir runs/scorer_ppo_main
```

Historical scorer-PPO outputs from this command are superseded by the P1-fixed
workflow below.

The external scorer integration now also supports `--selection-score-mode
hybrid`. In this mode a trainable residual scorer is added to a frozen base
score and optimized jointly with PPO using policy/value loss, a cross-sectional
rank loss, and an anchor penalty.

## TimesFM Experimental Scorer

TimesFM is integrated as an isolated scorer experiment. It does not change the
default Ridge/TCN scorer bundle and writes to a separate file by default:
`data/timesfm_selection_scores.npz`.

Install the optional dependencies in a separate environment, then run a tiny
smoke test first:

```bash
python run_timesfm_scorer.py \
  --source-dir data/market_2015_2025 \
  --out-path data/timesfm_selection_scores_smoke.npz \
  --context-len 32 \
  --max-dates 2 \
  --asset-limit 3 \
  --batch-size 2 \
  --dry-run
```

Run a real TimesFM sample after installing `transformers`, `huggingface_hub`,
`accelerate`, `safetensors`, and `pandas`:

```bash
python run_timesfm_scorer.py \
  --source-dir data/market_2015_2025 \
  --out-path data/timesfm_selection_scores_model_smoke.npz \
  --context-len 32 \
  --max-dates 1 \
  --asset-limit 3 \
  --batch-size 3 \
  --device cpu
```

The generated bundle contains forecast, uncertainty, hidden-projection, and
composite score keys. Feed it to PPO only as an explicit external scorer:

```bash
python run_fppo.py \
  --data-path data/market_2015_2025/train.csv \
  --test-data-path data/market_2015_2025/valid.csv \
  --selection-score-mode external \
  --selection-score-path data/timesfm_selection_scores.npz \
  --selection-score-key timesfm_composite \
  --run-dir runs/timesfm_external_scorer
```

Scores at date `t` use only close values through date `t`; keep
`--selection-score-lag 1` so they are first tradable at `t+1`.

## RSR-Lite Relational Scorer

RSR-lite is an isolated relation-aware stock-ranking experiment inspired by
Feng et al. (2019), *Temporal Relational Ranking for Stock Prediction*. It
adds a dynamic rolling-correlation graph on top of the existing temporal scorer
pipeline:

```text
shared TCN temporal encoder
  -> rolling-correlation relation graph
  -> neighbor embedding aggregation
  -> ranking head
  -> cross-sectional score
```

Run the validation experiment and export a PPO-readable score bundle:

```bash
python run_relational_scorer.py \
  --source-dir data/market_2015_2025 \
  --f3-data-dir data/scorer_f3 \
  --out-dir runs/scorer_relational_ablation \
  --export-score-path data/ppo_selection_scores_rsr_lite.npz
```

The validation report compares `rsr_lite` against `ridge_f3` and writes
`relational_scorer_summary.csv`, monthly RankIC files, training history, and
diagnostic plots under the output directory. If validation RankIC and
after-cost top-bottom spread justify PPO integration, use it explicitly:

```bash
python run_fppo.py \
  --data-path data/market_2015_2025/train.csv \
  --test-data-path data/market_2015_2025/valid.csv \
  --selection-score-mode external \
  --selection-score-path data/ppo_selection_scores_rsr_lite.npz \
  --selection-score-key rsr_lite \
  --selection-score-lag 1 \
  --selection-bias-scale 0.5 \
  --run-dir runs/rsr_lite_external_scorer
```

Scores at date `t` use F3 features, temporal windows, and rolling-correlation
relations ending at date `t`. Keep `--selection-score-lag 1` for the same
execution-timing discipline used by the other scorer bundles.

The P0 audit found that the earlier scorer integration used scores constructed
from execution-day close information. P1 retains the one-day lag and also
unifies reward accounting, rejects KL-violating PPO updates before the
optimizer step, and fixes tied-rank handling. The current 2024 development
result is:

- no scorer: return 0.2053, Sharpe 1.8951;
- Ridge: return 0.2294, Sharpe 1.6374;
- frozen 75/25 blend: return 0.2528, Sharpe 1.7368;
- trainable hybrid: return 0.2884, Sharpe 1.9242.

The trainable hybrid was selected as the scorer-enhanced candidate from the
corrected development comparison. The artifacts and timing manifest are under
`runs/scorer_ordered_p1_fixed/`. Validity boundaries are listed in
`runs/P1_RESULT_VALIDITY.md`.

Run the corrected 2025 holdout re-evaluation with:

```bash
python final_evaluation.py \
  --model-root runs/scorer_ordered_p1_fixed \
  --out-dir runs/final_2025_p1_fixed \
  --chosen-default trainable_hybrid
```

This freezes and hashes the four PPO checkpoints plus scorer bundle, adds the
last 32 pre-test trading days as feature context, evaluates only the 2025
period, and writes the final table and baseline comparison figures to
`runs/final_2025_p1_fixed`.

For an expanding-window robustness evaluation across 2021--2025 and PPO seeds
42/43/44, run:

```bash
python run_walk_forward_evaluation.py --skip-existing
```

The runner trains each fold's scorer before its test year, applies a five-day
supervised-label embargo at the scorer validation boundary, and compares the
Hybrid PPO with Equal Weight using paired circular block bootstrap intervals.
It writes seed-level and fold-level summaries under
`runs/walk_forward_hybrid_p1/`.

The corrected 2025 run is not described as a pristine sealed test because an
earlier invalid 2025 artifact had already been inspected. The
development-selected trainable hybrid achieved the highest total return
(`23.85%`) and Sharpe (`1.187`) in the current comparison. Equal Weight
returned `18.41%` with Sharpe `1.119`, while Min-Vol retained the smallest
drawdown. These results do not establish uniform dominance over classical
baselines.
