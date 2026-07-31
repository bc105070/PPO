# Data Splits and Evaluation Protocol

This document is the single reference for the temporal data protocol used by
the current FPPO main path. It separates the canonical 2015--2025 dataset from
older parallel artifacts and explains which data each component is allowed to
read.

## 1. Canonical Dataset

The main dataset is `data/market_2015_2025/`. It contains a fixed universe of
50 stocks, OHLCV data, and macro series. `all_data.csv` is the complete
chronological source. The date split is created by
`build_market_dataset.py::split_by_dates` with a five-trading-day label purge
at the train and validation boundaries.

| File | Dates in file | Rows | Role |
| --- | --- | ---: | --- |
| `all_data.csv` | 2015-01-02 to 2025-12-31 | 2766 | Source for causal history and score generation; never a single evaluation split |
| `train.csv` | 2015-01-02 to 2023-12-21 | 2259 | PPO training and scorer fitting |
| `valid.csv` | 2024-01-02 to 2024-12-23 | 247 | Development/validation model selection |
| `test.csv` | 2025-01-02 to 2025-12-31 | 250 | Final descriptive holdout re-evaluation |

The five-day purge means the raw calendar blocks are not simply concatenated:
five rows at the end of the raw 2015--2023 block and five rows at the end of
the raw 2024 block are removed so forward labels cannot cross a split boundary.
The exact split metadata is recorded in
`data/market_2015_2025/data_quality_report.json`.

## 2. Component-by-Component Usage

### Market dataset and feature builder

`build_market_dataset.py` downloads/audits the complete source and writes the
three temporal files. `data.py::build_feature_tensor` converts a selected CSV
into causal PPO features. It uses the current row only to construct the
historical state window; the environment receives the next return internally
for the wealth transition.

### PPO and M2 PatchTST

The main training command uses:

```text
data_path = data/market_2015_2025/train.csv
```

Important: `config.py` still has the historical compatibility default
`data/train.csv`. Running `python run_fppo.py` without explicit data paths can
therefore select the old split. All main-path experiments must pass the
canonical `data/market_2015_2025/...` paths explicitly, as recorded in their
manifests.

`runner.py::train` trains the PatchTST encoder, actor, and value network jointly
on this 2015--2023 data. M2 means that each historical market window is
normalized inside the window (`market_window_norm=per_window`); it is not a
separately pretrained PatchTST checkpoint.

The 2024 development run uses `valid.csv` only for a sequential backtest after
training. Since a state at the first validation date needs 32 earlier rows,
`evaluation_protocol.py::write_split_with_history_context` prepends 32 rows from
`all_data.csv`. Those rows are context only and are not scored. The effective
development evaluation is therefore:

```text
context: 2023-11-14 to 2024-12-23
scored dates: 2024-01-02 to 2024-12-23
```

M0/M2/M2.1 architecture decisions and PPO seed selection are made from this
development period. The M2 multi-seed comparison used PPO seeds 42, 43, and 44.

### External stock scorer

`prepare_scorer_data.py` creates `data/scorer_f0/` through
`data/scorer_f3/`, each with `train.npz`, `valid.npz`, and `test.npz` aligned to
the market split. For the selected F2 scorer path, the usable dates are:

| Scorer array | Dates | Role |
| --- | --- | --- |
| `data/scorer_f2_selected/train.npz` | 2016-02-01 to 2023-12-21 | Fit Ridge and train the temporal scorer |
| `data/scorer_f2_selected/valid.npz` | 2024-01-02 to 2024-12-23 | Select features, architecture, blend, and checkpoint |
| `data/scorer_f2_selected/test.npz` | 2025-01-02 to 2025-12-23 | Reserved scorer test; not used for 2024 selection |

The scorer uses five-day forward labels for supervised training/evaluation.
Features are causal and the split builder validates that labels do not cross a
split boundary. The selected external scorer is the frozen 75% Ridge / 25%
Portfolio-TCN blend. Its PPO score bundle,
`data/ppo_selection_scores.npz`, contains scores aligned to all 2766 market
dates so the policy can use historical train/development context and the 2025
evaluation dates. The bundle stores predictions, not labels, and score
generation does not feed future returns into the scorer.

During the PPO experiment this scorer is frozen. It is not updated by PPO loss.
The scorer's own fitting randomness and PPO's training randomness are therefore
separate experimental factors.

### PPO development/model selection

The following decisions use 2024 development data only:

- M0 versus M2 PatchTST representation;
- PPO exploration and turnover settings;
- scorer choice and the 75/25 blend;
- representative PPO seed 42 for the final single-checkpoint replay;
- comparison against Buy-and-Hold, Equal Weight, Risk Parity, and Min-Vol.

In code, many commands call the validation file `--test-data-path` because it
is the generic second input of `runner.py`. In the main protocol,
`data/market_2015_2025/valid.csv` means **development**, not final test.

### Final 2025 evaluation

The final M2 run loads the development-selected and frozen checkpoint:

```text
checkpoint: runs/patchtst_market_encoder_m2/seed42/checkpoint.pt
scorer: data/ppo_selection_scores.npz, key ridge75_tcn25
evaluation split: data/market_2015_2025/test.csv
```

The evaluator again prepends 32 history rows from `all_data.csv`, but scores
only 2025-01-02 to 2025-12-31. No gradient update, seed selection, or parameter
tuning occurs during this replay. Baselines use the same 2025 dates, prices,
returns, transaction-cost convention, and portfolio simulator, but do not use
the PPO checkpoint or scorer.

The 2025 period has been inspected in earlier project iterations. It must
therefore be described as a **corrected descriptive re-evaluation**, not as a
pristine sealed test. The current artifact is
`runs/final_2025_m2_frozen_blend_seed42/`.

## 3. Evaluation Types

| Evaluation | Data | Parameters updated? | Purpose |
| --- | --- | --- | --- |
| PPO training | `market_2015_2025/train.csv` | Yes: PPO, PatchTST, and enabled trainable scorer modules | Learn the policy and M2 representation |
| Scorer training | `scorer_f*_*/train.npz` | Yes: scorer model | Learn stock scores |
| Development backtest | 2024 `valid.csv` plus 32 history rows | No | Select architecture, scorer, hyperparameters, and representative seed |
| Unit/smoke tests | Synthetic fixtures and tiny slices | No meaningful market model fitting | Verify MDP, masks, no-lookahead, dimensions, and plotting |
| Final corrected replay | 2025 `test.csv` plus 32 history rows | No | Report fixed-checkpoint performance and baseline comparison |
| Walk-forward robustness | Expanding folds 2021--2025 | Yes within each fold, then frozen per fold | Test stability across market periods and PPO seeds |

The walk-forward experiment is a separate robustness protocol. Its documented
fold table is in `SEMINAR_RESEARCH_DIRECTIONS.md` section 11: each test year is
preceded by an expanding PPO training window and a scorer train/validation
window. It should not be mixed into the single M2 seed-42 final table.

## 4. Non-Canonical Historical Splits

The following files exist but are not the source of the current M2 + frozen
blend main result:

- `data/train.csv` and `data/test.csv`: older 80/20 split from 2022-01-03 to
  2024-02-06, created by `split_dataset.py`.
- `data/market_2022_2024_governed/`: governed parallel experiment with
  2022--2023 training, first half of 2024 validation, and second half of 2024
  test.
- Historical `runs/` directories: individual ablations may use older data
  paths and must be read together with their manifests before comparison.

For the seminar, every reported result should name the data bundle, exact date
range, checkpoint, scorer artifact, and whether the result is development,
walk-forward, or corrected 2025 re-evaluation.

## 5. Code and Artifact Map

| Question | Authoritative code/artifact |
| --- | --- |
| How are train/valid/test dates created? | `build_market_dataset.py`, `data/market_2015_2025/data_quality_report.json` |
| How is context added without scoring history? | `evaluation_protocol.py` |
| How does PPO train and backtest? | `runner.py`, `run_fppo.py` |
| How are scorer arrays and causal labels built? | `prepare_scorer_data.py` |
| Which scorer bundle enters PPO? | `data/ppo_selection_scores.json`, `data/ppo_selection_scores.npz` |
| What was actually used in the final M2 replay? | `runs/final_2025_m2_frozen_blend_seed42/evaluation_manifest.json` |
| Where are the research decisions recorded? | `SEMINAR_RESEARCH_DIRECTIONS.md`, `FEATURE_ITERATION_ROADMAP.md` |
