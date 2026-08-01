# P0 Evidence Ledger (Superseded)

> **Do not use this ledger for current report claims.** It is retained only as
> an audit record of the P0 correction stage. The authoritative replacement is
> `P1_EVIDENCE_LEDGER.md`, backed by the `*_p1_fixed` experiment directories.

This ledger maps the report's main empirical statements to corrected project
artifacts. It also records the boundaries that should be stated during a
defense.

| Report statement | Authoritative evidence | Interpretation boundary |
| --- | --- | --- |
| External scorer values are lagged by one trading day before execution. | `config.py`, `data.py`, `runner.py`, `tests/test_supervised_scorer.py` | A score built with date-`t` closing data can first affect the date-`t+1` rebalance. |
| Development and holdout evaluations use pre-period rows only as feature history. | `evaluation_protocol.py`, `tests/test_evaluation_protocol.py`, `runs/_archive/superseded_p0_20260712/ppo_tuning_p0_fixed/ppo_tuning_manifest.json`, `runs/_archive/superseded_p0_20260712/scorer_ordered_p0_fixed/scorer_ppo_manifest.json` | Context rows construct the first state; their returns are excluded from metrics. |
| Wealth metrics include the first realized return and start from wealth 1.0. | `reporting.py`, `tests/test_reporting.py` | The metric series contains every realized portfolio return in `eval.csv`. |
| Decision dates and wealth-realization dates are distinct. | `runner.py`, `baselines.py`, `tests/test_backtest_timestamps.py` | `decision_timestamp` is date `t`; `timestamp` is the date-`t+1` wealth observation. |
| Long-only PPO had the highest Sharpe ratio in the corrected tuning study. | `runs/_archive/superseded_p0_20260712/ppo_tuning_p0_fixed/ppo_tuning_summary.csv` | This is a single-seed 2024 development result, not an independent test estimate. |
| Trainable Hybrid had the highest return in the corrected scorer ablation. | `runs/_archive/superseded_p0_20260712/scorer_ordered_p0_fixed/scorer_ppo_summary.csv` | This is a single-seed 2024 development result and did not retain first place in 2025. |
| Costs reduced return by about 0.20 percentage points for the selected development checkpoint. | `runs/_archive/superseded_p0_20260712/cost_ablation_p0_fixed/summary/cost_ablation_summary.csv` | The result depends on the current account scale, turnover, and cost parameters. |
| Frozen Blend had the highest return and Sharpe ratio in the corrected 2025 comparison. | `runs/_archive/superseded_p0_20260712/final_2025_p0_fixed/final_2025_summary.csv` | The run is a corrected holdout re-evaluation, not a pristine sealed test, because earlier invalid 2025 artifacts existed. |
| The project does not establish uniform dominance over classical baselines. | `runs/_archive/superseded_p0_20260712/final_2025_p0_fixed/final_2025_summary.csv` | Minimum volatility had the smallest 2025 drawdown, and scorer rankings changed between 2024 and 2025. |

## Invalid historical evidence

Do not cite metrics or figures from `runs/_archive/invalid_preP1_20260712/ppo_tuning_main/`,
`runs/_archive/invalid_preP1_20260712/scorer_ordered_main/`,
`runs/_archive/invalid_preP1_20260712/final_2025/`, or the historical
`runs/fppo_train_20260615_224859*` cost runs. The reasons and replacement
directories are recorded in `runs/P0_RESULT_VALIDITY.md`.
