# P1 Evidence Ledger

| Report statement | Authoritative evidence | Interpretation boundary |
| --- | --- | --- |
| The market feature window ends at `t-1`, execution occurs at date `t`, and wealth uses the `t -> t+1` return. | `runner.py`, `env.py`, `provenance.py`, `tests/test_backtest_timestamps.py` | Current account variables are marked before execution; the realized next return is an outcome, not a decision input. |
| External scorer values are lagged by one trading day. | `config.py`, `data.py`, `runner.py`, `tests/test_core_correctness.py` | Date-`t` closing information cannot affect the date-`t` close execution. |
| Five-day scorer labels do not cross temporal split boundaries. | `prepare_scorer_data.py`, `tests/test_scorer_boundaries.py`, `data/scorer_f2_selected/feature_spec.json` | Train and development labels may finish inside the explicit five-trading-day embargo, but before the next split starts. |
| Transaction cost is charged exactly once. | `reward.py`, `tests/test_core_correctness.py`, P1 cost ablation | Cost enters `W[t+1]`; it is not subtracted again from net log wealth. |
| L1 turnover and one-way turnover are distinct. | `reward.py`, `eval.csv`, P1 summary CSV files | The reward uses L1 change; one-way turnover is half of L1 and is reported separately. |
| KL protection rejects an excessive update before parameters change. | `ppo.py`, `tests/test_core_correctness.py` | This is an implementation safety condition, not proof of PPO convergence. |
| Moderate turnover regularization had the best development Sharpe. | `runs/ppo_tuning_p1_fixed/ppo_tuning_summary.csv` | Seed 42 only; `turnover_0006` reached Sharpe 2.0770 on 2024 development data. |
| Lower final noise produced the best tuning return. | `runs/ppo_tuning_p1_fixed/ppo_tuning_summary.csv` | `sigma_final_035` returned 0.2261; the intermediate 0.50 schedule did not retain the gain. |
| Trainable Hybrid led the P1 scorer ablation. | `runs/scorer_ordered_p1_fixed/scorer_ppo_summary.csv` | Return 0.2884 and Sharpe 1.9242 on one 2024 development seed; No-Scorer had lower drawdown. |
| Costs had a small, correctly signed effect. | `runs/cost_ablation_p1_fixed/summary/cost_ablation_summary.csv` | Return fell from 0.2904 to 0.2884 for the same checkpoint and action path. |
| Trainable Hybrid led the corrected 2025 re-evaluation. | `runs/final_2025_p1_fixed/final_2025_summary.csv` | Return 0.2385 and Sharpe 1.1872; this is not a pristine sealed test. |
| Hybrid superiority is not statistically decisive. | `runs/uncertainty_p1_fixed/2025_hybrid_vs_equal.json`, `uncertainty_analysis.py` | The 10-day circular-block bootstrap 95% interval for terminal-wealth difference includes zero. |
| The Risk Parity baseline uses equal positive risk contributions. | `baselines.py`, `tests/test_core_correctness.py`, refreshed P1 baseline artifacts | The corrected baseline returned 0.1772 in 2024 and 0.1160 in 2025; it no longer uses the unstable multiplicative update. |
| The method does not uniformly dominate classical baselines. | `runs/final_2025_p1_fixed/final_2025_summary.csv` | Min-Vol had the smallest drawdown; the study covers one main RL seed and one holdout year. |
| A single decision can be audited in portfolio space. | `runs/final_2025_p1_fixed/DECISION_EXAMPLE_2025-06-02.md` | The direct scorer counterfactual holds policy output fixed and does not remove training-time scorer influence. |
