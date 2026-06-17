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

Older process notes were merged into these two documents to keep the workspace
small and easier to navigate.

## Code Map

- `config.py`: shared configuration and numerical constants.
- `data.py`: market CSV loading and feature tensor construction.
- `env.py`: vectorized portfolio environment and reward/transition logic.
- `portfolio.py`: action-to-weight mapping and transaction-cost math.
- `ppo.py`: rollout buffer, GAE, rollout collection, and PPO update.
- `models.py`: PatchTST encoder and actor-critic networks.
- `runner.py`: training loop, checkpoint backtest, and CLI parsing.
- `baselines.py`: buy-and-hold, equal-weight, risk-parity, and min-vol baselines.
- `reporting.py`: training plots and evaluation metrics.
- `validation.py`: backtest comparison plots.
- `ablation.py`: cost-vs-no-cost ablation plots.

## Smoke Test

Run a lightweight end-to-end test:

```bash
python run_fppo.py \
  --data-path /Users/luozijian/Desktop/PPO/train.csv \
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

## Training And Backtest

Normal training uses `runner.train()` and then automatically runs a sequential
backtest plus baseline validation:

```bash
python run_fppo.py \
  --data-path /Users/luozijian/Desktop/PPO/train.csv \
  --run-dir runs/fppo_train \
  --device cpu
```

Backtest an existing checkpoint without retraining:

```bash
python run_fppo.py \
  --data-path /Users/luozijian/Desktop/PPO/train.csv \
  --run-dir runs/fppo_backtest \
  --backtest \
  --checkpoint runs/fppo_train_20260615_224859/checkpoint.pt \
  --device cpu
```

## Cost Ablation

The current report-ready cost ablation compares the same checkpoint under normal
transaction costs and zero transaction costs:

```bash
python run_fppo.py \
  --data-path /Users/luozijian/Desktop/PPO/train.csv \
  --run-dir runs/fppo_train_20260615_224859_cost_1_backtest \
  --backtest \
  --checkpoint runs/fppo_train_20260615_224859/checkpoint.pt \
  --device cpu \
  --cost-scale 1

python run_fppo.py \
  --data-path /Users/luozijian/Desktop/PPO/train.csv \
  --run-dir runs/fppo_train_20260615_224859_cost_0_backtest \
  --backtest \
  --checkpoint runs/fppo_train_20260615_224859/checkpoint.pt \
  --device cpu \
  --cost-scale 0

python run_ablation.py \
  --with-cost-dir runs/fppo_train_20260615_224859_cost_1_backtest \
  --no-cost-dir runs/fppo_train_20260615_224859_cost_0_backtest \
  --out-dir runs/fppo_train_20260615_224859/ablation_plots
```

Main artifacts:

- `runs/fppo_train_20260615_224859/ablation_plots/cost_ablation_panel.png`
- `runs/fppo_train_20260615_224859/ablation_plots/wealth_cost_ablation.png`
- `runs/fppo_train_20260615_224859/ablation_plots/metrics_cost_ablation.png`
- `runs/fppo_train_20260615_224859/ablation_plots/cost_ablation_summary.csv`

## Current Validation Focus

The project currently keeps the experiment package intentionally compact:

- PPO diagnostics: `approx_kl`, `clip_fraction`, `policy_entropy`,
  `value_explained_var`, `kl_early_stop_count`.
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
- Exploration schedule: `sigma_max` and `ent_coef` are linearly annealed
  toward `--sigma-max-final` and `--ent-coef-final` over `--anneal-iters`.
  The default schedule now starts with higher exploration (`sigma_max=1.0`)
  and anneals more slowly to `sigma_max_final=0.5`, while still logging
  `approx_kl`, `clip_fraction`, and entropy for safety.
- Market-friction ablation: `--cost-scale 1` vs `--cost-scale 0`.
- Baselines: buy-and-hold, equal weight, risk parity, and min-vol.
