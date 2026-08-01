# Paper Evidence Map

This folder is reserved for papers collected for the FPPO seminar project.

Last updated: 2026-06-17

Stock-selection-specific literature and the implementation decision are now
tracked in:

- `STOCK_SELECTION_RESEARCH_PLAN.md`
- `../.research/literature_matrix.md`

Suggested usage:

- Put PDFs directly in this `papers/` folder.
- Use short, stable filenames such as `schulman2017_ppo.pdf` or
  `liu2022_finrl_meta.pdf`.
- When a paper is used in the report, record here what claim it supports.

## Folder Purpose

This document is not a literature review. It is an evidence map for writing:

- what each paper is used to justify;
- which part of the seminar argument it supports;
- whether it is background, method, experiment-design, or simulator evidence.

## Recommended Naming

Suggested PDF names:

- `schulman2017_ppo.pdf`
- `petrazzini2021_ppo_beta_policy.pdf`
- `henderson2017_drl_that_matters.pdf`
- `agarwal2021_statistical_precipice.pdf`
- `patterson2023_empirical_design_rl.pdf`
- `jiang2017_portfolio_rl.pdf`
- `liu2020_finrl.pdf`
- `liu2021_finrl_framework.pdf`
- `liu2022_finrl_meta.pdf`
- `amrouni2021_abides_gym.pdf`
- `bao2019_liquidation_strategy_analysis.pdf`
- `nie2022_patchtst.pdf`
- `wang2023_cvar_rl.pdf`
- `wang2024_oce_rl.pdf`

## Evidence Mapping

### 1. PPO Correctness And Stability

#### Schulman et al. (2017)

- Suggested file: `schulman2017_ppo.pdf`
- Main use:
  - justify PPO clipped objective;
  - justify policy-ratio monitoring;
  - justify entropy regularization as a standard PPO training component.
- Supports which project content:
  - PPO implementation section;
  - `approx_kl`, `clip_fraction`, `policy_entropy` diagnostics;
  - why PPO stability checks belong in the seminar report.

#### Petrazzini and Antonelo (2021), PPO with Continuous Bounded Action Space via the Beta Distribution

- Suggested file: `petrazzini2021_ppo_beta_policy.pdf`
- Main use:
  - justify that PPO itself does not require a specific continuous-action distribution;
  - support that Gaussian policies parameterized by `mu` and `sigma` are the common baseline in continuous-action PPO;
  - justify deterministic evaluation by taking the policy mean.
- Supports which project content:
  - explanation of why the policy outputs `mu_a` and `sigma_a`;
  - explanation of sampled action versus mean action;
  - method-section wording for continuous-action PPO.

#### Henderson et al. (2017), Deep Reinforcement Learning that Matters

- Suggested file: `henderson2017_drl_that_matters.pdf`
- Main use:
  - justify that single-run RL results are not enough;
  - justify sensitivity to randomness, seeds, and implementation details.
- Supports which project content:
  - why multi-seed evaluation is academically necessary;
  - why we should avoid overclaiming from one backtest curve;
  - why PPO correctness validation matters before claiming improvement.

#### Agarwal et al. (2021), Deep RL at the Edge of the Statistical Precipice

- Suggested file: `agarwal2021_statistical_precipice.pdf`
- Main use:
  - justify uncertainty reporting;
  - justify stronger statistical treatment of RL experiments.
- Supports which project content:
  - future multi-seed experiment design;
  - mean/std or interval reporting instead of one best run;
  - seminar discussion on reproducibility.

#### Patterson et al. (2023), Empirical Design in Reinforcement Learning

- Suggested file: `patterson2023_empirical_design_rl.pdf`
- Main use:
  - justify careful RL experiment design;
  - justify stability checks, fair comparisons, and reporting discipline.
- Supports which project content:
  - experiment section design;
  - ablation design;
  - why diagnostics and controlled tests are part of the contribution.

### 2. Financial RL Environment And Simulator Realism

#### Jiang et al. (2017), A Deep Reinforcement Learning Framework for the Financial Portfolio Management Problem

- Suggested file: `jiang2017_portfolio_rl.pdf`
- Main use:
  - justify portfolio management as an RL problem;
  - justify transaction-cost-aware portfolio reward;
  - provide a classic portfolio-RL baseline reference.
- Supports which project content:
  - MDP formulation;
  - state/action/reward description;
  - why costs must be part of the environment feedback.

#### Liu et al. (2020), FinRL

- Suggested file: `liu2020_finrl.pdf`
- Main use:
  - justify train-test-trade workflow;
  - justify financial RL pipeline design;
  - support practical simulator construction choices.
- Supports which project content:
  - benchmark workflow;
  - baseline comparison setup;
  - reproducible financial RL experiment framing.

#### Liu et al. (2021), FinRL Framework

- Suggested file: `liu2021_finrl_framework.pdf`
- Main use:
  - support modular financial RL environment design;
  - support the idea that reward, simulator, and evaluation must be aligned.
- Supports which project content:
  - system-level explanation of the project;
  - why environment realism and evaluation protocol matter together.

#### Liu et al. (2022), FinRL-Meta

- Suggested file: `liu2022_finrl_meta.pdf`
- Main use:
  - justify market friction, low signal-to-noise ratio, overfitting, and realistic benchmarking as core issues;
  - justify simulator realism and benchmark discipline in financial RL.
- Supports which project content:
  - transaction-cost ablation;
  - simulator sanity checks;
  - baseline comparison;
  - discussion of backtest overfitting risk.

#### Amrouni et al. (2021), ABIDES-Gym

- Suggested file: `amrouni2021_abides_gym.pdf`
- Main use:
  - justify realistic market simulation environments for RL;
  - support the idea that market response and execution details matter.
- Supports which project content:
  - why a more realistic simulator improves experimental credibility;
  - liquidity or execution realism discussion;
  - related work on financial RL environments.

#### Bao and Liu (2019), Multi-Agent Deep Reinforcement Learning for Liquidation Strategy Analysis

- Suggested file: `bao2019_liquidation_strategy_analysis.pdf`
- Main use:
  - justify incorporating market impact and practical trading constraints;
  - support RL environment design for realistic execution settings.
- Supports which project content:
  - liquidity cap or impact-motivated simulator extensions;
  - argument that execution realism changes learned behavior;
  - related work on trading environment realism.

### 3. Representation And Architecture

#### Nie et al. (2022), PatchTST

- Suggested file: `nie2022_patchtst.pdf`
- Main use:
  - justify using patch-based time-series encoding;
  - justify why PatchTST is a reasonable market encoder.
- Supports which project content:
  - model architecture section;
  - explanation of why the encoder is not the main novelty of the seminar.

### 4. Risk-Sensitive RL Extension

#### Wang et al. (2023), CVaR Risk-Sensitive RL

- Suggested file: `wang2023_cvar_rl.pdf`
- Main use:
  - justify downside-risk-aware RL objectives;
  - support future reward extensions beyond simple return maximization.
- Supports which project content:
  - drawdown or downside-risk motivation;
  - future work section.

#### Wang et al. (2024), OCE Risk-Sensitive RL

- Suggested file: `wang2024_oce_rl.pdf`
- Main use:
  - justify a broader risk-measure perspective for RL objectives.
- Supports which project content:
  - theoretical motivation for risk-sensitive reward design;
  - future extension beyond the current reward.

## Claim-To-Paper Quick Index

| Claim to Support | Recommended Papers |
| --- | --- |
| Single-run RL results are unreliable | Henderson 2017, Agarwal 2021, Patterson 2023 |
| Multi-seed and uncertainty reporting are necessary | Henderson 2017, Agarwal 2021, Patterson 2023 |
| PPO does not require a fixed action distribution, but Gaussian `mu/sigma` policies are standard in continuous action | Schulman 2017, Petrazzini and Antonelo 2021 |
| Portfolio management can be formulated as an RL problem | Jiang 2017 |
| Transaction costs must be modeled in the environment | Jiang 2017, FinRL, FinRL-Meta |
| Financial RL needs realistic frictions and careful benchmarks | FinRL, FinRL-Meta, ABIDES-Gym, Bao and Liu 2019 |
| PPO diagnostics like KL and clip fraction are justified | Schulman 2017 |
| PatchTST is a reasonable encoder choice | Nie 2022 |
| Risk-sensitive reward design is a valid extension | Wang 2023, Wang 2024 |

## Status Tracking

Use this table as you collect the actual PDFs.

| Paper | PDF added? | Used in report? | Main section |
| --- | --- | --- | --- |
| Schulman et al. (2017) | Yes | Yes | PPO method |
| Petrazzini and Antonelo (2021) | Yes | Yes | Continuous-action PPO policy |
| Henderson et al. (2017) | Yes | Yes | Reproducibility |
| Agarwal et al. (2021) | Yes | Yes | Statistical reporting |
| Patterson et al. (2023) | Yes | Yes | Experiment design |
| Jiang et al. (2017) | Yes | Yes | MDP and reward |
| Liu et al. (2020) | Yes | Yes | Financial RL workflow |
| Liu et al. (2021) | Yes | Optional | Environment design |
| Liu et al. (2022) | Yes | Yes | Simulator realism |
| Amrouni et al. (2021) | Yes | Optional | Realistic market simulation |
| Bao and Liu (2019) | Yes | Optional | Execution realism |
| Nie et al. (2022) | Yes | Yes | Encoder justification |
| Wang et al. (2023) | Yes | Optional | Future work |
| Wang et al. (2024) | Yes | Optional | Future work |
