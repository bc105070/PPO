# Stock Selection Research Plan for FPPO

Date: 2026-06-19

The operational feature-by-feature experiment tracker is maintained in
`../FEATURE_ITERATION_ROADMAP.md`. Update that file after every scorer
experiment.

## Research Question

> Can a separately identifiable stock-scoring layer extract stable
> cross-sectional information from point-in-time market data and improve a PPO
> portfolio policy after realistic costs, without weakening simulator or PPO
> correctness?

This keeps the seminar centered on reinforcement learning. The scorer does not
replace PPO: it provides a denser representation of relative asset
attractiveness, while PPO still learns cash, exposure, long/short intensity,
turnover, and final portfolio weights under the simulator.

## Current Project Diagnosis

The present selection experiment is not yet a strong test of stock selection:

- The dataset contains 50 assets, 420 training dates, and 106 test dates. This
  gives many asset-day rows but only 420 independent cross-sectional ranking
  occasions. Large deep models are therefore high risk.
- The CSV contains open, high, low, close, volume, return, and six macro series.
  The current feature tensor uses close and return-derived technical features.
  Volume is used for execution realism, while OHLC structure, volume dynamics,
  and macro series are not used by the scorer.
- `PatchTST` receives all assets flattened into one market vector. This can
  produce a market embedding, but it does not preserve a clean per-asset
  representation for ranking.
- `AssetScorer` uses the last feature vector, the time-window mean, and the
  previous asset weight. It scores each asset independently and has no explicit
  cross-asset interaction or market-regime input.
- The scorer has no supervised future-return or ranking loss. It is trained only
  through PPO when its score changes the executed action.
- With the default `selection_bias_scale=0` and `selection_topk=0`, scores do not
  affect the action, so the scorer receives no useful policy gradient.
- Hard top-k masking changes diversification, gross exposure, and turnover at
  once. The failed top-k result therefore does not show that stock scoring is
  impossible; it shows that hard sparsity is an unsuitable first integration.

The first research task is therefore to establish whether a score has
out-of-sample predictive value before using it to constrain the portfolio.

## What Information Should Be Extracted

### Per-asset temporal features

Use point-in-time features available in the existing CSV:

- returns over 1, 5, and 20 days;
- momentum and short-term reversal;
- rolling volatility and downside volatility;
- overnight/intraday return when the data definition permits it;
- high-low range and close location within the daily range;
- log volume, volume change, and rolling volume z-score;
- rolling beta and correlation to the market proxy;
- relative strength versus the cross-sectional median.

### Market context

Use the six existing macro series as a separate context vector:

- S&P 500 level/return;
- VIX level/change;
- Treasury yield level/change;
- dollar index return;
- gold and crude-oil returns.

Market context should gate or condition the score. It should not be copied as
if it were an asset-specific feature.

### Cross-sectional context

At each date, normalize eligible features across assets using only information
available at that date. Candidate context:

- cross-sectional mean and dispersion;
- each asset's percentile/rank;
- a small attention block over asset embeddings;
- rolling correlation clusters if no sector metadata is available.

Do not introduce news or fundamentals in the first implementation. The assets
are anonymized, and point-in-time joins, reporting lags, survivorship bias, and
identifier mapping would become the dominant project risk.

## Three Implementation Schemes

### Scheme 1: Supervised Rank Scorer plus PPO

Recommended first implementation.

Architecture:

1. Build a per-asset sequence `[B, L, N, F]`.
2. Apply one shared lightweight temporal encoder to every asset.
3. Pool all asset embeddings to obtain a market-context vector.
4. Score each asset from its embedding, market context, macro context, and
   current weight.
5. Train scores on future cross-sectional returns.
6. Pass normalized scores to PPO as a state feature or a soft logit prior.

Training objective:

```text
L_score =
    alpha * Huber(predicted_return, future_return)
  + beta  * pairwise_rank_loss(scores, future_returns)
  + gamma * negative_soft_rank_IC(scores, future_returns)
```

Use a 5-day forward return as the initial label to reduce one-day noise, while
retaining no-lookahead construction. Compare it with a 1-day label as a small
ablation.

Training stages:

1. Pretrain scorer on chronological train data.
2. Select checkpoint on validation RankIC and after-cost top-bottom spread.
3. Freeze scorer and train PPO.
4. Optionally unfreeze with a small learning rate while retaining the
   supervised auxiliary loss.

PPO integration:

- Preferred: concatenate score and score uncertainty to the per-asset policy
  representation.
- Acceptable first version: add a bounded soft score bias to long/short logits.
- Avoid: hard top-k masks.

Advantages:

- Dense and interpretable learning signal.
- Clear separation between "can we rank stocks?" and "can PPO allocate them?"
- Feasible with the current project and seminar scope.

Disadvantages:

- Requires a validation period in addition to train and test.
- A useful RankIC does not guarantee superior net portfolio return.
- Joint fine-tuning requires care to prevent PPO from destroying the scorer.

### Scheme 2: Market-Conditioned Cross-Sectional Transformer

Architecture:

- shared per-asset temporal encoder;
- small cross-asset attention layer;
- macro-conditioned feature gate inspired by MASTER;
- supervised ranking head;
- PPO consumes the resulting asset embeddings and scores.

Advantages:

- Directly models relative opportunities and changing feature usefulness.
- More expressive than independent asset scoring.
- Stronger algorithmic contribution if it works.

Disadvantages:

- Only 420 training dates make attention over 50 assets easy to overfit.
- Harder to identify whether gains come from temporal encoding, attention, or
  market gating.
- Requires stronger regularization and more experiments.

Decision rule:

Implement only if Scheme 1 produces positive validation RankIC but still misses
obvious cross-asset effects.

### Scheme 3: Relation/Regime-Aware Scorer

Possible variants:

- RSR/HIST-style graph using sector or company relations;
- dynamic rolling-correlation graph;
- TRA-style mixture of scorer heads with a regime router;
- contrastive asset embeddings as graph or attention inputs.

Advantages:

- Handles common factors, changing correlations, and market regimes.
- Closest to current research on relation-aware stock prediction.

Disadvantages:

- Current anonymized assets have no sector or supply-chain metadata.
- Correlation graphs can encode risk co-movement without forecasting returns.
- Regime routing and meta-learning are too complex for the current sample and
  seminar timeline.

Decision rule:

Treat as future work unless the dataset is expanded substantially and asset
metadata becomes available.

## Recommended Experimental Workflow

### Stage 0: Data and leakage audit

- Split chronologically into train, validation, and untouched test.
- Fit normalization statistics on train only.
- Ensure label at date `t` uses returns strictly after `t`.
- Record the exact rebalance horizon and execution timing.
- Verify missing values and universe membership are point-in-time correct.

### Stage 1: Establish score predictability without PPO

Compare:

- linear/ridge scorer;
- two-layer MLP;
- shared GRU or lightweight temporal convolution;
- shared temporal encoder plus market-context pooling.

Evaluate:

- Pearson IC;
- Spearman RankIC;
- IC mean, standard deviation, and ICIR;
- top-minus-bottom return spread before and after costs;
- top-k hit rate;
- score and portfolio turnover;
- stability by month or market regime.

Do not proceed to PPO integration if validation RankIC is not consistently
positive or if the after-cost spread is negative.

### Stage 2: Test loss alignment

Under one fixed encoder, compare:

- Huber return regression;
- pairwise ranking;
- listwise ranking;
- Huber plus ranking;
- Huber plus ranking plus soft RankIC.

This is more informative than comparing several large architectures at once.

### Stage 3: Integrate with PPO

Compare three controlled variants:

- PPO without score;
- PPO with score appended to state;
- PPO with a bounded soft score bias.

Keep the simulator, PPO hyperparameters, seed, and data split fixed. Report both
score metrics and portfolio metrics.

### Stage 4: Add cross-asset modeling only if justified

Add one small cross-asset attention layer and test whether it improves
validation/test RankIC and after-cost performance. Do not combine attention,
graphs, regime routing, and new reward shaping in one experiment.

## Acceptance Criteria

A scoring layer should become part of the default model only if:

- validation and test RankIC are positive and directionally consistent;
- the score-sorted spread remains positive after estimated costs;
- PPO Sharpe improves or total return improves without a material drawdown
  deterioration;
- turnover does not approach the failed hard-top-k configuration;
- results are not driven by one short test subperiod or one seed.

## Recommended Next Code Change

Implement Scheme 1 incrementally in a separate supervised pipeline before
modifying PPO. Do not begin with the complete feature set from the original
Notebook.

### Minimal feature baseline

The first scorer uses six causal OHLCV-derived signals:

- one-day reversal;
- five-day momentum;
- twenty-day momentum;
- twenty-day realized volatility;
- twenty-day average intraday high-low range;
- twenty-day log-volume shock.

Each feature is calculated using information available at date `t`, then
cross-sectionally rank-normalized to `[-1, 1]`. This robust normalization is
aligned with the stock-ranking task and does not fit statistics on validation
or test data.

The initial model ladder is:

1. ridge regression as the statistical baseline;
2. a two-layer MLP using exactly the same six features;
3. only if the MLP produces stable validation RankIC, a small shared GRU over
   the feature sequence.

All models predict the same five-day forward return/rank label. Use Huber loss
first; add pairwise ranking loss only after the basic pipeline passes the
no-lookahead and validation checks.

### Feature expansion ladder

Add one block at a time and retain it only when validation RankIC and after-cost
top-minus-bottom spread improve:

| Stage | Added information | Purpose |
| --- | --- | --- |
| F0 | Six price/volume features | Minimum viable scorer |
| F1 | Market-relative return and rolling beta | Separate stock-specific strength from market direction |
| F2 | Six macro series transformed into returns/changes | Condition scores on market regime |
| F3 | Cross-asset average correlation and first PCA loading | Add compact risk-structure information |
| F4 | Sector/relation or learned cross-asset attention | Only after simpler blocks are proven useful |

Do not include the original Notebook's chip-distribution features in the first
four stages. They are computationally expensive, depend on a strong
volume-at-price approximation, and would make attribution difficult.

### Controlled experiment rule

Hold the model, label, split, seed, and training procedure fixed when testing a
new feature block. Do not add a new architecture and a new feature block in the
same experiment. The untouched 2025 test set is used once after decisions are
made on the 2024 validation set.

This staged design is the smallest change that directly tests the stock
selection hypothesis while keeping the later PPO contribution identifiable.

## Literature Sources

The comparison table and links are maintained in
`.research/literature_matrix.md`. The most central sources are:

- Gu, Kelly, and Xiu (2020), empirical machine learning for expected returns.
- Feng et al. (2019), temporal relational stock ranking.
- Nakagawa et al. (2019), RankIC-oriented neural stock selection.
- Zhang et al. (2021), listwise loss for long-short portfolio construction.
- Li et al. (2023), market-guided stock Transformer.
- Wang et al. (2019), attention-based stock selection within reinforcement
  learning.
