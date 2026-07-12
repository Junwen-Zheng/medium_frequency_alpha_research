# Medium-Frequency Equity Signal Research Case Study

## 1. Research question

This case study asks whether simple public OHLCV-derived features contain medium-horizon cross-sectional information for liquid U.S. equities.

The practical research question is:

> If stocks are ranked using point-in-time price, volume, volatility, and liquidity features, do the resulting scores show persistent out-of-sample rank information and a cost-aware portfolio profile that survives robustness tests?

The answer is intentionally cautious. The project does not claim a deployable alpha signal. It documents a research process: define hypotheses, construct leakage-controlled data, test simple baselines, run chronological validation, measure cost and turnover sensitivity, compare against exposure and baseline explanations, and record negative evidence when the signal weakens.

## 2. Dataset and universe

### Current dataset

- Source: public OHLCV data through `yfinance`.
- Primary universe: a small set of large, liquid U.S. equities in `projects/medium_frequency_ohlcv/configs/default.yaml`.
- Stage 8 universe: a broader hand-defined sector/group mapping with 61 requested tickers.
- Date range: configured in `projects/medium_frequency_ohlcv/configs/default.yaml`.
- Target horizon: configurable, default 10 trading days.
- Unit of observation: `(date, ticker)`.

### Data-quality controls

- Rows with missing adjusted close are dropped.
- Features are built with lagged inputs to avoid same-day leakage.
- Forward returns are computed within each ticker boundary.
- Cross-sectional targets use stock forward return minus same-date cross-sectional mean.
- Train, validation, and test splits are chronological rather than random.
- Cross-sectional feature z-scores are clipped to reduce extreme outlier influence.
- Synthetic data is used only for tests and smoke checks, not research evidence.

### Dataset limitations

This is not an institutional point-in-time database. The universe is hand-defined and not survivorship-free. Public OHLCV data is sufficient for a reproducible public research exercise, but not enough to claim production-quality signal evidence.

## 3. Hypotheses tested

### H1: Short-term reversal

Recent 5-day underperformance may mean-revert over the next 5-20 trading days if the move reflects temporary overreaction or liquidity pressure.

Feature proxy: `reversal_5d`.

### H2: Medium-term momentum

Recent 20-60 day outperformance may continue if the move reflects delayed information diffusion or persistent flows.

Feature proxies: `momentum_20d`, `momentum_60d`.

### H3: Volatility-adjusted price action

Raw return features may be less comparable across stocks with different volatility regimes. Volatility-adjusted momentum and reversal may produce more stable cross-sectional rankings.

Feature proxies: `reversal_5d_vol_adj`, `momentum_20d_vol_adj`, `momentum_60d_vol_adj`.

### H4: Liquidity and attention proxies

Volume and dollar-volume shocks may proxy for attention or information arrival, but OHLCV alone cannot distinguish news, earnings, index effects, or noise.

Feature proxies: `volume_z_20d`, `dollar_volume_z_20d`, `liquidity_adjusted_momentum`.

## 4. Model stack

The model stack is deliberately simple.

### Ridge regression

Used as an interpretable linear baseline. If linear features cannot produce stable rank information, more flexible models require strong justification.

### Random forest

Used to test modest nonlinear interactions among momentum, reversal, volatility, and volume features.

### Optional PyTorch MLP

Used as a compact neural baseline, not as the center of the project. The goal is not to make the pipeline appear complex; it is to check whether a small nonlinear model adds stable predictive value over simpler baselines.

## 5. Evaluation framework

The primary research metric is daily rank-IC between model score and future relative return. Rank-IC is appropriate because the problem is cross-sectional ranking rather than exact return prediction.

The evaluation framework includes:

- validation rank-IC for model selection;
- test rank-IC for out-of-sample diagnostics;
- signal decay across multiple horizons;
- chronological walk-forward validation;
- regime-sliced rank-IC diagnostics;
- market-neutral long/short portfolio simulation;
- transaction-cost and turnover sensitivity;
- rebalance-frequency diagnostics;
- monthly subperiod robustness;
- exposure, ticker, group, and baseline comparisons;
- broader-universe and group-neutral robustness tests.

## 6. What did not work

This section is intentionally included. The project is meant to show the research path, including failed ideas and weakening evidence.

### Raw one-day return as a standalone signal

Raw one-day return was too noisy to support a standalone signal claim. It remains useful only as a supporting feature.

Decision: keep `ret_1d_lag1` as an input, not as the core hypothesis.

### Overemphasis on neural modeling

A small PyTorch MLP can look sophisticated, but on a small OHLCV universe it does not automatically create better research evidence.

Decision: treat the MLP as a comparison point, not the main claim.

### Pipeline framing without research decisions

A fixed workflow is not enough. The important part is documenting why each test was added and what the result ruled out.

Decision: keep the code reproducible and use reports/logs to document the human research decisions.

### Volume features as an alpha claim

Volume z-score features are intuitive, but in this setup they are not enough to support a robust signal claim without richer event context.

Decision: keep volume features as diagnostic inputs and avoid overstating them.

## 7. Stage-by-stage interpretation

### Stage 1: Research ownership and leakage controls

The first cleanup focused on correctness and research boundaries. Synthetic data was kept for tests and smoke checks only. The research path uses real public OHLCV data. Forward returns were audited to ensure labels are shifted within ticker boundaries.

Main lesson: correctness and data provenance matter more than a polished result.

### Stage 2: Real-data workflow boundary

The workflow was changed so real-data runs remain the primary path and synthetic data cannot silently become research evidence.

Main lesson: a research report should always make clear whether results came from real public data or synthetic smoke-test data.

### Stage 3/4: Walk-forward robustness

Walk-forward diagnostics tested whether the signal survived repeated chronological out-of-sample evaluation. The result was mixed. Model selection was unstable across folds, and validation performance did not reliably predict test performance.

Main lesson: a single split was not enough to support a robust signal claim.

### Stage 5: Feature-family walk-forward ablation

The volatility-adjusted price-action family had better average behavior than the raw price/volume family, but both families were positive in only part of the walk-forward sample.

Main lesson: volatility-adjusted features were a better direction, but still not enough evidence for a stable alpha.

### Stage 6: Cost-aware diagnostics

The selected long/short portfolio was tested across 0, 5, 10, and 25 bps transaction-cost assumptions. The signal was highly sensitive to trading costs; higher-cost assumptions weakened or erased the edge.

Main lesson: turnover and implementation assumptions can dominate weak cross-sectional signal evidence.

### Stage 7A: Rebalance-frequency and turnover reduction

Daily, weekly, biweekly, and monthly rebalancing were compared. Monthly rebalancing reduced turnover and preserved after-cost performance better than faster implementation schedules.

Main lesson: slower implementation improved the strategy profile, so the next tests should focus on whether the monthly result is robust rather than adding model complexity.

### Stage 7B: Monthly subperiod robustness

Monthly rebalancing was tested across the full sample, calendar-year slices, and first-half / second-half splits. The full-sample result was positive, but the strength was uneven across periods.

Main lesson: monthly implementation was more credible than faster rebalancing, but still sample-sensitive.

### Stage 7C: Exposure and baseline diagnostics

The monthly strategy was compared against exposure, ticker concentration, group concentration, long/short-leg behavior, equal-weight performance, simple 20-day momentum, and simple 20-day reversal.

The selected monthly strategy beat simple momentum/reversal in the original small universe, but the equal-weight benchmark was strong and concentration concerns remained.

Main lesson: the result could not be interpreted as clean general alpha without testing a broader universe and neutralized exposure construction.

### Stage 8: Universe and exposure robustness

Stage 8 tested a broader sector-balanced universe and added a simple group-neutral construction.

The broader-universe selected model did not survive cleanly. At 10 bps, the selected model was negative, while the equal-weight benchmark and simple momentum baseline were materially stronger. The group-neutral selected model was positive and reduced some concentration concerns, but it still did not beat equal-weight.

Main lesson: the original result was likely universe-, sample-, and concentration-sensitive. The group-neutral result is useful as a diagnostic, but not strong enough to support a broad alpha claim.

## 8. Current conclusion

The strongest honest conclusion is:

> The current feature set does not provide robust evidence of a general medium-frequency equity alpha. The original small-universe result weakened under broader-universe and baseline tests. The project is still useful because it demonstrates a disciplined research process that tries to invalidate the signal rather than only optimize it.

The most credible part of the project is the research workflow:

- point-in-time feature construction;
- explicit forward-return alignment checks;
- real-data-first workflow discipline;
- chronological validation and walk-forward testing;
- model and feature-family comparison;
- cost-aware portfolio diagnostics;
- turnover and rebalance-frequency tests;
- subperiod robustness checks;
- exposure, ticker, group, and baseline diagnostics;
- broader-universe and group-neutral robustness tests;
- documentation of negative evidence.

## 9. Important limitations

- Public OHLCV data is not institutional point-in-time data.
- The universe is hand-defined and not survivorship-free.
- Stage 8 group mapping is a coarse proxy, not a full sector or risk model.
- Transaction costs are simplified and do not include market impact, borrow costs, or capacity constraints.
- The portfolio construction is diagnostic, not production-grade.
- Results depend heavily on sample period, universe definition, and rebalance assumptions.

## 10. Next research directions

The next useful work should improve data quality and hypothesis quality before adding more model complexity:

1. Use a larger survivorship-controlled universe.
2. Add point-in-time sector, industry, and factor exposure data.
3. Add event/fundamental features such as earnings timing, revisions, or valuation signals.
4. Compare factor-neutral, industry-neutral, and market-neutral portfolio construction.
5. Add turnover constraints and richer transaction-cost assumptions.
6. Add capacity, borrow, and liquidity filters.
7. Preserve additional failed experiments so the research trail remains honest.
