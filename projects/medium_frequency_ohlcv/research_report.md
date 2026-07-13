# Medium-Frequency Equity Signal Research

## Verdict

> The current OHLCV feature set does not provide robust evidence of a general medium-frequency equity alpha.

The original small-universe monthly result weakened under broader-universe, baseline, and exposure tests. The useful result is the falsification record: the pipeline found a promising profile, then showed where it failed.

## Evidence boundary

The pre-adaptation repository committed the qualitative Stage 8 interpretation but not the generated Stage 8 metric tables under `outputs/`. This report uses only statements supported by committed code, config, and narrative. It does not reconstruct unavailable values or draw charts from missing numbers.

## Research setup

| Item | Committed setup |
|---|---|
| Data | Public `yfinance` OHLCV; real-data-first workflow |
| Primary universe | 15 large, liquid U.S. equities |
| Stage 8 robustness universe | 61 requested tickers across hand-defined groups |
| Target | 10-trading-day forward relative return |
| Validation | Chronological train/validation/test plus walk-forward folds |
| Models | Ridge, random forest, optional small PyTorch MLP |
| Final implementation tested | Monthly rebalance |
| Cost grid | 0, 5, 10, and 25 bps |

## Evidence summary

| Test | Observation | Research implication |
|---|---|---|
| Leakage and data boundary | Forward returns are computed within ticker; synthetic data is restricted to tests and smoke runs. | The remaining weakness is not explained by an obvious label-alignment or data-mode error. |
| Walk-forward stability | Model selection and out-of-sample behavior were mixed across folds. | A single split was not sufficient evidence. |
| Feature-family ablation | Volatility-adjusted price action looked better than raw price/volume features, but was not consistently positive. | Prefer the adjusted family, but do not claim stable alpha. |
| Costs and rebalance frequency | Faster trading was cost-sensitive; monthly rebalancing produced the most credible implementation profile. | Test robustness of the slower profile rather than add model complexity. |
| Subperiod and exposure checks | The original monthly result was positive but uneven, with concentration and equal-weight concerns. | The result required broader-universe and neutralization tests. |
| Broader universe at 10 bps | The selected model was negative; equal weight and simple momentum were stronger. | The original result did not generalize cleanly. |
| Group-neutral construction at 10 bps | The selected model became positive, but remained below equal weight. | Neutralization helped diagnostically, not enough to support a broad alpha claim. |

## Decision

- **Reject:** a general tradable-alpha claim for the current OHLCV-only feature set.
- **Keep:** the research workflow and negative Stage 8 result as evidence of disciplined falsification.
- **Next gate:** stronger point-in-time data, cleaner exposure controls, or a genuinely new economic mechanism.

## Limitations

- Public OHLCV is not an institutional point-in-time database.
- The universe is hand-defined and not survivorship-free.
- Group labels are a coarse proxy, not a full risk model.
- Costs omit market impact, borrow, and capacity constraints.
- Portfolio construction is diagnostic rather than production-grade.
- Exact Stage 8 metric tables from the original run were not committed.
