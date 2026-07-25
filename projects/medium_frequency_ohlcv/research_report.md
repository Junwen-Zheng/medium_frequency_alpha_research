# Medium-Frequency Equity Signal Research — Stage 8

> **Draft evidence review — pending human approval.** This is not yet a retained finding in `key_notes.md`.

## Working interpretation

The strategy produced positive after-cost performance in this frozen sample, including the 61-stock broader universe (22.43% annualized, Sharpe 1.051 at 10 bps) and the group-neutral variant (9.88%, Sharpe 0.761). However, the current evidence is insufficient to claim robust or generalizable alpha. In the four-fold walk-forward exercise, model-selection diagnostics were unfavorable; the long-only equal-weight reference had higher risk-adjusted performance (Sharpe 1.312); monthly performance deteriorated sharply between 2024 (1.761 Sharpe) and 2025 (0.107 Sharpe); and neutralization materially reduced both return and Sharpe, consistent with material exposure sensitivity.

## Decisive statistics

| Test | Annualized return | Sharpe | Key comparison |
|---|---:|---:|---|
| Original 15-stock monthly model, 10 bps | 32.50% | 0.857 | Equal-weight Sharpe 1.694 |
| Broader 61-stock monthly model, 10 bps | 22.43% | 1.051 | Equal-weight Sharpe 1.312; momentum Sharpe 1.064 |
| Group-neutral broader model, 10 bps | 9.88% | 0.761 | Return and Sharpe both lower than the unneutralized model |

| Walk-forward selection diagnostic | Value |
|---|---:|
| Mean selected test Rank IC | 0.0095 |
| Positive test folds | 3/4 |
| Validation/test Rank-IC correlation | -0.9999 |
| Selected model best or tied | 1/4 |

## Implementation and subperiod sensitivity

At 10 bps, the strongest tested rebalance schedule was biweekly (52.21%, Sharpe 1.455), not monthly (32.50%, Sharpe 0.857). This is an ex-post sensitivity result, not a fresh-holdout selection decision.

The monthly result was concentrated in the earlier sample: 2024 Sharpe 1.761 versus 2025 Sharpe 0.107; first-half Sharpe 1.966 versus second-half Sharpe 0.015.

## Exposure and decision gate

At 10 bps, the broader model had beta 0.758 and correlation 0.535 to equal weight. Mega-cap technology accounted for 30.03% average absolute group weight. Group neutralization reduced annualized return from 22.43% to 9.88%.

- **Do not claim:** robust, general, production-ready alpha.
- **Keep investigating only if:** a fresh holdout, stronger point-in-time data, and cleaner factor/industry controls confirm the signal.
- **Approval status:** pending explicit human review; no durable finding is recorded yet.

## Evidence boundary and limitations

- Frozen source: `real_public_ohlcv`, 30,150 rows and 15 primary-universe tickers; all 61 Stage 8 requested tickers were available.
- Public OHLCV is not an institutional point-in-time database; the hand-defined universe is not survivorship-free.
- Group labels are coarse proxies rather than a complete risk model.
- Costs omit market impact, borrow, and capacity; portfolio construction is diagnostic.
- Rebalance-frequency and neutralization comparisons are in-sample robustness diagnostics, not independent confirmation.
- Every displayed number is derived from the committed evidence snapshot under `results/evidence/` and verified against `SHA256SUMS`.
