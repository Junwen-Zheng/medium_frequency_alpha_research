# Medium-Frequency Equity Signal Research

A reproducible research pipeline for testing whether public OHLCV-derived features contain medium-horizon cross-sectional information for liquid U.S. equities.

The project is deliberately cautious. It does **not** claim a production-ready alpha signal. Its purpose is to show a research process: define transparent hypotheses, build point-in-time features, prevent leakage, evaluate out-of-sample behavior, stress turnover and transaction costs, compare against simple baselines, and document where the signal breaks.

## Research question

Can lagged price, volume, volatility, and liquidity features rank future relative returns over a 5-20 trading-day horizon after realistic research controls?

The current answer is cautious:

- The original small-universe monthly strategy looked positive after reducing turnover.
- Exposure and baseline tests showed that equal-weight performance and concentration were important concerns.
- A broader sector-balanced universe weakened the selected model materially.
- A simple group-neutral construction improved the selected signal, but still did not beat the equal-weight benchmark.

The repo should therefore be read as an honest signal-research case study, not as a claim of tradable alpha.

## What the project tests

- Point-in-time feature construction using lagged OHLCV inputs.
- Forward-return labels computed within ticker boundaries.
- Cross-sectional relative-return targets.
- Time-based train / validation / test splits.
- Ridge, random forest, and small optional PyTorch MLP baselines.
- Rank-IC, signal decay, walk-forward stability, and regime-sliced diagnostics.
- Cost-aware long/short portfolio diagnostics.
- Rebalance-frequency and turnover sensitivity.
- Monthly subperiod robustness.
- Exposure, ticker-concentration, and group-concentration diagnostics.
- Broader-universe and group-neutral robustness tests.

## Repository structure

```text
config/default.yaml        Main experiment configuration and universe definitions
src/data.py                Real public OHLCV download and offline smoke-test data
src/features.py            Point-in-time features and forward-return targets
src/models.py              Ridge, random forest, and optional PyTorch MLP baselines
src/evaluation.py          Rank-IC, signal decay, and stability diagnostics
src/regime.py              Ex-ante market-regime labels for diagnostic slicing
src/backtest.py            Market-neutral long/short backtest utilities
src/exposure.py            Exposure, baseline, and universe-robustness diagnostics
src/reporting.py           Markdown report generation
src/workflow.py            End-to-end research workflow
tests/                     Leakage, alignment, robustness, and workflow tests
docs/research_log/         Iteration notes and research decisions
docs/study_notes/          Implementation audit notes
reports/research_report.md Manual research interpretation
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Primary research path: real public data
python -m src.cli run --config config/default.yaml

# Offline smoke test only; not research evidence
python -m src.cli run --config config/default.yaml --smoke-test

pytest -q
```

Generated CSV outputs are written to `outputs/`. The generated Markdown report is written to `reports/generated_research_report.md`.

Generated outputs are intentionally not the main source of truth in git history. The important committed pieces are the workflow, tests, configuration, and manual research interpretation.

## Research stages

| Stage | Purpose | Main takeaway |
| --- | --- | --- |
| Stage 1 | Clean research framing and leakage controls | Synthetic data is for tests only; real public OHLCV is the research path. |
| Stage 2 | Real-data workflow boundary | The workflow should fail loudly instead of silently switching to synthetic evidence. |
| Stage 3/4 | Walk-forward robustness | Single split evidence was not enough; model selection was unstable across time. |
| Stage 5 | Feature-family ablation | Volatility-adjusted price-action features looked more promising than raw features, but evidence remained mixed. |
| Stage 6 | Cost-aware backtest diagnostics | The signal was highly sensitive to transaction costs. |
| Stage 7A | Rebalance-frequency diagnostics | Monthly rebalancing reduced turnover and improved after-cost behavior. |
| Stage 7B | Monthly subperiod robustness | Monthly results were positive but uneven across subperiods. |
| Stage 7C | Exposure and baseline diagnostics | The monthly signal beat simple momentum/reversal in the original universe, but equal-weight and concentration concerns remained. |
| Stage 8 | Universe and exposure robustness | The selected signal did not survive cleanly on a broader universe; group-neutral construction helped but did not beat equal-weight. |

## Current interpretation

The strongest evidence is about process, not alpha strength.

The project demonstrates that the workflow can find an initially promising result, then challenge it with stricter tests. Stage 8 is especially important because it weakens the original signal rather than making the project look cleaner. The broader-universe selected model fails after costs, while simple momentum and equal-weight benchmarks are stronger. The group-neutral variant is positive, but not strong enough to support a broad alpha claim.

That means the honest conclusion is:

> The current feature set does not provide robust evidence of a general medium-frequency equity alpha. The research process is useful because it exposes where the signal is sample-, universe-, and exposure-sensitive.

## Important limitations

- The public OHLCV data source is not an institutional point-in-time database.
- The universe is hand-defined and not survivorship-free.
- Sector/group mapping is a coarse proxy, not a full risk model.
- Transaction costs are simplified and do not model market impact or borrow constraints.
- The long/short backtest is diagnostic, not production portfolio construction.
- Reported metrics depend on the selected sample window and universe definition.

## Next research directions

The next serious work should focus on stronger data and cleaner hypothesis design rather than adding model complexity:

1. Use a larger survivorship-controlled universe.
2. Add better point-in-time sector, industry, and risk exposure data.
3. Add event or fundamental features instead of relying only on OHLCV.
4. Test factor-neutral and industry-neutral portfolio construction.
5. Add turnover constraints and capacity-aware cost assumptions.
6. Preserve failed experiments and negative results as part of the research trail.
