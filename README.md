# Medium-Frequency Equity Signal Research

A reproducible, human-directed research environment for testing whether public
OHLCV-derived features contain medium-horizon cross-sectional information for liquid
U.S. equities.

The coding structure is only one layer. The repository also makes the research contract
explicit: the human chooses and judges the question; an agent implements under committed
rules; exploratory output stays disposable; and only explicitly approved findings become
durable.

## Start here

**For a reviewer:** open
[`projects/medium_frequency_ohlcv/results/stage8_research_case_study.html`](projects/medium_frequency_ohlcv/results/stage8_research_case_study.html).
It is a concise, self-contained **draft evidence review** generated directly from a frozen
real-data snapshot. It is marked pending human approval and is not yet a retained finding.

**For an agent or contributor:** read [`AGENTS.md`](AGENTS.md), then
[`docs/README.md`](docs/README.md). Those files define where research lives, how an agent
must behave, and what can become durable.

**For the research pipeline:** start at
[`projects/medium_frequency_ohlcv/README.md`](projects/medium_frequency_ohlcv/README.md)
and its explicit config. The complete project registry is
[`projects/index.yaml`](projects/index.yaml).

## Current Stage 8 working interpretation

Can lagged price, volume, volatility, and liquidity features rank future relative returns
over a 5-20 trading-day horizon after realistic research controls?

The verified rerun produced positive sampled after-cost performance, including on a
61-stock broader universe and after group neutralization. However, the evidence does not
yet support a robust or generalizable-alpha claim:

- the selected-model walk-forward mean test Rank IC was small;
- the four-fold validation/test relationship was strongly negative, an adverse but statistically fragile diagnostic;
- the selection rule chose the ex-post best or tied model in only one of four folds;
- the long-only equal-weight reference had higher Sharpe than the broader selected model;
- neutralization materially reduced return and Sharpe, consistent with material exposure sensitivity; and
- monthly performance varied sharply across subperiods.

> **Working interpretation only:** sampled performance is positive, but the four-fold
> model-selection diagnostics were unfavorable, benchmark-relative evidence was mixed,
> subperiod performance deteriorated sharply, and neutralization results were consistent
> with material exposure sensitivity. These findings do not support promotion to a robust
> or generalizable-alpha claim.

No Stage 8 finding is currently recorded as human-approved in `key_notes.md`.

## Human-driven research loop

1. State the mechanism, decision timestamp, expected sign, horizon, universe, and a
   falsification criterion before implementation.
2. Describe each run in an explicit project config.
3. Send exploratory diagnostics to `outputs/` or another gitignored scratch area.
4. Review leakage risks, data provenance, baselines, costs, instability, and negative
   evidence with the human.
5. Freeze only the evidence needed for review, verify its checksums and data mode, and
   build a concise self-contained report.
6. Record a durable finding in `key_notes.md` only after explicit human approval.

The full workflow is in [`docs/researchers_guide.md`](docs/researchers_guide.md).

## What the current project tests

- Point-in-time feature construction using lagged OHLCV inputs.
- Forward-return labels computed within ticker boundaries.
- Cross-sectional relative-return targets.
- Time-based train, validation, test, and walk-forward splits.
- Ridge, random forest, and small optional PyTorch MLP baselines.
- Rank-IC, signal decay, walk-forward stability, and regime-sliced diagnostics.
- Cost-aware long/short portfolio diagnostics.
- Rebalance-frequency, turnover, and transaction-cost sensitivity.
- Monthly subperiod robustness.
- Exposure, ticker-concentration, and group-concentration diagnostics.
- Broader-universe, simple-baseline, and group-neutral robustness tests.

## Repository structure

```text
AGENTS.md                         Repository-wide agent entry point
docs/                             Layered working rules and historical research logs
projects/index.yaml               Discoverable registry of active/open research
projects/_template/               Skeleton for a new human-directed research question
projects/medium_frequency_ohlcv/  Current project, config, evidence, report, notes
projects/pairs_cointegration/     Hypothesis-first pairs research brief
projects/btc_overnight_equity_open/ Clock/alignment-sensitive BTC/equity research brief
src/                              Shared reviewed research implementation
tests/                            Research-correctness and repository-invariant tests
data/                             Local or regenerable market data boundary
outputs/                          Disposable exploratory outputs
config/default.yaml               Compatibility link to the current project config
reports/research_report.md        Compatibility link to the generated project report
```

The current project is canonical under `projects/medium_frequency_ohlcv/`. The root
`config/` and `reports/` paths remain compatibility symlinks so existing commands and
links do not silently diverge from the project-local record.

## Data and result boundary

| Kind | Location | In git? | Role |
|---|---|---:|---|
| Raw/downloaded data | `data/` or an external store | No | Input data; large or regenerable |
| Exploratory output | `outputs/`, project scratch/cache | No | Disposable diagnostics awaiting judgement |
| Run configuration | `projects/<name>/configs/` | Yes | Explicit, diffable research specification |
| Frozen review evidence | `projects/<name>/results/evidence/` | Yes | Checksummed inputs to a reviewer artifact |
| Draft evidence report | `projects/<name>/results/*.html` marked pending | Yes | Review material, not yet a retained finding |
| Approved decision | `projects/<name>/key_notes.md` | Yes | Explicit human judgement linking evidence to a kept result |

Synthetic data is permitted only for tests and explicit smoke checks. The workflow and
report builder must fail loudly rather than silently substitute a different data mode,
universe, horizon, model, cost assumption, or evidence file.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Primary research path: real public data
python -m src.cli run \
  --config projects/medium_frequency_ohlcv/configs/default.yaml

# Offline smoke test only; never research evidence
python -m src.cli run \
  --config projects/medium_frequency_ohlcv/configs/default.yaml \
  --smoke-test

# Verify the frozen evidence and regenerate Markdown + HTML
python projects/medium_frequency_ohlcv/helpers/build_stage8_report.py

pytest -q
```

A new exploratory run does not automatically replace the committed evidence snapshot or
become a finding. Snapshot replacement and approval remain explicit human gates.

## Research stages

| Stage | Purpose | Main takeaway |
| --- | --- | --- |
| Stage 1 | Clean research framing and leakage controls | Synthetic data is for tests only; real public OHLCV is the research path. |
| Stage 2 | Real-data workflow boundary | The workflow should fail loudly instead of silently switching to synthetic evidence. |
| Stage 3/4 | Walk-forward robustness | Average selected test Rank IC was small and the four-fold model-selection diagnostics were unfavorable. |
| Stage 5 | Feature-family ablation | Volatility-adjusted features had a higher mean test Rank IC, but validation/test relationships remained negative. |
| Stage 6 | Cost-aware backtest diagnostics | Performance deteriorated materially as costs increased. |
| Stage 7A | Rebalance-frequency diagnostics | Biweekly was strongest ex post at 10 bps; this requires fresh-holdout confirmation. |
| Stage 7B | Monthly subperiod robustness | Monthly performance was strong in 2024 and near zero in 2025. |
| Stage 7C | Exposure and baseline diagnostics | The small-universe model was positive, but equal weight had much higher Sharpe. |
| Stage 8 | Universe and exposure robustness | The broader model remained positive, but equal weight had higher Sharpe and neutralization materially reduced performance. |

## Important limitations

- The public OHLCV source is not an institutional point-in-time database.
- The universe is hand-defined and not survivorship-free.
- Sector/group mapping is a coarse proxy, not a full risk model.
- Transaction costs are simplified and omit market impact, borrow, and capacity.
- The long/short backtest is diagnostic, not production portfolio construction.
- Rebalance and neutralization comparisons are not independent holdouts.
- Conclusions remain sample-, universe-, and implementation-sensitive.

## Next acceptable directions

The next serious work should improve validation, data, or hypothesis quality rather than
add model complexity:

1. Test the working interpretation on a fresh holdout.
2. Use a larger survivorship-controlled universe.
3. Add point-in-time sector, industry, factor, event, or fundamental data.
4. Test factor-neutral and industry-neutral construction.
5. Add turnover, capacity, borrow, and richer cost constraints.
6. Preserve failed experiments and unstable results as part of the research record.
