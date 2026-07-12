# Medium-Frequency Equity Signal Research

A reproducible, human-directed research environment for testing whether public
OHLCV-derived features contain medium-horizon cross-sectional information for liquid
U.S. equities.

The coding structure is only one layer. The repository also makes the research contract
explicit: the human chooses and judges the question; an agent implements under committed
rules; exploratory output stays disposable; and only human-approved findings become
reviewer-visible, self-contained HTML.

## Start here

**For a reviewer:** open
[`projects/medium_frequency_ohlcv/results/stage8_research_case_study.html`](projects/medium_frequency_ohlcv/results/stage8_research_case_study.html).
It contains the current finding, assumptions, failure evidence, limitations, and decision
in one file, with nothing to install or run.

**For an agent or contributor:** read [`AGENTS.md`](AGENTS.md), then
[`docs/README.md`](docs/README.md). Those files define where research lives, how an agent
must behave, and what can become durable.

**For the research pipeline:** start at
[`projects/medium_frequency_ohlcv/README.md`](projects/medium_frequency_ohlcv/README.md)
and its explicit config. The complete project registry is
[`projects/index.yaml`](projects/index.yaml).

## Current research decision

Can lagged price, volume, volatility, and liquidity features rank future relative returns
over a 5-20 trading-day horizon after realistic research controls?

The current answer is cautious:

- The original small-universe monthly strategy looked positive after reducing turnover.
- Exposure and baseline tests showed that equal-weight performance and concentration were
  important concerns.
- A broader sector-balanced universe weakened the selected model materially.
- A simple group-neutral construction improved the selected signal, but still did not
  beat the equal-weight benchmark.

> The current feature set does not provide robust evidence of a general medium-frequency
> equity alpha. The research contribution is the falsification process and the durable
> record of where the signal breaks.

This is an honest signal-research case study, not a claim of production-ready alpha.

## Human-driven research loop

1. State the mechanism, decision timestamp, expected sign, horizon, universe, and a
   falsification criterion before implementation.
2. Describe each run in an explicit project config.
3. Send exploratory diagnostics to `outputs/` or another gitignored scratch area.
4. Review leakage risks, data provenance, baselines, costs, instability, and negative
   evidence with the human.
5. Keep a finding only after explicit approval by committing a self-contained HTML report
   under `projects/<name>/results/` and recording the decision in `key_notes.md`.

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
projects/medium_frequency_ohlcv/  Current project, config, source report, notes, HTML
projects/pairs_cointegration/     Hypothesis-first pairs research brief
projects/btc_overnight_equity_open/ Clock/alignment-sensitive BTC/equity research brief
src/                              Shared reviewed research implementation
tests/                            Research-correctness and repository-invariant tests
data/                             Local or regenerable market data boundary
outputs/                          Disposable exploratory outputs
config/default.yaml               Compatibility link to the current project config
reports/research_report.md        Compatibility link to the current project report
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
| Kept finding | `projects/<name>/results/*.html` | Yes | Immediate reviewer artifact, no runtime required |
| Approved decision | `projects/<name>/key_notes.md` | Yes | Append-only record linking evidence to judgement |

Synthetic data is permitted only for tests and explicit smoke checks. The workflow must
fail loudly rather than silently substitute a different data mode, universe, horizon,
model, or cost assumption.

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

# Regenerate the committed reviewer artifact
python projects/medium_frequency_ohlcv/helpers/build_stage8_report.py

pytest -q
```

Generated CSV and Markdown diagnostics remain in gitignored working areas. Regenerating a
report does not make it a kept finding; the human approval gate still applies.

## Research stages

| Stage | Purpose | Main takeaway |
| --- | --- | --- |
| Stage 1 | Clean research framing and leakage controls | Synthetic data is for tests only; real public OHLCV is the research path. |
| Stage 2 | Real-data workflow boundary | The workflow should fail loudly instead of silently switching to synthetic evidence. |
| Stage 3/4 | Walk-forward robustness | Single-split evidence was insufficient; model selection was unstable across time. |
| Stage 5 | Feature-family ablation | Volatility-adjusted price action looked more promising than raw features, but evidence remained mixed. |
| Stage 6 | Cost-aware backtest diagnostics | The signal was highly sensitive to transaction costs. |
| Stage 7A | Rebalance-frequency diagnostics | Monthly rebalancing reduced turnover and improved after-cost behavior. |
| Stage 7B | Monthly subperiod robustness | Monthly results were positive but uneven across subperiods. |
| Stage 7C | Exposure and baseline diagnostics | The original-universe signal beat simple momentum/reversal, but equal-weight and concentration concerns remained. |
| Stage 8 | Universe and exposure robustness | The selected signal did not survive cleanly on a broader universe; group-neutral construction helped but did not beat equal weight. |

## Important limitations

- The public OHLCV source is not an institutional point-in-time database.
- The universe is hand-defined and not survivorship-free.
- Sector/group mapping is a coarse proxy, not a full risk model.
- Transaction costs are simplified and omit market impact, borrow, and capacity.
- The long/short backtest is diagnostic, not production portfolio construction.
- Conclusions remain sample-, universe-, and implementation-sensitive.

## Next acceptable directions

The next serious work should improve data or hypothesis quality rather than add model
complexity:

1. Use a larger survivorship-controlled universe.
2. Add point-in-time sector, industry, factor, event, or fundamental data.
3. Test factor-neutral and industry-neutral construction.
4. Add turnover, capacity, borrow, and richer cost constraints.
5. Start one of the two hypothesis-first briefs under `projects/` only after writing the
   mechanism and falsification criterion.
6. Preserve failed experiments and negative results as part of the research record.
