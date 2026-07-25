# medium_frequency_ohlcv

**Status: active; Stage 8 evidence review pending human approval.** The current HTML is a
draft reviewer artifact built from frozen real-data outputs. No durable finding is yet
recorded in `key_notes.md`.

## Research question

Can lagged price, volume, volatility, and liquidity features rank future relative returns
over a 5-20 trading-day horizon after point-in-time controls, chronological validation,
turnover and cost stress, simple baselines, exposure diagnostics, and broader-universe
tests?

## Current evidence-based interpretation

The strategy produced positive after-cost performance in the sampled real-public-OHLCV
run, including on the 61-stock broader universe and after group neutralization. That is
not yet sufficient evidence for a robust or generalizable alpha claim:

- in the four-fold walk-forward exercise, mean selected test Rank IC was small and
  the validation/test Rank-IC relationship was strongly negative; this is an adverse
  but statistically fragile diagnostic;
- the model-selection rule chose the ex-post best or tied model in only one of four folds;
- the long-only equal-weight reference had higher Sharpe than the selected broader-universe model;
- neutralization materially reduced return and Sharpe, consistent with material exposure sensitivity; and
- monthly performance was concentrated in the earlier subperiod and nearly disappeared
  later.

This is a working interpretation for review, not a human-approved durable finding.

## Evidence boundary

The report builder reads the committed snapshot under `results/evidence/`. It verifies
`SHA256SUMS`, requires `data_mode: real_public_ohlcv`, and fails if a required file is
missing, empty, synthetic, or modified. Every displayed metric is derived from those
CSV/JSON files rather than copied from prose.

The frozen snapshot was produced by:

```bash
python -m src.cli run \
  --config projects/medium_frequency_ohlcv/configs/default.yaml
```

## Files

- `configs/default.yaml` — canonical executable configuration.
- `results/evidence/` — frozen real-data CSV/JSON snapshot plus checksum manifest.
- `research_report.md` — deterministic Markdown evidence summary generated from the snapshot.
- `helpers/build_stage8_report.py` — evidence-verifying standard-library report builder.
- `results/stage8_research_case_study.html` — self-contained draft reviewer artifact.
- `key_notes.md` — human-approved decisions only; currently no approved Stage 8 finding.
- `refs/` — provenance notes for the public-data boundary.

## Reproduce the pipeline and report

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.cli run \
  --config projects/medium_frequency_ohlcv/configs/default.yaml

python projects/medium_frequency_ohlcv/helpers/build_stage8_report.py
pytest -q
```

A new exploratory run does not automatically replace the committed evidence snapshot.
Replacement requires manual review, copying the selected outputs into `results/evidence/`,
regenerating `SHA256SUMS`, rebuilding the report, and explicit human approval.

## Next acceptable directions

- test the current working interpretation on a fresh holdout;
- use survivorship-controlled and stronger point-in-time data;
- improve sector, industry, factor, event, or fundamental exposure controls;
- add capacity, borrow, market-impact, and richer turnover constraints;
- treat the biweekly result as a hypothesis for a fresh test, not a selected production rule.

A new model family without a new hypothesis or independent validation is not an acceptable
next stage.
