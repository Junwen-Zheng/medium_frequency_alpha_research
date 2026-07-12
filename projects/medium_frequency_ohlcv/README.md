# medium_frequency_ohlcv

**Status: active.** The Stage 8 conclusion is negative-to-cautious; the project remains
open only for research directions that improve the data or the hypothesis rather than
adding model complexity.

## Research question

Can lagged price, volume, volatility, and liquidity features rank future relative returns
over a 5-20 trading-day horizon after point-in-time controls, chronological validation,
turnover and cost stress, simple baselines, exposure diagnostics, and broader-universe
tests?

## Current decision

The current feature set does not provide robust evidence of a general medium-frequency
equity alpha. The original small-universe monthly result weakened under broader-universe
and baseline tests. A group-neutral version improved the diagnostic profile but did not
beat equal weight.

This negative result is kept because it shows where the apparent signal breaks and
prevents further optimization of the same weak OHLCV-only thesis.

### Migration evidence boundary

The pre-adaptation repository committed the qualitative Stage 8 interpretation but kept
the generated metric tables in gitignored `outputs/`. The first HTML artifact therefore
embeds the committed report, exact config, key decisions, and this limitation; it does not
invent unavailable Stage 8 values. The next approved replacement should be generated from
a fresh run and include exact metric tables.

## Files

- `configs/default.yaml` — canonical executable configuration.
- `research_report.md` — full human-readable case-study source.
- `helpers/build_stage8_report.py` — deterministic standard-library HTML builder.
- `results/stage8_research_case_study.html` — self-contained reviewer artifact.
- `key_notes.md` — human-approved decisions and references.
- `refs/` — provenance notes for the current public-data boundary.

## Reproduce the pipeline

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.cli run --config projects/medium_frequency_ohlcv/configs/default.yaml
pytest -q
```

The pipeline's generated CSV and Markdown diagnostics remain exploratory until the human
approves a durable finding. Regenerate the committed reviewer report with:

```bash
python projects/medium_frequency_ohlcv/helpers/build_stage8_report.py
```

## Next acceptable directions

- survivorship-controlled or point-in-time universe data;
- better sector, industry, and factor exposure data;
- event or fundamental features with explicit availability timestamps;
- factor-neutral or industry-neutral portfolio construction;
- capacity, borrow, turnover, and richer cost constraints.

A new model family without a new hypothesis is not an acceptable next stage.
