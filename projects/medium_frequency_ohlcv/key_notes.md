# Key notes

Human-approved durable findings. Append-only.

## 2026-07-13 — Stage 8 conclusion retained
- **Finding:** The original small-universe monthly strategy weakened materially on a
  broader sector-balanced universe. At 10 bps, the selected broader-universe model was
  negative; equal weight and simple momentum were stronger. Group-neutral construction
  improved the selected model and reduced concentration concerns, but did not beat equal
  weight.
- **Assumptions:** Public `yfinance` OHLCV, hand-defined non-survivorship-free universe,
  10-trading-day target horizon, chronological validation/test design, monthly selected
  implementation, and simplified transaction costs.
- **Decision:** Do not claim general tradable alpha. Keep the project active only for
  stronger data, cleaner exposure control, or a genuinely new economic hypothesis.
- **Limitations:** Public data, hand-defined universe, coarse group mapping, simplified
  costs, no borrow/capacity model, and sample dependence.
- **Reference:** `projects/medium_frequency_ohlcv/results/stage8_research_case_study.html`

## 2026-07-13 — Research-process evidence retained
- **Finding:** The durable contribution is the falsification workflow: ticker-safe target
  alignment, real-data-first execution, chronological and walk-forward validation,
  feature-family ablation, cost and turnover stress, subperiod checks, exposure and
  baseline comparisons, and preservation of negative evidence.
- **Decision:** Treat implementation quality as necessary but not sufficient. Future work
  must begin from a stated mechanism and falsification criterion.
- **Reference:** `projects/medium_frequency_ohlcv/results/stage8_research_case_study.html`

## 2026-07-13 — Existing Stage 8 narrative migrated without invented metrics
- **Finding:** The previous repository committed the qualitative Stage 8 interpretation
  but not the generated Stage 8 metric tables under `outputs/`.
- **Decision:** The first self-contained HTML preserves the committed narrative, config,
  and limitations. It does not reconstruct unavailable values. A future replacement may
  pin exact metrics only after rerunning the committed pipeline and human review.
- **Limitation:** This migration artifact is reviewer-readable but is not a substitute for
  a frozen metric table from the original run.
- **Reference:** `projects/medium_frequency_ohlcv/results/stage8_research_case_study.html`
