# Architecture

This repository is a research environment with a shared implementation layer and a
project-local research record.

## Layers

- `src/` contains reviewed, reusable pipeline code: data access, feature construction,
  modeling, evaluation, backtesting, exposure diagnostics, reporting, and workflow
  orchestration.
- `tests/` protects research correctness and repository invariants.
- `projects/` contains one folder per research question. A project owns its brief,
  explicit configs, local helpers, key decisions, references, and kept HTML results.
- `docs/` contains repository-wide working rules plus the historical research logs.
- `data/` and `outputs/` are local or regenerable working areas. They are not durable
  research records.

## Current project

The existing OHLCV study lives in `projects/medium_frequency_ohlcv/`.

- Its canonical executable config is
  `projects/medium_frequency_ohlcv/configs/default.yaml`.
- `config/default.yaml` is a compatibility symlink to that project config.
- Its canonical narrative report is
  `projects/medium_frequency_ohlcv/research_report.md`.
- `reports/research_report.md` is a compatibility symlink to that project report.
- Its reviewer-ready kept artifact is
  `projects/medium_frequency_ohlcv/results/stage8_research_case_study.html`.

## Artifact boundary

| Artifact | Location | In git? | Meaning |
|---|---|---:|---|
| Raw/downloaded market data | `data/` or an external store | No | Input data; large or regenerable. |
| Exploratory run output | `outputs/`, local scratch, or project cache | No | Disposable diagnostics pending human review. |
| Project config | `projects/<name>/configs/` | Yes | Full description of a research run. |
| Kept finding | `projects/<name>/results/*.html` | Yes | Self-contained reviewer artifact. |
| Human-approved conclusion | `projects/<name>/key_notes.md` | Yes | Append-only decision record linking to the kept artifact. |

Kept HTML must contain its own CSS and data and must not depend on a server, notebook,
external JavaScript, or an uncommitted output file.
