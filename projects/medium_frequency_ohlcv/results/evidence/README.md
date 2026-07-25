# Frozen Stage 8 evidence

This directory contains the reviewer snapshot used by the Stage 8 report builder.

- **Capture date:** 2026-07-15
- **Source mode:** `real_public_ohlcv`
- **Source command:**
  `python -m src.cli run --config projects/medium_frequency_ohlcv/configs/default.yaml`
- **Code state at capture:** branch `research-structure-james-adaptation`, commit `044d37d`;
  the only local source-tree change was the Parquet dependency declaration.
- **Integrity:** `SHA256SUMS` covers every CSV/JSON file required by the report.

Do not edit individual evidence files. To replace the snapshot, rerun the real-data
workflow, review the outputs, copy the approved evidence set into this directory, rebuild
`SHA256SUMS`, and regenerate the report. Synthetic smoke output is never eligible.

The snapshot and HTML are currently **pending human approval**. They are review material,
not a durable finding recorded in `key_notes.md`.
