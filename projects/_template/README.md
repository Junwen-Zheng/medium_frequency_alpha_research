# Project template

Copy this directory to `projects/<name>/`, rename the title, and register it in
`projects/index.yaml`.

## Research contract

Before implementation, record:

- the hypothesis and mechanism;
- expected sign and holding horizon;
- decision timestamp and feature availability;
- universe and data provenance;
- simple baselines;
- falsification criteria; and
- planned cost and robustness tests.

## Layout

- `configs/` — explicit YAML run configurations.
- `helpers/` — project-local scripts and deterministic report builders.
- `refs/` — frozen provenance or external specifications that a result depends on.
- `results/` — human-approved, committed, self-contained HTML reports.
- `key_notes.md` — append-only record of approved findings and decisions.

Exploratory output does not belong in `results/`. Follow `docs/researchers_guide.md`.
