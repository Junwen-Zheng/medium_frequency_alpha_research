# Coding guide

These rules apply to all code changes.

- Preserve point-in-time semantics. State exactly when every feature is observable and
  apply the required lag before constructing a trading score.
- Compute forward returns, rolling features, and shifts within ticker boundaries.
- Use chronological train, validation, test, and walk-forward splits; never randomize a
  time-series evaluation split.
- Keep model selection on validation data and final diagnostics on untouched test data.
- Do not infer a missing config value with a silent default when it can change research
  conclusions. Validate it and fail with a useful error.
- Never silently change data mode, universe, horizon, rebalance schedule, cost assumption,
  or model family.
- Synthetic data is permitted only behind an explicit smoke-test or test path and must be
  labelled as synthetic in every report.
- Keep seeds and model parameters explicit so repeated runs are comparable.
- Prefer existing functions in `src/` over project-local reimplementations. Keep genuinely
  project-specific orchestration in `projects/<name>/helpers/`.
- Add or update tests for leakage, alignment, cost accounting, and any changed invariant.
- Generated reviewer reports must be deterministic, self-contained HTML with no external
  scripts, fonts, stylesheets, or remote data dependencies.
- Match the surrounding naming, typing, error handling, and comment density. Avoid broad
  refactors while changing research behavior.
