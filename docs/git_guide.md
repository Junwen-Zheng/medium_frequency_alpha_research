# Git guide

- Branch from the current default branch; do not develop directly on `main`.
- Commit only when the human asks.
- Keep one logical research or infrastructure change per commit.
- Write commit messages for a reviewer: describe the behavioral or research-record change,
  not the files touched.
- Before committing, run the relevant tests and regenerate any kept HTML whose source
  changed.
- Never commit secrets, local environments, raw market data, caches, or exploratory
  outputs.
- Do commit human-approved self-contained HTML under project `results/`.
- Do not rewrite or delete a negative result to make the history look stronger. Replace it
  only with a new, explicitly approved report that explains the change.
- Push or open a pull request only when explicitly requested.
