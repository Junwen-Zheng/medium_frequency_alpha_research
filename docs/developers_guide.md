# Developers guide

This guide covers shared tooling, tests, and repository structure.

- `src/` is shared, reviewed infrastructure. Promote code from a project's `helpers/`
  only after the human confirms that it is reusable.
- A promoted function arrives with focused tests and a clear contract. Project notebooks
  or one-off scripts are not promoted merely to make the tree look cleaner.
- Keep data-access behavior explicit. Download failures or missing required columns must
  fail loudly rather than alter the evidence path.
- Preserve the root compatibility symlinks for the current project unless a deliberate
  migration removes the old paths and updates all callers in the same change.
- Maintain `tests/test_research_repository_structure.py` when repository invariants
  change. Do not weaken it to accommodate an accidental layout change.
- Tests should target behavior and research invariants, not large output snapshots.
- A change to feature timing, target alignment, portfolio accounting, or report semantics
  requires a regression test.
- Keep dependency additions justified. Reviewer HTML generation should remain standard-
  library only unless a clear need outweighs the portability cost.
