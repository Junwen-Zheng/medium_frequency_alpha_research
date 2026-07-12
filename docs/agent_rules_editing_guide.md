# Agent-rules editing guide

Rule changes are proposed, never self-applied. The human approves every edit.

- Add a rule only after an observed failure or correction.
- Put each statement in one place: architecture for facts, design decisions for rationale,
  and the relevant guide for an imperative.
- Every line must change agent behavior or be removed.
- Keep rules short, specific, and testable where possible.
- Do not duplicate a rule in several files; link to its canonical location.
- Update facts, rationale, guides, and repository-consistency tests together when a
  convention changes.
- Preserve stable design-decision headings once another file cites them.
