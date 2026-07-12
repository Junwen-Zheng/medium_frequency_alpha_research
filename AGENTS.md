# AGENTS.md

Repository-wide instructions for AI agents. These rules apply in every session. Read the
routing table before changing code or research artifacts.

## Always

- Never put secrets or credentials in code, configs, reports, or committed data.
- The human owns the research question, judgement, and decision to keep a finding.
- Do not turn synthetic or smoke-test output into research evidence.
- Never invent, estimate, or reconstruct a missing metric. State that the evidence is
  unavailable and narrow the claim.
- Do not use future information, same-day information unavailable at decision time, or
  cross-ticker operations that break ticker boundaries.
- Fail loudly when required data, config, or provenance is missing; do not silently fall
  back to another data mode, model, universe, or date range.
- Keep large, regenerable data and exploratory output out of git.
- A result becomes durable only after explicit human approval, by committing a
  self-contained HTML report under `projects/<name>/results/` that pins the config,
  provenance, important metrics, limitations, and decision, and recording it in that
  project's `key_notes.md`.
- When corrected by the human, consult `docs/agent_rules_editing_guide.md` and propose a
  focused rule change. Never edit the rule files without explicit approval.
- Commit or push only when explicitly asked.

## Where to look

| Working on... | Read first |
|---|---|
| A research question, experiment, backtest, or report | `docs/researchers_guide.md` |
| Shared code under `src/`, tests, or repository structure | `docs/developers_guide.md` |
| Any code change | `docs/coding_guide.md` |
| Committing, pushing, or opening a PR | `docs/git_guide.md` |
| Repository layout and artifact boundaries | `docs/architecture.md` |
| Rationale for the conventions | `docs/design_decisions.md` |
| Editing these instructions | `docs/agent_rules_editing_guide.md` |

The files above are the source of truth. Do not invent a parallel workflow in chat.
