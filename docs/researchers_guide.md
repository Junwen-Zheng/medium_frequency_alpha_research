# Researchers guide

The human drives the question and judgement; the agent performs the implementation.

## Starting a project

1. Write the economic or market hypothesis before running a screen.
2. Copy `projects/_template/` to `projects/<name>/`.
3. Register the project in `projects/index.yaml` with status `brief`, `active`, `parked`,
   or `closed`.
4. Put every run-defining parameter in `configs/` and document data provenance in the
   project README.

## Running the loop

1. State the question, mechanism, expected sign, horizon, decision time, universe, and a
   falsification criterion.
2. Build the smallest test that can reject the hypothesis.
3. Run exploratory diagnostics to `outputs/` or another gitignored scratch area.
4. Present assumptions, data-quality issues, leakage risks, baselines, costs, and negative
   evidence to the human.
5. Let the human decide whether to redirect, park, reject, or keep the finding.

Do not optimize a weak result repeatedly without a new hypothesis. Do not broaden a
universe, alter a cost assumption, or change a rebalance schedule merely because the
current result is unattractive.

## Keeping a finding

A finding is kept only on explicit human approval. Before approval, a draft pull request
may contain a checksummed evidence snapshot and a self-contained HTML report only when the
report is clearly labelled **pending human approval** and `key_notes.md` does not present
it as durable. Keeping the finding then requires both:

- a self-contained HTML report under `projects/<name>/results/` that is concise and
  reviewer-first: lead with key plots, statistics, and tables, then give only the short
  reasoning, limitations, and decision needed to interpret them; and
- an append-only entry in `projects/<name>/key_notes.md` that states the approved finding,
  assumptions, important numbers, limitations, and report path.

Keep exact configs, long methodology, and detailed logs in committed project files and
link them from the report. Do not duplicate them into the main report unless a reviewer
needs the content to interpret the finding. Self-contained means the finding is readable
without running code, not that every supporting file must be pasted into one HTML page.

A killed hypothesis is eligible to be kept when it materially narrows the search space.
An exploratory CSV or generated Markdown file is not, by itself, a kept finding. Freeze
only the evidence required for review, record its checksums, and make the report builder
fail on missing, modified, or synthetic evidence. Never reconstruct a missing number from
memory or prose; preserve the gap and narrow the claim.

## Reviewing a report

A report must make it possible to answer, without running code:

- What was the hypothesis and why might it exist?
- What information was available at the decision time?
- Which sample, universe, and data source were used?
- What was selected on validation data and what was measured on test data?
- Which simple baselines were stronger or weaker?
- How sensitive was the result to costs, turnover, subperiods, and exposure controls?
- What failed, and what decision follows?
