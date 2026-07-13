# Design decisions

Headings are stable identifiers. Other rule files may cite them.

## human-drives-research

The human chooses the question, evaluates whether assumptions are realistic, redirects
the work, and approves what becomes durable. The agent implements and explains options.
This prevents implementation fluency from being mistaken for research judgement.

## project-local-research

Each research question lives under `projects/<name>/`. Code that is useful only to one
question stays in that project's `helpers/`; shared code is promoted to `src/` only after
human approval. This makes ownership and provenance visible to a reviewer.

## human-gated-results

Exploratory output is not automatically a result. Promotion requires explicit human
approval. The trade-off is an extra review step; the benefit is a curated research
record rather than a dump of every run.

## results-committed-html

A kept result is committed as self-contained HTML under the project's `results/`.
Reviewers can clone the repository and inspect findings immediately with no environment,
data download, or execution. The HTML remains regenerable from committed source and
project helpers. Self-contained does not mean exhaustive: the report should optimize for
reviewer scan time, using key plots, statistics, and tables plus short reasoning and
conclusions. Full configs and long methodology stay in linked committed project files.

## config-is-data

Research runs are described by explicit YAML configs. Parameters that can change the
result belong in config rather than hidden defaults or one-off code edits. Verbosity is
accepted in exchange for reproducibility and diffability.

## real-data-first

Synthetic data exists only for tests and smoke checks. The workflow must never silently
substitute synthetic output for missing real data. This avoids plausible but invalid
research evidence.

## negative-results-are-results

A hypothesis weakened or killed by broader-universe, cost, exposure, or baseline tests is
worth keeping when it changes the research decision. This prevents selective retention
of only attractive outcomes.

## compatibility-symlinks

The mature workflow historically used root paths under `config/` and `reports/`. Those
paths remain as symlinks to the current project so existing commands keep working while
research ownership moves into `projects/`. The trade-off is reliance on standard git
symlink support; the benefit is one canonical copy rather than duplicated files.
