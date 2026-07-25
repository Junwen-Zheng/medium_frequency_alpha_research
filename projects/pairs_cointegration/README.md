# pairs_cointegration — research brief

**Status: brief.** The question has been posed; no implementation has started. Copy the
skeleton from `projects/_template/` when the human decides to begin.

## Question

Can a small, hypothesis-defined set of U.S. equity pairs exhibit stable mean reversion,
and does trading that reversion earn anything out of sample after realistic execution
lag and costs?

## How to approach it

Do not screen every possible pair and explain the winners afterwards. A liquid universe
contains tens of thousands of combinations; an unrestricted screen mostly selects luck
and leaves no credible way to separate discovery from overfitting.

Work in the opposite direction:

1. **Hypothesise first.** State what should make two businesses genuinely pairable:
   common inputs, customers, ownership, capital structure, regulation, index membership,
   or investor flow. Write the mechanism before touching the data.
2. **Build candidates from the hypothesis.** The candidate set is the set of pairs that
   the mechanism predicts. This turns the screen into a test rather than a lottery.
3. **Use cointegration to challenge the prior.** Define the formation window, test,
   multiple-testing treatment, and stability criteria before inspecting winners.
4. **Validate tradability separately.** A statistical relationship is not a strategy.
   Use chronological out-of-sample testing, execution lag, spread and transaction costs,
   turnover, parameter stability, and evidence that one short period does not carry the
   result.

A pair can cointegrate cleanly and still lose money. A hypothesis cleanly rejected is a
valid result because it narrows the search space.

## What a kept result requires

A committed self-contained HTML report under `results/` containing:

- the economic prior and the candidate universe it implied;
- the exact formation/test protocol and multiplicity controls;
- chronological out-of-sample spread and trading diagnostics;
- execution timing, costs, turnover, stability, and failure evidence; and
- the human decision to continue, redirect, park, or close the hypothesis.
