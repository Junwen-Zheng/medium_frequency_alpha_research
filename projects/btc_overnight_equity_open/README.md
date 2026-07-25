# btc_overnight_equity_open — research brief

**Status: brief.** The question has been posed; no implementation has started. Copy the
skeleton from `projects/_template/` when the human decides to begin.

## Question

Bitcoin trades continuously; U.S. equities do not. When Bitcoin moves between the U.S.
equity close and the next open, under which conditions is the opening auction for
crypto-sensitive equities likely to incorporate that move imperfectly, leaving an
open-to-late-morning return after realistic costs?

## How to approach it

Two hard parts matter more than the regression.

### 1. Clock and data alignment

Intraday U.S. equity bars and Bitcoin must share an explicit clock. Equity sessions use
New York time and daylight-saving transitions; Bitcoin trades continuously. Define the
overnight window exactly as information available between the prior equity close and the
next opening decision. Prove that no post-open bar enters the feature.

If the result looks implausibly strong, suspect timestamp alignment before believing it.
Data provenance, exchange/session calendars, missing bars, corporate actions, and the
actual executable entry timestamp must all be visible in the report.

### 2. Economic mechanism

The stock does not open at yesterday's close. It gaps partly because Bitcoin moved, so a
strategy that trades every overnight Bitcoin return is betting against the opening
auction without a reason that the auction is wrong.

Form a prior about when the auction may price the move poorly: what information and
liquidity does it have, who is active at 09:30, and which overnight conditions are hardest
to incorporate? Commit to those conditions before searching the data.

A significant predictive coefficient is not the answer. The result is a realistic
backtest using fills obtainable after the open, with spread, slippage, turnover, and a
comparison against the opening gap itself. "The auction is efficient and nothing remains"
is a valid finding.

## What a kept result requires

A committed self-contained HTML report under `results/` containing:

- the predicted mispricing condition and its mechanism;
- exact timezone, session, overnight-window, and entry definitions;
- the named equity universe and point-in-time data provenance;
- out-of-sample open-to-late-morning results net of executable costs;
- gap, placebo, subperiod, and event-overlap comparisons; and
- the human decision to continue, redirect, park, or close the hypothesis.
