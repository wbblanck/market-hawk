# Pre-registration: does the recent-form gap point the wrong way? (forward test, 2026)

Frozen 2026-12-02, before any week 13 game was played. Research only; no production change follows from it
without Will's approval. 2025 stays locked.

## Why this test exists

In the recent-form study ([preregistration](preregistration_recent_form.md), PR 24) the rating built from recent games
minus the season-to-date rating (the "form gap") had a negative coefficient against results in three places:
2018-2024 against the nflverse close, ridge_v3's own errors (-0.17 [-0.32, -0.02]), and 2026 weeks 5-12 against the
Pinnacle close (half-life 4 weeks: -1.68, se 0.43). It never improved a prediction out of sample. The reading under
test: the market and ridge_v3 both lean a little too hard on recent games. That reading was formed after seeing weeks
5-12, so those weeks are exploratory and are not counted here.

## Frozen specification

- **Sample:** 2026 regular-season games from week 13 on (first kickoff 2026-12-03) that have a Pinnacle close in the
  encrypted tick history. Nothing earlier counts.
- **Form gap:** the "S2 half-life 4 weeks" rating minus the "S0 season to date" rating, in points, as produced by
  `forward_2026.py` (ratings as of kickoff minus 24 h, frozen specs, no retuning).
- **Statistic:** the coefficient on the form gap in the OLS of (result - Pinnacle close) on [form gap, season-to-date
  rating - Pinnacle close], standard error clustered by week. This is `gap_result` in `pinnacle_2026.py --min-week 13`,
  output `results/form_pinnacle_2026_forward.json` on the market-data branch (aggregates only).
- **Secondary (reported, no decision rule):** the same for the "S1 last 4 weeks" gap; ridge_v3 error on the form gap.
- **Hypothesis:** the coefficient is negative. One-sided, alpha 0.05, one look.
- **When:** one read, after the last regular-season game (week 18). Interim runs of the workflow are allowed for
  data checks only and are not read for the hypothesis.

## Power, stated up front

About 6 weeks of games (roughly 95) will have Pinnacle closes. The weeks 5-12 estimate had a standard error of 0.43
on 177 games, so with 95 games the standard error is about 0.6: a true effect of -1.7 would be detected about 80% of
the time, but a smaller true effect would not. A negative but not significant result is "inconclusive", not "no
effect", and the test continues into the 2027 regular season with the same specification. A positive or zero
estimate retires the lead.

## What would follow

Only a significant negative coefficient in the forward sample, in the same direction in 2027, would justify a
pre-registered design for shrinking recent-form weight in ridge_v3 (a proposal for Will, not a change).
