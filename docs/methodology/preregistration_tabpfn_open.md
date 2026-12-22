# Pre-registration: do TabPFN's over/unders beat Pinnacle's early number? (2026)

Experiment id `20261222-tabpfn-open-01`. Written and committed **before** any TabPFN prediction was scored against Pinnacle. Will approved it on
2026-12-22 ("Yes") after the plateau analysis.

## Why, and what was already seen
- On over/unders TabPFN was the only model whose disagreement with the nflverse close carried any signal, and only just
  (+0.24, 95% interval 0.00 to 0.47, one of 12 model/bet pairs; `docs/results/experiments/plateau_analysis.md`).
- Graded on AusSportsBetting opening totals, 2026 weeks 1-15, weekly TabPFN went 135-89 against 122-102 at the close. That is **not** an honest test: the
  predictions used information up to about a day before kickoff, after those lines opened.
- So TabPFN's 2026 win-loss record is not new information. How its side moves against **Pinnacle's** line has not been looked at, and that is what is tested.
- The same test failed for ridge_v2 on 2026-11-30 (`preregistration_open_lines.md`). Everything not listed here (main line, close, line CLV, CLV-EV, naive
  control, orientation check, week bootstrap) is copied from it unchanged.

## Predictions (fixed now)
- **`tabpfn_open`**: TabPFN v2, 4 estimators, seed 20261202, refit every week on the previous 8 seasons plus finished 2026 games, prediction time T = kickoff
  - 6 days for every game. Features are ridge_v2's (scores, Elo, EPA, quarterback status); weather is left out because no six-day forecast was saved. 2025 is never read.
- **`tabpfn_v2_wk`** (day before): the already saved weekly predictions for 2026 weeks 1-13, T = kickoff - 24 hours.

## Tests
| id | claim | bet time | games |
|---|---|---|---|
| **P1** (primary) | tabpfn_open totals beat the Pinnacle close | max(open, kickoff - 6 days) | 2026 weeks 1-15, as far as history is available |
| P2 (secondary) | tabpfn_v2_wk totals beat the Pinnacle close | max(open, kickoff - 24 hours) | 2026 weeks 1-13 |

A bet is placed when the model is 1 or more points from the main line. Pass needs all of: at least 60 bets, one-sided 95% lower bound of (model minus naive line
CLV) above 0, and one-sided 95% lower bound of CLV-EV above 0, Holm-adjusted over P1 and P2. Spreads, win-loss, ROI and ridge_v2_open on the same games are reported but not tested.

## What happens next
- **Fail:** no early TabPFN tracker is built, and the idea is closed for 2026 data.
- **Pass:** propose to Will a paper tracker with predictions saved before kickoff. No change to the picks model either way.

## Data and quota
Pinnacle history comes from OddsPapi inside GitHub Actions (`open-lines.yml`, task `tabpfn`): at most 20 paid lookups, never below 150 left; history calls are free.
Only aggregates leave the job. Nothing is written to the `market-data` branch.

## Deviations
None yet.
