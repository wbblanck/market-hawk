# Pre-registration: recent form versus full-season ratings (2026-12-02)

Written before any model in this study was scored. Code: `scripts/experiments/form/`. Results:
`docs/results/experiments/recent_form.md`. Requested by Will; research only, no production default changes.

## Question

Should team strength be estimated from the last few games (for example the last 4) instead of the whole
current season, or from something in between? Teams can start hot and cool off. Will asked to be told how
fast strength really changes, for which kinds of statistics, and what explains swings, with the data choosing
the weighting. There is **no null assumption and no kill rule** here: every comparison reports the effect size
and its uncertainty whichever way it points.

## Data

* nflverse play-by-play 2011-2024 (2011 and 2012 are warm-up and tuning history) and the live 2026 season
  (weeks 1-12 at run time). The 2025 season is the locked holdout: not downloaded, not read, until the final
  frozen run below.
* nflverse schedule/results (`games.csv`) for points and kickoff times. Results enter a prediction only through
  the repository's label rule (`label_available_at_utc < kickoff - 24h`).
* nflverse injury reports and snap counts for event attribution only. Snap counts originate from
  Pro-Football-Reference, whose terms bar machine-learning use, so they appear only in the attribution
  section as a sensitivity check (an injuries-only version is the primary), never in a model.
* Closing line: nflverse `spread_line` (capture time unknown). Opening line: AusSportsBetting
  (Pinnacle to Feb 2018, bet365 after), personal use, not committed. 2026: Pinnacle history from the
  `market-data` branch where it can be read (see the report).

## Statistic families (opponent-adjusted unless noted)

Persistent candidates: offensive and defensive EPA per play, pass EPA per dropback, rush EPA per carry, success
rate, explosive-play rate, garbage-time-free EPA. Luck-driven candidates: turnover rates (interceptions and
fumbles lost, thrown and forced), fumble recovery rate, sack rate, net special-teams EPA, field-goal makes
over expected, one-score-game win rate, game margin minus EPA-implied margin.

## Analyses and primary quantities

**A. Reliability and drift (2011-2024, descriptive).** Per family: split-half reliability (odd versus even
games within a season, Spearman-Brown corrected), season-to-season correlation, and a local-level state-space
fit on opponent-adjusted team-game series pooled over team-seasons: observation noise, spread of true talent
at game 1, and per-game drift variance, by maximum likelihood. Reported: drift SD per game with a
team-season cluster bootstrap 95% interval (500 resamples), the likelihood-ratio test against zero drift (the
boundary-corrected 50:50 mixture of chi-square 0 and 1), and the implied information half-life in games
(`ln 0.5 / ln(1 - K)`, K the steady-state Kalman gain).

**B. Rating schemes scored on margin (primary).** Joint opponent-adjusted offence/defence EPA-per-play ratings
(pass and rush separately), weighted ridge, estimated at each prediction time from games available at
`kickoff - 24h`:

* S0 season to date with a prior-season carry-over weight omega.
* S1 last-N schedule weeks (N = 4 primary; 2, 3, 6, 8 reported), prior-season games weighted by omega.
* S2 exponential decay with half-life h in weeks (h in 2, 4, 8, 16), prior-season games weighted by omega.
* S3 joint state-space (Kalman) with random-walk drift, offseason carry-over and offseason variance, fit by
  maximum likelihood per component (pass, rush) on the tuning seasons only, never on margins.

Each scheme maps ratings to a predicted home margin with one OLS of margin on the pass and rush rating gaps plus
an intercept, fitted only on earlier seasons. Tuning (ridge penalty, omega, N or h) uses margin MSE on
2013-2017 only. **Scored on 2018-2024 regular-season games**: margin RMSE and MAE per scheme; paired MSE
differences S1, S2, S3 minus S0 and S3 minus S2 with a game-week cluster bootstrap 95% interval (2,000
resamples). Robustness: tune on 2012-2020 and score 2021-2024; 2026 weeks 5-12 as a forward sample (ratings
carry from 2024 over two offseasons because 2025 is locked).

**C. Against the market (2018-2024, and 2026).** (1) OLS of (result - close) on (model - close): slope and
cluster-robust 95% interval for each scheme and for ridge_v3 (walk-forward predictions from
`scripts/run_walkforward.py`). (2) Incremental test on top of ridge_v3: the form gap (S1 or S3 rating minus S0
rating, mapped to points) added to ridge_v3, coefficient fitted on earlier seasons only; change in margin MAE
and in MAE against the close. (3) Does the rating move toward the close beyond the open: OLS of
(close - open) on (model - open), and with ridge_v3 and the form gap together.

**D. What explains swings in form (2013-2024).** Events per team-game: starting QB changed from the previous
game (play-by-play dropbacks), starters out or doubtful on the injury report (counts by unit, from the final
weekly report; snap-weighted version as sensitivity), short week, post-bye, travel (away after away). The Kalman
model of B gets extra process variance on the games where an event occurs; the event variances are fit by
maximum likelihood on the tuning seasons, the likelihood gain against the event-free model is tested, and
event-free drift is reported before and after. Also: variance of 4-game filtered rating changes explained by
events in those games (permutation null).

## Final frozen run

If, and only if, Will confirms, one run of the frozen S0/S1/S2/S3 specs (tuned values written into the report
before the run) on 2025 through `nfl_market.holdout.read_holdout` (logged). Nothing is tuned afterwards.

## Reporting rules

All scored schemes and families appear in the report whether they help or not. Every effect has a size and an
interval. No production default changes without Will's approval.
