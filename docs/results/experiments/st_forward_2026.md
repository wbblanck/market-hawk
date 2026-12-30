# Special-teams edge: 2026 forward test (experiment 20261129-st-forward-01)

Updated 2026-12-30 21:24 UTC by `python scripts/experiments/st_forward_track.py`. 240 of 272 2026 games played.

Preregistered in `docs/methodology/experiment_log.md`: edge = home minus away net special-teams EPA EWMA at T = kickoff - 24h, in units of the fixed 2015-2024 sd (1.665 EPA per game). Primary test, scored once after the Super Bowl: slope of (home margin - spread line) on the edge > 0 with one-sided t >= 1.645. Expected from 2015-2024: +0.64 pts per sd; one season has about 21% power, so this is a first look, not a verdict. Interim numbers below are descriptive only and do not change the plan.

## To date

| line | n | slope_pts_per_sd | se | t | p_one_sided | ats_n_(|edge|>=1sd) | ats_hit | ats_p_vs_52.4% |
|---|---|---|---|---|---|---|---|---|
| spread_line | 240 | -0.231 | 0.814 | -0.284 | 0.612 | 59 | 0.508 | 0.644 |

## By week (nflverse line)

| week | games | games_|edge|>=1sd | better_st_covered | mean_resid_x_sign |
|---|---|---|---|---|
| 1 | 16 | 2 | 1 | 1.469 |
| 2 | 16 | 2 | 0 | -0.156 |
| 3 | 16 | 2 | 1 | -3.281 |
| 4 | 16 | 6 | 2 | -1.000 |
| 5 | 15 | 3 | 2 | 0.600 |
| 6 | 14 | 5 | 2 | -0.714 |
| 7 | 14 | 2 | 1 | 5.714 |
| 8 | 14 | 2 | 2 | 5.393 |
| 9 | 15 | 5 | 3 | -1.000 |
| 10 | 14 | 5 | 4 | 5.786 |
| 11 | 13 | 3 | 1 | -3.385 |
| 12 | 16 | 4 | 2 | -0.344 |
| 13 | 14 | 5 | 3 | -0.143 |
| 14 | 15 | 6 | 3 | -3.067 |
| 15 | 16 | 3 | 1 | -1.031 |
| 16 | 16 | 4 | 2 | 4.219 |

`mean_resid_x_sign` = average points by which the better-special-teams side beat the spread.

## Games in the next 8 days with |edge| >= 1 sd (not bets)

| game_id | week | better_st_side | edge_sd | spread_line |
|---|---|---|---|---|
| 2026_17_KC_LAC | 17 | LAC | 1.393 | -7.500 |
| 2026_17_BUF_MIA | 17 | BUF | -2.326 | -15.500 |
| 2026_17_SEA_CAR | 17 | SEA | -1.132 | -3.500 |
| 2026_17_PHI_SF | 17 | PHI | -1.499 | 16.500 |

Data: nflverse (https://nflverse.nflverse.com), CC-BY 4.0. Game-level rows are written to `data/processed/st_forward_2026_games.csv` (not committed).
