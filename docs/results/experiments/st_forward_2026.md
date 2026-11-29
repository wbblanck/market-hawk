# Special-teams edge: 2026 forward test (experiment 20261129-st-forward-01)

Updated 2026-11-29 17:36 UTC by `python scripts/experiments/st_forward_track.py`. 168 of 272 2026 games played.

Preregistered in `docs/methodology/experiment_log.md`: edge = home minus away net special-teams EPA EWMA at T = kickoff - 24h, in units of the fixed 2015-2024 sd (1.665 EPA per game). Primary test, scored once after the Super Bowl: slope of (home margin - spread line) on the edge > 0 with one-sided t >= 1.645. Expected from 2015-2024: +0.64 pts per sd; one season has about 21% power, so this is a first look, not a verdict. Interim numbers below are descriptive only and do not change the plan.

## To date

| line | n | slope_pts_per_sd | se | t | p_one_sided | ats_n_(|edge|>=1sd) | ats_hit | ats_p_vs_52.4% |
|---|---|---|---|---|---|---|---|---|
| spread_line | 168 | -0.096 | 1.100 | -0.087 | 0.535 | 37 | 0.514 | 0.616 |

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
| 12 | 5 | 0 | 0 | -5.600 |

`mean_resid_x_sign` = average points by which the better-special-teams side beat the spread.

## Games in the next 8 days with |edge| >= 1 sd (not bets)

| game_id | week | better_st_side | edge_sd | spread_line |
|---|---|---|---|---|
| 2026_12_ATL_MIN | 12 | MIN | 1.731 | 6.500 |
| 2026_12_BAL_HOU | 12 | HOU | 1.133 | 6.500 |
| 2026_12_NYJ_MIA | 12 | NYJ | -1.134 | -6.500 |
| 2026_12_SEA_SF | 12 | SEA | -1.372 | -1.500 |
| 2026_13_DET_ATL | 13 | DET | -1.658 | -3.500 |
| 2026_13_SF_NYG | 13 | NYG | 1.371 |  |
| 2026_13_MIA_DEN | 13 | DEN | 1.422 | 14.500 |
| 2026_13_BUF_NE | 13 | BUF | -1.249 | -12.500 |
| 2026_13_CAR_MIN | 13 | MIN | 1.401 | 5.500 |

Data: nflverse (https://nflverse.nflverse.com), CC-BY 4.0. Game-level rows are written to `data/processed/st_forward_2026_games.csv` (not committed).
