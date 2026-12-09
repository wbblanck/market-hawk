# Special-teams edge: 2026 forward test (experiment 20261129-st-forward-01)

Updated 2026-12-09 21:18 UTC by `python scripts/experiments/st_forward_track.py`. 193 of 272 2026 games played.

Preregistered in `docs/methodology/experiment_log.md`: edge = home minus away net special-teams EPA EWMA at T = kickoff - 24h, in units of the fixed 2015-2024 sd (1.665 EPA per game). Primary test, scored once after the Super Bowl: slope of (home margin - spread line) on the edge > 0 with one-sided t >= 1.645. Expected from 2015-2024: +0.64 pts per sd; one season has about 21% power, so this is a first look, not a verdict. Interim numbers below are descriptive only and do not change the plan.

## To date

| line | n | slope_pts_per_sd | se | t | p_one_sided | ats_n_(|edge|>=1sd) | ats_hit | ats_p_vs_52.4% |
|---|---|---|---|---|---|---|---|---|
| spread_line | 193 | -0.105 | 0.963 | -0.109 | 0.543 | 46 | 0.522 | 0.572 |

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

`mean_resid_x_sign` = average points by which the better-special-teams side beat the spread.

## Games in the next 8 days with |edge| >= 1 sd (not bets)

| game_id | week | better_st_side | edge_sd | spread_line |
|---|---|---|---|---|
| 2026_14_CHI_MIA | 14 | CHI | -2.791 | -15.500 |
| 2026_14_KC_CIN | 14 | CIN | 1.271 | -2.500 |
| 2026_14_TB_BAL | 14 | TB | -1.676 | 2.500 |
| 2026_14_TEN_DET | 14 | DET | 1.300 | 9.500 |
| 2026_14_LAC_LV | 14 | LV | 1.144 | 3.000 |
| 2026_14_BUF_GB | 14 | BUF | -1.682 | -2.500 |

Data: nflverse (https://nflverse.nflverse.com), CC-BY 4.0. Game-level rows are written to `data/processed/st_forward_2026_games.csv` (not committed).
