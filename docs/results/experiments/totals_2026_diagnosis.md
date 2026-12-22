# Why over/unders are losing in 2026 (2026-12-22, exploratory)

Asked by Will. ridge_v3 on weeks 1-15 of 2026 (223 games, nflverse close): 103-120, 46.2%. Everything here was looked at after the results
were known, so it describes the season and is not a rule to bet on. 2025 never read. Code: `scripts/experiments/tweaks/totals_2026.py`,
`missing_season.py`.

| cut (ridge_v3) | 2026 | 2015-2024 |
|---|---|---|
| overs | 62-61 | |
| unders | 41-59 | |
| under 1 point from the line | 23-30 (43.4%) | 384-412 (48.2%) |
| 1 to 3 points | 41-33 (55.4%) | 624-591 (51.4%) |
| 3 points or more | 39-57 (40.6%) | 357-347 (50.7%) |
| indoor | 30-44 (40.5%) | 390-419 (48.2%) |
| outdoor | 73-76 (49.0%) | 975-931 (51.2%) |
| wind 10+ mph | 17-18 (48.6%) | 312-311 (50.1%) |
| weeks 1-5 | 31-48 (39.2%) | 377-400 (48.5%) |
| weeks 6-10 | 39-32 (54.9%) | 354-338 (51.2%) |
| weeks 11-15 | 33-40 (45.2%) | 387-361 (51.7%) |

- **Scoring ran above the line.** 46.2 points a game against lines of 44.9; 54.3% of games went over, the highest of the 11 seasons checked
  (43.7% to 54.3%), about 1.3 standard errors from 50%.
- **The models were less accurate than usual.** ridge_v3 missed totals by 11.19 against the line's 10.41, a gap of 0.79; the gap was -0.05 to 0.40 in
  2015-2024. The line had a normal year.
- **2025 is missing.** It is the locked holdout, so the models started 2026 without last season's scoring. ridge_v3's week 1 totals averaged 39.8
  (lines 45.1, actual 49.4), so it took all 16 unders and went 7-9. Hiding the previous season in 2015-2024 raises the average over/under miss by
  +0.73 [+0.16, +1.38] in week 1, +0.29 [+0.04, +0.56] in weeks 1-5 and +0.13 [+0.03, +0.25] in weeks 1-15, and the spread miss by
  +0.22 [+0.09, +0.34] in weeks 1-15. Win rates did not fall (over/unders 1120-1097 hidden, 1118-1099 normal), so this explains worse
  predictions and only part of the 0.79 gap; it is not shown to have caused the losses.
- **It is one bad run counted many times.** The five models compared (ridge_v3, blend_rx3, oa_mkt, LightGBM, TFT) agree on the side 80-96% of the time.
- **Luck.** A coin flipper does this badly about 14% of the time, and 16% of ridge_v3's 223-game stretches in 2015-2024 were at or below 46.2%.
- Tried after the fact, not adopted: dropping the four previous-season scoring columns gives 105-118 in 2026 and 1379-1336 in 2015-2024 on
  over/unders (1365-1350 now), with a slightly worse spread miss (10.130 against 10.116).
