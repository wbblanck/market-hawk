# Which shelved changes are more likely to help than hurt? (2026-12-24)

Will, 2026-12-24: "de-emphasize statistical significance and accept changes if they're more likely to help than hurt the result", then "Re-run the most promising".
Code: `scripts/experiments/rejudge/`. Seasons 2015-2024 plus 2026 weeks 1-15; 2025 never read. Bets are graded on the nflverse closing line.

## How it was judged

A change can only alter the record in games where it picks the other side from ridge_v3, so those games are what is counted. The chance of helping starts from
"50-50, like most changes" and moves with the record, so the best of 70 tries is pulled back toward a coin flip. It is shown as a range from a skeptical to a
friendlier starting guess (true differences of about 1 or 3 points of win rate on the switched games). It is a judgment aid, not a measured frequency.

## Result

| change | verdict | chance it helps | expected size |
|---|---|---|---|
| **Over/unders from XGBoost (xgb_v3), averaged with TabPFN, instead of ridge_v3** | adopted Dec 24, 2026 | about 80-90% | about +1 point of win rate at most; still below 52.4% |
| Weather unders counted as normal paper picks | adopted Dec 24, 2026 | see below | |
| Ratings built from past closing lines in ridge_v3, spreads (quarterback version, team version) | leans yes, tiny | about 60-70% | about +0.4 points |
| Everything else on spreads | leave as is | mostly under 50%, best about 60% | about zero or negative |

- **Over/unders: 60 of 70 versions did better than ridge_v3** in the games where they differ (16,030-15,140 pooled; the same game counts many times). ridge_v3 is one of the weaker over/under models.
- **Spreads: only 18 of 70 did better** (15,777-16,453 pooled). ridge_v3 is already one of the better spread models, so most changes hurt.
- No version was profitable at -110 over the full period. This makes the over/under picks less bad on the evidence we have; it does not make them a winning bet.

## Over/unders, record in the games where the change picks the other side from ridge_v3

| model | 2015-20 | 2021-24 | 2026 | all | chance it helps | average miss vs ridge_v3 |
|---|---|---|---|---|---|---|
| **XGBoost (xgb_v3)** | 179-165 | 102-77 | 18-15 | 299-257 (53.8%) | 78-93% | -0.014 |
| XGBoost shallow | 170-158 | 109-87 | 23-16 | 302-261 (53.6%) | 77-92% | -0.022 |
| XGBoost huber | 183-179 | 122-98 | 16-22 | 321-299 (51.8%) | 65-77% | -0.020 |
| XGBoost deep | 173-172 | 118-114 | 22-20 | 313-306 (50.6%) | 55-59% | +0.033 |
| TabPFN | 176-157 | 122-119 | 38-23 | 336-299 (52.9%) | 75-89% | -0.041 |
| XGBoost + TabPFN | 148-142 | 103-80 | 26-16 | 277-238 (53.8%) | 76-92% | -0.057 |
| ridge + TabPFN | 92-80 | 73-64 | 21-12 | 186-156 (54.4%) | 71-89% | -0.052 |
| ridge + XGBoost | 79-82 | 55-40 | 9-11 | 143-133 (51.8%) | 58-66% | -0.030 |
| LightGBM | 194-191 | 121-102 | 21-19 | 336-312 (51.9%) | 67-78% | -0.000 |
| TFT | 195-200 | 155-132 | 22-23 | 372-355 (51.2%) | 62-70% | -0.022 |
| TFT with QB ratings | not run | 162-112 | 18-25 | 180-137 (56.8%) | 79-96% | -0.059 |
| ridge, closing-line training + QB ratings | 115-107 | 97-66 | 7-9 | 219-182 (54.6%) | 75-92% | -0.070 |
| ridge, closing-line training | 97-85 | 72-55 | 6-11 | 175-151 (53.7%) | 67-84% | -0.040 |
| ridge, half earned score | 136-117 | 62-50 | 6-8 | 204-175 (53.8%) | 71-87% | -0.034 |

**Why XGBoost.** It is ahead in all three periods, it already runs in every refresh, and it stays ahead when refit:

| XGBoost refit | 2015-20 | 2021-24 | 2026 | full record (ridge_v3 1468-1470) |
|---|---|---|---|---|
| today's settings (live code: 179-165, 102-78) | 179-165 | 102-77 | 18-15 | 1510-1428 (51.4%) |
| seed 1 | 181-162 | 107-87 | 18-17 | 1508-1430 |
| seed 2 | 173-162 | 112-87 | 16-19 | 1501-1437 |
| seed 3 | 172-166 | 112-84 | 16-16 | 1502-1436 |
| seed 4 | 168-161 | 105-88 | 19-17 | 1494-1444 |
| with TabPFN added | 148-142 | 103-80 | 26-16 | 1507-1431 |

- Without the bad-weather games (which go to the weather-under tracker) it is still ahead: 160-144, 91-68, 17-13.
- Adding TabPFN gives the same long-run record (1507-1431 against 1510-1428), a smaller average miss, and a better 2020-2024 plus 2026 record (829-784 against 821-792).
  Will chose the average on Dec 24, 2026. If TabPFN cannot run on a refresh, XGBoost prices the over/unders alone.
- The 2026 gain depends on the run. In this study the average went 113-110 and XGBoost 106-117. On the picks page's table, whose weeks 14-15 were saved before kickoff,
  it is 109-115 against 105-119. The two disagree on 11 of 223 games, most of them within a point of the line.
- Its close relatives gain less (shallow 53.6%, huber 51.8%, deep 50.6% of switched games), so expect a smaller edge than 53.8%.
- 2026 is close to even across the refits and over/unders have been bad for most models this season (XGBoost 106-117, ridge_v3 103-120; TabPFN 118-105 is the exception).
- TFT with quarterback ratings has the highest switched-game record in 2021-24 but went 18-25 in 2026 and has no 2015-20 run, so it was passed over.

## Spreads

| model | 2015-20 | 2021-24 | 2026 | all | chance it helps | average miss vs ridge_v3 |
|---|---|---|---|---|---|---|
| **ridge with QB ratings** | 102-97 | 88-79 | 8-10 | 198-186 (51.6%) | 59-68% | -0.045 |
| ridge, closing-line training + QB ratings | 109-106 | 78-73 | 13-15 | 200-194 (50.8%) | 54-59% | -0.086 |
| ridge with past-lines team rating | 74-68 | 42-35 | 2-3 | 118-106 (52.7%) | 59-70% | -0.014 |
| ridge + XGBoost | 78-73 | 46-42 | 13-14 | 137-129 (51.5%) | 56-63% | -0.006 |
| TabPFN with QB ratings | 187-194 | 145-135 | 30-31 | 362-360 (50.1%) | 51-53% | -0.038 |
| TabPFN, both | 175-176 | 125-107 | 28-34 | 328-317 (50.9%) | 58-64% | -0.078 |
| ridge + TabPFN with QB ratings | 124-130 | 110-92 | 14-18 | 248-240 (50.8%) | 56-61% | -0.067 |
| ridge + TabPFN, both | 136-135 | 98-86 | 18-23 | 252-244 (50.8%) | 56-61% | -0.095 |
| TabPFN | 133-149 | 74-85 | 24-30 | 231-264 (46.7%) | 27-12% | +0.022 |
| **XGBoost (xgb_v3)** | 142-151 | 83-89 | 29-34 | 254-274 (48.1%) | 36-24% | +0.034 |
| LightGBM | 147-166 | 88-88 | 28-34 | 263-288 (47.7%) | 33-19% | +0.039 |
| TFT | 187-198 | 111-108 | 29-35 | 327-341 (49.0%) | 40-32% | +0.044 |
| ridge, closing-line training | 68-72 | 49-58 | 12-14 | 129-144 (47.3%) | 39-26% | -0.012 |
| ridge, half earned score | 56-65 | 50-51 | 9-14 | 115-130 (46.9%) | 39-26% | +0.011 |

- Before the re-run the leader was ridge + TabPFN with quarterback ratings (124-110). On 2015-20, which it had not been run on, it went 124-130, so it is now about even. The two versions with both ideas fell back the same way (175-176 and 136-135).
- Quarterback ratings in ridge_v3 are the best remaining idea, with smaller misses too. But the gain is not in the games they are about: where the starter differs from usual, ridge_v3 went 389-367 and the
  rated version 378-378 (2015-24). The gain comes from all other games, which makes it look more like luck. It also needs past closing lines as an input, which the models do not use today.

## Not model changes

- **Weather unders** (15+ mph wind or rain/snow in the day-ahead forecast, bet the under): 141-92-2 in 2018-24 and 20-11 in 2026 weeks 1-15. The 2026 games were not used to find the rule, though part of them were already
  being tracked. This is the strongest record of anything re-judged. It counts in the main paper record for games from Dec 24, 2026 on (Will). The 12 live ones before that went 5-7.
- ridge_v3 spreads off a bye: 118-83, 68-55, 16-14. Already on the watch list; it does not change a pick.
- Situations: the 30 best from 2015-20 fell to about 52.5%, then 47-48% in 2026. Leave out.
- Pace, coverage/run matchups, non-quarterback injuries, last-4-games form, learned blend weights: earlier tests showed no gain or a loss, and their game-by-game picks were not saved, so they were judged on those reports and not re-run.
- 2025 stays locked and the recent-form forward test is still read once after week 18.
