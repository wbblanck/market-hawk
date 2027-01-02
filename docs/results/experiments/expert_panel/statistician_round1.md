# Statistician, round 1

**Diagnosis**
- Double Dip (DD) is not better than c5. Tuesday picks, 2015-24, both markets pooled: identical win counts. They differ on 86 games and DD won 43. `s01`
- Little signal survives the line. Slope of (result − line) on (DD − line), where 1 = fully right and 0 = useless: spreads +0.09 (t 1.0), totals without weather −0.06 (t −0.7). No component stands out; bigger disagreements win no more reliably. `s02`
- **Weather is the exception.** The points weather adds to DD (wx_DD − d1_DD) have slope 1.46 (t 5.0): 2019-21 t 4.1, 2022-24 t 3.2. I found no sign of a leak. `s03, s04`
- Independent support: 2006-18 totals missed by −0.13 points per mph of recorded wind (t −3.9). `s09`
- DD leans home by 0.5 points and low on totals by 0.6. Removing the home lean did not help. `s02, s06`

**Proposal 1: Weather-led totals (day before)**

score = 0.13 × (d1_DD − line) + 1.56 × (wx_DD − d1_DD). Over if positive, under if negative. No intercept. Weights fitted on 2019-21; 2022-24 is the check. `s07, s09`

| | 2019-21 (fitted) | 2022-24 (check) | 2019-24 |
|---|---|---|---|
| Proposal 1 | 430-345 | 433-374 (53.7%) | 863-719 (54.6%) |
| DD + weather | 404-371 | 416-391 (51.5%) | 820-762 (51.8%) |

Changes 631 picks, wins 337. Check-year gain +2.1 points (95% −2.2 to +6.4). Unders 349-253, overs 514-466. I expect a true gain nearer 1 to 1.5. **Odds it helps: 80%.**

**Proposal 2: Standalone weather model for totals (cross-check on 1)**

Before each season, regress (total − past line), clipped to ±14, on recorded outdoor flag, wind, cold and precipitation (the last three zero indoors). Ordinary least squares, all regular-season games since 2006, dropping outdoor games with no recorded wind. Apply to the day-ahead forecast; over if the prediction is positive. `s05, s07`

| | 2019-21 | 2022-24 | 2019-24 |
|---|---|---|---|
| Proposal 2 | 427-348 | 422-385 (52.3%) | 849-733 (53.7%) |
| DD + weather | 404-371 | 416-391 (51.5%) | 820-762 (51.8%) |

All eight versions won 832 to 853. **Odds: 72%.**

**Proposal 3: Line-miss ridge for spreads**

Before each season, target = (margin − past line), clipped to ±14, all regular-season games since 2006. Ridge, penalty 1000, inputs standardized, unpenalized intercept. Inputs, home minus away: elo, pf_l8, pa_l8, off/def_epa_ewm, off/def_pass_epa_ewm, qb_epa, qb_out, rest; plus the line, kalman − line, neutral, div_game. Home if positive. `s07, s08, s09`

| | 2015-18 | 2019-21 | 2022-24 | 2015-24 |
|---|---|---|---|---|
| Proposal 3 | 515-479 | 395-375 | 420-367 | 1330-1221 (52.1%) |
| DD (day before) | 524-470 | 384-386 | 385-402 | 1293-1258 (50.7%) |

Earlier seasons 2010-14: 635-612 (50.9%). Shuffle test p ≈ 0.03, before counting other ideas tried.

Weak points: it takes the away team 64% of the time, and betting every away team went 1309-1242. It falls to about 50% without clipping or when trained on only six seasons. Its slope is 0.30 (t 0.5). **Odds: 60%, gain 0.5 to 1 point, still below break-even.**

**Failed**
- Spreads: removing home lean, removing persistent team disagreement, adding elo, kalman or ridge_basic. `s06`
- Totals: line-miss ridge on football inputs, 49.3% in 2022-24. `s07`

**Tries:** about 28 totals rules, 34 spread rules, 13 single-factor regressions. Weather was already a known lead from these seasons, so its records flatter it.

**Main risk:** the market may be catching up on wind. [One study](https://betbetter.world/studies/nfl-weather-scoring-2021-2026) sees the gap closing since 2024; [another](https://vigged.com/learn/nfl-wind-totals) finds it held from 2023. I read search excerpts only.

Scripts are in this folder; shared code is `lib.py`.
