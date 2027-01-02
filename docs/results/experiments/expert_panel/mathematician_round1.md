# Mathematician, round 1

**Why reweighting stalls.** The three models' errors correlate 0.99+. Their disagreements with the line correlate 0.85-0.98, and 93% of that variation is one shared direction. The best hindsight linear weights correlate only 0.021 (spreads) and 0.033 (totals) with result minus line, or about 50.7% and 51.0% winners. Noise alone gives 0.034. New weights cannot help much; a differently wrong ingredient could. [s1_geometry.py]

**Mean or median?** Picking a side needs the median ([Dmochowski 2023](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0287601)). Totals skew high: the median sits 0.6-0.9 below the mean.

## Proposal 1 (spreads): three-way vote
Pick the side with at least two votes:
1. **Double Dip**, day-before.
2. **Cover-streak fade.** Each team has a rating, starting at 0 and multiplied by 0.3 each new season. Expected = c + home - away. Miss = (margin - closing line) - expected. After each full week, home += 0.25 x miss, away -= 0.25 x miss, c += 0.05 x the week's average miss. Bet against the sign of expected. This backs teams that have been failing to cover.
3. **Side ridge.** Ridge (alpha 3000, standardized inputs) trained on (margin - closing line), clipped to +/-21, on 2007 through the prior season. Inputs: all non-weather features plus the line being bet.

| Spreads | 2015-17 | 2018-20 | 2021-24 | All |
|---|---|---|---|---|
| Double Dip | 393-354 | 381-368 | 519-536 | 1293-1258 (50.7%) |
| Fade alone | 395-352 | 399-350 | 556-499 | 1350-1201 (52.9%) |
| Side ridge alone | 393-354 | 378-371 | 555-500 | 1326-1225 (52.0%) |
| **Vote** | 404-343 | 399-350 | 557-498 | **1360-1191 (53.3%)** |

- The vote matched or beat Double Dip in all 10 seasons. It fixed 304 picks and broke 237 (p=0.005 before allowing for my searching).
- The signals correlate only -0.22 to +0.12. When all three agree: 303-245 (55.3%).

[memory_lib.py, s7_final.py, s8_extra.py]

**Cautions**
- I noticed the fade on 2015-24 first, then set its numbers on 2007-14. There it went 1029-967 (51.6%), the best of 27 settings; the average setting made 50.6%, and bigger ratings did not mean bigger misses. [s4_clean.py]
- I built the vote after seeing its parts, so its record is flattering.
- A line half a point worse cuts the fade to 50.2%.

**My odds:** 75% it beats Double Dip. Likely true rate 51-52%. About 25% that it clears 52.4%.

## Proposal 2 (totals): median shift plus side ridge
Pick the sign of: (Double Dip total - line) + (median minus mean of result - line, all earlier seasons since 2006) + side ridge for totals. The weather version trains on recorded weather and uses forecasts for test games.

| Totals | 2015-17 | 2018-20 | 2021-24 | All |
|---|---|---|---|---|
| Double Dip | 365-397 | 388-371 | 555-521 | 1308-1289 (50.4%) |
| Proposal 2 | 382-380 | 394-365 | 560-516 | 1336-1261 (51.4%) |
| Weather Double Dip | - | 262-244 (2019-20) | 558-518 | 820-762 (51.8%) |
| Proposal 2, weather | - | 260-246 (2019-20) | 570-506 | 830-752 (52.5%) |

[s8_extra.py] Combined after seeing the parts; p=0.09 without weather, 0.51 with. **My odds:** 58% it helps, by about 0.3 points.

## What failed
About 12 ideas, roughly 300 graded rows including slices.
- **Edge size:** bigger disagreements do not win steadily. Spreads by fifth: 52.4, 49.9, 49.7, 48.8, 52.6%. [s1]
- **Key-number probabilities:** 50.1-51.3% spreads, 50.0-51.0% totals. [s6_direct.py]
- **Lasting versus fresh disagreement:** nothing. [s2_ingredients.py]
- **Fade on totals:** 50.3%. [s5_combine.py]
- **Following the odds:** 51.5% spreads, but at worse prices. [s2]
- **Logistic side models:** 50.5-51.5%. [s6]

Alpha 3000 was best of five side models on 2012-14, spreads and totals pooled; on spreads alone a logistic model was slightly better.

**Best next ingredient:** more signals about how the market errs, not more score models.
