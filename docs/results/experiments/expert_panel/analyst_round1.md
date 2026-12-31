# Football data analyst, round 1

**Verdict:** adopt one change (wind, totals), trial one (spreads). My other ideas failed. "DD" is plain day-before Double Dip without weather, unless stated.

## 1. Totals: windy game = Under
**Rule:** if the day-ahead forecast `fc_wx_wind` is 10 or more (it is 0 indoors; units look like mph, unverified), pick Under. Otherwise keep DD's side. Tuesday picks can switch only once that forecast exists.

**Why:** wind hurts passing and kicking. The weather version still took the Under in only 56% of these games.

| Same games | 2019-20 | 2021-22 | 2023-24 | All |
|---|---|---|---|---|
| DD | 255-251 | 278-259 | 277-262 | 810-772 (51.2%) |
| DD + rule | 267-239 | 284-253 | 289-250 | **840-742 (53.1%)** |
| Weather DD | 262-244 | 273-264 | 285-254 | 820-762 (51.8%) |
| Weather DD + rule | 265-241 | 280-257 | 292-247 | 837-745 (52.9%) |

- Windy games only: Unders 147-97 (60.2%); DD went 117-127 there.
- Tuesday DD went from 811-771 to 842-740.
- Every cutoff from 8 to 13 helped all three versions.
- Older check, using *recorded* wind of 10+: Unders 417-363 (53.5%) in 2007-18. Smaller edge.
- Caveats: this builds on the known "weather unders" lead. I saw all years before fixing the cutoff, so 2023-24 is not a clean test. 2024 alone was 17-17.
- **Odds it helps: 80%.** Realistic gain is 0.5 to 1 point on totals, not 2.

Scripts: `s7_miss.py` (table), `s8_final.py` (cutoffs, windy games), `s4_wind.py` (history, 2024).

## 2. Spreads: predict the line's miss, not the score
**Model:** ridge, alpha 3000, target = `y_margin - past_spread_line`. Inputs are all non-weather columns in features.parquet, excluding IDs, season, game_type, times, y_* and lines. Fill gaps with training medians; standardize on training rows. Train on 2007 onward, postseason included, on labels available before each block's first prediction. Refit at weeks 1, 5, 9, 13, 17. Positive = home side, negative = away.

| Same games | 2015-18 | 2019-20 | 2021-22 | 2023-24 | All |
|---|---|---|---|---|---|
| DD | 524-470 | 250-252 | 263-266 | 256-270 | 1293-1258 (50.7%) |
| Line-miss | 516-478 | 244-258 | 267-262 | 293-233 | **1320-1231 (51.7%)** |

- All six settings tried in the final check beat DD overall (51.4% to 52.5%).
- **Main weakness:** the gain is almost all 2023-24. On 2015-20 it was worse than DD (760-736 against 774-722), so early seasons alone would have rejected it.
- Where the two disagree, it went only 616-589.
- **Odds it helps: 55%.** Expected gain 0 to 0.5 point.
- For totals it did not hold: 1306-1291, against DD's 1308-1289.

Scripts: `s7_miss.py`, `s8_final.py`.

## What failed
I screened 39 signals, then roughly 90 model and rule variants, so some good-looking results are luck.

- **Quarterback changes:** DD's totals do miss in the expected direction, but correcting them moved totals from 1183-1163 to 1177-1169 and spreads from 1165-1138 to 1151-1152 (2016-24). `s3_corr.py`
- **Pace, pass rate, success rate, rushing, scoring luck:** retraining with these added took my own rebuild from 1264-1287 to 1244-1307 on spreads, and 1304-1293 to 1310-1287 on totals. `s5_retrain.py`
- **Rest, byes, divisional games, West Coast teams at 1 pm, last week's result:** no signal consistent across both halves. `s2_screen.py`
- **Key numbers (3, 7, hooks):** no stable edge. `s6_shift.py`
- **Leaning every total Under:** 1.5 points gave 1202-1144 against 1183-1163 (2016-24), but in 2019-24 it hurt non-windy games (681-657 against 693-645). `s6_shift.py`, `s8_final.py`

`common.py` grades; `build_sig.py` builds signals. Lines are near-closing, capture time unknown.
