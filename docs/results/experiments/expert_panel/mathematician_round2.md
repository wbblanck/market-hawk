# Mathematician, round 2

## 1. Statistician's totals models: both MATCH
Own code; theirs unopened. `r2a_totals.py`

| 2019-24 | My rebuild | Theirs |
|---|---|---|
| P1, weather-led | 430-345, 433-374 | same |
| P2, standalone | 427-348, 422-385 | same |

- **Look-ahead:** none found. The forecast explains 68% of what weather adds to Double Dip (DD); recorded weather adds nothing beyond it.
- **Weights:** only their ratio matters. Eight other ratios won 52.7-54.6%; weather DD won 51.8%. Weights redrawn from 2019-21 gave 52.4-54.2% in 2022-24.
- **Not just wind:** P1 also went 713-625 in non-windy games.

## 2. Analyst's rules
**Wind:** right direction, inflated size. Windy games fell 1.6 points short of the line (standard error 0.8), which implies about 55% Unders, not 60%. A hard 10 mph cutoff also discards information. Adding the rule to P1 gives 860-722 against 863-719, so P1 already contains it.

**Line-miss ridge:** sound target, tiny signal. All three versions lost or barely broke even in 2018-20 (373-376, 364-385, 378-371).

**One finding or three?** About one and a half. `r2b_spreads.py`
- Analyst's and mine pick the same side 92% of the time; the statistician's matches each 67-68%.
- Same games, same target, similar inputs.
- All three agree: 860-759 (53.1%). Split: 463-469.

## 3. My own proposals
**The fade criticism is fair.** I saw the direction in 2015-24 first.
- 2007-14, unseen when I spotted it, is weak: 50.6% for the average setting (p=0.27).
- Randomly flipping cover results (284 runs) and repeating the fade search gave p=0.007 to 0.02. Counting my other dozen ideas, that is not convincing.
- The vote depends on the fade: DD plus side ridge, equally scaled, went 1307-1244 (51.2%).

**Changes**
- **Withdrawn:** my totals proposal. P1 beats it, 863-719 to 830-752.
- **Lowered:** odds the vote beats DD, 75% to 65%; odds it clears 52.4%, 25% to 20%. Expect 51-52%, not 53.3%.

## 4. Rules to freeze
**Spreads:** majority of three signs, day before:
1. DD margin - line.
2. Fade from round 1, but ratings and c restart at 0 each season (so no locked 2025 results are needed).
3. My side ridge from round 1, trained on 2007-2024 only.

In week 1 the fade is silent; if the other two split, take DD.
2015-24: 399-348, 405-344, 555-500 = **1359-1192 (53.3%)**, DD 1293-1258. `r2c_freeze.py`

**Totals:** 0.13 x (d1_DD - line) + 1.56 x (wx_DD - d1_DD). Over if positive, Under if negative. Weights fixed.
2019-24: **863-719 (54.6%)**; 2022-24 check years 433-374 (53.7%), weather DD 416-391. **My odds it beats weather DD: 80%.** I expect 52.5-53.5%.

**Warning:** 230 games carry a margin of about +/-6.5 points. The 2026 check can expose a disaster, not confirm either rule.

**Tries this round:** about 35 more graded variants.
