# Statistician, round 2

**1. Analyst: both rebuilds match** (own code; theirs not opened) `r2a`
- Wind rule: **match.** 840-742 on day-before Double Dip (DD), 837-745 on weather DD, 842-740 on Tuesday DD; windy Unders 147-97.
- Line-miss ridge: **match.** 1320-1231, every block identical.
- No look-ahead found.

**2. Mathematician: arithmetic right, record flattering** `r2b, r2c`
- I reproduced 1360-1191 exactly. Two details are missing from the write-up: train on regular-season games only, and moved teams keep their rating.
- I shuffled results within each season 3,000 times and repeated an approximation of the search: signals in either direction, 27 settings, 5 ridges, 10 combinations.
- With no real signal, the best result found still averages 51.8%. It reaches 53.3% in 1.8% of shuffles, so this is probably not pure luck.
- About 1.8 points is search luck. **What survives: 51 to 51.5%, roughly 1300-1315 wins, not 1360.** Slightly better than DD, below break-even.
- Letting only past seasons choose the rule, 2018-24: 934-870 (51.8%), against DD's 900-904.

**3. My own proposals** `r2d`
- *"It is just wind."* Largely fair. In the 2022-24 check years, Proposal 1 won 433 and the analyst's wind rule on weather DD won 430. In non-windy games those years, Proposal 1 went 367-336 and weather DD 365-338. My 54.6% overstates it; I expect 52 to 53%. Odds cut from 80% to 75%.
- *"It changes 40% of picks."* True; those football disagreements showed no value on totals.
- **Withdrawn:** Proposal 2 as a separate pick (it stays a cross-check) and Proposal 3 as a standalone rule. All three of us built versions of that ridge (1320 to 1330 wins), so that is one idea, not three confirmations.

**4. Rules to freeze for 2026**

**Spreads: the mathematician's three-way vote, unchanged.** Majority of:
- day-before DD;
- cover-streak fade (step 0.25, carryover 0.3, league step 0.05, start 0 in 2006, updated after each full week);
- side ridge (penalty 3000, clip ±21, regular seasons 2007 through last season, all non-weather features plus the line).

Record 1360-1191, against DD's 1293-1258. Swapping in my ridge gave 1353-1198. **Odds it beats DD long run: 68%. Odds it clears 52.4%: 15%.**

**Totals: my Proposal 1, unchanged.** score = 0.13 × (d1_DD − line) + 1.56 × (wx_DD − d1_DD); positive Over, negative Under. Record 863-719, against weather DD's 820-762. **Odds it beats weather DD: 75%. Odds it clears 52.4%: 50%.** If the owner wants fewer changes, use the wind rule on weather DD (837-745).

**Limit:** one season is about 240 games, so luck alone moves a record about ±6 points. 2026 cannot confirm a 1-point gain.

**New tries this round:** 3 totals combinations, 1 spread combination, plus the forward-chosen search. None adopted.
