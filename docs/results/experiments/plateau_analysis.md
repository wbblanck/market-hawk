# Why the models have plateaued, and what could move us past it (2026-12-22, exploratory)

Asked by Will. Research only; nothing adopted, 2025 never read. Bets are graded on the nflverse closing line (capture time not verified). Seasons 2015-2024 plus 2026 weeks 1-15
unless noted; TabPFN has 2021-2024 plus 2026. Code: `scripts/experiments/plateau/`.

## What the plateau is made of
| | spreads | over/unders |
|---|---|---|
| variation in results the line explains | 19.0% | 9.8% |
| variation our models explain (ridge, XGBoost, LightGBM, TFT) | 13.7-15.0% | 5.3-6.0% |
| share of a model's disagreement with the line that shows up in results: ridge | +0.10 [-0.05, +0.24] | +0.02 [-0.12, +0.17] |
| same, TabPFN (once a season) | -0.08 [-0.30, +0.14] | **+0.24 [+0.00, +0.47]** |
| correlation between models' disagreements with the line | 0.80-0.98 | 0.71-0.97 |
| independent opinions among six models (effective number) | 1.2 | 1.4 |

- The six models are close to one opinion, so blending cannot add much.
- TabPFN on over/unders is the only one of 12 model/bet pairs whose interval stays above zero, and only just. With 12 tries, one like this is not surprising.
- Win-loss records are a weak ruler. Showing a true 54% bettor beats 52.4% (one-sided 5%, 80% power) takes about 5,900 bets; a true 55% takes about 2,200.

## A better number is worth more than a better model
Same picks, line moved in our favor:

| | at the close | +0.5 | +1 | +2 |
|---|---|---|---|---|
| ridge spreads | 50.7% | 53.3% | 55.3% | 58.8% |
| ridge over/unders | 50.0% | 51.3% | 52.8% | 56.2% |

This is arithmetic, not a tested strategy: it says what an extra half point is worth if you can get it. The November test against Pinnacle's history found ridge_v2 could not get it by betting six days out.

## Are models good in certain situations?
Four models (ridge, XGBoost, LightGBM, TFT), about 35 situations alone and in pairs. Found on 2015-2020 (60+ bets), then checked.

| 30 best situations, pooled | found on | next seasons | 2026 |
|---|---|---|---|
| spreads, 2,224 checked | 2596-1673 (60.8%) | 1875-1709 (52.3%) | 393-443 (47.0%) |
| over/unders, 1,955 checked | 2788-1799 (60.8%) | 1543-1393 (52.6%) | 291-316 (47.9%) |
| TabPFN spreads (found 2021-22, next 2023-24) | 1248-914 (57.7%) | 933-1048 (47.1%) | 415-408 (50.4%) |
| TabPFN over/unders (same) | 1389-889 (61.0%) | 1113-1097 (50.4%) | 574-489 (54.0%) |

Pooled counts overlap (one game can sit in several situations). The number of strong-looking situations was within what random results give (spreads 30 against a luck median of 15, 95th percentile 72;
over/unders 39 against 13, 95th percentile 62).

- A model trained to learn when to trust each pick (12 versions, tested 2019-2024 and 2026): its most-trusted fifth won 46.0% to 56.8%. The best (XGBoost over/unders, tree version) went 216-164, 24-21 in 2026.
- ridge spreads when a team is off a bye: 118-83, then 68-55, then 16-14 in 2026. It is already on the watch list. It was found on these same seasons, so only 2026 is new evidence.

## Teasers: a different bet with a real structure
Six-point, two-team teasers using only legs that cross both 3 and 7. The rule is Stanford Wong's, not ours.

| legs | 2003-2026 | 2015-2024 + 2026 | 2026 |
|---|---|---|---|
| all | 854-276 (75.6%, 73.1 to 78.1) | 545-165 (76.8%, 73.7 to 79.9) | 48-14 |
| underdogs +1.5 to +2.5 | 551-173 (76.1%) | 362-100 (78.4%) | 37-8 |
| favorites -7.5 to -8.5 | 303-103 (74.6%) | 183-65 (73.8%) | 11-6 |

- Break-even per leg: 73.9% at -120, 75.2% at -130. Implied two-team return, all legs, 2015 on: +8.0% at -120, +4.2% at -130, +1.0% at -140. On 2003-2026: +4.7%, +1.1%, -2.1%.
- [Action Network's comparison](https://www.actionnetwork.com/education/which-sportsbooks-have-the-best-nfl-teaser-prices) lists DraftKings and bet365 at -120, Caesars and Hard Rock -125, BetMGM -130, FanDuel -134. The page's date was not checked.
- The interval still reaches below break-even, the two-leg return assumes independent legs, and a book can move the line or price for exactly these teams.
- Our models do not improve it: ridge agrees 287-95 (75.1%), ridge disagrees 210-56 (78.9%), 2015-2024.
- The same 6 points on over/unders wins only 67.5% (overs) and 68.8% (unders) in 2015-2024, well short.

## Cheaper prices
Kalshi's week 16 spread and total markets had a 1 cent gap between bid and ask at midday on Dec 22. Taking the ask with its fee (0.07 x P x (1-P)) needs about 52.2%, barely better than -110.
Leaving an order and paying the smaller maker fee would need roughly 50.5%, if it fills.

## Tried and dead
Whether a game will be closer to or further from the line than usual is not predictable from the total and spread (out-of-sample correlation -0.01 spreads, +0.05 totals).
