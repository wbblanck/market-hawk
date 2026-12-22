# Line shopping TabPFN's bets across US books (2026)

**Verdict: both tests fail.** Shopping five US books only gets TabPFN back to about Pinnacle's price, and it still falls about 2% short per bet.
Experiment `20261222-line-shop-01`, rules fixed first in [preregistration_line_shop.md](../../methodology/preregistration_line_shop.md). GitHub Actions run 51121974674, aggregates only, 2025 never read.

Same bets as [tabpfn_open_2026.md](tabpfn_open_2026.md), each taken at the best main line across DraftKings, FanDuel, BetMGM, Caesars and bet365 at the bet time.
"Expected" is the return per bet at the price taken if Pinnacle's closing line is right.

## Tests (over/unders)
| id | model, bet time | bets | expected, shopped [90% range] | control, shopped | verdict |
|---|---|---|---|---|---|
| P1 | tabpfn_open, 6 days before | 168 | -2.1% [-3.4, -0.9] | -5.3% | **fail** |
| P2 | tabpfn_v2_wk, 24 hours before | 158 | -1.8% [-2.5, -1.1] | -3.9% | **fail** |

TabPFN beats the control shopped the same way (one-sided lower bounds +2.3% and +1.3%). It does not beat the books' cut.

## Expected return by where the bet is made
| bets | Pinnacle | DraftKings | FanDuel | BetMGM | Caesars | bet365 | best of the five | record at the best price |
|---|---|---|---|---|---|---|---|---|
| over/unders, 6 days, TabPFN | -2.2% | -3.8% | -3.8% | -3.2% | -4.0% | -5.1% | **-2.1%** | 79-88-1 (-9.3%) |
| over/unders, 24 hours, TabPFN | -2.1% | -3.0% | -3.5% | -2.9% | -3.1% | -4.8% | **-1.8%** | 93-64-1 (+13.6%) |
| spreads, 6 days, TabPFN | -1.9% | -3.8% | -3.8% | -3.9% | -4.6% | -5.4% | **-2.2%** | 81-89-4 (-7.6%) |
| spreads, 24 hours, TabPFN | -2.3% | -3.6% | -4.1% | -3.6% | -4.3% | -5.4% | **-2.2%** | 72-76-3 (-5.9%) |
| over/unders, 6 days, every game, both sides | -3.6% | -4.5% | -4.6% | -4.4% | -4.8% | -6.1% | -3.1% | |
| spreads, 6 days, every game, both sides | -2.9% | -4.5% | -4.6% | -4.3% | -4.8% | -6.0% | -3.0% | |

Single-book columns leave out games where that book had no usable main line, so their bet counts differ a little.

## Reading it
- The best of the five was on average only 0.1 points better than Pinnacle on over/unders (0.02 to 0.03 on spreads), at about the same price. Break-even needed roughly 0.4 to 0.5 points.
- Shopping is still worth doing for any bet: with no model at all it cuts the expected cost from about 4.5% at DraftKings alone to about 3%.
- The 24-hour 93-64-1 record comes from the same games that made TabPFN look good this season. It is not new evidence, and the line movement behind it points to a small loss.
- As registered: no tracker.

## Checks
All five books had history for 222 to 224 of 224 games. Their closing spreads were within 1.5 points of Pinnacle's in 97.5% to 100% of games, so home and away are the right way round.
Offers more than 2 points from Pinnacle were dropped (about 1% to 3% of offers). Only main lines were compared, not alternate lines, and exchanges such as Kalshi or Novig were not included.
OddsPapi: 6 paid lookups over two runs (45 to 51 of 250 used).
