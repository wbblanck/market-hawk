# Shopping TabPFN's bets on exchanges too (2026)

**Verdict: both tests fail, but exchanges close most of the gap the day before the game.** With Kalshi and ProphetX added to the five US books, and fees paid, TabPFN's over/unders
come out about 0.7% short per bet a day before kickoff and 1.7% short six days before.
Experiment `20261222-exchange-shop-01`, rules fixed first in [preregistration_exchanges.md](../../methodology/preregistration_exchanges.md). GitHub Actions run 51139426034, aggregates only, 2025 never read.

"Expected" is the return per bet at the price taken, after fees, if Pinnacle's closing line is right.

## Tests (over/unders)
| id | model, bet time | bets | expected at the best of seven [90% range] | control, shopped the same way | verdict |
|---|---|---|---|---|---|
| P1 | tabpfn_open, 6 days before | 168 | -1.7% [-2.9, -0.4] | -4.8% | **fail** |
| P2 | tabpfn_v2_wk, 24 hours before | 158 | -0.7% [-1.3, -0.2] | -2.7% | **fail** |

## Expected return by where the bet is made
| bets | DraftKings | best of five books | Kalshi | ProphetX | best of all seven | record at the best price |
|---|---|---|---|---|---|---|
| over/unders, 6 days, TabPFN | -3.8% | -2.1% | -4.4% | -2.6% | **-1.7%** | 79-87-2 (-8.6%) |
| over/unders, 24 hours, TabPFN | -3.0% | -1.8% | -3.0% | -1.0% | **-0.7%** | 91-65-2 (+13.0%) |
| spreads, 6 days, TabPFN | -3.8% | -2.2% | -4.1% | -4.5% | **-1.5%** | 80-90-4 (-7.8%) |
| spreads, 24 hours, TabPFN | -3.6% | -2.2% | -3.6% | -1.5% | **-0.8%** | 70-76-5 (-5.3%) |
| over/unders, 24 hours, every game, both sides | -4.6% | -3.3% | -4.2% | -2.4% | -2.1% | |
| spreads, 24 hours, every game, both sides | -4.6% | -3.0% | -4.2% | -2.1% | -1.5% | |

Venue columns leave out bets where that venue had no usable main line, or for exchanges less than $100 at the price, so bet counts differ. Six days out ProphetX covers only 67 of the 168 over/under bets.

## Reading it
- For any bet made the day before, shopping all seven cuts the expected cost from about 4.6% at DraftKings alone to about 2.1% on over/unders and 1.5% on spreads. ProphetX had the best price on more than half of those bets.
- Kalshi's prices are tight, but its fee brings its cost back to about the same as a sportsbook.
- Even the best shopping leaves a small expected loss, so this lowers the cost of betting; it does not create an edge.
- The 24-hour 91-65-2 record comes from the same games that made TabPFN look good this season. It is not new evidence. On spreads TabPFN again does no better than the control.
- As registered: no tracker.

## Checks and limits
- Kalshi and ProphetX had history for all 224 games, and their closing spreads were within 1.5 points of Pinnacle's in 99.5% of games.
- $100 or more was available at the price in 81% of Kalshi looks (median $4,133) and 69% of ProphetX looks (median $237), so larger bets would often not fill at these prices.
- Fees are today's: Kalshi 0.07 x P x (1-P), ProphetX 0.025 x P x (1-P) since December 9. If fees change, so does the answer.
- Not tested: Novig (its history needs an account key) and Polymarket US (not on this data plan). Leaving an order and waiting for a better price is also untested, since history cannot show whether it would have filled.
- This was the third look at the same 2026 bets. OddsPapi: 6 paid lookups including the probe (51 to 57 of 250 used).
