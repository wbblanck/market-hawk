# Pre-registration: does line shopping make TabPFN's bets pay? (2026)

Experiment id `20261222-line-shop-01`. Written and pushed **before** any other book's price history was requested. Asked by Will on 2026-12-22:
"What if we line shop or take the pick on a book with a better price?"

## What was already seen
`20261222-tabpfn-open-01` failed: Pinnacle's over/under line moved TabPFN's way (+0.24 points six days out, +0.29 a day out) but the expected return at Pinnacle's own price was
about -2.2%. That result, the bets and their win-loss records are known. It closed the idea "for 2026 data"; this reopens it only for the price paid, because no other
book's price has been looked at. So a pass here is a reason to track forward, not proof.

## Setup (fixed now)
- **Bets**: exactly the bets of that test. Same games, same side, same bet time, chosen against Pinnacle's main line (1+ point). Nothing is re-selected.
- **Books**: DraftKings, FanDuel, BetMGM, Caesars, bet365 (OddsPapi price history; a book the plan refuses is left out and named). Pinnacle is not one of the shopping books.
- **Offer**: each book's main line (locked main-line rule) at the bet time. An offer more than 2 points from Pinnacle's main line is dropped as a likely error and counted.
- **Best offer**: the one with the highest expected return judged by Pinnacle's line **at the bet time**. The close is never used to choose.
- **Score**: expected return per bet at the best offer if Pinnacle's close is right (CLV-EV, same formula as before). Week bootstrap, 10,000 draws.
- **Control**: the naive league-average predictor's bets, shopped the same way. Line shopping helps any bettor, so TabPFN must also beat this.

## Tests (over/unders)
| id | model | bet time | games |
|---|---|---|---|
| **P1** | tabpfn_open | max(open, kickoff - 6 days) | 2026 weeks 1-15 |
| **P2** | tabpfn_v2_wk | max(open, kickoff - 24 hours) | 2026 weeks 1-13 |

Pass needs all of: at least 60 bets, one-sided 95% lower bound of the shopped CLV-EV above 0, and one-sided 95% lower bound of (model minus naive) shopped CLV-EV above 0. Holm over P1 and P2.

Reported, not tested: spreads, win-loss and return, each book alone, ridge_v2_open, points and price gained by shopping, and shopping on both sides of every game with no model.

## What happens next
- **Pass:** propose to Will a forward paper tracker that records the best price across books before kickoff. No change to the picks model.
- **Fail:** report it. No tracker.

## Data and quota
Runs in GitHub Actions (`open-lines.yml`, task `shop`): 3 paid lookups, never below 150 left; history calls are free. Prices stay inside the job, only aggregates are printed, and nothing
is written to `market-data`. 2025 is never requested.

## Limits known in advance
The feed's timestamps may lag a book by seconds; bet limits at US books are not known; whether Will has accounts at these books is not assumed.

## Deviations
- 2026-12-22: the first run stopped itself before reading any price for scoring. Its quota check counted the three paid lookups as history calls. The check was fixed; no rule changed.
