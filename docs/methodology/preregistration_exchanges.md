# Pre-registration: do exchanges make TabPFN's bets pay? (2026)

Experiment id `20261222-exchange-shop-01`. Written and pushed **before** any bet was graded at an exchange price. Asked by Will on 2026-12-22: "What about shopping on exchanges as well?"

## What was already seen
- The bets, their records, and their expected return at Pinnacle (about -2.2%) and at the best of five US books (about -2%) are known (`20261222-tabpfn-open-01`, `20261222-line-shop-01`).
  This is the third look at the same bets, so a pass is a reason to track forward, not proof.
- A coverage probe on four games (`scripts/experiments/exchange_probe.py`) printed how many lines each exchange offered, the tightest gap between its two sides, and typical size. It read no
  results, model numbers or prices. It showed Kalshi and ProphetX have full history. Novig and Polymarket are not available on this OddsPapi plan, and Sporttrade is restricted.

## Setup (fixed now)
Same as `preregistration_line_shop.md` (bets, bet times, main lines only, 2-point limit, best offer judged by Pinnacle at the bet time, score at Pinnacle's close, week bootstrap), plus:
- **Venues**: the five US books, Kalshi and ProphetX.
- **Fees** (taker, at today's schedules, checked 2026-12-22): Kalshi 0.07 x P x (1-P) per contract (its fee schedule; NFL spread and total series carry multiplier 1), ProphetX 0.025 x P x (1-P)
  (its schedule of December 9, 2026). Fees are added to the cost, so every price below is after fees. Some of these fees were different earlier in the season; today's are used because they decide future bets.
- **Size**: an exchange price counts only if at least $100 was available at it on the side being bet.
- **Only main lines**, because the normal approximation misprices key numbers and would make alternate spreads look better than they are.
- Bets take the posted price. Leaving an order and waiting is not tested, since history cannot show whether it would have filled.

## Tests (over/unders)
| id | model | bet time | games |
|---|---|---|---|
| **P1** | tabpfn_open | max(open, kickoff - 6 days) | 2026 weeks 1-15 |
| **P2** | tabpfn_v2_wk | max(open, kickoff - 24 hours) | 2026 weeks 1-13 |

Pass needs all of: at least 60 bets, one-sided 95% lower bound of the expected return at the best of all seven venues above 0, and one-sided 95% lower bound of (model minus the naive control,
shopped the same way) above 0. Holm over P1 and P2.

Reported, not tested: spreads, win-loss, each venue alone, the best of the two exchanges, the best of the five books, no-model betting on both sides, and how often an exchange had $100 available.

## What happens next
- **Pass:** propose a forward paper tracker to Will. No change to the picks model.
- **Fail:** report it. No tracker.

## Data and quota
GitHub Actions (`open-lines.yml`, task `exchanges`): 3 paid lookups, never below 150 left. Aggregates only; nothing is stored. 2025 is never requested.

## Deviations
None yet.
