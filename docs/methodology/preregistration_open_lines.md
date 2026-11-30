# Pre-registration: do opening-line bets beat the sharp close? (2026 Pinnacle history)

Experiment id `20261130-open-lines-01`. Written and committed **before** any 2026 Pinnacle history was downloaded or
scored. Will approved the design on 2026-11-30 (project thread "Prove an edge against the sharp close"). Any change
after the first scored run is recorded under "Deviations" with its date and reason, and is labelled post-hoc.

## Why this test

Every model in this repo is more accurate than its baseline, but none adds anything beyond the closing line
(experiment log entries `20261119-step3-game-models-01` through `20261129-anchor-totals-01`). Segment search,
non-QB injuries, pace and week-to-week carry-over found nothing either. One lead remains, and it was found after
the fact (`docs/results/experiments/anchor_totals_findings.md`): the honest-at-open model `ridge_v2_open` (ridge_v2
with prediction time T = kickoff - 6 days, no weather) bet at the **opening total** beat the closing total by
+0.57 pts (2016-2024, 95% CI 0.46-0.68). A naive "bet toward the league-average total" control got +0.18, and the
record was 53.5% (+2.1% ROI, not significant). Those opens were AusSportsBetting's (Pinnacle to Feb 2018, then
bet365) and the close was nflverse's, not our locked 15-minute Pinnacle close.

This experiment is the **out-of-sample confirmation** of that lead. The 2026 Pinnacle line history from OddsPapi
has never been read by anyone working on this repo, and it is scored against a sharp close.

## Data

- **Lines:** every Pinnacle price change (`pinnacle+30` on OddsPapi, i.e. at most 30 s behind Pinnacle) for
  2026 NFL games that are settled when the backfill runs. Records hold `createdAt`, decimal `price`, stake
  `limit` and `active`. Each spread or total line is its own OddsPapi market, so the history holds every line
  Pinnacle offered. The fetch is `scripts/backfill_oddspapi.py`. It runs only in GitHub Actions and stores its
  output encrypted on the `market-data` branch, as the odds captures are, because vendor terms forbid
  redistributing odds and this repo is public.
- **Holdout:** OddsPapi history starts in January 2026, so it includes the 2025 playoffs. Those games are in the
  locked holdout (`config/holdout/nfl_games_2025_v1.json`). Only fixtures that start on or after 2026-08-01 and
  map to a 2026 nflverse `game_id` are requested; any fixture that maps to a holdout game is refused before its
  history is requested.
- **Quota:** history calls are free under OddsPapi's terms. Fixture, tournament and market lookups cost 1 request
  each. The run stops once it has spent 20 requests, or if `/v4/account` reports fewer than 150 remaining (the
  quota is shared with NFL_ATS and kmodel). It checks `/v4/account`, which costs nothing, before and after a
  single probe history call. If the probe changed the used count, it stops.
- **Model:** `ridge_v2_open`, exactly as in `scripts/experiments/anchor_oof.py` (frozen), walk-forward on 2026
  with weekly refits. Training uses 2015-2024 and earlier 2026 weeks; 2025 is never read. T = kickoff - 6 days,
  so injury reports, results and EPA after T are not used.
- **Outcome and label checks:** nflverse games.csv for 2026.

## Definitions (fixed now)

- **Main line at time t.** For each Pinnacle line, the latest record of each side with `createdAt <= t`. A line
  is offered at t only if both sides' latest records are `active`. Among offered lines, the main line is the one
  whose devigged prices are closest to 50/50 (the locked main-line rule; OddsPapi has no main-line flag), with
  ties broken by lower overround, then lower line.
- **Open.** The earliest time the game has a main line.
- **Bet time.** `t_bet = max(open, kickoff - 6 days)`. The bet is never placed before the model's T, so the model
  never uses information from after the bet. The bet line and price are the main line at `t_bet`.
- **Close.** The main line at `kickoff - 15 min` (locked cutoff), tier `pinnacle`. The locked close rule allows a
  captured quote at most 120 minutes old. This source records every change rather than polling, so a price with
  no newer record was still on the board at the cutoff. A close counts here only if the market is `active` at the
  cutoff and the game has at least one Pinnacle record in the 24 hours before kickoff; otherwise it is
  `missing`. This is a labelled reading of the locked rule for a change-log source, not a change to it. As a
  check, reconstructed closes are compared with our own captured Pinnacle closes (The Odds API / OddsLink) for
  the games both cover.
- **Orientation check.** Spread handicaps are mapped to home/away from OddsPapi's participant order. The
  orientation is accepted only if at least 80% of games' reconstructed home spread at the close is within 1.5
  points of the nflverse home spread; otherwise the run stops and reports.
- **Bets.** Totals: over if `pred_total - line >= 1.0`, under if `<= -1.0`, else no bet. Spreads: the side the
  model favours against the home spread when `|pred_margin - (-home_line)| >= 1.0`. (These are the PR 19 rules.)
- **Naive control.** The same bet times and threshold, with the prediction replaced by the league-average total
  (or home margin) over the 256 games before T, as in PR 19.
- **Line CLV** (points, positive is good). The sign convention is locked in `markets/clv.py`.
- **CLV-EV** (does the bet beat the vig?). This is the bet's win probability implied by the close, times the
  decimal price taken at `t_bet`, minus 1. The close-implied probability starts from the close's devigged
  probability of that side at the close main line. It is then shifted by the point difference between the bet
  line and the close line, using a normal distribution of the result around the close (SD 13.5 for margin, 13.1
  for totals; the model card's measured errors). It stays approximate because it ignores key numbers; spreads on
  3 and 7 are flagged in the report.
- **Stake limit** at `t_bet` and at the close, from OddsPapi's `limit`. Reported only as a description of how much
  could actually be bet.

## Tests and pass rules

Week-clustered bootstrap (resample 2026 weeks with replacement, B = 10,000, seed 20261130). Holm correction over
the two families.

| id | family | claim | pass if |
|---|---|---|---|
| **P1** | primary | ridge_v2_open totals at `t_bet` beat the Pinnacle close by more than the naive control does | one-sided 95% lower bound of (model mean line CLV - naive mean line CLV) > 0 **and** one-sided 95% lower bound of model mean CLV-EV > 0, Holm-adjusted |
| P2 | secondary | the same for spreads | same rule |

Minimum sample: 60 bets in the family. Below that the verdict is "insufficient data", never "pass".

Reported, not tested: hit rate and ROI at the bet price, by week; open vs `t_bet` timing; limits; line CLV by
hours before kickoff; agreement of reconstructed closes with captured ones.

## Kill rule (written before results)

- **P1 fails or has insufficient data:** stop. Recommend removing the early-totals paper line from the picks page
  and building nothing on this lead.
- **P1 passes:** keep the early-totals test going for the rest of 2026, with model predictions committed before
  kickoff (below). Kill it if, after 100 forward bets, mean line CLV <= 0, or its one-sided 90% upper bound is
  below +0.25 pts, or mean CLV-EV <= 0 (Will's threshold, 2026-11-30).
- The 2025 holdout is opened once, at the end, and only for the parts that have 2025 data (ridge_v2_open accuracy
  against the nflverse close). There are no sharp 2025 opening lines that can live in this repo.

## Pre-kickoff commitments

If P1 passes, `.github/workflows/open-lines.yml` writes ridge_v2_open's predictions for the coming week on
Tuesdays and commits them to the `market-data` branch as plain CSV. The file holds model numbers only, no odds.
The commit message carries the file's sha256, and the GitHub server push time proves the predictions existed
before kickoff. Forward bets are scored only from predictions committed before their kickoff.

## Deviations

- 2026-11-30, before any history was read: this account's plan refuses the `pinnacle+30` slug (HTTP 403
  "Restricted bookmaker(s)") and serves Pinnacle as `pinnacle`. The backfill tries `pinnacle+30` first, then
  `pinnacle`, and records the slug it used. The delay of the `pinnacle` feed is not documented; it only matters for
  timestamps within seconds of the cutoff.
- 2026-11-30: the first two backfill attempts stopped on code errors after spending 3 paid lookups each (65 -> 71 of
  250 used). No odds were read.
- 2026-11-30, after the result: P1 failed, so the kill rule fired. The Tuesday prediction schedule is switched
  off (the workflow can still be run by hand) and the 2025 holdout stays closed.
