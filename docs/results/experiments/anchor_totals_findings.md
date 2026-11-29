# Market anchor (#1) and totals spread (#3): findings

Research only, 2026-11-29. Full tables: [anchor_totals_backtest.md](anchor_totals_backtest.md). Experiment
log: `20261129-anchor-totals-01`. Walk-forward 2016-2024 (2,476 games); 2025 holdout not read.

**Opening lines.** nflverse only has closing lines. Opening and closing numbers come from AusSportsBetting's
free NFL file (Pinnacle to Feb 2018, bet365 after). Its terms say personal use only, so the file stays in
gitignored `data/raw` and only aggregate results are committed here.

## What was tested

| model | what it is |
|---|---|
| `ridge_v3` | production default, info up to 24 h before kickoff |
| `ridge_v3_anch` | opening line + w x (ridge_v3 - opening line); w tuned on earlier seasons only (about 0.2 for spreads, 0.35 for totals) |
| `ridge_v3_resid` | ridge that predicts result minus the opening line |
| `ridge_v2_open` | honest at open: only info known 6 days before kickoff, no weather |
| `ridge_v3_pace` | ridge_v3 + pace, play volume, neutral pass rate, total SD |

## Results

1. **Anchoring makes the model more accurate, but no better than the market.** Margin MAE improved by 0.17 points
   (P1, passes; 99% CI -0.25 to -0.08). The anchored model (9.93) only matches the opening line (9.91) and
   trails the close (9.79). Totals: no gain (P2 fails). At the close, every anchored version still loses at -110.
2. **The totals are not squeezed by mistake.** The actual-vs-predicted slope is 0.99 for ridge_v3 totals (1.0 =
   right-sized). The narrow 42-48 range is the right size for what the model knows; it just knows less than the
   market. The close has more spread (SD 4.5 vs 3.6) because it has more information.
3. **Pace features add nothing** (P3: +0.00 points).
4. **Pricing sigma is right, but the centre is the problem.** The t-scale (~13.1) matches the real error (13.4),
   and 80% intervals cover 81%. But P(over) at the closing total is worse than a coin flip for every model
   (Brier 0.255 vs 0.250, slope ~0.1). The edges shown against current lines are mostly noise and look about
   ten times too big.
5. **Lead worth following (post-hoc, not one of the pre-registered tests):** the honest-at-open model's own
   bets at the *opening total* beat the closing total by **0.57 points** (95% CI 0.46-0.68). That held in all
   9 seasons and on sharp Pinnacle opens (2016-17: +0.44). The line moved toward us 56% of the time and away
   34%. A naive "bet toward the league average" control got only +0.18. Record at the open: 904-786, 53.5%,
   +2.1% ROI (not significant). Spreads: +0.22 points CLV, 51.9%. The pre-registered version of this test
   (P4/P5) used the anchored blend, which barely moves off the open, so it had too few bets to judge.

## Recommendation

* Keep `ridge_v3` as the default; adopt none of these models.
* Shrink paper-pick prices toward the market line before computing edges (w about 0.2 spreads, 0.35 totals).
  That cuts the inflated EVs. It changes production, so it needs Will's OK.
* Test "bet totals early" going forward: price at our earliest captured line, score CLV against our own sharp
  close (Pinnacle tier). This is idea #2, and it is the only signal here that looks real.
