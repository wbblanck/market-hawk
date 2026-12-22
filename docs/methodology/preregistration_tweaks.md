# Pre-registration: model tweaks study (2026-12-22, research only)

Will asked (2026-12-22) whether any model could be tweaked to do better than the current ones. Written before any
tweak was scored on the test seasons; the baseline diagnostics (home-pick rate by season, error by week) had been seen.

**Bench.** One point-in-time feature table (`scripts/experiments/tweaks/build_features.py`), same weekly walk-forward
rule as production (train on games whose label time is before the week's first prediction time). It reproduces
ridge_v3 (margin MAE 10.116 vs 10.119, total 10.629 vs 10.631, 2015-2024). 2025 holdout never read.

**Tuning seasons 2008-2014 only; test seasons 2015-2024; 2026 weeks 1-15 forward, reported separately.**

**Candidates (frozen before scoring on 2015-2024).**
1. `oa`: ridge_v3 plus opponent-adjusted EPA ratings (weighted ridge of EPA/play on offence, defence and home field,
   as of each week; all plays and pass plays). Half-life and ridge penalty chosen on 2008-2014 only: half-life 16 weeks,
   penalty 300 (grid 8/16/32 x 100/300/1000).
2. `bias2`: add the mean out-of-sample error (actual minus prediction) of the previous two seasons plus the current season so far.
3. `win10`: train on the last 10 seasons only; `w6`: weight rows by 0.5**(age in seasons / 6).
4. `wins`: train on margin and total clipped at the training set's 1st/99th percentiles.
5. `xgb_huber_oa`: xgb_v3_huber plus the `oa` columns; `blend_oa`: equal mean of 1 and 5.

6. `mkt` (added before any 2015-2024 scoring of it): ridge_v3 plus market-history ratings: team strength implied by the
   closing lines of PAST games only (weighted ridge of spread_line and total_line on team effects as of each week, the
   current game's own line never used). Half-life and penalty chosen on 2008-2014 only: half-life 16 weeks, penalty 20
   (grid 8/16/32 x 1/5/20). `oa_mkt`: ridge_v3 with both the `oa` and `mkt` columns. This breaks the repo rule that the
   nflverse line is never a feature, so it is research only: a past game's line is a legitimate input (the game is
   over), but the nflverse capture time is unknown.

**Metrics.** Primary: average miss (MAE) against results, paired difference vs ridge_v3 (margin and total separately),
bootstrap over season-weeks, 2000 draws. Secondary: W-L and ROI against the nflverse close (-110, no minimum edge).
**Recommend a tweak only if** its MAE difference has a 95% interval below zero **and** it is better in at least 7 of 10
test seasons **and** it is not worse on 2026 weeks 1-15. Win rate over ~2,700 games cannot separate a 1 point edge
(standard error about 1 point), so win rate is reported but is not the pass rule. The number of candidates tried is
reported so a lone pass can be discounted.

## Addendum: LightGBM and TFT (2026-12-22, requested by Will, written before either was scored on 2015-2024)

- `lgbm`: LightGBM on the xgb_v3 features plus the `oa` and `mkt` columns, weekly refits. Settings chosen on 2008-2014 (18 tried):
  4 leaves, 100 trees, learning rate 0.03, at least 100 games per leaf.
- `tft`: compact Temporal Fusion Transformer (`tweaks/tft.py`): each team's last 16 games as sequences plus the same
  pre-game features as `lgbm`; refit once per season; 5 seeds averaged. Hidden size (8, 16) and dropout (0.1, 0.3) chosen on 2008-2014.
- Equal-weight blends: `r_lgbm` = `oa_mkt` + `lgbm`; `r_tft` = `oa_mkt` + `tft`; `r_lgbm_tft` = all three.
- Same metrics and pass rule (against ridge_v3). `oa_mkt` and `blend_rx` were already scored, so differences from them are
  reported too: a blend must also beat its own ridge part to show that LightGBM or TFT adds something.

## Addendum 2: training on closing lines, and quarterback ratings (2026-12-22, requested by Will; written before any of it was scored except as noted)

**Already seen:** a first look at idea 1 for ridge_v3 only (`better_targets.py`): 2015-2024 over/unders 1394-1321 against 1365-1350, spreads 1341-1328
against 1354-1315. Nothing for the other models, and nothing for idea 3. An earlier test (`backup_qb_backtest.md`) rated backups by their own EPA in
ridge_v3 and gained nothing; idea 3 uses a different rating.

**Models:** ridge_v3, xgb_v3, xgb_v3_huber, LightGBM, TabPFN v2, TFT. ridge, XGBoost and LightGBM refit weekly; TabPFN (previous 8 seasons) and TFT refit once per
season, for the variant and its baseline alike. Each keeps its current inputs and settings. Elo, Kalman and Bayes are left out (they update from scores
and see no quarterback).

**Idea 1, `line`:** the training answer is half the final score and half that past game's closing line. The weight is fixed at 0.5 for every model.

**Idea 3, `qb`:** ratings from closing lines of past games only: spread = home field + team_h + qb_h - team_a - qb_a, same for totals with plus signs (weighted ridge,
16-week half-life and team penalty 20 as in `mkt`; quarterback penalty chosen on 2008-2014 by how well it predicts the next week's closing line). In past games the
quarterback is the one with the most dropbacks. For the game being predicted he is the projected starter known before the game (last starter or depth
chart, whichever rule names the actual starter more often in 2008-2014, moved to the next man if listed Out or Doubtful). Quarterbacks with no rating get the average rating
of quarterbacks with 1-4 games in the window. Inputs added: each side's quarterback rating and the difference between the projected starter and the team's
recent usual starter, for spread and total.
Every model's reaction to an out starter is measured first and again after. If a tree model still moves less than 2.5 points (the low end of the market's 95%
range), a second version, `qb_base`, starts its boosting from the rating's own margin or total. That choice uses only the measured reaction, not results.

**`both`:** idea 1 and idea 3 together. **Blends** (equal weights): ridge+xgb, xgb+TabPFN, ridge+TabPFN, ridge+TFT, all five (ridge, xgb, LightGBM, TabPFN, TFT), each made
from its parts' `line`, `qb` and `both` versions.

**Scored on** 2021-2024 (1,139 games) and 2026 weeks 1-15, spreads and over/unders, 1 unit at -110 against the nflverse close. 2015-2024 is also shown
for the models that refit fast enough. 2025 is never read.

**Counts as a win** only if, against the same model today, in 2021-2024 the average miss is better with a 95% interval below zero and better in 3 of 4 seasons, and the
win rate is higher in both 2021-2024 and 2026. **Worth betting** needs more than 52.4% in both periods. The number of versions scored is reported, because
with this many some will look good by luck.

**Settings fixed on 2008-2014 (before scoring anything later):** projected starter = the depth-chart rule (names the actual starter 91.0% of the time; last starter 89.9%).
Penalties were searched jointly for team and quarterback (1, 3, 8, 20 each, wider than first planned): team 3, quarterback 1, the lowest quarterback value tried. The rating's own
line then misses the next closing line by 2.78 points on spreads and 2.08 on totals, against 3.19 and 2.31 for the best version without quarterbacks.
