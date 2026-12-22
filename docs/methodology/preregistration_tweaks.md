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
