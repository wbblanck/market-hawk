# Brief: how do we make "Double Dip" better?
Owner's goal: pick the right side of NFL spreads and over/unders more often. Judge ideas by side-picking win rate against the line; 52.4% is break-even at -110. Always cover BOTH spreads and over/unders. The owner prefers "more likely to help than hurt" over formal significance, so give an honest estimated size and your own rough odds that it helps. Never state something unverified as fact.

## Double Dip
Weighted average of predicted margin and predicted total: 25% Ridge, 50% XGBoost, 25% XGBoost-huber. It came from trying 35 weightings of Ridge/XGB/huber/shallow (c5 = 25% each). Pick = the side of the line the average falls on, every game.
Known results (win-loss):
- Tuesday-noon picks vs near-closing line 2015-24: spreads 1289-1262 (50.5%), totals 1311-1286 (50.5%).
- Day-before picks, no weather, 2015-24: spreads 1293-1258 (50.7%), totals 1308-1289 (50.4%).
- Day-before picks with saved day-ahead weather forecasts, 2019-24: spreads 771-786 (49.5%), totals 820-762 (51.8%).
- 2026 wk 1-16: Tuesday picks vs Pinnacle Tuesday-noon line: spreads 118-102, totals 107-121. Day-before picks vs Pinnacle close: spreads 109-121 (weather 111-119), totals 105-131 (same with weather).

## Files (all in /home/user/panel/shared, read-only for you)
- games.parquet: 2,623 regular-season games 2015-2024. Results (margin = home minus away, total), spread_line (home-perspective, positive = home favored, so home covers when margin > spread_line), total_line, odds, rest, roof, QBs. The line is nflverse's: near-closing, exact capture time unknown.
  Walk-forward predictions, `<set>_<model>__m` (home margin) and `__t` (total): sets tue_ (Tuesday noon, no weather: ridge, xgb, huber, shallow), d1_ (24 h before kickoff, no weather: ridge, xgb, huber, elo, kalman (margin only), ridge_basic, tabpfn 2021-24 only), wx_ (24 h before kickoff with real day-ahead forecasts, 2019-24: ridge, xgb, huber). Every prediction used only earlier information.
- features.parquet: point-in-time model inputs 24 h before kickoff, 2006-2024 (includes postseason; filter game_type). rec_wx_* = weather recorded at the game (train on it only; never use for a test game). fc_wx_* = day-ahead forecast, 2019+. past_spread_line/past_total_line may be used for a PAST game or as the line being bet, never as if it were known earlier than close. y_* are outcomes. A training row is usable only if its label_available_at_utc is before the test game's prediction_time_utc.
- team_game_epa.parquet, qb_game.parquet: per-game results, 2006-2024 (known only after that game).

## Already tested here and found no better (do not just repeat; build on or challenge)
Learned weights and stacking; 70 variations judged by win rate; LightGBM, TFT; training on half score, half past closing lines (spread misses smaller, win rate the same); QB ratings from past lines; about 35 situations (best ones faded out of sample); no-bet segments; market anchoring (shrinking to the line changes no side); recent-form features; line shopping.
Leads that did best: weather unders 141-92 (2018-24); XGBoost with weather for totals; TabPFN averaged with XGBoost for totals; about 80-96% agreement between models.

## Rules
- The 2025 season is a locked holdout and 2026 is saved for one final check that the lead runs. Use ONLY the files above for data: do not open anything under /home/user/market-hawk or /mnt.
- Choose on earlier seasons, then check on later ones. Say how many things you tried.
- Write only in your own folder. No git, no publishing, no messages to anyone, no sub-agents. Web search is allowed for methods and published evidence; never put anything about this project or its owner in a query. Cite links you use.
- Three of you share 4 CPU cores: export OMP_NUM_THREADS=1 and keep each script to about a minute. Python has pandas, numpy, scipy, scikit-learn, xgboost 3.4.1.
- Save the script behind every number so someone else can rerun it.
