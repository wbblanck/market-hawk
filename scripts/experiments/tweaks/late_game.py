"""Backtest one finished 2026 game that the bench table does not have yet, for tft_v1 and xgb_v3_huber_35 (used for 2026_15_NE_KC).

Uses the live code (scripts/shadow_tft.py, totals_models_compare) with only what was known at --as-of, and that game's archived day-ahead
forecast. Appends to data/processed/tracker_extra.parquet, which tracker_rows.py reads.

    PYTHONPATH=<xgboost 3.5 folder> python late_game.py 2026_15_NE_KC 2026-12-16T20:00Z <wind mph> <temp F> <rain/snow 0|1> <tft|xgb>
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/experiments")]
import pandas as pd

def main():
    gid, as_of, wind, temp, wet, which = sys.argv[1], pd.Timestamp(sys.argv[2]), *map(float, sys.argv[3:6]), sys.argv[6]
    from nfl_market.data.games import load_games
    from nfl_market.holdout import exclude_holdout
    import shadow_track as st
    games = exclude_holdout(load_games()); up = games[games.game_id == gid]
    assert len(up) == 1 and as_of < up.kickoff_utc.iloc[0]
    fc = pd.DataFrame([dict(game_id=gid, outdoor=True, fc_wind_mph=wind, fc_temp_f=temp, fc_precip_mm=wet)])
    if which == "tft":
        import shadow_tft
        name, (m, t) = "tft_v1", shadow_tft.predict(games, as_of, up, fc)[gid]
    else:
        import xgboost
        assert xgboost.__version__.startswith("3.5."), xgboost.__version__
        r = st.fit_predict(st.build("xgb_v3_huber"), games, as_of, up, fc).iloc[0]
        name, m, t = "xgb_v3_huber_35", float(r.pred_margin), float(r.pred_total)
    f = ROOT / "data/processed/tracker_extra.parquet"
    new = pd.DataFrame([dict(game_id=gid, model=name, margin=m, total=t)]); print(new)
    if f.exists():
        old = pd.read_parquet(f); new = pd.concat([old[(old.game_id != gid) | (old.model != name)], new])
    new.to_parquet(f, index=False)

if __name__ == "__main__":
    main()
