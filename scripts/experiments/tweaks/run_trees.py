"""Tree candidates, one per process: python run_trees.py <xgb_v3_huber|xgb_huber_oa|xgb_v3|lgbm> <margin|total>
Needs xgboost 3.4.1 (3.5.0, released 2026-12-21, changes the pseudo-Huber results; squared error is identical)."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *
import xgboost
name, t = sys.argv[1:3]
assert xgboost.__version__ == "3.4.1" or name in ("lgbm", "xgb_v3"), xgboost.__version__
d = pd.read_parquet(ROOT / "data/processed/tweak_table_oa.parquet")
OA, MK = [c for c in d if c.startswith("oa_")], [c for c in d if c.startswith("mkt_")]
wx = pd.read_parquet(ROOT / "data/processed/wx_2026_fc.parquet").set_index("game_id")
XT = pd.DataFrame(index=d.index, columns=list(wx.columns), dtype=float); m = d.season == 2026
XT.loc[m, :] = wx.reindex(d.loc[m, "game_id"]).to_numpy()
hub = dict(objective="reg:pseudohubererror", huber_slope=10.0, base_score=45.0 if t == "total" else 2.0)
def lgb(a):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=100, learning_rate=0.03, num_leaves=4, min_child_samples=100, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, reg_lambda=1.0, random_state=0, n_jobs=1, verbose=-1)
mk, fe = {"xgb_v3_huber": (lambda a: xgb_make(n_jobs=1, **hub), XGB_FEATS), "xgb_huber_oa": (lambda a: xgb_make(n_jobs=1, **hub), XGB_FEATS + OA),
          "xgb_v3": (lambda a: xgb_make(n_jobs=1), XGB_FEATS), "lgbm": (lgb, XGB_FEATS + OA + MK)}[name]
OUT = ROOT / f"data/processed/tree_{name}_{t}.parquet"
S = [int(x) for x in sys.argv[3:]] or [*range(2015, 2025), 2026]      # optional: only these seasons, the rest kept from OUT
new = walk(d, mk, fe, t, S, xtest=XT).rename(f"{name}__{t}")
if sys.argv[3:]:
    new = new.where(d.season.isin(S), pd.read_parquet(OUT).iloc[:, 0])
new.to_frame().to_parquet(OUT)
print("done", name, t)
