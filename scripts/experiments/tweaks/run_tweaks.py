"""Run the pre-registered candidates (docs/methodology/preregistration_tweaks.md) and save OOS predictions.
python scripts/experiments/tweaks/run_tweaks.py  ->  data/processed/tweak_preds.parquet"""
from __future__ import annotations
import sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *
import oa_epa

d = load()
panel = pd.read_parquet(ROOT / "data/raw/nflverse_ext/team_game_epa.parquet")
oa = oa_epa.build(d[d.season >= 2004], panel, 16.0, 300.0)
d = d.merge(oa, on="game_id", how="left")
OA = [c for c in oa.columns if c != "game_id"]
TEST = list(range(2015, 2025)); FWD = [2026]; ALL = list(range(2005, 2025)) + FWD
# 2026 test rows use the archived day-ahead forecast weather (training rows keep recorded weather), as in production
_wx = pd.read_parquet(ROOT / "data/processed/wx_2026_fc.parquet").set_index("game_id")
XT = pd.DataFrame(index=d.index, columns=list(_wx.columns), dtype=float)
_m = d.season == 2026
XT.loc[_m, :] = _wx.reindex(d.loc[_m, "game_id"]).to_numpy()
preds = pd.DataFrame({"game_id": d.game_id, "season": d.season, "week": d.week})

def run(name, make_by_t, feats, seasons, **kw):
    kw.setdefault('xtest', XT)
    t0 = time.time()
    for t in ("margin", "total"):
        preds[f"{name}__{t}"] = walk(d, make_by_t(t), feats, t, seasons, **kw)
    print(name, f"{time.time()-t0:.0f}s", flush=True)

ridge = lambda t: ridge_make
huber_kw = lambda t: dict(objective="reg:pseudohubererror", huber_slope=10.0, base_score=(45.0 if t == "total" else 2.0))
xgbh = lambda t: (lambda a: xgb_make(**huber_kw(t)))

run("ridge_v3", ridge, RIDGE_FEATS, ALL, alpha_grid=ALPHAS)
run("oa", ridge, RIDGE_FEATS + OA, TEST + FWD, alpha_grid=ALPHAS)
run("win10", ridge, RIDGE_FEATS, TEST + FWD, alpha_grid=ALPHAS, tr_filter=lambda dd, S: dd.season >= S - 10)
run("w6", ridge, RIDGE_FEATS, TEST + FWD, alpha_grid=ALPHAS, weight_fn=lambda tr, S: 0.5 ** ((S - tr.season.to_numpy()) / 6.0))

def clip_y(t):
    return lambda dd: dd[t]  # placeholder replaced below
for t in ("margin", "total"):
    pass
# winsorised target: clip at the 1st/99th percentile of the all-history target (known before 2005: use fixed pre-2015 quantiles)
q = {t: d.loc[d.season < 2015, t].quantile([.01, .99]).to_numpy() for t in ("margin", "total")}
t0 = time.time()
for t in ("margin", "total"):
    preds[f"wins__{t}"] = walk(d, ridge_make, RIDGE_FEATS, t, TEST + FWD, alpha_grid=ALPHAS, xtest=XT,
                               y_fn=lambda dd, t=t: dd[t].clip(*q[t]))
print("wins", f"{time.time()-t0:.0f}s", flush=True)
run("xgb_v3_huber", xgbh, XGB_FEATS, TEST + FWD)
run("xgb_huber_oa", xgbh, XGB_FEATS + OA, TEST + FWD)
preds.to_parquet(ROOT / "data/processed/tweak_preds.parquet", index=False)
d.to_parquet(ROOT / "data/processed/tweak_table_oa.parquet", index=False)
