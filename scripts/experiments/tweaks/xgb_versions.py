"""Every XGBoost model on two xgboost versions (Will, 2026-12-22): same code, data and weekly walk-forward.
    PYTHONPATH=<dir with that version> python xgb_versions.py run <model> <margin|total>    then    python xgb_versions.py report"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *
M = {"xgb_v1": (0, {}), "xgb_v2": (1, {}), "xgb_v3": (2, {}), "xgb_v3_huber": (2, "h"),
     "xgb_v3_shallow": (2, dict(max_depth=2, n_estimators=200, learning_rate=0.03)), "xgb_v3_deep": (2, dict(max_depth=4, n_estimators=300, learning_rate=0.02))}
FE = [list(XGB_FEATURES), list(XGB_FEATURES) + list(EXTERNAL_COLUMNS), XGB_FEATS]
d = pd.read_parquet(ROOT / "data/processed/tweak_table_oa.parquet"); f_ = lambda v, n, t: ROOT / f"data/processed/xv_{v}_{n}_{t}.parquet"
if sys.argv[1] == "run":
    import xgboost
    n, t = sys.argv[2:4]; k, kw = M[n]
    kw = dict(objective="reg:pseudohubererror", huber_slope=10.0, base_score=45.0 if t == "total" else 2.0) if kw == "h" else kw
    wx = pd.read_parquet(ROOT / "data/processed/wx_2026_fc.parquet").set_index("game_id"); m = d.season == 2026
    XT = pd.DataFrame(index=d.index, columns=list(wx.columns), dtype=float); XT.loc[m, :] = wx.reindex(d.loc[m, "game_id"]).to_numpy()
    walk(d, lambda a: xgb_make(n_jobs=1, **kw), FE[k], t, [*range(2015, 2025), 2026], xtest=XT).to_frame("p").to_parquet(f_(xgboost.__version__, n, t))
else:
    A, B = "3.4.1", "3.5.0"; g = d.season.astype(str) + "-" + d.week.astype(str)
    print("| model | bet | games | biggest change in a prediction | picks that flip | record, old | record, new | average miss, new minus old [95%] |\n|---|---|---|---|---|---|---|---|")
    for n in M:
        for t, k in (("margin", "spread"), ("total", "total")):
            a, b = (pd.read_parquet(f_(v, n, t)).p for v in (A, B)); ln = d.spread_line if k == "spread" else d.total_line
            for nm, m in (("2015-2024", d.season.between(2015, 2024)), ("2021-2024", d.season.between(2021, 2024)), ("2026", d.season == 2026)):
                fl = int((np.sign(a - ln) != np.sign(b - ln))[m].sum())
                print(f"| {n} | {k} | {nm} | {(a - b).abs()[m].max():.2f} | {fl} | {fmt(record(d, a, k, mask=m))} | {fmt(record(d, b, k, mask=m))} | " +
                      "{:+.3f} [{:+.3f}, {:+.3f}] |".format(*bootstrap_diff((b - d[t]).abs()[m], (a - d[t]).abs()[m], g[m])))
