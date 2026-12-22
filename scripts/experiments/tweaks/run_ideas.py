"""Ideas 1 (half score, half past closing line) and 3 (quarterback ratings): preregistration_tweaks.md, addendum 2.
    python run_ideas.py <ridge|xgb|huber|lgbm|tabpfn> <base|line|qb|both|qb_base|both_base> <margin|total> [seasons...]
    python run_ideas.py tft <line|qb|both> both-targets [seasons...]
-> data/processed/idea_<model>_<variant>_<target>.parquet (one column p, indexed by game_id)"""
import sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *
P = ROOT / "data/processed"
ALLS, FEW = [*range(2015, 2025), 2026], [2021, 2022, 2023, 2024, 2026]

def load_table():
    d = pd.read_parquet(P / "tweak_table_oa.parquet"); q = pd.read_parquet(P / "qb_mkt.parquet")
    d = d.merge(q, on="game_id", how="left", validate="1:1")
    wx = pd.read_parquet(P / "wx_2026_fc.parquet").set_index("game_id"); m = d.season == 2026
    XT = pd.DataFrame(index=d.index, columns=list(wx.columns), dtype=float); XT.loc[m, :] = wx.reindex(d.loc[m, "game_id"]).to_numpy()
    return d, XT

def answer(d, t, line):
    ln = d.spread_line if t == "margin" else d.total_line
    return (0.5 * d[t] + 0.5 * ln).fillna(d[t]).astype(float) if line else d[t].astype(float)

def save(d, p, model, var, t):
    pd.DataFrame({"game_id": d.game_id, "p": p}).dropna().to_parquet(P / f"idea_{model}_{var}_{t}.parquet", index=False)

def tabpfn(d, XT, feats, t, y, seasons):
    import os; os.environ["TABPFN_ALLOW_CPU_LARGE_DATASET"] = "true"
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    out = pd.Series(np.nan, d.index); Xe = d[feats].copy(); ok = XT.notna().any(axis=1); Xe.loc[ok, XT.columns] = XT[ok].to_numpy()
    for S in seasons:
        prior = sorted(d.season[d.season < S].unique()); tr = d.season.between(S - 8, S - 1); te = d.season == S; t0 = time.time()
        r = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cpu", random_state=20261202, n_estimators=4)
        r.fit(d.loc[tr, feats].to_numpy(float), y[tr].to_numpy(float)); out[te] = r.predict(Xe.loc[te, feats].to_numpy(float), output_type="mean")
        print("tabpfn", t, S, int(tr.sum()), f"{time.time() - t0:.0f}s", flush=True)
    return out

def main():
    model, var, t = sys.argv[1:4]; S = [int(x) for x in sys.argv[4:]]; d, XT = load_table()
    line, base = var in ("line", "both", "both_base"), var.endswith("_base")
    QB = [c for c in d if c.startswith("qbm_")] if var in ("qb", "both", "qb_base", "both_base") else []
    if model == "tft":
        import tft
        S = S or FEW; z = d.drop(columns=[c for c in d if c.startswith("imp_") or (c.startswith("qbm_") and not QB)])
        for k in ("margin", "total"): z[k] = answer(d, k, line).to_numpy()
        wx = pd.read_parquet(P / "wx_2026_fc.parquet").set_index("game_id"); arr = tft.data(z, wx); acc, n = np.zeros((len(d), 2)), np.zeros(len(d)); t0 = time.time()
        for (s, *_), ep, te, p in tft.pool([(s, 16, 0.3, k) for s in S for k in range(5)], arr):
            acc[te] += p; n[te] += 1; print("tft", var, s, ep, f"{time.time() - t0:.0f}s", flush=True)
        n[n == 0] = np.nan
        for i, k in enumerate(("margin", "total")):
            f = P / f"idea_tft_{var}_{k}.parquet"; new = pd.Series(acc[:, i] / n, d.index)
            if f.exists() and sys.argv[4:]:
                old = pd.read_parquet(f).set_index("game_id").p.reindex(d.game_id).to_numpy(); new = new.where(new.notna(), old)
            save(d, new, "tft", var, k)
        return
    y = answer(d, t, line)
    if model == "tabpfn":
        p = tabpfn(d, XT, RIDGE_FEATS + QB, t, y, S or FEW); f = P / f"idea_tabpfn_{var}_{t}.parquet"
        if f.exists() and S: p = p.where(p.notna(), pd.read_parquet(f).set_index("game_id").p.reindex(d.game_id).to_numpy())
        save(d, p, model, var, t); return
    off = d["imp_sp" if t == "margin" else "imp_tot"] if base else 0.0
    if base: y = (y - off)                                       # the boosting starts from the rating's own number; early seasons without one are dropped
    from lightgbm import LGBMRegressor
    hub = dict(objective="reg:pseudohubererror", huber_slope=10.0, base_score=0.5 if base else 45.0 if t == "total" else 2.0)
    oa = [c for c in d if c.startswith(("oa_", "mkt_"))]
    mk, fe = {"ridge": (ridge_make, RIDGE_FEATS), "xgb": (lambda a: xgb_make(n_jobs=1), XGB_FEATS), "huber": (lambda a: xgb_make(n_jobs=1, **hub), XGB_FEATS),
              "lgbm": (lambda a: LGBMRegressor(n_estimators=100, learning_rate=0.03, num_leaves=4, min_child_samples=100, subsample=0.8, subsample_freq=1,
                                               colsample_bytree=0.8, reg_lambda=1.0, random_state=0, n_jobs=1, verbose=-1), XGB_FEATS + oa)}[model]
    p = walk(d, mk, fe + QB, t, S or ALLS, y_fn=lambda _: y, xtest=XT, tr_filter=(lambda q, s: off.notna()) if base else None,
             **(dict(alpha_grid=ALPHAS) if model == "ridge" else {}))
    save(d, p + off, model, var, t); print("done", *sys.argv[1:], flush=True)

if __name__ == "__main__":
    main()
