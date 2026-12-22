"""Redo the ridge candidates for 2026 only, after wx_2026_fc.parquet gained the week 14-15 forecasts; copy in the tree rows too."""
import sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *
d = pd.read_parquet(ROOT / "data/processed/tweak_table_oa.parquet"); OUT = ROOT / "data/processed/tweak_preds.parquet"
OA, MK = [c for c in d if c.startswith("oa_")], [c for c in d if c.startswith("mkt_")]
wx = pd.read_parquet(ROOT / "data/processed/wx_2026_fc.parquet").set_index("game_id"); m = d.season == 2026
XT = pd.DataFrame(index=d.index, columns=list(wx.columns), dtype=float); XT.loc[m, :] = wx.reindex(d.loc[m, "game_id"]).to_numpy()
q = {t: d.loc[d.season < 2015, t].quantile([.01, .99]).to_numpy() for t in ("margin", "total")}
JOBS = {"ridge_v3": (RIDGE_FEATS, {}), "oa": (RIDGE_FEATS + OA, {}), "mkt": (RIDGE_FEATS + MK, {}), "oa_mkt": (RIDGE_FEATS + OA + MK, {}),
        "win10": (RIDGE_FEATS, dict(tr_filter=lambda dd, S: dd.season >= S - 10)),
        "w6": (RIDGE_FEATS, dict(weight_fn=lambda tr, S: 0.5 ** ((S - tr.season.to_numpy()) / 6.0))), "wins": (RIDGE_FEATS, "clip")}
def go(a):
    n, t = a; f, kw = JOBS[n]
    kw = dict(y_fn=lambda dd: dd[t].clip(*q[t])) if kw == "clip" else kw
    return f"{n}__{t}", walk(d, ridge_make, f, t, [2026], alpha_grid=ALPHAS, xtest=XT, **kw)
if __name__ == "__main__":
    P = pd.read_parquet(OUT); assert (P.game_id.values == d.game_id.values).all()
    with ProcessPoolExecutor(3) as ex:
        for c, s in ex.map(go, [(n, t) for n in JOBS for t in ("margin", "total")]):
            P.loc[m, c] = s[m]
    for n in ("xgb_v3_huber", "xgb_huber_oa"):
        for t in ("margin", "total"): P[f"{n}__{t}"] = pd.read_parquet(ROOT / f"data/processed/tree_{n}_{t}.parquet").iloc[:, 0].to_numpy()
    P.to_parquet(OUT, index=False)
