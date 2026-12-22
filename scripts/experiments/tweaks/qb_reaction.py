"""How many points each model, the betting line and the results move against a team whose expected starter is out (listed Out/Doubtful before T).
Regression of each number on team strength inputs plus the two out flags, same method as qb_out_market_effect.py, on the same games for every row.
    python qb_reaction.py <first season> <last season> <model:variant ...>"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *
from nfl_market.features.external import EPA_COLUMNS
import os
P = ROOT / "data/processed"
d = pd.read_parquet(P / "tweak_table_oa.parquet"); tp = pd.read_parquet(P / "tweak_preds.parquet").set_index("game_id"); tf = pd.read_parquet(P / "tft_preds.parquet").set_index("game_id")
BASE = {"ridge": lambda t: tp[f"ridge_v3__{t}"], "xgb": lambda t: pd.Series(pd.read_parquet(P / f"tree_xgb_v3_{t}.parquet").iloc[:, 0].to_numpy(), pd.read_parquet(P / "tweak_table_oa.parquet").game_id),
        "huber": lambda t: pd.Series(pd.read_parquet(P / f"tree_xgb_v3_huber_{t}.parquet").iloc[:, 0].to_numpy(), pd.read_parquet(P / "tweak_table_oa.parquet").game_id),
        "lgbm": lambda t: pd.Series(pd.read_parquet(P / f"tree_lgbm_{t}.parquet").iloc[:, 0].to_numpy(), pd.read_parquet(P / "tweak_table_oa.parquet").game_id), "tft": lambda t: tf[f"tft__{t}"]}
def pred(m, v, t):
    return BASE[m](t) if v == "base" and m != "tabpfn" else pd.read_parquet(P / f"idea_{m}_{v}_{t}.parquet").set_index("game_id").p
if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    d = d[(d.season >= a) & (d.season <= b) & d.home_qb_out.notna() & d.spread_line.notna()].reset_index(drop=True)
    c = [x for x in [*XGB_FEATURES, *EPA_COLUMNS]]; X = d[c].fillna(d[c].median()); X = (X - X.mean()) / X.std().replace(0, 1)
    X = np.c_[np.ones(len(d)), X, d.home_qb_out, d.away_qb_out]; g = pd.factorize(d.season * 100 + d.week)[0]; ix = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    print(f"{a}-{b}: {len(d)} games, {int(d.home_qb_out.sum() + d.away_qb_out.sum())} starters out")
    def eff(y, sgn):
        A, B = X.T @ X, None; f = lambda i: (lambda w: (w[-1] - w[-2]) / 2 if sgn else (w[-1] + w[-2]) / 2)(np.linalg.lstsq(X[i], y[i], rcond=None)[0])
        rng = np.random.default_rng(0); bs = [f(np.concatenate([ix[k] for k in rng.integers(0, len(ix), len(ix))])) for _ in range(300)]
        return "{:+.1f} [{:+.1f}, {:+.1f}]".format(f(np.arange(len(d))), *np.quantile(bs, [.025, .975]))
    print(f"{'closing line':18s} spread", eff(d.spread_line.to_numpy(float), 1), " total", eff(d.total_line.to_numpy(float), 0))
    print(f"{'results':18s} spread", eff(d.margin.to_numpy(float), 1), " total", eff(d.total.to_numpy(float), 0))
    for mv in sys.argv[3:]:
        m, v = mv.split(":"); y = [pred(m, v, t).reindex(d.game_id).to_numpy(float) for t in ("margin", "total")]
        print(f"{mv:18s} spread", eff(y[0], 1), " total", eff(y[1], 0), flush=True)
