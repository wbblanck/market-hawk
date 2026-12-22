"""Pick LightGBM settings on 2008-2014 only (season refits, squared error)."""
import sys, itertools
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *
from lightgbm import LGBMRegressor

d = pd.read_parquet(ROOT / "data/processed/tweak_table_oa.parquet")
FE = XGB_FEATS + [c for c in d.columns if c.startswith(("oa_", "mkt_"))]
TUNE = list(range(2008, 2015))
def one(cfg):
    leaves, trees, leaf = cfg
    mk = lambda a: LGBMRegressor(n_estimators=trees, learning_rate=0.03, num_leaves=leaves, min_child_samples=leaf, subsample=0.8,
                                 subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=0, n_jobs=1, verbose=-1)
    out = []
    for k in ("margin", "total"):
        err = []
        for S in TUNE:
            tr, te = d.season < S, d.season == S
            err.append((mk(0).fit(d.loc[tr, FE], d.loc[tr, k]).predict(d.loc[te, FE]) - d.loc[te, k]).abs())
        out.append(float(pd.concat(err).mean()))
    return cfg, out
if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(one, itertools.product((4, 7, 15), (100, 200, 300), (40, 100))))
    for cfg, r in sorted(res, key=lambda x: sum(x[1])):
        print(cfg, [round(v, 4) for v in r], round(sum(r), 4))
