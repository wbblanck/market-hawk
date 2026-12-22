"""mkt and oa_mkt candidates (adds to tweak_preds.parquet). Run after run_tweaks.py."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *
import mkt_rating
d = pd.read_parquet(ROOT / "data/processed/tweak_table_oa.parquet")
d = d[[c for c in d.columns if "__" not in c]]
P = pd.read_parquet(ROOT / "data/processed/tweak_preds.parquet")
m = mkt_rating.build(d[d.season >= 2004], 16.0, 20.0)
d = d.merge(m, on="game_id", how="left")
MK = [c for c in m.columns if c != "game_id"]
OA = [c for c in d.columns if c.startswith("oa_")]
_wx = pd.read_parquet(ROOT / "data/processed/wx_2026_fc.parquet").set_index("game_id")
XT = pd.DataFrame(index=d.index, columns=list(_wx.columns), dtype=float)
mm = d.season == 2026
XT.loc[mm, :] = _wx.reindex(d.loc[mm, "game_id"]).to_numpy()
S = list(range(2015, 2025)) + [2026]
for name, feats in (("mkt", RIDGE_FEATS + MK), ("oa_mkt", RIDGE_FEATS + OA + MK)):
    for t in ("margin", "total"):
        P[f"{name}__{t}"] = walk(d, ridge_make, feats, t, S, alpha_grid=ALPHAS, xtest=XT).to_numpy()
    print(name, flush=True)
P.to_parquet(ROOT / "data/processed/tweak_preds.parquet", index=False)
d.to_parquet(ROOT / "data/processed/tweak_table_oa.parquet", index=False)
