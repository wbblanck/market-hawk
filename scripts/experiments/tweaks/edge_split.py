"""Exploratory: win rate by size of disagreement with the nflverse close, and by 'all models agree'. 2015-2024."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *
d = pd.read_parquet(ROOT / "data/processed/tweak_table_oa.parquet")
P = pd.read_parquet(ROOT / "data/processed/tweak_preds.parquet")
for c in P.columns:
    if "__" in c: d[c] = P[c].to_numpy()
for t in ("margin", "total"):
    d[f"blend_oa__{t}"] = (d[f"oa__{t}"] + d[f"xgb_huber_oa__{t}"]) / 2
tm = d.season.between(2015, 2024)
out = []
for kind, tgt in (("spread", "margin"), ("total", "total")):
    for c in ("ridge_v3", "oa_mkt", "blend_oa"):
        p = d[f"{c}__{tgt}"]
        for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 99)):
            m = tm & ((p - (d.spread_line if kind == "spread" else d.total_line)).abs().between(lo, hi, inclusive="left"))
            r = record(d, p, kind, mask=m)
            out.append((kind, c, f"{lo}-{hi if hi<99 else '+'}", r["w"], r["l"], r["win"], r["roi"], r["n"]))
    # consensus of ridge_v3, oa_mkt, xgb_huber_oa
    line = d.spread_line if kind == "spread" else d.total_line
    sg = [np.sign(d[f"{c}__{tgt}"] - line) for c in ("ridge_v3", "oa_mkt", "xgb_huber_oa")]
    agree = (sg[0] == sg[1]) & (sg[1] == sg[2]) & (sg[0] != 0)
    for c in ("ridge_v3",):
        r = record(d, d[f"{c}__{tgt}"], kind, mask=tm & agree); out.append((kind, "all three agree", "-", r["w"], r["l"], r["win"], r["roi"], r["n"]))
        r = record(d, d[f"{c}__{tgt}"], kind, mask=tm & ~agree); out.append((kind, "not all agree", "-", r["w"], r["l"], r["win"], r["roi"], r["n"]))
df = pd.DataFrame(out, columns=["bet", "model", "edge_pts", "W", "L", "win", "roi", "n"])
df["win"] = (df.win * 100).round(1); df["roi"] = (df.roi * 100).round(1)
print(df.to_string(index=False))
df.to_csv(ROOT / "data/processed/edge_split.csv", index=False)
