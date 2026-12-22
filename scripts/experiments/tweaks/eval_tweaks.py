"""Score the candidates saved by run_tweaks.py. Prints markdown tables."""
from __future__ import annotations
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *

d = pd.read_parquet(ROOT / "data/processed/tweak_table_oa.parquet")
P = pd.read_parquet(ROOT / "data/processed/tweak_preds.parquet")
assert (P.game_id.values == d.game_id.values).all()
TEST = list(range(2015, 2025))
for c in P.columns:
    if "__" in c:
        d[c] = P[c].to_numpy()

def bias_adj(base, target, K=2):
    out = pd.Series(np.nan, index=d.index)
    res = d[target] - d[base]
    for S in TEST + [2026]:
        for W in sorted(d.loc[d.season == S, "week"].unique()):
            wk = (d.season == S) & (d.week == W)
            cut = d.loc[wk, "T"].min()
            m = d[base].notna() & (d.label_available_at_utc < cut) & (d.season >= S - K) & (d.season <= S)
            out[wk] = d.loc[wk, base] + res[m].mean()
    return out

for t in ("margin", "total"):
    d[f"bias2__{t}"] = bias_adj(f"ridge_v3__{t}", t)
    d[f"blend_oa__{t}"] = (d[f"oa__{t}"] + d[f"xgb_huber_oa__{t}"]) / 2
    d[f"blend_rx__{t}"] = (d[f"ridge_v3__{t}"] + d[f"xgb_v3_huber__{t}"]) / 2
CANDS = ["ridge_v3", "oa", "mkt", "oa_mkt", "bias2", "win10", "w6", "wins", "xgb_v3_huber", "xgb_huber_oa", "blend_rx", "blend_oa"]
g = d.season.astype(str) + "-" + d.week.astype(str)
tm = d.season.isin(TEST); fw = d.season == 2026
line = {"margin": d.spread_line, "total": d.total_line}
lines = []
def block(title, mask, with_ci):
    lines.append(f"\n### {title}\n")
    lines.append("| candidate | margin MAE | vs ridge_v3 [95%] | seasons better | total MAE | vs ridge_v3 [95%] | seasons better | spreads W-L (win%, ROI) | totals W-L (win%, ROI) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for c in CANDS:
        cells = [c]
        for t in ("margin", "total"):
            e = (d[f"{c}__{t}"] - d[t]).abs(); b = (d[f"ridge_v3__{t}"] - d[t]).abs()
            cells.append(f"{e[mask].mean():.3f}")
            if c == "ridge_v3":
                cells += ["-", "-"]
            else:
                diff = (e - b)[mask]
                if with_ci:
                    m_, lo, hi = bootstrap_diff(e[mask], b[mask], g[mask])
                    sb = int(((e - b)[mask].groupby(d.season[mask]).mean() < 0).sum()); ns = d.season[mask].nunique()
                    cells += [f"{m_:+.3f} [{lo:+.3f}, {hi:+.3f}]", f"{sb}/{ns}"]
                else:
                    cells += [f"{diff.mean():+.3f}", "-"]
        sp = record(d.assign(), d[f"{c}__margin"], "spread", mask=mask)
        to = record(d.assign(), d[f"{c}__total"], "total", mask=mask)
        cells += [fmt(sp), fmt(to)]
        lines.append("| " + " | ".join(cells) + " |")
block("Test seasons 2015-2024 (2,743 games)", tm, True)
block(f"2026 weeks 1-{int(d.loc[fw,'week'].max())} forward ({int(fw.sum())} games)", fw, False)
print("\n".join(lines))
open(ROOT / "data/processed/tweak_eval.md", "w").write("\n".join(lines))
