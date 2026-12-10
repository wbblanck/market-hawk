"""Heatmap charts of data/processed/by_year_table.csv (W-L and ROI by season) -> /mnt/project-files/market-hawk/reports/by_year_*_chart.png."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

R = pd.read_csv("data/processed/by_year_table.csv"); R["season"] = R.season.astype(str)
ORDER = ["ridge_v3", "ridge_v3_int", "ridge_v2", "ridge_v1", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow", "xgb_v3_deep", "xgb_v2", "xgb_v1",
         "blend_rx3", "blend_rx2", "blend_rxe3", "elo_v1", "kalman_gs_v1", "bayes_od_v1", "constant_v1", "tabpfn_v2", "c1", "c2", "c3", "c4", "c5", "c6", "tabpfn_v2_wk", "c1w", "c2w", "c3w", "c6w"]
COLS = [("2021", "2021"), ("2022", "2022"), ("2023", "2023"), ("2024", "2024"), ("2026", "2026\n(wk 1-13)"), ("p2124", "2021-24\ntotal"), ("all", "All incl.\n2026")]
for kind, title, fn in (("total", "Over/under", "by_year_totals_chart.png"), ("spread", "Point spread", "by_year_spreads_chart.png")):
    rows = [m for m in ORDER if not R[(R.model == m) & (R.kind == kind)].empty]
    M = np.full((len(rows), len(COLS)), np.nan); T = [[""] * len(COLS) for _ in rows]
    for i, m in enumerate(rows):
        for j, (s, _) in enumerate(COLS):
            z = R[(R.model == m) & (R.kind == kind) & (R.season == s)]
            if z.empty: T[i][j] = "-"; continue
            z = z.iloc[0]; M[i, j] = z.roi; T[i][j] = f"{int(z.w)}-{int(z.l)}\n{z.roi:+.1f}%"
    fig, ax = plt.subplots(figsize=(11, 0.62 * len(rows) + 2))
    ax.imshow(np.ma.masked_invalid(M), cmap="RdYlGn", norm=TwoSlopeNorm(0, -15, 15), aspect="auto")
    for i in range(len(rows)):
        for j in range(len(COLS)): ax.text(j, i, T[i][j], ha="center", va="center", fontsize=8.5, color="#222" if T[i][j] != "-" else "#aaa")
    ax.set_xticks(range(len(COLS))); ax.set_xticklabels([c[1] for c in COLS], fontsize=9); ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=9.5)
    ax.axvline(4.5, color="white", lw=4)
    for k in (9.5, 12.5, 16.5, 17.5, 23.5): ax.axhline(k, color="white", lw=2)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(f"{title}: wins-losses and ROI by season (green = profit, red = loss)", fontsize=12, loc="left", pad=34)
    fig.text(0.01, 0.005, "2025 skipped (locked holdout). 2026 = weeks 1-13. tabpfn_v2 and c1-c3, c6 use one TabPFN fit for 2026; tabpfn_v2_wk and c1w-c6w refit it weekly (2026 only). Paper results at nflverse lines; break-even about 52.4% wins.", fontsize=8, color="#555")
    plt.tight_layout(rect=(0, 0.02, 1, 1)); plt.savefig("/mnt/project-files/market-hawk/reports/" + fn, dpi=130)
