"""Week-by-week 2026 results (weeks 1-13) for the main models: W-L and units at the nflverse closing line (descriptive).

    python scripts/experiments/by_week_2026.py   # -> docs/results/by_week_2026.md, data/processed/by_week_2026.csv, charts in /mnt/project-files/market-hawk/reports/
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import blend_bets_backtest as bb
from nfl_market.data.games import _read_raw, load_games

MODELS = ["ridge_v3", "ridge_v2", "ridge_v1", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow", "xgb_v2", "xgb_v1", "blend_rx3", "blend_rx2",
          "tabpfn_v2_wk", "c1w", "c2w", "c3w", "c4", "c5", "c6w"]
BL = {"blend_rx3": ("ridge_v3", "xgb_v3"), "blend_rx2": ("ridge_v3", "xgb_v2"),
      "c1w": ("ridge_v3", "xgb_v3", "tabpfn_v2_wk"), "c2w": ("xgb_v3", "tabpfn_v2_wk"), "c3w": ("ridge_v3", "tabpfn_v2_wk"),
      "c4": ("xgb_v3", "xgb_v3_huber", "xgb_v3_shallow"), "c5": ("ridge_v3", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow"),
      "c6w": ("ridge_v3", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow", "tabpfn_v2_wk")}
OUTD = Path("/mnt/project-files/market-hawk/reports")


def main() -> None:
    P = pd.concat([pd.read_parquet(ROOT / f"data/processed/{f}.parquet") for f in
                   ["blend_2026_backfill", "top5_2026", "rest_2026", "tabpfn_weekly_2026"]], ignore_index=True)
    P = P[P.season == 2026].drop_duplicates(["game_id", "model_id"])
    g = load_games(); g = g[(g.season == 2026) & g.home_score.notna()][["game_id", "home_score", "away_score"]]
    raw = _read_raw(None)[["game_id", "spread_line", "total_line", "home_spread_odds", "away_spread_odds", "over_odds", "under_odds"]]
    base = g.merge(raw, on="game_id").dropna(subset=["spread_line", "total_line"])
    base["margin"] = base.home_score - base.away_score; base["total"] = base.home_score + base.away_score
    base["season"] = 2026; base["week"] = base.game_id.str.slice(5, 7).astype(int)
    W = {k: x.set_index("game_id")[["pred_total", "pred_margin"]] for k, x in P.groupby("model_id")}
    for k, parts in BL.items():
        W[k] = sum(W[x] for x in parts) / len(parts)
    rows = []
    for m in MODELS:
        for kind in ("total", "spread"):
            col = "pred_total" if kind == "total" else "pred_margin"
            x = base.set_index("game_id").join(W[m][[col]], how="inner").dropna(subset=[col]).reset_index()
            x["pred_total"] = x[col] if kind == "total" else np.nan
            x["pred_margin"] = x[col] if kind == "spread" else np.nan
            x["model_id"] = m
            b = bb.bets(x, kind, 0.0)
            for w, bw in list(b.groupby("week")) + [("all", b)]:
                rows.append(dict(model=m, kind=kind, week=w, w=int(bw.won.sum()), l=int((~bw.won & ~bw.push).sum()), p=int(bw.push.sum()),
                                 units=float(bw.profit.sum()), n=len(bw)))
    R = pd.DataFrame(rows); R.to_csv(ROOT / "data/processed/by_week_2026.csv", index=False)
    weeks = sorted(base.week.unique()); games_per_week = base.groupby("week").size().to_dict()
    md = ["# 2026 week by week (weeks 1-13)\n\nDescriptive (2026-12-10, requested by Will). Cells are wins-losses and units (1 unit per bet at the nflverse closing price, pushes refunded). "
          "tabpfn_v2_wk and c1w/c2w/c3w/c6w refit TabPFN weekly; the other models are refit weekly too. Paper results.\n\n"]
    for kind, title, fn in (("total", "Over/under", "by_week_2026_totals_chart.png"), ("spread", "Point spread", "by_week_2026_spreads_chart.png")):
        S = R[R.kind == kind]
        cols = weeks + ["all"]
        M = np.full((len(MODELS), len(cols)), np.nan); T = [[""] * len(cols) for _ in MODELS]
        for i, m in enumerate(MODELS):
            for j, w in enumerate(cols):
                z = S[(S.model == m) & (S.week.astype(str) == str(w))]
                if z.empty: T[i][j] = "-"; continue
                z = z.iloc[0]; M[i, j] = z.units / (3 if w == "all" else 1) if False else z.units
                T[i][j] = f"{z.w}-{z.l}\n{z.units:+.1f}"
        md.append(f"## {title}\n\n| model | " + " | ".join(f"wk {w}" for w in weeks) + " | all |\n|" + "---|" * (len(cols) + 1) + "\n")
        for i, m in enumerate(MODELS):
            md.append(f"| {m} | " + " | ".join(t.replace("\n", " ") for t in T[i]) + " |\n")
        md.append("\n")
        fig, ax = plt.subplots(figsize=(15, 0.62 * len(MODELS) + 2.2))
        Mw = M.copy(); Mw[:, -1] = np.nan  # color only the weekly cells
        ax.imshow(np.ma.masked_invalid(Mw), cmap="RdYlGn", norm=TwoSlopeNorm(0, -6, 6), aspect="auto")
        ax.imshow(np.ma.masked_invalid(np.where(np.isnan(M), np.nan, np.nan)), cmap="Greys")
        tot = np.array([[np.nan] * len(cols)] * len(MODELS)); tot[:, -1] = M[:, -1]
        ax.imshow(np.ma.masked_invalid(tot), cmap="RdYlGn", norm=TwoSlopeNorm(0, -30, 30), aspect="auto")
        for i in range(len(MODELS)):
            for j in range(len(cols)): ax.text(j, i, T[i][j], ha="center", va="center", fontsize=8.5, color="#222" if T[i][j] != "-" else "#aaa")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([f"Wk {w}\n({games_per_week[w]} gm)" if w != "all" else "Weeks\n1-13" for w in cols], fontsize=8.5); ax.xaxis.tick_top()
        ax.set_yticks(range(len(MODELS))); ax.set_yticklabels(MODELS, fontsize=9.5)
        ax.axvline(len(cols) - 1.5, color="white", lw=4)
        for k in (7.5, 9.5): ax.axhline(k, color="white", lw=2)
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_title(f"{title}, 2026 week by week: wins-losses and units (green = profit, red = loss)", fontsize=12, loc="left", pad=40)
        fig.text(0.01, 0.005, "1 unit per bet at nflverse closing prices; break-even about 52.4% wins. Weeks have 13-16 games, so single weeks are mostly luck. Paper results.", fontsize=8, color="#555")
        plt.tight_layout(rect=(0, 0.02, 1, 1)); plt.savefig(OUTD / fn, dpi=130); plt.close()
    (ROOT / "docs/results/by_week_2026.md").write_text("".join(md))
    print(R[R.week.astype(str) == "all"][["model", "kind", "w", "l", "units"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
