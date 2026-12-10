"""Top-5 new variants vs top-5 current models, 2026 weeks 1-13: W-L and ROI (descriptive, research only).

Groups are fixed from the 2015-2024 walk-forward (docs/results/model_comparison.md), not from 2026:
 totals (by total MAE)  new: blend_rx3, xgb_v3_huber, blend_rx2, xgb_v3_shallow, ridge_v3_int
                        current registered: ridge_v3, xgb_v2, ridge_v2, xgb_v1, ridge_v1
 spreads (by margin MAE) new: blend_rx2, blend_rxe3, blend_rx3, ridge_v3_int, xgb_v3_huber
                        current registered: ridge_v2, ridge_v3, xgb_v2, ridge_v1, kalman_gs_v1
Bet = the model's side of the nflverse closing total/spread, 1 unit at the nflverse price (-110 if missing), pushes refunded.
    python scripts/experiments/top5_2026_report.py   # -> docs/results/top5_2026.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import blend_bets_backtest as bb
from nfl_market.data.games import _read_raw, load_games

R2124 = len(sys.argv) > 1 and sys.argv[1] == "2021"
OUT = ROOT / "docs" / "results" / ("top5_2026_ranked_2021_24.md" if R2124 else "top5_2026.md")
G = {
    "total": {"new": ["blend_rx3", "xgb_v3_huber", "blend_rx2", "xgb_v3_shallow", "ridge_v3_int"],
              "current": ["ridge_v3", "xgb_v2", "ridge_v2", "xgb_v1", "ridge_v1"]},
    "spread": {"new": ["blend_rx2", "blend_rxe3", "blend_rx3", "ridge_v3_int", "xgb_v3_huber"],
               "current": ["ridge_v2", "ridge_v3", "xgb_v2", "ridge_v1", "kalman_gs_v1"]},
}
if R2124:  # sets re-ranked on 2021-2024 only (total MAE / margin MAE), same pools: new = today's variants, current = registered models
    G = {"total": {"new": ["xgb_v3_huber", "blend_rx3", "ridge_v3_int", "xgb_v3", "xgb_v3_shallow"],
                   "current": ["ridge_v3", "ridge_v2", "xgb_v2", "xgb_v1", "ridge_v1"]},
         "spread": {"new": ["xgb_v3_shallow", "blend_rx3", "blend_rx2", "xgb_v3_huber", "xgb_v3"],
                    "current": ["ridge_v2", "xgb_v2", "ridge_v3", "ridge_v1", "xgb_v1"]}}
BL = {"blend_rx3": ("ridge_v3", "xgb_v3"), "blend_rx2": ("ridge_v3", "xgb_v2"), "blend_rxe3": ("ridge_v3", "xgb_v3", "elo_v1")}


def main() -> None:
    p = pd.concat([pd.read_parquet(ROOT / "data/processed/blend_2026_backfill.parquet"),
                   pd.read_parquet(ROOT / "data/processed/top5_2026.parquet")], ignore_index=True)
    p = p.drop_duplicates(["game_id", "model_id"])
    g = load_games(); g = g[(g.season == 2026) & g.home_score.notna()][["game_id", "home_score", "away_score"]]
    raw = _read_raw(None)[["game_id", "spread_line", "total_line", "home_spread_odds", "away_spread_odds", "over_odds", "under_odds"]]
    base = g.merge(raw, on="game_id").dropna(subset=["spread_line", "total_line"])
    base["margin"] = base.home_score - base.away_score; base["total"] = base.home_score + base.away_score
    base["season"] = 2026; base["week"] = base.game_id.str.slice(5, 7).astype(int)
    W = {k: p[p.model_id == k].set_index("game_id")[["pred_total", "pred_margin"]] for k in p.model_id.unique()}
    for k, parts in BL.items():
        W[k] = sum(W[x] for x in parts) / len(parts)
    rows = []; games_n = {}
    for kind, grp in G.items():
        for which, names in grp.items():
            for m in names:
                x = base.set_index("game_id").join(W[m], how="inner").dropna(subset=["pred_total" if kind == "total" else "pred_margin"]).reset_index()
                x["model_id"] = m; games_n[(kind, m)] = len(x)
                b = bb.bets(x, kind, 0.0); lo, hi = bb.boot_roi(b, B=4000)
                w, l, pu = int((b.won).sum()), int((~b.won & ~b.push).sum()), int(b.push.sum())
                rows.append(dict(kind=kind, group=which, model=m, games=len(x), w=w, l=l, p=pu, win=100 * w / max(w + l, 1),
                                 units=b.profit.sum(), roi=100 * b.profit.mean(), lo=100 * lo, hi=100 * hi))
    R = pd.DataFrame(rows); print(R.round(2).to_string(index=False))
    n = base.game_id.nunique(); wk = (int(base.week.min()), int(base.week.max()))
    md = ["# Top 5 new variants vs top 5 current models, 2026 so far\n\n",
          f"Descriptive, research only (2026-12-10, requested by Will). {n} finished 2026 games, weeks {wk[0]}-{wk[1]}. Groups were fixed from the " + ("2021-2024" if R2124 else "2015-2024") + " "
          "walk-forward ranking (not from 2026). Walk-forward by week through 2026, forecast weather for the weather models. "
          "Bet = the model's side of the nflverse closing total or spread, 1 unit at the nflverse price, pushes refunded; break-even win rate about 52.4%. "
          "ROI range = 95% bootstrap over weeks. Paper results at nflverse lines (capture time unknown).\n\n"]
    for kind, title in (("total", "Over/under"), ("spread", "Point spread")):
        md.append(f"## {title}\n\n| group | model | games | W-L-P | win % | units | ROI | 95% range |\n|---|---|---|---|---|---|---|---|\n")
        for _, r in R[R.kind == kind].iterrows():
            md.append(f"| {r.group} | {r.model} | {r.games} | {r.w}-{r.l}-{r.p} | {r.win:.1f} | {r.units:+.2f} | {r.roi:+.1f}% | {r.lo:+.1f} to {r.hi:+.1f} |\n")
        for which in ("new", "current"):
            s = R[(R.kind == kind) & (R.group == which)]
            md.append(f"\nAverage of the {which} five: win {s.win.mean():.1f}%, ROI {s.roi.mean():+.1f}%.\n")
        md.append("\n")
    OUT.write_text("".join(md)); R.to_csv(ROOT / "data/processed" / ("top5_2026_summary_2021.csv" if R2124 else "top5_2026_summary.csv"), index=False)


if __name__ == "__main__":
    main()
