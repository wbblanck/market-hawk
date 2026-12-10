"""Every model by season, 2021-2024 and 2026 (weeks 1-13), W-L and ROI at the nflverse closing line (descriptive; 2025 never read).

    python scripts/experiments/by_year_table.py   # -> docs/results/by_year_table.md, data/processed/by_year_table.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import blend_bets_backtest as bb
import vs_closing_line_table as vt
from nfl_market.data.games import _read_raw, load_games

OUT = ROOT / "docs" / "results" / "by_year_table.md"
SEASONS = [2021, 2022, 2023, 2024, 2026]
BL = {"blend_rx3": ("ridge_v3", "xgb_v3"), "blend_rx2": ("ridge_v3", "xgb_v2"), "blend_rxe3": ("ridge_v3", "xgb_v3", "elo_v1")}
COMBOS = {"c1": ("ridge_v3", "xgb_v3", "tabpfn_v2"), "c2": ("xgb_v3", "tabpfn_v2"), "c3": ("ridge_v3", "tabpfn_v2"),
          "c4": ("xgb_v3", "xgb_v3_huber", "xgb_v3_shallow"), "c5": ("ridge_v3", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow"),
          "c6": ("ridge_v3", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow", "tabpfn_v2")}
COMBOS_W = {"c1w": ("ridge_v3", "xgb_v3", "tabpfn_v2_wk"), "c2w": ("xgb_v3", "tabpfn_v2_wk"), "c3w": ("ridge_v3", "tabpfn_v2_wk"),
            "c6w": ("ridge_v3", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow", "tabpfn_v2_wk")}
COLS = ["game_id", "season", "week", "home_score", "away_score", "spread_line", "total_line", "home_spread_odds",
        "away_spread_odds", "over_odds", "under_odds", "margin", "total"]


def main() -> None:
    d = vt.load(); d = d[(d.season >= 2021) & (d.season <= 2024)]
    old = d[["game_id", "season", "model_id", "pred_total", "pred_margin"]]
    new = pd.concat([pd.read_parquet(ROOT / "data/processed/blend_2026_backfill.parquet"),
                     pd.read_parquet(ROOT / "data/processed/top5_2026.parquet"),
                     pd.read_parquet(ROOT / "data/processed/rest_2026.parquet"),
                     pd.read_parquet(ROOT / "data/processed/tabpfn_2026.parquet")], ignore_index=True)
    new = new[new.season == 2026][["game_id", "season", "model_id", "pred_total", "pred_margin"]]
    wk = [pd.read_parquet(f)[["game_id", "season", "model_id", "pred_total", "pred_margin"]]
          for f in sorted((ROOT / "data/processed").glob("tabpfn_weekly_*.parquet"))]
    p = pd.concat([old, new] + wk, ignore_index=True).drop_duplicates(["game_id", "model_id"])
    g = load_games(); g = g[g.season.isin(SEASONS) & g.home_score.notna()][["game_id", "season", "home_score", "away_score"]]
    raw = _read_raw(None)[["game_id", "spread_line", "total_line", "home_spread_odds", "away_spread_odds", "over_odds", "under_odds"]]
    base = g.merge(raw, on="game_id").dropna(subset=["spread_line", "total_line"])
    base["margin"] = base.home_score - base.away_score; base["total"] = base.home_score + base.away_score
    base["week"] = base.game_id.str.slice(5, 7).astype(int)
    assert 2025 not in set(base.season) and 2025 not in set(p.season)
    W = {k: x.set_index("game_id")[["pred_total", "pred_margin"]] for k, x in p.groupby("model_id")}
    for k, parts in {**BL, **COMBOS, **COMBOS_W}.items():
        if all(x in W for x in parts):
            W[k] = sum(W[x] for x in parts) / len(parts)
    rows = []
    for m, wm in W.items():
        for kind in ("total", "spread"):
            col = "pred_total" if kind == "total" else "pred_margin"
            x = base.set_index("game_id").join(wm[[col]], how="inner").dropna(subset=[col]).reset_index()
            if x.empty or (kind == "total" and m in ("kalman_gs_v1",)): continue
            x["model_id"] = m
            x["pred_total"] = x.get("pred_total", np.nan); x["pred_margin"] = x.get("pred_margin", np.nan)
            b = bb.bets(x if kind == "spread" else x.assign(pred_total=x[col]), kind, 0.0)
            b = b.merge(x[["game_id"]], on="game_id")
            for s in SEASONS + ["p2124", "all"]:
                bs = b if s == "all" else (b[b.season <= 2024] if s == "p2124" else b[b.season == s])
                if bs.empty: continue
                w, l, pu = int(bs.won.sum()), int((~bs.won & ~bs.push).sum()), int(bs.push.sum())
                row = dict(model=m, kind=kind, season=s, w=w, l=l, p=pu, units=bs.profit.sum(), roi=100 * bs.profit.mean(), n=len(bs))
                if s in ("all", "p2124"):
                    lo, hi = bb.boot_roi(bs, B=2000); row.update(lo=100 * lo, hi=100 * hi)
                rows.append(row)
    R = pd.DataFrame(rows); R.to_csv(ROOT / "data/processed/by_year_table.csv", index=False)
    print(R[R.season == "all"].round(1).to_string(index=False))
    # which seasons each model covers
    ORDER = ["ridge_v3", "ridge_v3_int", "ridge_v2", "ridge_v1", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow", "xgb_v3_deep", "xgb_v2", "xgb_v1",
             "blend_rx3", "blend_rx2", "blend_rxe3", "elo_v1", "kalman_gs_v1", "bayes_od_v1", "constant_v1", "tabpfn_v2", "c1", "c2", "c3", "c4", "c5", "c6", "tabpfn_v2_wk", "c1w", "c2w", "c3w", "c6w"]
    md = ["# Every model by season, 2021-2024 and 2026\n\n",
          "Descriptive (2026-12-10, requested by Will; experiment `20261210-by-year-01`). Bet = the model's side of the nflverse closing total or spread, "
          "1 unit at the nflverse price (-110 if missing), pushes refunded, no minimum edge; break-even win rate about 52.4%. "
          "Cells show W-L and ROI. **2025 is the locked holdout and is not read, so it is skipped.** 2026 = finished games, weeks 1-13, "
          "walk-forward by week with forecast weather for weather models. '2021-24 total' pools those four seasons for every model, so models are comparable; 'All incl. 2026' adds 2026 (only for models that have 2026 predictions); 95% ranges bootstrap season-weeks. "
          "Rows with a dash have no predictions for that season (every model now has 2026 predictions; the TabPFN rows come from one fit on 2017-2024 for the whole 2026 season, not weekly refits, via scripts/experiments/tabpfn_2026_run.py). "
          "nflverse line = capture time unknown, close-like. Paper results.\n\n"]
    for kind, title in (("total", "Over/under"), ("spread", "Point spread")):
        md.append(f"## {title}\n\n| model | 2021 | 2022 | 2023 | 2024 | 2026 (wk 1-13) | 2021-24 total | 2021-24 95% range | All incl. 2026 | All incl. 2026, 95% range |\n|---|---|---|---|---|---|---|---|---|---|\n")
        for m in ORDER:
            r = R[(R.model == m) & (R.kind == kind)]
            if r.empty: continue
            cells = []
            for s in SEASONS + ["p2124"]:
                z = r[r.season == s]
                cells.append("-" if z.empty else f"{int(z.w.iloc[0])}-{int(z.l.iloc[0])} ({z.roi.iloc[0]:+.1f}%)")
            qq = r[r.season == "p2124"]; a = r[r.season == "all"].iloc[0]
            has26 = not r[r.season == 2026].empty
            cells += [f"{qq.lo.iloc[0]:+.1f} to {qq.hi.iloc[0]:+.1f}" if len(qq) else "-",
                      f"{int(a.w)}-{int(a.l)} ({a.roi:+.1f}%)" if has26 and len(qq) else "-", f"{a.lo:+.1f} to {a.hi:+.1f}" if has26 and len(qq) else "-"]
            md.append(f"| {m} | " + " | ".join(cells) + " |\n")
        md.append("\n")
    OUT.write_text("".join(md)); 


if __name__ == "__main__":
    main()
