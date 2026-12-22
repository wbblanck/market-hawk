"""Scorecard for the picks page: average miss and record against the betting line for every model (descriptive; 2025 never read).

Periods: 2021-2024 (1,139 games, every model's weekly walk-forward predictions) and 2026 weeks 1-13 (193 finished games). Average miss is
the mean absolute error of the predicted margin and total against the final score; the nflverse line is shown as a benchmark.
W-L and ROI come from by_year_table.csv (1 unit on the model's side of the nflverse closing line at the nflverse price, -110 if missing,
no minimum edge). Inputs are the same prediction files as by_year_table.py.

    python scripts/experiments/by_year_table.py && python scripts/experiments/model_scorecard.py   # -> docs/results/model_scorecard.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import vs_closing_line_table as vt
from by_year_table import BL, COMBOS, COMBOS_W
from nfl_market.data.games import _read_raw, load_games

OUT = ROOT / "docs" / "results" / "model_scorecard.csv"
TRACKED = {"ridge_v3", "ridge_v3_int", "ridge_v2", "ridge_v1", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow", "xgb_v3_deep", "xgb_v2", "xgb_v1",
           "blend_rx3", "blend_rx2", "blend_rxe3", "elo_v1", "kalman_gs_v1", "bayes_od_v1", "constant_v1", "tabpfn_v2", "tabpfn_v2_wk",
           "c1", "c2", "c3", "c4", "c5", "c6", "c1w", "c2w", "c3w", "c6w"}
PERIODS = {"p2124": lambda s: (s >= 2021) & (s <= 2024), "y2026": lambda s: s == 2026}


def main() -> None:
    d = vt.load(); d = d[(d.season >= 2021) & (d.season <= 2024)]
    old = d[["game_id", "season", "model_id", "pred_total", "pred_margin"]]
    P = ROOT / "data/processed"
    new = pd.concat([pd.read_parquet(P / f) for f in ("blend_2026_backfill.parquet", "top5_2026.parquet", "rest_2026.parquet", "tabpfn_2026.parquet")],
                    ignore_index=True)
    new = new[new.season == 2026][["game_id", "season", "model_id", "pred_total", "pred_margin"]]
    wk = [pd.read_parquet(f)[["game_id", "season", "model_id", "pred_total", "pred_margin"]] for f in sorted(P.glob("tabpfn_weekly_*.parquet"))]
    p = pd.concat([old, new] + wk, ignore_index=True).drop_duplicates(["game_id", "model_id"])
    g = load_games(); g = g[g.season.isin([2021, 2022, 2023, 2024, 2026]) & g.home_score.notna()][["game_id", "season", "home_score", "away_score"]]
    raw = _read_raw(None)[["game_id", "spread_line", "total_line"]]
    base = g.merge(raw, on="game_id").dropna(subset=["spread_line", "total_line"])
    base["margin"] = base.home_score - base.away_score; base["total"] = base.home_score + base.away_score
    assert 2025 not in set(base.season) and 2025 not in set(p.season)
    W = {k: x.set_index("game_id")[["pred_total", "pred_margin"]] for k, x in p.groupby("model_id")}
    for k, parts in {**BL, **COMBOS, **COMBOS_W}.items():
        if all(x in W for x in parts):
            W[k] = sum(W[x] for x in parts) / len(parts)
    # benchmark: the nflverse closing line as a "model"
    W["nflverse_line"] = base.set_index("game_id").assign(pred_total=lambda x: x.total_line, pred_margin=lambda x: x.spread_line)[["pred_total", "pred_margin"]]
    bt = pd.read_csv(P / "by_year_table.csv")
    W = {k: v for k, v in W.items() if k in TRACKED or k == "nflverse_line"}  # the 29 tracked models; drops PR 25's side variants
    rows = []
    for m, wm in W.items():
        x = base.set_index("game_id").join(wm, how="inner", rsuffix="_p").reset_index()
        for per, sel in PERIODS.items():
            xs = x[sel(x.season)]
            row = dict(model=m, period=per, n=len(xs))
            ok = xs.pred_margin.notna()
            row["mae_margin"] = float((xs.pred_margin[ok] - xs.margin[ok]).abs().mean()) if ok.any() else np.nan
            okt = xs.pred_total.notna() & (m != "kalman_gs_v1")
            row["mae_total"] = float((xs.pred_total[okt] - xs.total[okt]).abs().mean()) if okt.any() else np.nan
            if not xs.empty and m != "nflverse_line":
                for kind in ("spread", "total"):
                    r = bt[(bt.model == m) & (bt.kind == kind) & (bt.season.astype(str) == ("p2124" if per == "p2124" else "2026"))]
                    if len(r):
                        r = r.iloc[0]
                        row.update({f"{kind}_w": int(r.w), f"{kind}_l": int(r.l), f"{kind}_p": int(r.p), f"{kind}_roi": round(float(r.roi), 3)})
            rows.append(row)
    out = pd.DataFrame(rows)
    # rows made elsewhere (tft_v1, xgb_v3_huber_35: scripts/experiments/tweaks/tracker_rows.py) are kept as they are
    if OUT.exists():
        old_csv = pd.read_csv(OUT)
        out = pd.concat([out, old_csv[~old_csv.model.isin(set(out.model))]], ignore_index=True)
    for c in ("mae_margin", "mae_total"):
        out[c] = out[c].round(4)
    out.to_csv(OUT, index=False)
    print(out[out.model.isin(["ridge_v3", "tabpfn_v2_wk", "blend_rx3", "nflverse_line"])].to_string(index=False))
    print(out.groupby("period").n.describe()[["min", "max"]])


if __name__ == "__main__":
    main()
