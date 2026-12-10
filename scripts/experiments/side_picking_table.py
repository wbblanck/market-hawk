"""Side-picking record of every model against the nflverse closing line (descriptive, research only, 2026-12-10).

For each model and game, the model's side of the closing total (over/under) and closing spread (home/away) is the
bet; win rate excludes pushes; 52.38% breaks even at -110. 2015-2024 and 2021-2024 use the step-3 walk-forward
predictions (plus the 2026-12-09 variants); 2026 uses the weekly backfill (blend_2026_backfill.py).
2025 is never read. Bootstrap clusters are season-weeks.

    python scripts/experiments/side_picking_table.py   # -> docs/results/side_picking_table.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import totals_models_compare as tc
from nfl_market.data.games import _read_raw, load_games

OUT = ROOT / "docs" / "results" / "side_picking_table.md"
BE = 100 * 110 / 210  # 52.38


def load() -> pd.DataFrame:
    p = tc.load_all()
    g = load_games()
    g = g[g.season <= 2024][["game_id", "home_score", "away_score"]]
    raw = _read_raw(None)[["game_id", "spread_line", "total_line"]]
    d = p.merge(g, on="game_id").merge(raw, on="game_id").dropna(subset=["home_score", "spread_line", "total_line"])
    d["margin"] = d.home_score - d.away_score
    d["total"] = d.home_score + d.away_score
    return d


def record(d: pd.DataFrame, kind: str, B=2000, seed=0):
    if kind == "total":
        out = np.sign(d.pred_total - d.total_line) * np.sign(d.total - d.total_line)
    else:
        out = np.sign(d.pred_margin - d.spread_line) * np.sign(d.margin - d.spread_line)
    out = out.to_numpy()
    w, l = int((out > 0).sum()), int((out < 0).sum())
    cl = (d.season.astype(str) + "-" + d.week.astype(str)).to_numpy()
    u, inv = np.unique(cl, return_inverse=True)
    sw = np.bincount(inv, weights=(out > 0)); sl = np.bincount(inv, weights=(out < 0))
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(u), (B, len(u)))
    r = 100 * sw[i].sum(1) / (sw[i].sum(1) + sl[i].sum(1))
    lo, hi = np.percentile(r, [2.5, 97.5])
    return w, l, 100 * w / (w + l), lo, hi


def table(d: pd.DataFrame, kind: str, models: list[str]) -> pd.DataFrame:
    rows = []
    for m in models:
        x = d[d.model_id == m]
        if x.empty or x["pred_total" if kind == "total" else "pred_margin"].isna().all():
            continue
        w, l, pct, lo, hi = record(x, kind)
        rows.append(dict(model=m, games=w + l, record=f"{w}-{l}", win_pct=round(pct, 1), lo=round(lo, 1), hi=round(hi, 1)))
    return pd.DataFrame(rows).sort_values("win_pct", ascending=False)


def md(t: pd.DataFrame) -> str:
    s = "| model | bets | record | win % | 95% range |\n|---|---|---|---|---|\n"
    for _, r in t.iterrows():
        s += f"| {r.model} | {r.games} | {r.record} | {r.win_pct:.1f} | {r.lo:.1f} to {r.hi:.1f} |\n"
    return s


def main() -> None:
    d = load()
    models = [m for m in d.model_id.unique() if m not in ("kalman_gs_v1",)] + ["kalman_gs_v1"]
    parts = []
    for label, sub in (("2015-2024", d), ("2021-2024", d[d.season >= 2021])):
        for kind in ("total", "spread"):
            ms = models if kind == "spread" else [m for m in models if m != "kalman_gs_v1"]
            t = table(sub, kind, ms)
            parts.append(f"## {label}: {'over/under' if kind == 'total' else 'spread'} sides\n\n{md(t)}")
            print(label, kind); print(t.to_string(index=False))
    # 2026 backfill
    b = pd.read_parquet(ROOT / "data" / "processed" / "blend_2026_backfill.parquet")
    g = load_games(); g = g[g.season == 2026][["game_id", "home_score", "away_score"]]
    raw = _read_raw(None)[["game_id", "spread_line", "total_line"]]
    w = b[["game_id", "season", "week", "model_id", "pred_total", "pred_margin"]]
    bl = w.groupby("game_id").agg(season=("season", "first"), week=("week", "first"), pred_total=("pred_total", "mean"),
                                   pred_margin=("pred_margin", "mean")).reset_index().assign(model_id="blend_rx3")
    d26 = pd.concat([w, bl]).merge(g, on="game_id").merge(raw, on="game_id")
    d26["margin"] = d26.home_score - d26.away_score; d26["total"] = d26.home_score + d26.away_score
    for kind in ("total", "spread"):
        t = table(d26, kind, ["ridge_v3", "xgb_v3", "blend_rx3"])
        parts.append(f"## 2026 weeks 1-13 backfill: {'over/under' if kind == 'total' else 'spread'} sides\n\n{md(t)}")
        print("2026", kind); print(t.to_string(index=False))
    OUT.write_text("# Side-picking record of every model against the closing line\n\n"
                   "Descriptive, research only (2026-12-10, requested by Will). The model's side of the nflverse closing total "
                   "or spread is the bet; win rate excludes pushes; 52.4% breaks even at -110. The 95% range bootstraps "
                   "whole season-weeks. 2025 is not read. Script: `scripts/experiments/side_picking_table.py`.\n\n"
                   + "\n".join(parts))


if __name__ == "__main__":
    main()
