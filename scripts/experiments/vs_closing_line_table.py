"""Every model against the nflverse closing line: average miss, side-picking and profit (research only, 2026-12-10).

One row per model, 2015-2024 (2021-2024 as a second block). "Gap to line" is the model's average miss minus the closing
line's average miss on the same games (positive = the model is further from the final score than the line).
Bet = the model's side of the closing total or spread, 1 unit at the nflverse closing price (-110 if missing), pushes
refunded. TabPFN rows come from PR 25's saved predictions (data/processed/tabpfn_*.parquet, copied from that branch);
they are fit once per season, not weekly. 2025 is never read.

    python scripts/experiments/vs_closing_line_table.py   # -> docs/results/vs_closing_line.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import blend_bets_backtest as bb
import totals_models_compare as tc
from nfl_market.data.games import _read_raw, load_games

OUT = ROOT / "docs" / "results" / "vs_closing_line.md"
TAB = [ROOT / "data" / "processed" / "tabpfn_oof_predictions.parquet", ROOT / "data" / "processed" / "tabpfn_stack_predictions.parquet"]
ONCE_A_SEASON = {"tabpfn_v2", "tabpfn_stack", "tabpfn_resid", "ridge_v3_annual"}
SKIP = {"ridge_v3_full_history"}


def load() -> pd.DataFrame:
    frames = [tc.load_all()]
    for f in TAB:
        if f.exists():
            frames.append(pd.read_parquet(f))
    p = pd.concat(frames, ignore_index=True)
    p = p[~p.model_id.isin(SKIP)].drop_duplicates(["game_id", "model_id"])
    g = load_games(); g = g[g.season <= 2024][["game_id", "home_score", "away_score"]]
    raw = _read_raw(None)[["game_id", "spread_line", "total_line", "home_spread_odds", "away_spread_odds", "over_odds", "under_odds"]]
    d = p.merge(g, on="game_id").merge(raw, on="game_id").dropna(subset=["home_score", "spread_line", "total_line"])
    d["margin"] = d.home_score - d.away_score
    d["total"] = d.home_score + d.away_score
    return d


def row(x: pd.DataFrame, kind: str, line_miss: float) -> dict:
    col, ln = ("pred_total", "total_line") if kind == "total" else ("pred_margin", "spread_line")
    y = x.total if kind == "total" else x.margin
    miss = (x[col] - y).abs().mean() if x[col].notna().any() else np.nan
    if np.isnan(miss):
        return {}
    b = bb.bets(x, kind, 0.0)
    dec = b[~b.push]
    lo, hi = bb.boot_roi(b)
    return {f"{kind}_miss": miss, f"{kind}_gap": miss - line_miss, f"{kind}_win": 100 * dec.won.mean(),
            f"{kind}_roi": 100 * b.profit.mean(), f"{kind}_lo": 100 * lo, f"{kind}_hi": 100 * hi}


def block(d: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    ref = d[d.model_id == "ridge_v3"]
    lm_t = (ref.total_line - ref.total).abs().mean()
    lm_s = (-ref.spread_line - ref.margin).abs().mean()  # spread_line is home-perspective: expected margin = spread_line
    lm_s = (ref.spread_line - ref.margin).abs().mean()
    rows = []
    for m, x in d.groupby("model_id"):
        r = {"model": m}
        r.update(row(x, "total", lm_t)); r.update(row(x, "spread", lm_s))
        rows.append(r)
    return pd.DataFrame(rows), lm_t, lm_s


def md(t: pd.DataFrame, lm_t: float, lm_s: float) -> str:
    s = (f"Closing line's average miss on these games: total {lm_t:.3f}, spread {lm_s:.3f}.\n\n"
         "| model | total miss | gap to line | side win % | profit per bet | 95% range | spread miss | gap to line | side win % | profit per bet | 95% range |\n"
         "|---|---|---|---|---|---|---|---|---|---|---|\n")
    def c(r, k, f):
        v = r.get(k)
        return "" if v is None or pd.isna(v) else f.format(v)
    for _, r in t.sort_values("total_gap").iterrows():
        tag = " *" if r["model"] in ONCE_A_SEASON else ""
        s += (f"| {r['model']}{tag} | {c(r,'total_miss','{:.3f}')} | {c(r,'total_gap','{:+.3f}')} | {c(r,'total_win','{:.1f}')} | "
              f"{c(r,'total_roi','{:+.1f}')}% | {c(r,'total_lo','{:+.1f}')} to {c(r,'total_hi','{:+.1f}')} | "
              f"{c(r,'spread_miss','{:.3f}')} | {c(r,'spread_gap','{:+.3f}')} | {c(r,'spread_win','{:.1f}')} | "
              f"{c(r,'spread_roi','{:+.1f}')}% | {c(r,'spread_lo','{:+.1f}')} to {c(r,'spread_hi','{:+.1f}')} |\n")
    return s


def main() -> None:
    d = load()
    out = ["# Every model against the closing line\n\nDescriptive, research only (2026-12-10, requested by Will). "
           "Bet = the model's side of the nflverse closing total or spread, 1 unit at the closing price, pushes refunded; "
           "profit per bet is ROI, 95% range bootstraps whole season-weeks; break-even win rate is about 52.4%. "
           "'Gap to line' is the model's average miss minus the closing line's, so a positive number means the model is "
           "further from the final score than the line is. Rows marked * are fit once per season, not weekly (TabPFN rows "
           "and the ridge control from PR 25). 2025 is not read. Script: `scripts/experiments/vs_closing_line_table.py`.\n"]
    for label, sub in (("2015-2024", d), ("2021-2024", d[d.season >= 2021])):
        t, lt, ls = block(sub)
        out.append(f"## {label}\n\n{md(t, lt, ls)}")
        print(label); print(t.round(2).to_string(index=False))
    OUT.write_text("\n".join(out))


if __name__ == "__main__":
    main()
