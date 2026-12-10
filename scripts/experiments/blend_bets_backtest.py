"""Bet-level backtest of the totals/spread blend vs ridge_v3 on 2021-2024 (research only, 2026-12-10).

Descriptive, requested by Will after experiment 20261209-totals-models-01. Uses the OOF predictions from
totals_models_compare.py (needs `run` for xgb_v3 first) and nflverse closing lines/prices (benchmark only,
capture time unknown). Rule: bet the model's side of the closing total / spread when the model differs from
the line by at least `thr` points; flat 1 unit at the quoted price (fallback -110); pushes return the stake.
2025 holdout is never read. Clusters for the bootstrap are season-weeks.

    python scripts/experiments/blend_bets_backtest.py   # -> docs/results/blend_bets_backtest.md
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
from nfl_market.holdout import is_holdout

SEASONS = (2021, 2024)
MODELS = ["ridge_v3", "xgb_v3", "blend_rx3", "blend_rx2", "xgb_v2", "elo_v1"]
THRS = [0.0, 1.0, 2.0, 3.0]
OUT = ROOT / "docs" / "results" / "blend_bets_backtest.md"


def payout(price: np.ndarray) -> np.ndarray:
    """Profit on a 1-unit winning bet at an American price (NaN -> -110)."""
    p = np.where(np.isnan(price), -110.0, price)
    return np.where(p > 0, p / 100.0, 100.0 / -p)


def build() -> pd.DataFrame:
    preds = tc.load_all()
    games = load_games()
    games = games[games.season <= 2024]
    raw = _read_raw(None)[["game_id", "spread_line", "total_line", "home_spread_odds", "away_spread_odds",
                           "over_odds", "under_odds"]]
    d = preds[preds.model_id.isin(MODELS)].merge(games[["game_id", "home_score", "away_score"]], on="game_id") \
        .merge(raw, on="game_id")
    d = d[(d.season >= SEASONS[0]) & (d.season <= SEASONS[1])]
    assert not is_holdout(d["game_id"]).any()
    d = d.dropna(subset=["home_score", "spread_line", "total_line"])
    d["margin"] = d.home_score - d.away_score
    d["total"] = d.home_score + d.away_score
    return d


def bets(d: pd.DataFrame, kind: str, thr: float) -> pd.DataFrame:
    """One row per placed bet: profit (units), won flag, push flag."""
    if kind == "total":
        edge = d.pred_total - d.total_line
        res = np.sign(d.total - d.total_line)  # +1 over
        side = np.sign(edge)
        price = np.where(side > 0, d.over_odds, d.under_odds).astype(float)
        out = side * res
    else:  # spread: home covers if margin > -spread_line... nflverse spread_line is home-perspective, margin - line
        edge = d.pred_margin - d.spread_line
        res = np.sign(d.margin - d.spread_line)
        side = np.sign(edge)
        price = np.where(side > 0, d.home_spread_odds, d.away_spread_odds).astype(float)
        out = side * res
    m = (edge.abs() >= max(thr, 1e-9)).to_numpy() & (side != 0)
    profit = np.where(out > 0, payout(price), np.where(out < 0, -1.0, 0.0))
    b = d.loc[m, ["game_id", "season", "week", "model_id"]].copy()
    b["profit"], b["won"], b["push"] = profit[m], (out[m] > 0), (out[m] == 0)
    return b


def boot_roi(b: pd.DataFrame, B=2000, seed=0):
    cl = (b.season.astype(str) + "-" + b.week.astype(str)).to_numpy()
    g = pd.DataFrame({"cl": cl, "p": b.profit.to_numpy(), "n": 1}).groupby("cl").agg(p=("p", "sum"), n=("n", "sum"))
    s, n = g.p.to_numpy(), g.n.to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), (B, len(s)))
    r = s[idx].sum(1) / n[idx].sum(1)
    return np.percentile(r, [2.5, 97.5])


def main() -> None:
    d = build()
    rows = []
    for kind in ("total", "spread"):
        for m in MODELS:
            dm = d[d.model_id == m]
            for thr in THRS:
                b = bets(dm, kind, thr)
                dec = b[~b.push]
                lo, hi = boot_roi(b) if len(b) > 20 else (np.nan, np.nan)
                rows.append(dict(market=kind, model=m, min_edge=thr, bets=len(b), record=f"{int(b.won.sum())}-{int((~b.won & ~b.push).sum())}-{int(b.push.sum())}",
                                 win_pct=100 * dec.won.mean(), units=b.profit.sum(), roi_pct=100 * b.profit.mean(),
                                 roi_lo=100 * lo, roi_hi=100 * hi))
    T = pd.DataFrame(rows)
    T.to_csv(ROOT / "data" / "processed" / "blend_bets_backtest.csv", index=False)
    # per-season totals ROI for ridge_v3 vs blend at edge >= 1
    per = []
    for m in ("ridge_v3", "blend_rx3"):
        b = bets(d[d.model_id == m], "total", 1.0)
        for s, g in b.groupby("season"):
            per.append(dict(model=m, season=int(s), bets=len(g), units=g.profit.sum(), roi_pct=100 * g.profit.mean()))
    P = pd.DataFrame(per)
    print(T.round(2).to_string(index=False))
    print(P.round(2).to_string(index=False))
    # quick MAE vs line on same sample
    for m in MODELS:
        x = d[d.model_id == m]
        print(m, "total MAE", round((x.pred_total - x.total).abs().mean(), 3), "n", len(x))
    x = d[d.model_id == "ridge_v3"]
    print("line total MAE", round((x.total_line - x.total).abs().mean(), 3))
    T.to_pickle("/tmp/blend_T.pkl"); P.to_pickle("/tmp/blend_P.pkl")


if __name__ == "__main__":
    main()
