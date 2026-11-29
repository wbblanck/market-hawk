"""Shrink model predictions toward the current market line before pricing (Will approved 2026-11-29).

Backtest (``docs/results/experiments/anchor_totals_findings.md``, walk-forward 2015-2024): ridge_v3's
disagreement with the market is mostly noise, and its P(over) at the close is worse than a coin. So the price
used for edges is ``market + w * (model - market)``. The best w depends on how close the line is to kickoff:
pooled least squares gave w = 0.28 (margin) / 0.465 (total) against the opening line and 0.117 / 0.073 against
the close. ``weights`` interpolates linearly in hours to kickoff, from the closing weights at kickoff to the
opening weights at ``OPEN_HOURS`` (6 days) or more.

The market line is the median over books of the stored quotes for the game (home spread, total), from the
latest capture per book at or before the pricing time. Games without a quote keep the raw model number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

W_OPEN = {"margin": 0.28, "total": 0.465}
W_CLOSE = {"margin": 0.117, "total": 0.073}
OPEN_HOURS = 144.0


def weights(hours_to_kickoff) -> dict[str, np.ndarray]:
    """Per-target shrink weight for each game (share of the model's disagreement kept)."""
    f = np.clip(np.asarray(hours_to_kickoff, float) / OPEN_HOURS, 0.0, 1.0)
    return {t: W_CLOSE[t] + (W_OPEN[t] - W_CLOSE[t]) * f for t in W_OPEN}


def market_lines(quotes: pd.DataFrame, as_of=None) -> pd.DataFrame:
    """game_id -> mkt_margin (home expected margin = -median home spread) and mkt_total (median total)."""
    cols = ["game_id", "mkt_margin", "mkt_total"]
    if quotes is None or quotes.empty:
        return pd.DataFrame(columns=cols)
    q = quotes[quotes["line"].notna()]
    if as_of is not None and "captured_at_utc" in q:
        cap = pd.to_datetime(q["captured_at_utc"], utc=True)
        q = q[cap <= pd.Timestamp(as_of)]
    if "captured_at_utc" in q:
        q = q.sort_values("captured_at_utc").drop_duplicates(["event_id", "book", "market", "selection"], keep="last")
    sp = q[(q["market"] == "spread") & (q["selection"] == "home")].groupby("event_id")["line"].median()
    tt = q[(q["market"] == "total") & (q["selection"] == "over")].groupby("event_id")["line"].median()
    out = pd.DataFrame({"mkt_margin": -sp, "mkt_total": tt})
    out.index.name = "game_id"
    return out.reset_index()[cols]


def anchor_predictions(preds: pd.DataFrame, quotes: pd.DataFrame, as_of) -> pd.DataFrame:
    """Copy of ``preds`` with pred_margin / pred_total shrunk toward the market; raw values kept.

    Adds ``raw_pred_margin``, ``raw_pred_total``, ``mkt_margin``, ``mkt_total``, ``w_margin``, ``w_total``.
    ``preds`` needs ``game_id`` and ``kickoff_utc``.
    """
    p = preds.copy()
    m = market_lines(quotes, as_of).set_index("game_id")
    p["mkt_margin"] = p["game_id"].map(m["mkt_margin"]) if len(m) else np.nan
    p["mkt_total"] = p["game_id"].map(m["mkt_total"]) if len(m) else np.nan
    hours = (pd.to_datetime(p["kickoff_utc"], utc=True) - pd.Timestamp(as_of)).dt.total_seconds() / 3600
    w = weights(hours)
    p["w_margin"], p["w_total"] = w["margin"], w["total"]
    for t in ("margin", "total"):
        raw = p[f"pred_{t}"].astype(float)
        p[f"raw_pred_{t}"] = raw
        mk = p[f"mkt_{t}"].astype(float)
        p[f"pred_{t}"] = np.where(mk.notna(), mk + p[f"w_{t}"] * (raw - mk), raw)
    return p
