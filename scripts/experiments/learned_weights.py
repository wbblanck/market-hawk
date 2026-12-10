"""Learned blend weights vs equal weights (20261210-learned-weights-01). Research only; 2025 never read.

    python scripts/experiments/WITH_TABPFN=1 python scripts/experiments/learned_weights.py   # (default: no TabPFN) # -> docs/results/learned_weights.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

import combos_vs_line as cv
import vs_closing_line_table as vt

import os
TAB = os.environ.get("WITH_TABPFN") == "1"
OUT = ROOT / "docs" / "results" / ("learned_weights_with_tabpfn.md" if TAB else "learned_weights.md")
PARTS = ["ridge_v3", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow"] + (["tabpfn_v2"] if TAB else [])
FIRST = 2018


def fit_w(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    k = X.shape[1]
    r = minimize(lambda w: np.mean((X @ w - y) ** 2), np.ones(k) / k, method="SLSQP", bounds=[(0, 1)] * k,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return r.x


def main() -> None:
    d = vt.load()
    d = d[d.model_id.isin(PARTS)]
    P = d.pivot(index="game_id", columns="model_id", values="pred_total")[PARTS]
    M = d.pivot(index="game_id", columns="model_id", values="pred_margin")[PARTS]
    base = d.drop_duplicates("game_id").set_index("game_id")
    ok = P.dropna().index.intersection(M.dropna().index)
    P, M, base = P.loc[ok], M.loc[ok], base.loc[ok].sort_values(["season", "week"])
    P, M = P.loc[base.index], M.loc[base.index]
    y = base["total"].to_numpy(); seas = base.season.to_numpy(); wk = base.week.to_numpy()
    W = {k: np.full((len(base), len(PARTS)), np.nan) for k in ("WS", "WW", "WR")}
    log = []
    for s in range(FIRST, 2025):
        cur = seas == s
        for k, m in (("WS", seas < s), ("WR", (seas < s) & (seas >= s - 3))):
            w = fit_w(P.to_numpy()[m], y[m]); W[k][cur] = w
            log.append((k, s, 0, *w))
        for wv in np.unique(wk[cur]):
            c = cur & (wk == wv)
            m = (seas < s) | (cur & (wk < wv))
            w = fit_w(P.to_numpy()[m], y[m]); W["WW"][c] = w
            if wv in (1, 8, 17): log.append(("WW", s, int(wv), *w))
    out = []
    names = {"WS": "WS", "WW": "WW", "WR": "WR"}
    for k, w in W.items():
        t = (P.to_numpy() * w).sum(1); mg = (M.to_numpy() * w).sum(1)
        x = base.reset_index()[["game_id", "season", "week", "home_score", "away_score", "spread_line", "total_line", "home_spread_odds",
                                "away_spread_odds", "over_odds", "under_odds", "margin", "total"]].copy()
        x["pred_total"] = t; x["pred_margin"] = mg; x["model_id"] = names[k]; out.append(x)
    eq = base.reset_index()[["game_id", "season", "week", "home_score", "away_score", "spread_line", "total_line", "home_spread_odds",
                             "away_spread_odds", "over_odds", "under_odds", "margin", "total"]].copy()
    eq["pred_total"] = P.mean(axis=1).to_numpy(); eq["pred_margin"] = M.mean(axis=1).to_numpy(); eq["model_id"] = "EQ"; out.append(eq)
    keep = d[d.model_id == "ridge_v3"]
    allp = pd.concat([keep] + out, ignore_index=True)
    allp = allp[(allp.season >= FIRST)]
    rows, lm_t, lm_s = vt.block(allp)
    order = ["ridge_v3", "EQ", "WS", "WR", "WW"]
    rows = rows.set_index("model").loc[order].reset_index()
    tests = []
    for c in ("WS", "WW", "WR", "EQ"):
        for ref in ("ridge_v3", "EQ"):
            if c == ref or (c == "EQ" and ref == "EQ"): continue
            dt, c95, c99, better, ns = cv.paired(allp, c, ref, "pred_total", "total")
            dm, *_ = cv.paired(allp, c, ref, "pred_margin", "margin")
            tests.append(dict(candidate=c, vs=ref, d=dt, lo95=c95[0], hi95=c95[1], lo99=c99[0], hi99=c99[1], better=f"{better}/{ns}", dm=dm))
    T = pd.DataFrame(tests)
    L = pd.DataFrame(log, columns=["fit", "season", "week", *PARTS])
    print(rows.round(2).to_string(index=False)); print(T.round(3).to_string(index=False)); print(L.round(2).to_string(index=False))
    n = allp[allp.model_id == "ridge_v3"].game_id.nunique()
    md = ["# Learned blend weights vs equal weights\n\n",
          f"Experiment `20261210-learned-weights-01` (rule frozen in `docs/methodology/experiment_log.md` before scoring). {FIRST}-2024, {n:,} games. "
          "Weights use only earlier games. Components: " + ", ".join(PARTS) + ". WS = refit each season on all earlier seasons; "
          "WR = refit each season on the previous 3 seasons; WW = refit before every week on every earlier game; EQ = equal weights. "
          "Bet = side of the nflverse closing total or spread, 1 unit; 52.4% breaks even. Components were chosen because they scored well, so all rows are optimistic.\n\n",
          vt.md(rows, lm_t, lm_s),
          "\n## Paired difference in total miss (candidate minus reference; negative = candidate closer)\n\n",
          "| candidate | reference | diff | 95% range | 99% range | seasons better | margin diff |\n|---|---|---|---|---|---|---|\n"]
    for _, r in T.iterrows():
        md.append(f"| {r.candidate} | {r.vs} | {r.d:+.3f} | {r.lo95:+.3f} to {r.hi95:+.3f} | {r.lo99:+.3f} to {r.hi99:+.3f} | {r.better} | {r.dm:+.3f} |\n")
    md.append("\n## Weights over time (ridge_v3, xgb_v3, xgb_v3_huber, xgb_v3_shallow)\n\n| fit | season | week | " + " | ".join(PARTS) + " |\n|---|---|---|---|---|---|---|\n")
    for _, r in L.iterrows():
        md.append(f"| {r.fit} | {r.season} | {r.week or ''} | " + " | ".join(f"{r[p]:.2f}" for p in PARTS) + " |\n")
    OUT.write_text("".join(md))


if __name__ == "__main__":
    main()
