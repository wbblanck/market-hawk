"""Market-history ratings (research only): team strength implied by the CLOSING LINES OF PAST GAMES.

As of each (season, week) origin, use only games whose label time is before the week's first prediction time; fit by
weighted ridge   spread_line_g = hfa + r_home - r_away   and   total_line_g = mu + t_home + t_away  (decay by schedule
weeks, half-life H; ridge penalty LAM on team effects). The current game's own line is never used. Not part of production
(the repo's rule is that the nflverse line is a benchmark, never a feature; past games' lines are the only use here)."""
from __future__ import annotations
import numpy as np, pandas as pd
from nfl_market.data.games import franchise

def build(d, half_life=16.0, lam=5.0, window_seasons=4):
    g = d[["game_id", "season", "week", "T", "home_team", "away_team", "neutral", "spread_line", "total_line",
           "label_available_at_utc"]].copy()
    g["hf"] = franchise(g.home_team).astype(str); g["af"] = franchise(g.away_team).astype(str)
    g["tidx"] = g.season * 20 + g.week
    teams = sorted(set(g.hf) | set(g.af)); ti = {t: i for i, t in enumerate(teams)}; n = len(teams)
    rows = []
    for (S, W), grp in g.groupby(["season", "week"]):
        cutoff = grp["T"].min()
        tr = g[(g.label_available_at_utc < cutoff) & (g.season >= S - window_seasons) & g.spread_line.notna() & g.total_line.notna()]
        if len(tr) < 300:
            continue
        w = 0.5 ** ((S * 20 + W - tr.tidx.to_numpy()) / half_life)
        hi = tr.hf.map(ti).to_numpy(); ai = tr.af.map(ti).to_numpy(); r = np.arange(len(tr))
        out = {}
        for tag, y, sign in (("sp", tr.spread_line.to_numpy(float), -1.0), ("tot", tr.total_line.to_numpy(float), 1.0)):
            X = np.zeros((len(tr), n + 1)); X[r, hi] = 1; X[r, ai] = sign; X[:, n] = 1
            if tag == "sp":
                X[:, n] = 1.0 - tr.neutral.to_numpy(float)   # home-field intercept, off at neutral sites
            else:
                X[:, n] = 1.0
            pen = np.full(n + 1, lam); pen[n] = 1e-6
            beta = np.linalg.solve(X.T @ (X * w[:, None]) + np.diag(pen), X.T @ (w * y))
            out[tag] = beta
        for _, rr in grp.iterrows():
            h, a = ti[rr.hf], ti[rr.af]
            rows.append({"game_id": rr.game_id, "mkt_diff": out["sp"][h] - out["sp"][a], "mkt_h": out["sp"][h],
                         "mkt_a": out["sp"][a], "mkt_tot_h": out["tot"][h], "mkt_tot_a": out["tot"][a],
                         "mkt_tot_sum": out["tot"][h] + out["tot"][a]})
    return pd.DataFrame(rows)
