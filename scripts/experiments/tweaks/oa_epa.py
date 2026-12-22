"""Opponent-adjusted EPA ratings, as-of each (season, week) origin (research only).

For the games whose label time is before a week's first prediction time, fit by weighted ridge
    epa_per_play(offence t vs defence o in game g) = mu + off_t + def_o + h*home(t) ,
weights = plays * 0.5 ** (age_weeks / HALF_LIFE); age counted in schedule weeks with a 2-week gap per offseason.
Ridge penalty LAM (in play-weight units) shrinks team effects to 0. off_t is the team's opponent-adjusted EPA/play
generated, def_o the opponent-adjusted EPA/play allowed (positive = worse defence). Fit twice: all plays, pass plays.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from nfl_market.data.games import franchise

def build_obs(d: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """One row per (game, offence) with the opponent, home flag, plays, epa and the game's label time."""
    g = d[["game_id", "season", "week", "home_team", "away_team", "neutral", "label_available_at_utc"]].copy()
    g["hf"] = franchise(g.home_team).astype(str); g["af"] = franchise(g.away_team).astype(str)
    p = panel.copy(); p["fr"] = franchise(p.team).astype(str)
    out = []
    for side, opp in (("hf", "af"), ("af", "hf")):
        x = g.merge(p[["game_id", "fr", "plays_off", "epa_off", "pass_plays_off", "pass_epa_off"]],
                    left_on=["game_id", side], right_on=["game_id", "fr"], how="inner")
        x["off"] = x[side]; x["dfn"] = x[opp]; x["home"] = 1.0 if side == "hf" else 0.0
        x.loc[x.neutral == 1, "home"] = 0.5
        out.append(x)
    o = pd.concat(out, ignore_index=True)
    o["tidx"] = o.season * 20 + o.week
    return o

def fit_week(o_tr, teams, tnow, half_life, lam, plays_col, epa_col):
    ti = {t: i for i, t in enumerate(teams)}; n = len(teams)
    y = (o_tr[epa_col] / o_tr[plays_col].clip(lower=1)).to_numpy()
    w = o_tr[plays_col].to_numpy(float) * 0.5 ** ((tnow - o_tr.tidx.to_numpy()) / half_life)
    ok = (o_tr[plays_col] > 0).to_numpy()
    y, w = y[ok], w[ok]
    oi = o_tr.off.map(ti).to_numpy()[ok]; di = o_tr.dfn.map(ti).to_numpy()[ok]; hm = o_tr.home.to_numpy()[ok]
    m = len(y)
    X = np.zeros((m, 2 * n + 2)); r = np.arange(m)
    X[r, oi] = 1; X[r, n + di] = 1; X[:, 2 * n] = hm; X[:, 2 * n + 1] = 1
    pen = np.full(2 * n + 2, lam); pen[2 * n:] = 1e-6
    A = X.T @ (X * w[:, None]) + np.diag(pen)
    b = X.T @ (w * y)
    beta = np.linalg.solve(A, b)
    return beta[:n], beta[n:2 * n], beta[2 * n], beta[2 * n + 1]

def build(d, panel, half_life=16.0, lam=2000.0, window_seasons=4):
    o = build_obs(d, panel)
    teams = sorted(set(o.off) | set(o.dfn))
    cols = {}
    rows = []
    for (S, W), grp in d.groupby(["season", "week"]):
        cutoff = grp["T"].min()
        tr = o[(o.label_available_at_utc < cutoff) & (o.season >= S - window_seasons)]
        if len(tr) < 400:
            continue
        tnow = S * 20 + W
        res = {}
        for tag, pc, ec in (("all", "plays_off", "epa_off"), ("pass", "pass_plays_off", "pass_epa_off")):
            off, dfn, h, mu = fit_week(tr, teams, tnow, half_life, lam, pc, ec)
            res[tag] = (dict(zip(teams, off)), dict(zip(teams, dfn)), h)
        for _, r in grp.iterrows():
            hf, af = franchise(pd.Series([r.home_team])).iloc[0], franchise(pd.Series([r.away_team])).iloc[0]
            row = {"game_id": r.game_id}
            for tag in ("all", "pass"):
                off, dfn, h = res[tag]
                row[f"oa_{tag}_h_off"] = off.get(hf, 0.0); row[f"oa_{tag}_h_def"] = dfn.get(hf, 0.0)
                row[f"oa_{tag}_a_off"] = off.get(af, 0.0); row[f"oa_{tag}_a_def"] = dfn.get(af, 0.0)
            rows.append(row)
    return pd.DataFrame(rows)
