"""Analysis A: reliability and drift by statistic family (2011-2024 regular seasons, descriptive).

For each family: split-half reliability, season-to-season correlation and a pooled local-level state-space fit
(true talent follows a random walk across games, observed with noise), by maximum likelihood.

    python scripts/experiments/form/reliability_drift.py            # -> docs/results/experiments/form_drift.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formlib import ALL_SEASONS, OUTDIR, ROOT, safe_div, side_games  # noqa: E402

import os
N_BOOT = int(os.environ.get("N_BOOT", 500))
RNG = np.random.default_rng(20261202)

# name, side ('off' / 'def' / 'team'), kind, value fn(df) -> y, weight fn(df) -> w
FAMILIES = [
    ("epa_play", "EPA per play", "persistent", lambda d: safe_div(d.epa, d.plays), lambda d: d.plays),
    ("pass_epa", "Pass EPA per dropback", "persistent", lambda d: safe_div(d.pass_epa, d.pass_plays), lambda d: d.pass_plays),
    ("rush_epa", "Rush EPA per carry", "persistent", lambda d: safe_div(d.rush_epa, d.rush_plays), lambda d: d.rush_plays),
    ("success", "Success rate", "persistent", lambda d: safe_div(d.succ, d.plays), lambda d: d.plays),
    ("ng_epa", "EPA per play, garbage time removed", "persistent", lambda d: safe_div(d.ng_epa, d.ng_plays), lambda d: d.ng_plays),
    ("explosive", "Explosive-play rate", "persistent", lambda d: safe_div(d.expl, d.plays), lambda d: d.plays),
    ("sack", "Sack rate per dropback", "mixed", lambda d: safe_div(d.sacks, d.pass_plays), lambda d: d.pass_plays),
    ("turnover", "Turnovers per play", "luck", lambda d: safe_div(d.ints + d.fum_lost, d.plays), lambda d: d.plays),
    ("points", "Offensive points per game", "reference", lambda d: d.pts_off, lambda d: np.ones(len(d))),
]
# team-only series: (name, label, kind, value fn(sg), weight fn(sg), mask fn(sg))
TEAM_FAMILIES = [
    ("st_net", "Net special-teams kicking EPA per game", "luck", lambda d: d.kick_epa_for - d.def_kick_epa_for, None),
    ("fg_oe", "Field goals made over expected", "luck", lambda d: d.fg_made - d.fg_exp, None),
]


def local_level_nll(theta, Y, W, w0, fix_q0=False):
    """Pooled local-level model, vectorised over series. theta = (log tau, log q, log sigma)."""
    tau, q, sig = np.exp(theta[0]), (0.0 if fix_q0 else np.exp(theta[1])), np.exp(theta[2])
    S, T = Y.shape
    m = np.zeros(S)
    P = np.full(S, tau ** 2)
    nll = 0.0
    for t in range(T):
        y, w = Y[:, t], W[:, t]
        ok = ~np.isnan(y)
        if t > 0:
            P = P + q ** 2
        r = sig ** 2 * w0 / np.where(ok, w, 1.0)
        v = y - m
        F = P + r
        nll += 0.5 * np.sum(np.where(ok, np.log(2 * np.pi * F) + v ** 2 / F, 0.0))
        K = P / F
        m = np.where(ok, m + K * v, m)
        P = np.where(ok, (1 - K) * P, P)
    return nll


def fit_family(Y, W, w0, fix_q0=False, start=None):
    sd = np.nanstd(Y)
    x0 = np.array([np.log(sd * 0.5), np.log(sd * 0.05), np.log(sd)]) if start is None else start
    best = None
    for q0 in ([x0[1], x0[1] - 2.0] if not fix_q0 else [x0[1]]):
        x = np.array([x0[0], q0, x0[2]])
        r = minimize(local_level_nll, x, args=(Y, W, w0, fix_q0), method="Nelder-Mead",
                     options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 600})
        if best is None or r.fun < best.fun:
            best = r
    return best


def gain_stats(q, sig, w0=1.0):
    r = sig ** 2
    Pm = (q ** 2 + np.sqrt(q ** 4 + 4 * q ** 2 * r)) / 2 if q > 0 else 0.0
    K = Pm / (Pm + r) if q > 0 else 0.0
    if K <= 1e-9:
        return 0.0, float("inf"), float("inf")
    return K, float(np.log(0.5) / np.log(1 - K)), (2 - K) / K


def build_series(rows: pd.DataFrame, key: str, y: np.ndarray, w: np.ndarray):
    """Matrix (series x games) for REG seasons grouped by (season, key), games in kickoff order."""
    d = rows.assign(_y=y, _w=w)
    d = d[np.isfinite(d["_y"]) & (d["_w"] > 0)].sort_values(["season", key, "kickoff_utc"])
    d["_k"] = d.groupby(["season", key]).cumcount()
    ids = d.groupby(["season", key]).ngroup()
    S, T = ids.max() + 1, d["_k"].max() + 1
    Y = np.full((S, T), np.nan)
    W = np.full((S, T), np.nan)
    Y[ids, d["_k"]] = d["_y"]
    W[ids, d["_k"]] = d["_w"]
    meta = d.groupby(["season", key]).size().reset_index()[["season", key]]
    return Y, W, meta


def summarise(name, label, kind, side, Y, W, w0, boot=True, meta=None):
    # demean by season-wide (series) weighted mean already handled by caller; centre by grand mean
    mu = np.nanmean(Y)
    Yc = Y - mu
    res = fit_family(Yc, W, w0)
    th = res.x
    r0 = fit_family(Yc, W, w0, fix_q0=True, start=th)
    lr = 2 * (r0.fun - res.fun)
    p = 0.5 * chi2.sf(max(lr, 0), 1)
    tau, q, sig = np.exp(th)
    K, hl, neff = gain_stats(q, sig)
    out = {"family": name, "label": label, "kind": kind, "side": side, "n_series": int(Y.shape[0]),
           "n_obs": int(np.isfinite(Y).sum()), "tau": tau, "q": q, "sigma": sig, "gain": K, "half_life_games": hl,
           "effective_window_games": neff, "lr_stat": float(lr), "lr_p": float(p),
           "q_over_sigma": q / sig, "tau_over_sigma": tau / sig}
    # split-half reliability and season-to-season
    odd, even = Yc[:, 0::2], Yc[:, 1::2]
    wo, we = W[:, 0::2], W[:, 1::2]
    mo = np.nansum(odd * wo, 1) / np.nansum(np.where(np.isfinite(odd), wo, 0), 1)
    me = np.nansum(even * we, 1) / np.nansum(np.where(np.isfinite(even), we, 0), 1)
    ok = np.isfinite(mo) & np.isfinite(me)
    r = np.corrcoef(mo[ok], me[ok])[0, 1]
    out["split_half_r"] = float(r)
    out["split_half_sb"] = float(2 * r / (1 + r)) if r > -1 else float("nan")
    if meta is not None:
        wm = np.nansum(Yc * np.where(np.isfinite(Yc), W, 0), 1) / np.nansum(np.where(np.isfinite(Yc), W, 0), 1)
        m = meta.copy()
        m["mean"] = wm
        key = [c for c in m.columns if c not in ("season", "mean")][0]
        nxt = m.assign(season=m["season"] + 1).rename(columns={"mean": "prev"})
        j = m.merge(nxt[["season", key, "prev"]], on=["season", key])
        out["season_to_season_r"] = float(np.corrcoef(j["mean"], j["prev"])[0, 1])
    if boot:
        qs, hls = [], []
        for _ in range(N_BOOT):
            idx = RNG.integers(0, Y.shape[0], Y.shape[0])
            rb = fit_family(Yc[idx], W[idx], w0, start=th)
            qb, sb = np.exp(rb.x[1]), np.exp(rb.x[2])
            qs.append(qb / sb)
            hls.append(gain_stats(qb, sb)[1])
        qs, hls = np.array(qs), np.array(hls)
        out["q_over_sigma_ci"] = [float(np.percentile(qs, 2.5)), float(np.percentile(qs, 97.5))]
        out["half_life_ci"] = [float(np.percentile(hls, 2.5)), float(np.percentile(hls, 97.5))]
    return out


def adjust(sg, yo, wo, yp, wp, side):
    """Opponent-adjusted per-game values of the rated unit.

    ``yo, wo``: this row's own offence stat and weight; ``yp, wp``: the paired row's (opposing offence) stat and
    weight. side 'off' rates the team's offence (value yo vs the defence of opp); side 'def' rates the team's
    defence (value yp: what it allowed). Opponent quality = the opposing unit's mean over its *other* games that
    season (this game left out), centred on the season mean.
    """
    ok_o = np.isfinite(yo) & (wo > 0)
    ok_p = np.isfinite(yp) & (wp > 0)
    d = pd.DataFrame({"season": sg["season"].to_numpy(), "team": sg["team"].to_numpy(), "opp": sg["opp"].to_numpy(),
                      "yw": np.where(ok_o, yo * wo, 0.0), "w": np.where(ok_o, wo, 0.0)})
    lg = d.groupby("season")["yw"].sum() / d.groupby("season")["w"].sum()
    league = d["season"].map(lg).to_numpy()
    if side == "off":
        # opposing unit = defence of `opp`: its allowed stat = yo*wo over all rows with opp == j (this row included)
        S = d.groupby(["season", "opp"])["yw"].transform("sum").to_numpy()
        W = d.groupby(["season", "opp"])["w"].transform("sum").to_numpy()
        own_yw, own_w, y = d["yw"].to_numpy(), d["w"].to_numpy(), yo
        ok = ok_o
    else:
        # opposing unit = offence of `opp`: its offence stat over its rows (team == j); this game's row has yw == yp*wp
        S = d.groupby(["season", "team"])["yw"].transform("sum")
        W = d.groupby(["season", "team"])["w"].transform("sum")
        key = pd.MultiIndex.from_arrays([d["season"], d["opp"]])
        tot = pd.DataFrame({"S": S.to_numpy(), "W": W.to_numpy()}, index=pd.MultiIndex.from_arrays([d["season"], d["team"]])
                           ).groupby(level=[0, 1]).first()
        S, W = tot.reindex(key)["S"].to_numpy(), tot.reindex(key)["W"].to_numpy()
        own_yw, own_w, y = np.where(ok_p, yp * wp, 0.0), np.where(ok_p, wp, 0.0), yp
        ok = ok_p
    den = W - own_w
    q = np.where(den > 0, (S - own_yw) / np.where(den > 0, den, 1.0), np.nan)
    return np.where(ok, y - (q - league), np.nan), np.where(ok, (wo if side == "off" else wp), np.nan)


def main():
    sg = side_games()
    sg = sg[(sg["game_type"] == "REG") & sg["margin"].notna()].copy()
    sg = sg[sg["season"].isin(ALL_SEASONS)].reset_index(drop=True)
    own = [c[4:] for c in sg.columns if c.startswith("def_")]
    dsg = sg.drop(columns=own).rename(columns={c: c[4:] for c in sg.columns if c.startswith("def_")})   # opposing offence, plain names
    results = []
    for name, label, kind, vf, wf in FAMILIES:
        yo, wo = np.asarray(vf(sg), float), np.asarray(wf(sg), float)
        # note: dsg keeps this row's own columns for names without a def_ twin; every family column has one
        yp, wp = np.asarray(vf(dsg), float), np.asarray(wf(dsg), float)
        for side in ("off", "def"):
            adj, w = adjust(sg, yo, wo, yp, wp, side)
            Y, W, meta = build_series(sg, "team", adj, np.where(np.isfinite(adj), w, 0.0))
            w0 = float(np.nanmean(W))
            results.append(summarise(f"{name}_{side}", f"{label} ({'offence' if side == 'off' else 'defence'})",
                                     kind, side, Y, W, w0, meta=meta))
            r = results[-1]
            print(r["family"], "q/sig", round(r["q_over_sigma"], 3), "half-life", round(r["half_life_games"], 1),
                  "SB", round(r["split_half_sb"], 2), "p", round(r["lr_p"], 3), flush=True)
    for name, label, kind, vf, _ in TEAM_FAMILIES:
        y = np.asarray(vf(sg), float)
        Y, W, meta = build_series(sg, "team", y, np.ones(len(sg)))
        results.append(summarise(name, label, kind, "team", Y, W, 1.0, meta=meta))
        r = results[-1]
        print(r["family"], "q/sig", round(r["q_over_sigma"], 3), "half-life", round(r["half_life_games"], 1), flush=True)
    net = sg["epa"] - sg["def_epa"]
    c = np.polyfit(net, sg["margin"], 1)
    mr = (sg["margin"] - np.polyval(c, net)).to_numpy(float)
    Y, W, meta = build_series(sg, "team", mr, np.ones(len(sg)))
    results.append(summarise("margin_resid", "Game margin minus EPA-implied margin", "luck", "team", Y, W, 1.0, meta=meta))
    close = sg["margin"].abs().le(8)
    cw = np.where(close, (sg["margin"] > 0).astype(float), np.nan)
    Y, W, meta = build_series(sg, "team", cw, np.ones(len(sg)))
    results.append(summarise("close_win", "One-score games: win rate", "luck", "team", Y, W, 1.0, meta=meta))
    # season-to-season: correlation of team-season means across consecutive seasons
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "form_drift.json").write_text(json.dumps(results, indent=1, default=float))
    print("wrote", OUTDIR / "form_drift.json")


if __name__ == "__main__":
    main()
