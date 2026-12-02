"""Rating schemes for the recent-form study: weighted-ridge (season to date, last-N, exponential) and a
joint Kalman state-space with estimated drift. Research only; see docs/methodology/preregistration_recent_form.md.

Model for one component c in {pass EPA per dropback, rush EPA per carry}, game g, offence i against defence j:

    y_ij = mu + o_i + d_j + hs * hfa + noise,   noise variance = sigma^2 * w0 / plays_ij

``o`` is offensive quality (higher = better), ``d`` is EPA allowed above average (higher = worse defence),
``hs`` is +1 for the home offence, -1 for the away offence, 0 on neutral fields.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

from formlib import safe_div, side_games

N_TEAMS = 32
PRED_LEAD = pd.Timedelta(hours=24)


class Obs:
    """Game-level arrays for 2011-2024 (+2026) in time order, with origin (season, week) bookkeeping."""

    def __init__(self, seasons=None):
        sg = side_games()
        sg = sg[sg["margin"].notna() | (sg["season"] == 2026)]
        if seasons is not None:
            sg = sg[sg["season"].isin(seasons)]
        teams = sorted(sg["team"].unique())
        assert len(teams) == N_TEAMS, len(teams)
        self.teams = teams
        tid = {t: k for k, t in enumerate(teams)}
        self.tid = tid
        # one row per game: home side first
        h = sg[sg["home"]].drop_duplicates("game_id")      # nominal home side (neutral sites get hs = 0)
        a = sg.set_index(["game_id", "team"])
        rows = []
        for r in h.itertuples(index=False):
            rows.append((r.game_id, r.season, r.week, r.game_type, r.kickoff_utc, r.label_utc, tid[r.team], tid[r.opp],
                         0.0 if r.neutral else 1.0))
        g = pd.DataFrame(rows, columns=["game_id", "season", "week", "game_type", "kickoff", "label", "hi", "ai", "hs"])
        sg_i = sg.set_index(["game_id", "team"])
        key_h = list(zip(g["game_id"], [teams[k] for k in g["hi"]]))
        key_a = list(zip(g["game_id"], [teams[k] for k in g["ai"]]))
        H, A = sg_i.loc[key_h], sg_i.loc[key_a]
        for pre, S in (("h", H), ("a", A)):
            g[f"{pre}_pass_y"] = safe_div(S["pass_epa"], S["pass_plays"])
            g[f"{pre}_pass_w"] = S["pass_plays"].to_numpy(float)
            g[f"{pre}_rush_y"] = safe_div(S["rush_epa"], S["rush_plays"])
            g[f"{pre}_rush_w"] = S["rush_plays"].to_numpy(float)
            g[f"{pre}_epa_y"] = safe_div(S["epa"], S["plays"])
            g[f"{pre}_plays"] = S["plays"].to_numpy(float)
            g[f"{pre}_pts"] = S["pts_for"].to_numpy(float)
        g["margin"] = H["margin"].to_numpy(float)
        g = g.sort_values(["kickoff", "game_id"]).reset_index(drop=True)
        # week rank (offseason counts as zero weeks)
        wk = g[["season", "week"]].drop_duplicates().sort_values(["season", "week"]).reset_index(drop=True)
        wk["rank"] = np.arange(len(wk))
        g = g.merge(wk, on=["season", "week"], how="left")
        # origin cutoff per (season, week) = min prediction time of its games
        g["T"] = g["kickoff"] - PRED_LEAD
        cut = g.groupby("rank")["T"].min()
        g["cutoff"] = g["rank"].map(cut)
        self.g = g
        self.cut = cut
        self.nrank = len(wk)
        self.wk = wk

    def info_ok(self) -> int:
        """Games in an earlier week whose label is not before this week's cutoff (should be ~0)."""
        g = self.g
        bad = 0
        lab = g["label"]
        for rk, c in self.cut.items():
            prev = g["rank"] < rk
            bad += int(((lab[prev].isna()) | (lab[prev] >= c)).sum())
        return bad


# ---------------------------------------------------------------- weighted ridge schemes
def _design(hi, ai, hs):
    """Stacked home/away offence rows: columns o(32), d(32), hfa, mu."""
    n = len(hi)
    X = np.zeros((2 * n, 2 * N_TEAMS + 2))
    r = np.arange(n)
    X[r, hi] = 1.0
    X[r, N_TEAMS + ai] = 1.0
    X[r, 2 * N_TEAMS] = hs
    X[r, 2 * N_TEAMS + 1] = 1.0
    X[n + r, ai] = 1.0
    X[n + r, N_TEAMS + hi] = 1.0
    X[n + r, 2 * N_TEAMS] = -hs
    X[n + r, 2 * N_TEAMS + 1] = 1.0
    return X


def weighted_ratings(obs: Obs, scheme: str, param: float, omega: float, lam: float, comps=("pass", "rush"),
                     eval_seasons=None) -> pd.DataFrame:
    """Ratings at every origin; returns per-game features f_<comp> = (o_h + d_a) - (o_a + d_h) for REG games.

    scheme 's0' (season to date), 'win' (last ``param`` weeks), 'exp' (half-life ``param`` weeks). Prior-season games
    carry weight omega**k (k seasons back); history capped at 3 seasons. Weights also carry plays / mean plays.
    """
    g = obs.g
    out = []
    ranks_by_season = g.groupby("season")["rank"].apply(lambda s: sorted(s.unique())).to_dict()
    hi, ai, hs = g["hi"].to_numpy(int), g["ai"].to_numpy(int), g["hs"].to_numpy(float)
    rank, season, label = g["rank"].to_numpy(int), g["season"].to_numpy(int), g["label"]
    lab_ns = pd.to_datetime(label, utc=True).astype("int64").to_numpy() if label.notna().all() else \
        np.where(label.notna(), pd.to_datetime(label, utc=True).astype("int64").to_numpy(), np.iinfo("int64").max)
    ys = {c: np.concatenate([g[f"h_{c}_y"].to_numpy(), g[f"a_{c}_y"].to_numpy()]) for c in comps}
    ws = {c: np.concatenate([g[f"h_{c}_w"].to_numpy(), g[f"a_{c}_w"].to_numpy()]) for c in comps}
    wmean = {c: np.nanmean(ws[c]) for c in comps}
    Xall = _design(hi, ai, hs)
    n = len(g)
    cut_ns = pd.to_datetime(obs.cut, utc=True).astype("int64").to_numpy()
    seasons_all = sorted(np.unique(season))
    for rk in range(obs.nrank):
        s_o = int(obs.wk.loc[rk, "season"])
        if eval_seasons is not None and s_o not in eval_seasons:
            continue
        in_hist = (rank < rk) & (lab_ns < cut_ns[rk]) & (season >= s_o - 2)
        if in_hist.sum() < 100:
            continue
        age = (rk - rank[in_hist]).astype(float)       # schedule weeks back, >= 1
        k = (s_o - season[in_hist]).astype(float)
        if scheme == "s0":
            base = (k == 0).astype(float) + (k > 0) * 1.0
            base = np.ones_like(age)
        elif scheme == "win":
            base = (age <= param).astype(float)
        elif scheme == "exp":
            base = 0.5 ** ((age - 1.0) / param)
        else:
            raise ValueError(scheme)
        wt = base * omega ** k
        idx = np.flatnonzero(in_hist)
        rows = np.concatenate([idx, n + idx])
        X = Xall[rows]
        sel = wt > 1e-9
        res = {}
        pen = np.full(2 * N_TEAMS + 2, lam)
        pen[2 * N_TEAMS:] = 1e-6
        for c in comps:
            y = ys[c][rows]
            w = np.concatenate([wt, wt]) * ws[c][rows] / wmean[c]
            ok = np.isfinite(y) & (w > 1e-9)
            Xw = X[ok]
            A = Xw.T @ (w[ok, None] * Xw) + np.diag(pen)
            b = Xw.T @ (w[ok] * y[ok])
            res[c] = np.linalg.solve(A, b)
        wk_games = np.flatnonzero((rank == rk) & (g["game_type"].to_numpy() == "REG"))
        for gi in wk_games:
            rec = {"game_id": g["game_id"].iat[gi]}
            for c in comps:
                th = res[c]
                rec[f"f_{c}"] = (th[hi[gi]] + th[N_TEAMS + ai[gi]]) - (th[ai[gi]] + th[N_TEAMS + hi[gi]])
            out.append(rec)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- Kalman state space
@njit(cache=True)
def _kf(hi, ai, hs, yh, wh, ya, wa, season, rank, params, extra_o, extra_d, extra_r, shift_o, shift_d, snap_ranks, w0, mu0, snap_out, fixq0, snap_hist):
    """Run the joint Kalman filter; returns (-loglik, n_obs). snap_out[rank] = state before that week's games."""
    qo, qd, sig, so, sd, rho_o, rho_d, tau_o, tau_d = params
    D = 2 * N_TEAMS + 2
    m = np.zeros(D)
    P = np.zeros((D, D))
    for t in range(N_TEAMS):
        P[t, t] = tau_o ** 2
        P[N_TEAMS + t, N_TEAMS + t] = tau_d ** 2
    P[2 * N_TEAMS, 2 * N_TEAMS] = 0.03 ** 2
    P[2 * N_TEAMS + 1, 2 * N_TEAMS + 1] = 0.15 ** 2
    m[2 * N_TEAMS + 1] = mu0
    if fixq0:
        qo = 0.0
        qd = 0.0
    nll = 0.0
    nobs = 0
    n = len(hi)
    cur_season = season[0]
    cur_rank = -1
    Ph = np.zeros(D)
    for g in range(n):
        if season[g] != cur_season:
            gap = season[g] - cur_season
            if gap > 5:
                gap = 5
            cur_season = season[g]
            reps = 1 if gap <= 1 else 2
            for _ in range(reps):
                for t in range(N_TEAMS):
                    m[t] *= rho_o
                    m[N_TEAMS + t] *= rho_d
                for a in range(D):
                    fa = rho_o if a < N_TEAMS else (rho_d if a < 2 * N_TEAMS else 1.0)
                    for b in range(D):
                        fb = rho_o if b < N_TEAMS else (rho_d if b < 2 * N_TEAMS else 1.0)
                        P[a, b] *= fa * fb
                for t in range(N_TEAMS):
                    P[t, t] += so ** 2
                    P[N_TEAMS + t, N_TEAMS + t] += sd ** 2
                P[2 * N_TEAMS + 1, 2 * N_TEAMS + 1] += 0.02 ** 2
        if rank[g] != cur_rank:
            if rank[g] < snap_out.shape[0]:
                snap_out[rank[g], :] = m
            if snap_hist.shape[0] > 0 and rank[g] < snap_hist.shape[0]:
                for a in range(D):
                    snap_hist[rank[g], a] = P[a, a]
            cur_rank = rank[g]
            P[2 * N_TEAMS + 1, 2 * N_TEAMS + 1] += 0.003 ** 2
        i, j = hi[g], ai[g]
        m[i] += shift_o[g, 0]
        m[j] += shift_o[g, 1]
        m[N_TEAMS + i] += shift_d[g, 0]
        m[N_TEAMS + j] += shift_d[g, 1]
        P[i, i] += qo ** 2 + extra_o[g, 0]
        P[N_TEAMS + i, N_TEAMS + i] += qd ** 2 + extra_d[g, 0]
        P[j, j] += qo ** 2 + extra_o[g, 1]
        P[N_TEAMS + j, N_TEAMS + j] += qd ** 2 + extra_d[g, 1]
        # obs 1: home offence vs away defence ; obs 2: away offence vs home defence
        for side in range(2):
            if side == 0:
                oi, dj, sgn, y, w = i, N_TEAMS + j, hs[g], yh[g], wh[g]
            else:
                oi, dj, sgn, y, w = j, N_TEAMS + i, -hs[g], ya[g], wa[g]
            if not (y == y) or w <= 0:
                continue
            h_idx = 2 * N_TEAMS
            u_idx = 2 * N_TEAMS + 1
            pred = m[oi] + m[dj] + sgn * m[h_idx] + m[u_idx]
            # Ph = P @ H
            S = 0.0
            for a in range(D):
                Ph[a] = P[a, oi] + P[a, dj] + sgn * P[a, h_idx] + P[a, u_idx]
            S = Ph[oi] + Ph[dj] + sgn * Ph[h_idx] + Ph[u_idx] + (sig ** 2 + extra_r[g, side]) * w0 / w
            v = y - pred
            nll += 0.5 * (np.log(2 * np.pi * S) + v * v / S)
            nobs += 1
            for a in range(D):
                m[a] += Ph[a] * v / S
            for a in range(D):
                for b in range(D):
                    P[a, b] -= Ph[a] * Ph[b] / S
    return nll, nobs


class KalmanFit:
    PNAMES = ["qo", "qd", "sigma", "s_off", "s_def", "rho_o", "rho_d", "tau_o", "tau_d"]

    def __init__(self, obs: Obs, comp: str):
        self.obs, self.comp = obs, comp
        g = obs.g
        self.hi, self.ai, self.hs = g["hi"].to_numpy(np.int64), g["ai"].to_numpy(np.int64), g["hs"].to_numpy(float)
        self.yh, self.ya = g[f"h_{comp}_y"].to_numpy(float), g[f"a_{comp}_y"].to_numpy(float)
        self.wh, self.wa = np.nan_to_num(g[f"h_{comp}_w"].to_numpy(float)), np.nan_to_num(g[f"a_{comp}_w"].to_numpy(float))
        self.season, self.rank = g["season"].to_numpy(np.int64), g["rank"].to_numpy(np.int64)
        self.w0 = float(np.nanmean(np.concatenate([self.wh, self.wa])))
        self.mu0 = float(np.nanmean(np.concatenate([self.yh, self.ya])))
        self.n = len(g)
        self.zero_extra = np.zeros((self.n, 2))

    @staticmethod
    def pack(x):
        qo, qd, sig, so, sd = np.exp(x[0:5])
        rho_o, rho_d = 1 / (1 + np.exp(-x[5])), 1 / (1 + np.exp(-x[6]))
        tau_o, tau_d = np.exp(x[7]), np.exp(x[8])
        return np.array([qo, qd, sig, so, sd, rho_o, rho_d, tau_o, tau_d])

    def nll(self, x, upto_season=None, fixq0=False, extra_o=None, extra_d=None, extra_r=None, params=None, shift_o=None, shift_d=None):
        p = params if params is not None else self.pack(x)
        sel = np.ones(self.n, bool) if upto_season is None else self.season <= upto_season
        eo = self.zero_extra if extra_o is None else extra_o
        ed = self.zero_extra if extra_d is None else extra_d
        er = self.zero_extra if extra_r is None else extra_r
        so = self.zero_extra if shift_o is None else shift_o
        sd_ = self.zero_extra if shift_d is None else shift_d
        snap = np.zeros((1, 2 * N_TEAMS + 2))
        v, _ = _kf(self.hi[sel], self.ai[sel], self.hs[sel], self.yh[sel], self.wh[sel], self.ya[sel], self.wa[sel],
                   self.season[sel], self.rank[sel], p, eo[sel], ed[sel], er[sel], so[sel], sd_[sel], np.zeros(0, np.int64), self.w0, self.mu0,
                   snap, fixq0, np.zeros((0, 2 * N_TEAMS + 2)))
        return v

    def snapshots(self, params, extra_o=None, extra_d=None, extra_r=None, fixq0=False, shift_o=None, shift_d=None):
        eo = self.zero_extra if extra_o is None else extra_o
        ed = self.zero_extra if extra_d is None else extra_d
        er = self.zero_extra if extra_r is None else extra_r
        so = self.zero_extra if shift_o is None else shift_o
        sd_ = self.zero_extra if shift_d is None else shift_d
        snap = np.full((self.obs.nrank, 2 * N_TEAMS + 2), np.nan)
        hist = np.full((self.obs.nrank, 2 * N_TEAMS + 2), np.nan)
        _kf(self.hi, self.ai, self.hs, self.yh, self.wh, self.ya, self.wa, self.season, self.rank, params, eo, ed, er, so, sd_,
            np.zeros(0, np.int64), self.w0, self.mu0, snap, fixq0, hist)
        return snap

    def fit(self, upto_season=2017, fixq0=False, x0=None, maxiter=400):
        from scipy.optimize import minimize

        sd = np.nanstd(np.concatenate([self.yh, self.ya]))
        if x0 is None:
            x0 = np.array([np.log(sd * 0.05), np.log(sd * 0.05), np.log(sd), np.log(sd * 0.1), np.log(sd * 0.1),
                           0.5, 0.5, np.log(sd * 0.3), np.log(sd * 0.3)])
        r = minimize(lambda x: self.nll(x, upto_season, fixq0), x0, method="L-BFGS-B",
                     bounds=[(-12, 0)] * 5 + [(-4, 5)] * 2 + [(-6, 0)] * 2, options={"maxiter": maxiter})
        return r


def kalman_features(obs: Obs, fits: dict[str, np.ndarray], eval_seasons=None) -> pd.DataFrame:
    """Per-game features f_<comp> from Kalman snapshots (state before the game's week), REG games only."""
    g = obs.g
    out = None
    for comp, params in fits.items():
        kf = KalmanFit(obs, comp)
        snap = kf.snapshots(params)
        reg = g["game_type"].to_numpy() == "REG"
        th = snap[g["rank"].to_numpy(int)]
        hi, ai = g["hi"].to_numpy(int), g["ai"].to_numpy(int)
        r = np.arange(len(g))
        f = (th[r, hi] + th[r, N_TEAMS + ai]) - (th[r, ai] + th[r, N_TEAMS + hi])
        d = pd.DataFrame({"game_id": g["game_id"][reg], f"f_{comp}": f[reg]})
        out = d if out is None else out.merge(d, on="game_id")
    return out
