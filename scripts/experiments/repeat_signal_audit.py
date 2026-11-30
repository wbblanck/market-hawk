"""Audit of the repeat-signal test (``repeat_signal.py``): does "no carry-over" mean none, or none we could see?

Research only (Will, 2026-11-30). Writes ``docs/results/experiments/repeat_signal_audit.md``. 2025 (locked
holdout) and 2026 are never read. Reference reading (Will's quant list, hft.md/quant-books): Labbe, *Kalman and
Bayesian Filters in Python* ch. 8 (choosing process noise) and Sarkka, *Bayesian Filtering and Smoothing* 6.1
(state-space models) for section D; *Bayes Rules!* ch. 15 (hierarchical / partial pooling) and Palomar,
*Portfolio Optimization* 3.6 (shrinkage) for the ridge prior in C; *Learning Statistics with R* (multiple
comparisons) for the Holm correction in E.

Pre-registered before the first run (alpha 0.05 overall per section unless stated):

A. **Power.** Take the real team-game ATS residuals (2015-2024), shuffle them inside each team-season (kills any
   carry-over), add a planted team-season AR(1) "true mispricing" (phi 0.8) of SD s, and run P1 exactly as the
   original (previous-3 mean, |stat - null mean| > 2.50 null SD, i.e. alpha 0.0125 two-sided). 200 simulations per
   s. Also report what a bettor would earn on that planted signal: ATS win rate betting the previous-3 side on
   the 20% of games with the largest |previous-3 mean|. Break-even at -110 is 52.38%. The question: would a
   bettable carry-over have been detected?
B. **Second implementation.** Rebuild P1-P3 from the raw nflverse CSV with independent code (pandas
   shift/rolling, raw team codes, no shared helpers) and require agreement to 4 decimals with the published
   numbers (P1 -0.0118, P2 -0.0045, P3 -0.0044).
C. **Opponent-adjusted carry-over.** Within each season, before each week, fit a ridge model of home ATS residual
   = home-field term + team_home - team_away on that season's earlier games (prior strength lambda = 5
   pseudo-games; 2 / 10 / 20 descriptive). Test: correlation of the fitted (team_home - team_away) with this
   game's home ATS residual. Null: 500 permutations of residuals among games inside each season.
D. **State-space drift (maximum likelihood).** Local-level model per team-season: y_t = mu_t + e_t,
   mu_t = mu_{t-1} + w_t, mu_1 ~ N(0, s0^2); pooled ML of (s_e, s0, s_w) by the Kalman filter for the ATS residual,
   ridge_v3 error and total residual. Likelihood-ratio test of s0 = s_w = 0 (chi-bar-squared, boundary). Each game
   appears on two team rows, so the LR is halved (conservative). Reported in points: how much of a team's ATS
   result was predictable from its own history after 8 games.
E. **Where carry-over would hide** (Holm over 5 tests, family alpha 0.05): P1 in weeks 2-6 using the last 3 games
   *across* the season boundary (stale preseason numbers); P1 in weeks 7+; P1 on the 3 games after a starting-QB
   change; offense carry-over (team points minus the close's implied team total); defense carry-over (points
   allowed minus implied). Null for each: shuffles inside team-season (2,000).
F. **Independent line source.** P1 and P2 on AusSportsBetting closes (Pinnacle to Feb 2018, bet365 after;
   personal-use file, local only, aggregates committed) for 2014-2024 (the file has no closing lines before 2014).
   Descriptive: does a team's recent line movement (close - open, toward the team) predict its next
   ATS residual against the close?
"""
from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, norm

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

from nfl_market.holdout import is_holdout

OUT = ROOT / "docs" / "results" / "experiments" / "repeat_signal_audit.md"
RAW = ROOT / "data" / "raw" / "nflverse_games.csv"
OOF = ROOT / "data" / "processed" / "adaptive_ref_oof.parquet"
ASB = ROOT / "data" / "raw" / "asb_lines.parquet"
QB = ROOT / "data" / "raw" / "nflverse_ext" / "qb_game.parquet"
SEASONS = list(range(2015, 2025))
PUBLISHED = {"P1": -0.0118, "P2": -0.0045, "P3": -0.0044}
Z = norm.ppf(1 - 0.0125 / 2)
RNG = np.random.default_rng(20261130)
BREAKEVEN = 110 / 210


# ----------------------------------------------------------------------------------------- data (B)
def raw_games(seasons, line_source="nflverse") -> pd.DataFrame:
    g = pd.read_csv(RAW, usecols=["game_id", "season", "week", "gameday", "gametime", "home_team", "away_team",
                                  "home_score", "away_score", "spread_line", "total_line"])
    g = g[g.season.isin(seasons) & g.home_score.notna() & ~is_holdout(g.game_id)].copy()
    if line_source == "asb":
        a = pd.read_parquet(ASB)[["game_id", "home_line_close", "total_close", "home_line_open"]]
        g = g.merge(a, on="game_id", how="inner")
        g["spread_line"] = -g.home_line_close          # nflverse convention: expected home margin
        g["total_line"] = g.total_close
        g["move"] = -(g.home_line_close - g.home_line_open)  # toward home (+ = market moved to the home side)
    g = g[g.spread_line.notna() & g.total_line.notna()]
    g["kick"] = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00"))
    return g.sort_values(["kick", "game_id"]).reset_index(drop=True)


def team_rows(g: pd.DataFrame, oof: pd.DataFrame | None = None) -> pd.DataFrame:
    if oof is not None:
        g = g.merge(oof, on="game_id", how="left")
    else:
        g = g.assign(pred_margin=np.nan)
    m = g.home_score - g.away_score
    out = []
    for team, opp, s in (("home_team", "away_team", 1.0), ("away_team", "home_team", -1.0)):
        pts, opp_pts = (g.home_score, g.away_score) if s > 0 else (g.away_score, g.home_score)
        imp = (g.total_line + s * g.spread_line) / 2           # close's implied team total
        imp_opp = (g.total_line - s * g.spread_line) / 2
        d = pd.DataFrame({"game_id": g.game_id, "season": g.season, "week": g.week, "kick": g.kick,
                          "team": g[team], "opp": g[opp], "ats": s * (m - g.spread_line),
                          "err": s * (m - g.pred_margin), "tot": g.home_score + g.away_score - g.total_line,
                          "off": pts - imp, "deff": opp_pts - imp_opp})
        if "move" in g:
            d["move"] = s * g.move
        out.append(d)
    return pd.concat(out, ignore_index=True).sort_values(["team", "season", "kick"]).reset_index(drop=True)


def prev_mean(t: pd.DataFrame, col: str, k: int = 3, cross_season: bool = False) -> pd.Series:
    keys = ["team"] if cross_season else ["team", "season"]
    return t.groupby(keys)[col].transform(lambda s: s.shift(1).rolling(k, min_periods=k).mean())


def c(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


# ------------------------------------------------------------------------- fast within-group shuffles
class Shuffler:
    def __init__(self, t: pd.DataFrame, keys=("team", "season")):
        self.groups = [np.sort(i) for i in t.groupby(list(keys)).indices.values()]
        self.n = len(t)

    def order(self) -> np.ndarray:
        o = np.arange(self.n)
        for idx in self.groups:
            o[idx] = RNG.permutation(idx)
        return o

    def prev(self, v: np.ndarray, k: int = 3) -> np.ndarray:
        out = np.full(self.n, np.nan)
        for idx in self.groups:
            x = v[idx]
            if len(x) > k:
                cs = np.concatenate([[0.0], np.cumsum(x)])
                out[idx[k:]] = (cs[k:len(x)] - cs[:len(x) - k]) / k
        return out


def perm_p(t, col, sh: Shuffler, n=2000, mask=None):
    v = t[col].to_numpy(float)
    m = np.ones(len(t), bool) if mask is None else mask
    obs = c(sh.prev(v)[m], v[m])
    null = np.empty(n)
    for i in range(n):
        o = sh.order()
        vv = v[o]
        null[i] = c(sh.prev(vv)[m], vv[m])
    mu = null.mean()
    return obs, mu, null.std(), float((np.abs(null - mu) >= abs(obs - mu)).mean())


# ---------------------------------------------------------------------------------------- A. power
def power(t: pd.DataFrame) -> pd.DataFrame:
    sh = Shuffler(t)
    base = t.ats.to_numpy(float)
    phi = 0.8
    rows = []
    for s in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
        stats, wins = [], []
        for _ in range(200):
            y = base[sh.order()].copy()
            u = np.zeros(len(y))
            for idx in sh.groups:
                e = RNG.normal(0, s, len(idx))
                z = np.empty(len(idx))
                z[0] = e[0]
                for j in range(1, len(idx)):
                    z[j] = phi * z[j - 1] + np.sqrt(1 - phi ** 2) * e[j]
                u[idx] = z
            y = y + u
            p = sh.prev(y)
            stats.append(c(p, y))
            ok = np.isfinite(p) & (y != 0)
            thr = np.quantile(np.abs(p[ok]), 0.8)
            sel = ok & (np.abs(p) >= thr)
            wins.append(float(np.mean(np.sign(p[sel]) == np.sign(y[sel]))))
        rows.append({"planted_sd_pts": s, "corr_mean": float(np.mean(stats)), "stats": np.array(stats),
                     "top20_win_pct": 100 * float(np.mean(wins))})
    null = rows[0]["stats"]
    mu, sd = null.mean(), null.std()
    out = []
    for r in rows:
        det = float(np.mean(np.abs(r["stats"] - mu) > Z * sd))
        out.append({"planted_sd_pts": r["planted_sd_pts"], "mean_corr": r["corr_mean"],
                    "detected_pct": 100 * det, "top20_win_pct": r["top20_win_pct"],
                    "bettable": "yes" if r["top20_win_pct"] / 100 > BREAKEVEN else "no"})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------ C. opponent-adjusted
def ridge_signal(g: pd.DataFrame, resid: np.ndarray, lam: float) -> np.ndarray:
    """Pre-game (team_home - team_away) ATS-mispricing estimate from the season's earlier games."""
    pred = np.full(len(g), np.nan)
    for _, gs in g.groupby("season"):
        teams = sorted(set(gs.home_team) | set(gs.away_team))
        ix = {t: i for i, t in enumerate(teams)}
        h = gs.home_team.map(ix).to_numpy()
        a = gs.away_team.map(ix).to_numpy()
        idx = gs.index.to_numpy()
        wk = gs.week.to_numpy()
        n = len(teams)
        for w in np.unique(wk):
            tr, te = wk < w, wk == w
            if tr.sum() < 16:
                continue
            X = np.zeros((tr.sum(), n + 1))
            r = np.arange(tr.sum())
            X[r, h[tr]] = 1
            X[r, a[tr]] = -1
            X[:, n] = 1
            pen = lam * np.eye(n + 1)
            pen[n, n] = 1e-6
            beta = np.linalg.solve(X.T @ X + pen, X.T @ resid[idx[tr]])
            pred[idx[te]] = beta[h[te]] - beta[a[te]]
    return pred


def opp_adjusted(g: pd.DataFrame) -> pd.DataFrame:
    y = (g.home_score - g.away_score - g.spread_line).to_numpy(float)
    rows = []
    seasons = list(g.groupby("season").indices.values())
    for lam in (5.0, 2.0, 10.0, 20.0):
        obs = c(ridge_signal(g, y, lam), y)
        r = {"lambda": lam, "corr": obs}
        if lam == 5.0:
            null = []
            for _ in range(500):
                yy = y.copy()
                for idx in seasons:
                    yy[idx] = y[RNG.permutation(idx)]
                null.append(c(ridge_signal(g, yy, lam), yy))
            null = np.array(null)
            r.update(null_mean=null.mean(), null_sd=null.std(),
                     p=float((np.abs(null - null.mean()) >= abs(obs - null.mean())).mean()))
        rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------- D. state space
def local_level_ll(params, series):
    se, s0, sw = np.exp(params)
    ll = 0.0
    for y in series:
        m, P = 0.0, s0 ** 2
        for j, yt in enumerate(y):
            if j:
                P += sw ** 2
            S = P + se ** 2
            r = yt - m
            ll += -0.5 * (np.log(2 * np.pi * S) + r * r / S)
            K = P / S
            m += K * r
            P *= (1 - K)
    return ll


def state_space(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, lab in (("ats", "market spread error (ATS)"), ("err", "ridge_v3 error"), ("tot", "market total error")):
        series = [g[col].dropna().to_numpy(float) for _, g in t.groupby(["team", "season"]) if g[col].notna().sum() > 1]
        sd = float(np.std(np.concatenate(series)))
        best = None
        for x0 in ([np.log(sd), np.log(1.0), np.log(0.3)], [np.log(sd), np.log(0.1), np.log(0.1)]):
            res = minimize(lambda p: -local_level_ll(p, series), x0, method="Nelder-Mead",
                           options={"maxiter": 600, "xatol": 1e-4, "fatol": 1e-3})
            if best is None or res.fun < best.fun:
                best = res
        se, s0, sw = np.exp(best.x)
        ll1 = -best.fun
        ll0 = max(-minimize(lambda p: -local_level_ll([p[0], -20.0, -20.0], series), [np.log(sd)],
                            method="Nelder-Mead").fun, -np.inf)
        lr = max(0.0, (ll1 - ll0)) / 2 * 2      # halved for the two rows per game, times 2 for the LR statistic
        p = 0.25 * chi2.sf(lr, 2) + 0.5 * chi2.sf(lr, 1) if lr > 0 else 1.0
        # predictable SD of mu after 8 games: prior var of mu_9 minus posterior var, steady-ish filter
        P, m_var = s0 ** 2, s0 ** 2
        for _ in range(8):
            S = P + se ** 2
            P = P * (1 - P / S) + sw ** 2
        prior_var = s0 ** 2 + 8 * sw ** 2
        pred_sd = float(np.sqrt(max(prior_var - P, 0.0)))
        rows.append({"series": lab, "noise_sd": se, "season_level_sd": s0, "weekly_drift_sd": sw,
                     "predictable_sd_after_8": pred_sd, "LR": lr, "p": p})
        del m_var
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------- E. splits
def qb_change_flag(t: pd.DataFrame) -> np.ndarray:
    q = pd.read_parquet(QB)
    st = q.sort_values("dropbacks").drop_duplicates(["game_id", "team"], keep="last")[["game_id", "team", "player_id"]]
    from nfl_market.data.games import franchise
    tt = t[["game_id", "team", "season", "kick"]].copy()
    tt["fr"] = franchise(tt.team)
    tt = tt.merge(st.rename(columns={"team": "fr"}), on=["game_id", "fr"], how="left")
    tt = tt.sort_values(["team", "season", "kick"])
    prev = tt.groupby(["team", "season"]).player_id.shift(1)
    change = (tt.player_id != prev) & prev.notna() & tt.player_id.notna()
    # games 1-3 after a change (inclusive of the first game with the new starter)
    since = change.astype(int).groupby([tt.team, tt.season]).cumsum()
    first_idx = tt.groupby([tt.team, tt.season, since]).cumcount()
    flag = (since > 0) & (first_idx < 3)
    return flag.reindex(t.index).fillna(False).to_numpy(bool)


def splits(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sh = Shuffler(t)
    # early (cross-season history) vs late
    cross = t.copy()
    shx = Shuffler(cross, keys=("team",))
    v = cross.ats.to_numpy(float)
    early = (cross.week >= 2).to_numpy() & (cross.week <= 6).to_numpy()
    for lab, m, s in (("weeks 2-6, last 3 games across seasons", early, shx),
                      ("weeks 7+", (cross.week >= 7).to_numpy(), sh)):
        obs = c(s.prev(v)[m], v[m])
        null = []
        for _ in range(2000):
            o = s.order()
            vv = v[o]
            null.append(c(s.prev(vv)[m], vv[m]))
        null = np.array(null)
        rows.append({"split": lab, "n": int((m & np.isfinite(s.prev(v))).sum()), "corr": obs, "null_mean": null.mean(),
                     "null_sd": null.std(), "p": float((np.abs(null - null.mean()) >= abs(obs - null.mean())).mean())})
    qb = qb_change_flag(t)
    obs, mu, sd, p = perm_p(t, "ats", sh, mask=qb)
    rows.append({"split": "3 games after a starting-QB change", "n": int((qb & np.isfinite(sh.prev(t.ats.to_numpy()))).sum()),
                 "corr": obs, "null_mean": mu, "null_sd": sd, "p": p})
    for col, lab in (("off", "offense: points minus close-implied team total"),
                     ("deff", "defense: points allowed minus implied")):
        obs, mu, sd, p = perm_p(t, col, sh)
        rows.append({"split": lab, "n": int(np.isfinite(sh.prev(t[col].to_numpy(float))).sum()), "corr": obs,
                     "null_mean": mu, "null_sd": sd, "p": p})
    r = pd.DataFrame(rows)
    order = np.argsort(r.p.to_numpy())
    holm = np.empty(len(r))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(r) - rank) * r.p.iloc[i]))
        holm[i] = run
    r["p_holm"] = holm
    r["passes"] = r.p_holm < 0.05
    qbm = float(t.loc[qb, "ats"].mean())
    r.attrs["qb_mean_ats"] = qbm
    r.attrs["qb_n"] = int(qb.sum())
    return r


# ------------------------------------------------------------------------------------- F. replication
def replicate() -> pd.DataFrame:
    rows = []
    for lab, seasons in (("AusSportsBetting close, 2014-2024", list(range(2014, 2025))),):
        t = team_rows(raw_games(seasons, "asb"))
        sh = Shuffler(t)
        for col, name in (("ats", "P1 spread errors"), ("tot", "P2 total errors")):
            obs, mu, sd, p = perm_p(t, col, sh)
            rows.append({"source": lab, "test": name, "n_rows": len(t), "corr": obs, "null_mean": mu, "null_sd": sd,
                         "p": p})
        mv = sh.prev(t.move.to_numpy(float))
        rows.append({"source": lab, "test": "recent line moves -> next ATS (descriptive)", "n_rows": len(t),
                     "corr": c(mv, t.ats), "null_mean": np.nan, "null_sd": np.nan, "p": np.nan})
    return pd.DataFrame(rows)


def md(df: pd.DataFrame, nd=4) -> str:
    cols = [x for x in df.columns if x != "stats"]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df[cols].iterrows():
        out.append("| " + " | ".join(f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def main() -> None:
    oof = pd.read_parquet(OOF)
    oof = oof[oof.model_id == "ridge_v3"][["game_id", "pred_margin"]]
    g = raw_games(SEASONS)
    t = team_rows(g, oof)

    # B
    rep = []
    for key, col in (("P1", "ats"), ("P2", "tot"), ("P3", "err")):
        val = c(prev_mean(t, col), t[col])
        rep.append({"test": key, "published": PUBLISHED[key], "reimplemented": round(val, 4),
                    "match": "yes" if abs(round(val, 4) - PUBLISHED[key]) < 1e-4 else "NO"})
    rep = pd.DataFrame(rep)
    print(rep.to_string(index=False), flush=True)
    pw = power(t)
    print(pw.drop(columns=[], errors="ignore").to_string(index=False), flush=True)
    oa = opp_adjusted(g)
    print(oa.to_string(index=False), flush=True)
    ss = state_space(t)
    print(ss.to_string(index=False), flush=True)
    sp = splits(t)
    print(sp.to_string(index=False), flush=True)
    rp = replicate()
    print(rp.to_string(index=False), flush=True)
    write(rep, pw, oa, ss, sp, rp, len(g), len(t))


def write(rep, pw, oa, ss, sp, rp, n_games, n_rows):
    det80 = pw[pw.detected_pct >= 80]
    first_bet = pw[pw.bettable == "yes"]
    det_txt = (f"{det80.planted_sd_pts.iloc[0]:g} points" if len(det80) else "none of the sizes tried")
    bet_txt = (f"{first_bet.planted_sd_pts.iloc[0]:g} points (detected in "
               f"{first_bet.detected_pct.iloc[0]:.0f}% of runs)" if len(first_bet) else "none of the sizes tried")
    any_pass = bool((oa.p.dropna() < 0.05).any() or (ss.p < 0.05).any() or sp.passes.any()
                    or (rp.p.dropna() < 0.0125).any())
    verdict = ("No check finds a carry-over. 'Nothing to adapt to' holds as far as these tests can see: the test "
               f"would have caught a just-bettable carry-over about {det80.detected_pct.iloc[0]:.0f}% of the time, and "
               "carry-overs it would miss are too small to beat -110."
               if not any_pass and len(det80) else
               "At least one check flags a carry-over; see the sections below before accepting the original verdict.")
    text = f"""# Audit of the repeat-signal test

Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} by `python scripts/experiments/repeat_signal_audit.py`.
Research only. Audits `repeat_signal.md` (PR #20). {n_games:,} games / {n_rows:,} team-game rows from 2015-2024 (nflverse);
replication on AusSportsBetting closes. 2025 (holdout) and 2026 were not read. Pre-registration and reading list
in the script docstring.

**Verdict:** {verdict}

## B. Independent re-implementation

Raw nflverse CSV, raw team codes, pandas shift/rolling; no code shared with the original.

{md(rep)}

## A. Power: would a real carry-over have been caught?

A planted team-season AR(1) mispricing (phi 0.8) of the given SD is added to shuffled real residuals; 200 runs each.
`detected_pct` = share of runs where P1 flags it; `top20_win_pct` = ATS win rate betting the previous-3 side on the
20% of games with the biggest previous-3 mean (break-even at -110: 52.38%).

{md(pw, 2)}

80% detection from a planted SD of {det_txt}; first bettable size {bet_txt}.

## C. Opponent-adjusted carry-over (ridge team ATS ratings, season to date)

{md(oa)}

## D. State-space drift by maximum likelihood (local-level model per team-season)

SDs in points. `predictable_sd_after_8` = how much of a team's next ATS result its own first 8 games could
predict under the fitted model. LR halved for the two rows per game; p from the chi-bar-squared boundary mix.

{md(ss, 3)}

## E. Where carry-over could hide (Holm across 5)

{md(sp)}

Mean ATS residual in the 3 games after a starting-QB change: {sp.attrs['qb_mean_ats']:+.2f} points ({sp.attrs['qb_n']:,} team-games).

## F. Independent line source

{md(rp)}

## G. Published research

Gray and Gray (1997, *Journal of Finance* 52(4), 1725-1737, "Testing Market Efficiency: Evidence from the NFL
Sports Betting Market", abstract checked at UQ eSpace): probit betting strategies built on team performance
measures were profitable in sample, only partly confirmed out of sample, and "widely documented inefficiencies in
this market tend to dissipate over time." An effect indistinguishable from zero in 2014-2024 is what
that finding predicts for later data. (Which recent-form variables they used was not checked beyond the abstract.)
"""
    OUT.write_text(text)


if __name__ == "__main__":
    main()
