"""Repeat-signal test: is there anything for an adaptive model to learn? (research only, Will 2026-11-30)

Writes ``docs/results/experiments/repeat_signal.md``. Seasons 2015-2024; 2025 (locked holdout) and 2026 are
never read. Market = nflverse closing ``spread_line`` / ``total_line`` (close-like, capture time unknown).

An adaptive model can only beat a static one if errors *carry over*: if the miss in a team's last games tells
you something about its next one. Pre-registered before the first run (Bonferroni over the 4 primary tests,
alpha 0.0125 each; permutation p-values, 2,000 shuffles):

* **P1 market spread errors persist by team.** Team-game ATS residual ``a = team margin - market's expected
  team margin``. Statistic: correlation of ``a`` with the team's mean ``a`` over its previous 3 games of the
  same season (games 4+). Null: shuffle game order within each team-season.
* **P2 market total errors persist by team.** Total residual ``t = total - closing total`` on each team-game row;
  same statistic and null as P1 (a team whose games keep going over the closing total).
* **P3 ridge_v3's misses persist by team.** ``e = team margin - ridge_v3's expected team margin`` (walk-forward
  OOF, T = kickoff - 24h); same statistic and null as P1. This is what an adaptive rating fixes. It can pass
  while P1 fails: then the model lags, but the market has already caught up, so adapting would not beat the line.
* **P4 ridge_v3's skill against the market persists week to week.** Weekly skill
  ``s_w = mean over the week's games of (model - close) x (result - close)`` for the margin (positive = the model's
  lean was right that week). Statistic: lag-1 autocorrelation of ``s_w`` within seasons. Null: shuffle weeks
  within each season. This is what a self-tuning market blend feeds on.

Descriptive (not tests): lag-1 and EWMA versions of P1-P3, and a practical check: correct the close by
``slope x (team's previous-3 mean)`` with the slope fit on earlier seasons only (2016-2024 scored) and report the
change in mean absolute error against the result. If no primary test passes, the report says so and the
adaptive build stops there.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nfl_market.data.games import load_games  # noqa: E402
from nfl_market.holdout import is_holdout  # noqa: E402
from nfl_market.models.elo import _franchises  # noqa: E402

OUT = ROOT / "docs" / "results" / "experiments" / "repeat_signal.md"
OOF = ROOT / "data" / "processed" / "adaptive_ref_oof.parquet"
SEASONS = list(range(2015, 2025))
N_PERM = 2000
ALPHA = 0.05 / 4
K = 3
RNG = np.random.default_rng(20261130)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    g = load_games()
    g = g[g.season.isin(SEASONS) & g.home_score.notna()].copy()
    assert not is_holdout(g["game_id"]).any()
    raw = pd.read_csv(ROOT / "data" / "raw" / "nflverse_games.csv", usecols=["game_id", "spread_line", "total_line"])
    g = g.merge(raw, on="game_id", how="inner")
    oof = pd.read_parquet(OOF)
    r = oof[oof.model_id == "ridge_v3"][["game_id", "pred_margin", "pred_total"]]
    g = g.merge(r, on="game_id", how="left")
    g = g[g.spread_line.notna() & g.total_line.notna()].reset_index(drop=True)
    h, a = _franchises(g)
    g["hf"], g["af"] = h.to_numpy(), a.to_numpy()
    g["margin"] = g.home_score - g.away_score
    g["total"] = g.home_score + g.away_score
    g["tot_res"] = g.total - g.total_line
    rows = []
    for side, sign in (("hf", 1.0), ("af", -1.0)):
        rows.append(pd.DataFrame({
            "game_id": g.game_id, "season": g.season, "week": g.week, "kick": g.kickoff_utc, "team": g[side],
            "ats": sign * (g.margin - g.spread_line), "model_err": sign * (g.margin - g.pred_margin),
            "tot_res": g.tot_res, "mkt": sign * g.spread_line, "result": sign * g.margin}))
    tg = pd.concat(rows, ignore_index=True).sort_values(["team", "season", "kick"]).reset_index(drop=True)
    return g, tg


def prior_mean(tg: pd.DataFrame, col: str, order: np.ndarray | None = None, k: int = K) -> np.ndarray:
    """Mean of the team's previous k values of ``col`` within the season (NaN for its first k games).

    ``order``: optional permutation of row positions within each team-season (the null).
    """
    v = tg[col].to_numpy(float)
    if order is not None:
        v = v[order]
    out = np.full(len(v), np.nan)
    for idx in GROUPS:
        x = v[idx]
        c = np.concatenate([[0.0], np.cumsum(x)])
        n = len(x)
        if n > k:
            out[idx[k:]] = (c[k:n] - c[0:n - k]) / k
    return out


def corr(x, y) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 10 else np.nan


def shuffled_order() -> np.ndarray:
    order = np.arange(N_ROWS)
    for idx in GROUPS:
        order[idx] = RNG.permutation(idx)
    return order


def perm_test(stat_fn) -> tuple[float, float, np.ndarray]:
    obs = stat_fn(None)
    null = np.array([stat_fn(shuffled_order()) for _ in range(N_PERM)])
    mu = null.mean()   # within-season shuffles are not centred on 0 (finite-season mean reversion)
    p = float((np.abs(null - mu) >= abs(obs - mu)).mean())
    return obs, p, null


def main() -> None:
    global GROUPS, N_ROWS
    g, tg = load()
    N_ROWS = len(tg)
    GROUPS = [idx.to_numpy() for _, idx in tg.groupby(["team", "season"]).groups.items()]
    GROUPS = [np.sort(i) for i in GROUPS]
    has_model = tg.model_err.notna().to_numpy()

    def team_stat(col):
        def f(order):
            v = tg[col].to_numpy(float)
            cur = v[order] if order is not None else v
            return corr(prior_mean(tg, col, order), cur)
        return f

    results = []
    for name, fn, desc in (("P1", team_stat("ats"), "market spread errors persist by team (ATS residual vs previous-3 mean)"),
                           ("P2", team_stat("tot_res"), "market total errors persist by team (total residual vs the team's previous-3 mean)"),
                           ("P3", team_stat("model_err"), "ridge_v3 misses persist by team (error vs previous-3 mean)")):
        obs, p, null = perm_test(fn)
        results.append(dict(test=name, what=desc, stat=obs, null_mean=float(null.mean()), null_sd=float(null.std()),
                            p=p, passes=p < ALPHA))
        print(name, round(obs, 4), p, flush=True)

    # P4 weekly skill persistence
    g2 = g[g.pred_margin.notna()].copy()
    g2["skill"] = (g2.pred_margin - g2.spread_line) * (g2.margin - g2.spread_line)
    wk = g2.groupby(["season", "week"]).skill.mean().reset_index().sort_values(["season", "week"])
    s_groups = [i.to_numpy() for _, i in wk.groupby("season").groups.items()]
    sv = wk.skill.to_numpy()

    def lag1(order):
        v = sv[order] if order is not None else sv
        x, y = [], []
        for idx in s_groups:
            x.extend(v[idx[:-1]])
            y.extend(v[idx[1:]])
        return corr(np.array(x), np.array(y))

    obs = lag1(None)
    null = []
    for _ in range(N_PERM):
        o = np.arange(len(sv))
        for idx in s_groups:
            o[idx] = RNG.permutation(idx)
        null.append(lag1(o))
    null = np.array(null)
    p4 = float((np.abs(null - null.mean()) >= abs(obs - null.mean())).mean())
    results.append(dict(test="P4", what="ridge_v3 weekly skill vs the close persists (lag-1 autocorrelation)",
                        stat=obs, null_mean=float(null.mean()), null_sd=float(null.std()), p=p4, passes=p4 < ALPHA))
    res = pd.DataFrame(results)
    print(res.to_string(index=False))

    # descriptive: other windows
    desc = []
    for col, lab in (("ats", "market spread error (ATS)"), ("model_err", "ridge_v3 error"), ("tot_res", "market total error (team rows)")):
        cur = tg[col].to_numpy(float)
        for k in (1, 3, 6):
            desc.append(dict(series=lab, window=f"previous {k}", corr=corr(prior_mean(tg, col, k=k), cur)))
        ew = tg.groupby(["team", "season"])[col].transform(lambda s: s.shift(1).ewm(alpha=0.3).mean()).to_numpy(float)
        desc.append(dict(series=lab, window="EWMA 0.3", corr=corr(ew, cur)))
    desc = pd.DataFrame(desc)

    # practical: correct the close by slope x previous-3 mean, slope from earlier seasons only
    tg["pm_ats"] = prior_mean(tg, "ats")
    tg["pm_err"] = prior_mean(tg, "model_err")
    prac = []
    gm = g.set_index("game_id")
    for col, lab in (("pm_ats", "close + slope x team's recent ATS residual"),):
        home = tg[tg.team.to_numpy() == gm.loc[tg.game_id, "hf"].to_numpy()].set_index("game_id")[col]
        away = tg[tg.team.to_numpy() == gm.loc[tg.game_id, "af"].to_numpy()].set_index("game_id")[col]
        d = pd.DataFrame({"x": home - away}).join(gm[["season", "spread_line", "margin"]]).dropna()
        d["y"] = d.margin - d.spread_line
        out = []
        for s in range(2016, 2025):
            tr, te = d[d.season < s], d[d.season == s]
            b = float((tr.x * tr.y).sum() / (tr.x ** 2).sum())
            adj = te.spread_line + b * te.x
            out.append(dict(season=s, n=len(te), slope=b, mae_close=(te.margin - te.spread_line).abs().mean(),
                            mae_adj=(te.margin - adj).abs().mean()))
        o = pd.DataFrame(out).astype({"season": int, "n": int})
        o["gain"] = o.mae_close - o.mae_adj
        prac.append((lab, o))
    write(res, desc, prac, len(g), len(tg))


def md(df: pd.DataFrame, nd=4) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def write(res, desc, prac, n_games, n_rows):
    passed = res[res.passes].test.tolist()
    lab, o = prac[0]
    pooled_gain = float(((o.mae_close - o.mae_adj) * o.n).sum() / o.n.sum())
    verdict = ("No primary test passes: there is no week-to-week carry-over for an adaptive model to learn, so "
               "the adaptive build stops here." if not passed else
               f"Passing: {', '.join(passed)}. See the reading below for what that allows.")
    text = f"""# Repeat-signal test: is there anything for an adaptive model to learn?

Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by `python scripts/experiments/repeat_signal.py`.
Research only. {n_games:,} games from 2015-2024 with an nflverse closing spread and total ({n_rows:,} team-game rows);
ridge_v3 = walk-forward OOF (T = kickoff - 24h). 2025 (holdout) and 2026 were not read. Pre-registered tests in the
script docstring; Bonferroni over 4 tests (alpha {ALPHA:.4f}); permutation p-values with {N_PERM:,} shuffles.

**Verdict:** {verdict}

## Primary tests

`stat` = correlation (P1-P3) or lag-1 autocorrelation (P4); `null_mean` / `null_sd` = its centre and spread under
the shuffle (shuffling inside a season is not centred on 0, so p-values are two-sided around the null mean).
Power: with these sample sizes a true correlation of about 3 x null_sd (~0.04 for P1-P3, ~0.15 for P4) would have
been detected.

{md(res)}

## Other windows (descriptive)

Correlation of each team-game value with the mean of the same team's previous k games that season.

{md(desc)}

## Practical check (descriptive)

{lab}, slope fit on earlier seasons only. `gain` = MAE of the close minus MAE of the corrected line
(positive = the correction helps). Pooled gain {pooled_gain:+.4f} points per game.

{md(o)}
"""
    OUT.write_text(text)


if __name__ == "__main__":
    main()
