"""Backtest of non-QB player availability features (exploratory, 2026-11-29).

Question (Will, 2026-11-29): the picks page says the model ignores injuries beyond the starting QB and late
lineup changes. Do missing non-QB regulars improve ridge_v3, and is there anything the line does not price?

Step-3 fold table (season walk-forward, weekly rolling origin, T = kickoff - 24h). Test seasons 2017-2024:
participation data (who played, ``data.nflverse_snaps``) starts in 2016, which only seeds the first windows.
2025 (holdout) and 2026 are never read. Features and their constants are fixed in ``features.availability``
(pre-registered before the first scored run, not tuned).

Models (all = ridge_v3 with recorded weather + extra columns; Ridge fits the per-group weights, alpha chosen on
the inner season split as usual):
* ``ridge_v3``        baseline (production default)
* ``ridge_v3_inj``    + injury-report features (Out / Doubtful before T): what the day-before price could know
* ``ridge_v3_miss``   + game-day absences (regulars who took no snap): stand-in for the inactive list ~90
                      minutes before kickoff, i.e. what a pre-kickoff re-price could know. NOT known at T.

Scoring: MAE, paired game-level bootstrap vs ridge_v3 (2000 draws), and market checks against the nflverse line
(close-like, capture time unknown; never a feature) and SBRO open/close spreads and totals (2017-2021, copied from
wbblanck/NFL_ATS into gitignored ``data/raw/external/sbro_lines.csv``):
(a) beyond the line: does (pred - line) predict (result - line)?
(b) does the close already price absences? (result - close) on home-minus-away absence by unit
(c) does the line move on them? (close - open) on the same, i.e. is there news between open and close?

    python -m nfl_market.data.nflverse_ext --last-season 2024
    python -m nfl_market.data.nflverse_depth --last-season 2024
    python -m nfl_market.data.nflverse_snaps --last-season 2024
    python scripts/experiments/availability_backtest.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nfl_market.data.games import load_games, load_nflverse_lines  # noqa: E402
from nfl_market.features.availability import (  # noqa: E402
    GROUPS,
    AvailabilityFeatures,
    columns,
)
from nfl_market.holdout import is_holdout  # noqa: E402
from nfl_market.models.ridge_model import WeatherRidge, ridge_v3  # noqa: E402
from nfl_market.models.runner import attach_outcomes, metrics_table, paired_bootstrap, run_walkforward  # noqa: E402

OUT_MD = ROOT / "docs" / "results" / "experiments" / "availability_backtest.md"
OUT_PRED = ROOT / "data" / "processed" / "availability_oof_predictions.parquet"
SBRO = ROOT / "data" / "raw" / "external" / "sbro_lines.csv"
OFF, DEF = ("ol", "wr", "te", "rb"), ("edge", "idl", "lb", "cb", "s")


class AvailRidge(WeatherRidge):
    """ridge_v3 plus availability columns for the given prefixes."""

    def __init__(self, model_id: str, prefixes: tuple[str, ...]):
        super().__init__(model_id)
        self.prefixes = prefixes
        self.features = self.features + tuple(c for p in prefixes for c in columns(p))
        self._av, self._av_ref = None, None

    def _all_features(self, hist, rows):
        base = super()._all_features(hist, rows)
        if self._av_ref is not hist:
            self._av, self._av_ref = AvailabilityFeatures(hist, prefixes=self.prefixes), hist
        return base.join(self._av.features(rows))


# ---------------------------------------------------------------- helpers
def ols(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    XtXi = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(XtXi @ (X.T * e ** 2) @ X @ XtXi))  # HC0
    return beta, se


def fmt(v, nd=3):
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else f"{v:.{nd}f}"
    return str(v)


def md(df: pd.DataFrame, nd=3) -> str:
    df = df.dropna(axis=1, how="all")
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(fmt(v, nd) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def beyond_line(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, d in df.groupby("model_id"):
        for target, pred, line, thr in (("margin", "pred_margin", "spread_line", 1.5),
                                        ("total", "pred_total", "total_line", 1.5)):
            dd = d.dropna(subset=[line])
            x = (dd[pred] - dd[line]).to_numpy()
            y = (dd[target] - dd[line]).to_numpy()
            beta, se = ols(y, x)
            sel = (np.abs(x) >= thr) & (y != 0)
            k, n = int((np.sign(x) == np.sign(y))[sel].sum()), int(sel.sum())
            rows.append({"model_id": m, "market": target, "n": len(dd), "slope": beta[1], "slope_se": se[1],
                         "t": beta[1] / se[1], "bets_(|diff|>=1.5)": n, "hit": k / n if n else np.nan,
                         "p_vs_50%": binomtest(k, n, 0.5).pvalue if n else np.nan})
    return pd.DataFrame(rows)


def unit_diffs(feat: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Home-minus-away missing snap share, offense and defense units (points the home side lacks)."""
    out = pd.DataFrame(index=feat.index)
    for unit, grp in (("off", OFF), ("def", DEF)):
        h = feat[[f"home_{prefix}_{g}" for g in grp]].sum(axis=1, min_count=1)
        a = feat[[f"away_{prefix}_{g}" for g in grp]].sum(axis=1, min_count=1)
        out[f"{prefix}_{unit}_diff"] = h - a
        out[f"{prefix}_{unit}_sum"] = h + a
    return out


def cluster_boot(y, X, blocks, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    beta = ols(y, X)[0]
    ids = pd.factorize(blocks)[0]
    idx_by = [np.flatnonzero(ids == b) for b in range(ids.max() + 1)]
    nb = len(idx_by)
    bs = []
    Xc = np.column_stack([np.ones(len(y)), X])
    for _ in range(B):
        ii = np.concatenate([idx_by[b] for b in rng.integers(0, nb, nb)])
        bs.append(np.linalg.lstsq(Xc[ii], y[ii], rcond=None)[0])
    bs = np.array(bs)
    return beta, np.quantile(bs, .025, axis=0), np.quantile(bs, .975, axis=0)


def regress_table(d: pd.DataFrame, deps: dict, xcols: list[str], B: int) -> pd.DataFrame:
    rows = []
    blocks = d["season"].astype(str) + "_" + d["week"].astype(str)
    for name, y in deps.items():
        m = np.isfinite(y)
        X = d[xcols].to_numpy(float)[m]
        beta, lo, hi = cluster_boot(y[m], X, blocks[m].to_numpy(), B)
        r = {"dependent": name, "n": int(m.sum())}
        for i, c in enumerate(xcols):
            r[c] = f"{beta[i + 1]:+.2f} [{lo[i + 1]:+.2f}, {hi[i + 1]:+.2f}]"
        rows.append(r)
    return pd.DataFrame(rows)


def sbro_lines() -> pd.DataFrame | None:
    if not SBRO.exists():
        return None
    sb = pd.read_csv(SBRO)
    sb = sb[(sb.open_status == "ok") & (sb.close_status == "ok")].copy()

    def total(raw):
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(raw))]
        big = [x for x in nums if x > 25]
        return max(big) if big else np.nan

    sb["open_total"] = sb["raw_open"].map(total)
    sb["close_total"] = sb["raw_close"].map(total)
    return sb[["game_id", "open_home_spread", "close_home_spread", "open_total", "close_total"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="2017-2024")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    a, _, b = args.seasons.partition("-")
    seasons = list(range(int(a), int(b or a) + 1))
    if max(seasons) >= 2025:
        raise SystemExit("test seasons must be <= 2024 (2025 is the locked holdout)")
    t0 = time.time()
    games = load_games()
    games = games[games.season <= max(seasons)].reset_index(drop=True)
    assert not is_holdout(games["game_id"]).any()

    models = [ridge_v3(), AvailRidge("ridge_v3_inj", ("inj",)), AvailRidge("ridge_v3_miss", ("miss",))]
    preds = run_walkforward(games, models, seasons, verbose=True)
    preds.attrs = {}
    OUT_PRED.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(OUT_PRED, index=False)

    lines = load_nflverse_lines()
    df = attach_outcomes(preds, games).merge(lines[["game_id", "spread_line", "total_line"]], on="game_id",
                                             how="left")
    pooled = metrics_table(preds, games, by=("model_id",))
    by_season = metrics_table(preds, games, by=("model_id", "season")) if "season" in preds else None
    boots = []
    for cand in ("ridge_v3_inj", "ridge_v3_miss"):
        for metric in ("abs_margin", "abs_total", "logloss_win"):
            boots.append(paired_bootstrap(preds, games, cand, "ridge_v3", metric, B=args.bootstrap))
    boots = pd.DataFrame(boots)
    bl = beyond_line(df)

    # features on test games, computed with all labelled games before each game (same as-of rule)
    test = games[games.season.isin(seasons)].copy()
    hist = games[games.season <= max(seasons)]
    feat = AvailabilityFeatures(hist, prefixes=("inj", "miss")).features(test)
    test = test.join(feat).join(unit_diffs(feat, "inj")).join(unit_diffs(feat, "miss"))
    test = test.merge(lines[["game_id", "spread_line", "total_line"]], on="game_id", how="left")
    test["margin"] = test.home_score - test.away_score
    test["total"] = test.home_score + test.away_score
    cov = {"test games": len(test), "with inj features": int(test.home_inj_ol.notna().sum()),
           "with miss features": int(test.home_miss_ol.notna().sum())}
    for g in GROUPS:
        cov[f"mean missing {g} regulars (inj, per team)"] = round(float(test[[f"home_inj_{g.lower()}",
                                                                              f"away_inj_{g.lower()}"]].stack().mean()), 3)
        cov[f"mean missing {g} regulars (miss, per team)"] = round(float(test[[f"home_miss_{g.lower()}",
                                                                               f"away_miss_{g.lower()}"]].stack().mean()), 3)

    # (b) does the close price absences? nflverse line
    mk = []
    for prefix in ("inj", "miss"):
        d = test.dropna(subset=[f"{prefix}_off_diff", "spread_line", "margin"])
        xs = [f"{prefix}_off_diff", f"{prefix}_def_diff"]
        mk.append(regress_table(d, {"spread_line (what the close prices, home pts)": d.spread_line.to_numpy(float),
                                    "margin": d.margin.to_numpy(float),
                                    "margin - spread_line (close's miss)": (d.margin - d.spread_line).to_numpy(float)},
                                xs, args.bootstrap).assign(features=prefix))
        xs = [f"{prefix}_off_sum", f"{prefix}_def_sum"]
        mk.append(regress_table(d, {"total_line": d.total_line.to_numpy(float), "total": d.total.to_numpy(float),
                                    "total - total_line": (d.total - d.total_line).to_numpy(float)},
                                xs, args.bootstrap).assign(features=prefix))
    mk = pd.concat(mk, ignore_index=True)

    # (c) SBRO open -> close
    sb = sbro_lines()
    sb_md = ["SBRO file not found; skipped."]
    e = test.merge(sb, on="game_id") if sb is not None else pd.DataFrame()
    if len(e) >= 50:
        e["spread_move_home"] = -(e.close_home_spread - e.open_home_spread)  # + = toward home
        e["total_move"] = e.close_total - e.open_total
        e["margin_vs_open"] = e.margin + e.open_home_spread   # SBRO spreads are home handicaps (-3 = home fav)
        e["margin_vs_close"] = e.margin + e.close_home_spread
        parts = []
        for prefix in ("inj", "miss"):
            d = e.dropna(subset=[f"{prefix}_off_diff"])
            parts.append(regress_table(d, {
                "spread move toward home (close - open)": d.spread_move_home.to_numpy(float),
                "margin vs open line": d.margin_vs_open.to_numpy(float),
                "margin vs close line": d.margin_vs_close.to_numpy(float)},
                [f"{prefix}_off_diff", f"{prefix}_def_diff"], args.bootstrap).assign(features=prefix))
            parts.append(regress_table(d, {
                "total move (close - open)": d.total_move.to_numpy(float),
                "total vs open": (d.total - d.open_total).to_numpy(float),
                "total vs close": (d.total - d.close_total).to_numpy(float)},
                [f"{prefix}_off_sum", f"{prefix}_def_sum"], args.bootstrap).assign(features=prefix))
        sbt = pd.concat(parts, ignore_index=True)
        sb_md = [f"{len(e)} games {int(e.season.min())}-{int(e.season.max())} with SBRO open and close.", "",
                 *[x for prefix in ("inj", "miss") for x in (f"**{prefix}**", "", md(sbt[sbt.features == prefix]), "")]]

    # learned weights: refit the candidate on everything up to 2024 for a readable coefficient table
    coef_rows = []
    for prefix in ("inj", "miss"):
        m = AvailRidge(f"ridge_v3_{prefix}", (prefix,)).fit(games)
        for t in ("margin", "total"):
            pipe = m.models_[t]
            names = list(m.features)
            imp, sc, rg = pipe.steps[0][1], pipe.steps[1][1], pipe.steps[2][1]
            n = len(names)
            coef = rg.coef_[:n] / sc.scale_[:n]   # points per unit (per 1.0 of missing snap share)
            for c, v in zip(names, coef):
                if f"_{prefix}_" in c:
                    coef_rows.append({"model": f"ridge_v3_{prefix}", "target": t, "feature": c, "points": v})
    coef = pd.DataFrame(coef_rows).pivot_table(index=["model", "feature"], columns="target", values="points") \
        .reset_index()

    lines_md = [
        "# Non-QB availability backtest (exploratory)", "",
        f"Generated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by"
        " `python scripts/experiments/availability_backtest.py`."
        f" Runtime {time.time() - t0:.0f}s. Test seasons {seasons[0]}-{seasons[-1]} on the step-3 fold table"
        " (weekly rolling origin, T = kickoff - 24h). 2025 (holdout) and 2026 were not read. Pre-registered"
        " settings are in `src/nfl_market/features/availability.py`.", "",
        "`ridge_v3_miss` uses who actually played (a stand-in for the inactive list), which is known only about"
        " 90 minutes before kickoff, not at T. It measures what a pre-kickoff re-price could add.", "",
        f"Coverage: {json.dumps(cov)}", "",
        "## Pooled, all test seasons", "", md(pooled), "",
        "## Paired bootstrap vs ridge_v3 (candidate minus baseline; negative = candidate better)", "",
        md(boots, 4), "",
        "## Beyond the line (nflverse close-like line)", "",
        "Regression of (result - line) on (prediction - line); bets where the model differs by >= 1.5 points,"
        " pushes excluded.", "", md(bl), "",
        "## Learned weights (fit on all seasons through 2024; points per 1.0 of missing snap share)", "",
        "Margin is home minus away, so a home-side feature should be negative and an away-side one positive.", "",
        md(coef, 2), "",
        "## Does the nflverse line price absences? (test games, clustered bootstrap by week)", "",
        "`*_diff` = home-minus-away missing regular snap share for the unit (offense: OL/WR/TE/RB; defense:"
        " EDGE/IDL/LB/CB/S); `*_sum` = both teams combined (for totals). Coefficient = points per 1.0 of"
        " missing snap share. If the line prices absences fully, the coefficient on the line's miss is ~0.", "",
        *[x for prefix in ("inj", "miss") for x in (f"**{prefix}**", "", md(mk[mk.features == prefix]), "")],
        "## Open to close (SBRO)", "",
        "If the open is posted before injury news, the line should move toward the healthier team. A non-zero"
        " coefficient on 'vs open' with ~0 on 'vs close' means the market catches up by the close: an edge"
        " exists only if we price the news before the line moves.", "",
        *sb_md, "",
    ]
    if by_season is not None:
        lines_md += ["## By season", "", md(by_season), ""]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines_md))
    print("wrote", OUT_MD)


if __name__ == "__main__":
    main()
