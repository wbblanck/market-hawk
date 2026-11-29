"""Special-teams, explosive-play, third-down and points-per-drive features backtest (exploratory, 2026-11-29).

Question: do point-in-time special-teams EPA, explosive-play rate, third-down conversion rate and points per
drive (all from free nflverse play-by-play) improve the v2 production models, and do they carry anything the
line lacks?

Design (fixed before the first scored run, not tuned):

* Features: ``nfl_market.features.drives`` (EWMA alpha 0.10 per game, constants in its docstring).
  2025 is the locked holdout and is never read.
* Models, all on the step-3 fold table (season walk-forward with every earlier season from 1999 in training,
  weekly rolling origin, T = kickoff - 24h), test seasons 2015-2024 (same window as the earlier trials):
    - elo_v1, kalman_gs_v1, ridge_v2, xgb_v2   production components
    - ridge_v2_st   = ridge_v2 + net special-teams EPA (2 columns)
    - ridge_v2_dr   = ridge_v2 + explosive rate, third-down rate, points per drive, off/def (12 columns)
    - ridge_v2_sd   = ridge_v2 + all 14
    - xgb_v2_sd     = xgb_v2 + all 14
    - stack_v2      walk-forward stack of elo_v1, kalman_gs_v1, ridge_v2, xgb_v2 (production recipe)
    - stack_v2_sd   same recipe with ridge_v2_sd and xgb_v2_sd in place of ridge_v2 and xgb_v2
  The stacks need 3 earlier OOF seasons, so they are scored on 2018-2024 only.
* Comparisons: paired game-clustered bootstrap vs the matching baseline (pooled, and 2015-2019 / 2020-2024
  halves); "beyond the line" regressions for spread and total; a direct test of each feature group against
  (result - line); and a check of how much of each feature the line already prices.
* Line = nflverse spread_line / total_line (close-like, capture time unknown; evaluation only, never a feature).

    python -m nfl_market.data.nflverse_drives --last-season 2024 --ext-panels   # once
    python -m nfl_market.data.nflverse_ext --last-season 2024                   # once (injuries)
    python scripts/experiments/drives_backtest.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nfl_market.data.games import load_games, load_nflverse_lines
from nfl_market.data.nflverse_drives import load_drive_panel
from nfl_market.features.drives import (
    ALL_COLUMNS,
    DRIVE_COLUMNS,
    EXPL_COLUMNS,
    PPD_COLUMNS,
    ST_COLUMNS,
    THIRD_COLUMNS,
    DriveFeatures,
)
from nfl_market.features.external import EXTERNAL_COLUMNS
from nfl_market.models.bayesian import KalmanMarginModel
from nfl_market.models.elo import EloModel
from nfl_market.models.ridge_model import RidgeModel, ridge_v2
from nfl_market.models.runner import (
    attach_outcomes,
    metrics_table,
    paired_bootstrap,
    run_walkforward,
)
from nfl_market.models.stacking import walkforward_stack
from nfl_market.models.xgb_model import XGBModel, xgb_v2

OUT_MD = ROOT / "docs" / "results" / "experiments" / "drives_backtest.md"
OUT_PRED = ROOT / "data" / "processed" / "drives_oof_predictions.parquet"
SEASONS = tuple(range(2015, 2025))
HALVES = {"2015-2019": (2015, 2016, 2017, 2018, 2019), "2020-2024": (2020, 2021, 2022, 2023, 2024)}
PANEL: pd.DataFrame | None = None


class DriveMixin:
    """Adds drive/special-teams columns to a v2 FeatureModel's point-in-time features."""

    dc: tuple[str, ...] = ()

    def _all_features(self, hist, rows):
        base_extra, self.extra = self.extra, tuple(c for c in self.extra if c not in self.dc)
        try:
            base = super()._all_features(hist, rows)
        finally:
            self.extra = base_extra
        if getattr(self, "_dc_hist_ref", None) is not hist:
            self._dcf, self._dc_hist_ref = DriveFeatures(hist, PANEL), hist
        return base.join(self._dcf.features(rows)[list(self.dc)])


class DriveRidge(DriveMixin, RidgeModel):
    def __init__(self, model_id, dc):
        super().__init__(model_id, tuple(EXTERNAL_COLUMNS) + tuple(dc))
        self.dc = tuple(dc)


class DriveXGB(DriveMixin, XGBModel):
    def __init__(self, model_id, dc):
        super().__init__(model_id=model_id, extra=tuple(EXTERNAL_COLUMNS) + tuple(dc))
        self.dc = tuple(dc)


PAIRS = [("ridge_v2_st", "ridge_v2"), ("ridge_v2_dr", "ridge_v2"), ("ridge_v2_sd", "ridge_v2"),
         ("xgb_v2_sd", "xgb_v2"), ("stack_v2_sd", "stack_v2")]
GROUPS = {"special teams": ST_COLUMNS, "explosive": EXPL_COLUMNS, "third down": THIRD_COLUMNS,
          "points/drive": PPD_COLUMNS}


def fmt(v, nd=3):
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else f"{v:.{nd}f}"
    return str(v)


def md(df: pd.DataFrame, nd=3) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(fmt(v, nd) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def _ols(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    XtXi = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(XtXi @ (X.T * e ** 2) @ X @ XtXi))
    return beta, se


def beyond_line(preds, games, target):
    lines = load_nflverse_lines()[["game_id", "spread_line", "total_line"]]
    line = "spread_line" if target == "margin" else "total_line"
    df = attach_outcomes(preds, games).merge(lines, on="game_id")
    df = df[df[line].notna() & df[f"pred_{target}"].notna()]
    rows = []
    for m, d in df.groupby("model_id"):
        x = (d[f"pred_{target}"] - d[line]).to_numpy()
        y = (d[target] - d[line]).to_numpy()
        beta, se = _ols(y, x)
        sel = (np.abs(x) >= 1.5) & (y != 0)
        k, n = int((np.sign(x) == np.sign(y))[sel].sum()), int(sel.sum())
        rows.append({"model_id": m, "n": len(d), "slope": beta[1], "se": se[1], "t": beta[1] / se[1],
                     "hit_n_(|diff|>=1.5)": n, "hit": k / n if n else np.nan,
                     "p_vs_50%": binomtest(k, n, 0.5).pvalue if n else np.nan})
    return pd.DataFrame(rows)


def _combos(f: pd.DataFrame) -> dict[str, dict[str, pd.Series]]:
    """Home-minus-away edges for the margin and home-plus-away sums for the total, per feature."""
    h = lambda c: f[f"home_{c}"]
    a = lambda c: f[f"away_{c}"]
    margin = {"st_net": h("st_net_ewm") - a("st_net_ewm"),
              "expl": (h("off_expl_ewm") + a("def_expl_ewm")) - (a("off_expl_ewm") + h("def_expl_ewm")),
              "3d": (h("off_3d_ewm") + a("def_3d_ewm")) - (a("off_3d_ewm") + h("def_3d_ewm")),
              "ppd": (h("off_ppd_ewm") + a("def_ppd_ewm")) - (a("off_ppd_ewm") + h("def_ppd_ewm"))}
    total = {"st_net": h("st_net_ewm") + a("st_net_ewm"),
             "expl": h("off_expl_ewm") + a("def_expl_ewm") + a("off_expl_ewm") + h("def_expl_ewm"),
             "3d": h("off_3d_ewm") + a("def_3d_ewm") + a("off_3d_ewm") + h("def_3d_ewm"),
             "ppd": h("off_ppd_ewm") + a("def_ppd_ewm") + a("off_ppd_ewm") + h("def_ppd_ewm")}
    return {"margin": margin, "total": total}


def line_tests(games, feats):
    """Per combined feature (1 sd): effect on the result, how much the line moves with it, and the residual
    effect on (result - line). Each a one-feature OLS with HC0 standard errors; plus a joint regression."""
    lines = load_nflverse_lines()[["game_id", "spread_line", "total_line"]]
    g = games[["game_id", "home_score", "away_score"]].merge(lines, on="game_id").set_index("game_id")
    f = feats.reindex(g.index)
    single, joint = [], []
    for target, line in (("margin", "spread_line"), ("total", "total_line")):
        res = (g.home_score - g.away_score) if target == "margin" else (g.home_score + g.away_score)
        X = pd.DataFrame(_combos(f)[target])
        ok = res.notna() & g[line].notna() & X.notna().all(axis=1)
        Xs = (X[ok] - X[ok].mean()) / X[ok].std()
        for c in X.columns:
            x = Xs[[c]].to_numpy(float)
            r = {"target": target, "feature (per 1 sd)": c, "n": int(ok.sum())}
            for lab, y in (("result", res[ok]), ("line", g.loc[ok, line]), ("result - line", res[ok] - g.loc[ok, line])):
                b, se = _ols(y.to_numpy(float), x)
                r[f"{lab}_coef"], r[f"{lab}_t"] = b[1], b[1] / se[1]
            single.append(r)
        b, se = _ols((res[ok] - g.loc[ok, line]).to_numpy(float), Xs.to_numpy(float))
        for i, c in enumerate(X.columns):
            joint.append({"target": f"{target} - line", "feature (per 1 sd)": c, "coef_points": b[i + 1],
                          "se": se[i + 1], "t": b[i + 1] / se[i + 1]})
    return pd.DataFrame(single), pd.DataFrame(joint)


def run_models(games):
    models = [EloModel(), KalmanMarginModel(), ridge_v2(), xgb_v2(),
              DriveRidge("ridge_v2_st", ST_COLUMNS), DriveRidge("ridge_v2_dr", DRIVE_COLUMNS),
              DriveRidge("ridge_v2_sd", ALL_COLUMNS), DriveXGB("xgb_v2_sd", ALL_COLUMNS)]
    preds = run_walkforward(games, models, list(SEASONS), verbose=True)
    timing = preds.attrs.get("fit_predict_seconds", {})
    preds.attrs = {}
    base = walkforward_stack(preds, games, model_id="stack_v2").predictions
    alt = preds[~preds.model_id.isin(["ridge_v2", "xgb_v2"])].copy()
    alt["model_id"] = alt["model_id"].replace({"ridge_v2_sd": "ridge_v2", "xgb_v2_sd": "xgb_v2"})
    sd_stack = walkforward_stack(alt[alt.model_id.isin(["elo_v1", "kalman_gs_v1", "ridge_v2", "xgb_v2"])], games,
                                 model_id="stack_v2_sd").predictions
    allp = pd.concat([preds, base, sd_stack], ignore_index=True)
    OUT_PRED.parent.mkdir(parents=True, exist_ok=True)
    allp.to_parquet(OUT_PRED, index=False)
    return allp, timing


def report(allp, games, timing, args, t0):
    sc = allp[allp.season.isin(SEASONS)]
    pooled = metrics_table(sc, games, by=("model_id",))
    halves = []
    for name, ss in HALVES.items():
        t = metrics_table(sc[sc.season.isin(ss)], games, by=("model_id",))
        halves.append(t.assign(seasons=name)[["seasons", "model_id", "n_games", "mae_margin", "mae_total",
                                              "logloss_win"]])
    halves = pd.concat(halves)
    boots = []
    for cand, basem in PAIRS:
        for metric in ("abs_margin", "abs_total", "logloss_win"):
            r = paired_bootstrap(sc, games, cand, basem, metric, B=args.bootstrap)
            if r["n_games"]:
                boots.append({"candidate": cand, "baseline": basem, **r})
        for name, ss in HALVES.items():
            for metric in ("abs_margin", "abs_total"):
                r = paired_bootstrap(sc[sc.season.isin(ss)], games, cand, basem, metric, B=args.bootstrap)
                if r["n_games"]:
                    boots.append({"candidate": cand, "baseline": basem, **r, "metric": f"{metric} [{name}]"})
    boots = pd.DataFrame(boots)
    bl_m, bl_t = beyond_line(sc, games, "margin"), beyond_line(sc, games, "total")

    test = games[games.season.isin(SEASONS)]
    feats = DriveFeatures(games, PANEL).features(test)  # T-bounded: only games labelled before each row's T
    feats.index = test["game_id"].to_numpy()
    single, joint = line_tests(test, feats)
    cov = pd.DataFrame([{"feature": c, "non_missing": float(feats[c].notna().mean()), "mean": float(feats[c].mean()),
                         "sd": float(feats[c].std())} for c in ALL_COLUMNS])

    lines = [
        "# Special teams, explosive plays, third downs and points per drive: backtest (exploratory)", "",
        f"Generated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by `python scripts/experiments/drives_backtest.py`."
        f" Runtime {time.time() - t0:.0f}s. Test seasons {SEASONS[0]}-{SEASONS[-1]} on the step-3 fold table"
        " (training on every earlier season from 1999, weekly rolling origin, T = kickoff - 24h). Stacks are"
        " scored 2018-2024 (they need 3 earlier OOF seasons). 2025 (holdout) and 2026 were not read.", "",
        "Settings were fixed before the first scored run (script and `nfl_market.features.drives` docstrings)."
        " Exploratory: not preregistered in the experiment log, no leakage audit sign-off.", "",
        "## Pooled, 2015-2024", "", md(pooled), "",
        "## By half", "", md(halves), "",
        "## Paired bootstrap (candidate minus baseline; negative = candidate better)", "", md(boots, 4), "",
        "## Beyond the line: spreads", "",
        "Regression of (result - line) on (prediction - line), nflverse spread_line. Hit = ATS hit rate where the"
        " model differs from the line by at least 1.5 points, pushes excluded.", "", md(bl_m), "",
        "## Beyond the line: totals", "", md(bl_t), "",
        "## Does the line already price these features?", "",
        "One feature at a time, standardised (1 sd). Margin rows use home minus away (offence plus opponent"
        " defence allowed); total rows use the sum over both offences. `result_coef` = points the feature moves the"
        " result, `line_coef` = points it moves the line, `result - line_coef` = what is left after the line.", "",
        md(single), "",
        "Joint regression of (result - line) on all four (per 1 sd):", "", md(joint), "",
        "## Feature coverage on test games", "", md(cov, 4), "",
        f"Fit+predict seconds: {json.dumps({k: round(v, 1) for k, v in timing.items()})}", "",
    ]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines))
    print("wrote", OUT_MD)


def main():
    global PANEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--from-saved", action="store_true", help="re-report from the saved prediction file")
    args = ap.parse_args()
    t0 = time.time()
    games = load_games()
    games = games[games.season <= 2024].reset_index(drop=True)
    PANEL = load_drive_panel()
    if args.from_saved:
        allp, timing = pd.read_parquet(OUT_PRED), {}
    else:
        allp, timing = run_models(games)
    report(allp, games, timing, args, t0)


if __name__ == "__main__":
    main()
