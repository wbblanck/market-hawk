"""Coverage and run-direction matchup features backtest (exploratory, 2026-11-29).

Question: do point-in-time matchup features from free nflverse charting (man/zone and middle-open/closed
coverage tags, run direction) improve the v2 production models, and do they carry anything the line lacks?

Design (fixed before the first scored run, not tuned):

* Features: ``nfl_market.features.matchup`` (constants in its docstring). Coverage tags exist from 2018, so
  scored test seasons are 2019-2024 (2018 only builds history). 2025 is the locked holdout and is never read.
* Models, all on the step-3 fold table (season walk-forward, weekly rolling origin, T = kickoff - 24h), run on
  test seasons 2015-2024 so the stacks have earlier OOF seasons to fit weights on; only 2019-2024 is scored:
    - ridge_v2, xgb_v2                    production baselines (EPA + QB status)
    - ridge_v2_mm   = ridge_v2 + 6 matchup interactions (cov_mm, mofo_mm, run_mm per side)
    - ridge_v2_mmt  = ridge_v2_mm + 6 tendencies (def_man, def_open, off_out_rate per side)
    - xgb_v2_mmc    = xgb_v2 + interactions + tendencies + 16 components (trees can form their own interactions)
    - stack_v2      walk-forward stack of elo_v1, kalman_gs_v1, ridge_v2, xgb_v2 (production recipe)
    - stack_v2_mm   same recipe with ridge_v2_mm and xgb_v2_mmc in place of ridge_v2 and xgb_v2
* Comparisons: paired game-clustered bootstrap vs the matching baseline; "beyond the line" regressions for
  spread and total; and a direct test: do the matchup differences predict (result - line)?
* Line = nflverse spread_line / total_line (close-like, capture time unknown; evaluation only, never a feature).

    python -m nfl_market.data.nflverse_ext --last-season 2024     # once
    python -m nfl_market.data.nflverse_charting --last-season 2024  # once
    python scripts/experiments/matchup_backtest.py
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
from nfl_market.data.nflverse_charting import load_charting
from nfl_market.features.external import EXTERNAL_COLUMNS
from nfl_market.features.matchup import (
    COMP_COLUMNS,
    MM_COLUMNS,
    TEND_COLUMNS,
    MatchupFeatures,
    team_game_table,
)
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

OUT_MD = ROOT / "docs" / "results" / "experiments" / "matchup_backtest.md"
OUT_PRED = ROOT / "data" / "processed" / "matchup_oof_predictions.parquet"
SCORED = tuple(range(2019, 2025))
ERAS = {"NGS tags 2019-2022": (2019, 2020, 2021, 2022), "FTN tags 2023-2024": (2023, 2024)}
TABLE: pd.DataFrame | None = None


class MatchupMixin:
    """Adds matchup columns to a v2 FeatureModel's point-in-time features."""

    mm: tuple[str, ...] = ()

    def _all_features(self, hist, rows):
        base_extra, self.extra = self.extra, tuple(c for c in self.extra if c not in self.mm)
        try:
            base = super()._all_features(hist, rows)
        finally:
            self.extra = base_extra
        if getattr(self, "_mm_hist_ref", None) is not hist:
            self._mm, self._mm_hist_ref = MatchupFeatures(hist, TABLE), hist
        return base.join(self._mm.features(rows)[list(self.mm)])


class MatchupRidge(MatchupMixin, RidgeModel):
    def __init__(self, model_id, mm):
        super().__init__(model_id, tuple(EXTERNAL_COLUMNS) + tuple(mm))
        self.mm = tuple(mm)


class MatchupXGB(MatchupMixin, XGBModel):
    def __init__(self, model_id, mm):
        super().__init__(model_id=model_id, extra=tuple(EXTERNAL_COLUMNS) + tuple(mm))
        self.mm = tuple(mm)


PAIRS = [("ridge_v2_mm", "ridge_v2"), ("ridge_v2_mmt", "ridge_v2"), ("xgb_v2_mmc", "xgb_v2"),
         ("stack_v2_mm", "stack_v2")]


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


def direct_line_test(games, feats):
    """OLS of (result - line) on matchup differences (margin) / sums (total), HC0 standard errors."""
    lines = load_nflverse_lines()[["game_id", "spread_line", "total_line"]]
    g = games[["game_id", "season", "home_score", "away_score"]].merge(lines, on="game_id").set_index("game_id")
    f = feats.reindex(g.index)
    rows = []
    for target, line, comb in (("margin", "spread_line", lambda h, a: h - a), ("total", "total_line", lambda h, a: h + a)):
        res = (g.home_score - g.away_score) if target == "margin" else (g.home_score + g.away_score)
        y = (res - g[line])
        X = pd.DataFrame({c: comb(f[f"home_{c}"], f[f"away_{c}"]) for c in ("cov_mm", "mofo_mm", "run_mm")})
        ok = y.notna() & X.notna().all(axis=1)
        Xs = (X[ok] - X[ok].mean()) / X[ok].std()
        beta, se = _ols(y[ok].to_numpy(float), Xs.to_numpy(float))
        for i, c in enumerate(X.columns):
            rows.append({"target": f"{target} - line", "feature (per 1 sd)": c, "n": int(ok.sum()),
                         "coef_points": beta[i + 1], "se": se[i + 1], "t": beta[i + 1] / se[i + 1]})
    return pd.DataFrame(rows)


def main():
    global TABLE
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--from-saved", action="store_true", help="re-report from the saved prediction file")
    args = ap.parse_args()
    t0 = time.time()
    games = load_games()
    games = games[games.season <= 2024].reset_index(drop=True)
    TABLE = team_game_table(load_charting())
    if args.from_saved:
        allp, timing = pd.read_parquet(OUT_PRED), {}
    else:
        allp, timing = run_models(games)
    report(allp, games, timing, args, t0)


def run_models(games):
    models = [EloModel(), KalmanMarginModel(), ridge_v2(), xgb_v2(),
              MatchupRidge("ridge_v2_mm", MM_COLUMNS), MatchupRidge("ridge_v2_mmt", MM_COLUMNS + TEND_COLUMNS),
              MatchupXGB("xgb_v2_mmc", MM_COLUMNS + TEND_COLUMNS + COMP_COLUMNS)]
    preds = run_walkforward(games, models, list(range(2015, 2025)), verbose=True)
    timing = preds.attrs.get("fit_predict_seconds", {})
    preds.attrs = {}
    base = walkforward_stack(preds, games, model_id="stack_v2").predictions
    alt = preds.copy()
    alt = alt[~alt.model_id.isin(["ridge_v2", "xgb_v2"])]
    alt["model_id"] = alt["model_id"].replace({"ridge_v2_mm": "ridge_v2", "xgb_v2_mmc": "xgb_v2"})
    mm_stack = walkforward_stack(alt[alt.model_id.isin(["elo_v1", "kalman_gs_v1", "ridge_v2", "xgb_v2"])], games,
                                 model_id="stack_v2_mm").predictions
    allp = pd.concat([preds, base, mm_stack], ignore_index=True)
    OUT_PRED.parent.mkdir(parents=True, exist_ok=True)
    allp.to_parquet(OUT_PRED, index=False)
    return allp, timing


def report(allp, games, timing, args, t0):
    sc = allp[allp.season.isin(SCORED)]

    pooled = metrics_table(sc, games, by=("model_id",))
    eras = []
    for name, ss in ERAS.items():
        t = metrics_table(sc[sc.season.isin(ss)], games, by=("model_id",))
        eras.append(t.assign(era=name)[["era", "model_id", "n_games", "mae_margin", "mae_total", "logloss_win"]])
    eras = pd.concat(eras)
    boots = []
    for cand, basem in PAIRS:
        for metric in ("abs_margin", "abs_total", "logloss_win"):
            r = paired_bootstrap(sc, games, cand, basem, metric, B=args.bootstrap)
            if r["n_games"]:
                boots.append({"candidate": cand, "baseline": basem, **r})
        for name, ss in ERAS.items():
            r = paired_bootstrap(sc[sc.season.isin(ss)], games, cand, basem, "abs_margin", B=args.bootstrap)
            boots.append({"candidate": cand, "baseline": basem, **r, "metric": f"abs_margin [{name}]"})
    boots = pd.DataFrame(boots)
    bl_m, bl_t = beyond_line(sc, games, "margin"), beyond_line(sc, games, "total")

    test = games[games.season.isin(SCORED)]
    feats = MatchupFeatures(games, TABLE).features(test)  # T-bounded: only games labelled before each row's T
    feats.index = test["game_id"].to_numpy()
    direct = direct_line_test(test, feats)
    cov = pd.DataFrame([{"feature": c, "non_missing": float(feats[c].notna().mean()), "sd": float(feats[c].std())}
                        for c in MM_COLUMNS + TEND_COLUMNS])

    lines = [
        "# Coverage and run-direction matchup features backtest (exploratory)", "",
        f"Generated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by `python scripts/experiments/matchup_backtest.py`."
        f" Runtime {time.time() - t0:.0f}s. Scored test seasons {SCORED[0]}-{SCORED[-1]} on the step-3 fold table"
        " (weekly rolling origin, T = kickoff - 24h). 2025 (holdout) and 2026 were not read.", "",
        "Settings were fixed before the first scored run (script and `nfl_market.features.matchup` docstrings)."
        " Exploratory: not preregistered in the experiment log, no leakage audit sign-off.", "",
        "## Pooled, 2019-2024", "", md(pooled), "",
        "## By charting source", "", md(eras), "",
        "## Paired bootstrap (candidate minus baseline; negative = candidate better)", "", md(boots, 4), "",
        "## Beyond the line: spreads", "",
        "Regression of (result - line) on (prediction - line), nflverse spread_line. Hit = ATS hit rate where the"
        " model differs from the line by at least 1.5 points, pushes excluded.", "", md(bl_m), "",
        "## Beyond the line: totals", "", md(bl_t), "",
        "## Direct test: do matchup edges predict result minus line?", "",
        "Margin rows use home minus away; total rows use home plus away. Coefficients in points per 1 sd.", "",
        md(direct), "",
        "## Feature coverage on scored games", "", md(cov, 4), "",
        f"Fit+predict seconds: {json.dumps({k: round(v, 1) for k, v in timing.items()})}", "",
    ]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines))
    print("wrote", OUT_MD)


if __name__ == "__main__":
    main()
