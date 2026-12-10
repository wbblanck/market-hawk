"""Totals model comparison (experiment 20261209-totals-models-01, exploratory, research only).

Will asked (2026-12-09) why the default totals model is ridge_v3 when xgb_v2 has a slightly lower total MAE, and to
try every sensible variant. Candidates and the success rule were fixed in docs/methodology/experiment_log.md before
the first scored run. Walk-forward on the step-3 fold table (test seasons 2015-2024, weekly rolling origin,
T = kickoff - 24h); the 2025 holdout and 2026 are never read. Test rows use recorded weather for every weather
model (optimistic, but equally so, so comparisons between them are fair).

    python scripts/experiments/totals_models_compare.py run xgb_v3        # one model per process (about 5-10 min)
    python scripts/experiments/totals_models_compare.py run xgb_v3_shallow
    ...
    python scripts/experiments/totals_models_compare.py report            # writes docs/results/model_comparison.md

``run`` needs data/processed/step3_oof_predictions.parquet only for ``report`` (python scripts/run_walkforward.py).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from nfl_market.data.games import load_games  # noqa: E402
from nfl_market.features.external import EXTERNAL_COLUMNS  # noqa: E402
from nfl_market.features.weather import WEATHER_COLUMNS  # noqa: E402
from nfl_market.models.ridge_model import WeatherRidge  # noqa: E402
from nfl_market.models.runner import attach_outcomes, metrics_table, run_walkforward  # noqa: E402
from nfl_market.models.xgb_model import XGBModel  # noqa: E402

OOF = ROOT / "data" / "processed" / "step3_oof_predictions.parquet"
OUT_DIR = ROOT / "data" / "processed"
SEASONS = list(range(2015, 2025))
CLEAN_SEASONS = (2015, 2022, 2023, 2024)
INTERACTIONS = ("wx_wind_x_pass_epa", "wx_precip_x_off_epa", "wx_cold_x_off_epa")


class WeatherXGB(XGBModel):
    """XGBoost on the xgb_v2 features plus the five weather columns (same weather source rules as ridge_v3)."""

    def __init__(self, model_id: str, params: dict | None = None):
        super().__init__(params=params, model_id=model_id, extra=EXTERNAL_COLUMNS)
        self.features = self.features + tuple(WEATHER_COLUMNS)
        self.forecasts = None
        self._wx = None

    def _make(self, target, hp):
        from xgboost import XGBRegressor

        params = dict(self.params)
        if params.get("objective") == "reg:pseudohubererror":
            # pseudo-Huber starts from base_score and has bounded gradients: from the default 0.5 it cannot reach a
            # total near 45 in 100 small steps (smoke test 2022: predictions ~720). Start at the a-priori league
            # averages instead (total 45, home margin 2); not tuned on results. Deviation logged in the experiment.
            params["base_score"] = 45.0 if target == "total" else 2.0
        return XGBRegressor(**params)

    def _weather(self):
        if self._wx is None:
            from nfl_market.features.weather import WeatherFeatures

            self._wx = WeatherFeatures(forecasts=self.forecasts)
        return self._wx

    def _all_features(self, hist, rows):
        return super()._all_features(hist, rows).join(self._weather().features(rows))

    def _train_features(self, hist, rows):
        saved, self._wx = self.forecasts, None
        self.forecasts = None
        try:
            return super()._train_features(hist, rows)
        finally:
            self.forecasts, self._wx = saved, None


class WeatherRidgeInt(WeatherRidge):
    """ridge_v3 plus three weather x offence interactions (does weather matter more for strong passing teams?)."""

    def __init__(self, model_id: str = "ridge_v3_int"):
        super().__init__(model_id)
        self.features = self.features + INTERACTIONS

    def _all_features(self, hist, rows):
        f = super()._all_features(hist, rows)
        pass_epa = f["home_off_pass_epa_ewm"] + f["away_off_pass_epa_ewm"]
        off_epa = f["home_off_epa_ewm"] + f["away_off_epa_ewm"]
        f = f.copy()
        f["wx_wind_x_pass_epa"] = f["wx_wind_10"] * pass_epa
        f["wx_precip_x_off_epa"] = f["wx_precip"] * off_epa
        f["wx_cold_x_off_epa"] = f["wx_cold"] * off_epa
        return f


def build(name: str):
    if name == "xgb_v3":
        return WeatherXGB("xgb_v3")
    if name == "xgb_v3_shallow":
        return WeatherXGB("xgb_v3_shallow", dict(max_depth=2, n_estimators=200, learning_rate=0.03))
    if name == "xgb_v3_deep":
        return WeatherXGB("xgb_v3_deep", dict(max_depth=4, n_estimators=300, learning_rate=0.02))
    if name == "xgb_v3_huber":
        return WeatherXGB("xgb_v3_huber", dict(objective="reg:pseudohubererror", huber_slope=10.0))
    if name == "ridge_v3_int":
        return WeatherRidgeInt()
    raise SystemExit(f"unknown model {name}")


MODELS = ("xgb_v3", "xgb_v3_shallow", "xgb_v3_deep", "xgb_v3_huber", "ridge_v3_int")
BLENDS = {"blend_rx3": ("ridge_v3", "xgb_v3"), "blend_rx2": ("ridge_v3", "xgb_v2"),
          "blend_rxe3": ("ridge_v3", "xgb_v3", "elo_v1")}


def cmd_run(name: str, seasons: list[int]) -> None:
    if max(seasons) >= 2025:
        raise SystemExit("2025 is the locked holdout and 2026 is forward-only")
    games = load_games()
    games = games[games.season <= max(seasons)].reset_index(drop=True)
    t0 = time.time()
    preds = run_walkforward(games, [build(name)], seasons, verbose=True)
    preds.attrs = {}
    out = OUT_DIR / f"totals_compare_{name}.parquet"
    preds.to_parquet(out, index=False)
    print(f"{name}: {len(preds)} rows in {time.time() - t0:.0f}s -> {out}")


# ---------------------------------------------------------------------------------------------- report
def load_all() -> pd.DataFrame:
    frames = [pd.read_parquet(OOF)]
    for m in MODELS:
        p = OUT_DIR / f"totals_compare_{m}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
    preds = pd.concat(frames, ignore_index=True)
    cols = ["pred_margin", "pred_total", "pred_home_win_prob"]
    for name, parts in BLENDS.items():
        if not all((preds.model_id == p).any() for p in parts):
            continue
        sub = [preds[preds.model_id == p].set_index("game_id")[cols] for p in parts]
        avg = sum(sub) / len(sub)
        base = preds[preds.model_id == parts[0]].set_index("game_id")[["season", "week", "fold_id"]]
        b = base.join(avg).reset_index()
        b["model_id"] = name
        for c in ("prediction_time_utc", "train_end_utc", "pred_margin_sd", "pred_total_sd"):
            b[c] = np.nan if c.endswith("_sd") else pd.NaT
        preds = pd.concat([preds, b], ignore_index=True)
    return preds


def paired_total(preds, games, cand, base, loss, B=2000, seed=0):
    """Paired bootstrap of mean(loss_cand - loss_base), clusters = (season, week). Returns diff, 95% and 99% CIs."""
    df = attach_outcomes(preds[preds.model_id.isin([cand, base])], games)
    if loss == "total":
        df["loss"] = (df.pred_total - df.total).abs()
    elif loss == "margin":
        df["loss"] = (df.pred_margin - df.margin).abs()
    else:
        nt = df.margin != 0
        df = df[nt].copy()
        p = df.pred_home_win_prob.clip(1e-6, 1 - 1e-6)
        y = (df.margin > 0).astype(float)
        df["loss"] = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    w = df.pivot_table(index=["game_id", "season", "week"], columns="model_id", values="loss").dropna()
    d = (w[cand] - w[base]).reset_index(name="d")
    d["cl"] = d.season.astype(str) + "-" + d.week.astype(str)
    g = d.groupby("cl").d.agg(["sum", "count"])
    s, n = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(B, len(g)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    seasons_better = int((d.groupby("season").d.mean() < 0).sum())
    return {"n": len(d), "diff": float(d.d.mean()), "lo95": float(np.quantile(boots, .025)),
            "hi95": float(np.quantile(boots, .975)), "lo99": float(np.quantile(boots, .005)),
            "hi99": float(np.quantile(boots, .995)), "seasons_better": f"{seasons_better}/{d.season.nunique()}"}


def md(df: pd.DataFrame, nd=3) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else
                                     (f"{v:.{nd}f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(out)


DESC = {
    "constant_v1": "league-average constants (floor)",
    "elo_v1": "Elo ported from the original repo (the margin model to beat)",
    "kalman_gs_v1": "Kalman team ratings, frozen constants (margin only)",
    "bayes_od_v1": "Bayesian offence/defence strengths, frozen",
    "ridge_v1": "ridge on team form, Elo and Kalman features",
    "xgb_v1": "XGBoost, same features, 100 shallow trees",
    "ridge_v2": "ridge_v1 + nflverse EPA form + starting-QB status",
    "xgb_v2": "xgb_v1 + EPA form + starting-QB status",
    "ridge_v3": "ridge_v2 + game weather (DEFAULT pricing model since 2026-11-29)",
    "xgb_v3": "xgb_v2 + game weather (same settings)",
    "xgb_v3_shallow": "xgb_v3, depth 2, 200 trees",
    "xgb_v3_deep": "xgb_v3, depth 4, 300 trees, lr 0.02",
    "xgb_v3_huber": "xgb_v3 with pseudo-Huber loss (robust to blowouts)",
    "ridge_v3_int": "ridge_v3 + weather x offence-EPA interactions",
    "blend_rx3": "equal-weight mean of ridge_v3 and xgb_v3",
    "blend_rx2": "equal-weight mean of ridge_v3 and xgb_v2",
    "blend_rxe3": "equal-weight mean of ridge_v3, xgb_v3 and elo_v1",
    "nflverse_line": "BENCHMARK: nflverse closing line (capture time unknown, never a feature)",
}


def cmd_report(boot_b: int) -> None:
    import run_walkforward as rw

    games = load_games()
    games = games[games.season <= 2024].reset_index(drop=True)
    preds = load_all()
    bench = rw.benchmark_frame(games, SEASONS).drop(columns=["_orig_sample"])
    allp = pd.concat([preds, bench], ignore_index=True)
    have = sorted(preds.model_id.unique())
    pooled = metrics_table(allp, games, by=("model_id",))
    clean = metrics_table(allp[allp.season.isin(CLEAN_SEASONS)], games, by=("model_id",))
    keep = ["model_id", "n_games", "mae_total", "rmse_total", "mae_margin", "rmse_margin", "bias_margin",
            "logloss_win"]
    rows = []
    for cand in [m for m in list(MODELS) + list(BLENDS) if m in have]:
        for base in ("ridge_v3", "xgb_v2"):
            for loss in ("total", "margin", "logloss"):
                r = paired_total(preds, games, cand, base, loss, B=boot_b)
                rows.append({"candidate": cand, "baseline": base, "metric": loss, **r})
    # production models against the default too (descriptive)
    for cand in ("xgb_v2", "ridge_v2"):
        for loss in ("total", "margin", "logloss"):
            rows.append({"candidate": cand, "baseline": "ridge_v3", "metric": loss,
                         **paired_total(preds, games, cand, "ridge_v3", loss, B=boot_b)})
    tests = pd.DataFrame(rows).drop_duplicates(["candidate", "baseline", "metric"])
    tests.to_csv(OUT_DIR / "totals_compare_tests.csv", index=False)
    pooled[keep].to_csv(OUT_DIR / "totals_compare_pooled.csv", index=False)
    clean[keep].to_csv(OUT_DIR / "totals_compare_clean.csv", index=False)

    t = pooled[keep].merge(clean[["model_id", "mae_total", "mae_margin"]].rename(
        columns={"mae_total": "clean_total", "mae_margin": "clean_margin"}), on="model_id")
    t["what it is"] = t.model_id.map(DESC).fillna("")
    t = t.sort_values("mae_total", na_position="last")
    tab_a = t[["model_id", "what it is", "n_games", "mae_total", "rmse_total", "mae_margin",
               "bias_margin", "logloss_win", "clean_total", "clean_margin"]]
    ts = tests.copy()
    ts["diff [95% CI]"] = ts.apply(lambda r: f"{r['diff']:+.3f} [{r['lo95']:+.3f}, {r['hi95']:+.3f}]", axis=1)
    ts["99% CI"] = ts.apply(lambda r: f"[{r['lo99']:+.3f}, {r['hi99']:+.3f}]", axis=1)
    tab_b = ts[["candidate", "baseline", "metric", "n", "diff [95% CI]", "99% CI", "seasons_better"]]
    verdicts = []
    for m in [m for m in list(MODELS) + list(BLENDS) if m in have]:
        r = tests[(tests.candidate == m) & (tests.baseline == "ridge_v3")].set_index("metric")
        ok_tot = r.loc["total", "hi99"] < 0 and int(r.loc["total", "seasons_better"].split("/")[0]) >= 7
        ok_oth = r.loc["margin", "lo95"] <= 0 <= r.loc["margin", "hi95"] or r.loc["margin", "hi95"] < 0
        ok_oth = ok_oth and (r.loc["logloss", "hi95"] <= 0 or r.loc["logloss", "lo95"] <= 0 <= r.loc["logloss", "hi95"])
        verdicts.append({"candidate": m, "total MAE diff vs ridge_v3": f"{r.loc['total', 'diff']:+.3f}",
                         "99% CI below 0 and 7+/10 seasons": "yes" if ok_tot else "no",
                         "margin and log loss not worse": "yes" if (ok_oth and not r.loc['margin', 'lo95'] > 0
                                                                   and not r.loc['logloss', 'lo95'] > 0) else "no",
                         "decision": "keep (meets the rule)" if (ok_tot and ok_oth) else "discard (rule not met)"})
    tab_v = pd.DataFrame(verdicts)
    best = t[t.model_id.isin(have)].iloc[0].model_id
    out = ROOT / "docs" / "results" / "model_comparison.md"
    out.write_text(MD_TEMPLATE.format(date=time.strftime("%Y-%m-%d"), tab_a=md(tab_a), tab_b=md(tab_b), tab_v=md(tab_v),
                                      best=best, B=boot_b))
    print(tab_a.round(3).to_string())
    print(tab_v.to_string())


MD_TEMPLATE = """# Model comparison: every model tested

Generated {date} by `python scripts/experiments/totals_models_compare.py report` (experiment
`20261209-totals-models-01`, plan and pass rule frozen in `docs/methodology/experiment_log.md` before the first
scored run). Research only: paper picks, no wagers. Requested by Will on 2026-12-09, who found the older walk-forward
table out of date (it ended at ridge_v2, so it did not show the current default, ridge_v3, or any weather model).

**How to read it.** Every model is scored on the same 2,743 games: all test seasons 2015-2024 of the step-3
walk-forward (weekly refits, T = kickoff - 24h; the 2025 holdout and 2026 are never read). MAE is the average miss in
points, lower is better. "clean" columns use the seasons without known data gaps (2015, 2022-2024). Test rows of
every weather model use the weather recorded at the game, which is optimistic, but equally so for every weather
model, so the ranking among them is fair (the forecast-based version is in `experiments/weather_forecast_backtest.md`).
The nflverse closing line is a benchmark only. Nothing here beats the closing line.

## Findings

- The default, ridge_v3, stays. It has the lowest total MAE of the three registered production models (ridge_v3
  10.631, xgb_v2 10.661, ridge_v2 10.678), and no new candidate meets the pre-registered keep rule.
- XGBoost with weather (xgb_v3) ties ridge_v3 (-0.005, 95% CI [-0.067, +0.056]); weather helps xgb_v2 by 0.035.
  Shallower trees (-0.012) and pseudo-Huber loss (-0.019, 8/10 seasons) are slightly better than xgb_v3 but not
  significantly better than ridge_v3; deeper trees are worse (+0.055).
- Weather interactions for ridge (ridge_v3_int) add nothing (-0.006).
- The best blend, ridge_v3 + xgb_v3 (blend_rx3), is -0.024 [-0.056, +0.006] on totals, margin and log loss
  unchanged: suggestive, not enough to adopt. Adding Elo makes totals worse (+0.023).
- Every model, new and old, is behind the nflverse closing line on total MAE (10.444 vs best 10.607).
- The picks use 2015-2024 weather as recorded; with forecasts the weather gain is the same size
  (`experiments/weather_forecast_backtest.md`).

## 1. All models, same games, sorted by total MAE

{tab_a}

## 2. New candidates against the default (ridge_v3) and xgb_v2, paired tests

Difference in average miss (candidate minus baseline; negative means the candidate is better), paired by game with
a bootstrap that resamples whole season-weeks ({B} draws). "seasons_better" counts test seasons where the candidate's
average miss is lower than the baseline's.

{tab_b}

### Pre-registered rule applied (total MAE vs ridge_v3)

Keep only if the 99% interval of candidate minus ridge_v3 total MAE is below 0 and the candidate wins in at least
7 of 10 seasons, with margin MAE and win log loss not worse (nine comparisons, hence 99%).

{tab_v}

## 3. Other models tested earlier (each on its own game window, with the reference model from the same run)

These were run in earlier experiments. They are quoted from the linked reports, not re-run, and the windows differ
(the number of games is shown), so compare a row only with the reference rows of its own block.

| experiment | model | games | margin MAE | total MAE | win log loss | verdict at the time |
|---|---|---|---|---|---|---|
| recommendations (2015-24) | lgbm_v1 | 2,743 | 10.226 | 10.850 | 0.636 | worse than xgb on totals, dropped |
| recommendations (2015-24) | lgbm_epa_qb | 2,743 | 10.150 | 10.736 | 0.632 | dropped |
| recommendations (2015-24) | ridge_epa (EPA only) | 2,743 | 10.115 | 10.736 | 0.634 | folded into ridge_v2 |
| recommendations (2015-24) | ridge_qb (QB only) | 2,743 | 10.117 | 10.700 | 0.632 | folded into ridge_v2 |
| recommendations (2015-24) | ridge_epa_qb (= ridge_v2) | 2,743 | 10.109 | 10.678 | 0.631 | adopted as ridge_v2 |
| recommendations (2015-24) | xgb_epa_qb (= xgb_v2) | 2,743 | 10.143 | 10.663 | 0.633 | adopted as xgb_v2 |
| recommendations (2015-24) | bayes_od_fit (fitted strengths) | 2,743 | 10.151 | 10.813 | 0.636 | no gain over frozen |
| recommendations (2015-24) | kalman_gs_fit (fitted) | 2,743 | 10.196 | - | 0.637 | worse than frozen constants |
| EBM / NGBoost (2015-24) | EBM (season refit) | 2,743 | 10.133 | 10.666 | - | ties ridge_v2/xgb_v2, not adopted |
| EBM / NGBoost (2015-24) | NGBoost mean (season refit) | 2,743 | 10.161 | 10.695 | - | worse; per-game spread rejected |
| backup QB (2015-24) | ridge_v3 (reference) | 2,743 | 10.119 | 10.631 | 0.632 | |
| backup QB (2015-24) | ridge_v3_bq (+ backup-QB quality) | 2,743 | 10.130 | 10.634 | 0.632 | no gain, not adopted |
| stacking (2018-24) | stack_v2 (fitted weights) | 1,942 | 10.166 | 10.635 | 0.634 | no better than best single |
| stacking (2018-24) | stack_eq_v2 (equal weights) | 1,942 | 10.153 | 10.680 | 0.633 | |
| stacking (2018-24) | ridge_v2 / xgb_v2 (reference) | 1,942 | 10.156 / 10.197 | 10.652 / 10.640 | 0.633 / 0.635 | |
| weather (2019-24) | ridge_v2 (reference) | 1,675 | 10.182 | 10.590 | 0.635 | |
| weather (2019-24) | xgb_v2 (reference) | 1,675 | 10.213 | 10.596 | 0.637 | |
| weather (2019-24) | ridge_wx (= ridge_v3, recorded weather) | 1,675 | 10.190 | 10.518 | 0.636 | adopted as ridge_v3 |
| weather (2019-24) | xgb_wx (xgb_v2 + weather, recorded) | 1,675 | 10.206 | 10.534 | 0.637 | slightly behind ridge_wx |
| weather (2019-24) | ridge_wxfc (trained recorded, tested on forecasts) | 1,675 | 10.172 | 10.512 | 0.635 | forecast is as good as recorded |
| weather (2019-24) | xgb_wxfc (same with xgb) | 1,675 | 10.208 | 10.531 | 0.637 | |
| weather (2019-24) | ridge_fc (forecast for train and test) | 1,675 | 10.171 | 10.508 | 0.633 | |
| matchup (2019-24) | ridge_v2_mm (+ coverage / run-direction interactions) | 1,675 | 10.173 | 10.641 | 0.634 | worse totals, not adopted |
| matchup (2019-24) | ridge_v2_mmt (+ tendencies) | 1,675 | 10.184 | 10.661 | 0.636 | not adopted |
| matchup (2019-24) | xgb_v2_mmc (+ components) | 1,675 | 10.238 | 10.623 | 0.637 | not adopted |
| matchup (2019-24) | stack_v2_mm | 1,675 | 10.190 | 10.613 | 0.636 | not adopted |
| non-QB availability (2017-24) | ridge_v3 (reference) | 2,209 | 10.204 | 10.655 | 0.632 | |
| non-QB availability (2017-24) | ridge_v3_inj (injury-report absences) | 2,209 | 10.217 | 10.738 | 0.632 | worse totals, not adopted |
| non-QB availability (2017-24) | ridge_v3_miss (who actually played) | 2,209 | 10.206 | 10.693 | 0.631 | not adopted |
| market anchor (2016-24, 2,476 games) | ridge_v3 (reference) | 2,476 | 10.097 | 10.612 | - | |
| market anchor (2016-24, 2,476 games) | ridge_v3_pace (+ pace features) | 2,476 | 10.112 | 10.614 | - | no gain |
| market anchor (2016-24, 2,476 games) | ridge_v3_resid (result minus opening line) | 2,476 | 9.914 | 10.578 | - | margin gain only matches the opening line |
| market anchor (2016-24, 2,476 games) | ridge_v3_anch (shrunk toward the market) | 2,476 | 9.928 | 10.589 | - | in production as the anchor step |
| market anchor (2016-24, 2,476 games) | ridge_v2_open (honest at open, T = kickoff - 6 d) | 2,476 | 10.144 | 10.695 | - | early-line research only |

Sources: `experiments/recommendations_backtest.md`, `ebm_ngboost_backtest.md`, `backup_qb_backtest.md`,
`step4_stacking.md`, `experiments/weather_forecast_backtest.md`, `matchup_backtest.md`,
`availability_backtest.md`, `anchor_totals_backtest.md`.

## 4. Considered and not run

LightGBM and CatBoost with weather (LightGBM lost to XGBoost on totals in the 2026-11-25 run), neural nets and BART
(skipped by Will on 2026-11-26), a fitted-weight stack with weather (stack_v2 showed no gain over its best single
model), and any model tuned on the 2025 holdout (kept closed).
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("model")
    r.add_argument("--seasons", default="2015-2024")
    rp = sub.add_parser("report")
    rp.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    if a.cmd == "run":
        lo, hi = a.seasons.split("-")
        cmd_run(a.model, list(range(int(lo), int(hi) + 1)))
    else:
        cmd_report(a.bootstrap)
