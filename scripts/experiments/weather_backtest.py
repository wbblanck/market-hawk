"""Backtest of game-weather features (exploratory, 2026-11-29).

Question: do wind, cold and rain/snow at the stadium improve the production models (ridge_v2, xgb_v2), mainly
for totals, and is there anything the betting line does not already price?

Step-3 fold table (season walk-forward, test seasons 2015-2024, weekly rolling origin, T = kickoff - 24h).
2025 (holdout) and 2026 are never read.

IMPORTANT, this result is optimistic: the weather used here is what was RECORDED at the game (nflverse
``temp`` / ``wind`` in games.csv and the play-by-play ``weather`` text). At pricing time only a forecast exists,
and forecast error (largest for wind and the timing of rain) would shrink any gain. Treat the result as an
upper bound on what a forecast-based feature could do.

Pre-registered features (fixed before the first scored run, not tuned). ``outdoor`` = roof "outdoors";
dome and retractable-roof games (roof open/closed is decided on game day and nflverse gives no weather for
them) get the neutral values in brackets.

* ``wx_outdoor``   1 for outdoor stadiums                                               [0]
* ``wx_wind``      recorded wind, mph                                                   [0]
* ``wx_wind_10``   max(wind - 10, 0): extra effect of wind above 10 mph                 [0]
* ``wx_cold``      max(40 - temp F, 0): degrees below 40 F                              [0]
* ``wx_precip``    1 if the play-by-play weather text mentions rain, snow, showers, drizzle, sleet or
                   flurries, ignoring phrases with "chance", "no rain", "0%"           [0]
* Outdoor games with no recorded weather: NaN (median imputed with a missingness indicator).

Models: ``ridge_wx`` = ridge_v2 + weather; ``xgb_wx`` = xgb_v2 + weather (same a-priori settings).
Scoring: MAE, paired game-level bootstrap vs the v2 baseline (2000 draws), weather-subgroup bias, and two
market checks against the nflverse total line (close-like, capture time unknown; never a feature):
(a) beyond the line: does (pred_total - total_line) predict (total - total_line)?
(b) does recorded weather itself predict (total - total_line), i.e. does the line under-price weather?

    python -m nfl_market.data.nflverse_ext --last-season 2024   # once (EPA / QB panels for the v2 models)
    python scripts/experiments/weather_backtest.py

Forecast mode (``--forecast``, added 2026-11-29 after the recorded-weather run): the honest version. Weather at
test games is the DAY-AHEAD forecast archived by Open-Meteo's Previous Runs API (model JMA GSM, the only model
with wind and precipitation archived back to 2018; ``*_previous_day1`` = the run issued 24-47 h before the hour),
averaged over the hours kickoff .. kickoff + 2 h at the stadium (``nfl_market.data.stadiums``). Files:
``data/raw/forecasts/<stadium_id>.json.gz`` (gitignored; fetched 2026-11-29). Pre-registered before scoring:
forecast rain/snow = summed precipitation over those 3 hours >= 1.0 mm; wind, wind_10 and cold as above.
Models (test seasons 2019-2024, the seasons where forecasts exist for both training and test rows):
* ``ridge_wx`` / ``xgb_wx``      recorded weather everywhere (optimistic reference, same as above)
* ``ridge_wxfc`` / ``xgb_wxfc``  trained on recorded weather, test games use the forecast (what we could do live)
* ``ridge_fc``                   forecast weather for train and test; rows before Sep 2018 have none (NaN imputed)
The market checks are repeated with forecast weather in place of recorded weather.

    python scripts/experiments/weather_backtest.py --forecast --seasons 2019-2024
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
from nfl_market.features.external import EXTERNAL_COLUMNS  # noqa: E402
from nfl_market.holdout import is_holdout  # noqa: E402
from nfl_market.models.ridge_model import RidgeModel, ridge_v2  # noqa: E402
from nfl_market.models.runner import attach_outcomes, metrics_table, paired_bootstrap, run_walkforward  # noqa: E402
from nfl_market.models.xgb_model import XGBModel, xgb_v2  # noqa: E402

PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"
WX_CACHE = ROOT / "data" / "raw" / "nflverse_pbp_weather.parquet"
OUT_MD = ROOT / "docs" / "results" / "experiments" / "weather_backtest.md"
OUT_PRED = ROOT / "data" / "processed" / "weather_oof_predictions.parquet"
WX_COLUMNS: tuple[str, ...] = ("wx_outdoor", "wx_wind", "wx_wind_10", "wx_cold", "wx_precip")
PRECIP = re.compile(r"rain|snow|shower|drizzle|sleet|flurr", re.I)
NOT_PRECIP = re.compile(r"chance|no rain|0 ?%|0 percent", re.I)
WX: pd.DataFrame | None = None  # game_id -> weather features, set in main()
WX_FC: pd.DataFrame | None = None  # game_id -> forecast weather features (forecast mode)
FC_DIR = ROOT / "data" / "raw" / "forecasts"
FC_PRECIP_MM = 1.0
FC_HOURS = 3


def set_fc_hours(n: int) -> None:
    global FC_HOURS
    FC_HOURS = int(n)


# ------------------------------------------------------------------ data
def pbp_weather_text(seasons) -> pd.DataFrame:
    """game_id -> nflverse play-by-play ``weather`` text (first non-empty), cached."""
    have = pd.read_parquet(WX_CACHE) if WX_CACHE.exists() else pd.DataFrame(columns=["game_id", "season", "weather"])
    need = [s for s in seasons if s not in set(have["season"].astype(int))]
    parts = [have]
    for s in need:
        if s >= 2025:
            raise SystemExit("holdout seasons are never read")
        p = pd.read_parquet(PBP_URL.format(season=s), columns=["game_id", "weather"])
        w = p.dropna(subset=["weather"]).groupby("game_id", as_index=False)["weather"].first()
        w["season"] = s
        parts.append(w)
        print(f"pbp weather {s}: {len(w)} games", flush=True)
    out = pd.concat(parts, ignore_index=True)
    WX_CACHE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(WX_CACHE, index=False)
    return out


def precip_flag(text: pd.Series) -> pd.Series:
    t = text.fillna("")
    # judge only the conditions part ("Rain Temp: 45 F ..." / "Light Rain, Temp ...")
    cond = t.str.split(r"Temp|Humidity|Wind", n=1, regex=True).str[0]
    flag = cond.str.contains(PRECIP) & ~cond.str.contains(NOT_PRECIP)
    return flag.where(t.ne(""), np.nan).astype(float)


def weather_features(games: pd.DataFrame, wtext: pd.DataFrame) -> pd.DataFrame:
    g = games[["game_id", "roof", "temp", "wind"]].merge(wtext[["game_id", "weather"]], on="game_id", how="left")
    out = pd.DataFrame(index=g["game_id"].to_numpy())
    outdoor = g["roof"].astype("string").str.lower().eq("outdoors").fillna(False).to_numpy()
    wind = pd.to_numeric(g["wind"], errors="coerce").to_numpy(float)
    temp = pd.to_numeric(g["temp"], errors="coerce").to_numpy(float)
    prec = precip_flag(g["weather"]).to_numpy(float)
    out["wx_outdoor"] = outdoor.astype(float)
    out["wx_wind"] = np.where(outdoor, wind, 0.0)
    out["wx_wind_10"] = np.where(outdoor, np.maximum(wind - 10, 0), 0.0)
    out["wx_cold"] = np.where(outdoor, np.maximum(40 - temp, 0), 0.0)
    out["wx_precip"] = np.where(outdoor, prec, 0.0)
    return out


def forecast_features(games: pd.DataFrame) -> pd.DataFrame:
    """Day-ahead forecast weather per game (outdoor games with an archived forecast; others neutral/NaN)."""
    import gzip

    raw = pd.read_csv(ROOT / "data" / "raw" / "nflverse_games.csv", usecols=["game_id", "stadium_id"])
    g = games[["game_id", "roof", "kickoff_utc"]].merge(raw, on="game_id", how="left")
    outdoor = g["roof"].astype("string").str.lower().eq("outdoors").fillna(False)
    vals = {}
    for sid, grp in g[outdoor].groupby("stadium_id"):
        f = FC_DIR / f"{sid}.json.gz"
        if not f.exists():
            continue
        h = pd.DataFrame(json.load(gzip.open(f, "rt"))["hourly"])
        h["time"] = pd.to_datetime(h["time"], utc=True)
        h = h.set_index("time").sort_index()
        for gid, k in zip(grp["game_id"], grp["kickoff_utc"]):
            k = k.floor("h")
            w = h.loc[k:k + pd.Timedelta(hours=FC_HOURS - 1)]
            if len(w) < FC_HOURS or w.isna().any().any():
                continue
            vals[gid] = (w["wind_speed_10m_previous_day1"].mean(), w["temperature_2m_previous_day1"].mean(),
                         float(w["precipitation_previous_day1"].sum() >= FC_PRECIP_MM))
    out = pd.DataFrame(index=g["game_id"].to_numpy(), columns=list(WX_COLUMNS), dtype=float)
    out["wx_outdoor"] = outdoor.to_numpy(float)
    for c in ("wx_wind", "wx_wind_10", "wx_cold", "wx_precip"):
        out.loc[~outdoor.to_numpy(), c] = 0.0
    if vals:
        v = pd.DataFrame.from_dict(vals, orient="index", columns=["wind", "temp", "precip"])
        out.loc[v.index, "wx_wind"] = v["wind"]
        out.loc[v.index, "wx_wind_10"] = np.maximum(v["wind"] - 10, 0)
        out.loc[v.index, "wx_cold"] = np.maximum(40 - v["temp"], 0)
        out.loc[v.index, "wx_precip"] = v["precip"]
    return out


class WxMixin:
    """Joins the game-level weather columns onto a FeatureModel's point-in-time features.

    ``train_wx`` / ``test_wx`` name the table ("rec" = recorded, "fc" = forecast) used for training rows and
    for predicted games.
    """

    train_wx = "rec"
    test_wx = "rec"
    _predicting = False

    def predict(self, games):
        self._predicting = True
        try:
            return super().predict(games)
        finally:
            self._predicting = False

    def _all_features(self, hist, rows):
        base = super()._all_features(hist, rows)
        which = self.test_wx if self._predicting else self.train_wx
        wx = (WX if which == "rec" else WX_FC).reindex(rows["game_id"].to_numpy())
        wx.index = base.index
        return base.join(wx)


class WxRidge(WxMixin, RidgeModel):
    def __init__(self, model_id="ridge_wx", train_wx="rec", test_wx="rec"):
        super().__init__(model_id=model_id, extra=EXTERNAL_COLUMNS)
        self.features = self.features + WX_COLUMNS
        self.train_wx, self.test_wx = train_wx, test_wx


class WxXGB(WxMixin, XGBModel):
    def __init__(self, model_id="xgb_wx", train_wx="rec", test_wx="rec"):
        super().__init__(model_id=model_id, extra=EXTERNAL_COLUMNS)
        self.features = self.features + WX_COLUMNS
        self.train_wx, self.test_wx = train_wx, test_wx


# ---------------------------------------------------------------- scoring
def ols(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    XtXi = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(XtXi @ (X.T * e ** 2) @ X @ XtXi))  # HC0
    return beta, se


def beyond_line(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, d in df.groupby("model_id"):
        x = (d.pred_total - d.total_line).to_numpy()
        y = (d.total - d.total_line).to_numpy()
        beta, se = ols(y, x)
        sel = (np.abs(x) >= 1.5) & (y != 0)
        hit = np.sign(x) == np.sign(y)
        k, n = int(hit[sel].sum()), int(sel.sum())
        rows.append({"model_id": m, "n": len(d), "slope": beta[1], "slope_se": se[1], "t": beta[1] / se[1],
                     "ou_n_(|diff|>=1.5)": n, "ou_hit": k / n if n else np.nan,
                     "ou_p_vs_50%": binomtest(k, n, 0.5).pvalue if n else np.nan})
    return pd.DataFrame(rows)


def subgroup(df: pd.DataFrame) -> pd.DataFrame:
    """Mean (pred - actual) and MAE for totals, by recorded weather bucket."""
    buckets = {
        "indoor / retractable": df.wx_outdoor == 0,
        "outdoor, wind < 10": (df.wx_outdoor == 1) & (df.wx_wind < 10),
        "outdoor, wind 10-14": (df.wx_outdoor == 1) & df.wx_wind.between(10, 14.99),
        "outdoor, wind >= 15": (df.wx_outdoor == 1) & (df.wx_wind >= 15),
        "outdoor, rain/snow": (df.wx_outdoor == 1) & (df.wx_precip == 1),
        "outdoor, temp <= 32 F": (df.wx_outdoor == 1) & (df.wx_cold >= 8),
    }
    rows = []
    for name, mask in buckets.items():
        sub = df[mask]
        r = {"bucket": name, "games": int(sub.game_id.nunique())}
        line = sub.drop_duplicates("game_id").dropna(subset=["total_line"])
        r["line_bias"] = float((line.total_line - line.total).mean())
        r["line_mae"] = float((line.total_line - line.total).abs().mean())
        for m, d in sub.groupby("model_id"):
            r[f"{m}_bias"] = float((d.pred_total - d.total).mean())
            r[f"{m}_mae"] = float((d.pred_total - d.total).abs().mean())
        rows.append(r)
    return pd.DataFrame(rows)


def line_vs_weather(games: pd.DataFrame, lines: pd.DataFrame, seasons, wx=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(a) how far the line moves with weather; (b) does weather predict the line's miss?"""
    wx = WX if wx is None else wx
    d = games[games.season.isin(seasons)][["game_id", "season", "home_score", "away_score"]].merge(
        lines[["game_id", "total_line"]], on="game_id").join(wx, on="game_id")
    d["total"] = d.home_score + d.away_score
    d = d.dropna(subset=["total_line", "total"])
    out = d[(d.wx_outdoor == 1)].dropna(subset=list(WX_COLUMNS))
    X = out[["wx_wind", "wx_wind_10", "wx_cold", "wx_precip"]].to_numpy(float)
    rows = []
    for name, y in (("total_line (what the line does)", out.total_line.to_numpy(float)),
                    ("actual total", out.total.to_numpy(float)),
                    ("total - total_line (line's miss)", (out.total - out.total_line).to_numpy(float))):
        b, se = ols(y, X)
        rows.append({"outcome": name, "n": len(out), **{f"{c}": f"{b[i + 1]:+.2f} ({se[i + 1]:.2f})"
                                                       for i, c in enumerate(["wind", "wind_10", "cold", "precip"])}})
    # simple bucket view of the miss
    out = out.assign(miss=out.total - out.total_line)
    bk = pd.cut(out.wx_wind, [-1, 9.99, 14.99, 19.99, 99], labels=["<10", "10-14", "15-19", ">=20"])
    tab = out.groupby(bk, observed=True).agg(games=("miss", "size"), mean_line=("total_line", "mean"),
                                             mean_total=("total", "mean"), mean_miss=("miss", "mean"),
                                             under_rate=("miss", lambda m: float((m < 0).sum() / (m != 0).sum())))
    tab = tab.reset_index().rename(columns={"wx_wind": "wind_mph"})
    return pd.DataFrame(rows), tab


def fmt(v, nd=3):
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else f"{v:.{nd}f}"
    return str(v)


def md(df: pd.DataFrame, nd=3) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(fmt(v, nd) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


PAIRS = [("ridge_wx", "ridge_v2"), ("xgb_wx", "xgb_v2")]
FC_PAIRS = [("ridge_wx", "ridge_v2"), ("ridge_wxfc", "ridge_v2"), ("ridge_fc", "ridge_v2"), ("xgb_wx", "xgb_v2"),
            ("xgb_wxfc", "xgb_v2"), ("ridge_wxfc", "ridge_wx")]


def main():
    global WX, WX_FC
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="2015-2024")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--forecast", action="store_true", help="add the day-ahead forecast variants")
    ap.add_argument("--fc-hours", type=int, default=FC_HOURS,
                    help="hourly forecast values averaged from the kickoff hour (3 = first three hours, 4 = whole game)")
    args = ap.parse_args()
    set_fc_hours(args.fc_hours)
    a, _, b = args.seasons.partition("-")
    seasons = list(range(int(a), int(b or a) + 1))
    if max(seasons) >= 2025:
        raise SystemExit("test seasons must be <= 2024 (2025 is the locked holdout)")
    t0 = time.time()
    games = load_games(include_weather=True)
    games = games[games.season <= max(seasons)].reset_index(drop=True)
    assert not is_holdout(games["game_id"]).any()
    wtext = pbp_weather_text(sorted(games.season.unique()))
    WX = weather_features(games, wtext)
    pairs = PAIRS
    models = [ridge_v2(), WxRidge(), xgb_v2(), WxXGB()]
    if args.forecast:
        global OUT_MD, OUT_PRED
        sfx = "" if FC_HOURS == 3 else f"_{FC_HOURS}h"
        OUT_MD = OUT_MD.with_name(f"weather_forecast_backtest{sfx}.md")
        OUT_PRED = OUT_PRED.with_name(f"weather_fc_oof_predictions{sfx}.parquet")
        WX_FC = forecast_features(games)
        models += [WxRidge("ridge_wxfc", "rec", "fc"), WxRidge("ridge_fc", "fc", "fc"), WxXGB("xgb_wxfc", "rec", "fc")]
        pairs = FC_PAIRS
    preds = run_walkforward(games, models, seasons, verbose=True)
    preds.attrs = {}
    OUT_PRED.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(OUT_PRED, index=False)

    lines = load_nflverse_lines()
    df = attach_outcomes(preds, games).merge(lines[["game_id", "total_line"]], on="game_id", how="left")
    df = df.join(WX, on="game_id")
    pooled = metrics_table(preds, games, by=("model_id",))
    boots = []
    for cand, base in pairs:
        for metric in ("abs_total", "abs_margin", "logloss_win"):
            boots.append(paired_bootstrap(preds, games, cand, base, metric, B=args.bootstrap))
    outdoor_ids = set(WX.index[(WX.wx_outdoor == 1) & (WX.wx_wind >= 15)])
    windy = preds[preds.game_id.isin(outdoor_ids)]
    for cand, base in pairs:
        r = paired_bootstrap(windy, games, cand, base, "abs_total", B=args.bootstrap)
        boots.append({**r, "metric": "abs_total (outdoor, wind >= 15 only)"})
    boots = pd.DataFrame(boots)
    bl = beyond_line(df.dropna(subset=["total_line"]))
    sg = subgroup(df)
    lw, lwt = line_vs_weather(games, lines, seasons)
    fc_md = []
    if args.forecast:
        flw, flwt = line_vs_weather(games, lines, seasons, WX_FC)
        tg = games.loc[games.season.isin(seasons), "game_id"]
        a, b = WX.reindex(tg), WX_FC.reindex(tg)
        m = (a.wx_outdoor == 1) & a.wx_wind.notna() & b.wx_wind.notna()
        agree = {"outdoor games with both": int(m.sum()),
                 "corr(forecast wind, recorded wind)": round(float(a.wx_wind[m].corr(b.wx_wind[m])), 3),
                 "mean recorded wind": round(float(a.wx_wind[m].mean()), 2),
                 "mean forecast wind": round(float(b.wx_wind[m].mean()), 2),
                 "forecast rain/snow share": round(float(b.wx_precip[m].mean()), 3),
                 "recorded rain/snow share": round(float(a.wx_precip[m].mean()), 3),
                 "both rain/snow": int(((a.wx_precip == 1) & (b.wx_precip == 1))[m].sum())}
        # windy bucket by forecast
        fwindy = set(WX_FC.index[(WX_FC.wx_outdoor == 1) & (WX_FC.wx_wind >= 15)])
        fb = []
        for cand, base in pairs:
            r = paired_bootstrap(preds[preds.game_id.isin(fwindy)], games, cand, base, "abs_total", B=args.bootstrap)
            fb.append({**r, "metric": "abs_total (FORECAST wind >= 15 only)"})
        dff = df.drop(columns=list(WX_COLUMNS)).join(WX_FC, on="game_id")
        fc_md = [
            "## Forecast vs recorded weather (test games)", "", f"{json.dumps(agree)}", "",
            "## Bootstrap on games with forecast wind >= 15 mph", "", md(pd.DataFrame(fb), 4), "",
            "## Totals bias and MAE by FORECAST weather", "", md(subgroup(dff), 2), "",
            "## Does the line already price the FORECAST? (outdoor test games)", "",
            "Same regression as above with day-ahead forecast weather. This is the honest edge test: it uses only"
            " what was known a day before kickoff.", "", md(flw), "", md(flwt, 2), "",
        ]

    test = WX.loc[WX.index.isin(games.loc[games.season.isin(seasons), "game_id"])]
    od = test[test.wx_outdoor == 1]
    cov = {"test games": len(test), "outdoor": len(od),
           "outdoor with wind/temp": int(od.wx_wind.notna().sum()),
           "outdoor with weather text": int(od.wx_precip.notna().sum()),
           "outdoor rain/snow": int((od.wx_precip == 1).sum()),
           "outdoor wind >= 15": int((od.wx_wind >= 15).sum())}

    lines_md = [
        "# Weather backtest (exploratory)", "",
        f"Generated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by `python scripts/experiments/weather_backtest.py`."
        f" Runtime {time.time() - t0:.0f}s. Test seasons {seasons[0]}-{seasons[-1]} on the step-3 fold table"
        " (weekly rolling origin, T = kickoff - 24h). 2025 (holdout) and 2026 were not read.", "",
        "**Optimistic by construction:** the weather here is what was recorded at the game, not a forecast"
        " available at pricing time. Pre-registered settings are in the script docstring.", "",
        f"Coverage: {json.dumps(cov)}", "",
        "## Pooled, all test seasons", "", md(pooled), "",
        "## Paired bootstrap (candidate minus baseline; negative = candidate better)", "", md(boots, 4), "",
        "## Totals bias and MAE by recorded weather (bias = mean of prediction - actual)", "", md(sg, 2), "",
        "## Totals beyond the line", "",
        "Regression of (total - total_line) on (pred_total - total_line), nflverse total_line (close-like, capture"
        " time unknown). O/U hit counts games where the model differs from the line by >= 1.5 points, pushes"
        " excluded.", "", md(bl), "",
        "## Does the line already price weather? (outdoor test games, OLS, HC0 SE in brackets)", "",
        "Coefficients per unit: wind per mph, wind_10 per mph above 10, cold per degree below 40 F, precip"
        " rain/snow flag. A coefficient near zero in the last row means the line already prices that factor.", "",
        md(lw), "", md(lwt, 2), "",
        *fc_md,
    ]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines_md))
    print("wrote", OUT_MD)


if __name__ == "__main__":
    main()
