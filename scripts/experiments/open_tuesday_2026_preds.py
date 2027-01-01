"""Every model's 2026 prediction using only what was knowable on Tuesday 12:00 ET of game week (research only, 2026-12-31).

Differences from the project's locked timing, both toward what a bettor has on Tuesday:
* results count 8 hours after kickoff (the code normally waits for Wednesday noon), so last week's games are in;
* weather is the archived Open-Meteo forecast (previous-runs API, jma_gsm) already issued by Tuesday noon:
  ``*_previous_dayN`` with N = whole days from Tuesday noon to kickoff, plus one (3 for Thursday, 6 for Sunday, 7 Monday).
No 2026 injury report is visible (none exists on Tuesday; the rows also carry no timestamp). 2025 is never read.

    TABPFN_ALLOW_CPU_LARGE_DATASET=true python scripts/experiments/open_tuesday_2026_preds.py --out <csv>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "true")

import totals_models_compare as tc
from by_year_table import BL, COMBOS, COMBOS_W
from nfl_market.data.games import _read_raw, load_games
from nfl_market.data.stadiums import STADIUMS, venue_kind
from nfl_market.holdout import is_holdout
from nfl_market.models.bayesian import BayesianStrengthModel, KalmanMarginModel
from nfl_market.models.constant import ConstantModel
from nfl_market.models.elo import EloModel
from nfl_market.models.folds import season_folds, week_origins
from nfl_market.models.ridge_model import RidgeModel, ridge_v2, ridge_v3
from nfl_market.models.runner import _blank_outcomes
from nfl_market.models.tabpfn_model import TabPFNModel
from nfl_market.models.xgb_model import XGBModel, xgb_v2, xgb_v3
from open_capable_2026_preds import hide_untimed_injuries
from open_timing_2026 import tuesday_noon

KNOWN_AFTER = pd.Timedelta(hours=8)
API = "https://previous-runs-api.open-meteo.com/v1/forecast"
VARS = ("wind_speed_10m", "temperature_2m", "precipitation")


def lead_days(kickoff: pd.Series, t: pd.Series) -> pd.Series:
    return ((kickoff - t).dt.total_seconds() // 86400 + 1).clip(1, 7).astype(int)


def fetch(stadium: str, kickoff: pd.Timestamp, n: int, cache: Path) -> pd.DataFrame:
    """Hourly lead-``n`` forecast for one game's window (small request per game; the free API rate-limits big ones)."""
    days = (kickoff, kickoff + pd.Timedelta(hours=4))
    f = cache / f"{stadium}_{kickoff:%Y%m%d%H}_d{n}.json"
    if not f.exists():
        lat, lon = STADIUMS[stadium]
        url = (f"{API}?latitude={lat}&longitude={lon}&hourly={','.join(f'{v}_previous_day{n}' for v in VARS)}"
               f"&wind_speed_unit=mph&temperature_unit=fahrenheit&precipitation_unit=mm&timezone=UTC&models=jma_gsm"
               f"&start_date={days[0]:%Y-%m-%d}&end_date={days[1]:%Y-%m-%d}")
        for attempt in range(8):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (fixed https host)
                    f.write_bytes(r.read())
                break
            except urllib.error.HTTPError as e:
                body = e.read()[:200]
                if e.code != 429 or b"Daily" in body or attempt == 7:   # a used-up daily quota: stop, do not retry
                    raise SystemExit(f"forecast request failed: {e.code} {body!r}") from e
                time.sleep(65 + 30 * attempt)   # busy service: back off, longer each time
            except (urllib.error.URLError, ConnectionError, TimeoutError):   # dropped connection, not a refusal
                if attempt == 7:
                    raise
                time.sleep(15 * (attempt + 1))
        time.sleep(0.5)
    h = pd.DataFrame(json.loads(f.read_text())["hourly"])
    h["time"] = pd.to_datetime(h["time"], utc=True)
    return h.set_index("time").sort_index()


def forecasts(games: pd.DataFrame, cache: Path) -> pd.DataFrame:
    """``game_forecasts``-shaped rows for every outdoor 2026 game, each from the run already out on Tuesday noon."""
    cache.mkdir(parents=True, exist_ok=True)
    sid = _read_raw(None)[["game_id", "stadium_id"]].set_index("game_id")["stadium_id"]
    g = games[games.season == 2026]
    lead = lead_days(g.kickoff_utc, g.prediction_time_utc)
    rows, missing = [], []
    for r, n in zip(g.itertuples(), lead):
        s = sid.get(r.game_id)
        roof = "" if pd.isna(r.roof) else str(r.roof).lower()
        if venue_kind(s, roof) == "roofed":
            continue
        if s not in STADIUMS:
            missing.append(r.game_id)
            continue
        h = fetch(s, r.kickoff_utc, n, cache)
        k = r.kickoff_utc.floor("h")
        w = h.loc[k:k + pd.Timedelta(hours=3), [f"{v}_previous_day{n}" for v in VARS]]
        if len(w) < 4 or w.isna().any().any():
            missing.append(r.game_id)
            continue
        rows.append({"game_id": r.game_id, "outdoor": True, "fc_wind_mph": float(w.iloc[:, 0].mean()),
                     "fc_temp_f": float(w.iloc[:, 1].mean()), "fc_precip_mm": float(w.iloc[:, 2].sum())})
    # a game without a forecast would silently fall back to the weather recorded at the game
    if missing:
        raise SystemExit(f"no Tuesday forecast for: {missing}")
    print(f"Tuesday forecasts: {len(rows)} outdoor games; lead days {lead.value_counts().sort_index().to_dict()}", flush=True)
    return pd.DataFrame(rows)


def save(p: pd.DataFrame, games: pd.DataFrame, out: str) -> None:
    base = {m: x.set_index("game_id")[["pred_margin", "pred_total"]] for m, x in p.groupby("model_id")}
    for name, parts in {**BL, **COMBOS, **COMBOS_W}.items():
        m = sum(base[k] for k in parts) / len(parts)
        p = pd.concat([p, m.reset_index().assign(model_id=name)], ignore_index=True)
    t = games.set_index("game_id")["prediction_time_utc"]
    p["made_utc"] = p.game_id.map(t).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    p["src"] = "Tuesday noon"
    p.sort_values(["game_id", "model_id"]).to_csv(out, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=str(ROOT / "data" / "raw" / "forecasts_tuesday_2026"))
    a = ap.parse_args()
    hide_untimed_injuries()
    g = load_games()
    g = g[(g.season < 2026) | g.home_score.notna()].reset_index(drop=True)
    assert not is_holdout(g["game_id"]).any()
    g["label_available_at_utc"] = (g["kickoff_utc"] + KNOWN_AFTER).where(g["home_score"].notna())
    g["prediction_time_utc"] = g["kickoff_utc"].map(tuesday_noon)
    fc = forecasts(g, Path(a.cache))
    by_id = g.set_index("game_id", drop=False)
    models = [ConstantModel(), EloModel(), KalmanMarginModel(), BayesianStrengthModel(), RidgeModel(), XGBModel(),
              ridge_v2(), xgb_v2(), ridge_v3(fc), xgb_v3(fc)]
    for name in ("xgb_v3_shallow", "xgb_v3_deep", "xgb_v3_huber", "ridge_v3_int"):
        m = tc.build(name)
        m.forecasts = fc
        models.append(m)
    tab = TabPFNModel("tabpfn_v2_wk", forecasts=fc)
    out = []
    for o in week_origins(g, season_folds(g, [2026])[0]):
        t0 = time.time()
        train = by_id.loc[sorted(o.train_game_ids)].reset_index(drop=True)
        test = _blank_outcomes(by_id.loc[sorted(o.test_game_ids)].reset_index(drop=True))
        assert train["label_available_at_utc"].max() < test["prediction_time_utc"].min()
        preds = [(m.model_id, m.fit(train).predict(test)) for m in models]
        tab.fit(train)
        preds.append(("tabpfn_v2_wk", tab.predict(test)))
        preds.append(("tabpfn_v2", tab.predict(test, train_seasons=(2017, 2024))))
        for name, p in preds:
            out.append(p[["game_id", "pred_margin", "pred_total"]].assign(model_id=name))
        prior = train[train.season == 2026]
        print(f"week {o.week}: train {len(train)} (2026 weeks in: {sorted(prior.week.unique().tolist())[-2:]}) "
              f"test {len(test)} {time.time() - t0:.0f}s", flush=True)
        save(pd.concat(out, ignore_index=True), g, a.out)


if __name__ == "__main__":
    main()
