"""Save every tracked model's raw margin and total for the games coming up (the weekly shadow ledger).

Requested by Will (2026-12-10): ``tabpfn_v2_wk`` is paper-tracked on over/unders and ``blend_rx3`` on point spreads for
the rest of 2026; every other model is shadow-tracked, which means this file records what each one said before kickoff
and the season-end report scores them all against the same lines. Paper only; nothing here places a wager.

    python scripts/shadow_track.py --days 7 --weather-dir /tmp/weather --out-dir /mnt/project-files/market-hawk/picks/shadow

Run it at every picks refresh after ``price_slate.py`` (it reads the same nflverse panels and stadium forecasts).
It writes ``shadow_<UTC time>.json``; ``shadow_results.py`` uses, for each game, the latest file saved at least 15
minutes before kickoff, the same rule as the picks ledger. Setup is the one used in the backtests: train on every game
labelled before now (1999-2024 plus finished 2026 games; 2025 is never loaded), forecast weather for the games being
predicted, models refit from scratch each run. TabPFN needs ``pip install tabpfn==10.3.0`` and the Hugging Face
weights; if it cannot run, the other models are still saved and the failure is printed.

Models: constant_v1, elo_v1, kalman_gs_v1, bayes_od_v1, ridge_v1/v2/v3, ridge_v3_int, xgb_v1/v2/v3 plus huber, shallow
and deep variants, tabpfn_v2 (fit once on 2017-2024), tabpfn_v2_wk (refit on the previous 8 seasons plus finished games of
this season), the blends blend_rx3/rx2/rxe3 and the equal-weight combinations c1-c6, c1w, c2w, c3w, c6w.
Added 2026-12-22 at Will's request: tft_v1 (``shadow_tft.py``) and xgb_v3_huber_35, which is xgb_v3_huber on xgboost 3.5
(3.5.0 changed the huber loss; every other model stays on the older version pinned in pyproject.toml). The second one runs in a
separate process against a side install, ``pip install --no-deps --target /tmp/xgb35 xgboost==3.5.0``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "experiments")]

import numpy as np
import pandas as pd

from nfl_market.data.games import load_games
from nfl_market.holdout import exclude_holdout

BASE = ("constant_v1", "elo_v1", "kalman_gs_v1", "bayes_od_v1", "ridge_v1", "ridge_v2", "ridge_v3", "ridge_v3_int",
        "xgb_v1", "xgb_v2", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow", "xgb_v3_deep")
TABPFN = ("tabpfn_v2", "tabpfn_v2_wk")
TFT, XGB_NEW = "tft_v1", "xgb_v3_huber_35"
XGB_NEW_SOURCE, XGB_NEW_VERSION = "xgb_v3_huber", "3.5."
EXTERNAL = {"ridge_v2", "ridge_v3", "ridge_v3_int", "xgb_v2", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow", "xgb_v3_deep"}
COMBOS = {
    "blend_rx3": ("ridge_v3", "xgb_v3"), "blend_rx2": ("ridge_v3", "xgb_v2"), "blend_rxe3": ("ridge_v3", "xgb_v3", "elo_v1"),
    "c1": ("ridge_v3", "xgb_v3", "tabpfn_v2"), "c2": ("xgb_v3", "tabpfn_v2"), "c3": ("ridge_v3", "tabpfn_v2"),
    "c4": ("xgb_v3", "xgb_v3_huber", "xgb_v3_shallow"),
    "c5": ("ridge_v3", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow"),
    "c6": ("ridge_v3", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow", "tabpfn_v2"),
    "c1w": ("ridge_v3", "xgb_v3", "tabpfn_v2_wk"), "c2w": ("xgb_v3", "tabpfn_v2_wk"), "c3w": ("ridge_v3", "tabpfn_v2_wk"),
    "c6w": ("ridge_v3", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow", "tabpfn_v2_wk"),
}


def build(name: str):
    from nfl_market.models.bayesian import BayesianStrengthModel, KalmanMarginModel
    from nfl_market.models.constant import ConstantModel
    from nfl_market.models.elo import EloModel
    from nfl_market.models.ridge_model import RidgeModel, ridge_v2, ridge_v3
    from nfl_market.models.xgb_model import XGBModel, xgb_v2

    if name == "constant_v1":
        return ConstantModel()
    if name == "elo_v1":
        return EloModel()
    if name == "kalman_gs_v1":
        return KalmanMarginModel()
    if name == "bayes_od_v1":
        return BayesianStrengthModel()
    if name == "ridge_v1":
        return RidgeModel()
    if name == "ridge_v2":
        return ridge_v2()
    if name == "ridge_v3":
        return ridge_v3()
    if name == "xgb_v1":
        return XGBModel()
    if name == "xgb_v2":
        return xgb_v2()
    import totals_models_compare as tc  # xgb_v3 and its variants, ridge_v3_int
    return tc.build(name)


def fit_predict(model, games: pd.DataFrame, as_of: pd.Timestamp, upcoming: pd.DataFrame, forecasts, **kw) -> pd.DataFrame:
    train = games[games["label_available_at_utc"].notna() & (games["label_available_at_utc"] < as_of)]
    test = upcoming.copy()
    test["home_score"] = float("nan")
    test["away_score"] = float("nan")
    test["label_available_at_utc"] = pd.NaT
    if forecasts is not None and hasattr(model, "set_forecasts"):
        model.set_forecasts(forecasts)
    return model.fit(train.reset_index(drop=True)).predict(test.reset_index(drop=True), **kw)


def combine(preds: dict[str, dict[str, tuple[float, float]]], parts: tuple[str, ...], gid: str):
    """Equal-weight mean of the parts' margin and total; a number is NaN unless every part has one."""
    out = []
    for k in (0, 1):
        v = [preds[p].get(gid, (np.nan, np.nan))[k] if p in preds else np.nan for p in parts]
        out.append(float(np.mean(v)) if np.all(np.isfinite(v)) else float("nan"))
    return tuple(out)


def xgb_new_predictions(a, as_of: pd.Timestamp) -> dict[str, tuple[float, float]]:
    """xgb_v3_huber on the newer xgboost: this script again in a child process that imports the side install in ``--xgb-new-dir``."""
    if not (Path(a.xgb_new_dir) / "xgboost").is_dir():
        raise FileNotFoundError(f"no xgboost in {a.xgb_new_dir}")
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--as-of", as_of.isoformat(), "--days", str(a.days), "--out-dir", tmp,
               "--no-refresh", "--only", XGB_NEW_SOURCE]
        for flag, v in (("--weather-dir", a.weather_dir), ("--nflweather-dir", a.nflweather_dir)):
            cmd += [flag, v] if v else []
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in (a.xgb_new_dir, os.environ.get("PYTHONPATH")) if x))
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        files = list(Path(tmp).glob("shadow_*.json"))
        if r.returncode or not files:
            raise RuntimeError(f"child run failed: {(r.stderr or r.stdout)[-500:]}")
        d = json.loads(files[0].read_text())
    if not str(d["xgboost"]).startswith(XGB_NEW_VERSION):
        raise RuntimeError(f"child run used xgboost {d['xgboost']}, not {XGB_NEW_VERSION}x")
    if d["failed"]:
        raise RuntimeError(str(d["failed"]))
    nan = float("nan")
    return {g["id"]: tuple(nan if g["preds"][XGB_NEW_SOURCE][k] is None else g["preds"][XGB_NEW_SOURCE][k] for k in ("margin", "total"))
            for g in d["games"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--as-of", default=None, help="pricing time (UTC); default now")
    ap.add_argument("--days", type=float, default=8.0)
    ap.add_argument("--weather-dir", default=None, help="saved Open-Meteo forecasts, <stadium_id>.json")
    ap.add_argument("--nflweather-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-refresh", action="store_true", help="use the cached nflverse panels as they are")
    ap.add_argument("--only", default=None, help="comma-separated models to run (testing)")
    ap.add_argument("--xgb-new-dir", default="/tmp/xgb35", help=f"folder holding the newer xgboost, for {XGB_NEW}")
    a = ap.parse_args(argv)

    import price_slate as ps

    as_of = ps._utc(a.as_of) if a.as_of else pd.Timestamp.now(tz="UTC")
    games = exclude_holdout(load_games())
    upcoming = games[(games["kickoff_utc"] > as_of) & (games["kickoff_utc"] <= as_of + pd.Timedelta(days=a.days))
                     & games["home_score"].isna()]
    if upcoming.empty:
        print("no unplayed games in the window")
        return 0
    live = tuple(sorted(set(upcoming["season"].astype(int))))
    from nfl_market.data.nflverse_ext import EXT_DIR, TEAM_PANEL, download

    if not (a.no_refresh and (EXT_DIR / TEAM_PANEL).exists()):
        download(max(live), refresh_seasons=() if a.no_refresh else live)
    forecasts = ps.stadium_forecasts(upcoming, ":memory:", a.weather_dir, a.nflweather_dir)
    only = set(a.only.split(",")) if a.only else None
    preds: dict[str, dict[str, tuple[float, float]]] = {}
    failed: dict[str, str] = {}

    def keep(name: str, p: pd.DataFrame) -> None:
        preds[name] = {r.game_id: (float(r.pred_margin), float(r.pred_total)) for r in p.itertuples(index=False)}

    for name in BASE:
        if only and name not in only:
            continue
        t0 = time.time()
        try:
            keep(name, fit_predict(build(name), games, as_of, upcoming, forecasts))
            print(f"{name}: {time.time() - t0:.0f}s", flush=True)
        except Exception as exc:  # noqa: BLE001  one failing model must not lose the others
            failed[name] = repr(exc)
            print(f"{name} FAILED: {exc!r}", flush=True)
    if not only or only & set(TABPFN):
        t0 = time.time()
        try:
            from nfl_market.models.tabpfn_model import TabPFNModel

            m = TabPFNModel()
            train = games[games["label_available_at_utc"].notna() & (games["label_available_at_utc"] < as_of)]
            test = upcoming.copy()
            test["home_score"] = float("nan"); test["away_score"] = float("nan"); test["label_available_at_utc"] = pd.NaT
            m.set_forecasts(forecasts)
            m.fit(train.reset_index(drop=True))
            test = test.reset_index(drop=True)
            keep("tabpfn_v2_wk", m.predict(test, "tabpfn_v2_wk"))
            keep("tabpfn_v2", m.predict(test, "tabpfn_v2", train_seasons=(2017, 2024)))
            print(f"tabpfn: {time.time() - t0:.0f}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed["tabpfn"] = repr(exc)
            print(f"TabPFN FAILED: {exc!r}", flush=True)
    if not only or TFT in only:
        t0 = time.time()
        try:
            import shadow_tft

            preds[TFT] = shadow_tft.predict(games, as_of, upcoming, forecasts)
            print(f"{TFT}: {time.time() - t0:.0f}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed[TFT] = repr(exc)
            print(f"{TFT} FAILED: {exc!r}", flush=True)
    if not only or XGB_NEW in only:
        t0 = time.time()
        try:
            preds[XGB_NEW] = xgb_new_predictions(a, as_of)
            print(f"{XGB_NEW}: {time.time() - t0:.0f}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed[XGB_NEW] = repr(exc)
            print(f"{XGB_NEW} FAILED: {exc!r}", flush=True)
    for name, parts in COMBOS.items():
        if all(p in preds for p in parts):
            preds[name] = {g: combine(preds, parts, g) for g in upcoming["game_id"]}
    try:
        from importlib.metadata import version

        xgb = version("xgboost")  # the first match on sys.path, so the child run reports the side install
    except Exception:  # noqa: BLE001
        xgb = None
    out = dict(as_of=as_of.isoformat(), xgboost=xgb, failed=failed, models=sorted(preds), games=[
        dict(id=r.game_id, kick=pd.Timestamp(r.kickoff_utc).isoformat(),
             preds={m: dict(margin=None if not np.isfinite(v[r.game_id][0]) else round(v[r.game_id][0], 3),
                            total=None if not np.isfinite(v[r.game_id][1]) else round(v[r.game_id][1], 3))
                    for m, v in preds.items() if r.game_id in v})
        for r in upcoming.sort_values("kickoff_utc").itertuples(index=False)])
    d = Path(a.out_dir)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"shadow_{as_of.strftime('%Y%m%dT%H%M%SZ')}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"wrote {f}: {len(out['games'])} games, {len(preds)} models, failed: {sorted(failed) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
