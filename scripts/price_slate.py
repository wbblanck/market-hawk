"""Price the upcoming NFL slate and write fair prices to the ``fair_prices`` DuckDB table.

Usage::

    python scripts/price_slate.py [--as-of 2026-11-19T18:00Z] [--days 8] [--model default|elo_v1|ridge_v1|ridge_v2|ridge_v3|xgb_v2|stack_v2]
                                  [--oof data/processed/step3_oof_predictions.parquet] [--record-bets] [--db PATH]

Steps (all point in time at ``--as-of``, default now):

1. Fit the game model on every labelled, non-holdout game with ``label_available_at_utc < as_of``
   and predict the unplayed games kicking off in ``(as_of, as_of + days]``.
2. Fit the default distributions (margin ``k1``, total ``t``) on the OOF predictions of the
   same model(s) with prediction and label times before ``as_of``.
3. Price every line seen in stored quotes for those games, plus a +-3 point ladder around
   the model's own implied lines, and append to ``fair_prices``.
4. ``--record-bets``: compute edges on the stored quotes, size paper stakes
   (``settings.stake_policy()``) and append them to the paper bet log. Paper only.
   Bad-weather guard (``nfl_market.data.weather``): no total bets on outdoor games whose stadium forecast
   shows wind >= 15 mph or >= 1 mm of rain/snow over kickoff to kickoff + 3 h (or, with --nflweather-dir, NFLWeather says
   rain or wind), because the models do not use
   weather yet. ``--weather-dir`` reads saved Open-Meteo JSON (``<stadium_id>.json``) instead of fetching;
   ``--weather off`` disables the guard. Forecasts are written to ``weather_forecasts.csv`` next to the db.

Market anchor (Will approved 2026-11-29, ``nfl_market.markets.anchor``): before pricing, each game's predicted
margin and total are shrunk toward the median market line in the stored quotes, ``market + w * (model - market)``,
w from the walk-forward backtest (about 0.12 margin / 0.07 total at kickoff rising to 0.28 / 0.47 six days out),
because the model's raw disagreement with the line is mostly noise (docs/results/experiments/
anchor_totals_findings.md). ``--anchor off`` prices the raw model. Raw and anchored numbers are written to
``model_predictions.csv`` next to the db (the picks page reads it for the early-totals test).

``--model default`` takes ``pred_margin`` from ``ridge_v3`` and ``pred_total`` from ``xgb_tabpfn``, the plain average of the
``xgb_v3`` and ``tabpfn_v2`` totals (Will, 2026-12-24; docs/results/experiments/rejudge_changes.md). When TabPFN cannot
run, every total in the run comes from ``xgb_v3`` alone and the output says so. ``--model ridge_v3`` prices both from
ridge_v3, as before. ridge_v3 is ridge_v2 plus
game weather (default since 2026-11-29: with day-ahead forecasts it cut totals error by 0.08 points over ridge_v2 in
2019-2024, docs/results/experiments/weather_forecast_backtest.md); ridge_v2 = ridge_v1 plus nflverse EPA and
pre-game QB status, docs/results/experiments/recommendations_backtest.md). Both models take the stadium
forecasts fetched for the guard below (also with ``--weather off``); an outdoor game with no forecast gets
NaN weather (median-imputed). Before fitting, the nflverse
play-by-play and injury panels are refreshed for the live season (``nfl_market.data.nflverse_ext``), so the
injury report used is the one published at pricing time. Each price row's ``model_id`` names the model that
produced it. ``stack_v2`` is used only if
``nfl_market.models.stacking.StackModel`` is importable; its distributions are fit on
``data/processed/step4_stack_predictions.parquet`` when that exists.

Caveat (locked holdout): the 2025 season is never loaded, so the forward model is trained
on 1999-2024 plus the completed 2026 games, with a one-season gap. Elo carries 2024
ratings (regressed at the season boundary) straight into 2026; ratings are staler than a
model that saw 2025 would be. Prices are research output, not betting advice.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from nfl_market.config import settings
from nfl_market.data.games import load_games
from nfl_market.data.store import MarketStore
from nfl_market.holdout import exclude_holdout
from nfl_market.markets.bet_log import BetLogStore
from nfl_market.markets.edges import compute_edges
from nfl_market.markets.pricing import (
    append_fair_prices,
    fit_default_distributions,
    ladder_lines,
    price_frame,
    read_fair_prices,
)
from nfl_market.markets.staking import size_stakes
from nfl_market.models.runner import attach_outcomes

STEP3_OOF = ROOT / "data" / "processed" / "step3_oof_predictions.parquet"
STACK_OOF = ROOT / "data" / "processed" / "step4_stack_predictions.parquet"
DEFAULT_MODEL = "ridge_v3"
#: with ``--model default`` over/unders come from this model, spreads and moneylines from DEFAULT_MODEL
DEFAULT_TOTAL_MODEL = "xgb_tabpfn"
#: the two halves of DEFAULT_TOTAL_MODEL; the first one prices alone when TabPFN cannot run
TOTAL_PARTS = ("xgb_v3", "tabpfn_v2")
#: models that read the nflverse play-by-play / injury panels
EXTERNAL_MODELS = {"ridge_v2", "ridge_v3", "xgb_v2", "xgb_v3", "stack_v2"}
#: models that take stadium forecasts for the games they price
WEATHER_MODELS = {"ridge_v3", "xgb_v3", "tabpfn_v2"}


def _utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def make_model(model_id: str):
    if model_id == "elo_v1":
        from nfl_market.models.elo import EloModel
        return EloModel()
    if model_id == "ridge_v1":
        from nfl_market.models.ridge_model import RidgeModel
        return RidgeModel()
    if model_id == "ridge_v2":
        from nfl_market.models.ridge_model import ridge_v2
        return ridge_v2()
    if model_id == "ridge_v3":
        from nfl_market.models.ridge_model import ridge_v3
        return ridge_v3()
    if model_id == "xgb_v2":
        from nfl_market.models.xgb_model import xgb_v2
        return xgb_v2()
    if model_id == "xgb_v3":
        from nfl_market.models.xgb_model import xgb_v3
        return xgb_v3()
    if model_id == "tabpfn_v2":  # one fit on 2017-2024, the version in the backtests
        from nfl_market.models.tabpfn_model import TabPFNModel
        return TabPFNModel("tabpfn_v2", train_seasons=(2017, 2024))
    if model_id == "stack_v2":
        try:
            from nfl_market.models.stacking import StackModel
        except ImportError as exc:  # agent 2's module may be absent
            raise SystemExit(f"stack_v2 unavailable: {exc}")
        return StackModel.from_weights_file()
    raise SystemExit(f"unknown model {model_id!r}")


def forward_predictions(games: pd.DataFrame, model_id: str, as_of: pd.Timestamp, upcoming: pd.DataFrame,
                        forecasts: pd.DataFrame | None = None) -> pd.DataFrame:
    """Fit ``model_id`` on games labelled before ``as_of``; predict ``upcoming`` with outcomes blanked.

    ``forecasts`` (``data.weather.game_forecasts``) feed the weather columns of ``WEATHER_MODELS``.
    """
    train = games[games["label_available_at_utc"].notna() & (games["label_available_at_utc"] < as_of)]
    test = upcoming.copy()
    test["home_score"] = float("nan")
    test["away_score"] = float("nan")
    test["label_available_at_utc"] = pd.NaT
    model = make_model(model_id)
    if model_id in WEATHER_MODELS and forecasts is not None:
        model.set_forecasts(forecasts)
    p = model.fit(train.reset_index(drop=True)).predict(test.reset_index(drop=True))
    p = p.copy()
    p["model_id"] = model_id
    p["fold_id"] = "forward"
    p["prediction_time_utc"] = as_of
    p["train_end_utc"] = pd.to_datetime(train["label_available_at_utc"], utc=True).max()
    return p


def build_predictions(games, model: str, as_of, upcoming, forecasts=None) -> tuple[pd.DataFrame, str, str]:
    """One prediction row per game. Returns (preds, margin_model_id, total_model_id)."""
    if model == "default":
        p = forward_predictions(games, DEFAULT_MODEL, as_of, upcoming, forecasts)
        xgb, tab = TOTAL_PARTS
        t = forward_predictions(games, xgb, as_of, upcoming, forecasts).set_index("game_id")
        p["raw_total_ridge_v3"] = p["pred_total"]
        for c in ("pred_total", "pred_total_sd"):
            if c in p and c in t:
                p[c] = p["game_id"].map(t[c])
        if p["pred_total"].isna().any():
            raise ValueError(f"{xgb} gave no total for {p.loc[p['pred_total'].isna(), 'game_id'].tolist()}")
        p["raw_total_xgb_v3"] = p["pred_total"]
        total_id = xgb
        try:
            s = p["game_id"].map(forward_predictions(games, tab, as_of, upcoming, forecasts).set_index("game_id")["pred_total"])
            if s.isna().any():
                raise ValueError(f"no total for {p.loc[s.isna(), 'game_id'].tolist()}")
            p["raw_total_tabpfn_v2"] = s
            p["pred_total"] = (p["raw_total_xgb_v3"] + s) / 2.0
            total_id = DEFAULT_TOTAL_MODEL
            print(f"over/unders: average of {xgb} and {tab} for {len(p)} games")
        except Exception as exc:  # noqa: BLE001  one missing half must not stop the picks; all games switch together
            print(f"WARNING: TabPFN could not run ({exc!r}); all over/unders come from {xgb} alone. Say so in the summary.")
        p["total_model_id"] = total_id
        return p, DEFAULT_MODEL, total_id
    p = forward_predictions(games, model, as_of, upcoming, forecasts)
    p["total_model_id"] = model
    return p, model, model


def add_blend_totals(preds: pd.DataFrame, games, as_of, upcoming, forecasts) -> pd.DataFrame:
    """Tracker only (Will, 2026-12-10): raw xgb_v3 total and the equal-weight ridge_v3 + xgb_v3 blend total.

    Never used for pricing or bets. Fit failures are reported and leave the columns out, so the main run still works.
    With the default model both totals are already there (``raw_total_ridge_v3`` and ``raw_total_xgb_v3``).
    """
    if "raw_total_ridge_v3" in preds:
        out = preds.copy()
        out["raw_total_blend"] = (out["raw_total_ridge_v3"] + out["raw_total_xgb_v3"]) / 2.0
        return out
    try:
        x = forward_predictions(games, "xgb_v3", as_of, upcoming, forecasts)
    except Exception as exc:  # noqa: BLE001  the tracker must never block the real picks
        print(f"blend tracker skipped: xgb_v3 failed ({exc!r})")
        return preds
    x = x.set_index("game_id")["pred_total"]
    out = preds.copy()
    out["raw_total_xgb_v3"] = out["game_id"].map(x)
    out["raw_total_blend"] = (out["pred_total"] + out["raw_total_xgb_v3"]) / 2.0
    print(f"blend tracker: ridge_v3 + xgb_v3 totals for {int(out['raw_total_blend'].notna().sum())} games")
    return out


def oof_with_outcomes(path: Path, games: pd.DataFrame) -> pd.DataFrame:
    oof = pd.read_parquet(path)
    out = attach_outcomes(oof, games)
    return out.merge(games[["game_id", "label_available_at_utc"]], on="game_id", how="left")


def quote_lines(quotes: pd.DataFrame, game_ids) -> pd.DataFrame:
    if quotes.empty:
        return pd.DataFrame(columns=["game_id", "market", "selection", "line"])
    q = quotes[quotes["event_id"].isin(set(game_ids)) & quotes["market"].isin(["spread", "total"])]
    return q.rename(columns={"event_id": "game_id"})[["game_id", "market", "selection", "line"]].drop_duplicates()


def stadium_forecasts(upcoming: pd.DataFrame, db: str, weather_dir: str | None,
                      nflweather_dir: str | None = None) -> pd.DataFrame:
    """Forecast per upcoming game (``data.weather.game_forecasts``), saved as weather_forecasts.csv by the db.

    With ``nflweather_dir`` the guard flag also uses NFLWeather (``data.nflweather``): bad weather if either source
    says so. The model's weather inputs stay the Open-Meteo values.
    """
    from nfl_market.data import nflweather
    from nfl_market.data.games import _read_raw
    from nfl_market.data.stadiums import resolve_venues
    from nfl_market.data.weather import game_forecasts

    sid = resolve_venues(_read_raw(None))
    fc = game_forecasts(upcoming, sid, weather_dir=weather_dir)
    if nflweather_dir is not None:
        nw = nflweather.game_flags(fc["game_id"], nflweather_dir)
        print(f"NFLWeather: {len(nw)} of {int(fc['outdoor'].sum())} outdoor games read, "
              f"{int(nw['nw_bad_weather'].sum())} bad weather")
        fc = nflweather.combine(fc, nw)
    if db != ":memory:":
        fc.to_csv(Path(db).with_name("weather_forecasts.csv"), index=False)
    for r in fc[fc["bad_weather"] | fc["weather_unknown"]].itertuples(index=False):
        print(f"weather {r.game_id}: {r.weather_note}")
    return fc


def weather_guard(edges: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    """Drop total-market edges of bad-weather outdoor games."""
    from nfl_market.data.weather import drop_bad_weather_totals

    kept = drop_bad_weather_totals(edges, fc)
    print(f"weather guard: {int(fc['bad_weather'].sum())} bad-weather games, {int(fc['weather_unknown'].sum())} "
          f"outdoor games without a forecast, {len(edges) - len(kept)} model total edges dropped (those games get a paper under instead)")
    return kept


def side_bet_edges(edges: pd.DataFrame, side_bets: str = "spread") -> pd.DataFrame:
    """Drop moneyline candidates before staking when side bets are spread-only (totals untouched)."""
    if side_bets == "best" or edges is None or edges.empty:
        return edges
    return edges[edges["market"] != "moneyline"].reset_index(drop=True)


def size_run(edges: pd.DataFrame, margin_id: str, total_id: str, policy, existing: pd.DataFrame) -> pd.DataFrame:
    """Stakes for this run's prices: spreads and moneylines from ``margin_id``, totals from ``total_id``.

    Both are sized in one pass, so the per-game and per-week caps cover them together. ``model_id`` on each bet
    stays the model that priced it.
    """
    if edges is None or edges.empty:
        return pd.DataFrame()
    want = edges["market"].map(lambda m: total_id if m == "total" else margin_id)
    e = edges[edges["model_id"] == want]
    s = size_stakes(e.assign(model_id="run"), policy, existing)
    s = s[s["stake_units"] > 0].reset_index(drop=True)
    return s.assign(model_id=s["market"].map(lambda m: total_id if m == "total" else margin_id))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--as-of", default=None, help="pricing time (UTC); default now")
    ap.add_argument("--days", type=float, default=8.0, help="price games kicking off within this many days")
    ap.add_argument("--model", default="default",
                    choices=["default", "elo_v1", "ridge_v1", "ridge_v2", "ridge_v3", "xgb_v2", "xgb_v3", "stack_v2"])
    ap.add_argument("--track-blend", choices=("on", "off"), default="on",
                    help="also fit xgb_v3 and write the raw ridge_v3 + xgb_v3 blend total to model_predictions.csv "
                         "for the separate blend tracker on the picks page (Will, 2026-12-10); never used for pricing")
    ap.add_argument("--no-refresh", action="store_true", help="use the cached nflverse panels as they are")
    ap.add_argument("--oof", default=None, help="OOF predictions for the distribution fit")
    ap.add_argument("--db", default=settings.database_path)
    ap.add_argument("--record-bets", action="store_true", help="size and record paper bets on current edges")
    ap.add_argument("--side-bets", choices=("spread", "best"), default="spread",
                    help="paper side bets: spread only (default, Will 2026-11-29) or the higher-EV of spread and "
                         "moneyline; moneyline value is still priced and shown on the page")
    ap.add_argument("--anchor", choices=("market", "off"), default="market",
                    help="shrink predictions toward the market line before pricing (default, Will 2026-11-29)")
    ap.add_argument("--weather", default="auto", choices=["auto", "off"],
                    help="bad-weather guard on total bets (auto = fetch or read stadium forecasts)")
    ap.add_argument("--weather-dir", default=None, help="saved Open-Meteo forecasts, <stadium_id>.json")
    ap.add_argument("--nflweather-dir", default=None,
                    help="saved NFLWeather game pages, <game_id>.md (second source for the bad-weather guard)")
    args = ap.parse_args(argv)

    as_of = _utc(args.as_of) if args.as_of else pd.Timestamp.now(tz="UTC")
    games = exclude_holdout(load_games())          # 2025 never loaded (load_games drops it; belt and braces)
    upcoming = games[(games["kickoff_utc"] > as_of) & (games["kickoff_utc"] <= as_of + pd.Timedelta(days=args.days))
                     & games["home_score"].isna()]
    if upcoming.empty:
        print(f"no unplayed games between {as_of} and +{args.days} days")
        return 0
    if (DEFAULT_MODEL if args.model == "default" else args.model) in EXTERNAL_MODELS:
        from nfl_market.data.nflverse_ext import EXT_DIR, TEAM_PANEL, download
        live = tuple(sorted(set(upcoming["season"].astype(int))))
        if not (args.no_refresh and (EXT_DIR / TEAM_PANEL).exists()):
            download(max(live), refresh_seasons=() if args.no_refresh else live)
    model_id = DEFAULT_MODEL if args.model == "default" else args.model
    forecasts = (stadium_forecasts(upcoming, args.db, args.weather_dir, args.nflweather_dir)
                 if args.weather != "off" or model_id in WEATHER_MODELS else None)
    preds, m_id, t_id = build_predictions(games, args.model, as_of, upcoming, forecasts)
    if args.track_blend == "on" and model_id == "ridge_v3":
        preds = add_blend_totals(preds, games, as_of, upcoming, forecasts)
    preds = preds.merge(upcoming[["game_id", "kickoff_utc"]], on="game_id", how="left")

    oof_path = Path(args.oof) if args.oof else (STACK_OOF if args.model == "stack_v2" and STACK_OOF.exists()
                                                else STEP3_OOF)
    oof = oof_with_outcomes(oof_path, games)
    # The average's own 2015-2024 errors have the same spread as xgb_v3's (t scale 12.88 for both), so it uses that fit and
    # the refresh does not need a TabPFN walk-forward.
    margin_fd, total_fd = fit_default_distributions(oof, as_of, margin_model_id=m_id,
                                                    total_model_id=TOTAL_PARTS[0] if t_id == DEFAULT_TOTAL_MODEL else t_id)

    store_quotes = MarketStore(args.db).quotes()
    if args.anchor == "market":
        from nfl_market.markets.anchor import anchor_predictions

        preds = anchor_predictions(preds, store_quotes, as_of)
        n_anch = int(preds["mkt_total"].notna().sum())
        print(f"market anchor: {n_anch} of {len(preds)} games shrunk toward the market line")
    else:
        preds["raw_pred_margin"], preds["raw_pred_total"] = preds["pred_margin"], preds["pred_total"]
    if args.db != ":memory:":
        keep = [c for c in ("game_id", "kickoff_utc", "pred_margin", "pred_total", "raw_pred_margin", "raw_pred_total",
                            "mkt_margin", "mkt_total", "w_margin", "w_total", "raw_total_ridge_v3", "raw_total_xgb_v3",
                            "raw_total_blend", "raw_total_tabpfn_v2")
                if c in preds]
        out = preds[keep].copy()
        out["prediction_time_utc"] = as_of
        out.to_csv(Path(args.db).with_name("model_predictions.csv"), index=False)
    lines = pd.concat([quote_lines(store_quotes, preds["game_id"]), ladder_lines(preds)], ignore_index=True)
    prices = price_frame(preds, margin_fd, total_fd, lines, total_model_col="total_model_id")
    n = append_fair_prices(args.db, prices, written_at=pd.Timestamp.now(tz="UTC"))
    print(f"priced {preds['game_id'].nunique()} games ({len(prices)} contracts; margin {m_id} "
          f"{margin_fd.family}@{min(margin_fd.train_seasons)}-{max(margin_fd.train_seasons)}, total {t_id}) "
          f"-> {args.db} fair_prices: inserted {n}")

    if args.db != ":memory:" and args.anchor == "market":
        # chances at the market's own line, used only to compare venues' prices on the picks page (markets.best_price)
        at_mkt = preds[preds["mkt_margin"].notna() & preds["mkt_total"].notna()].copy()
        at_mkt["pred_margin"], at_mkt["pred_total"] = at_mkt["mkt_margin"], at_mkt["mkt_total"]
        price_frame(at_mkt, margin_fd, total_fd, total_model_col="total_model_id").to_csv(
            Path(args.db).with_name("market_ladder.csv"), index=False)

    if args.record_bets:
        edges = compute_edges(store_quotes, read_fair_prices(args.db, latest=False), as_of,
                              stake_policy=settings.stake_policy(), close_policy=settings.close_policy())
        if args.weather != "off":
            edges = weather_guard(edges, forecasts)
        edges = side_bet_edges(edges, args.side_bets)
        log = BetLogStore(args.db, settings.close_policy())
        bets = size_run(edges, m_id, t_id, settings.stake_policy(), log.bets())
        k = log.record(bets, decision_time=as_of) if not bets.empty else 0
        print(f"edges {len(edges)}; paper bets recorded {k} (paper only, no wagers)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
