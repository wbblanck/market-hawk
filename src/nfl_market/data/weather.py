"""Stadium weather forecasts for upcoming games and the bad-weather guard on total bets.

Source: Open-Meteo forecast API (free, no key; https://open-meteo.com, CC-BY 4.0), queried by stadium
coordinates (``nfl_market.data.stadiums``). Only outdoor stadiums are looked up: nflverse ``roof`` is
"dome", "retractable" (open/closed decided on game day) or "outdoors"; dome and retractable games are never
blocked. ``stadiums.venue_kind`` decides: a venue in ``STADIUMS`` (open-air list) is outdoor whatever nflverse
says (it labels Melbourne, Munich and Paris "dome"); a blank roof (seen for some live-season games) is outdoor at
a ``STADIUMS`` venue, roofed at a ``ROOFED_STADIUMS`` venue, and *unknown* anywhere else. An unknown venue is
reported as ``weather_unknown`` (the guard fails open, as for a missing forecast) and is not silently treated as
indoors.

The forecast for a game is averaged over the hours kickoff .. kickoff + 3 h (``FC_HOURS`` = 4 hourly values, about the whole game; 3 until
2026-11-29, see docs/results/experiments/weather_guard_window.md):
mean wind (mph), mean temperature (F) and summed precipitation (mm). This matches the day-ahead forecast
features of ``scripts/experiments/weather_backtest.py --forecast --fc-hours 4``.

Bad-weather guard (proposal of 2026-11-29, Will asked for it; thresholds fixed before any forward use):
an outdoor game is ``bad_weather`` when forecast wind >= ``WIND_MPH`` (15) or forecast precipitation over the
window >= ``PRECIP_MM`` (1.0). The current models ignore weather, so their totals are too high in those games
(2015-2024: +3 points in 15+ mph wind, +5 in rain/snow, docs/results/experiments/weather_backtest.md), and
``price_slate.py --record-bets`` records no total bets on them. Spread and moneyline bets are unaffected.

When no forecast can be obtained for an outdoor game (network blocked, stadium unknown) the guard does not
block, and the game is reported as ``weather_unknown`` so the omission is visible.

Cloud sessions cannot reach api.open-meteo.com directly. There, fetch :func:`forecast_url` for each stadium
another way (for example a Firecrawl scrape) and pass the saved JSON files with ``--weather-dir``; file names are
``<stadium_id>.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from nfl_market.data.stadiums import STADIUMS, venue_kind

FORECAST_API = "https://api.open-meteo.com/v1/forecast"
HOURLY = ("wind_speed_10m", "temperature_2m", "precipitation")
FC_HOURS = 4
WIND_MPH = 15.0
PRECIP_MM = 1.0
FORECAST_COLUMNS = ("game_id", "stadium_id", "outdoor", "fc_wind_mph", "fc_temp_f", "fc_precip_mm",
                    "bad_weather", "weather_unknown", "weather_note")


def forecast_url(stadium_id: str, days: int = 8) -> str:
    """Open-Meteo hourly forecast URL for a stadium (UTC times, mph, F, mm)."""
    lat, lon = STADIUMS[stadium_id]
    return (f"{FORECAST_API}?latitude={lat}&longitude={lon}&hourly={','.join(HOURLY)}"
            f"&wind_speed_unit=mph&temperature_unit=fahrenheit&precipitation_unit=mm&timezone=UTC"
            f"&forecast_days={days}")


def _hourly_frame(payload: dict) -> pd.DataFrame:
    h = pd.DataFrame(payload["hourly"])
    h["time"] = pd.to_datetime(h["time"], utc=True)
    return h.set_index("time").sort_index()


def window(payload: dict, kickoff_utc) -> tuple[float, float, float] | None:
    """(mean wind mph, mean temp F, summed precip mm) over kickoff .. kickoff + 3 h, or None if incomplete."""
    h = _hourly_frame(payload)
    k = pd.Timestamp(kickoff_utc).tz_convert("UTC").floor("h")
    w = h.loc[k:k + pd.Timedelta(hours=FC_HOURS - 1), list(HOURLY)]
    if len(w) < FC_HOURS or w.isna().any().any():
        return None
    return (float(w["wind_speed_10m"].mean()), float(w["temperature_2m"].mean()),
            float(w["precipitation"].sum()))


def is_bad_weather(wind_mph: float, precip_mm: float) -> bool:
    return bool(wind_mph >= WIND_MPH or precip_mm >= PRECIP_MM)


def fetch_json(url: str, timeout: float = 20.0) -> dict:
    import urllib.request

    with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 (fixed https host)
        return json.loads(r.read().decode())


def game_forecasts(games: pd.DataFrame, stadium_ids: pd.Series | dict, *, weather_dir: str | Path | None = None,
                   fetch=fetch_json) -> pd.DataFrame:
    """Forecast and guard flags for ``games`` (needs ``game_id``, ``roof``, ``kickoff_utc``).

    ``stadium_ids`` maps game_id -> nflverse stadium_id. With ``weather_dir`` the forecast for stadium S is read
    from ``<weather_dir>/S.json``; otherwise it is fetched with ``fetch(forecast_url(S))``.
    """
    sid = pd.Series(stadium_ids) if isinstance(stadium_ids, dict) else stadium_ids
    cache: dict[str, dict | None] = {}
    notes: dict[str, str] = {}
    rows = []
    for g in games.itertuples(index=False):
        roof = getattr(g, "roof", None)
        roof = "" if roof is None or pd.isna(roof) else str(roof).lower()
        s = sid.get(g.game_id)
        # nflverse leaves roof blank for some live-season games: the stadium lists decide (see venue_kind)
        kind = venue_kind(s, roof)
        # unknown counts as possibly outdoor, so the NFLWeather flag can still apply (it needs outdoor)
        rec = {"game_id": g.game_id, "stadium_id": s, "outdoor": kind != "roofed", "fc_wind_mph": np.nan,
               "fc_temp_f": np.nan, "fc_precip_mm": np.nan, "bad_weather": False, "weather_unknown": False,
               "weather_note": ""}
        if kind == "roofed":
            rows.append(rec)
            continue
        if kind == "unknown":
            rec.update(weather_unknown=True,
                       weather_note=f"roof and stadium unknown for stadium {s}: no weather check, not assumed indoors")
            rows.append(rec)
            continue
        if s not in STADIUMS:
            rec.update(weather_unknown=True, weather_note=f"no coordinates for stadium {s}")
            rows.append(rec)
            continue
        if s not in cache:
            try:
                if weather_dir is not None:
                    cache[s] = json.loads((Path(weather_dir) / f"{s}.json").read_text())
                else:
                    cache[s] = fetch(forecast_url(s))
            except Exception as exc:  # network blocked, file missing
                cache[s], notes[s] = None, f"forecast unavailable: {type(exc).__name__}"
        w = window(cache[s], g.kickoff_utc) if cache[s] is not None else None
        if w is None:
            rec.update(weather_unknown=True, weather_note=notes.get(s, "forecast does not cover kickoff"))
        else:
            rec.update(fc_wind_mph=w[0], fc_temp_f=w[1], fc_precip_mm=w[2], bad_weather=is_bad_weather(w[0], w[2]))
            if rec["bad_weather"]:
                rec["weather_note"] = f"forecast wind {w[0]:.0f} mph, rain/snow {w[2]:.1f} mm: no model total bet, weather-under tracker instead"
        rows.append(rec)
    return pd.DataFrame(rows, columns=list(FORECAST_COLUMNS))


def drop_bad_weather_totals(edges: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    """Edges without the total-market rows of bad-weather games."""
    if edges.empty or forecasts.empty:
        return edges
    bad = set(forecasts.loc[forecasts["bad_weather"], "game_id"])
    return edges[~(edges["market"].eq("total") & edges["game_id"].isin(bad))]
