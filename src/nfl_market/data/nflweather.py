"""NFLWeather.com game forecasts, the second source for the bad-weather guard on total bets.

NFLWeather (https://www.nflweather.com, USA Today Sports Media Group) publishes National Weather Service
forecasts for every game, by quarter: temperature, wind (mph), gusts and the chance of precipitation. Will chose it
as the trusted live source on 2026-11-29 after Open-Meteo forecast 0.8 mm of rain for LV at CLE while the NWS had
98% "definite rain" all game.

It gives a chance of rain, not an amount, and it has no archive to backtest, so it is used only by the guard,
never as a model input (``ridge_v3`` keeps the Open-Meteo amounts it was backtested with). A game is bad weather
by NFLWeather when, averaged over the four quarters, the chance of precipitation is >= ``PRECIP_PROB`` (50%) or the
wind is >= ``data.weather.WIND_MPH`` (15 mph). The 50% line is a judgement call (2026-11-29), not a fitted value.

Pages are ``/games/<season>/week-<N>/<away>-at-<home>`` with team nicknames (:func:`game_url`). Cloud sessions
fetch them with a Firecrawl scrape (markdown) and save each as ``<dir>/<game_id>.md``; :func:`game_flags` reads
that folder. robots.txt allows all paths (checked 2026-11-29).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from nfl_market.data.weather import WIND_MPH

BASE = "https://www.nflweather.com/games"
PRECIP_PROB = 50.0
QUARTERS = ("Kickoff", "Q2", "Q3", "Q4")
COLUMNS = ("game_id", "nw_wind_mph", "nw_gust_mph", "nw_temp_f", "nw_precip_prob", "nw_bad_weather", "nw_note")

SLUG = {
    "ARI": "cardinals", "ATL": "falcons", "BAL": "ravens", "BUF": "bills", "CAR": "panthers", "CHI": "bears",
    "CIN": "bengals", "CLE": "browns", "DAL": "cowboys", "DEN": "broncos", "DET": "lions", "GB": "packers",
    "HOU": "texans", "IND": "colts", "JAX": "jaguars", "KC": "chiefs", "LA": "rams", "LAC": "chargers",
    "LV": "raiders", "MIA": "dolphins", "MIN": "vikings", "NE": "patriots", "NO": "saints", "NYG": "giants",
    "NYJ": "jets", "PHI": "eagles", "PIT": "steelers", "SEA": "seahawks", "SF": "49ers", "TB": "buccaneers",
    "TEN": "titans", "WAS": "commanders",
}


def game_url(season: int, week: int, away: str, home: str) -> str:
    """NFLWeather page for a regular-season game (nflverse team abbreviations)."""
    return f"{BASE}/{int(season)}/week-{int(week)}/{SLUG[away]}-at-{SLUG[home]}"


def _num(pat: str, text: str) -> float:
    m = re.search(pat, text)
    return float(m.group(1)) if m else np.nan


def parse_quarters(markdown: str) -> pd.DataFrame:
    """One row per quarter (Kickoff, Q2, Q3, Q4): temp_f, wind_mph, precip_prob, gust_mph. Missing -> empty."""
    text = markdown.replace("\\_", "_")
    parts = re.split(r"^###\s+(Kickoff|Q2|Q3|Q4)\s*$", text, flags=re.M)
    rows = []
    for name, body in zip(parts[1::2], parts[2::2]):
        rows.append({
            "quarter": name,
            # the first "NN °F" line after the heading is the forecast temperature (the next is the day's low / high)
            "temp_f": _num(r"(?m)^\s*(-?\d+(?:\.\d+)?)\s*°F\s*$", body),
            "wind_mph": _num(r"air\s*(\d+(?:\.\d+)?)\s*mph", body),
            "precip_prob": _num(r"Prec\. Prob\.:\s*(\d+(?:\.\d+)?)\s*%", body),
            "gust_mph": _num(r"Gusts:\s*(\d+(?:\.\d+)?)\s*mph", body),
        })
    return pd.DataFrame(rows, columns=["quarter", "temp_f", "wind_mph", "precip_prob", "gust_mph"])


def summarize(game_id: str, markdown: str) -> dict:
    """Game-level NFLWeather forecast and guard flag; ``nw_bad_weather`` is False when the page can't be read."""
    q = parse_quarters(markdown)
    rec = {"game_id": game_id, "nw_wind_mph": np.nan, "nw_gust_mph": np.nan, "nw_temp_f": np.nan,
           "nw_precip_prob": np.nan, "nw_bad_weather": False, "nw_note": ""}
    if q.empty or q[["wind_mph", "precip_prob"]].isna().all().any():
        rec["nw_note"] = "NFLWeather page has no quarter forecasts"
        return rec
    rec.update(nw_wind_mph=float(q.wind_mph.mean()), nw_gust_mph=float(q.gust_mph.max()),
               nw_temp_f=float(q.temp_f.mean()), nw_precip_prob=float(q.precip_prob.mean()))
    wet = rec["nw_precip_prob"] >= PRECIP_PROB
    windy = rec["nw_wind_mph"] >= WIND_MPH
    rec["nw_bad_weather"] = bool(wet or windy)
    if rec["nw_bad_weather"]:
        rec["nw_note"] = (f"NFLWeather: {rec['nw_precip_prob']:.0f}% rain chance, wind {rec['nw_wind_mph']:.0f} mph "
                          f"(gusts {rec['nw_gust_mph']:.0f}): no model total bet, weather-under tracker instead")
    return rec


def game_flags(game_ids, nflweather_dir: str | Path) -> pd.DataFrame:
    """Summaries for the games whose page was saved as ``<nflweather_dir>/<game_id>.md`` (others are skipped)."""
    d = Path(nflweather_dir)
    rows = [summarize(g, (d / f"{g}.md").read_text()) for g in game_ids if (d / f"{g}.md").exists()]
    return pd.DataFrame(rows, columns=list(COLUMNS))


def combine(forecasts: pd.DataFrame, nw: pd.DataFrame | None) -> pd.DataFrame:
    """Guard flags from both sources: bad weather if Open-Meteo OR NFLWeather says so (outdoor games only)."""
    if nw is None or nw.empty:
        return forecasts
    out = forecasts.merge(nw, on="game_id", how="left")
    nw_bad = out["nw_bad_weather"].astype("boolean").fillna(False).astype(bool) & out["outdoor"].astype(bool)
    newly = nw_bad & ~out["bad_weather"].astype(bool)
    out.loc[newly, "weather_note"] = out.loc[newly, "nw_note"]
    out["bad_weather"] = out["bad_weather"].astype(bool) | nw_bad
    # an NFLWeather forecast also covers an outdoor game Open-Meteo could not
    seen = out["nw_precip_prob"].notna()
    out.loc[seen & out["weather_unknown"].astype(bool) & ~newly, "weather_note"] = "Open-Meteo unavailable; NFLWeather ok"
    out["weather_unknown"] = out["weather_unknown"].astype(bool) & ~seen
    return out
