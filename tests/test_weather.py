import json

import pandas as pd
import pytest

from nfl_market.data import weather as wx
from nfl_market.data.stadiums import STADIUMS


def _payload(start, wind, precip, temp=40.0, hours=12):
    t = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    return {"hourly": {"time": [x.strftime("%Y-%m-%dT%H:%M") for x in t],
                       "wind_speed_10m": [wind] * hours, "temperature_2m": [temp] * hours,
                       "precipitation": [precip] * hours}}


def _games():
    return pd.DataFrame({
        "game_id": ["2026_13_KC_BUF", "2026_13_DAL_DET", "2026_13_NYJ_MIA", "2026_13_X_Y"],
        "roof": ["outdoors", "dome", "outdoors", "outdoors"],
        "kickoff_utc": pd.to_datetime(["2026-12-06 18:00", "2026-12-06 18:00", "2026-12-06 18:00",
                                       "2026-12-06 18:00"], utc=True),
    })


SID = {"2026_13_KC_BUF": "BUF00", "2026_13_DAL_DET": "DET00", "2026_13_NYJ_MIA": "MIA00", "2026_13_X_Y": "ZZZ00"}


def test_window_and_threshold():
    p = _payload("2026-12-06 12:00", wind=16.0, precip=0.0)
    w = wx.window(p, pd.Timestamp("2026-12-06 18:20", tz="UTC"))
    assert w == (16.0, 40.0, 0.0)
    assert wx.is_bad_weather(15.0, 0.0) and wx.is_bad_weather(5.0, 1.0)
    assert not wx.is_bad_weather(14.9, 0.99)
    # window must have all three hours
    assert wx.window(p, pd.Timestamp("2026-12-06 22:00", tz="UTC")) is None


def test_game_forecasts_from_dir(tmp_path):
    (tmp_path / "BUF00.json").write_text(json.dumps(_payload("2026-12-06 12:00", wind=20.0, precip=0.0)))
    (tmp_path / "MIA00.json").write_text(json.dumps(_payload("2026-12-06 12:00", wind=6.0, precip=0.1)))
    fc = wx.game_forecasts(_games(), SID, weather_dir=tmp_path).set_index("game_id")
    assert fc.loc["2026_13_KC_BUF", "bad_weather"]
    assert not fc.loc["2026_13_NYJ_MIA", "bad_weather"]
    assert not fc.loc["2026_13_DAL_DET", "outdoor"] and not fc.loc["2026_13_DAL_DET", "bad_weather"]
    assert fc.loc["2026_13_X_Y", "weather_unknown"] and not fc.loc["2026_13_X_Y", "bad_weather"]


def test_fetch_failure_fails_open():
    def boom(url):
        raise OSError("blocked")

    fc = wx.game_forecasts(_games(), SID, fetch=boom).set_index("game_id")
    assert not fc["bad_weather"].any()
    assert fc.loc["2026_13_KC_BUF", "weather_unknown"]
    assert "unavailable" in fc.loc["2026_13_KC_BUF", "weather_note"]


def test_missing_roof_is_not_assumed_indoor():
    g = _games().assign(roof=pd.array([pd.NA, "dome", "outdoors", None], dtype="string"))
    fc = wx.game_forecasts(g, SID, fetch=lambda u: _payload("2026-12-06 12:00", 30.0, 5.0)).set_index("game_id")
    # blank roof at an outdoor stadium (BUF00) counts as outdoor
    assert fc.loc["2026_13_KC_BUF", "outdoor"] and fc.loc["2026_13_KC_BUF", "bad_weather"]
    assert fc.loc["2026_13_NYJ_MIA", "bad_weather"]
    # blank roof at a stadium on neither list (ZZZ00) is reported as unknown, never as indoors, and never blocks
    x = fc.loc["2026_13_X_Y"]
    assert x.weather_unknown and not x.bad_weather and "unknown" in x.weather_note


def test_blank_roof_at_known_roofed_stadium_is_indoor_not_unknown():
    g = pd.DataFrame({"game_id": ["a", "b"], "roof": pd.array([pd.NA, pd.NA], dtype="string"),
                      "kickoff_utc": pd.to_datetime(["2026-12-20 18:00"] * 2, utc=True)})
    fc = wx.game_forecasts(g, {"a": "HOU00", "b": "PHO00"}, fetch=lambda u: 1 / 0).set_index("game_id")
    assert not fc["outdoor"].any() and not fc["weather_unknown"].any() and not fc["bad_weather"].any()


def test_open_air_international_venues_are_checked_despite_nflverse_roof_label():
    # nflverse 2026: Melbourne "dome", Paris "dome", Munich "dome", Rio "open": all open-air pitches
    ids = {"m": "MEL00", "p": "PAR00", "u": "MUN01", "r": "RIO00"}
    g = pd.DataFrame({"game_id": list(ids), "roof": ["dome", "dome", "dome", "open"],
                      "kickoff_utc": pd.to_datetime(["2026-12-20 18:00"] * 4, utc=True)})
    fc = wx.game_forecasts(g, ids, fetch=lambda u: _payload("2026-12-20 12:00", 20.0, 0.0)).set_index("game_id")
    assert fc["outdoor"].all() and fc["bad_weather"].all() and not fc["weather_unknown"].any()


def test_madrid_retractable_roof_still_skipped():
    g = pd.DataFrame({"game_id": ["a"], "roof": ["closed"], "kickoff_utc": pd.to_datetime(["2026-11-08 14:30"], utc=True)})
    fc = wx.game_forecasts(g, {"a": "MAD01"}, fetch=lambda u: 1 / 0)
    assert not fc.loc[0, "outdoor"] and not fc.loc[0, "weather_unknown"]


def test_drop_bad_weather_totals_only_drops_totals():
    edges = pd.DataFrame({"game_id": ["2026_13_KC_BUF"] * 3 + ["2026_13_NYJ_MIA"],
                          "market": ["total", "spread", "moneyline", "total"]})
    fc = pd.DataFrame({"game_id": ["2026_13_KC_BUF", "2026_13_NYJ_MIA"], "bad_weather": [True, False]})
    kept = wx.drop_bad_weather_totals(edges, fc)
    assert list(zip(kept.game_id, kept.market)) == [("2026_13_KC_BUF", "spread"), ("2026_13_KC_BUF", "moneyline"),
                                                    ("2026_13_NYJ_MIA", "total")]


@pytest.mark.parametrize("sid", sorted(STADIUMS))
def test_forecast_url(sid):
    u = wx.forecast_url(sid)
    lat, lon = STADIUMS[sid]
    assert u.startswith(wx.FORECAST_API) and f"latitude={lat}" in u and "wind_speed_unit=mph" in u
    assert -90 <= lat <= 90 and -180 <= lon <= 180


def test_every_international_stadium_in_nflverse_2018_2026_has_an_entry():
    from nfl_market.data.stadiums import ROOFED_STADIUMS
    # stadium ids (nflverse games.csv 2018-2026, checked 2026-12-10) that were missing before, plus the rest
    seen_outdoor = {"MEL00", "MUN01", "PAR00", "RIO00", "LON00", "LON02", "MEX00", "SAO00", "FRA00", "GER00"}
    seen_roofed = {"ATL97", "DAL00", "DET00", "HOU00", "IND00", "LAX01", "MAD01", "MIN01", "NOR00", "PHO00", "VEG00"}
    assert seen_outdoor <= set(STADIUMS) and seen_roofed <= ROOFED_STADIUMS
    assert not set(STADIUMS) & ROOFED_STADIUMS


def test_venue_kind():
    from nfl_market.data.stadiums import venue_kind
    assert venue_kind("BUF00", "outdoors") == "outdoor" and venue_kind("BUF00", None) == "outdoor"
    assert venue_kind("DET00", "dome") == "roofed" and venue_kind("PHO00", "closed") == "roofed"
    assert venue_kind("PHO00", pd.NA) == "roofed"
    assert venue_kind("MEL00", "dome") == "outdoor"                       # curated open-air list beats the label
    assert venue_kind("NEW00", None) == "unknown" and venue_kind("NEW00", pd.NA) == "unknown"
    assert venue_kind("NEW00", "dome") == "roofed" and venue_kind("NEW00", "outdoors") == "outdoor"


def test_resolve_venue_from_stadium_name():
    from nfl_market.data.stadiums import resolve_venue, resolve_venues
    # 2026 week 5: PHI at JAX is the London game at Tottenham, but nflverse still says JAX00
    assert resolve_venue("JAX00", "Tottenham Hotspur Stadium") == "LON02"
    assert resolve_venue("JAX00", "EverBank Stadium") == "JAX00"
    assert resolve_venue("GER00", "Allianz Arena") == "GER00"             # same place as MUN01: keep the id
    assert resolve_venue("LON02", "Tottenham Stadium") == "LON02" and resolve_venue("IND00", None) == "IND00"
    assert resolve_venue("PIT00", "Croke Park") == "DUB00" and resolve_venue("IND00", "Olympiastadion Berlin") == "BER00"
    raw = pd.DataFrame({"game_id": ["g1", "g2"], "stadium_id": ["JAX00", "JAX00"],
                        "stadium": ["Tottenham Hotspur Stadium", "EverBank Stadium"]})
    assert resolve_venues(raw).to_dict() == {"g1": "LON02", "g2": "JAX00"}
    assert resolve_venues(raw.drop(columns="stadium")).to_dict() == {"g1": "JAX00", "g2": "JAX00"}
