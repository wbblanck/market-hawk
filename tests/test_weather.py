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


def test_missing_roof_is_not_outdoor():
    g = _games().assign(roof=pd.array([pd.NA, "dome", "outdoors", None], dtype="string"))
    fc = wx.game_forecasts(g, SID, fetch=lambda u: _payload("2026-12-06 12:00", 30.0, 5.0)).set_index("game_id")
    # blank roof at an outdoor stadium (BUF00) counts as outdoor; blank roof elsewhere (ZZZ00) does not
    assert fc.loc["2026_13_KC_BUF", "outdoor"] and fc.loc["2026_13_KC_BUF", "bad_weather"]
    assert fc.loc["2026_13_NYJ_MIA", "bad_weather"] and not fc.loc["2026_13_X_Y", "outdoor"]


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
