import numpy as np
import pandas as pd

from nfl_market.features.weather import WEATHER_COLUMNS, WeatherFeatures, forecast_table, precip_flag, recorded_table


def test_precip_flag():
    t = pd.Series(["Rain Temp: 45° F, Humidity: 90%", "Cloudy, 50% chance of rain Temp: 55° F", "Snow Temp: 30° F",
                   "Sunny Temp: 70° F, Wind: rain-free", None])
    assert precip_flag(t).tolist()[:4] == [1.0, 0.0, 1.0, 0.0]
    assert np.isnan(precip_flag(t).iloc[4])


def _raw():
    return pd.DataFrame({"game_id": ["a", "b", "c", "d"], "roof": ["outdoors", "dome", None, "outdoors"],
                         "stadium_id": ["BUF00", "DET00", "GNB00", "CHI98"],
                         "temp": [30.0, np.nan, 20.0, np.nan], "wind": [18.0, np.nan, 5.0, np.nan]})


def test_recorded_table():
    wt = pd.DataFrame({"game_id": ["a", "c"], "weather": ["Light Rain Temp: 30° F", "Clear Temp: 20° F"]})
    r = recorded_table(_raw(), wt)
    assert r.loc["a"].tolist() == [1.0, 18.0, 8.0, 10.0, 1.0]
    assert r.loc["b"].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]          # dome: neutral
    assert r.loc["c", "wx_outdoor"] == 1.0                             # blank roof at an outdoor stadium
    assert r.loc["d"].iloc[1:].isna().all()                            # outdoor, nothing recorded


def test_forecast_overrides_recorded():
    rec = recorded_table(_raw(), None)
    fc = pd.DataFrame({"game_id": ["a", "d"], "outdoor": [True, True], "fc_wind_mph": [6.0, 22.0],
                       "fc_temp_f": [50.0, 35.0], "fc_precip_mm": [0.0, 2.5]})
    assert forecast_table(fc).loc["d"].tolist() == [1.0, 22.0, 12.0, 5.0, 1.0]
    rows = pd.DataFrame({"game_id": ["a", "b", "d"]}, index=[10, 11, 12])
    f = WeatherFeatures(rec, fc).features(rows)
    assert list(f.columns) == list(WEATHER_COLUMNS) and list(f.index) == [10, 11, 12]
    assert f.loc[10, "wx_wind"] == 6.0 and f.loc[12, "wx_precip"] == 1.0 and f.loc[11, "wx_outdoor"] == 0.0
    # no forecast: recorded
    assert WeatherFeatures(rec).features(rows).loc[10, "wx_wind"] == 18.0


def test_reduce_weather_keeps_every_game():
    from nfl_market.data.nflverse_ext import reduce_weather

    pbp = pd.DataFrame({"game_id": ["g1", "g1", "g2"], "weather": [None, "Rain Temp: 40° F", None]})
    w = reduce_weather(pbp, 2000).set_index("game_id")
    assert w.loc["g1", "weather"].startswith("Rain") and pd.isna(w.loc["g2", "weather"])
    assert set(w["season"]) == {2000}


def test_recorded_table_unknown_venue_is_nan_not_indoor():
    raw = pd.DataFrame({"game_id": ["a", "b", "c", "d"], "roof": [None, None, "dome", None],
                        "stadium_id": ["NEW00", "HOU00", "MEL00", "GNB00"],
                        "temp": [50.0] * 4, "wind": [5.0] * 4})
    r = recorded_table(raw, None)
    assert r.loc["a"].isna().all()                                   # blank roof, stadium on neither list
    assert r.loc["b"].tolist() == [0.0] * 5                          # blank roof at a known retractable roof: indoors
    assert r.loc["c", "wx_outdoor"] == 1.0 and r.loc["c", "wx_wind"] == 5.0   # Melbourne: open-air despite "dome"
    assert r.loc["d", "wx_outdoor"] == 1.0
