from pathlib import Path

import pandas as pd

from nfl_market.data import nflweather as nw

FIX = Path(__file__).parent / "fixtures" / "nflweather_lv_cle_2026wk12.md"


def test_game_url():
    assert nw.game_url(2026, 12, "LV", "CLE") == "https://www.nflweather.com/games/2026/week-12/raiders-at-browns"
    assert nw.game_url(2026, 12, "SEA", "SF").endswith("/seahawks-at-49ers")
    assert len(set(nw.SLUG.values())) == 32


def test_parse_quarters_real_page():
    q = nw.parse_quarters(FIX.read_text())
    assert list(q.quarter) == list(nw.QUARTERS)
    assert list(q.temp_f) == [45, 46, 46, 46]
    assert list(q.wind_mph) == [9, 8, 8, 9]
    assert list(q.precip_prob) == [98] * 4
    assert list(q.gust_mph) == [20, 14, 21, 18]


def test_summarize_rain_blocks():
    r = nw.summarize("2026_12_LV_CLE", FIX.read_text())
    assert r["nw_bad_weather"] and r["nw_precip_prob"] == 98 and r["nw_gust_mph"] == 21
    assert "paper under instead of a model total bet" in r["nw_note"]


def _page(prob, wind):
    q = "".join(f"### {n}\n\nRain\n\n50 °F\n\n40 °F / 52 °F\n\nair{wind} mph  north\\_west  SE\n\n"
                f"water\\_drop Prec. Prob.: {prob} %\n\nair Gusts: 20 mph\n\n" for n in nw.QUARTERS)
    return "# A At B\n\n" + q


def test_thresholds_and_unreadable():
    assert not nw.summarize("g", _page(49, 14))["nw_bad_weather"]
    assert nw.summarize("g", _page(50, 5))["nw_bad_weather"]
    assert nw.summarize("g", _page(0, 15))["nw_bad_weather"]
    r = nw.summarize("g", "<html>not found</html>")
    assert not r["nw_bad_weather"] and "no quarter" in r["nw_note"]


def test_combine_either_source_blocks(tmp_path):
    (tmp_path / "A.md").write_text(_page(98, 8))
    (tmp_path / "B.md").write_text(_page(10, 5))
    (tmp_path / "D.md").write_text(_page(98, 8))
    fc = pd.DataFrame({"game_id": ["A", "B", "C", "D"], "outdoor": [True, True, True, False],
                       "bad_weather": [False, True, False, False], "weather_unknown": [False, False, True, False],
                       "weather_note": ["", "om", "forecast unavailable", ""]})
    out = nw.combine(fc, nw.game_flags(fc.game_id, tmp_path)).set_index("game_id")
    assert out.loc["A", "bad_weather"] and "NFLWeather" in out.loc["A", "weather_note"]  # only NFLWeather says rain
    assert out.loc["B", "bad_weather"] and out.loc["B", "weather_note"] == "om"           # only Open-Meteo
    assert not out.loc["C", "bad_weather"] and out.loc["C", "weather_unknown"]            # no page: unchanged
    assert not out.loc["D", "bad_weather"]                                                 # dome never blocked


def test_international_game_page_parses():
    # Munich game (2026 week 10): the page for NE at DET (nflverse home team) shows the real venue, Allianz Arena
    fix = Path(__file__).parent / "fixtures" / "nflweather_ne_det_munich_2026wk10.md"
    assert nw.game_url(2026, 10, "NE", "DET").endswith("/week-10/patriots-at-lions")
    r = nw.summarize("2026_10_NE_DET", fix.read_text())
    assert not r["nw_bad_weather"] and r["nw_precip_prob"] == 2 and r["nw_gust_mph"] == 7 and r["nw_wind_mph"] == 3.25
