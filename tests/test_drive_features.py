"""Special-teams and drive features (data/nflverse_drives.py, features/drives.py) on synthetic data."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nfl_market.data.games import load_games
from nfl_market.data.nflverse_drives import reduce_pbp
from nfl_market.features.drives import ALL_COLUMNS, DriveFeatures, game_values
from nfl_market.models.folds import prediction_time

FIX = Path(__file__).parent / "fixtures" / "nflverse" / "games_sample.csv"


@pytest.fixture(scope="module")
def games():
    return load_games(FIX)


def make_panel(games: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = games[games.home_score.notna()]
    rows = []
    for gid, s, ht, at in zip(g.game_id, g.season, g.home_team, g.away_team):
        for team in (ht, at):
            rows.append({"game_id": gid, "team": team, "season": int(s),
                         "st_epa_for": rng.normal(), "st_epa_against": rng.normal(), "st_plays": 12,
                         "plays_off": 60, "explosive_off": rng.integers(0, 12), "plays_def": 60,
                         "explosive_def": rng.integers(0, 12), "td_att_off": 13, "td_conv_off": rng.integers(0, 13),
                         "td_att_def": 13, "td_conv_def": rng.integers(0, 13), "drives_off": 12,
                         "drive_pts_off": rng.integers(0, 40), "drives_def": 12, "drive_pts_def": rng.integers(0, 40)})
    return pd.DataFrame(rows)


def _week(games, season=2018, week=6):
    test = games[(games.season == season) & (games.week == week)]
    return games[games.label_available_at_utc < prediction_time(test).min()], test


def test_reduce_pbp_counts():
    pbp = pd.DataFrame({
        "game_id": "g", "season": 2020,
        "posteam": ["A", "A", "A", "A", "B", "B", "A", "B"],
        "defteam": ["B", "B", "B", "B", "A", "A", "B", "A"],
        "play_type": ["pass", "run", "pass", "extra_point", "kickoff", "run", "punt", "pass"],
        "pass": [1, 0, 1, 0, 0, 0, 0, 1], "rush": [0, 1, 0, 0, 0, 1, 0, 0],
        "epa": [0.5, 0.2, 1.0, 0.0, -0.3, 0.1, 0.4, -1.0],
        "yards_gained": [25, 12, 5, 0, 20, 3, 40, 2],
        "down": [1, 2, 3, np.nan, np.nan, 3, 4, 1],
        "third_down_converted": [0, 0, 1, 0, 0, 0, 0, 0], "third_down_failed": [0, 0, 0, 0, 0, 1, 0, 0],
        "fixed_drive": [1, 1, 1, 1, 2, 2, 3, 4],
        "posteam_score": [0, 0, 0, 6, 0, 0, 7, 0], "posteam_score_post": [0, 0, 6, 7, 0, 0, 7, 0]})
    r = reduce_pbp(pbp).set_index("team")
    assert r.loc["A", "explosive_off"] == 2 and r.loc["A", "plays_off"] == 3
    assert r.loc["B", "explosive_def"] == 2
    assert r.loc["A", "td_att_off"] == 1 and r.loc["A", "td_conv_off"] == 1
    assert r.loc["B", "td_att_off"] == 1 and r.loc["B", "td_conv_off"] == 0
    assert r.loc["A", "drives_off"] == 2 and r.loc["A", "drive_pts_off"] == 7
    assert r.loc["B", "drive_pts_def"] == 7
    assert r.loc["A", "st_epa_for"] == pytest.approx(0.4) and r.loc["A", "st_epa_against"] == pytest.approx(-0.3)


def test_columns_and_point_in_time(games):
    panel = make_panel(games)
    hist, test = _week(games)
    a = DriveFeatures(games, panel).features(test)
    assert list(a.columns) == list(ALL_COLUMNS)
    assert a.notna().all().all()
    later = games.loc[games.label_available_at_utc >= prediction_time(test).min(), "game_id"]
    p2 = panel.copy()
    p2.loc[p2.game_id.isin(later), ["st_epa_for", "drive_pts_off", "explosive_off"]] = 99
    pd.testing.assert_frame_equal(a, DriveFeatures(games, p2).features(test))
    pd.testing.assert_frame_equal(a, DriveFeatures(hist, panel).features(test))


def test_ewma_value(games):
    panel = make_panel(games)
    hist, test = _week(games)
    row = test.iloc[[0]]
    team = row.home_team.iloc[0]
    v = game_values(panel)
    h = hist[(hist.home_team == team) | (hist.away_team == team)].sort_values(["label_available_at_utc", "kickoff_utc"])
    s = v[(v.team == team) & v.game_id.isin(h.game_id)].set_index("game_id").loc[h.game_id, "off_ppd_ewm"]
    want = s.ewm(alpha=0.10, adjust=False).mean().iloc[-1]
    got = DriveFeatures(hist, panel).features(row)["home_off_ppd_ewm"].iloc[0]
    assert got == pytest.approx(want)


def test_refuses_holdout(games):
    fake = games.head(5).copy()
    fake["game_id"] = ["2025_01_" + str(i) for i in range(5)]
    fake["season"] = 2025
    with pytest.raises(ValueError):
        DriveFeatures(fake, make_panel(games))
