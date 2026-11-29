"""Pace panel reducer (nflverse_ext.reduce_pace) and point-in-time pace features (features/pace.py)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nfl_market.data.games import load_games
from nfl_market.data.nflverse_ext import reduce_pace
from nfl_market.features.pace import PACE_COLUMNS, PaceFeatures
from nfl_market.models.folds import prediction_time

FIX = Path(__file__).parent / "fixtures" / "nflverse" / "games_sample.csv"


@pytest.fixture(scope="module")
def games():
    return load_games(FIX)


def test_reduce_pace_neutral_and_gaps():
    pbp = pd.DataFrame({
        "game_id": ["g"] * 6, "posteam": ["A", "A", "A", "A", "B", "A"], "pass": [1, 0, 1, 1, 1, 0],
        "rush": [0, 1, 0, 0, 0, 1], "qtr": [1, 1, 1, 1, 1, 4], "down": [1, 2, 3, 1, 1, 1],
        "score_differential": [0, 0, 0, 0, 0, 0], "game_seconds_remaining": [3600, 3570, 3540, 3400, 3300, 100],
        "drive": [1, 1, 1, 1, 2, 9]})
    out = reduce_pace(pbp, 2020).set_index("team")
    # neutral A snaps: rows 0, 1, 3 (row 2 is 3rd down, row 5 is 4th quarter)
    assert out.loc["A", "neutral_snaps"] == 3
    assert out.loc["A", "neutral_pass"] == 2
    # gaps: 30 (0->1), 30 (1->2), 140 dropped (2->3 > 60 s); row 3 has no next snap on the drive
    assert out.loc["A", "neutral_secs"] == 60 and out.loc["A", "neutral_secs_n"] == 2
    assert out.loc["B", "neutral_secs_n"] == 0


def _panels(games):
    g = games[games.home_score.notna()]
    rng = np.random.default_rng(1)
    pace, team = [], []
    for gid, s, ht, at in zip(g.game_id, g.season, g.home_team, g.away_team):
        for t in (ht, at):
            pace.append({"game_id": gid, "team": t, "season": int(s), "neutral_snaps": 30.0,
                         "neutral_pass": float(rng.integers(10, 20)), "neutral_secs": float(rng.uniform(800, 1000)),
                         "neutral_secs_n": 30.0})
            team.append({"game_id": gid, "team": t, "season": int(s), "plays_off": 60.0, "plays_def": 62.0})
    return pd.DataFrame(pace), pd.DataFrame(team)


def test_point_in_time_and_scores_not_read(games):
    pace, team = _panels(games)
    test = games[(games.season == 2018) & (games.week == 6)]
    hist = games[games.label_available_at_utc < prediction_time(test).min()]
    f = PaceFeatures(hist, pace, team).features(test)
    assert list(f.columns) == list(PACE_COLUMNS)
    assert f["home_plays_ewm"].notna().all() and np.allclose(f["home_plays_ewm"], 122.0)
    # changing the predicted games' scores or later games' panels changes nothing
    later = games[games.kickoff_utc >= test.kickoff_utc.min()]
    pace2 = pace.copy()
    pace2.loc[pace2.game_id.isin(later.game_id), "neutral_secs"] = 1e5
    t2 = test.copy()
    t2["home_score"], t2["away_score"] = 99, 0
    f2 = PaceFeatures(hist, pace2, team).features(t2)
    pd.testing.assert_frame_equal(f, f2)
