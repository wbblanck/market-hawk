"""Coverage / run-direction matchup features (features/matchup.py), on a synthetic play panel."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nfl_market.data.games import load_games
from nfl_market.data.nflverse_charting import reduce_season
from nfl_market.features.matchup import ALL_COLUMNS, MatchupFeatures, team_game_table
from nfl_market.models.folds import prediction_time

FIX = Path(__file__).parent / "fixtures" / "nflverse" / "games_sample.csv"


@pytest.fixture(scope="module")
def games():
    return load_games(FIX)


def make_plays(games: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = games[games.home_score.notna() & (games.season >= 2016)]
    rows = []
    for gid, s, w, ht, at in zip(g.game_id, g.season, g.week, g.home_team, g.away_team):
        for off, dfn in ((ht, at), (at, ht)):
            n = 40
            db = rng.random(n) < 0.6
            rows.append(pd.DataFrame({
                "game_id": gid, "play_id": np.arange(n), "season": int(s), "week": int(w), "posteam": off,
                "defteam": dfn, "epa": rng.normal(0, 1, n), "is_dropback": db.astype(float),
                "is_run": (~db).astype(float),
                "cov_man": np.where(db, (rng.random(n) < 0.35).astype(float), np.nan),
                "cov_open": np.where(db, (rng.random(n) < 0.4).astype(float), np.nan),
                "run_out": np.where(~db, (rng.random(n) < 0.25).astype(float), np.nan)}))
    return pd.concat(rows, ignore_index=True)


def _week(games, season=2018, week=6):
    test = games[(games.season == season) & (games.week == week)]
    cut = prediction_time(test).min()
    return games[games.label_available_at_utc < cut], test


def test_columns_and_coverage(games):
    table = team_game_table(make_plays(games))
    hist, test = _week(games)
    f = MatchupFeatures(hist, table).features(test)
    assert list(f.columns) == list(ALL_COLUMNS)
    assert f.notna().all().all()
    # before any charted game every column is missing
    early = games[(games.season == 2015) & (games.week == 3)]
    hist_e = games[games.label_available_at_utc < prediction_time(early).min()]
    assert MatchupFeatures(hist_e, table).features(early).isna().all().all()


def test_point_in_time(games):
    """Changing plays of games labelled at or after T must not change the features."""
    plays = make_plays(games)
    hist, test = _week(games)
    a = MatchupFeatures(games, team_game_table(plays)).features(test)
    later = games.loc[games.label_available_at_utc >= prediction_time(test).min(), "game_id"]
    p2 = plays.copy()
    m = p2.game_id.isin(later)
    p2.loc[m, "epa"] = 9.0
    p2.loc[m, "cov_man"] = p2.loc[m, "cov_man"].notna().astype(float).where(p2.loc[m, "cov_man"].notna())
    b = MatchupFeatures(games, team_game_table(p2)).features(test)
    pd.testing.assert_frame_equal(a, b)
    # the bounded history gives the same answer as the full history
    c = MatchupFeatures(hist, team_game_table(plays)).features(test)
    pd.testing.assert_frame_equal(a, c)


def test_interaction_sign(games):
    """An offence that does well against man, facing a man-heavy defence, gets a positive cov_mm."""
    plays = make_plays(games)
    hist, test = _week(games)
    row = test.iloc[[0]]
    ht, at = row.home_team.iloc[0], row.away_team.iloc[0]
    p = plays.copy()
    p.loc[(p.posteam == ht) & (p.cov_man == 1), "epa"] += 1.0
    dm = (p.defteam == at) & p.cov_man.notna()
    p.loc[dm, "cov_man"] = 1.0
    f = MatchupFeatures(hist, team_game_table(p)).features(row)
    assert f["home_cov_mm"].iloc[0] > 0
    assert f["home_off_vs_man"].iloc[0] > f["home_off_vs_zone"].iloc[0]
    assert f["away_def_man"].iloc[0] > 0


def test_reduce_season_tags():
    pbp = pd.DataFrame({"game_id": ["g"] * 4, "play_id": [1, 2, 3, 4], "season": 2023, "week": 1,
                        "posteam": "KC", "defteam": "DET", "pass": [1, 1, 0, 0], "rush": [0, 0, 1, 1],
                        "qb_dropback": [1, 1, 0, 0], "epa": [0.5, -0.2, 0.1, 0.3],
                        "run_location": [None, None, "left", "middle"], "run_gap": [None, None, "end", None]})
    part = pd.DataFrame({"nflverse_game_id": ["g"] * 4, "play_id": [1, 2, 3, 4],
                         "defense_man_zone_type": ["MAN_COVERAGE", "ZONE_COVERAGE", "", ""],
                         "defense_coverage_type": ["COVER_1", "COVER_4", "", ""]})
    r = reduce_season(pbp, part)
    assert r.cov_man.tolist()[:2] == [1.0, 0.0] and r.cov_man.iloc[2:].isna().all()
    assert r.cov_open.tolist()[:2] == [0.0, 1.0]
    assert r.run_out.tolist()[2:] == [1.0, 0.0]
