"""Depth charts, participation snaps and non-QB availability features (synthetic data only)."""
import numpy as np
import pandas as pd
import pytest

from nfl_market.data.nflverse_depth import chart_for_games, normalize, qb_depth, season_groups
from nfl_market.data.nflverse_snaps import label_groups, reduce_participation
from nfl_market.features.availability import AvailabilityFeatures, INJ_COLUMNS, MISS_COLUMNS

UTC = "UTC"


def weekly_raw():
    rows = []
    for wk in (1, 2):
        for team, qbs in (("AAA", ["A1", "A2"]), ("BBB", ["B1", "B2"])):
            for rank, pid in enumerate(qbs, 1):
                rows.append(dict(club_code=team, week=float(wk), formation="Offense", depth_position="QB",
                                 depth_team=str(rank), gsis_id=pid))
            rows.append(dict(club_code=team, week=float(wk), formation="Offense", depth_position="LT",
                             depth_team="1", gsis_id=f"{team[0]}LT"))
            rows.append(dict(club_code=team, week=float(wk), formation="Defense", depth_position="RCB",
                             depth_team="1", gsis_id=f"{team[0]}CB"))
    return pd.DataFrame(rows)


def stamped_raw():
    return pd.DataFrame([
        dict(dt="2026-11-20T07:00:00Z", team="AAA", gsis_id="A1", pos_grp="3WR 1TE", pos_abb="QB", pos_rank=1),
        dict(dt="2026-11-20T07:00:00Z", team="AAA", gsis_id="A2", pos_grp="3WR 1TE", pos_abb="QB", pos_rank=2),
        # later snapshot: A2 promoted
        dict(dt="2026-11-28T07:00:00Z", team="AAA", gsis_id="A2", pos_grp="3WR 1TE", pos_abb="QB", pos_rank=1),
        dict(dt="2026-11-28T07:00:00Z", team="AAA", gsis_id="A3", pos_grp="3WR 1TE", pos_abb="QB", pos_rank=2),
        dict(dt="2026-11-28T07:00:00Z", team="AAA", gsis_id="ACB", pos_grp="Base 4-3 D", pos_abb="LCB", pos_rank=1),
    ])


def test_normalize_groups_and_formats():
    w = normalize(weekly_raw(), 2024)
    assert set(w["fmt"]) == {"weekly"} and w["available_at_utc"].isna().all()
    assert dict(zip(w["depth_position"], w["group"]))["LT"] == "OL"
    assert dict(zip(w["depth_position"], w["group"]))["RCB"] == "CB"
    s = normalize(stamped_raw(), 2026)
    assert set(s["fmt"]) == {"timestamped"} and s["week"].isna().all()
    assert s.loc[s["gsis_id"] == "ACB", "side"].iloc[0] == "def"


def test_qb_depth_weekly_and_point_in_time():
    depth = pd.concat([normalize(weekly_raw(), 2024), normalize(stamped_raw(), 2026)], ignore_index=True)
    games = pd.DataFrame({
        "game_id": ["2024_02_BBB_AAA", "2026_12_X_AAA", "2026_13_X_AAA"], "season": [2024, 2026, 2026],
        "week": [2, 12, 13], "home_team": ["AAA", "AAA", "AAA"], "away_team": ["BBB", "ZZZ", "ZZZ"],
        "kickoff_utc": pd.to_datetime(["2024-09-15 17:00", "2026-11-22 18:00", "2026-11-29 18:00"], utc=True)})
    q = qb_depth(depth, games).set_index("game_id")
    assert (q.loc["2024_02_BBB_AAA", ["home_qb1", "home_qb2", "away_qb1"]] == ["A1", "A2", "B1"]).all()
    # T = kickoff - 24h = 11-21 18:00 -> only the 11-20 snapshot is known
    assert q.loc["2026_12_X_AAA", "home_qb1"] == "A1"
    # T = 11-28 18:00 -> the 11-28 07:00 snapshot
    assert (q.loc["2026_13_X_AAA", ["home_qb1", "home_qb2"]] == ["A2", "A3"]).all()
    assert pd.isna(q.loc["2026_13_X_AAA", "away_qb1"])
    # a snapshot taken after T is never used
    late = games.iloc[[1]].assign(prediction_time_utc=pd.Timestamp("2026-11-19", tz=UTC))
    assert chart_for_games(depth, late, "home_team").empty


def _part(game_id, off_team, off, de, formation="SHOTGUN"):
    return dict(nflverse_game_id=game_id, possession_team=off_team, offense_formation=formation,
                offense_players=";".join(off), defense_players=";".join(de), n_offense=11, n_defense=11)


def snaps_fixture():
    """Two prior games and one target game for team AAA vs BBB; AAA's LT plays both prior games."""
    a_off = ["ALT"] + [f"AO{i}" for i in range(10)]
    b_def = ["BCB"] + [f"BD{i}" for i in range(10)]
    games = pd.DataFrame({"game_id": ["2024_01_BBB_AAA", "2024_02_BBB_AAA", "2024_03_BBB_AAA"],
                          "home_team": ["AAA"] * 3, "away_team": ["BBB"] * 3})
    plays = []
    for gid in games["game_id"][:2]:
        plays += [_part(gid, "AAA", a_off, b_def)] * 10
        plays += [_part(gid, "AAA", a_off, b_def, formation=None)] * 3   # special teams: ignored
    # game 3: ALT does not play; BCB plays
    plays += [_part("2024_03_BBB_AAA", "AAA", ["XLT"] + a_off[1:], b_def)] * 10
    part = pd.DataFrame(plays)
    s = reduce_participation(part, games, 2024)
    depth = normalize(pd.DataFrame([
        dict(club_code="AAA", week=1.0, formation="Offense", depth_position="LT", depth_team="1", gsis_id="ALT"),
        dict(club_code="BBB", week=1.0, formation="Defense", depth_position="LCB", depth_team="1", gsis_id="BCB")]),
        2024)
    return label_groups(s, depth, None)


def test_reduce_participation_counts_scrimmage_only():
    s = snaps_fixture()
    r = s[(s.game_id == "2024_01_BBB_AAA") & (s.gsis_id == "ALT")].iloc[0]
    assert (r.snaps, r.team_snaps, r.unit, r.group) == (10, 10, "off", "OL")
    assert s.loc[s.gsis_id == "BCB", "group"].eq("CB").all()
    assert s.loc[s.gsis_id == "AO1", "group"].eq("OTHER").all()


def _games3():
    k = pd.to_datetime(["2024-09-08 17:00", "2024-09-15 17:00", "2024-09-22 17:00"], utc=True)
    return pd.DataFrame({"game_id": ["2024_01_BBB_AAA", "2024_02_BBB_AAA", "2024_03_BBB_AAA"], "season": 2024,
                         "week": [1, 2, 3], "home_team": "AAA", "away_team": "BBB", "kickoff_utc": k,
                         "label_available_at_utc": k + pd.Timedelta(hours=4), "home_score": [20.0, 21.0, np.nan],
                         "away_score": [17.0, 10.0, np.nan]})


def test_availability_report_and_gameday():
    snaps = snaps_fixture()
    inj = pd.DataFrame({"season": [2024, 2024], "week": [3, 3], "team": ["AAA", "BBB"], "gsis_id": ["ALT", "BCB"],
                        "report_status": ["Out", "Questionable"],
                        "date_modified": pd.to_datetime(["2024-09-20 20:00", "2024-09-20 20:00"], utc=True)})
    g = _games3()
    f = AvailabilityFeatures(g.iloc[:2], {"snaps": snaps, "injuries": inj}, ("inj", "miss")).features(g.iloc[[2]])
    r = f.iloc[0]
    assert r["home_inj_ol"] == pytest.approx(1.0)       # LT listed Out before T
    assert r["away_inj_cb"] == 0.0                      # Questionable does not count
    assert r["home_miss_ol"] == pytest.approx(1.0)      # LT took no snap in game 3
    assert r["away_miss_cb"] == 0.0
    assert set(f.columns) == set(INJ_COLUMNS) | set(MISS_COLUMNS)
    # report filed after T is not known
    inj2 = inj.assign(date_modified=pd.Timestamp("2024-09-22 16:00", tz=UTC))
    f2 = AvailabilityFeatures(g.iloc[:2], {"snaps": snaps, "injuries": inj2}).features(g.iloc[[2]])
    assert f2.iloc[0]["home_inj_ol"] == 0.0


def test_availability_nan_without_history():
    snaps = snaps_fixture()
    inj = pd.DataFrame(columns=["season", "week", "team", "gsis_id", "report_status", "date_modified"])
    g = _games3()
    f = AvailabilityFeatures(g.iloc[:0], {"snaps": snaps, "injuries": inj}, ("miss",)).features(g.iloc[[0]])
    assert f.isna().all(axis=None)


def test_season_groups_prefers_chart():
    depth = normalize(weekly_raw(), 2024)
    players = pd.DataFrame({"gsis_id": ["ALT", "ZZ"], "position": ["DE", "SAF"], "ngs_position": [None, None]})
    g = season_groups(depth, players)
    assert dict(zip(g.gsis_id, g.group))["ALT"] == "OL"
    assert g.attrs["fallback"]["ZZ"] == "S"
