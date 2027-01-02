"""Tuesday tracker: when it may save, which save counts, and grading on Tuesday's line versus the closing line."""
import importlib.util
import json
from pathlib import Path

import pandas as pd

_s = importlib.util.spec_from_file_location("tuesday_track", Path(__file__).resolve().parents[1] / "scripts" / "tuesday_track.py")
tt = importlib.util.module_from_spec(_s)
_s.loader.exec_module(tt)

KICK = "2027-01-10T18:00:00+00:00"


def _save(d, name, total_line, pred_total=46.0):
    g = dict(id="G", kick=KICK, away="AAA", home="BBB", mkt_home_spread=-3.0, mkt_total=total_line, cand=[],
             preds={tt.MODEL: dict(margin=1.0, total=pred_total)})
    (d / name).write_text(json.dumps(dict(games=[g])))


def _scores(hs=24.0, as_=22.0):
    return pd.DataFrame([dict(game_id="G", home_score=hs, away_score=as_, total_line=47.0, spread_line=1.0)])


def test_only_saves_tuesday_noon_to_six_eastern():
    ok = lambda t: tt.in_window(pd.Timestamp(t, tz="America/New_York").tz_convert("UTC"))  # noqa: E731
    assert ok("2027-01-05 12:00") and ok("2027-01-05 17:59") and ok("2026-09-15 12:04")
    assert not ok("2027-01-05 11:59") and not ok("2027-01-05 18:00") and not ok("2027-01-06 12:04")


def test_tuesday_noon_is_the_one_before_kickoff():
    f = lambda t: tt.tuesday_noon(pd.Timestamp(t, tz="America/New_York")).tz_convert("America/New_York")  # noqa: E731
    want = pd.Timestamp("2027-01-05 12:00", tz="America/New_York")
    assert all(f(t) == want for t in ("2027-01-07 20:15", "2027-01-10 13:00", "2027-01-11 20:15"))


def test_grades_the_tuesday_line_and_the_same_side_on_the_close(tmp_path):
    _save(tmp_path, "tuesday_2027-01-05.json", 44.5)
    _save(tmp_path, "tuesday_2027-01-06.json", 50.0)  # a later save of the same game never replaces the first
    _save(tmp_path, "test_2027-01-04.json", 50.0)     # a trial run is never counted
    rows = tt.load_rows(tmp_path, _scores())          # total 46, home by 2
    r = tt.sr.record(rows, tt.MODEL, "total")
    assert len(rows) == 1 and (r["w"], r["l"], r["p"]) == (1, 0, 0)        # over 44.5 wins
    assert tt.close_record(rows, "total") == (0, 1, 0)                      # the same over loses at 47
    s = tt.sr.record(rows, tt.MODEL, "spread")
    assert (s["w"], s["l"]) == (1, 0) and tt.close_record(rows, "spread") == (0, 1, 0)  # away +3 covers, away +1 does not


def test_unplayed_and_lineless_games_are_shown_but_not_counted(tmp_path):
    _save(tmp_path, "tuesday_2027-01-05.json", None)
    blank = _scores(float("nan"), float("nan"))
    assert tt.sr.record(tt.load_rows(tmp_path, blank), tt.MODEL, "total")["n"] == 0
    h = tt.section(tmp_path, blank)
    assert "no pick" in h and "AAA +3" in h and "nothing settled yet" in h
    assert tt.section(tmp_path / "none", blank) == ""


def test_missing_results_needs_score_and_play_by_play():
    t = pd.Timestamp("2027-01-05 17:00", tz="UTC")
    g = pd.DataFrame(dict(game_id=["in", "no_score", "no_pbp", "old", "future"], home_score=[1.0, None, 3.0, None, None],
                          kickoff_utc=[t - pd.Timedelta(days=d) for d in (1, 1, 2, 30, -3)]))
    assert tt.missing_results(g, {"in", "no_score"}, t) == ["no_pbp", "no_score"]
