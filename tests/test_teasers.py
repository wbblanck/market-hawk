import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_picks_page as bp
import picks_results as pr
from nfl_market.markets import teasers


def test_only_the_rule_lines_qualify_and_the_right_side_is_teased():
    assert teasers.teaser_leg(-8.0) == dict(market="spread", sel="home", line=-8.0, teased=-2.0)
    assert teasers.teaser_leg(8.5) == dict(market="spread", sel="away", line=-8.5, teased=-2.5)
    assert teasers.teaser_leg(2.5) == dict(market="spread", sel="home", line=2.5, teased=8.5)
    assert teasers.teaser_leg(-1.5) == dict(market="spread", sel="away", line=1.5, teased=7.5)
    for hs in (None, 0, -1, 1, 3, -3, -7, 7, -9, 9):
        assert teasers.teaser_leg(hs) is None


def test_break_even_matches_the_price():
    assert abs((120 / 220) ** 0.5 - teasers.BREAK_EVEN) < 0.001


def test_pairs_stay_inside_a_week_in_kickoff_order():
    legs = [dict(id=i, week=w, kick=k) for i, w, k in (("c", 16, "3"), ("a", 16, "1"), ("b", 16, "2"), ("d", 17, "4"), ("e", 17, "5"))]
    assert [(a["id"], b["id"]) for a, b in teasers.pair_legs(legs)] == [("a", "b"), ("d", "e")]


def test_pair_settlement():
    assert teasers.settle_pair("win", "win") == "win"
    assert teasers.settle_pair("win", "push") == "push"
    assert teasers.settle_pair("push", "loss") == "loss"


def _g(gid, hs, kick="2026-12-27T18:00:00+00:00"):
    return dict(id=gid, away="AAA", home="BBB", kick=kick, mkt_home_spread=hs, mkt_spread_odds=-110, mkt_total=44.5, fair_home_spread=hs,
                fair_total=44.5, p_home=0.5, bets=[], cand=[])


def test_legs_are_recorded_before_the_cutoff_graded_and_kept_out_of_the_model_record(tmp_path):
    games = [_g("2026_16_A_B", -8.0), _g("2026_16_C_D", 2.0), _g("2026_16_E_F", -3.0), _g("2026_16_G_H", -8.0, "2026-12-27T10:05:00+00:00")]
    assert bp.add_teaser_legs(games, pd.Timestamp("2026-12-27T10:00:00Z")) == 2  # not the -3, not the game inside 15 minutes
    f = tmp_path / "slate.json"
    f.write_text(json.dumps(games))
    ts = pd.Timestamp("2026-12-27T10:00:00Z").timestamp()
    os.utime(f, (ts, ts))
    # home by 3 covers -2; home loses by 7 covers +8
    scores = pd.DataFrame([dict(game_id=g["id"], home_score=h, away_score=a) for g, (h, a) in zip(games, ((20, 17), (10, 17), (30, 0), (30, 0)))])
    rows = pr.grade(pr.load_ledger(tmp_path), scores)
    legs = {r["id"]: r["graded_teaser"] for r in rows}
    assert legs["2026_16_A_B"]["result"] == legs["2026_16_C_D"]["result"] == "win"
    assert legs["2026_16_E_F"] is None and legs["2026_16_G_H"] is None
    assert pr.summary(rows)["n_bets"] == 0
    txt = pr.teaser_html(rows)
    assert "Legs 2-0 (100.0%)" in txt and "1-0, +0.83 units" in txt
    assert "Teasers" in pr.results_html(rows, "now")


def test_empty_tracker_says_so():
    assert "None settled yet" in pr.teaser_html([])
