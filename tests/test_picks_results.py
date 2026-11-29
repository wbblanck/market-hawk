import importlib.util
import sys
import json
import os
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
_spec = importlib.util.spec_from_file_location("picks_results", Path(__file__).resolve().parents[1] / "scripts" / "picks_results.py")
pr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pr)


def _game(bets, gid="2026_12_AAA_BBB", kick="2026-11-29T18:00:00+00:00"):
    return dict(id=gid, away="AAA", home="BBB", kick=kick, fair_home_spread=-3.0, mkt_home_spread=-6.5,
                mkt_spread_odds=-110, fair_total=45.0, mkt_total=41.5, p_home=0.6, bets=bets)


def test_grade_settles_each_market():
    bets = [dict(market="moneyline", sel="away", line=None, odds=200, p=0.4, ev=0.2, stake=1.0),
            dict(market="total", sel="over", line=41.5, odds=-110, p=0.6, ev=0.1, stake=1.0),
            dict(market="spread", sel="home", line=-3.0, odds=-110, p=0.5, ev=0.05, stake=1.0)]
    scores = pd.DataFrame([dict(game_id="2026_12_AAA_BBB", home_score=20.0, away_score=17.0)])
    (row,) = pr.grade({"2026_12_AAA_BBB": _game(bets)}, scores)
    assert [b["result"] for b in row["graded_bets"]] == ["loss", "loss", "push"]
    assert row["margin"] == 3.0 and row["total"] == 37.0
    s = pr.summary([row])
    assert (s["w"], s["l"], s["p"]) == (0, 2, 1)
    assert round(s["units"], 6) == -2.0


def test_unfinished_games_are_not_graded():
    scores = pd.DataFrame([dict(game_id="2026_12_AAA_BBB", home_score=float("nan"), away_score=float("nan"))])
    assert pr.grade({"2026_12_AAA_BBB": _game([])}, scores) == []


def test_ledger_uses_last_slate_before_the_cutoff(tmp_path):
    early = _game([dict(market="total", sel="over", line=41.5, odds=-110, p=0.6, ev=0.1, stake=1.0)])
    late = _game([])  # a rerun inside the 15-minute window records no bets
    for name, g, t in [("a.json", early, "2026-11-29T10:00:00Z"), ("b.json", late, "2026-11-29T17:50:00Z")]:
        (tmp_path / name).write_text(json.dumps([g]))
        ts = pd.Timestamp(t).timestamp()
        os.utime(tmp_path / name, (ts, ts))
    led = pr.load_ledger(tmp_path)
    assert len(led["2026_12_AAA_BBB"]["bets"]) == 1


def test_empty_results_message():
    assert "No finished games yet" in pr.results_html([], "now")


def test_missed_panel_explains_a_lost_total():
    g = _game([dict(market="total", sel="over", line=41.5, odds=-110, p=0.6, ev=0.1, stake=1.0)])
    g["explain"] = {"total": {"Recent scoring (last 8 games)": 1.4, "Rest": -0.3, "intercept": 44.3, "prediction": 45.0}}
    scores = pd.DataFrame([dict(game_id=g["id"], home_score=20.0, away_score=10.0)])
    (row,) = pr.grade({g["id"]: g}, scores)
    txt = pr.missed_html(row["graded_bets"][0], row)
    assert "30 points" in txt and "recent scoring" in txt and "One loss is not a verdict" in txt


def test_scorecard_parses_the_walkforward_table():
    import picks_theme

    md = ("## Pooled, test seasons\n\n| model_id | mae_margin | mae_total |\n|---|---|---|\n"
          "| ridge_v2 | 10.11 | 10.68 |\n| BENCHMARK: line | 9.82 | 10.44 |\n\n### Next\n")
    rows, _ = picks_theme.parse_scorecard(md)
    assert [r["model_id"] for r in rows] == ["ridge_v2", "BENCHMARK: line"]
    assert "none has beaten the market" in picks_theme.scorecard_html(md)


def test_logos_cover_every_team_and_aliases():
    import picks_theme, team_logos
    assert len(team_logos.LOGOS) == 32
    for ab in ("LA", "WSH", "KC", "WAS"):
        assert picks_theme.logo(ab).startswith("<svg")
    assert picks_theme.logo("XXX") == ""
    m = picks_theme.matchup("ATL", "MIN", "away")
    assert m.count('class="tm lean"') == 1 and "Model leans" in m
