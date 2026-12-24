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


def _fake_pbp():
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(1)
    teams = [f"T{i:02d}" for i in range(32)]
    rows = []
    for gi in range(32):
        a, h = teams[gi], teams[(gi + 1) % 32]
        for k in range(120):
            off, dfn = (a, h) if k % 2 else (h, a)
            is_pass = rng.random() < .6
            rows.append(dict(game_id=f"g{gi}", game_date=pd.Timestamp("2026-10-04") + pd.Timedelta(days=gi % 7), posteam=off, defteam=dfn,
                             **{"pass": float(is_pass), "rush": float(not is_pass)}, epa=rng.normal(0, 1), success=float(rng.random() < .45),
                             qb_dropback=float(is_pass), yards_gained=float(rng.integers(-3, 25)), pass_attempt=float(is_pass),
                             rush_attempt=float(not is_pass), down=float(rng.integers(1, 5)), third_down_converted=float(rng.random() < .4),
                             third_down_failed=float(rng.random() < .3), special=0.0, fixed_drive=float(k // 10),
                             fixed_drive_result="Touchdown" if rng.random() < .2 else "Punt", passer_player_id=f"p{off}",
                             passer_player_name=f"QB {off}", sack=0.0))
    return pd.DataFrame(rows)


def test_matchup_context_block_ranks_and_is_labelled_not_used():
    import matchup_context as mc
    import pandas as pd
    ctx = mc.Context(_fake_pbp())
    h = ctx.for_game("T00", "T01", pd.Timestamp("2026-11-29T18:00:00Z"))
    assert "not used by the model" in h and "T00 offence" in h and "T01 defence" in h and 'class="rk' in h
    t = mc.tables(_fake_pbp(), pd.Timestamp("2026-10-06"))
    assert t["off"]["epa_play"].notna().sum() >= 1
    # games on or after the cutoff are excluded
    assert t["games"] < mc.tables(_fake_pbp(), pd.Timestamp("2026-11-01"))["games"]
    assert mc.Context(None).for_game("A", "B", pd.Timestamp("2026-11-29T18:00:00Z")) == ""


def _weather_game(kick, gid, line=41.5, bets=()):
    return dict(_game(list(bets), gid=gid, kick=kick), wx_under=dict(market="total", sel="under", line=line, odds=-105, stake=1.0))


def test_weather_unders_count_in_the_record_from_dec_24_only():
    led = {g["id"]: g for g in [
        _weather_game("2026-12-24T04:59:00+00:00", "2026_16_AAA_BBB"),  # Dec 23, 11:59 PM ET: still the separate test
        _weather_game("2026-12-25T01:15:00+00:00", "2026_16_CCC_DDD"),
        _weather_game("2026-12-27T18:00:00+00:00", "2026_16_EEE_FFF", line=30.5,
                      bets=[dict(market="spread", sel="home", line=-2.5, odds=-110, p=0.55, ev=0.05, stake=1.0)])]}
    scores = pd.DataFrame([dict(game_id=i, home_score=20.0, away_score=17.0) for i in led])
    rows = pr.grade(led, scores)
    s = pr.summary(rows)
    assert (s["w"], s["l"], s["n_bets"]) == (2, 1, 3)  # one under won, one lost, plus the spread; the Dec 23 under is left out
    assert round(s["units"], 6) == round(100 / 105 + 100 / 110 - 1, 6)
    by = {r["id"]: r for r in rows}
    assert by["2026_16_AAA_BBB"]["graded_bets"] == [] and by["2026_16_AAA_BBB"]["graded_wx"]["result"] == "win"
    h = pr.results_html(rows, "Updated now.")
    assert "2-1-0<small>W-L-P on 3 paper bets" in h
    assert "Counted so far: 1-1-0" in h and "not in the record above: 1-0-0" in h
    assert "came from the bad-weather rule, not the model" in h and "Why it lost" in h


def test_page_shows_a_weather_under_as_the_games_paper_bet():
    _s = importlib.util.spec_from_file_location("build_picks_page", Path(__file__).resolve().parents[1] / "scripts" / "build_picks_page.py")
    bp = importlib.util.module_from_spec(_s)
    _s.loader.exec_module(bp)
    cand = [dict(market="total", sel="under", line=41.5, odds=-108, p=0.4, ev=-0.1)]
    over = dict(market="total", sel="over", line=41.5, odds=-110, p=0.55, ev=0.05, stake=1.0)
    side = dict(market="spread", sel="home", line=-6.5, odds=-110, p=0.55, ev=0.05, stake=1.0)
    gs = [dict(_game([over, side], gid="2099_16_AAA_BBB", kick="2099-12-27T18:00:00+00:00"), cand=cand),
          dict(_game([], gid="2099_16_CCC_DDD", kick="2099-12-27T18:00:00+00:00"), cand=cand)]
    fc = pd.DataFrame({"game_id": [g["id"] for g in gs], "bad_weather": True})
    assert bp.add_weather_unders(gs, fc, pd.Timestamp("2099-12-25T18:00:00Z")) == 2
    assert gs[0]["bets"] == [side]  # one total bet per game: the under replaces the model's over
    t = {"intercept": 45.0, "prediction": 45.0}
    page = bp.build(gs, {g["id"]: {"margin": dict(t), "total": dict(t), "facts": {}} for g in gs}, "Updated now.")
    assert page.count("picked by the weather rule") == 2 and "No paper bet" not in page
    assert page.count("this one comes from the bad-weather rule") == 2
    assert page.count('<td class="n">weather under</td>') == 1


def test_add_weather_unders_only_flagged_future_games():
    _s = importlib.util.spec_from_file_location("build_picks_page", Path(__file__).resolve().parents[1] / "scripts" / "build_picks_page.py")
    bp = importlib.util.module_from_spec(_s)
    _s.loader.exec_module(bp)
    cand = [dict(market="total", sel="under", line=41.5, odds=-108, p=0.4, ev=-0.1)]
    gs = [dict(_game([], gid=i, kick=k), cand=cand) for i, k in
          [("A", "2026-11-30T01:20:00+00:00"), ("B", "2026-11-30T01:20:00+00:00"), ("C", "2026-11-29T18:05:00+00:00")]]
    fc = pd.DataFrame({"game_id": ["A", "B", "C"], "bad_weather": [True, False, True]})
    n = bp.add_weather_unders(gs, fc, pd.Timestamp("2026-11-29T18:00:00Z"))
    assert n == 1 and gs[0]["wx_under"]["odds"] == -108 and "wx_under" not in gs[1] and "wx_under" not in gs[2]


def test_watch_list_rules():
    from nfl_market.markets.watch_list import watch_picks
    base = dict(mkt_home_spread=-3.0, mkt_spread_odds=-110, fair_home_spread=-5.0, mkt_total=44.5, cand=[
        dict(market="total", sel="under", line=44.5, odds=-105), dict(market="spread", sel="away", line=3.0, odds=-112)])
    # Monday 8:15 PM ET: MNF + primetime under merged into one note
    (w,) = watch_picks(dict(base, kick="2026-12-01T01:15:00+00:00"))
    assert w["sel"] == "under" and w["rules"] == ["mnf_under", "prime_under"] and w["odds"] == -105
    # Sunday 1 PM ET, nothing
    assert watch_picks(dict(base, kick="2026-11-29T18:00:00+00:00"), 7, 7) == []
    # off a bye: model's side (home, model -5 vs market -3)
    (w,) = watch_picks(dict(base, kick="2026-11-29T18:00:00+00:00"), 14, 7)
    assert (w["market"], w["sel"], w["line"], w["rules"]) == ("spread", "home", -3.0, ["bye_model"])
    # total 49+: away team ATS at +3
    (w,) = watch_picks(dict(base, mkt_total=49.5, kick="2026-11-29T18:00:00+00:00"), 7, 7)
    assert (w["sel"], w["line"], w["odds"], w["rules"]) == ("away", 3.0, -112, ["total49_away"])


def test_watch_list_graded_separately(tmp_path):
    g = _game([dict(market="total", sel="over", line=41.5, odds=-110, p=0.6, ev=0.1, stake=1.0)])
    g["watch"] = [dict(rules=["prime_under"], market="total", sel="under", line=41.5, odds=-110, stake=1.0)]
    (tmp_path / "a.json").write_text(json.dumps([g]))
    ts = pd.Timestamp("2026-11-29T10:00:00Z").timestamp()
    os.utime(tmp_path / "a.json", (ts, ts))
    scores = pd.DataFrame([dict(game_id="2026_12_AAA_BBB", home_score=20.0, away_score=17.0)])
    (row,) = pr.grade(pr.load_ledger(tmp_path), scores)
    assert row["graded_watch"][0]["result"] == "win"
    assert (pr.summary([row])["w"], pr.summary([row])["l"]) == (0, 1)
    h = pr.results_html([row], "Updated now.")
    assert "Watch list" in h and "Primetime under 1-0-0" in h


def test_early_total_uses_earliest_pick_and_scores_clv(tmp_path):
    first = _game([])
    first["early_total"] = dict(market="total", sel="over", line=41.5, odds=-110, stake=1.0, raw_total=44.0)
    second = _game([])
    second["early_total"] = dict(market="total", sel="over", line=43.5, odds=-110, stake=1.0, raw_total=44.6)
    for name, g, t in [("a.json", first, "2026-11-25T13:00:00Z"), ("b.json", second, "2026-11-29T13:00:00Z")]:
        (tmp_path / name).write_text(json.dumps([g]))
        ts = pd.Timestamp(t).timestamp()
        os.utime(tmp_path / name, (ts, ts))
    led = pr.load_ledger(tmp_path)
    assert led["2026_12_AAA_BBB"]["early_total"]["line"] == 41.5
    scores = pd.DataFrame([dict(game_id="2026_12_AAA_BBB", home_score=24.0, away_score=20.0, total_line=44.0)])
    (row,) = pr.grade(led, scores)
    e = row["graded_early"]
    assert e["result"] == "win" and e["clv"] == 2.5
    assert pr.summary([row])["n_bets"] == 0  # kept out of the model's record
    h = pr.results_html([row], "Updated now.")
    assert "Early totals" in h and "+2.50 points" in h


def test_ledger_dots_carry_bet_detail():
    import picks_theme
    out = picks_theme.ledger_svg([("A@B", 0.91, True, "A @ B · Over 43.5 at -110 · Won +0.91u"),
                                  ("C@D", -1.0, False, "C @ D · C +3 at -110 · Lost -1.00u")])
    assert out.count('class="hit"') == 2 and "<script>" in out
    assert "Bet 2: C @ D" in out and "running -0.09u" in out
    assert 'class="hit"' not in picks_theme.ledger_svg([("A@B", 0.91, True)])


def _bp():
    s = importlib.util.spec_from_file_location("build_picks_page", Path(__file__).resolve().parents[1] / "scripts" / "build_picks_page.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_blend_tracker_records_blend_and_ridge_control():
    bp = _bp()
    cand = [dict(market="total", sel="over", line=41.5, odds=-108, p=0.5, ev=0.0),
            dict(market="total", sel="under", line=41.5, odds=-112, p=0.5, ev=0.0)]
    base = dict(cand=cand, mkt_total=41.5, raw_total=43.0, raw_blend_total=40.0)
    gs = [dict(_game([], gid="A", kick="2026-11-30T01:20:00+00:00"), **base),                     # blend under, ridge over
          dict(_game([], gid="B", kick="2026-11-30T01:20:00+00:00"), **dict(base, raw_blend_total=41.9)),   # blend inside 1 pt
          dict(_game([], gid="C", kick="2026-11-29T18:05:00+00:00"), **base),                     # inside 15 minutes
          dict(_game([], gid="D", kick="2026-11-30T01:20:00+00:00"), cand=cand, mkt_total=41.5, raw_total=43.0)]  # no blend column
    n = bp.add_blend_tracker(gs, pd.Timestamp("2026-11-29T18:00:00Z"))
    assert n == 2
    a, b = gs[0]["blend_total"], gs[1]["blend_total"]
    assert a["blend_bet"]["sel"] == "under" and a["blend_bet"]["odds"] == -112 and a["ridge_bet"]["sel"] == "over"
    assert b["blend_bet"] is None and b["ridge_bet"]["sel"] == "over"
    assert "blend_total" not in gs[2] and "blend_total" not in gs[3]


def test_blend_tracker_is_graded_in_its_own_record(tmp_path):
    g = _game([])
    g["blend_total"] = dict(line=41.5, raw_ridge=43.0, raw_blend=40.0,
                            blend_bet=dict(market="total", sel="under", line=41.5, odds=-112, stake=1.0),
                            ridge_bet=dict(market="total", sel="over", line=41.5, odds=-108, stake=1.0))
    (tmp_path / "a.json").write_text(json.dumps([g]))
    ts = pd.Timestamp("2026-11-29T10:00:00Z").timestamp()
    os.utime(tmp_path / "a.json", (ts, ts))
    scores = pd.DataFrame([dict(game_id="2026_12_AAA_BBB", home_score=20.0, away_score=17.0)])  # total 37
    (row,) = pr.grade(pr.load_ledger(tmp_path), scores)
    bl = row["graded_blend"]
    assert bl["blend_bet"]["result"] == "win" and bl["ridge_bet"]["result"] == "loss"
    assert (pr.summary([row])["w"], pr.summary([row])["l"]) == (0, 0)  # model's record excludes the tracker
    h = pr.results_html([row], "Updated now.")
    assert "Totals blend test" in h and "blend 3.00 points" in h and "ridge_v3 6.00" in h and "market 4.50" in h


def test_blend_tracker_empty_message():
    assert "None settled yet" in pr.blend_html([])
