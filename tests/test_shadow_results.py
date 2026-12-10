"""Shadow tracker scoring: sides, prices, pushes, the latest-before-kickoff rule and the race tab."""
import importlib.util
import json
import os
from pathlib import Path

import pandas as pd

_s = importlib.util.spec_from_file_location("shadow_results", Path(__file__).resolve().parents[1] / "scripts" / "shadow_results.py")
sr = importlib.util.module_from_spec(_s)
_s.loader.exec_module(sr)

CAND = [dict(market="total", sel="over", line=44.5, odds=-105), dict(market="total", sel="under", line=44.5, odds=-115),
        dict(market="spread", sel="home", line=-3.0, odds=-110), dict(market="spread", sel="away", line=3.0, odds=102)]


def _row(preds, final=None):
    r = dict(id="2026_15_AAA_BBB", kick="2026-12-20T18:00:00+00:00", away="AAA", home="BBB", mkt_home_spread=-3.0, mkt_total=44.5,
             cand=CAND, preds=preds, final=False)
    if final:
        hs, as_ = final
        r.update(final=True, home_score=hs, away_score=as_, margin=hs - as_, total=hs + as_)
    return r


def test_pick_sides_prices_and_no_pick_on_the_line():
    r = _row({"m": dict(margin=2.0, total=46.0), "n": dict(margin=4.5, total=44.5)})
    b = sr.pick(r, "m", "spread")  # home -3 needs margin > 3; model says 2, so away +3
    assert (b["sel"], b["line"], b["odds"]) == ("away", 3.0, 102)
    assert sr.pick(r, "n", "spread")["sel"] == "home"
    t = sr.pick(r, "m", "total")
    assert (t["sel"], t["odds"]) == ("over", -105)
    assert sr.pick(r, "n", "total") is None  # equal to the line: no bet
    assert sr.pick(r, "missing", "total") is None


def test_grading_and_push_and_default_price():
    r = _row({"m": dict(margin=2.0, total=40.0)}, final=(20, 24))  # home loses by 4, total 44
    g = sr.graded(r, "m", "spread")
    assert g["result"] == "win" and round(g["pnl"], 3) == 1.02  # away +3 covers at +102
    assert sr.graded(r, "m", "total")["result"] == "win"  # under 44.5
    r2 = _row({"m": dict(margin=5.0, total=40.0)}, final=(24, 20))  # home wins by 4: home -3 wins; total 44 under
    r2["cand"] = None
    g2 = sr.graded(r2, "m", "spread")
    assert g2["odds"] == -110 and g2["result"] == "win"
    rec = sr.record([r, r2], "m", "total")
    assert (rec["w"], rec["l"], rec["p"]) == (2, 0, 0)


def test_latest_shadow_file_before_cutoff(tmp_path):
    def w(name, as_of, total):
        (tmp_path / name).write_text(json.dumps(dict(as_of=as_of, games=[dict(id="G", kick="2026-12-20T18:00:00+00:00",
                                                                           preds={"m": dict(margin=1.0, total=total)})])))
    w("shadow_1.json", "2026-12-16T13:00:00+00:00", 40.0)
    w("shadow_2.json", "2026-12-20T13:00:00+00:00", 42.0)
    w("shadow_3.json", "2026-12-20T17:50:00+00:00", 99.0)  # inside the 15 minutes before kickoff: ignored
    assert sr.load_shadow(tmp_path)["G"]["m"]["total"] == 42.0


def test_race_html_empty_and_filled():
    assert "No tracked games yet" in sr.race_html([], "Updated now.")
    rows = [_row({sr.TOTAL_MODEL: dict(margin=2.0, total=46.0), sr.SPREAD_MODEL: dict(margin=2.0, total=46.0)}, final=(20, 24))]
    h = sr.race_html(rows, "Updated now.")
    assert sr.RACE_START in h and sr.RACE_END in h and "Over/under: tabpfn_v2_wk" in h and "1-0-0" in h


def test_baseline_covers_every_model_and_shows_in_the_table():
    b = sr.baseline()
    assert all((m, "spread") in b for m in sr.ORDER) and sum(1 for m in sr.ORDER if (m, "total") in b) >= 28
    assert b[(sr.TOTAL_MODEL, "total")]["w"] == 110 and b[(sr.TOTAL_MODEL, "total")]["l"] == 83
    h = sr.race_html([], "Updated now.")
    assert "110-83" in h and "wk 1-13" in h


def test_model_scorecard_section_lists_every_tracked_model():
    import picks_theme

    csv = (Path(__file__).resolve().parents[1] / "docs" / "results" / "model_scorecard.csv").read_text()
    h = picks_theme.model_scorecard_html(csv)
    for m in sr.ORDER:
        assert f">{m}<" in h
    assert "How the models compare" in h and "52.4%" in h
