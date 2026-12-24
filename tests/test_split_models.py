"""Spreads from ridge_v3, over/unders from the xgb_v3 + TabPFN average in one picks run."""
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from nfl_market.config import StakePolicy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name):
    s = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ps = _load("price_slate")


def _fake(totals):
    def f(games, model_id, as_of, upcoming, forecasts=None):
        return pd.DataFrame({"game_id": ["a", "b"], "model_id": model_id, "pred_margin": [1.0, 2.0] if model_id == "ridge_v3" else [9.0, 9.0],
                             "pred_total": totals[model_id], "pred_total_sd": 13.0 if model_id == "ridge_v3" else 12.0})
    return f


def test_default_takes_spread_from_ridge_and_total_from_the_average(monkeypatch):
    monkeypatch.setattr(ps, "forward_predictions", _fake({"ridge_v3": [44.0, 46.0], "xgb_v3": [40.0, 48.0], "tabpfn_v2": [42.0, 45.0]}))
    p, m, t = ps.build_predictions(None, "default", None, None)
    assert (m, t) == ("ridge_v3", "xgb_tabpfn")
    assert p.pred_margin.tolist() == [1.0, 2.0] and p.pred_total.tolist() == [41.0, 46.5]
    assert set(p.model_id) == {"ridge_v3"} and set(p.total_model_id) == {"xgb_tabpfn"} and p.raw_total_tabpfn_v2.tolist() == [42.0, 45.0]
    b = ps.add_blend_totals(p, None, None, None, None)   # the blend tracker keeps comparing ridge_v3 with ridge_v3 + xgb_v3
    assert b.raw_total_ridge_v3.tolist() == [44.0, 46.0] and b.raw_total_xgb_v3.tolist() == [40.0, 48.0] and b.raw_total_blend.tolist() == [42.0, 47.0]


@pytest.mark.parametrize("tab", [None, [42.0, None]])   # TabPFN fails to run, or misses a game
def test_without_tabpfn_every_total_comes_from_xgb_alone(monkeypatch, capsys, tab):
    ok = _fake({"ridge_v3": [44.0, 46.0], "xgb_v3": [40.0, 48.0], "tabpfn_v2": tab})

    def f(games, model_id, *a):
        if model_id == "tabpfn_v2" and tab is None:
            raise ImportError("no tabpfn")
        return ok(games, model_id, *a)

    monkeypatch.setattr(ps, "forward_predictions", f)
    p, m, t = ps.build_predictions(None, "default", None, None)
    assert (m, t) == ("ridge_v3", "xgb_v3") and p.pred_total.tolist() == [40.0, 48.0] and set(p.total_model_id) == {"xgb_v3"}
    assert "raw_total_tabpfn_v2" not in p and "WARNING: TabPFN could not run" in capsys.readouterr().out


def test_ridge_only_still_available_and_missing_total_stops_the_run(monkeypatch):
    monkeypatch.setattr(ps, "forward_predictions", _fake({"ridge_v3": [44.0, 46.0], "xgb_v3": [40.0, None]}))
    p, m, t = ps.build_predictions(None, "ridge_v3", None, None)
    assert (m, t) == ("ridge_v3", "ridge_v3") and p.pred_total.tolist() == [44.0, 46.0]
    with pytest.raises(ValueError, match="xgb_v3 gave no total for \\['b'\\]"):
        ps.build_predictions(None, "default", None, None)


def _edges(n):
    rows = []
    for i in range(n):
        for market, sel, mid in (("spread", "home", "ridge_v3"), ("total", "over", "xgb_tabpfn"), ("total", "under", "ridge_v3")):
            rows.append(dict(game_id=f"g{i}", season=2026, week=17, market=market, selection=sel, line=1.0, book="dk", odds_american=-110,
                             p_win=0.65, p_push=0.0, ev_per_unit=0.24, flags="", model_id=mid))
    return pd.DataFrame(rows)


def test_week_cap_covers_spreads_and_totals_together():
    none = pd.DataFrame(columns=["game_id", "season", "week", "market", "stake_units", "status"])
    b = ps.size_run(_edges(3), "ridge_v3", "xgb_tabpfn", StakePolicy(), none)
    assert len(b) == 6 and dict(zip(b.market, b.model_id)) == {"spread": "ridge_v3", "total": "xgb_tabpfn"}
    assert not ((b.market == "total") & (b.selection == "under")).any()   # ridge_v3's own total edge is not this run's
    assert ps.size_run(_edges(8), "ridge_v3", "xgb_tabpfn", StakePolicy(), none).stake_units.sum() == pytest.approx(StakePolicy().max_week_units)
    assert ps.size_run(pd.DataFrame(), "ridge_v3", "xgb_tabpfn", StakePolicy(), none).empty


def test_blend_tracker_reads_ridge_total_from_old_and_new_slates():
    bp = _load("build_picks_page")
    g = dict(kick="2026-12-27T18:00:00+00:00", mkt_total=45.0, raw_blend_total=47.0, raw_total=48.0,
             cand=[dict(market="total", sel="over", line=45.0, odds=-110), dict(market="total", sel="under", line=45.0, odds=-110)])
    now = pd.Timestamp("2026-12-26T00:00Z")
    old, new = dict(g), dict(g, raw_ridge_total=43.0)
    bp.add_blend_tracker([old, new], now)
    assert old["blend_total"]["raw_ridge"] == 48.0 and old["blend_total"]["ridge_bet"]["sel"] == "over"
    assert new["blend_total"]["raw_ridge"] == 43.0 and new["blend_total"]["ridge_bet"]["sel"] == "under"


def test_page_names_the_model_behind_the_totals():
    bp = _load("build_picks_page")
    assert bp.total_source([{"total_model": "xgb_tabpfn"}]) == "the average of xgb_v3 and TabPFN"
    assert "could not run" in bp.total_source([{"total_model": "xgb_v3"}])
    line = bp._fact_line(bp.TABPFN_DRIVER, dict(home="A", away="B"), dict(xgb_total=40.0, tabpfn_total=44.0))
    assert "XGBoost says 40.0" in line and "TabPFN says 44.0" in line
