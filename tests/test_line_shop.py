import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts" / "experiments")]
import line_shop_tabpfn as ls  # noqa: E402

KO = pd.Timestamp("2026-10-11T17:00:00Z")


def ticks(total, over=1.91, under=1.91, spread=-3.0, close_total=None):
    rows = []
    for when, t in ((KO - pd.Timedelta(days=8), total), (KO - pd.Timedelta(hours=2), close_total or total)):
        if t != total:
            rows += [("total", total, s, when, 1.91, False) for s in ("over", "under")]
        rows += [("total", t, "over", when, over, True), ("total", t, "under", when, under, True)]
        rows += [("spread", spread, s, when, 1.91, True) for s in ("home", "away")]
    d = pd.DataFrame(rows, columns=["market", "line", "selection", "created_at_utc", "price", "active"])
    return d.assign(game_id="g", limit=1000.0).sort_values("created_at_utc", kind="stable")


def game(home=24, away=20):
    return pd.Series({"kickoff_utc": KO, "home_score": home, "away_score": away})


def test_best_offer_is_chosen_without_the_close_and_far_lines_are_dropped():
    t = {"pinnacle": ticks(45.0, close_total=47.0), "draftkings": ticks(44.5), "fanduel": ticks(45.0, over=1.95), "caesars": ticks(41.0)}
    p = {"m": pd.Series({"pred_margin": 3.0, "pred_total": 48.0})}
    r = pd.DataFrame(ls.shop_rows(t, game(), p, pd.Timedelta(days=6)))
    m = r[(r.market == "total") & (r.predictor == "m")].set_index("venue")
    assert "caesars" not in m.index and (m.dropped == 1).all()
    assert m.loc["BEST", "from"] == "draftkings" and m.loc["BEST", "points"] == 0.5   # half a point beats four cents
    assert m.loc["BEST", "ev"] > m.loc["pinnacle", "ev"] > 0
    assert (r[(r.market == "spread")].predictor == "no model").all()                  # no edge, so no bet
    assert m.loc["BEST", "res"] == -1 and m.loc["BEST", "pnl"] == -1.0                # 44 points, over 44.5


@pytest.mark.parametrize("market,side_a,line,want", [("spread", True, -3.0, 1), ("spread", False, -4.5, 1), ("spread", True, -4.0, 0), ("total", False, 44.5, 1), ("total", True, 43.5, 1)])
def test_grading(market, side_a, line, want):
    assert ls.graded(market, side_a, line, 1.9, game())[0] == want


def test_points_are_in_the_bettors_favour():
    t = {"pinnacle": ticks(45.0, spread=-3.0), "betmgm": ticks(45.5, spread=-2.5)}
    r = pd.DataFrame(ls.shop_rows(t, game(), {"m": pd.Series({"pred_margin": 0.0, "pred_total": 40.0})}, pd.Timedelta(days=6)))
    b = r[(r.predictor == "m") & (r.venue == "betmgm")].set_index("market").points
    assert b["total"] == 0.5 and b["spread"] == -0.5   # under gains, the road side loses
