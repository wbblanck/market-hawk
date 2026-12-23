"""Best-price line on the picks page: fees, Kalshi mapping, choosing an offer, budget rules for page mode."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

from nfl_market.collectors.capture import MODE_PAGE, ProviderBudget, budget_check
from nfl_market.markets import best_price as bp

GAME = {"id": "2026_16_LA_SEA", "away": "LA", "home": "SEA", "kick": pd.Timestamp("2026-12-26T01:15Z")}
LADDER = pd.DataFrame(
    [("2026_16_LA_SEA", "spread", "home", ln, w, 1 - w - p) for ln, w, p in
     ((-3.5, .47, 0), (-3.0, .47, .09), (-2.5, .56, 0), (-6.5, .36, 0))],
    columns=["game_id", "market", "selection", "line", "p_win", "p_loss"])


def q(venue, line, american, size=None):
    return {"game_id": GAME["id"], "market": "spread", "sel": "home", "line": line, "price": bp.decimal(american),
            "venue": venue, "size": size}


def best(quotes, line=-3.0, odds=-110):
    return bp.best_offer(quotes, LADDER, GAME["id"], "spread", "home", line, odds)


def test_fee_is_taken_off_exchanges_only():
    assert bp.net_decimal(2.0, "draftkings") == 2.0
    assert bp.net_decimal(2.0, "kalshi") == pytest.approx(1 / 0.5175)
    assert bp.net_decimal(2.0, "novig") == pytest.approx(1 / 0.5075)
    assert bp.american(bp.net_decimal(2.0, "kalshi")) == -107


def test_american_round_trip():
    for a in (-250, -110, -101, 100, 105, 240):
        assert bp.american(bp.decimal(a)) == a


def test_fee_can_flip_the_winner():
    o = best([q("kalshi", -3.0, 100, 5000), q("fanduel", -3.0, -105)])
    assert o["venue"] == "fanduel" and o["gain"] > 0 and o["n_venues"] == 2


def test_better_number_beats_better_price_through_three():
    assert best([q("betmgm", -2.5, -118), q("fanduel", -3.0, -108)])["venue"] == "betmgm"


def test_worse_number_only_when_the_line_is_gone():
    worse = q("novig", -3.5, 150)
    o = best([worse, q("fanduel", -3.0, -115)])
    assert o["venue"] == "fanduel" and not o["moved"]
    assert best([worse])["moved"]
    assert bp.edge_in_points("total", "over", 44.5, 45) == .5 and bp.edge_in_points("total", "under", 44.5, 45) == -.5


def test_small_far_and_other_side_offers_are_skipped():
    other = dict(q("fanduel", 3.0, 150), sel="away")
    assert best([q("kalshi", -3.0, 200, 40), q("novig", -6.5, 400), other]) is None
    assert best([q("prophetx", -3.0, 100)])["size"] is None  # unknown size is kept and said so on the page


def test_no_chance_for_the_pick_means_no_line():
    assert best([q("fanduel", -3.0, -105)], line=-9.0) is None


def test_kalshi_sides_sizes_and_team_codes():
    assert bp.kalshi_event_key("LA", "SEA", GAME["kick"]) == "26DEC25LARSEA"
    m = {"status": "active", "strike_type": "greater", "floor_strike": 3.5, "yes_ask_dollars": "0.4500",
         "no_ask_dollars": "0.5600", "yes_ask_size_fp": "1000", "yes_bid_size_fp": "200"}
    ev = [{"event_ticker": "KXNFLSPREAD-26DEC25LARSEA", "markets": [dict(m, ticker="KXNFLSPREAD-26DEC25LARSEA-LAR4")]},
          {"event_ticker": "KXNFLTOTAL-26DEC25LARSEA", "markets": [dict(m, ticker="x-44", floor_strike=43.5)]},
          {"event_ticker": "KXNFLTOTAL-26DEC25GBCHI", "markets": [dict(m, ticker="x-44", floor_strike=43.5)]}]
    got = {(r["market"], r["sel"], r["line"]): (round(1 / r["price"], 4), round(r["size"])) for r in bp.kalshi_quotes(ev, [GAME])}
    assert got == {("spread", "away", -3.5): (.45, 450), ("spread", "home", 3.5): (.56, 112),
                   ("total", "over", 43.5): (.45, 450), ("total", "under", 43.5): (.56, 112)}


def test_page_mode_uses_the_early_floor():
    b = ProviderBudget("parlay_api", monthly_cap=300, cost_per_call=3, floor_early=400, floor_close=250)
    row = {"at": "2026-12-22T00:00:00Z", "provider": "parlay_api", "status": "called", "remaining": "401", "last": "3"}
    ok, why = budget_check(b, [row], "2026-12-23T00:00:00Z", MODE_PAGE)
    assert not ok and "floor" in why
    assert budget_check(b, [dict(row, remaining="500")], "2026-12-23T00:00:00Z", MODE_PAGE)[0]


def test_page_line_is_optional_and_says_what_it_compared(tmp_path):
    import json

    import build_picks_page as page

    g, b = GAME, {"market": "spread", "sel": "home", "line": -3.0, "odds": -110}
    now = pd.Timestamp("2026-12-23T13:00Z")
    lad, pr = tmp_path / "market_ladder.csv", tmp_path / "p.json"
    assert page.load_best_prices(None, lad, now) is None and page.best_html(None, g, b) == "" and page.best_note(None) == ""
    LADDER.to_csv(lad, index=False)
    pr.write_text(json.dumps({"checked_at": "2026-12-23T12:50:00+00:00", "missing": ["Kalshi"], "quotes": [q("novig", -3.0, 104)]}))
    d = page.load_best_prices(str(pr), lad, now)
    h = page.best_html(d, g, b)
    assert "Novig" in h and "SEA -3 at +101 after fees" in h and "not shown" in h
    assert "Kalshi" in page.best_note(d)
    assert page.load_best_prices(str(pr), lad, now + pd.Timedelta(hours=3)) is None  # too old to show
