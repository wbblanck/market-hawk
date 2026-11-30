"""OddsPapi history parsing, quota guard, tick-based main line/open/close and CLV-EV (20261130-open-lines-01)."""
from __future__ import annotations

import pandas as pd
import pytest

from nfl_market.integrations.sharp.oddspapi import (
    QuotaExceeded,
    QuotaGuard,
    _usage_numbers,
    game_line_markets,
    nfl_tournament_id,
    parse_history,
)
from nfl_market.markets.ticks import (
    Board,
    close_at,
    close_implied_win_prob,
    clv_ev,
    main_line_at,
    open_time,
    orient,
)

KO = pd.Timestamp("2026-10-11T17:00:00Z")
MARKETS = [
    {"marketId": 1001, "sportId": 14, "playerProp": False, "handicap": -3.0, "period": "result", "marketType": "spreads",
     "outcomes": [{"outcomeId": 1001, "outcomeName": "1"}, {"outcomeId": 1002, "outcomeName": "2"}]},
    {"marketId": 1003, "sportId": 14, "playerProp": False, "handicap": -3.5, "period": "result", "marketType": "spreads",
     "outcomes": [{"outcomeId": 1003, "outcomeName": "1"}, {"outcomeId": 1004, "outcomeName": "2"}]},
    {"marketId": 2001, "sportId": 14, "playerProp": False, "handicap": 44.5, "period": "result", "marketType": "totals",
     "outcomes": [{"outcomeId": 2001, "outcomeName": "Over"}, {"outcomeId": 2002, "outcomeName": "Under"}]},
    {"marketId": 2003, "sportId": 14, "playerProp": False, "handicap": 45.5, "period": "result", "marketType": "totals",
     "outcomes": [{"outcomeId": 2003, "outcomeName": "Over"}, {"outcomeId": 2004, "outcomeName": "Under"}]},
    # ignored: first half, player prop, other sport, team total
    {"marketId": 3001, "sportId": 14, "playerProp": False, "handicap": 22.5, "period": "p1", "marketType": "totals",
     "outcomes": [{"outcomeId": 3001, "outcomeName": "Over"}, {"outcomeId": 3002, "outcomeName": "Under"}]},
    {"marketId": 3003, "sportId": 14, "playerProp": True, "handicap": 250.5, "period": "result", "marketType": "totals",
     "outcomes": []},
    {"marketId": 106, "sportId": 10, "playerProp": False, "handicap": 0.5, "period": "fulltime", "marketType": "totals",
     "outcomes": []},
    {"marketId": 3005, "sportId": 14, "playerProp": False, "handicap": 20.5, "period": "result",
     "marketType": "teamtotals-team1", "outcomes": []},
]


def rec(t, price, active=True, limit=500.0):
    return {"createdAt": pd.Timestamp(t).isoformat(), "price": price, "limit": limit, "active": active}


def body():
    o = KO - pd.Timedelta(days=7)
    c = KO - pd.Timedelta(hours=1)
    return {"fixtureId": "id1", "bookmakers": {"pinnacle+30": {"markets": {
        # spread -3 (participant 1): opens balanced, later moves off
        "1001": {"outcomes": {"1001": {"players": {"0": [rec(o, 1.95), rec(c, 2.30)]}},
                              "1002": {"players": {"0": [rec(o, 1.95), rec(c, 1.65)]}}}},
        # spread -3.5 offered only near the close, balanced then
        "1003": {"outcomes": {"1003": {"players": {"0": [rec(c, 1.95)]}},
                              "1004": {"players": {"0": [rec(c, 1.95)]}}}},
        # total 44.5 open balanced; pulled (inactive) near the close
        "2001": {"outcomes": {"2001": {"players": {"0": [rec(o, 1.95), rec(c, 1.95, active=False)]}},
                              "2002": {"players": {"0": [rec(o, 1.95), rec(c, 1.95, active=False)]}}}},
        # total 45.5 appears near the close, balanced
        "2003": {"outcomes": {"2003": {"players": {"0": [rec(c, 1.96)]}},
                              "2004": {"players": {"0": [rec(c, 1.94)]}}}},
        "3001": {"outcomes": {"3001": {"players": {"0": [rec(o, 1.9)]}}}},
    }}}}


GAME = {"fixture_id": "id1", "game_id": "2026_06_AAA_BBB", "season": 2026, "week": 6, "kickoff_utc": str(KO),
        "home_team": "BBB", "away_team": "AAA", "p1_is_home": True}


def test_market_defs_keep_full_game_spreads_and_totals_only():
    defs = game_line_markets(MARKETS)
    assert sorted(defs) == [1001, 1003, 2001, 2003]
    assert defs[1001].market == "spread" and defs[2003].handicap == 45.5


def test_parse_and_orient():
    raw = parse_history(body(), game_line_markets(MARKETS), GAME)
    assert len(raw) == 12 and set(raw.market) == {"spread", "total"}
    t = orient(raw, handicap_is_p1=True)
    sp = t[t.market == "spread"]
    # participant 1 is home: market handicap -3 is the home line
    assert set(sp.loc[sp.selection == "home", "line"]) == {-3.0, -3.5}
    t2 = orient(raw.assign(p1_is_home=False), handicap_is_p1=True)
    sp2 = t2[t2.market == "spread"]
    assert set(sp2.loc[sp2.selection == "away", "line"]) == {3.0, 3.5}  # `line` is always the home line: away -3 = home +3


def test_main_line_open_close():
    t = orient(parse_history(body(), game_line_markets(MARKETS), GAME))
    op = open_time(t, "total")
    assert op == KO - pd.Timedelta(days=7)
    b = main_line_at(t, "total", KO - pd.Timedelta(days=6))
    assert b.line == 44.5 and abs(b.fair_a - 0.5) < 1e-12
    c = close_at(t, "total", KO)
    assert c.missing_reason is None and c.board.line == 45.5      # 44.5 inactive at the close
    cs = close_at(t, "spread", KO)
    assert cs.board.line == -3.5                                  # most balanced at the cutoff
    # nothing within 24h before kickoff -> missing close
    old = t[t.created_at_utc < KO - pd.Timedelta(days=2)]
    assert close_at(old, "total", KO).missing_reason == "no_record_in_24h_before_kickoff"


def test_records_after_cutoff_are_ignored():
    t = orient(parse_history(body(), game_line_markets(MARKETS), GAME))
    late = t.copy()
    late["created_at_utc"] = late["created_at_utc"].where(late["created_at_utc"] < KO - pd.Timedelta(days=1),
                                                          KO - pd.Timedelta(minutes=5))
    c = close_at(late, "total", KO)
    assert c.board.line == 44.5   # the near-close changes now land after the cutoff


def test_close_implied_win_prob_and_ev():
    close = Board(45.5, 1.95, 1.95, 0.5, None, None, 0.0256)
    p_under_44_5 = close_implied_win_prob("total", False, 44.5, close)
    assert p_under_44_5 < 0.5                     # under 44.5 is worse than under 45.5
    p_over_44_5 = close_implied_win_prob("total", True, 44.5, close)
    assert p_over_44_5 > 0.5 and abs(p_over_44_5 + p_under_44_5 - 1) < 1e-9
    assert clv_ev(0.5, 1.95) == pytest.approx(-0.025)
    sp = Board(-3.0, 1.95, 1.95, 0.5, None, None, 0.0256)          # home -3 at the close
    assert close_implied_win_prob("spread", True, -2.5, sp) > 0.5  # home -2.5 beats home -3
    # away bet at home line -3.5 is away +3.5, better than the closing away +3
    assert close_implied_win_prob("spread", False, -3.5, sp) > 0.5
    assert close_implied_win_prob("spread", False, -3.0, sp) == pytest.approx(0.5)


def test_quota_guard_refuses_unknown_and_floor_and_cap():
    g = QuotaGuard(max_paid=2, floor=150)
    with pytest.raises(QuotaExceeded):
        g.check_paid("fixtures")             # usage unknown
    g.update({"requestsUsed": 90, "requestLimit": 250})
    g.check_paid("fixtures")
    g.paid_calls = 2
    with pytest.raises(QuotaExceeded):
        g.check_paid("fixtures")             # run cap
    g = QuotaGuard(max_paid=20, floor=150)
    g.update({"requestsUsed": 100, "requestLimit": 250})
    with pytest.raises(QuotaExceeded):
        g.check_paid("markets")              # 150 remaining - 1 < 150


def test_usage_numbers_nested():
    assert _usage_numbers({"subscription": {"requestsUsed": 12, "requestLimit": 250}}) == (12, 250)


def test_nfl_tournament():
    assert nfl_tournament_id([{"tournamentId": 5, "tournamentSlug": "ncaa"},
                              {"tournamentId": 9, "tournamentSlug": "nfl"}]) == 9


def test_map_fixture_refuses_holdout_and_old_games():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "backfill_oddspapi", Path(__file__).resolve().parents[1] / "scripts" / "backfill_oddspapi.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    games = pd.DataFrame({"game_id": ["2025_20_KC_BUF", "2026_06_KC_BUF"], "season": [2025, 2026], "week": [20, 6],
                          "home_team": ["BUF", "BUF"], "away_team": ["KC", "KC"],
                          "kickoff_utc": pd.to_datetime(["2026-01-25T20:00Z", "2026-10-11T17:00Z"], utc=True)})
    f = {"fixtureId": "id9", "participant1Name": "Buffalo Bills", "participant2Name": "Kansas City Chiefs",
         "startTime": "2026-10-11T17:00:00Z"}
    g, why = mod.map_fixture(f, games, frozenset({"2025_20_KC_BUF"}))
    assert why == "ok" and g["game_id"] == "2026_06_KC_BUF" and g["p1_is_home"] is True
    f2 = dict(f, startTime="2026-01-25T20:00:00Z")
    assert mod.map_fixture(f2, games, frozenset({"2025_20_KC_BUF"}))[1] == "before_2026_season"
    games2 = games.assign(kickoff_utc=pd.to_datetime(["2026-10-11T17:00Z", "2027-10-11T17:00Z"], utc=True))
    assert mod.map_fixture(f, games2, frozenset({"2025_20_KC_BUF"}))[1] == "holdout_game_refused"


def test_usage_numbers_from_subscription_list_and_no_secrets_logged():
    from nfl_market.integrations.sharp.oddspapi import numeric_fields

    body = {"api_key": "k", "email": "e@x", "current_subscription_id": 7,
            "subscriptions": [{"id": 3, "requestsUsed": 1, "requestLimit": 9},
                              {"id": 7, "requestsUsed": 40, "requestLimit": 250}]}
    assert _usage_numbers(body) == (40, 250)
    assert all("api_key" not in k and "email" not in k for k in numeric_fields(body))
