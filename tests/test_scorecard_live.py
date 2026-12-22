"""The picks page's model comparison grows by one finished week at a time (scripts/scorecard_live.py)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import picks_theme  # noqa: E402
import scorecard_live as sl  # noqa: E402


def _games(final=(14, 15)):
    rows = []
    for w in (14, 15):
        for k, (hs, as_, sp, tl) in enumerate([(27, 20, 3.5, 44.5), (17, 24, -2.5, 41.5)]):  # home -3.5 wins 27-20; home +2.5 loses 17-24
            done = w in final
            rows.append(dict(game_id=f"2026_{w}_A{k}_H{k}", season=2026, week=w, home_score=hs if done else None,
                             away_score=as_ if done else None, spread_line=sp, total_line=tl, home_spread_odds=-110.0,
                             away_spread_odds=-110.0, over_odds=-110.0, under_odds=-110.0))
    return pd.DataFrame(rows)


def _base():
    rows = []
    for m in ("m1", "nflverse_line"):
        rows.append(dict(model=m, period="p2124", n=100, mae_margin=10.0, mae_total=10.0, spread_w=50.0, spread_l=50.0, spread_p=0.0,
                         spread_roi=-4.5, total_w=50.0, total_l=50.0, total_p=0.0, total_roi=-4.5))
        rows.append(dict(model=m, period="y2026", n=10, mae_margin=10.0, mae_total=12.0, spread_w=5.0, spread_l=4.0, spread_p=1.0,
                         spread_roi=10.0, total_w=4.0, total_l=6.0, total_p=0.0, total_roi=-20.0))
    return pd.DataFrame(rows)


def test_only_complete_weeks_count():
    g = _games()
    assert sl.complete_weeks(g) == [14, 15]
    g.loc[g.week == 15, ["home_score", "away_score"]] = None
    assert sl.complete_weeks(g) == [14]
    g.loc[(g.week == 15) & (g.game_id.str.contains("_A0_")), ["home_score", "away_score"]] = [27, 20]
    assert sl.complete_weeks(g) == [14]  # one game of week 15 still open


PREDS = {"2026_14_A0_H0": {"m1": {"margin": 6.0, "total": 50.0}}, "2026_14_A1_H1": {"m1": {"margin": 0.0, "total": 38.0}}}
# game 0: home favoured by 3.5, final 27-20. Model margin 6 > 3.5 -> home, wins. Total line 44.5, model 50 -> over, final 47 wins.
# game 1: home underdog by 2.5, final 17-24. Model margin 0 > -2.5 -> home +2.5, loses (-7). Total line 41.5, model 38 -> under, final 41 wins.


def test_spread_sign_and_units():
    s = sl.score_games(PREDS, _games(), [14])
    sp = s[(s.model == "m1") & (s.kind == "spread")].set_index("game_id")
    assert sp.loc["2026_14_A0_H0", "result"] == "win" and sp.loc["2026_14_A1_H1", "result"] == "loss"
    assert abs(float(sp.units.sum()) - (100 / 110 - 1)) < 1e-9
    tot = s[(s.model == "m1") & (s.kind == "total")].set_index("game_id")
    assert list(tot.result) == ["win", "win"]


def test_merge_adds_wins_losses_and_weights_misses():
    s = sl.score_games(PREDS, _games(), [14])
    out = sl.merge_2026(_base(), s)
    r = out[(out.model == "m1") & (out.period == "y2026")].iloc[0]
    assert (r.spread_w, r.spread_l, r.spread_p) == (6.0, 5.0, 1.0)
    assert (r.total_w, r.total_l) == (6.0, 6.0)
    assert int(r.n) == 12
    assert abs(r.spread_roi - 100 * (10.0 / 100 * 10 + (100 / 110 - 1)) / 12) < 1e-2  # units per bet, pushes counted as bets
    # margin miss: 10 games at 10.0, plus |6-7| and |0-(-7)| = 1 and 7
    assert abs(r.mae_margin - (10 * 10 + 1 + 7) / 12) < 1e-3
    # the 2021-24 rows are untouched
    assert out[(out.model == "m1") & (out.period == "p2124")].iloc[0].spread_w == 50.0
    # the nflverse line only gets its average miss updated
    ln = out[(out.model == "nflverse_line") & (out.period == "y2026")].iloc[0]
    assert ln.spread_w == 5.0 and int(ln.n) == 12


def test_label_and_markers():
    d = _base()
    html = picks_theme.model_scorecard_html(d.assign(model=d.model.replace({"m1": "ridge_v3"})).to_csv(index=False), last_week=15)
    assert "2026 weeks 1 to 15" in html and "Weeks 1 to 13 are a backtest" in html
    assert sl.SC_START != sl.SC_END


def test_replace_section_old_and_new_pages():
    new = sl.SC_START + "<section>NEW</section>" + sl.SC_END
    old_page = 'a<section aria-labelledby="sc"><h2>x</h2></section>b'
    once = sl.replace_section(old_page, new)
    assert once == "a" + new + "b"
    twice = sl.replace_section(once, sl.SC_START + "<section>NEWER</section>" + sl.SC_END)
    assert twice == "a" + sl.SC_START + "<section>NEWER</section>" + sl.SC_END + "b"


def test_race_table_shows_whole_season_per_market():
    import shadow_results as sr

    base = _base().assign(model=lambda d: d.model.replace({"m1": "ridge_v3"}))
    out = sr._shadow_table([], (base, 15))
    assert "Weeks 1-15" in out and "Over/under" in out and "Point spread" in out
    assert "5-4-1" in out  # the saved 2026 spread record for ridge_v3 shows in the weeks column
    assert "nflverse_line" not in out
    # the two-part layout is the fallback when no season record could be built
    assert "wk 1-13" in sr._shadow_table([], None)


def test_race_section_cannot_push_the_page_wider_than_a_phone():
    import shadow_results as sr

    assert "grid-template-columns:minmax(0,1fr)" in sr.RACE_CSS


def test_backfill_only_fills_missing_models(tmp_path):
    f = tmp_path / "b.csv"
    f.write_text("game_id,model,margin,total\n2026_14_A0_H0,tft_v1,1.0,40.0\n2026_14_A0_H0,m1,9.0,9.0\n2026_16_X_Y,tft_v1,1.0,40.0\n")
    out = sl.add_backfill(PREDS, f)
    assert out["2026_14_A0_H0"]["tft_v1"] == {"margin": 1.0, "total": 40.0}
    assert out["2026_14_A0_H0"]["m1"]["margin"] == 6.0  # a saved number is never replaced
    assert set(out) == set(PREDS) and "tft_v1" not in PREDS["2026_14_A0_H0"]  # no new games, input untouched


def test_late_models_have_every_row():
    import shadow_results as sr

    base = pd.read_csv(sl.BASE_CSV)
    fill = pd.read_csv(sl.BACKFILL_CSV)
    for m in sl.LATE_MODELS:
        assert set(base[base.model == m].period) == {"p2124", "y2026"}
        assert m in sr.ORDER and (m, "total") in sr.baseline() and (m, "spread") in sr.baseline()
        x = fill[fill.model == m]
        assert len(x) == 31 and x.game_id.is_unique and set(x.game_id.map(sl._week)) == {14, 15}
        assert x[["margin", "total"]].notna().all().all()
    assert "are a backtest, not saved before kickoff" in picks_theme.model_scorecard_html(base.to_csv(index=False), last_week=15)
