"""Market anchor: shrink predictions toward the median market line (markets/anchor.py)."""
import numpy as np
import pandas as pd

from nfl_market.markets.anchor import (
    W_CLOSE,
    W_OPEN,
    anchor_predictions,
    market_lines,
    weights,
)


def _quotes():
    t = pd.Timestamp("2026-11-29T12:00:00Z")
    rows = []
    for book, sp, tot in (("a", -3.0, 44.0), ("b", -3.5, 45.0), ("c", -2.5, 46.0)):
        rows += [dict(event_id="g1", book=book, market="spread", selection="home", line=sp, captured_at_utc=t),
                 dict(event_id="g1", book=book, market="spread", selection="away", line=-sp, captured_at_utc=t),
                 dict(event_id="g1", book=book, market="total", selection="over", line=tot, captured_at_utc=t)]
    # a later quote than the pricing time is ignored
    rows.append(dict(event_id="g1", book="a", market="total", selection="over", line=60.0,
                     captured_at_utc=t + pd.Timedelta(hours=5)))
    return pd.DataFrame(rows)


def test_weights_interpolate_by_hours():
    w = weights([0, 72, 144, 500])
    assert np.isclose(w["total"][0], W_CLOSE["total"]) and np.isclose(w["total"][2], W_OPEN["total"])
    assert np.isclose(w["margin"][1], (W_OPEN["margin"] + W_CLOSE["margin"]) / 2)
    assert np.isclose(w["margin"][3], W_OPEN["margin"])


def test_market_lines_median_and_as_of():
    m = market_lines(_quotes(), pd.Timestamp("2026-11-29T13:00:00Z")).set_index("game_id")
    assert m.at["g1", "mkt_margin"] == 3.0 and m.at["g1", "mkt_total"] == 45.0


def test_anchor_shrinks_and_keeps_raw():
    as_of = pd.Timestamp("2026-11-29T13:00:00Z")
    preds = pd.DataFrame({"game_id": ["g1", "g2"], "kickoff_utc": [as_of, as_of + pd.Timedelta(days=7)],
                          "pred_margin": [9.0, 1.0], "pred_total": [55.0, 40.0]})
    p = anchor_predictions(preds, _quotes(), as_of).set_index("game_id")
    assert np.isclose(p.at["g1", "pred_total"], 45.0 + W_CLOSE["total"] * 10.0)
    assert np.isclose(p.at["g1", "pred_margin"], 3.0 + W_CLOSE["margin"] * 6.0)
    assert p.at["g1", "raw_pred_total"] == 55.0
    # no quote: raw number kept
    assert p.at["g2", "pred_total"] == 40.0
