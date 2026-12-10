"""Export of five models' predicted margins for NFL_ATS: composites, holdout guard, live-only-before-lock."""
from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("export_nfl_ats_comparisons",
                                               Path(__file__).resolve().parents[1] / "scripts" / "export_nfl_ats_comparisons.py")
E = importlib.util.module_from_spec(_spec)
sys.modules["export_nfl_ats_comparisons"] = E
_spec.loader.exec_module(E)

PARTS = ("ridge_v3", "ridge_v2", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow")


def _preds(season=2026, games=("2026_03_ATL_GB", "2026_03_NE_JAX")):
    rows = []
    for i, g in enumerate(games):
        for j, m in enumerate(PARTS):
            rows.append({"game_id": g, "model_id": m, "season": season, "pred_margin": float(i * 10 + j)})
    return pd.DataFrame(rows)


def test_composites_are_equal_weight_means_and_the_five_models_are_written():
    out = E.build(_preds()).set_index(["game_id", "model_id"])["pred_home_margin"]
    g = "2026_03_ATL_GB"      # parts: ridge_v3 0, ridge_v2 1, xgb_v3 2, huber 3, shallow 4
    assert out[(g, "ridge_v3")] == 0 and out[(g, "ridge_v2")] == 1 and out[(g, "xgb_v3_huber")] == 3
    assert out[(g, "blend_rx3")] == pytest.approx((0 + 2) / 2)
    assert out[(g, "c5")] == pytest.approx((0 + 2 + 3 + 4) / 4)
    assert set(out.index.get_level_values("model_id")) == set(E.EXPORT) and len(out) == 10


def test_an_existing_composite_row_is_used_as_is_and_a_blend_needs_all_its_parts():
    p = _preds()
    p = pd.concat([p, pd.DataFrame([{"game_id": "2026_03_ATL_GB", "model_id": "blend_rx3", "season": 2026, "pred_margin": 99.0}])])
    assert E.build(p).set_index(["game_id", "model_id"]).loc[("2026_03_ATL_GB", "blend_rx3"), "pred_home_margin"] == 99.0
    q = _preds()
    q = q[~((q.game_id == "2026_03_NE_JAX") & (q.model_id == "xgb_v3"))]          # one part missing for one game
    out = E.build(q)
    assert not ((out.game_id == "2026_03_NE_JAX") & out.model_id.isin(["blend_rx3", "c5"])).any()
    assert ((out.game_id == "2026_03_NE_JAX") & (out.model_id == "ridge_v3")).any()


def test_2025_rows_stop_the_export():
    with pytest.raises(SystemExit, match="holdout"):
        E.build(pd.concat([_preds(), _preds(season=2025, games=("2025_03_A_B",))]))


def test_a_missing_model_stops_the_export():
    with pytest.raises(SystemExit, match="missing models"):
        E.build(_preds()[lambda d: d.model_id != "ridge_v2"])


def test_live_export_refuses_games_at_or_past_lock():
    rows = E.build(_preds())
    ko = pd.Series({"2026_03_ATL_GB": pd.Timestamp("2026-09-27 17:00", tz="UTC"),
                    "2026_03_NE_JAX": pd.Timestamp("2026-09-27 17:00", tz="UTC")})
    E.check_live(rows, ko, dt.datetime(2026, 9, 27, 16, 40, tzinfo=dt.timezone.utc))          # lock is 16:45: fine
    with pytest.raises(SystemExit, match="past lock"):
        E.check_live(rows, ko, dt.datetime(2026, 9, 27, 16, 45, tzinfo=dt.timezone.utc))       # exactly at lock: refused
    with pytest.raises(SystemExit, match="no kickoff"):
        E.check_live(rows, ko.iloc[:1], dt.datetime(2026, 9, 25, tzinfo=dt.timezone.utc))


def test_finish_writes_the_contract_columns():
    out = E.finish(E.build(_preds()), "backfill", dt.datetime(2026, 12, 10, 18, 0, tzinfo=dt.timezone.utc), "market-hawk@abc")
    assert list(out.columns) == ["game_id", "model_id", "pred_home_margin", "generated_at", "kind", "source"]
    assert set(out.generated_at) == {"2026-12-10T18:00:00Z"} and set(out.kind) == {"backfill"}
