"""Picks-refresh tooling: the page status bar and the ridge_v3 out-of-fold cache key."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import picks_results as pr  # noqa: E402


def _load(name: str):
    s = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_fresh_bar_shows_both_times_in_eastern():
    h = pr.fresh_html(pd.Timestamp("2026-12-16T13:31:00Z"), pd.Timestamp("2026-12-18T04:51:00Z"), 46)
    assert h.startswith(pr.FRESH_START) and h.endswith(pr.FRESH_END)
    assert "Wed Dec 16, 8:31 AM ET" in h and "Wed Dec 17" not in h
    assert "Thu Dec 17, 11:51 PM ET" in h and "46 finished games graded" in h
    assert 'data-refreshed="2026-12-16T13:31:00+00:00"' in h and 'id="fresh-warn" hidden' in h


def test_update_fresh_keeps_refresh_time_and_moves_results_time():
    page = "<p>x</p>" + pr.fresh_html(pd.Timestamp("2026-12-16T13:31:00Z"), pd.Timestamp("2026-12-17T04:51:00Z"), 46) + "<p>y</p>"
    out = pr.update_fresh(page, pd.Timestamp("2026-12-22T04:51:00Z"), 60)
    assert out.startswith("<p>x</p>") and out.endswith("<p>y</p>") and out.count('id="fresh"') == 1
    assert 'data-refreshed="2026-12-16T13:31:00+00:00"' in out and 'data-checked="2026-12-22T04:51:00+00:00"' in out
    assert "60 finished games graded" in out and "46 finished" not in out


def test_update_fresh_leaves_old_pages_alone():
    assert pr.update_fresh("<html>no bar</html>", pd.Timestamp("2026-12-22T04:51:00Z"), 5) == "<html>no bar</html>"


def test_oof_cache_key_changes_with_inputs(monkeypatch):
    oc = _load("oof_cache")
    monkeypatch.setattr(oc, "data_digest", lambda: "data-1")
    monkeypatch.setattr(oc, "code_digest", lambda root=oc.ROOT: "code-1")
    k = oc.cache_key("ridge_v3")
    assert k == oc.cache_key("ridge_v3") and k != oc.cache_key("ridge_v2")
    monkeypatch.setattr(oc, "data_digest", lambda: "data-2")
    assert oc.cache_key("ridge_v3") != k
    monkeypatch.setattr(oc, "data_digest", lambda: "data-1")
    monkeypatch.setattr(oc, "code_digest", lambda root=oc.ROOT: "code-2")
    assert oc.cache_key("ridge_v3") != k


def test_frame_digest_ignores_seasons_after_2024():
    oc = _load("oof_cache")
    a = pd.DataFrame({"season": [2023, 2024], "x": [1.0, 2.0]})
    b = pd.concat([a, pd.DataFrame({"season": [2026], "x": [9.0]})], ignore_index=True)
    c = a.assign(x=[1.0, 3.0])
    assert oc.frame_digest(a) == oc.frame_digest(b) and oc.frame_digest(a) != oc.frame_digest(c)


def test_oof_cache_hit_copies_file_without_rebuilding(tmp_path, monkeypatch):
    oc = _load("oof_cache")
    monkeypatch.setattr(oc, "cache_key", lambda model_id: "abc123")
    monkeypatch.setattr(oc, "OUT", tmp_path / "out" / "step3.parquet")
    cached = tmp_path / "cache" / "oof_ridge_v3_abc123.parquet"
    cached.parent.mkdir()
    cached.write_bytes(b"parquet-bytes")
    monkeypatch.setattr(oc.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("rebuilt")))
    assert oc.main(["--cache-dir", str(cached.parent), "--model", "ridge_v3"]) == 0
    assert oc.OUT.read_bytes() == b"parquet-bytes"


def test_oof_cache_joins_both_picks_models(tmp_path, monkeypatch):
    oc = _load("oof_cache")
    monkeypatch.setattr(oc, "cache_key", lambda model_id: "k")
    monkeypatch.setattr(oc, "OUT", tmp_path / "out" / "step3.parquet")
    for m in ("ridge_v3", "xgb_v3"):
        pd.DataFrame({"game_id": ["g1"], "model_id": [m]}).to_parquet(tmp_path / f"oof_{m}_k.parquet")
    monkeypatch.setattr(oc.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("rebuilt")))
    assert oc.main(["--cache-dir", str(tmp_path)]) == 0
    assert pd.read_parquet(oc.OUT).model_id.tolist() == ["ridge_v3", "xgb_v3"]
