"""The separate run for the model that needs the newer xgboost (scripts/shadow_track.py)."""
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import shadow_track as st  # noqa: E402

AS_OF = pd.Timestamp("2026-12-23T13:00:00Z")


def _args(tmp_path):
    (tmp_path / "xgboost").mkdir(exist_ok=True)
    return Namespace(xgb_new_dir=str(tmp_path), days=7.0, weather_dir="/w", nflweather_dir=None)


def _fake(monkeypatch, version, failed=None):
    seen = {}

    def run(cmd, env, **kw):
        seen.update(cmd=cmd, env=env)
        d = dict(xgboost=version, failed=failed or {}, games=[dict(id="G", preds={"xgb_v3_huber": dict(margin=1.5, total=None)})])
        (Path(cmd[cmd.index("--out-dir") + 1]) / "shadow_x.json").write_text(json.dumps(d))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(st.subprocess, "run", run)
    return seen


def test_child_run_uses_the_side_install(tmp_path, monkeypatch):
    seen = _fake(monkeypatch, "3.5.0")
    out = st.xgb_new_predictions(_args(tmp_path), AS_OF)
    assert out["G"][0] == 1.5 and pd.isna(out["G"][1])
    assert seen["env"]["PYTHONPATH"].split(":")[0] == str(tmp_path)
    assert seen["cmd"][seen["cmd"].index("--only") + 1] == "xgb_v3_huber" and "--no-refresh" in seen["cmd"]
    assert seen["cmd"][seen["cmd"].index("--weather-dir") + 1] == "/w" and "--nflweather-dir" not in seen["cmd"]


def test_wrong_version_failure_or_missing_install_is_an_error(tmp_path, monkeypatch):
    _fake(monkeypatch, "3.4.1")
    with pytest.raises(RuntimeError, match="3.4.1"):
        st.xgb_new_predictions(_args(tmp_path), AS_OF)
    _fake(monkeypatch, "3.5.0", {"xgb_v3_huber": "boom"})
    with pytest.raises(RuntimeError, match="boom"):
        st.xgb_new_predictions(_args(tmp_path), AS_OF)
    with pytest.raises(FileNotFoundError):
        st.xgb_new_predictions(Namespace(xgb_new_dir=str(tmp_path / "none")), AS_OF)
