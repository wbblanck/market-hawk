import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("price_slate", ROOT / "scripts" / "price_slate.py")
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)


def _edges():
    return pd.DataFrame({"game_id": ["g"] * 4, "market": ["moneyline", "spread", "total", "moneyline"],
                         "ev_per_unit": [0.3, 0.05, 0.04, -0.1]})


def test_spread_only_drops_moneylines_keeps_totals():
    out = ps.side_bet_edges(_edges(), "spread")
    assert sorted(out.market) == ["spread", "total"]


def test_best_keeps_everything():
    assert len(ps.side_bet_edges(_edges(), "best")) == 4
    assert ps.side_bet_edges(pd.DataFrame(), "spread").empty
