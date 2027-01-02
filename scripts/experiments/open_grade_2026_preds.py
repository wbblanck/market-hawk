"""Collect every model's 2026 prediction for each game into one small CSV (our own numbers; no vendor data).

Weeks 1-13: ``predictions_2026/*.parquet`` (walk-forward, made 24 h before kickoff). Weeks 14 on: the shadow snapshots
saved at each picks refresh (``picks/shadow/shadow_*.json``); a game takes the LAST snapshot taken before its kickoff.
Combos are equal-weight means, as in by_year_table.py. Columns: game_id, model_id, pred_margin, pred_total, made_utc, src.

    python scripts/experiments/open_grade_2026_preds.py --pred-dir <predictions_2026> --shadow-dir <shadow> --out <csv>
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]

from by_year_table import BL, COMBOS, COMBOS_W
from nfl_market.data.games import load_games

COMBO = {**BL, **COMBOS, **COMBOS_W}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--shadow-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ko = load_games().set_index("game_id")["kickoff_utc"]

    p = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.pred_dir}/*.parquet"))], ignore_index=True)
    p = p[p.season == 2026]
    wk = p[["game_id", "model_id", "pred_margin", "pred_total", "prediction_time_utc"]].rename(columns={"prediction_time_utc": "made_utc"})
    wk["made_utc"] = pd.to_datetime(wk["made_utc"], utc=True)
    wk["src"] = "wk1-13 walk-forward"

    rows = []
    for f in sorted(glob.glob(f"{a.shadow_dir}/shadow_*.json")):
        d = json.load(open(f))
        t = pd.Timestamp(d["as_of"])
        for g in d["games"]:
            if t >= ko[g["id"]]:
                continue
            for m, v in g["preds"].items():
                rows.append({"game_id": g["id"], "model_id": m, "pred_margin": v["margin"], "pred_total": v["total"], "made_utc": t,
                             "src": "shadow snapshot"})
    sh = pd.DataFrame(rows)
    sh = sh[~sh.game_id.isin(wk.game_id)]
    sh = sh.sort_values("made_utc").groupby(["game_id", "model_id"], as_index=False).tail(1)   # last snapshot before kickoff
    allp = pd.concat([wk, sh], ignore_index=True)

    base = {m: x.set_index("game_id")[["pred_margin", "pred_total"]] for m, x in allp.groupby("model_id")}
    made = allp.groupby("game_id").made_utc.max()
    src = allp.drop_duplicates("game_id").set_index("game_id").src
    extra = []
    for name, parts in COMBO.items():
        if all(k in base for k in parts):
            idx = base[parts[0]].index
            for k in parts[1:]:
                idx = idx.intersection(base[k].index)
            m = sum(base[k].loc[idx] for k in parts) / len(parts)
            have = set(allp[allp.model_id == name].game_id)
            m = m[~m.index.isin(have)]   # keep the saved value where the snapshot already holds the combo
            extra.append(m.reset_index().assign(model_id=name, made_utc=lambda x: x.game_id.map(made), src=lambda x: x.game_id.map(src)))
    out = pd.concat([allp] + extra, ignore_index=True)
    out["made_utc"] = pd.to_datetime(out.made_utc, utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out.sort_values(["game_id", "model_id"]).to_csv(a.out, index=False)
    print(out.groupby("src").game_id.nunique(), out.model_id.nunique(), "models")


if __name__ == "__main__":
    main()
