"""Export five models' predicted home margins for NFL_ATS to track beside its Official pick (research only).

NFL_ATS (wbblanck/NFL_ATS, docs/imported_models_tracking.md) grades these against the Bonsai pool line as tracked
comparisons. It never uses them to pick. Pick rule on its side: home if predicted home margin > -pool_spread, else away.

The five (Will, 2026-12-10, the top five of 17 on 2026 weeks 1-13 against the pool line):
ridge_v3, ridge_v2, xgb_v3_huber, blend_rx3 (mean of ridge_v3 and xgb_v3) and c5 (mean of ridge_v3, xgb_v3, xgb_v3_huber,
xgb_v3_shallow). A blend is the equal-weight mean of its parts' pred_margin on a game, and is written only for a game where
every part has a prediction.

Output columns (the contract NFL_ATS reads): game_id,model_id,pred_home_margin,generated_at,kind,source
  kind backfill: models rerun walk-forward after the games were played. Shown, labelled, never a live record.
  kind live:     written before the game's lock (kickoff - 15 min). Refused here for any game already within 15 min of
                 kickoff, because NFL_ATS would call it late anyway; the push time of the commit that carries the file is
                 the proof that it existed before lock.

    python scripts/export_nfl_ats_comparisons.py --kind backfill \
        --predictions data/processed/blend_2026_backfill.parquet data/processed/top5_2026.parquet \
        --out out/nfl_ats_comparisons_backfill.csv

2025 is the locked holdout: any 2025 row in the input stops the export.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

EXPORT = ("ridge_v3", "ridge_v2", "xgb_v3_huber", "blend_rx3", "c5")
COMPOSITES = {"blend_rx3": ("ridge_v3", "xgb_v3"), "c5": ("ridge_v3", "xgb_v3", "xgb_v3_huber", "xgb_v3_shallow")}
COLUMNS = ["game_id", "model_id", "pred_home_margin", "generated_at", "kind", "source"]
LOCK_BUFFER = dt.timedelta(minutes=15)


def build(preds: pd.DataFrame) -> pd.DataFrame:
    """One row per (game_id, model_id) for the five models, from rows with game_id, model_id, season, pred_margin
    (home minus away). A model already present in `preds` is used as is; a composite missing from it is the mean of its parts."""
    if (preds["season"] == 2025).any():
        raise SystemExit("2025 is the locked holdout: refusing to export it")
    p = preds[preds["season"] == 2026].dropna(subset=["pred_margin"]).drop_duplicates(["game_id", "model_id"])
    wide = p.pivot(index="game_id", columns="model_id", values="pred_margin")
    for name, parts in COMPOSITES.items():
        if name not in wide.columns and all(c in wide.columns for c in parts):
            wide[name] = wide[list(parts)].mean(axis=1, skipna=False)
    missing = [m for m in EXPORT if m not in wide.columns]
    if missing:
        raise SystemExit(f"missing models in the input: {missing}")
    out = wide[list(EXPORT)].stack().dropna().rename("pred_home_margin").reset_index()   # a model with no prediction for a game has no row
    return out.sort_values(["game_id", "model_id"]).reset_index(drop=True)


def check_live(rows: pd.DataFrame, kickoff_utc: pd.Series, generated_at: dt.datetime) -> None:
    """A live export may only hold games whose lock is still ahead."""
    ko = pd.to_datetime(rows["game_id"].map(kickoff_utc), utc=True)
    if ko.isna().any():
        raise SystemExit(f"no kickoff known for: {sorted(rows.loc[ko.isna(), 'game_id'].unique())[:5]}")
    late = rows[ko - LOCK_BUFFER <= pd.Timestamp(generated_at)]
    if len(late):
        raise SystemExit(f"{late.game_id.nunique()} games are already past lock, so cannot be exported as live: "
                         f"{sorted(late.game_id.unique())[:5]}")


def finish(rows: pd.DataFrame, kind: str, generated_at: dt.datetime, source: str) -> pd.DataFrame:
    out = rows.copy()
    out["pred_home_margin"] = out["pred_home_margin"].round(4)
    out["generated_at"] = generated_at.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out["kind"], out["source"] = kind, source
    return out[COLUMNS]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kind", choices=("backfill", "live"), required=True)
    ap.add_argument("--predictions", nargs="+", required=True, help="parquet files with game_id, model_id, season, pred_margin")
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="market-hawk")
    a = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc)
    rows = build(pd.concat([pd.read_parquet(f) for f in a.predictions], ignore_index=True))
    if a.kind == "live":
        from nfl_market.data.games import load_games
        g = load_games()
        check_live(rows, g.set_index("game_id")["kickoff_utc"], now)
    out = finish(rows, a.kind, now, a.source)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(out)} rows, {out.game_id.nunique()} games, models {sorted(out.model_id.unique())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
