"""Backtest rows for the two models added to the model list on 2026-12-22 (tft_v1 and xgb_v3_huber_35).

Scores their walk-forward predictions exactly like the other rows (scorecard_live.score_games: nflverse closing line and price, every game,
no minimum edge) and writes
  * docs/results/model_scorecard.csv               2021-24 and 2026 weeks 1-13 rows
  * docs/results/shadow_baseline_2026_wk1_13.csv   weeks 1-13 rows of the Model race table
  * docs/results/shadow_backfill_2026.csv          2026 week 14-15 predictions (these two models had none saved before kickoff)
Check printed first: xgb_v3_huber on xgboost 3.4.1 from the same bench against its existing rows. It lands within one pick on 2021-24 and
two on 2026 weeks 1-13 (the bench cuts week 12's history a few days later, so it has week 11's results).

    python scripts/experiments/tweaks/tracker_rows.py
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import numpy as np, pandas as pd
import scorecard_live as sl
from nfl_market.data.games import download_games

P, R = ROOT / "data/processed", ROOT / "docs/results"
d = pd.read_parquet(P / "tweak_table_oa.parquet")[["game_id", "season", "week"]]
def xgb(v):
    return {t: pd.read_parquet(P / f"xv_{v}_xgb_v3_huber_{t}.parquet").p.to_numpy() for t in ("margin", "total")}
tft = pd.read_parquet(P / "tft_preds.parquet").set_index("game_id").reindex(d.game_id)
PRED = {"tft_v1": {"margin": tft.tft__margin.to_numpy(), "total": tft.tft__total.to_numpy()}, "xgb_v3_huber_35": xgb("3.5.0"), "check": xgb("3.4.1")}
long = pd.concat([d.assign(model=m, **p) for m, p in PRED.items()], ignore_index=True)
raw = pd.read_csv(download_games(refresh=False)); raw = raw[raw.season != 2025]

def score(seasons, weeks):
    out = []
    for S in seasons:
        sl.SEASON = S
        x = long[(long.season == S) & long.week.isin(weeks)]
        preds = {g: {r.model: {"margin": r.margin, "total": r.total} for r in z.itertuples()} for g, z in x.groupby("game_id")}
        out.append(sl.score_games(preds, raw, list(weeks)))
    return pd.concat(out, ignore_index=True)

def row(s, m, period):
    x = s[s.model == m]; r = dict(model=m, period=period, n=x.game_id.nunique())
    for c in ("margin", "total"):
        r[f"mae_{c}"] = round(float(x[x.kind == f"{c}_err"].err.mean()), 4)
    for k in ("spread", "total"):
        b = x[x.kind == k]
        r.update({f"{k}_{c}": float((b.result == n).sum()) for c, n in (("w", "win"), ("l", "loss"), ("p", "push"))})
        r[f"{k}_roi"] = round(100 * float(b.units.mean()), 3)
    return r

sc = pd.read_csv(R / "model_scorecard.csv"); bl = pd.read_csv(R / "shadow_baseline_2026_wk1_13.csv")
A, B = score(range(2021, 2025), range(1, 23)), score([2026], range(1, 14))
print("existing row ", sc[(sc.model == "xgb_v3_huber")].to_string(index=False))
print("bench 3.4.1  ", row(A, "check", "p2124")); print("bench 3.4.1  ", row(B, "check", "y2026"))
NEW = ["tft_v1", "xgb_v3_huber_35"]
rows = [row(s, m, p) for m in NEW for s, p in ((A, "p2124"), (B, "y2026"))]
pd.concat([sc[~sc.model.isin(NEW)], pd.DataFrame(rows)[sc.columns]]).to_csv(R / "model_scorecard.csv", index=False)
b2 = []
for m in NEW:
    for k in ("total", "spread"):
        b = B[(B.model == m) & (B.kind == k)]; u = float(b.units.sum())
        b2.append(dict(model=m, kind=k, **{c: int((b.result == n).sum()) for c, n in (("w", "win"), ("l", "loss"), ("p", "push"))},
                       units=round(u, 4), roi=round(100 * u / len(b), 4), n=len(b)))
pd.concat([bl[~bl.model.isin(NEW)], pd.DataFrame(b2)[bl.columns]]).to_csv(R / "shadow_baseline_2026_wk1_13.csv", index=False)
f = long[(long.season == 2026) & long.week.isin([14, 15]) & long.model.isin(NEW)][["game_id", "model", "margin", "total"]]
if (P / "tracker_extra.parquet").exists():      # games that finished after the bench table was built (late_game.py)
    f = pd.concat([f, pd.read_parquet(P / "tracker_extra.parquet")[f.columns]])
f = f.drop_duplicates(["game_id", "model"]).sort_values(["model", "game_id"]).round(3)
f.to_csv(R / "shadow_backfill_2026.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False)); print(pd.DataFrame(b2).to_string(index=False)); print(len(f))
