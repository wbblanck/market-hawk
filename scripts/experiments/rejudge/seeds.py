"""Is XGBoost's over/under advantage over ridge_v3 one lucky fit? Refit it weekly with other random seeds (2015-2024 + 2026, never 2025).
  python scripts/experiments/rejudge/seeds.py <seed>   ->  /tmp/rj/seed_<seed>.parquet"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tweaks"))
from tw import *
from run_ideas import load_table
d, XT = load_table(); s = int(sys.argv[1])
p = walk(d, lambda a: xgb_make(n_jobs=1, random_state=s), XGB_FEATS, "total", [*range(2015, 2025), 2026], xtest=XT)
pd.DataFrame({"game_id": d.game_id, "p": p}).to_parquet(f"/tmp/rj/seed_{s}.parquet", index=False); print("seed", s, "done", flush=True)
