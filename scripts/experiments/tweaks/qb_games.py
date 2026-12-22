"""Do the quarterback ratings help in the games they are about? Games where a side's projected starter is not its last starter (known before the game)."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from eval_ideas import *
q = pd.read_parquet(ROOT / "data/processed/qb_mkt.parquet").set_index("game_id").reindex(d.game_id).reset_index()
chg = ((q.qbm_sp_h_gap.abs() > 1) | (q.qbm_sp_a_gap.abs() > 1)); oq = (d.home_qb_out == 1) | (d.away_qb_out == 1)
for nm, m in (("starter listed out 2015-24", oq & LONG), ("rated 1+ point different from usual starter 2015-24", chg & LONG), ("same, 2021-24", chg & M24), ("same, 2026", chg & M26), ("everything else 2015-24", ~chg & LONG)):
    print(f"\n{nm}: {int(m.sum())} games, line miss {(d.spread_line - d.margin).abs()[m].mean():.2f}")
    for k in ("ridge", "xgb", "huber", "lgbm"):
        b = get(k, "base", "margin")
        for v in ("base", "qb", "both"):
            p = get(k, v, "margin"); x = bootstrap_diff((p - d.margin).abs()[m], (b - d.margin).abs()[m], g[m])
            print(f"  {k:6s}{v:5s} miss {(p - d.margin).abs()[m].mean():.2f} vs today {x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]  {fmt(record(d, p, 'spread', mask=m))}")
