"""What does hiding the previous season do? 2026 models never see 2025 (locked holdout), so their early-season inputs come from 2024.
Copy that on past seasons: for each test season S, rebuild ridge_v3 with season S-1 removed from history and training, against normal."""
import sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *
from nfl_market.data.games import load_games
from nfl_market.models.folds import labelled, prediction_time
from nfl_market.models.ridge_model import WeatherRidge
base = load(); G = load_games(); G = G[labelled(G)].sort_values(["kickoff_utc", "game_id"])
def go(a):
    S, hide = a
    g = G[(G.season <= S) & ((G.season != S - 1) | (not hide))]; rows = g[g.season > g.season.min()]
    F = WeatherRidge()._all_features(g, rows); d = rows[["game_id", "season", "game_type", "label_available_at_utc", "home_score", "away_score"]].join(F)
    d["T"] = prediction_time(rows); d["margin"], d["total"] = d.home_score - d.away_score, d.home_score + d.away_score; d = d.reset_index(drop=True)
    out = d.loc[d.season == S, ["game_id"]].assign(hide=hide)
    for t in ("margin", "total"): out[t] = walk(d, ridge_make, RIDGE_FEATS, t, [S], alpha_grid=ALPHAS)[d.season == S]
    return out
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: P = pd.concat(ex.map(go, [(S, h) for S in range(2015, 2025) for h in (False, True)]))
    b = base[base.season.between(2015, 2024)].set_index("game_id"); g = b.season.astype(str) + "-" + b.week.astype(str)
    p = {(h, t): P[P.hide == h].set_index("game_id")[t].reindex(b.index) for h in (False, True) for t in ("margin", "total")}
    for nm, m in (("week 1", b.week == 1), ("weeks 1-5", b.week <= 5), ("weeks 6-15", b.week.between(6, 15)), ("weeks 1-15", b.week <= 15)):
        for t, k in (("total", "total"), ("margin", "spread")):
            n, h = p[False, t], p[True, t]; e = lambda x: (x - b[t]).abs()[m]
            print(f"{nm:10s} {k:6s} normal {fmt(record(b, n, k, mask=m)):33s} hidden {fmt(record(b, h, k, mask=m)):33s} miss +{{:.3f}} [{{:+.3f}}, {{:+.3f}}]".format(*bootstrap_diff(e(h), e(n), g[m])),
                  f"mean pred {n[m].mean():.2f} -> {h[m].mean():.2f}, line {(b.total_line if k == 'total' else b.spread_line)[m].mean():.2f}")
    m = b.week == 1; print("week-1 mean total pred minus line by season:", {S: (round((p[False, 'total'] - b.total_line)[m & (b.season == S)].mean(), 1), round((p[True, 'total'] - b.total_line)[m & (b.season == S)].mean(), 1)) for S in range(2015, 2025)})
