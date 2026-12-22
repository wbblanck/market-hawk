"""First look (exploratory, 2026-12-22): train on a less noisy answer than the final score.
  score   the final margin/total (what every model does now)
  earned  what the plays were worth: margin/total predicted from that game's EPA and success, coefficients fitted on seasons <= 2007
  line    the closing line of the past game being trained on (never the line of the game being predicted)
"50" = half score, half the other. Graded on the real score and the nflverse close. 2025 never read.
    python better_targets.py run <ridge|xgb> <margin|total>   then   python better_targets.py report"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *
from nfl_market.data.games import franchise
d = pd.read_parquet(ROOT / "data/processed/tweak_table_oa.parquet"); P = ROOT / "data/processed"
N = {"score": None, "earned50": ("earned", .5), "earned": ("earned", 1), "line50": ("line", .5), "line": ("line", 1)}
def earned(t):
    p = pd.read_parquet(ROOT / "data/raw/nflverse_ext/team_game_epa.parquet"); p["fr"] = franchise(p.team).astype(str); p = p.set_index(["game_id", "fr"])
    c = ["plays_off", "epa_off", "succ_off", "pass_epa_off"]
    h, a = (p.reindex(pd.MultiIndex.from_arrays([d.game_id, franchise(d[f"{s}_team"]).astype(str)]))[c].to_numpy(float) for s in ("home", "away"))
    X = np.c_[np.ones(len(d)), h - a if t == "margin" else h + a]; ok = np.isfinite(X).all(1); f = ok & (d.season <= 2007).to_numpy()
    b = np.linalg.lstsq(X[f], d[t].to_numpy(float)[f], rcond=None)[0]
    y = np.where(ok, np.nan_to_num(X) @ b, d[t]); print(t, "earned vs real, corr", np.corrcoef(y[ok], d[t][ok])[0, 1].round(3)); return pd.Series(y, d.index)
if sys.argv[1] == "run":
    k, t = sys.argv[2:4]; wx = pd.read_parquet(P / "wx_2026_fc.parquet").set_index("game_id"); m = d.season == 2026
    XT = pd.DataFrame(index=d.index, columns=list(wx.columns), dtype=float); XT.loc[m, :] = wx.reindex(d.loc[m, "game_id"]).to_numpy()
    alt = {"earned": earned(t), "line": (d.spread_line if t == "margin" else d.total_line).fillna(d[t])}; out = {}
    for n, a in N.items():
        y = d[t].astype(float) if a is None else (1 - a[1]) * d[t] + a[1] * alt[a[0]]
        kw = dict(alpha_grid=ALPHAS) if k == "ridge" else {}
        out[n] = walk(d, ridge_make if k == "ridge" else (lambda _: xgb_make(n_jobs=1)), RIDGE_FEATS if k == "ridge" else XGB_FEATS, t,
                      [*range(2008, 2025), 2026], y_fn=lambda _, y=y: y, xtest=XT, **kw)
    pd.DataFrame(out).to_parquet(P / f"bt_{k}_{t}.parquet")
else:
    g = d.season.astype(str) + "-" + d.week.astype(str)
    for k in ("ridge", "xgb"):
        for t, b in (("margin", "spread"), ("total", "total")):
            q = pd.read_parquet(P / f"bt_{k}_{t}.parquet"); e = q.sub(d[t], axis=0).abs(); print("\n" + k, b)
            for n in N:
                r = [n.ljust(9), "08-14 %.3f" % e[n][d.season.between(2008, 2014)].mean()]
                for nm, m in (("15-24", d.season.between(2015, 2024)), ("21-24", d.season.between(2021, 2024)), ("2026", d.season == 2026)):
                    r.append(nm + " {:+.3f} [{:+.3f},{:+.3f}] ".format(*bootstrap_diff(e[n][m], e.score[m], g[m])) + fmt(record(d, q[n], b, mask=m)).split(",")[0])
                s = [(e[n] - e.score)[d.season == y].mean() < 0 for y in range(2015, 2025)]; print(" | ".join(r), f"| seasons {sum(s)}/10")
