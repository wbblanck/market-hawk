"""Why are over/unders losing in 2026? Splits of the bench ridge_v3 / blend / TFT totals, 2015-2024 seasons against 2026 (descriptive)."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from eval_combine import *
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
d = d[d.season >= 2015].copy(); d["over"] = np.sign(d.total - d.total_line)
for c in ("ridge_v3", "blend_rx3", "tft"): d["e_" + c] = d[c + "__total"] - d.total; d["g_" + c] = d[c + "__total"] - d.total_line
r = lambda x, c="ridge_v3": record(x, x[c + "__total"], "total")
def row(x):
    p = x.ridge_v3__total; o, u = x[p > x.total_line], x[p < x.total_line]; a, b = r(o), r(u); z = x[["g_ridge_v3"]].assign(y=x.total - x.total_line)
    return pd.Series(dict(n=len(x), actual=x.total.mean(), line=x.total_line.mean(), model=p.mean(), overs_hit=(x.over > 0).sum() / (x.over != 0).sum() * 100, sd_vs_line=(x.total - x.total_line).std(),
        line_miss=(x.total - x.total_line).abs().mean(), model_miss=x.e_ridge_v3.abs().mean(), pick_over=(p > x.total_line).mean() * 100,
        over=f"{a['w']}-{a['l']}", under=f"{b['w']}-{b['l']}", win=r(x)["win"] * 100, corr=z.corr().iloc[0, 1]))
print("BY SEASON (weeks 1-15)"); print(d[d.week <= 15].groupby("season").apply(row).round(2).to_string())
s = d[d.season == 2026]; print("\n2026 BY WEEK"); print(s.groupby("week").apply(row)[["n", "actual", "line", "model", "over", "under", "win"]].round(1).to_string())
def cuts(x):
    g = x.g_ridge_v3.abs(); wind = x.wx_wind if x.season.iloc[0] != 2026 else x.game_id.map(W.wx_wind)
    out = x.wx_outdoor if x.season.iloc[0] != 2026 else x.game_id.map(W.wx_outdoor)
    return {"gap<1": g < 1, "gap1-3": (g >= 1) & (g < 3), "gap3+": g >= 3, "indoor": out == 0, "outdoor": out == 1, "wind10+": (out == 1) & (wind >= 10), "line<42": x.total_line < 42,
            "line42-47": x.total_line.between(42, 47), "line>47": x.total_line > 47, "wk1-5": x.week <= 5, "wk6-10": x.week.between(6, 10), "wk11-15": x.week.between(11, 15), "div": x.div_game == 1}
W = pd.read_parquet(ROOT / "data/processed/wx_2026_fc.parquet").set_index("game_id"); h = d[d.season <= 2024]; print("\nCUTS ridge_v3")
ch, cs = cuts(h), cuts(s)
for k in cs:
    print(f"{k:10s} 2026 {fmt(r(s[cs[k]])):34s} 2015-24 {fmt(r(h[ch[k]]))}")
print("\nregression to line: slope of (actual-line) on (model-line)")
for c in ("ridge_v3", "blend_rx3", "tft"):
    for nm, x in (("2015-24", h), ("2026", s)):
        X = np.c_[np.ones(len(x)), x["g_" + c]]; y = (x.total - x.total_line).to_numpy(); b, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ b
        se = np.sqrt(e @ e / (len(x) - 2) * np.linalg.inv(X.T @ X)[1, 1]); print(c, nm, b.round(2), "se", se.round(2), fmt(r(x, c)))
from scipy.stats import binom
print("P(<=103 of 223 | 50%)", binom.cdf(103, 223, .5).round(3), "| rolling 223-game stretches 2015-24, share at or below 46.2%:")
q = h.sort_values(["kickoff_utc", "game_id"]); w = np.sign(q.g_ridge_v3) * q.over; w = w[w != 0].gt(0).rolling(223).mean().dropna(); print((w <= 103 / 223).mean().round(3), "min", w.min().round(3))
cc = ["ridge_v3", "blend_rx3", "oa_mkt", "lgbm", "tft"]; sg = pd.DataFrame({c: np.sign(s[c + "__total"] - s.total_line) for c in cc}); print("\nside agreement in 2026\n", sg.apply(lambda a: sg.apply(lambda b: (a == b).mean())).round(2))
T = pd.read_parquet("/mnt/project-files/market-hawk/predictions_2026/tabpfn_weekly_2026.parquet").set_index("game_id"); t = s[s.game_id.isin(T.index)].copy(); t["tabpfn__total"] = t.game_id.map(T.pred_total)
print("\nTabPFN weekly wk1-13", fmt(r(t, "tabpfn")), "mean pred", t.tabpfn__total.mean().round(2), "ridge", t.ridge_v3__total.mean().round(2), "line", t.total_line.mean().round(2), "actual", t.total.mean().round(2))
a, b = np.sign(t.tabpfn__total - t.total_line), np.sign(t.ridge_v3__total - t.total_line)
print("same side", (a == b).sum(), fmt(r(t[a == b])), "| differ", (a != b).sum(), "ridge", fmt(r(t[a != b])), "| tabpfn over/under", fmt(r(t[a > 0], "tabpfn")), fmt(r(t[a < 0], "tabpfn")))
F = ["home_pf_l8", "away_pf_l8", "level", "home_qb_epa", "away_qb_epa", "league_total_l256"]; print("\nfeature means", s[F].mean().round(2).to_dict(), h[h.season >= 2021][F].mean().round(2).to_dict())
