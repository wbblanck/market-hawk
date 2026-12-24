"""XGBoost over/unders against ridge_v3: refits with other seeds, settings, and the games the picks page would really bet
(no 15+ mph wind or rain/snow, since those go to the weather-under tracker).  python scripts/experiments/rejudge/rerun_xgb.py"""
from rejudge import *
wx = pd.read_parquet(P / "wx_2026_fc.parquet").set_index("game_id"); m = (d.season == 2026).to_numpy()
wind, rain = d.wx_wind.to_numpy(float).copy(), d.wx_precip.to_numpy(float).copy()
wind[m], rain[m] = wx.wx_wind.reindex(d.game_id[m]), wx.wx_precip.reindex(d.game_id[m])
dry = ~((wind >= 15) | (rain == 1)); line, act = d.total_line.to_numpy(float), d.total.to_numpy(float); b = tp["ridge_v3__total"].to_numpy(); C = cands("total")
S = {"today's settings": C["xgb: base"], **{f"seed {s}": pd.read_parquet(f"/tmp/rj/seed_{s}.parquet").set_index("game_id").p.reindex(d.game_id).to_numpy() for s in (1, 2, 3, 4)}}
S["average of 5 seeds"] = np.mean(list(S.values()), axis=0); S["with TabPFN"] = C["xgb+tabpfn: base"]
for n, p in S.items():
    o = []
    for g, extra in (("all", True), ("dry", dry)):
        for nm, mk in PER.items():
            sw = mk.to_numpy() & extra & np.isfinite(p) & (act != line) & (np.sign(p - line) != np.sign(b - line)); w = int((np.sign(p - line) == np.sign(act - line))[sw].sum()); o.append(f"{g} {nm} {w}-{int(sw.sum()) - w}")
    ok = np.isfinite(p) & (act != line) & (d.season != 2025); o.append(f"full record {int((np.sign(p-line)==np.sign(act-line))[ok].sum())}-{int((np.sign(p-line)!=np.sign(act-line))[ok].sum())} vs ridge {int((np.sign(b-line)==np.sign(act-line))[ok].sum())}-{int((np.sign(b-line)!=np.sign(act-line))[ok].sum())}")
    print(f"{n:20s}", " | ".join(o))
