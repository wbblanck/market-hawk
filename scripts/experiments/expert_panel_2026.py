"""Grade the expert panel's frozen rules (docs/results/experiments/expert_panel/frozen_rules_2026.md) on 2026 once."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "experiments")]
import double_dip_close as dd  # noqa: E402
from nfl_market.data.games import load_nflverse_lines  # noqa: E402

P, EXP = ROOT / "data/processed", ROOT / "docs/results/experiments"
SHARED, WX15 = Path(sys.argv[1]), pd.read_parquet(sys.argv[2])
FIX = {"STL": "LA", "LAR": "LA", "SD": "LAC", "OAK": "LV"}

g = dd.load_games()
g = g[(g.season <= 2024) | ((g.season == 2026) & (g.week <= 16) & g.home_score.notna())].reset_index(drop=True)
assert not dd.is_holdout(g.game_id).any() and 2025 not in set(g.season)
saved = pd.read_csv(EXP / "open_grade_2026_preds.csv")
made = pd.to_datetime(saved[saved.model_id == "ridge_v3"].set_index("game_id").made_utc, utc=True)
g["prediction_time_utc"] = g.kickoff_utc - pd.Timedelta(hours=24)
new = g.season == 2026
g.loc[new, "prediction_time_utc"] = g.game_id[new].map(made)

# weather members for weeks 14-16 from the saved day-ahead forecasts (weeks 1-13 already in dd_wx_2026.parquet)
w = WX15[WX15.game_id.str[5:7].isin(["14", "15", "16"])]
fc = pd.DataFrame(dict(game_id=w.game_id, outdoor=w.wx_outdoor.astype(bool), fc_wind_mph=w.wx_wind, fc_temp_f=40 - w.wx_cold,
                       fc_precip_mm=w.wx_precip * 5.0))
f2 = P / "dd_wx_2026_wk14_16.parquet"
if not f2.exists():
    by_id, out = g.set_index("game_id", drop=False), []
    for o in dd.week_origins(g, dd.season_folds(g, [2026])[0]):
        ids = sorted(set(o.test_game_ids) & set(fc.game_id))
        if ids:
            train = by_id.loc[sorted(o.train_game_ids)].reset_index(drop=True)
            test = dd._blank_outcomes(by_id.loc[ids].reset_index(drop=True))
            for m in [dd.ridge_v3(fc), dd.xgb_v3(fc), dd.WeatherXGB("huber_wx", dd.HUBER, forecasts=fc)]:
                out.append(m.fit(train).predict(test)[["game_id", "pred_margin", "pred_total"]].assign(model_id=m.model_id))
    pd.concat(out).to_parquet(f2, index=False)


def mix(d, names):
    a, b, c = (d[d.model_id == n].set_index("game_id")[["pred_margin", "pred_total"]] for n in names)
    return .25 * a + .5 * b + .25 * c


no = mix(pd.read_parquet(P / "dd_nowx_2026.parquet"), ["ridge_v2", "xgb_v2", "huber_nowx"])
wx = mix(pd.concat([pd.read_parquet(P / "dd_wx_2026.parquet"), pd.read_parquet(f2)]), ["ridge_v3", "xgb_v3", "huber_wx"])

# features: same columns as the shared file, 2026 rows added
hist = pd.read_parquet(SHARED / "features.parquet")
hist = hist[hist.game_type == "REG"]
m = dd.ridge_v2()
gs = g.sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)
x = m._all_features(gs[gs.home_score.notna()], gs[gs.season == 2026])[list(m.features)]
x.insert(0, "game_id", gs.game_id[gs.season == 2026].to_numpy())
ln = load_nflverse_lines().set_index("game_id")
r26 = gs[gs.season == 2026].set_index("game_id")
x["season"], x["week"] = 2026, r26.week.reindex(x.game_id).to_numpy()
x["past_spread_line"], x["past_total_line"] = ln.spread_line.reindex(x.game_id).to_numpy(), ln.total_line.reindex(x.game_id).to_numpy()
x["y_margin"], x["y_total"] = (r26.home_score - r26.away_score).reindex(x.game_id).to_numpy(), (r26.home_score + r26.away_score).reindex(x.game_id).to_numpy()
x["prediction_time_utc"] = r26.prediction_time_utc.reindex(x.game_id).to_numpy()
bad = {"game_id", "season", "game_type", "y_margin", "y_total", "label_available_at_utc", "prediction_time_utc"}
X0 = [c for c in hist if c not in bad and not c.startswith(("rec_", "fc_"))]
assert set(X0) <= set(x), set(X0) - set(x)


def side(tr, te):
    med = tr[X0].median()
    sc = StandardScaler().fit(tr[X0].fillna(med))
    y = np.clip(tr.y_margin - tr.past_spread_line, -21, 21)
    return Ridge(alpha=3000).fit(sc.transform(tr[X0].fillna(med)), y).predict(sc.transform(te[X0].fillna(med)))


def fade(f, carry, reset_c):
    f = f.sort_values(["season", "week", "prediction_time_utc", "game_id"])
    t = f.game_id.str.split("_", expand=True)
    a, h = t[2].replace(FIX).to_numpy(), t[3].replace(FIX).to_numpy()
    y, r, c, prev, out = (f.y_margin - f.past_spread_line).to_numpy(), {}, 0.0, None, np.zeros(len(f))
    for (s, _), ix in f.groupby(["season", "week"], sort=True).indices.items():
        if s != prev:
            r, prev, c = {k: v * carry for k, v in r.items()}, s, (0.0 if reset_c else c)
        for i in ix:
            out[i] = c + r.get(h[i], 0) - r.get(a[i], 0)
        for i in ix:
            d = y[i] - out[i]
            r[h[i]], r[a[i]] = r.get(h[i], 0) + d / 4, r.get(a[i], 0) - d / 4
        c += .05 * np.mean([y[i] - out[i] for i in ix])
    return pd.Series(-out, f.game_id)


both = pd.concat([hist, x])
fresh, carried = fade(both, 0.0, True), fade(both, 0.3, False)

# self-check: the same code must give the panel's published 2015-24 records
gm = pd.read_parquet(SHARED / "games.parquet").set_index("game_id")
dd_h = .25 * gm.d1_ridge__m + .5 * gm.d1_xgb__m + .25 * gm.d1_huber__m - gm.spread_line
sr_h = pd.concat([pd.Series(side(hist[(hist.season < s) & (hist.season >= 2007)], hist[hist.season == s]),
                            hist.game_id[hist.season == s]) for s in range(2015, 2025)])


def vote(e, fd, sr):
    v = np.sign(e) + np.sign(fd.reindex(e.index)) + np.sign(sr.reindex(e.index))
    return pd.Series(np.where(v == 0, np.sign(e), np.sign(v)), e.index)


def rec(p, r):
    ok = (p != 0) & (r != 0) & p.notna()
    W = int((np.sign(p) == np.sign(r))[ok].sum())
    return f"{W}-{int(ok.sum()) - W} ({100 * W / ok.sum():.1f}%)"


rh = gm.margin - gm.spread_line
print("check 2015-24: restart", rec(vote(dd_h, fresh, sr_h), rh), "| carry", rec(vote(dd_h, carried, sr_h), rh))

x = x.set_index("game_id")
sr = pd.Series(side(hist[hist.season >= 2007], x), x.index)
L, T, wk = x.past_spread_line, x.past_total_line, x.week
em = no.pred_margin.reindex(x.index) - L
rm, rt = x.y_margin - L, x.y_total - T
wind = WX15.set_index("game_id").wx_wind.reindex(x.index)
d1, w1 = no.pred_total.reindex(x.index), wx.pred_total.reindex(x.index)
pseudo = d1 + 12.0 * (w1 - d1)  # same side as 0.13*(d1-line) + 1.56*(w1-d1)
spreads = {"dd": em, "vote_restart": vote(em, fresh, sr), "vote_carry": vote(em, carried, sr), "fade_restart": fresh.reindex(x.index), "side_ridge": sr}
totals = {"dd": (d1 - T).where(w1.notna()), "dd_wx": w1 - T, "weather_score": pseudo - T,
          "wind_rule": (d1 - T).mask(wind >= 10, -1.0).where(w1.notna())}
print("2026 vs nflverse near-closing line; games with forecast:", int(w1.notna().sum()), "windy:", int((wind >= 10).sum()))
for k, v in spreads.items():
    print("spread", k, rec(v, rm), "| wk1-8", rec(v[wk <= 8], rm[wk <= 8]), "| wk9-16", rec(v[wk > 8], rm[wk > 8]))
for k, v in totals.items():
    print("total", k, rec(v, rt), "| wk1-8", rec(v[wk <= 8], rt[wk <= 8]), "| wk9+", rec(v[wk > 8], rt[wk > 8]))
hot = wind >= 10
print("windy games: under", rec(pd.Series(-1.0, x.index)[hot], rt[hot]))
# file for grading against Pinnacle's close: votes are written as a forced side
meta, out = saved[saved.model_id == "ridge_v3"].set_index("game_id")[["made_utc", "src"]], []
for k, v in spreads.items():
    pm = no.pred_margin.reindex(x.index) if k == "dd" else 100.0 * np.sign(v)
    out.append(pd.DataFrame(dict(model_id="p_" + k, pred_margin=pm, pred_total=d1)))
for k, pt in {"dd15": d1, "dd_wx": w1, "weather_score": pseudo, "wind_rule": d1.mask(hot, 0.0)}.items():
    out.append(pd.DataFrame(dict(model_id="t_" + k, pred_margin=no.pred_margin.reindex(x.index), pred_total=pt))[w1.notna()])
o = pd.concat(out).join(meta).rename_axis("game_id").reset_index()
assert o.notna().all().all(), o.isna().sum()
o.round(4).to_csv(EXP / "expert_panel_2026_preds.csv", index=False)
