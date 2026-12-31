"""Year-by-year backtest of the panel's two frozen rules, 2003-2024 (2025 locked).

Choices fixed before any pre-2015 result was seen: same rules and weights as frozen_rules_2026.md. The side ridge trains on
2007 onward in the published version, which leaves nothing to train on for early seasons, so for test seasons up to 2014 it
trains on every regular season from 2000 to the year before; from 2015 it is the published version.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import double_dip_close as dd
from nfl_market.data.games import load_nflverse_lines

P = dd.OUT
FIX = {"STL": "LA", "LAR": "LA", "SD": "LAC", "OAK": "LV"}
g = dd.load_games()
g = g[g.season <= 2024].sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)
assert not dd.is_holdout(g.game_id).any()
g["prediction_time_utc"] = g.kickoff_utc - pd.Timedelta(hours=24)
m = dd.ridge_v2()
X = m._all_features(g, g)[list(m.features)]
X0 = list(X.columns) + ["past_spread_line", "past_total_line"]
f = g[["game_id", "season", "game_type", "home_score", "away_score", "prediction_time_utc"]].join(X.drop(columns=["season"], errors="ignore"))
f["week"] = g.week
ln = load_nflverse_lines().set_index("game_id")
f["past_spread_line"], f["past_total_line"] = ln.spread_line.reindex(f.game_id).to_numpy(), ln.total_line.reindex(f.game_id).to_numpy()
f["rm"], f["rt"] = f.home_score - f.away_score - f.past_spread_line, f.home_score + f.away_score - f.past_total_line
f = f[(f.game_type == "REG") & (f.season >= 2000)].reset_index(drop=True)


def side(s, first):
    tr, te = f[(f.season >= first) & (f.season < s)], f[f.season == s]
    med = tr[X0].median().fillna(0)
    sc = StandardScaler().fit(tr[X0].fillna(med))
    p = Ridge(alpha=3000).fit(sc.transform(tr[X0].fillna(med)), np.clip(tr.rm, -21, 21)).predict(sc.transform(te[X0].fillna(med)))
    return pd.Series(p, te.game_id)


def fade():
    h = f.sort_values(["season", "week", "prediction_time_utc", "game_id"]).reset_index(drop=True)
    t = h.game_id.str.split("_", expand=True)
    away, home, y, out = t[2].replace(FIX).to_numpy(), t[3].replace(FIX).to_numpy(), h.rm.to_numpy(), np.zeros(len(h))
    prev = None
    for (s, _), ix in h.groupby(["season", "week"], sort=True).indices.items():
        if s != prev:
            r, c, prev = {}, 0.0, s
        for i in ix:
            out[i] = c + r.get(home[i], 0) - r.get(away[i], 0)
        for i in ix:
            d = y[i] - out[i]
            r[home[i]], r[away[i]] = r.get(home[i], 0) + d / 4, r.get(away[i], 0) - d / 4
        c += .05 * np.mean([y[i] - out[i] for i in ix])
    return pd.Series(-out, h.game_id)


def mix(d, names):
    a, b, c = (d[d.model_id == n].drop_duplicates("game_id").set_index("game_id")[["pred_margin", "pred_total"]] for n in names)
    return .25 * a + .5 * b + .25 * c


def load(kind):
    fs = [pd.read_parquet(x) for x in sorted(P.glob(f"xb_{kind}_*.parquet"))]
    extra = {"nowx": "dd_nowx_2015_2024.parquet", "fc": "dd_wx_2019_2024.parquet"}.get(kind)
    return pd.concat(fs + ([pd.read_parquet(P / extra)] if extra else []))


t = f.set_index("game_id")
no = mix(load("nowx"), ["ridge_v2", "xgb_v2", "huber_nowx"]).reindex(t.index)
WX = {k: mix(load(k), ["ridge_v3", "xgb_v3", "huber_wx"]).pred_total.reindex(t.index) for k in ["fc", "rec"]}
em, et = no.pred_margin - t.past_spread_line, no.pred_total - t.past_total_line
fd = fade().reindex(t.index)
sr = pd.concat([side(s, 2000 if s <= 2014 else 2007) for s in range(2003, 2025)]).reindex(t.index)
sr07 = pd.concat([side(s, 2007) for s in range(2010, 2015)]).reindex(t.index)


def vote(a):
    v = np.sign(em) + np.sign(fd) + np.sign(a)
    return pd.Series(np.where(v == 0, np.sign(em), np.sign(v)), t.index).where(em.notna() & a.notna())


S = {"dd": em, "vote": vote(sr), "fade": fd.where(em.notna()), "side": sr, "vote_train07": vote(sr07)}
T = {"dd": et, "always_over": pd.Series(1.0, t.index).where(et.notna()), "always_under": pd.Series(-1.0, t.index).where(et.notna())}
for k, w in WX.items():
    T[f"ddwx_{k}"], T[f"score_{k}"] = w - t.past_total_line, .13 * et + 1.56 * (w - no.pred_total)


def by(p, r):
    ok = p.notna() & (p != 0) & (r != 0)
    win = (np.sign(p) == np.sign(r))[ok]
    return {int(s): (int(x.sum()), int(len(x) - x.sum())) for s, x in win.groupby(t.season[ok])}


out = {"spread": {k: by(v, t.rm) for k, v in S.items()}, "total": {k: by(v, t.rt) for k, v in T.items()}}
json.dump(out, open(dd.ROOT / "docs/results/experiments/expert_panel/backtest_by_season.json", "w"), indent=1)
for mk, blocks in [("spread", [(2003, 2006), (2007, 2014), (2003, 2014), (2015, 2024)]),
                   ("total", [(2003, 2017), (2003, 2010), (2011, 2017), (2018, 2018), (2019, 2024)])]:
    for k, d in out[mk].items():
        line = []
        for a, b in blocks:
            W, L = (sum(d[y][i] for y in d if a <= y <= b) for i in (0, 1))
            line.append(f"{a}-{b}: {W}-{L} {100 * W / max(W + L, 1):.1f}%")
        print(f"{mk:7s}{k:13s}", " | ".join(line))
    print({y: {k: f"{d[y][0]}-{d[y][1]}" for k, d in out[mk].items() if y in d and k in ("dd", "vote", "score_fc", "score_rec", "ddwx_fc", "ddwx_rec")}
           for y in range(2003, 2025)})
