"""Same run as open_tuesday_2026_preds.py, one model group and week per part file so parts can run side by side.

    python open_tuesday_2026_parts.py rest|tab WEEK...      # predict (reads only cached forecasts)
    python open_tuesday_2026_parts.py merge OUT.csv         # needs every week of both groups
Models that use no weather are taken from open_tue_nowx_2026_preds.csv, which has the same timing and training rows.
"""
import sys
import time

import pandas as pd

import open_tuesday_2026_preds as o

P = o.ROOT / "data" / "processed" / "tue_parts"
CACHE = o.ROOT / "data" / "raw" / "forecasts_tuesday_2026"
NOWX = ["constant_v1", "elo_v1", "kalman_gs_v1", "bayes_od_v1", "ridge_v1", "xgb_v1", "ridge_v2", "xgb_v2"]


def games():
    o.hide_untimed_injuries()
    g = o.load_games()
    g = g[(g.season < 2026) | g.home_score.notna()].reset_index(drop=True)
    assert not o.is_holdout(g["game_id"]).any()
    g["label_available_at_utc"] = (g["kickoff_utc"] + o.KNOWN_AFTER).where(g["home_score"].notna())
    g["prediction_time_utc"] = g["kickoff_utc"].map(o.tuesday_noon)
    return g


def predict(kind, weeks):
    P.mkdir(parents=True, exist_ok=True)
    g = games()
    by_id = g.set_index("game_id", drop=False)
    for w in o.week_origins(g, o.season_folds(g, [2026])[0]):
        f = P / f"{kind}_{w.week:02d}.parquet"
        if w.week not in weeks or f.exists():
            continue
        t0 = time.time()
        while True:      # the fetcher runs in its own process; a missing file means "not fetched yet"
            try:
                fc = o.forecasts(g[g.game_id.isin(w.test_game_ids)], CACHE)
                break
            except FileNotFoundError:
                time.sleep(20)
        train = by_id.loc[sorted(w.train_game_ids)].reset_index(drop=True)
        test = o._blank_outcomes(by_id.loc[sorted(w.test_game_ids)].reset_index(drop=True))
        assert train["label_available_at_utc"].max() < test["prediction_time_utc"].min()
        if kind == "rest":
            models = [o.ridge_v3(fc), o.xgb_v3(fc)]
            for name in ("xgb_v3_shallow", "xgb_v3_deep", "xgb_v3_huber", "ridge_v3_int"):
                m = o.tc.build(name)
                m.forecasts = fc
                models.append(m)
            preds = [(m.model_id, m.fit(train).predict(test)) for m in models]
        else:
            tab = o.TabPFNModel("tabpfn_v2_wk", forecasts=fc)
            tab.fit(train)
            preds = [("tabpfn_v2_wk", tab.predict(test)), ("tabpfn_v2", tab.predict(test, train_seasons=(2017, 2024)))]
        pd.concat([p[["game_id", "pred_margin", "pred_total"]].assign(model_id=n) for n, p in preds]).to_parquet(f, index=False)
        print(kind, w.week, f"{time.time() - t0:.0f}s", flush=True)


def cached_only(stadium, kickoff, n, cache):
    f = cache / f"{stadium}_{kickoff:%Y%m%d%H}_d{n}.json"
    if not f.exists():
        raise FileNotFoundError(f)
    return REAL(stadium, kickoff, n, cache)


REAL = o.fetch
if __name__ == "__main__":
    if sys.argv[1] == "merge":
        fs = [P / f"{k}_{w:02d}.parquet" for k in ("rest", "tab") for w in range(1, 17)]
        old = pd.read_csv(o.ROOT / "docs/results/experiments/open_tue_nowx_2026_preds.csv")
        p = pd.concat([pd.read_parquet(f) for f in fs] + [old[old.model_id.isin(NOWX)][["game_id", "pred_margin", "pred_total", "model_id"]]],
                      ignore_index=True)
        assert p.groupby("model_id").game_id.nunique().eq(240).all() and not p.duplicated(["game_id", "model_id"]).any()
        o.save(p, games(), sys.argv[2])
        print(p.model_id.nunique(), "base models")
    else:
        o.fetch = cached_only
        predict(sys.argv[1], {int(w) for w in sys.argv[2:]})
