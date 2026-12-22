"""Fast walk-forward harness on the cached point-in-time feature table (tweak_features.parquet).

Same rule as the production walk-forward: before each week, refit on every labelled game whose label time is
before the week's first prediction time T; predict that week. Ridge alpha chosen on an inner season split
(seasons < V -> V, V = last complete season), as in models.ridge_model. Never reads 2025."""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from nfl_market.models.features import FEATURE_COLUMNS, XGB_FEATURES
from nfl_market.features.external import EXTERNAL_COLUMNS
from nfl_market.features.weather import WEATHER_COLUMNS

RIDGE_FEATS = list(FEATURE_COLUMNS) + list(EXTERNAL_COLUMNS) + list(WEATHER_COLUMNS)
XGB_FEATS = list(XGB_FEATURES) + list(EXTERNAL_COLUMNS) + list(WEATHER_COLUMNS)
ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)
TABLE = ROOT / "data/processed/tweak_features.parquet"


def load() -> pd.DataFrame:
    d = pd.read_parquet(TABLE)
    d["margin"] = d.home_score - d.away_score
    d["total"] = d.home_score + d.away_score
    return d.sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)


def ridge_make(alpha):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                         StandardScaler(), Ridge(alpha=alpha))


def xgb_make(**kw):
    from xgboost import XGBRegressor
    p = dict(n_estimators=100, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
             min_child_weight=20, reg_lambda=1.0, tree_method="hist", random_state=0, n_jobs=2,
             objective="reg:squarederror")
    p.update(kw)
    return XGBRegressor(**p)


def walk(d, make, feats, target, seasons, *, weight_fn=None, y_fn=None, alpha_grid=None, tr_filter=None,
         origin="week", post_fn=None, xtest=None):
    """Return a Series of out-of-sample predictions indexed like d for games in ``seasons``.
    make(alpha_or_None) -> sklearn-like estimator. weight_fn(train_df, S)-> sample weights.
    y_fn(df)->training target (default d[target]). tr_filter(train_df, S)->bool mask. origin 'week' or 'season'."""
    pred = pd.Series(np.nan, index=d.index)
    X_all = d[feats]
    y_all = d[target] if y_fn is None else y_fn(d)
    lab = d.label_available_at_utc
    cache = {}
    for S in seasons:
        te_s = d.season == S
        weeks = sorted(d.loc[te_s, "week"].unique())
        for W in weeks:
            wk = te_s & (d.week == W)
            cutoff = d.loc[wk, "T"].min()
            tr = (d.season <= S) & lab.notna() & (lab < cutoff)
            if tr_filter is not None:
                tr &= tr_filter(d, S)
            if origin == "season" and W != weeks[0]:
                tr = cache["tr"]
            if origin == "season" and W == weeks[0]:
                cache["tr"] = tr
            Xtr, ytr = X_all[tr], y_all[tr]
            sw = None if weight_fn is None else weight_fn(d[tr], S)
            alpha = None
            if alpha_grid is not None:
                key = S
                if key not in cache:
                    comp = d.loc[(d.game_type == "SB") & (d.season < S), "season"]
                    V = int(comp.max()) if len(comp) else S - 1
                    itr = tr & (d.season < V)
                    iva = tr & (d.season == V)
                    best = None
                    for a in alpha_grid:
                        mm = make(a)
                        mm.fit(X_all[itr], y_all[itr]) if sw is None else mm.fit(X_all[itr], y_all[itr], **{mm.steps[-1][0] + "__sample_weight": weight_fn(d[itr], S)})
                        mae = np.mean(np.abs(y_all[iva] - mm.predict(X_all[iva])))
                        if best is None or mae < best[0]:
                            best = (mae, a)
                    cache[key] = best[1]
                alpha = cache[key]
            m = make(alpha)
            if sw is None:
                m.fit(Xtr, ytr)
            elif hasattr(m, "steps"):
                m.fit(Xtr, ytr, **{m.steps[-1][0] + "__sample_weight": sw})
            else:
                m.fit(Xtr, ytr, sample_weight=sw)
            Xte = X_all[wk]
            if xtest is not None:
                Xte = Xte.copy(); cols = [c for c in xtest.columns if c in Xte.columns]
                xt = xtest.loc[wk, cols]; rm = xt.notna().any(axis=1).to_numpy(); Xte.loc[rm, cols] = xt[rm].to_numpy()
            p = m.predict(Xte)
            pred[wk] = p if post_fn is None else post_fn(p, d[wk])
    return pred


def bootstrap_diff(loss_a, loss_b, groups, B=2000, seed=0):
    """paired cluster bootstrap of mean(loss_a-loss_b), clusters = groups (season-week)."""
    df = pd.DataFrame({"d": (np.asarray(loss_a) - np.asarray(loss_b)), "g": np.asarray(groups)})
    s = df.groupby("g")["d"].agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(B, len(s)))
    num = s["sum"].to_numpy()[idx].sum(1); den = s["count"].to_numpy()[idx].sum(1)
    b = num / den
    return float(df.d.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))


def record(d, pred, kind, mask=None, edge_min=0.0):
    """Bet the model's side of the nflverse close (1 unit, -110, pushes refunded, no minimum edge by default).
    kind 'spread' (line = home margin expected, positive = home favoured) or 'total'.
    Returns dict(w,l,p,n,win,roi)."""
    if kind == "spread":
        line, outcome = d.spread_line, d.margin
    else:
        line, outcome = d.total_line, d.total
    m = pred.notna() & line.notna() & ((pred - line).abs() >= edge_min)
    if mask is not None:
        m &= mask
    side = np.sign(pred[m] - line[m])
    res = np.sign(outcome[m] - line[m]) * side
    keep = side != 0
    res = res[keep]
    w, l, p = int((res > 0).sum()), int((res < 0).sum()), int((res == 0).sum())
    units = w * (100 / 110) - l
    n = w + l
    return dict(w=w, l=l, p=p, n=n, win=w / n if n else np.nan, roi=units / (w + l) if n else np.nan)


def fmt(r):
    return f"{r['w']}-{r['l']} ({100*r['win']:.1f}%, ROI {100*r['roi']:+.1f}%)"
