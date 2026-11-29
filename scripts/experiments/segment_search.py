"""Segment search: is there any slice of games where ridge_v3 (or a simple side rule) beats the line? (2026-11-29)

Research only. Will asked (2026-11-29) for every segment and combination: favorites vs dogs, home/away,
divisional, spread and total size, week of season, rest / short week / bye, primetime, dome / outdoor / weather,
model-vs-line gap, QB-out games, travel / time zones, for spreads (ATS) and totals (O/U).

Everything below was fixed BEFORE the first scored run (pre-registration), and is not tuned afterwards.

Data
* Out-of-fold ridge_v3 predictions, test seasons 2015-2024 (``segment_oof.py``; walk-forward, T = kickoff - 24h,
  archived day-ahead forecasts for test games from 2018-09). 2025 (holdout) and 2026 are never read.
* Line = nflverse ``spread_line`` / ``total_line`` (close-like, capture time unknown). Results graded against it;
  pushes are dropped from hit rates. -110 assumed both sides (break-even 52.38%).

Bet rules ("strategies"), each scored two-sided (the opposite side is the fade):
* ``ats_model``  take the side ridge_v3 prefers vs the spread (fade = the other side)
* ``ats_fav``    take the favorite (opposite = the underdog); pick'em games skipped
* ``ats_home``   take the home team (opposite = the away team); neutral sites skipped
* ``ou_model``   take the side of the total ridge_v3 prefers
* ``ou_under``   take the under (opposite = the over)

Segment dimensions (levels). All are known before kickoff (rest from the final schedule, QB status from the
expected-starter feature at T, weather = day-ahead forecast).
* spread size |spread|: 0-2.5 / 3-3.5 / 4-6.5 / 7-9.5 / 10+
* total size: <=40.5 / 41-44.5 / 45-48.5 / 49+
* divisional: div / non-div
* phase: wk1-4 / wk5-9 / wk10-13 / wk14-18 / playoffs
* rest: home rests 2+ days more / equal (within 1) / away rests 2+ days more
* short week (either team <= 5 days rest): yes / no;  bye (either team >= 13 days): yes / no
* slot: TNF / Sun early (<4 PM ET) / Sun late (4-7 PM ET) / SNF / MNF / other (Sat, holiday, international)
* venue: dome or retractable / outdoor / neutral site
* weather (outdoor, forecast available 2018-09+): bad (wind >= 15 mph or rain/snow >= 1 mm, the live guard) /
  fair; cold (forecast < 40 F) / not cold. No forecast -> not in either level.
* QB out (expected starter out at T): none / home QB out / away QB out (any = either)
* travel: away team's time-zone shift 0 / 1 / 2-3 zones; west-coast team in an early (1 PM ET) east game: yes / no
* favorite lost its last game: yes / no (regular-season week >= 2)
* model gap |pred - line| (per market): <1 / 1-2 / 2-3.5 / 3.5+
* model pick (model strategies only): spread pick fav / dog, home / away; total pick over / under

Family and corrections
* Primary family: every single level and every two-level combination (levels from two different dimensions) x
  every applicable strategy, kept if the discovery period has >= 100 graded bets.
* Secondary (exploratory) family: three-level combinations, >= 100 graded bets.
* Discovery = test seasons 2015-2020; confirmation = 2021-2024 (never used to choose anything).
* Discovery test: two-sided exact binomial vs 50%. Benjamini-Hochberg FDR at q = 0.10 within each family.
* Null check (correlation-aware): 500 permutations that flip each game's cover / over result at random (one coin
  per game per market, so overlapping segments stay correlated); compare the number of p < 0.01 hits and the best
  discovery p with the null distribution.
* Confirmation: the BH survivors, plus (so the search is not all-or-nothing) the 20 best discovery p-values of the
  primary family, are re-scored on 2021-2024 in the SAME direction. A segment "survives" if the confirmation hit
  rate is above 52.38% and the one-sided binomial p vs 50% is below 0.05 / (number carried forward) (Bonferroni).

    python scripts/experiments/segment_oof.py
    python scripts/experiments/segment_search.py
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nfl_market.data.games import (
    _read_raw,
    load_games,
    load_nflverse_lines,
)
from nfl_market.features.external import ExternalFeatures
from nfl_market.holdout import is_holdout

PRED = ROOT / "data" / "processed" / "segment_oof_predictions.parquet"
FC = ROOT / "data" / "processed" / "segment_forecast_weather.parquet"
OUT_MD = ROOT / "docs" / "results" / "experiments" / "segment_search.md"
OUT_CSV = ROOT / "data" / "processed" / "segment_search_tests.csv"
DISCOVER, CONFIRM = range(2015, 2021), range(2021, 2025)
MIN_BETS, Q, TOP_N, N_PERM, BE = 100, 0.10, 20, 500, 0.5238

TZ = {"ARI": -7, "ATL": -5, "BAL": -5, "BUF": -5, "CAR": -5, "CHI": -6, "CIN": -5, "CLE": -5, "DAL": -6,
      "DEN": -7, "DET": -5, "GB": -6, "HOU": -6, "IND": -5, "JAX": -5, "KC": -6, "LV": -8, "OAK": -8, "LAC": -8,
      "SD": -8, "LA": -8, "STL": -6, "MIA": -5, "MIN": -6, "NE": -5, "NO": -6, "NYG": -5, "NYJ": -5, "PHI": -5,
      "PIT": -5, "SF": -8, "SEA": -8, "TB": -5, "TEN": -6, "WAS": -5}
STRATS = {"ats_model": "spread", "ats_fav": "spread", "ats_home": "spread", "ou_model": "total", "ou_under": "total"}
STRAT_LABEL = {"ats_model": ("follow model (spread)", "fade model (spread)"), "ats_fav": ("favorite", "underdog"),
               "ats_home": ("home team", "away team"), "ou_model": ("follow model (total)", "fade model (total)"),
               "ou_under": ("under", "over")}


# ------------------------------------------------------------------ game table
def build_games() -> pd.DataFrame:
    preds = pd.read_parquet(PRED)
    games = load_games()
    games = games[games.season <= 2024].reset_index(drop=True)
    assert not is_holdout(games["game_id"]).any()
    raw = _read_raw(None)[["game_id", "weekday", "gametime", "location"]]
    lines = load_nflverse_lines()[["game_id", "spread_line", "total_line"]]
    d = preds[["game_id", "pred_margin", "pred_total"]].merge(games, on="game_id").merge(raw, on="game_id") \
        .merge(lines, on="game_id")
    d = d.dropna(subset=["home_score", "away_score", "spread_line", "total_line"]).reset_index(drop=True)
    assert not is_holdout(d["game_id"]).any() and d.season.max() <= 2024
    ext = ExternalFeatures(games).features(d)
    d["home_qb_out"], d["away_qb_out"] = ext["home_qb_out"].to_numpy(), ext["away_qb_out"].to_numpy()
    fc = pd.read_parquet(FC).set_index("game_id")
    d = d.join(fc[["fc_wind_mph", "fc_temp_f", "fc_precip_mm"]], on="game_id")
    d["margin"] = d.home_score - d.away_score
    d["total"] = d.home_score + d.away_score
    # last-game result per team (regular season and playoffs, by kickoff)
    long = pd.concat([pd.DataFrame({"team": games.home_team, "k": games.kickoff_utc,
                                    "m": games.home_score - games.away_score}),
                      pd.DataFrame({"team": games.away_team, "k": games.kickoff_utc,
                                    "m": games.away_score - games.home_score})]).dropna().sort_values("k")
    long["prev_m"] = long.groupby("team")["m"].shift(1)
    long["prev_k"] = long.groupby("team")["k"].shift(1)
    key = long.set_index(["team", "k"])[["prev_m", "prev_k"]]
    for s in ("home", "away"):
        j = key.reindex(pd.MultiIndex.from_arrays([d[f"{s}_team"], d.kickoff_utc])).to_numpy()
        d[f"{s}_prev_m"] = j[:, 0].astype(float)
        same_season = (d.kickoff_utc - pd.to_datetime(j[:, 1], utc=True)).dt.days < 60
        d.loc[~same_season.fillna(False).to_numpy(), f"{s}_prev_m"] = np.nan
    return d


# ------------------------------------------------------------------ outcomes per strategy (+1 win, -1 loss, 0 push / no bet)
def outcomes(d: pd.DataFrame) -> dict[str, np.ndarray]:
    cover = np.sign(d.margin - d.spread_line).to_numpy()  # +1 home covers
    over = np.sign(d.total - d.total_line).to_numpy()
    edge_s = (d.pred_margin - d.spread_line).to_numpy()
    edge_t = (d.pred_total - d.total_line).to_numpy()
    fav_home = np.sign(d.spread_line.to_numpy())  # +1 home favored, 0 pick'em
    home_ok = ~d.location.eq("Neutral").to_numpy()
    return {"ats_model": np.sign(edge_s) * cover, "ats_fav": fav_home * cover,
            "ats_home": np.where(home_ok, cover, 0), "ou_model": np.sign(edge_t) * over, "ou_under": -over,
            "_cover": cover, "_over": over}


# ------------------------------------------------------------------ segment levels
def levels(d: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    a = np.abs(d.spread_line.to_numpy())
    t = d.total_line.to_numpy()
    wk, post = d.week.to_numpy(), d.game_type.ne("REG").to_numpy()
    rd = (d.home_rest - d.away_rest).to_numpy()
    hr, ar = d.home_rest.to_numpy(), d.away_rest.to_numpy()
    et = d.kickoff_utc.dt.tz_convert("America/New_York")
    hour = et.dt.hour.to_numpy() + et.dt.minute.to_numpy() / 60
    day = d.weekday.to_numpy()
    neutral = d.location.eq("Neutral").to_numpy()
    roof = d.roof.astype("string").str.lower().fillna("").to_numpy()
    outdoor = (roof == "outdoors") & ~neutral
    has_fc = outdoor & d.fc_wind_mph.notna().to_numpy()
    bad = has_fc & ((d.fc_wind_mph.to_numpy() >= 15) | (d.fc_precip_mm.fillna(0).to_numpy() >= 1))
    cold = has_fc & (d.fc_temp_f.to_numpy() < 40)
    hq, aq = d.home_qb_out.fillna(0).to_numpy() > 0.5, d.away_qb_out.fillna(0).to_numpy() > 0.5
    htz = d.home_team.map(TZ).to_numpy(float)
    atz = d.away_team.map(TZ).to_numpy(float)
    shift = np.where(neutral, np.nan, np.abs(htz - atz))
    sun_early = (day == "Sunday") & (hour < 16)
    fav_prev = np.where(d.spread_line.to_numpy() > 0, d.home_prev_m.to_numpy(), d.away_prev_m.to_numpy())
    fav_prev = np.where(d.spread_line.to_numpy() == 0, np.nan, fav_prev)
    reg2 = ~post & (wk >= 2) & ~np.isnan(fav_prev)
    L = {
        "spread size": {"spread 0-2.5": a <= 2.5, "spread 3-3.5": (a >= 3) & (a <= 3.5),
                        "spread 4-6.5": (a >= 4) & (a <= 6.5), "spread 7-9.5": (a >= 7) & (a <= 9.5),
                        "spread 10+": a >= 10},
        "total size": {"total <=40.5": t <= 40.5, "total 41-44.5": (t >= 41) & (t <= 44.5),
                       "total 45-48.5": (t >= 45) & (t <= 48.5), "total 49+": t >= 49},
        "divisional": {"divisional": d.div_game.to_numpy(bool), "non-divisional": ~d.div_game.to_numpy(bool)},
        "phase": {"wk 1-4": ~post & (wk <= 4), "wk 5-9": ~post & (wk >= 5) & (wk <= 9),
                  "wk 10-13": ~post & (wk >= 10) & (wk <= 13), "wk 14-18": ~post & (wk >= 14), "playoffs": post},
        "rest edge": {"home rests 2+ more": rd >= 2, "rest equal": np.abs(rd) < 2, "away rests 2+ more": rd <= -2},
        "short week": {"short week": (hr <= 5) | (ar <= 5), "no short week": (hr > 5) & (ar > 5)},
        "bye": {"off a bye": (hr >= 13) | (ar >= 13), "no bye": (hr < 13) & (ar < 13)},
        "slot": {"TNF": (day == "Thursday") & (hour >= 19), "Sun early": sun_early,
                 "Sun late": (day == "Sunday") & (hour >= 16) & (hour < 19), "SNF": (day == "Sunday") & (hour >= 19),
                 "MNF": day == "Monday"},
        "primetime": {"primetime": hour >= 19, "daytime": hour < 19},
        "venue": {"dome/retractable": np.isin(roof, ["dome", "closed", "open"]) & ~neutral,
                  "outdoor": outdoor, "neutral site": neutral},
        "weather": {"bad weather fc": bad, "fair weather fc": has_fc & ~bad},
        "cold": {"cold fc <40F": cold, "not cold fc": has_fc & ~cold},
        "QB out": {"no QB out": ~hq & ~aq, "home QB out": hq, "away QB out": aq, "any QB out": hq | aq},
        "travel": {"same zone": shift == 0, "1 zone": shift == 1, "2-3 zones": shift >= 2},
        "west team early east": {"west team 1pm east": sun_early & (atz == -8) & (htz == -5),
                                 "not west-early": ~(sun_early & (atz == -8) & (htz == -5))},
        "fav last game": {"fav lost last game": reg2 & (fav_prev < 0), "fav won last game": reg2 & (fav_prev > 0)},
    }
    es = np.abs((d.pred_margin - d.spread_line).to_numpy())
    et_ = np.abs((d.pred_total - d.total_line).to_numpy())
    for name, e in (("spread gap", es), ("total gap", et_)):
        L[name] = {f"{name} <1": e < 1, f"{name} 1-2": (e >= 1) & (e < 2), f"{name} 2-3.5": (e >= 2) & (e < 3.5),
                   f"{name} 3.5+": e >= 3.5}
    sp = d.pred_margin.to_numpy() > d.spread_line.to_numpy()
    favh = d.spread_line.to_numpy() > 0
    L["model spread pick"] = {"model on fav": (sp == favh) & (d.spread_line.to_numpy() != 0),
                              "model on dog": (sp != favh) & (d.spread_line.to_numpy() != 0)}
    L["model home/away pick"] = {"model on home": sp & ~neutral, "model on away": ~sp & ~neutral}
    L["model total pick"] = {"model on over": d.pred_total.to_numpy() > t, "model on under": d.pred_total.to_numpy() < t}
    return L


# which dimensions apply to which strategy
def dims_for(strat: str, L: dict) -> list[str]:
    skip = {"ats_model": {"total gap", "model total pick"},
            "ats_fav": {"total gap", "model total pick", "spread gap", "model spread pick", "model home/away pick"},
            "ats_home": {"total gap", "model total pick", "spread gap", "model spread pick", "model home/away pick"},
            "ou_model": {"spread gap", "model spread pick", "model home/away pick"},
            "ou_under": {"spread gap", "total gap", "model spread pick", "model home/away pick", "model total pick"}}
    return [k for k in L if k not in skip[strat]]


# ------------------------------------------------------------------ search
def bh(p: np.ndarray, q: float) -> np.ndarray:
    n = len(p)
    o = np.argsort(p)
    ok = p[o] <= q * np.arange(1, n + 1) / n
    k = np.flatnonzero(ok).max() + 1 if ok.any() else 0
    out = np.zeros(n, bool)
    out[o[:k]] = True
    return out


def two_sided_p(w: np.ndarray, n: np.ndarray) -> np.ndarray:
    k = np.minimum(w, n - w)
    return np.minimum(1.0, 2 * binom.cdf(k, n, 0.5))


def main() -> None:
    t0 = time.time()
    d = build_games()
    O = outcomes(d)
    L = levels(d)
    disc = d.season.isin(DISCOVER).to_numpy()
    conf = d.season.isin(CONFIRM).to_numpy()
    rng = np.random.default_rng(20261129)
    G = len(d)
    # permutation coins per game per market (flip cover / over)
    flips_s = rng.choice([-1, 1], size=(G, N_PERM)).astype(np.int8)
    flips_t = rng.choice([-1, 1], size=(G, N_PERM)).astype(np.int8)

    rows, masks = [], []
    for strat, market in STRATS.items():
        o = O[strat]
        dims = dims_for(strat, L)
        lv = [(dim, name, m) for dim in dims for name, m in L[dim].items()]
        for depth in (1, 2, 3):
            for combo in itertools.combinations(range(len(lv)), depth):
                if len({lv[i][0] for i in combo}) < depth:
                    continue
                m = np.logical_and.reduce([lv[i][2] for i in combo])
                nd = int(((o != 0) & m & disc).sum())
                if nd < MIN_BETS:
                    continue
                rows.append({"strategy": strat, "market": market, "depth": depth,
                             "segment": " & ".join(lv[i][1] for i in combo)})
                masks.append(m)
    T = pd.DataFrame(rows)
    M = np.array(masks, dtype=np.float32)  # tests x games
    print(f"{len(T)} tests ({(T.depth <= 2).sum()} primary, {(T.depth == 3).sum()} secondary); "
          f"{time.time() - t0:.0f}s", flush=True)

    oo = np.stack([O[s] for s in T.strategy]).astype(np.int8)  # tests x games
    Wm = (M * (oo > 0)).astype(np.float32)   # graded wins inside the segment
    Lm = (M * (oo < 0)).astype(np.float32)   # graded losses inside the segment

    def score(period):
        pm = period.astype(np.float32)
        win = Wm @ pm
        return win, win + Lm @ pm

    for tag, per in (("disc", disc), ("conf", conf), ("all", disc | conf)):
        w, n = score(per)
        T[f"{tag}_n"], T[f"{tag}_w"] = n.astype(int), w.astype(int)
        T[f"{tag}_hit"] = np.where(n > 0, w / np.maximum(n, 1), np.nan)
    T["disc_p"] = two_sided_p(T.disc_w.to_numpy(), T.disc_n.to_numpy())
    T["direction"] = np.where(T.disc_hit >= 0.5, "as named", "opposite")
    T["bet"] = [STRAT_LABEL[s][0 if dr == "as named" else 1] for s, dr in zip(T.strategy, T.direction)]
    T["primary"] = T.depth <= 2
    for fam, sel in (("primary", T.primary.to_numpy()), ("secondary", ~T.primary.to_numpy())):
        T.loc[sel, "bh_pass"] = bh(T.loc[sel, "disc_p"].to_numpy(), Q)
    T["bh_pass"] = T["bh_pass"].astype(bool)

    # permutation null on the discovery period
    print("permutations...", flush=True)
    null_min_p = {"primary": [], "secondary": []}
    null_count01 = {"primary": [], "secondary": []}
    mk_s = np.array([STRATS[s] == "spread" for s in T.strategy])
    dm = disc.astype(np.float32)
    nd = T.disc_n.to_numpy()
    # flipping a game's cover/over result swaps win and loss for every strategy on that game
    w_null = np.empty((len(T), N_PERM), np.float32)
    for sel, F in ((mk_s, flips_s), (~mk_s, flips_t)):
        keep = (F > 0).astype(np.float32) * dm[:, None]
        flip = (F < 0).astype(np.float32) * dm[:, None]
        w_null[sel] = Wm[sel] @ keep + Lm[sel] @ flip
    for b in range(N_PERM):
        p = two_sided_p(w_null[:, b], nd)
        for fam, sel in (("primary", T.primary.to_numpy()), ("secondary", ~T.primary.to_numpy())):
            null_min_p[fam].append(p[sel].min())
            null_count01[fam].append(int((p[sel] < 0.01).sum()))

    # confirmation
    prim = T[T.primary].sort_values("disc_p")
    carry = pd.concat([T[T.bh_pass], prim.head(TOP_N)]).drop_duplicates(["strategy", "segment"])
    k = len(carry)
    sign_named = carry.direction.eq("as named").to_numpy()
    cw = np.where(sign_named, carry.conf_w, carry.conf_n - carry.conf_w)
    carry = carry.assign(conf_hit_dir=cw / carry.conf_n.clip(lower=1),
                         disc_hit_dir=np.where(sign_named, carry.disc_hit, 1 - carry.disc_hit),
                         all_hit_dir=np.where(sign_named, carry.all_hit, 1 - carry.all_hit))
    carry["conf_p_one_sided"] = [binomtest(int(a), int(n), 0.5, alternative="greater").pvalue if n else np.nan
                                 for a, n in zip(cw, carry.conf_n)]
    carry["conf_units"] = cw * 0.909 - (carry.conf_n - cw)
    carry["survives"] = (carry.conf_hit_dir > BE) & (carry.conf_p_one_sided < 0.05 / k)
    carry["conf_beats_be"] = carry.conf_hit_dir > BE

    # pre-registered single hypothesis (from earlier work): under in forecast bad weather, all forecast seasons
    def rule(mask, o, period):
        oo_ = o[mask & period]
        return int((oo_ > 0).sum()), int((oo_ != 0).sum())

    bw = L["weather"]["bad weather fc"]
    weather_rows = []
    for tag, per in (("2018-2020 (discovery seasons)", disc), ("2021-2024 (confirmation seasons)", conf),
                     ("2018-2024", disc | conf)):
        w, n = rule(bw, O["ou_under"], per)
        weather_rows.append({"period": tag, "under W-L": f"{w}-{n - w}", "hit %": 100 * w / n if n else np.nan,
                             "p (one-sided vs 50%)": binomtest(w, n, 0.5, alternative="greater").pvalue})

    # model overall, for context
    base = []
    for s in STRATS:
        for tag, per in (("2015-2020", disc), ("2021-2024", conf), ("2015-2024", disc | conf)):
            o = O[s][per]
            w, n = int((o > 0).sum()), int((o != 0).sum())
            base.append({"rule": STRAT_LABEL[s][0], "seasons": tag, "W-L": f"{w}-{n - w}", "hit %": 100 * w / n})

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    T.drop(columns=[]).to_csv(OUT_CSV, index=False)
    small_rows = []
    for lv in ("home QB out", "away QB out", "any QB out"):
        m = L["QB out"][lv]
        for strat in ("ats_model", "ats_fav", "ats_home", "ou_model", "ou_under"):
            o = O[strat][m]
            w, n = int((o > 0).sum()), int((o != 0).sum())
            small_rows.append({"segment": lv, "bet": STRAT_LABEL[strat][0], "W-L": f"{w}-{n - w}",
                               "hit %": 100 * w / n if n else np.nan})
    write_report(d, T, carry, null_min_p, null_count01, weather_rows, base, time.time() - t0, pd.DataFrame(small_rows))


def fmt(v, nd=3):
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else f"{v:.{nd}f}"
    return str(v)


def md(df: pd.DataFrame, nd=3) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(fmt(v, nd) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def wl_note(T: pd.DataFrame) -> str:
    t = T[(T.depth == 1) & (T.all_n >= 150)]

    def pu(n):
        return 1 - binom.cdf(np.floor(BE * n), n, 0.5)

    e = float((2 * pu(t.disc_n.to_numpy()) * pu(t.conf_n.to_numpy())).sum())
    return (f"Of {len(t)} single segments with 150+ bets, {len(watch_list(T))} went the same way above 52.38% in"
            f" both halves; with no signal at all about {e:.0f} would (exact binomial expectation).")


def watch_list(T: pd.DataFrame) -> pd.DataFrame:
    t = T[(T.depth == 1)].copy()
    up = (t.disc_hit > BE) & (t.conf_hit > BE)
    dn = (t.disc_hit < 1 - BE) & (t.conf_hit < 1 - BE)
    t = t[(up | dn) & (t.all_n >= 150)].copy()
    named = up.reindex(t.index)
    t["bet"] = [STRAT_LABEL[s][0 if u else 1] for s, u in zip(t.strategy, named)]
    t["2015-20 hit %"] = 100 * np.where(named, t.disc_hit, 1 - t.disc_hit)
    t["2021-24 hit %"] = 100 * np.where(named, t.conf_hit, 1 - t.conf_hit)
    t["2015-24 hit %"] = 100 * np.where(named, t.all_hit, 1 - t.all_hit)
    t["N 2015-24"] = t.all_n
    w = np.where(named, t.all_w, t.all_n - t.all_w)
    t["p 2015-24 (one-sided, uncorrected)"] = [binomtest(int(a), int(n), 0.5, alternative="greater").pvalue
                                               for a, n in zip(w, t.all_n)]
    return t.sort_values("2015-24 hit %", ascending=False)[["segment", "bet", "N 2015-24", "2015-20 hit %",
                                                            "2021-24 hit %", "2015-24 hit %",
                                                            "p 2015-24 (one-sided, uncorrected)"]]


def write_report(d, T, carry, null_min_p, null_count01, weather_rows, base, secs, small_rows):
    fam = []
    for f, sel in (("primary (1- and 2-way)", T.primary), ("secondary (3-way)", ~T.primary)):
        tt = T[sel]
        nm, nc = np.array(null_min_p[f.split()[0]]), np.array(null_count01[f.split()[0]])
        fam.append({"family": f, "tests": len(tt), "p<0.05": int((tt.disc_p < 0.05).sum()),
                    "expected p<0.05 if no signal (5%)": round(0.05 * len(tt)),
                    "p<0.01": int((tt.disc_p < 0.01).sum()),
                    "null p<0.01 median [95th pct]": f"{np.median(nc):.0f} [{np.percentile(nc, 95):.0f}]",
                    "share of null runs with >= as many p<0.01": float((nc >= (tt.disc_p < 0.01).sum()).mean()),
                    "best p": float(tt.disc_p.min()),
                    "share of null runs with a smaller best p": float((nm <= tt.disc_p.min()).mean()),
                    "BH q=0.10 survivors": int(tt.bh_pass.sum())})
    fam = pd.DataFrame(fam)
    show = carry.assign(**{
        "disc W/N": [f"{int(round(h * n))}/{n}" for h, n in zip(carry.disc_hit_dir, carry.disc_n)],
        "disc hit %": 100 * carry.disc_hit_dir, "confirm hit %": 100 * carry.conf_hit_dir,
        "confirm N": carry.conf_n, "confirm units": carry.conf_units, "2015-24 hit %": 100 * carry.all_hit_dir})
    show = show[["segment", "bet", "disc W/N", "disc hit %", "disc_p", "bh_pass", "confirm N", "confirm hit %",
                 "conf_p_one_sided", "confirm units", "2015-24 hit %", "survives"]].sort_values("disc_p")
    surv = show[show.survives]
    n_beat = int(carry.conf_beats_be.sum())
    lines = [
        "# Segment search: where does the model (or a simple side rule) beat the line? (research)", "",
        f"Generated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by `python scripts/experiments/segment_search.py`"
        f" ({secs:.0f}s). Research only; production unchanged. Pre-registered design in the script docstring.", "",
        f"Games: {len(d)} graded games 2015-2024 (regular season and playoffs) with out-of-fold ridge_v3 predictions"
        " (walk-forward, T = kickoff - 24h). Line = nflverse spread/total (close-like). Discovery 2015-2020,"
        " confirmation 2021-2024. 2025 (holdout) and 2026 were not read. -110 assumed (break-even 52.38%).", "",
        "## Headline", "",
        (f"**{len(surv)} segment(s) survived** discovery + correction + confirmation." if len(surv) else
         "**No segment survived.** Nothing passed both the multiple-comparison correction on 2015-2020 and the"
         " out-of-sample check on 2021-2024."),
        f" Of the {len(carry)} segments carried to confirmation, {n_beat} beat 52.38% on 2021-2024"
        f" (about {len(carry) / 2:.0f} would by coin flip if there were no signal, since each is ~50/50).", "",
        "## Overall, no segment", "", md(pd.DataFrame(base), 1), "",
        "## How many 'hits' would chance produce? (discovery 2015-2020)", "",
        "Null = 500 runs that flip every game's cover/over result at random, keeping the overlap between segments.", "",
        md(fam), "",
        "## Segments carried to confirmation (BH survivors + 20 best discovery p-values, primary family)", "",
        "Direction is fixed by discovery; confirmation scores the same bet. `survives` = confirmation hit > 52.38% and"
        f" one-sided p < 0.05/{len(carry)}.", "", md(show, 3), "",
    ]
    if len(surv):
        lines += ["## Survivors", "", md(surv, 3), ""]
    lines += ["## Pre-registered lead from earlier work: under when the bad-weather guard flags (forecast)", "",
              "Found on 2019-2024 data earlier today, so 2021-2024 is NOT a clean confirmation for it. Shown for"
              " reference only.", "", md(pd.DataFrame(weather_rows), 3), "",
              "## Single segments that went the same way in both halves (post-hoc watch list, NOT evidence)", "",
              "Picked after looking at both periods, so this is exactly the data-mining the design guards against."
              f" {wl_note(T)} Useful only as candidates to track forward on our own 2026+ closing lines.", "",
              md(watch_list(T), 3), "",
              "## Small segments below the 100-bet minimum (QB out), 2015-2024, not tested", "",
              md(small_rows, 3), "",
              "## Secondary family (3-way), 10 best discovery p-values (exploratory, not confirmed)", "",
              md(T[~T.primary].sort_values("disc_p").head(10)[["strategy", "segment", "bet", "disc_n", "disc_hit",
                                                                "disc_p", "bh_pass", "conf_n", "conf_hit"]], 3), "",
              "Hit rates in this table are for the strategy as named (not the discovery direction).", "",
              "Full test table: `data/processed/segment_search_tests.csv` (gitignored, regenerate with the script).", ""]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines))
    print("wrote", OUT_MD)


if __name__ == "__main__":
    main()
