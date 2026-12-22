"""Quarterback ratings from the closing lines of PAST games (research only; idea 3 in preregistration_tweaks.md, addendum 2).

project():  who is expected to start, known before the game (last starter / depth chart / injury report).
build():    as of each week, weighted ridge  line = field + team_h + qb_h -/+ (team_a + qb_a) on games already finished.
    python qb_rating.py starters | tune | write
"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *
from concurrent.futures import ProcessPoolExecutor
from nfl_market.data.games import franchise, load_games
from nfl_market.data.nflverse_ext import load_panels
from nfl_market.features.external import ExternalFeatures
OUTF, PROJ = ROOT / "data/processed/qb_mkt.parquet", ROOT / "data/processed/qb_projected.parquet"

def table():
    d = pd.read_parquet(ROOT / "data/processed/tweak_table_oa.parquet")
    for s in ("home", "away"):
        d[s[0] + "f"] = franchise(d[f"{s}_team"]).astype(str)
    q = load_panels()["qb"].copy(); q["fr"] = franchise(q.team).astype(str)
    q = q.sort_values(["dropbacks", "player_id"], ascending=[False, True]).drop_duplicates(["game_id", "fr"]).set_index(["game_id", "fr"]).player_id
    for s in "ha":
        d[f"{s}_qb"] = q.reindex(pd.MultiIndex.from_arrays([d.game_id, d[f"{s}f"]])).to_numpy()   # who actually played most (training rows only)
    return d

def project(d):
    """two rules per side: 'last' = last starter, 'chart' = depth-chart order; both skip players listed Out/Doubtful before T."""
    from nfl_market.data.nflverse_depth import chart_for_games, load_depth
    from nfl_market.models.folds import to_ns
    g = load_games(); hist = g[g.home_score.notna()]; X = ExternalFeatures(hist); dep = load_depth(); dep = dep[dep.group == "QB"]
    gg = g.set_index("game_id").loc[d.game_id].reset_index(); T = to_ns(d["T"]); out = {}
    for s in ("home", "away"):
        c = chart_for_games(dep, gg, f"{s}_team"); c = c.sort_values("rank").groupby("game_id").gsis_id.apply(lambda x: list(dict.fromkeys(x.dropna()))).to_dict()
        last, chart = [], []
        for i, (gid, fr, S, W) in enumerate(zip(d.game_id, d[s[0] + "f"], d.season, d.week)):
            st = X.starters.get(fr); k = int(np.searchsorted(st[0], T[i])) if st is not None else 0
            l = st[1][k - 1] if k else None; ch = c.get(gid, [])
            isout = lambda p: (lambda t: t is not None and t < T[i])(X.inj.get((int(S), int(W), fr, p)))
            pick = lambda order: next((p for p in order if p and not isout(p)), None)
            last.append(pick([l] + [p for p in ch if p != l])); chart.append(pick(ch + [l]))
        out[f"{s[0]}_last"], out[f"{s[0]}_chart"] = last, chart
    return pd.DataFrame(out, index=d.index)

def fit(a):
    """ratings for one season's weeks. returns rows: game_id + features."""
    S, lam_qb, LT, d = a; H = 16.0; rows = []
    tx = d.season * 20 + d.week
    for W, grp in d[d.season == S].groupby("week"):
        cut = grp["T"].min(); tr = d[(d.label_available_at_utc < cut) & (d.season >= S - 4) & d.spread_line.notna() & d.total_line.notna()]
        if len(tr) < 300: continue
        w = 0.5 ** ((S * 20 + W - tx[tr.index].to_numpy()) / H); teams = {t: i for i, t in enumerate(sorted({*d.hf, *d.af}))}; nt = len(teams)
        hq, aq = tr.h_qb.fillna("none"), tr.a_qb.fillna("none"); cnt = pd.concat([hq, aq]).value_counts(); qi = {p: nt + i for i, p in enumerate(cnt.index)}
        r = np.arange(len(tr)); n = nt + len(qi) + 1; res = {}
        for tag, y, sg in (("sp", tr.spread_line, -1.0), ("tot", tr.total_line, 1.0)):
            X = np.zeros((len(tr), n)); X[r, tr.hf.map(teams)] = 1; X[r, tr.af.map(teams)] = sg; X[r, hq.map(qi)] += 1; X[r, aq.map(qi)] += sg
            X[:, -1] = 1 - tr.neutral.to_numpy(float) if tag == "sp" else 1
            pen = np.r_[np.full(nt, LT), np.full(len(qi), lam_qb), 1e-6]
            b = np.linalg.solve(X.T @ (X * w[:, None]) + np.diag(pen), X.T @ (w * y.to_numpy(float)))
            few = [qi[p] for p in cnt.index if cnt[p] <= 4]; rep = float(b[few].mean()) if few else 0.0; res[tag] = (b, rep)
        # the team's recent usual starter: most games as starter in its last 8
        last = pd.concat([tr[["hf", "h_qb"]].set_axis(["f", "q"], axis=1).assign(t=tx[tr.index]), tr[["af", "a_qb"]].set_axis(["f", "q"], axis=1).assign(t=tx[tr.index])]).sort_values("t")
        usual = last.groupby("f").q.apply(lambda s: s.tail(8).value_counts().index[0] if s.tail(8).notna().any() else None).to_dict()
        for x in grp.itertuples():
            o = {"game_id": x.game_id}
            for tag, sg in (("sp", -1), ("tot", 1)):
                b, rep = res[tag]; v = lambda p: b[qi[p]] if p in qi else rep
                hq_, aq_ = v(x.h_p), v(x.a_p); hu, au = v(usual.get(x.hf)), v(usual.get(x.af))
                o |= {f"qbm_{tag}_h": hq_, f"qbm_{tag}_a": aq_, f"qbm_{tag}_h_gap": hq_ - hu, f"qbm_{tag}_a_gap": aq_ - au,
                      f"imp_{tag}": b[teams[x.hf]] + hq_ + sg * (b[teams[x.af]] + aq_) + b[-1] * (1 - float(x.neutral) if tag == "sp" else 1)}
            rows.append(o)
    return pd.DataFrame(rows)

def build(d, lam_qb, lam_team, seasons):
    keep = d[["game_id", "season", "week", "T", "label_available_at_utc", "neutral", "spread_line", "total_line", "hf", "af", "h_qb", "a_qb", "h_p", "a_p"]]
    with ProcessPoolExecutor(4) as ex:
        return pd.concat(ex.map(fit, [(S, lam_qb, lam_team, keep) for S in seasons]), ignore_index=True)

if __name__ == "__main__":
    d = table()
    if sys.argv[1] == "starters":
        p = project(d); p.assign(game_id=d.game_id).to_parquet(PROJ, index=False)
        for nm, m in (("2008-14", d.season.between(2008, 2014)), ("2015-24", d.season.between(2015, 2024)), ("2026", d.season == 2026)):
            print(nm, {r: round(float(np.mean(np.r_[(p[f"h_{r}"] == d.h_qb)[m], (p[f"a_{r}"] == d.a_qb)[m]])), 4) for r in ("last", "chart")})
        sys.exit()
    p = pd.read_parquet(PROJ); rule = sys.argv[2]; d["h_p"], d["a_p"] = p[f"h_{rule}"].to_numpy(), p[f"a_{rule}"].to_numpy()
    if sys.argv[1] == "tune":
        for lt, lam in ((lt, lam) for lt in (1, 3, 8, 20) for lam in (1, 3, 8, 20, 1e6)):
            q = d.merge(build(d, float(lam), float(lt), range(2008, 2015)), on="game_id")
            print("team", lt, "qb", lam, "spread", round((q.imp_sp - q.spread_line).abs().mean(), 4), "total", round((q.imp_tot - q.total_line).abs().mean(), 4), flush=True)
    else:
        build(d, float(sys.argv[3]), float(sys.argv[4]), [*range(2004, 2025), 2026]).to_parquet(OUTF, index=False)
