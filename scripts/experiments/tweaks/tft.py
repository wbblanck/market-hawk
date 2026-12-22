"""Small Temporal Fusion Transformer for one game ahead (research only).

Own compact PyTorch version of the blocks in Lim et al. 2021 (arXiv:1912.09363): gated residual networks, variable selection,
LSTM encoder started from the static context, static enrichment, attention over the past, gated skips, quantile loss
(0.1/0.5/0.9; the 0.5 output is the prediction). Input per game: each team's last SEQ games (only games whose label time is
before this game's T) and the game's own pre-game features as the static/known part. One encoder is shared by both teams.
Refit once per season on seasons < S; the epoch count is chosen by early stopping on season S-1 (last available), and
that early-stopped model is refit on all seasons < S for the same number of epochs. Seeds are averaged.

    python tft.py tune                     # settings on 2008-2014 only
    python tft.py run <hidden> <dropout>   # 2015-2024 + 2026 -> data/processed/tft_preds.parquet
"""
import copy, sys, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tw import *
import torch
from torch import nn
from nfl_market.data.games import franchise

SEQ, QS = 16, (0.1, 0.5, 0.9)
PAST = ["pf", "pa", "off_epa", "def_epa", "off_pass", "def_pass", "off_rush", "def_rush", "off_succ", "def_succ",
        "home", "opp_elo", "rest", "weeks_ago", "same_season"]

def data(d=None, w=None):
    """Arrays for the network. ``d``: game table (default the cached backtest table); ``w``: forecast weather by game_id for the latest season."""
    if d is None:
        d = pd.read_parquet(ROOT / "data/processed/tweak_table_oa.parquet")
        w = pd.read_parquet(ROOT / "data/processed/wx_2026_fc.parquet").set_index("game_id")
    d = d.copy()
    feats = XGB_FEATS + [c for c in d.columns if c.startswith(("oa_", "mkt_", "qbm_"))]
    X = d[feats].astype(float).copy()
    Xt = X.copy(); m = (d.season == d.season.max()).to_numpy()
    Xt.loc[m, w.columns] = w.reindex(d.game_id[m]).to_numpy()        # test rows of the latest season: forecast weather
    d["hf"], d["af"] = franchise(d.home_team).astype(str), franchise(d.away_team).astype(str)
    p = pd.read_parquet(ROOT / "data/raw/nflverse_ext/team_game_epa.parquet")
    p["fr"] = franchise(p.team).astype(str); p = p.set_index(["game_id", "fr"])
    r = lambda a, b: a / b.clip(lower=1)
    q = pd.DataFrame({f"{n}_{v}": r(p[f"{c}_{k}"], p[f"{b}_{k}"]) for k, n in (("off", "off"), ("def", "def")) for v, c, b in
                      (("epa", "epa", "plays"), ("pass", "pass_epa", "pass_plays"), ("rush", "rush_epa", "rush_plays"), ("succ", "succ", "plays"))})
    T = pd.to_datetime(d["T"], utc=True).astype("int64").to_numpy(); lab = pd.to_datetime(d.label_available_at_utc, utc=True)
    assert d["T"].dtype == d.label_available_at_utc.dtype
    lab = lab.astype("int64").to_numpy(); tidx = (d.season * 20 + d.week).to_numpy()
    long = []
    for s, o in (("home", "away"), ("away", "home")):
        fr = d["hf" if s == "home" else "af"]
        z = pd.DataFrame({"row": np.arange(len(d)), "fr": fr, "pf": d[f"{s}_score"], "pa": d[f"{o}_score"], "home": float(s == "home"),
                          "opp_elo": d[f"{o}_elo"], "rest": d[f"{s}_rest"]})
        long.append(pd.concat([z, q.reindex(pd.MultiIndex.from_arrays([d.game_id, fr])).reset_index(drop=True)], axis=1))
    long = pd.concat(long).sort_values(["fr", "row"])
    base = PAST[:-2]
    seq = np.full((len(d), 2, SEQ, len(PAST)), np.nan, np.float32); mask = np.zeros((len(d), 2, SEQ), bool)
    for fr, z in long.groupby("fr"):
        rows, v = z.row.to_numpy(), z[base].to_numpy(float); L = lab[rows]
        assert (np.diff(L) >= 0).all()
        for r_, h in zip(rows, z.home.to_numpy()):
            k = int(np.searchsorted(L, T[r_], side="left")); j = max(0, k - SEQ); n = k - j
            if n == 0:
                continue
            i = 0 if h else 1; src = rows[j:k]
            assert (lab[src] < T[r_]).all() and r_ not in src
            seq[r_, i, SEQ - n:, :len(base)] = v[j:k]
            seq[r_, i, SEQ - n:, -2] = tidx[r_] - tidx[src]; seq[r_, i, SEQ - n:, -1] = d.season.to_numpy()[src] == d.season.to_numpy()[r_]
            mask[r_, i, SEQ - n:] = True
    return d, X.to_numpy(np.float32), Xt.to_numpy(np.float32), seq, mask

class GRN(nn.Module):
    def __init__(s, i, h, o=None, drop=0.1, ctx=0):
        super().__init__(); o = o or h
        s.a, s.c, s.b = nn.Linear(i, h), (nn.Linear(ctx, h, bias=False) if ctx else None), nn.Linear(h, h)
        s.d, s.g, s.n, s.skip = nn.Dropout(drop), nn.Linear(h, 2 * o), nn.LayerNorm(o), (nn.Linear(i, o) if i != o else nn.Identity())
    def forward(s, x, c=None):
        z = s.a(x) + (s.c(c) if c is not None else 0)
        return s.n(s.skip(x) + nn.functional.glu(s.g(s.d(s.b(nn.functional.elu(z))))))

class VSN(nn.Module):
    """Variable selection: per-variable embedding, softmax weights from a GRN."""
    def __init__(s, k, h, drop, ctx=0):
        super().__init__(); s.w, s.b = nn.Parameter(torch.randn(k, h) * .1), nn.Parameter(torch.zeros(k, h))
        s.sel, s.out = GRN(k * h, h, k, drop, ctx), GRN(h, h, h, drop)
    def forward(s, x, c=None):
        e = x.unsqueeze(-1) * s.w + s.b
        return (s.out(e) * torch.softmax(s.sel(e.flatten(-2), c), -1).unsqueeze(-1)).sum(-2)

class TFT(nn.Module):
    def __init__(s, ns, np_, h, drop):
        super().__init__(); s.stat = VSN(ns, h, drop); s.cs, s.ch, s.cc, s.ce = (GRN(h, h, h, drop) for _ in range(4))
        s.past = VSN(np_, h, drop, h); s.lstm = nn.LSTM(h, h, batch_first=True); s.g1, s.n1 = nn.Linear(h, 2 * h), nn.LayerNorm(h)
        s.enr = GRN(h, h, h, drop, h); s.att = nn.MultiheadAttention(h, 2, drop, batch_first=True)
        s.g2, s.n2, s.ff = nn.Linear(h, 2 * h), nn.LayerNorm(h), GRN(h, h, h, drop)
        s.head = nn.Sequential(GRN(3 * h, h, h, drop), nn.Linear(h, 2 * len(QS)))
    def team(s, x, m, st):
        L = x.shape[1]; cs = s.cs(st).unsqueeze(1).expand(-1, L, -1)
        e = s.past(x, cs); o, _ = s.lstm(e, (s.ch(st)[None], s.cc(st)[None]))
        o = s.n1(e + nn.functional.glu(s.g1(o))); z = s.enr(o, s.ce(st).unsqueeze(1).expand(-1, L, -1))
        pad = ~m; pad = pad & ~pad.all(1, keepdim=True)
        a, _ = s.att(z[:, -1:], z, z, key_padding_mask=pad)
        return s.ff(s.n2(z[:, -1] + nn.functional.glu(s.g2(a[:, 0]))))
    def forward(s, st, x, m):
        c = s.stat(st)
        return s.head(torch.cat([c, s.team(x[:, 0], m[:, 0], c), s.team(x[:, 1], m[:, 1], c)], -1)).view(-1, 2, len(QS))

def loss_fn(p, y):
    e = y.unsqueeze(-1) - p; q = torch.tensor(QS)
    return torch.maximum(q * e, (q - 1) * e).mean()

G = None
def init(g=None):
    global G
    torch.set_num_threads(1); G = g if g is not None else data()

def job(a):
    S, h, drop, seed = a
    d, X, Xt, seq, mask = G
    Y = d[["margin", "total"]].to_numpy(np.float32); sea = d.season.to_numpy(); prior = sorted(set(sea[sea < S])); V = prior[-1]
    def prep(tr):
        def sc(z, ref):
            mu, sd = np.nanmean(ref, 0), np.nanstd(ref, 0) + 1e-6
            return torch.tensor(np.clip(np.nan_to_num((z - mu) / sd), -6, 6))
        fs = lambda z: sc(z, X[tr])
        return fs(X), fs(Xt), sc(seq, seq[tr].reshape(-1, seq.shape[-1])), torch.tensor(mask), Y[tr].mean(0), Y[tr].std(0)
    def train(tr, epochs, va=None):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        A, B, Q, M, mu, sd = prep(tr); y = torch.tensor((Y - mu) / sd)
        net = TFT(X.shape[1], seq.shape[-1], h, drop); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
        best, bad = (9e9, 0), 0
        for ep in range(1, epochs + 1):
            net.train(); ix = rng.permutation(tr)
            for b in np.array_split(ix, max(1, len(ix) // 128)):
                opt.zero_grad(); l = loss_fn(net(A[b], Q[b], M[b]), y[b]); l.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            if va is not None:
                net.eval()
                with torch.no_grad():
                    v = float(loss_fn(net(A[va], Q[va], M[va]), y[va]))
                if v < best[0] - 1e-5: best, bad = (v, ep), 0
                else:
                    bad += 1
                    if bad >= 5: break
        return best[1], net, B, Q, M, mu, sd
    ok = np.flatnonzero((sea >= 2004) & (sea < V)); va = np.flatnonzero(sea == V)
    ep = train(ok, 40, va)[0]
    _, net, B, Q, M, mu, sd = train(np.flatnonzero((sea >= 2004) & (sea < S)), ep)
    te = np.flatnonzero(sea == S); net.eval()
    with torch.no_grad():
        p = net(B[te], Q[te], M[te])[:, :, 1].numpy() * sd + mu
    return a, ep, te, p

def pool(jobs, g=None):
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn"), initializer=init, initargs=(g,)) as ex:
        for r in ex.map(job, jobs): yield r

if __name__ == "__main__":
    t0 = time.time()
    if sys.argv[1] == "time":
        init(); print("data", time.time() - t0); r = job((2010, 8, .1, 0)); print(r[1], time.time() - t0)
        e = np.abs(r[3] - G[0][["margin", "total"]].to_numpy()[r[2]]).mean(0); print(e)
    elif sys.argv[1] == "tune":
        d = pd.read_parquet(ROOT / "data/processed/tweak_table_oa.parquet"); y = d[["margin", "total"]].to_numpy()
        cfgs = [(h, dr) for h in (8, 16) for dr in (.1, .3)]; T = range(2008, 2015); acc = {}
        for (S, h, dr, sd_), ep, te, p in pool([(S, h, dr, k) for S in T for h, dr in cfgs for k in range(2)]):
            acc.setdefault((h, dr), {}).setdefault(S, []).append((te, p, ep))
        for c, a in acc.items():
            e = np.concatenate([np.abs(np.mean([q[1] for q in v], 0) - y[v[0][0]]) for v in a.values()]).mean(0)
            print(c, e.round(4), round(float(e.sum()), 4), "epochs", [q[2] for v in a.values() for q in v], flush=True)
    else:
        h, dr = int(sys.argv[2]), float(sys.argv[3]); d = pd.read_parquet(ROOT / "data/processed/tweak_table_oa.parquet")
        acc = np.zeros((len(d), 2)); n = np.zeros(len(d))
        SS = [int(x) for x in sys.argv[4:]] or [*range(2015, 2025), 2026]      # optional: only these seasons
        for (S, *_), ep, te, p in pool([(S, h, dr, k) for S in SS for k in range(5)]):
            acc[te] += p; n[te] += 1; print(S, ep, f"{time.time()-t0:.0f}s", flush=True)
        n[n == 0] = np.nan
        out, OUT = pd.DataFrame({"game_id": d.game_id, "tft__margin": acc[:, 0] / n, "tft__total": acc[:, 1] / n}), ROOT / "data/processed/tft_preds.parquet"
        if sys.argv[4:]:
            out = out.where(d.season.isin(SS), pd.read_parquet(OUT))
        out.to_parquet(OUT, index=False)
    print(f"{time.time()-t0:.0f}s")
