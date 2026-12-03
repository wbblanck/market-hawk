"""Analysis D (signed events): do identifiable personnel changes shift a team's rating, and does drift remain after?

Mean-shift version of the event model. Before each game the team's offence state moves by
``gamma_qb * dq`` (dq = new starter's QB quality minus the previous game's starter, EPA per dropback, as-of the game),
and by ``-gamma_off * sd_off`` / ``+gamma_def * sd_def`` for the signed change in the number of offensive / defensive
players on the injury report as Out or Doubtful (``count``) or in their prior snap-share (``snap``; snap counts come
from Pro-Football-Reference, attribution only). All other parameters are re-estimated jointly.

    python scripts/experiments/form/events_signed.py   # -> docs/results/experiments/form_events_signed.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import events as ev_mod  # noqa: E402
from formlib import OUTDIR  # noqa: E402
from ratings import KalmanFit, Obs  # noqa: E402

G_NAMES = ["gamma_qb", "gamma_inj_off", "gamma_inj_def"]


def shifts(ev, g, spec):
    off = ev["sd_off"] if spec == "count" else ev["sw_off"] / 1.0
    de = ev["sd_def"] if spec == "count" else ev["sw_def"] / 1.0
    scale = 0.01 if spec == "count" else 0.01       # EPA per dropback / carry per extra starter out (initial scale)
    so = g[0] * ev["dq"] - g[1] * off * scale
    sd = g[2] * de * scale
    return so, sd


def fit(kf, ev, upto, spec, active, base_x, fix_q0=False, z0=None):
    k = int(active.sum())

    def unpack(z):
        g = np.zeros(3)
        g[active] = z[9:9 + k]
        return z[:9], g

    def f(z):
        x, g = unpack(z)
        so, sd = shifts(ev, g, spec)
        return kf.nll(x, upto, fixq0=fix_q0, shift_o=so, shift_d=sd)

    start = np.concatenate([base_x, np.zeros(k)]) if z0 is None else z0
    bounds = [(-12, 0)] * 5 + [(-4, 5)] * 2 + [(-6, 0)] * 2 + [(-20, 20)] * k
    r = minimize(f, start, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300})
    return r, unpack(r.x)


def main():
    obs = Obs(seasons=list(range(2011, 2025)))
    ev = ev_mod.build(obs.g, obs.teams, with_snaps=True)
    out = {}
    for upto in (2017, 2024):
        out[str(upto)] = {}
        for comp in ("pass", "rush"):
            kf = KalmanFit(obs, comp)
            r0 = kf.fit(upto)
            r0q = kf.fit(upto, fixq0=True, x0=r0.x)
            res = {"base": {"nll": float(r0.fun), "lr_drift": float(2 * (r0q.fun - r0.fun)),
                            "qo": float(np.exp(r0.x[0])), "qd": float(np.exp(r0.x[1]))}}
            for spec in ("count", "snap"):
                allm = np.ones(3, bool)
                r, (x, g) = fit(kf, ev, upto, spec, allm, r0.x)
                rq, (xq, gq) = fit(kf, ev, upto, spec, allm, r0.x, fix_q0=True, z0=r.x)
                d = {"nll": float(r.fun), "lr_vs_base": float(2 * (r0.fun - r.fun)),
                     "p_vs_base": float(chi2.sf(max(2 * (r0.fun - r.fun), 0), 3)),
                     "gamma": dict(zip(G_NAMES, map(float, g))), "qo": float(np.exp(x[0])), "qd": float(np.exp(x[1])),
                     "lr_drift_given_events": float(2 * (rq.fun - r.fun)),
                     "p_drift_given_events": float(0.5 * chi2.sf(max(2 * (rq.fun - r.fun), 0), 2)), "profile": {}}
                # profile-likelihood 95% interval and drop-one LR per gamma (others re-estimated)
                for i, name in enumerate(G_NAMES):
                    grid = np.linspace(g[i] - 1.5 * abs(g[i]) - 0.5, g[i] + 1.5 * abs(g[i]) + 0.5, 121)
                    vals = []
                    for v in grid:
                        def f(z, v=v, i=i):
                            gg = np.array(g)
                            gg[[j for j in range(3) if j != i]] = z[9:]
                            gg[i] = v
                            so, sd = shifts(ev, gg, spec)
                            return kf.nll(z[:9], upto, shift_o=so, shift_d=sd)
                        others = [j for j in range(3) if j != i]
                        z0 = np.concatenate([x, g[others]])
                        vals.append(f(z0))   # base params fixed at joint MLE (conservative profile)
                    vals = np.array(vals)
                    ok = grid[vals - r.fun < 1.92]
                    d["profile"][name] = {"ci": [float(ok.min()), float(ok.max())] if len(ok) else None,
                                          "lr_zero": float(2 * (np.interp(0.0, grid, vals) - r.fun))}
                res[spec] = d
                print(upto, comp, spec, "LR", round(d["lr_vs_base"], 1), {k: round(v, 3) for k, v in d["gamma"].items()},
                      "drift|events LR", round(d["lr_drift_given_events"], 1), flush=True)
            out[str(upto)][comp] = res
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "form_events_signed.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
