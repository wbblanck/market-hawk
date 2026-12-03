"""Analysis D: which identifiable events explain swings in form? (Kalman model with event-specific jump variance)

    python scripts/experiments/form/events_fit.py        # -> docs/results/experiments/form_events.json

Per component (pass, rush) the joint offence/defence state-space of ratings.py gets extra process variance on the
games where an event occurs (QB change; changes in offensive / defensive starters on the injury report) and extra
observation noise on transient schedule games (short week, after a bye, away after away). Parameters are fit by
maximum likelihood on seasons <= 2017 (pre-registered) and again on seasons <= 2024 (robustness); likelihood-ratio
tests compare against the event-free model, against each event dropped, and against the event model with the
baseline drift forced to zero.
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

EVENTS = ["qb", "inj_off", "inj_def", "short", "postbye", "away2"]


def arrays(ev, th, snap=False):
    """Extra variance arrays from event params th (len 6: J_qb, J_off, J_def, k_short, k_bye, k_away; sd scale)."""
    jq, jo, jd, ks, kb, ka = th
    off = ev["w_off"] / 50.0 if snap else ev["d_off"]
    de = ev["w_def"] / 50.0 if snap else ev["d_def"]
    extra_o = jq ** 2 * ev["qb"] + jo ** 2 * off
    extra_d = jd ** 2 * de
    extra_r = ks ** 2 * ev["short"] + kb ** 2 * ev["postbye"] + ka ** 2 * ev["away2"]
    return extra_o, extra_d, extra_r


def fit_events(kf: KalmanFit, ev, upto, base_x, active, fix_q0=False, snap=False, x_start=None):
    """Fit base (9) + event (6) parameters; ``active`` is a boolean mask over EVENTS (False = forced to 0)."""
    sd = np.nanstd(np.concatenate([kf.yh, kf.ya]))
    nb = 9

    def unpack(z):
        th = np.zeros(6)
        th[active] = np.exp(z[nb:nb + int(active.sum())])
        return z[:nb], th

    def f(z):
        x, th = unpack(z)
        eo, ed, er = arrays(ev, th, snap)
        return kf.nll(x, upto, fixq0=fix_q0, extra_o=eo, extra_d=ed, extra_r=er)

    z0 = np.concatenate([base_x if x_start is None else x_start[:nb], np.full(int(active.sum()), np.log(sd * 0.1))]) \
        if x_start is None or len(x_start) < nb + int(active.sum()) else x_start
    bounds = [(-12, 0)] * 5 + [(-4, 5)] * 2 + [(-6, 0)] * 2 + [(-12, 0)] * int(active.sum())
    r = minimize(f, z0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300})
    x, th = unpack(r.x)
    return r, x, th


def main():
    obs = Obs(seasons=list(range(2011, 2025)))
    ev = ev_mod.build(obs.g, obs.teams, with_snaps=True)
    out = {}
    for upto in (2017, 2024):
        out[str(upto)] = {}
        for comp in ("pass", "rush"):
            kf = KalmanFit(obs, comp)
            r0 = kf.fit(upto)
            res = {"base": {"nll": float(r0.fun), "params": dict(zip(KalmanFit.PNAMES, map(float, KalmanFit.pack(r0.x))))}}
            allm = np.ones(6, bool)
            for tag, snap in (("count", False), ("snap", True)):
                r, x, th = fit_events(kf, ev, upto, r0.x, allm, snap=snap)
                p = KalmanFit.pack(x)
                pr = {"nll": float(r.fun), "lr_vs_base": float(2 * (r0.fun - r.fun)),
                      "p_vs_base": float(chi2.sf(max(2 * (r0.fun - r.fun), 0), 6)),
                      "event_sd": dict(zip(EVENTS, map(float, th))), "params": dict(zip(KalmanFit.PNAMES, map(float, p)))}
                # drop-one tests
                drop = {}
                for k, name in enumerate(EVENTS):
                    m = allm.copy()
                    m[k] = False
                    rr, _, _ = fit_events(kf, ev, upto, r0.x, m, snap=snap, x_start=np.delete(r.x, 9 + k))
                    lr = 2 * (rr.fun - r.fun)
                    drop[name] = {"lr": float(lr), "p": float(0.5 * chi2.sf(max(lr, 0), 1))}
                pr["drop_one"] = drop
                # baseline drift forced to zero, events kept
                rq, xq, thq = fit_events(kf, ev, upto, r0.x, allm, fix_q0=True, snap=snap, x_start=r.x)
                lrq = 2 * (rq.fun - r.fun)
                pr["drift_zero"] = {"lr": float(lrq), "p": float(0.5 * chi2.sf(max(lrq, 0), 1))}
                # variance accounting: mean injected state variance per team-game (offence / defence), baseline vs events
                eo, ed, er = arrays(ev, th, snap)
                sel = obs.g["season"].to_numpy() <= upto
                q_o, q_d = p[0] ** 2, p[1] ** 2
                pr["variance_share"] = {
                    "offence_baseline": float(q_o), "offence_events": float(eo[sel].mean()),
                    "defence_baseline": float(q_d), "defence_events": float(ed[sel].mean()),
                    "offence_event_share": float(eo[sel].mean() / (eo[sel].mean() + q_o)),
                    "defence_event_share": float(ed[sel].mean() / (ed[sel].mean() + q_d))}
                pr["event_rate"] = {"qb": float((ev["qb"][sel] > 0).mean()), "inj_off": float(ev["d_off"][sel].mean()),
                                    "inj_def": float(ev["d_def"][sel].mean())}
                res[tag] = pr
                print(upto, comp, tag, "LR", round(pr["lr_vs_base"], 1), {k: round(v, 3) for k, v in th.items()} if isinstance(th, dict) else
                      dict(zip(EVENTS, np.round(th, 3))), flush=True)
            out[str(upto)][comp] = res
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "form_events.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
