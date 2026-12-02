"""Tests for the recent-form study code (scripts/experiments/form): pure arithmetic and a future-perturbation check."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("statsmodels")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "form"))

import reliability_drift as R  # noqa: E402
from market_tests import ols_cluster  # noqa: E402
from ratings import N_TEAMS, KalmanFit, _kf  # noqa: E402


def test_gain_stats_limits():
    K, hl, neff = R.gain_stats(0.0, 1.0)
    assert K == 0.0 and hl == float("inf")
    K, hl, neff = R.gain_stats(1.0, 1.0)
    assert 0 < K < 1 and np.isclose(hl, np.log(0.5) / np.log(1 - K))
    # steady-state gain of a local-level model: K = P/(P+r) with P = (q2 + sqrt(q4 + 4 q2 r)) / 2
    q, s = 0.3, 1.0
    P = (q ** 2 + np.sqrt(q ** 4 + 4 * q ** 2 * s ** 2)) / 2
    assert np.isclose(R.gain_stats(q, s)[0], P / (P + s ** 2))


def test_local_level_recovers_drift():
    rng = np.random.default_rng(1)
    S, T, tau, q, sig = 800, 17, 0.4, 0.15, 0.6
    mu = tau * rng.standard_normal(S)[:, None] + np.cumsum(np.hstack([np.zeros((S, 1)), q * rng.standard_normal((S, T - 1))]), 1)
    Y = mu + sig * rng.standard_normal((S, T))
    W = np.ones_like(Y)
    r = R.fit_family(Y - Y.mean(), W, 1.0)
    t_hat, q_hat, s_hat = np.exp(r.x)
    assert abs(q_hat - q) < 0.04 and abs(s_hat - sig) < 0.05 and abs(t_hat - tau) < 0.06
    r0 = R.fit_family(Y - Y.mean(), W, 1.0, fix_q0=True, start=r.x)
    assert r0.fun > r.fun + 10          # drift is detected


def test_ols_cluster_matches_plain_ols_coefficients():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(400)
    y = 0.5 + 2 * x + rng.standard_normal(400)
    b, se = ols_cluster(y, x, np.repeat(np.arange(40), 10))
    assert np.allclose(b, np.polyfit(x, y, 1)[::-1], atol=1e-8) and (se > 0).all()


def _schedule(n_seasons=3, weeks=12, seed=3):
    rng = np.random.default_rng(seed)
    hi, ai, season, rank = [], [], [], []
    rk = 0
    for s in range(n_seasons):
        for w in range(weeks):
            perm = rng.permutation(N_TEAMS)
            for k in range(0, N_TEAMS, 2):
                hi.append(perm[k]); ai.append(perm[k + 1]); season.append(2011 + s); rank.append(rk)
            rk += 1
    return (np.array(hi, np.int64), np.array(ai, np.int64), np.array(season, np.int64), np.array(rank, np.int64))


def test_kalman_snapshots_ignore_the_future():
    hi, ai, season, rank = _schedule()
    n = len(hi)
    rng = np.random.default_rng(4)
    yh, ya = 0.1 * rng.standard_normal(n), 0.1 * rng.standard_normal(n)
    w = np.full(n, 40.0)
    hs = np.ones(n)
    z2 = np.zeros((n, 2))
    params = np.array([0.02, 0.02, 0.2, 0.05, 0.05, 0.6, 0.6, 0.1, 0.1])
    nr = int(rank.max()) + 1

    def run(yh_, ya_):
        snap = np.full((nr, 2 * N_TEAMS + 2), np.nan)
        _kf(hi, ai, hs, yh_, w, ya_, w, season, rank, params, z2, z2, z2, z2, z2, np.zeros(0, np.int64), 40.0, 0.0,
            snap, False, np.zeros((0, 2 * N_TEAMS + 2)))
        return snap

    base = run(yh, ya)
    cut = nr // 2
    later = rank >= cut
    yh2, ya2 = yh.copy(), ya.copy()
    yh2[later] += 5.0                      # wreck every game from the cut week on
    ya2[later] -= 5.0
    pert = run(yh2, ya2)
    assert np.allclose(base[:cut + 1], pert[:cut + 1])       # state before week `cut` never saw those games
    assert not np.allclose(base[cut + 3], pert[cut + 3])


def test_kalman_zero_drift_still_updates_ratings():
    hi, ai, season, rank = _schedule(n_seasons=1, weeks=10)
    n = len(hi)
    truth = np.random.default_rng(5).standard_normal(N_TEAMS) * 0.1
    rng = np.random.default_rng(6)
    yh = truth[hi] + 0.05 * rng.standard_normal(n)
    ya = truth[ai] + 0.05 * rng.standard_normal(n)
    w = np.full(n, 40.0)
    z2 = np.zeros((n, 2))
    params = np.array([0.0, 0.0, 0.05, 0.05, 0.05, 0.6, 0.6, 0.2, 0.2])
    nr = int(rank.max()) + 1
    snap = np.full((nr, 2 * N_TEAMS + 2), np.nan)
    _kf(hi, ai, np.zeros(n), yh, w, ya, w, season, rank, params, z2, z2, z2, z2, z2, np.zeros(0, np.int64), 40.0, 0.0, snap, True,
        np.zeros((0, 2 * N_TEAMS + 2)))
    est = snap[nr - 1, :N_TEAMS]
    assert np.corrcoef(est, truth)[0, 1] > 0.8
