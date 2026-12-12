"""fedlp's barrier (ipm.hpp) with crossover reaches the simplex's optimum."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from fedhpc.mip.lp import LpRelaxation
from fedhpc.mip.problem import MipProblem


def _random_lp(seed, m=40, n=150):
    rng = np.random.default_rng(seed)
    A = sp.random(m, n, density=0.12, random_state=seed, format="csr")
    x0 = rng.random(n)
    act = A @ x0
    lo = act - rng.random(m)
    hi = np.where(rng.random(m) > 0.4, act + rng.random(m), np.inf)
    eq = rng.random(m) < 0.2
    lo[eq] = hi[eq] = act[eq]
    ub = np.where(rng.random(n) > 0.2, 1.0 + rng.random(n), np.inf)
    c = rng.normal(size=n)
    c[~np.isfinite(ub)] = np.abs(c[~np.isfinite(ub)])   # bounded below
    return MipProblem(A, lo, hi, np.zeros(n), ub, c, np.zeros(n, bool))


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("fix_face", [True, False])
@pytest.mark.parametrize("chol", [1, 2])   # profile (RCM) / supernodal (AMD) normal-equations factor
def test_barrier_matches_simplex(seed, fix_face, chol):
    P = _random_lp(seed)
    a = LpRelaxation(P, {"threads": 1}, network=False)
    sa = a.lp.solve()
    b = LpRelaxation(P, {"threads": 1, "crossover_fix_face": fix_face, "ipm_chol": chol}, network=False)
    sb = b.lp.barrier(60.0)
    info = b.lp.ipm_info()
    assert sa == 0
    assert info["supernodal"] == (chol == 2)
    if info["status"] == 2:   # refused: nothing to compare
        return
    assert sb == 0, info
    assert abs(a.objective - b.objective) <= 1e-6 * (1 + abs(a.objective))
    x = b.x()
    act = P.A @ x
    assert np.all(act >= P.row_lo - 1e-6) and np.all(act <= P.row_hi + 1e-6)
    assert np.all(x >= P.lb - 1e-7) and np.all(x <= P.ub + 1e-7)


@pytest.mark.parametrize("seed", range(3))
def test_barrier_wide_fronts(seed):
    """Dense rows make one wide front: the supernodal factor's packed SYRK
    runs over several 32-column blocks and 256-wide k-chunks."""
    rng = np.random.default_rng(seed)
    m, n = 320, 700
    A = sp.random(m, n, density=0.25, random_state=seed, format="csr")
    x0 = rng.random(n)
    act = A @ x0
    lo, hi = act - rng.random(m), act + rng.random(m)
    eq = rng.random(m) < 0.3
    lo[eq] = hi[eq] = act[eq]
    c = rng.normal(size=n)
    P = MipProblem(A, lo, hi, np.zeros(n), np.full(n, 2.0), c, np.zeros(n, bool))
    a = LpRelaxation(P, {"threads": 1}, network=False)
    assert a.lp.solve() == 0
    for chol in (1, 2):
        b = LpRelaxation(P, {"threads": 1, "ipm_chol": chol}, network=False)
        sb = b.lp.barrier(60.0)
        info = b.lp.ipm_info()
        assert info["status"] == 0 and sb == 0, info
        assert abs(a.objective - b.objective) <= 1e-6 * (1 + abs(a.objective))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_barrier_iterative_kkt(seed):
    """Normal equations by preconditioned CG (diagonal, then a max-volume
    basis preconditioner), forced on: the same optimum as the simplex."""
    rng = np.random.default_rng(seed)
    m, n = 120, 300
    A = sp.random(m, n, density=0.05, random_state=seed, format="csr")
    x0 = rng.random(n)
    act = A @ x0
    lo, hi = act - rng.random(m), act + rng.random(m)
    eq = rng.random(m) < 0.4
    lo[eq] = hi[eq] = act[eq]
    c = rng.normal(size=n)
    P = MipProblem(A, lo, hi, np.zeros(n), np.full(n, 2.0), c, np.zeros(n, bool))
    a = LpRelaxation(P, {"threads": 1}, network=False)
    assert a.lp.solve() == 0
    b = LpRelaxation(P, {"threads": 1, "ipm_iterative": 2}, network=False)
    sb = b.lp.barrier(60.0)
    info = b.lp.ipm_info()
    assert info["iterative"] and info["cg_iterations"] > 0, info
    assert sb == 0, info
    assert abs(a.objective - b.objective) <= 1e-6 * (1 + abs(a.objective))
