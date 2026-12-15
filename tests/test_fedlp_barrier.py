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


@pytest.mark.parametrize("chol", [0, 1, 2])
def test_iterative_singletons_and_empty_column(chol):
    """Forced CG bypasses both symbolic orderings. Include signed, non-unit
    singleton columns and an empty bounded column with a nonzero cost."""
    A = sp.csr_matrix([[2., -3., 0., 0.], [1., 0., 4., 0.]])
    b = np.array([1., 3.])
    P = MipProblem(A, b, b, np.zeros(4), np.ones(4), np.array([1., 1., 1., -1.]), np.zeros(4, bool))
    lp = LpRelaxation(P, {"threads": 1, "ipm_iterative": 2, "ipm_chol": chol}, network=False)
    assert lp.lp.barrier(10) == 0
    info = lp.lp.ipm_info()
    assert info["iterative"] and info["cg_iterations"] > 0
    assert info["profile"] == 0
    np.testing.assert_allclose(lp.x(), [0.5, 0., 0.625, 1.], atol=1e-7)


def test_crossover_flat_face_and_stats_reset():
    """Both bounds are eligible for a zero-cost variable. Crossover must
    preserve feasibility and a later timeout must not report stale pushes."""
    rng = np.random.default_rng(5)
    m, n = 8, 40
    A = sp.csr_matrix(rng.integers(0, 3, (m, n)).astype(float))
    b = A @ rng.random(n)
    P = MipProblem(A, b, b, np.zeros(n), np.ones(n), np.zeros(n), np.zeros(n, bool))
    lp = LpRelaxation(P, {"threads": 1}, network=False)
    assert lp.lp.barrier(10) == 0
    info = lp.lp.ipm_info()
    assert info["push_ok"] and info["reverse_pushes"] > 0
    assert 0 < info["push_seconds"] <= info["crossover_seconds"]
    x = lp.x()
    np.testing.assert_allclose(A @ x, b, rtol=0, atol=1e-7)
    assert np.all((x >= -1e-7) & (x <= 1 + 1e-7))
    assert lp.lp.barrier(0.0) == 3
    info = lp.lp.ipm_info()
    assert not info["push_ok"] and info["reverse_pushes"] == 0
    assert info["push_seconds"] == info["crossover_seconds"] == 0
    assert lp.lp.solve() == 0


def test_kkt_batched_exchanges():
    """The path block drives CG past the diagonal preconditioner. The
    other rows each have two competing columns and an analytic optimum."""
    m, k = 100_000, 220
    path = sp.diags([1., -1.], [0, -1], shape=(k, k))
    eye = sp.eye(m - k)
    A = sp.block_diag((path, sp.hstack([eye, 3 * eye])), format="csr")
    n = A.shape[1]
    x0 = np.random.default_rng(1).random(n)
    b = A @ x0
    P = MipProblem(A, b, b, np.zeros(n), np.ones(n), np.ones(n), np.zeros(n, bool))
    lp = LpRelaxation(P, {"threads": 1, "ipm_iterative": 2}, network=False)
    assert lp.lp.barrier(30) == 0
    info = lp.lp.ipm_info()
    assert info["basis_swaps"] > 64
    assert 0 < info["basis_factors"] < info["basis_swaps"]
    # For x + 3y = b with unit costs, maximize y.
    y = np.minimum(1., b[k:] / 3)
    expected = x0[:k].sum() + (b[k:] - 2 * y).sum()
    assert lp.objective == pytest.approx(expected, abs=1e-5)
    np.testing.assert_allclose(A @ lp.x(), b, atol=1e-7, rtol=0)


@pytest.mark.parametrize("width", [7, 9])
def test_crossover_large_flat_face(width):
    """Repeated blocks force many pivots and multiple refactorizations."""
    m = 50_000
    rng = np.random.default_rng(13)
    block = rng.normal(size=(4, width))
    A = sp.kron(sp.eye(m // 4), block, format="csr")
    n = A.shape[1]
    b = A @ rng.random(n)
    P = MipProblem(A, b, b, np.zeros(n), np.ones(n), np.zeros(n), np.zeros(n, bool))
    lp = LpRelaxation(P, {"threads": 1}, network=False)
    assert lp.lp.barrier(30) == 0
    info = lp.lp.ipm_info()
    assert info["push_ok"] and info["primal_push_pivots"] > 4096
    if n <= 2 * m:
        assert info["eta_pivots"] > 4096
        assert 0 < info["push_refactors"] < info["eta_pivots"] // 1000
    else:
        # More superbasics than rows use model order and standard LU updates.
        assert info["eta_pivots"] == 0
    x = lp.x()
    assert np.all((x >= -1e-7) & (x <= 1 + 1e-7))
    np.testing.assert_allclose(A @ x, b, atol=1e-7, rtol=0)
