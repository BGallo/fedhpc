"""fedlp's barrier (ipm.hpp) with crossover reaches the simplex's optimum."""
from __future__ import annotations

import time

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
    assert sb == 0 and not info["fallback"], info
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


def _tall_lp(seed, m=400, n=60, eq_share=0.02, free=0):
    """More rows than columns, a few equalities and free columns, bounded."""
    rng = np.random.default_rng(seed)
    A = sp.random(m, n, density=0.1, random_state=seed, format="csr")
    x0 = rng.random(n)
    act = A @ x0
    lo, hi = act - rng.random(m), np.where(rng.random(m) > 0.5, act + rng.random(m), np.inf)
    eq = rng.random(m) < eq_share
    lo[eq] = hi[eq] = act[eq]
    lb, ub = np.zeros(n), np.where(rng.random(n) > 0.3, 2.0, np.inf)
    lb[:free], ub[:free] = -np.inf, np.inf
    # c = A'y + z, y on the finite sides, z >= 0 on the unboxed: bounded
    y = np.where(np.isfinite(hi), rng.normal(size=m), rng.random(m))
    z = np.where(np.isfinite(ub), rng.normal(size=n), rng.random(n))
    z[:free] = 0.0
    return MipProblem(A, lo, hi, lb, ub, A.T @ y + z, np.zeros(n, bool))


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("eq_share,free", [(0.0, 0), (0.03, 0), (0.03, 4), (0.1, 4)])
def test_barrier_tall_matches_simplex(seed, eq_share, free):
    """The columns x columns normal equations (inequality rows eliminated,
    equality rows by multiplier steps) converge by themselves: no simplex
    fallback, an interior point within tolerance, the simplex's optimum."""
    P = _tall_lp(seed, eq_share=eq_share, free=free)
    a = LpRelaxation(P, {"threads": 1}, network=False)
    assert a.lp.solve() == 0
    b = LpRelaxation(P, {"threads": 1, "ipm_tall": 2}, network=False)
    assert b.lp.barrier(60.0) == 0
    info = b.lp.ipm_info()
    assert info["tall"] and not info["fallback"], info
    assert info["pinf"] <= 1e-6 and info["dinf"] <= 1e-6, info
    assert abs(a.objective - b.objective) <= 1e-6 * (1 + abs(a.objective))
    x = b.x()
    act = P.A @ x
    assert np.all(act >= P.row_lo - 1e-6) and np.all(act <= P.row_hi + 1e-6)
    assert np.all(x >= P.lb - 1e-7) and np.all(x <= P.ub + 1e-7)


def test_tall_wide_front_same_on_any_thread_count():
    """A dense 700-column system: blocks of 256 in the Cholesky, its large
    updates on the pool. The iterates do not depend on the thread count."""
    rng = np.random.default_rng(0)
    m, n = 1500, 700
    A = sp.random(m, n, density=0.1, random_state=0, format="csr")
    x0 = rng.random(n)
    lo = A @ x0 - rng.random(m)
    P = MipProblem(A, lo, np.full(m, np.inf), np.zeros(n), np.full(n, 2.0), rng.normal(size=n), np.zeros(n, bool))
    got = []
    for threads in (1, 4):
        lp = LpRelaxation(P, {"threads": threads, "ipm_tall": 2}, network=False)
        assert lp.lp.barrier(60.0) == 0
        info = lp.lp.ipm_info()
        assert info["tall"] and not info["fallback"]
        got.append((info["iterations"], info["primal_obj"], info["dual_obj"], lp.objective))
    assert got[0] == got[1]
    s = LpRelaxation(P, {"threads": 1}, network=False)
    assert s.lp.solve() == 0
    assert abs(s.objective - got[0][3]) <= 1e-6 * (1 + abs(s.objective))


def test_simplex_probe_before_the_iterative_barrier():
    """A dense matrix rules the direct factors by rows out: before the CG
    barrier the simplex tries, and settles this LP; the caller's options
    survive it."""
    m, n = 3000, 60
    rng = np.random.default_rng(0)
    A = sp.csr_matrix(rng.random((m, n)))
    P = MipProblem(A, rng.random(m), np.full(m, np.inf), np.zeros(n), np.full(n, 10.0), 1.0 + rng.random(n), np.zeros(n, bool))
    want = LpRelaxation(P, {"threads": 1}, network=False)
    assert want.lp.solve() == 0
    lp = LpRelaxation(P, {"threads": 1, "ipm_tall": 0}, network=False)
    lp.lp.options.time_limit = 123.0
    assert lp.lp.barrier(30.0) == 0
    info = lp.lp.ipm_info()
    assert info["fallback"] and info["iterative"] and info["iterations"] == 0, info
    assert lp.lp.options.time_limit == 123.0
    assert abs(lp.objective - want.objective) <= 1e-6 * (1 + abs(want.objective))
    # the tall form needs neither
    lp = LpRelaxation(P, {"threads": 1}, network=False)
    assert lp.lp.barrier(30.0) == 0
    info = lp.lp.ipm_info()
    assert info["tall"] and not info["fallback"], info
    assert abs(lp.objective - want.objective) <= 1e-6 * (1 + abs(want.objective))


def _qap_lp(k, seed):
    """The Adams-Johnson LP of a random quadratic assignment problem: many
    dependent equalities, so the interior point's duals run far beyond the
    costs (1e7 against 100 on MIPLIB's qap10)."""
    rng = np.random.default_rng(seed)
    F, D = rng.integers(0, 6, (k, k)), rng.integers(1, 6, (k, k))
    y = {}
    for i in range(k):
        for p in range(k):
            for j in range(i + 1, k):
                for q in range(k):
                    if q != p:
                        y[i, p, j, q] = k * k + len(y)

    def Y(i, p, j, q):
        return y[i, p, j, q] if i < j else y[j, q, i, p]

    rows = []   # (columns, x column or None): sum = 1, or sum y = x
    for i in range(k):
        rows.append(([i * k + p for p in range(k)], None))
        rows.append(([p * k + i for p in range(k)], None))
        for p in range(k):
            for j in range(k):
                if j != i:
                    rows.append(([Y(i, p, j, q) for q in range(k) if q != p], i * k + p))
            for q in range(k):
                if q != p:
                    rows.append(([Y(i, p, j, q) for j in range(k) if j != i], i * k + p))
    n = k * k + len(y)
    A = sp.lil_matrix((len(rows), n))
    b = np.zeros(len(rows))
    for r, (cols, x) in enumerate(rows):
        A[r, cols] = 1.0
        if x is None:
            b[r] = 1.0
        else:
            A[r, x] = -1.0
    c = np.zeros(n)
    for (i, p, j, q), t in y.items():
        c[t] = F[i, j] * D[p, q] + F[j, i] * D[q, p]
    return MipProblem(A.tocsr(), b, b, np.zeros(n), np.full(n, np.inf), c, np.zeros(n, bool))


@pytest.mark.parametrize("seed", range(3))
def test_crossover_with_dependent_rows(seed):
    """The push's zero test is on the costs' scale, not the largest reduced
    cost's: the installed basis is (nearly) optimal. On the old scale seed 0
    left the simplex 904 pivots."""
    P = _qap_lp(7, seed)
    a = LpRelaxation(P, {"threads": 1}, network=False)
    assert a.lp.solve() == 0
    b = LpRelaxation(P, {"threads": 1}, network=False)
    assert b.lp.barrier(60.0) == 0
    info = b.lp.ipm_info()
    assert not info["fallback"] and info["push_ok"], info
    assert abs(a.objective - b.objective) <= 1e-6 * (1 + abs(a.objective))
    assert info["face_pivots"] <= 50, info


def test_tall_duplicated_equalities():
    """Repeated equality rows: K at the smallest delta is too ill-conditioned
    where they are many; the barrier raises it and still converges."""
    P = _tall_lp(1, eq_share=0.03)
    eq = np.flatnonzero(P.row_lo == P.row_hi)
    r = np.r_[np.arange(P.m), np.repeat(eq, 40)]
    Q = MipProblem(P.A[r], P.row_lo[r], P.row_hi[r], P.lb, P.ub, P.c, np.zeros(P.n, bool))
    a = LpRelaxation(P, {"threads": 1}, network=False)
    assert a.lp.solve() == 0
    b = LpRelaxation(Q, {"threads": 1, "ipm_tall": 2}, network=False)
    assert b.lp.barrier(60.0) == 0
    info = b.lp.ipm_info()
    assert info["tall"] and not info["fallback"], info
    assert abs(a.objective - b.objective) <= 1e-6 * (1 + abs(a.objective))


def test_crossover_stops_at_the_deadline():
    """A limit that falls inside the crossover returns the iteration limit
    at once, and the solver is still usable after it."""
    P = _qap_lp(8, 0)
    lp = LpRelaxation(P, {"threads": 1, "barrier_fallback": False}, network=False)
    assert lp.lp.barrier(60.0) == 0
    want, info = lp.objective, lp.lp.ipm_info()
    for share in (0.2, 0.5, 0.8):
        lp = LpRelaxation(P, {"threads": 1, "barrier_fallback": False}, network=False)
        limit = info["seconds"] + share * info["crossover_seconds"]
        t = time.perf_counter()
        st = lp.lp.barrier(limit)
        assert time.perf_counter() - t < limit + 0.5
        assert st in (0, 3)
        assert lp.lp.solve() == 0
        assert abs(lp.objective - want) <= 1e-6 * (1 + abs(want))


@pytest.mark.parametrize("eps", [1e-2, 1e-4, 1e-5])
@pytest.mark.parametrize("tall", [1, 2])
def test_tall_nearly_dependent_equalities(eps, tall):
    """x + y = 1 and x + (1 + eps) y = 1 + 0.8 eps: the multiplier steps
    stall (they stopped at -0.9986, not -0.6), GMRES takes over."""
    k = 98
    A = sp.csr_matrix(np.vstack([[1, 1], [1, 1 + eps], np.ones((k, 2))]))
    lo = np.r_[1, 1 + 0.8 * eps, np.full(k, -np.inf)]
    hi = np.r_[1, 1 + 0.8 * eps, np.full(k, 10.0)]
    P = MipProblem(A, lo, hi, np.zeros(2), np.full(2, np.inf), np.array([1.0, -1.0]), np.zeros(2, bool))
    lp = LpRelaxation(P, {"threads": 1, "ipm_tall": tall, "barrier_fallback": False}, network=False)
    assert lp.lp.barrier(10.0) == 0
    info = lp.lp.ipm_info()
    assert info["tall"] and info["status"] == 0, info
    assert abs(info["primal_obj"] + 0.6) <= 1e-6 and abs(lp.objective + 0.6) <= 1e-6


def test_tall_choice_counts_the_assembly():
    """Repeated dense rows: K's factor is tiny but its assembly is not; the
    rows' form (dense columns split off) is taken."""
    rng = np.random.default_rng(0)
    m, n, d = 20000, 128, 4
    A = sp.csr_matrix(np.tile(rng.random((d, n)) + 0.1, (m // d, 1)))
    P = MipProblem(A, np.tile(1.0 + rng.random(d), m // d), np.full(m, np.inf), np.zeros(n), np.full(n, 10.0),
                   1.0 + rng.random(n), np.zeros(n, bool))
    obj = []
    for tall in (1, 2):
        lp = LpRelaxation(P, {"threads": 1, "ipm_tall": tall}, network=False)
        assert lp.lp.barrier(60.0) == 0
        info = lp.lp.ipm_info()
        assert info["tall"] == (tall == 2) and not info["fallback"], info
        obj.append(lp.objective)
    assert abs(obj[0] - obj[1]) <= 1e-6 * (1 + abs(obj[0]))


def test_symbolic_analysis_is_bounded():
    """Factors far over the caps (a random sparse graph's fill) are given up
    during the ordering, not after it: the limit goes to the solve."""
    rng = np.random.default_rng(0)
    m, n, limit = 120000, 60000, 4.0
    rows, cols = np.repeat(np.arange(m), 3), rng.integers(0, n, 3 * m)
    A = sp.csr_matrix((np.ones(3 * m), (rows, cols)), shape=(m, n))
    A.sum_duplicates()
    P = MipProblem(A, np.ones(m), np.full(m, np.inf), np.zeros(n), np.full(n, 5.0), 1.0 + rng.random(n), np.zeros(n, bool))
    lp = LpRelaxation(P, {"threads": 1, "barrier_probe": 0.0, "barrier_fallback": False}, network=False)
    t = time.perf_counter()
    lp.lp.barrier(limit)
    assert time.perf_counter() - t < limit + 2.0
    info = lp.lp.ipm_info()
    assert info["iterative"] and info["cg_iterations"] > 0, info
    assert info["analyse_seconds"] < 0.6 * limit, info
