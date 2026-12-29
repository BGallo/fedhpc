"""The root LP's method race (root_select, src/fedhpc/_ext/mip/options.def):
the dual up to a share of the barrier's estimated work, then the barrier."""
import numpy as np
import pytest
import scipy.sparse as sp

from fedhpc.mip import MipProblem, solve

FORCE = dict(root_barrier=0, root_select=True, root_select_probe_share=0.0, root_select_ratio=0.0)


def _cover(m, n, seed, k=6):
    """min c x, A x >= 1, binary: m rows of k columns."""
    r = np.random.default_rng(seed)
    rows = np.repeat(np.arange(m), k)
    cols = np.concatenate([r.choice(n, k, replace=False) for _ in range(m)])
    A = sp.csr_matrix((np.ones(m * k), (rows, cols)), shape=(m, n))
    return MipProblem(A, np.ones(m), np.full(m, np.inf), np.zeros(n), np.ones(n),
                      r.integers(1, 20, n).astype(float), np.ones(n, bool))


def _root(P, **kw):
    return solve(P, time_limit=20, verbose=False, root_lp_only=True, lp_options={"threads": 1}, **kw)


@pytest.mark.parametrize("shape", [(60, 200), (400, 60), (150, 150)])
@pytest.mark.parametrize("seed", range(3))
def test_barrier_root_matches_the_simplex(shape, seed):
    P = _cover(*shape, seed)
    a, b = _root(P, root_barrier=0, root_select=False), _root(P, **FORCE)
    assert b.stats["root_lp_algorithm"] == "select-barrier"
    assert b.bound == pytest.approx(a.bound, rel=1e-6)


@pytest.mark.parametrize("seed", range(4))
def test_same_optimum(seed):
    P = _cover(80, 40, seed)
    a = solve(P, time_limit=20, verbose=False, root_select=False)
    b = solve(P, time_limit=20, verbose=False, **FORCE)
    assert a.status == b.status == "optimal"
    assert b.objective == pytest.approx(a.objective)
    assert P.is_feasible(b.x)


def test_tall_form_under_a_work_budget():
    """Rows in many more numbers than columns: the columns x columns system
    is taken, though the MIP's barrier has no CG to fall back on."""
    r = _root(_cover(3000, 150, 0, k=8), **FORCE)
    assert r.stats["root_barrier_status"] == 0 and r.stats["root_barrier_tall"] == 1


def test_the_choice_is_deterministic():
    keys = ("root_lp_work", "root_select_cost", "root_select_dual_work", "root_barrier_iterations")
    P = _cover(1500, 300, 1)
    kw = dict(FORCE, root_select_ratio=0.2)
    a, b = _root(P, **kw).stats, _root(P, **kw).stats
    assert a["root_lp_algorithm"] == b["root_lp_algorithm"]
    assert {k: a.get(k) for k in keys} == {k: b.get(k) for k in keys}


def test_a_budget_the_barrier_does_not_fit_leaves_the_dual():
    P = _cover(400, 300, 2)
    r = _root(P, **dict(FORCE, root_select_max_share=1e-6))
    assert r.stats["root_lp_algorithm"] == "dual" and "root_barrier_status" not in r.stats
    assert r.bound == pytest.approx(_root(P, root_barrier=0, root_select=False).bound, rel=1e-6)
