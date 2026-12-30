"""freeze() / unfreeze(): the basis strong branching returns to after every
trial comes back exactly, and what is solved from it is right."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

_fedlp = pytest.importorskip("fedhpc._fedlp")

INF = float("inf")
OPTIMAL, INFEASIBLE = int(_fedlp.Status.OPTIMAL), int(_fedlp.Status.INFEASIBLE)


def _data(seed, m, n, per_col):
    """A bounded feasible LP: rows A x <= b with a point inside, boxes."""
    rng = np.random.default_rng(seed)
    rows = np.concatenate([rng.choice(m, per_col, replace=False) for _ in range(n)])
    A = sp.csc_matrix((rng.integers(-9, 10, n * per_col).astype(float), rows, np.arange(0, n * per_col + 1, per_col)), (m, n))
    A.eliminate_zeros()
    ub = rng.integers(1, 6, n).astype(float)
    b = A @ (ub * rng.random(n)) + rng.integers(0, 4, m)
    return A, b, rng.integers(-20, 21, n).astype(float), ub


def _solver(A, b, c, lb, ub, factor, scale):
    lp = _fedlp.Solver.ranged([-INF] * len(b), list(b))
    lp.options.factor, lp.options.scale = factor, scale
    lp.add_columns(c, lb, ub, A.indptr.astype(np.int32), A.indices.astype(np.int32), A.data)
    return lp


def _snap(lp):
    rs, cs = lp.get_basis()
    return [np.array(v) for v in (rs, cs, lp.x(), lp.duals(), lp.slacks(), lp.reduced_costs(), lp.get_dual_weights())] + [np.array([lp.objective])]


def _same(a, b):
    return all(np.array_equal(u, v) for u, v in zip(a, b))


SIZES = [(1, 30, 60, 4), (1, 200, 400, 5), (3, 30, 60, 4), (3, 300, 600, 4), (3, 1400, 2200, 3)]


@pytest.mark.parametrize("scale", [0, 1])
@pytest.mark.parametrize("factor,m,n,k", SIZES)
@pytest.mark.parametrize("seed", range(4))
def test_trials_return_to_the_same_basis(factor, m, n, k, scale, seed):
    A, b, c, ub = _data(100 * seed + m, m, n, k)
    lb = np.zeros(n)
    lp = _solver(A, b, c, lb, ub, factor, scale)
    assert lp.solve() == OPTIMAL
    # a parent reached by dual pivots, on an updated factor, as in the tree
    j0 = int(np.argmax(np.minimum(lp.x(), ub - lp.x())))
    ub = ub.copy()
    ub[j0] = np.floor(lp.x()[j0])
    lp.set_bounds(j0, 0.0, ub[j0])
    if lp.solve() != OPTIMAL:
        pytest.skip("the first child is infeasible")
    x = np.array(lp.x())
    trials = np.argsort(-np.minimum(x, ub - x))[:8]
    fid = lp.freeze()
    assert fid > 0
    parent = _snap(lp)
    for r in range(2):   # the second round starts from restored bases only
        for j in map(int, trials):
            for lo, hi in ((0.0, np.floor(x[j])), (min(np.ceil(x[j]), ub[j]), ub[j])):
                lp.set_bounds(j, lo, hi)
                st = lp.solve()
                l2, u2 = lb.copy(), ub.copy()
                l2[j], u2[j] = lo, hi
                ref = _solver(A, b, c, l2, u2, factor, scale)
                assert st == ref.solve() and st in (OPTIMAL, INFEASIBLE)
                if st == OPTIMAL:
                    assert lp.objective == pytest.approx(ref.objective, rel=1e-8, abs=1e-8)
                    y = np.array(lp.x())
                    assert np.all(A @ y <= b + 1e-6 * (1 + abs(b))) and np.all(y >= l2 - 1e-7) and np.all(y <= u2 + 1e-7)
                if r:
                    lp.abandon_basis()
                lp.set_bounds(j, 0.0, ub[j])
                assert lp.unfreeze(fid)
                assert _same(_snap(lp), parent)
    before = lp.stats()["iterations"]
    assert lp.solve() == OPTIMAL and lp.objective == pytest.approx(parent[-1][0], rel=1e-12)
    assert lp.stats()["iterations"] == before   # optimal as it stands


def _small():
    A, b, c, ub = _data(5, 30, 60, 4)
    lp = _solver(A, b, c, np.zeros(60), ub, 3, 1)
    assert lp.solve() == OPTIMAL
    return lp, ub


def test_refused_when_a_bound_differs():
    lp, ub = _small()
    fid = lp.freeze()
    j = next(k for k in range(60) if lp.x()[k] == ub[k])   # nonbasic at its upper bound
    lp.set_bounds(j, 0.0, ub[j] - 1.0)
    assert lp.solve() == OPTIMAL
    assert not lp.unfreeze(fid)
    want = lp.objective
    assert lp.solve() == OPTIMAL and lp.objective == pytest.approx(want)


def test_refused_after_a_cost_change_or_another_freeze():
    lp, _ = _small()
    a = lp.freeze()
    b = lp.freeze()
    assert a and b and a != b
    assert not lp.unfreeze(a)
    assert lp.unfreeze(b)
    lp.set_costs([0], [3.5])
    assert not lp.unfreeze(b)
    assert not lp.unfreeze(0)


def test_rows_added_drop_it():
    lp, _ = _small()
    fid = lp.freeze()
    lp.add_rows([-INF], [1e6], np.array([0, 1], np.int32), np.array([0], np.int32), np.array([1.0]))
    assert not lp.unfreeze(fid)
    assert lp.solve() == OPTIMAL


def test_off_by_option():
    lp, _ = _small()
    lp.options.freeze_basis = False
    assert lp.freeze() == 0


def test_a_factor_that_cannot_be_copied_declines():
    """The product-form factor has no copy: no snapshot, and the basis,
    left by abandon_basis(), is still reached by set_basis()."""
    A, b, c, ub = _data(5, 30, 60, 4)
    lp = _solver(A, b, c, np.zeros(60), ub, 2, 1)
    assert lp.solve() == OPTIMAL
    want, basis = lp.objective, lp.get_basis()
    assert lp.freeze() == 0 and not lp.unfreeze(0)
    j = int(np.argmax(np.minimum(lp.x(), ub - lp.x())))
    lp.set_bounds(j, 0.0, np.floor(lp.x()[j]))
    lp.solve()
    lp.abandon_basis()
    lp.set_bounds(j, 0.0, ub[j])
    assert lp.set_basis(*basis)
    assert lp.solve() == OPTIMAL and lp.objective == pytest.approx(want)
