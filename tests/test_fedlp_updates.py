"""Check sparse LU updates against primal and dual certificates."""
import numpy as np
import pytest
import scipy.sparse as sp

from fedhpc.mip._native import _fedlp


@pytest.mark.parametrize("m", [257, 4090, 4121])
def test_covering_basis_updates(m):
    """Exercise updated ranks on both sides of the 4096-slot boundary."""
    rng = np.random.default_rng(m)
    # Overlapping covering columns create fill. Identity columns retain
    # feasibility after the cheap covering columns are disabled.
    a = sp.diags([np.ones(m), np.ones(m - 1), np.ones(m - 3)], [0, -1, 3])
    A = sp.hstack([a, sp.eye(m)], format="csc")
    rhs = rng.uniform(1, 2, m)
    cost = np.r_[rng.uniform(.8, 1.2, m), np.full(m, 3.)]
    lp = _fedlp.Solver.ranged(rhs, np.full(m, np.inf))
    lp.options.factor = 3
    lp.options.threads = 1
    lp.add_columns(cost, np.zeros(2 * m), np.full(2 * m, np.inf), A.indptr, A.indices, A.data)
    disabled = rng.choice(m, m // 5, replace=False)
    for restrict in (False, True, False):
        ub = np.full(2 * m, np.inf)
        if restrict:
            ub[disabled] = 0
        lp.set_bounds_many(disabled, np.zeros(len(disabled)), ub[disabled])
        assert lp.solve() == 0
        x, y = lp.x(), lp.duals()
        assert np.all(A @ x >= rhs - 1e-7)
        assert np.all(x >= -1e-7) and np.all(x <= ub + 1e-7)
        assert np.all(y >= -1e-7)
        assert np.all((A.T @ y)[ub > 0] <= cost[ub > 0] + 1e-7)
        assert cost @ x == pytest.approx(rhs @ y, abs=1e-6)
    assert lp.stats()["dual_iterations"] > 10
