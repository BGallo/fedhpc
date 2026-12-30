"""DSE weights of rows added to a solved LP: ||e_i' B^-1||^2, not 1."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

_fedlp = pytest.importorskip("fedhpc._fedlp")
INF, OPTIMAL = float("inf"), int(_fedlp.Status.OPTIMAL)


def _weights(A, lp):
    """||e_i' B^-1||^2 per variable (0 nonbasic), logicals first, from the
    basis alone; B's columns are unit for a logical (its sign is no matter)."""
    rs, cs = (np.asarray(v) for v in lp.get_basis())
    basic = [i for i in range(len(rs)) if rs[i] == 0] + [len(rs) + j for j in range(len(cs)) if cs[j] == 0]
    full = np.hstack([np.eye(len(rs)), A.toarray()])
    out = np.zeros(full.shape[1])
    out[basic] = (np.linalg.inv(full[:, basic]) ** 2).sum(axis=1)
    return out


@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize("factor", [1, 3])
@pytest.mark.parametrize("seed", range(6))
def test_added_rows(seed, factor, on):
    rng = np.random.default_rng(seed)
    m, n, k = 25, 50, 6
    A = sp.random(m, n, 0.15, "csc", random_state=rng, data_rvs=lambda s: rng.integers(1, 9, s).astype(float))
    ub = np.full(n, 5.0)
    b = A @ (ub * rng.random(n))
    lp = _fedlp.Solver.ranged([-INF] * m, list(b))
    lp.options.factor, lp.options.scale, lp.options.dse_new_rows = factor, 0, on
    lp.add_columns(-rng.integers(1, 20, n).astype(float), np.zeros(n), ub, A.indptr.astype(np.int32),
                   A.indices.astype(np.int32), A.data)
    assert lp.solve() == OPTIMAL
    w0 = np.asarray(lp.get_dual_weights())
    if not len(w0):
        pytest.skip("solved without dual weights")
    R = sp.random(k, n, 0.3, "csr", random_state=rng, data_rvs=lambda s: rng.integers(1, 9, s).astype(float))
    x = np.asarray(lp.x())
    lp.add_rows([-INF] * k, list(R @ x - 0.1), R.indptr.astype(np.int32), R.indices.astype(np.int32), R.data)
    A2 = sp.vstack([A, R]).tocsc()
    w, true = np.asarray(lp.get_dual_weights()), _weights(A2, lp)
    assert len(w) == m + k + n
    new = np.arange(m, m + k)
    if on:
        assert w[new] == pytest.approx(true[new], rel=1e-9)
        assert true[new].max() > 1.5   # 1 was wrong here
    else:
        assert np.all(w[new] == 1.0)
    old = np.setdiff1d(np.arange(m + k + n), new)
    assert w[old] == pytest.approx(np.concatenate([w0[:m], w0[m:]]), rel=1e-12)   # the old rows of B^-1 stand
    assert lp.solve() == OPTIMAL
    y = np.asarray(lp.x())
    assert np.all(A2 @ y <= np.concatenate([b, R @ x - 0.1]) + 1e-6)
