"""Check root separators over the entire continuous fiber at each integer assignment."""
from itertools import product

import numpy as np
import pytest
from scipy.optimize import linprog

from fedhpc.mip._native import _fedmip, model
from fedhpc.mip.problem import MipProblem

pytestmark = pytest.mark.skipif(_fedmip is None, reason="native MIP module required")


def problem(A, rhs, ub, integer, lb=None):
    n = len(ub)
    return MipProblem(A, np.full(len(rhs), -np.inf), rhs, np.zeros(n) if lb is None else lb,
                      ub, np.zeros(n), integer)


def check(p, x, family):
    x = np.asarray(x, dtype=float)
    assert np.all(p.A @ x <= p.row_hi + 1e-9)
    assert np.all(p.A @ x >= p.row_lo - 1e-9)
    options = {k: k == family for k in ('flow_cover', 'network', 'mixing')}
    cuts = _fedmip.structured_cuts(model(p), x, **options)
    assert cuts
    idx = np.flatnonzero(p.integer)
    ranges = [range(int(p.lb[j]), int(p.ub[j]) + 1) for j in idx]
    matrix = np.vstack([p.A.toarray(), -p.A.toarray()])
    rhs = np.r_[p.row_hi, -p.row_lo]
    finite = np.isfinite(rhs)
    for cols, coef, b, origin, rank in cuts:
        assert origin == family and rank == 1
        assert len(cols) == len(set(cols))
        assert coef @ x[cols] < b - 1e-7
        c = np.zeros(p.n)
        c[cols] = coef
        feasible = 0
        for z in product(*ranges):
            bounds = np.column_stack((p.lb, p.ub))
            bounds[idx] = np.array(z)[:, None]
            res = linprog(c, A_ub=matrix[finite], b_ub=rhs[finite], bounds=bounds)
            if res.status == 2:
                continue
            assert res.success and res.fun >= b - 1e-7, (z, res, cuts)
            feasible += 1
        assert feasible
    return cuts


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('complement', [False, True])
@pytest.mark.parametrize('shared', [False, True])
def test_lifted_cover_with_outflow(reverse, complement, shared):
    # Two capacity-six inflows, demand nine and an optional opposing flow.
    A = [[1, 0, 0, -6, 0], [0, 2, 0, 0, -12], [1, 1, -1, 0, 0]]
    rhs = [0, 0, 9]
    if shared:
        A[1][3:] = [-12, 0]
    if complement:
        A[0][3], rhs[0] = 6, 6
        if shared:
            A[1][3], rhs[1] = 12, 12
    p = problem(A, rhs, [6, 6, 4, 1, 1], [0, 0, 0, 1, 1])
    if reverse:
        p.A, p.row_lo, p.row_hi = -p.A, -p.row_hi, -p.row_lo
    check(p, [4.5, 4.5, 0, .25 if complement else .75, .75], 'flow_cover')


@pytest.mark.parametrize('demand', [7., 9., 11.])
def test_two_node_cutset(demand):
    # Neither balance by itself forces the two gates. Summing cancels t.
    p = problem([[1, 0, 0, -6, 0], [0, 1, 0, 0, 6], [-1, -1, 1, 0, 0], [0, 0, -1, 0, 0]],
                [0, 6, 0, -demand], [6, 6, np.inf, 1, 1], [0, 0, 0, 1, 1])
    x = [demand/2, demand/2, demand, demand/12, 1-demand/12]
    cuts = check(p, x, 'network')
    assert all(set(c[0]) <= {3, 4} for c in cuts)
    # Noncancelling arc leaves unbounded supply. No rounded cut is justified.
    p.A[3, 2] = -1.00000001
    assert not _fedmip.structured_cuts(model(p), x, False, True, False)


@pytest.mark.parametrize('upper', [False, True])
@pytest.mark.parametrize('general', [False, True])
def test_mixing(upper, general):
    # t = x - 2 or 12 - x. Both rows are tight at the fractional point.
    sign, shift = (1, 12) if upper else (-1, -2)
    if general:
        p = problem([[sign, -10, 0], [sign, 0, -10]], [shift-13, shift-16],
                    [12, 3, 3], [0, 1, 1], [2, -1, -1])
        gates = [1.15, 1.45]
    else:
        p = problem([[sign, -3, 0], [sign, 0, 6]], [shift-3, shift],
                    [12, 1, 1], [0, 1, 1], [2, 0, 0])
        gates = [.5, .25]
    check(p, [10.5 if upper else 3.5, *gates], 'mixing')


def test_capacity_must_be_zero_when_off():
    p = problem([[1, 0, -6, 0], [0, 1, 0, -6], [1, 1, 0, 0]],
                [1e-8, 0, 9], [6, 6, 1, 1], [0, 0, 1, 1])
    assert not _fedmip.structured_cuts(model(p), [4.5, 4.5, .75, .75])


@pytest.mark.parametrize('seed', range(12))
def test_cutset_with_unlinked_supply(seed):
    rng = np.random.default_rng(seed)
    capacities = rng.integers(6, 16, 3)
    demand = float(min(capacities) - 1)
    A = np.zeros((4, 7))
    A[:3, :3] = np.eye(3)
    A[:3, 4:] = -np.diag(capacities)
    A[3, :4] = -1
    p = problem(A, [0, 0, 0, -demand], [*capacities, np.inf, 1, 1, 1], [0]*4 + [1]*3)
    flows = rng.dirichlet(np.ones(3)) * (demand-1)
    check(p, [*flows, 1., *(flows/capacities)], 'network')


@pytest.mark.parametrize('seed', range(12))
def test_mixing_long_chain(seed):
    rng = np.random.default_rng(seed)
    h = np.sort(rng.choice(np.arange(2, 20), 4, replace=False))
    p = problem(np.column_stack((-np.ones(4), -np.diag(h))), -h, [20, 1, 1, 1, 1], [0, 1, 1, 1, 1])
    check(p, [1., *(1-1/h)], 'mixing')


def test_mixing_general_integer_last_step():
    # At t=11.5, w=(1.85,1.55). The final interval uses w_last - 1.
    p = problem([[-1, -10, 0], [-1, 0, -10]], [-13, -16], [25, 3, 3], [0, 1, 1])
    check(p, [11.5, .15, .45], 'mixing')


@pytest.mark.parametrize('family,rows,rhs,ub,c,optimum', [
    ('flow_cover', [[1, 0, -6, 0], [0, 1, 0, -6], [1, 1, 0, 0]],
     [0, 0, 9], [6, 6, 1, 1], [-1, -1, 2.1, 2.1], -24),
    ('network', [[1, 0, 0, 0, -6, 0, 0], [0, 1, 0, 0, 0, -6, 0], [0, 0, 1, 0, 0, 0, -6],
                 [-1, -1, -1, 1, 0, 0, 0], [0, 0, 0, -1, 0, 0, 0]],
     [0, 0, 0, 0, -9], [6, 6, 6, 99, 1, 1, 1], [0, 0, 0, 0, 1.5, 1.5, 1.5], 15),
    ('mixing', [[-1, -3, 0], [-1, 0, -6]], [-3, -6], [7, 1, 1], [1, 2.1, 3.6], 28.5),
])
def test_root_separation_closes_gap(family, rows, rhs, ub, c, optimum):
    from scipy.sparse import block_diag, csr_matrix
    from fedhpc.mip import solve

    # Five independent copies leave a gap even after objective rounding.
    p = problem(block_diag([csr_matrix(rows)]*5, format='csr'), rhs*5, ub*5,
                [int(u == 1) for u in ub]*5)
    p.c[:] = c*5
    options = dict(verbose=False, time_limit=5, node_limit=1, presolve=False, cmir=False,
                   implied_bound_cuts=False, tableau_cuts=False, path_cuts=False,
                   covers=False, zerohalf=False, cliques=False, flow_cover_cuts=False,
                   network_cuts=False, mixing_cuts=False)
    before = solve(p, **options)
    options[family + '_cuts'] = True
    after = solve(p, **options)
    assert before.stats['root_bound'] < optimum - 1
    assert after.stats[family + '_selected'] > 0
    assert after.stats['root_bound'] == pytest.approx(optimum, abs=1e-6)
    assert after.status == 'optimal' and after.objective == pytest.approx(optimum)


@pytest.mark.parametrize('seed', range(12))
def test_mixing_with_signed_integer_offsets(seed):
    rng = np.random.default_rng(seed)
    step = 7
    h = np.sort(rng.choice(np.arange(2, step+1), 3, replace=False))
    sign = rng.choice([-1, 1], 3)
    offset = rng.integers(-1, 2, size=3)
    b = step*offset + h
    p = problem(np.column_stack((-np.ones(3), -np.diag(step*sign))), -b,
                [30, 3, 3, 3], [0, 1, 1, 1], [0, -2, -2, -2])
    check(p, [1., *(sign*(b-1)/step)], 'mixing')


def test_remaining_demand_uses_ungated_capacity():
    # The third inflow can supply two units without opening either gate.
    p = problem([[1, 0, 0, -6, 0], [0, 1, 0, 0, -6], [-1, -1, -1, 0, 0]],
                [0, 0, -9], [6, 6, 2, 1, 1], [0, 0, 0, 1, 1])
    check(p, [3.5, 3.5, 2, 3.5/6, 3.5/6], 'network')


def test_no_flow_cover_with_negative_unlinked_flow():
    p = problem([[1, 0, 0, -6, 0], [0, 1, 0, 0, -6], [1, 1, 1, 0, 0]],
                [0, 0, 9], [6, 6, 1, 1, 1], [0, 0, 0, 1, 1], [0, 0, -4, 0, 0])
    assert not _fedmip.structured_cuts(model(p), [4.5, 4.5, 0, .75, .75])
