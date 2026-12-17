"""Odd-cycle cuts of the conflict graph: validity by enumeration and root gap closure."""
from itertools import product

import numpy as np
import pytest

from fedhpc.mip._native import _fedmip
from fedhpc.mip.problem import MipProblem

pytestmark = pytest.mark.skipif(_fedmip is None, reason="native MIP module required")


def lit_value(z, lit):
    return 1 - z[lit >> 1] if lit & 1 else z[lit >> 1]


def feasible_points(n, cliques):
    for z in product((0, 1), repeat=n):
        if all(sum(lit_value(z, l) for l in K) <= 1 for K, _ in cliques):
            yield np.array(z, dtype=float)


def check_cuts(n, cliques, x):
    cuts = _fedmip.odd_cycle_cuts(n, cliques, x, np.zeros(n), np.ones(n), dict(min_efficacy=1e-7))
    points = list(feasible_points(n, cliques))
    assert points
    for cols, coef, rhs, origin, rank in cuts:
        assert origin == "odd_cycle"
        assert len(cols) == len(set(cols)) and len(cols) >= 5 and len(cols) % 2 == 1
        assert coef @ x[cols] < rhs - 1e-7   # violated at x
        for z in points:                      # valid at every conflict-free 0/1 point
            assert coef @ z[cols] >= rhs - 1e-9, (z, cols, coef, rhs)
    return cuts


def cycle(k, offset=0):
    return [(np.array([2 * (offset + i), 2 * (offset + (i + 1) % k)]), True) for i in range(k)]


@pytest.mark.parametrize("k", [5, 7, 9])
def test_odd_hole_at_half(k):
    cuts = check_cuts(k, cycle(k), np.full(k, 0.5))
    assert len(cuts) == 1
    cols, coef, rhs, _, _ = cuts[0]
    assert sorted(cols) == list(range(k))
    # sum x <= (k - 1) / 2, as -sum x >= -(k - 1) / 2 up to scaling
    assert np.allclose(coef / -coef[0], -1) and rhs / -coef[0] == pytest.approx(-(k - 1) / 2)


def test_even_cycle_and_triangle_give_nothing():
    assert not check_cuts(6, cycle(6), np.full(6, 0.5))
    assert not _fedmip.odd_cycle_cuts(3, cycle(3), np.full(3, 0.5), np.zeros(3), np.ones(3), {})


def test_complemented_literals():
    # x0 - x1 - x2 - x3 - x4 - x0 with x1 and x3 negated: conflicts (x0, 1 - x1), (1 - x1, x2) ...
    lits = [0, 3, 4, 7, 8]
    cliques = [(np.array([lits[i], lits[(i + 1) % 5]]), True) for i in range(5)]
    x = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    cuts = check_cuts(5, cliques, x)
    assert len(cuts) == 1


@pytest.mark.parametrize("seed", range(20))
def test_random_conflict_graphs(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(6, 11))
    hidden = rng.integers(0, 2, n)   # every clique keeps this point feasible
    cliques = []
    while len(cliques) < 2 * n:
        size = 2 if rng.random() < 0.8 else 3
        cols = rng.choice(n, size, replace=False)
        lits = np.array([2 * c + int(rng.random() < 0.3) for c in cols])
        if sum(lit_value(hidden, l) for l in lits) <= 1:
            cliques.append((lits, bool(rng.random() < 0.5)))
    # a point of the clique polytope's LP relaxation: scale a random point into it
    x = rng.random(n)
    for _ in range(200):
        worst = max(sum(lit_value(x, l) for l in K) for K, _ in cliques)
        if worst <= 1 + 1e-12:
            break
        x = 0.5 + (x - 0.5) * 0.9
    check_cuts(n, cliques, x)


def test_root_separation_closes_gap():
    from scipy.sparse import csr_matrix
    from fedhpc.mip import solve

    # max sum x on four disjoint 5-holes: LP 10, integer optimum 8
    rows = []
    for c in range(4):
        for i in range(5):
            r = np.zeros(20)
            r[5 * c + i] = r[5 * c + (i + 1) % 5] = 1
            rows.append(r)
    A = csr_matrix(np.array(rows))
    p = MipProblem(A, np.full(20, -np.inf), np.ones(20), np.zeros(20), np.ones(20), -np.ones(20), [1] * 20)
    options = dict(verbose=False, time_limit=5, node_limit=1, presolve=False, cmir=False, gomory=False,
                   implied_bound_cuts=False, tableau_cuts=False, path_cuts=False, covers=False, zerohalf=False,
                   flow_cover_cuts=False, network_cuts=False, mixing_cuts=False, odd_cycle_cuts=False)
    before = solve(p, **options)
    options["odd_cycle_cuts"] = True
    after = solve(p, **options)
    assert before.stats["root_bound"] < -8 - 1
    assert after.stats["odd_cycle_selected"] > 0
    assert after.stats["root_bound"] == pytest.approx(-8, abs=1e-6)
    assert after.status == "optimal" and after.objective == pytest.approx(-8)
