"""fedlp's infeasibility verdicts (PrimalSimplex::certified_infeasible):
each end of the Farkas combination's range is held to its own rounding, so
wide columns the proof does not use cannot veto it, and an LP with a feasible
point is never reported infeasible."""
from __future__ import annotations

import random
from fractions import Fraction

import pytest

_fedlp = pytest.importorskip("fedhpc._fedlp")

INF = float("inf")
OPTIMAL, INFEASIBLE = int(_fedlp.Status.OPTIMAL), int(_fedlp.Status.INFEASIBLE)


def _solver(rows, cols, factor, scale):
    """rows: (sense, rhs); cols: (cost, lb, ub, {row: coefficient})."""
    lp = _fedlp.Solver([s for s, _ in rows], [b for _, b in rows])
    lp.options.factor = factor
    lp.options.scale = scale
    for c, l, u, e in cols:
        lp.add_column(c, l, u, list(e), list(e.values()))
    return lp


@pytest.fixture(params=[1, 2, 3], ids=["dense", "pfi", "lu"])
def factor(request):
    return request.param


@pytest.fixture(params=[0, 1], ids=["unscaled", "scaled"])
def scale(request):
    return request.param


@pytest.mark.parametrize("gap", [0.0276, 1e-3, 1e-5])
@pytest.mark.parametrize("sense", [">", "<"])
def test_unused_end_does_not_veto(factor, scale, sense, gap):
    """sum x_j - 700 sum w_k over boxes reaches at most 5, the row asks for 5
    + gap (or the mirror image). The range's other end is -4e8: its 1e-9 was
    a tolerance of 0.4 and the verdict NUMERICAL."""
    s = 1.0 if sense == ">" else -1.0
    cols = [(0.0, 0.0, 1.0, {0: s}) for _ in range(5)]
    cols += [(0.0, 0.0, 54.0, {0: -700.0 * s}) for _ in range(10000)]
    lp = _solver([(sense, s * (5.0 + gap))], cols, factor, scale)
    assert lp.solve() == INFEASIBLE


def test_wide_row_with_a_feasible_point(factor, scale):
    """The same row asking for exactly what it can reach is feasible."""
    cols = [(0.0, 0.0, 1.0, {0: 1.0}) for _ in range(5)]
    cols += [(0.0, 0.0, 54.0, {0: -700.0}) for _ in range(10000)]
    assert _solver([(">", 5.0)], cols, factor, scale).solve() == OPTIMAL


def _wide_rows(rng, m, n):
    """Columns with integer data over mixed scales, and a point at bounds or
    inside, whose activity is exact."""
    cols, x = [], []
    for _ in range(n):
        u = float(rng.choice([1, 1, 3, 54, 10 ** 5]))
        idx = rng.sample(range(m), rng.randint(1, m))
        cols.append((float(rng.randint(-5, 5)), 0.0, u, {i: float(rng.choice([-1, 1]) * rng.choice([1, 7, 192, 5000])) for i in idx}))
        x.append(rng.choice([0, int(u), rng.randint(0, int(u))]))
    act = [sum(Fraction(e.get(i, 0.0)) * v for (_, _, _, e), v in zip(cols, x)) for i in range(m)]
    return cols, act


@pytest.mark.parametrize("seed", range(60))
def test_planted_point_is_never_infeasible(factor, scale, seed):
    """Every row tight at a planted point: the LP is feasible by nothing to
    spare, over terms up to 5e8 that cancel."""
    rng = random.Random(9100 + seed)
    m = rng.randint(1, 6)
    cols, act = _wide_rows(rng, m, rng.randint(3, 40))
    rows = [(rng.choice("<>="), float(a)) for a in act]
    assert all(Fraction(b) == a for (_, b), a in zip(rows, act))
    assert _solver(rows, cols, factor, scale).solve() == OPTIMAL


@pytest.mark.parametrize("seed", range(40))
def test_planted_farkas_vector_is_found(factor, scale, seed):
    """The last row is the sum of the others over the same columns and asks
    for less than they add up to: infeasible by an exact Farkas vector of
    ones, whatever the widths."""
    rng = random.Random(9200 + seed)
    m = rng.randint(1, 5)
    cols, act = _wide_rows(rng, m, rng.randint(3, 40))
    cols = [(c, l, u, {**e, m: sum(e.values())}) for c, l, u, e in cols]
    rows = [(">", float(a)) for a in act] + [("<", float(sum(act) - rng.choice([1, 40])))]
    assert _solver(rows, cols, factor, scale).solve() == INFEASIBLE
