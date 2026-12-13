"""Soundness of claims the solve makes beyond the optimum itself:
unboundedness (an unbounded relaxation is not an unbounded MIP), the
objective lattice used to round bounds (only when its error over the domain
is negligible), and incumbents repaired after postsolve (pruning and the
reported objective use the repaired point's own objective)."""
from __future__ import annotations

import random

import numpy as np
import pytest
import scipy.sparse as sp

from test_mip_components import integer_points, random_ip

from fedhpc.mip import MipProblem, solve
from fedhpc.mip._native import _fedlp, _fedmip

pytestmark = pytest.mark.skipif(_fedmip is None or not hasattr(_fedmip, "solve") or _fedlp is None,
                                reason="_fedmip / _fedlp not built")

INF = np.inf
Q = dict(verbose=False, time_limit=30)


def _mip(A, lo, hi, lb, ub, c, integer):
    return MipProblem(sp.csr_matrix(np.array(A, float)), np.array(lo, float), np.array(hi, float),
                      np.array(lb, float), np.array(ub, float), np.array(c, float), np.array(integer, bool))


# ------------------------------------------------------------ unboundedness
def _infeasible_with_unbounded_relaxation():
    """min -y, y >= 0 continuous unbounded, x1 - x2 = 0.5 on integers:
    the LP relaxation is unbounded, the MIP has no point at all."""
    return _mip([[1, -1, 0]], [0.5], [0.5], [0, 0, 0], [10, 10, INF], [0, 0, -1], [True, True, False])


@pytest.mark.parametrize("presolve", [True, False])
def test_unbounded_relaxation_of_an_infeasible_mip_is_infeasible(presolve):
    r = solve(_infeasible_with_unbounded_relaxation(), presolve=presolve, **Q)
    assert r.status == "infeasible"


@pytest.mark.parametrize("presolve", [True, False])
def test_feasible_mip_with_unbounded_relaxation_is_unbounded(presolve):
    """min -y, 2 x >= 1 on an integer x <= 5, y >= 0 unbounded: feasible and
    unbounded; the point returned is feasible."""
    P = _mip([[2, 0]], [1], [INF], [0, 0], [5, INF], [0, -1], [True, False])
    r = solve(P, presolve=presolve, **Q)
    assert r.status == "unbounded"
    assert r.x is not None and P.is_feasible(r.x)


def test_presolve_unbounded_column_with_an_infeasible_rest():
    """A costed column in no row, unbounded the way its cost pushes
    (presolve's unbounded column), next to integer rows with no solution."""
    P = _mip([[2, 2, 0]], [1], [1], [0, 0, -INF], [10, 10, 0], [0, 0, 1], [True, True, False])
    r = solve(P, **Q)
    assert r.status == "infeasible"


@pytest.mark.parametrize("seed", range(10))
def test_unbounded_claims_match_enumerated_feasibility(seed):
    """Random integer programs with an extra continuous column unbounded
    below and pushed there by its cost, in no row: "unbounded" exactly
    when the integer part is feasible."""
    rng = random.Random(8800 + seed)
    P, _ = random_ip(rng, rng.randint(2, 5), rng.randint(3, 6), box=rng.choice([1, 2]))
    feasible = any(True for _ in integer_points(P))
    A = sp.hstack([P.A, sp.csr_matrix((P.m, 1))]).tocsr()
    U = MipProblem(A, P.row_lo, P.row_hi, np.append(P.lb, -INF), np.append(P.ub, 0.0), np.append(P.c, 1.0),
                   np.append(P.integer, False))
    for presolve in (True, False):
        r = solve(U, presolve=presolve, **Q)
        assert r.status == ("unbounded" if feasible else "infeasible"), (presolve, r.status)


# ------------------------------------------------------- objective lattice
def _lattice_problem(cost, ub):
    """min cost * x + y, x + y >= 1, x integer in [0, ub], y integer."""
    return _mip([[1, 1]], [1], [INF], [0, 0], [ub, 10], [cost, 1.0], [True, True])


def test_lattice_with_negligible_error_is_used():
    r = solve(_lattice_problem(3.0, 10), presolve=False, **Q)
    assert r.stats["objective_step"] == pytest.approx(1.0)


@pytest.mark.parametrize("cost, ub", [(3.0 - 5e-10, 1e7), (3.0 + 5e-10, 1e7), (3.0 + 1e-12, INF)])
def test_lattice_with_error_over_the_domain_is_refused(cost, ub):
    """A cost within 1e-9 of an integer, on a column whose range multiplies
    the residual past the bound rounding's tolerance (5e-3 at 1e7), or an
    unbounded one with any residual: no lattice."""
    r = solve(_lattice_problem(cost, ub), presolve=False, **Q)
    assert r.stats["objective_step"] == 0.0


def test_fractional_lattice_with_error_is_refused():
    """Costs 0.1-multiples but one off by 1e-10 on a range of 1e7."""
    P = _mip([[1, 1]], [1], [INF], [0, 0], [1e7, 10], [0.3 + 1e-10, 0.2], [True, True])
    r = solve(P, presolve=False, **Q)
    assert r.stats["objective_step"] == 0.0
    P2 = _mip([[1, 1]], [1], [INF], [0, 0], [1e7, 10], [0.3, 0.2], [True, True])
    assert solve(P2, presolve=False, **Q).stats["objective_step"] == pytest.approx(0.1)


def test_lattice_from_a_defining_equality_in_one_of_several_rows():
    """min z, z free continuous in three rows, one of them z = x1 + x2 + x3
    over binaries (fiball's objective): z is integral at every feasible
    point, so the lattice holds and the LP bound 1.5 rounds up to 2."""
    #        x1  x2  x3   z
    A = [[-1, -1, -1, 1],      # z - sum x = 0
         [2, 2, 2, 0],         # sum x >= 1.5
         [0, 0, 0, 0.5]]       # 0.5 z <= 7 (z's other rows)
    P = _mip(A, [0, 3, -INF], [0, INF, 7], [0, 0, 0, -INF], [1, 1, 1, INF], [0, 0, 0, 1],
             [True, True, True, False])
    r = solve(P, presolve=False, **Q)
    assert r.stats["objective_step"] == pytest.approx(1.0)
    assert r.status == "optimal" and r.objective == pytest.approx(2.0)


def test_no_lattice_when_the_equality_has_another_continuous_column():
    """z = x1 + w with w continuous in [0, 0.5]: z is not integral."""
    A = [[-1, -1, 1],          # z - x1 - w = 0
         [0, 0, 0.5]]
    P = _mip(A, [0, -INF], [0, 7], [0, 0, -INF], [1, 0.5, INF], [0, 0, 1], [True, False, False])
    r = solve(P, presolve=False, **Q)
    assert r.stats["objective_step"] == 0.0
    assert r.status == "optimal" and r.objective == pytest.approx(0.0)


@pytest.mark.parametrize("seed", range(12))
def test_defining_equality_lattice_matches_enumeration(seed):
    """Random integer programs whose objective c'x moves to a free
    continuous z = c'x that also sits in an extra non-binding row with a
    fractional coefficient: the optimum (and infeasibility) match
    enumeration of the integer part, with and without presolve."""
    rng = random.Random(9100 + seed)
    P, _ = random_ip(rng, rng.randint(2, 4), rng.randint(3, 5), box=rng.choice([1, 2]))
    pts = list(integer_points(P))
    best = min((float(P.c @ x) for x in pts), default=None)
    n = P.n
    A = P.A.toarray()
    eq = np.append(-P.c, 1.0)                               # z - c'x = 0
    extra = np.append(np.zeros(n), 0.37)                    # 0.37 z <= 1000
    A2 = np.vstack([np.hstack([A, np.zeros((P.m, 1))]), eq, extra])
    U = MipProblem(sp.csr_matrix(A2), np.append(P.row_lo, [0.0, -INF]), np.append(P.row_hi, [0.0, 1000.0]),
                   np.append(P.lb, -INF), np.append(P.ub, INF), np.append(np.zeros(n), 1.0),
                   np.append(P.integer, False))
    for presolve in (True, False):
        r = solve(U, presolve=presolve, **Q)
        if best is None:
            assert r.status == "infeasible", (presolve, r.status)
        else:
            assert r.status == "optimal", (presolve, r.status)
            assert r.objective == pytest.approx(best, abs=1e-6), (presolve, r.objective, best)


# ------------------------------------------------------- repaired incumbents
@pytest.mark.parametrize("seed", range(15))
def test_repaired_incumbents_report_their_own_objective(seed, monkeypatch):
    """Every candidate goes through the postsolve repair (FEDMIP_FORCE_REPAIR):
    the reported objective is the reported point's, and the optimum holds
    against the solve without forced repairs."""
    rng = random.Random(8900 + seed)
    P, _ = random_ip(rng, rng.randint(4, 8), rng.randint(6, 12), box=rng.choice([2, 3]), mixed=True)
    ref = solve(P, **Q)
    monkeypatch.setenv("FEDMIP_FORCE_REPAIR", "1")
    r = solve(P, **Q)
    assert r.status == ref.status
    if r.x is not None:
        assert P.is_feasible(r.x)
        assert r.objective == pytest.approx(P.objective(r.x), rel=1e-9, abs=1e-7)
    if r.status == "optimal":
        assert r.objective == pytest.approx(ref.objective, rel=1e-4, abs=1e-6)
        assert r.bound <= r.objective + 1e-6 * max(1.0, abs(r.objective))


def test_forced_repairs_happen(monkeypatch):
    """(The test above exercises the repair: candidates do go through it.)"""
    monkeypatch.setenv("FEDMIP_FORCE_REPAIR", "1")
    n = 0
    for seed in range(15):
        rng = random.Random(8900 + seed)
        P, _ = random_ip(rng, rng.randint(4, 8), rng.randint(6, 12), box=rng.choice([2, 3]), mixed=True)
        n += solve(P, **Q).stats.get("repaired_postsolve", 0)
    assert n > 0


# ------------------------------------------------ cut rows restored by id
_RESTORE = dict(cut_age_restore=True, cut_age_limit=1, tree_cut_frequency=1, tree_cut_max_depth=100,
                presolve=False, heuristics=False)


def _restore_problem(seed):
    rng = random.Random(9100 + seed)
    P, _ = random_ip(rng, rng.randint(12, 16), rng.randint(20, 26), box=3, mixed=True)
    return P


@pytest.mark.parametrize("seed", range(20))
def test_cut_age_restore_keeps_the_optimum(seed):
    """Aged cut rows leaving the LP (age limit 1, cuts at every node) and
    coming back under their old ids for a node's stored basis
    (cut_age_restore): the optimum of the plain solve."""
    P = _restore_problem(seed)
    ref = solve(P, **Q)
    r = solve(P, **_RESTORE, **Q)
    assert r.status == ref.status
    if r.status == "optimal":
        assert r.objective == pytest.approx(ref.objective, rel=1e-6, abs=1e-6)
        assert P.is_feasible(r.x)


def test_cut_age_restore_is_exercised():
    """(The test above does restore rows.)"""
    assert sum(solve(_restore_problem(s), **_RESTORE, **Q).stats.get("cuts_restored", 0) for s in range(20)) > 0
