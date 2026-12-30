"""The adaptive neighbourhood search (alns.hpp) and RINS's cutoff."""
from __future__ import annotations

import random

import numpy as np
import pytest
import scipy.sparse as sp

_fedmip = pytest.importorskip("fedhpc._fedmip")
from fedhpc.mip import MipProblem, solve  # noqa: E402
from fedhpc.mip._native import model as cpp  # noqa: E402

INF = float("inf")
KINDS = {"rins", "crossover", "component", "mutation", "local_branching"}


def _problem(rng, m=60, n=80):
    """Binaries, some general integers and continuous columns; short rows."""
    A = sp.random(m, n, 0.06, "csr", random_state=np.random.default_rng(rng.randrange(1 << 30)),
                  data_rvs=lambda s: np.ones(s))
    ub = np.ones(n)
    ub[-20:-10] = 5
    integer = np.ones(n, bool)
    integer[-10:] = False
    inc = np.array([rng.randint(0, int(u)) for u in ub], float)
    return MipProblem(A, np.full(m, -INF), A @ inc + 1, np.zeros(n), ub, np.ones(n), integer), inc


def _changed(inc, y, cols):
    return sum(abs(inc[j] - y[j]) > 0.5 for j in cols)


@pytest.mark.parametrize("finished", [True, False])
@pytest.mark.parametrize("seed", range(10))
def test_neighbourhoods_hold_the_incumbent(seed, finished):
    rng = random.Random(seed)
    P, inc = _problem(rng)
    x = np.clip(inc + np.array([rng.choice([0, 0, 0.4]) for _ in inc]), P.lb, P.ub)
    other = inc.copy()
    other[:12] = 1 - other[:12]
    nbs = _fedmip.alns_neighbourhoods(cpp(P), x, inc, [other, inc], 25, finished)
    assert len(nbs) == 25 and {nb[0] for nb in nbs[:5]} == KINDS   # each once before any twice
    ints = np.flatnonzero(P.integer)
    size = {}
    for name, lb, ub, cols, coef, hi in nbs:
        lb, ub = np.array(lb), np.array(ub)
        assert np.all(inc >= lb) and np.all(inc <= ub)
        assert np.all(lb >= P.lb) and np.all(ub <= P.ub)
        fixed = ints[lb[ints] == ub[ints]]
        assert np.array_equal(lb[~P.integer], P.lb[~P.integer]) and np.array_equal(ub[~P.integer], P.ub[~P.integer])
        if name == "local_branching":
            assert len(fixed) == 0 and set(cols) == {j for j in ints if P.ub[j] == 1}
            assert float(np.dot(coef, inc[cols])) <= hi
            # the row counts the binaries that change
            r = None
            for k in range(len(cols) + 1):
                y = inc.copy()
                y[cols[:k]] = 1 - y[cols[:k]]
                if np.dot(coef, y[cols]) <= hi:
                    r = k
            assert r == hi - np.dot(coef, inc[cols]) and 3 <= r <= len(cols)
            size.setdefault(name, []).append(r)
        else:
            assert 0 < len(fixed) < len(ints) and len(cols) == 0
            size.setdefault(name, []).append(len(ints) - len(fixed))
        if name == "crossover" and len(fixed) <= len(ints) - 12:
            assert not set(fixed) & set(range(12))   # the solutions differ there
        if name == "rins" and len(fixed) <= np.sum(x[ints] == inc[ints]):
            assert np.all(x[fixed] == inc[fixed])
    for s in size.values():   # solved out: larger; out of budget: smaller
        assert all((b >= a) if finished else (b <= a) for a, b in zip(s, s[1:]))


def test_crossover_needs_solutions_that_differ():
    P, inc = _problem(random.Random(1))
    for pool in ([], [inc], [inc, inc]):
        assert "crossover" not in {nb[0] for nb in _fedmip.alns_neighbourhoods(cpp(P), inc, inc, pool, 12, True)}


def test_an_incumbent_outside_the_domain_leaves_that_column_open():
    P, inc = _problem(random.Random(2))
    inc[0] = 1.0
    Q = MipProblem(P.A, P.row_lo, P.row_hi, P.lb, P.ub.copy(), P.c, P.integer)
    Q.lb[1], Q.ub[1] = 0.0, 5.0
    inc[1] = 7.0   # fixed past by a reduced cost
    for name, lb, ub, *_ in _fedmip.alns_neighbourhoods(cpp(Q), inc, inc, [], 12, False):
        assert (lb[1], ub[1]) == (0.0, 5.0), name


@pytest.mark.parametrize("alns", [False, True])
@pytest.mark.parametrize("seed", range(20))
def test_the_optimum_stands(seed, alns):
    """Against enumeration, the neighbourhoods called at every node."""
    from test_mip_components import brute_opt, random_ip
    rng = random.Random(7000 + seed)
    P, _ = random_ip(rng, rng.randint(3, 6), rng.randint(5, 8), box=rng.choice([1, 2]))
    want = brute_opt(P)
    r = solve(P, time_limit=30, verbose=False, presolve=False, cut_rounds=0, alns=alns, rins_frequency=1,
              rins_total_share=1.0, fj=False, work_rate=1e6)
    assert r.status == "optimal" and r.objective == pytest.approx(want, abs=1e-6)
