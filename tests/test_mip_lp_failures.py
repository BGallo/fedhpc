"""Node LPs that fail numerically (search.hpp: the fallback split and the
unresolved leaves), by fault injection (FEDMIP_INJECT_LP_FAIL). Whatever
fails, the result must stay sound: "optimal" only with the true optimum,
"infeasible" only on an infeasible problem, the bound never above the
optimum; a leaf the search could not resolve leaves the status "numerical"
unless the cutoff closes it."""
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
DEEP = dict(heuristics=False, cut_rounds=0, restart=False, verbose=False, time_limit=60)


def _opt(P):
    pts = list(integer_points(P))
    return min(P.objective(p) for p in pts) if pts else None


def _tol(v):
    return 1e-6 * max(1.0, abs(v))


def _check_sound(P, r, want):
    """The result's claims hold against the enumerated optimum."""
    assert r.status in ("optimal", "infeasible", "numerical"), r.status
    if r.status == "infeasible":
        assert want is None
        return
    if want is None:
        assert r.status == "numerical" and r.x is None
        return
    if r.status == "optimal":
        assert r.objective == pytest.approx(want, rel=1e-4, abs=1e-6)
    if r.x is not None:
        assert P.is_feasible(r.x)
        assert r.objective >= want - _tol(want)
    assert r.bound <= want + 1e-4 * max(1.0, abs(want))


@pytest.mark.parametrize("seed", range(12))
def test_every_node_lp_fails_without_incumbent(seed, monkeypatch):
    """No heuristics, every node LP fails: no incumbent can appear, the
    fallback splits down to fixed leaves that stay unresolved. The status is
    "numerical" (it was "infeasible": the lost leaves were only checked when
    the status was still "optimal")."""
    monkeypatch.setenv("FEDMIP_INJECT_LP_FAIL", "every:1")
    rng = random.Random(7300 + seed)
    P, _ = random_ip(rng, rng.randint(2, 4), rng.randint(3, 5), box=rng.choice([1, 2]))
    want = _opt(P)
    r = solve(P, presolve=False, **DEEP)
    _check_sound(P, r, want)
    if r.status != "infeasible":   # (the root LP may prove infeasibility itself)
        assert r.status == "numerical"
        assert r.stats["unresolved_leaves"] > 0


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("spec", ["every:1", "every:2", "every:3"])
def test_node_lp_failures_with_incumbents(seed, spec, monkeypatch):
    """Heuristics on (incumbents before and during the tree), node LPs
    failing at every k-th node: sound results; the cutoff may close the
    unresolved leaves (then "optimal" with the true optimum)."""
    monkeypatch.setenv("FEDMIP_INJECT_LP_FAIL", spec)
    rng = random.Random(7400 + seed)
    P, _ = random_ip(rng, rng.randint(3, 6), rng.randint(4, 7), box=rng.choice([1, 2, 3]))
    want = _opt(P)
    r = solve(P, presolve=False, cut_rounds=0, restart=False, verbose=False, time_limit=60)
    _check_sound(P, r, want)
    if r.stats.get("unresolved_leaves", 0) and r.status == "optimal":
        assert r.objective == pytest.approx(want, rel=1e-4, abs=1e-6)


@pytest.mark.parametrize("k", [10, 30])
def test_cutoff_closes_unresolved_leaves(k, monkeypatch):
    """The first k tree nodes fail (no heuristics): their splits end in
    fixed leaves left unresolved at the root's bound; the nodes after them
    find incumbents. Where an incumbent's cutoff reaches the leaves' bound
    they close ("optimal", the true optimum); elsewhere "numerical". Both
    happen over the seeds, every result sound."""
    monkeypatch.setenv("FEDMIP_INJECT_LP_FAIL", "nodes:" + ",".join(map(str, range(1, k + 1))))
    seen = set()
    for seed in range(40):
        rng = random.Random(7400 + seed)
        P, _ = random_ip(rng, rng.randint(3, 6), rng.randint(4, 7), box=rng.choice([1, 2, 3]))
        want = _opt(P)
        r = solve(P, presolve=False, **DEEP)
        _check_sound(P, r, want)
        if r.stats.get("unresolved_leaves", 0) > 0:
            seen.add(r.status)
    assert seen == {"optimal", "numerical"}


# seeds whose first 15 tree nodes failing leave unresolved leaves before a
# tree restart (no heuristics: no root restart; node 25's incumbent fixes)
TREE_RESTART_SEEDS = [22, 27, 39, 56]


def _tree_restart_problem(seed):
    rng = random.Random(7800 + seed)
    return random_ip(rng, rng.randint(8, 12), rng.randint(14, 20), box=3)[0]


@pytest.mark.parametrize("seed", TREE_RESTART_SEEDS)
@pytest.mark.parametrize("node_limit", [None, 30, 40])
def test_unresolved_leaves_before_a_tree_restart(seed, node_limit, monkeypatch):
    """Unresolved leaves in the search a tree restart leaves: the bound it
    hands over (max'ed with the restarted search's) must include them. With
    a node limit the restarted search stops early and that bound is the one
    reported; it must not pass the optimum."""
    P = _tree_restart_problem(seed)
    ref = solve(P, presolve=False, cut_rounds=0, restart=False, heuristics=False, verbose=False, time_limit=60)
    assert ref.status == "optimal"
    want = ref.objective
    monkeypatch.setenv("FEDMIP_INJECT_LP_FAIL", "nodes:" + ",".join(map(str, range(1, 16))))
    monkeypatch.setenv("FEDMIP_INJECT_LP_FAIL_DEPTH", "0")
    kw = dict(node_limit=node_limit) if node_limit else {}
    r = solve(P, presolve=False, cut_rounds=0, restart=True, restart_min_fixed=0.0, heuristics=False, verbose=False,
              time_limit=60, **kw)
    assert r.stats.get("restart") and r.stats.get("unresolved_leaves", 0) > 0
    assert r.status in ("optimal", "node_limit", "numerical")
    if r.status == "optimal":
        assert r.objective == pytest.approx(want, rel=1e-4, abs=1e-6)
    assert r.bound <= want + 1e-6 * max(1.0, abs(want))


# seeds whose restarted searches (after root and tree restarts) branch
INSIDE_RESTART_SEEDS = [2, 7, 8, 9]


@pytest.mark.parametrize("seed", INSIDE_RESTART_SEEDS)
@pytest.mark.parametrize("spec", ["every:1", "every:2"])
def test_failures_inside_a_restart(seed, spec, monkeypatch):
    """Node LPs fail inside the restarted searches only (depth -1: any
    restart depth): sound against the uninjected optimum; unresolved leaves
    there leave the status "numerical"."""
    P = _tree_restart_problem(seed)
    ref = solve(P, presolve=False, cut_rounds=0, restart=False, heuristics=False, verbose=False, time_limit=60)
    assert ref.status == "optimal"
    want = ref.objective
    monkeypatch.setenv("FEDMIP_INJECT_LP_FAIL", spec)
    monkeypatch.setenv("FEDMIP_INJECT_LP_FAIL_DEPTH", "-1")
    r = solve(P, presolve=False, cut_rounds=0, restart=True, restart_min_fixed=0.0, heuristics=False, verbose=False,
              time_limit=60)
    assert r.stats.get("restart") and r.stats.get("lp_failures", 0) > 0
    assert r.status in ("optimal", "numerical")
    if r.status == "optimal":
        assert r.objective == pytest.approx(want, rel=1e-4, abs=1e-6)
    else:
        assert r.stats.get("unresolved_leaves", 0) > 0
    if r.x is not None:
        assert P.is_feasible(r.x) and r.objective >= want - _tol(want)
    assert r.bound <= want + 1e-6 * max(1.0, abs(want))


def _free_integers():
    """min x + y, 2x + 2y >= 5, |x - y| <= 3, x and y integers free in both
    directions: the LP optimum 2.5 is fractional, the integer one 3."""
    A = sp.csr_matrix(np.array([[2.0, 2.0], [1.0, -1.0]]))
    return MipProblem(A, np.array([5.0, -3.0]), np.array([INF, 3.0]), np.array([-INF, -INF]), np.array([INF, INF]),
                      np.array([1.0, 1.0]), np.ones(2, bool))


def test_failed_lp_with_a_free_integer_splits_inside_the_domain(monkeypatch):
    """The first tree node's LP fails with only free integers open: the
    split takes a finite pivot (x <= 0 | x >= 1). It took v = u - 1 = inf:
    a child x <= inf recreated the parent's domain, the other x >= inf."""
    monkeypatch.setenv("FEDMIP_INJECT_LP_FAIL", "nodes:1")
    P = _free_integers()
    r = solve(P, presolve=False, node_limit=10000, **DEEP)
    assert r.stats["lp_failures"] >= 1
    assert r.status == "optimal"
    assert r.objective == pytest.approx(3.0)
    assert r.nodes < 1000


def test_every_lp_failing_with_free_integers_terminates(monkeypatch):
    """Every node LP fails with free integers: the chain of splits on the
    unbounded columns is bounded by the depth; the result is "numerical"
    with a bound no better than the optimum."""
    monkeypatch.setenv("FEDMIP_INJECT_LP_FAIL", "every:1")
    P = _free_integers()
    r = solve(P, presolve=False, node_limit=200000, **DEEP)
    assert r.status == "numerical"
    assert r.bound <= 3.0 + 1e-9


@pytest.mark.parametrize("seed", TREE_RESTART_SEEDS + INSIDE_RESTART_SEEDS)
@pytest.mark.parametrize("spec,depth", [("every:2", "0"), ("nodes:" + ",".join(map(str, range(1, 16))), "0"),
                                        ("every:2", "-1"), ("every:1", "-1")])
def test_interrupted_during_recovery(seed, spec, depth, monkeypatch):
    """The run stopped by its work budget anywhere between the first failed
    node LP and the end, before and inside restarted searches: the open
    nodes and the unresolved leaves stay in the bound, which never passes
    the optimum, and only a finished search claims it."""
    P = _tree_restart_problem(seed)
    kw = dict(presolve=False, cut_rounds=0, restart_min_fixed=0.0, heuristics=False, verbose=False, time_limit=60)
    ref = solve(P, restart=False, **kw)
    assert ref.status == "optimal"
    want = ref.objective
    monkeypatch.setenv("FEDMIP_INJECT_LP_FAIL", spec)
    monkeypatch.setenv("FEDMIP_INJECT_LP_FAIL_DEPTH", depth)
    total = solve(P, restart=True, **kw).stats["work"]
    stopped = 0
    for k in range(1, 20):
        r = solve(P, restart=True, work_stop=True, work_limit=float(max(1, total * k // 20)), **kw)
        assert r.status in ("optimal", "time_limit", "numerical"), r.status
        stopped += r.status == "time_limit"
        if r.status == "optimal":
            assert r.objective == pytest.approx(want, rel=1e-4, abs=1e-6)
        if r.x is not None:
            assert P.is_feasible(r.x) and r.objective >= want - _tol(want)
        assert r.bound <= want + 1e-6 * max(1.0, abs(want))
    assert stopped > 0


def test_interruptions_reach_restarts_with_unresolved_leaves(monkeypatch):
    """The sweep above is not vacuous: some stops come in a restarted search
    with leaves of the search before it still unresolved."""
    monkeypatch.setenv("FEDMIP_INJECT_LP_FAIL", "nodes:" + ",".join(map(str, range(1, 16))))
    monkeypatch.setenv("FEDMIP_INJECT_LP_FAIL_DEPTH", "0")
    kw = dict(presolve=False, cut_rounds=0, restart=True, restart_min_fixed=0.0, heuristics=False, verbose=False,
              time_limit=60)
    seen = 0
    for seed in TREE_RESTART_SEEDS:
        P = _tree_restart_problem(seed)
        total = solve(P, **kw).stats["work"]
        for k in range(1, 20):
            r = solve(P, work_stop=True, work_limit=float(max(1, total * k // 20)), **kw)
            seen += bool(r.status == "time_limit" and r.stats.get("restart") and r.stats.get("unresolved_leaves"))
    assert seen > 0
