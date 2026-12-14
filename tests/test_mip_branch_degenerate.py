"""Branching on degenerate and symmetric trees: the combined pseudocost prior
(pc_prior_combined), inference observations that count orbital fixings
(inference_symmetry) and the node-queue tie-break (branch_queue_tiebreak)
change only which candidate is branched on, never what is pruned. Every
solve must reach the plain solve's optimum."""
from __future__ import annotations

import random

import numpy as np
import pytest
import scipy.sparse as sp

from test_mip_components import random_ip

from fedhpc.mip import MipProblem, solve
from fedhpc.mip._native import _fedlp, _fedmip

pytestmark = pytest.mark.skipif(_fedmip is None or not hasattr(_fedmip, "solve") or _fedlp is None,
                                reason="_fedmip / _fedlp not built")

Q = dict(verbose=False, time_limit=30, gap_rel=1e-9)
# no heuristics: the tree has to find and prove the optimum
_ALL = dict(pc_prior_combined=True, inference_symmetry=True, branch_queue_tiebreak=True, heuristics=False)


def _bin_packing(rng, items, bins):
    """min sum y_b: each item in one bin, sum_i w_i x_ib <= C y_b. The bins
    are interchangeable (symmetry); the LP bound sum w / C is mostly
    fractional and dual degenerate."""
    w = [rng.randint(3, 9) for _ in range(items)]
    C = rng.randint(10, 16)
    n = items * bins + bins
    x = lambda i, b: i * bins + b
    y = lambda b: items * bins + b
    rows, lo, hi = [], [], []
    for i in range(items):
        r = np.zeros(n)
        for b in range(bins):
            r[x(i, b)] = 1.0
        rows.append(r), lo.append(1.0), hi.append(1.0)
    for b in range(bins):
        r = np.zeros(n)
        for i in range(items):
            r[x(i, b)] = w[i]
        r[y(b)] = -C
        rows.append(r), lo.append(-np.inf), hi.append(0.0)
    c = np.zeros(n)
    c[items * bins:] = 1.0
    return MipProblem(sp.csr_matrix(np.array(rows)), np.array(lo), np.array(hi), np.zeros(n), np.ones(n), c,
                      np.ones(n, dtype=bool))


def _random(seed):
    rng = random.Random(9500 + seed)
    P, _ = random_ip(rng, rng.randint(10, 16), rng.randint(18, 28), box=4, mixed=rng.random() < 0.5)
    return P


def _packing(seed):
    rng = random.Random(9600 + seed)
    return _bin_packing(rng, rng.randint(6, 9), rng.randint(4, 6))


@pytest.mark.parametrize("opts", [dict(pc_prior_combined=True, heuristics=False),
                                  dict(inference_symmetry=True, heuristics=False),
                                  dict(branch_queue_tiebreak=True, heuristics=False), _ALL,
                                  dict(_ALL, sb_adaptive=True)],
                         ids=["prior", "inference", "tiebreak", "all", "all+adaptive"])
@pytest.mark.parametrize("make", [_random, _packing], ids=["random", "packing"])
@pytest.mark.parametrize("seed", range(10))
def test_branching_variants_keep_the_optimum(seed, make, opts):
    P = make(seed)
    ref = solve(P, **Q)
    r = solve(P, **opts, **Q)
    assert r.status == ref.status
    if r.status == "optimal":
        assert r.objective == pytest.approx(ref.objective, rel=1e-6, abs=1e-6)
        assert P.is_feasible(r.x)


def test_symmetry_measurements_are_recorded():
    """The packing trees keep orbits at their nodes; the counters say how many."""
    tot = {"sym_root_orbit_cols": 0, "sym_orbit_nodes": 0, "sym_node_orbit_cols": 0}
    for s in range(10):
        st = solve(_packing(s), presolve=False, **_ALL, **Q).stats
        for k in tot:
            tot[k] += st.get(k, 0)
    assert tot["sym_root_orbit_cols"] > 0
    assert tot["sym_orbit_nodes"] > 0
    # stabilizers of branchings never have more orbit columns than the whole group
    assert tot["sym_node_orbit_cols"] <= tot["sym_root_orbit_cols"] * max(1, tot["sym_orbit_nodes"])
