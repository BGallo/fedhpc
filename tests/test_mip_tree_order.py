"""Node order, the tree's cut stash and strong branching's learning:
plunge_rule=1 (SCIP's gap-relative plunge), plunge_max_nodes (HiGHS's plunge
length), root_cuts_to_tree (the root's dropped cut rows offered again in the
tree), sb_learn (node bounds from every strong-branched candidate, integral
child points as solutions), sb_partial_lower (stopped children as gain lower
bounds) and restart_pseudocosts change only node order, valid rows, valid
bounds and branching choices, so every solve must reach the plain solve's
optimum."""
from __future__ import annotations

import random

import pytest

from test_mip_components import random_ip

from fedhpc.mip import solve
from fedhpc.mip._native import _fedlp, _fedmip

pytestmark = pytest.mark.skipif(_fedmip is None or not hasattr(_fedmip, "solve") or _fedlp is None,
                                reason="_fedmip / _fedlp not built")

Q = dict(verbose=False, time_limit=30, gap_rel=1e-9)
_VARIANTS = [
    dict(plunge_rule=1, heuristics=False),
    dict(plunge_rule=1, plunge_max_nodes=3, heuristics=False),
    dict(root_cuts_to_tree=True, cut_age_restore=True, tree_cut_adaptive=False, heuristics=False),
    # strong branching's by-products: node bounds from every tested
    # candidate (pruning at the cutoff), integral child points as solutions
    dict(sb_learn=True, heuristics=False),
    dict(sb_learn=True, sb_partial_lower=True, strong_iteration_limit=3, heuristics=False),
    dict(sb_learn=True, sb_partial_lower=True, restart_pseudocosts=True, restart_min_fixed=0.0, restart_tree_nodes=100),
]


def _problem(seed):
    rng = random.Random(9700 + seed)
    P, _ = random_ip(rng, rng.randint(10, 16), rng.randint(18, 28), box=4, mixed=rng.random() < 0.5)
    return P


@pytest.mark.parametrize("variant", range(len(_VARIANTS)))
@pytest.mark.parametrize("seed", range(20))
def test_tree_order_keeps_the_optimum(seed, variant):
    P = _problem(seed)
    ref = solve(P, **Q)
    r = solve(P, **_VARIANTS[variant], **Q)
    assert r.status == ref.status
    if r.status == "optimal":
        assert r.objective == pytest.approx(ref.objective, rel=1e-6, abs=1e-6)
        assert P.is_feasible(r.x)


def test_sb_learn_is_exercised():
    """(Node bounds from strong branching raise nodes and prune some.)"""
    tot = {"sb_node_bound": 0, "sb_node_pruned": 0, "br_sb": 0, "sb_partial": 0}
    for s in range(20):
        st = solve(_problem(s), **_VARIANTS[4], **Q).stats
        for k in tot:
            tot[k] += st.get(k, 0)
    assert tot["br_sb"] > 0 and tot["sb_node_bound"] > 0 and tot["sb_node_pruned"] > 0
    assert tot["sb_partial"] > 0
