"""Node order and the tree's cut stash: plunge_rule=1 (SCIP's gap-relative
plunge), plunge_max_nodes (HiGHS's plunge length) and root_cuts_to_tree (the
root's dropped cut rows offered again in the tree) change only which node is
solved next and which globally valid rows the LP holds, so every solve must
reach the plain solve's optimum."""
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
