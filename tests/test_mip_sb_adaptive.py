"""HiGHS-style adaptive strong branching (sb_adaptive): one direction a trial,
the best candidate re-picked after each, trial LP points bounding other
candidates' children. It changes only branching choices, never what is
pruned, so every solve must reach the plain solve's optimum."""
from __future__ import annotations

import random

import pytest

from test_mip_components import random_ip

from fedhpc.mip import solve
from fedhpc.mip._native import _fedlp, _fedmip

pytestmark = pytest.mark.skipif(_fedmip is None or not hasattr(_fedmip, "solve") or _fedlp is None,
                                reason="_fedmip / _fedlp not built")

Q = dict(verbose=False, time_limit=30, gap_rel=1e-9)   # exact optima: 1e-4 lets two solves differ
# no heuristics: the tree has to find and prove the optimum
_ADAPTIVE = dict(sb_adaptive=True, heuristics=False)


def _problem(seed):
    rng = random.Random(9300 + seed)
    P, _ = random_ip(rng, rng.randint(10, 16), rng.randint(18, 28), box=4, mixed=rng.random() < 0.5)
    return P


@pytest.mark.parametrize("seed", range(30))
def test_sb_adaptive_keeps_the_optimum(seed):
    P = _problem(seed)
    ref = solve(P, **Q)
    r = solve(P, **_ADAPTIVE, **Q)
    assert r.status == ref.status
    if r.status == "optimal":
        assert r.objective == pytest.approx(ref.objective, rel=1e-6, abs=1e-6)
        assert P.is_feasible(r.x)


def test_sb_adaptive_is_exercised():
    """(The solves above run trials and learn directions from other trials.)"""
    tot = {"sb_trials": 0, "sb_cross_bounded": 0}
    for s in range(30):
        st = solve(_problem(s), **_ADAPTIVE, **Q).stats
        for k in tot:
            tot[k] += st.get(k, 0)
    assert tot["sb_trials"] > 0
    assert tot["sb_cross_bounded"] > 0
