"""The strong-branching controller (sb_controller): the allowance follows what
the calls are worth, and the optimum never depends on it."""
from __future__ import annotations

import random

import pytest
from test_mip_components import random_ip

from fedhpc.mip import solve
from fedhpc.mip._native import _fedmip

INF = float("inf")


def test_yield():
    y = _fedmip.sb_yield
    assert y(4.0, 1.0, 1.0, 1.0) == pytest.approx(0.5)   # twice the geometric mean gain
    assert y(4e3, 1e3, 1e3, 1e3) == pytest.approx(0.5)   # whatever the objective's scale
    assert y(1.0, 1.0, 1.0, 1.0) == 0.0
    assert y(1.0, 1.0, 2.0, 2.0) == 0.0                  # a worse choice is worth nothing, not less
    assert y(0.0, 0.0, 0.0, 0.0) == 0.0                  # no gains: degenerate
    assert y(INF, 1.0, 1.0, 1.0) == 1.0


def test_the_share_falls_to_its_floor_and_recovers():
    f = _fedmip.sb_controller_shares
    down = f([0.0] * 200)
    assert down[0] > 0.9 and all(b <= a for a, b in zip(down, down[1:])) and down[-1] == pytest.approx(0.1)
    up = f([0.0] * 200 + [1.0] * 200)
    assert up[-1] > 0.95
    assert f([1.0] * 50) == [1.0] * 50
    assert f([0.3] * 300)[-1] == pytest.approx(0.3, abs=1e-3)


def _problem(seed):
    rng = random.Random(5100 + seed)
    P, _ = random_ip(rng, rng.randint(10, 16), rng.randint(18, 28), box=4, mixed=rng.random() < 0.5)
    return P


# (a start-up allowance small enough for the controller to act on small trees)
OPT = dict(verbose=False, time_limit=30, gap_rel=1e-9, heuristics=False, strong_budget_start=50)


@pytest.mark.parametrize("seed", range(30))
def test_the_optimum_stands(seed):
    P = _problem(seed)
    a, b = solve(P, sb_controller=False, **OPT), solve(P, sb_controller=True, **OPT)
    assert a.status == b.status
    if a.status == "optimal":
        assert b.objective == pytest.approx(a.objective, rel=1e-6, abs=1e-6) and P.is_feasible(b.x)


def test_it_is_exercised():
    withheld = calls = 0
    for s in range(30):
        st = solve(_problem(s), sb_controller=True, **OPT).stats
        withheld += st.get("sb_withheld") or 0
        n, y = st.get("sb_yield_n") or 0, st.get("sb_yield_sum") or 0.0
        assert 0.0 <= y <= n + 1e-9
        calls += n
    assert calls > 0 and withheld > 0
