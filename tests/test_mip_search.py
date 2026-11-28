"""The C++ engines - the tree search alone (engine="tree": _fedmip.TreeSearch,
src/fedhpc/_ext/mip/search.hpp) and the whole solve (engine="cpp":
_fedmip.solve, solver.hpp) - against the Python one they replace
(engine="python") and against enumeration: same optima on pure and mixed
integer programs with deep trees (cuts and heuristics off), limits and
statuses, errors raised in Python callbacks, user heuristics, and the fedlp
model export the tree search rebuilds its LP from."""
from __future__ import annotations

import random

import numpy as np
import pytest

from test_mip_components import integer_points, random_ip

from fedhpc.mip._native import _fedlp, _fedmip

pytestmark = pytest.mark.skipif(_fedmip is None or not hasattr(_fedmip, "TreeSearch") or _fedlp is None,
                                reason="_fedmip / _fedlp not built")

DEEP = dict(heuristics=False, cut_rounds=0, restart=False, verbose=False, time_limit=30)


def _opt(P):
    pts = list(integer_points(P))
    return min(P.objective(p) for p in pts) if pts else None


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("presolve", [True, False])
def test_engines_match_enumeration(seed, presolve):
    from fedhpc.mip import solve
    rng = random.Random(9100 + seed)
    P, _ = random_ip(rng, rng.randint(3, 8), rng.randint(4, 9), box=rng.choice([1, 2, 3]))
    want = _opt(P)
    for engine in ("python", "tree", "cpp"):
        r = solve(P, engine=engine, presolve=presolve, **DEEP)
        if want is None:
            assert r.status == "infeasible", engine
            continue
        assert r.status == "optimal", engine
        assert r.objective == pytest.approx(want, abs=1e-6), engine
        assert P.is_feasible(r.x)


@pytest.mark.parametrize("seed", range(20))
def test_engines_agree_mixed(seed):
    """Mixed problems, everything on: both engines prove the same optimum,
    and their node counts stay of the same order (same rules, same tree up
    to propagation order and tie-breaks)."""
    from fedhpc.mip import solve
    rng = random.Random(9500 + seed)
    P, _ = random_ip(rng, rng.randint(6, 14), rng.randint(10, 24), box=rng.choice([2, 4, 7]), mixed=True)
    a = solve(P, engine="python", verbose=False, time_limit=30)
    for engine in ("tree", "cpp"):
        b = solve(P, engine=engine, verbose=False, time_limit=30)
        assert a.status == b.status
        if a.status == "optimal":
            assert b.objective == pytest.approx(a.objective, rel=1e-6, abs=1e-6)
            assert b.bound <= b.objective + 1e-6 * max(1, abs(b.objective))
            assert P.is_feasible(b.x)
            assert b.nodes <= 4 * a.nodes + 50


@pytest.mark.parametrize("seed", range(20))
def test_cpp_solve_takes_the_python_path(seed):
    """The whole solve in C++ is the Python solve's port: on small mixed
    problems the same root (cut rounds, cuts), the same heuristic hits and
    the same tree size, up to rare ties."""
    from fedhpc.mip import solve
    rng = random.Random(9800 + seed)
    P, _ = random_ip(rng, rng.randint(6, 12), rng.randint(10, 20), box=rng.choice([2, 4]), mixed=True)
    a = solve(P, engine="python", verbose=False, time_limit=30)
    b = solve(P, engine="cpp", verbose=False, time_limit=30)
    assert a.status == b.status
    if a.status != "optimal":
        return
    assert b.objective == pytest.approx(a.objective, rel=1e-6, abs=1e-6)
    assert b.stats["cut_rounds"] == a.stats["cut_rounds"]
    assert b.stats["cuts_added"] == a.stats["cuts_added"]
    assert b.stats["root_bound"] == pytest.approx(a.stats["root_bound"], rel=1e-9, abs=1e-9)
    assert b.stats["presolve"]["status"] == a.stats["presolve"]["status"]


def _branching_instance():
    """A seed whose tree has nodes with every heuristic and cut off."""
    from fedhpc.mip import solve
    for seed in range(200):
        rng = random.Random(7000 + seed)
        P, _ = random_ip(rng, 8, 14, box=5)
        r = solve(P, engine="tree", **DEEP)
        if r.status == "optimal" and r.nodes >= 20:
            return P, r
    pytest.skip("no branching instance")


@pytest.mark.parametrize("engine", ["tree", "cpp"])
def test_node_limit_and_stats(engine):
    from fedhpc.mip import solve
    P, _ = _branching_instance()
    full = solve(P, engine=engine, **DEEP)
    assert full.stats["search_engine"] == "cpp"
    assert full.stats["time"]["node_lp"] > 0
    r = solve(P, engine=engine, node_limit=3, **DEEP)
    assert r.status in ("node_limit", "optimal")
    if r.status == "node_limit":
        assert r.nodes == 3
        assert r.bound <= full.objective + 1e-6


def test_callback_errors_propagate(monkeypatch):
    """An exception in a Python callback (here the progress log) ends the
    search and reaches the caller unchanged."""
    from fedhpc.mip import solver as S
    P, _ = _branching_instance()

    def boom(self, msg, force=False):
        if msg.startswith("nodes"):
            raise KeyError("from the log callback")

    monkeypatch.setattr(S.MipSolver, "log", boom)
    with pytest.raises(KeyError, match="from the log callback"):
        S.solve(P, engine="tree", **{**DEEP, "verbose": True, "log_interval": 0.0})


@pytest.mark.parametrize("engine", ["python", "tree", "cpp"])
def test_user_heuristic_errors_propagate(engine):
    from fedhpc.mip import solve
    P, _ = _branching_instance()

    def boom(x, lb, ub):
        raise KeyError("from the user heuristic")

    with pytest.raises(KeyError, match="from the user heuristic"):
        solve(P, engine=engine, heuristic_callback=boom, callback_frequency=1, **DEEP)


@pytest.mark.parametrize("engine", ["python", "tree", "cpp"])
def test_user_heuristic_solutions_are_taken(engine):
    """A user heuristic that returns the optimum at its first call: the
    solve takes it (counted under "callback") and proves it."""
    from fedhpc.mip import solve
    P, full = _branching_instance()
    calls = []

    def oracle(x, lb, ub):
        calls.append(len(x))
        return None if len(calls) > 1 else full.x

    r = solve(P, engine=engine, heuristic_callback=oracle, callback_frequency=1, **{**DEEP, "presolve": False})
    assert calls and calls[0] == P.n
    assert r.status == "optimal" and r.objective == pytest.approx(full.objective)
    assert r.stats["heuristic_solutions"].get("callback", 0) == 1


def test_unknown_engine():
    from fedhpc.mip import solve
    P, _ = _branching_instance()
    with pytest.raises(ValueError):
        solve(P, engine="fortran", **DEEP)


@pytest.mark.parametrize("seed", range(15))
def test_fedlp_export_roundtrip(seed):
    """A model rebuilt from export_model() with the same basis is the same
    LP: optimal at once, same objective and point."""
    from fedhpc.mip.lp import LpRelaxation
    rng = random.Random(400 + seed)
    P, _ = random_ip(rng, rng.randint(3, 10), rng.randint(4, 15), box=4, mixed=True)
    lp = LpRelaxation(P)
    if lp.solve() != 0:
        return
    if seed % 2:   # with cut rows appended
        lp.add_rows([(np.arange(min(3, P.n)), np.ones(min(3, P.n)), -1e3, float(P.n * 10))])
        assert lp.solve() == 0
    T = _fedlp.Solver.from_model(lp.lp.export_model())
    rs, cs = lp.lp.get_basis()
    assert T.set_basis(rs, cs)
    assert T.solve() == 0
    assert T.stats()["iterations"] == 0
    assert T.objective == pytest.approx(lp.lp.objective, abs=1e-9)
    np.testing.assert_allclose(T.x(), lp.lp.x(), atol=1e-9)
    d = lp.lp.export_model()
    e = T.export_model()
    for k in d:
        np.testing.assert_array_equal(d[k], e[k])


@pytest.mark.parametrize("seed", range(30))
def test_tree_cuts_keep_the_optimum(seed):
    """Cuts separated in the tree (engine="cpp", tree_cut_frequency): the
    same optimum as enumeration, with rows appended under stored bases."""
    from fedhpc.mip import solve
    rng = random.Random(9300 + seed)
    P, _ = random_ip(rng, rng.randint(3, 8), rng.randint(4, 9), box=rng.choice([1, 2, 3]))
    want = _opt(P)
    r = solve(P, engine="cpp", tree_cut_frequency=1, tree_cut_max_depth=100, tree_cuts_per_round=5,
              **{**DEEP, "cut_rounds": 2})
    if want is None:
        assert r.status == "infeasible"
        return
    assert r.status == "optimal"
    assert r.objective == pytest.approx(want, abs=1e-6)


def test_tree_cuts_are_added():
    from fedhpc.mip import solve
    total = 0
    for seed in range(40):
        rng = random.Random(9300 + seed)
        P, _ = random_ip(rng, rng.randint(6, 10), rng.randint(8, 14), box=1)
        r = solve(P, engine="cpp", tree_cut_frequency=1, tree_cut_max_depth=100, **DEEP)
        total += r.stats.get("tree_cuts", 0)
    assert total > 0
