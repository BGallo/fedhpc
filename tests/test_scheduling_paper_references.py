"""Check the benchmark reproductions independently of the production engines."""
from ctypes import byref, c_int
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import pytest

from fedhpc import lp_backend


@pytest.fixture
def references(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import scheduling_backend_bench

    if not lp_backend.available("highs"):
        pytest.skip("HiGHS is unavailable")
    return scheduling_backend_bench


@pytest.fixture(scope="module")
def native_library_path(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("the independent reference pricer needs a C++ compiler")
    source = Path(__file__).resolve().parents[1] / "scripts" / "scheduling_reference_pricing.cpp"
    output = tmp_path_factory.mktemp("paper_pricing") / "reference.so"
    subprocess.run([compiler, "-std=c++17", "-O2", "-shared", "-fPIC",
                    str(source), "-o", str(output)], check=True)
    return output


def test_kramer_two_label_pricing_matches_full_state_dp(references, native_library_path):
    native = references.PricingLibrary(native_library_path)
    p, release, horizon = [2, 3, 2], [0, 1, 4], 13
    _, arcs, loss = references.normal_pattern_graph(p, release, horizon)
    start, finish, jobs = np.asarray(arcs, dtype=np.int32).T.copy()
    first = np.searchsorted(start, np.arange(horizon + 2)).astype(np.int32)
    idle = np.full(horizon + 1, -1, dtype=np.int32)
    for q, t in loss:
        idle[q] = t
    lo = np.asarray(release, dtype=np.int32)
    hi = np.asarray([7, 8, 11], dtype=np.int32)
    rng = np.random.default_rng(9)
    for _ in range(12):
        cost = rng.integers(-12, 9, size=len(arcs)).astype(float)

        @lru_cache
        def exact(t, last):
            if t == horizon:
                return 0.0
            candidates = [exact(idle[t], last)] if idle[t] > t else []
            candidates.extend(cost[a] + exact(finish[a], jobs[a])
                              for a in range(first[t], first[t + 1])
                              if jobs[a] != last and lo[jobs[a]] <= t <= hi[jobs[a]])
            return min(candidates, default=np.inf)

        path = np.empty(horizon + 1, dtype=np.int32)
        length = c_int()
        score = native.kramer(0, horizon, first, finish, jobs, idle, cost, lo, hi,
                              False, path, byref(length))
        assert score == exact(0, -1) == cost[path[:length.value]].sum()
        heuristic = native.kramer(0, horizon, first, finish, jobs, idle, cost, lo, hi,
                                  True, path, byref(length))
        visits = jobs[path[:length.value]]
        assert len(visits) == len(set(visits))
        assert heuristic >= score


@pytest.mark.parametrize("big_m", [20, 1e6])
def test_starburst_notebook_restriction_matches_known_optimum(references, big_m):
    p, r, machines, end, wait = [3, 3, 2], [0, 0, 0], 1, 20, 2
    model = references.starburst_whole_node(p, r, machines, end, wait, big_m)
    status, point = lp_backend.solve_highs_problem(model, time_limit=5.0)
    assert status == "optimal"
    assert model.objective(point) == pytest.approx(3.0)
    assert references.starburst_schedule_cost(p, r, machines, end, wait, point) == 3


def test_predecessor_price_handoff_matches_compact_arc_flow(references, native_library_path):
    from scheduling_paper_references import pessoa_branch_cut_handoff

    p, w, r, m, end = [4, 7, 3, 5, 2], [2, 1, 3, 2, 1], [0, 1, 2, 0, 4], 2, 23
    native = references.PricingLibrary(native_library_path)
    model = references.kramer_arc_flow(p, w, r, m, end)
    assert model.offset == sum(a * b for a, b in zip(w, p))
    assert min(model.c[model.integer]) == 0.0
    status, point = lp_backend.solve_highs_problem(model, time_limit=5.0)
    assert status == "optimal"
    inst = references.fed_instance(p, w, r, m, end)
    seeds = references.bpc.heuristic_schedules(inst)
    offset = sum(a * b for a, b in zip(w, r))
    predecessor = references.predecessor_time(p, w, r, m, end)
    status, value = pessoa_branch_cut_handoff(
        predecessor, p, r, m, end, seeds, references.seed_bound(inst, seeds, None, offset),
        native, time.monotonic() + 5, "highs", {})
    assert status == "optimal"
    assert value == pytest.approx(model.objective(point))
