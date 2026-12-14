"""Cross-check the native scheduling backends without a Gurobi license."""
import math

import numpy as np
import pytest

from fedhpc import bpc, lp_backend, lpfirst

pytestmark = pytest.mark.skipif(
    not all(lp_backend.available(name) for name in ("fedlp", "fedmip", "highs")),
    reason="the sparse LP and MIP backends are required",
)


def test_fedmip_preserves_counts_and_cutoff():
    backend = lp_backend.make("fedmip", threads=1)
    backend.add_rows(np.array([2.0]), np.array([2.0]))
    backend.add_cols([3.0], [2.0], [True], [0, 1], [0], [1.0])
    assert backend.solve_mip(time_limit=5.0, cutoff=6.0, gap_abs=0.0) == "optimal"
    assert backend.col_values().tolist() == [2.0]
    assert backend.solve_mip(time_limit=5.0, cutoff=5.5, gap_abs=0.0) == "infeasible"
    assert not backend.has_solution()
    assert backend.solve_mip(time_limit=5.0, cutoff=math.inf, gap_abs=0.0) == "optimal"


def test_highs_masters_can_request_different_thread_counts():
    for threads in (2, 1, 2):
        backend = lp_backend.HighsBackend(threads)
        if not hasattr(backend.h, "resetThreadScheduler"):
            pytest.skip("HiGHS does not expose a thread-local scheduler reset")
        backend.add_rows(np.array([1.0]), np.array([1.0]))
        backend.add_cols([1.0], [2.0], [False], [0, 1], [0], [1.0])
        assert backend.solve_lp() == "optimal"


@pytest.mark.parametrize("master", ["fedlp", "highs"])
@pytest.mark.parametrize("heuristic_backend", ["fedmip", "highs"])
def test_bpc_sparse_masters_agree(weighted_fixed_cost_inst, master, heuristic_backend):
    inst = weighted_fixed_cost_inst
    weights = (1.0, 1.0)
    reference = bpc.solve_weighted_sum_bpc(
        inst, *weights, heuristic_time_limit=0.0,
        pricing=bpc.PricingOptions(master="fedlp", threads=1),
    )
    result = bpc.solve_weighted_sum_bpc(
        inst, *weights, heuristic_time_limit=0.5,
        pricing=bpc.PricingOptions(master=master, heuristic_backend=heuristic_backend, threads=1),
    )
    assert result.status == reference.status == "optimal"
    assert result.objective == pytest.approx(reference.objective)


def test_lpfirst_fedmip_capped_proof(trap_small):
    weights = (0.0, 1.0)
    minimum = lpfirst.solve_lpfirst(
        trap_small, 1.0, 0.0,
        options=lpfirst.LPFirstOptions(backend="highs", lp_threads=1, mip_threads=1),
    )
    assert minimum.status == "optimal"
    for cap, status in ((minimum.objective, "optimal"), (minimum.objective - 1.0, "infeasible")):
        options = dict(lp_threads=1, mip_threads=1, heuristics=False, tree=False, rmp_mip_time=0)
        ref = lpfirst.solve_lpfirst(trap_small, *weights, bound1_value=cap,
            seed_schedules=[minimum.assignment],
            options=lpfirst.LPFirstOptions(backend="highs", **options))
        res = lpfirst.solve_lpfirst(trap_small, *weights, bound1_value=cap,
            seed_schedules=[minimum.assignment],
            options=lpfirst.LPFirstOptions(backend="fedmip", **options))
        assert res.status == ref.status == status
        if res.assignment:
            trap_small.check_schedule(res.assignment)
            assert res.objective == pytest.approx(ref.objective)
