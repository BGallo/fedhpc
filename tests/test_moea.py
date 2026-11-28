"""Tests for the NSGA-II and MOEA/D heuristic solvers.

Structure
─────────
Unit        Python-layer encoding helpers (_job_slots, _type_cap, _init_occ).
Validity    Structural invariants every returned Solution must satisfy.
KnownAnswer Exact Pareto-front recovery on the analytically solved 2×2 instance.
Reproducibility  Same seed → identical output.
EdgeCases   Infeasible instances, running jobs.
MipComparison  MOEA output not dominated by MIP optima; agrees on extreme points.
"""
import math

import pytest

# Pull shared helpers from conftest (importable because conftest is a plain module)
from conftest import (
    POS_CONGESTION_REFS,
    TRAP_INSTANCES,
    trap_small,
    capacity_violations,
    is_non_dominated_set,
    recompute_f1,
    recompute_f2,
    unique_front_points,
)

from fedhpc.data import Instance, InstanceType, Job, RunningJob
from fedhpc.moea import (
    _init_occ,
    _job_slots,
    _type_cap,
    moead_frontier,
    nsga2_frontier,
    nsga3_frontier,
    weighted_solve_dispatch,
    weighted_solve_memetic,
)

# ---------------------------------------------------------------------------
# Parametrization helpers
# ---------------------------------------------------------------------------

_BOTH = pytest.mark.parametrize(
    "frontier_fn,kwargs",
    [
        (nsga2_frontier, {"pop_size": 100, "n_gen": 200, "seed": 42}),
        (moead_frontier,  {"n_weights": 100, "n_gen": 200, "seed": 42}),
    ],
    ids=["nsga2", "moead"],
)

_BOTH_LIGHT = pytest.mark.parametrize(
    "frontier_fn,kwargs",
    [
        (nsga2_frontier, {"pop_size": 50, "n_gen": 100, "seed": 42}),
        (moead_frontier,  {"n_weights": 50, "n_gen": 100, "seed": 42}),
    ],
    ids=["nsga2", "moead"],
)


# ---------------------------------------------------------------------------
# Additional fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def single_job_inst():
    """One job, one free type with unlimited capacity → exactly one feasible assignment."""
    inst = Instance(
        jobs=[Job(id=0, arrival=0, exec_time=6, io_volume=0, cpu=2, mem=4, stor=10)],
        instance_types=[
            InstanceType(
                id=0, kind="on-prem", perf=1.0, io_time=0.0, deploy=0,
                cost_io=0.0, cost_vm=0.0, cost_stor=0.0,
                cpu=4, mem=8, stor=50, capacity=None,
            ),
        ],
        horizon=20,
    )
    inst.build()
    return inst


@pytest.fixture
def blocked_onprem_inst():
    """On-prem slot filled for entire horizon by a running job; new job must use cloud."""
    inst = Instance(
        jobs=[Job(id=0, arrival=0, exec_time=5, io_volume=0, cpu=2, mem=4, stor=10)],
        instance_types=[
            InstanceType(
                id=0, kind="on-prem", perf=1.0, io_time=0.0, deploy=0,
                cost_io=0.0, cost_vm=0.0, cost_stor=0.0,
                cpu=4, mem=8, stor=50, capacity=1,
            ),
            InstanceType(
                id=1, kind="cloud", perf=1.0, io_time=0.0, deploy=0,
                cost_io=0.0, cost_vm=5.0, cost_stor=0.0,
                cpu=4, mem=8, stor=50, capacity=None,
            ),
        ],
        horizon=20,
        running_jobs=[RunningJob(id=99, type_id=0, end=20)],
    )
    inst.build()
    return inst


@pytest.fixture
def partial_block_inst():
    """On-prem blocked until t=5; new job can run on on-prem from t=5 onward."""
    inst = Instance(
        jobs=[Job(id=0, arrival=0, exec_time=5, io_volume=0, cpu=2, mem=4, stor=10)],
        instance_types=[
            InstanceType(
                id=0, kind="on-prem", perf=1.0, io_time=0.0, deploy=0,
                cost_io=0.0, cost_vm=0.0, cost_stor=0.0,
                cpu=4, mem=8, stor=50, capacity=1,
            ),
        ],
        horizon=20,
        running_jobs=[RunningJob(id=99, type_id=0, end=5)],
    )
    inst.build()
    return inst


# ---------------------------------------------------------------------------
# Encoding unit tests
# ---------------------------------------------------------------------------

class TestEncoding:
    """Pure-Python layer: verify that Instance data is correctly flattened for C++."""

    def test_job_slots_count_equals_sum_of_T_jm(self, known_pareto_inst):
        inst = known_pareto_inst
        slots = _job_slots(inst)
        for i, j in enumerate(inst.jobs):
            expected = sum(len(inst.T[j.id, m_id]) for m_id in inst.F[j.id])
            assert len(slots[i]) == expected

    def test_job_slots_type_id_in_feasible_set(self, known_pareto_inst):
        inst = known_pareto_inst
        for i, j in enumerate(inst.jobs):
            for m_id, t, p_occ, f1c, cost in _job_slots(inst)[i]:
                assert m_id in inst.F[j.id]

    def test_job_slots_start_time_in_T_jm(self, known_pareto_inst):
        inst = known_pareto_inst
        for i, j in enumerate(inst.jobs):
            for m_id, t, p_occ, f1c, cost in _job_slots(inst)[i]:
                assert t in inst.T[j.id, m_id]

    def test_job_slots_p_occ_matches_instance(self, known_pareto_inst):
        inst = known_pareto_inst
        for i, j in enumerate(inst.jobs):
            for m_id, t, p_occ, f1c, cost in _job_slots(inst)[i]:
                assert p_occ == inst.p_occ[j.id, m_id]

    def test_job_slots_f1_contrib_is_t_plus_pocc_minus_arrival(self, known_pareto_inst):
        inst = known_pareto_inst
        for i, j in enumerate(inst.jobs):
            for m_id, t, p_occ, f1c, cost in _job_slots(inst)[i]:
                assert f1c == pytest.approx(t + p_occ - j.arrival)

    def test_job_slots_cost_matches_c_dict(self, known_pareto_inst):
        inst = known_pareto_inst
        for i, j in enumerate(inst.jobs):
            for m_id, t, p_occ, f1c, cost in _job_slots(inst)[i]:
                assert cost == pytest.approx(inst.c[j.id, m_id])

    def test_job_slots_arrival_constraint_encoded(self, known_pareto_inst):
        """All start times must satisfy t >= ceil(arrival)."""
        inst = known_pareto_inst
        for i, j in enumerate(inst.jobs):
            a_min = math.ceil(j.arrival)
            for m_id, t, p_occ, f1c, cost in _job_slots(inst)[i]:
                assert t >= a_min

    def test_job_slots_horizon_constraint_encoded(self, known_pareto_inst):
        """All start times must satisfy t + p_occ <= horizon."""
        inst = known_pareto_inst
        for i, j in enumerate(inst.jobs):
            for m_id, t, p_occ, f1c, cost in _job_slots(inst)[i]:
                assert t + p_occ <= inst.horizon

    def test_type_cap_unlimited_becomes_minus_one(self, known_pareto_inst):
        inst = known_pareto_inst
        cap = _type_cap(inst)
        for m in inst.instance_types:
            if m.capacity is None:
                assert cap[m.id] == -1

    def test_type_cap_finite_preserved(self, known_pareto_inst):
        inst = known_pareto_inst
        cap = _type_cap(inst)
        for m in inst.instance_types:
            if m.capacity is not None:
                assert cap[m.id] == m.capacity

    def test_type_cap_list_covers_all_type_ids(self, known_pareto_inst):
        inst = known_pareto_inst
        cap = _type_cap(inst)
        for m in inst.instance_types:
            assert m.id < len(cap)

    def test_init_occ_empty_when_no_running_jobs(self, known_pareto_inst):
        assert _init_occ(known_pareto_inst) == []

    def test_init_occ_matches_inst_occupied(self, partial_block_inst):
        inst = partial_block_inst
        occ_list = _init_occ(inst)
        occ_dict = {(m, t): cnt for m, t, cnt in occ_list}
        assert occ_dict == {k: v for k, v in inst.occupied.items()}

    def test_init_occ_covers_all_blocked_slots(self, partial_block_inst):
        inst = partial_block_inst
        occ_list = _init_occ(inst)
        blocked_slots = {(0, t) for t in range(5)}  # running job ends at 5
        returned_slots = {(m, t) for m, t, cnt in occ_list}
        assert blocked_slots <= returned_slots


# ---------------------------------------------------------------------------
# Output validity — structural invariants
# ---------------------------------------------------------------------------

class TestOutputValidity:
    """Every Solution in the output must pass all structural correctness checks."""

    @_BOTH
    def test_returns_non_empty_list(self, frontier_fn, kwargs, known_pareto_inst):
        assert len(frontier_fn(known_pareto_inst, **kwargs)) > 0

    @_BOTH
    def test_all_jobs_assigned(self, frontier_fn, kwargs, known_pareto_inst):
        inst = known_pareto_inst
        expected_ids = {j.id for j in inst.jobs}
        for s in frontier_fn(inst, **kwargs):
            assert set(s.assignment.keys()) == expected_ids

    @_BOTH
    def test_assignment_completion_keys_match_jobs(self, frontier_fn, kwargs, known_pareto_inst):
        inst = known_pareto_inst
        expected_ids = {j.id for j in inst.jobs}
        for s in frontier_fn(inst, **kwargs):
            assert set(s.completion.keys()) == expected_ids

    @_BOTH
    def test_assigned_type_is_resource_feasible(self, frontier_fn, kwargs, known_pareto_inst):
        inst = known_pareto_inst
        for s in frontier_fn(inst, **kwargs):
            for jid, (mid, t) in s.assignment.items():
                assert mid in inst.F[jid], f"job {jid} → infeasible type {mid}"

    @_BOTH
    def test_start_time_in_T_jm(self, frontier_fn, kwargs, known_pareto_inst):
        inst = known_pareto_inst
        for s in frontier_fn(inst, **kwargs):
            for jid, (mid, t) in s.assignment.items():
                assert t in inst.T[jid, mid], f"job {jid}: t={t} not in T[{jid},{mid}]"

    @_BOTH
    def test_arrival_constraint_respected(self, frontier_fn, kwargs, known_pareto_inst):
        inst = known_pareto_inst
        for s in frontier_fn(inst, **kwargs):
            for j in inst.jobs:
                _, t = s.assignment[j.id]
                assert t >= math.ceil(j.arrival), (
                    f"job {j.id} starts at {t} before arrival {j.arrival}"
                )

    @_BOTH
    def test_completion_within_horizon(self, frontier_fn, kwargs, known_pareto_inst):
        inst = known_pareto_inst
        for s in frontier_fn(inst, **kwargs):
            for jid, c in s.completion.items():
                assert c <= inst.horizon, f"job {jid} completes at {c} > H={inst.horizon}"

    @_BOTH
    def test_completion_equals_start_plus_p_occ(self, frontier_fn, kwargs, known_pareto_inst):
        inst = known_pareto_inst
        for s in frontier_fn(inst, **kwargs):
            for jid, (mid, t) in s.assignment.items():
                assert s.completion[jid] == t + inst.p_occ[jid, mid]

    @_BOTH
    def test_f1_matches_recomputed_from_assignment(self, frontier_fn, kwargs, known_pareto_inst):
        inst = known_pareto_inst
        for s in frontier_fn(inst, **kwargs):
            assert s.f1 == pytest.approx(recompute_f1(inst, s), abs=1e-6)

    @_BOTH
    def test_f2_matches_recomputed_from_assignment(self, frontier_fn, kwargs, known_pareto_inst):
        inst = known_pareto_inst
        for s in frontier_fn(inst, **kwargs):
            assert s.f2 == pytest.approx(recompute_f2(inst, s), abs=1e-6)

    @_BOTH
    def test_f1_non_negative(self, frontier_fn, kwargs, known_pareto_inst):
        for s in frontier_fn(known_pareto_inst, **kwargs):
            assert s.f1 >= -1e-9

    @_BOTH
    def test_f2_non_negative(self, frontier_fn, kwargs, known_pareto_inst):
        for s in frontier_fn(known_pareto_inst, **kwargs):
            assert s.f2 >= -1e-9

    @_BOTH
    def test_no_capacity_violations(self, frontier_fn, kwargs, known_pareto_inst):
        inst = known_pareto_inst
        for s in frontier_fn(inst, **kwargs):
            viols = capacity_violations(inst, s)
            assert viols == [], f"Capacity violated at {viols}"

    @_BOTH
    def test_output_is_non_dominated_set(self, frontier_fn, kwargs, known_pareto_inst):
        sols = frontier_fn(known_pareto_inst, **kwargs)
        assert is_non_dominated_set(sols), "Output contains a dominated solution"

    @_BOTH
    def test_status_field_is_heuristic(self, frontier_fn, kwargs, known_pareto_inst):
        for s in frontier_fn(known_pareto_inst, **kwargs):
            assert s.status == "heuristic"

    @_BOTH
    def test_objective_field_is_none(self, frontier_fn, kwargs, known_pareto_inst):
        """The scalarised MIP objective has no meaning for MOEA solutions."""
        for s in frontier_fn(known_pareto_inst, **kwargs):
            assert s.objective is None


# ---------------------------------------------------------------------------
# Known-answer tests
# ---------------------------------------------------------------------------

class TestKnownAnswer:
    """Exact verification against the analytically solved 2×2 instance.

    Known Pareto front:
        (f1=10, f2=100)  — both on cloud
        (f1=15, f2= 50)  — one cloud + one on-prem
        (f1=30, f2=  0)  — both on-prem (sequential)
    """

    @_BOTH
    def test_finds_all_three_pareto_points(self, frontier_fn, kwargs,
                                            known_pareto_inst, known_pareto_front):
        sols = frontier_fn(known_pareto_inst, **kwargs)
        found = unique_front_points(sols)
        assert found == known_pareto_front, f"Expected {known_pareto_front}, got {found}"

    @_BOTH
    def test_minimum_turnaround_value_is_10(self, frontier_fn, kwargs, known_pareto_inst):
        sols = frontier_fn(known_pareto_inst, **kwargs)
        assert min(s.f1 for s in sols) == pytest.approx(10.0)

    @_BOTH
    def test_minimum_cost_value_is_0(self, frontier_fn, kwargs, known_pareto_inst):
        sols = frontier_fn(known_pareto_inst, **kwargs)
        assert min(s.f2 for s in sols) == pytest.approx(0.0, abs=1e-9)

    @_BOTH
    def test_interior_pareto_point_f1_15_f2_50(self, frontier_fn, kwargs, known_pareto_inst):
        sols = frontier_fn(known_pareto_inst, **kwargs)
        assert any(round(s.f1) == 15 and round(s.f2) == 50 for s in sols)

    @_BOTH
    def test_min_turnaround_assignment_uses_only_cloud(self, frontier_fn, kwargs,
                                                        known_pareto_inst):
        """f1=10 requires both jobs on type 1 (cloud, perf=2, p_occ=5)."""
        inst = known_pareto_inst
        sols = frontier_fn(inst, **kwargs)
        min_sol = min(sols, key=lambda s: s.f1)
        assert round(min_sol.f1) == 10
        for jid, (mid, _) in min_sol.assignment.items():
            assert mid == 1, f"Expected cloud (type 1), got type {mid} for job {jid}"

    @_BOTH
    def test_zero_cost_assignment_uses_only_onprem(self, frontier_fn, kwargs,
                                                    known_pareto_inst):
        """f2=0 requires all jobs on type 0 (on-prem, free)."""
        inst = known_pareto_inst
        sols = frontier_fn(inst, **kwargs)
        zero_cost = [s for s in sols if s.f2 == pytest.approx(0.0, abs=1e-9)]
        assert len(zero_cost) > 0, "No zero-cost solution found"
        for s in zero_cost:
            for mid, _ in s.assignment.values():
                assert mid == 0, f"Expected on-prem (type 0), got type {mid}"

    @_BOTH
    def test_no_solution_dominated_by_known_optimal(self, frontier_fn, kwargs,
                                                      known_pareto_inst, known_pareto_front):
        """No MOEA solution should be strictly dominated by any known Pareto point."""
        sols = frontier_fn(known_pareto_inst, **kwargs)
        for s in sols:
            for (kf1, kf2) in known_pareto_front:
                dominated = kf1 <= s.f1 and kf2 <= s.f2 and (kf1 < s.f1 or kf2 < s.f2)
                assert not dominated, (
                    f"MOEA solution ({s.f1},{s.f2}) dominated by known point ({kf1},{kf2})"
                )


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

class TestReproducibility:
    @_BOTH_LIGHT
    def test_same_seed_gives_identical_front(self, frontier_fn, kwargs, known_pareto_inst):
        r1 = frontier_fn(known_pareto_inst, **kwargs)
        r2 = frontier_fn(known_pareto_inst, **kwargs)
        assert unique_front_points(r1) == unique_front_points(r2)

    def test_nsga2_different_seeds_both_valid(self, known_pareto_inst):
        r0 = nsga2_frontier(known_pareto_inst, pop_size=20, n_gen=10, seed=7)
        r1 = nsga2_frontier(known_pareto_inst, pop_size=20, n_gen=10, seed=13)
        assert is_non_dominated_set(r0)
        assert is_non_dominated_set(r1)

    def test_moead_different_seeds_both_valid(self, known_pareto_inst):
        r0 = moead_frontier(known_pareto_inst, n_weights=20, n_gen=10, seed=7)
        r1 = moead_frontier(known_pareto_inst, n_weights=20, n_gen=10, seed=13)
        assert is_non_dominated_set(r0)
        assert is_non_dominated_set(r1)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    @_BOTH_LIGHT
    def test_single_job_single_type_one_pareto_point(self, frontier_fn, kwargs,
                                                      single_job_inst):
        sols = frontier_fn(single_job_inst, **kwargs)
        assert len(sols) == 1
        s = sols[0]
        assert set(s.assignment.keys()) == {0}

    def test_nsga2_globally_infeasible_returns_empty(self):
        """3 jobs, capacity=2, all forced to t=0 → infeasible → []."""
        inst = Instance(
            jobs=[
                Job(id=i, arrival=0, exec_time=10, io_volume=0, cpu=1, mem=1, stor=1)
                for i in range(3)
            ],
            instance_types=[
                InstanceType(
                    id=0, kind="on-prem", perf=1.0, io_time=0.0, deploy=0,
                    cost_io=0.0, cost_vm=0.0, cost_stor=0.0,
                    cpu=4, mem=8, stor=50, capacity=2,
                ),
            ],
            horizon=10,
        )
        inst.build()
        sols = nsga2_frontier(inst, pop_size=50, n_gen=100, seed=0)
        assert sols == [], f"Expected empty list for infeasible instance, got {len(sols)} solutions"

    def test_moead_globally_infeasible_returns_empty(self):
        inst = Instance(
            jobs=[
                Job(id=i, arrival=0, exec_time=10, io_volume=0, cpu=1, mem=1, stor=1)
                for i in range(3)
            ],
            instance_types=[
                InstanceType(
                    id=0, kind="on-prem", perf=1.0, io_time=0.0, deploy=0,
                    cost_io=0.0, cost_vm=0.0, cost_stor=0.0,
                    cpu=4, mem=8, stor=50, capacity=2,
                ),
            ],
            horizon=10,
        )
        inst.build()
        sols = moead_frontier(inst, n_weights=50, n_gen=100, seed=0)
        assert sols == []

    @_BOTH
    def test_running_job_fills_horizon_forces_cloud(self, frontier_fn, kwargs,
                                                     blocked_onprem_inst):
        """On-prem occupied for entire horizon; every solution must use cloud."""
        inst = blocked_onprem_inst
        sols = frontier_fn(inst, **kwargs)
        assert len(sols) > 0
        for s in sols:
            mid, _ = s.assignment[0]
            assert mid == 1, f"Expected cloud (type 1); got type {mid}"

    @_BOTH
    def test_running_job_partial_block_no_capacity_violation(self, frontier_fn, kwargs,
                                                              partial_block_inst):
        """Running job frees at t=5; new job may start on-prem at t≥5."""
        inst = partial_block_inst
        sols = frontier_fn(inst, **kwargs)
        assert len(sols) > 0
        for s in sols:
            viols = capacity_violations(inst, s)
            assert viols == [], f"Capacity violated: {viols}"


# ---------------------------------------------------------------------------
# End-to-end comparison with MIP
# ---------------------------------------------------------------------------

class TestMipComparison:
    """MOEA solutions must be feasible and agree with exact MIP solutions."""

    @_BOTH
    def test_extreme_turnaround_matches_mip(self, frontier_fn, kwargs, known_pareto_inst):
        """MOEA best f1 must equal MIP's optimal f1 on the known-answer instance."""
        from fedhpc.model import solve_f1
        mip_f1 = solve_f1(known_pareto_inst, OutputFlag=0).f1
        sols = frontier_fn(known_pareto_inst, **kwargs)
        assert min(s.f1 for s in sols) == pytest.approx(mip_f1, abs=1e-4)

    @_BOTH
    def test_extreme_cost_matches_mip(self, frontier_fn, kwargs, known_pareto_inst):
        """MOEA best f2 must equal MIP's optimal f2 on the known-answer instance."""
        from fedhpc.model import solve_f2
        mip_f2 = solve_f2(known_pareto_inst, OutputFlag=0).f2
        sols = frontier_fn(known_pareto_inst, **kwargs)
        assert min(s.f2 for s in sols) == pytest.approx(mip_f2, abs=1e-4)

    def test_small_json_nsga2_all_constraints_satisfied(self):
        """All NSGA-II solutions on trap_small must be feasible."""
        inst = trap_small()
        sols = nsga2_frontier(inst, pop_size=100, n_gen=200, seed=42)
        assert len(sols) > 0
        for s in sols:
            assert capacity_violations(inst, s) == []
            assert recompute_f1(inst, s) == pytest.approx(s.f1, abs=1e-6)
            assert recompute_f2(inst, s) == pytest.approx(s.f2, abs=1e-6)

    def test_small_json_moead_all_constraints_satisfied(self):
        """All MOEA/D solutions on trap_small must be feasible."""
        inst = trap_small()
        sols = moead_frontier(inst, n_weights=100, n_gen=200, seed=42)
        assert len(sols) > 0
        for s in sols:
            assert capacity_violations(inst, s) == []
            assert recompute_f1(inst, s) == pytest.approx(s.f1, abs=1e-6)
            assert recompute_f2(inst, s) == pytest.approx(s.f2, abs=1e-6)

    def test_nsga2_output_non_dominated_on_small_json(self):
        inst = trap_small()
        sols = nsga2_frontier(inst, pop_size=100, n_gen=200, seed=42)
        assert is_non_dominated_set(sols)

    def test_moead_output_non_dominated_on_small_json(self):
        inst = trap_small()
        sols = moead_frontier(inst, n_weights=100, n_gen=200, seed=42)
        assert is_non_dominated_set(sols)


# ---------------------------------------------------------------------------
# MOEA/D bounded replacement (max_replace / nr)
# ---------------------------------------------------------------------------

class TestMoeadMaxReplace:
    """Correctness invariants must hold for every max_replace setting.

    max_replace=-1 must reproduce the original unbounded-replacement output
    exactly (same seed → same RNG draws, since capping is skipped entirely).
    Bounded settings (< neighborhood_size) introduce an extra shuffle draw
    per parent, so they are checked for validity, not bit-for-bit equality.
    """

    _MAX_REPLACE_VALUES = [-1, 1, 5, 10, 20]  # 20 == neighborhood_size (no-op cap)

    @pytest.mark.parametrize("max_replace", _MAX_REPLACE_VALUES)
    def test_valid_and_non_dominated_on_known_instance(self, max_replace,
                                                        known_pareto_inst):
        inst = known_pareto_inst
        sols = moead_frontier(inst, n_weights=50, n_gen=100,
                              neighborhood_size=20, max_replace=max_replace, seed=42)
        assert len(sols) > 0
        assert is_non_dominated_set(sols)
        for s in sols:
            assert set(s.assignment.keys()) == {j.id for j in inst.jobs}
            assert capacity_violations(inst, s) == []
            assert recompute_f1(inst, s) == pytest.approx(s.f1, abs=1e-6)
            assert recompute_f2(inst, s) == pytest.approx(s.f2, abs=1e-6)

    @pytest.mark.parametrize("max_replace", _MAX_REPLACE_VALUES)
    def test_no_solution_dominated_by_known_optimal(self, max_replace,
                                                     known_pareto_inst,
                                                     known_pareto_front):
        sols = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100,
                              neighborhood_size=20, max_replace=max_replace, seed=42)
        for s in sols:
            for (kf1, kf2) in known_pareto_front:
                dominated = kf1 <= s.f1 and kf2 <= s.f2 and (kf1 < s.f1 or kf2 < s.f2)
                assert not dominated, (
                    f"max_replace={max_replace}: solution ({s.f1},{s.f2}) "
                    f"dominated by known point ({kf1},{kf2})"
                )

    def test_default_matches_explicit_max_replace_5(self, known_pareto_inst):
        """moead_frontier's default (5) must be bit-for-bit identical to
        passing max_replace=5 explicitly — chosen via A/B benchmark as the
        new default; -1 (original unbounded replacement) remains available
        explicitly."""
        explicit = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100,
                                  neighborhood_size=20, max_replace=5, seed=42)
        default = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100,
                                 neighborhood_size=20, seed=42)
        assert unique_front_points(explicit) == unique_front_points(default)

    def test_unbounded_still_reachable_via_max_replace_negative_one(
            self, known_pareto_inst):
        """max_replace=-1 must still reproduce the original unbounded
        replacement loop (no shuffle draws), independent of the new default."""
        sols = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100,
                              neighborhood_size=20, max_replace=-1, seed=42)
        assert len(sols) > 0
        assert is_non_dominated_set(sols)

    @pytest.mark.parametrize("max_replace", [1, 5, 10])
    def test_same_seed_gives_identical_front(self, max_replace, known_pareto_inst):
        r1 = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100,
                            neighborhood_size=20, max_replace=max_replace, seed=42)
        r2 = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100,
                            neighborhood_size=20, max_replace=max_replace, seed=42)
        assert unique_front_points(r1) == unique_front_points(r2)

    def test_valid_on_small_json(self):
        inst = trap_small()
        sols = moead_frontier(inst, n_weights=100, n_gen=200,
                              neighborhood_size=20, max_replace=5, seed=42)
        assert len(sols) > 0
        assert is_non_dominated_set(sols)
        for s in sols:
            assert capacity_violations(inst, s) == []


# ---------------------------------------------------------------------------
# MOEA/D scalarised local search (scalar_ls_interval)
# ---------------------------------------------------------------------------

class TestMoeadScalarLS:
    """Correctness invariants for every scalar_ls_interval setting.

    scalar_ls_interval == 0 disables the scalarised polish and must reproduce
    the pre-change output byte-for-byte (it is the raw _ext.moead default).
    < 0 (the moead_frontier default, -30) runs a two-pass final-population
    polish along each subproblem's weight direction, emitting the polished
    points alongside the unpolished ones; > 0 adds an in-loop pass. Non-zero
    settings are checked for validity + determinism, not bit-for-bit equality.
    """

    _VALUES = [0, -8, -30, 25]

    @pytest.mark.parametrize("scalar_ls_interval", _VALUES)
    def test_valid_and_non_dominated(self, scalar_ls_interval, known_pareto_inst):
        inst = known_pareto_inst
        sols = moead_frontier(inst, n_weights=50, n_gen=100, neighborhood_size=20,
                              scalar_ls_interval=scalar_ls_interval, seed=42)
        assert len(sols) > 0
        assert is_non_dominated_set(sols)
        for s in sols:
            assert set(s.assignment.keys()) == {j.id for j in inst.jobs}
            assert capacity_violations(inst, s) == []
            assert recompute_f1(inst, s) == pytest.approx(s.f1, abs=1e-6)
            assert recompute_f2(inst, s) == pytest.approx(s.f2, abs=1e-6)

    @pytest.mark.parametrize("scalar_ls_interval", _VALUES)
    def test_no_solution_dominated_by_known_optimal(self, scalar_ls_interval,
                                                    known_pareto_inst,
                                                    known_pareto_front):
        sols = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100,
                              neighborhood_size=20,
                              scalar_ls_interval=scalar_ls_interval, seed=42)
        for s in sols:
            for (kf1, kf2) in known_pareto_front:
                dominated = kf1 <= s.f1 and kf2 <= s.f2 and (kf1 < s.f1 or kf2 < s.f2)
                assert not dominated, (
                    f"scalar_ls_interval={scalar_ls_interval}: solution "
                    f"({s.f1},{s.f2}) dominated by known point ({kf1},{kf2})"
                )

    @pytest.mark.parametrize("scalar_ls_interval", [-8, -30, 25])
    def test_same_seed_gives_identical_front(self, scalar_ls_interval,
                                             known_pareto_inst):
        r1 = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100,
                            neighborhood_size=20,
                            scalar_ls_interval=scalar_ls_interval, seed=42)
        r2 = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100,
                            neighborhood_size=20,
                            scalar_ls_interval=scalar_ls_interval, seed=42)
        assert unique_front_points(r1) == unique_front_points(r2)

    def test_default_matches_explicit_minus_30(self, known_pareto_inst):
        """moead_frontier's default (-30) must be bit-for-bit identical to
        passing scalar_ls_interval=-30 explicitly — chosen via A/B benchmark
        (IGD -13%% on the 964-job instance, eps+ unchanged, no regression on
        the small/medium/large exact fronts). 0 (the pre-change dominance-only
        path) remains reachable explicitly."""
        explicit = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100,
                                  neighborhood_size=20, scalar_ls_interval=-30,
                                  seed=42)
        default = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100,
                                 neighborhood_size=20, seed=42)
        assert unique_front_points(explicit) == unique_front_points(default)

    def test_disabled_path_reachable_via_zero(self, known_pareto_inst):
        """scalar_ls_interval=0 must still run the original dominance-only
        extraction path (no scalarised polish), independent of the new
        default."""
        sols = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100,
                              neighborhood_size=20, scalar_ls_interval=0, seed=42)
        assert len(sols) > 0
        assert is_non_dominated_set(sols)


# ---------------------------------------------------------------------------
# Annealed mutation rate (p_mut_start / p_mut_end)
# ---------------------------------------------------------------------------

_ANNEAL_BOTH = pytest.mark.parametrize(
    "frontier_fn,kwargs",
    [
        (nsga2_frontier, {"pop_size": 50, "n_gen": 100, "seed": 42}),
        (nsga3_frontier, {"pop_size": 50, "n_divisions": 49, "n_gen": 100, "seed": 42}),
        (moead_frontier, {"n_weights": 50, "n_gen": 100, "neighborhood_size": 20, "seed": 42}),
    ],
    ids=["nsga2", "nsga3", "moead"],
)


class TestMutationAnnealing:
    """Correctness invariants must hold for every (p_mut_start, p_mut_end)
    setting. Defaults (-1, -1) must reproduce the fixed-rate formula exactly;
    annealed settings are checked for validity, not bit-for-bit equality
    (the schedule changes which genes mutate each generation)."""

    _SCHEDULES = [
        (-1.0, -1.0),   # default: fixed formula rate, no annealing
        (0.5, 0.05),    # high → low (exploration → exploitation)
        (0.05, 0.5),    # low → high
        (0.2, 0.2),     # explicit fixed rate, no annealing
    ]

    @_ANNEAL_BOTH
    @pytest.mark.parametrize("schedule", _SCHEDULES)
    def test_valid_and_non_dominated_on_known_instance(self, frontier_fn, kwargs,
                                                        schedule, known_pareto_inst):
        p_mut_start, p_mut_end = schedule
        inst = known_pareto_inst
        sols = frontier_fn(inst, p_mut_start=p_mut_start, p_mut_end=p_mut_end, **kwargs)
        assert len(sols) > 0
        assert is_non_dominated_set(sols)
        for s in sols:
            assert set(s.assignment.keys()) == {j.id for j in inst.jobs}
            assert capacity_violations(inst, s) == []
            assert recompute_f1(inst, s) == pytest.approx(s.f1, abs=1e-6)
            assert recompute_f2(inst, s) == pytest.approx(s.f2, abs=1e-6)

    @_ANNEAL_BOTH
    def test_default_matches_omitted_args(self, frontier_fn, kwargs, known_pareto_inst):
        explicit = frontier_fn(known_pareto_inst, p_mut_start=-1.0, p_mut_end=-1.0, **kwargs)
        default = frontier_fn(known_pareto_inst, **kwargs)
        assert unique_front_points(explicit) == unique_front_points(default)

    @_ANNEAL_BOTH
    @pytest.mark.parametrize("schedule", _SCHEDULES[1:])
    def test_same_seed_gives_identical_front(self, frontier_fn, kwargs,
                                             schedule, known_pareto_inst):
        p_mut_start, p_mut_end = schedule
        r1 = frontier_fn(known_pareto_inst, p_mut_start=p_mut_start, p_mut_end=p_mut_end, **kwargs)
        r2 = frontier_fn(known_pareto_inst, p_mut_start=p_mut_start, p_mut_end=p_mut_end, **kwargs)
        assert unique_front_points(r1) == unique_front_points(r2)

    @_ANNEAL_BOTH
    def test_no_solution_dominated_by_known_optimal(self, frontier_fn, kwargs,
                                                     known_pareto_inst, known_pareto_front):
        sols = frontier_fn(known_pareto_inst, p_mut_start=0.5, p_mut_end=0.05, **kwargs)
        for s in sols:
            for (kf1, kf2) in known_pareto_front:
                dominated = kf1 <= s.f1 and kf2 <= s.f2 and (kf1 < s.f1 or kf2 < s.f2)
                assert not dominated, (
                    f"annealed run: solution ({s.f1},{s.f2}) "
                    f"dominated by known point ({kf1},{kf2})"
                )


# ---------------------------------------------------------------------------
# Crossover operator choice (crossover_kind)
# ---------------------------------------------------------------------------

class TestCrossoverKind:
    """Correctness invariants must hold for both crossover operators.
    crossover_kind=0 (default) must reproduce omitting the arg exactly."""

    @_ANNEAL_BOTH
    @pytest.mark.parametrize("kind", [0, 1])
    def test_valid_and_non_dominated_on_known_instance(self, frontier_fn, kwargs,
                                                        kind, known_pareto_inst):
        inst = known_pareto_inst
        sols = frontier_fn(inst, crossover_kind=kind, **kwargs)
        assert len(sols) > 0
        assert is_non_dominated_set(sols)
        for s in sols:
            assert set(s.assignment.keys()) == {j.id for j in inst.jobs}
            assert capacity_violations(inst, s) == []
            assert recompute_f1(inst, s) == pytest.approx(s.f1, abs=1e-6)
            assert recompute_f2(inst, s) == pytest.approx(s.f2, abs=1e-6)

    @_ANNEAL_BOTH
    def test_default_matches_omitted_arg(self, frontier_fn, kwargs, known_pareto_inst):
        explicit = frontier_fn(known_pareto_inst, crossover_kind=0, **kwargs)
        default = frontier_fn(known_pareto_inst, **kwargs)
        assert unique_front_points(explicit) == unique_front_points(default)

    @_ANNEAL_BOTH
    @pytest.mark.parametrize("kind", [0, 1])
    def test_same_seed_gives_identical_front(self, frontier_fn, kwargs,
                                             kind, known_pareto_inst):
        r1 = frontier_fn(known_pareto_inst, crossover_kind=kind, **kwargs)
        r2 = frontier_fn(known_pareto_inst, crossover_kind=kind, **kwargs)
        assert unique_front_points(r1) == unique_front_points(r2)

    @_ANNEAL_BOTH
    def test_uniform_crossover_no_solution_dominated_by_known_optimal(
            self, frontier_fn, kwargs, known_pareto_inst, known_pareto_front):
        sols = frontier_fn(known_pareto_inst, crossover_kind=1, **kwargs)
        for s in sols:
            for (kf1, kf2) in known_pareto_front:
                dominated = kf1 <= s.f1 and kf2 <= s.f2 and (kf1 < s.f1 or kf2 < s.f2)
                assert not dominated, (
                    f"uniform crossover: solution ({s.f1},{s.f2}) "
                    f"dominated by known point ({kf1},{kf2})"
                )


# ---------------------------------------------------------------------------
# Tournament size (tourn_k) — NSGA-II / NSGA-III only (MOEA/D has no tournament)
# ---------------------------------------------------------------------------

_TOURN_K_BOTH = pytest.mark.parametrize(
    "frontier_fn,kwargs",
    [
        (nsga2_frontier, {"pop_size": 50, "n_gen": 100, "seed": 42}),
        (nsga3_frontier, {"pop_size": 50, "n_divisions": 49, "n_gen": 100, "seed": 42}),
    ],
    ids=["nsga2", "nsga3"],
)


class TestTournamentK:
    """Correctness invariants must hold for every tournament size.
    tourn_k=2 (default) must reproduce omitting the arg exactly (it reuses
    the original two-argument tournament call, not the k-ary generalisation)."""

    _K_VALUES = [2, 3, 5, 8]

    @_TOURN_K_BOTH
    @pytest.mark.parametrize("k", _K_VALUES)
    def test_valid_and_non_dominated_on_known_instance(self, frontier_fn, kwargs,
                                                        k, known_pareto_inst):
        inst = known_pareto_inst
        sols = frontier_fn(inst, tourn_k=k, **kwargs)
        assert len(sols) > 0
        assert is_non_dominated_set(sols)
        for s in sols:
            assert set(s.assignment.keys()) == {j.id for j in inst.jobs}
            assert capacity_violations(inst, s) == []
            assert recompute_f1(inst, s) == pytest.approx(s.f1, abs=1e-6)
            assert recompute_f2(inst, s) == pytest.approx(s.f2, abs=1e-6)

    @_TOURN_K_BOTH
    def test_default_matches_omitted_arg(self, frontier_fn, kwargs, known_pareto_inst):
        explicit = frontier_fn(known_pareto_inst, tourn_k=2, **kwargs)
        default = frontier_fn(known_pareto_inst, **kwargs)
        assert unique_front_points(explicit) == unique_front_points(default)

    @_TOURN_K_BOTH
    @pytest.mark.parametrize("k", _K_VALUES)
    def test_same_seed_gives_identical_front(self, frontier_fn, kwargs,
                                             k, known_pareto_inst):
        r1 = frontier_fn(known_pareto_inst, tourn_k=k, **kwargs)
        r2 = frontier_fn(known_pareto_inst, tourn_k=k, **kwargs)
        assert unique_front_points(r1) == unique_front_points(r2)

    @_TOURN_K_BOTH
    @pytest.mark.parametrize("k", [3, 5, 8])
    def test_no_solution_dominated_by_known_optimal(self, frontier_fn, kwargs,
                                                     k, known_pareto_inst, known_pareto_front):
        sols = frontier_fn(known_pareto_inst, tourn_k=k, **kwargs)
        for s in sols:
            for (kf1, kf2) in known_pareto_front:
                dominated = kf1 <= s.f1 and kf2 <= s.f2 and (kf1 < s.f1 or kf2 < s.f2)
                assert not dominated, (
                    f"tourn_k={k}: solution ({s.f1},{s.f2}) "
                    f"dominated by known point ({kf1},{kf2})"
                )


# ---------------------------------------------------------------------------
# MOEA/D elitist archive (archive_size) — MOEA/D only
# ---------------------------------------------------------------------------

class TestMoeadArchiveSize:
    """Correctness invariants must hold for every archive_size setting.
    archive_size=0 (default) must reproduce omitting the arg exactly (the
    archive-maintenance code path is skipped entirely, not just empty)."""

    _SIZES = [0, 5, 20, 50]

    @pytest.mark.parametrize("archive_size", _SIZES)
    def test_valid_and_non_dominated_on_known_instance(self, archive_size, known_pareto_inst):
        inst = known_pareto_inst
        sols = moead_frontier(inst, n_weights=50, n_gen=100, neighborhood_size=20,
                              max_replace=5, archive_size=archive_size, seed=42)
        assert len(sols) > 0
        assert is_non_dominated_set(sols)
        for s in sols:
            assert set(s.assignment.keys()) == {j.id for j in inst.jobs}
            assert capacity_violations(inst, s) == []
            assert recompute_f1(inst, s) == pytest.approx(s.f1, abs=1e-6)
            assert recompute_f2(inst, s) == pytest.approx(s.f2, abs=1e-6)

    def test_default_matches_explicit_archive_size_20(self, known_pareto_inst):
        """moead_frontier's default (20) must be bit-for-bit identical to
        passing archive_size=20 explicitly — chosen via A/B benchmark as the
        new default; 0 (disabled) remains available explicitly."""
        explicit = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100,
                                  neighborhood_size=20, max_replace=5,
                                  archive_size=20, seed=42)
        default = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100,
                                 neighborhood_size=20, max_replace=5, seed=42)
        assert unique_front_points(explicit) == unique_front_points(default)

    def test_disabled_still_reachable_via_archive_size_zero(self, known_pareto_inst):
        """archive_size=0 must still disable the archive path entirely."""
        sols = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100,
                              neighborhood_size=20, max_replace=5,
                              archive_size=0, seed=42)
        assert len(sols) > 0
        assert is_non_dominated_set(sols)

    @pytest.mark.parametrize("archive_size", [5, 20, 50])
    def test_same_seed_gives_identical_front(self, archive_size, known_pareto_inst):
        r1 = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100, neighborhood_size=20,
                            max_replace=5, archive_size=archive_size, seed=42)
        r2 = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100, neighborhood_size=20,
                            max_replace=5, archive_size=archive_size, seed=42)
        assert unique_front_points(r1) == unique_front_points(r2)

    @pytest.mark.parametrize("archive_size", [5, 20, 50])
    def test_no_solution_dominated_by_known_optimal(self, archive_size, known_pareto_inst,
                                                     known_pareto_front):
        sols = moead_frontier(known_pareto_inst, n_weights=50, n_gen=100, neighborhood_size=20,
                              max_replace=5, archive_size=archive_size, seed=42)
        for s in sols:
            for (kf1, kf2) in known_pareto_front:
                dominated = kf1 <= s.f1 and kf2 <= s.f2 and (kf1 < s.f1 or kf2 < s.f2)
                assert not dominated, (
                    f"archive_size={archive_size}: solution ({s.f1},{s.f2}) "
                    f"dominated by known point ({kf1},{kf2})"
                )

    def test_valid_on_small_json(self):
        inst = trap_small()
        sols = moead_frontier(inst, n_weights=100, n_gen=200, neighborhood_size=20,
                              max_replace=5, archive_size=30, seed=42)
        assert len(sols) > 0
        assert is_non_dominated_set(sols)
        for s in sols:
            assert capacity_violations(inst, s) == []


# ---------------------------------------------------------------------------
# Earliest-feasible list-scheduling repair (sched_repair)
# ---------------------------------------------------------------------------

_SCHED_ALL = pytest.mark.parametrize(
    "frontier_fn,kwargs",
    [
        (nsga2_frontier, {"pop_size": 50, "n_gen": 100, "seed": 42}),
        (nsga3_frontier, {"pop_size": 50, "n_divisions": 49, "n_gen": 100, "seed": 42}),
        (moead_frontier, {"n_weights": 50, "n_gen": 100, "seed": 42}),
    ],
    ids=["nsga2", "nsga3", "moead"],
)


class TestSchedRepair:
    """Correctness invariants must hold with the list-scheduling repair on or
    off. sched_repair=1 (default) applies schedule_repair() to the heuristic
    seeds and the final population; sched_repair=0 must reproduce omitting the
    arg's pre-change behaviour exactly (the repair code path is skipped)."""

    @_SCHED_ALL
    @pytest.mark.parametrize("sched_repair", [0, 1, 2])
    def test_valid_and_non_dominated_on_known_instance(self, frontier_fn, kwargs,
                                                       sched_repair, known_pareto_inst):
        inst = known_pareto_inst
        sols = frontier_fn(inst, sched_repair=sched_repair, **kwargs)
        assert len(sols) > 0
        assert is_non_dominated_set(sols)
        for s in sols:
            assert set(s.assignment.keys()) == {j.id for j in inst.jobs}
            assert capacity_violations(inst, s) == []
            assert recompute_f1(inst, s) == pytest.approx(s.f1, abs=1e-6)
            assert recompute_f2(inst, s) == pytest.approx(s.f2, abs=1e-6)

    @_SCHED_ALL
    def test_default_matches_explicit_sched_repair_1(self, frontier_fn, kwargs,
                                                     known_pareto_inst):
        """The frontier defaults (sched_repair=1) must be bit-for-bit identical
        to passing sched_repair=1 explicitly — promoted to default via A/B
        benchmark; 0 (disabled) remains available explicitly."""
        explicit = frontier_fn(known_pareto_inst, sched_repair=1, **kwargs)
        default = frontier_fn(known_pareto_inst, **kwargs)
        assert unique_front_points(explicit) == unique_front_points(default)

    @_SCHED_ALL
    @pytest.mark.parametrize("sched_repair", [0, 1, 2])
    def test_same_seed_gives_identical_front(self, frontier_fn, kwargs,
                                             sched_repair, known_pareto_inst):
        r1 = frontier_fn(known_pareto_inst, sched_repair=sched_repair, **kwargs)
        r2 = frontier_fn(known_pareto_inst, sched_repair=sched_repair, **kwargs)
        assert unique_front_points(r1) == unique_front_points(r2)

    @_SCHED_ALL
    @pytest.mark.parametrize("sched_repair", [0, 1, 2])
    def test_no_solution_dominated_by_known_optimal(self, frontier_fn, kwargs,
                                                    sched_repair, known_pareto_inst,
                                                    known_pareto_front):
        sols = frontier_fn(known_pareto_inst, sched_repair=sched_repair, **kwargs)
        for s in sols:
            for (kf1, kf2) in known_pareto_front:
                dominated = kf1 <= s.f1 and kf2 <= s.f2 and (kf1 < s.f1 or kf2 < s.f2)
                assert not dominated, (
                    f"sched_repair={sched_repair}: solution ({s.f1},{s.f2}) "
                    f"dominated by known point ({kf1},{kf2})"
                )

    def test_valid_on_small_json(self):
        inst = trap_small()
        for fn, kw in [
            (nsga2_frontier, {"pop_size": 100, "n_gen": 200, "seed": 42}),
            (nsga3_frontier, {"pop_size": 100, "n_divisions": 99, "n_gen": 200, "seed": 42}),
            (moead_frontier, {"n_weights": 100, "n_gen": 200, "seed": 42}),
        ]:
            sols = fn(inst, sched_repair=1, **kw)
            assert len(sols) > 0
            assert is_non_dominated_set(sols)
            for s in sols:
                assert capacity_violations(inst, s) == []


# ---------------------------------------------------------------------------
# Single-objective weighted-sum metaheuristic (weighted_solve)
# ---------------------------------------------------------------------------

from fedhpc.model import solve_weighted_sum
from fedhpc.moea import (
    heuristic_weighted_reference_points,
    heuristic_weighted_sum_reference,
    weighted_solve,
    weighted_solve_brkga,
    weighted_solve_dispatch,
)
from fedhpc.pareto import _reference_points, weighted_sum_reference


class TestWeightedSolve:
    """The memetic weighted-sum solver must return one feasible Solution whose
    scalarised objective is no worse (up to a small heuristic slack) than the
    exact MIP optimum on the small instances, and must be deterministic."""

    _LAMS = [0.0, 0.25, 0.5, 0.75, 1.0]

    @pytest.mark.parametrize("lam", _LAMS)
    def test_valid_feasible_solution(self, lam, known_pareto_inst):
        inst = known_pareto_inst
        s = weighted_solve(inst, lam, pop_size=12, n_gen=15)
        assert s.status == "heuristic"
        assert set(s.assignment.keys()) == {j.id for j in inst.jobs}
        assert capacity_violations(inst, s) == []
        assert recompute_f1(inst, s) == pytest.approx(s.f1, abs=1e-6)
        assert recompute_f2(inst, s) == pytest.approx(s.f2, abs=1e-6)

    @pytest.mark.parametrize("lam", _LAMS)
    def test_same_seed_deterministic(self, lam, known_pareto_inst):
        a = weighted_solve(known_pareto_inst, lam, pop_size=12, n_gen=15, seed=7)
        b = weighted_solve(known_pareto_inst, lam, pop_size=12, n_gen=15, seed=7)
        assert (a.f1, a.f2) == (b.f1, b.f2)
        assert a.assignment == b.assignment

    def test_lam_extremes_recover_single_objective_optima(self, known_pareto_inst):
        inst = known_pareto_inst
        turn = weighted_solve(inst, 1.0, pop_size=16, n_gen=25)
        cost = weighted_solve(inst, 0.0, pop_size=16, n_gen=25)
        # known_pareto_inst: min turnaround = 10, min cost = 0
        assert turn.f1 == pytest.approx(10.0, abs=1e-6)
        assert cost.f2 == pytest.approx(0.0, abs=1e-6)

    @pytest.mark.parametrize("name", sorted(TRAP_INSTANCES))
    @pytest.mark.parametrize("lam", [0.25, 0.5, 0.75])
    def test_matches_exact_mip_scalar_on_trap_instances(self, name, lam):
        inst = TRAP_INSTANCES[name]()
        f1_T, f2_T, f1_0 = _reference_points(inst, OutputFlag=0)
        ex = solve_weighted_sum(inst, lam, f1_T=f1_T, f2_T=f2_T, f1_0=f1_0, OutputFlag=0)
        he = weighted_solve(inst, lam, f1_T=f1_T, f2_T=f2_T, f1_0=f1_0)

        assert capacity_violations(inst, he) == []

        if f1_0 > f1_T + 1e-8 and f2_T > 1e-8:
            def g(s):
                return lam / (f1_0 - f1_T) * s.f1 + (1 - lam) / f2_T * s.f2
        else:
            def g(s):
                return s.f2
        # heuristic must be within 3% of the exact scalar optimum
        assert g(he) <= g(ex) * 1.03 + 1e-6

    def test_no_solution_dominated_by_known_optimal(self, known_pareto_inst, known_pareto_front):
        for lam in (0.0, 0.3, 0.6, 1.0):
            s = weighted_solve(known_pareto_inst, lam, pop_size=16, n_gen=20)
            for (kf1, kf2) in known_pareto_front:
                dominated = kf1 <= s.f1 and kf2 <= s.f2 and (kf1 < s.f1 or kf2 < s.f2)
                assert not dominated, (
                    f"lam={lam}: ({s.f1},{s.f2}) dominated by known ({kf1},{kf2})"
                )

    @staticmethod
    def _no_free_inst():
        """known_pareto_inst with a paid on-prem type: no schedule is free, so
        f2_0 = 20 (both jobs on-prem). Front (10, 100), (15, 60), (30, 20)."""
        inst = Instance(
            jobs=[Job(id=i, arrival=0, exec_time=10, io_volume=0, cpu=2, mem=4, stor=20)
                  for i in (0, 1)],
            instance_types=[
                InstanceType(id=0, kind="on-prem", perf=1.0, io_time=0.0, deploy=0,
                             cost_io=0.0, cost_vm=1.0, cost_stor=0.0,
                             cpu=4, mem=8, stor=50, capacity=1),
                InstanceType(id=1, kind="cloud", perf=2.0, io_time=0.0, deploy=0,
                             cost_io=0.0, cost_vm=10.0, cost_stor=0.0,
                             cpu=4, mem=8, stor=50, capacity=None),
            ],
            horizon=30,
        )
        inst.build()
        return inst

    def test_f2_0_normalises_like_the_mip(self):
        """At λ = 0.35, ĝ with f2_0 = 20 picks (30, 20); dividing by f2_T
        instead (f2_0 ignored) would pick (15, 60). Every heuristic must
        follow the exact solve."""
        inst = self._no_free_inst()
        (f1_T, f2_T, f1_0, f2_0), _ = weighted_sum_reference(
            inst, min_cost_reference=True, OutputFlag=0)
        assert (f1_T, f2_T, f1_0, f2_0) == (10.0, 100.0, 30.0, 20.0)
        refs = dict(f1_T=f1_T, f2_T=f2_T, f1_0=f1_0, f2_0=f2_0)
        ex = solve_weighted_sum(inst, 0.35, f1_T, f2_T, f1_0, f2_0=f2_0, OutputFlag=0)
        assert (ex.f1, ex.f2) == (30.0, 20.0)
        for s in (weighted_solve(inst, 0.35, pop_size=16, n_gen=20, **refs),
                  weighted_solve_brkga(inst, 0.35, pop_size=16, n_gen=20, **refs),
                  weighted_solve_dispatch(inst, 0.35, **refs),
                  weighted_solve(inst, 0.35, pop_size=16, n_gen=20)):  # estimated refs
            assert (s.f1, s.f2) == (30.0, 20.0)

    def test_heuristic_reference_estimates_f2_0(self):
        assert heuristic_weighted_sum_reference(
            self._no_free_inst(), pop_size=16, n_gen=20) == (10.0, 100.0, 30.0, 20.0)

    def test_heuristic_reference_points_bracket_the_front(self, known_pareto_inst):
        f1_T, f2_T, f1_0 = heuristic_weighted_reference_points(
            known_pareto_inst, pop_size=16, n_gen=20)
        assert f1_T <= f1_0 + 1e-6
        assert f2_T >= -1e-6


# ---------------------------------------------------------------------------
# Ablation bitmask (ablate) — diagnostic knob for scripts/ablation_real.py
# ---------------------------------------------------------------------------

class TestAblate:
    """`ablate` toggles components off one bit at a time (see AblateFlag in
    ga_common.hpp). ablate=0 (default) must reproduce omitting the arg, and
    every flag combination must still return a valid, deterministic,
    non-dominated feasible set."""

    # subset of flags meaningful for the population EAs
    _MO_FLAGS = [0, 1, 2, 4, 8, 16, 32, 1 | 32]
    # weighted-sum also has the ILS/elitism/shortlist/free-pool bits
    _WT_FLAGS = [0, 1, 2, 4, 32, 64, 128, 256, 512, 32 | 256]

    @pytest.mark.parametrize("frontier_fn,kwargs", [
        (nsga2_frontier, {"pop_size": 40, "n_gen": 60, "seed": 42}),
        (nsga3_frontier, {"pop_size": 40, "n_divisions": 39, "n_gen": 60, "seed": 42}),
        (moead_frontier, {"n_weights": 40, "n_gen": 60, "seed": 42}),
    ], ids=["nsga2", "nsga3", "moead"])
    @pytest.mark.parametrize("ablate", _MO_FLAGS)
    def test_mo_valid_and_deterministic(self, frontier_fn, kwargs, ablate, known_pareto_inst):
        inst = known_pareto_inst
        a = frontier_fn(inst, ablate=ablate, **kwargs)
        b = frontier_fn(inst, ablate=ablate, **kwargs)
        assert unique_front_points(a) == unique_front_points(b)
        assert len(a) > 0
        assert is_non_dominated_set(a)
        for s in a:
            assert capacity_violations(inst, s) == []
            assert recompute_f1(inst, s) == pytest.approx(s.f1, abs=1e-6)
            assert recompute_f2(inst, s) == pytest.approx(s.f2, abs=1e-6)

    @pytest.mark.parametrize("frontier_fn,kwargs", [
        (nsga2_frontier, {"pop_size": 40, "n_gen": 60, "seed": 42}),
        (moead_frontier, {"n_weights": 40, "n_gen": 60, "seed": 42}),
    ], ids=["nsga2", "moead"])
    def test_mo_ablate_zero_matches_omitted(self, frontier_fn, kwargs, known_pareto_inst):
        explicit = frontier_fn(known_pareto_inst, ablate=0, **kwargs)
        default = frontier_fn(known_pareto_inst, **kwargs)
        assert unique_front_points(explicit) == unique_front_points(default)

    @pytest.mark.parametrize("ablate", _WT_FLAGS)
    def test_weighted_valid_and_deterministic(self, ablate, known_pareto_inst):
        inst = known_pareto_inst
        a = weighted_solve(inst, 0.5, pop_size=12, n_gen=15, ablate=ablate)
        b = weighted_solve(inst, 0.5, pop_size=12, n_gen=15, ablate=ablate)
        assert (a.f1, a.f2) == (b.f1, b.f2)
        assert capacity_violations(inst, a) == []
        assert recompute_f1(inst, a) == pytest.approx(a.f1, abs=1e-6)

    def test_weighted_ablate_zero_matches_omitted(self, known_pareto_inst):
        a = weighted_solve(known_pareto_inst, 0.5, pop_size=12, n_gen=15, ablate=0)
        b = weighted_solve(known_pareto_inst, 0.5, pop_size=12, n_gen=15)
        assert (a.f1, a.f2) == (b.f1, b.f2)


# ---------------------------------------------------------------------------
# extra_seeds — caller-supplied warm-start genomes (LP relaxation etc.)
# ---------------------------------------------------------------------------

class TestExtraSeeds:
    """A caller-supplied genome is validated (clamped into range), repaired
    like a heuristic seed, and cannot break determinism, feasibility, or the
    non-dominance of the returned set. An empty list == omitting the arg."""

    def _genomes(self, inst, n):
        slots = _job_slots(inst)
        # a few deterministic in-range genomes + one deliberately out-of-range
        g0 = [0 for _ in inst.jobs]
        g1 = [len(slots[j.id]) - 1 for j in inst.jobs]
        g_bad = [9999 for _ in inst.jobs]           # must be clamped, not crash
        g_short = [0]                                # wrong length, must be skipped
        return [g0, g1, g_bad, g_short][:n]

    @pytest.mark.parametrize("frontier_fn,kwargs", [
        (nsga2_frontier, {"pop_size": 40, "n_gen": 60, "seed": 42}),
        (nsga3_frontier, {"pop_size": 40, "n_divisions": 39, "n_gen": 60, "seed": 42}),
        (moead_frontier, {"n_weights": 40, "n_gen": 60, "seed": 42}),
    ], ids=["nsga2", "nsga3", "moead"])
    def test_valid_deterministic_with_extra_seeds(self, frontier_fn, kwargs, known_pareto_inst):
        inst = known_pareto_inst
        ex = self._genomes(inst, 4)
        a = frontier_fn(inst, extra_seeds=ex, **kwargs)
        b = frontier_fn(inst, extra_seeds=ex, **kwargs)
        assert unique_front_points(a) == unique_front_points(b)
        assert len(a) > 0 and is_non_dominated_set(a)
        for s in a:
            assert capacity_violations(inst, s) == []
            assert recompute_f1(inst, s) == pytest.approx(s.f1, abs=1e-6)

    def test_empty_extra_seeds_matches_omitted(self, known_pareto_inst):
        a = nsga2_frontier(known_pareto_inst, pop_size=40, n_gen=60, seed=42, extra_seeds=[])
        b = nsga2_frontier(known_pareto_inst, pop_size=40, n_gen=60, seed=42)
        assert unique_front_points(a) == unique_front_points(b)

    def test_weighted_solve_accepts_extra_seeds_indirectly(self, known_pareto_inst):
        # weighted_solve exposes lp_seed (needs Gurobi); the raw path takes
        # extra_seeds. Exercise the raw path with a hand genome.
        from fedhpc.moea import _weighted_raw
        inst = known_pareto_inst
        g = [0 for _ in inst.jobs]
        _, f1, f2, _g, _ls = _weighted_raw(
            inst, 0.5, 0.5, 1e18, pop_size=12, n_gen=15, seed=1, n_threads=0,
            ls_moves=4, restart_patience=0, shortlist=8, extra_seeds=[g])
        _, f1b, f2b, *_ = _weighted_raw(
            inst, 0.5, 0.5, 1e18, pop_size=12, n_gen=15, seed=1, n_threads=0,
            ls_moves=4, restart_patience=0, shortlist=8, extra_seeds=[g])
        assert (f1, f2) == (f1b, f2b)


class TestWeightedXoverMode:
    """weighted_solve xover_mode: 0 = two-point, 1 = none (pure ILS),
    2 = MSXF (default). All must stay valid + deterministic; the raw binding
    still defaults to 0."""

    @pytest.mark.parametrize("xm", [0, 1, 2])
    @pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
    def test_valid_deterministic(self, xm, lam, known_pareto_inst):
        inst = known_pareto_inst
        a = weighted_solve(inst, lam, pop_size=12, n_gen=15, xover_mode=xm)
        b = weighted_solve(inst, lam, pop_size=12, n_gen=15, xover_mode=xm)
        assert (a.f1, a.f2) == (b.f1, b.f2)
        assert capacity_violations(inst, a) == []
        assert recompute_f1(inst, a) == pytest.approx(a.f1, abs=1e-6)

    def test_default_is_msxf(self, known_pareto_inst):
        default = weighted_solve(known_pareto_inst, 0.5, pop_size=12, n_gen=15)
        msxf = weighted_solve(known_pareto_inst, 0.5, pop_size=12, n_gen=15, xover_mode=2)
        assert (default.f1, default.f2) == (msxf.f1, msxf.f2)


class TestWeightedMutMode:
    """mut_mode 0 = uniform resample (default), 1 = scalar-directed reinsert.
    Both must stay valid + deterministic."""

    @pytest.mark.parametrize("mm", [0, 1])
    @pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
    def test_valid_deterministic(self, mm, lam, known_pareto_inst):
        inst = known_pareto_inst
        a = weighted_solve(inst, lam, pop_size=12, n_gen=15, mut_mode=mm)
        b = weighted_solve(inst, lam, pop_size=12, n_gen=15, mut_mode=mm)
        assert (a.f1, a.f2) == (b.f1, b.f2)
        assert capacity_violations(inst, a) == []
        assert recompute_f1(inst, a) == pytest.approx(a.f1, abs=1e-6)

    def test_default_is_uniform(self, known_pareto_inst):
        d = weighted_solve(known_pareto_inst, 0.5, pop_size=12, n_gen=15)
        u = weighted_solve(known_pareto_inst, 0.5, pop_size=12, n_gen=15, mut_mode=0)
        assert (d.f1, d.f2) == (u.f1, u.f2)


class TestWeightedDecodeOptions:
    """decode_order (A: Extract-from-Preempt re-decode) and fbi_passes
    (D: forward-backward improvement). Both keep f2 fixed and g monotone;
    both must stay valid + deterministic. decode_order defaults to 1."""

    @pytest.mark.parametrize("kw", [
        dict(decode_order=0),
        dict(decode_order=1),
        dict(decode_order=2),
        dict(fbi_passes=3),
        dict(decode_order=1, fbi_passes=3),
        dict(decode_order=0, fbi_passes=1),
    ])
    @pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
    def test_valid_deterministic(self, kw, lam, known_pareto_inst):
        inst = known_pareto_inst
        a = weighted_solve(inst, lam, pop_size=12, n_gen=15, **kw)
        b = weighted_solve(inst, lam, pop_size=12, n_gen=15, **kw)
        assert (a.f1, a.f2) == (b.f1, b.f2)
        assert capacity_violations(inst, a) == []
        assert recompute_f1(inst, a) == pytest.approx(a.f1, abs=1e-6)

    def test_default_is_decode_order_1(self, known_pareto_inst):
        default = weighted_solve(known_pareto_inst, 0.5, pop_size=12, n_gen=15)
        explicit = weighted_solve(known_pareto_inst, 0.5, pop_size=12, n_gen=15,
                                  decode_order=1, fbi_passes=0)
        assert (default.f1, default.f2) == (explicit.f1, explicit.f2)

    @pytest.mark.parametrize("lam", [0.25, 0.5, 0.75])
    def test_g_no_worse_than_spt_only_on_known_inst(self, lam, known_pareto_inst):
        """A and D keep f2 fixed and only lower f1, so g must not regress vs the
        SPT-only decoder (decode_order=0) on the known-answer instance."""
        inst = known_pareto_inst
        f1_T, f2_T, f1_0 = 10.0, 50.0, 30.0  # from the fixture's exact front

        def g(s):
            return lam / (f1_0 - f1_T) * s.f1 + (1 - lam) / f2_T * s.f2

        base = weighted_solve(inst, lam, f1_T=f1_T, f2_T=f2_T, f1_0=f1_0,
                              pop_size=16, n_gen=20, decode_order=0)
        both = weighted_solve(inst, lam, f1_T=f1_T, f2_T=f2_T, f1_0=f1_0,
                              pop_size=16, n_gen=20, decode_order=1, fbi_passes=3)
        assert g(both) <= g(base) + 1e-6


class TestWeightedBrkga:
    """weighted_solve_brkga — random-key + serial-SGS encoding (options B + C).
    Must return one feasible Solution, be deterministic, recover the single-
    objective optima at the lam extremes, and land on the exact front on the
    known-answer instance."""

    _brkga = staticmethod(weighted_solve_brkga)

    @pytest.mark.parametrize("use_delay", [False, True])
    @pytest.mark.parametrize("lam", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_valid_feasible_deterministic(self, use_delay, lam, known_pareto_inst):
        inst = known_pareto_inst
        a = self._brkga(inst, lam, pop_size=20, n_gen=25, use_delay=use_delay)
        b = self._brkga(inst, lam, pop_size=20, n_gen=25, use_delay=use_delay)
        assert (a.f1, a.f2) == (b.f1, b.f2)
        assert capacity_violations(inst, a) == []
        assert recompute_f1(inst, a) == pytest.approx(a.f1, abs=1e-6)
        assert recompute_f2(inst, a) == pytest.approx(a.f2, abs=1e-6)

    def test_lam_extremes_recover_single_objective_optima(self, known_pareto_inst):
        inst = known_pareto_inst
        turn = self._brkga(inst, 1.0, pop_size=24, n_gen=40)
        cost = self._brkga(inst, 0.0, pop_size=24, n_gen=40)
        assert (turn.f1, turn.f2) == (10.0, 100.0)
        assert (cost.f1, cost.f2) == (30.0, 0.0)

    @pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
    def test_lands_on_exact_front(self, lam, known_pareto_inst, known_pareto_front):
        s = self._brkga(known_pareto_inst, lam, pop_size=24, n_gen=40,
                        f1_T=10.0, f2_T=50.0, f1_0=30.0)
        assert (s.f1, s.f2) in known_pareto_front

    def test_use_delay_default_true(self, known_pareto_inst):
        d = self._brkga(known_pareto_inst, 0.5, pop_size=20, n_gen=25)
        on = self._brkga(known_pareto_inst, 0.5, pop_size=20, n_gen=25, use_delay=True)
        assert (d.f1, d.f2) == (on.f1, on.f2)


class TestWeightedDispatch:
    """weighted_solve_dispatch — on-prem/cloud split genome on the time-driven
    dispatch decoder. Must return one feasible Solution whose f1/f2 match a
    recomputation, be deterministic and independent of the thread count, and
    recover the exact optima on the known-answer instance."""

    _REFS = dict(f1_T=10.0, f2_T=50.0, f1_0=30.0)
    _FLAG_SETS = [0, 1, 2, 4, 8, 16, 32, 64, 256, 512, 64 | 256 | 1, 64 | 512,
                  64 | 2048, 64 | 4096, 64 | 4096 | 8192, 64 | 4096 | 8192 | 16384,
                  64 | 4096 | 8192 | 32768, 64 | 4096 | 8192 | 65536, 64 | 2 | 65536,
                  64 | 4096 | 8192 | 131072, 64 | 4096 | 8192 | 2097152]
    # LS decode engine arms: reference decoder, full fast decodes, restart
    # (default), pruning, full record, late pruning, no fit filter
    _ENGINES = [16384, 32768, 0, 65536, 32768 | 65536, 262144, 524288, 1048576, 32768 | 1048576]

    @pytest.mark.parametrize("flags", _FLAG_SETS)
    @pytest.mark.parametrize("lam", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_valid_feasible_deterministic(self, flags, lam, known_pareto_inst):
        inst = known_pareto_inst
        kw = dict(flags=flags, mu=-1, n_kicks=4, kick_size=1, **self._REFS)
        a = weighted_solve_dispatch(inst, lam, n_threads=1, **kw)
        b = weighted_solve_dispatch(inst, lam, n_threads=4, **kw)
        assert (a.f1, a.f2, a.assignment) == (b.f1, b.f2, b.assignment)
        assert capacity_violations(inst, a) == []
        assert recompute_f1(inst, a) == pytest.approx(a.f1, abs=1e-6)
        assert recompute_f2(inst, a) == pytest.approx(a.f2, abs=1e-6)

    @pytest.mark.parametrize("lam,expected", [(1.0, (10.0, 100.0)), (0.0, (30.0, 0.0)),
                                              (0.5, (30.0, 0.0))])
    def test_known_optima(self, lam, expected, known_pareto_inst):
        s = weighted_solve_dispatch(known_pareto_inst, lam, mu=-1, **self._REFS)
        assert (s.f1, s.f2) == expected

    @pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
    def test_lands_on_exact_front(self, lam, known_pareto_inst, known_pareto_front):
        s = weighted_solve_dispatch(known_pareto_inst, lam, **self._REFS)
        assert (s.f1, s.f2) in known_pareto_front

    @pytest.mark.parametrize("lam", [0.25, 0.75])
    def test_engines_decide_identically(self, lam, pos_congestion_inst):
        """The decode engines differ only in speed: every arm takes the same
        LS trajectory to the same schedule."""
        inst = pos_congestion_inst
        runs = [weighted_solve_dispatch(inst, lam, flags=64 | 4096 | 8192 | e, n_kicks=4,
                                        kick_patience=0, return_stats=True, **POS_CONGESTION_REFS)
                for e in self._ENGINES]
        (a, sa), rest = runs[0], runs[1:]
        for b, sb in rest:
            assert (sb["decodes"], sb["ls_moves"]) == (sa["decodes"], sa["ls_moves"])
            assert b.assignment == a.assignment
            assert b.f1 == pytest.approx(a.f1, rel=1e-12) and b.f2 == pytest.approx(a.f2, rel=1e-12)

    @pytest.mark.parametrize("K_max", [0, 8, 64])
    def test_batched_steps(self, K_max, known_pareto_inst):
        """K_max > K decodes more batches per step only when K finds no improvement."""
        a = weighted_solve_dispatch(known_pareto_inst, 0.5, K=2, K_max=K_max, n_threads=1, **self._REFS)
        b = weighted_solve_dispatch(known_pareto_inst, 0.5, K=2, K_max=K_max, n_threads=4, **self._REFS)
        assert (a.f1, a.f2, a.assignment) == (b.f1, b.f2, b.assignment)
        assert capacity_violations(known_pareto_inst, a) == []

    def test_kick_patience_stops_kicks(self, pos_congestion_inst):
        _, st = weighted_solve_dispatch(pos_congestion_inst, 0.5, n_kicks=40, kick_patience=1,
                                        return_stats=True, **POS_CONGESTION_REFS)
        assert st["kicks"] < 40

    @pytest.mark.parametrize("lam", [0.1, 0.5, 0.9])
    def test_feasible_on_data_instance(self, lam, pos_congestion_inst):
        inst = pos_congestion_inst
        s, st = weighted_solve_dispatch(inst, lam, mu=-1, n_kicks=10, return_stats=True,
                                        **POS_CONGESTION_REFS)
        assert st["cv"] == 0
        assert capacity_violations(inst, s) == []
        assert recompute_f1(inst, s) == pytest.approx(s.f1, abs=1e-6)
        assert recompute_f2(inst, s) == pytest.approx(s.f2, abs=1e-6)


class TestWeightedMemetic:
    """weighted_solve_memetic — the weighted_solve memetic GA on the dispatch
    decoder — and weighted_solve's split-flip local search (ls_mode=1). Both
    must return feasible Solutions whose f1/f2 match a recomputation, be
    deterministic and independent of the thread count, and recover the exact
    optima on the known-answer instance."""

    _REFS = dict(f1_T=10.0, f2_T=50.0, f1_0=30.0)
    # (flags, mu, xover_mode, ablate, adapt)
    _CONFIGS = [(64, -1.0, 2, 0, 0), (128 | 1, 0.0, 2, 0, 0), (128, 0.0, 0, 0, 0),
                (64, 0.0, 1, 0, 0), (65, -1.0, 2, 64, 0), (8, 3.0, 2, 1 << 5, 0),
                (64 | 256, -1.0, 2, 0, 0), (64 | 512, -1.0, 2, 0, 0),
                (64, -1.0, 2, 0, 1), (64, -1.0, 0, 0, 2), (64, -1.0, 2, 0, 3),
                (64, -1.0, 0, 0, 7), (64 | 512, -1.0, 2, 0, 11), (64, -1.0, 2, 0, 15),
                (64 | 4096, -1.0, 2, 0, 0), (64 | 4096 | 8192, -1.0, 2, 0, 7),
                (64 | 4096 | 8192, 0.0, 0, 0, 2), (64 | 4096 | 8192 | 16384, -1.0, 2, 0, 15),
                (64 | 4096 | 8192, -1.0, 2, 0, 215), (64 | 4096 | 8192, -1.0, 2, 0, 87 | 32),
                (64, -1.0, 2, 0, 16 | 128)]

    @pytest.mark.parametrize("cfg", _CONFIGS)
    @pytest.mark.parametrize("lam", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_valid_feasible_deterministic(self, cfg, lam, known_pareto_inst):
        inst = known_pareto_inst
        flags, mu, xm, abl, adapt = cfg
        kw = dict(flags=flags, mu=mu, xover_mode=xm, ablate=abl, adapt=adapt, pop_size=8,
                  n_gen=10, restart_patience=2, **self._REFS)
        a = weighted_solve_memetic(inst, lam, n_threads=1, **kw)
        b = weighted_solve_memetic(inst, lam, n_threads=4, **kw)
        assert (a.f1, a.f2, a.assignment) == (b.f1, b.f2, b.assignment)
        assert capacity_violations(inst, a) == []
        assert recompute_f1(inst, a) == pytest.approx(a.f1, abs=1e-6)
        assert recompute_f2(inst, a) == pytest.approx(a.f2, abs=1e-6)

    @pytest.mark.parametrize("lam,expected", [(1.0, (10.0, 100.0)), (0.0, (30.0, 0.0)),
                                              (0.5, (30.0, 0.0))])
    def test_known_optima(self, lam, expected, known_pareto_inst):
        s = weighted_solve_memetic(known_pareto_inst, lam, pop_size=8, n_gen=10, **self._REFS)
        assert (s.f1, s.f2) == expected

    # each (adapt, flags) once, the λ cycling through 0.1/0.5/0.9 (a full
    # grid is 3x the cost on the 3340-job instance for little extra coverage)
    @pytest.mark.parametrize("lam,adapt,flags", [(0.1, 0, 64), (0.5, 0, 64 | 256), (0.9, 0, 64 | 512),
                                                 (0.1, 15, 64), (0.5, 11, 64 | 512),
                                                 (0.9, 0, 64 | 4096), (0.5, 7, 64 | 4096 | 8192)])
    def test_feasible_on_data_instance(self, lam, adapt, flags, pos_congestion_inst):
        inst = pos_congestion_inst
        s, st = weighted_solve_memetic(inst, lam, pop_size=8, n_gen=10, return_stats=True,
                                       adapt=adapt, flags=flags, **POS_CONGESTION_REFS)
        assert sum(st["mu_hist"]) == sum(st["deadline_hist"]) == sum(st["serial_hist"]) == 8
        assert st["cv"] == 0
        assert capacity_violations(inst, s) == []
        assert recompute_f1(inst, s) == pytest.approx(s.f1, abs=1e-6)
        assert recompute_f2(inst, s) == pytest.approx(s.f2, abs=1e-6)

    # each (adapt, flags) once, the λ alternating 0.25/0.75
    @pytest.mark.parametrize("lam,adapt,flags", [(0.25, 0, 64), (0.75, 7, 64), (0.25, 7, 64 | 4096 | 8192),
                                                 (0.75, 2, 64 | 4096), (0.25, 215, 64 | 4096 | 8192)])
    def test_fast_ls_matches_reference_decoder(self, lam, adapt, flags, pos_congestion_inst):
        # the LS's DEngine path (default) must take the reference decoder's path (16384)
        kw = dict(pop_size=8, n_gen=8, adapt=adapt, **POS_CONGESTION_REFS)
        a = weighted_solve_memetic(pos_congestion_inst, lam, flags=flags, **kw)
        b = weighted_solve_memetic(pos_congestion_inst, lam, flags=flags | 16384, **kw)
        assert a.assignment == b.assignment
        assert a.f1 == pytest.approx(b.f1, rel=1e-12) and a.f2 == pytest.approx(b.f2, rel=1e-12)

    def test_edf_priority_in_population(self, pos_congestion_inst):
        # flags 4096 adds the EDF scalar (reported mu -2) to the evolved priorities
        _, st = weighted_solve_memetic(pos_congestion_inst, 0.25, pop_size=24, n_gen=4,
                                       flags=64 | 4096 | 8192, adapt=7, return_stats=True,
                                       **POS_CONGESTION_REFS)
        assert len(st["mu_hist"]) == 11 and sum(st["mu_hist"]) == 24

    @pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
    def test_split_flip_ls_feasible_deterministic(self, lam, known_pareto_inst, known_pareto_front):
        kw = dict(pop_size=12, n_gen=15, seed=7, ls_mode=1, **self._REFS)
        a = weighted_solve(known_pareto_inst, lam, n_threads=1, **kw)
        b = weighted_solve(known_pareto_inst, lam, n_threads=4, **kw)
        assert (a.f1, a.f2, a.assignment) == (b.f1, b.f2, b.assignment)
        assert capacity_violations(known_pareto_inst, a) == []
        assert (a.f1, a.f2) in known_pareto_front
