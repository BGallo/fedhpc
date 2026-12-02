"""Pareto Local Search (``_ext/pls.hpp``) and the slot-genome checker
(``_ext/neighborhood.hpp``)."""
import math

import pytest
from conftest import (TRAP_INSTANCES, capacity_violations, is_non_dominated_set,
                      recompute_f1, recompute_f2, unique_front_points)

from fedhpc.data import Instance
from fedhpc.moea import (_HAS_EXT, check_neighbourhoods, genomes_from_solutions,
                         nsga2_frontier, pareto_local_search)

pytestmark = pytest.mark.skipif(not _HAS_EXT, reason="C++ extension not built")

_STRESS = "data/generated/A_pos_n100_lH_iM.json"   # congested, 1 capacitated pool family


def _all_zero(d, skip=()):
    return {k: v for k, v in d.items()
            if k not in skip and isinstance(v, int) and v != 0}


# ── Checker ──────────────────────────────────────────────────────────────────

_MOVE_COUNTERS = ("delta_f1_err", "delta_f2_err", "cv_increase", "feasible_broken", "undo_err")
_OP_INFO = ("n_bases", "ls_infeasible_runs", "ls_infeasible_cv_up")


@pytest.mark.parametrize("inst", [*TRAP_INSTANCES.values(), lambda: Instance.from_file(_STRESS)],
                         ids=[*TRAP_INSTANCES, "A_pos_n100_lH_iM"])
def test_checker_finds_no_violations(inst):
    r = check_neighbourhoods(inst(), n_random=4, samples_per_base=150)
    mv, ops = r["moves"], r["operators"]
    assert mv["checked"] > 0 and mv["n_feasible_bases"] > 0
    assert mv["relocate"] > 0 and mv["swap"] > 0 and mv["eject"] > 0
    assert {k: mv[k] for k in _MOVE_COUNTERS if mv[k]} == {}
    assert _all_zero(ops, skip=_OP_INFO) == {}


# ── PLS output validity ──────────────────────────────────────────────────────

@pytest.mark.parametrize("partners", [0, 4])
def test_pls_output_valid(trap_inst, partners):
    sols = pareto_local_search(trap_inst, time_limit=5, partners=partners)
    assert sols
    assert is_non_dominated_set(sols)
    for s in sols:
        assert s.status == "heuristic"
        assert math.isclose(s.f1, recompute_f1(trap_inst, s), abs_tol=1e-6)
        assert math.isclose(s.f2, recompute_f2(trap_inst, s), abs_tol=1e-6)
        assert capacity_violations(trap_inst, s) == []


def test_pls_recovers_known_front(known_pareto_inst, known_pareto_front):
    sols = pareto_local_search(known_pareto_inst, time_limit=5)
    assert unique_front_points(sols) == known_pareto_front


def test_pls_converges_and_is_thread_independent(trap_medium):
    a, st = pareto_local_search(trap_medium, time_limit=0, n_threads=1, return_stats=True)
    b = pareto_local_search(trap_medium, time_limit=0, n_threads=4)
    assert st["converged"]
    assert [(s.f1, s.f2) for s in a] == [(s.f1, s.f2) for s in b]


def test_pls_weakly_dominates_its_seeds(trap_medium):
    ea = nsga2_frontier(trap_medium, pop_size=40, n_gen=20, seed=3)
    out = pareto_local_search(trap_medium, ea, heuristic_seeds=False, time_limit=5)
    pts = [(s.f1, s.f2) for s in out]
    for s in ea:
        assert any(f1 <= s.f1 + 1e-6 and f2 <= s.f2 + 1e-6 for f1, f2 in pts)


def test_max_archive_caps_the_front(trap_medium):
    out = pareto_local_search(trap_medium, time_limit=5, max_archive=5)
    assert 0 < len(out) <= 5


# ── Seed mapping ─────────────────────────────────────────────────────────────

def test_genomes_from_solutions_round_trip(trap_medium):
    ea = nsga2_frontier(trap_medium, pop_size=40, n_gen=20, seed=3)
    assert len(genomes_from_solutions(trap_medium, ea)) == len(ea)


def test_genomes_from_solutions_maps_pruned_cloud_types():
    """SGS fronts use cloud types the slot tables prune as dominated; mapping
    replaces them with a no-worse slot instead of dropping the solution."""
    from fedhpc.moea import nsga3_sgs_frontier
    inst = Instance.from_file("data/generated/A_fedhpc_n100_lE_iM.json")
    ea = nsga3_sgs_frontier(inst, pop_size=40, n_divisions=39, n_gen=10, seed=1)
    assert len(genomes_from_solutions(inst, ea)) == len(ea)
