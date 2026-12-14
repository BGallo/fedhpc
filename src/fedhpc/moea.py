"""Multi-objective evolutionary algorithms for FED-HPC (NSGA-II and MOEA/D).

These provide heuristic Pareto-frontier approximations that trade optimality
guarantees for much lower wall-clock time than exact MIP-based methods.

Both algorithms encode solutions as a direct assignment vector (one (m, t)
slot per job) and evaluate f1 / f2 identically to the MIP formulations.
Constraint violations (capacity) are handled via constrained-dominance
ranking (NSGA-II) or a large Tchebycheff penalty (MOEA/D).

The returned ``list[Solution]`` is drop-in compatible with
``pareto.true_pareto_frontier`` and ``pareto.hybrid_frontier``.
Status is set to ``"heuristic"`` instead of ``"optimal"``.
"""
from __future__ import annotations

import sys

try:
    from . import _moea as _ext
    _HAS_EXT = True
except ImportError:
    _HAS_EXT = False

from .data import Instance
from .model import Solution


def _require_ext() -> None:
    if not _HAS_EXT:
        raise ImportError(
            "fedhpc._moea C++ extension is not built. "
            "Reinstall the package with a C++ compiler: uv pip install -e ."
        )


def _require_no_fixed_costs(inst: Instance) -> None:
    # The C++ layer scores f2 as a per-slot sum; a per-type fixed charge would
    # be silently dropped, so refuse rather than report a wrong f2.
    if inst.has_fixed_costs:
        raise NotImplementedError(
            "InstanceType.fixed_cost is only modelled by the Gurobi formulations; "
            "the C++ heuristics do not support it"
        )


def _prune_dominated_cloud_types(
    inst: Instance, j_id: int, cap_of: dict[int, int | None],
) -> list[int]:
    """Light pre-pruning: drop unlimited-capacity (cloud) types strictly
    dominated — same or worse cost and occupation time —
    by another *unlimited-capacity* type feasible for the same job.

    Deliberately restricted to unlimited-capacity types. Finite-capacity
    (on-prem) types are independent, concurrently-usable pools — e.g. two
    on-prem groups can both be at their own cap at once, so "dominating" one
    pool with another would silently shrink total available on-prem capacity
    (jobs that need both pools simultaneously would become infeasible even
    though nothing was actually redundant). Unlimited types have no such
    coupling: capacity is never checked for them (see ga_common.hpp
    evaluate()), so a strictly-dominated one can never be worth choosing.

    Only affects the heuristic MOEA/D + NSGA search space built here — the
    exact MIP formulations (model.py/formulations.py) always see the full
    Instance.F, unpruned.
    """
    feasible = inst.F[j_id]
    unlimited = [m for m in feasible if cap_of[m] is None]
    dominated: set[int] = set()
    for m in unlimited:
        for m2 in unlimited:
            if m2 == m:
                continue
            c1, c2 = inst.c[j_id, m], inst.c[j_id, m2]
            p1, p2 = inst.p_occ[j_id, m], inst.p_occ[j_id, m2]
            if c2 <= c1 and p2 <= p1 and (c2 < c1 or p2 < p1):
                dominated.add(m)
                break
    return [m for m in feasible if m not in dominated]


def _job_slots(inst: Instance, *, require_unit: bool = True) -> list[list[tuple[int, int, int, float, float]]]:
    """Flatten Instance into per-job slot tables for the C++ layer.

    Each slot is (type_id, start, p_occ, f1_contrib, cost).
    f1_contrib = weight * (start + p_occ - arrival) is precomputed to avoid recomputing
    it on every evaluation inside the tight C++ inner loop.

    Per-job feasible types are lightly pruned first (see
    _prune_dominated_cloud_types) — this only shrinks the heuristic search
    space, never the exact MIP's.

    The slot-genome heuristics count one capacity unit per job, so
    multi-node instances are refused unless ``require_unit`` is False (the
    memetic GA, which only derives seed genomes from these tables).
    """
    if require_unit:
        inst.require_unit_demand("the C++ heuristics (moea)")
    _require_no_fixed_costs(inst)
    cap_of = {m.id: m.capacity for m in inst.instance_types}
    slots: list[list[tuple[int, int, int, float, float]]] = []
    for j in inst.jobs:
        job_slots: list[tuple[int, int, int, float, float]] = []
        for m_id in _prune_dominated_cloud_types(inst, j.id, cap_of):
            p_occ = inst.p_occ[j.id, m_id]
            cost  = inst.c[j.id, m_id]
            for t in inst.T[j.id, m_id]:
                job_slots.append((m_id, t, p_occ,
                                  float(j.weight * (t + p_occ - j.arrival)), cost))
        slots.append(job_slots)
    return slots


def _job_slots_ext(inst: Instance, *, require_unit: bool = True):
    """C++ payload: public/tested five-tuples plus the decoder-only weight."""
    return [[(*slot, float(j.weight)) for slot in slots]
            for j, slots in zip(inst.jobs, _job_slots(inst, require_unit=require_unit), strict=True)]


def _type_cap(inst: Instance, *, require_unit: bool = True) -> list[int]:
    """Capacity list indexed by type_id. -1 = unlimited. ``require_unit``: as
    for :func:`_job_slots` (False for the dispatch decoders, which take
    ``Job.nodes`` through :func:`_dispatch_nodes`)."""
    if require_unit:
        inst.require_unit_demand("the C++ heuristics (moea)")
    max_id = max(m.id for m in inst.instance_types)
    cap = [-1] * (max_id + 1)
    for m in inst.instance_types:
        if m.capacity is not None:
            cap[m.id] = m.capacity
    return cap


def _init_occ(inst: Instance) -> list[tuple[int, int, int]]:
    """Running-job occupancy as (type_id, t, count) triples."""
    return [(m, t, cnt) for (m, t), cnt in inst.occupied.items()]


def _to_solutions(
    inst: Instance,
    raw: list[tuple[list[tuple[int, int]], float, float]],
) -> list[Solution]:
    out: list[Solution] = []
    for assignment_raw, f1, f2 in raw:
        assignment: dict[int, tuple[int, int]] = {}
        completion: dict[int, int] = {}
        for j, (m_id, t) in zip(inst.jobs, assignment_raw):
            assignment[j.id] = (m_id, t)
            completion[j.id] = t + inst.p_occ[j.id, m_id]
        inst.check_schedule(assignment)   # the C++ decoders' output, re-checked
        out.append(Solution(
            status="heuristic",
            objective=None,
            f1=f1,
            f2=f2,
            assignment=assignment,
            completion=completion,
        ))
    return out


# ── Profile display ───────────────────────────────────────────────────────────

_W = 72  # report width

def _print_profile(prof: dict, *, algorithm: str, label: str = "") -> None:
    """Print a per-phase timing breakdown to stderr.

    *prof* is the dict returned by the C++ binding.  Algorithm-specific phase
    keys are detected by name so this function works for both NSGA-II and MOEA/D.
    """
    sep   = "─" * _W
    thin  = "─" * (_W - 4)
    n_gen = int(prof.get("n_gen", 0))
    total = prof.get("total_ms", 0.0)

    # Phases reported as (label, total_ms, per_gen_ms_or_None)
    if algorithm == "nsga2":
        phases: list[tuple[str, float, float | None]] = [
            ("Initial eval (seeds + random)",
             prof.get("init_eval_ms", 0.0), None),
            ("NDS + rank (parent pop)",
             prof.get("nds_total_ms", 0.0),
             prof.get("nds_avg_ms")),
            ("Crowding distance",
             prof.get("crowding_total_ms", 0.0),
             prof.get("crowding_avg_ms")),
            ("Offspring generate + eval  ← hot path",
             prof.get("offspring_total_ms", 0.0),
             prof.get("offspring_avg_ms")),
            ("Combine NDS + crowding + select",
             prof.get("combine_select_total_ms", 0.0),
             prof.get("combine_select_avg_ms")),
            ("Periodic local search",
             prof.get("local_search_total_ms", 0.0), None),
            ("Extract + Pareto filter",
             prof.get("extract_ms", 0.0), None),
        ]
    elif algorithm == "nsga3":
        phases = [
            ("Initial eval (seeds + random)",
             prof.get("init_eval_ms", 0.0), None),
            ("NDS + rank (parent pop, for mating)",
             prof.get("rank_nds_total_ms", 0.0),
             prof.get("rank_nds_avg_ms")),
            ("Offspring generate + eval  ← hot path",
             prof.get("offspring_total_ms", 0.0),
             prof.get("offspring_avg_ms")),
            ("Combine NDS + normalize + niching select",
             prof.get("combine_select_total_ms", 0.0),
             prof.get("combine_select_avg_ms")),
            ("Periodic local search",
             prof.get("local_search_total_ms", 0.0), None),
            ("Extract + Pareto filter",
             prof.get("extract_ms", 0.0), None),
        ]
    else:  # moead
        phases = [
            ("Initial eval (seeds + random)",
             prof.get("init_eval_ms", 0.0), None),
            ("Offspring + eval + ideal update  ← hot path",
             prof.get("offspring_total_ms", 0.0),
             prof.get("offspring_avg_ms")),
            ("Neighbourhood replacement (sequential)",
             prof.get("replacement_total_ms", 0.0),
             prof.get("replacement_avg_ms")),
            ("Periodic local search",
             prof.get("local_search_total_ms", 0.0), None),
            ("Extract + Pareto filter",
             prof.get("extract_ms", 0.0), None),
        ]

    hdr_tag = f" {label}" if label else ""
    print(f"\n{algorithm.upper()} Profile{hdr_tag}  [{n_gen} gen]", file=sys.stderr)
    print(sep, file=sys.stderr)

    col_w = 46
    print(
        f"  {'Phase':<{col_w}}  {'Total (ms)':>10}  {'Per-gen (ms)':>12}  {'Share':>6}",
        file=sys.stderr,
    )
    print(f"  {thin}", file=sys.stderr)

    for name, t_ms, per_ms in phases:
        share = 100.0 * t_ms / total if total > 0 else 0.0
        per_str = f"{per_ms:>12.3f}" if per_ms is not None else f"{'—':>12}"
        print(
            f"  {name:<{col_w}}  {t_ms:>10.2f}  {per_str}  {share:>5.1f} %",
            file=sys.stderr,
        )

    print(f"  {thin}", file=sys.stderr)
    print(
        f"  {'Total':<{col_w}}  {total:>10.2f}  {'—':>12}  {'100.0':>5} %",
        file=sys.stderr,
    )
    print(sep, file=sys.stderr)


# ── Public API ────────────────────────────────────────────────────────────────

def nsga2_frontier(
    inst: Instance,
    *,
    pop_size: int = 400,
    n_gen: int = 200,
    seed: int = 42,
    n_threads: int = 0,
    p_mut_start: float = -1.0,
    p_mut_end: float = -1.0,
    crossover_kind: int = 0,
    tourn_k: int = 2,
    local_search_interval: int = -1,
    sched_repair: int = 1,
    ablate: int = 0,
    extra_seeds: list[list[int]] | None = None,
    lp_seeds: int = 0,
    lp_ref: tuple | None = None,
    profile: bool = False,
) -> list[Solution]:
    """Approximate the Pareto frontier via NSGA-II.

    Parameters
    ----------
    inst           : built fedhpc Instance.
    pop_size       : population size (individuals per generation).
    n_gen          : number of generations.
    seed           : RNG seed for reproducibility.
    n_threads      : OpenMP thread count; 0 = use all available cores.
    p_mut_start    : mutation-rate schedule start. ``<0`` (default) resolves to
                     the fixed formula rate ``2/n_jobs``.
    p_mut_end      : mutation-rate schedule end. ``<0`` (default) holds the
                     resolved start rate constant (no annealing). When both are
                     given, the rate is linearly annealed start→end across
                     generations.
    crossover_kind : 0 = two-point (default), 1 = uniform (per-gene coin flip).
    tourn_k        : mating-tournament size. 2 (default) = original binary
                     tournament; larger values increase selection pressure.
    local_search_interval : generations between periodic capacity-repair /
                     cost-descent local search on the population (see
                     ga_common.hpp's ``local_search``). ``<0`` (default)
                     resolves to ~10 applications spread across the run;
                     ``0`` disables it, restoring seeds+final-polish-only
                     behaviour. Always applied to the heuristic seeds and the
                     final population regardless of this setting.
    sched_repair    : ``1`` (default) runs the earliest-feasible SPT
                     list-scheduling repair (``schedule_repair`` in
                     ga_common.hpp) on the heuristic seeds and the final
                     population, right after ``local_search``: it keeps each
                     job's type (cost is start-independent) and left-shifts
                     starts to the earliest capacity-feasible slot, jobs taken
                     shortest-processing-time-first. Closes the scheduling-
                     subproblem gap coordinate descent can't, especially at the
                     low-cost / high-turnaround corner. Chosen as the default
                     via A/B benchmark (see scripts/ab_sched_repair.py);
                     ``0`` = pre-change behaviour, byte-for-byte. ``2`` also
                     lets the decoder spread each job's schedule across every
                     equal-price type (e.g. multiple free on-prem pools),
                     which further improves NSGA-II / NSGA-III at the
                     cost-minimal end but regresses MOEA/D — opt-in only.
    ablate         : diagnostic bitmask (AblateFlag in ga_common.hpp) that
                     removes one component at a time for the ablation study
                     (scripts/ablation_real.py). 0 (default) = full algorithm.
    extra_seeds    : caller-supplied warm-start genomes (list of slot-index
                     vectors, one entry per job into ``_job_slots(inst)``);
                     prepended to the heuristic seeds and repaired the same
                     way. Out-of-range genes are clamped; wrong-length ones
                     skipped.
    lp_seeds       : if >0, additionally seed from the rounded LP relaxation
                     of the weighted-sum MIP at that many λ values spread on
                     [0, 1] (needs Gurobi; ~85 s–9 min per solve). A/B on the
                     two 10-min instances: −21 %% IGD for NSGA-II/III on the
                     *uncongested* 964-job instance, neutral-to-negative on
                     the congested 3340-job one, and it hurts MOEA/D on
                     both — opt-in, off by default.
    lp_ref         : (f1_T, f2_T, f1_0[, f2_0]) to normalise the LP λ sweep; a rough
                     estimate from the repaired heuristic seeds is used if None.
    profile        : if True, print a per-phase timing breakdown to stderr.

    Returns
    -------
    Feasible non-dominated solutions (status="heuristic"). Not guaranteed
    globally optimal — use MIP-based pareto.py for exact results.
    """
    _require_ext()
    raw, prof = _ext.nsga2(
        n_jobs         = len(inst.jobs),
        job_slots      = _job_slots_ext(inst),
        type_cap       = _type_cap(inst),
        init_occ       = _init_occ(inst),
        pop_size       = pop_size,
        n_gen          = n_gen,
        seed           = seed,
        n_threads      = n_threads,
        p_mut_start    = p_mut_start,
        p_mut_end      = p_mut_end,
        crossover_kind = crossover_kind,
        tourn_k        = tourn_k,
        local_search_interval = local_search_interval,
        sched_repair    = sched_repair,
        ablate          = ablate,
        extra_seeds     = list(extra_seeds or []) + _mo_lp_seeds(inst, lp_seeds, lp_ref),
    )
    if profile:
        _print_profile(prof, algorithm="nsga2",
                       label=f"pop={pop_size}  threads={n_threads or 'all'}")
    return _to_solutions(inst, raw)


def nsga3_frontier(
    inst: Instance,
    *,
    pop_size: int = 400,
    n_divisions: int = 399,
    n_gen: int = 200,
    seed: int = 42,
    n_threads: int = 0,
    p_mut_start: float = -1.0,
    p_mut_end: float = -1.0,
    crossover_kind: int = 0,
    tourn_k: int = 2,
    local_search_interval: int = -1,
    sched_repair: int = 1,
    ablate: int = 0,
    extra_seeds: list[list[int]] | None = None,
    lp_seeds: int = 0,
    lp_ref: tuple | None = None,
    profile: bool = False,
) -> list[Solution]:
    """Approximate the Pareto frontier via NSGA-III (Deb & Jain 2014).

    NSGA-III replaces NSGA-II's crowding-distance diversity mechanism with
    structured Das-Dennis reference points on the objective unit hyperplane.
    Each generation the combined pool is normalized, individuals are associated
    with their nearest reference point, and survival selection from the critical
    front uses niching counts to ensure even reference-point coverage.

    Parameters
    ----------
    inst        : built fedhpc Instance.
    pop_size    : population size.  Should equal ``n_divisions + 1`` for best
                  reference-point coverage (default 400 matches default 399 divisions).
    n_divisions : number of divisions along each objective axis for the Das-Dennis
                  reference-point lattice.  Produces ``n_divisions + 1`` reference
                  points for the 2-objective case.
    n_gen       : number of generations.
    seed        : RNG seed for reproducibility.
    n_threads   : OpenMP thread count; 0 = use all available cores.
    p_mut_start : mutation-rate schedule start. ``<0`` (default) resolves to
                  the fixed formula rate ``2/n_jobs``.
    p_mut_end   : mutation-rate schedule end. ``<0`` (default) holds the
                  resolved start rate constant (no annealing). When both are
                  given, the rate is linearly annealed start→end across
                  generations.
    crossover_kind : 0 = two-point (default), 1 = uniform (per-gene coin flip).
    tourn_k     : mating-tournament size. 2 (default) = original binary
                  tournament; larger values increase selection pressure.
    local_search_interval : generations between periodic capacity-repair /
                  cost-descent local search on the population; see
                  nsga2_frontier for the convention.
    sched_repair : ``1`` (default) SPT list-scheduling repair on seeds + final
                  population; ``0`` = pre-change; ``2`` adds equal-price pool balancing.
                  See ``nsga2_frontier``.
    ablate      : diagnostic component-removal bitmask; 0 (default) = full run.
    profile     : if True, print a per-phase timing breakdown to stderr.

    Returns
    -------
    Feasible non-dominated solutions (status="heuristic"). Not guaranteed
    globally optimal — use MIP-based pareto.py for exact results.
    """
    _require_ext()
    raw, prof = _ext.nsga3(
        n_jobs         = len(inst.jobs),
        job_slots      = _job_slots_ext(inst),
        type_cap       = _type_cap(inst),
        init_occ       = _init_occ(inst),
        pop_size       = pop_size,
        n_divisions    = n_divisions,
        n_gen          = n_gen,
        seed           = seed,
        n_threads      = n_threads,
        p_mut_start    = p_mut_start,
        p_mut_end      = p_mut_end,
        crossover_kind = crossover_kind,
        tourn_k        = tourn_k,
        local_search_interval = local_search_interval,
        sched_repair    = sched_repair,
        ablate          = ablate,
        extra_seeds     = list(extra_seeds or []) + _mo_lp_seeds(inst, lp_seeds, lp_ref),
    )
    if profile:
        _print_profile(prof, algorithm="nsga3",
                       label=f"pop={pop_size}  divs={n_divisions}  threads={n_threads or 'all'}")
    return _to_solutions(inst, raw)


def moead_frontier(
    inst: Instance,
    *,
    n_weights: int = 400,
    n_gen: int = 200,
    neighborhood_size: int = 20,
    seed: int = 42,
    n_threads: int = 0,
    max_replace: int = 5,
    p_mut_start: float = -1.0,
    p_mut_end: float = -1.0,
    crossover_kind: int = 0,
    archive_size: int = 20,
    local_search_interval: int = -1,
    sched_repair: int = 1,
    scalar_ls_interval: int = -30,
    ablate: int = 0,
    extra_seeds: list[list[int]] | None = None,
    lp_seeds: int = 0,
    lp_ref: tuple | None = None,
    profile: bool = False,
) -> list[Solution]:
    """Approximate the Pareto frontier via MOEA/D (Tchebycheff decomposition).

    Parameters
    ----------
    inst              : built fedhpc Instance.
    n_weights         : number of weight vectors (= population size).
    n_gen             : number of generations.
    neighborhood_size : |T| nearest weight vectors used for mating/replacement.
    seed              : RNG seed for reproducibility.
    n_threads         : OpenMP thread count; 0 = use all available cores.
    max_replace       : cap on how many neighbours a single child may overwrite
                        per generation (Zhang & Li's ``nr``). Default 5, chosen
                        via A/B benchmark against the original unbounded
                        replacement (ΔHV positive across small/medium/large
                        instances; see ablation.py). ``<=0`` disables the cap
                        and reproduces the original unbounded replacement.
    p_mut_start       : mutation-rate schedule start. ``<0`` (default) resolves
                        to the fixed formula rate ``1/n_jobs``.
    p_mut_end         : mutation-rate schedule end. ``<0`` (default) holds the
                        resolved start rate constant (no annealing). When both
                        are given, the rate is linearly annealed start→end
                        across generations.
    crossover_kind    : 0 = two-point (default), 1 = uniform (per-gene coin flip).
    archive_size      : bounded external elitist archive capacity, merged into
                        the returned front at extraction. Recovers points that
                        bounded neighbourhood replacement (max_replace) can
                        overwrite and lose. Default 20, chosen via A/B
                        benchmark (consistent small ΔHV gain and higher
                        cardinality across small/medium/large; plateaus at 20,
                        see ablation.py). ``<=0`` disables it.
    local_search_interval : generations between periodic capacity-repair /
                        cost-descent local search on the population; see
                        nsga2_frontier for the convention.
    sched_repair : ``1`` (default) SPT list-scheduling repair on seeds + final
                        population; ``0`` = pre-change; ``2`` adds equal-price pool balancing.
                        See ``nsga2_frontier``.
    scalar_ls_interval : *scalarised* local search — a weighted-sum type-flip
                        hill climb (``weighted_local_search`` in
                        ``_ext/weighted.hpp``, the same operator
                        ``weighted_solve`` uses), run on each subproblem's
                        solution along its own normalised Tchebycheff weight
                        direction. Unlike the dominance-only ``local_search``
                        (which only accepts weakly-dominating / violation-
                        reducing moves) it can make trade-off moves — the
                        gradient the middle of the front needs, where the
                        dominance operators stall.
                          ``< 0`` (default ``-30``): a strong two-pass polish
                        of the final population only, budget ``|value|``; the
                        polished points are emitted *alongside* the unpolished
                        ones so the Pareto filter keeps whichever dominates —
                        pure upside, never loses coverage. A/B on the 964-job
                        instance: IGD −13 %%, GD −8 %%, eps+ unchanged, ~3×
                        wall time (still <12 s); on medium/large vs the exact
                        front IGD roughly halves. ``0``: disabled, output
                        byte-for-byte identical to the pre-change behaviour
                        (the raw ``_ext.moead`` binding default). ``> 0``: an
                        in-loop pass every ``value`` generations *plus* the
                        final polish (higher IGD still but perturbs MOEA/D's
                        spread — costs eps+ at the extremes). Deterministic for
                        a fixed ``(seed, n_threads)`` — the operator carries no
                        RNG.
    ablate            : diagnostic component-removal bitmask; 0 (default) = full run.
    profile           : if True, print a per-phase timing breakdown to stderr.

    Returns
    -------
    Feasible non-dominated solutions (status="heuristic"). Not guaranteed
    globally optimal — use MIP-based pareto.py for exact results.
    """
    _require_ext()
    raw, prof = _ext.moead(
        n_jobs            = len(inst.jobs),
        job_slots         = _job_slots_ext(inst),
        type_cap          = _type_cap(inst),
        init_occ          = _init_occ(inst),
        n_weights         = n_weights,
        n_gen             = n_gen,
        neighborhood_size = neighborhood_size,
        seed              = seed,
        n_threads         = n_threads,
        max_replace       = max_replace,
        p_mut_start       = p_mut_start,
        p_mut_end         = p_mut_end,
        crossover_kind    = crossover_kind,
        archive_size      = archive_size,
        local_search_interval = local_search_interval,
        sched_repair    = sched_repair,
        scalar_ls_interval = scalar_ls_interval,
        ablate          = ablate,
        extra_seeds     = list(extra_seeds or []) + _mo_lp_seeds(inst, lp_seeds, lp_ref),
    )
    if profile:
        _print_profile(prof, algorithm="moead",
                       label=f"weights={n_weights}  T={neighborhood_size}  threads={n_threads or 'all'}")
    return _to_solutions(inst, raw)


def _lp_relaxation_seeds(
    inst: Instance,
    lambdas,
    *,
    formulation=None,
    f1_T: float | None = None,
    f2_T: float | None = None,
    f1_0: float | None = None,
    f2_0: float = 0.0,
    **gurobi_params,
) -> list[list[int]]:
    """Round the LP relaxation of the weighted-sum MIP into EA seed genomes.

    For each ``lam`` in ``lambdas`` the (already-built) space-time model's
    objective is set to the normalised weighted sum
    ``(lam/(f1_0-f1_T))·f1 + ((1-lam)/(f2_T-f2_0))·f2`` (falling back to unnormalised
    ``lam·f1 + (1-lam)·f2`` when reference points are not given), integrality is
    relaxed, the barrier LP is solved, and each job is assigned to the
    ``(type, start)`` slot carrying the most LP mass. The result is a gene
    vector (one slot index per job into ``_job_slots(inst)``) suitable for
    ``extra_seeds=``.

    Requires Gurobi. The LP is much cheaper than the MIP but still the
    dominant cost for these instances (~1-10 min on the 10-min workloads) —
    this is an opt-in seed source, not on by default. Deterministic for fixed
    solver settings; one model is built and reused across all ``lambdas``.
    """
    import gurobipy as gp  # noqa: F401  (import here: EA has no hard Gurobi dep)
    from gurobipy import GRB

    from .formulations import SpaceTimeFormulation

    fmt = formulation or SpaceTimeFormulation()
    mdl, vars_ = fmt.build(inst)
    x = vars_["x"]
    f1e = fmt.f1_expr(inst, x)
    f2e = fmt.f2_expr(inst, x)
    for v in mdl.getVars():
        v.vtype = GRB.CONTINUOUS
    mdl.setParam("OutputFlag", 0)
    mdl.setParam("Method", 2)      # barrier
    mdl.setParam("Crossover", 0)
    for k, val in gurobi_params.items():
        mdl.setParam(k, val)

    norm = f1_T is not None and f2_T is not None and f1_0 is not None \
        and f1_0 > f1_T + 1e-8 and f2_T - f2_0 > 1e-8

    slots = _job_slots(inst)   # pruned per-job slot tables — gene index domain
    out: list[list[int]] = []
    for lam in lambdas:
        if norm:
            obj = (lam / (f1_0 - f1_T)) * f1e + ((1.0 - lam) / (f2_T - f2_0)) * f2e
        else:
            obj = lam * f1e + (1.0 - lam) * f2e
        mdl.setObjective(obj, GRB.MINIMIZE)
        mdl.optimize()
        if mdl.SolCount == 0:
            continue
        xval = dict(zip(x, mdl.getAttr("X", list(x.values()))))
        genome: list[int] = []
        for j in inst.jobs:
            best_k, best_v = 0, -1.0
            for k, (m, t, *_rest) in enumerate(slots[j.id]):
                v = xval.get((j.id, m, t), 0.0)
                if v > best_v:
                    best_v, best_k = v, k
            genome.append(best_k)
        out.append(genome)
    return out


def _rough_ref_points(inst: Instance) -> tuple[float, float, float]:
    """Cheap (f1_T, f2_T, f1_0) estimate from the post-repair heuristic seeds —
    just enough to normalise the λ sweep for ``lp_seeds``. Not accurate."""
    ts = time_seeds(inst)
    f1s = [d["f1_after"] for d in ts]
    f2s = [d["f2_after"] for d in ts]
    f1_T = min(f1s)
    f1_0 = max(f1s)
    f2_T = max(f2s)
    return float(f1_T), max(float(f2_T), 1.0), float(f1_0)


def _mo_lp_seeds(inst: Instance, lp_seeds: int, lp_ref, **gp) -> list[list[int]]:
    if lp_seeds <= 0:
        return []
    import numpy as _np
    f1_T, f2_T, f1_0, *f2_0 = lp_ref if lp_ref else _rough_ref_points(inst)
    lams = _np.linspace(0.0, 1.0, lp_seeds).tolist()
    return _lp_relaxation_seeds(inst, lams, f1_T=f1_T, f2_T=f2_T, f1_0=f1_0,
                                f2_0=f2_0[0] if f2_0 else 0.0, **gp)


def _weighted_raw(
    inst: Instance, w1: float, w2: float, f1_cap: float, *,
    pop_size: int, n_gen: int, seed: int, n_threads: int,
    ls_moves: int, restart_patience: int, shortlist: int, ablate: int = 0,
    extra_seeds: list[list[int]] | None = None,
    xover_mode: int = 0,
    mut_mode: int = 0,
    decode_order: int = 0,
    fbi_passes: int = 0,
    ls_mode: int = 0,
) -> tuple[list[tuple[int, int]], float, float, float, int]:
    _require_ext()
    return _ext.weighted(
        n_jobs          = len(inst.jobs),
        job_slots       = _job_slots_ext(inst),
        type_cap        = _type_cap(inst),
        init_occ        = _init_occ(inst),
        w1              = w1,
        w2              = w2,
        f1_cap          = f1_cap,
        pop_size        = pop_size,
        n_gen           = n_gen,
        seed            = seed,
        n_threads       = n_threads,
        ls_moves        = ls_moves,
        restart_patience= restart_patience,
        shortlist       = shortlist,
        ablate          = ablate,
        extra_seeds     = extra_seeds or [],
        xover_mode      = xover_mode,
        mut_mode        = mut_mode,
        decode_order    = decode_order,
        fbi_passes      = fbi_passes,
        ls_mode         = ls_mode,
    )


#: The ``ga_mid`` preset of the dispatch study (results/generated_bench/dispatch_study/README.md,
#: final arms; overseer's ``fedhpc_solver = ga_mid``), for :func:`weighted_solve_memetic`.
GA_MID = dict(flags=12352, adapt=215, shortlist=48, pop_size=16, n_gen=120)
#: ``flags`` bit of the urgent-first WSPT priority (:func:`weighted_solve_memetic`).
URGENT_FIRST = 1 << 22


def _memetic_raw(inst: Instance, w1: float, w2: float, f1_cap: float, *, seed: int,
                 n_threads: int, **kw) -> tuple[float, float]:
    """``(f1, f2)`` of :func:`weighted_solve_memetic` at fixed raw weights and cap
    (``kw``: its settings, ``ls_moves``/``restart_patience``/``xover_mode`` defaulted)."""
    _require_ext()
    kw = dict(dict(ls_moves=8, restart_patience=6, xover_mode=2, mu=-1.0, ablate=0), **kw)
    _asgn, f1, f2, _g, _st = _ext.weighted_memetic(
        n_jobs=len(inst.jobs), job_slots=_job_slots_ext(inst, require_unit=False),
        type_cap=_type_cap(inst, require_unit=False), init_occ=_init_occ(inst), H=inst.horizon,
        jobs=_dispatch_jobs(inst), w1=w1, w2=w2, f1_cap=f1_cap, seed=seed, n_threads=n_threads,
        nodes=_dispatch_nodes(inst), **kw)
    return f1, f2


def _onprem_free_candidates(inst: Instance, *, seed: int, n_threads: int) -> list[tuple[float, float]]:
    """``(f1, f2)`` of on-prem-only schedules, the cost-first candidates when
    every job has an on-prem option: the urgent-first dispatch ILS on the
    on-prem options alone, and :func:`baselines.onprem_only_spt_late`. The
    plain priorities leave the long jobs to the end of the horizon there
    (f1 +100-240 % above the exact min-f1 free schedule on congested
    instances); these two are 0-5 % above it (2026-12-14). Complete
    schedules only."""
    from . import baselines
    cap = _type_cap(inst, require_unit=False)
    jobs = [(a, w, [o for o in opts if cap[o[0]] >= 0]) for a, w, opts in _dispatch_jobs(inst)]
    if not all(opts for _a, _w, opts in jobs):
        return []
    out = []
    asgn, f1, f2, _g, _st = _ext.weighted_dispatch(
        H=inst.horizon, jobs=jobs, type_cap=cap, init_occ=_init_occ(inst), w1=1.0, w2=0.0,
        f1_cap=1e18, seed=seed, n_threads=n_threads, K=64, n_kicks=16, kick_size=16,
        flags=64 | 4096 | 8192 | URGENT_FIRST, mu=-1.0, kick_patience=5, K_max=256,
        nodes=_dispatch_nodes(inst))
    if len(asgn) == len(inst.jobs):
        out.append((f1, f2))
    sol = baselines.onprem_only_spt_late(inst)
    if len(sol.assignment) == len(inst.jobs):
        out.append((sol.f1, sol.f2))
    return out


#: Estimators of :func:`heuristic_weighted_sum_reference` by default.
REFERENCE_ESTIMATORS = ("ga_mid", "dispatch", "greedy", "onprem")


def heuristic_weighted_sum_reference(
    inst: Instance, *, seed: int = 42, n_threads: int = 0,
    estimators: tuple[str, ...] | str = REFERENCE_ESTIMATORS,
    pop_size: int | None = None, n_gen: int | None = None, ls_moves: int | None = None,
    restart_patience: int | None = None, shortlist: int | None = None,
) -> tuple[float, float, float, float]:
    """Heuristic estimates of the four weighted-sum reference points
    ``(f1_T, f2_T, f1_0, f2_0)``: the best of several heuristics on each.

    Mirrors ``pareto.weighted_sum_reference(min_cost_reference=True)`` (which
    solves them exactly with Gurobi):

    - ``f1_T``  ≈ minimum total turnaround        (weights w1=1, w2=0)
    - ``f2_T``  ≈ minimum cost at that turnaround  (w1 huge, w2=1, f1 capped at f1_T)
    - ``f1_0``, ``f2_0`` ≈ the lex-min (f2, f1) point (w1=1, w2 huge): the
      turnaround and cost of the cheapest schedule found — f2_0 = 0 whenever
      a free one is found

    ``estimators`` (a name or a tuple of names), each giving a time-first and
    a cost-first candidate:

    - ``"ga_mid"``: :func:`weighted_solve_memetic` with the :data:`GA_MID`
      preset (plus the urgent-first priority on multi-node instances, as
      overseer's GA does) at the raw extreme weights. Its cost-first run is
      skipped when an ``"onprem"`` candidate is free (nothing can be cheaper,
      and its free schedules leave the long jobs late: f1 2-3x theirs).
    - ``"dispatch"``: the dispatch ILS (:func:`weighted_solve_dispatch`),
      same weights.
    - ``"slot_ga"``: the slot-genome GA of :func:`weighted_solve` (one-node
      instances only; the sole estimator before 2026-12-14). Slow (100-300 s
      on 3340-job instances) and dominated on the generated bench; not a default.
    - ``"greedy"``: the greedy earliest-completion schedule.
    - ``"onprem"``: cost-first only, when every job has an on-prem option:
      :func:`_onprem_free_candidates`.

    Time-first pair: the smallest f1_T over the candidates (ties within 0.5,
    the cap slack, go to the lower f2_T); a GA/ILS candidate pairs its f1-only
    run's f1 with the cost of its run capped at that f1 + 0.5. Cost-first
    pair: the smallest f2 (ties within half a cost unit go to the lower f1).
    Each pair comes from one estimator, so it is attainable.

    On the 23 B_pos generated instances (2026-12-14, MOSPACE review GA
    reference study): f1_T exact or within 0.1 %, f2_T well below the slot
    GA's, f1_0 0-5 % above exact (slot GA alone: 0-6.3 %), in ~10-30 s per
    3340-job instance.

    ``pop_size``, ``n_gen``, ``ls_moves``, ``restart_patience`` and
    ``shortlist`` override the GA estimators' settings. Upper bounds on /
    close approximations of the true reference points — good enough to scale
    the weighted-sum objective, not a replacement for the exact values.
    """
    from . import baselines

    names = (estimators,) if isinstance(estimators, str) else tuple(estimators)
    known = {"ga_mid", "dispatch", "slot_ga", "greedy", "onprem"}
    if not names or set(names) - known:
        raise ValueError(f"estimators must be a non-empty subset of {sorted(known)}, not {estimators!r}")
    over = {k: v for k, v in dict(pop_size=pop_size, n_gen=n_gen, ls_moves=ls_moves,
                                  restart_patience=restart_patience, shortlist=shortlist).items()
            if v is not None}
    half = 0.5 * inst.cost_resolution
    time_first: list[tuple[float, float]] = []
    cost_first: list[tuple[float, float]] = []
    if "onprem" in names:
        cost_first += _onprem_free_candidates(inst, seed=seed, n_threads=n_threads)
    free = any(c2 <= half for _c1, c2 in cost_first)

    solvers = []
    if "ga_mid" in names:
        kw = dict(GA_MID, **over)
        if not inst.unit_demand:
            kw["flags"] |= URGENT_FIRST
        solvers.append((lambda w1, w2, cap, kw=kw: _memetic_raw(  # noqa: E731
            inst, w1, w2, cap, seed=seed, n_threads=n_threads, **kw), free))
    if "dispatch" in names:
        solvers.append((lambda w1, w2, cap: _dispatch_raw(  # noqa: E731
            inst, w1, w2, cap, seed=seed, n_threads=n_threads), False))
    if "slot_ga" in names and inst.unit_demand:   # it counts one unit per job
        kw = dict(dict(pop_size=24, n_gen=40, ls_moves=6, restart_patience=6, shortlist=24), **over)
        solvers.append((lambda w1, w2, cap, kw=kw: _weighted_raw(  # noqa: E731
            inst, w1, w2, cap, seed=seed, n_threads=n_threads, xover_mode=2, **kw)[1:3], False))
    for solve, skip_cost_first in solvers:
        f1_T, _ = solve(1.0, 0.0, 1e18)
        _, f2_T = solve(1e6, 1.0, f1_T + 0.5)
        time_first.append((f1_T, f2_T))
        if not skip_cost_first:
            cost_first.append(solve(1.0, 1e6, 1e18))
    if "greedy" in names:
        g = baselines.greedy_earliest_completion(inst)
        if len(g.assignment) == len(inst.jobs):
            time_first.append((g.f1, g.f2))
            cost_first.append((g.f1, g.f2))
    if not time_first or not cost_first:
        raise ValueError(f"estimators {names!r} found no complete schedule for a reference point")
    m1 = min(c[0] for c in time_first)
    f1_T, f2_T = min((c for c in time_first if c[0] <= m1 + 0.5), key=lambda c: (c[1], c[0]))
    m2 = min(c[1] for c in cost_first)
    f1_0, f2_0 = min((c for c in cost_first if c[1] <= m2 + half), key=lambda c: (c[0], c[1]))
    return float(f1_T), float(f2_T), float(f1_0), float(f2_0)


def _dispatch_raw(inst: Instance, w1: float, w2: float, f1_cap: float, *, seed: int,
                  n_threads: int, n_kicks: int = 16) -> tuple[float, float]:
    """``(f1, f2)`` of a light :func:`weighted_solve_dispatch` run at fixed
    weights, for the reference points of multi-node instances."""
    _require_ext()
    _asgn, f1, f2, _g, _st = _ext.weighted_dispatch(
        H=inst.horizon, jobs=_dispatch_jobs(inst), type_cap=_type_cap(inst, require_unit=False),
        init_occ=_init_occ(inst), w1=w1, w2=w2, f1_cap=f1_cap, seed=seed, n_threads=n_threads,
        K=64, n_kicks=n_kicks, kick_size=16, flags=64 | 4096 | 8192, mu=-1.0,
        kick_patience=5, K_max=256, nodes=_dispatch_nodes(inst))
    return f1, f2


def heuristic_weighted_reference_points(
    inst: Instance, *, seed: int = 42, n_threads: int = 0,
    estimators: tuple[str, ...] | str = REFERENCE_ESTIMATORS,
    pop_size: int | None = None, n_gen: int | None = None, ls_moves: int | None = None,
    restart_patience: int | None = None, shortlist: int | None = None,
) -> tuple[float, float, float]:
    """``(f1_T, f2_T, f1_0)`` of :func:`heuristic_weighted_sum_reference`,
    as ``pareto._reference_points`` is of ``pareto.weighted_sum_reference``."""
    return heuristic_weighted_sum_reference(
        inst, seed=seed, n_threads=n_threads, estimators=estimators, pop_size=pop_size, n_gen=n_gen,
        ls_moves=ls_moves, restart_patience=restart_patience, shortlist=shortlist,
    )[:3]


def _heuristic_weights(inst, lam, f1_T, f2_T, f1_0, f2_0, *, seed, n_threads):
    """``((f1_T, f2_T, f1_0, f2_0), (w1, w2, f1_cap))`` for the C++ weighted
    solvers: the weights of model.weighted_sum_terms (its offset cannot change
    a heuristic's ranking), or min f2 when degenerate
    (model.weighted_sum_degenerate). Missing reference points — any of f1_T,
    f2_T, f1_0 None — are all estimated by
    :func:`heuristic_weighted_sum_reference`, f2_0 included."""
    if f1_T is None or f2_T is None or f1_0 is None:
        f1_T, f2_T, f1_0, f2_0 = heuristic_weighted_sum_reference(
            inst, seed=seed, n_threads=n_threads,
        )
    refs = (f1_T, f2_T, f1_0, f2_0)
    if f1_0 <= f1_T + 1e-8 or f2_T - f2_0 <= 1e-8:
        return refs, (1e-6, 1.0, f1_0)
    return refs, (lam / (f1_0 - f1_T), (1.0 - lam) / (f2_T - f2_0), f1_0)


def weighted_solve(
    inst: Instance,
    lam: float,
    *,
    f1_T: float | None = None,
    f2_T: float | None = None,
    f1_0: float | None = None,
    f2_0: float = 0.0,
    pop_size: int = 32,
    n_gen: int = 60,
    seed: int = 42,
    n_threads: int = 0,
    ls_moves: int = 8,
    restart_patience: int = 6,
    shortlist: int = 24,
    ablate: int = 0,
    lp_seed: bool = False,
    xover_mode: int = 2,
    mut_mode: int = 0,
    decode_order: int = 1,
    fbi_passes: int = 0,
    ls_mode: int = 0,
) -> Solution:
    """Heuristically minimise ``lam·f̂1 + (1−lam)·f̂2`` (the single-objective
    weighted-sum scalarisation), returning one feasible ``Solution``.

    ``lp_seed`` (default False): also seed the memetic GA from the rounded LP
    relaxation of the weighted-sum MIP at this ``lam`` (needs Gurobi; adds the
    LP solve time — ~85 s on the 964-job instance, ~9 min on the 3340-job one).
    A/B: cuts the gap to the Gurobi optimum roughly in half at the knee on the
    964-job instance, ~0.3 pp on the 3340-job one.

    Solves the *same* normalised objective as :func:`model.solve_weighted_sum`
    — ``(lam/(f1_0−f1_T))·f1 + ((1−lam)/(f2_T−f2_0))·f2`` subject to ``f1 ≤ f1_0`` —
    but with a memetic metaheuristic (see ``_ext/weighted.hpp``): a small
    population of per-job type-assignment vectors, each decoded to a schedule
    by the SPT list-scheduling repair plus (``decode_order=1``, the default) an
    Extract-from-Preempt re-decode in preemptive-SRPT completion order, refined
    by a greedy scalar type-flip local search, recombined by
    **Multi-Step Crossover Fusion** (``xover_mode``
    2, the default — a short scalar-guided walk from one parent toward the
    other; A/B on the two 10-min instances: gap to the Gurobi optimum
    +2.0 %%→+0.3 %% / +3.9 %%→+3.5 %% vs plain two-point), with ILS
    perturbation kicks to escape local optima. ``xover_mode`` 0 = two-point,
    1 = none (pure multi-start ILS); the raw ``_ext`` binding still defaults
    to 0. ``mut_mode`` 1 = scalar-directed reinsert mutation (Feltl & Raidl
    style) — implemented, but ~neutral on the 10-min instances now that MSXF +
    the local search carry the search, so the default stays 0 (uniform
    resample).

    Parameters
    ----------
    lam              : trade-off weight in ``[0, 1]`` (1 → pure turnaround).
    f1_T, f2_T, f1_0 : weighted-sum reference points (see
                       ``pareto.weighted_sum_reference``). If any is ``None``
                       all four are estimated via
                       :func:`heuristic_weighted_sum_reference`.
    f2_0             : cost at the cheap end (``f2_0`` of
                       ``pareto.weighted_sum_reference``); 0 unless no
                       schedule is free.
    pop_size, n_gen  : memetic-GA population and generation count.
    ls_moves         : max improving type-flips per local-search call
                       (``·3`` for the final polish).
    restart_patience : generations without improvement before an ILS kick
                       (``0`` disables kicks).
    shortlist        : type-flip candidates decoded exactly per local-search
                       step (ranked first by an O(1) Δobjective estimate).
    decode_order     : 1 (default) additionally tries an Extract-from-Preempt
                       re-decode (preemptive-SRPT completion order — release-date
                       aware, the 2-approx order of Phillips-Stein-Wein) per
                       individual, keeping the lower f1; f2 is unchanged so g is
                       monotone. 2 tries a WSPT/Smith-rule re-decode, intended
                       for weighted-completion objectives. 0 = SPT only (the raw
                       ``_ext.weighted`` binding still defaults to 0). Promoted
                       to 1 by an A/B: neutral on the 964-job instance, ~1–5 pp
                       gap reduction at the turnaround corner on the congested
                       3340-job instance, seed-stable, ~1.5× wall time.
    fbi_passes       : >0 applies that many forward-backward improvement (double
                       justification, Valls-Ballestin-Quintanilla 2005) passes
                       per individual, keeping the lower f1. 0 (default) off.
    ls_mode          : 0 (default) = type-flip local search; 1 = on-prem/cloud
                       split flip (one candidate per job, half the shortlist
                       est-ranked, half random), the neighbourhood of
                       :func:`weighted_solve_dispatch`.
    seed, n_threads  : determinism / OpenMP controls (bit-for-bit stable for a
                       fixed ``(seed, n_threads)``).

    Returns
    -------
    A single feasible ``Solution`` with ``status="heuristic"``.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")

    (f1_T, f2_T, f1_0, f2_0), (w1, w2, f1_cap) = _heuristic_weights(
        inst, lam, f1_T, f2_T, f1_0, f2_0, seed=seed, n_threads=n_threads)

    extra = None
    if lp_seed:
        extra = _lp_relaxation_seeds(inst, [lam], f1_T=f1_T, f2_T=f2_T, f1_0=f1_0, f2_0=f2_0)

    asgn, f1, f2, _g, _ls = _weighted_raw(
        inst, w1, w2, f1_cap, pop_size=pop_size, n_gen=n_gen, seed=seed,
        n_threads=n_threads, ls_moves=ls_moves, restart_patience=restart_patience,
        shortlist=shortlist, ablate=ablate, extra_seeds=extra, xover_mode=xover_mode,
        mut_mode=mut_mode, decode_order=decode_order, fbi_passes=fbi_passes,
        ls_mode=ls_mode,
    )
    return _to_solutions(inst, [(asgn, f1, f2)])[0]


def weighted_solve_brkga(
    inst: Instance,
    lam: float,
    *,
    f1_T: float | None = None,
    f2_T: float | None = None,
    f1_0: float | None = None,
    f2_0: float = 0.0,
    pop_size: int = 48,
    n_gen: int = 100,
    seed: int = 42,
    n_threads: int = 0,
    ablate: int = 0,
    lp_seed: bool = False,
    use_delay: bool = True,
    local_polish: int = 2,
) -> Solution:
    """Weighted-sum solve with the random-key / serial-SGS encoding (options
    B + C; see ``_ext/weighted_brkga.hpp``).

    The genotype is ``3*n_jobs`` random keys — priority, delay, type — and the
    decoder is a serial schedule generation scheme run in the evolved priority
    order, with a per-job delay floor (``use_delay``; parameterized-active
    schedules, Mendes-Gonçalves-Resende 2005). Serial SGS generates the active
    schedules, so an optimal schedule is reachable — unlike the fixed SPT order
    of :func:`weighted_solve`. BRKGA population management (elite / mutant /
    biased-uniform crossover). ``local_polish``: 0 = none, 1 = start-time
    re-optimisation on the key-chosen types only, 2 (default) = also the scalar
    type-flip local search with the improved types written back into the keys
    (memetic BRKGA).

    Same normalised objective and reference-point handling as
    :func:`weighted_solve`; returns one feasible ``Solution``.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    _require_ext()

    (f1_T, f2_T, f1_0, f2_0), (w1, w2, f1_cap) = _heuristic_weights(
        inst, lam, f1_T, f2_T, f1_0, f2_0, seed=seed, n_threads=n_threads)

    extra = None
    if lp_seed:
        extra = _lp_relaxation_seeds(inst, [lam], f1_T=f1_T, f2_T=f2_T, f1_0=f1_0, f2_0=f2_0)

    asgn, f1, f2, _g, _dec = _ext.weighted_brkga(
        n_jobs       = len(inst.jobs),
        job_slots    = _job_slots_ext(inst),
        type_cap     = _type_cap(inst),
        init_occ     = _init_occ(inst),
        w1           = w1,
        w2           = w2,
        f1_cap       = f1_cap,
        pop_size     = pop_size,
        n_gen        = n_gen,
        seed         = seed,
        n_threads    = n_threads,
        ablate       = ablate,
        extra_seeds  = extra or [],
        use_delay    = int(bool(use_delay)),
        local_polish = int(local_polish),
    )
    return _to_solutions(inst, [(asgn, f1, f2)])[0]


def _dispatch_jobs(inst: Instance):
    """C++ payload for ``_ext.weighted_dispatch``: per job (arrival, weight,
    [(type_id, p_occ, cost, earliest_start, latest_start), ...])."""
    _require_no_fixed_costs(inst)
    out = []
    for j in inst.jobs:
        opts = []
        for m_id in inst.F[j.id]:
            ts = inst.T[j.id, m_id]
            opts.append((m_id, inst.p_occ[j.id, m_id], float(inst.c[j.id, m_id]),
                         ts.start, ts.stop - 1))
        out.append((float(j.arrival), float(j.weight), opts))
    return out


def _dispatch_nodes(inst: Instance) -> list[int]:
    """Capacity units per job for the dispatch decoders (``Job.nodes``)."""
    return [int(j.nodes) for j in inst.jobs]


def weighted_solve_dispatch(
    inst: Instance,
    lam: float,
    *,
    f1_T: float | None = None,
    f2_T: float | None = None,
    f1_0: float | None = None,
    f2_0: float = 0.0,
    K: int = 64,
    K_max: int = 256,
    max_iters: int = 100_000,
    n_kicks: int = 60,
    kick_size: int = 16,
    flags: int = 64 | 4096 | 8192,
    ls: bool = True,
    mu: float = -1.0,
    n_mu: int = 1,
    kick_patience: int = 5,
    seed: int = 42,
    n_threads: int = 0,
    return_stats: bool = False,
):
    """Heuristically minimise the weighted-sum scalar of :func:`weighted_solve`
    with the dispatch decoder of ``_ext/weighted_dispatch.hpp``.

    The genome is only the on-prem/cloud split (``auto`` / cloud / on-prem per
    job); the decoder builds the on-prem schedule by time-driven non-delay
    WSPT dispatch over all on-prem types, sends cloud jobs to their best cloud
    type for this scalar, and (``auto``) offloads a waiting job once waiting
    longer would score worse than cloud. A best-improvement local search over
    single genome flips (``K`` est-ranked candidates decoded exactly per step)
    and ``n_kicks`` ILS kicks of ``kick_size`` random flips search the split.

    ``mu`` mixes the dispatch priority from WSPT (0) toward cloud-regret
    density; a negative value searches from the ``n_mu`` best values of a
    grid (ranked by decoding the all-auto genome), splitting the kicks. ``flags`` is the ``DFlag`` ablation bitmask (see the binding
    docstring). ``kick_patience`` stops a start's kicks after that many in a
    row without improvement (0 = all ``n_kicks``).
    With ``return_stats`` returns ``(Solution, stats)``.

    Defaults (2026-11-03, results/generated_bench/dispatch_study): the best
    mu of the grid plus an indifference-deadline EDF start (4096) that decodes
    without the deadline offload (8192), half est-ranked / half random
    candidates (64) decoded in batches of K=64 until one improves, up to
    K_max=256 per step, 60 kicks of 16 split across the two starts with kick
    patience 5. On the 87 non-trivial generated instances × lam 0.25/0.5/0.75
    this cut the mean gap to the exact optimum from 15.1 % to 6.5 % (max
    156 → 58 %) in 3.5× less time than the previous defaults (flags=64,
    K=256, one start, no patience — A/B-selected 2026-10-23 on the two 10-min
    instances). WSPT order starves long jobs on congested capacity, so the
    deadline rule offloads them; EDF serves them first.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    _require_ext()
    _, (w1, w2, f1_cap) = _heuristic_weights(
        inst, lam, f1_T, f2_T, f1_0, f2_0, seed=seed, n_threads=n_threads)
    asgn, f1, f2, _g, stats = _ext.weighted_dispatch(
        H=inst.horizon, jobs=_dispatch_jobs(inst), type_cap=_type_cap(inst, require_unit=False),
        init_occ=_init_occ(inst), w1=w1, w2=w2, f1_cap=f1_cap, seed=seed,
        n_threads=n_threads, K=K, max_iters=max_iters, n_kicks=n_kicks,
        kick_size=kick_size, flags=flags, ls=int(bool(ls)), mu=mu, n_mu=n_mu,
        kick_patience=kick_patience, K_max=K_max, nodes=_dispatch_nodes(inst),
    )
    sol = _to_solutions(inst, [(asgn, f1, f2)])[0]
    return (sol, stats) if return_stats else sol


def weighted_solve_memetic(
    inst: Instance,
    lam: float,
    *,
    f1_T: float | None = None,
    f2_T: float | None = None,
    f1_0: float | None = None,
    f2_0: float = 0.0,
    pop_size: int = 32,
    n_gen: int = 60,
    seed: int = 42,
    n_threads: int = 0,
    ls_moves: int = 8,
    restart_patience: int = 6,
    shortlist: int = 24,
    xover_mode: int = 2,
    flags: int = 64,
    mu: float = -1.0,
    ablate: int = 0,
    adapt: int = 7,
    return_stats: bool = False,
):
    """The memetic GA of :func:`weighted_solve` on the representation of
    :func:`weighted_solve_dispatch` (``_ext/weighted_memetic.hpp``).

    Same population / tournament / crossover (``xover_mode`` 2 = MSXF,
    0 = two-point, 1 = none) / mutation / capped local search / elitism / ILS
    kick loop and parameters as :func:`weighted_solve`, but the genome is the
    per-job auto / cloud / on-prem split, the decoder is the time-driven
    dispatch with deadline offload, and the local search is ``dispatch_ls``
    (``shortlist`` candidates per step; ``flags`` is the ``DFlag`` bitmask,
    128 = weighted.hpp's improving-estimate shortlist). ``mu`` as for
    :func:`weighted_solve_dispatch`; ``ablate`` takes the ga_common ``ABL_*``
    bits. ``flags`` 256 decodes with the serial SGS instead of dispatch, 512
    with the better of both.

    ``adapt`` (``MAdapt`` bitmask) makes decoder settings per-individual and
    evolved instead of fixed for the run: 1 = the mu grid index, 2 = deadline
    offload on/off, 4 = dispatch vs serial SGS decoder; 8 = the local search
    also tries neighbouring settings at each local optimum. Settings are spread
    over the initial population, inherited by crossover and mutated. With
    MA_MU set, ``mu`` is ignored.

    Default ``adapt=7`` (A/B 2026-10-26, both 10-min instances, λ 0.1..0.9,
    seeds 1/7/42, vs the exact reduced SpaceTime optima): mean gap
    +0.116 % / +0.147 % in 2.3 s / 10.5 s, against +0.222 % / +0.379 % for
    fixed decode-only mu (``adapt=0``) and +0.277 % / +5.39 % for
    :func:`weighted_solve`. The mu bit carries the congested instance
    (λ = 0.5: +1.23 % → +0.09 %), the decoder bit the light one (λ ≤ 0.25 →
    optimal); the deadline bit and setting moves (8) measured ~neutral, and
    the best-of decoder (``flags`` 512) matches the adaptive decoder at 2-4×
    the time.

    ``flags`` 4096 adds the indifference-deadline EDF priority of
    :func:`weighted_solve_dispatch` as one more evolved priority (reported
    ``mu`` -2), and 8192 decodes EDF individuals without the deadline offload.
    ``flags`` 4194304 (``1 << 22``) adds the urgent-first WSPT priority (``mu``
    -3, ``set_priority_urgent`` in ``_ext/weighted_dispatch.hpp``): WSPT, with
    the jobs its all-on-prem dispatch cannot start before their latest start
    promoted ahead, in latest-start order. It targets wide multi-node jobs
    whose latest start the horizon forces early (Supercloud ``normal``,
    2026-11-19: 18-28 % -> 2-7 % above the MIP f1); measured neutral on
    one-node instances. With ``pop_size`` below the number of priorities
    (grid + EDF + urgent) the initial spread may never sample the last ones.
    The local search decodes with the fast DEngine (``flags`` 16384: reference
    decoder; bit-identical trajectories, scores re-summed in job order). On the
    261 generated-bench cells (2026-11-04, dispatch_study README, "Memetic with
    EDF") EDF cuts the mean gap 11.4 → 9.4 %, but the ILS of
    :func:`weighted_solve_dispatch` stays ahead (6.5 %) at 2.9× less time.
    The cause is the capped LS: EDF needs 10^2–10^3 moves from all-auto.
    Experimental ``adapt`` bits fix it: 16 seeds all-auto individuals with a
    full LS, 128 limits that to the ILS's two starts, 64 keeps each priority's
    best and 32 polishes to a local optimum. adapt=215 with flags 12352 gives
    mean 5.5 % / median 1.7 % against the ILS's 6.5 / 3.0 % (5.8 / 2.6 % with
    120 kicks at a similar time), at 2.2× the default ILS's time.
    With ``return_stats`` returns ``(Solution, stats)``.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    _require_ext()
    _, (w1, w2, f1_cap) = _heuristic_weights(
        inst, lam, f1_T, f2_T, f1_0, f2_0, seed=seed, n_threads=n_threads)
    asgn, f1, f2, _g, stats = _ext.weighted_memetic(
        n_jobs=len(inst.jobs), job_slots=_job_slots_ext(inst, require_unit=False),
        type_cap=_type_cap(inst, require_unit=False), init_occ=_init_occ(inst), H=inst.horizon,
        jobs=_dispatch_jobs(inst), w1=w1, w2=w2, f1_cap=f1_cap, pop_size=pop_size,
        n_gen=n_gen, seed=seed, n_threads=n_threads, ls_moves=ls_moves,
        restart_patience=restart_patience, shortlist=shortlist, xover_mode=xover_mode,
        flags=flags, mu=mu, ablate=ablate, adapt=adapt, nodes=_dispatch_nodes(inst),
    )
    sol = _to_solutions(inst, [(asgn, f1, f2)])[0]
    return (sol, stats) if return_stats else sol


# ── Priority-key + non-delay-SGS representation ────────────────────────────────
#
# Standard-literature chromosome alternative to the job_slots-index encoding
# above: a job-processing permutation + per-job type-choice index, decoded via
# a non-delay Schedule Generation Scheme (src/fedhpc/_ext/sgs_common.hpp).
# C++ port of scripts/priority_sgs_problem.py's pymoo prototype, for a
# matched-eval-budget comparison against nsga2_frontier/nsga3_frontier/
# moead_frontier. No local_search/schedule_repair/scalar_ls_interval analogue
# exists for this representation (see sgs_algos.hpp's file comment).

def _sgs_candidates(inst: Instance) -> list[list[tuple[int, int, int, int, int, float]]]:
    """Per-job, cost-ascending list of (type_id, p_occ, a_min, t_max_excl, cap, cost).

    cap uses -1 for unlimited capacity (matches SgsCandidate.cap's C++
    convention), unlike Instance.instance_types' capacity=None.
    """
    inst.require_unit_demand("the SGS heuristics (moea)")
    _require_no_fixed_costs(inst)
    if any(j.weight != 1.0 for j in inst.jobs):
        # the SGS decoders compute f1 from arrivals in C++, unweighted
        raise NotImplementedError("Job.weight is not supported by the SGS heuristics")
    cap_of = {m.id: (m.capacity if m.capacity is not None else -1) for m in inst.instance_types}
    out: list[list[tuple[int, int, int, int, int, float]]] = []
    for j in inst.jobs:
        cands = []
        for m_id in inst.F[j.id]:
            Trange = inst.T[j.id, m_id]
            cands.append((
                m_id,
                inst.p_occ[j.id, m_id],
                Trange.start,
                Trange.stop,
                cap_of[m_id],
                inst.c[j.id, m_id],
            ))
        cands.sort(key=lambda c: c[5])
        out.append(cands)
    return out


def nsga2_sgs_frontier(
    inst: Instance,
    *,
    pop_size: int = 400,
    n_gen: int = 200,
    seed: int = 42,
    n_threads: int = 0,
    p_mut_start: float = -1.0,
    p_mut_end: float = -1.0,
    crossover_kind: int = 0,
    tourn_k: int = 2,
    local_search_interval: int = -1,
    profile: bool = False,
) -> list[Solution]:
    """NSGA-II on the priority-key + non-delay-SGS representation.

    Same dominance/crowding selection as nsga2_frontier — see that
    function's docstring for the shared parameters. local_search_interval:
    generations between periodic local_search_sgs() passes on survivors
    (-1 = auto, max(1, n_gen/10)); a final polish always runs before
    extraction. No sched_repair / ablate / extra_seeds (no analogue for
    this representation).
    """
    _require_ext()
    raw, prof = _ext.nsga2_sgs(
        n_jobs   = len(inst.jobs),
        horizon  = inst.horizon,
        arrival  = [float(j.arrival) for j in inst.jobs],
        cand     = _sgs_candidates(inst),
        init_occ = _init_occ(inst),
        pop_size = pop_size,
        n_gen    = n_gen,
        seed     = seed,
        n_threads = n_threads,
        p_mut_start = p_mut_start,
        p_mut_end   = p_mut_end,
        crossover_kind = crossover_kind,
        tourn_k  = tourn_k,
        local_search_interval = local_search_interval,
    )
    if profile:
        _print_profile(prof, algorithm="nsga2", label=f"[SGS] pop={pop_size}")
    return _to_solutions(inst, raw)


def nsga3_sgs_frontier(
    inst: Instance,
    *,
    pop_size: int = 400,
    n_divisions: int = 399,
    n_gen: int = 200,
    seed: int = 42,
    n_threads: int = 0,
    p_mut_start: float = -1.0,
    p_mut_end: float = -1.0,
    crossover_kind: int = 0,
    tourn_k: int = 2,
    local_search_interval: int = -1,
    profile: bool = False,
) -> list[Solution]:
    """NSGA-III on the priority-key + non-delay-SGS representation.

    Same reference-point niching as nsga3_frontier — see that function's
    docstring for the shared parameters. local_search_interval: see
    nsga2_sgs_frontier.
    """
    _require_ext()
    raw, prof = _ext.nsga3_sgs(
        n_jobs   = len(inst.jobs),
        horizon  = inst.horizon,
        arrival  = [float(j.arrival) for j in inst.jobs],
        cand     = _sgs_candidates(inst),
        init_occ = _init_occ(inst),
        pop_size = pop_size,
        n_divisions = n_divisions,
        n_gen    = n_gen,
        seed     = seed,
        n_threads = n_threads,
        p_mut_start = p_mut_start,
        p_mut_end   = p_mut_end,
        crossover_kind = crossover_kind,
        tourn_k  = tourn_k,
        local_search_interval = local_search_interval,
    )
    if profile:
        _print_profile(prof, algorithm="nsga3", label=f"[SGS] pop={pop_size}")
    return _to_solutions(inst, raw)


def moead_sgs_frontier(
    inst: Instance,
    *,
    n_weights: int = 400,
    n_gen: int = 200,
    neighborhood_size: int = 20,
    seed: int = 42,
    n_threads: int = 0,
    max_replace: int = 5,
    p_mut_start: float = -1.0,
    p_mut_end: float = -1.0,
    crossover_kind: int = 0,
    archive_size: int = 20,
    local_search_interval: int = -1,
    profile: bool = False,
) -> list[Solution]:
    """MOEA/D on the priority-key + non-delay-SGS representation.

    Same Tchebycheff decomposition + bounded neighbourhood replacement as
    moead_frontier — see that function's docstring for the shared
    parameters. local_search_interval: see nsga2_sgs_frontier. No
    scalar_ls_interval polish (no SGS analogue).
    """
    _require_ext()
    raw, prof = _ext.moead_sgs(
        n_jobs   = len(inst.jobs),
        horizon  = inst.horizon,
        arrival  = [float(j.arrival) for j in inst.jobs],
        cand     = _sgs_candidates(inst),
        init_occ = _init_occ(inst),
        n_weights = n_weights,
        n_gen    = n_gen,
        neighborhood_size = neighborhood_size,
        seed     = seed,
        n_threads = n_threads,
        max_replace = max_replace,
        p_mut_start = p_mut_start,
        p_mut_end   = p_mut_end,
        crossover_kind = crossover_kind,
        archive_size = archive_size,
        local_search_interval = local_search_interval,
    )
    if profile:
        _print_profile(prof, algorithm="moead", label=f"[SGS] n_weights={n_weights}")
    return _to_solutions(inst, raw)


def time_seeds(inst: Instance) -> list[dict]:
    """Diagnostic: time each deterministic heuristic seed individually.

    Times construction, initial evaluation, and local_search() repair
    separately for each of the 8 heuristic seeds (greedy-time, greedy-cost,
    no-wait, full-burst, fixed-wait-25%, fixed-wait-50%,
    star-wait, list-schedule), on the given instance. Not used by
    nsga2_frontier/nsga3_frontier/moead_frontier — those construct and
    repair the same seeds internally without this per-seed breakdown.

    Returns
    -------
    List of per-seed dicts: name, construct_ms, eval_ms, repair_ms,
    f1_before/f2_before/cv_before (post initial evaluate, pre-repair),
    f1_after/f2_after/cv_after (post local_search + re-evaluate).
    """
    _require_ext()
    return _ext.time_seeds(
        n_jobs    = len(inst.jobs),
        job_slots = _job_slots_ext(inst),
        type_cap  = _type_cap(inst),
        init_occ  = _init_occ(inst),
    )


# ── Pareto Local Search + neighbourhood checker ───────────────────────────────

def genomes_from_solutions(inst: Instance, solutions) -> list[list[int]]:
    """Slot-index genomes (into ``_job_slots(inst)``) for solutions that carry an
    ``assignment`` {job: (type, start)}.

    A job on a cloud type the tables pruned (``_prune_dominated_cloud_types``:
    another unlimited type is no dearer and no slower) is moved to the table's
    unlimited-type slot with the least turnaround among those no dearer and no
    later-finishing than its own — capacity is untouched, so the genome is at
    least as good. If no such slot exists the job takes the earliest-finishing
    unlimited slot no dearer than its own; failing that, the solution is
    skipped."""
    slots = _job_slots(inst)
    index = [{(m, t): k for k, (m, t, *_r) in enumerate(js)} for js in slots]
    unlimited = {m.id for m in inst.instance_types if m.capacity is None}
    out: list[list[int]] = []
    for s in solutions:
        asg = getattr(s, "assignment", None)
        if not asg:
            continue
        g: list[int] = []
        for j in inst.jobs:
            m, t = asg[j.id]
            k = index[j.id].get((m, t), -1)
            if k < 0 and m in unlimited:
                cost = inst.c[j.id, m]
                f1c = j.weight * (t + inst.p_occ[j.id, m] - j.arrival)
                cand = [(sl[3] > f1c + 1e-9, sl[3], sl[4], kk)
                        for kk, sl in enumerate(slots[j.id])
                        if sl[0] in unlimited and sl[4] <= cost + 1e-9]
                if cand:
                    k = min(cand)[3]
            if k < 0:
                break
            g.append(k)
        if len(g) == len(inst.jobs):
            out.append(g)
    return out


def pareto_local_search(
    inst: Instance,
    seeds=None,
    *,
    heuristic_seeds: bool = True,
    time_limit: float = 10.0,
    max_explore: int = -1,
    max_archive: int = 0,
    partners: int = 4,
    moves: int = 7,
    compress: int = 1,
    select: int = 0,
    batch: int = 8,
    seed: int = 42,
    n_threads: int = 0,
    snapshots=(),
    bound_prune: bool = False,
    redecode: int = 0,
    redecode_every: int = 0,
    return_stats: bool = False,
):
    """Pareto Local Search (``_ext/pls.hpp``) from a set of start solutions.

    Keeps a non-dominated archive of feasible schedules and explores each
    member's RELOCATE / SWAP / EJECT neighbourhood (``_ext/neighborhood.hpp``)
    until every member is explored, ``time_limit`` seconds pass or
    ``max_explore`` members have been explored.

    seeds          : Solutions (e.g. an EA front or exact supported points; their
                     ``assignment`` is mapped back to genomes) and/or raw genomes.
    heuristic_seeds: also start from the eight deterministic constructors.
    max_archive    : >0 caps the archive (crowding-distance thinning).
    partners       : SWAP / EJECT partners per (job, finite type); 0 = RELOCATE only.
    moves          : bitmask of neighbourhoods: 1 RELOCATE, 2 SWAP, 4 EJECT.
    compress       : clean-up of each accepted neighbour, never worsening it —
                     0 none, 1 schedule_repair (SPT left-shift), 2 that with
                     free-pool balancing, 3 = 1 then finish_decode (SRPT order),
                     4 left-shift only the types the move freed, 5 = 3 plus
                     forward-backward passes.
    select         : which unexplored members to explore next — 0 random,
                     1 largest gap to the archive neighbours, 2 newest first.
    bound_prune    : skip moves whose optimistic bound the archive already
                     dominates before their capacity scan (identical output).
    redecode       : re-schedule from scratch with the types kept (keeps the
                     better schedule): 0 off, 1 SRPT order, 2 SRPT + forward-
                     backward passes.  Applied to the seeds, to the final
                     archive, and every ``redecode_every`` rounds (0: never).
    snapshots      : seconds at which to record the archive's (f1, f2) points
                     (stats["snapshots"]).
    batch          : archive members explored per parallel round. The result
                     for a fixed seed does not depend on n_threads, except where
                     the time limit cuts the run.

    Returns the archive as ``list[Solution]`` (status "heuristic"), plus the
    stats dict when ``return_stats``.
    """
    _require_ext()
    genomes: list[list[int]] = []
    sols = []
    for s in seeds or []:
        (genomes if isinstance(s, (list, tuple)) else sols).append(s)
    genomes = [list(g) for g in genomes] + genomes_from_solutions(inst, sols)
    raw, stats = _ext.pls(
        n_jobs=len(inst.jobs), job_slots=_job_slots_ext(inst), type_cap=_type_cap(inst),
        init_occ=_init_occ(inst), seeds=genomes, heuristic_seeds=heuristic_seeds,
        time_limit=time_limit, max_explore=max_explore, max_archive=max_archive,
        partners=partners, move_mask=moves, compress=int(compress), select=select,
        batch=batch, seed=seed, n_threads=n_threads, snapshots=list(snapshots),
        bound_prune=bound_prune, redecode=redecode, redecode_every=redecode_every,
    )
    out = _to_solutions(inst, raw)
    return (out, stats) if return_stats else out


def check_neighbourhoods(inst: Instance, *, n_random: int = 8, samples_per_base: int = 200,
                         partners: int = 4, seed: int = 0) -> dict:
    """Checker for the slot-genome operators (OptFrame CheckCommand-style).

    Builds base genomes (heuristic seeds + ``n_random`` random ones, each raw and
    repaired) and returns violation counts, all of which should be 0 except the
    informational ``ls_infeasible_cv_up``:

    * moves: ``delta_f1_err`` / ``delta_f2_err`` (claimed delta ≠ re-evaluation),
      ``cv_increase``, ``feasible_broken``, ``undo_err``;
    * operators: ``repair_*`` (schedule_repair raised f1/f2/cv, or changed f2 with
      the single-type scan), ``ls_*`` (local_search worsened a feasible genome),
      ``finish_*`` (finish_decode raised f1/cv).
    """
    _require_ext()
    args = dict(n_jobs=len(inst.jobs), job_slots=_job_slots_ext(inst),
                type_cap=_type_cap(inst), init_occ=_init_occ(inst))
    moves = _ext.check_moves(**args, n_random=n_random, samples_per_base=samples_per_base,
                             partners=partners, seed=seed)
    ops = _ext.check_operators(**args, n_random=n_random, seed=seed)
    return {"moves": moves, "operators": ops}
