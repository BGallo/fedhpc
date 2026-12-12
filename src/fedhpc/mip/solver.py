"""Branch-and-cut over fedlp: the options and the result of a solve, which
runs in C++ (``_fedmip.solve``, ``src/fedhpc/_ext/mip/solver.hpp``).

    presolve -> root propagation -> root LP -> cut rounds -> root heuristics
    -> branch and bound (best bound, with plunging) -> postsolve

Root. The LP is solved; then up to ``cut_rounds`` rounds separate Gomory
mixed-integer, cover, c-MIR, zero-half and clique cuts, the pool keeps the
efficacious and non-parallel ones, they are appended to the LP (fedlp keeps
the basis; the dual simplex re-solves) and the loop stops when the bound
stalls. All root cuts are global: they hold for the whole tree.

Tree. A node is its path of branching bounds; activating one rebuilds its
domain from the root bounds, propagates it, installs it in the LP and, when
it is not the child of the node just solved, restores its parent's basis.
Nodes are taken by best bound, except that after branching the solver
plunges into a child while that child's bound stays within ``plunge_gap`` of
the best one. Branching is reliability branching (pseudocosts, strong
branching on unreliable candidates), or on a job's start time
(``time_branching``).

Primal side. Feasibility Jump, fix-and-propagate, root dives, the
feasibility pump, list scheduling on scheduling structure, RENS and RINS
(sub-MIPs), node dives and a user callback. A candidate is accepted only if
it is feasible for the presolved problem.

The Python modules of this package (presolve, propagate, lp, cuts,
cliques, heuristics, scheduling, reformulate) are the references the C++
ports are tested against (tests/test_mip_cpp_components.py); the solve
itself has no Python path since round 11 (CPP_PLAN.md).

Statuses: optimal (gap closed), infeasible, unbounded (presolve or root LP),
time_limit, node_limit.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, fields

import numpy as np

from ._native import _fedmip, model
from .problem import INF, MipProblem


@dataclass
class MipOptions:
    time_limit: float = 3600.0
    # phase budgets in deterministic work units (C++ work.hpp): shares of
    # work_limit (0: time_limit * work_rate); each phase also stops at
    # work_wall_factor x its share of the time
    work_limit: float = 0.0
    work_rate: float = 4e8
    work_wall_factor: float = 4.0
    # threads: tasks on workers (C++ Worker), joined at fixed points; the
    # result depends on the count, never on the scheduling
    threads: int = 1
    node_limit: int = 10**9
    gap_rel: float = 1e-4
    gap_abs: float = 1e-6
    int_tol: float = 1e-6
    feas_tol: float = 1e-6
    presolve: bool = True
    presolve_options: dict = field(default_factory=dict)   # presolve()'s switches (doubletons=False, ...)
    cut_rounds: int = 200
    cut_warm_perturb: bool = True         # the root cut loop's warm re-solves in the tree's dual perturbation mode (mode 2 is for the cold root LP)
    implied_int_round: bool = True        # implied integers need no integral bounds: theirs are rounded in (zero-half after a restart)
    cut_pool_store: bool = True           # unselected cuts stay in a pool, offered again while violated (HiGHS's cut pool; A/B pool1: cls70 46 -> 47 solved, sgm 23.5 -> 22.1 s, Kramer =)
    cut_pool_age_limit: int = 30
    crash_in_solve: bool = True           # cold LP starts crash inside fedlp's solve, so its slack-basis fallback applies (snp-02-004-104 root LP 62 s -> ?)
    cut_extend: float = 3.0               # root cut loop goes on past its budget (up to 3x) while the bound still rises 0.1 %/round (HiGHS)
    tableau_dense: int = 2                # tableau rows past (10000 + n)/10 entries: 0 tried, 1 skipped (HiGHS), 2 until 2 rounds without gain from them
    tableau_score: bool = True            # tableau rows scored from their B^-1 rows, best first (HiGHS)
    tree_tableau_cuts: bool = False       # tableau cuts in the tree's separation too (HiGHS; A/B pool1: cls70 49 -> 47 solved, Kramer =)
    sb_highs: bool = False                # HiGHS's reliability branching: 8 observations, sliding budget, every unreliable candidate
    sb_highs_reliability: int = 8
    branch_hybrid: bool = True          # HiGHS's hybrid branching score (pseudocost, conflict, cutoff, inference; degeneracy-weighted; mb6 gap 0.110 vs 0.117)
    sb_dual_weights: bool = False       # exact DSE weights at the parent before strong branching: children skip their O(m^2) init
    sb_child_domain: bool = True          # strong-branching children propagated and orbital-fixed (HiGHS's strongBranch)
    sub_heuristics: bool = False          # RENS/RINS inside sub-MIPs too, to depth 16 (HiGHS; w1 deterministic A/B and v95 negative)
    sub_depth: int = 0                    # sub-MIP nesting (internal)
    sub_mip_cuts: bool = False          # RENS/RINS sub-MIPs include the LP's cut rows (HiGHS: heurlp.getLp())
    restart_cuts_lp: bool = False       # a restart's kept root cuts (any model) enter its root LP as removable cut rows, not model rows (HiGHS); presolved without them, mapped through postsolve; w1: 50 vs 51 with sub_mip_cuts
    pool_aging: bool = True              # learned propagator rows (dual proofs, conflicts) age out as in HiGHS's cut/conflict pools
    eq_probe: bool = True                # presolve: simple probing on single equations (HiGHS, Achterberg et al. 3.6)
    near_parallel: bool = True           # presolve: rows parallel but for singleton columns, an equation added to the other (HiGHS)
    clique_subsume: bool = True          # presolve: clique merging as HiGHS's (subsumed rows dropped at once, shuffled greedy)
    dominated_parallel: bool = True      # presolve: identical columns of different cost, the dearer fixed where the cheaper absorbs it
    dual_worst: bool = True              # presolve: worst-case dual bounds (a column moved toward its cost where its locking rows hold for any others)
    sb_degeneracy: float = 0.0            # no strong branching at a node LP this dual degenerate (HiGHS's 10; 0: off, treeq2 neutral-negative)
    work_stop: bool = False               # the tree stops at work_limit too (deterministic benches; time_limit a safety net)
    sub_work_stop: bool = True            # a sub-MIP's (RENS, RINS) tree stops at its work budget, not only the wall clock
    node_lp_cold: bool = True             # a warm node LP past 3x the cold root LP's pivots goes on cold (as cut re-solves)
    cuts_per_round: int = 50
    gomory: bool = False                     # GMI; tableau_cuts (HiGHS) replaces it
    covers: bool = True
    cmir: bool = True
    # HiGHS's path aggregation separator with lifted covers and c-MIR
    # (_ext/mip/cutgen.hpp): mc11 root bound 980 -> 10308, p200x1188c 7367 -> 12214
    path_cuts: bool = True
    zerohalf: bool = True
    # clique table (cliques.py): cliques from rows and from probing
    # implications (within clique_probe_budget propagator entry visits),
    # clique cuts in the root loop, and the cliques that are not rows handed
    # to the propagator
    # Feasibility Jump (heuristics.feasibility_jump): before the root LP
    # from the domain's zero point, after it from the LP point; work in
    # entry visits per call (deterministic)
    fj: bool = True
    fj_work: int = 20_000_000
    rens_dive: bool = False               # HiGHS's RENS neighbourhood (LP-guided dive) after the rounded RENS fails; off (MIPLIB v52 13 vs 25)
    node_perturb_switch: float = 0.0      # off (v50 neutral: 6 vs 8 better objectives); a node LP past this share of the root LP's pivots moves the tree to perturbation mode 2 (0: never)
    tree_root_basis: bool = True          # the tree's first node starts from the root LP's final basis
    fj_restarts: int = 8                  # Feasibility Jump runs with new seeds until one is feasible (within its time cap)
    fj_engine: int = 1                    # 0: row sampling; 1: reference Feasibility Jump (as HiGHS)
    # branching on a job's start time (TI structures where it partitions
    # every optimum; MipSolver::time_branch_setup), when some job's LP assignment is
    # spread by at least time_branch_min_spread
    time_branching: bool = False          # mixed A/B on TI N50 (better bound on M2_R4, M5_R0 2479 nodes vs 6)
    time_branch_min_spread: float = 0.1
    # conflict analysis on nodes that propagation proves infeasible
    conflicts: bool = True
    conflict_max_depth: int = 40         # binary decisions on the path analysed at most
    conflict_max_size: int = 12          # longer nogoods are dropped
    conflict_batch: int = 25             # nogoods per propagator rebuild
    cliques: bool = True
    clique_probe_budget: int = 2_000_000
    clique_propagation: bool = True
    # rounds without bound progress before the loop stops: on degenerate
    # LPs violated cuts move the vertex for several rounds before the bound
    # moves (neos-911970: 23.3 -> 48.2 with 12, flat with 3), so LPs that
    # solve in under cut_cheap_lp_seconds get cut_stall_rounds_cheap
    cut_stall_rounds: int = 4
    cut_stall_rounds_cheap: int = 10
    # the controller's thresholds (CutProgress in solver.hpp)
    cut_gain_share: float = 0.02
    cut_frac_drop: float = 0.05
    cut_move: float = 0.1
    cut_cheap_lp_seconds: float = 0.5
    cut_rounds_expensive: int = 20       # the round cap when the root LP is not cheap
    cut_cheap_max_nnz: int = 50000       # "cheap" also needs a small matrix (Kramer's TI: 16 s of rounds for nothing)
    cut_min_improvement: float = 1e-4     # relative bound gain counting as progress
    cut_time_share: float = 0.1           # the root cut loop stops past this share of the limit
    heuristics: bool = True
    rens: bool = True
    rens_node_limit: int = 300
    rens_time_share: float = 0.2
    rens_rounded: bool = True             # RENS rounds the least fractional integers up to rens_rounded_target
    rens_rounded_target: float = 0.6
    # RINS at the root once there is an incumbent, then every
    # rins_frequency nodes after the incumbent changed (or 4x that), all
    # sub-MIPs together within rins_total_share of the time limit
    rins: bool = True
    # root RINS before RENS when an incumbent exists already
    rins_before_rens: bool = True
    rins_frequency: int = 50
    rins_node_limit: int = 500
    rins_total_share: float = 0.15
    dive_frequency: int = 25
    fp_time_share: float = 0.05           # fix-and-propagate's budget at the root
    # list scheduling on interval structure (scheduling.py): at the root,
    # orders from the LP's start times plus insertion local search within
    # schedule_root_share of the time limit (at most 5 s); then every
    # schedule_frequency nodes from the node LP, with a short search
    schedule_heuristic: bool = True
    schedule_before_cuts: bool = True     # list scheduling from the root LP before the cut loop (its incumbent fixes by reduced cost)
    schedule_root_share: float = 0.03
    schedule_frequency: int = 10
    # node dives' LP pivots stay within this share of the node LPs' (plus a
    # start-up allowance): unbudgeted, csched008 spent 18.5 M pivots diving
    dive_budget_ratio: float = 0.1
    dive_budget_start: int = 5000
    reliability: int = 4
    strong_candidates: int = 6
    strong_iteration_limit: int = 100
    # strong branching's pivots stay within this share of the node LPs'
    # (plus a start-up allowance), as SCIP bounds them; past it, pseudocosts
    # (the average for uninitialised ones) choose alone
    strong_budget_ratio: float = 0.5
    strong_budget_start: int = 20000
    plunge_gap: float = 0.02              # relative to the incumbent gap
    max_stored_bases: int = 4000
    lp_options: dict = field(default_factory=dict)
    # LP: interval row blocks differenced into network rows (reformulate.py)
    network_lp: bool = True
    # Root LP algorithm: "dual", "primal" (partial pricing; from a heuristic
    # schedule's basis when one is known, else the slack basis), or "auto":
    # the primal on wide LPs (columns >= root_primal_ratio x rows), where
    # Kramer's masters solve 2-5x faster with it, falling back to the dual
    # when its phase 1 passes root_phase1_cap x rows pivots (AF_N50_M2_R4's
    # composite phase 1 wandered for 7.6 m pivots)
    # (on a network-reformulated LP the cap is root_phase1_cap_network: TI's
    # phase 1 repairs only the assignment rows, 3-6 x rows pivots at a cheap
    # pivot each, and the primal still won 2.5-6x on the R0 instances)
    root_lp: str = "auto"
    root_primal_ratio: float = 20.0
    root_phase1_cap: float = 3.0
    root_phase1_cap_network: float = 10.0
    # very wide LPs (columns >= root_wide_ratio x rows): the dual's pivot
    # costs 0.7-3 ms on Kramer N = 100 against the primal's 0.12-0.3 ms, so
    # the primal keeps going longer (AF_N100_M5_R0: 6,188 phase-1 pivots,
    # 12.9 s primal against 84 s after the dual fallback)
    root_wide_ratio: float = 60.0
    root_phase1_time_share: float = 0.1  # of the time limit, for the primal's phase 1
    root_phase1_cap_wide: float = 12.0
    # the wide root LP races the dual first, up to this many pivots per row
    # (0: primal policy only); Kramer AF_N50_M2_R4 13.6 -> 3.3 s, R0 5.5 -> 5.9 s
    root_dual_first_cap: float = 5.0
    root_dual_first_time_share: float = 0.03
    root_barrier: int = 3                     # 0 never, 1 always, 2 schedules, 3 schedules and flow structure (>= root_barrier_flow_share)
    root_barrier_flow_share: float = 0.3
    root_barrier_network: bool = True
    root_barrier_time_share: float = 0.3
    root_barrier_probe_pivots: float = 3.0
    root_barrier_probe_share: float = 0.03
    root_barrier_work_cap: bool = True      # the root's interior point within its share's work (refused if the share cannot pay ~20 iterations)
    # the tree's LPs perturb costs in the dual (as the root's do)
    node_dual_perturb: bool = True
    root_dual_perturb_mode: int = 2       # the root dual's cost perturbation (fedlp mode; -1: lp_options'; 2 won MIPLIB v48, 1 lost v22)
    # cut rows slack at this many node LPs in a row leave the tree's LP for a
    # stash, and come back when violated (HiGHS's LP ageing; 0: never)
    cut_age_limit: int = 0
    tree_cut_adaptive: bool = True
    verbose: bool = True
    log_interval: float = 5.0
    sub_mip: bool = False                 # a heuristic's sub-MIP: no recursion, quiet
    # reduced-cost fixing from the root LP at every new incumbent (MipSolver::rc_fix)
    rc_fixing: bool = True
    lurking_bounds: bool = True           # reduced-cost fixing from every root LP, not only the last (HiGHS)
    node_objective_limit: bool = True     # node LPs stop at the cutoff instead of solving to optimality (HiGHS)
    sched_proof_gap: float = 0.01         # schedules: incumbent this close to the root bound skips dive and RENS
    sched_dual_perturb_mode: int = 1      # schedules: the dual perturbation of every LP (fedlp mode; -1: lp_options')
    root_dual_stall_mode: int = -1        # 2: root LPs restart cold under this perturbation when the dual stalls (-1: never)
    root_recut: bool = True               # a second root cut loop after the root heuristics fixed columns
    early_fixprop: bool = False           # randomized rounding (HiGHS's) on the root LP point before the cut loop
    tableau_slacks: bool = False          # tableau cuts also from basic slacks of integral rows
    schedule_before_lp: bool = False      # list scheduling (priority orders) before the root LP on schedules
    cut_extend_moving: bool = False       # cut_extend also while the root's last cut round passed the HiGHS stall test
    path_rotate: bool = False             # root path separation resumes each round at the row where the last stopped
    restart_keep_cuts_general: bool = False  # restart_keep_cuts off schedules too (mb4: on schedules only, 143 vs 141)
    objective_step: bool = True           # objectives round to their step (gcd of integer costs and lattice slack columns, HiGHS objintscale), not 1
    rins_fill: bool = False               # RINS with too little LP/incumbent agreement fixes LP roundings (propagated) up to half the integers
    restart_cap_rounds: bool = True    # a restart's root cut loop at most its parent's rounds (HiGHS; mb5 145 vs 144)
    recut_continue: bool = True    # root_recut's loop continues the first loop's progress test and round cap (mb5 145 vs 144)
    gomory_min_frac: float = 0.01         # least fractionality of a Gomory row (HiGHS's 1e-3 lost MIPLIB v24)
    # reduced-cost fixing from every node LP for its subtree. Off: mixed A/B (general_v9, k50_v14): mas76 optimal in 36 s
    # against 56 s, mik-250-20-75-4 gap 1.1e-3 against 6.0e-3, but gen-ip002,
    # gen-ip054 and mas74 end with larger gaps; Kramer N = 50 neutral.
    # mb8 (cls70 + 2 permuted copies, 60 s, with branch_hybrid): 151 vs 146
    # of 210, none lost (mik-250-20-75-4 3 copies, beasleyC3, nu25-pr12#p2
    # won), shifted geomean 10.44 vs 10.62 s. On
    node_rc_fixing: bool = True
    sb_child_bounds: bool = True        # strong-branching child LP values as the children's node bounds (HiGHS downNodeLb/upNodeLb)
    # Root restart: when reduced-cost fixing (with the root's propagation)
    # has fixed at least restart_min_fixed of the integer columns, the
    # problem restricted to the root domain is presolved again (the fixed
    # columns leave) and solved with the incumbent's value as cutoff - the
    # MIP over lpfirst's eligible placements. No better solution there proves
    # the incumbent optimal.
    restart: bool = True
    restart_warm: bool = False            # a restart's root LP from its parent's LP point (A/B negative: off)
    restart_keep_cuts: bool = True        # the root's cut rows join the restart's problem
    restart_cut_filter: int = 0             # a restart keeps 0 all root cuts, 1 the binding ones, 2 binding and no longer than a model row
    branch_implied: bool = False          # the tree branches on implied integers too
    restart_min_fixed: float = 0.025         # HiGHS's 2.5 %
    sched_restart_min_fixed: float = 0.3     # on detected schedules
    cut_max_parallelism: float = 0.1         # a cut is skipped past this |cos| with one chosen (HiGHS: 0.1)
    root_cut_score_mode: int = 0             # 1: HiGHS's pool score (violation / (active entries x norm)), adaptive threshold
    implied_bound_cuts: bool = True          # HiGHS's implied-bound cuts from lazy probing of fractional binaries
    impl_probe_work: float = 2000.0          # their probing's propagator work, per nonzero
    arcflow: bool = True                     # arc-flow bin packing: pattern CG bound + rounding / dives before the root LP
    arcflow_time_share: float = 0.1
    tableau_cuts: bool = True                # HiGHS's tableau separator: tableau rows through the c-MIR / lifted-cover generator
    machine_sched: bool = False              # HiGHS's machine-scheduling separator (release-date cuts, equal-binary cliques)
    clique_sep: int = 1                      # 0 greedy clique cuts, 1 HiGHS's Bron-Kerbosch, 2 both
    dual_proofs: int = 2                     # node LP dual proofs (Farkas / objective) as propagator rows: 0, 1 infeasible, 2 and cut-off
    obj_propagation: bool = True             # the tree propagates c'x <= cutoff (HiGHS's objective propagation)
    root_cut_propagation: int = 0            # 1: root cuts join the propagator (HiGHS's cut pool propagation); 2: only cuts no longer than a model row
    root_cut_age_limit: int = 10             # root cut rows basic this many rounds leave the LP (HiGHS); 0: never
    root_cut_rc_fixing: bool = True          # reduced-cost fixing between root cut rounds, LP re-solved (HiGHS)
    restart_count_cut_fixings: bool = False  # the root cut loop's reduced-cost fixings count toward a restart (HiGHS; restart_due had taken them as fixed before). w2: 46 vs 46, 4 both-solved slower: off
    # restarts may chain (a restart's sub-solve restarts again) up to
    # restart_max deep, as HiGHS's root does (5 restarts on neos-911970);
    # inside the first restart_tree_nodes nodes a restart is also taken when
    # new incumbents' fixings reach restart_min_fixed
    restart_max: int = 3
    restart_depth: int = 0
    restart_tree_nodes: int = 500
    sched_restart_tree_nodes: int = 0       # restart_tree_nodes on a schedule (no tree restart: kr_v57)
    # an objective value (this problem's minimisation form) only strictly
    # better solutions count against: the restart's sub-solve gets the
    # parent's incumbent value
    cutoff: float = INF
    # a user heuristic, called every callback_frequency tree nodes with the
    # node LP point and domain (the presolved problem's columns); it returns
    # a point to try, or None
    heuristic_callback: object = None
    callback_frequency: int = 0
    # cuts in the tree: globally valid separators
    # (cover, clique, zero-half, c-MIR over the root domain) at the node LP
    # point every tree_cut_frequency nodes (0: off) at depth <=
    # tree_cut_max_depth, tree_cuts_per_round at a time through the root's
    # pool, tree_cut_max_rows in all; node bases saved before an append get
    # the new rows' logicals basic
    tree_cut_frequency: int = 0
    tree_cut_queue: bool = True           # HiGHS's node separation: every node from the queue, rounds while the bound rises (not on schedules)
    tree_cut_queue_sched: bool = False    # ... on detected schedule structure too (treeq2: Kramer -1)
    cut_cap_root: bool = True             # the tree's cut-row cap counts beyond the root's cut rows (kasai never separated)
    tree_cut_queue_rows: int = 300        # ... at most this many cut rows in the node LPs (aged out at 10 slack solves)
    tree_cut_rounds: int = 10
    cut_age_pin: bool = True              # aged tree cuts tight in an open node's stored basis stay in the LP
    cut_age_pin_nodes: int = 1 << 30           # ... of this many open nodes with the best bounds
    tree_cut_max_depth: int = 10
    tree_cut_max_rows: int = 1000
    tree_cuts_per_round: int = 50
    # a better point the original model refuses after postsolve: its
    # integers fixed there and that LP solved (HiGHS's repair), within this
    # share of the time limit (0: off)
    repair_time_share: float = 0.05
    # root path cuts aggregate the LP's cut rows as well as the model's
    path_cut_rows: bool = True
    # dual implied integers (a costed continuous slack column in one
    # inequality with integral data: integral at some optimum) for cuts
    dual_implied: bool = True
    # node reduced-cost fixing also on integer columns basic at a bound, by
    # their degenerate dual (HiGHS computeBasicDegenerateDuals), at queue nodes
    degenerate_duals: bool = True
    # root probing of fractional binaries: bounds a column has whichever side
    # the probe takes become global
    impl_probe_tighten: bool = True
    # root probing propagates the incumbent's objective cutoff
    impl_probe_cutoff: bool = True
    # symmetry handling in the tree: HiGHS's detection (within
    # symmetry_time_share of the time limit), orbitopal and orbital fixing
    symmetry: bool = True
    symmetry_time_share: float = 0.05


@dataclass
class MipResult:
    status: str
    objective: float | None           # in the model's sense
    bound: float                      # in the model's sense
    x: np.ndarray | None              # original columns
    gap: float
    nodes: int
    seconds: float
    stats: dict


class MipSolver:
    """One solve: converts the problem and the options for ``_fedmip.solve``
    and prints its log."""

    # MipOptions fields that are not plain numbers for _fedmip.solve
    _NOT_NUMERIC = {"presolve_options", "lp_options", "network_lp", "root_lp", "heuristic_callback"}

    def __init__(self, problem: MipProblem, options: MipOptions | None = None):
        if _fedmip is None or not hasattr(_fedmip, "solve"):
            raise ImportError("fedhpc.mip needs the _fedmip extension (pip install -e . builds it)")
        self.original = problem
        self.opt = options or MipOptions()
        self.t0 = time.perf_counter()
        self.stats: dict = {}

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def solve(self) -> MipResult:
        opt = self.opt
        so = {f.name: float(getattr(opt, f.name)) for f in fields(opt) if f.name not in self._NOT_NUMERIC}
        so["node_limit"] = float(min(opt.node_limit, 2**62))
        net = opt.network_lp
        so["network_lp"] = float(bool(net))
        verbose = opt.verbose and not opt.sub_mip
        cb = opt.heuristic_callback
        r = _fedmip.solve(model(self.original), so, {k: float(v) for k, v in opt.presolve_options.items()},
                          {k: float(v) for k, v in opt.lp_options.items()}, dict(net) if isinstance(net, dict) else {},
                          opt.root_lp, (lambda line: print(line, flush=True)) if verbose else None,
                          (lambda x, lb, ub: cb(x, lb, ub)) if cb is not None else None)
        self.stats = r["stats"]
        res = MipResult(r["status"], r["objective"], r["bound"], r["x"], r["gap"], int(r["nodes"]), self.elapsed(),
                        self.stats)
        if verbose:
            print(f"[{res.seconds:7.1f}s] {res.status}: objective {res.objective} bound {res.bound} "
                  f"gap {res.gap:.2e} nodes {res.nodes}", flush=True)
        return res


def solve(problem: MipProblem, **options) -> MipResult:
    return MipSolver(problem, MipOptions(**options)).solve()
