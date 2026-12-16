# fedmip feature gaps against mature MILP solvers

Assessment from 2026-12-04, with cut coverage updated on 2026-12-16. FedMILP is the C++ engine in
`_ext/mip`, using fedlp in `_ext/lp`. This document distinguishes features
that are absent from features that exist but need more reach or better policy.
[CPP_PLAN.md](CPP_PLAN.md) contains the benchmark history and experiment details;
`solver.hpp` and `search.hpp` define the current options and defaults.

## Current inventory

| Area | FedMILP today | Principal remaining gap |
|---|---|---|
| LP | Primal and dual simplex, DSE, bound flipping, scaling, sparse factorization, root interior point and crossover | Cold-root method choice, robustness and speed on large LPs; a general dual phase I; concurrent root methods |
| Presolve | Propagation, fixings, singleton and doubleton reductions, substitutions, parallel rows/columns, probing, clique merging, dominated columns and implied integers | Stronger aggregation, bound strengthening and sparsification on general models |
| Propagation and conflicts | Event-driven propagation, objective cutoff propagation, propagation conflicts, and LP infeasibility/cutoff dual proofs | Richer conflict analysis and integration with search; broader clique and cut-pool reasoning |
| Cuts | Tableau/GMI, c-MIR and path aggregation, cover, zero-half, clique and implied-bound cuts, [flow covers, network cutsets and mixing](../../../docs/structured_cuts.md), pool and ageing, optional tree separation | Longer flow paths, larger network partitions, and cost-effective tree cut lifetime and locality |
| Symmetry | Detection, orbital fixing and full-orbitope fixing | Broader symmetry structures and techniques; performance depends on what detection finds |
| Heuristics | Rounding, Feasibility Jump, dives, fix-and-propagate, feasibility pump, RENS, RINS and scheduling heuristics | Broader and more adaptive solution-finding and improvement portfolio |
| Search | Reliability pseudocost and strong branching, best bound with plunging, reduced-cost fixing, restarts; optional start-time branching | More adaptive node selection and branching signals; general search strength |
| Parallelism | Worker tasks can run on threads; LP pricing has threaded paths | Parallel branch-and-bound tree and concurrent root portfolio |
| Limits | Work-based phase budgets and wall-clock limit | Work estimates are approximate; hard wall-clock stops and some operations still affect reproducibility |
| Model interface | Linear rows, bounds and integrality, MPS input, heuristic callback | Native indicators, SOS, semi-continuous variables, quadratic and general constraints; wider commercial API coverage |

The presence of a technique does not mean parity in its implementation or
coverage. Conversely, a feature being optional does not mean it is absent:
for example, `tree_cut_frequency` and `tree_cut_queue` enable tree separation,
but are off by default.

## Priorities and evidence

1. **Correctness and numerical robustness.** Preserve independent checks of
   solutions, bounds and postsolve, especially around tolerances, LP failures
   and interrupted solves. Recent regression fixes include incorrect MPS RHS
   parsing and handling of rejected integral points; see the v58-v60 notes in
   [CPP_PLAN.md](CPP_PLAN.md).
2. **Large and cold LPs.** On recorded presolved roots, `ns1116954` spent most
   of its time in FTRAN and required many more pivots than HiGHS; `ex10`
   exposed a factorization stability/refactorization tradeoff. Some starts
   cannot be made dual feasible by flipping bounds, motivating a general dual
   phase I. Root barrier and crossover exist, but selecting them and budgeting
   their work remains consequential.
3. **Tree cut economics.** Queue-based separation improved `mik-250-20-75-4`
   and `binkar10_1` in recorded tests, but made other node LPs much slower;
   `supportcase7` node LP time rose from 5.7 to 24.5 seconds. Limiting
   separation frequency alone did not resolve the tradeoff. Measure the
   downstream LP and basis cost of retained rows, and explore subtree-local
   cuts and better lifetime management.
4. **Presolve and bound strength.** Probing implications, dual bounds and
   path aggregation over cut rows have been added since earlier assessments.
   Remaining differences are instance-dependent: on `kasai`, bound
   strengthening materially improved the root; on `mik`, path cuts still
   gained less than HiGHS's in the recorded comparison. Use ablations on
   the same presolved model before attributing a gap to a single component.
5. **Search and heuristics.** More adaptive node selection, branching and
   neighborhoods may improve feasibility-hard or tree-heavy instances.
   Symmetry and dual proofs are already present; measure their coverage and
   effectiveness before treating them as missing features.
6. **Parallelism and model coverage.** Dense dual PRICE has independent
   column work suitable for partitioning with deterministic candidate merges;
   sparse row-wise PRICE requires a separate accumulation strategy. A
   parallel tree additionally needs worker-local LP/domain state and
   coordination of incumbents, cuts and search scheduling. Native support for
   indicators, SOS, semi-continuous and quadratic models is a separate
   coverage project; reformulations depend on valid bounds and semantics.

## Recorded comparisons

MIPLIB v71 in [CPP_PLAN.md](CPP_PLAN.md) reports **41 / 240 solved** by
FedMILP, **66 / 240** by HiGHS and **109 / 240** by Gurobi at 60 seconds.
These are results for that benchmark configuration, not a general prediction.
The plan records no wrong answers in that run; this is not a proof of
correctness on other models.

The earlier `extra_v1` 60-second, one-thread class comparison reported
FedMILP / Gurobi / HiGHS solves of 49 / 62 / 52 on 64 packing instances,
2 / 8 / 8 on 16 routing instances, and 0 / 7 / 5 on eight scheduling
instances. Subsequent arc-flow work reported 59 / 64 packing solves; these
are historical measurements from different rounds and should not be treated
as a current like-for-like comparison. See the benchmark files and
[CPP_PLAN.md](CPP_PLAN.md) for configurations and later changes.
