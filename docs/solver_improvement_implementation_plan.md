# Solver improvement implementation plan

This document turns the December 2026 repository and literature review into a
work plan. The proposed decision rules are experimental starting points, not
established improvements. Preserve the current defaults until controlled tests
show that a change helps on representative held-out instances.

## Baseline and measurement

1. Identify the latest **complete** benchmark files and the exact source
   revision, build options, solver versions, hardware, thread counts, time
   limits, gap tolerances, and seeds used for each run. Some recent JSONL files
   may still be in progress. Do not combine results from different versions as
   though they were one experiment.
2. Refresh `results/mip_bench/analysis_2026-11-28.md` or create a dated successor.
   The existing report predates subsequent changes including root barrier
   options, path cuts, and adaptive tree cut controls. Its root-LP and branching
   time shares are useful hypotheses, not current measurements.
3. Record total time, presolve and root-LP time, time to first and best
   incumbent, primal and dual bounds, node count and throughput, LP iterations,
   separator and heuristic work, strong-branching work, numerical failures, and
   the termination reason. Record per-method success and cost where available.
4. Compare changes with paired instances and seeds under the same total wall
   time. Report solved counts, shifted geometric mean time, primal and dual
   progress, and per-instance regressions. Include multiple seeds and hold out
   whole instance families when tuning thresholds. Recheck solutions against
   the original model. Distinguish proof of optimality from reaching a specified
   gap tolerance.

## 1. Adaptive incumbent improvement

**Goal:** spend the existing heuristic budget where it produces feasible
solutions or objective improvement, rather than relying only on fixed
frequencies.

- Inventory the actual root and tree heuristic triggers and budgets in
  `src/fedhpc/_ext/mip/solver.hpp`, `search.hpp`, and `heuristics.hpp`.
  Measure RINS, RENS, dives, feasibility jump, and any incumbent improvement
  methods separately before changing them.
- Add a per-solve controller with a small initial exploration budget per
  applicable method. Before an incumbent exists, reward feasible solutions and
  feasibility progress; after one exists, reward validated objective
  improvement per unit of work. Use bounded budgets and a minimum exploration
  allowance so early failures do not permanently disable a method. Normalize
  rewards safely for zero or negative objectives.
- Add local branching as an optional neighborhood when there is a binary
  incumbent. Restrict Hamming distance around the incumbent, solve the sub-MIP
  within a fixed budget, and adjust the radius from observed progress. Handle
  general integer variables explicitly rather than treating them as binaries.
- Compare fixed schedules, an adaptive schedule without local branching, and
  the adaptive schedule with it. Track first feasible solution, improvement
  over time, sub-MIP cost, and total solve performance.

Hendel's [adaptive large neighborhood search for MIP](https://doi.org/10.1007/s12532-021-00209-7)
provides a portfolio and bandit-based reference. Its results do not establish
which reward or method works best here.

## 2. Clique-aware presolve probing

**Goal:** obtain additional implications and reductions from existing clique
information without letting probing dominate presolve.

- Inspect presolve probing and the clique table in `presolve.hpp`,
  `propagate.hpp`, and `cliques.hpp`; determine whether cliques are available
  early enough or need a lightweight pre-presolve extraction pass.
- Prototype clique probing for valid at-most-one cliques, including the
  possibility that no literal is true. Only infer a common bound when it is
  justified over every feasible alternative. Preserve complemented-literal
  semantics and global versus local validity.
- Bound the work by propagation effort, prioritize cliques with useful recent
  deductions, and stop when marginal reductions per work unit are low.
  Account for the cost of clique extraction as well as probing.
- Test infeasible alternatives, the no-selected-literal case, implications,
  substitutions, postsolve reconstruction, and equivalence to enumeration on
  small models. Benchmark clique-rich and clique-poor families separately.

[Clique Probing for Mixed-Integer Programs](https://optimization-online.org/wp-content/uploads/2026/01/Clique_Probing_For_Mixed_Integer_Programs-1.pdf)
reports useful reductions and a modest aggregate improvement on instances with
cliques; treat this as motivation for the experiment, not a projected gain.

## 3. Strong-branching budget

**Goal:** improve total tree throughput without losing valuable one-sided
fixings and reliable branching information.

- Instrument `branching.hpp` and `search.hpp` for candidate tests, LP
  iterations and time, proven child bounds and infeasibilities, fixings,
  pseudocost observations, and resulting node throughput. Separate incomplete
  LP solves from proven bounds.
- Test a controller that reduces the strong-branching allowance when recent
  work is expensive and yields little bound improvement or few fixings, while
  retaining a small periodic exploration allowance. Compare against the
  existing reliability and lookahead rules and fixed budget ablations.
- Never prune from an unverified bound produced by an interrupted or failed LP.
  Check whether approximate child objectives should influence pseudocosts and
  measure any change independently from pruning logic.
- Evaluate total time and proof rate, not merely smaller trees or faster nodes.

## 4. Reason-based conflict analysis

**Goal:** reuse concise explanations of infeasible propagation beyond the
current path-decision deletion filter.

- Extend the propagation trail to retain sufficient reason metadata for each
  inferred bound, and implement reverse explanation for supported row types.
  Start with a narrowly defined, verifiable subset; fall back safely when a
  reason is unavailable.
- Construct conflict constraints using only justified antecedents. Track
  whether every reason is global or local, and do not promote local conclusions
  to global constraints. Bound analysis and storage costs.
- Validate learned constraints by enumeration on small instances and by
  comparing against solves with conflict learning disabled. Check trail undo,
  restarts, cuts and presolve interactions.
- Consider verified LP dual-proof conflicts only after propagation explanations
  are sound and useful. Numerical certificates must be checked against the
  appropriate model and domain before a proof is used.

See [SCIP conflict analysis](https://scipopt.org/scip/doc-10.0.0/html/CONF.php)
and its [dual-proof analysis reference](https://www.scipopt.org/doc-10.0.0/html/conflict__dualproofanalysis_8h.php).

## 5. Cut selection and separation economics

**Goal:** improve bound progress per total separation and LP reoptimization
cost, while avoiding dense or numerically weak cuts.

- Audit current cut pool scoring, duplicate and parallelism filtering, the
  `CutProgress` controller, and path-cut behavior before adding new scoring.
- Behind an option, compare the existing selection with combinations of
  efficacy, integer support, objective parallelism, and directed cutoff
  distance when a suitable incumbent exists. Handle degenerate distances and
  unavailable incumbents explicitly; retain numerical and validity safeguards.
- Record cuts proposed and accepted by family, density, violation, bound
  improvement after reoptimization, reoptimization time, numerical issues, and
  downstream tree work. Use these observations to test adaptive family budgets.
- Test a new cut family only where model structure supports it and an ablation
  suggests a residual bound weakness. Distinguish globally valid cuts from
  cuts relying on a node domain.

[Adaptive Cut Selection in Mixed-Integer Linear Programming](https://doi.org/10.5802/ojmo.25/)
discusses instance-dependent scoring; its learned selector is not evidence
that any specific score transfers to this solver.

## 6. Scheduling engine decisions

### LP-first: eligible MIP versus placement tree

The existing `LPFirstOptions` thresholds use eligible-placement counts and the
quick-proof path deliberately tries cheap proofs before expensive heuristics.
Do not remove that ordering based on a new heuristic alone.

- Instrument aggregated variables, rows and nonzeros, eligible placements,
  fractional jobs, gap, presolve reductions, and progress during a short,
  capped eligible-MIP pilot. Include pilot work in the total solve budget.
- Compare the current thresholds with a rule that continues a promising pilot
  and otherwise switches to the placement tree. Use a held-out family to set
  the cutoff; do not infer a threshold from a single trace.
- Preserve the exact eligibility argument, incumbent validation, correct
  Lagrangian bound, and complete tree coverage. A pilot timeout is not a proof
  and must not discard placements or search nodes.

### BPC: when to add limited-memory subset-row cuts

The existing BPC implementation already has stabilized pricing, ng-routes,
reduced-cost fixing, and optional limited-memory cuts. Its recorded experiments
found that cuts could improve bounds while slowing pricing more than they saved.

- Keep cuts off by default initially. On instances with a material root gap,
  test a small controlled cut trial and measure bound gain, label counts,
  pricing and master time, node count, and total proof time against no cuts.
- Stop adding further cuts when the observed cost exceeds the benefit, and
  enforce existing pricing-state and memory limits. Do not remove active cuts
  unless master, pricing, and inherited node states remain consistent.
- An inexact or label-budget-limited pricing call must not be treated as an
  exact pricing certificate. Compare against the existing exact baselines.

The [parallel-machine branch-cut-and-price work of Bulhões et al.](https://www.math.u-bordeaux.fr/~rsadykov/papers/Bulhoes_etall_LOGIS18.pdf)
is a useful algorithmic reference, but the implementation's own pricing costs
must determine whether cuts pay off.

## 7. Later research candidates

- **Implied integrality:** investigate detecting integral substructures beyond
  the existing individual equality-based tests, using the approach in
  [van der Hulst and Walter](https://optimization-online.org/2025/07/implied-integrality-in-mixed-integer-optimization/).
  First use detected integrality in cut generation; any change to branching or
  the model's integrality declarations requires a separate correctness review.
- **Root LP selection and scaling:** profile the existing primal, dual,
  barrier and scaling options using dimensions, density, coefficient ranges,
  pivot progress, factorization time and numerical failures. Compare simple
  decision rules before training a model. See [Learning to Scale Mixed-Integer
  Programs](https://optimization-online.org/2020/12/8166/).

## Acceptance criteria

Each implementation should include a switch or clear ablation path, targeted
correctness tests for new reasoning, and a reproducible benchmark report. Keep
changes off by default if evidence is mixed or the benchmark is too small.
Never trade away solution validation, valid bounds, or complete search for a
performance result. Document regressions and known limits alongside wins.
