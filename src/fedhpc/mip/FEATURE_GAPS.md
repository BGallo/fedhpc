# fedmip feature gaps against HiGHS, Gurobi and SCIP (2026-12-02)

What the C++ engine (`_ext/mip`, `_ext/lp`) has, what the reference solvers
have that it lacks, and which problem classes each gap is expected to cost.
Classes are those of `scripts/mip_classify.py` (`results/mip_bench/classes.json`);
per-class results come from `scripts/mip_compare.py` on the benchmark files.

## Inventory

| Area | fedmip | HiGHS 1.16 | Gurobi | SCIP |
|---|---|---|---|---|
| LP | fedlp dual (DSE, BFRT, FT-LU, perturbation), primal (Devex, sifting), IPM for root | dual/primal simplex, IPX + crossover | all three, concurrent | SoPlex |
| Presolve | fixings, singletons, propagation, dual fixing, coefficient tightening, parallel rows/cols, doubletons, implied-free singletons, probing (fixpoint), clique merging, dominated columns, implied integers | + sparsification-free aggregator on longer rows, dependent equations, dual (row/col) dominance, more substitution | + sparsify, dual aggregation, symmetry-aware presolve, many more | similar to HiGHS + components |
| Propagation | activity-based, event driven, incremental activities; cliques as rows; conflicts from propagation-infeasible nodes | + **objective (cutoff) propagation**, cut pool propagation, conflict pool propagation, clique table with implications | all of these | all of these + symmetry propagation |
| Conflicts | deletion-filtered decision sets at propagation-infeasible nodes; dual proofs (Farkas / cutoff) with conflict reduction (Round 31) | **dual-proof conflicts from LP infeasibility and cutoff** (Farkas / dual ray), conflict pool with aging | yes | full conflict graph analysis + dual proofs |
| Clique table | rows + probing, clique cuts, propagator rows | + **infeasible-vertex fixing, objective cliques (cutoff row), cliques from cuts, substitution on equal literals** | yes | yes |
| Symmetry | none | **orbitopes, orbital fixing** | orbital fixing, orbitopes, symmetric presolve | orbitopes, SST, orbital fixing |
| Cuts | GMI (tableau), c-MIR with aggregation (HiGHS path port), knapsack cover, zero-half, clique; cut pool with aging and parallelism | + **implied bound**, mod-k (k > 2), tableau-based lifted CG; pool propagation | + flow cover, flow path, **network / multi-commodity flow**, lift-and-project, GUB cover, RLT, BQP, relax-and-lift, sub-MIP cuts | + flow cover, lifted knapsack, multi-commodity, CMIR variants |
| Heuristics | simple rounding, guided dive, fix-and-propagate (backjumping), feasibility pump, FJ, RINS, RENS, list scheduling (TI/AF) | + randomized rounding, shifting, ZI round, **central rounding (analytic centre)**, more dives | + many dives, local branching, crossover, solution improvement, NoRel | + ~50 heuristics |
| Branching | reliability pseudocost, strong branching, implied branching | hybrid inference/pseudocost reliability | proprietary | relpscost + inference + conflict scores |
| Node selection | best bound + plunging | **hybrid best-estimate / best-bound**, estimate plunging | yes | best-estimate with plunging |
| Restarts | root restart at a fixed fraction, tree restart | root restart + cut pool kept across restarts | yes | yes |
| Model features | linear rows | linear rows, semi-continuous | **indicators, SOS, general constraints, quadratic** | all |
| Parallelism | threaded LP pricing | concurrent (limited) | parallel tree, concurrent root | (FiberSCIP) |
| Determinism under time limits | wall clock | wall clock | work units | wall clock |

## Gaps by expected impact

Each gap's evidence comes from instances studied in CPP_PLAN.md rounds 20-29.

1. **Objective propagation** (HiGHS `HighsDomain::ObjectivePropagation`):
   propagate c'x <= cutoff as a row, with the clique partition of the
   objective's binaries that HiGHS uses to tighten it. Once an incumbent
   exists, every node domain gets the cutoff deductions that rc fixing only
   gives after an LP. Classes: routing (drayage), set_partitioning, packing
   (IRUP arc-flow: the incumbent is at the LP bound, so the cutoff row is
   nearly tight), scheduling.
2. **Dual-proof conflicts** (Witzig, Berthold & Heinz 2017; HiGHS
   `HighsConflictPool`, `conflictAnalysis`): a node whose LP is infeasible
   or over the cutoff yields a dual proof constraint (y'A x >= y'b over the
   local bounds); kept as a pool row it propagates in other subtrees, and
   its conflict analysis gives short nogoods. Needs a Farkas ray from fedlp's
   dual (the leaving row's B^-1 row at the ratio test failure, which the
   dual already has). drayage-25-23: HiGHS proves the restricted problem
   infeasible at the root; our tree does not close it in 44k nodes.
3. **Clique table reasoning**: infeasible-vertex fixing (a literal in
   conflict with both literals of some column is fixed), cliques from the
   cutoff row and from separated clique cuts, equal-literal substitution.
   drayage-25-23: 198 columns fixed between two HiGHS root rounds.
   neos-860300: our clique cuts are ~55 literals against HiGHS's 90-109.
4. **Symmetry** (orbitopes / orbital fixing): bin packing with assignment
   formulations (bppc, binpack), scheduling with identical machines
   (TI/AF with machine-indexed variables), timetabling. Arc-flow models are
   symmetry-free by construction, which is why they are the preferred
   formulation; assignment models are not.
5. **Implied-bound cuts** (HiGHS `separateImpliedBounds`): x_j <= u_j +
   (u'_j - u_j) y from probing implications; cheap, from data probing
   already computes. Classes: mixed_binary, network_design, lot_sizing.
6. **Flow cover and network cuts** (Gurobi, SCIP, CPLEX): fixed-charge
   network design and lot sizing (variable upper bounds on flows). c-MIR on
   path aggregations covers part of it (HiGHS has no separate flow cover).
   Gurobi's network cuts are its strongest separator on aflow/k16x240/
   h80x6320-style models.
7. **Best-estimate node selection**: on feasibility-hard instances (no
   incumbent after the root) best bound with plunging explores level by
   level; HiGHS and SCIP alternate estimate-based and bound-based picks.
8. **Central rounding / analytic centre** (HiGHS): an IPM solve the root
   already can do (`root_barrier`) gives a centre point whose rounding and
   fixings HiGHS uses as a heuristic and for fixing.
9. **Indicator and SOS constraints**: 9 of the 30 routing/scheduling
   instances selected from the MIPLIB collection use INDICATORS sections
   (benchmarks/mip/miplib2017/collection-indicator/); HiGHS rejects them too.
   A big-M reformulation at read time would admit them (bounds permitting).
10. **Deterministic work limits**: timing-dependent heuristics make single
    benchmark runs vary by +-2-3 solved; a work-unit clock (counted pivots,
    propagations) would make A/B tests reproducible.

## Measured: drayage-25-27 (HiGHS 3.9 s, fedmip unsolved at 60 s)

HiGHS 1.16 built from source with separator switches (HSEP_OFF), first-root
bound (incumbent from its sub-MIP; presolved model identical to ours, 678 x 7867):

| HiGHS separators | first-root bound | solve |
|---|---|---|
| all | 101175 | 3.8 s |
| no implied-bound | 97443 | 11.6 s |
| no clique | 97645 | 33.0 s |
| no implied-bound, no clique | - | 30 s, 0.01% gap |
| no tableau / path / mod-k | 100264-100987 | 2.5-3.4 s |

fedmip had 97896 (no implied-bound separator; greedy clique separation over
a 20.7k-clique table). Neither the incumbent nor our cutoff was the issue:
HiGHS without heuristics takes 4.0 s; fedmip given the optimum as cutoff
still stalls at 98.7k. Round 30 added the implied-bound separator (lazy
probing of fractional binaries, all column types) and HiGHS's Bron-Kerbosch
clique separation: root 97896 -> ~100k, the optimum found, bound 101987 at
60 s (gap 0.19%, from 8%).

## Benchmarks by class (extra_v1, 60 s, 1 thread)

| class | n | fedmip | gurobi | highs |
|---|---|---|---|---|
| packing (BPPLIB arc-flow, bppc, binpack) | 64 | 49 | 62 | 52 |
| routing (CVRP flow, drayage) | 16 | 2 | 8 | 8 |
| scheduling (collection) | 8 | 0 | 7 | 5 |
| mixed_binary | 4 | 1 | 4 | 2 |
| network_design | 2 | 1 | 2 | 1 |

Arc-flow bin packing: on Hard28 and Scholl_3/Waescher fedmip's bound stays
well under the LP bound at 60 s (BPP119 66 vs 77): the root LP of the
large arc-flow graphs (40-110k columns) is the bottleneck there, not
search; Gurobi solves them in 3-34 s.

## Bin packing (Round 31)

Arc-flow models get a pattern column-generation bound and pattern rounding / diving before the
root LP (`arcflow`): packing 59/64 solved at 60 s (Gurobi 62, HiGHS 52). The open ones are
non-IRUP (optimum = ceil(LP) + 1), where the proof needs branching; Gurobi closes them in the
tree. Assignment-form bin packing (bppc) has non-identical bins: no orbitope to exploit.

## Not gaps

- Root cut loop strength: against HiGHS's last separation round our root
  bound is close or better on most of MIPLIB (CPP_PLAN Round 29).
- LP speed for warm node re-solves: fedlp is ahead of HiGHS per solve
  (README, "Where fedlp is ahead"); the cold first solve and the dual's
  pivot count against Gurobi are behind.
