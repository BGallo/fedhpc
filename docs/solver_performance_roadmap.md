# FedLP and FedMIP performance priorities

This audit uses the native code at cd7a5e3. The [serial profile](milp_serial_profile_2026-12-15.md) predates the [LU improvements](lu_updates_2026-12-15.md). The profile identifies where time went. The proposed experiments below still need model-specific validation.

## What to tackle first

1. **Repeated dual simplex work.** Node LP and branching were the largest phases on 139 of 185 MIPLIB timeouts. They consumed 3,221 and 2,154 seconds respectively. Strong branching alone recorded 1,606 seconds within branching. Measure pivots per trial, trial accuracy and bound progress before increasing the trial budget.
2. **Root relaxation and proof progress.** Root LP dominated 18 of 21 zero-node timeouts. Among 129 timeouts with incumbents, 18 already had a reference-quality solution, including assign1-5-8 and n2seq36q. Replay those roots with fixed cut and LP budgets. Compare bound gain per second including reoptimization and subsequent node LP cost.
3. **First feasibility.** All 183 first incumbents arrived at node zero. On 36 models with known optima, the solver explored nodes without finding a feasible solution. Test a bounded repair or feasibility dive from a promising tree point on rocI-4-11, fhnw-binpack4-48 and icir97_tension. RINS needs an incumbent. A tighter bound alone may leave these runs without one.

## Cut coverage and missing separators

The [root loop](../src/fedhpc/_ext/mip/solver.hpp), [cut pool](../src/fedhpc/_ext/mip/cuts.hpp), [generator](../src/fedhpc/_ext/mip/cutgen.hpp) and [tableau path](../src/fedhpc/_ext/mip/tableau_cuts.hpp) already cover GMI, tableau rounding, complemented MIR, row and path aggregation, lifted knapsack and mixed covers, zero-half, cliques, implied bounds and scheduling-specific inequalities. Direct GMI and tableau generation have separate controls. Variable-bound substitutions can derive some flow-cover inequalities.

The following ranking reflects the audit at cd7a5e3. Commit 8b29187 subsequently added [flow covers, one- and two-balance network cutsets and mixing cuts](structured_cuts.md) with paired root measurements. Longer paths, larger partitions and the additional rounding families remain open.

| Priority | Dedicated separator or extension | First experiment and limiting case |
|---|---|---|
| 1 | Lifted flow cover and flow path | Detect continuous flows linked to binary capacities and balance rows. Start with single-node covers, then aggregate short paths. Measure unique violations beyond existing c-MIR and lifted covers. Reject ambiguous signs or unverified bounds. |
| 2 | Network cutsets and capacity inequalities | Recover consistent balance rows and shared capacities before aggregating across a partition. Start with a single commodity and valid demand bounds. Generic row aggregation can miss useful partitions. |
| 3 | Odd cycles and odd wheels | Search a budgeted graph of fractional conflicting literals. Five-cycles provide a test beyond clique inequalities. Measure overlap with zero-half. Lift centers only with verified adjacency. |
| 4 | Mixing sets and stronger integer rounding | Group rows with a shared continuous quantity and integer offsets. Test mixing inequalities, two-step MIR and strong Chvátal–Gomory rounding on short rows. Track efficacy after reversing substitutions. |
| 5 | Multirow tableau, split and lift-and-project cuts | Try two sparse fractional rows or a few high-value binary disjunctions at the root. Cap additional LP work and coefficient range. Single-row GMI already supplies a class of split cuts. |
| Conditional | Mod-k rounding, RLT and conflict-driven strengthening | Go beyond parity only on sparse integral rows. Use RLT where product variables already have valid links. Mine short learned conflicts for strengthening while preserving cutoff and domain validity. |

**Cut management matters for every family.** In [options.def](../src/fedhpc/_ext/mip/options.def), periodic separation defaults to zero but queue separation defaults on for eligible trees. [Search](../src/fedhpc/_ext/mip/search.hpp) already adapts frequency, ages rows and protects stored bases. Test subtree-local cuts with explicit ancestry and rollback before allowing local bounds in a generator. Keep cutoff-dependent proofs separate from unconditional global cuts. Track candidates, duplicates, accepted rows, support size, binding lifetime, basis repairs, LP iterations and gap closed by round. Validate new families by enumerating tiny integer assignments and optimizing the continuous remainder for maximum violation.

## LP solver gaps

| Component | Current behavior and next measurement |
|---|---|
| Standalone LP presolve | The MILP engine has presolve. FedLP lacks a comparable reversible standalone LP pipeline. Begin with fixed columns, empty and singleton rows, redundant rows, bound tightening and fill-limited substitutions. Reconstruct primal values, duals, reduced costs, rays and a valid basis. Preserve incremental row and column changes. |
| Dual simplex | [primal.hpp](../src/fedhpc/_ext/lp/primal.hpp) implements bound flips, artificial-bound dual phase I, perturbation and steepest-edge weights. Measure phase-I exits, weight rebuilds, degeneracy, refactor triggers and warm-start losses. Split forward timing into entering column, bound flips and weight solve. The historical totals of 2,961 s forward, 1,199 s factor work and 1,123 s pricing span several outer phases and cannot be added to them. |
| Numerical recovery | Replay the 389 node LP failures on neos-4954672-berkel, 279 on ns1952667 and 35 on neos-4387871-tavua. Log scaled and original residuals, pivot growth, conditioning proxies and refactor retries before accepting an infeasibility proof. The [binkar10_1 investigation](milp_serial_profile_2026-12-15.md#checking-the-binkar10_1-reference) supports the tighter objective near 6742.20. Keep the tolerance-sensitive archived result visible. |
| Cold roots | Replay slow roots with primal, dual and barrier under equal limits. Estimate fill, aspect ratio, free columns and memory before choosing. Test dualization with basis recovery for very wide models and a bounded concurrent portfolio where extra cores are available. |
| KKT and crossover | [Barrier measurements](solver_benchmark_review_2026-12-15.md) show singleton folding, LU reuse, adaptive CG and sparse crossover already implemented. Track preconditioner build versus reuse, CG stagnation, unregularized residuals and direct-factor fill. Test amortized rebuilds and batched face solves. Crossover consumed 80.02 of 112.81 seconds on savsched1 but only 43.7 seconds across main root attempts in the serial MIPLIB run. Prioritize it selectively. Require simplex certification after handoff. |

## Data structures worth measuring

- **Forward triangular solves.** The previous seven-model run spent 11.328 of 48.037 seconds in the inclusive forward phase. Store the read-mostly upper factor in traversal order. Group pivot metadata by column and stream row indices and doubles separately. Preserve within-column arithmetic order, live ends, original lengths for density prediction and the mutable update tail. Measure factor construction and updates alongside solve time.
- **Sparse LU and reachability.** Reciprocal slots already give constant-time swap deletion. The bounded rank queue already suppresses duplicates for up to 4,096 ranks. Test hierarchical bitsets for L dependencies only where heap operations dominate. Keep a sparse fallback for tall, lightly touched factors. Prior trials of a forward rank queue and manual scatter unrolling gave little benefit or regressed.
- **Short adjacency lists.** In the [container trial](../results/lp_bench/lu_containers.csv), indexed standard vectors reduced update time from 85.5 to 35.6 ms. LLVM SmallVector reached 34.0 ms, Boost small_vector 34.8 ms and Abseil InlinedVector 40.9 ms. The standard vector had the best solve total among those indexed variants. Measure peak memory and length distributions before paying inline capacity for every empty row.
- **Cut identity and tree state.** Replay insertion, lookup and deletion traces from CutPool seen/store keys, stash positions and pin counts. Compare reserved standard hashing with Abseil flat_hash_set/map and Boost unordered_flat_set/map. For dense bounded IDs test direct arrays with generation stamps. Verify collision handling, invalidated references, deterministic tie order and retained capacity after restarts.
- **Pricing and separation scratch.** Benchmark touched-index lists plus generation counters against full clearing at several densities. Reuse storage across rounds and test compressed adjacency for immutable conflict neighborhoods. Keep updates separate until rebuilding pays. Profile allocation and cache misses before changing containers.

Use fixed-node runs in both execution orders with a single worker, then equal-time runs on held-out models. For storage-only changes check status, objective, bound, nodes, LP iterations, original-model violations and forward and transpose residuals. For search changes compare first incumbent time, primal and dual progress, gap integral, numerical failures and solved counts. Report regressions alongside totals.

## Forward solve experiment

The [paired runs](../results/lp_bench/lu_forward_ab.jsonl) compare cd7a5e3 with the implementation committed alongside these results, labeled `solve_order`. [LuFT](../src/fedhpc/_ext/lp/lu_ft.hpp) now groups the column ID, pivot row, live coefficient range and diagonal in a single descriptor. It packs original columns in descending rank so successive solves walk the arrays from low to high addresses. A pivot invalidates the old descriptor and moves the replacement to the existing mutable tail. The next descriptor's start preserves the original length used by the density predictor. Row IDs and double coefficients retain separate arrays and full precision. The layout changes access order and keeps the same 12 bytes per flat off-diagonal entry on this build. Scattered writes to the right-hand side remain.

| Model | Node budget | Forward phase seconds | Solver seconds |
|---|---:|---:|---:|
| assign1-5-8 | 6,000 | 1.382 → 1.364 | 5.828 → 5.853 |
| glass4 | 2,200 | 2.229 → 2.149 | 7.610 → 7.517 |
| neos-3754480-nidda | 5,000 | 0.215 → 0.210 | 1.527 → 1.514 |
| graphdraw-domain | 1,000 | 2.755 → 2.653 | 8.706 → 8.609 |
| binkar10_1 | 1,500 | 1.031 → 0.994 | 6.303 → 6.273 |
| app1-1 | 2,000 | 0.210 → 0.198 | 1.713 → 1.660 |
| roll3000 | 140 | 3.483 → 3.455 | 16.174 → 16.194 |
| Total | | 11.304 → 11.024 | 47.861 → 47.619 |

Each entry averages two runs on CPU 4 with one LP thread, GCC C++17, -O3, -DNDEBUG and -DFEDLP_PROFILE. The 90 s limit was a safety cap. The first pass ran baseline first and the second reversed each pair. Forward time decreased by 3.1% and 1.8% respectively. Total solver time decreased by 0.8% and 0.2%. The factor phase increased from 3.954 to 3.968 s and the dual update phase from 1.350 to 1.383 s. Other jobs shared the machine. Treat the 0.5% overall improvement as tentative. These timings cannot establish a full-suite speedup or pinpoint a change in cache misses.

All 14 pairs matched exactly on status, objective, bound, nodes and LP iterations. Maximum incumbent violation was below 7e-12. All 91 Netlib simplex checks passed. The [factor driver](../scripts/fedlp_factor_bench.cpp) now reconstructs both the entering column and the in-place right-hand side from the basis before replacement. Running the [sanitizer cases](lu_updates_2026-12-15.md#transpose-solves-after-the-forward-solve-changes) with address and undefined behavior checks and leak detection disabled passed 4,800 forward and 9,600 transpose residual checks at 1e-9.

In the same driver's three [container workloads](lu_updates_2026-12-15.md#container-comparison), two passes on CPU 4 with reversed build order gave matching checksums. Combined forward and transpose time went from 195.3 to 187.7 ms at 256 rows, 139.3 to 131.3 ms at 768 rows and 99.0 to 98.8 ms at 4,096 rows. The largest synthetic case showed little benefit. Profile sparse traversal separately before changing it.
