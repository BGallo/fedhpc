# Dual steepest-edge forward solves

The steepest-edge solve computes `tau = B⁻¹ rho`, where `rho` is the dual pivot row. The preceding [294-model profile](../results/mip_bench/pcore_dftran_20261216.csv) measured 553 seconds in this operation during node LP reoptimization across the 189 MIPLIB timeouts.

## Data layout

- **Sparse LU.** Keep row-indexed `double` values and a compact list of touched row indices. Seed the reusable factor scratch directly from `rho`. The output owns its index list across intervening bound flips. A sparse upper solve clears the previous output through that list and writes the next list directly. When the input pattern omits tiny entries, copy the entire right-hand side to preserve the existing arithmetic. The dense fallback seeds one contiguous scratch buffer and writes the output directly. [LU implementation](../src/fedhpc/_ext/lp/lu_ft.hpp)
- **Small dense bases.** Keep the row-major inverse and compute four independent row dot products together. Each row keeps its original summation order. The loop reuses the right-hand-side load while the four accumulators progress independently. [Dense implementation](../src/fedhpc/_ext/lp/factor.hpp)

A synthetic LU screen used block-triangular factors, 512 right-hand sides per batch, and five alternating runs on one P-core. At 0.1% initial support, the compact-index path took 13% and 15% of forced-dense time on 4,096 and 32,768 rows, respectively. At 1% support the corresponding ratios were 0.92 and 1.16. These cases show that the amount of fill reached by the triangular solve matters alongside initial support. The implementation keeps the existing adaptive sparse and dense selection. In a separate dense dot-product screen, four-row blocking took 54–79% of the original time at dimensions 12, 31, 63, 96 and 128.

## Paired MILP measurements

Runs used the timer build with GCC `-O3 -DNDEBUG -DFEDLP_PROFILE`, a fresh single-threaded process per solve, and verified CPU affinity. Each model stayed on one of CPUs 0, 2, 4, 6, 12 and 14 across variants. Orders were reversed on alternating repetitions. Fixed work limits were the larger of 6 billion work units and 28% of that model's work in the preceding profile, rounded down to an integer. The 60-second wall limit was a fallback.

| Screen and variant | Models | Pairs against baseline | Node steepest-edge time | Node LP time | Solver time |
|---|---:|---:|---:|---:|---:|
| Direct solve using separate scratch and output | 18 | 54 | −3.8% | −0.6% | −0.2% |
| Direct solve with the output-owned support list | 12 | 24 | −7.2% | −3.9% | −2.9% |
| Output-owned support and four-row dense blocking | 10 | 20 | −13.8% | −3.9% | −3.0% |

Each percentage comes from the geometric mean of the per-model median paired time ratios. The screens use different targeted sets, so each row compares its variant with its own baseline. The 12-model follow-up also reran the direct solve, which was 4.4% faster on the node steepest-edge timer. The 10-model follow-up reran the output-owned support without dense blocking, which was 2.2% faster on that timer. The final variant reduced the node steepest-edge timer by 45.8% on `neos5`, 30.7% on `gen-ip054` and 30.0% on `gen-ip002`. `neos5` used 15.6% less solver time. Across the final ten models, resampling whole models gave a 95% interval of 0.750–0.967 for the node steepest-edge time ratio and 0.935–0.997 for the solver time ratio. These are targeted fixed-work estimates.

All 142 comparisons against the baseline matched solver status, work, nodes, LP pivots, node LP pivots, objective and bound. Every returned incumbent passed the original-model feasibility check. Direct factor checks compared 1,500 right-hand sides and 300 basis updates across the dense, product-form and LU factors, including incomplete patterns and interleaved in-place solves. The final build passed 1,124 tests with four skips.

[18-model screen](../results/mip_bench/dse_ftran_pairs_20261216.jsonl) · [12-model support comparison](../results/mip_bench/dse_ftran_layouts_20261216.jsonl) · [10-model dense comparison](../results/mip_bench/dse_ftran_dense_20261216.jsonl)
