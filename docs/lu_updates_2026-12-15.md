# Sparse LU updates and dual simplex forward solves

The [seven-model comparison](../results/lp_bench/lu_updates_ab.jsonl) matched the baseline on every status, objective, bound, node count and LP iteration count. All returned incumbents passed the original-model checks. Total solver time decreased by 3.9%, the dual forward-solve phase by 4.8%, and the dual factor-update phase by 22.8%.

| Instance | Node limit | Solver seconds before → after | Forward phase seconds | Factor phase seconds |
|---|---:|---:|---:|---:|
| assign1-5-8 | 6,000 | 6.382 → 5.951 | 1.449 → 1.392 | 0.866 → 0.584 |
| glass4 | 2,200 | 8.179 → 7.815 | 2.360 → 2.224 | 1.064 → 0.869 |
| neos-3754480-nidda | 5,000 | 1.650 → 1.580 | 0.232 → 0.217 | 0.120 → 0.095 |
| graphdraw-domain | 1,000 | 9.079 → 8.624 | 2.888 → 2.720 | 1.321 → 1.059 |
| binkar10_1 | 1,500 | 6.745 → 6.610 | 1.049 → 1.029 | 0.384 → 0.298 |
| app1-1 | 2,000 | 1.683 → 1.661 | 0.207 → 0.202 | 0.087 → 0.071 |
| roll3000 | 140 | 16.764 → 16.249 | 3.651 → 3.477 | 1.300 → 0.991 |
| Total | | 50.483 → 48.490 | 11.834 → 11.261 | 5.142 → 3.968 |

Each number is the mean of two single-threaded runs on CPU 4, reversing build order for the second pair. Other work shared the machine. The comparison used the timer build with GCC -O3, -DNDEBUG and -DFEDLP_PROFILE, baseline sources at 4fd21a2 and updated sources at 7058830. Each case called fedhpc.mip.solve with the listed node limit, a 90 s safety limit and one LP thread. These are targeted measurements at fixed search budgets. They cannot establish a speedup on the entire MILP suite. The [binkar10_1 objective investigation](milp_serial_profile_2026-12-15.md#checking-the-binkar10_1-reference) used separate runs without node limits.

The forward timer includes bound flips and steepest-edge solves. The factor timer includes refactorizations and feasibility bookkeeping. Both timers are inclusive.

## Data structures

- Each [LU entry](../src/fedhpc/_ext/lp/lu_ft.hpp) stores the matching slot in the opposite row or column. Removing an entry swaps the last entry into its slot and repairs one reverse index. This replaces a linear search with constant-time deletion and keeps each line contiguous. The reverse index fits in the former padding on the tested 64-bit build.
- A two-level bitset replaces the binary heap for elimination when the rank array, including vacated ranks, fits in 4,096 slots. Integer ranks make insertion, duplicate suppression and minimum extraction constant time. Larger rank arrays retain the heap. A hash map would still require ordering and a separate way to iterate entries compactly.
- The flat upper factor now tracks the live end of each original column. Deletions shorten these spans so solves avoid obsolete coefficients. The solver builds the spike pattern and scratch input in one pass and skips sorting an already ordered spike. A separate experiment applying the rank queue to forward solves had little effect. Manual scatter-loop unrolling regressed several timings. Both were discarded.

## Container comparison

[Microbenchmark measurements](../results/lp_bench/lu_containers.csv) are totals over two passes for each variant, in milliseconds. All checksums agree for each workload. Solve time includes forward and transpose solves. Update time isolates the basis update.

| Storage | Factor | Solves | Updates |
|---|---:|---:|---:|
| Previous vectors and linear searches | 28.5 | 466.2 | 85.5 |
| Indexed std::vector | 28.1 | 444.4 | 35.6 |
| Indexed LLVM SmallVector | 26.6 | 446.8 | 34.0 |
| Indexed Boost small_vector | 27.1 | 451.6 | 34.8 |
| Indexed Abseil InlinedVector | 29.1 | 463.3 | 40.9 |

The [driver](../scripts/fedlp_factor_bench.cpp) alternates columns in a triangular basis with 100 updates per refactorization. The arguments were `256 3 220`, `768 6 50` and `4096 2 24`. Each alternative replaced only the inner std::vector of Entry in the indexed implementation, using four inline entries. The old variant used the original LU header. Runs were pinned to CPU 6 in forward and reversed variant order. LLVM had the fastest update total, with a small difference in overall time. The indexed standard vector avoids an extra dependency and inline capacity on every row and column. These short synthetic tests measure this workload only.
