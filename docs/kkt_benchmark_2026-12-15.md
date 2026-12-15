# FedLP KKT and crossover rerun, December 15, 2026

The updated barrier solved four additional Mittelmann models and retained all six previous solves. The full MILP runs recorded fewer optimal statuses. The LP and MIPLIB runs shared the machine on distinct physical cores, while the archive came from other sessions. These comparisons measure outcomes under the stated limits. They do not isolate the effects of the code changes.

| Suite | Previous optimal | Updated optimal | Previous shifted mean | Updated shifted mean |
|---|---:|---:|---:|---:|
| [Mittelmann](../results/lp_bench/kkt_mitt20_v2.jsonl) | 6/20 | 10/20 | 151.66 s | 154.95 s |
| [MIPLIB](../results/mip_bench/kkt240.jsonl) | 53/240 | 49/240 | 40.16 s | 41.98 s |
| [Kramer](../results/mip_bench/kktkr.jsonl) | 27/36 | 26/36 | 9.26 s | 10.25 s |

Means use the geometric mean of time plus one second, subtracting one second afterward. Failures are charged the full limit. The archived baselines are [Mittelmann v2](../results/lp_bench/mitt20_v2.jsonl) FedLP IPM, [deg240](../results/mip_bench/deg240.jsonl) pooled pseudocost prior, and [rctkr](../results/mip_bench/rctkr.jsonl) root cuts carried into the tree. Infeasibility proofs are counted separately.

## LP results

| New solve | Seconds | Objective |
|---|---:|---:|
| ex10 | 96.47 | 100 |
| neos-5052403-cygnet | 141.33 | 179.500371 |
| savsched1 | 226.41 | 217.403571 |
| supportcase19 | 235.80 | 12,677,206 |

The previous six solves took 1.65 times as long on geometric average. This explains why the shifted mean rose despite improved coverage. All ten optimal results passed the original-model check and matched an independent objective within 10⁻⁶ relative tolerance. Nine used archived HiGHS IPM. For supportcase19, a [HiGHS check](../results/lp_bench/kkt_lpcheck_noxo.jsonl) with presolve and no crossover reached 450 s. A [Gurobi barrier check](../results/lp_bench/kkt_supportcase19_gurobi.jsonl) of the continuous relaxation with two threads and no crossover returned 12,677,205.997863. These checks are excluded from timing comparisons.

Of nine iterative KKT runs, two solved. Basis preparation alone took 233 s on graph40-40 and 284 s on bharat. The latter ran for 313 s against a 300 s limit. Crossover took 290 s on datt256_lp and 267 s on woodlands09. Neither finished. The solver returned ten limit statuses and no worker was killed.

## MILP validation

MIPLIB returned 49 optimal, 190 time limits and one infeasibility proof (neos859080, confirmed). All 182 incumbents passed the original-model check. **48 optimal objectives matched the bundled v37 reference within the requested gap.** The [reference discrepancy on binkar10_1](milp_serial_profile_2026-12-15.md#checking-the-binkar10_1-reference) was traced to the tolerance of the archived submission. The solver reported 6742.200024 and a lower bound of 6741.525804, both above the bundled optimum 6741.380024. The previous pooled run also has this discrepancy. Five timeouts exceeded 65 s, with a maximum of 85.1 s.

All 36 Kramer incumbents passed the feasibility check and all 26 optimal objectives agreed with archived Gurobi within the target gap. The remaining ten reached the time limit. The longest took 65.6 s.

## Protocol

Both native modules used the working tree based on 196c6cd with the KKT and crossover changes. Each solve used one thread. LP ran on cores 8 and 10 alongside MIPLIB on 0, 2, 4, 6, 12 and 14. Kramer followed MIPLIB. MILP elapsed times include model reading. The earlier [Netlib rerun](../results/lp_bench/kkt_crossover_v2.jsonl) covered all 91 cases and is separate from these results.

```bash
taskset -c 8,10 .venv/bin/python scripts/lp_bench.py run --set list:results/lp_bench/mittelmann20.txt --solvers fedlp-ipm --workers 2 --time-limit 300 --label kkt_mitt20_v2
.venv/bin/python scripts/mip_bench.py run --set miplib_all --solvers fedmip --workers 6 --time-limit 60 --gap 0.0001 --label kkt240
.venv/bin/python scripts/mip_bench.py run --set kramer50 kramer100 --solvers fedmip --workers 6 --time-limit 60 --gap 0.0001 --label kktkr
```

The runners resume existing files. Choose fresh labels for independent repetitions.

## Paired rechecks

After the full runs, the [five dropped proofs](../results/mip_bench/kkt_recheck.jsonl) were rerun once per build, each pair on the same core. The old build used 196c6cd and the new build used the modified sources. Both used GCC with -O3 and -DNDEBUG. The four MIPLIB pairs alternated which build ran first.

| Model | Old seconds | New seconds | Outcome of both |
|---|---:|---:|---|
| cod105 | 52.30 | 51.56 | Optimal, 39 nodes |
| neos-3402294-bobin | 53.02 | 59.52 | Optimal, 1,571 nodes |
| neos-4413714-turia | 41.38 | 42.06 | Optimal, 51 nodes |
| qap10 | 56.09 | 58.78 | Optimal, 11 nodes |
| AF_N50_M2_R4_1 | 60.30 | 60.34 | Time limit, incumbent 156,091 |

All five pairs agreed on status and incumbent objective. These rechecks suggest sensitivity to timing and load. A single repetition cannot rule out a slowdown. The rechecks do not replace the original suite results.

## Follow-up on preconditioner construction and crossover

The [targeted runs](../results/lp_bench/kkt_followup.jsonl) compare the barrier above with a second round of changes. The baseline includes the first round of KKT and crossover work. Each pair used the same CPU core and time limit with a single solver thread. Other benchmarks shared the machine. The [Netlib rerun](../results/lp_bench/kkt_netlib_followup.jsonl) passed all 91 original-model and objective checks against the v2 results.

| Model | Barrier budget | Basis setup before → after | Barrier iterations | CG steps | Primal residual |
|---|---:|---:|---:|---:|---:|
| graph40-40 | 60 s | 53.94 → 1.77 s | 2 → 5 | 258 → 3,055 | 10.30 → 0.0123 |
| rmine15 | 60 s | 46.56 → 1.44 s | 2 → 5 | 1,014 → 3,567 | 0.425 → 0.0892 |
| supportcase10 | 72 s | 33.26 → 3.27 s | 7 → 8 | 2,403 → 4,873 | 0.0486 → 0.0304 |

All six runs reached the barrier budget, which was 80% of the requested solve limit. Basis setup includes all construction and improvement passes. The new code delays the switch from diagonal preconditioning, limits the number of entries examined in trial solves and groups independent basis exchanges. On models with at least 500,000 rows it starts from a triangular basis. The extra CG work remains a bottleneck. These results measure progress within a budget and leave time to optimality unknown.

For savsched1, sparse eta updates handled 62,891 of 117,605 primal pivots. Both builds took the same number of primal and dual pivots, returned 217.403571428571 and had maximum violation below 10⁻¹². Refactorizations during pushing fell from 483 to 365 in both pairs. Baseline counts were extracted from the crossover trace. The first pair used the development build. The second used the final build, with additional checks for nonfinite values and a narrower selection rule.

| Order | Previous crossover | Updated crossover | Previous total | Updated total |
|---|---:|---:|---:|---:|
| Previous first | 72.74 s | 62.67 s | 107.90 s | 79.28 s |
| Updated first | 62.15 s | 62.11 s | 77.96 s | 82.14 s |

The second pair was essentially tied on crossover and slower overall. Variation in the unchanged barrier phase suggests that timing is sensitive to load.

On the 50,000-row sparse block regression model (width 7 in [test_crossover_large_flat_face](../tests/test_fedlp_barrier.py)), median crossover time fell from 218.6 ms to 87.2 ms across seven runs per build with alternating order on a single core. Every run took 22,611 primal pivots and passed the equality and bound checks at 10⁻⁷. The independent blocks favor sparse updates and the speedup need not generalize to coupled models.

On woodlands09 the previous run reached 300 s during crossover. The final build retained model order for the 259,716 superbasics and used standard LU updates. It finished in 217.22 s, including 203.06 s of crossover, with no basis repairs or cleanup pivots. The maximum original-model violation was 1.61 × 10⁻¹² or less. HiGHS independently read the objective as minimizing x382147 with lower bound zero and no offset. The returned objective of zero therefore attains a valid lower bound. This was a single rerun against the earlier benchmark, with different machine load.
