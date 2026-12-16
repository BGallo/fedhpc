# Full serial MILP benchmark after LU changes

**The solver completed more work in the same time budget and retained every proof.** The 98 optimal runs took 6.5% less solver time in aggregate. On the 195 timeouts, 54 comparable gaps improved and none worsened beyond 1e-8. There was one additional verified incumbent and no additional proof.

[Paired results](../results/mip_bench/serial_lu_14648ec_pairs.csv) · [Model profiles](../results/mip_bench/serial_lu_14648ec.csv) · [Timeline](../results/mip_bench/serial_lu_14648ec_timeline.csv) · [Raw measurements](../results/mip_bench/serial_lu_14648ec.jsonl)

## Comparison with the December 15 serial profile

| Metric | Earlier | 14648ec |
|---|---:|---:|
| MIPLIB optimal / infeasible / time limit | 54 / 1 / 185 | 54 / 1 / 185 |
| Kramer optimal / time limit | 44 / 10 | 44 / 10 |
| Verified incumbents | 237 | 238 |
| Median first incumbent on the 237 matched models | 1.352 s | 1.316 s |
| Total nodes | 5,819,735 | 6,390,911 |
| Solver seconds on 98 optimal models | 967.8 | 904.9 |
| Solver seconds on 195 timeouts | 11,734.7 | 11,722.8 |
| Dual iterations on timeouts | 93,673,733 | 101,432,697 |
| Median gap on 129 matched MIPLIB timeouts | 21.77% | 21.77% |
| Median gap on 10 Kramer timeouts | 0.1595% | 0.1595% |

All 294 statuses and all 98 optimal objective values matched the previous run. All 238 returned solutions passed original-model checks. The same [binkar10_1 tolerance discrepancy](milp_serial_profile_2026-12-15.md#checking-the-binkar10_1-reference) remains against the archived solution table. No worker crashed or was killed. The timeline contains 880 incumbent events and 6,758 tree samples. Only ex9 had no LP timers, with zero LP iterations in both runs.

**Optimal models.** 83 of 98 finished faster. Aggregate solver time fell from 830.46 to 769.29 s on MIPLIB and from 137.38 to 135.65 s on Kramer. The median per-model reduction across both sets was 1.96%. The largest slowdown was rmatr100-p10 at 37.69 → 38.03 s. Both builds used 39,868 nodes and 2,070,558 dual iterations in aggregate. Only nw04 changed total LP iterations, from 7,897 to 8,108.

**Timeouts.** Of the 139 models with gaps in both runs, 53 MIPLIB and one Kramer gap improved, 85 were unchanged within 1e-8 and none worsened. The largest absolute decreases were 44.26 percentage points on neos-3754480-nidda, 11.54 on app1-2 and 10.38 on map16715-04. These three still had gaps above 300%. The number of MIPLIB timeouts within 1% stayed at 19. Across MIPLIB timeouts, 61 bounds and eight incumbent objectives moved closer to the reference by more than 1e-8 in scaled error. The [baseline report](milp_serial_profile_2026-12-15.md#protocol-and-data-guide) defines reference and gap conventions.

A dive found the first solution on proteindesign122trx11p8 at 59.786 s and node 100. It returned 1955 with an 11.41% gap. This was the only first incumbent after node zero. Its proximity to the deadline makes the gain sensitive to timing. Another 55 MIPLIB timeouts still had no solution.

## Where the time went

| Inclusive LP phase | Seconds on 98 optimal models, before → after | Microseconds per reported dual iteration on 195 timeouts, before → after |
|---|---:|---:|
| Forward solves | 168.85 → 156.87 | 32.29 → 30.07 |
| Factor work | 82.19 → 69.39 | 13.09 → 11.01 |
| Transpose solves | 60.49 → 58.64 | 8.66 → 8.25 |
| Pricing | 67.81 → 65.31 | 13.82 → 13.14 |

The last column divides total phase seconds by total dual iterations across the group. The work mix changes with search depth. Absolute forward time on timeouts rose from 3,025 to 3,051 seconds as the solver ran 8.3% more dual iterations. Timers overlap and include bookkeeping. These measurements compare the cumulative LU changes across two sessions with uncontrolled machine load. Use the [fixed-node comparison](solver_performance_roadmap.md#forward-solve-experiment) to assess the last storage change separately.

**Next priorities.** Node LP and branching dominated 142 of 185 MIPLIB timeouts. Forward solves remained the largest LP phase there at 2,987 s. Pricing led on Kramer timeouts at 175 s. The LP failure count rose from 703 to 724, concentrated on neos-4954672-berkel (389 → 403), ns1952667 (279 → 279) and neos-4387871-tavua (35 → 42). Replay those LPs with residual and retry logging. For proof progress, test stronger separation and branching on cases whose bounds barely moved despite higher throughput.

## Protocol

Run on December 15–16, 2026 at commit 14648ec. The [previous run](../results/mip_bench/serial_profile_20261215.jsonl) and this run used identical instance sets, one worker pinned to CPU 0, one thread, a fresh process per model, a 60 s soft solver limit, relative gap target 0.0001 and GCC timer builds. Execution took about 3 h 32 min. The paired CSV joins by instance and checks set, dimensions, integer count and nonzero count. Blank values denote unavailable measurements.

```bash
.venv/bin/python scripts/profile.py build timers
FEDLP_DIR="$PWD/results/profile/build/timers" .venv/bin/python scripts/mip_bench.py run \
  --set miplib_all kramer50 kramer100 kramer20 --solvers fedmip \
  --workers 1 --time-limit 60 --gap 0.0001 --label serial_lu_14648ec
.venv/bin/python scripts/mip_profile_summary.py results/mip_bench/serial_lu_14648ec.jsonl
```

Use a fresh label for a new run. The runner skips completed entries under an existing label.
