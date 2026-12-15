# Serial FedMIP profile, December 15, 2026

**The highest-impact speed target is repeated dual simplex work in the tree. The clearest search weakness is finding a first feasible solution after root heuristics fail.** The binkar10_1 reference discrepancy is explained below.

[Per-instance CSV](../results/mip_bench/serial_profile_20261215.csv) · [Incumbents and sampled tree progress](../results/mip_bench/serial_profile_20261215_timeline.csv) · [Full profile JSONL](../results/mip_bench/serial_profile_20261215.jsonl)

## MIPLIB 2017

FedMIP processed 5,816,267 nodes across 240 models. It reported 54 optimal, 185 time limits and one infeasibility proof (neos859080, confirmed). All 183 incumbents passed the original-model row, bound and integrality checks. **53 of the 54 optimal objectives agreed with the bundled v37 reference within the configured tolerance.**

### Checking the binkar10_1 reference

The serial run returned an incumbent of 6742.200024 and a lower bound of 6741.525804. Both exceed the bundled objective 6741.380024. The [official MIPLIB solution table](https://miplib.zib.de/instance_details_binkar10_1.html) records integrality and constraint violations of 8 × 10⁻⁷ for submission 3 and gives 6742.2 in the Exact column. Submission 2 has zero reported violations at 6742.20. The local and official uncompressed MPS files have identical SHA-256 hashes (`71dc18a14f1d26f39473eaf64b81c12691a0c0d4ab00dec43679071ed7f3e09c`).

Independent checks used one thread on the original MPS. FedMIP with relative gap, absolute gap, feasibility and integrality tolerances set to 10⁻⁹ returned 6742.200024 with bound 6742.200017259 and maximum original-model violation below 4 × 10⁻¹⁴. HiGHS 1.16.0 with a 10⁻⁹ relative gap returned 6742.200024 with the same dual bound as its objective. With presolve disabled, a 10⁻⁹ MIP feasibility tolerance and the additional constraint cᵀx ≤ 6742.1999, HiGHS reported infeasibility.

The original FedMIP bound is consistent with these checks. The evidence points to the tolerance of the archived submission. These are numerical checks, not a formal rational certificate. The raw v37 comparison remains visible for reproducibility. No pruning change was warranted.

The [previous run](../results/mip_bench/kkt240.jsonl) reported 49 optimal. All were retained, with five additional optimal statuses on air05, cod105, neos-3402294-bobin, neos-4413714-turia and qap10. The serial run had different system load and timer overhead. The five extra solves cannot be attributed to the KKT changes.

### Where the budget went

The 185 timeouts consumed 11,134 solver seconds. Ranking phases by their wall time on each model gives the following breakdown.

| Phase | Seconds on timeouts | Share of solve time | Models where largest |
|---|---:|---:|---:|
| Node LP | 3,221 | 28.9% | 98 |
| Branching | 2,154 | 19.3% | 41 |
| Root LP | 1,381 | 12.4% | 26 |
| Root cuts | 807 | 7.2% | 8 |
| RENS | 692 | 6.2% | 3 |
| Presolve | 438 | 3.9% | 6 |

- **Node LP and branching** were the largest measured phases on 139 of 185 timeouts. Node LP took 50.5 s on neos-4954672-berkel and 49.6 s on neos-3754480-nidda. Branching took 35.5 s on germanrr and 34.1 s on splice1k1, processing just 59 and 9 nodes respectively. Recorded strong-branch LP time totaled 1,606 s, about three quarters of branching time. This counter can omit work in restarted trees. Test tighter trial budgets against both final bound and nodes per second.
- **Inside the LP solver**, the largest timer was the dual forward-solve phase at 2,961 s, followed by dual factor updates at 1,199 s and pricing at 1,123 s. The [forward-solve timer](../src/fedhpc/_ext/lp/primal.hpp) includes the pivot column, bound flips and steepest-edge weight solve when enabled. Separate these three costs before optimizing the kernels. These totals include LP work across phases and subproblems.
- **Root processing** needs a separate strategy. Of 21 timeouts with zero processed nodes, the root LP was the largest phase on 18, presolve on two and cuts on one. The root LP alone took 972 s in this group. Across all 240 models, only 17 recorded a main root barrier attempt and nine reported barrier as the root algorithm. Main root crossover accounted for 43.7 s. Faster crossover has limited reach in this MILP workload.
- **Numerical failures** were highly concentrated. The [node LP fallback](../src/fedhpc/_ext/mip/search.hpp) recorded 389 failures on neos-4954672-berkel, 279 on ns1952667 and 35 on neos-4387871-tavua. The latter processed only 54 nodes. All three timed out. No unresolved leaves were reported. Investigate these with individual LP traces before treating the failure count as a general throughput issue.

### Finding solutions and closing gaps

| MIPLIB timeout group | Zero nodes | At least one node | Total |
|---|---:|---:|---:|
| No incumbent | 16 | 40 | 56 |
| Incumbent found | 5 | 124 | 129 |

- Of 183 first incumbents, 128 came from Feasibility Jump, 26 from fix-and-propagate and nine from the feasibility pump. Median time was 1.35 s among runs that found a solution. All first incumbents arrived at node zero. The tree did produce later improvements.
- Six of the 56 no-incumbent timeouts are known infeasible. Of the other 50, 49 have an optimum and one has a known feasible solution in v37. **36 models with a known optimum processed nodes without ever finding an incumbent.** Examples include rocI-4-11 (64,208 nodes), fhnw-binpack4-48 (55,549) and icir97_tension (19,800). [Node heuristics](../src/fedhpc/_ext/mip/search.hpp) use rounding and budgeted dives, while RINS requires an existing incumbent. Test a bounded feasibility search triggered when tree progress stalls without a solution.
- Of 129 timeouts with incumbents, 96 found the first within 5 s. The median first arrival was 1.50 s and median last improvement was 17.0 s. Median final relative gap was 21.77%. Only 19 finished within 1%, while 45 ended above 50%.
- Against the known optima on these 129 cases, the incumbent was farther from the optimum than the bound on 66, the bound was farther on 62, and one tied. In 18 cases the incumbent already matched the reference within the configured tolerance. For these, prioritize bound improvement. Examples include assign1-5-8 and n2seq36q.

## Kramer scheduling

| Size | Reported optimal | Time limit | Feasible |
|---|---:|---:|---:|
| 20 | 18 | 0 | 18 |
| 50 | 16 | 2 | 18 |
| 100 | 10 | 8 | 18 |

All 44 reported optimal objectives matched archived Gurobi objectives within tolerance. All 36 statuses on sizes 50 and 100 matched [the prior run](../results/mip_bench/kktkr.jsonl). List scheduling supplied all 54 first incumbents, with a median latency of 1.27 s. The ten timeouts all improved their initial schedules. Their median final gap was 0.160% and the largest was 0.506%.

Node LP solves and branching took 191 and 188 s respectively out of 601 timeout seconds. **Dual pricing** was the largest LP timer here (172 s), followed by leaving-row selection and steepest-edge initialization (about 92 s each). Test reuse of pricing and steepest-edge data after basis restoration on these scheduling models. All ten timed-out runs restarted. The native strong-branch seconds field omits restarted searches, so the 689,315 strong-branch pivots and the inclusive branching time are more informative.

## Protocol and data guide

One worker pinned to CPU 0, one solver thread, a fresh process for each model, default FedMIP settings, a 60 s solver limit and relative gap target 0.0001. The timer build used the updated LP and MILP sources and GCC with -O3, -DNDEBUG and -DFEDLP_PROFILE. All 294 models completed in about 3 h 34 min including worker startup. No worker crashed or was killed. Total recorded nodes were 5,819,735. The soft solver deadline can overrun during a phase. Three end-to-end times exceeded 65 s, led by k1mushroom at 71.5 s.

- **Model CSV** includes the first accepted incumbent's time, node and source, final objective and bound, phases, pivot counts, LP failures, original-model checks, peak RSS and references. Times are seconds. The solver clock excludes reading the MPS file. The end-to-end seconds column includes the read and imports. Native events use time from native solver initialization. Missing first solutions and undefined gaps are blank.
- **Gap conventions** use absolute objective minus bound distance divided by max(10⁻¹⁰, absolute objective) for the reported relative gap. Multiply by 100 for percent. The scaled gap column uses max(1, absolute objective), as in the stopping rule. This matters near zero, particularly on cbs-cta. A relative gap alone can be misleading there.
- **Timeline CSV** contains 869 incumbent events and 6,615 samples at tree loop boundaries, approximately once per second when nodes are moving. Long operations can delay samples. Incumbent events omit bounds because there is no simultaneous bound measurement. A tree sample labeled parent carries the last incumbent into a restart whose local search has only the cutoff. The raw JSONL preserves the local measurements. Node counts and time include prior restart segments.
- **Timers overlap**. LP phases sit inside MIP phases, individual separators sit inside cut loops, and refactorization may sit inside another LP timer. Do not add these as independent cost categories. Timer instrumentation also adds overhead. JSONL preserves nested restart statistics, per-phase work, presolve details and model checks.
- References come from [MIPLIB v37](../benchmarks/mip/miplib2017/miplib2017-v37.solu) and archived Gurobi runs for [size 20](../results/mip_bench/k20_v1.jsonl), [sizes 50 and 100](../results/mip_bench/fairkr_v1.jsonl), [size 50](../results/mip_bench/k50_mip_v1.jsonl) and [size 100](../results/mip_bench/k100_v1.jsonl). Reference errors in the CSV use absolute distance divided by max(1, absolute reference).

### Reproduction

Use a new label for a fresh run. An existing label resumes by skipping completed instances.

```bash
.venv/bin/python scripts/profile.py build timers
FEDLP_DIR="$PWD/results/profile/build/timers" .venv/bin/python scripts/mip_bench.py run \
  --set miplib_all kramer50 kramer100 kramer20 --solvers fedmip \
  --workers 1 --time-limit 60 --gap 0.0001 --label serial_profile_20261215
.venv/bin/python scripts/mip_profile_summary.py results/mip_bench/serial_profile_20261215.jsonl
```
