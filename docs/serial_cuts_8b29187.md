# Full MILP benchmark with flow-cover, network and mixing cuts

**The new separators improved several root bounds, with no change in proof count.** Across 294 models, the pool selected a new cut on 17. Of these, nine root bounds moved closer to the reference, three moved farther away and five were unchanged. At termination the corresponding counts were six, five and six. The strongest final gap improvement was on lotsize. The largest gap regression was on timtab1.

[Paired comparison](../results/mip_bench/serial_cuts_8b29187_pairs.csv) · [Model profiles](../results/mip_bench/serial_cuts_8b29187.csv) · [Timeline](../results/mip_bench/serial_cuts_8b29187_timeline.csv) · [Raw results](../results/mip_bench/serial_cuts_8b29187.jsonl)

## Matched results

| Metric | [Pre-cut build](serial_lu_14648ec.md) | New cuts |
|---|---:|---:|
| MIPLIB optimal / infeasible / timeout | 54 / 1 / 185 | 54 / 1 / 185 |
| Kramer optimal / timeout | 44 / 10 | 44 / 10 |
| Verified incumbents | 238 | 238 |
| Median first incumbent on 237 common models | 1.316 s | 1.315 s |
| Solver seconds on 98 optimal models | 904.94 | 911.60 |
| Total nodes | 6,390,911 | 6,335,038 |
| LP iterations | 139,801,402 | 140,073,294 |
| LP failures | 724 | 733 |
| Median gap on 129 common MIPLIB timeouts with incumbents | 21.77% | 21.37% |
| Median gap on 10 Kramer timeouts | 0.1595% | 0.1595% |

All 294 statuses matched. All 98 optimal objectives agreed with the baseline within 1e-7 relative to max(1, absolute baseline objective). The known [binkar10_1 archived reference discrepancy](milp_serial_profile_2026-12-15.md#checking-the-binkar10_1-reference) persists. All 238 incumbents passed original-model checks. No workers crashed or were killed.

Across the 139 timeouts with comparable gaps, 23 improved, 15 worsened and 101 were unchanged within 1e-8. Among the nine comparable timeouts selecting new cuts, five improved and four worsened. The other 130 also had changes in both directions. Separate runs with a wall-clock limit can reach different points in the search. These results do not isolate the effect of individual families.

The feasibility pump found an incumbent at 13.67 seconds on rocII-5-11, which previously had none. The gap remained above 1,700%. On proteindesign122trx11p8 the previous dive found its solution at 59.79 seconds. This run reached 100 nodes versus 102 previously and found no solution. It selected no new cuts.

## Separator reach and trade-offs

| Family | Candidates | Selected | Models selecting |
|---|---:|---:|---:|
| Flow cover | 835 | 35 | 7 |
| Network | 1,541 | 323 | 10 |
| Mixing | 85 | 28 | 5 |

The 386 selections occurred on MIPLIB models. Some selected multiple families. Direct indexing and generation took 0.094 seconds across 201 models recording the timer. Pool selection counts precede possible round rollback. On the 17 models with selections, total root cut time including LP work rose from 49.39 to 51.80 seconds.

| Model | Selected families | Final gap before | Final gap after |
|---|---|---:|---:|
| lotsize | Flow cover, network | 25.72% | 17.65% |
| mc11 | Flow cover, network | 4.28% | 2.47% |
| beasleyC3 | Flow cover, network | 2.72% | 1.70% |
| neos-4387871-tavua | Network | 31.28% | 30.71% |
| neos-3627168-kasai | Network | 0.543% | 0.478% |
| tr12-30 | Flow cover | 0.179% | 0.248% |
| neos-1171737 | Flow cover | 2.36% | 3.17% |
| ran14x18-disj-8 | Network | 4.12% | 6.56% |
| timtab1 | Mixing | 6.28% | 13.40% |

- On lotsize the incumbent improved from 1,920,042 to 1,735,875 while the final bound rose by 3,177. Most of the gain came from the incumbent.
- On timtab1 the incumbent worsened from 796,624 to 859,000 and the final bound weakened despite a better root bound.
- On neos-1171448 the same optimum took 16.62 seconds versus 6.65. The search moved from zero to 50 nodes and LP iterations rose from 61,967 to 152,834. This increase alone exceeded the total slowdown across optimal runs.
- On rocI-4-11 nodes fell from 65,130 to 5,299 while LP iterations rose from 166,118 to 1,014,105. Neither run found an incumbent. The node count difference here exceeds the net change across the entire suite.
- LP failures rose from 42 to 52 on neos-4387871-tavua, held at 403 on neos-4954672-berkel and fell from 279 to 278 on ns1952667.

The most useful next experiment is a fixed-work replay with mixing disabled on timtab1 and rocI-4-11 and flow covers disabled on neos-1171448. Compare LP iterations per node, root reoptimization, branching and incumbent progress. Node LP and branching still dominated 143 of 185 MIPLIB timeouts.

## Protocol and data checks

On December 16, 2026, the 8b29187 solver at documentation commit c0b96b0 ran all 294 instances in about 3 h 32 min with the [default cut settings](structured_cuts.md). The previous build was 14648ec. Both runs used the GCC timer build, a single worker pinned to CPU 0, a fresh process per model, one solver thread, 60 seconds per instance and a relative gap target of 0.0001. The comparison checks instance names, sets, row and column counts, integer counts and nonzeros. Reference-distance comparisons use absolute error divided by max(1, absolute reference) and a change threshold of 1e-8.

The timeline contains 874 incumbent events and 6,769 tree samples. Only ex9 reported zero LP iterations and no LP timers. CSV exports now separate the solver's global bound (`bound`) from variable-bound violation (`bound_violation`). The earlier CSVs were repaired from their original JSONL. Gaps and reference errors already used the correct raw values.

```bash
.venv/bin/python scripts/profile.py build timers
FEDLP_DIR="$PWD/results/profile/build/timers" .venv/bin/python scripts/mip_bench.py run \
  --set miplib_all kramer50 kramer100 kramer20 --solvers fedmip \
  --workers 1 --time-limit 60 --gap 0.0001 --label serial_cuts_8b29187
.venv/bin/python scripts/mip_profile_summary.py results/mip_bench/serial_cuts_8b29187.jsonl
```

Use a fresh label to rerun. The existing label resumes completed work.
