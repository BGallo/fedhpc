# FedMILP node objective cutoff: MIPLIB 2017 comparison

## Setup

- **Instances:** all 240 MIPLIB 2017 benchmark instances.
- **A:** FedMILP with `node_objective_limit=True`.
- **B:** FedMILP with `node_objective_limit=False`.
- **Comparators:** HiGHS 1.16.0 and Gurobi 13.0.1, each with one thread.
- **Limits:** 60 seconds per instance and relative gap target `1e-4`.
- **Harness:** each solve ran in a fresh pinned process. FedMILP A/B and HiGHS ran in the same sweep; Gurobi ran in a separate sweep after its WLS license required network access.
- **Raw results:** [FedMILP A/B and HiGHS](node_objective_limit_miplib240_ab.jsonl) (this file also retains the initial 240 Gurobi license errors), [Gurobi](node_objective_limit_miplib240_gurobi.jsonl).

The harness labels a run `optimal` when the solver reaches its requested MIP gap. Infeasibility proofs, time limits, and hard-limit kills are listed separately. Shifted geometric mean time and mean relative gap below use the benchmark harness definitions; non-optimal or infeasible runs count at the 60-second limit for the time statistic.

## Overall results

| Solver / variant | Reached gap | Proved infeasible | Time limit | Killed | Feasible incumbent | Shifted geomean time (s) | Mean relative gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| FedMILP A: cutoff on | 28 | 0 | 212 | 0 | 171 | 48.56 | 0.5652 |
| FedMILP B: cutoff off | 26 | 0 | 214 | 0 | 171 | 48.70 | 0.5630 |
| HiGHS | 55 | 1 | 181 | 3 | 191 | 41.76 | 0.4222 |
| Gurobi | 106 | 3 | 131 | 0 | 221 | 22.94 | 0.1957 |

## A/B result

The enabled cutoff reached the gap on 2 more instances and had a shifted geomean time 0.13 seconds lower (about 0.3%). Both variants found incumbents on the same 171 instances. Across those paired incumbents, A had the lower objective on 16 instances, B on 20, and 135 were tied within tolerance. On the 239 pairs with finite bounds, A had the lower bound on 39, B on 32, and 168 were tied.

This is a small, mixed result and does not show a material overall performance change on this MIPLIB set. The mean relative gap was marginally lower with the cutoff off; this run does not provide a clear reason to change the current default.

## Comparison with HiGHS and Gurobi

For common instances where both solvers returned feasible incumbents, the lower objective counts were:

| FedMILP arm vs. | FedMILP lower | Comparator lower | Tied | Common incumbents |
|---|---:|---:|---:|---:|
| A vs. HiGHS | 25 | 97 | 40 | 162 |
| B vs. HiGHS | 27 | 95 | 40 | 162 |
| A vs. Gurobi | 3 | 127 | 40 | 170 |
| B vs. Gurobi | 5 | 123 | 42 | 170 |

Gap-target reaches on the same instances:

| FedMILP arm vs. | FedMILP only | Comparator only | Both |
|---|---:|---:|---:|
| A vs. HiGHS | 3 | 30 | 25 |
| B vs. HiGHS | 2 | 31 | 24 |
| A vs. Gurobi | 1 | 79 | 27 |
| B vs. Gurobi | 1 | 81 | 25 |

Among the 106 instances where Gurobi reached the gap, FedMILP A returned a feasible incumbent on 89; 37 were within `1e-4` relative objective difference of Gurobi's value. B also returned 89 incumbents, with 39 within that tolerance. HiGHS returned 94 incumbents on these instances, with 65 within `1e-4`.

## Takeaway

The feature itself has a negligible aggregate effect on this broad 60-second test: a two-instance increase in gap-target reaches and essentially unchanged runtime, with mixed per-instance quality differences. HiGHS and especially Gurobi reached the requested gap on substantially more instances and found more incumbents under the same limits. The largest performance opportunity remains outside this node cutoff feature.

## Reproduce

```sh
uv run python scripts/mip_bench.py run --set miplib_all \
  --solvers 'fedmip[node_objective_limit=True]' 'fedmip[node_objective_limit=False]' highs \
  --time-limit 60 --gap 0.0001 --workers 6 --label node_objective_limit_miplib240_ab

uv run python scripts/mip_bench.py run --set miplib_all --solvers gurobi \
  --time-limit 60 --gap 0.0001 --workers 6 --label node_objective_limit_miplib240_gurobi
```
