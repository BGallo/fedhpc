# FedMIP node objective cutoff A/B

## Setup

- **A (enabled):** `node_objective_limit=True` (default).
- **B (disabled):** `node_objective_limit=False`.
- **Instances:** 24 MIPLIB 2017 general instances from the benchmark harness's `miplib_general` set.
- **Protocol:** 1 thread, relative gap `1e-4`, 20 s per run, two workers; same solver build and settings except for the feature flag.
- **Raw results:** [`node_objective_limit_ab.jsonl`](node_objective_limit_ab.jsonl).

## Results

| Measure | A: enabled | B: disabled |
|---|---:|---:|
| Proven optimal | 3 / 24 | 3 / 24 |
| Feasible incumbent | 23 / 24 | 23 / 24 |
| Shifted geometric mean time (s, shift 1) | 15.13 | 15.13 |
| Mean LP iterations | 1,211,610 | 1,224,484 |
| Mean LP time (s) | 14.974 | 15.005 |

For the 23 instances with incumbents in both runs, A found the lower objective on 6, B on 2, and 15 were tied within tolerance. The final dual bound was better with A on 5, better with B on 9, and tied on 10. The enabled version used about 1.05% fewer LP iterations on average, while total LP time was effectively unchanged.

## Readout

On this 20-second general-MIP sample, the cutoff did not change the number of proven optima or incumbents and did not produce a measurable runtime improvement. LP iterations fell slightly, but bounds and incumbent quality were mixed. This is a neutral result at this time limit; it does not establish a benefit or regression on larger or longer-running tree searches.

Reproduce with:

```sh
uv run python scripts/mip_bench.py run --set miplib_general \
  --solvers 'fedmip[node_objective_limit=True]' 'fedmip[node_objective_limit=False]' \
  --time-limit 20 --workers 2 --label node_objective_limit_ab
```
