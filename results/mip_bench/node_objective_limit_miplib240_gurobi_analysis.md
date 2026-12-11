# Where FedMILP trails Gurobi on MIPLIB 2017

This analysis pairs the 240-instance FedMILP node-cutoff-on run with the 240 Gurobi 13.0.1 runs from the same 60-second, one-thread, `1e-4` relative-gap protocol. Objectives are minimization objectives. “Optimal” means the solver met the requested relative gap; it does not necessarily mean a zero mathematical gap.

Sources: [FedMILP A/B and HiGHS solves](node_objective_limit_miplib240_ab.jsonl), [Gurobi solves](node_objective_limit_miplib240_gurobi.jsonl), [Gurobi presolve measurements](node_objective_limit_presolve_metrics.jsonl), and [FedMILP exact presolve measurements](node_objective_limit_presolve_fed_exact.jsonl). Gurobi dimensions and times come from a separate `Model.presolve()` pass on each original MPS with one thread and default presolve settings. FedMILP's native presolve pass uses a 9-second enumeration cap, matching the production solve's 15% of its 60-second limit. These are direct presolve passes, not counters emitted by Gurobi's main optimization run.

## Overall gap

| Measure | FedMILP, cutoff on | Gurobi |
|---|---:|---:|
| Reached `1e-4` relative gap | 28 / 240 | 106 / 240 |
| Proved infeasible | 0 | 3 |
| Found feasible incumbent | 171 | 221 |
| Total wall time across the set | 13,333 s | 9,326 s |
| Shifted geomean time (shift 1 s) | 48.56 s | 22.94 s |

Gurobi reached the gap on 79 instances where FedMILP did not; FedMILP reached it on one instance where Gurobi did not. On 170 instances where both returned an incumbent, Gurobi had the lower objective on 127, FedMILP on 3, and the results tied within tolerance on 40.

On the 106 instances where Gurobi reached the gap, FedMILP found an incumbent on 89. Of those, 37 were within `1e-4` relative objective difference of Gurobi's value, 49 within 1%, and 65 within 5%. The median signed excess was 0.216%; the 90th percentile was 73.5%. FedMILP found no incumbent on 17 of Gurobi's 106 gap-target reaches.

## Largest instance-level gaps

| Instance | FedMILP cutoff on: status, incumbent, bound, nodes, time | Gurobi: status, incumbent, nodes, time | What the record points to |
|---|---|---|---|
| `neos-933966` | Time limit; 85,246; -1,837; 0; 60.3 s | Gap reached; 318; 1; 4.2 s | Largest relative incumbent-quality gap in the Gurobi-proved subset. FedMILP never entered the tree. |
| `markshare_4_0` | Time limit; 4; 0; 143,745; 60.1 s | Gap reached; 1; 4,056; 0.4 s | FedMILP explored about 35 times as many nodes and retained a zero lower bound. This is a clear bound/proof and node-efficiency loss. |
| `mik-250-20-75-4` | Time limit; -52,273; -52,896.9; 175,775; 60.2 s | Gap reached; -52,301; 933; 0.5 s | Gurobi closed the gap with roughly 188 times fewer nodes. FedMILP's incumbent was close, but its bound remained weak. |
| `neos17` | Time limit; 0.150003; 0.146701; 56,362; 60.1 s | Gap reached; 0.150003; 1,318; 0.7 s | Same incumbent, but FedMILP did not close the remaining bound gap. |
| `nu25-pr12` | Time limit; 53,905; 53,730; 15,100; 60.1 s | Gap reached; 53,905; 78; 0.3 s | Same incumbent; Gurobi certified it with far fewer nodes. |
| `ex10` | Time limit; no incumbent; bound 0; 0 nodes; 61.0 s | Gap reached; 100; 0; 11.6 s | FedMILP spent 10.0 s in presolve and did not produce a root bound or incumbent. |

The main pattern is not one single class of failure. On some instances FedMILP has no root progress (`neos-933966`, `ex10`); on others it finds the same or a close incumbent but cannot prove the bound (`neos17`, `nu25-pr12`); and on some it explores a much larger tree with a weaker bound (`markshare_4_0`, `mik-250-20-75-4`).

## Incumbent quality and bounds

Using Gurobi's gap-target objective as a reference on its 106 successful instances, FedMILP's median incumbent excess is small, but the tail is wide. The 90th percentile is 73.5%, and 17 instances have no FedMILP incumbent at all.

The bound data point more strongly to proof strength as the main issue on many shared-reference instances. Among the Gurobi-successful instances where FedMILP recorded a finite final bound, 56 of 105 bounds remained more than 1% below Gurobi's objective, 36 more than 10% below, and 22 more than 50% below. Only two cases had a bound within `1e-4` of Gurobi's value while FedMILP's incumbent was still worse. In other words, for most of these unresolved cases, finding a slightly better incumbent alone would not have closed the proof gap.

On the 92 Gurobi-successful instances with a FedMILP root bound, the median relative root-bound gap to Gurobi's objective was 3.1%; the 90th percentile was about 99%. The root cut loop improved the median root-bound gap from about 10.2% before cuts to 3.1% after cuts, but the remaining gap is still large on the hard tail.

## Nodes and throughput

Across all 240 runs, FedMILP processed 10.34 million nodes in 13,333 seconds; Gurobi reported 6.56 million nodes in 9,326 seconds. That is 775 versus 703 nodes per second when calculated as total nodes divided by total wall time. On the 175 instances where both processed at least one node, however, the median per-instance FedMILP/Gurobi node-rate ratio was 0.42. The aggregate rate is skewed by instances where FedMILP explores very large trees. Node counters are solver-specific, so node counts and rates are best read as within-solver and per-instance indicators, not perfectly interchangeable units.

On the 27 instances both FedMILP and Gurobi brought to the gap, FedMILP processed 508,822 nodes in total versus Gurobi's 207,541. The median counts were 0 and 1 because many of these instances closed at the root; the total is dominated by a few tree-heavy cases. Among those paired proofs, FedMILP's median solve time was 9.0 times Gurobi's.

FedMILP's recorded time across the full sweep was concentrated in these phases:

| FedMILP phase | Time | Share of FedMILP wall time |
|---|---:|---:|
| Node LPs | 3,427 s | 25.7% |
| Root LPs | 3,364 s | 25.2% |
| Branching, including strong branching | 2,259 s | 16.9% |
| Root cuts | 830 s | 6.2% |
| RENS | 827 s | 6.2% |
| Node dives | 607 s | 4.5% |

Root and node LP work together account for about half of the recorded time, with branching another 17%. This and the large bound gaps make LP strength, reoptimization cost, and tree search more promising targets than the node cutoff itself.

## Presolve reduction and time

Column reductions below are **net changes in model dimensions**: original columns minus columns in each solver's presolved model. This avoids adding overlapping presolve counters such as fixing, aggregation, and substitution.

| Presolve measure across all MIPLIB instances | FedMILP | Gurobi |
|---|---:|---:|
| Original columns | 12,341,172 | 12,341,172 |
| Net columns removed | 2,877,234 (23.3%) | 3,903,627 (31.6%) |
| Median columns removed per instance | 285 | 629 |
| Instances with a net column reduction | 180 | 201 |
| Net rows removed | 3,307,239 | 6,606,162 |
| Net nonzeros removed | 51.5 million | 74.3 million |
| Presolve time, summed | 138 s | 209 s |
| Median presolve time | 0.053 s | 0.117 s |

Gurobi reduced more of the model, but this pass took about 71 seconds more across the full set. FedMILP's presolve was about 1.0% of its total solve wall time; the separate Gurobi presolve pass was about 2.2% of Gurobi's total solve wall time. Presolve explains some of the gap on particular models, but not the several-thousand-second total difference.

FedMILP's own counters show 2.23 million columns fixed, 376,525 dual fixings, 480,674 doubletons, and 107,720 parallel-column reductions across the runs. These are operation counts across presolve rounds and should not be summed as distinct removed variables. The net dimension reduction above is the comparable total. Gurobi's presolved model had more columns than the original on three instances, so its net reduction is negative on those cases.

## Takeaway

The largest Gurobi/FedMILP gap is in proving quality solutions: Gurobi reaches the target on 106 instances while FedMILP does so on 28, and many unresolved FedMILP runs retain large final bound gaps. Gurobi also presolves away more of the matrix, but the extra reduction costs little relative to end-to-end time. FedMILP's node rate is not uniformly lower; its larger trees, weaker bounds, root progress failures, and time spent in LP and branching phases explain more of the observed gap than presolve time alone.
