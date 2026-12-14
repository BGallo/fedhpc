# Paper baseline fidelity audit

December 2026 · 508 reruns on common instances

The updated comparisons below supersede the original pilot for claims about the literature baselines. The FedLP/FedMIP backend comparisons on the trace remain in the [backend study](README.md).

| Matched workload and time cap | LP-first proofs | Closest reproduced baseline |
|---|---:|---|
| Capped whole-node cloud overflow, 10 cases, 6 s | 10/10 on Gurobi, HiGHS and FedMIP | Starburst notebook formulation on the common restriction: **4/10 Gurobi**, 3/10 HiGHS, 2/10 FedMIP. The tightened big-M variant obtained the same proof counts. |
| Kramer identical-machine weighted completion, 18 archive cases, 6 s | **15/18** with Gurobi, 14/18 with FedMIP | Independent Kramer B&P **16/18**. The compact arc-flow model proved **16/18** with FedMIP, **15/18** with Gurobi and **14/18** with HiGHS. |
| Predecessor-time handoff, 12 shared 20-job cases, 12 s | **12/12** with either MIP backend | Pessoa-derived root algorithms: with early fixing, 6/12 HiGHS and 8/12 FedMIP. With deferred fixing, 8/12 HiGHS and **10/12 FedMIP**. |

Counts require a proof by the wall-clock cap. The reference and local solvers used one thread per worker, with matched instances and objective values. All recorded certificates, incumbents, and available bounds were consistent with the known optima. The independent tests include verification of the two-label pricing against a full-state DP, a known optimum for both Starburst variants, and a predecessor-time comparison with the compact optimum.

## Starburst offline MILP

The [authors' Table 4 notebook at revision 39a380a](https://github.com/michaelzhiluo/starburst/blob/39a380a451619dd99bb03bbab14b8012f3f2bd4b/skyburst/notebooks/tab4_optimal_solver.ipynb) is the reference. Its `milp_solver_v3` models resource geometry with two directed precedences in each dimension per pair. It shares those precedences across all nodes, keeps explicit wait variables with an aggregate budget, and uses actual processing durations in the time precedence rows. The notebook resolves the apparent use of the waiting variable in the printed time-precedence equation. The benchmark baseline preserves the notebook's directed time variables and per-node overlap disjunction, explicit wait allocation, placement and all-or-nothing variables, and continuous starts. In the shared whole-node restriction, the GPU positions and horizontal precedences are fixed to zero. The time big-M is 1,000,000 in the notebook arm and the common finite horizon in the tightened arm. Private-work maximization is expressed as its cloud-cost complement. [Appendix A.2 and §6.5](https://www.usenix.org/system/files/atc24-luo.pdf) · [Implementation](../../scripts/scheduling_backend_bench.py) · [Raw runs](audit_starburst.jsonl)

The shared workload has integer releases and durations, one private pool, one unlimited cloud resource, and unit node-time pricing. An exact integer schedule can be recovered by keeping each node's order and left-shifting to each job's earliest feasible start. This preserves the selected jobs, decreases total waiting, and gives the same cloud cost. Every recorded Starburst incumbent was checked this way. The horizon and common incumbent objective bound apply to both methods. The authors' 500-job mixed-GPU workload and online policy remain outside this comparison.

**Supported claim.** On ten matched synthetic whole-node cloud-overflow instances, LP-first certified 10/10 optima within six seconds versus 4/10 for the notebook-derived offline MILP with Gurobi on both sides. The repository's branch-and-price-and-cut also certified 10/10 in every tested configuration. The earlier 10/10 versus 1/10 figure used a simpler pairwise formulation and is historical.

## Kramer branch-and-price

The public [Kramer artifact](https://github.com/ahkramer/PrwC) contains the benchmark archive. The independent implementation follows the paper's set-covering master and fleet inequality, normal-pattern and loss arcs, elementary heuristic pricing, exact two-label one-cycle pricing, the switch from heuristic to exact pricing, widest fractional completion-window midpoint, and best-bound node selection. The native pricing kernel propagates the two labels on loss arcs. It uses a common scheduling seed, HiGHS for the master, and an explicit capacity check when recovering a projected integral schedule. The paper uses its own ILS initialization and Gurobi-era implementation. The compact baseline follows Equation (6) by charging weighted start time on the arcs and adding weighted processing time once per job. Charging processing time on each selected arc gives the same integer optimum but can change the relaxation. At six seconds the reconstructed branch-and-price led the benchmark jointly with compact arc flow using FedMIP. LP-first and compact arc flow tied in proof count with Gurobi, and the repository's branch-and-price-and-cut proved up to 12/18. [Kramer et al., Equation (6), Algorithms 1 and 4–9 and §4.7](https://arxiv.org/pdf/2005.10097) · [Reference solver](../../scripts/scheduling_paper_references.py) · [Raw runs](audit_kramer.jsonl)

## Pessoa root-plus-MIP handoff

The earlier control solved the entire predecessor-time LP directly. The updated reference generates path columns in a reduced master, prices exactly by DAG dynamic programming, stabilizes the prices around the best dual center, computes forward/backward forced-arc bounds, and passes surviving arc variables and retained cuts to the final MIP. The early variant applies arc elimination during generation and attempts rounded and parity cuts from the extended capacity balance. The deferred variant postpones arc elimination and attempts the parity family. No such cut was violated in these recorded runs. Both variants use weighted completion with release dates on the common archive, explicit waits, HiGHS for the master, and HiGHS or FedMIP for the handoff. A comparison with Pessoa et al.'s full BPC or its original weighted-tardiness experiment would require the original separator, initialization and workload. [Pessoa et al., §§2.1, 3.1–3.3 and 3.6](https://doi.org/10.1007/s12532-010-0019-z) · [Early fixing runs](audit_pessoa_early.jsonl) · [Deferred fixing runs](audit_pessoa_deferred.jsonl)

## Reproduce

Build the native FED-HPC modules as in the [backend study](README.md), extract the Kramer archive, and set `FEDLP_DIR` to the matching Release build. Gurobi needs network access for license startup.

~~~sh
c++ -O3 -std=c++17 -shared -fPIC scripts/scheduling_reference_pricing.cpp -o /tmp/fedhpc-reference-pricing.so

.venv/bin/python scripts/scheduling_backend_bench.py /tmp/kramer /tmp/starburst-audit.jsonl --cloud --gurobi --workers 3 --limit 6
.venv/bin/python scripts/scheduling_backend_bench.py /tmp/kramer /tmp/kramer-audit.jsonl --kramer --gurobi --reference-library /tmp/fedhpc-reference-pricing.so --workers 4 --limit 6
.venv/bin/python scripts/scheduling_backend_bench.py /tmp/kramer /tmp/pessoa-audit.jsonl --handoff --reference-library /tmp/fedhpc-reference-pricing.so --workers 4 --limit 12
.venv/bin/python scripts/scheduling_backend_bench.py /tmp/kramer /tmp/pessoa-deferred-audit.jsonl --handoff --deferred-handoff --reference-library /tmp/fedhpc-reference-pricing.so --workers 4 --limit 12

.venv/bin/python -m pytest -q tests/test_scheduling_paper_references.py tests/test_native_scheduling_backends.py
~~~
