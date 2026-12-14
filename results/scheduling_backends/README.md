# FedLP and FedMIP in the scheduling engines

December 2026 · 410 solves · checkout b00b8ef with the scheduling backend adapters

The [paper baseline fidelity audit](fidelity_audit.md) supersedes the
literature comparisons below. These tables retain the original backend pilot.

## Backend comparisons

Counts require an optimal status by the nominal wall-clock limit. Medians include timeouts.

| Engine | LP / MIP | Kramer proved in 6 s | Kramer median | Cloud proved in 6 s | Cloud median | Trace proved in 12 s |
|---|---|---:|---:|---:|---:|---:|
| BPC | HiGHS / HiGHS | 11/18 | 0.444 s | 10/10 | 0.018 s | 3/4 |
| BPC | HiGHS / FedMIP | 11/18 | 0.438 s | 10/10 | 0.022 s | 3/4 |
| BPC | FedLP / HiGHS | 12/18 | 0.331 s | 10/10 | 0.017 s | 3/4 |
| BPC | FedLP / FedMIP | 12/18 | 0.318 s | 10/10 | 0.016 s | 3/4 |
| BPC | FedLP / integer heuristic off | 12/18 | 0.316 s | 10/10 | 0.009 s | 2/4 |
| LP-first | HiGHS / HiGHS | 13/18 | 0.761 s | 10/10 | 0.018 s | 4/4 |
| LP-first | HiGHS / FedMIP | 14/18 | 0.313 s | 10/10 | 0.022 s | 3/4 |
| LP-first | FedLP / HiGHS | 13/18 | 0.128 s | 10/10 | 0.022 s | 4/4 |
| LP-first | FedLP / FedMIP | 13/18 | 0.233 s | 10/10 | 0.023 s | 3/4 |

**FedLP helped the BPC path master.** With the same HiGHS integer heuristic, it certified one more Kramer case and had a lower median. On the capped 100-job trace, FedLP/HiGHS took 1.62 s versus 3.10 s for HiGHS/HiGHS. BPC uses the MIP backend for restricted-master incumbents, and the path tree supplies the certificate. On that same case both restricted-master MIP solvers helped, proving 130.4023 in 1.62–1.79 s with FedLP. Disabling the heuristic left cost 132.898 at the limit. Switching the heuristic from HiGHS to FedMIP changed no suite-level proof counts.

**FedMIP was a mixed change in LP-first.** The MIP backend affects incumbent generation and the eligible-placement proof MIP. On the capped 964-job trace both MIP solvers reached 1096.5522. HiGHS proved it in 1.34 s with the HiGHS master and 1.42 s with FedLP. Both FedMIP configurations remained unproven at 12 s. With HiGHS MIP held fixed, FedLP reduced master LP time from 0.064 s to 0.021 s, while total time increased slightly on that run. [Trace results](fedhpc_trace.jsonl)

## Comparisons with reimplemented methods

| Study | Baseline | Baseline proved | Local engine on the same cases |
|---|---|---:|---|
| Kramer, 18 cases, 6 s | Compact arc flow, HiGHS | 13/18 | LP-first with HiGHS LP/HiGHS MIP 13/18, BPC with FedLP/HiGHS 12/18 |
| Kramer, 18 cases, 6 s | Compact arc flow, FedMIP | 15/18 | LP-first with HiGHS LP/FedMIP 14/18, BPC with FedLP/FedMIP 12/18 |
| Kramer, 18 cases, 6 s | One-cycle pricing and midpoint branching, FedLP, integer heuristic off | 14/18 | Current BPC with FedLP and integer heuristic off 12/18 |
| Capped cloud, 10 cases, 6 s | Starburst-style offline explicit machine assignment and pairwise nonoverlap | HiGHS 1/10, FedMIP 1/10 | BPC and LP-first with either MIP backend 10/10 |
| Predecessor-time handoff, 12 cases, 12 s | Full predecessor-time root LP, reduced-cost fixing, and reduced MIP | HiGHS 4/12, FedMIP 7/12 | LP-first with FedLP and the corresponding MIP backend 11/12 each |

The compact Kramer baseline reproduces equations (6)–(10). The controlled path variant reuses the repository's master and tree with one-cycle pricing, one generated column per call, and the midpoint of the widest fractional completion window. It omits the published elementary pricing heuristic. The compact and controlled path results give no general performance advantage for the FED-HPC engines on this classical class. [Kramer et al., §§3.2 and 4.6–4.7](https://arxiv.org/pdf/2005.10097) · [Shared-instance results](shared_instances.jsonl)

The Starburst baseline uses the whole-node integer-time restriction of its offline model. Both sides have one private pool, identical durations on private and cloud resources, and a uniform cloud price per node-time. The turnaround cap is the waiting budget plus total duration. The baseline uses explicit machine assignments and pairwise ordering, with the same feasible objective bound available to the scheduling engines. The published online policy and 500-job workload are outside this comparison. [Starburst, §6.5 and Appendix A.2](https://www.usenix.org/system/files/atc24-luo.pdf)

The Pessoa-style handoff uses an explicit predecessor-time LP, eliminates arcs using the LP dual and common incumbent, and solves the reduced MIP. It uses weighted completion with release dates and wait arcs. Pessoa et al.'s full published method generates path columns and separates extended capacity cuts, and their computational study uses weighted tardiness. The result measures this controlled predecessor-time handoff. [Pessoa et al., §§2–4](https://doi.org/10.1007/s12532-010-0019-z) · [Predecessor-time results](predecessor_handoff.jsonl)

**Historical cloud result.** The original simplified Starburst-style baseline proved 1/10. Use the notebook-derived comparison in the [fidelity audit](fidelity_audit.md) for performance claims.

## Reproduction and checks

[Runner](../../scripts/scheduling_backend_bench.py) · [Kramer archive instructions](../../benchmarks/scheduling/kramer2020/README.md)

The classical cases are twelve 20-job and six 50-job archived instances. The cloud cases are ten generated 12- or 20-job instances. The trace runs use the 964-job trace and one deterministic 100-job slice, each minimizing turnaround and minimizing cost under a turnaround cap. The cap is 101% of the best common seed's turnaround, rounded up. Classical objectives include the fixed arrival offset so every implementation reports weighted completion.

The host was an Intel Core i9-13900. Each worker used one physical core, one solver thread, HiGHS 1.16.0 and a checkout-matched native Release build. Model construction and solve are timed. Instance construction and common seed generation occur before timing. Cases run concurrently and some batches overlapped, so small wall-time differences are indicative. The FedMIP Python interface receives the cutoff but is missing an initial-solution input. The LP-first HiGHS adapter can also receive a sparse MIP start. The 410 performance trials use the native and HiGHS backends.

No runtime errors remain in the recorded runs after adding a cold retry for HiGHS path LPs that failed with presolve. Certified objectives agreed across methods on shared proofs. On instances with a certified optimum, the reported incumbents and lower bounds were consistent with it. Gurobi licensed successfully for the subsequent regression run with network access. The combined test run exposed a separate HiGHS scheduler mismatch when callers requested different thread counts on the same thread. After adding a retry that resets that thread's scheduler, all 180 backend, LP-first, and BPC pricing tests passed. The benchmark workers consistently used one solver thread. [HiGHS scheduler behavior](https://ergo-code.github.io/HiGHS/stable/parallel/)

From the repo root, with the archive extracted:

~~~sh
cmake -S . -B /tmp/fedhpc-backends -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PWD/.venv/bin/python" -Dpybind11_DIR="$(.venv/bin/python -m pybind11 --cmakedir)"
cmake --build /tmp/fedhpc-backends --target _fedlp _fedmip -j 2

export FEDLP_DIR=/tmp/fedhpc-backends
.venv/bin/python scripts/scheduling_backend_bench.py /tmp/kramer /tmp/trace.jsonl --trace --workers 4 --limit 12
.venv/bin/python -m pytest -q tests/test_native_scheduling_backends.py
~~~

Use the [fidelity audit commands](fidelity_audit.md#reproduce) for the current literature comparisons.

Select the native pair with `PricingOptions(master="fedlp", heuristic_backend="fedmip")` in BPC's compiled pricing mode without subset-row cuts, or `LPFirstOptions(backend="fedmip", lp_backend="fedlp")` in LP-first.
