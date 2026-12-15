# FedLP and FedMILP benchmark review, 15 December 2026

## Follow-up implementation and measurements

[New FedLP results](../results/lp_bench/kkt_crossover_v2.jsonl) cover all 91 Netlib LPs and two selected Mittelmann cases. All 93 finished within 300 s, matched the archived HiGHS IPM objective within the benchmark tolerance and passed the original-model feasibility check. Maximum scaled violation was 6.17 × 10⁻⁸.

| Case | Archived FedLP IPM | Updated FedLP IPM | Crossover included in updated time |
|---|---:|---:|---:|
| fit2p | Stopped before crossover | 11.32 s | 0.008 s |
| ex10 | Limit | 95.99 s | 9.12 s |
| savsched1 | Limit | 112.81 s | 80.02 s |

Netlib improved from 90 to 91 solves. The two selected Mittelmann cases were previous failures. A new full-suite solve count remains unmeasured. The new single-thread runs shared the machine with other jobs. The archive comes from a different session, so these times indicate whether cases met the limit. Use matched repeats for speed ratios.

The iterative KKT solver folds singleton columns into the diagonal, reuses the basis LU when possible, and adapts CG accuracy to the Newton residual target. The refinement loop checks the unregularized system. Long CG solves skip optional centering corrections. When the measured iterate meets the handoff criteria, IPM status 5 means ready for crossover. The overall solver still requires simplex certification. On fit2p, the stalled CG path can now enter crossover with primal residual below 10⁻⁵ if the dual residual and relative gap also pass. This changes only handoff eligibility.

Crossover uses sparse tableau rows, prioritizes near-bound variables on large faces and tests the opposite bound for zero reduced costs when that avoids a pivot. Total crossover time includes unsuccessful pushes. A timed-out push invalidates its unfinished basis. New diagnostics in `ipm_info()` distinguish preconditioner setup, push pivots, face solves and cleanup.

Built both native modules with GCC, C++17, -O3 and -DNDEBUG. The combined LP, barrier, MIP soundness, LP failure and pseudocost tests passed 909 cases with four skips.

## Original baseline

Reviewed source at `196c6cd`. The measurements below come from archived runs. The most promising shared experiment is to replay the slow MILP root relaxations with alternative LP algorithms. For near-term MIPLIB proof gains, prioritize tree LP work and bound progress.

## What the comparisons establish

| Single-thread suite | Fed solver | HiGHS | Gurobi |
|---|---:|---:|---:|
| [Netlib](../results/lp_bench/netlib_v2.jsonl), simplex, 300 s | 91/91 | 91/91 | — |
| Netlib, barrier with crossover | 90/91 | 91/91 | — |
| [Mittelmann sample](../results/lp_bench/mitt20_v2.jsonl), simplex, 300 s | 5/20 | 6/20 | — |
| Mittelmann sample, barrier with crossover | 6/20 | 13/20 | — |
| [MIPLIB matched run](../results/mip_bench/fair240_v1.jsonl), 60 s | 51/240 | 66/240 | 110/240 |
| [Kramer matched run](../results/mip_bench/fairkr_v1.jsonl), 60 s | 27/36 | 18/36 | 27/36 |

LP uses the v2 feasibility, objective agreement and deadline checks with HiGHS presolve off. No on-time optimal claim failed those checks. The objective reference is a consensus, which can include a single solver. MILP counts optimal statuses at the requested gap of 0.0001, excluding infeasibility proofs. The matched MIPLIB run also recorded 1, 1 and 3 infeasibility proofs respectively.

The latest complete [branching comparison](../results/mip_bench/deg240.jsonl) predates HEAD. Its pooled-prior variant `fedmip[pc_prior_combined=True]` best represents the current default and recorded 53 optimal, 1 infeasible and 186 timeouts. Below, comparisons of that variant against archived HiGHS are diagnostic across sessions. The [newer experiment](mip_branch_defaults.md) has only 104 complete model blocks and a different work budget. Only fiball distinguished proof counts at common work.

## 1. FedLP loses large models in two different phases

**Iterative linear solves.** All seven Mittelmann runs marked iterative ended with IPM time-limit status. Five account for HiGHS-only solves. Two additional killed runs lack phase data. The [iterative KKT path](../src/fedhpc/_ext/lp/ipm.hpp#L469) constructs a basis preconditioner, performs exchanges and runs conjugate gradients. The archive cannot separate preconditioner cost from poor convergence. Save analysis time, CG iterations and residuals already exposed by [ipm_info](../src/fedhpc/_ext/lp/lp_module.cpp#L244), plus LU and basis exchange time.

The full sample predates tighter deadline checks. In the [six-case retest](../results/lp_bench/tlcheck_v1.jsonl) all still stopped at a limit. Four of five iterative cases logged zero completed iterations. bharat took 94.4 s on a 60 s budget, with 49.1 s recorded in IPM. Measure model preparation, factorization and teardown separately before assigning that difference to CG.

**Crossover.** On savsched1 and woodlands09, IPM reported convergence after 22.7 and 23.9 s. Both calls ran past 300 s with zero reported crossover time. [Solver::barrier](../src/fedhpc/_ext/lp/solver.hpp#L232) records push time on success, while the fallback timer begins after warm start. A failed push can disappear from the phase breakdown. Log every exit and split push, basis repair, face solve and cleanup. Compare push enabled and disabled on these cases. On s100, crossover alone took 67.7 of 116.7 s.

**Simplex** has specific outliers such as pilot87 (13.73 vs 1.99 s). Across the 20 large models its shifted geometric mean was 205.75 vs 207.90 s with failures charged 300 s. For barrier it was 151.66 vs 78.12 s. These small samples support prioritizing barrier reliability.

## 2. MILP root selection misses opportunities

Of 186 pooled-prior timeouts, 22 had no recorded pre-cut root bound. On 26 timeouts root LP time exceeded 30 s, with 23 labeled dual, two primal-to-dual and one barrier. [Root selection](../src/fedhpc/_ext/mip/solver.hpp#L1425) requires at least twice as many columns as rows and 2,000 columns for the barrier probe, plus scheduling or flow structure under the default.

chromaticindex1024-7 is the first replay candidate. The standalone relaxation took 5.25 s by barrier and 103.81 s by simplex. The MIP run used dual and recorded no pre-cut bound. Presolve changes the matrix. Export the actual reduced root, test a capped dual probe followed by direct barrier when fill permits, and measure time to a usable basis and subsequent cut re-solves. Keep Kramer as a regression suite.

## 3. Search spends most of its time solving LPs

The median ratio of recorded LP seconds to elapsed time was 79.1% across timeouts. This includes LP solves inside other phases. Among the recorded phase timers, node LP was largest on 79 cases, branching on 39, root LP on 31 and root cuts on 21. These timers overlap. Of 147 timeouts with more than one node, 249,190 of 746,053 basis installations were classified as refactored by [install](../src/fedhpc/_ext/mip/lp_relaxation.hpp#L760). This is a count, not a time estimate.

Instrument [node solves](../src/fedhpc/_ext/mip/search.hpp#L1422) and [warm updates](../src/fedhpc/_ext/lp/primal.hpp#L1040) with restoration time, rejection reason, pivots and bound improvement. Compare identical saved LP sequences. [Tree diagnostics](../results/mip_bench/tree8_v2.jsonl) show why node counts alone mislead. On original binkar10_1, FedMILP used 5,150 nodes vs 1,402 yet finished in 11.26 vs 11.80 s.

HiGHS reached optimal status on 17 cases the pooled variant missed. The reverse occurred on four. Split the 17 by incumbent quality using absolute difference at most 0.0001 × max(1, |HiGHS objective|).

| Cases | Observation | First experiment |
|---|---|---|
| 7 near reference | air05, h80x6320d, n2seq36q, neos-2978193-inde, neos-3627168-kasai, neos5, ns1208400 | Supply the same incumbent and compare bound progress per second under different node separation budgets. |
| 7 worse incumbents | beasleyC3, comp07-2idx, mc11, roll3000, snp-02-004-104, timtab1, unitcal_7 | Measure first solution and improvement over time. On comp07-2idx the bound was already 6, the reference objective, while the incumbent was 8. |
| 3 without incumbents | neos-3004026-krka, neos-3216931-puriri, ns1116954 | Separate root delay from heuristic failure using time to first relaxation and first feasible solution. |

Across all 186 timeouts, 57 lacked incumbents. A heuristic-only change cannot close cases like ns1208400 where the incumbent was already 2 and the bound was 0.

## 4. Branching and benchmark safeguards

[Strong branching](../src/fedhpc/_ext/mip/branching.hpp#L410) feeds incomplete trial gains into ordinary pseudocost observations by default. This affects scoring and reliability. The pruning test separately checks exactness or cutoff. Test directional trial scheduling and report partial-trial rates before tuning weights. The [learning ablation](../results/mip_bench/sbl240.jsonl) yielded 52 optimal for baseline, 53 with learning and 52 with learning plus separate partial gains. This gives little support for a global switch.

[LP reporting](../scripts/lp_bench.py#L73) maps numerical status to 4 while the [native enum](../src/fedhpc/_ext/lp/primal.hpp#L170) uses 5. [MILP reporting](../scripts/mip_bench.py#L367) counts optimal status without requiring feasibility or an on-time finish. Neither issue explains the observed optimal-count gap. Record revision, effective options, phase exit reason and residuals, and report deadline overruns separately. Four pooled runs exceeded 65 s, including k1mushroom at 80.2 s.

## Verification

Recomputed the LP reports and grouped raw MILP rows by instance and solver. Ran the following focused tests against the installed native extensions, with 198 passing. No fresh full-suite timing run or native rebuild was performed.

```bash
.venv/bin/python scripts/lp_bench.py report results/lp_bench/netlib_v2.jsonl
.venv/bin/python scripts/lp_bench.py report results/lp_bench/mitt20_v2.jsonl
.venv/bin/python -m pytest -q tests/test_mip_soundness.py tests/test_mip_lp_failures.py tests/test_mip_pseudocost_prior.py tests/test_fedlp_barrier.py
```
