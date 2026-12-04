# fedhpc.mip in C++: the conversion plan

Goal: the solver becomes a C++ library (`fedmip`) over fedlp; Python keeps
the problem objects, options, results, MPS convenience and an optional
plug-in surface (heuristics or separators under development, structure
detection), and nothing on the per-node path.

## Where we are (2026-11-27)

| Layer | Now | Lines | Share of solve time (perf, Kramer / small MIPLIB) |
|---|---|---|---|
| LP (fedlp) | C++ (`_ext/lp`) | 3.8 k | 74-91 % / 49 % |
| Propagation, Feasibility Jump | C++ (`_ext/mip`) | 0.7 k | 1-6 % |
| Tree search, branching, node bookkeeping | Python (`solver.py`, `branching.py`) | 1.3 k | 2-5 % / ~25 % |
| Cuts (GMI, cover, zero-half, c-MIR, clique), pool | Python + NumPy | 1.1 k | 1-10 % (root only) |
| Presolve, postsolve | Python + SciPy | 0.6 k | one-off, 0.1-15 s |
| Heuristics (dives, fix-and-propagate, pump, RENS/RINS, list scheduling) | Python | 0.9 k | 1-15 % |
| LP adapter, reformulation, MPS | Python | 0.9 k | one-off |

The Python per-node overhead is ~0.5 ms; HiGHS's is tens of microseconds.
On small-LP models (bppc4-08: 2.9 ms a node, LP 1.0 ms) that is the gap; on
the Kramer models it is not (the LP is 75-90 %).

## Target architecture

```
fedmip (C++17, header-light, one shared library + the pybind11 module)
  Model        CSR + CSC, bounds, integrality, objective offset/sense
  Presolve     reductions as passes over Model, a postsolve stack
  Domain       the bound trail (today's Propagator), clique table, conflict pool
  LpInterface  fedlp directly (no Python): bounds, rows, bases + DSE weights
  Separator    interface: separate(lp point, domain) -> cuts; CutPool (ageing)
  Heuristic    interface: run(context) -> solutions; scheduled by frequency/success
  Branching    reliability pseudocosts, strong branching, start-time branching
  Search       node queue, plunging, reduced-cost fixing, restarts, limits
  Stats/Timers per-phase, the profile build's timers kept
python (fedhpc.mip)
  MipProblem, read_mps (or the C++ reader), MipOptions -> C++ options,
  MipResult, callbacks (Heuristic/Separator implemented in Python, called
  at a controlled frequency with numpy views of the LP point)
```

Every C++ component mirrors a Python one that exists and is tested today,
so each can be checked against its reference (as `Propagator` is against
`PyPropagator`): same inputs, same outputs up to tie-breaking.

## Round 12 (2026-11-29): towards HiGHS on MIPLIB, Gurobi on scheduling

Goal: parity with HiGHS on general MIP (MIPLIB 2017, all 240) and with Gurobi
on scheduling, arc-flow first. HiGHS's source is the reference; ports
follow it with attribution (MIT).

Measured, MIPLIB 240 at 60 s (same-run A/Bs, `results/mip_bench/miplib240_v*.jsonl`):

| | solved | incumbent |
|---|---:|---:|
| round 11 (`v2`) | 21 | 147 |
| fedlp per-pivot work (`v3`) | 25 | 153 |
| + path cuts, dual-first root, root-dive cap (`v5`) | 23 / 21 without path cuts | 150 |
| + bound flips at any size on infeasible starts (`v6`) | 26 / 22 without | 151 |
| HiGHS | 66 | 194 |
| Gurobi | 109 | 222 |

What went in:
- **fedlp per pivot:**
  - LuFT predicts FTRAN result density (U, and L+R for the spike) and solves densely above 10 %; the reach DFS had been taking two thirds of ex10's root LP;
  - the dual's row choice scans a list of violated rows;
  - rho, tau, the flip vector and the spike are copied and cleared by pattern.

  neos-5049753-cuanza: 8.7 -> 2.0 ms a pivot, ahead of HiGHS's 2.3; ex10 1.2 ms (HiGHS 2.4).
- **Path cuts** (`cutgen.hpp`): HiGHS's path aggregation separator with its transformed LP (variable-bound substitution, row slacks) and cut generation (lifted knapsack, mixed-binary and mixed-integer covers, c-MIR with scale and complementation search, integral postprocessing). Root bounds: mc11 980 -> 10308, p200x1188c 7367 -> 12214 (HiGHS 11640), sp150x300d 56 -> 67. Validity tests by enumeration, and with an LP per integer assignment.
- **Root LP:** wide LPs race the dual first (5 x rows pivots, 3 % of the limit), then the primal policy: AF_N50_M2_R4 13.6 -> 2.6 s, AF_N100_M10_R9 6.3 -> 0.19 s.
- **Root dive** within 5 % of the limit (it took 25 of 120 s on AF_N50_M2_R4).
- **Bound flips at any size** on primal-infeasible starts (fedmip's LPs; fedlp keeps 3000 for lpfirst). Node LPs had restarted in primal phase 1: binkar10_1 460 k pivots, timtab1 1.66 M.
- **Incumbents checked on the original model after postsolve.** sp150x300d's was 2.4e-6 off a row.
- **Cuts in the tree:** path cuts added, DSE weights carried through appended rows, and cut ageing with a stash (`cut_age_limit`). Neutral across the 240 (25 vs 26 solved), so off by default. The cost is LP row changes: every append or removal rebuilds the model and refactorises with the left-looking LU (mc11: 2.6 ms a pivot with cuts in the LP).

Diagnosed, not yet fixed:
1. **Presolve:** HiGHS without presolve loses 16 of the 47 instances it solves and fedmip does not. Missing in fedmip:
   - aggregation of implied-free columns (neos-1445765: 20.6 k -> 2.1 k columns);
   - probing with substitutions (neos-787933: 63.7 k -> 1.7 k columns; ex9 and ex10 solved in presolve);
   - parallel rows beyond duplicates (neos-3402294-bobin: 586 k -> 33 k rows);
   - dominated columns.
2. **Cut separation at nodes:** HiGHS without it loses 9 of the other 31 (beasleyC3, binkar10_1, mc11, timtab1, ...). This needs cheap row changes in fedlp (in-place append, ageing without rebuild) and a faster factorisation (right-looking Markowitz, as HFactor).
3. **Pivot counts on degenerate LPs** (trento1 23x, qap10 7x HiGHS's). The cost perturbation is chaotic: HiGHS's base (`dual_perturb_mode=1`) and a fixed value per column were both mixed.
4. **Scheduling** (Kramer N = 50/100: 24-25 of 36 against Gurobi's 28): node LPs take 2.6-4x Gurobi's pivots per node; strong branching takes 19 %.

## Round 11 (2026-11-28): Python solve retired, LP correctness

**The Python solve is retired.** `solver.py` is now `MipOptions`,
`MipResult` and a thin `MipSolver` over `_fedmip.solve`, 253 lines instead
of 1,371. Gone:
- `engine` (the strangler switch);
- the Python root and tree;
- `branching.py`;
- `schedule_crash` (Python-only, negative A/B);
- the Python heuristics only the search used: `simple_rounding`,
  `rens_problem`, `rins_problem` and the `feasibility_jump` wrapper.

The component modules stay as the C++ ports' test oracles: presolve,
propagate, lp, cuts, cliques, fix-and-propagate, dives, the pump,
scheduling and reformulate. Tests that compared engines now compare the
solve with enumeration, with itself with every component off, and with
Gurobi.

**Wrong "infeasible" fixed** (`results/mip_bench/analysis_2026-11-27.md`,
blocker 1). neos-3656078-kumeu, satellites2-60-fs and momentum1 were
reported infeasible with Gurobi solutions in hand, and still were before
this round. Gurobi's points are feasible in our parsed models, and
Gurobi finds the presolved models feasible, so neither the MPS reader nor
presolve is at fault. In each case the root LP's dual simplex reached a
numerically lost basis (x_B around 1e12, hundreds of stability
refactorisations) on an unscaled matrix with coefficients from 1 to 1e4-2e5,
and took a "dual ray" from it as a proof. Two fixes in fedlp (`_ext/lp/README.md`):
- **Infeasibility certified on the model's data**, independent of the
  factor. A failed certificate sends the solve to the primal from the slack
  basis, and a second failure returns NUMERICAL.
- **Scaling** (geometric mean, powers of 2, in the `Solver` façade; on in
  fedmip's LPs). kumeu's root LP: 9.2 k pivots, against 38.8 k after a
  false ray.

Now: kumeu and momentum1 get root bounds (-18413.2 and 93,191) and end at
the time limit; satellites2-60-fs's LP does not finish in 60 s.

Two more defects the 240-instance run exposed, both fixed:
- **Strong branching installed crossing bounds.** When the LP value lay
  outside a node domain that propagation had tightened, (lb, floor v) or
  (ceil v, ub) crossed and fedlp threw. That killed 5 solves
  (hypothyroid-k1, rocI-4-11, ...) once scaled LPs took them down that
  path. Such a child is now counted as empty.
- **A root-LP timeout dropped the Feasibility Jump incumbent.** The solve
  returned "time_limit" without x, the defect the analysis document
  mentions, still present in the C++ solve. It now keeps it: 127 -> 140
  instances with an incumbent.

And one design gap: **a single cut-loop re-solve was not bounded** by the
loop's time share. A stalling dual, then the primal from the slack basis
after an uncertified ray, took 60 s of 60 on fiball, graphdraw-domain,
lectsched-5-obj and nine others. A re-solve now gets the loop's budget;
when it fails, that round's cuts come out and the previous LP and basis
are restored (`cut_rounds_reverted`).

**MIPLIB 2017, all 240 instances** (`results/mip_bench/miplib240_v2.jsonl`,
analysed in `results/mip_bench/analysis_2026-11-28.md`; 60 s, one thread):

| Solver | Solved | With an incumbent | Shifted geomean |
|---|---:|---:|---:|
| FedMIP | 21 | 147 | 51.5 s |
| HiGHS | 66 | 194 | 38.8 s |
| Gurobi | 109 | 222 | 20.9 s |

The previous analysis had FedMIP at 18 and 144. Scaling against no
scaling: 21 / 147 against 20 / 146, so it stays on.

**Next** (the analysis's plan): the root LP (63 runs past 50 s in it), primal
improvement heuristics (median incumbent 3.9 % above Gurobi's), tree
throughput (strong branching is 19 % of the time), flow-cover and
implied-bound cuts.

## Round 10 (2026-11-28): node LPs without refactorising

Plan item "fedlp: restore a basis without refactorising" is done, but
profiling showed the restore was the smaller half of the cost. In the C++
solve, gen-ip054 made ~10 k basis restores in 370 k nodes. Its 34 % of
cycles in `DenseInverse::factorize` came from the confirming
refactorisation every solve ended with: one per node LP. Both now go
through the factor fedlp already holds (`_ext/lp/README.md`):
- **`warm_max_updates`** (50): `set_basis` reaches a basis k columns away
  by k FTRANs and factor updates. On its own it did not change speed,
  because the solve after it refactorised anyway.
- **`residual_tol`** (1e-11): the solve ends on the updated factor when
  x_B and y recomputed from it have small residuals, else it refactorises.
  The factor then lives until its interval.
- **The root keeps fresh factors** (`residual_tol` = 0 until
  `branch_and_bound`, in both engines). An LP point carrying the updated
  factor's rounding changed nursesched-sprint02's round-2 cuts into an LP
  that stalled the dual (root cuts 20 s -> 119 s). GMI also takes its
  tableau rows from a fresh factor (`refresh_factor`, both engines).
- Both engines quantize list scheduling's LP mean start to a 1e-9 grid
  (`scheduling._grid`). Rounding-level differences in x had split ties
  differently in numpy's and the C++ summation.

Node throughput in 20 s: gen-ip054 408 k -> 561 k nodes, neos5 64 k ->
86 k, mas76 +8 %, lotsize 2x. Bench v17, new defaults against
`lp_options={'warm_max_updates': 0, 'residual_tol': 0}` in the same run:

| Set (limit) | Solved, new / old | Shifted geomean time, new / old | Mean gap, new / old |
|---|---|---|---|
| MIPLIB general (60 s), `general_v12` | 3/24 / 3/24 | 53.9 s / 54.7 s | 0.269 / 0.275 |
| Kramer N = 50 + MIPLIB sched / pack (120 s), `k50_mip_v17` | 14/28 / 14/28 | 21.8 s / 21.9 s | 0.242 / 0.275 |
| Kramer N = 100 (120 s), `k100_v11` | 10/18 / 10/18 | 42.9 s / 42.9 s | 1.02e-3 / 1.04e-3 |
| Kramer N = 20 (60 s), `k20_v16` | 18/18 / 18/18 | 0.35 s / 0.35 s | 0 / 0 |

- **Better:** csched008 gets an incumbent (186, gap 0.081; none before).
  Smaller gaps on gen-ip054, neos-911970, neos17, 50v-10, bppc4-08 and
  glass4.
- **Worse:** timtab1 and mad end with slightly worse incumbents.
- **Unchanged:** Kramer, whose time is in the root.

Next, in order of measured value (replacing round 9's list):
1. Retire the Python engine's code paths (round 9's item 2).
2. Cuts in the tree with local validity and ageing (round 9's item 3).
3. Probing and cliques sharing presolve's trail (round 9's item 4).
4. On gen-ip054 the profile is now flat: dual pivots 13 %, propagation
   12 %, phase 1 8 %. Phase 1 at nodes (a primal start after the dual)
   is the next LP item to look at.

## Status (2026-11-28, round 9): steps 1-6 done

**The whole solve is C++** (`_ext/mip/solver.hpp`, `_fedmip.solve`), the
default (`MipOptions.engine = "auto"` = `"cpp"`). Python converts the
problem and the options, prints the log and builds the `MipResult`.
The other engines stay selectable (strangler pattern):
- `engine="tree"`: Python's root with the C++ tree search, which was round 8's default.
- `engine="python"`: everything in Python, the reference.

| Step | C++ | Mirrors | Checked by |
|---|---|---|---|
| 1 search core (+ start-time branching, ported now) | `search.hpp`, `branching.hpp` | `solver.py` `_branch_and_bound_py`, `branching.py` | node and time-branch counts equal to Python's (`test_time_branching_keeps_the_optimum`, both engines) |
| 2 separators, pool, cut loop, cuts in the tree | `cuts.hpp` (GMI, cover, c-MIR + variable bounds, zero-half, implied integers, `CutPool`), `cliques.hpp`, the loop and `_CutProgress` in `solver.hpp` | `cuts.py`, `cliques.py`, `_root_cuts` | the same cuts in the same order as Python (GMI with ranks through rounds, on network LPs too; cover; cliques; pool), validity by enumeration (`test_mip_cpp_components.py`) |
| 3 heuristics | `heuristics.hpp` (fix-and-propagate with backjumping, root dives, feasibility pump, RENS / RINS bounds), `scheduling.hpp` (TI and AF list scheduling), RENS / RINS / restarts as recursive `MipSolver` solves | `heuristics.py`, `scheduling.py` | the same points as Python's fix-and-propagate and dives, the same schedules (random TI, Kramer AF / TI) |
| 4 presolve, postsolve | `presolve.hpp` | `presolve.py` | the same reductions, statistics, reduced model and postsolve stack on random problems and on all 34 MIPLIB bench instances |
| 5 reformulation, MPS reader | `reformulate.hpp`, `lp_relaxation.hpp` (the LP built as `lp.py` builds it, network form included), `mps.hpp` | `reformulate.py`, `lp.py`, `mps.py` | the same blocks and network form; the same LP objective and point, bit for bit; the same problem from all 240 MIPLIB 2017 benchmark files |
| 6 Python as a wrapper | `_fedmip.solve`, `MipSolver._solve_cpp` | `MipSolver.solve` | the Gurobi-checked suite in every option variant and all three engines |

Design points:
- **One LP from root to tree.** The root's `LpRelaxation` (`lp_relaxation.hpp`) is shared with `TreeSearch`. Nothing is exported or rebuilt. The tree counts only its own pivots.
- **Ports, not rewrites.** Every C++ function names its Python reference and keeps its rules, thresholds, option names, statistics keys and log lines. The engines take the same path on small problems: same cut rounds, cuts added, heuristic hits and tree size (`test_cpp_solve_takes_the_python_path`).
- **Deliberate deviations, applied to both engines so they stay equal:**
  - Time branching compares spread, theta and the mass share with a 1e-9 tolerance: ties break by job order, not by summation order.
  - List scheduling's cost slope is the closed-form least-squares one (`scheduling._slope`), exact on integral costs. `np.polyfit`'s last bit split Smith-ratio ties.
  - The tree installs touched bounds in column order (`Propagator::drain_touched` sorts them), as a vector install does.
- **Ties kept in C++ order.** c-MIR's aggregation and clique cuts break ties by column or literal, where Python iterates a set. Their tests check validity and counts, not exact cuts.
- **The pump's random flips** use `std::mt19937_64`, not numpy's generator.
- **Cuts in the tree** (`tree_cut_frequency`, C++ only, off by default):
  - Only globally valid separators run: cover, clique, zero-half and c-MIR over the root domain.
  - They share the root's pool, so a cut enters the LP once, and the node LP is re-solved with them.
  - fedlp still appends rows by rebuilding the model, since its logicals are the first m columns and an in-place append would renumber every structural. So appends are rare, at most `tree_cut_max_rows` in all.
  - A node basis saved before an append gets the new rows' logicals basic, with DSE weight 1 (`LpRelaxation::set_state`).
  - Cuts are not aged out of the LP: a removal would renumber the rows every stored basis refers to.
- **The plug-in surface.** `MipOptions.heuristic_callback`, every `callback_frequency` nodes in every engine, gets the node LP point and domain and may return a point to try. Python exceptions in any callback unwind the solve and reach the caller. Ctrl-C is polled.
- **Python-only:** `schedule_crash`, the primal crash from a schedule (off by default, negative A/B). With it, `engine="auto"` runs `"tree"` and `engine="cpp"` raises.

One-off costs, C++ against Python:

| | Python | C++ |
|---|---|---|
| MPS read, TI_N50_M2_R0 (gzip and names included) | 3.1 s | 0.8 s |
| MPS read, square47 | 23.7 s | 8.5 s |
| presolve, gfd-schedulen180f7d50m30k18 | 21.4 s | 0.45 s |
| presolve, lectsched-5-obj | 1.0 s | 0.05 s |

Benches (round 9: v15 labels). Every run pits the full C++ solve
(`fedmip`) against round 8's Python root plus C++ tree
(`fedmip[engine='tree']`) in the same run, on six pinned cores, so both
share one machine load:

| Set (limit) | Solved, C++ | Solved, tree | Shifted geomean time, C++ | Shifted geomean time, tree | Mean gap, C++ | Mean gap, tree |
|---|---|---|---|---|---|---|
| Kramer N = 20 (60 s), `k20_v14` | 18/18 | 18/18 | 0.35 s | 0.74 s | 0 | 3.1e-6 |
| Kramer N = 50 + MIPLIB sched / pack (120 s), `k50_mip_v15` | 14/28 | 14/28 | 21.7 s | 26.1 s | 0.275 | 0.294 |
| Kramer N = 100 (120 s), `k100_v9` | 10/18 | 10/18 | 41.4 s | 53.1 s | 1.04e-3 | 1.22e-3 |
| MIPLIB general (60 s), `general_v10` | 3/24 | 3/24 | 54.3 s | 55.3 s | 0.274 | 0.300 |

Where the time goes now that the root is C++: on Kramer it is the MPS
read, presolve and the root phases (TI_N50_M2_R9 9 s → 4 s, TI_N50_M5_R4
33 s → 21 s). New incumbents:
- nursesched-sprint02: 101, where the Python root found none;
- timtab1: 1.14e6, where the Python root found none;
- glass4: gap 0.58 against 0.74.

Worse: lotsize, mik-250-20-75-4 and sp150x300d end with somewhat larger gaps (root tie-breaks and timing).

Cuts in the tree (`fedmip[tree_cut_frequency=10]`, general): mixed, so off by default.
- Better: 50v-10, binkar10_1, neos-911970, pg5_34.
- Worse: sp150x300d, gen-ip054, mad, glass4 against the C++ default.

**Next, in order of measured value:**
1. *fedlp: restore a basis without refactorising.* Done in round 10 (above).
2. Retire the Python engine's code paths once the benches have shown no
   regression for a while: `solver.py`'s root, `branching.py` and the
   Python separators become references in the tests only. Keep the Python
   propagator, presolve and cuts as test oracles.
3. Cuts in the tree with local validity (GMI from node LPs) and ageing.
   These need fedlp rows that can be appended and removed without
   renumbering, or bases mapped across removals.
4. Probing and clique extraction sharing one trail with presolve (the
   plan's step 4 note); the presolve's probing has its own propagator today.

## Round 8 (2026-11-27): the tree search

**Step 1 is done**: the tree search is C++ (`_ext/mip/search.hpp`,
`_fedmip.TreeSearch`), the default (`MipOptions.engine = "auto"`); the
Python loop stays as the reference (`engine="python"`) and is what
`time_branching=True` still uses (not ported).

| Component | File | Mirrors |
|---|---|---|
| fedlp façade without Python (`fedlp::Solver`, `ModelData` export / rebuild, `set_option` by name) | `_ext/lp/solver.hpp` | `_fedlp.Solver` (now a thin numpy wrapper over it) |
| `MipModel`: CSR, bounds, feasibility (`MipProblem.is_feasible`), locks | `_ext/mip/model.hpp` | `problem.py` |
| `LpRelaxation`: problem column ids, free-column split, bounds installed only when changed, compact bases (statuses + basic DSE weights), reduced costs | `_ext/mip/lp_relaxation.hpp` | `lp.py` (the parts the tree uses) |
| `Pseudocosts`, `select_branch` (reliability, strong branching, lookahead) | `_ext/mip/branching.hpp` | `branching.py` |
| simple rounding, guided dive, continuous completion; `sync_lp` | `_ext/mip/heuristics.hpp` | `heuristics.py` |
| `TreeSearch`: best-bound queue with plunging, path segments, domains on the trail, reduced-cost fixing (root and node), restarts, conflicts, LP-failure splits, stats/timers, callbacks | `_ext/mip/search.hpp` | `solver.py` `_branch_and_bound_py` |
| zero-half separator (GF(2) on 64-bit words) | `_ext/mip/cuts.hpp` | `cuts.zerohalf_cuts` (step 2, first separator) |

Design points:
- The search owns a second fedlp instance, rebuilt from the root LP's
  `export_model()` (cuts included) with the root basis and DSE weights: no
  object crosses the two extension modules, and `FEDLP_DIR` variants load
  both from one build (`mip/_native.py`).
- A node is a path segment (its bounds) with a shared pointer to its
  parent's; activation undoes the propagator's trail to the deepest shared
  segment and applies the rest, and the LP takes only the columns the trail
  touched (`Propagator::drain_touched`). Rare events that reset the
  propagator (reduced-cost fixing at an incumbent, a dive after one) mark
  the trail's base invalid and the next activation rebuilds from the root.
- Node reduced-cost fixing (new, `node_rc_fixing`, off by default): the
  bounds a node LP's reduced costs imply under the cutoff form a segment
  both children share (applied once on the trail). They are marked
  derived: conflict analysis uses decisions only, so nogoods stay globally
  valid. A/B (`general_v9`, `k50_v14`): mixed - mas76 optimal in 36 s
  against 56 s, mik-250-20-75-4 gap 1.1e-3 against 6.0e-3, pg5_34 better;
  gen-ip002, gen-ip054, mas74 worse; Kramer neutral.
- Sub-MIPs (RENS, RINS) inherit `engine`.
- Python callbacks (RINS, list scheduling, the progress log) run with the
  GIL taken inside the callback; solutions they find go through
  `try_solution`; an exception in one unwinds the search and reaches the
  caller; Ctrl-C is polled every 0.25 s.

Benches (v13, C++ search; HiGHS / Gurobi rows from v12): MIPLIB general
3/24 (v12: 2/24; mas76 now solved), Kramer N = 50 + MIPLIB 14/28 as before
(Kramer is LP-bound: the search changes nothing there). The v13 Kramer
times read ~25 % slower than v12 also on 0-node instances, where the search
never runs; an idle A/B of the old and new `_fedlp` builds gave identical
times (TI_N50_M10_R9 1.6-1.7 s, TI_N50_M5_R9 2.5 s both), so that was
machine load during the run, not the binding refactor.

Zero-half in C++ (`cuts.hpp`, an exact port: `test_zerohalf_native_matches_python`
checks the same cuts in the same order): TI_N50_M5_R4 6.09 -> 0.50 s,
TI_N50_M2_R4 5.77 -> 0.53 s, AF_N50_M2_R4 1.54 -> 0.16 s per root; the
time-budgeted cut loop spends the savings on more rounds.

Measured (60 s, MIPLIB general, one thread; nodes in the tree):

| Instance | Python search | C++ search |
|---|---|---|
| gen-ip054 | 43,929 | 1,145,152 |
| gen-ip002 | 43,238 | 599,739 |
| mas76 | 45,724 (gap 1.6 %) | 650,893 (optimal, 56 s) |
| mas74 | 37,500 | 372,086 |
| neos5 | 35,757 | 164,150 |

perf on gen-ip054 (C++ search): the search's own code (`search`,
`activate`, `apply`, allocation) is ~3 % of the cycles; fedlp is the rest,
and 29 % is `DenseInverse::factorize`: every basis restore refactorises
(non-plunge nodes, twice per strong-branching candidate, after dives). On
lotsize strong branching takes 34 s of 60 at 1,385 nodes for that reason,
and on neos859080 / neos17 / bppc4-08 the node LP is the bound now
(bppc4-08 1.4x the nodes, not the 3x hoped for).

**Next at round 8** (2, 3 done in round 9):
1. *fedlp: restore a basis without refactorising* - keep a clone of the
   factor (`BasisFactor::clone`, `head_` order) with the strong-branching
   and dive snapshots, rebuild x_B, y, d from it (O(nnz)); node bases stay
   status-only (a dense inverse is m^2 doubles). Expected: most of
   branching's time on lotsize-like models, a third of gen-ip054's.
2. Step 2 continued: GMI (tableau rows from `fedlp::Solver::tableau_row`),
   c-MIR, covers, cliques and the pool in C++; then cuts in the tree, which
   needs fedlp to append rows without rebuilding the model (today
   `add_rows` rebuilds it around the basis: O(nnz) per call).
3. Time branching in C++ (the only Python-only tree feature).
4. Steps 3-6 as below.

## Order (each step measurable on its own, the suite as oracle)

1. **Search core** (largest lever on small LPs): node queue, domain
   rebuild on the trail, LP bound install and warm start (bases + DSE
   weights), pseudocost/reliability branching, simple rounding, node-level
   reduced-cost fixing; Python heuristics and separators called back at
   their frequencies. Expected: node overhead 0.5 ms -> < 50 us
   (bppc4-08 ~3x the nodes per second). Risk: callback design; keep the
   Python search as a fallback switch until parity.
2. **Separators and the cut loop**: GMI (tableau rows already come from
   fedlp), zero-half (GF(2) elimination on 64-bit words instead of Python
   ints), c-MIR with aggregation and variable bounds, cover, clique; the
   `_CutProgress` controller; a pool with ageing so cuts can be separated
   in the tree too (step 1 makes that affordable).
3. **Heuristics**: fix-and-propagate with backjumping and dives on the
   trail (already C++ propagation), RENS/RINS as recursive solves of the C++
   search, list scheduling (interval and arc-flow) ported as is.
4. **Presolve and postsolve**: the reductions in `presolve.py` on the C++
   Model, the postsolve stack; probing and clique extraction share the
   Domain.
5. **Reformulation, structure detection, MPS reader**: one-off costs (the
   MPS read is 2.4 s against HiGHS's 1.1 s on TI_N50_M2_R0).
6. **Python as a wrapper**: `solve()` builds the C++ Model from numpy /
   scipy (no copies where pybind11 can view), sets options, runs, returns
   MipResult; `fedhpc.mip.*` modules become thin shims or are retired.

## Rules for the migration

- Strangler pattern: the Python path stays selectable (`engine="python"`)
  until the C++ one matches it on the suite and the benches (k20, k50_mip,
  k100, general), then is removed.
- Determinism: work limits, not wall-clock budgets, inside components
  (zero-half and the schedule search already do this).
- One build: the CMake target `_fedmip` compiles the whole library with
  fedlp's headers; `scripts/profile.py build` keeps the timer / perf /
  native variants.
- Tests port with the code: the enumeration-based validity tests (cuts,
  cliques, propagation, presolve) call the C++ components through the
  module, the Gurobi-checked end-to-end tests stay as they are.

## Round 13 (2026-11-29): right-looking Markowitz LU — negative, off by default

- `LuFT::factor_markowitz` (fedlp option `lu_markowitz`, default false): right-looking
  Markowitz LU (column singletons, row singletons, least (r-1)(c-1) among the shortest
  columns/rows, threshold 0.1), output in LuFT's existing form so FTRAN/BTRAN/FT updates are
  unchanged. Dependent columns are skipped and only they are offered to the basis repair
  (the first version stopped at the first one and handed every unpivoted column over: the
  repair then gave up and a failed factor was used — heap overflow on cvs16r128-89 and
  traininstance6, both killed in the v8 bench).
- v8 (240 @ 60 s, same run, Markowitz on vs off): 26 vs 25 solved, 145 vs 151 with an
  incumbent (2 of the 6 the crashes), faster on 7 / slower on 16 of 23 both solved; Kramer
  24/36 both.
- Cause: U columns with entries large against their diagonal; the FT update's growth check
  (kMaxGrowth 1e4) refuses them — cvs16r128-89: 89 growth failures, 404 refactorisations,
  73 k dual pivots vs 7.5 k left-looking; ns1208400 148 k vs 17 k. Penalising pivots below
  0.01 of the whole column (U part included) fixed ns1208400 (24 k) and made cvs worse (310 k).
- What it did buy: mc11 with tree cuts went from 17-50 nodes to ~60 (factorisation no
  longer dominant: ftran/btran/dual now are).
- Tree cuts (still off by default): `tree_cut_max_rows` now caps cut rows *in the LP*
  (ageing keeps separation going); aged rows leave in batches only at separation nodes;
  stashed rows come back only at separation nodes and only when violated by efficacy 1e-5.
  9 HiGHS-only instances: binkar10_1 and neos-1582420 now solve (28-32 s) with
  freq 1-2/age 10, the rest unchanged or worse (neos5, timtab1, ns1208400 lose throughput).
  Needs per-instance gating before it can be a default.

## Round 14 (2026-11-29): presolve gaps against HiGHS

Presolved sizes on the 16 instances HiGHS loses without presolve showed the gaps:
- **Parallel columns** (`parallel_cols`): identical columns of equal cost and type merged, bounds
  summed; postsolve record kind 1 splits them back, `restrict_` sums them. krka now presolves
  to exactly HiGHS's 10400 x 8450.
- **Round cap** 20 -> 200: doubletons chain over ~50 rounds (physiciansched6-2 17.9k -> 12.0k rows).
- **Probing substitutions** (`probe_substitute`): binaries fixed both ways by a probe; rarely fire.
- **Enumeration** (`enumerate`, port of HiGHS's HPresolveEnumeration): every assignment of pure
  binary rows with <= 8 free binaries, each propagated; bounds implied by all of them tightened,
  equal / complementary row binaries substituted. ex9 presolves to 18 x 12 and solves in 6.7 s
  alone; ex10 needs ~13.6 s of enumeration. Time-capped (`enum_seconds` 10, the solver caps it at
  15 % of its limit) — the cap is non-deterministic under load (in the bench ex9 got an incumbent,
  not the proof).
- **Propagator**: row activities kept incrementally (set_bound / undo), spans fixed at reset() as
  an upper bound, O(1) filter before a row scan, exact recompute before any deduction.
- v9 (parallel cols + probe subs + 200 rounds vs off): 24 vs 26 solved (losses near the limit),
  152 vs 148 incumbents; Kramer 24 vs 25 -> kept.
- v10 (enumeration on vs off, incremental propagator in both): **27 / 153** vs 27 / 150 (v9: 24 /
  152); Kramer 24 / 36 both.
- Still open: bobin (HiGHS 591k -> 33k rows, not probing or enumeration), neos-787933 (HiGHS's
  probing finds implications ours does not), propagation speed (ex10).

## Round 15 (2026-11-29): barrier for scheduling roots

- `lp/ipm.hpp`: Mehrotra predictor-corrector; profile Cholesky (RCM, dense rows last, the dense
  threshold picked by flops); iterative refinement against r_b (the stall at pinf 8e-7 on
  AF_N100_M2_R0 was the refinement test measured against the whole RHS and a 1e-12 x max-diag
  regularisation).
- `Solver::barrier` crossover: fix the columns strict complementarity puts at a bound, simplex on
  the face, restore. Skipped (basis untouched) when it would fix < 50 % of the structurals
  (dual degenerate: neos-1354092 fixed 13 columns, 24 k pivots). Flip-start dual after the
  restore tried: worse (363 k pivots vs 45 k), off.
- Root LPs (alone): AF_N50_M2_R0 27 -> 1.4 s, AF_N100_M5_R0 72 -> 2.2 s, AF_N100_M2_R0 >120 ->
  27 s (crossover's second phase is 25 s of it: the face's degenerate duals price restored columns
  negative; a real primal/dual push crossover is the fix), qap10 60 -> 5 s.
- MIP root: a dual probe (3 x rows pivots, 3 % of the limit) first, then the barrier.
  v11 (no probe) / v12 (probe), barrier always on vs off: MIPLIB 25 vs 27 / 27 vs 29 solved;
  Kramer 24 vs 25 / 24 vs 24 solved, mean gap 5e-4 vs 2.8e-2 / 2.8e-2 vs 5.6e-2.
- Default `root_barrier = 2`: only with a detected scheduling structure (Flow / Interval).

## Round 16 (2026-11-29): tree cuts measured, crossover deadline, cuts across restarts

- Tree cuts at every node (ageing, row cap 1000, adaptive period) vs off: MIPLIB v13 23 vs 28
  solved, Kramer kr_v30 24 vs 25. Stay off.
- Crossover deadline: the barrier's time share bounded the crossover too. Six runs at once
  (bench load), AF_N100_M2_R4: barrier 9.5 s, crossover cut at 27 s with the face unsolved, the
  simplex from there 30-80 s more (one run with no root LP in 120 s). Now the share bounds the
  IPM only, the crossover runs to the deadline: all six roots in ~80 s.
- `restart_keep_cuts` (default on): the root's cut rows join the restart's problem (HiGHS keeps
  its pool). Structure detection drops them (`cut_rows_tail`; presolve keeps row order so they stay
  the last rows): a cut sum x >= 1 reads as an assignment row and list scheduling was lost.
  AF_N50_M2_R4: second restart rooted at 155673 instead of 155524. kr_v31: 25 vs 24 solved, mean gap
  5.3e-4 vs 6.1e-4 (AF_N50_M2_R4 reaches Gurobi's 155925, AF_N50_M2_R0 9.8e-4 -> 3.4e-4,
  TI_N50_M2_R0 solved). MIPLIB v14: 27 vs 28 (tbfp-network, solved at 53-56 s otherwise), 7 vs 3
  better objectives.
- Measured, not the bottleneck: fedlp's child re-solves on AF_N50_M2_R4 average 538 pivots vs
  Gurobi's 641 from the same basis. Gurobi's 134 pivots/node in its tree come from search
  (898 nodes to the proof). `branch_implied` (branch on implied integers, as Gurobi's presolve
  makes them integer) and `time_branching`: no change on AF_N50_M2_R4. Off.
- `FEDMIP_NODE_TRACE=1` prints each node LP's pivots to stderr.

## Round 17 (2026-11-29): rounded RENS, root RINS before RENS

- `rens_rounded` (default on): HiGHS's RENS fixing - open integers rounded least fractional
  first, each propagated, up to a target share (0.6, then x0.6 twice after a quick failure);
  before, every integral LP value was fixed at once (drayage-25-23's sub-MIP infeasible at
  once). MIPLIB v15 (240, 60 s): 25 vs 26 solved, 157 vs 153 feasible, 39 vs 23 better
  objectives. Eager restarts (`restart_min_fixed=0.1`, no tree-node limit): 24 solved, 14 / 14
  better objectives. Off.
- `rins_before_rens` (default on): the root RINS around an incumbent found before RENS runs
  first. After a RENS incumbent, RINS searched a neighbourhood inside RENS's own:
  drayage-100-23 got a RENS 114727, no root RINS, and a tree stuck at the optimal bound
  for 60 s; RINS on the feasibility-jump incumbent gives 110097 and the proof in 7.9 s.
  MIPLIB v16: 24 vs 25 solved (+drayage-100-23, mas76; -air05, nursesched-sprint02,
  h80x6320d), 156 vs 157 feasible, 27 vs 16 better objectives, 14 vs 8 faster.
- Kramer kr_v32 with both: 24 vs 25 solved, shifted geomean 19.9 vs 15.9 s. The rounded
  RENS's lower-target retries ran after list scheduling's incumbent (often optimal) and found
  nothing: AF_N50_M5_R0 9 s a root, before and after the restart. Two gates:
  - no root sub-MIPs once the incumbent closes the gap on the root bound
    (TI_N100_M2_R9: integral root LP, then 7.8 s of RENS);
  - no retries on a schedule with an incumbent (or a restart's cutoff). A restart does not
    re-detect the structure, so it inherits the decision (internal `rens_retry`).
  No retries anywhere with an incumbent (v17) cost MIPLIB 5 vs 13 better objectives; the
  structure gate (v18) vs v16: 23 vs 24 solved (neos-957323, 30 s alone, at the limit under
  load), 6 vs 5 better objectives, 20 vs 3 faster. Kramer kr_v34: 24/36, 15.9 s geomean,
  mean gap 5.6e-4 (v31: 25, 15.9 s, 5.3e-4; TI_N50_M2_R0 solved at 102 s there).

## Round 18 (2026-11-30): HiGHS's Feasibility Jump, clique merging, trivial bound

Lead: 53 MIPLIB runs ended without a root bound. ns1116954 (zero objective, 132k rows):
HiGHS solves it in 1.7 s from a feasibility-jump point before any LP.
- `fj_engine = 1` (default): fj_jump.hpp, the reference Feasibility Jump ported from
  HiGHS's feasibilityjump.hh (MIT): incremental jump values and scores, a good-variable set
  sampled 25 at a time, weights bumped at local minima; HiGHS's driver (start at the bounds or
  incumbent, effort nnz<<10, nnz<<8 since the last improvement), once before the root LP.
  `fj_engine = 0` is the old violated-row sampler. On HiGHS's presolved ns1116954 the port finds
  the point in 0.47 s; HiGHS's own success there is seed luck (2 of 6 seeds, ours 0 of 5 on our
  presolve), not structure.
- Presolve `clique_merge` (default on): HiGHS's runCliqueMerging after probing. Set-packing rows
  are extended by literals adjacent to all members in the clique table of all rows (start from
  the member in the fewest cliques, greedy pairwise filter). On partitioning rows the extensions
  are fixed inactive instead. Packing rows inside another one are dropped. ns1116954: 6570 rows
  dropped, 65010 entries lifted (HiGHS: 5875 rows, 11048 entries). Caps: start-literal
  neighbourhood 20000 entries, 200 candidates, `clique_seconds` 2 s (uncapped, ns1760995's
  506k rows were killed at the harness limit).
- Trivial bound: offset + sum of min(c l, c u) over the root domain. It is reported when the
  root LP does not finish, and with an incumbent on it the solve ends before the LP. The incumbent
  must be a point: in a sub-MIP inc_obj_ is the cutoff (an early "optimal" there expanded an
  empty vector and segfaulted test_mip_search's mixed seed 9).
- `FEDMIP_DUMP_PRESOLVED=path` writes the presolved model as MPS (mps.hpp write_mps).
- MIPLIB v19 (240, 60 s): 26 solved / 168 feasible vs v18 23 / 156 (40 vs 28 better
  objectives). fj_engine=0: 25 / 160 (34 vs 17 for the new FJ). clique_merge off: 26 / 168
  (19 vs 13). Kramer kr_v35: 24/36, 15.7 s geomean, gap 5.5e-4 (unchanged; FJ does not run on
  schedules).

## Round 19 (2026-11-30): fedlp's dual on large LPs

uccase12's root LP (88.6 k rows): HiGHS 32 k pivots in 0.8 s; fedlp 74 k pivots and not
done in 60 s (~800 us a pivot). A profile driver (FEDLP_PROFILE, stats t_d*) showed:
- the DSE weights were reset to 1 on every pivot above `dse_exact_max_rows` (20 000):
  exact_dse_weights() returns false there, and the init guard (`!dse_exact_`) ran again at the
  next pivot. That cost two O(m) fills a pivot and gave no steepest edge at all. Now
  `dse_approx_` marks unit weights set for this basis (cleared wherever dse_exact_ is).
  uccase12's LP: 31.7 k pivots, 3.8 s.
- O(m) work in the hyper-sparse paths: btran_inplace filled its work vector and copied it
  whole, and row() filled rowbuf_. These now go by pattern, with zero-invariant buffers (bz_,
  rowbuf_pat_). ftran_pattern's copy of x by nzf_ alone was reverted: callers hand it vectors
  with entries outside the pattern given (tau_ copied whole from a dense rho_, passed rnz_), and
  dropping them sent n3div36's bound-flipping dual from 141 pivots to 35 k without an optimum
  (MIPLIB v20 ran with it; test_miplib_root_lp_pivot_count now guards it). apply_Lt_sparse pushed an eta once per
  entry reaching it (now marked, once). The dense solve_U skips the division for zeros.
- uccase12's LP: 4.8 s after the revert. Left: refactorisation and FTRAN (HiGHS: 0.8 s in all).
- Dual pivot counts far above HiGHS's, unchanged since before this round (old code, BFRT on or
  off): neos-933966 >150 k vs 13.9 k, comp07-2idx >60 k vs 3.2 k, qap10 >100 k vs 34 k.
- MIPLIB v20: 27 solved / 170 feasible vs v19 26 / 168 (+uccase12 at 10.6 s, +neos-1171448),
  33 vs 22 better objectives, 17 vs 8 faster. Kramer kr_v36: 25/36, 15.6 s geomean.
- MIPLIB v21 (after the revert): 28 solved / 171 feasible (v20 27 / 170). Kramer kr_v37: 25/36, 15.8 s.
- `root_dual_perturb_mode` (default -1, off): HiGHS's perturbation size at the root only.
  Root LPs with it: comp07-2idx 50 k -> 4.1 k pivots, mzzv11 2.5 -> 1.0 s, the rest unchanged.
  MIPLIB v22: 25 vs 28 solved (-neos-3083819-nubu, h80x6320d, neos-1582420, piperout-27,
  +neos-1171448), Kramer kr_v38 25/36 at 15.0 s. Off.
- The profile driver must not be built with -march=native: FMA changes the rounding and these
  LPs' pivot paths with it (neos-933966: 21 k pivots with it, 150 k without, as in the
  extension). FEDMIP_DUMP_PRESOLVED now writes the propagated root domain.

## Round 20 (2026-11-30): root bound vs HiGHS, lurking bounds, root recut

HiGHS-only MIPLIB instances are mostly tree-bound with weaker root bounds here: after cuts
neos17 0.109 vs 0.145, mik-250-20-75-4 -53810 vs -53427, nu25-pr12 53541 vs 53767,
drayage-25-23 100122 vs 101283. neos17: HiGHS fixes 16 % of its columns by reduced cost with
the optimum as cutoff and restarts (349 nodes); here the same optimum at 2.1 s fixes almost
nothing (the last root LP leaves 206 of 300 binaries basic) and 56 k nodes follow.
- `lurking_bounds` (on): HiGHS's addRootRedcost, every root LP's reduced costs kept per binary
  (max over the LPs of z + |d_j|), applied at the root and in the tree's rc_fix.
- `root_recut` (on, not on schedules): after the root heuristics fixed columns, the LP over the
  smaller domain and another cut loop.
- MIPLIB v23: 29 solved vs 27 with both off (v21 28), 17 vs 10 faster. Kramer kr_v39 (recut on
  schedules too) 24/36 at 16.4 s (TI_N100_M10_R0 30 -> 57 s); gated kr_v40 24/36 at 16.0 s,
  mean gap 5.0e-4 (v37 25 at 15.8 s, 5.6e-4; TI_N50_M2_R0 at 108 s of 120 there).
- Neither moves neos17: its gap is the separation itself (0.117 vs 0.109 before any incumbent).
- `gomory_min_frac` (option, default 0.01): HiGHS's 1e-3 gives neos17's root Gomory cuts at all
  (its fractional values sit at 0.002) and moves binkar10_1's root to 6700.66 (HiGHS 6700.83),
  but MIPLIB v24 lost one (28 vs 29, 22 vs 25 better objectives); Kramer kr_v41 24/36. Kept 0.01.
- Not done yet: fedlp has no objective limit. Node and strong-branching LPs run to optimality and
  are pruned after (search.hpp obj >= cutoff()); HiGHS's dual stops once its objective passes
  the cutoff (confirmed on the unperturbed costs).

## Round 21 (2026-12-01): objective limit in node LPs

fedlp had no objective limit: node LPs ran to optimality and were pruned after.
- fedlp `objective_limit` / Status::ObjectiveLimit: when the dual's (perturbed) objective passes
  it, a bound with the true costs - c'x + sum_j [min over the model bounds of d_j t - d_j x_j],
  d the maintained reduced costs less the perturbation - is checked (every 8 dual pivots and at
  the start); past the limit the solve stops. Valid whatever the perturbation or dual feasibility.
- LpRelaxation::set_objective_limit / LP_CUTOFF; `node_objective_limit` (on) sets the cutoff
  around each node LP only (dives and heuristics solve to optimality). Stat lp_cutoffs.
- 30 s each: neos17 45 k vs 37 k nodes (bound 0.1465 vs 0.1454), binkar10_1 30.8 k vs 27.5 k,
  mik-250-20-75-4 144 k vs 142 k nodes.
- MIPLIB v25: 29 solved / 170 feasible vs v24 28 / 171 (+pk1), 8 vs 2 faster, 33 vs 30 better
  objectives. Kramer kr_v42 25/36, 15.8 s.
- Next: strong branching's child LPs with the limit too.
- scripts/mip_compare.py: solved / feasible / geomean per solver, and each variant against the
  newest fedmip_vNN of a results file.
- Strong branching's children solve under the cutoff as objective limit too (branching.hpp:
  LP_CUTOFF marks the child empty, its gain at least cutoff - obj for the pseudocosts). MIPLIB
  v26: 29 vs 29 solved (+nw04, -h80x6320d), 26 vs 18 better objectives; Kramer kr_v43 25/36,
  mean gap 5.0e-4 vs 5.6e-4.

## Round 22 (2026-12-01): proof first on schedules

Arc-flow reductions (normal patterns, the compressed graph, R1-R3) live in formulations.py /
_graph.cpp at model build; the Kramer AF MPS already carries the normal-pattern graph. lpfirst's
job aggregation does not apply: no two Kramer jobs have the same arcs and costs (checked on the
AF MPS). Cheaper strong branching (3 candidates, reliability 2, budget 0.1, 25-50 pivot caps)
only weakened AF_N50_M2_R4's bound.
- `sched_proof_gap` (0.01): on a detected schedule whose incumbent is within 1 % of the root
  bound, the root dive and RENS are skipped for the restart and the tree (lpfirst's quick
  proof). AF_N50_M2_R4 alone: optimal at 118.5 s (was 155925 / 155889 at 120 s; the dive and
  RENS took 17 s). Kramer kr_v44: 25/36, 15.4 s vs 15.9 s (TI_N50_M2_R0 95 vs 112 s); MIPLIB
  v27 29 / 170, unchanged.
- Tried: carrying the gate into restarts (a schedule hint, the parent's cutoff as incumbent):
  AF_N50_M2_R4 lost its proof (155959 / 155795 at 120 s) - the restart's dive and RINS find the
  improvements there. Top-level root only.
- `sched_dual_perturb_mode` (1): on a detected schedule every LP perturbs with HiGHS's size
  (fedlp mode 1; restarts inherit it by an internal sched_hint). AF_N100_M5_R0's node LPs stalled
  7-23 k dual pivots after one bound change; mode 1 there: 57 vs 28 nodes in 60 s. Everywhere
  (MIPLIB v28) it lost 26 vs 29; schedules only: Kramer kr_v46 25/36 at 14.7 s vs 15.4 s, MIPLIB
  v29 28 vs 29 (nw04, not a schedule: noise).

## Round 23 (2026-12-01): presolve against HiGHS and Gurobi, LU update

scripts/presolve_compare.py (rows / cols / nnz after each presolve) on 199 MIPLIB instances:
fedmip kept 3.05 M columns, HiGHS 2.78 M, Gurobi 2.67 M (HiGHS ahead on 125, behind on 3).
scripts/highs_rule_ablation.py switches HiGHS's rules off one at a time to name what removes them.
- LuFT::update: the column order kept a position index and tombstones (no find / erase of
  ord_, an O(m) memmove a pivot), and the Forrest-Tomlin elimination goes over the row's
  nonzeros by a min-heap of positions (not every later position). ftran_inplace(x) moves only
  the pattern into ftmp_ when the pattern is x's whole support. uccase12's root LP: same 31722
  pivots, 17-20 % faster; Kramer AF roots ~3 %.
- `dominated_cols`: a binary whose >= rows a kept binary covers (a_ik >= a_ij, x_k = 1 alone
  satisfies each, raising x_k hurts no row) at no greater cost goes to 0. fast0507 62173 ->
  26812 columns (HiGHS 26113, Gurobi 22711).
- `dominated_general`: Gamrath et al.'s dominated columns (HiGHS HPresolveDominatedCols, the
  fixing part): any types and senses, negated columns too, the dominating end infinite or
  implied. neos-2987310-joes 24867 -> 6075 (its z = x + y rows become doubletons; HiGHS 6075),
  nw04 82977 -> 46190 (HiGHS 46189). 1 s, up to 3 s while it fixes >= 1 % of the columns.
- `dual_fix_probing`: HiGHS's dual-fixing probing (in a probe branch, columns whose locks the
  branch makes redundant go to their cost's bound; zero-cost ones keep one direction). 0.25 s
  (Kramer paid ~1 s a model for nothing at 1 s). neos-787933 63708 -> 1374 (HiGHS 1691).
- Probing substitution of any column fixed under both values of a binary (a = va + (vb - va)
  x_j). neos-1445765 20587 -> 2135 (HiGHS 2133).
- Aggregator as HiGHS's: integer columns when the substitution is integral, any column length
  under a fill-in of 10 (HiGHS's count), rows up to 1000, implied free from any row; 2 s in all.
  sing326 53255 -> 47719 (HiGHS 47734).
- probe_budget 2e6 -> 2e8 (30n20b8: 59 binaries probed -> 7971, 8033 -> 4792 columns; HiGHS
  4733), growing with each probe that reduces; presolve's `max_seconds` (the solver: 10 % of its
  limit) stops new rounds and probing.
- MIPLIB-wide (215 instances, before the time caps): 4.31 M -> 4.02 M columns.
- Benches (no side load: v30 / kr_v47 ran beside presolve sweeps and were discarded):
  MIPLIB v32 29 solved / 171 feasible vs v29 28 / 170 (+neos-787933, nw04, -piperout-08),
  52 vs 38 better objectives, but slower where both solve (2 vs 11): presolve's cost.
  Kramer kr_v49 25/36, 16.1 s vs v46 14.7 s (kr_v48 at the looser budgets: 24/36, 17.8 s).
- Not yet: HiGHS's predictive bound analysis (domination), the aggregator one substitution at a
  time (chained ones take a round each here), Gurobi's own reductions (cryptanalysiskb128*).
- Build flags: the extension builds -O3 -DNDEBUG -flto=auto (Release + pybind11), generic x86-64.
  A local -march=x86-64-v3 build (SKBUILD_CMAKE_ARGS): MIPLIB v33 29 vs 29 solved, 10 vs 5 faster,
  50 vs 51 better objectives; Kramer kr_v50 24/36 at 16.3 s vs 25 at 16.1 s. Not worth a
  non-portable wheel: defaults kept.
- scripts/root_bound_compare.py on the 41 instances HiGHS solves and fedmip does not (v32):
  root gap to the optimum (node limit 1; fedmip restarts off, HiGHS's root restarts on) is
  larger here on 24, similar on 12, smaller on none (5 no fedmip bound). HiGHS closes 8 at the
  root (comp07-2idx, neos-860300, neos-3216931-puriri, piperout-08, physiciansched6-2,
  neos-4413714-turia, hypothyroid-k1, drayage-25-23). The root (cuts, root restarts) is the lever.

## Round 24 (2026-12-01): why comp07-2idx's root stays at 0 (HiGHS proves 6 there)

- FEDMIP_CUT_TRACE=1 prints each cut round's LP re-solve (status, pivots, time);
  FEDMIP_DUMP_CUTLP=path writes the LP of a failed re-solve (presolved model + cut rows, root
  domain) as MPS. Every cut round there was reverted: the re-solve ran out of the round budget.
- The LP itself: its round-3 cut LP (17143 rows) takes 38604 dual pivots cold (20 s; 186 of 353
  refactorisations for stability) where HiGHS takes 3578 (0.8 s). bfrt off: 5218 (1.4 s);
  dual_perturb_mode=1 (HiGHS's perturbation size): 4453 (1.2 s, no stability refactors). Our
  dual stalls on these degenerate LPs with the default perturbation; pivot_tol and perturb=0
  change nothing.
- Root-only mode 1 gets one more round (4, 153 cuts) and stalls in the next; a warm re-solve
  capped at 3x the root LP's pivots and then a cold one (`cut_resolve_cold`, LpRelaxation::
  invalidate_basis) never fired there - the round's time was gone first. Off.
- Skipping BFRT flips at zero-step breakpoints: worse (the re-solve's objective ran to 980). Reverted.
- Next: the dual's degeneracy handling itself (HiGHS's perturbation is per column at the dual's
  start incl. basics, and it cleans up with the primal); measure on the dumped LPs.

## Round 25 (2026-12-01): HiGHS's perturbation and a stall switch in fedlp (off)

- fedlp `dual_perturb_mode=2` mirrors HEkk::initialiseCost (basics too, sign by bound type,
  a fixed hashed random per column, a shift correcting wrong-signed nonbasic duals). Alone it
  fixes comp07-2idx's cut LP but breaks mzzv11.
- Stall detection: objective up < 1e-6 relative over max(2000, m/4) pivots -> Status::Stalled;
  solve() restarts once cold (crash) under `dual_stall_mode`. comp07_r3 4.5 s, neos-933966
  root 6.4 s, the rest unchanged.
- In every LP it lost (v34, but that run and kr_v51 were contaminated by other processes on
  the machine: load 17-27; disregard). Root only (`root_dual_stall_mode=2`), clean v35 vs v32:
  30 vs 29 solved (piperout-08), 168 vs 171 feasible, objectives 12 better vs 20 worse; kr_v52
  = kr_v49 (25/36, 16.1 s). A/B at 60 s: csched008 and neos-4413714-turia are path noise,
  comp07-2idx (21 vs 11) and fastxgemm-n2r6s0t2 (872 vs 527) worse with it. Default -1.

## Round 26 (2026-12-01): HiGHS's restart threshold

- neos-860300: HiGHS's cuts and RINS reach 3050 / 3201 at the root, then 8 restarts (it restarts
  at 2.5 % inactive integers at the root's end, any on the first; HighsMipSolverData::
  evaluateRootNode). Here one restart on 134 of 1224 fixed, 60 s at 3267 / 2987.
- `restart_min_fixed` 0.3 -> 0.025; `sched_restart_min_fixed` 0.3 (detected schedules).
  Variants on v35: 0.1 28 solved / 31 vs 12 better objectives, 0.025 29 / 28 vs 16; Kramer
  0.025 25/36 at 16.7 s vs 16.1. Confirmed v36: 30 solved (neos-860300 in, air05 out), 173 vs
  168 feasible, 27 vs 16 better objectives; kr_v53 25/36 at 15.9 s.
- Next: HiGHS rc-fixes with the lurking bounds inside each separation round and re-solves the
  LP over the propagated domain (HighsSeparation::separationRound); ours does it only after
  the root heuristics (root_recut).

## Round 27 (2026-12-02): probing to a fixpoint; HiGHS's root on neos-860300 traced

- A HiGHS build with per-separator switches (HSEP_OFF=tableau,path,modk,clique,impl,sched) and
  traces (HSEP_TRACE, HCUT_TRACE) in the scratchpad. neos-860300's root 2092 -> 3051 with no
  heuristics: implied bounds off 2325, cliques off 2682, tableau off 2773, path/modk nothing.
  The implied-bound step's probing fixed 3 binaries first (LP 2092 -> 2210, no cut); then 4
  cuts take it 2262 -> 2662: a 90-literal clique and long +-1 rows.
- Our probe() propagated 20 rounds per branch; x_8 = 1 there reaches an infeasible row in 21.
  `probe_rounds` (1000) and `probe_max_calls` (4, again only after a call fixed columns -
  repeating after tightenings/substitutions lost radiationm18-12-05 and icir97_tension their
  incumbents, v37): 16 vs 8 fixed, root LP 2122 -> 2211 (HiGHS's 2210), after cuts 2292 -> 2442.
- v38 vs v36: 30 = 30 solved, 172 vs 173 feasible, 20 vs 14 better objectives; kr_v55 26 vs 25.
- `root_cut_rc_fixing` (on): rc fixing with the lurking bounds after each root cut round, the
  LP re-solved over the domain (HighsSeparation::separationRound). Inert so far: incumbents
  come after the cut loop here.
- FEDMIP_CUT_ORIGINS=1: each root round's cuts by origin (selected/generated, length, best
  efficacy). neos-860300: our clique cuts ~55 literals vs HiGHS's 90-109; a wider maximality
  extension (500) did not help (2441 -> 2389).

## Round 28 (2026-12-02): fewer, orthogonal root cuts; root cut aging

- Root bound at 60 s with no heuristics, 200 vs 20 cuts a round (HiGHS in parentheses):
  beasleyC3 ... -> 733 (729), mc11 -> 11359 (11443), h80x6320d -> 6305 (6328), n5-3 -> 7429
  (7832). The loop kept every cut, so LP rounds slowed down; fewer per round hurt neos-860300
  (capped at 20 rounds as expensive) and timtab1. Parallelism 0.1: timtab1 539-544k (613k).
- `root_cut_age_limit` (10): HiGHS's performAging in the root loop: every max(limit/2, 2)
  rounds, cuts basic (slack) for more than `limit` rounds leave the LP for an "aged" store and
  come back when violated (efficacy >= min_efficacy, within cuts_per_round).
- `cut_max_parallelism` (CutPool::set_max_parallelism) for the root pool.
- v39 (60 s, vs v38 30 solved/172 feasible): aging only 28/172, 40 vs 27 better objectives;
  20 a round with 200 rounds 29/172; 50 a round, parallelism 0.1, 200 rounds 31/174, 57 vs 41
  better objectives (new air05, hypothyroid-k1, n2seq36q, supportcase6; lost pg, pk1,
  supportcase7). kr_v56: 26/36 at 15.3 s (v55 26 at 15.9), TI_N50_M2_R0 in, AF_N50_M2_R0 out.
  Defaults now cut_rounds 200, cuts_per_round 50, cut_max_parallelism 0.1.

## Round 29 (2026-12-02): restart cut filter, cut scoring, cut propagation (all opt-in)

- `restart_cut_filter` (0): 1 keeps only the root cuts binding at the LP point when restarting
  (also drops inherited non-binding tail rows); 2 also drops cuts longer than a model row. Dense
  fractional kept cuts make arc-flow restart LPs degenerate. kr_v57 1: 27 vs 26 (noise level);
  MIPLIB v40/v41 1 loses air05, ex9, n2seq36q -> left at 0.
- `sched_restart_tree_nodes` (0): no restart from the tree on schedules (kr_v57 27 vs 26).
- `root_cut_score_mode` 1: HiGHS's pool score (violation / (active nonzeros x sqrt norm)),
  adaptive minScoreFactor; root bounds mixed-to-worse (timtab1 535k vs 544k, mc11 11003 vs
  11149) -> off.
- `root_cut_propagation` 1/2: root cuts join the propagator (HiGHS propagates its cut pool);
  partial v41 (132 instances): 14/15 vs 14 solved, 14 vs 11 better objectives vs v40. Neutral,
  off until a full run.
- Root bound comparisons with HiGHS must use its last separation round (mip_max_nodes=1 includes
  child processing): our root is close or better (n5-3 7398 vs 6877); real separation gaps are
  neos-860300 (clique cuts) and mc11.
- drayage-25-23: HiGHS proves the restricted problem after its restarts infeasible in 5 root
  rounds (198 columns fixed between rounds through propagation + clique table + conflicts); our
  tree does not close it in 44k nodes. ~20 instances HiGHS solves in <15 s fail here, mostly
  tree-level (propagation/conflicts), not root bound.
- Benchmark noise: +-2 solved on Kramer, +-2-3 on MIPLIB at 60 s; single runs decide nothing.

## Round 30 (2026-12-02): implied-bound cuts, Bron-Kerbosch cliques, objective propagation; benchmarks by class

- drayage-25-27 against a HiGHS built from source with separator switches: HiGHS's first-root
  bound 101175 drops to 97443 without implied-bound cuts and 97645 without clique cuts (ours
  97896); the solve goes 3.8 s -> 11.6 / 33 s. Not the incumbent: HiGHS without heuristics 4.0 s,
  fedmip with the optimum as cutoff still at 98.7k. See FEATURE_GAPS.md.
- `implied_bound_cuts` (on, implications.hpp): HiGHS's separateImpliedBounds. Fractional binaries
  are probed lazily (once each, impl_probe_work x nnz propagator work), implications recorded for
  every column type, an empty side fixes the binary, binary implications join the clique table;
  2-term cuts x_k <= U + (u' - U) x_j etc. drayage-25-27: optimum found, gap 8% -> 0.19%.
- `clique_sep` (1): HiGHS's Bron-Kerbosch with pivoting and weight pruning over the positive-weight
  literals (adjacency as a bit matrix); 0 the old greedy one, 2 both.
- `obj_propagation` (on): the tree's propagator gets c'x <= cutoff as a row (HiGHS's objective
  propagation); neutral on drayage/CVRP/aflow/nursesched.
- Fix: Propagator::change left bounds crossed within tolerance (tighten() snapped them):
  "lower bound above upper bound" from the LP (CVRP_S1000 in extra_v1).
- New benchmarks (scripts/build_extra_benchmarks.py, mip_bench sets `collection`, `bpp_af`,
  `cvrp_flow`): 21 MIPLIB collection instances (routing, packing, scheduling), 60 BPPLIB
  arc-flow models (Valerio de Carvalho), 13 CVRP single-commodity flow models (A-n32-k5 and
  seeded A-style synthetic; CVRPLIB was unreachable). scripts/mip_classify.py labels classes;
  mip_compare prints per-class tables.
- extra_v2 vs v41: 56 vs 53 solved, 14 vs 5 better objectives (routing 3 vs 2, scheduling 1 vs 0,
  mixed_binary 2 vs 1); Gurobi 83, HiGHS 68. MIPLIB v42: 31 = 31 solved vs v39 (new drayage-25-23,
  neos-1171448, pg; lost air05, hypothyroid-k1, n2seq36q), 43 vs 52 better objectives.
- `root_barrier` 3 (new default): the barrier root also when >= 30% of the rows are flow
  conservation (`root_barrier_flow_share`). Hard28 BPP119 root LP 79 s (primal or dual simplex,
  ~300k pivots; HiGHS's simplex 40k, 10 s) -> barrier + crossover 3.9 s, solved at the root in
  11.5 s. extra_v3: 58 vs 56 solved (Hard28 +4; Falkenauer t501 x2 and Schwerin2 BPP1 lost: no
  incumbent within ~45 s either way, a primal-heuristic gap); MIPLIB network_flow class (v43,
  30 instances): 4 vs 5 (supportcase6).

## Round 31 (2026-12-02): dual proofs, arc-flow bin packing, HiGHS machine-scheduling separator

- `dual_proofs` (2, search.hpp learn_proof): fedlp exposes its Farkas ray (`farkas`) and
  `dual_proof(kind)`: y'Ax over the row sides, multipliers on an infinite side zeroed, both signs
  tried; kind 1 is the objective proof (c - A'y)'x <= cutoff - L. Conflict reduction keeps the
  columns whose node bounds make the proof infeasible (largest activity reduction first), the rest
  relaxed to root bounds: 82-304 -> 2-45 columns on CVRP. Fixes on the way: NaN from 0 * inf
  sides, restart sub-solve tree stats (pruned/infeasible/proofs) never merged. extra_v4 59 = 59,
  MIPLIB v44 30 = 30 (drayage-25-27 solved with them).
- `arcflow` (on, arcflow.hpp): detection on the original model (presolve substitutes flows into
  row sides and spreads the back arc's cost) of a pure circulation with one costed back arc and
  covering rows. Gilmore-Gomory column generation with DP longest-path pricing over the DAG and
  Farley's bound at every iteration (0.005-0.4 s where the arc-flow root LP took 4-60+ s); the back
  arc's lower bound raised to ceil(bound). Heuristics: floor + residual rounding of the master's
  patterns + exact-count completion; dives on the master (fix floor(lambda), else round the most
  fractional pattern up, CG continues; randomized restarts within arcflow_time_share). Points go to
  the presolved model by Postsolve::restrict_. Optimal when the incumbent reaches ceil(bound).
  extra_v5: packing 51 -> 59 of 64 (Gurobi 62, HiGHS 52), overall 59 -> 66 (HiGHS 68, Gurobi 83);
  BPP814 89 -> optimal 81 in 1.2 s, Waescher TEST0005 / t501 no incumbent -> optimal in 4-6 s.
  MIPLIB v45 30 = 30 (does not fire). Open: non-IRUP proofs (TEST0022, BPP119 bound = LP + 1)
  need the tree; the remaining dive budget is wasted there.
- `machine_sched` (off, machine_sched.hpp): full port of HighsMachineSchedSeparator (big-M
  ordering rows -> single-machine release-date cuts s_j >= r + sum p_i [i before j], equal and
  complementary ordering binaries as 2-cliques). Validated on all orderings of a 3-job model.
  Fires on 2 of 261 MIPLIB/collection models (ic97_potential, neos-5107597-kakapo); extra_v5
  neutral (66 = 66).
- Not done: orbitope symmetry for assignment bin packing; bppc's bins are not interchangeable
  (allowed-bin sets differ), so it would not fire on the benchmark.

## Round 32: HiGHS tableau separator, FJ restarts (2026-12-03)

- `tableau_cuts` (tableau_cuts.hpp, on): HiGHS's tableau separator on the cutgen.hpp port; model-row logicals become slack columns, cut-row logicals slack columns via `with_cut_rows`. Replaces GMI (`gomory` now off by default). MIPLIB v46: tableau without GMI 31 vs 30 solved, 54 vs 38 better objectives; with GMI 29.
- `fj_restarts` (8): Feasibility Jump reruns with new seeds while nothing feasible is found. ns1116954: no incumbent -> optimal 3.1 s.
- v47: 34 solved (v46 31). `cmir=0` 30: c-MIR stays on.
- LP relaxation: bounds crossed by <= 1e-9 rounding drift meet instead of throwing (istanbul-no-cutoff sub-MIP).
- Measured, not shipped: fedmip on HiGHS-presolved models of the 39 HiGHS-only MIPLIB wins solves 8, of which presolve really explains 2-4 (physiciansched6-2 root 46619 -> 48774 by HiGHS probing; neos-860300 cut root 2558 -> 2908). Probing implications as 2-clique rows (1022 substitutions on physiciansched6-2) and fed to clique merging: no root gain, LP 10x slower. HiGHS's probing gain is not found yet.
- Symmetry matters on 4 of the 39 (awhea 474 generators, krka, 950242, 911970); HiGHS's HighsSymmetry.cpp is ~2200 lines plus search integration.

## Round 33: the root LP (2026-12-03)

- LP-only bench (fedmip-presolved root LPs of the 63 MIPLIB instances spending > 15 s in the root LP;
  HiGHS simplex presolve off, 1 thread, vs fedlp dual, 120 s): HiGHS solved 22 we did not, we 0.
- fedlp perturbation, mode 2 (HiGHS initialiseCost): wrong-signed boxed nonbasics now flip bound
  (HiGHS correctDual, `dual_perturb_flip`) instead of a cost shift to d = 0, and the base is
  multiplied by `dual_perturb_mult` = 10. On the 25 decisive LPs: 25 solved / shifted geomean
  15.8 s (mode 0 21 / 35.3, mode 2 old 19 / 25.2, x1 20 / 24.2, x100 24 / 20.8); neos-1354092
  2.3 s (HiGHS 52.6). Still failing: satellites2-40/60, kumeu (perturbed objective runs far past
  the optimum at every mode and multiplier), dano3_3/5, thor50dday, rail01.
- `root_dual_perturb_mode` = 2 (was -1, the LP options' mode 0). MIPLIB v48 (all with
  `singleton_slack`): root mode 2 34 solved (+neos17, qap10; -air05, neos-1582420, both ~58 s in
  v47), mode 0 31, mode 2 in the tree too 30. The tree keeps mode 0.
- Presolve `singleton_slack` (on): a continuous column singleton in an equality row is substituted
  out, the row becomes ranged, the cost moves onto the row's other columns (HiGHS's slack-column
  singleton). physiciansched3-3's objective was one such z = sum(parts). Neutral on the bench
  (ex9's v48 loss is load: 4.9 s on an idle core with and without it).
- fedlp LU: a flat, rank-ordered copy of U built at each factorization for the dense backward
  solve (stays exact through Forrest-Tomlin updates: replaced columns are tombstones, appended
  ones solve first from ucol_, stale entries only write rows already consumed, cleared via
  rtarget_). Same pivots, chromaticindex512-7 root LP -9 %. Not usable for BTRAN.
- LP timing under the 6-job bench load is 2-3x inflated and noisy (memory-bound): compare LP
  variants alternating on an idle core with a fixed iteration limit.
- Network LP form gated (`NetworkOptions::min_save_share` 0.2 of the LP's nnz): applied whenever one
  block halved its nnz, it made general root LPs ~100x slower (bobin 57 -> 0.2 s, mzzv11 56 -> 0.4 s).
  MIPLIB v49: 35 solved (v48 34), better objective 40 vs 29.
- `tree_root_basis` (on): the tree's root node starts from the root LP's final basis instead of
  re-solving (neos-933966: 35k pivots -> 0). MIPLIB v50: 35 = 35 solved, better objective 22 vs 14.
- `node_perturb_switch` (off): a node LP past share x root LP pivots (>= 2000) switches the tree to
  perturbation mode 2 and continues warm. v50 vs the same build without it: 35 = 35, better
  objective 6 vs 8 (fhnw-binpack4-4 3.6k vs 732k nodes, ns1830653, net12 worse).
- `FEDMIP_SUB_TRACE` env: one stderr line per sub-MIP (status, size, lp its, time).
- fedlp dual (ff52c9c): BFRT flips were applied before the tiny-pivot check; a rejected pivot left
  them flipped with their d_j unchanged (dual infeasible). Flips now after the check; a noise pivot
  on a fresh factor is taboo for its leaving variable (HiGHS bad basis change). Neutral on 17 hard LPs.
- fedlp Markowitz LU (off; 2987aa0, 2cb3dc6): U columns grew to 2.5e4x their diagonal (threshold on the
  active part only): 1% U check added; Forrest-Tomlin new diagonal = pivot x alpha_r (HiGHS updateFT)
  instead of the accumulated value: neos-933966 120k -> 23k pivots. 42 hard LPs: Markowitz 20 solved /
  sgm 21.9 s vs default 25 / 21.4 (wins bab2/6, neos-1354092, qap10; loses k1mushroom, splice1k1,
  toguru; triptim1 still unstable). Default LU fill is ~2.5x Markowitz's: solve_U is 30 % of the
  root LP on neos-933966 and triptim1.
- `rens_dive` (off): HiGHS's RENS neighbourhood (LP-guided [floor, ceil] dive, backtracking, calcFixVal).
  timtab1's rounded RENS sub-MIPs are infeasible at every target; the dive finds 1.12M at 3 s (first
  incumbent was 33 s). As first choice v51 34 vs 40 better objectives; as fallback v52 13 vs 25, no
  incumbent on toguru, proteindesign121/122, traininstance2.
- Scheduling class (MIPLIB): savsched1, triptim1, satellites2, physiciansched3-3 lose in the root LP
  (HiGHS's simplex fails them too; triptim1 HiGHS MIP root 65k its 34 s vs ours > 80k unfinished);
  the barrier refuses them (profile Cholesky fill). timtab1: HiGHS root after cuts 612.9k vs ours 571.9k,
  incumbent by sub-MIP at 0.6 s, restart at 4254 nodes.
- fedlp dual steepest edge: the update clamps w_i' >= (alpha_i/alpha_r)^2 (a primal-SE bound, not
  valid for dual weights: triptim1 iteration 17 stores 1 for an exact 0.152; HiGHS clamps at 1e-4 only).
  Removing the clamp is much worse (neos-933966 21.9k -> 61k pivots, mzzv11 4.6k -> 9.3k), so the inflated
  weights compensate for something else in our dual (HiGHS: 13.9k on neos-933966). Next: a pivot-by-pivot
  comparison against an instrumented HiGHS build with the same starting basis.
- fedlp DSE fix (d12cb62): the dual's weight update used the stored leaving-row weight; cancellation in
  w_i - 2 r tau_i + r^2 w_r compounded its error (weights at 1e300 by pivot 10k on neos-933966) and the
  invalid clamp w_i >= r^2 hid it. Now w_r = |rho|^2 every pivot (HiGHS). 42 hard root LPs 23 -> 35 solved,
  sgm 22.3 -> 12.4 s. MIPLIB v53: 37 solved (v51 36; +n5-3, neos-1445765, rmatr100-p10; -neos-1171448,
  neos17); root LP > 15 s on 45 instances (was 56). satellites2-40, trento1, physiciansched3-3 now reach
  HiGHS's root bound; triptim1, savsched1, satellites2-60-fs still spend ~50 s in the root LP.
- fedlp `lu_auto` (default on): every 16th factorization factors both ways and keeps Markowitz for >= 25 %
  less L+U at <= 2x the time; 3 early-rejected Markowitz factors in a row ban it (splice1k1). Markowitz got a
  triangular pre-pass (singletons by counts, HiGHS buildSimple; toguru 36.5 -> 5.6 s) and cached column maxima
  (k1mushroom 50 -> 31 s). 42 hard root LPs: 35 -> 36 solved, sgm 12.8 -> 11.5 s, no losses (bab6 47 -> 24 s,
  dano3 28 -> 14 s, s250r10 solved). MIPLIB v54: 37 = 37 solved, better objective 36 vs 21, root LP sum 2171 -> 2088 s.
- fedlp budget fix: a dual stopped by its budget fell through to the primal path, which made up to 63
  phase-1 pivots before its clock check and left a basis no longer dual feasible; the resumed solve then ran
  the primal (satellites2-60-fs root after the time-capped barrier probe: 158 k pivots / 86 s -> 24 k / 9.7 s).
  MIPLIB v55: 38 solved (v54 37; +neos-1171448), root LP sum 2088 -> 1892 s, > 40 s on 27 (was 31).
  Open: supportcase42 (root LP numerically lost, obj -1e15, 342 stability refactors; killed at 150 s under
  bench load in v55, 60.8 s in v54), triptim1 / savsched1 root LPs still ~50 s.
- Root perturbation re-checked after the DSE fix (45 LPs = 42 hard + triptim1/savsched1/satellites2-60-fs
  dumped at the bench's 60 s presolve): mode 2 x10 stays (36 solved, sgm 12.2) vs mode 0 (31, 17.6), x3 (33),
  x1 (31). triptim1 is the exception (mode 0 40 s, mode 2 x0.3 32 s, x10 128 s; HiGHS 37 s / 67 k pivots):
  its dual under x10 needs 99 k pivots and a 16 k primal cleanup; the multiplier response is erratic there.
  Note: FEDMIP_DUMP_PRESOLVED at a short time limit skips the time-budgeted clique phase (savsched1 289 k rows
  at 2 s vs 155 k at 60 s; HiGHS 134 k): dump at the bench's limit.

### Warm re-solve perturbation + probing cliques (MIPLIB v56/v57, 2026-12-03)

- `dual_perturb_basics=false` (new default): mode-2 perturbation skips basic structurals. On a warm,
  degenerate basis (cut-round re-solves) perturbing basics pushed many reduced costs to the wrong side:
  physiciansched6-2's first cut re-solve went 223k pivots / 49 s -> 1.5k / 0.3 s, so cut rounds are no
  longer reverted. Old behaviour: `lp_options={'dual_perturb_basics': True}`.
- Presolve `probe_cliques=true`: binary implications found by probing (x=v forces y=w) become clique-table
  edges before clique_merge (HiGHS does this). physiciansched6-2 root LP 46619 -> 47378 (HiGHS presolve
  48774; fedmip on HiGHS's presolved model solves in 14.5 s, so the rest of the gap is presolve: HiGHS
  probing propagates through the clique table, fixes 216 and substitutes 522).
- 2x2 at 60 s (miplib240_v57.jsonl): fix+pc 36 solved / 185 feas / sgm 44.5; old+pc 37 / 182 / 46.5;
  fix only (v56) 35 / 186 / 45.2; neither (v55) 38 / 179 / 46.5. probe_cliques helps under both
  (vs v56 better obj 39:34, vs v55 35:27). The fix: faster 20:3 and better obj 54:50 vs old+pc, but
  hypothyroid-k1 / piperout-27 now lose (cuts that used to be dropped slow them). air05 borderline.
- Next: clique-table propagation inside probing; our probing's tightenings break structure HiGHS's
  probing needs (with our probing off, HiGHS presolve on our output reaches 48874).

### Wrong answers, probing implications, cut count (MIPLIB v58-v60, 2026-12-04)

- Wrong "optimal" answers, all now fixed (check every bench: status optimal with an objective off
  Gurobi's by > 1e-4 relative, or a bound above Gurobi's optimum):
  - exp-1-500-5-5 (196fccc): an integral node LP point whose rounding broke a row dropped the node.
    `integral_point` fixes the integers and re-solves; a failure keeps the node's bound (`lost_bound_`).
  - irish-electricity (c96bc88): its RHS set is named `*RHS*`, and both MPS readers took any line
    whose first token starts with '*' as a comment. Every right-hand side was dropped, so since v4 it
    reported "optimal 0" (true ~3.72e6). A comment is now '*' in column 1 only.
  - supportcase7 (c96bc88): the node holding the optimum produced it, but the original model refused
    the postsolved point (2-5e-6 off rows of 1.8 k-2.7 k terms with right-hand side 0). fedlp's 1e-9
    holds on the scaled rows, so these rows end up about 1e-6 off unscaled. `integral_point` read the
    refusal as "no better" and dropped the node. Now `no_better` requires the point not to beat the
    incumbent, and refused points get HiGHS's repair: fix the integers and re-solve, unscaled over the
    presolved model, then over the original (`repair_time_share`=0.05). 743 refusals -> 3, all repaired.
  - The reported bound is capped at the cutoff (non-integral objectives): irp and supportcase7 had
    reported bound = incumbent while pruning at incumbent - gap.
- Presolve `probe_implications=true`: binary implications found by probing (and their contrapositives)
  are applied in later probe branches. Clique edges and implications come from propagation only: a
  branch's dual fixings keep an optimal solution but are not implications (895ecb1 used them as edges).
  physiciansched6-2: 38 -> 1052 substitutions; root LP equals HiGHS's on the same presolved model. v60:
  38 solved vs 36 off (+mzzv42z, physiciansched6-2, piperout-27; -ns1116954), better obj 26:24.
  `probe_after_merge` (probing again after clique merging) found nothing more on physiciansched6-2; off.
- physiciansched6-2's remaining gap is cuts, not presolve. On our presolved model HiGHS's tableau cuts
  alone reach the optimum, 49324 (tableau off: 48352). We generate ~1000 tableau cuts a round, add 50,
  and the root loop runs out of time near 47487; 200/round reaches 48624 there. MIPLIB v60
  `cuts_per_round=200`: 38 = 38 solved, better obj 33:31. A wash; 50 stays. The lead is HiGHS-like
  adaptive selection (score cut-off, no fixed count), not a larger fixed count.
- MIPLIB v61: `root_cut_score_mode=1` (HiGHS's pool score, adaptive threshold) with the per-round cap
  lifted (`cuts_per_round=1000`): 37 vs 38 solved (+neos-3381206-awhea, ns1116954; -neos-1445765,
  physiciansched6-2, piperout-08), better obj 54:51. Also a wash: selection count/score is not the lever.
  No wrong answers.

### Root LPs HiGHS finishes and we don't (2026-12-04)

HiGHS dual, presolve off, on our presolved roots: ex10 31.6 s / 24 k pivots, ns1116954 4.3 s / 4.5 k,
snp-02-004-104 2.8 s / 78 k. Ours (fedlp, the root's perturbation mode 2):
- snp-02-004-104: the crash's singleton structurals left columns with one infinite bound dual
  infeasible and unflippable, so the dual was skipped and the primal ran (78 s). 7407003 re-crashes to
  the slack basis: 17 s / 80 k dual pivots. buildingenergy and ps62_orig are unflippable from the
  slack basis too: a dual phase 1 (HiGHS boxes the infinite bounds) would be next for them.
- ns1116954: no numerical trouble with mode 2, but 3.6 ms a pivot (HiGHS ~1 ms) with FTRAN 26 of 40 s
  (alpha 39 k, tau 46 k nonzeros of 126 k rows), and > 16 k pivots without finishing vs HiGHS 4.5 k.
- ex10: ~1000 refactors in 40 s, from the FT update's growth guard (multiplier > 1e4); the
  diagonal check (1e-9) and the row/column pivot check are not it. HiGHS has no growth guard (only its
  1e-7 row/column check). Without the guard: 107 refactors but 21 taboo pivots and 9 basis repairs,
  stuck at 96 (optimum 100); guard at 1e8 similar, at 1e6 worse. Not adopted: needs Markowitz-threshold
  escalation (HiGHS raises it on trouble) rather than a different guard.

### Kantorovich cutting stock; MIPLIB v62 (2026-12-04)

- neos-3381206-awhea (475 identical bins, 4 item types, capacity 100) is cutting stock in assignment
  form: HiGHS closes it by symmetry handling (282 nodes); our root bound 452 was better than HiGHS's
  450.2 but the tree sat at 452 for 40 k nodes (with the optimum as cutoff too; tree cuts, strong
  branching, conflicts, objective propagation made no difference). 39d9017: kantorovich.hpp detects
  the shape and solves its knapsack arc-flow model with ArcFlowSolver: 453 proven at the root in 0.0 s.
  The only MIPLIB 2017 instance with it (bppc4-08 has conflict rows; fhnw-binpack4-* have no objective).
- v62 (slack-basis dual start + Kantorovich): 39 solved vs v60 38 (+n2seq36q, awhea, ns1116954;
  -mzzv42z, neos17), 186 vs 183 feasible, sgm 43.5 vs 44.8, better obj 30:22. No wrong answers.
- Next: symmetry in general (orbitopes / orbital fixing; HiGHS has both) for the identical-machine
  and identical-bin models the detector does not cover; tree size on mik-250-20-75-4 (HiGHS 4.8 k
  nodes vs our 97 k), binkar10_1 (1.4 k vs 36 k), neos-3627168-kasai (1.4 k vs 47 k).

### Presolve dual bounds; MIPLIB v63 (2026-12-04)

- Root gaps vs HiGHS on tree-heavy instances (root, HiGHS / ours): mik-250-20-75-4 -53427 / -54154,
  binkar10_1 6701.4 / 6700.5, neos-3627168-kasai 968488 / 956372. HiGHS separator ablation (HSEP_OFF):
  tableau + path give HiGHS ~12 k on kasai, ~1.8 k on mik. But on HiGHS's presolved kasai our root is
  968242: the gap there is presolve. HiGHS's presolve, with every presolve_rule_off bit set, still
  lifts kasai's LP 945808 -> 954341: not a rule but its bound strengthening. Injecting HiGHS's column
  bounds into our model gives 954341 too. Cause: integers z in big-M rows x + w <= 25000 z (cost after
  the objective row's substitution, no up-locks) unbounded above; HiGHS caps them at 1.
- 7b0b6c8 `dual_bounds`: a column no row stops from increasing, cost >= 0, gets ub = max over its rows
  of the value the row can ask for (mirrored for lb). kasai: LP 954341 = HiGHS, root 966396, bound at
  60 s 972939 -> 981296 (not solved; HiGHS 13.6 s).
- v63: 39 = 39 solved (+mzzv42z, nu25-pr12; -n2seq36q, ns1116954: borderline both ways before),
  185 vs 186 feasible, better obj 29:28; bounds closer on 19 unsolved vs further on 15 (neos-873061's
  is timing: root LP 48 s, dual bounds do not fire there). No wrong answers. Kept (sound, HiGHS's).
- Still open on mik-250-20-75-4: our tableau/path separators gain less than HiGHS's there (to compare
  on HiGHS's presolved mik as was done for kasai).
- mik-250-20-75-4 after restart (our model, 166 cols; HiGHS restarts to 165 too): HiGHS root -53585,
  ours -53950; HiGHS's path separator alone is worth ~680 of it. HiGHS aggregates the LP's rows,
  cuts included. `path_cut_rows` (default on): root path cuts over model + LP cut rows: -53859.
- v64 (same run): path_cut_rows 41 solved / 186 feasible vs off 38 / 183 (+air05, mzzv42z, n2seq36q,
  neos-1582420, neos17; -nu25-pr12, physiciansched6-2), better objective 52:29, sgm 43.2 vs 43.7.
  No wrong answers. Default on.
- hypothyroid-k1 (HiGHS 9.5 s at the root; ours unsolved in 60 s): HiGHS's implied-bound separator
  alone closes it, not by its cuts (3 in the LP) but by probing the fractional binaries over its
  global domain, which propagates the incumbent's objective cutoff. Ours probed in cut round 1 under
  feasibility jump's useless incumbent, and the objective (one column z defined by an equality) was
  never a cutoff row: `col.size() < 2` skipped it at the root and in the tree (install_obj_row; also
  every makespan objective). `impl_probe_cutoff`: root probing on a propagator copy with c'x <= U,
  re-probing (<= 3 times) when the incumbent moved > 10% of the gap; one-column cutoff rows allowed
  (root and tree). `impl_probe_tighten`: a column's bounds over both probe sides become global
  (HiGHS's runProbing; fires little). hypothyroid-k1: optimal at the root in 9.7 s.
- v65 (same run): cutoff probing 40 / 183 vs off 39 / 182 (+mzzv42z); better objective 12:21 mostly
  small (turia -9.1, neos-933966 -3.1 the large ones, for it). vs v64 41: -n2seq36q, ns1116954,
  +hypothyroid-k1 (borderline both ways before). No wrong answers. Kept.
- Symmetry (2026-12-04): HiGHS finds symmetry on 24 of the 240 (scan of `Symmetry detection` lines);
  HiGHS solves and we do not: neos-2978193-inde, neos-3004026-krka, neos-911970, neos5, nu25-pr12,
  seymour1; Gurobi only: fast0507, fastxgemm-n2r6s0t2, fhnw-binpack4-4, fiball, glass4, mcsched,
  neos-4738912-atrato, sct2.
- v66 (same run): symmetry 42 / 240 vs off 40 (+cod105 44.6 s, off: bound -18 vs -12 at 60 s;
  +ns1116954), no losses, no wrong answers. Bounds closer with it on neos-2978193-inde, neos-911970
  (54.62 vs 54.44, opt 54.76), neos5 (14.5 vs 14.25), nu25-pr12, fastxgemm-n2r6s0t2 (35 vs 27),
  glass4; none further. Per class: easy 32 = 32, flaky 10 vs 8. Default on.

## Deterministic work units (2026-12-04, branch work-units)

Every phase budget was a share of the wall-clock limit (about 60 decisions in solver.hpp, search.hpp,
heuristics, separators, presolve). Results then depended on the machine and its load: the same build
solved an instance in one run and not the next (the 15 `flaky_ours` instances), nothing was
reproducible to debug, and a parallel search could never be made deterministic.

- `work.hpp`: a thread-local `WorkMeter` (`tl_work`, `add_work`); `WorkScope` makes a solve's meter
  current and hands a nested solve's work (restart, RENS, RINS sub-MIPs) to its parent; `Budget` =
  work mark + wall deadline (implicit from a deadline, so callers without work budgets keep meaning).
- Counted: fedlp (`Stats::work`, `CountingFactor` wraps every factor: FTRAN/BTRAN by result nonzeros
  when hyper-sparse else basis nonzeros + m, factorizations by basis nonzeros, PRICE passes by rows
  or columns touched; `max_work` stops a solve like `max_iter`); the IPM by symbolic flops; the
  propagator's entry visits; FJ's effort; separators' and heuristics' loops (estimates); arc-flow
  CG; symmetry detection; presolve's local work counters.
- Phase budgets are shares of `work_limit` (default `time_limit * work_rate`, `work_rate` = 4e8: the
  geometric mean of fedlp's rate over 32 MIPLIB instances under bench load, spread x1.7). A phase
  also stops at `work_wall_factor` (4) x its share of the time (safety net); the time limit alone
  ends the solve. Decisions made on measured seconds (cheap root LP, tree cut share, restart window,
  RENS/RINS/repair totals) use work.
- fedlp `lu_auto` chose Markowitz by timing a trial factorization (the last nondeterminism: mc11
  diverged at cut round 8 between two unloaded runs); it now compares operation counts.
- Check: the same solve alone and next to a busy loop (x1.4 slower) gives identical work, pivots,
  cuts, nodes and objective on 12 of 14 MIPLIB instances (node limit 200-300); the other two hit the
  60 s hard stop. `test_solves_are_deterministic_in_work_units`.
- Still on the clock: the IPM's own budget inside `barrier` (its flops count only once it ends), the
  hard stop, logging and `poll`.
- Benches (MIPLIB 240, 60 s, vs v66's 42 solved):
  - v67 (rate 4e8 on fedlp work alone): 37. Phases ran ~27 % long; the whole solve's rate under bench
    load was 3.1e8.
  - v68 (3.1e8, FJ on a Worker joined after the root LP): 37. Lost ns1116954 and hypothyroid-k1 to the
    late FJ point. FJ is back before the root LP.
  - v69: per-phase `work.<phase>` stats found phases that counted no work (path cuts' aggregations,
    presolve rounds, probing's clique insertions, FJ x3, IPM flops /4). Spread x1.9 -> x1.6, rate 4e8.
    40 solved.
  - v70: lu_auto's operation counts fitted to trial times (the first count chose Markowitz far less
    than timing and the tree ran ~10 % slower); RENS's rounded fixing within a budget (square47 ran
    139 s). 41 solved, all 32 easy, only cod105 lost (its dense LP fill is undercounted). Shifted
    geometric mean on the 41 both solve: 12.07 vs 12.75 s. Objectives better 43 vs worse 31. No wrong
    answers.
  - Merged.
- Hard stop: sub-MIPs, root heuristics, arc-flow and symmetry no longer start past the limit, and
  symmetry's exact checks are budgeted. Overruns in v70: at most 74 s (square47), was 153 s.

## Round 2026-12-04b: medium instances after work units (HiGHS comparisons)

- Presolve wind-down (past max_seconds the cheap passes go on, the expensive ones stop, until a
  round reduces < 0.01 %; HiGHS's fastPresolveLoop): ex10 solved (14 s; HiGHS 15.7).
- Root IPM within its share's work (refused if ~20 iterations do not fit): dano3_3 solved (53 s).
- fedlp: the primal clean-up after an optimal dual on the true bounds (HiGHS's HEkkDual): puriri's
  warm cut re-solve 131 k -> 16.5 k pivots. Neutral on cls70 + Kramer.
- Rejected: a root cut-loop budget floor of the root LP's work (lost hypothyroid-k1, mzzv42z).
- Tree separation as HiGHS does it (`tree_cut_queue`: every node taken from the queue, rounds while
  the bound rises > 1 %; off). mik-250-20-75-4's tree was 22x HiGHS's; with `tree_cut_max_depth=1000,
  cut_age_limit=10` mik solves in 33-40 s and binkar10_1 in 20-26 s. Hurts neos-3627168-kasai: node
  LPs with cuts take ~9x the pivots (not the stash churn: a stricter return threshold, an age
  back-off and removal only at separation nodes did not help).
- Stored bases mapped across removed tight cut rows are no longer repaired (HiGHS also drops a
  mismatched basis): queue-node pivots 403 -> 98 (mik), 604 -> 278 (kasai).
- A/B `treeq` (cls70 + Kramer, 60 s), queue separation vs default: medium +2 (binkar10_1, mik), flaky
  +1 net, Kramer +1, but easy -2 (supportcase7 29 s -> limit, neos-1445765). No wrong answers. Left
  off. In both easy losses the node LPs themselves slow down (supportcase7: 98 separations, node LP
  5.7 -> 24.5 s), so a frequency rule cannot fix it (a gain rule on the gap to the cutoff lost mik
  and did not save supportcase7). Next: bound the cut rows' cost in the node LPs (rows kept per node
  LP, or cuts local to the subtree they were separated in), not the separation rate.
- Root cut propagation (`root_cut_propagation`, HiGHS's cut-pool propagation) on kasai, mik,
  binkar10_1, mc11, neos-911970: no gain.
- Tree separation with pinning (aged rows tight in an open node's stored basis stay) and a 300-row
  cap: treeq_pin medium +1, flaky +1, Kramer even, easy -1 (nw04). Off. A gate on the share of the
  gap the root cuts closed failed (after a restart the kept cuts are in the root LP).
- schedule_before_cuts (default, 25e06a4): list scheduling from the root LP before the cut loop
  and an immediate restart when its reduced-cost fixing is enough. Kramer +1 (TI_N50_M2_R0_1),
  geomean 4.72 -> 4.47 s.
- Presolve metering (f3b1cc6): dual-fixing probing's row scans were off the work meter (a round
  metered 0.18 s took 10.8 s on AF_N100_M2_R9_1). Kramer geomean 4.73 -> 3.88 s.
- restart_warm (off): the restart's root LP from the parent's LP point (statuses from the point,
  network slacks included): TI_N100_M10_R0's restart LP 89.5 k -> 8.2 k pivots, but the A/B was
  negative (Kramer 3.84 -> 4.22 s, neos17 8 s -> limit): the cold LP's different vertex led
  the later heuristics and tree better.
- Remaining Kramer gaps to Gurobi: AF_N50_M2_R0_1 (52 s), AF_N50_M2_R4_1 (20 s; we find its
  optimum, bound short), AF_N100_M5_R0_1 (93 s), AF_N100_M2_R9_1 (5 s vs ~13 s root LP: the
  barrier chosen after a 1.8 s dual probe where the dual alone takes ~8 s).
- MIPLIB v71 (after this round): 41 solved (v70 41; HiGHS 66, Gurobi 109): dano3_3 gained,
  mzzv42z (flaky) lost; shifted geomean on the 40 both solve 11.56 -> 10.98 s; no wrong answers.
  This round's gains are on Kramer (+1 solved, geomean ~4.7 -> ~3.9 s), not MIPLIB counts.
