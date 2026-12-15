# fedhpc.mip: branch-and-cut on fedlp

A MIP solver built around fedlp, the simplex of `src/fedhpc/_ext/lp`. It
targets scheduling and arc-flow formulations first: Kramer et al.'s
P|r_j|Σw_jC_j models and MIPLIB 2017's scheduling and packing instances.

```python
from fedhpc.mip import read_mps, solve
r = solve(read_mps("model.mps.gz"), time_limit=60)
r.status, r.objective, r.bound, r.x
```

## Layout

The solver runs in C++ (`src/fedhpc/_ext/mip`, module `fedhpc._fedmip`):
`solve()` hands the problem and the options to `_fedmip.solve`. The Python
modules are the references the C++ components are tested against
(`tests/test_mip_cpp_components.py`). The Python solve itself (its root,
its tree search and `branching.py`) was retired in round 11, when the C++
solve had run as the default through the round 9-10 benches.

| Module | Role |
|---|---|
| `problem.py` | `MipProblem`: min c'x + offset, row_lo ≤ Ax ≤ row_hi, lb ≤ x ≤ ub, integrality; a maximisation is stored negated |
| `mps.py` | MPS reader: fixed/free, gz, OBJSENSE, RANGES, every bound type except SC, integer markers; the C++ parser by default (`native=True`), checked against HiGHS's |
| `presolve.py` | reductions plus postsolve |
| `propagate.py` | activity-based domain propagation: the C++ kernel with a bound trail, and the NumPy reference |
| `reformulate.py` | interval row blocks differenced into network rows, for the LP only |
| `lp.py` | `LpRelaxation` over fedlp: bounds, cuts, bases with DSE weights, tableau rows, crash from a point |
| `cuts.py` | Gomory mixed-integer, cover, zero-half and c-MIR separators, implied integers, cut pool |
| `cliques.py` | clique table from rows and probing, clique cuts |
| `heuristics.py` | fix-and-propagate with backjumping, guided dive, feasibility pump |
| `scheduling.py` | list scheduling read off interval (TI) and arc-flow (AF) structure |
| `solver.py` | `MipOptions`, `MipResult`, `solve`: options in, `_fedmip.solve`, the log printed |
| `_native.py` | loads `_fedlp` / `_fedmip`, both from `FEDLP_DIR` when set (one build for both); `model(P)`, a `MipProblem` as `_fedmip.Model` |

C++ (`src/fedhpc/_ext`), see [`CPP_PLAN.md`](CPP_PLAN.md) for the plan and its status:

| Header | Role | Python reference |
|---|---|---|
| `lp/solver.hpp` | fedlp's `Solver` façade without Python, model export / rebuild (`ModelData`), options by name | `_fedlp.Solver` |
| `mip/model.hpp` | `MipModel`: CSR (+ cached CSC), bounds, feasibility, locks | `problem.py` |
| `mip/mps.hpp` | MPS parser | `mps.py` |
| `mip/presolve.hpp` | presolve and the postsolve stack | `presolve.py` |
| `mip/propagate.hpp` | propagation with a bound trail; touched-column log, `commit`, `add_rows` | `propagate.py` |
| `mip/reformulate.hpp` | interval blocks, network form | `reformulate.py` |
| `mip/lp_relaxation.hpp` | the LP in problem column ids (network form, split free columns), cut rows with ranks, tableau rows, compact bases (extended over appended rows) | `lp.py` |
| `mip/cuts.hpp` | Gomory, cover, c-MIR (+ variable bounds), zero-half, implied integers, `CutPool` | `cuts.py` |
| `mip/cliques.hpp` | clique table, row / probing cliques, clique cuts and rows | `cliques.py` |
| `mip/heuristics.hpp` | rounding, dives, continuous completion, fix-and-propagate, feasibility pump, RENS / RINS domains | `heuristics.py` (dives, fix-and-propagate, pump) |
| `mip/scheduling.hpp` | interval and arc-flow structure, list schedules, orders, insertion search | `scheduling.py` |
| `mip/fj.hpp` | Feasibility Jump | (C++ only) |
| `mip/branching.hpp` | reliability pseudocosts and strong branching | (C++ only since round 11) |
| `mip/search.hpp` | `TreeSearch`: node queue, domains on the trail, reduced-cost fixing (root and node), conflicts, restarts, start-time branching, cuts in the tree, callbacks | (C++ only since round 11) |
| `mip/solver.hpp` | `MipSolver`: the whole solve (presolve to postsolve), sub-MIPs and restarts as recursive solves | (C++ only since round 11) |

## The solve in C++

`_fedmip.solve` (`solver.hpp`) runs the pipeline phase for phase (a port
of the retired Python solve): presolve, root propagation, Feasibility Jump, the root LP (the dual,
or the primal on wide LPs with its phase-1 caps), cliques, the cut loop
(`CutProgress`'s controller, the time share, slack cuts removed), root
reduced-cost fixing, the root heuristics (rounding, Feasibility Jump, list
scheduling, fix-and-propagate, the two dives, the pump, RENS), a restart
when enough is fixed, then the tree search on the root's own LP and a
copy of the propagator (clique rows included). RENS, RINS and restarts are
recursive solves of the same class. Statistics come back under the keys (`time`, `pivots`, `heuristic_solutions`, `presolve`,
`cliques`, `restart`, ...), log lines in its format.

The tree search (`search.hpp`) keeps the retired Python search's rules: best
bound with plunging; reliability branching within the strong-branching
budget, or start-time branching on TI structure (`time_branching`); simple
rounding at every node, RINS and list scheduling at their frequencies, a
guided dive every `dive_frequency` nodes within its budget; conflicts;
LP-failure splits; tree restarts. By design it also:
- keeps domains on the propagator's trail (a plunge child applies its own
  bound only; a jump undoes to the deepest shared path segment), so a
  node's propagation can be tighter than the Python search's rebuild from
  the root;
- can fix by reduced cost at every node (`node_rc_fixing`, off: mixed
  A/B): from each node LP, x_j <= l_j + (U - z) / d_j for integer columns
  nonbasic at their lower bound (symmetrically at the upper), U the cutoff,
  as a path segment both children share, kept out of conflict analysis;
- can separate cuts in the tree (`tree_cut_frequency`, off by default):
  cover, clique, zero-half and c-MIR over the root domain through the
  root's pool, the node LP re-solved with them; node bases saved before an
  append get the new rows' logicals basic.

The solve is checked against enumeration and Gurobi in every option
variant (`tests/test_mip_search.py`, `tests/test_mip_solver.py`), its
components against the Python references. A user heuristic
(`heuristic_callback`, every `callback_frequency` nodes) gets the node LP
point and domain; an exception from it, or from the log, unwinds the solve
and reaches the caller.

## Mathematics

**LP-first in the tree: reduced-cost fixing and restarts.** lpfirst proves
optimality by solving the LP, then keeping only the placements whose
reduced cost is below the incumbent-bound gap and solving the MIP over
those. Inside a general MIP that argument is reduced-cost fixing (Dantzig;
Nemhauser & Wolsey): with the root LP's value z, its reduced costs d and the
cutoff U (the incumbent, less one step when the objective is integral), a
column nonbasic at its lower bound l satisfies x_j <= l + (U - z) / d_j in
every improving solution (symmetrically at an upper bound). The root's
duals are kept; at every new incumbent the global domain is tightened and
propagated, and every node rebuilds its domain from it. When the fixings
reach `restart_min_fixed` (30 %) of the integer columns, the problem
restricted to that domain is presolved again (the fixed columns leave the
LP) and solved with the incumbent's value as cutoff: lpfirst's MIP over the
eligible placements. Nothing better there proves the incumbent optimal. On
Kramer's models the root fixes 72-95 % of the columns (TI_N50_M5_R0: 28,219
of 31,412).

**Presolve.** The rounds apply:
- removal of fixed, empty and singleton columns and rows;
- propagation, with redundant-row removal;
- dual fixing: a column no row locks in its cost-improving direction goes
  to that bound (Achterberg 2007, §10.8);
- Savelsbergh coefficient tightening on one-sided rows over binaries: for
  a′x ≤ b with a_j > 0 and maxact − a_j < b, set a_j −= d and b −= d with
  d = b − (maxact − a_j).

- parallel rows (hashed after normalisation, compared exactly);
- doubleton equations a_i x_i + a_j x_j = b, substituted in batches as one
  sparse product A T (the eliminated column continuous, or integer with
  integral ratios);
- implied-free continuous column singletons in equality rows, with their
  row;
- probing on binaries on the C++ propagator's trail, within a work budget
  (a value that empties the domain fixes the other; bounds both values
  imply hold);
- coefficient tightening also on complemented binaries (x - M y <= 0 with
  x <= U becomes x - U y <= 0).

Substitutions push affine records x_j = const + sum coef x onto a
postsolve stack, replayed in reverse; every other reduction fixes, tightens
or deletes. Each is a `presolve()` switch (`MipOptions.presolve_options`).
On Kramer's TI/AF models presolve finds nothing to do: they are evaluated
with the general MIPLIB set (`miplib_general`).

**Propagation** (Brearley, Mitra & Williams 1975). Residual activities
without an entry's own contribution bound each column. Infinite
contributions are counted rather than summed. Integer bounds round inwards;
continuous bounds move only by at least 10⁻³ of their domain. The whole
pass is vectorised over CSR, with column reductions through a CSR → CSC
permutation.

**Gomory mixed-integer cuts** (Gomory 1960; Balas et al. 1996). A tableau
row x_B + Σ a_k v_k = β, with the nonbasics complemented to v_k ≥ 0 and
f₀ = frac(β), gives

  Σ_{int, f_k≤f₀} (f_k/f₀) v_k + Σ_{int, f_k>f₀} ((1−f_k)/(1−f₀)) v_k
  + Σ_{cont, a>0} (a_k/f₀) v_k + Σ_{cont, a<0} (−a_k/(1−f₀)) v_k ≥ 1.

Logicals are substituted through s_r = σ_r(rhs_r − a_r′x) and treated as
continuous (valid, but weaker than integral slacks). Safeguards:
- dynamism at most 10⁶;
- tiny coefficients relaxed out through the bounds;
- the right-hand side relaxed by 10⁻⁹;
- support at most half the columns.

**Cover cuts** (Crowder, Johnson & Padberg 1983). On one-sided binary rows
with negative coefficients complemented, a greedy cover by (1 − x*_j)/a_j
gives an extended cover inequality.

**Cut pool.** Cuts are selected by efficacy, with duplicates and
near-parallel ones (|cos| > 0.99) rejected. All root cuts are global. At
the end of the root, cuts with basic (slack) logicals are removed.

**Branching** (Achterberg, Koch & Martin 2005). Reliability pseudocosts
with the product score. Each variable keeps separate up and down estimates.
A direction with no exact observations uses the mean unit gain across all
variables and both directions. This avoids favoring near-integral values
when one direction has seen only zero gains. Unreliable candidates are strong-branched with the
dual simplex under an iteration limit, within a budget: strong-branching
pivots stay within 50 % of the node LPs' plus 20 k. Only optimal or
infeasible strong-branch children may prune or fix: fedlp's objective at
an iteration limit is not a proven bound.

**Tree.** Nodes are taken by best bound, plunging into a child while it is
within 2 % of the best bound. A node is its path of branching bounds; its
domain is rebuilt and propagated when activated, and its parent's basis is
restored when it is not the child just solved. With an integral objective
(integer costs on integer columns only), bounds round up and the cutoff is
the incumbent minus 1.

**Heuristics:**
- simple rounding by locks;
- fix-and-propagate (now a depth-first search with backjumping, below);
- a guided dive (Danna et al. 2005);
- RENS (Berthold 2014) as a sub-MIP at the root.

**Interval rows as network rows** (`reformulate.py`; Veinott & Wagner
1962). A block of consecutive rows in which every column's entries are one
run of adjacent rows with a constant coefficient (time-indexed capacity
rows: x_js covers periods s..s+p_j-1) is multiplied by the lower
bidiagonal matrix that differences adjacent rows, with explicit slacks
a_t'x + sigma_t s_t = rhs_t. A run [a, e] with coefficient v leaves +v at
row a and -v at row e+1; a slack leaves +sigma at its row and -sigma at the
next. The feasible set in x and every tableau B^-1 A are unchanged. Only the
LP sees it: slack s_t is reported as row t's logical, the differenced rows'
own logicals are fixed at 0 and dropped from tableau rows, and duals map
back by the transpose (y_t = y'_t - y'_{t+1}). Detection chains adjacent
rows sharing continuing runs, splits a chain where a column re-enters it
(the fewest cuts, by greedy interval stabbing) and keeps a block when it at
least halves the block's nonzeros. TI_N50_M2: 3.6 M to 0.2 M nonzeros.

**Propagation in C++** (`_ext/mip/propagate.hpp`). Event driven: a row is
examined only when one of its columns changed, its activity recomputed
exactly from the domain as it is scanned (nothing stored, nothing drifts),
and skipped after that first pass when its slack is at least its largest
|a_j| (u_j - l_j). The domain has a bound trail (level / change / undo), so
node domains are the root's fixed point plus the path's changes,
propagated from their rows only, and dives and fix-and-propagate push and
pop without copying arrays.

**Zero-half cuts** (Caprara & Fischetti 1996; Koster, Zymolka & Kutschka
2009). Rows with integral data over (implied) integer columns, columns
complemented to their nearest bound (v >= 0, value y*): half the sum of a
row set with odd right-hand side, rounded down, is valid and violated by
(1 - sum slack - sum_{odd u_j} y*_j) / 2. Sets are found by Gaussian
elimination over GF(2) on bitsets, the fractional columns eliminated by
decreasing y*. The cut family Gurobi reports most on Kramer's models.

**Implied integers.** A continuous column with integral bounds, unit
coefficient in an equality row with integral right-hand side over
otherwise integral terms, is integral in every feasible point (arc-flow
loss arcs). Used by the cut separators, never by branching.

**c-MIR with variable bounds.** A continuous column with a variable bound
(x_j <= d y_k + e, from a two-entry row over a continuous and an integer
column: a fixed-charge link) is substituted through it when that bound is
the closest to the LP point; y_k then joins the integer part of the MIR,
which is what flow-cover cuts are (Marchand & Wolsey 2001). Base rows
include flow rows whose columns have variable bounds on fractional
integers; aggregation measures "inside" against variable bounds too.
Root bounds: exp-1-500-5-5 52,698 -> 64,694 (optimum 65,887), beasleyC3 346
-> 476 (754), tr12-30 -> 122,125 (130,596).

**c-MIR** (Marchand & Wolsey 2001). From tight rows with fractional
integers: aggregation along the continuous column farthest inside its
bounds (up to 5 rows), bound substitution, divisors from the coefficients
of integers strictly inside their bounds, halved up to three times.

**Root LP choice.** On wide LPs (columns >= 20 x rows) the primal simplex
with partial pricing from the slack basis (on a network-form LP: the
slacks of the differenced rows, the original slack basis), capped at
3 x rows phase-1 pivots (10 x on network form), then the dual. A
heuristic schedule's basis (``LpRelaxation.basis_from_point``: inside
columns basic, matched to rows of their own support, unmatched rows'
logicals basic) starts the primal in phase 2.

**Clique table** (`cliques.py`): cliques from rows (the conflicting prefix
of a sorted knapsack side; Atamtürk, Nemhauser & Savelsbergh 2000) and from
probing implications, separated greedily as clique cuts and handed to the
propagator as extra rows. **Conflict analysis** on propagation-infeasible
nodes: the deletion filter shrinks the path's binary decisions to a nogood,
batched into the propagator. **Feasibility Jump** (Luteberget & Sartor
2023, C++ `_ext/mip/fj.hpp`): LP-free weighted local search before and
after the root LP. A node LP that fails numerically is split on its widest
integer column with its parent's bound, instead of ending the solve.

**Heuristics added:**
- fix-and-propagate as a depth-first search with conflict-directed
  backjumping (Prosser 1993): on a dead end, back to the latest decision
  on a column of the failing rows;
- interval list scheduling (`scheduling.py`): jobs = assignment rows,
  runs = interval-block entries; first-fit cheapest column per job in LP
  mean-start and alpha-point orders (Hall, Schulz, Shmoys & Wein 1997),
  insertion local search;
- RINS (Danna, Rothberg & Le Pape 2005) at the root and every 50 nodes.

## fedlp additions for MIP

These live in `lp_module.cpp` and `primal.hpp`, with tests in
`tests/test_fedlp_rows.py`:
- **Ranged rows:** `Solver.ranged(lo, hi)`. An L row's logical is bounded
  to [0, hi − lo].
- **`add_rows` / `remove_rows`:** the model is rebuilt with the same column
  ids, options and basis, and new logicals basic, so the dual simplex
  re-solves.
- **`get_basis` / `set_basis`:** through `PrimalSimplex::warm_start`, which
  falls back to the crash when the basis is singular or the wrong size.
- **`basic_heads`, `tableau_row`, `logicals`:** for cut separation.
- **Options outside the simplex:** the façade owns the `Options`, so they
  survive rebuilds.
- **A dual-simplex robustness fix.** An overflowed DSE weight scored its
  violated row 0, and the dual declared optimality over rows violated by up
  to 32 (cold AF_N100_M10 LP). Weights now stay finite, a violated row that
  no score selects triggers exact weights, and the dual confirms optimality
  on a fresh factor.

- **Round 2:** a dual ratio test over compact candidate arrays with
  breakpoints taken in sample-quantile chunks (the heap over ~10 k
  breakpoints cost ~70 us a pivot; AF_N50_M5_R0's ratio test 4.9 -> 1.4 s,
  pos_congestion's replay 3.38 -> 2.86 s); partial pricing in phase 1;
  `Options.phase1_limit`; DSE weights saved with a basis
  (`get_dual_weights` / `set_dual_weights`), where every restore had cost
  the next dual solve an O(m^2) exact initialisation - most of strong
  branching's time on AF_N50_M2.
- **Infeasibility proofs and a time limit.** A dual row with no entering
  column, rechecked on a fresh factor, proves the LP infeasible. Before, the
  proof went to primal phase 1, which cycled for 8 M pivots on a csched008
  node LP. `Options.time_limit` caps a solve's wall clock, and the MIP passes
  its deadline to every LP. A singular refactorisation repairs the basis
  with logicals instead of failing.

## Benchmarks

`scripts/mip_bench.py`: one thread per solver (fedlp's included), relative
gap 1e-4, one pinned subprocess per run. HiGHS is 1.16 and Gurobi 12.
Times are shifted geometric means (shift 1 s; unsolved counted at the
limit). Labels `k20_v4`, `k50_mip_v4` (v2: before this round).

| Set | Limit | fedhpc.mip v2 | fedhpc.mip v4 | HiGHS | Gurobi |
|---|---|---|---|---|---|
| Kramer TI + AF, N = 20 (18) | 60 s | 18/18, 0.94 s | **18/18, 0.74 s** | 18/18, 1.40 s | 18/18, 0.48 s |
| Kramer TI + AF, N = 50 (18) | 120 s | 13/18 | 14/18 | 14/18 | 17/18 |
| MIPLIB scheduling + packing (10) | 120 s | 0/10 | 0/10 | 1/10 | 5/10 |
| N = 50 and MIPLIB together (28) | 120 s | 13/28, 31.6 s | 14/28, **27.9 s** | 15/28, 30.3 s | 22/28, 12.0 s |

v5 (`k50_mip_v5`, the faster dual pivot below): 14/28 at 28.1 s, N = 20
18/18 at 0.75 s; the unsolved Kramer instances end closer (AF_N50_M2_R0
0.13 %, TI_N50_M2_R0 0.095 %), mcsched at 212,920 (optimum 211,913).

**v6** (`k20_v6`, `k50_mip_v6`, `k100_v1`, `general_v2`: reduced-cost
fixing and restarts, deeper presolve, c-MIR with variable bounds, batched
crossings, the feasibility-check fix):

| Set | Limit | fedhpc.mip v6 | HiGHS | Gurobi |
|---|---|---|---|---|
| Kramer N = 20 (18) | 60 s | **18/18, 0.65 s** | 18/18, 1.40 s | 18/18, 0.48 s |
| Kramer N = 50 + MIPLIB sched/pack (28) | 120 s | 14/28, **23.8 s** | 15/28, 30.3 s | 22/28, 12.0 s |
| Kramer N = 100 (18, new) | 120 s | **10/18**, 47.8 s | 6/18, 65.8 s | 11/18, 26.1 s |
| MIPLIB general (24, new) | 60 s | 1/24 | 12/24 | 14/24 |

- Kramer N = 50: AF_N50_M5_R4 6 s (v5 23 s), TI_N50_M5_R0 14 s, TI_N50_M5_R4
  16 s; TI_N50_M2_R4 ends at 156,051, Gurobi's value at its limit.
- Kramer N = 100: **TI_N100_M2_R0 470,664 at 0.42 % against Gurobi's
  604,220 at 22 %** (HiGHS: no incumbent); TI_N100_M2_R9 and TI_N100_M5_R9
  level with Gurobi (58 s, 21 s); HiGHS solves none of the TI models.
- MIPLIB general: the engine's weakest family - fixed charge and network
  design need flow-path and network cuts, the knapsack families stronger
  MIR; presolve depth changes little there yet (A/B in `general_v1`).

**v9** (`k20_v9`, `k50_mip_v9`, `k100_v4`, `general_v5`: clique table,
Feasibility Jump, propagation conflicts, the Gomory support fix, the
adaptive cut loop, node-LP failure recovery):

| Set | Limit | fedhpc.mip v9 | v6 | HiGHS | Gurobi |
|---|---|---|---|---|---|
| Kramer N = 20 (18) | 60 s | 18/18, 0.71 s | 0.65 s | 18/18, 1.40 s | 18/18, 0.48 s |
| Kramer N = 50 + MIPLIB sched/pack (28) | 120 s | 14/28, 24.0 s | 23.8 s | 15/28, 30.3 s | 22/28, 12.0 s |
| Kramer N = 100 (18) | 120 s | 10/18, 53.5 s | 47.8 s | 6/18, 65.8 s | 11/18, 26.1 s |
| MIPLIB general (24) | 60 s | 2/24, mean gap 0.28 | 1/24, 0.29 | 12/24, 0.11 | 14/24, 0.09 |

On the general set the incumbents moved most: mas74 11,891 (HiGHS
12,015), mas76 at the optimum, gen-ip054 6,854 (HiGHS 6,856), neos-911970
57.2 (was 74 at the root), exp-1-500-5-5 and pg solved. The scheduling sets
keep v6's level: Feasibility Jump and the long cut loop are off when a
scheduling structure is detected (they cost AF_N20 1.3 s for nothing), and
the primal root no longer crashes from a Feasibility Jump point (65 s
against 0.6 s on TI_N50_M2_R9).

**v10: smarter Gomory, a cut-loop controller, start-time branching**
(`k20_v10`, `k50_mip_v10`, `k100_v5`, `general_v6`):
- *Gomory*: a cut is too dense only beyond max(1,000, half the columns,
  twice the model's longest row) - a model-relative rule (arc-flow: 27 k
  against 800-entry job rows, still rejected); implied integers are source
  rows too; each cut carries its Chvatal-Gomory rank (a cap of 4 halved
  neos-911970's root closure, so the cap defaults to off).
- *When to keep cutting* (`_CutProgress`): a round is progress if the
  unrounded bound rose by at least 2 % of the mean gain per round, or the
  fractional count fell 5 % below its best, or the LP point moved (L1 on
  integers >= 0.1 x the fractional count: on degenerate LPs cuts walk the
  optimal face before the bound moves). Patience 10 rounds on small cheap
  LPs (80 at most), 4 otherwise (20 at most), within the time share.
- *Root closure* (the general set, one node): neos5 25.8 % (HiGHS 15.9),
  pg 99.2 (97.1), pg5_34 98.5 (98.8), neos-911970 79.1 (94.9), mas76 8.9
  (15.2), binkar10_1 59.8 (61.1), mik-250-20-75-4 77.6; TI_N50_M5_R4
  82,068 against Gurobi's root 82,056.
- *End to end* at 60 s the general set does not move (2/24, mean gap 0.30
  against 0.28): the longer loops take time the tree and heuristics had
  (timtab1 loses its incumbent; gen-ip002 finds the optimum, -4,783.73,
  where HiGHS ends at -4,766). The scheduling sets are unchanged (N = 20
  0.72 s, N = 50 25.4 s, N = 100 10/18).
- *Start-time branching* (`time_branching`, off): on TI with >= 1 job rows
  and monotone capacity rows it is a partition of every optimum (tested
  against enumeration). Mixed on TI N = 50: TI_N50_M2_R4's bound 155,747
  against 155,675, but TI_N50_M5_R0 2,479 nodes against 6 - branching on
  every spread job is too aggressive; a hybrid with variable branching is
  the next try.
- *Findings*: the zero-half separator's reach (rows, columns, work) is not
  what limits AF: at the dual's optimal vertex of AF_N50_M5_R4 it finds no
  cut, at the primal's 3 - the vertex decides (separation at a second
  optimal vertex is a candidate). p200x1188c's links carry a uniform big-M
  (3,950) that propagation cannot tighten (every node has in- and
  out-arcs): the root gap HiGHS and Gurobi close there needs path
  (multi-node) cuts.

**v12: the N = 100 roots, the bound bug, chained restarts** (`k20_v12`,
`k50_mip_v12`, `k100_v7`, `general_v7`):
- *Bound reporting*: a restart's sub-solve stopped before its own root LP
  reported -inf, which replaced the parent's root bound (TI_N100_M5_R0
  ended with no bound); the result now takes the larger of the two.
- *Structure after presolve*: one doubleton substitution merged two arcs of
  AF_N100_M5_R4 into one pointing backwards, the flow network was no longer
  a DAG and list scheduling never ran; the structure is now detected on the
  original problem when the presolved one fails, schedules mapped back
  through postsolve.
- *The N = 100 root LP*: the cold dual costs 0.7-3 ms a pivot there
  against the primal's 0.12-0.3 ms (Gurobi's primal: 0.08 ms), so the
  primal's phase 1 gets 12 x rows pivots on LPs 60x wider than tall and 10 %
  of the time limit; past that budget in phase 1 the dual takes over, in
  phase 2 the primal goes on (AF_N100_M5_R0 12.9 s against 84 s;
  AF_N100_M2_R9 optimal in 28 s, which the pivot cap alone lost).
- *Cut loop budget*: the next round is expected to cost the last one, and
  separators get the remaining budget as deadline (Kramer N = 50 M = 2 ran
  24-33 s of cuts against a 12 s share).
- *Restarts chain* up to 3 deep and are also taken in the first 500 nodes.
- *Sub-MIP budgets* (RENS/RINS 2,000 nodes, RINS 25 %): A/B worse on
  glass4, beasleyC3, mc11, 50v-10; kept as they were.

| Set | Limit | fedhpc.mip v12 | HiGHS | Gurobi |
|---|---|---|---|---|
| Kramer N = 20 | 60 s | 18/18, 0.72 s | 18/18, 1.40 s | 18/18, 0.48 s |
| Kramer N = 50 + MIPLIB | 120 s | 14/28, 25.0 s | 15/28, 30.3 s | 22/28, 12.0 s |
| Kramer N = 100 | 120 s | 10/18, 52.8 s, mean gap 1.2e-3 | 6/18, 65.8 s, 0.54 | 11/18, 26.1 s, 6.8e-2 |
| MIPLIB general | 60 s | 2/24, mean gap 0.29 | 12/24, 0.11 | 14/24, 0.09 |

Every Kramer N = 100 instance now has an incumbent within 0.45 %; on
AF_N100_M2_R0 (470,823 against Gurobi's 1,119,316) and TI_N100_M2_R0
(470,688 against 604,220) fedhpc.mip ends far ahead of Gurobi.

The conversion to a C++ core with Python as the wrapper is planned in
[`CPP_PLAN.md`](CPP_PLAN.md).

**A correctness fix.** `MipProblem.violations` computed a one-sided row's
infinite side as -inf / inf = NaN, and np.maximum then hid the other side's
violation: a violated <= row read as satisfied. On neos859080 (infeasible)
the feasibility pump's point was accepted and the solve reported "optimal
0". Earlier benchmark objectives all matched the reference solvers, so no
reported optimum was wrong; the check is now NaN-free and tested.

Every Kramer N = 50 instance now has an incumbent; the four unsolved ones
end at gaps of 0.22-0.28 % (v2: no incumbent at all). On TI_N50_M2_R4
fedhpc.mip (156,091) and Gurobi (156,051) both hit the limit; HiGHS is at
313,608. Every objective matches the reference solvers' and MIPLIB's.

| Instance | v2 | v4 | HiGHS | Gurobi |
|---|---|---|---|---|
| TI_N50_M2_R9_1 | 18 s | 12 s | 84 s | 24 s |
| TI_N50_M5_R9_1 | 6 s | 4 s | 34 s | 7 s |
| TI_N50_M5_R4_1 | limit | 33 s | 59 s | 7 s |
| TI_N50_M2_R0_1 | no incumbent | 0.22 % | 43 % | 30 s |
| AF_N50_M5_R0_1 | 53 s | 11 s | 24 s | 6 s |
| AF_N50_M2_R0_1 | no incumbent | 0.25 % | 1.8 % | 52 s |

**Where the time went, and what changed it** (per-phase `stats["time"]`):
- cold root LPs: TI_N50_M2_R0 from over 116 s to 8 s (network form,
  primal with partial pricing), AF_N50_M2_R0 from 66 s to 8 s;
- root cuts: 18-25 s of Python per round to under 1 s (vectorised GMI and
  pool);
- strong branching: the O(m^2) DSE re-initialisation per restore removed;
- incumbents: list scheduling within 0.1-0.4 % of the optimum at the root
  (TI and AF), where fix-and-propagate and the dives found none.

**Where it is behind.** Node LPs and strong branching are 70-90 % of the
time on the unsolved Kramer instances: AF child LPs take 100-11 k dual
pivots at ~0.45 ms each (about 3x Gurobi's). Path variance is large:
TI_N50_M5_R0 took 15 s in one version and 118 s in the next from a
different root vertex (6 against 206 nodes). On MIPLIB: physiciansched's
root LP does not finish, and csched, gfd, lectsched and the fhnw bin
packing find no incumbent.

## Profiling

`scripts/profile.py` (perf from the system; py-spy and pybind11 are dev
dependencies):

- `build timers|perf|native`: standalone `_fedlp`/`_fedmip` builds
  (fedlp's phase timers; frame pointers and symbols; `-march=native`),
  selected per run with `--build` (via `FEDLP_DIR`).
- `mip FILE -t 60 --build timers`: per-phase wall time and pivots of the
  MIP (`stats["time"]`, `stats["pivots"]`; nested phases such as `cmir`
  inside `root_cuts` overlap) and fedlp's timers and per-pivot sizes
  summed over every LP solve (`stats["fedlp"]`).
- `lp FILE "" "dual=0,partial_min_cols=2000" --build timers`: the root LP
  under option sets.
- `perf FILE --build perf`: perf record with Python's perf trampolines; time
  by component (interpreter, fedlp, fedmip, NumPy/SciPy, libc, kernel) and
  the top symbols; `perf report -i results/profile/<label>/perf.data` for
  more (`perf annotate` for instruction-level hot spots).
- `pyspy FILE --build perf`: py-spy --native stacks, the native time
  attributed to its innermost Python frame.

## Architecture and current limitations

The production solve runs in C++ from presolve through the search and
postsolve. Python provides the model interface and callbacks, plus reference
implementations for component tests. Older profiles of the retired Python
node engine do not describe the current engine; see [CPP_PLAN.md](CPP_PLAN.md)
for the migration and subsequent measurements.

FedMILP has event-driven propagation, presolve with probing and substitutions,
a clique table, root cuts and optional tree cuts, propagation conflicts and
LP dual proofs, symmetry detection with orbital and orbitope fixing, reliability
branching, and root and tree restarts. Its heuristics include Feasibility Jump,
rounding, dives, the feasibility pump, RENS, RINS and scheduling heuristics.
FedLP supplies scaled simplex and an interior-point root option with crossover.
Some techniques are selective or optional; the options in `solver.hpp` are the
source of truth for their defaults.

The remaining limitations are about both coverage and effectiveness:

- **Large LPs:** cold-start method selection, dual phase I for starts that
  cannot be made dual feasible by bound flips, factorization stability and
  expensive FTRAN/PRICE operations remain important. Warm LP performance does
  not imply the same performance on large cold roots.
- **Tree cuts:** separation and ageing exist, but queue-based separation is
  off by default. Extra rows can increase node-LP work enough to outweigh the
  stronger bound; cut locality, row lifetime and their effect on stored bases
  need better management.
- **Presolve and cuts:** more effective aggregation and bound strengthening,
  and stronger flow-cover and network-oriented separation, could improve
  particular model classes. Existing path and tableau cuts already help;
  more cuts do not always make a solve faster.
- **Search and parallelism:** branching, heuristics and symmetry handling are
  present but less extensive and adaptive than in mature solvers. Worker tasks
  can use threads; there is no parallel branch-and-bound tree or concurrent
  root portfolio. Work-based phase budgets improve reproducibility, subject
  to the wall-clock limit and the accuracy of work estimates.
- **Model coverage:** the solver targets linear MILP. Indicators, SOS,
  semi-continuous variables and quadratic or general constraints are not a
  comparable native modelling interface; the MPS reader rejects SC bounds.

The current comparison and priorities are in [FEATURE_GAPS.md](FEATURE_GAPS.md).
The latest recorded MIPLIB v71 run in [CPP_PLAN.md](CPP_PLAN.md) solved 41 of
240 instances in 60 seconds, versus 66 for HiGHS and 109 for Gurobi in that
comparison. These numbers describe that particular benchmark and configuration,
not every workload.

## Development priorities

1. Maintain independent solution, bound and postsolve regression checks,
   especially for numerical tolerances and interrupted solves.
2. Improve cold-root LP choice, dual startup and factorization robustness;
   profile FTRAN and PRICE on representative large LPs.
3. Control tree cuts by their benefit and downstream LP cost, including row
   lifetime and basis restoration; test both gains and regressions.
4. Use model-class benchmarks and ablations to target presolve, separator,
   heuristic and search improvements. Evaluate parallel PRICE before a
   parallel tree, with deterministic candidate ordering and a serial fallback.
