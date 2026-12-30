# fedlp — a simplex for column generation masters

`fedhpc._fedlp` solves the restricted master LPs of `fedhpc.bpc`
(`PricingOptions(master="fedlp" | "auto" | "gurobi")`). It is not a
general LP solver. It targets what branch and price needs and Gurobi is not
built for:

- many re-solves of one LP as columns arrive;
- few rows (tens to a few hundred) and many sparse columns;
- heavily degenerate set-partitioning structure.

## Layout

| File | Role |
|---|---|
| `model.hpp` | `Model`: the column store, plus an append-only row-wise copy for pivot rows. Row logicals are columns `0..m-1`, so slacks and structurals are handled alike. Columns can be appended, tombstoned and have their bounds changed. |
| `dense_inverse.hpp` | `DenseInverse`: an explicit B^-1 (Gauss-Jordan refactorisation, rank-1 updates). The sparse-row update and an AVX2 clone of the dense one are picked at load time. |
| `factor.hpp` | `BasisFactor`: the factor interface (factorize, which may reorder the basis positions, plus ftran, btran, row, update, which may report failure). `DenseFactor` wraps the explicit inverse; `SparsePFI` is a product-form inverse. |
| `lu_ft.hpp` | `LuFT`: sparse LU with Forrest-Tomlin updates (see below). `Options.factor` picks a factor: by default dense up to `dense_max_rows` = 128 rows, the LU above. |
| `primal.hpp` | `PrimalSimplex`: the algorithm. |
| `lp_module.cpp` | `Solver`: the Python façade. It does batch CSC column adds from numpy, and returns duals, primal values, reduced costs, basis status and stats. Solves release the GIL. |

## Algorithm

Bounded primal simplex, warm-started across column additions: appended
columns keep the basis primal feasible, so nothing is refactorised and
duals, reduced costs and weights carry over.

- **Pricing.** Devex (Harris 1973; Forrest & Goldfarb 1992). Reduced costs
  and weights are maintained through the pivot row.
- **Hybrid pivot rows.** The pivot row is computed row-wise from the
  nonzeros of `e_r' B^-1` when that is sparse (Hall & McKinnon
  hyper-sparsity, as in HiGHS). Otherwise it is computed column-wise, fused
  with the reduced-cost and weight updates and the choice of the next
  entering column.
- **Sifting.** Pivots and pricing see the basic columns plus a working set:
  the new columns and the recently attractive ones, capped at
  `max(work_min, work_per_row * m)`. Frozen columns are priced only when the
  working set is optimal. Exact: optimality is declared only after a fresh
  pricing pass over every column. In column generation almost all old
  columns never re-enter, so this cut LP time 2-4x at an unchanged pivot
  count.
- **Ratio test.** Harris two-pass test with bound flips. A leaving variable
  that overshoots its bound has the bound shifted, never a backward step
  (Koberstein 2005).
- **Degeneracy.** A streak of degenerate pivots, counted across the rounds
  of a solve, relaxes the bounds degenerate basics sit on by random amounts
  of about 5e-7. At optimality the true bounds are restored. Any residual
  infeasibility goes to a sum-of-infeasibilities phase 1, with the violated
  bound as the breakpoint; then phase 2 runs again.
- **Tolerances.** The dual tolerance of column j is
  `1e-9 (1 + |c_j|) + 1e-14 |y|_inf (1 + nnz_j)`. The second term is the
  rounding of `c_j - y'a_j` when big-M artificials make the duals large.
  Without it, cancellation noise of 1e-8 made a trap master ping-pong
  between rounds.
- **Stability.** The pivot element is compared as computed by row and by
  column, and a disagreement triggers refactorisation. There is also a
  fixed refactorisation interval: 200 pivots dense, 64 etas sparse.
- **Dual steepest edge** (`Options.dual_pricing` = 1, the default;
  Forrest & Goldfarb 1992). The leaving row maximises violation^2 / beta_i,
  with beta_i ~ |e_i' B^-1|^2. After a pivot, one extra FTRAN of the pivot
  row gives tau = B^-1 rho_r, and the update runs over alpha's nonzeros.
  Weights start at 1 and survive refactorisation, except under the product
  form, which reorders positions. On 300-step branching dives over recorded
  masters, with the same bound changes for both rules and the same
  objective at every step, it beat dual Dantzig by 18-42 % in time:

  | Master | Dantzig | DSE |
  |---|---|---|
  | M5N50_1 | 3.63 s | 2.83 s |
  | M8N40_1 | 0.226 s | 0.155 s |
  | M2N30_1 | 0.176 s | 0.103 s |
  | M2N20_3 | 0.107 s | 0.088 s |

- **Weights of added rows** (`Options.dse_new_rows`, on). A row added to a
  basis leaves the old rows of B^-1 as they were, so their DSE weights
  stand; the new logical's is 1 + |a_B B^-1|^2, one BTRAN per row. It was
  set to 1 (as HiGHS does) with the set still marked exact. Twelve MIPLIB
  models, four row and column orders, equal work: 17 % fewer dual pivots per
  node LP after a jump in the tree, 8.5 % fewer after a plunge. Time to
  solve did not change measurably (64 pairs).
- **Frozen basis** (`Options.freeze_basis`, on). `freeze()` copies the
  factor, x_B, duals, reduced costs and DSE weights; `unfreeze(id)` puts
  them back bit for bit, or returns false when a bound, a cost or the
  columns differ from then. fedmip's strong branching returns to the parent
  this way after each trial, where updates or a refactorisation and fresh
  x_B, y and d were needed. The factor is refreshed before the copy: from an
  aged one every trial paid for its updates and refactorised early. One
  copy at a time, about the factor's memory again; not for the product form.
  Eight row and column permutations of five MIPLIB models at equal work:
  5-9 % less time on each, tree sizes level.

- **Bound-flipping dual ratio test** (`Options.bfrt`, on; Fourer 1994,
  Maros 2003 ch. 10, Koberstein 2005). Breakpoints are sorted. Boxed
  columns are flipped past while row r's violation, the slope, stays
  positive. The breakpoint that ends it enters, chosen Harris-style among
  those not flipped, and the flips reach x_B through one FTRAN. On the
  boxed tests it cut dual pivots from 721 to 443. Masters have
  [0, inf) columns, so in branch and price it rarely triggers.
- **Dual cost perturbation** (`Options.dual_perturb`, on, 1e-6 relative).
  Before the dual phase, each nonbasic structural's cost moves away from
  zero in its feasible direction. The true costs, duals and reduced costs
  come back afterwards, and the primal path cleans up. On 300-step
  branching dives it gave the same objectives at every step and was:
  - M5N50_1 2.76 -> 2.05 s, M8N40_1 0.29 -> 0.15 s;
  - level on M2N30_1 and M2N20_3.

  bpc suites are level cold (hard 6.30, gap 5.05, base 2.83 s). With
  warm nodes, gap explores 61 nodes instead of 57: a different optimal
  dual among the degenerate ones steers branching. That gives 5.0-5.16 s
  against 4.65 s, and warm nodes stay off.
- **Threaded column-wise pivot row** (`Options.threads` = 4,
  `parallel_min_nnz` = 100 k; `parallel.hpp`). It runs on a persistent
  spin-then-sleep pool. Entering-column ties go to the lowest index in
  serial and parallel alike, so the pivot path does not depend on the
  thread count. pos_congestion's anchor: column-wise pass 3.9 -> 1.8 s
  (4 threads) -> 1.2 s (8), total 12.3 -> 10.1 -> 9.5 s. Masters below
  the threshold, all of branch and price's, never touch the pool.
- **Dual simplex for large masters** (`Options.dual_flip`, on from
  `dual_flip_min_rows` = 3000 rows). It is for lpfirst's masters, whose
  placement columns are bounded by their job's count. A re-solve that
  starts dual infeasible, after column generation or an objective switch,
  is handled like this:
  - every dual-infeasible column flips to its other bound, the bound-
    flipping dual phase 1 for boxed LPs (Koberstein 2005), and the dual
    simplex runs;
  - the dual uses DSE, BFRT and cost perturbation, then the primal cleans
    up.

  What made it competitive on pos_congestion's re-solves (recorded LP
  sequence, identical for every run):
  1. **Exact initial DSE weights** (`dse_exact`): ||e_i' B^-1||^2, one
     BTRAN per row, whenever the dual starts from a basis it did not
     build. Weights follow their columns through refactorisations and
     stay valid across dual re-solves; a primal pivot invalidates them.
     Unit weights pick rows whose e_r' B^-1 is dense, with 2.8 k nonzeros
     of 4.5 k rows; exact ones pick sparse ones, with 187. The result:
     128 k pivots in 77 s became 35 k pivots in 3.8 s, for 0.03 s of
     initialisation.
  2. **BFRT through a min-heap** instead of a sort. Only the breakpoints
     passed, and the Harris group after them, are popped. The ratio test
     fell from 62 to 24 s at 128 k pivots.
  3. **Hyper-sparse LU solves** (from 1000 rows; `lu_ft.hpp`):
     - U and U' by the reach of the right-hand side, through a DFS in
       reverse postorder (Gilbert & Peierls 1988);
     - L' in scatter form over a row-wise copy of L, popped from a max-
       heap of eta indices;
     - R and R' by pattern.

     FTRAN with a known input pattern (DSE's tau, the flips' column) and
     e_r's BTRAN skip their O(m) scans, and the factor reports output
     patterns (`last_nz`, `inplace_nz`, `row_nz`). Below 1000 rows the
     dense loops win, and the patterns' different summation order changed
     B&P trees (M8N40_1: 5 -> 13 nodes), hence the gate.
  4. **No O(m) passes per pivot.** A per-position infeasibility array is
     updated where x_B moves, and |y|_inf is exact and incremental (a full
     pass only when the entry holding the maximum shrinks).
  5. **`dual_refactor_interval`** = 200 (3.54 s at 100, 3.24 s at 200;
     300-600 lose: 3.55-4.01 s).
  6. **A nonbasic-first row copy for PRICE** (`dual_row_copy_min_rows` =
     1000). Each row's nonbasic entries come first, with a count, so the
     row-wise pivot row reads no basic or removed columns and tests no
     statuses. It is built per dual phase (O(nnz)) and kept by swapping a
     column's entries across each row's boundary when it enters or leaves
     the basis, as in HiGHS. On the 7-solve recording PRICE fell
     0.60 -> 0.34 s and the total 3.58 -> 3.32 s, on the same pivot path.

  Results: pos_congestion's re-solves went 9.5 -> 3.3 s on its 7-solve
  recording, against HiGHS's 3.4 s and Gurobi's 1.3 s. Its anchor end to end went 17.8 -> 11.7 s
  total, against Gurobi's 9.6 s. Tested by `test_large_boxed_master_
  hyper_sparse_dual` (3100 rows, against Gurobi) and the boxed tests.
- **Sparse vectors.** The factor reports the nonzero pattern of
  alpha = B^-1 a_q (the LU collects it in its back-substitution), and the
  ratio test and x_B updates loop over it. e_r' B^-1's pattern drives the
  row-cost estimate, the row-wise pivot row and the dual update. The
  pivot's ratio test breaks |alpha| ties toward the lowest position,
  whatever order the pattern lists them in. Ties at 1 are everywhere in set
  partitioning, and leaving the order to the pattern sent rm_M8N40_1's
  column generation from 137 to 542 iterations.
- **Phase timers** compiled in with `-DFEDLP_PROFILE` (`stats()["t_*"]`).
- **Dual simplex** (`Options.dual`). When a solve starts primal infeasible
  but dual feasible, a bounded dual simplex runs first. That is the case
  when bounds changed and nothing was appended, as in a re-targeted
  branch-and-price node. It uses dual Dantzig rows, a Harris two-pass dual
  ratio test, and pivot rows over every column (no sifting). Violations no
  pivot can repair, below `feas_accept` = 1e-7, are rounding and get
  snapped. A dual ray hands over to phase 1, which proves infeasibility
  reliably: a tiny violation once looked like a ray.
- **Final confirmation by residuals** (`residual_tol` = 1e-11; 0 restores
  the old final refactorisation). Before declaring primal feasibility (the
  dual) or optimality (phase 2) after updates, x_B, y and every reduced
  cost are recomputed from the current, updated factor. The residuals
  |b - Ax| and |c_B - B'y| must be within `residual_tol` of
  1 + max(|b|, |x_B|) and 1 + max(|c_B|, |y|); otherwise the solve
  refactorises as before. The recomputation is what removes the drift
  (with big-M costs in c_B the carried d once hid an improving column,
  2e-7 relative suboptimality with the LU), and a factor gone inaccurate
  shows in the residuals. The refactorisation was one factorization per
  node LP in branch and bound, 34 % of gen-ip054's cycles. The factor now
  lives across solves until its interval, and `refresh_factor()` gives a
  fresh one on demand: GMI separation calls it, since tableau rows from an
  updated LU are noisier.
- **Certified infeasibility.** An infeasibility verdict, from the dual's
  ray (e_r' B^-1) or from phase 1 (c1' B^-1), is checked on the model's own
  data before it is returned. The Farkas vector y combines the rows into
  sum_j (y'a_j) z_j = y'b over every column, logicals included, and the
  left side's range over the true bounds must miss y'b by more than 1e-9
  of the magnitude of the terms at that end of the range, plus the rounding
  of the products y'a_j. (One magnitude for both ends let the unused end
  veto valid proofs: ns1952667's node LPs.) The check uses no factor, so a basis lost to
  rounding cannot pass it. A failed check (`uncertified_infeasible`) sends
  the solve to the primal from the slack basis; a second failure returns
  NUMERICAL rather than a wrong INFEASIBLE. MIPLIB's
  neos-3656078-kumeu and satellites2-60-fs had been reported infeasible
  from bases with x_B around 1e12.
- **Scaling** (`scale`: 1 on, 0 off, -1 unset, which is off here and on in
  fedmip's LPs; `scale_min_ratio` = 16). At the first solve or basis
  install, row and column factors are computed from four geometric-mean
  passes and rounded to powers of 2, so scaling is exact. They are applied
  when the matrix's |a| range exceeds `scale_min_ratio`, by rebuilding the
  model. The façade takes and returns model units throughout: bounds,
  costs, x, logicals, duals (y = R y'), reduced costs (d = d' / c_j),
  tableau rows (times v_h / v_j) and exported models. Later columns and
  appended rows get their own factors. kumeu's root LP: 9.2 k pivots
  scaled, against 38.8 k unscaled after a false ray.
- **Warm starts by factor updates** (`warm_max_updates` = 50; 0 always
  refactorises). `set_basis` reaches a basis that differs from the current
  one in k columns, k within `warm_max_updates` and the interval left, by k
  FTRANs and updates: each entering column takes the leaving position with
  the largest |alpha|. A weak pivot (below 10 `pivot_tol` or 1e-8 of the
  column) or a refused update falls back to the refactorisation. Positions
  are kept, so an identical basis also keeps exact DSE weights. Branch and
  bound restores the parent after each strong-branching child and dive.
  Stats: `warm_updated`, `warm_update_pivots`, `warm_refactored`,
  `residual_checks`, `residual_refactors`.
- **Crash hint** (`Solver.set_crash_hint`). Columns of a known feasible
  solution take equality rows first in the crash. lpfirst passes its
  incumbent, a feasible start without artificials: pos_congestion's anchor
  went from 105.6 k to 49.8 k iterations.
- **LU with Forrest-Tomlin updates (`LuFT`).**
  - Factorisation is left-looking over the basis columns, sparsest first,
    with threshold pivoting. It is hyper-sparse: each column's nonzero
    pattern is tracked, and L etas are applied through a min-heap of the
    touched pivot rows.
  - U is stored by rows and by columns, so BTRAN is row-oriented and skips
    zeros.
  - An update moves the leaving position's spike to the end of the order
    and eliminates its pivot row into one row eta. It refactorises when the
    determinant check (new diagonal = alpha_r times the old one) fails or a
    multiplier exceeds 1e4.
- **Sparse factor (`SparsePFI`).** Left-looking Gauss-Jordan in product
  form over the basis columns, sparsest first: the master's slacks,
  artificials and null columns give trivial etas, so only a small bump
  fills in. Pivot rows use threshold partial pivoting (at least 0.1 of the
  column maximum), the sparsest row among those. FTRAN skips every eta whose
  pivot entry is zero, a hyper-sparse solve. A pivot appends one eta, which
  is O(nnz(alpha)) against the explicit inverse's O(m^2).

## Validation

- **`tests/test_fedlp.py`, 64 tests against Gurobi.** Each checks the
  optimal objective and the optimality certificate (primal feasibility,
  dual signs, reduced-cost signs at bounds). The cases are random LPs,
  degenerate masters re-solved as columns arrive, removals and bound
  changes, and infeasible and unbounded LPs.
- **`tests/test_bpc_fedlp.py`, branch and price with fedlp masters.** It
  finds the same optima as with Gurobi masters under weights, bound rows,
  lex-min and fixed costs (the published Rm optimum). It finds the same
  Pareto front, and checks the `auto` selection.
- **Recorded RMP sequences** of four Rm solves (`scripts/bpc_bench.py`
  instances), solve by solve:
  - every objective agrees with Gurobi's;
  - the one 1.8e-6 difference was Gurobi's tolerance: a tight fresh Gurobi
    solve agrees with fedlp.

  | Master | Rows | Gurobi | fedlp | Speed-up |
  |---|---|---|---|---|
  | rm_M2N30_1 | 94 | 1.01 s | 0.17 s | 5.9x |
  | rm_M2N20_3 | 64 | 0.87 s | 0.14 s | 6.4x |
  | rm_M5N50_1 | 310 | 1.13 s | 0.39 s | 2.9x |
  | rm_M8N40_1 | 376 | 0.51 s | 0.34 s | 1.5x |

  About half as many pivots as Gurobi on each.
- **End to end** (`bpc_bench.py`, `master="auto"` against `"gurobi"`):

  | Suite | Gurobi | auto | Change |
  |---|---|---|---|
  | hard | 8.84 s | 7.24 s | -18 % |
  | gap | 6.71 s | 5.45 s | -19 % |
  | base | 3.68 s | 2.84 s | -23 % |

  trap_medium's Pareto front is identical, in 0.87 s instead of 1.40 s.

- **End to end with the sparse factor**, every master on fedlp
  (`lpf2_*`):

  | Suite | Gurobi | fedlp | Change |
  |---|---|---|---|
  | hard | 8.84 s | 6.90 s | -22 % |
  | gap | 6.71 s | 4.85 s | -28 % |

  The LP of rm_M10N50_1 (570 rows) went from 0.74 s with the dense
  inverse to 0.40 s, level with Gurobi; `auto` now covers masters up to
  2000 rows.

- **lpfirst masters** (`LPFirstOptions(lp_backend="fedlp")`, opt-in). The
  964-job trace's masters (~1.5 k rows) take 0.59 s of LP with the LU,
  against 1.02 s with Gurobi and 1.94 s with the product form: the five
  bench solves 9.07 -> 7.81 s. pos_congestion's (4.5 k rows, ~35 k
  columns) stay about 9x slower than Gurobi, from the per-pivot dense O(m)
  work. All results are exact.
- **bpc with the LU as the default sparse factor** (`lplu_*`):

  | Suite | Gurobi masters | fedlp |
  |---|---|---|
  | hard | 8.84 s | 6.33 s |
  | gap | 6.71 s | 4.95 s |
  | base | 3.68 s | 2.84 s |

## Round 2 (MIP root and node LPs)

- **Ratio test over compact candidates.** The dual's breakpoints go into
  SoA arrays branch-free (column, signed reduced cost, |alpha|), without a
  division per candidate (t <= theta tested as d <= theta |alpha|); they
  are walked in chunks bounded by quantiles of a 64-point sample, so the
  first chunk (~K/64 of the smallest) is usually all a pivot reads. On
  Kramer's arc-flow masters (20-56 k entries a pivot row) the ratio test
  went 4.9 -> 1.4 s (AF_N50_M5_R0, same pivots); pos_congestion's replay
  3.38 -> 2.86 s.
- **DSE weights with the basis** (`dual_weights`, `set_dual_weights`):
  branch and bound restores them with a node's basis instead of paying
  the exact initialisation (a BTRAN per row) at every restore.
- **Partial pricing in phase 1** (with `partial_min_cols`): a phase-1
  pivot priced all 163 k columns of AF_N50_M2_R9 (0.85 ms a pivot).
- **`phase1_limit`**: the MIP root tries the primal first on wide LPs and
  falls back to the dual past it.
- **The dual pivot, profiled** (`scripts/profile.py`; AF_N50_M2_R4's node
  LPs: rho 44 % dense, pivot rows of 85 k entries over 100 k columns):
  - *Fused column-wise PRICE.* The candidates of the ratio test are
    classified in the PRICE loop, which streams `st_`, `d_` in column
    order (the separate pass gathered them at the row's scattered
    entries); fixed columns are skipped (they never enter or flip; d is
    recomputed when the phase ends). Ratio test on AF_N50_M2_R0 11.0 ->
    2.9 s.
  - *AVX2 ELLPACK dot products.* perf stat showed 3.7 instructions a cycle:
    PRICE was instruction-bound, not memory-bound (a sign-packed +-1 copy
    that halved the bytes was slower and was reverted). A padded 3-wide
    ELLPACK copy (arcs, network-form columns, slacks and logicals have <= 3
    entries) computes four dot products a step with gathers and FMAs,
    dispatched at run time: PRICE -15 %.
  - *Density-predicted L' in BTRAN.* The scatter-form L' with its heap was
    6.7 % of the solve once rho ran dense; an exponential average of
    BTRAN's result density now switches to the plain pass above 10 %
    (HiGHS's approach).
  - Cold dual LPs: AF_N50_M2_R0 37.6 -> 29.1 s, AF_N50_M5_R0 4.60 ->
    3.82 s, TI_N50_M2_R0 20.3 -> 17.9 s; node pivots on AF_N50_M2_R4 ~600
    -> ~490 us. pos_congestion's replay unchanged (2.81 s); the 964-job
    replay 8.9 k -> 9.4 k pivots (FMA rounding changes the path).
  - `Solver.set_bounds_many`: a node's domain in one call;
    `solve_counted`: limits in, stats reset, (status, pivots, seconds) out,
    one crossing per solve.
- **Big LPs and the time limit.** Exact DSE initialisation is O(m^2) with
  this factor (each BTRAN clears and copies O(m) vectors): a basis of
  logicals now gets weight 1 directly, above `dse_exact_max_rows` (20 k)
  the dual starts from unit weights, and the exact pass checks the clock
  (gfd's 250 k-row root ran for hours). `out_of_budget()` reads the clock
  every 64 calls rather than every 64 pivots, and a dual that refactors 5
  times in a row without a pivot hands over to the primal
  (physiciansched3-3 ran 400 s past a 120 s limit).

## Barrier on large cold LPs

`barrier(time_limit)` runs Mehrotra's method with Gondzio correctors
(`ipm.hpp`), the push crossover (`primal.hpp`) and a simplex clean-up,
which alone certifies the answer. `ipm_info()` reports what was used.

- **Normal equations, three forms.** By rows (`A D A'`, supernodal
  Cholesky); by columns ("tall", `ipm_tall`), where `A D A'` is far larger
  than the columns' `K = D_x^-1 + A_x' S^-1 A_x`; CG where both direct
  factors are over the time-scaled operation cap. In the tall form the
  inequality logicals give S. An equality row has none: it gets a small
  delta, corrected by multiplier steps, then by GMRES where those stall
  above the target (nearly dependent equalities). Delta starts at 1e-8,
  rises x100 when the refinement diverges (ns1760995) and falls again
  after 5 calm factorisations. A tall run that still does not converge is
  repeated on the rows' form if its direct factor is within the caps.
- **The choice** compares an iteration's cost: factor flops over the
  threads there really are (the process's pool keeps its first size),
  assembly and solves at 18 flops an entry. Ordering and symbolic
  analysis stop once the running flops or entries pass the caps, or at 25 %
  (columns) or 40 % (rows) of the time limit.
- **The push's zero test** is relative to the costs, not to the largest
  reduced cost, which dependent rows can blow up (qap10: 1e7 against costs
  of 100). On the old scale s250r10's installed basis had 1e5 dual
  infeasibilities and took 9.4 k clean-up pivots; now 20 and 97.
- **Fallback.** When the barrier fails, the simplex gets the time left
  (`barrier_fallback`); before the CG form it gets a first try of
  `barrier_probe` of the limit. Neither applies when the caller bounds the
  barrier alone, as the MIP's root does.
- **Deadlines.** The crossover's basis factorisations, the first and the
  installing one included, stop at the time limit
  (`BasisFactor::set_deadline`): one of irish-electricity's ran 17 s past
  it. CG's basis preconditioner gets a quarter of the time left for its
  factorisation, else the diagonal one stays.

1e-7 tolerances, before -> after. "-" is unsolved at the limit (before,
the barrier alone had 80 % of it and the rest went unused):

| Model | Threads, limit | Before | After |
|---|---|---|---|
| neos-1122047 | 1, 60 s | - | 1.5 s |
| supportcase22 | 1, 60 s | - | 13.7 s |
| s250r10 | 1, 60 s | 50.2 s | 22.1 s |
| ns1760995 | 1, 60 s | - | 25.7 s |
| neos-5052403-cygnet | 1, 60 s | - | 26.3 s |
| supportcase10 | 4, 300 s | - | 46.1 s |
| opm2-z10-s4 | 4, 300 s | - | 102 s (76 s crossover) |
| ex10 | 4, 300 s | 71.4 s | **151 s** |
| physiciansched3-3 | 4, 300 s | - | - |

ex10 is a loss: CG happens to need few steps there, and the tall factor
(5.7e11 operations) is taken because it fits the time cap. Nothing in the
analysis tells the two apart yet.

Still open, besides ex10 and physiciansched3-3 (stalls with pinf 1e3):
opm2's dual push (127 k basics with a nonzero reduced cost), savsched1
(primal push, 1e5 pivots), supportcase19 (clean-up after the push) and
irish-electricity (short steps; gap 3e-3 at 99 iterations).

## Tried and rejected

- **Row-indexed R etas in FTRAN.** Each row listed the Forrest-Tomlin row
  etas it is an entry of, and a sparse FTRAN popped from a min-heap only
  the etas reading a nonzero. The total did not move (3.62 against 3.58 s
  without the row copy). R's share of the time doubled (2 -> 4.6 %): with
  at most `dual_refactor_interval` short etas, the plain pass over all of
  them costs less than the heap. Longer refactor intervals, which it was
  meant to enable, still lost. Reverted.
- **Lazy reduced costs.** Skipping columns by an exact drift bound skipped
  only 10-20 % of updates, since the worst-case bound is loose, and was
  slower overall.
- **Positive Edge.** Not implemented: after perturbation only 14-24 % of
  pivots are degenerate, below the 25 % where Towhidi et al. found it pays.

- **Warm-started tree nodes** (`PricingOptions.warm_nodes`, off). With
  the dual simplex they are level with rebuilding. With dual steepest edge
  as well:
  - gap tier (the most branching) 5.01 -> 4.65 s;
  - hard 6.24 vs 6.35 s;
  - base 2.84 vs 2.89 s.

  Even in total, so still off; it pays as trees deepen.
- **Partial pricing** (`Options.partial_min_cols`, off). Pricing sections
  of the working set from the duals, with no pivot row, halved the cost
  per pivot on pos_congestion's lpfirst masters but took 2.9x the pivots
  (Dantzig sections against Devex): 15.1 vs 11.5 s.
- **Working-set row lists for pivot rows.** On pos_congestion e_r' B^-1 is
  dense, so pivot rows touch most of the working set either way, and the
  lists made them slower (6.8 vs 5.2 s): reverted.
- **Multiple pricing** (`Options.mp_min_cols`, off; Orchard-Hays, Maros
  2003 ch. 9). A major iteration re-prices the working set and keeps the
  K best by Devex score; minor iterations pivot among those with one dot
  product each. On pos_congestion's anchor it took 3x the pivots of full
  Devex (154-161 k against 50 k) for 14.9-18.2 s against 11.6 s, at
  K = 32/64/128.
- **The dual over the sifting working set** (`Options.dual_sift`, off).
  PRICE and the ratio test covered working columns only, after admitting
  every dual-infeasible one, and the final check handed the rest to the
  primal. On the 964-job trace it brought the dual level with the primal
  (0.87 -> 0.56 s against 0.53 s). On pos_congestion it left columns that
  matter to a long primal clean-up (3.1 -> 6.3 s): one re-solve took 6.1 k
  dual pivots, then 17.8 k primal ones.
- **The flip-start dual on masters under 3000 rows** (`dual_flip_min_rows`).
  On the 964-job trace (2.4 k rows) the primal's working set keeps its
  pivots at about 60 us. The dual took 1.35x the pivots at 1.2x the cost
  and lost the 45-solve bench (0.87 against 0.53 s), although it won the
  single-anchor replay (0.08 against 0.12 s). This is a coarse
  threshold, fitted to two instances.

## Compared with free and open-source simplex codes

### Measurements

All runs below used the same LPs on this machine. HiGHS is 1.16 through
highspy (simplex, presolve off for the replays); Gurobi is 12.

**Branch and price masters: recorded RMP sequences, replayed identically.**

| Master | Solves | Gurobi | HiGHS | fedlp |
|---|---|---|---|---|
| M2N30_1 | 361 | 1.008 s / 30.3 k | 1.085 s / 18.8 k | 0.212 s / 17.1 k |
| M5N50_1 | 99 | 1.132 s / 18.7 k | 1.313 s / 12.3 k | 0.298 s / 12.7 k |
| M2N20_3 | 646 | 0.872 s / 40.2 k | 0.870 s / 24.2 k | 0.162 s / 17.4 k |
| M8N40_1 | 156 | 0.506 s / 16.6 k | 0.501 s / 9.0 k | 0.218 s / 11.2 k |

Each cell is LP time / iterations.

**lpfirst masters: recorded LP sequences, identical for every solver**
(every solve's objective agrees with the recording; cells are LP time / iterations).

| Sequence | Gurobi | HiGHS (dual) | fedlp |
|---|---|---|---|
| pos_congestion anchor (4.5 k rows, 31-35 k columns, 7 solves) | 1.34 s / 28.5 k | 3.42 s / 56.7 k | 3.32 s / 43.0 k (dual) |
| 964-job trace, five bench solves (2.4 k rows, 43 solves) | 0.83 s / 35.6 k | 0.75 s / 33.7 k | 0.56 s / 8.9 k (primal) |

Recorded with `scripts/lp_record.py` (fedlp masters during lpfirst;
`--runs anchor` or `bench`) and replayed with `scripts/lp_replay.py`
(fedlp with `name=value` options, `highs --strategy`, `gurobi --method`;
`-v` per solve, `--timers` with a `-DFEDLP_PROFILE` build). The pickles
go to `results/lp_replay/` (11-17 MB each) and are regenerated in about
20 s. The table's Gurobi and HiGHS numbers for the 964-job trace come
from an earlier recording of the same runs.

Before the dual work, fedlp took 9.5-10 s on the pos sequence with its
primal. Methods forced on pos_congestion's anchor (CG paths differ by
solver):

| Solver and method | Iterations | us per iteration | LP time |
|---|---|---|---|
| Gurobi, primal | 194 k | 42 | 8.27 s |
| HiGHS, primal | 117 k | 128 | 14.97 s |
| fedlp, primal Devex | 54 k | 185 | 10.1 s |

### Where fedlp is ahead

- **Per-solve overhead.** A re-solve after a column batch costs fedlp
  0.3-2 ms; HiGHS's `run()` costs 1.3-13 ms for the same pivots. A live
  model takes incremental adds, deletions and bound changes, and keeps
  its factor, weights and working set between solves. There is no
  presolve, scaling or setup per call, and nothing crosses a modelling
  layer. Branch and price is thousands of small re-solves, so this is
  most of the 2.3-5.4x over both.
- **Primal pivot counts.** Devex, sifting and the crash hint take the
  fewest pivots of the three primal codes on every workload measured. On
  pos_congestion that is 54 k against HiGHS's 117 k and Gurobi's 194 k.
  On B&P masters fedlp's primal is level with HiGHS's dual and under
  Gurobi's count.
- **Operations a B&P code needs**:
  - branching by bound re-targeting with a DSE dual;
  - crash hints from an incumbent;
  - batch column adds into the live factor;
  - results independent of thread count, with deterministic ties.

### Where fedlp is behind, and what would close it

1. **The dual against Gurobi's.** On pos_congestion fedlp's dual is level
   with HiGHS but takes 2.5x Gurobi's time: 1.5x the pivots (43 k against
   28.5 k) at 1.6x the cost (77 against 47 us). Per pivot:
   - three FTRANs at 29 us. The time is spread out, with no hotspot left:
     - the U solves' DFS, which about doubles a solve's edge work, against
       HiGHS's density-predicted switch between hyper-sparse and
       skip-zero loops;
     - dense fallbacks for the occasional dense rho;
     - O(m) fills and copies of the work vectors;
     - the L heaps.
   - factor update and refactorisation at 15 us;
   - the ratio test at 14 us, half of it the BFRT heap. Koberstein's
     grouped passes are the alternative;
   - PRICE at 8 us, with the row copy.

   The pivot count is now as large a lever as the cost per pivot.

   The selection rule (`dual_flip_min_rows`) is coarse. A per-solve
   choice, or a race between the primal and the dual, would serve the
   2-3 k-row masters, where neither wins every solve. Clean primal-dual
   choice is where Gurobi's auto method is strongest.
2. **Cost per primal iteration.** fedlp's primal takes 185 us against
   Gurobi primal's 42:
   - **Refactorisation.** The LU refactorises every ~90 pivots, with
     about 25 % from stability checks (47 of 186). The update and
     threshold tolerances need tuning, and Markowitz pivot ordering would
     replace the sparsest-column-first order, as in HiGHS's HFactor and
     Clp's CoinFactorization.
   - **PRICE.** It is two-thirds of a pivot. Gurobi's partial row-wise
     PRICE and HiGHS's PAMI/SIP parallel PRICE both beat a full Devex row;
     the threaded column pass recovers part of this.
3. **Robustness that general codes carry:**
   - presolve, and geometric or equilibrium scaling (masters are 0/1, so
     unneeded so far);
   - Farkas rays for infeasible masters (B&P uses artificials instead);
   - unboundedness rays;
   - a full fallback chain (HiGHS falls back from dual to primal to IPX;
     here only the barrier falls back, to the simplex).
4. **Large cold LPs.** `Solver.barrier` (interior point, then a push
   crossover) covers these; see "Barrier on large cold LPs".

Clp and SoPlex were not measured here. From their design, Clp has
primal and dual codes with sifting ("sprint"), the Idiot crash, and
steepest edge for both. SoPlex can choose a row or column basis
representation per LP shape, which for 4.5 k x 35 k masters is the
column form fedlp already uses. Both carry the overheads in "Where fedlp
is ahead" too.

## Next steps

- **The dual's remaining cost per pivot and the method choice.** Item 1 of
  the comparison above:
  - density-predicted U solves and sparse resets of the work vectors;
  - grouped BFRT passes;
  - a per-solve primal/dual choice in place of the size gate.
- **Refactorisation frequency.** Item 2 of the comparison above: about
  25 % of pos_congestion's refactorisations are stability-triggered.
- **Rows for cuts.** Logicals are columns `0..m-1`, so added rows need a
  logical-index map. Subset-row cuts are off by default (a negative result
  on the Rm instances), so this waits for a use.
