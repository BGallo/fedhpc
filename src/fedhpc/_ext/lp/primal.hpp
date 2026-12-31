// fedlp: bounded primal simplex for column generation masters.
//
// Column generation re-solves one LP after appending columns, which keeps
// the last basis primal feasible: the primal simplex simply continues from
// it, with the basis factor, duals, reduced costs and pricing weights all
// carried over. The techniques follow the simplex literature for the
// highly degenerate set-partitioning masters of branch and price:
//
// - Devex pricing (Harris 1973; Forrest & Goldfarb 1992). Reduced costs
//   and reference weights are maintained through the pivot row, computed
//   row-wise from the nonzeros of e_r' B^-1 (hyper-sparse pivot rows,
//   Hall & McKinnon), so a pivot does not scan every column.
// - Harris two-pass ratio test with bound flips and bound shifting: a
//   leaving variable slightly past its bound gets its bound shifted to its
//   value instead of a backward step (Koberstein 2005; SoPlex, CLP).
// - Bound perturbation against stalling: after a streak of degenerate
//   pivots, the bounds that degenerate basic variables sit on are relaxed
//   by small random amounts. At optimality the true bounds are restored
//   and a phase 1 / phase 2 clean-up removes any residual infeasibility.
// - A sum-of-infeasibilities phase 1 for crashed or warm-started bases that
//   are not primal feasible (bound changes, removed basic columns).
// - Stability control: the pivot element is computed both from the column
//   (FTRAN) and from the row; a disagreement triggers refactorisation, as
//   does a fixed pivot interval.
#pragma once

#include <algorithm>
#include <queue>
#include <functional>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <vector>

#include <memory>
#include <string>

#include "factor.hpp"
#include "lu_ft.hpp"

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define FEDLP_X86 1
#endif

namespace fedlp {
// a vector whose resize leaves new ints uninitialised: the dual's pivot-row
// list is resized to n every column-wise PRICE and overwritten from 0
template <class T>
struct NoInitAlloc : std::allocator<T> {
    template <class U> struct rebind { using other = NoInitAlloc<U>; };
    NoInitAlloc() = default;
    template <class U> NoInitAlloc(const NoInitAlloc<U>&) noexcept {}
    template <class U> void construct(U* p) noexcept { ::new ((void*)p) U; }
    template <class U, class... A> void construct(U* p, A&&... a) { ::new ((void*)p) U(std::forward<A>(a)...); }
};
namespace kern {
// a[j] = v0[j] rho[i0[j]] + v1[j] rho[i1[j]] + v2[j] rho[i2[j]] over a padded
// 3-wide ELLPACK copy of the columns (padding: index m, where rho is 0). The
// dual's column-wise PRICE ran at 3.7 instructions a cycle, ~45 a column:
// instruction-bound, so 4 columns a step with AVX2 gathers and FMAs.
inline void ell3_scalar(const int* i0, const int* i1, const int* i2, const double* v0, const double* v1,
                        const double* v2, const double* rho, double* a, int n) {
    for (int j = 0; j < n; ++j) a[j] = v0[j] * rho[i0[j]] + v1[j] * rho[i1[j]] + v2[j] * rho[i2[j]];
}
#ifdef FEDLP_X86
__attribute__((target("avx2,fma"))) inline void ell3_avx2(const int* i0, const int* i1, const int* i2,
                                                            const double* v0, const double* v1, const double* v2,
                                                            const double* rho, double* a, int n) {
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        const __m256d r0 = _mm256_i32gather_pd(rho, _mm_loadu_si128((const __m128i*)(i0 + j)), 8);
        const __m256d r1 = _mm256_i32gather_pd(rho, _mm_loadu_si128((const __m128i*)(i1 + j)), 8);
        const __m256d r2 = _mm256_i32gather_pd(rho, _mm_loadu_si128((const __m128i*)(i2 + j)), 8);
        __m256d s = _mm256_mul_pd(_mm256_loadu_pd(v0 + j), r0);
        s = _mm256_fmadd_pd(_mm256_loadu_pd(v1 + j), r1, s);
        s = _mm256_fmadd_pd(_mm256_loadu_pd(v2 + j), r2, s);
        _mm256_storeu_pd(a + j, s);
    }
    for (; j < n; ++j) a[j] = v0[j] * rho[i0[j]] + v1[j] * rho[i1[j]] + v2[j] * rho[i2[j]];
}
// The same over the columns of W entries (4 <= W <= kEllWMax), bucketed by
// length: chunks of 4 columns, chunk-major (index and value of entry t of
// column 4c+l at (c W + t) 4 + l), padding index m; a[col[k]] gets column k.
// AF_N50_M2_R4 after its restarts: half the columns have 4-8 entries (cut
// rows added to them), 75 % of the nonzeros, that went scalar.
__attribute__((target("avx2,fma"))) inline void ellw_avx2(int W, int cnt, const int* idx, const double* val,
                                                            const int* col, const double* rho, double* a) {
    alignas(32) double t4[4];
    for (int c = 0; 4 * c < cnt; ++c) {
        const int* ic = idx + (size_t)c * W * 4;
        const double* vc = val + (size_t)c * W * 4;
        __m256d s = _mm256_mul_pd(_mm256_loadu_pd(vc), _mm256_i32gather_pd(rho, _mm_loadu_si128((const __m128i*)ic), 8));
        for (int t = 1; t < W; ++t)
            s = _mm256_fmadd_pd(_mm256_loadu_pd(vc + 4 * t),
                                _mm256_i32gather_pd(rho, _mm_loadu_si128((const __m128i*)(ic + 4 * t)), 8), s);
        _mm256_store_pd(t4, s);
        const int k0 = 4 * c, kk = std::min(4, cnt - k0);
        for (int l = 0; l < kk; ++l) a[col[k0 + l]] = t4[l];
    }
}
inline bool has_avx2_fma() {
    static const bool b = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return b;
}
#else
inline bool has_avx2_fma() { return false; }
#endif
inline void ellw_scalar(int W, int cnt, const int* idx, const double* val, const int* col, const double* rho, double* a) {
    for (int k = 0; k < cnt; ++k) {
        const size_t b = (size_t)(k / 4) * W * 4 + (k % 4);
        double x = 0.0;
        for (int t = 0; t < W; ++t) x += val[b + 4 * t] * rho[idx[b + 4 * t]];
        a[col[k]] = x;
    }
}
inline void ellw(int W, int cnt, const int* idx, const double* val, const int* col, const double* rho, double* a, bool simd) {
#ifdef FEDLP_X86
    if (simd) return ellw_avx2(W, cnt, idx, val, col, rho, a);
#endif
    (void)simd;
    ellw_scalar(W, cnt, idx, val, col, rho, a);
}
inline void ell3(const int* i0, const int* i1, const int* i2, const double* v0, const double* v1, const double* v2,
                 const double* rho, double* a, int n, bool simd) {
#ifdef FEDLP_X86
    if (simd) return ell3_avx2(i0, i1, i2, v0, v1, v2, rho, a, n);
#endif
    (void)simd;
    ell3_scalar(i0, i1, i2, v0, v1, v2, rho, a, n);
}
}  // namespace kern
}  // namespace fedlp
#include "parallel.hpp"
#include "model.hpp"

namespace fedlp {

// Phase timers, compiled in with -DFEDLP_PROFILE (stats()["t_*"], seconds).
#ifdef FEDLP_PROFILE
struct ScopeTimer {
    double& acc;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    explicit ScopeTimer(double& a) : acc(a) {}
    ~ScopeTimer() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
};
#define FEDLP_CAT2(a, b) a##b
#define FEDLP_CAT(a, b) FEDLP_CAT2(a, b)
#define FEDLP_TIME(field) ScopeTimer FEDLP_CAT(fedlp_timer_, __LINE__)(stats_.field)
// lap timers: the time since the previous lap goes to field
#define FEDLP_LAP_START auto fedlp_lap_ = std::chrono::steady_clock::now()
#define FEDLP_LAP(field)                                                                  \
    do {                                                                                  \
        const auto fedlp_now_ = std::chrono::steady_clock::now();                         \
        stats_.field += std::chrono::duration<double>(fedlp_now_ - fedlp_lap_).count();   \
        fedlp_lap_ = fedlp_now_;                                                          \
    } while (0)
#else
#define FEDLP_TIME(field) (void)0
#define FEDLP_LAP_START (void)0
#define FEDLP_LAP(field) (void)0
#endif

// ObjectiveLimit: the dual proved the LP's value above opt.objective_limit
// (a rigorous bound on the true costs) and stopped there
enum class Status : int { Optimal = 0, Infeasible = 1, Unbounded = 2, IterationLimit = 3, Numerical = 5, ObjectiveLimit = 6,
                          Stalled = 7 /* (internal to the dual phase) */ };

struct Options {
    double primal_tol = 1e-9;    // primal feasibility
    double feas_accept = 1e-7;   // violations no pivot can repair are accepted (snapped) below this
    double dual_tol = 1e-9;      // optimality, scaled by 1 + |c_j|
    double pivot_tol = 1e-7;     // smallest acceptable pivot element
    double trouble_tol = 1e-7;   // row/column pivot disagreement that refactorises (pivots_agree)
    // numerical trouble within 10 updates raises the LU pivot threshold
    // (BasisFactor::raise_pivot_threshold). Off: neutral on Netlib (pivots
    // x1.008, refactorisations x1.003; greenbea 72 -> 41, pilot87 543 -> 903)
    bool raise_pivot_threshold = false;
    int ipm_start = 1;        // IpmOptions::start (1 Mehrotra's)
    int ipm_iterative = 1;    // IpmOptions::iterative (CG when the direct factor is refused)
    bool ipm_tall_direct = false;   // IpmOptions::tall_direct (under a work budget)
    int ipm_tall = 1;         // IpmOptions::tall (columns x columns normal equations on tall LPs)
    // Solver::barrier: when the interior point fails, the simplex solves the
    // LP in the time left (unless the caller bounded the barrier alone, as
    // the MIP's root does). neos-5251015: the simplex takes 0.8 s, the
    // barrier ran out its 240 s and the 60 s left went unused
    bool barrier_fallback = true;
    // ... and where only the slow iterative (CG) barrier is left, the simplex
    // tries first for this share of the time limit (0: off)
    double barrier_probe = 0.1;
    int ipm_slacks = 0;       // IpmOptions::slacks (1: bound slacks their own variables)
    int ipm_correctors = 2;   // IpmOptions::correctors (Gondzio's)
    int ipm_chol = 0;   // the barrier's normal-equations factor: IpmOptions::chol (0 auto, 1 profile, 2 supernodal)
    double perturb = 5e-7;       // relative size of anti-degeneracy perturbation
    int degenerate_trigger = 10; // degenerate pivots in a row before perturbing
    int refactor_interval = 200; // pivots between refactorisations
    long long max_iter = 10'000'000;
    // past this many work units (Stats::work) a solve returns ITERATION_LIMIT
    // like one past max_iter (0: no limit)
    long long max_work = 0;
    // phase-1 pivots per solve before giving up with ITERATION_LIMIT (0: no
    // cap): a caller that tries the primal first (Kramer's wide masters,
    // where it beats the dual 2-5x) falls back to the dual when the
    // composite phase 1 wanders (AF_N50_M2_R4: 18.7 k phase-1 pivots, 2461 rows)
    long long phase1_limit = 0;
    // wall-clock seconds per solve (checked every 64 iterations); a solve
    // past it returns ITERATION_LIMIT like one past max_iter
    double time_limit = 1e100;
    // The dual simplex stops (Status::ObjectiveLimit) once a bound on the LP's
    // value with the true costs passes this (HiGHS's objective bound): a MIP
    // node above its cutoff needs no optimal basis. Checked every 8 dual
    // pivots when the perturbed objective has passed it.
    double objective_limit = 1e300;
    // Sifting: pivots work on the basic columns plus a working set of
    // candidate nonbasic columns; the rest stay frozen at their bounds until
    // a pricing pass with the current duals admits them. The working set is
    // capped at max(work_min, work_per_row * rows) nonbasic structurals.
    // Basis factor: 0 auto (the explicit dense inverse up to
    // dense_max_rows rows, else the sparse LU), 1 dense, 2 sparse product
    // form, 3 sparse LU with Forrest-Tomlin updates. On lpfirst's 964-job
    // masters (~1.5k rows) the LU's LP took 0.59 s, the product form's
    // 1.94 s and Gurobi's 1.02 s; on bpc's masters the two sparse ones tie.
    int factor = 0;
    int lu_refactor_interval = 100;   // Forrest-Tomlin updates before refactorising
    int dense_max_rows = 128;
    int sparse_refactor_interval = 64;   // etas appended before refactorising
    bool sifting = true;
    // Partial pricing when the working set exceeds partial_min_cols columns:
    // no pivot row, reduced costs re-priced section by section from the
    // duals (as primal codes do when columns far outnumber rows); below it,
    // full Devex with maintained reduced costs. 0 (the default) disables it:
    // on pos_congestion's lpfirst masters it halved the cost per pivot but
    // took 2.9x the pivots (Dantzig sections against Devex), 15.1 s vs 11.5 s.
    int partial_min_cols = 0;
    // Multiple pricing for large working sets (more than mp_min_cols
    // columns; 0 disables): a major iteration re-prices the whole working
    // set from the duals and keeps the mp_candidates best by Devex score;
    // minor iterations pivot among those only, updating their reduced costs
    // and weights with one dot product each (no pivot row), until none
    // prices out or mp_max_minor pivots have passed.
    int mp_min_cols = 0;   // off: 3x the pivots of full Devex on pos_congestion
    // Threads for the column-wise pivot-row pass when the working set has
    // more than parallel_min_nnz nonzeros (0 threads: serial).
    int threads = 4;
    long long parallel_min_nnz = 100000;
    int mp_candidates = 64;
    int mp_max_minor = 32;
    // Dual simplex when a solve starts primal infeasible but dual feasible
    // (bounds changed, nothing appended: a re-targeted branch-and-price node)
    bool dual = true;
    // Dual pricing: 1 dual steepest edge (Forrest & Goldfarb 1992), 0 dual
    // Dantzig (largest violation)
    int dual_pricing = 1;
    // Dual phase 1 by bound flipping: a start that is dual infeasible only
    // in boxed columns has them moved to their opposite bound, then the dual
    // simplex runs (Koberstein 2005; HiGHS on boxed LPs), on masters of at
    // least dual_flip_min_rows rows. lpfirst's columns are bounded by their
    // job counts: pos_congestion (4.5 k rows) re-solves 9.5 -> 3.1 s; on the
    // 964-job trace (2.4 k rows) the primal's working set keeps its pivots
    // cheap and the dual lost the bench (0.87 vs 0.53 s). Branch and price's
    // columns are unbounded, so its masters keep the primal regardless.
    bool dual_flip = true;
    // -1 (unset): 3000. fedmip's LPs use 0: after branching, restores and
    // perturbation, MIP node LPs start dual infeasible only in boxed columns
    // often enough that without flips binkar10_1 spent 460 k pivots in primal
    // phase 1 (34.8 k nodes with flips against 23.3 k, timtab1 50 k against 17 k)
    int dual_flip_min_rows = -1;
    // the primal's clean-up after the dual without bound perturbation (HiGHS)
    bool dual_cleanup_unperturbed = true;
    // a primal clean-up whose bound shifts, removed, leave the basis primal
    // infeasible but dual feasible goes back to the dual (at most this many
    // times a solve) instead of primal phase 1: AF_N50_M2_R4's node LPs
    // looped 27 shift/unshift rounds, 11.7 k pivots, from 4 dual
    // infeasibilities (HiGHS switches between its dual and primal clean-ups)
    int cleanup_dual_switches = 4;
    // a warm start not dual feasible (and not flippable) enters the dual all
    // the same when its perturbation is mode 2, which shifts every wrong-sided
    // reduced cost to zero (HiGHS's cost shifting), if at most this share of
    // the rows' count is dual infeasible (0: off). An iteration-capped root
    // dual probe left snp-02-004-104 with 5.1 k such columns (perturbation
    // removed) and the resumed solve ran 114 k primal pivots
    double dual_shift_start = 0.25;
    bool ftran_complete = true;   // FTRANs whose input pattern is complete skip the O(m) copy (lu_ft.hpp)
    // true: the sparse LU factorises right-looking with Markowitz pivoting
    // (as HiGHS's HFactor; see LuFT::markowitz_ for why it is not the
    // default); false: the left-looking one (sparsest column first)
    bool lu_markowitz = false;
    double lu_dense = 0.3;   // Markowitz LU: active density from which it finishes dense (0: never)
    bool dual_perturb_basics = false;   // mode 2 perturbs basic structurals too (HiGHS; before the warm-start fix)
    bool lu_auto = true;    // per-basis choice between the two LUs (LuFT::factorize; 42 hard LPs 35 -> 36 solved, sgm 12.8 -> 11.5 s)
    // barrier's crossover fixes the columns strict complementarity puts at
    // a bound, solves the optimal face, then restores them (Solver::barrier)
    bool crossover_fix_face = true;
    double crossover_ztol = 1e-6;   // a column is fixed when its reduced cost passes this (x (1 + max |z|))
    // the next solve flips a primal-feasible start's dual infeasibilities to
    // the other bound and runs the dual (barrier's crossover after the face)
    bool force_flip_start = false;
    double crossover_min_fixed_share = 0.5;   // fewer structurals fixed: no crossover (Solver::barrier)
    bool crossover_primal = true;   // Solver::barrier: the primal simplex after restoring the face's bounds
    // ... unless more than this many times the rows of the restored columns
    // are dual infeasible there: the dual simplex then (primal pivots ~0.5
    // per dual infeasibility, dual pivots ~7 per row: TI/AF_N100_M2_R0
    // 67-69 k of 260 k, root LP 18.7 -> 11.8 s; AF_N100_M2_R4 15.6 k,
    // primal 8.5 s vs dual 22 s). 0: off. xoa1 (cls70 + Kramer, 60 s + 2
    // permuted copies): Kramer 132 = 132 of 162, pd gap 6.9e-2 -> 2.2e-3
    // (TI_N100_M2_R0_1#c2, AF_N100_M2_R0_1#c1: no incumbent -> solved roots);
    // MIPLIB 142 vs 141 of 210, gaps the same
    double crossover_auto_ratio = 12.0;
    // Solver::barrier: the crossover by pushes (PrimalSimplex::push_crossover,
    // ipx's) instead of the optimal face; the simplex after it is the dual
    // with crossover_push_dual. TI_N100_M2_R0_1: crossover 5.6 s / 15.5 k
    // pivots -> 0.22 s / 57 (Gurobi 0.39 s). xop1 (Kramer, 60 s + 2
    // permuted copies): 132 = 132 of 162, originals 45 vs 44 (AF_N50_M2_R4_1,
    // Gurobi-only before, solved), root LP AF_N100_M2_R0_1 35.8 -> 12.0 s
    bool crossover_push = true;
    bool crossover_push_dual = false;
    bool crossover_cost_scale = true;   // push tolerances relative to the costs, not the largest z (which nearly dependent rows blow up)
    // the dual's row choice from a candidate set kept by the rows each pivot
    // touches (HiGHS's hyper-sparse CHUZR) once at least hyper_chuzr_min
    // rows are violated; hyper_chuzr_set rows per full scan
    // Instructions on the same path +1..4 %; snp 139 -> 107 G, splice1k1
    // 272 -> 80 G, neos-1354092 solved (base timed out). mb6: 144 = 144,
    // shifted geomean 11.14 vs 10.82 s. Off
    bool hyper_chuzr = false;
    int hyper_chuzr_min = 1000;
    int hyper_chuzr_set = 64;
    bool crossover_flip = false;  // Solver::barrier uses force_flip_start after restoring the face's bounds (AF_N100_M2_R0: 363 k pivots vs 45 k without)
    int flip_min_rows() const { return dual_flip_min_rows < 0 ? 3000 : dual_flip_min_rows; }
    // the dual ratio test passes breakpoints of boxed columns by flipping them
    bool bfrt = true;
    // the dual simplex perturbs costs against dual degeneracy
    bool dual_perturb = true;
    // exact initial DSE weights when the dual starts from a basis it did
    // not build (else unit weights)
    bool dse_exact = true;
    // above this many rows the dual starts from unit DSE weights instead
    int dse_exact_max_rows = 20000;
    // the dual prices only the sifting working set (every dual-infeasible
    // column joins it first); the final optimality check over all columns
    // hands anything else to the primal
    // Off: on pos_congestion the restricted dual left columns that matter
    // to a long primal clean-up (3.1 -> 6.3 s); on the 964-job trace it
    // brought the dual level with the primal (0.87 -> 0.56 vs 0.53 s).
    bool dual_sift = false;
    // the dual's row-wise PRICE reads a nonbasic-first row copy from this
    // many rows (its O(nnz) build per dual phase does not pay on small ones)
    int dual_row_copy_min_rows = 1000;
    // LU updates between the dual's refactorisations (pos_congestion's
    // lpfirst masters: 3.54 s at 100, 3.24 s at 200, 3.19 s at 400 with
    // FTRAN's R etas growing)
    int dual_refactor_interval = 200;
    // the dual refactorises when the pivots' work above the first pivots'
    // (the updates' growth) since the last factorisation passes that
    // factorisation's cost (the classic balance), between
    // dual_refactor_min and dual_refactor_interval_max pivots; 0: the fixed
    // dual_refactor_interval. snp-02-004-104 (78 k rows): 400 refactors at
    // 200 pivots, ~30 % of the dual; adaptive 61, 10.6 -> 8.4 s. Off: A/B
    // rfa1 cls70 49 -> 47 solved (beasleyC3 18.6 s -> time-out, comp07-2idx,
    // seymour1 lost, nu25-pr12 gained), Kramer 44 -> 43 - the tree's short
    // warm solves (a base from the first 8 pivots) went on stale factors
    int dual_refactor_adaptive = 0;
    // the fixed interval at least min(100 + m/100, 1000) (HiGHS's update
    // limit): the same below 10 k rows, longer on big LPs only. snp 139 ->
    // 106 G instructions, but ns1116954 (127 k rows) 36 -> 47 G,
    // supportcase22 85 -> 106, toguru 88 -> 103: the update cost grows
    // with the problem, not the size. Off
    bool dual_refactor_by_size = false;
    // the slack restart still dual infeasible: the dual on mode-2 shifted
    // costs before the primal (see solve_impl). mb6 (cls70 + 2 permuted
    // copies, 60 s): 145 vs 144 of 210, none lost. On
    bool dual_shift_after_slack = true;
    // a cold solve (from the crash) runs the dual: a start the flips cannot
    // make dual feasible goes through the dual phase 1 on artificial bounds
    // (HiGHS's HEkkDual phase 1; Koberstein's subproblem approach) instead
    // of the primal simplex. Netlib pilot / pilotnov / fit2d: 4-60x the
    // dual's pivots in the primal
    bool dual_phase1 = true;
    // sparse L / L' solves in depth-first topological order, not a heap of
    // eta indices. Instructions -3..-12 % on most LPs (snp 139 -> 123 G),
    // but the DFS walks every structurally reached eta where the heap
    // expands only nonzero values, and the other order of independent etas
    // put dano3_3 on a path with 426 stability refactors (45 heap): 222 ->
    // 446 G. Off
    bool lu_l_dfs = false;
    // DSE weights go stale instead of void: after primal pivots (a
    // cleanup) and after a warm start onto another basis (weights carried
    // by column, new basic columns at 1), the next dual phase starts from
    // them (dse_approx_) instead of an exact initialisation, a BTRAN per
    // row. HiGHS keeps its weights across both. supportcase42's RENS
    // sub-MIP spent 53 % of its time in those initialisations
    bool dse_keep_stale = false;
    // shortest-path-tree crash on network LPs (network_crash())
    bool network_crash = true;
    int dual_refactor_min = 50, dual_refactor_interval_max = 2000;
    double dual_perturb_scale = 1e-6;
    // 0: perturbations dual_perturb_scale (1 + |c_j|) U[0.5, 1.5); 1: HiGHS's
    // base from the largest cost (dual_phase); 2: HiGHS's HEkk::initialiseCost
    // exactly (basic columns too, by bound type, a fixed value per column)
    int dual_perturb_mode = 0;
    // reject a dual pivot whose row and column values disagree by 1e-7 of the
    // smaller on an updated factor (HiGHS's updateVerify). Off: on bobin's
    // drifting warm re-solve it fired twice and changed nothing
    bool dual_reject_unstable = false;
    bool dual_shift_entering = true;   // wrong-sided entering d_q: theta_d = 0 and a cost shift (HiGHS)
    // mode 2: wrong-signed boxed nonbasics flip bounds (HiGHS) instead of a cost shift to d_j = 0
    bool dual_perturb_flip = true;
    // mode 2's size over HiGHS's base. x10 on the 25 MIPLIB root LPs either
    // mode solved in 120 s (fedlp's presolved models, flips on): 25 solved,
    // shifted geomean 15.8 s, against x1 20 / 24.2 s, x100 24 / 20.8 s and
    // mode 0 21 / 35.3 s (neos-3402294-bobin: 440 pivots at x10, none
    // finishing at x1 or x100)
    double dual_perturb_mult = 10.0;
    // a stalled dual phase starts over under this perturbation mode (-1: never)
    int dual_stall_mode = -1;   // (the MIP's root turns it on; everywhere it lost MIPLIB v34 21 vs 41)
    int work_min = 500;
    double work_per_row = 3.0;
    // warm_start reaches a basis that differs from the current one in at
    // most this many columns by factor updates (one FTRAN and one update per
    // column) instead of refactorising, within the refactorisation interval
    // left; 0 always refactorises. Branch and bound restores the parent
    // basis after every strong-branching child and dive, a few pivots away:
    // refactorising each time was 29 % of gen-ip054's cycles.
    int warm_max_updates = 50;
    // freeze() keeps a copy of the factor, x_B, duals and DSE weights that
    // unfreeze() puts back: strong branching returns to the same basis after
    // every trial, which took updates or a refactorisation and fresh x_B, y
    // and d each time (seymour: 10 % of the run)
    bool freeze_basis = true;
    // rows added to a basis with exact DSE weights: their logicals' weights
    // from one BTRAN each instead of 1 (the weight is 1 + |a_B B^-1|^2, so 1
    // is its lower bound: a violated cut looked cheaper to leave than it is)
    bool dse_new_rows = true;
    // A solve ends on the updated factor, not a fresh one, when x_B and y
    // computed afresh from it have residuals |b - A x|, |c_B - B'y| within
    // residual_tol (relative to 1 + the largest |b|, |x_B| / |c_B|, |y|);
    // else it refactorises, as it always did with 0. The confirming
    // refactorisation was one factorization per node LP in branch and
    // bound (34 % of gen-ip054's cycles); drift is in the carried x_B and
    // y, which the recomputation removes, and a factor gone inaccurate
    // shows in the residuals.
    double residual_tol = 1e-11;
    // Scaling by the Solver façade (solver.hpp): 1 on, 0 off, -1 unset (off
    // here; fedmip's LpRelaxation turns it on). MIPLIB's
    // neos-3656078-kumeu (coefficients 1..9999, rhs to 2e6) took the dual
    // into a numerically lost basis and a false infeasibility unscaled;
    // scaled, its root LP solves in 9.2 k pivots against 38.8 k.
    int scale = -1;
    double scale_min_ratio = 16.0;   // no factors when max|a| / min|a| is within this
};

struct DualFtranTimes {
    double pivot_column = 0.0;
    double bound_flips = 0.0;
    double steepest_edge = 0.0;

    void add(const DualFtranTimes& other) {
        pivot_column += other.pivot_column;
        bound_flips += other.bound_flips;
        steepest_edge += other.steepest_edge;
    }
    double total() const { return pivot_column + bound_flips + steepest_edge; }
};

struct Stats {
    long long iterations = 0, phase1_iterations = 0, flips = 0, degenerate = 0;
    // deterministic work units (CountingFactor's solves, pricing passes):
    // a measure of effort that does not depend on the clock or the load
    long long work = 0;
    long long refactors = 0, stability_refactors = 0, perturbations = 0, cleanups = 0, cleanup_dual_switches = 0, dual_shift_starts = 0;
    long long row_pivots = 0, col_pivots = 0;   // how pivot rows were computed
    long long sifts = 0, admitted = 0, evicted = 0;
    long long network_crashes = 0;
    long long dual_iterations = 0, dual_solves = 0;
    long long majors = 0;   // multiple pricing's full re-pricings
    long long parallel_passes = 0;
    long long dual_flips = 0, bfrt_flips = 0, dual_phase1s = 0, dual_phase1_pivots = 0, threshold_raises = 0;
    long long unstable_rejects = 0;
    long long entering_shifts = 0;    // entering columns shifted to d_q = 0 (dual_shift_entering)   // dual pivots rejected for row/column disagreement (dual_reject_unstable)
    // why the last dual phase stopped short: 1 no entering column (dual
    // unbounded), 2 refactorisation failed on a tiny pivot, 3 periodic one,
    // 4 noise pivots only
    int dual_exit = 0;
    // which Numerical exit of solve_impl ended the last solve (0: none; 101 phase 1, 102 phase 2)
    int numerical_exit = 0;
    long long unfreezes = 0;          // bases put back by unfreeze()
    long long snapped_cleanups = 0;   // solves ended by snap_after_cleanups
    long long dse_resets = 0;
    long long yd_reused = 0;   // y and d recomputations skipped on an unchanged basis and costs
    long long dse_inits = 0;     // exact DSE initialisations at a dual solve's start
    long long dse_ensured = 0;   // ensure_dual_weights computations
    long long hyper_chuzr = 0, hyper_rebuilds = 0;   // hyper-sparse CHUZR choices, full scans among them
    long long dual_stall_switches = 0;   // dual phases restarted under dual_stall_mode
    long long taboo_pivots = 0;   // entering columns refused after a noise pivot on a fresh factor
    long long basis_repairs = 0;   // singular bases repaired with logicals
    // warm starts taken by factor updates, their updates, and warm starts
    // that refactorised (counted since the last reset_stats)
    long long warm_updated = 0, warm_update_pivots = 0, warm_refactored = 0;
    // end-of-solve confirmations taken on the updated factor / refactorised
    long long residual_checks = 0, residual_refactors = 0;
    // infeasibility verdicts whose Farkas vector failed certified_infeasible()
    long long uncertified_infeasible = 0;
    long long slack_restarts = 0;   // crash bases replaced by the slack basis for the dual
    int dual_status = -1;   // the last dual phase's Status
    double post_dual_infeas = -1;
    double t_select = 0, t_ftran = 0, t_ratio = 0, t_pivot = 0, t_refactor = 0, t_sift = 0;
    double t_btran = 0, t_rowwise = 0, t_colwise = 0, t_fupdate = 0;
    // dual phase: row choice, BTRAN, PRICE, ratio test, FTRANs (alpha, DSE
    // tau, flips), updates, factor update + refactorisation
    double t_dseinit = 0, t_dchuzr = 0, t_dbtran = 0, t_dprice = 0, t_dratio = 0, t_dupdate = 0, t_dfactor = 0;
    DualFtranTimes dual_ftran;
    long long d_rho_nnz = 0, d_row_nnz = 0, d_breaks = 0, d_alpha_nnz = 0, d_tau_nnz = 0;   // dual pivot rows' sizes, summed
    double seconds = 0.0;
};

class PrimalSimplex {
public:
    // FREE: a nonbasic free column, at 0 (HiGHS's nonbasicMove 0): it may
    // enter in either direction, never flips, and once basic never leaves.
    // Reported as AT_LB outside (var_status)
    enum : char { BASIC = 0, AT_LB = 1, AT_UB = 2, DEAD = 3, FREE = 4 };

    explicit PrimalSimplex(Model& M) : M_(M) { sync_columns(); }

    Options opt;

    // --- model change notifications (the façade calls these after it
    //     changes the Model) --------------------------------------------
    void sync_columns() {
        for (int j = (int)st_.size(); j < M_.cols(); ++j) add_var(j);
    }
    void column_removed(int j) {
        if (st_[j] == DEAD) return;
        ++cols_version_;
        if (st_[j] == BASIC) {
            basis_valid_ = false;   // re-crash on the next solve
        } else if (basis_valid_ && x_[j] != 0.0) {
            shift_basics(j, -x_[j]);
        }
        st_[j] = DEAD;
        x_[j] = 0.0;
    }
    // after Model::set_obj(j): a nonbasic column's reduced cost shifts by
    // the change, a basic one's changes the duals (recomputed at the solve)
    void cost_changed(int j, double old) {
        if (st_[j] == DEAD || !basis_valid_) return;
        if (st_[j] == BASIC) refresh_duals_ = true;
        else d_[j] += M_.obj(j) - old;
        cand_valid_ = false;
    }
    void bounds_changed(int j) {
        cand_valid_ = false;
        if (st_[j] == DEAD || st_[j] == BASIC) return;   // a basic one is fixed by phase 1
        const double nx = rest_value(j, st_[j]);
        st_[j] = is_free(j) ? FREE : std::isfinite(M_.lb(j)) && nx == M_.lb(j) ? AT_LB : AT_UB;
        if (basis_valid_ && nx != x_[j]) shift_basics(j, nx - x_[j]);
        x_[j] = nx;
    }

    Status solve() {
        auto t0 = std::chrono::steady_clock::now();
        solve_start_ = t0;
        ++solves_;
        sync_columns();
        // each solve starts from the default LU threshold (a raise is a
        // trouble of this solve's bases)
        if (fac_ && fac_->pivot_threshold() > 0.1) fac_->reset_pivot_threshold();
        next_valid_ = false;
        degenerate_ = 0;
        if (refresh_duals_ && basis_valid_) ensure_yd();
        refresh_duals_ = false;
        stall_used_ = false;
        Status s = solve_impl();
        if (s == Status::Stalled) {
            // once more from the crash basis, under the other perturbation
            ++stats_.dual_stall_switches;
            stall_used_ = true;
            const int keep = opt.dual_perturb_mode;
            opt.dual_perturb_mode = opt.dual_stall_mode;
            crash();
            s = basis_valid_ ? solve_impl() : Status::Numerical;
            opt.dual_perturb_mode = keep;
            if (s == Status::Stalled) s = Status::IterationLimit;
        }
        stats_.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return s;
    }

    // --- results ----------------------------------------------------------
    double value(int j) const { return st_[j] == BASIC ? xb_[pos_[j]] : x_[j]; }
    double objective() const {
        double v = 0.0;
        for (int j = 0; j < M_.cols(); ++j)
            if (st_[j] != DEAD) v += M_.obj(j) * value(j);
        return v;
    }
    const std::vector<double>& duals() const { return y_; }
    // the last infeasibility verdict's Farkas vector over the (scaled) rows,
    // when it certifies infeasibility on the model's current bounds
    bool farkas(std::vector<double>& y) {
        if (!certified_infeasible()) return false;
        y = ray_;
        return true;
    }
    double reduced_cost(int j) const { return st_[j] == BASIC || st_[j] == DEAD ? 0.0 : d_[j]; }
    char var_status(int j) const { return st_[j] == FREE ? AT_LB : st_[j]; }
    const Stats& stats() const { return stats_; }
    void reset_stats() { stats_ = Stats(); }
    void invalidate_basis() { basis_valid_ = false; }
    // columns the next crash should make basic (model indices)
    void set_hint(std::vector<int> cols) { hint_ = std::move(cols); }

private:
    Model& M_;
    std::unique_ptr<BasisFactor> fac_;
    bool basis_valid_ = false;
    // per variable (logicals first)
    std::vector<char> st_;
    std::vector<int> pos_;
    std::vector<double> x_, d_, w_, pl_, pu_;
    std::vector<double> cshift_;   // the dual's cost perturbation per column (0 outside dual_phase)
    std::vector<std::pair<int, double>> loop_saved_;   // costs before the dual loop's shifts (dual_shift_entering)
    // per basis position / row
    std::vector<int> head_;
    std::vector<double> xb_, y_;
    // work buffers
    std::vector<double> alpha_, rho_, acc_;
    std::vector<int> anz_, rnz_;   // nonzero positions of alpha_ and rho_
    std::vector<double> dse_;   // dual steepest-edge weights per basis position
    FtranVector tau_;
    // Each buffer is zero outside its *_pat_ unless *_dense_.
    std::vector<int> rho_pat_, flip_pat_;
    bool rho_dense_ = true, flip_dense_ = true;
    // dst = src where src is zero outside pat (length m), with dst zero
    // outside dst_pat (or dst_dense) on entry; afterwards dst_pat = pat
    static void copy_by_pattern(std::vector<double>& dst, std::vector<int>& dst_pat, bool& dst_dense, const double* src,
                                const std::vector<int>& pat, int m) {
        if ((int)dst.size() != m) {
            dst.assign(m, 0.0);
        } else if (dst_dense) {
            std::fill(dst.begin(), dst.end(), 0.0);
        } else {
            for (int k : dst_pat) dst[k] = 0.0;
        }
        dst_dense = false;
        dst_pat.assign(pat.begin(), pat.end());
        for (int k : pat) dst[k] = src[k];
    }
    // DSE weights stay finite, nothing more: an infinite weight scores its
    // row zero, and a dual that cannot see a violated row stops short of
    // feasibility (AF_N100_M10: "optimal" with rows violated by 32). Capping
    // lower changes real weights - pos_congestion's reach past 1e100, and caps
    // at 1e12 / 1e100 took its recording from 43 k pivots to 113 k / 73 k.
    static constexpr double kDseMin = 1e-6, kDseMax = 1e300;
    std::vector<double> wcol_;        // the weights by column, across a refactorisation
    std::vector<double> wstale_;      // dse_keep_stale: the old basis's weights by column across a warm start
    bool dse_exact_ = false;          // dse_ = ||e_i' B^-1||^2, kept by dual pivots only
    // unit weights set for this basis because exact ones would cost O(m^2)
    // (above dse_exact_max_rows), updated by dual pivots since: without the
    // flag every pivot re-set them to 1 (two O(m) fills a pivot, and no
    // steepest edge at all on uccase12's 88 k rows)
    bool dse_approx_ = false;
    // the dual ratio test's breakpoints, compact (SoA over candidates k):
    // column, signed reduced cost (>= 0 when dual feasible), |alpha_rj|,
    // the reduced cost clamped at 0 (breakpoint t_k = ct_k / ca_k); chunk_
    // holds (t_k, k) of the chunk being walked, cidx_ its members, thr_ the
    // chunks' upper thresholds
    std::vector<int> cj_, cidx_;
    std::vector<double> cdd_, ca_, ct_, thr_;
    std::vector<std::pair<double, int>> chunk_;
    std::vector<char> dfix_;   // per dual phase: dead or fixed (lbw == ubw)
    // per dual phase: the columns as a padded 3-wide ELLPACK (SoA; columns
    // with more entries are padded out and summed apart from ell_long_),
    // the dot products' buffer, and rho with a 0 appended for the padding
    std::vector<int> ell_i_[3], ell_long_;
    std::vector<char> ell_in_;   // the columns the copy holds (act_)
    int ell_n_ = -1;
    long long ell_cols_ = -1;
    static constexpr int kEllWMax = 12;
    std::vector<int> ellw_i_[kEllWMax + 1], ellw_col_[kEllWMax + 1];   // by width 4..kEllWMax (ellw)
    std::vector<double> ellw_v_[kEllWMax + 1];
    // The column-wise dual PRICE in fixed chunks of kPriceChunk columns:
    // chunk c's columns of width w are ellw_col_[w][wofs_[w][c] ..
    // wofs_[w][c + 1]) (padded to 4 with column n, a scratch slot), its
    // long ones ell_long_[lofs_[c] .. lofs_[c + 1]). Each chunk computes its
    // pivot-row entries and candidates alone, into its own slice of the
    // outputs, so the chunks run on any number of threads with the same
    // arithmetic and, compacted in chunk order, the same result.
    static constexpr int kPriceChunk = 2048;
    // the passes over the pivot row's nonzeros (candidates, d update) go to
    // the pool from this many chunks: below, the dispatch costs more than it saves
    static constexpr int kParMinChunks = 4;
    std::vector<int> wofs_[kEllWMax + 1], lofs_, act_;
    std::vector<int> pc_cnt_, pc_k_;
    std::vector<double> ell_v_[3], rhop_;
    std::vector<double> flipv_;
    std::vector<int> flipped_, fnz_;
    std::vector<double> infeas_;   // the dual's primal infeasibility by position
    std::vector<std::pair<double, int>> harris_;
    std::vector<int> touched_;
    std::vector<char> in_touched_;
    // sifting working set: columns pivots and pricing look at (logicals,
    // new and recently attractive columns); in_work_ marks membership
    std::vector<int> work_;
    std::vector<char> in_work_;

    std::vector<int> cand_;      // attractive working columns (select_devex)
    std::vector<char> in_cand_;
    bool cand_valid_ = false;
    bool perturbed_ = false;
    int since_refactor_ = 0;
    long long rf_w_prev_ = 0;            // work at the last pivot (adaptive refactoring)
    double rf_base_ = 0.0, rf_excess_ = 0.0;
    int rf_base_n_ = 0;
    std::vector<int> taboo_;   // entering columns refused for leaving variable taboo_var_
    int taboo_var_ = -1;
    int degenerate_ = 0;        // degenerate pivots in a row, this solve
    bool refresh_duals_ = false;   // a basic column's cost changed
    bool maintain_work_only_ = false;   // in phase 2: refactorisations re-price the working set only
    bool partial_ = false;              // phase 2 is pricing partially
    bool multi_ = false;                // phase 2 uses multiple pricing
    std::vector<int> mp_list_;          // its current candidates
    int mp_minor_ = 0;
    size_t ppos_ = 0;                   // partial pricing's position in the working set
    size_t p1pos_ = 0;                  // phase 1's partial pricing position
    std::vector<int> hint_;        // crash hint (set_hint)
    int next_q_ = -1;           // entering column chosen by the last fused pivot row
    bool next_valid_ = false;
    unsigned long long rng_ = 0x2545F4914F6CDD1Dull;
    Stats stats_;

    // ------------------------------------------------------------------ util
    double urand() {
        rng_ ^= rng_ << 13, rng_ ^= rng_ >> 7, rng_ ^= rng_ << 17;
        return (double)(rng_ >> 11) * (1.0 / 9007199254740992.0);
    }
    double lbw(int j) const { return M_.lb(j) - pl_[j]; }
    double ubw(int j) const { return M_.ub(j) + pu_[j]; }
    // Optimality tolerance of column j: relative to its cost, plus the
    // rounding of d_j = c_j - y'a_j itself, which with big-M artificials in
    // the master is a difference of large duals (~ eps |y|_inf nnz(a_j)).
    double dtol(int j) const {
        return opt.dual_tol * (1.0 + std::fabs(M_.obj(j))) + 1e-14 * ymax_ * (1.0 + M_.col_nnz(j));
    }
    double ymax_ = 0.0;   // |y|_inf, kept current with y
    int yarg_ = -1;       // where it is attained
    void update_ymax() {
        double v = 0.0;
        int a = -1;
        for (int k = 0, n = (int)y_.size(); k < n; ++k)
            if (std::fabs(y_[k]) > v) v = std::fabs(y_[k]), a = k;
        ymax_ = v, yarg_ = a;
    }
    // exact after y changed only on nz: a full pass only when the entry
    // holding the maximum shrank
    void update_ymax(const std::vector<int>& nz) {
        bool lost = false;
        for (int k : nz) {
            const double v = std::fabs(y_[k]);
            if (v > ymax_) ymax_ = v, yarg_ = k;
            else if (k == yarg_ && v < ymax_) lost = true;
        }
        if (lost) update_ymax();
    }

    // value a nonbasic variable rests at, for a status
    double rest_value(int j, char s) const {
        const double l = M_.lb(j), u = M_.ub(j);
        if (s == AT_UB && std::isfinite(u)) return u;
        return std::isfinite(l) ? l : std::isfinite(u) ? u : 0.0;
    }
    // the pivot from the row (BTRAN, PRICE) and from the column (FTRAN)
    // agree. trouble_tol > 0: HiGHS's reinvertOnNumericalTrouble measure,
    // ||a_r| - |a_c|| / min(|a_r|, |a_c|) <= trouble_tol (1e-7); 0: the old
    // absolute |a_r - a_c| <= 1e-9 (1 + |a_c|), 50x tighter on unit pivots
    // (pilot87: 535 stability refactorisations in 8 k dual pivots)
    bool pivots_agree(double ar, double ac) const {
        if (!(opt.trouble_tol > 0.0)) return std::fabs(ar - ac) <= 1e-9 * (1.0 + std::fabs(ac));
        const double a1 = std::fabs(ar), a2 = std::fabs(ac);
        return std::fabs(a1 - a2) <= opt.trouble_tol * std::min(a1, a2);
    }
    bool is_free(int j) const { return !std::isfinite(M_.lb(j)) && !std::isfinite(M_.ub(j)); }
    // a nonbasic column's status by its bounds: at the lower if finite
    char default_status(int j) const {
        return std::isfinite(M_.lb(j)) ? AT_LB : std::isfinite(M_.ub(j)) ? AT_UB : FREE;
    }
    // the status asked for (AT_LB / AT_UB), moved to a finite bound
    char status_for(int j, char want) const {
        const bool fl = std::isfinite(M_.lb(j)), fu = std::isfinite(M_.ub(j));
        if (!fl && !fu) return FREE;
        char s = want == AT_UB ? AT_UB : AT_LB;
        if (s == AT_UB && !fu) s = AT_LB;
        if (s == AT_LB && !fl) s = AT_UB;
        return s;
    }

    void add_var(int j) {
        ++cols_version_;
        st_.push_back(DEAD), pos_.push_back(-1);
        x_.push_back(0.0), d_.push_back(0.0), w_.push_back(1.0), pl_.push_back(0.0), pu_.push_back(0.0);
        acc_.push_back(0.0), in_touched_.push_back(0), in_work_.push_back(0), in_cand_.push_back(0);
        if (!M_.alive(j)) return;
        admit(j);   // a new column is a candidate
        const char s = default_status(j);
        st_[j] = s;
        x_[j] = rest_value(j, s);
        if (basis_valid_) {
            if (x_[j] != 0.0) shift_basics(j, x_[j]);
            d_[j] = M_.obj(j) - M_.dot(y_.data(), j);
        }
    }

    // nonzeros of the working set (recounted when its size changes)
    long long work_nnz() {
        if (wnnz_size_ != work_.size()) {
            wnnz_ = 0;
            for (int j : work_) wnnz_ += M_.col_nnz(j);
            wnnz_size_ = work_.size();
        }
        return wnnz_;
    }
    long long wnnz_ = 0;
    size_t wnnz_size_ = (size_t)-1;

    void admit(int j) {
        if (!in_work_[j]) in_work_[j] = 1, work_.push_back(j);
        note_attractive(j);
    }

    // alpha_ = B^-1 a_q and its nonzero positions anz_ (from the factor
    // when it tracks them, else one scan): the ratio test and the primal
    // update then touch only those
    void ftran_alpha(int q) {
        const int m = M_.rows();
        alpha_.resize(m);
        fac_->ftran(M_, q, alpha_.data());
        const std::vector<int>* nz = fac_->last_nz();
        if (nz) {
            anz_ = *nz;
        } else {
            anz_.clear();
            for (int i = 0; i < m; ++i)
                if (alpha_[i] != 0.0) anz_.push_back(i);
        }
    }
    std::vector<uint64_t> rbits_;
    void rho_pattern() {
        rnz_.clear();
        const std::vector<int>* nz = fac_->row_nz();
        if (nz && (int)nz->size() * 8 < M_.rows()) {   // the factor's pattern, when sparse
            for (int k : *nz)
                if (std::fabs(rho_[k]) >= 1e-14) rnz_.push_back(k);
            // ascending, as a scan gives: pivot rows then sum in a fixed
            // order and break ties the same way whatever the factor did.
            // Large patterns through a bitset (m/64 words + one pass), not a
            // comparison sort (snp-02-004-104: the sort was 10 % of the dual)
            if (rnz_.size() < 128) {
                std::sort(rnz_.begin(), rnz_.end());
            } else {
                const size_t W = ((size_t)M_.rows() + 63) / 64;
                if (rbits_.size() != W) rbits_.assign(W, 0);
                for (int k : rnz_) rbits_[(size_t)k >> 6] |= 1ull << (k & 63);
                rnz_.clear();
                for (size_t w = 0; w < W; ++w) {
                    uint64_t b = rbits_[w];
                    if (!b) continue;
                    rbits_[w] = 0;
                    while (b) rnz_.push_back((int)(w * 64 + __builtin_ctzll(b))), b &= b - 1;
                }
            }
            return;
        }
        for (int k = 0, m = M_.rows(); k < m; ++k)
            if (std::fabs(rho_[k]) >= 1e-14) rnz_.push_back(k);
    }

    // nonbasic j moved by delta: x_B -= delta B^-1 a_j
    void shift_basics(int j, double delta) {
        const int m = M_.rows();
        alpha_.resize(m);
        fac_->ftran(M_, j, alpha_.data());
        for (int i = 0; i < m; ++i) xb_[i] -= delta * alpha_[i];
    }

    // ------------------------------------------------------------ basis
    // Logical basis, except that an equality row takes a structural
    // singleton column with a positive coefficient when there is one (the
    // master's artificials and null columns) — usually a feasible start.
    // logicals_only: the slack basis (no hinted or singleton structurals),
    // the dual's start when the crash basis is not flippable to dual feasible
    // Shortest-path-tree crash for network LPs. When most rows are
    // equalities and most columns arcs (one positive and one negative entry
    // over the equality rows, any others in inequality rows whose logicals
    // stay basic), the arcs of a shortest-path tree from a root row (costs
    // as lengths, label-correcting so scaled coefficients are fine) make a
    // basis whose duals are potentials with every arc's reduced cost >= 0:
    // dual feasible, the dual simplex only routes the demand. Kramer's
    // AF_N100_M2_R9 root LP (10.1 k rows, 662 k arcs): 4252 -> 615 dual
    // pivots (Gurobi 713), 3.1 -> 0.4 s. False (nothing changed) when the
    // LP is not such a network or the basis is not dual feasible.
    bool network_crash() {
        const int m = M_.rows(), n = M_.cols();
        int neq = 0;
        for (int r = 0; r < m; ++r) neq += M_.sense(r) == 'E';
        if (neq < 64 || 2 * neq < m) return false;
        // arcs: v -> u (positive entry at u, negative at v)
        std::vector<int> au, av, aj;
        int nstruct = 0;
        for (int j = m; j < n; ++j) {
            if (st_[j] == DEAD) continue;
            ++nstruct;
            const int* ix = M_.col_idx(j);
            const double* v = M_.col_val(j);
            int u = -1, w = -1, ne = 0;
            for (int k = 0, nz = M_.col_nnz(j); k < nz; ++k) {
                if (M_.sense(ix[k]) != 'E') continue;
                ++ne;
                if (v[k] > 0) u = ix[k];
                else if (v[k] < 0) w = ix[k];
            }
            if (ne != 2 || u < 0 || w < 0 || !(M_.obj(j) >= 0.0) || !std::isfinite(M_.lb(j))) continue;
            au.push_back(u), av.push_back(w), aj.push_back(j);
        }
        if (2 * (long long)aj.size() < nstruct) return false;
        const int na = (int)aj.size();
        std::vector<int> start(m + 1, 0), arc(na);
        for (int a = 0; a < na; ++a) ++start[av[a] + 1];
        for (int r = 0; r < m; ++r) start[r + 1] += start[r];
        {
            std::vector<int> pos(start.begin(), start.end() - 1);
            for (int a = 0; a < na; ++a) arc[pos[av[a]]++] = a;
        }
        // root: the equality row with a nonzero side reaching the most rows
        std::vector<int> seen(m, -1), stack;
        auto reach = [&](int r0, int tag) {
            int cnt = 0;
            stack.assign(1, r0), seen[r0] = tag;
            while (!stack.empty()) {
                const int x = stack.back();
                stack.pop_back(), ++cnt;
                for (int k = start[x]; k < start[x + 1]; ++k) {
                    const int u = au[arc[k]];
                    if (seen[u] != tag) seen[u] = tag, stack.push_back(u);
                }
            }
            return cnt;
        };
        int root = -1, best = -1, tried = 0;
        for (int r = 0; r < m && tried < 4; ++r) {
            if (M_.sense(r) != 'E' || M_.rhs()[r] == 0.0) continue;
            const int c = reach(r, r);
            ++tried;
            if (c > best) best = c, root = r;
        }
        if (root < 0) return false;
        // every equality row the root does not reach roots its own tree
        std::fill(seen.begin(), seen.end(), -1);
        reach(root, 0);
        std::vector<double> y(m, INFINITY);
        std::vector<int> par(m, -1);
        using QE = std::pair<double, int>;
        std::priority_queue<QE, std::vector<QE>, std::greater<QE>> pq;
        for (int r = 0; r < m; ++r)
            if (M_.sense(r) == 'E' && (r == root || seen[r] != 0)) y[r] = 0.0, pq.push({0.0, r});
        // label-correcting: y_u a_u + y_v a_v <= c_j for every arc (a_v < 0)
        long long pops = 0;
        const long long max_pops = 20LL * m + 4LL * na;
        while (!pq.empty()) {
            const auto [d, x] = pq.top();
            pq.pop();
            if (d > y[x]) continue;
            if (++pops > max_pops) return false;
            for (int k = start[x]; k < start[x + 1]; ++k) {
                const int a = arc[k], j = aj[a], u = au[a];
                const int* ix = M_.col_idx(j);
                const double* v = M_.col_val(j);
                double cu = 0.0, cv = 0.0;
                for (int e = 0, nz = M_.col_nnz(j); e < nz; ++e)
                    if (ix[e] == u) cu = v[e];
                    else if (ix[e] == x) cv = v[e];
                const double yu = (M_.obj(j) - y[x] * cv) / cu;
                if (std::isinf(y[u]) ? yu < INFINITY : yu < y[u] - 1e-12 * (1.0 + std::fabs(y[u]))) y[u] = yu, par[u] = j, pq.push({yu, u});
            }
        }
        for (int r = 0; r < m; ++r) {
            head_[r] = r;
            if (M_.sense(r) == 'E' && par[r] >= 0) head_[r] = par[r];
        }
        if (std::getenv("FEDLP_NETCRASH_TRACE")) {
            int t = 0;
            for (int r = 0; r < m; ++r) t += head_[r] != r;
            std::fprintf(stderr, "netcrash neq %d arcs %d root %d best %d tree %d pops %lld\n", neq, na, root, best, t, pops);
        }
        return true;
    }

    void crash(bool logicals_only = false) {
        dse_exact_ = false, dse_approx_ = false;
        const int m = M_.rows(), n = M_.cols();
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD) continue;
            const char s = default_status(j);
            st_[j] = s, x_[j] = rest_value(j, s), pos_[j] = -1, w_[j] = 1.0;
            pl_[j] = pu_[j] = 0.0;
        }
        head_.assign(m, -1);
        if (!logicals_only && opt.network_crash && hint_.empty() && network_crash()) {
            for (int i = 0; i < m; ++i) st_[head_[i]] = BASIC, pos_[head_[i]] = i;
            for (int j = 0; j < n; ++j)
                if (st_[j] != DEAD) admit(j);
            perturbed_ = false;
            make_factor();
            basis_valid_ = refactor();
            if (basis_valid_) {
                ensure_yd();
                long long bad = 0;
                for (int j = 0; j < n; ++j)
                    if (eligible(j) && !(std::isfinite(M_.lb(j)) && std::isfinite(M_.ub(j)))) ++bad;
                if (bad == 0) { ++stats_.network_crashes; return; }
            }
            // not dual feasible (or singular): the default crash
            for (int j = 0; j < n; ++j) {
                if (st_[j] == DEAD) continue;
                const char s = default_status(j);
                st_[j] = s, x_[j] = rest_value(j, s), pos_[j] = -1;
            }
            head_.assign(m, -1);
        }
        for (int r = 0; r < m; ++r)
            if (M_.sense(r) != 'E') head_[r] = r;
        // hinted columns (e.g. a known feasible solution's) take an equality
        // row they touch, before the singleton crash
        for (int j : hint_) {
            if (logicals_only) break;
            if (j < m || j >= n || st_[j] == DEAD) continue;
            const int* ix = M_.col_idx(j);
            const double* v = M_.col_val(j);
            for (int k = 0, nz = M_.col_nnz(j); k < nz; ++k) {
                const int r = ix[k];
                if (M_.sense(r) == 'E' && head_[r] < 0 && v[k] != 0.0) {
                    head_[r] = j;
                    break;
                }
            }
        }
        for (int j = m; j < n && !logicals_only; ++j) {
            if (st_[j] == DEAD || M_.col_nnz(j) != 1) continue;
            const int r = M_.col_idx(j)[0];
            const double a = M_.col_val(j)[0];
            if (head_[r] >= 0 || a <= 0.0) continue;
            const double v = M_.rhs()[r] / a;
            if (v >= M_.lb(j) - 1e-12 && v <= M_.ub(j) + 1e-12) head_[r] = j;
        }
        for (int r = 0; r < m; ++r)
            if (head_[r] < 0) head_[r] = r;
        for (int i = 0; i < m; ++i) st_[head_[i]] = BASIC, pos_[head_[i]] = i;
        for (int j = 0; j < n; ++j)
            if (st_[j] != DEAD) admit(j);
        perturbed_ = false;
        make_factor();
        basis_valid_ = refactor();
    }

    // warm_start's update path: the current factor is valid and the wanted
    // basis differs from it in k <= min(warm_max_updates, the interval
    // left) columns. Each entering column (ascending) is FTRANed and takes
    // the leaving position with the largest |alpha| (a simplex pivot
    // without the ratio test); positions are kept, so the rest of head_
    // and its DSE weights stay put. Then x_B, y and d are recomputed, as
    // refactor() would: O(nnz) and two solves instead of a factorization.
    // False, with nothing but the factor and head_ touched, when the path
    // does not apply or a pivot is too small (the caller refactorises).
    bool warm_by_updates(const std::vector<char>& want) {
        const int m = M_.rows(), n = M_.cols();
        if (!basis_valid_ || !fac_ || (int)head_.size() != m || opt.warm_max_updates <= 0) return false;
        const int budget = std::min(opt.warm_max_updates, refactor_interval() - since_refactor_);
        std::vector<int> enter, leave;   // columns; basis positions
        int basics = 0;
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD || want[j] != BASIC) continue;
            ++basics;
            if (st_[j] != BASIC) {
                enter.push_back(j);
                if ((int)enter.size() > budget) return false;
            }
        }
        if (basics != m) return false;   // warm_start's own check: the crash
        for (int i = 0; i < m; ++i)
            if (want[head_[i]] != BASIC) leave.push_back(i);
        if (leave.size() != enter.size()) return false;
        pivots_before_ = stats_.warm_update_pivots;
        for (int q : enter) {
            ftran_alpha(q);
            double best = 0.0, amax = 0.0;
            size_t at = leave.size();
            for (int i : anz_) amax = std::max(amax, std::fabs(alpha_[i]));
            for (size_t t = 0; t < leave.size(); ++t) {
                const double a = std::fabs(alpha_[leave[t]]);
                if (a > best) best = a, at = t;
            }
            // a weak pivot loses accuracy for every later solve: refactorise
            if (at == leave.size() || best < 10 * opt.pivot_tol || best < 1e-8 * amax) return fail_updates();
            const int r = leave[at];
            if (!(++fac_version_, fac_->update(r, alpha_.data()))) return fail_updates();
            head_[r] = q;
            leave[at] = leave.back(), leave.pop_back();
            ++since_refactor_, ++stats_.warm_update_pivots;
        }
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD) continue;
            pos_[j] = -1, w_[j] = 1.0, pl_[j] = pu_[j] = 0.0;
            if (want[j] == BASIC) continue;
            const char s = status_for(j, want[j]);
            st_[j] = s, x_[j] = rest_value(j, s);
        }
        for (int i = 0; i < m; ++i) st_[head_[i]] = BASIC, pos_[head_[i]] = i;
        for (int j = 0; j < n; ++j)
            if (st_[j] != DEAD) admit(j);
        perturbed_ = false;
        cand_valid_ = false, next_valid_ = false;
        compute_xb();
        compute_y();
        compute_d();
        ++stats_.warm_updated;
        return true;
    }
    long long pivots_before_ = 0;
    // a partly updated factor no longer matches any basis
    bool fail_updates() {
        basis_valid_ = false;
        return false;
    }

    // factorisations give up from here on (push_crossover's): kept here, not
    // only in the factor, as a warm start makes a new one
    std::chrono::steady_clock::time_point factor_deadline_ = std::chrono::steady_clock::time_point::max();
    void set_factor_deadline(std::chrono::steady_clock::time_point t) {
        factor_deadline_ = t;
        if (fac_) fac_->set_deadline(t);
    }
    bool factor_late() const {
        return factor_deadline_ != std::chrono::steady_clock::time_point::max() &&
               std::chrono::steady_clock::now() > factor_deadline_;
    }

    void make_factor() {
        const int m = M_.rows();
        if (opt.factor == 3 || (opt.factor == 0 && m > opt.dense_max_rows)) {
            auto lu = std::make_unique<LuFT>();
            lu->set_markowitz(opt.lu_markowitz);
            lu->set_dense(opt.lu_dense);
            lu->set_lu_auto(opt.lu_auto && !opt.lu_markowitz);   // an explicit choice wins
            lu->set_l_dfs(opt.lu_l_dfs);
            fac_ = std::move(lu);
        }
        else if (opt.factor == 2) fac_ = std::make_unique<SparsePFI>();
        else fac_ = std::make_unique<DenseFactor>();
        fac_ = std::make_unique<CountingFactor>(std::move(fac_), &stats_.work);
        fac_->reset(m);
        fac_->set_deadline(factor_deadline_);
    }

public:
    // Start from a given basis (status per model column: BASIC, AT_LB or
    // AT_UB; a nonbasic is placed at the bound it names, or at its finite
    // one). A basis of the wrong size or a singular one falls back to the
    // crash; returns whether the given basis was taken. Branch and bound
    // restores a node's parent basis this way, and a model rebuilt with
    // new rows (cuts) keeps its basis with the new logicals basic.
    bool warm_start(const std::vector<char>& want) {
        sync_columns();
        const int m = M_.rows(), n = M_.cols();
        if ((int)want.size() != n) {
            dse_exact_ = false, dse_approx_ = false;
            crash();
            return false;
        }
        // the same basic columns: the factor and the DSE weights stand
        const bool exact = dse_exact_;
        const bool approx = dse_approx_;
        dse_exact_ = false, dse_approx_ = false;
        if (warm_by_updates(want)) {
            dse_exact_ = exact && stats_.warm_update_pivots == pivots_before_;
            dse_approx_ = approx && stats_.warm_update_pivots == pivots_before_;
            if (opt.dse_keep_stale && (exact || approx) && !dse_exact_ && (int)dse_.size() == m) dse_approx_ = true;
            return true;
        }
        // stale weights by column for the new basis (dse_keep_stale)
        const bool carry = opt.dse_keep_stale && (exact || approx) && (int)dse_.size() == m && (int)head_.size() == m;
        if (carry) {
            if ((int)wstale_.size() < n) wstale_.resize(n);
            std::fill(wstale_.begin(), wstale_.begin() + n, 0.0);
            for (int i = 0; i < m; ++i) wstale_[head_[i]] = dse_[i];
        }
        head_.clear();
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD) continue;
            pos_[j] = -1, w_[j] = 1.0, pl_[j] = pu_[j] = 0.0;
            if (want[j] == BASIC) {
                head_.push_back(j);
                continue;
            }
            const char s = status_for(j, want[j]);
            st_[j] = s, x_[j] = rest_value(j, s);
        }
        if ((int)head_.size() != m) {
            crash();
            return false;
        }
        for (int i = 0; i < m; ++i) st_[head_[i]] = BASIC, pos_[head_[i]] = i;
        for (int j = 0; j < n; ++j)
            if (st_[j] != DEAD) admit(j);
        perturbed_ = false;
        ++stats_.warm_refactored;
        make_factor();
        basis_valid_ = !factor_late() && refactor();
        if (!basis_valid_) {
            set_factor_deadline(std::chrono::steady_clock::time_point::max());   // (the crash basis is the logicals: cheap)
            crash();
            return false;
        }
        if (carry && (int)dse_.size() == m && !dse_exact_) {
            for (int i = 0; i < m; ++i) {
                const double w = wstale_[head_[i]];
                dse_[i] = w > 0.0 ? w : 1.0;
            }
            hyp_valid_ = false;
            dse_approx_ = true;
        }
        return true;
    }
    bool has_basis() const { return basis_valid_; }

    // The current basis with everything a solve starts from, kept for
    // unfreeze(); its id, 0 when there is nothing safe to keep. One at a
    // time: a later freeze replaces it. It holds for this matrix, these
    // costs and the bounds of now. The factor is refreshed first: every
    // solve from the copy would otherwise carry the updates it had, and
    // reach the next refactorisation that much sooner (bnatt500's trials:
    // 1.4x the time per pivot).
    long long freeze() {
        Frozen& f = frozen_;
        f.id = 0;
        const int m = M_.rows(), n = M_.cols();
        if (!opt.freeze_basis || !basis_valid_ || !fac_ || perturbed_ || refresh_duals_ || (int)head_.size() != m || (int)st_.size() != n)
            return 0;
        for (double s : cshift_)
            if (s != 0.0) return 0;
        for (int j = 0; j < n; ++j)
            if (st_[j] != BASIC && st_[j] != DEAD && (x_[j] != rest_value(j, st_[j]) || pl_[j] != 0.0 || pu_[j] != 0.0)) return 0;
        const long long repairs = stats_.basis_repairs;
        if (!refresh_factor() || stats_.basis_repairs != repairs) return 0;   // (another basis now)
        ensure_yd();
        if (!fac_->save(f.fac)) return 0;
        stats_.work += n + m;
        f.st = st_, f.pos = pos_, f.head = head_, f.x = x_, f.xb = xb_, f.y = y_, f.d = d_, f.dse = dse_;
        f.exact = dse_exact_, f.approx = dse_approx_, f.since = since_refactor_;
        f.rf_base = rf_base_, f.rf_excess = rf_excess_, f.rf_base_n = rf_base_n_;
        f.ymax = ymax_, f.yarg = yarg_;
        f.cols_version = cols_version_;
        f.obj.resize(n);
        for (int j = 0; j < n; ++j) f.obj[j] = M_.obj(j);
        return f.id = ++freezes_;
    }
    // Back to the basis of freeze() == id, bit for bit; false, with nothing
    // touched but the factor, when it no longer applies: another freeze
    // since, other costs or columns, or a bound that is not as it was (the
    // caller warm-starts)
    bool unfreeze(long long id) {
        const Frozen& f = frozen_;
        const int n = M_.cols();
        if (id == 0 || id != f.id || !fac_ || (int)f.st.size() != n || f.cols_version != cols_version_)
            return false;
        // (the costs by value: the dual's perturbation, undone, still
        // leaves another obj_version)
        for (int j = 0; j < n; ++j)
            if (M_.obj(j) != f.obj[j] || (f.st[j] != BASIC && f.st[j] != DEAD && f.x[j] != rest_value(j, f.st[j]))) return false;
        ++fac_version_;
        if (!fac_->restore(*f.fac)) return basis_valid_ = false;
        st_ = f.st, pos_ = f.pos, head_ = f.head, x_ = f.x, xb_ = f.xb, y_ = f.y, d_ = f.d, dse_ = f.dse;
        dse_exact_ = f.exact, dse_approx_ = f.approx, since_refactor_ = f.since;
        rf_base_ = f.rf_base, rf_excess_ = f.rf_excess, rf_base_n_ = f.rf_base_n;
        ymax_ = f.ymax, yarg_ = f.yarg;
        y_stamp_ = d_stamp_ = yd_now();
        std::fill(w_.begin(), w_.end(), 1.0);
        std::fill(pl_.begin(), pl_.end(), 0.0), std::fill(pu_.begin(), pu_.end(), 0.0);
        basis_valid_ = true, perturbed_ = false, refresh_duals_ = false;
        cand_valid_ = next_valid_ = hyp_valid_ = false;
        verified_ = {-1, -1, -1, -1};
        for (int j = 0; j < n; ++j)
            if (st_[j] != DEAD) admit(j);
        stats_.work += n + (long long)head_.size();
        ++stats_.unfreezes;
        return true;
    }
    // the current basis will not be used again (an unfreeze() follows):
    // bound changes until then need not carry x_B along
    void abandon_basis() { basis_valid_ = false; }

private:
    struct Frozen {
        long long id = 0, cols_version = -1;
        std::unique_ptr<BasisFactor> fac;
        std::vector<char> st;
        std::vector<int> pos, head;
        std::vector<double> obj, x, xb, y, d, dse;
        bool exact = false, approx = false;
        int since = 0, rf_base_n = 0, yarg = -1;
        double rf_base = 0.0, rf_excess = 0.0, ymax = 0.0;
    } frozen_;
    long long freezes_ = 0;

public:
    // The DSE weights by model variable (0 for nonbasic), or empty when they
    // are not exact for the current basis. Branch and bound saves them with
    // a node's basis: restoring a basis otherwise costs the next dual solve
    // its exact initialisation (a BTRAN per row, O(m^2)), which on Kramer's
    // arc-flow masters (m ~ 2.5 k) was most of strong branching's time.
    std::vector<double> dual_weights() const {
        const int m = M_.rows();
        if (!basis_valid_ || !dse_exact_ || (int)dse_.size() != m) return {};
        std::vector<double> w(M_.cols(), 0.0);
        for (int i = 0; i < m; ++i) w[head_[i]] = dse_[i];
        return w;
    }
    // Exact DSE weights for the current basis when it has none (a primal
    // pivot, a restore without saved weights): branch and bound calls this
    // before strong branching, so the parent's saved state carries them to
    // every child (HiGHS freezes the basis with its dual edge weights);
    // otherwise each child's dual solve computes them again, a BTRAN per row
    // (supportcase42's RENS sub-MIP: 60 % of its time)
    bool ensure_dual_weights() {
        if (!basis_valid_ || dse_exact_ || opt.dual_pricing != 1 || !opt.dse_exact) return dse_exact_;
        if (M_.rows() > opt.dse_exact_max_rows) return false;
        ++stats_.dse_ensured;
        dse_exact_ = exact_dse_weights();
        dse_approx_ = !dse_exact_;
        return dse_exact_;
    }
    // weights saved by dual_weights() for this same basis; false (nothing
    // changes) when the sizes differ or a basic variable has none
    // kDseUnknown for a basic variable: its weight is computed here
    static constexpr double kDseUnknown = -1.0;
    bool set_dual_weights(const std::vector<double>& w) {
        hyp_valid_ = false;
        const int m = M_.rows();
        if (!basis_valid_ || (int)w.size() != M_.cols()) return false;
        std::vector<double> d(m);
        for (int i = 0; i < m; ++i) {
            double v = w[head_[i]];
            if (v == kDseUnknown) v = opt.dse_new_rows ? row_norm2(i) : 1.0;
            if (!(v > 0.0) || !std::isfinite(v)) return false;
            d[i] = v;
        }
        dse_ = std::move(d);
        dse_exact_ = true;
        return true;
    }
    // DSE weights ||e_i' B^-1||^2: 1 for a basis of logicals (B = +-I);
    // above dse_exact_max_rows unit weights (each BTRAN clears and copies
    // O(m) vectors: an exact pass is O(m^2), hours on gfd's 250 k-row root);
    // else one BTRAN per row, the time limit checked every 64 rows. Returns
    // whether the weights are exact.
    bool exact_dse_weights() {
        hyp_valid_ = false;
        const int m = M_.rows();
        hyp_valid_ = false;
        dse_.assign(m, 1.0);
        bool logical = true;
        for (int i = 0; i < m && logical; ++i) logical = head_[i] < m;
        if (logical) return true;
        if (m > opt.dse_exact_max_rows) return false;
        for (int i = 0; i < m; ++i) {
            if ((i & 63) == 63 && opt.time_limit < 1e99 &&
                std::chrono::duration<double>(std::chrono::steady_clock::now() - solve_start_).count() > opt.time_limit) {
                hyp_valid_ = false;
                std::fill(dse_.begin(), dse_.end(), 1.0);
                return false;
            }
            dse_[i] = row_norm2(i);
        }
        return true;
    }
    // ||e_i' B^-1||^2 within the weights' limits (1 when it overflows)
    double row_norm2(int i) {
        const double* rr = fac_->row(i);
        double w = 0.0;
        if (const std::vector<int>* nz = fac_->row_nz()) {
            for (int k : *nz) w += rr[k] * rr[k];
        } else {
            for (int k = 0, m = M_.rows(); k < m; ++k) w += rr[k] * rr[k];
        }
        return std::isfinite(w) ? std::min(std::max(w, kDseMin), kDseMax) : 1.0;
    }

    // the clock is read every 64 calls, not every 64 pivots: a loop that
    // refactors without completing a pivot (a tiny pivot element, the same
    // row again) kept the count still and never looked at the time
    // (physiciansched3-3's root LP ran 400 s past a 120 s limit)
    mutable unsigned budget_calls_ = 0;
    bool out_of_budget() const {
        if (stats_.iterations >= opt.max_iter) return true;
        if (opt.max_work > 0 && stats_.work >= opt.max_work) return true;
        if ((++budget_calls_ & 63) == 0 && opt.time_limit < 1e99)
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - solve_start_).count() > opt.time_limit;
        return false;
    }
    std::chrono::steady_clock::time_point solve_start_ = std::chrono::steady_clock::now();
    // A fresh factor of the current basis when updates have accumulated
    // since the last one (a solve may now end on an updated factor, see
    // residual_tol). Tableau rows read from an updated LU are noisier: on
    // nursesched-sprint02 Gomory cuts from them took the root's cut loop
    // from 36 k to 97 k pivots. Positions may reorder: read heads after.
    bool refresh_factor() {
        if (!basis_valid_ || since_refactor_ == 0) return basis_valid_;
        basis_valid_ = refactor();
        return basis_valid_;
    }
    // A crossover's face solved and its fixed columns' bounds restored:
    // (kd) of `cols`, those dual infeasible at the current basis (what the
    // primal simplex from here has to repair), and (kp) the rows the basic
    // variables would leave their bounds at were those columns flipped to
    // their other bound (what the dual simplex has to repair)
    std::pair<long long, long long> face_infeasibilities(const std::vector<int>& cols) {
        if (!basis_valid_) return {-1, -1};
        const int m = M_.rows();
        compute_y();
        std::vector<double> r(m, 0.0);
        long long kd = 0;
        for (int j : cols) {
            const char sj = st_[j];
            if (sj != AT_LB && sj != AT_UB && sj != FREE) continue;
            const double d = M_.obj(j) - M_.dot(y_.data(), j);
            const bool bad = (sj == AT_LB && d < -dtol(j)) || (sj == AT_UB && d > dtol(j)) || (sj == FREE && std::fabs(d) > dtol(j));
            if (!bad) continue;
            ++kd;
            const double delta = sj == AT_LB ? ubw(j) - lbw(j) : lbw(j) - ubw(j);
            if (!std::isfinite(delta)) continue;
            const int* ix = M_.col_idx(j);
            const double* v = M_.col_val(j);
            for (int k = 0, nz = M_.col_nnz(j); k < nz; ++k) r[ix[k]] += v[k] * delta;
        }
        fac_->ftran_inplace(r.data());
        long long kp = 0;
        for (int i = 0; i < m; ++i) {
            const int j = head_[i];
            const double x = xb_[i] - r[i], l = lbw(j), u = ubw(j);
            kp += x < l - opt.primal_tol * (1.0 + std::fabs(l)) || x > u + opt.primal_tol * (1.0 + std::fabs(u));
        }
        return {kd, kp};
    }
    // Crossover by pushes (ipx's Crossover::PushAll) from an interior point
    // x, z (per model column, logicals first; z = c - A'y). A basis is chosen
    // by the weights dist-to-bound / |z| (the m largest; refactor repairs a
    // singular choice with logicals). The dual push then takes each basic
    // column with z != 0 to z = 0 along its row of B^-1 (a nonbasic whose z
    // would change sign, or an interior one, blocks and enters); the primal
    // push takes each nonbasic column strictly inside its bounds to a bound
    // along its B^-1 column (a basic reaching a bound blocks and leaves).
    // Every push moves at most one column into the basis, so the pivots are
    // bounded by the interior point's superbasics, not by the distance from a
    // vertex (the face crossover's 15-26 k on Kramer's N100 roots). The
    // result is installed as the current basis; the simplex finishes.
    struct PushStats {
        bool ok = false;
        long long dual_pushes = 0, dual_pivots = 0, primal_pushes = 0, primal_pivots = 0, refactors = 0;
        long long eta_pivots = 0;
        long long reverse_pushes = 0, superbasic = 0, basic_nonzero_z = 0, repairs = 0, basic_nonzero_z2 = 0;
        double seconds = 0.0;
    };
    PushStats push_crossover(const std::vector<double>& x0, const std::vector<double>& zipm, const std::vector<double>& y0,
                             double ztol_rel, std::chrono::steady_clock::time_point deadline) {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        PushStats ps;
        sync_columns();
        const int m = M_.rows(), n = M_.cols();
        if ((int)x0.size() != n || (int)zipm.size() != n || (int)y0.size() != m) return ps;
        // z = c - A'y exactly from the interior point's y (the pushes keep
        // that identity; the IPM's zl - zu meets it only to its tolerance,
        // and it reports 0 on fixed columns)
        std::vector<double> z0(n, 0.0);
        double zres = 0.0;
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD) continue;
            z0[j] = M_.obj(j) - M_.dot(y0.data(), j);
            if (M_.lb(j) != M_.ub(j)) zres = std::max(zres, std::fabs(z0[j] - zipm[j]) / (1.0 + std::fabs(M_.obj(j))));
        }
        if (std::getenv("FEDLP_XO_TRACE")) std::fprintf(stderr, "XO push: |c - A'y - z_ipm| max rel %.2e\n", zres);
        std::vector<double> x(n, 0.0), z(n, 0.0), w(n, 0.0);
        double zmax = 0.0;
        for (int j = 0; j < n; ++j)
            if (st_[j] != DEAD) zmax = std::max(zmax, std::fabs(z0[j]));
        double cmax = 0.0;
        for (int j = m; j < n; ++j)
            if (st_[j] != DEAD) cmax = std::max(cmax, std::fabs(M_.obj(j)));
        // the scale is the costs', not the largest z: nearly dependent rows
        // let y and z run away (qap10: costs to 100, zmax 1e7, so 1 + zmax
        // took every reduced cost under 10 as 0, and the basis came out with
        // d up to 75 wrong; s250r10: costs to 2e-3, zmax 4e3). zmax only
        // through its rounding
        const double zscale = !opt.crossover_cost_scale ? 1.0 + zmax
                              : std::max(cmax >= 1.0 ? 1.0 + cmax : cmax > 0.0 ? cmax : 1.0, 1e-7 * zmax);
        const double ztol = ztol_rel * zscale;
        std::vector<char> want(n, AT_LB);
        std::vector<int> live;
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD) {
                want[j] = DEAD;
                continue;
            }
            const double l = M_.lb(j), u = M_.ub(j);
            double xj = std::min(std::max(x0[j], l), u);
            const double xtol = 1e-6 * (1.0 + std::fabs(xj));
            if (xj - l <= xtol) xj = l;
            else if (u - xj <= xtol) xj = u;
            z[j] = std::fabs(z0[j]) <= ztol ? 0.0 : z0[j];
            x[j] = xj;
            const double dist = std::min(xj - l, u - xj);   // inf for a free column
            w[j] = (std::isfinite(dist) ? dist : 1e30) / (std::fabs(z[j]) + ztol);
            want[j] = (std::isfinite(u) && (!std::isfinite(l) || u - xj < xj - l)) ? AT_UB : AT_LB;
            live.push_back(j);
        }
        if (!m || (int)live.size() < m) return ps;
        std::nth_element(live.begin(), live.begin() + (m - 1), live.end(), [&](int a, int b) { return w[a] > w[b]; });
        for (int k = 0; k < m; ++k) want[live[k]] = BASIC;
        struct FactorDeadline {
            PrimalSimplex& s;
            ~FactorDeadline() { s.set_factor_deadline(Clock::time_point::max()); }
        } factor_deadline{*this};
        if (Clock::now() > deadline) return ps;
        set_factor_deadline(deadline);
        if (!warm_start(want)) return ps;
        // Push pivots modify head_ in place before st_ and pos_ are installed.
        // A timeout or failed pivot must force a rebuild on the next solve.
        basis_valid_ = false;
        std::vector<int> pos(n, -1);
        for (int i = 0; i < m; ++i) pos[head_[i]] = i;
        // a row-wise copy for the dual push's tableau rows
        std::vector<int> rs(m + 1, 0), rc;
        std::vector<double> rv;
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD) continue;
            const int* ix = M_.col_idx(j);
            for (int k = 0, nz = M_.col_nnz(j); k < nz; ++k) ++rs[ix[k] + 1];
        }
        for (int i = 0; i < m; ++i) rs[i + 1] += rs[i];
        rc.resize(rs[m]), rv.resize(rs[m]);
        {
            std::vector<int> fill(rs.begin(), rs.end() - 1);
            for (int j = 0; j < n; ++j) {
                if (st_[j] == DEAD) continue;
                const int* ix = M_.col_idx(j);
                const double* v = M_.col_val(j);
                for (int k = 0, nz = M_.col_nnz(j); k < nz; ++k) rc[fill[ix[k]]] = j, rv[fill[ix[k]]++] = v[k];
            }
        }
        int updates = 0;
        // a singular basis (a small pivot taken by a push) is repaired as
        // refactor() does: each dependent position takes its uncovered row's
        // logical. The point x stays; the column dropped is left superbasic
        // and the install puts it at a bound for the simplex (cycle and
        // perold gave up the whole crossover here)
        // refactorisation by the dual's balance (dual_refactor_adaptive): the
        // pushes' work above the first pushes' (the update file's growth)
        // against the factorisation's cost, between 20 and 1000 updates.
        // datt256 (11 k rows, 258 dense): a fixed 100 took 719
        // refactorisations in 71 k pivots, ~40 % of the crossover
        double rf_base = 0.0, rf_excess = 0.0;
        int rf_base_n = 0;
        long long rf_w = stats_.work;
        auto local_refactor = [&]() {
            ++ps.refactors;
            updates = 0;
            rf_base = rf_excess = 0.0, rf_base_n = 0;
            for (int attempt = 0; attempt < 4; ++attempt) {
                if (++fac_version_, fac_->factorize(M_, head_)) {
                    for (int i = 0; i < m; ++i) pos[head_[i]] = i;
                    return true;
                }
                const auto* sg = fac_->singular();
                if (!sg || sg->empty()) return false;
                bool any = false;
                for (auto [c, r] : *sg) {
                    if (pos[r] >= 0 || c < 0 || c >= m) continue;   // the logical is basic already
                    pos[head_[c]] = -1;
                    head_[c] = r, pos[r] = c;
                    any = true;
                    ++ps.repairs;
                }
                if (!any) return false;
            }
            return false;
        };
        auto replace = [&](int r, int q) {   // q (alpha_ = B^-1 a_q current) enters at position r
            const int l = head_[r];
            const bool upd = (++fac_version_, fac_->update(r, alpha_.data()));
            head_[r] = q, pos[q] = r, pos[l] = -1;
            const double wk = (double)(stats_.work - rf_w);
            rf_w = stats_.work;
            if (rf_base_n < 8) rf_base += (wk - rf_base) / ++rf_base_n;
            else rf_excess += std::max(0.0, wk - rf_base);
            ++updates;
            const double fc = fac_->factor_cost();
            const bool due = fc > 0.0 ? updates >= 1000 || (updates >= 20 && rf_excess > fc) : updates >= 100;
            if (!upd || due) {   // a refused update: the new basis from scratch
                const bool ok = local_refactor();
                rf_w = stats_.work;
                return ok;
            }
            return true;
        };
        // ---- dual push
        std::vector<int> D;
        for (int i = 0; i < m; ++i)
            if (z[head_[i]] != 0.0) D.push_back(head_[i]);
        ps.basic_nonzero_z = (long long)D.size();
        std::sort(D.begin(), D.end(), [&](int a, int b) { return w[a] < w[b]; });
        std::vector<double> arow(n, 0.0);
        std::vector<int> sparse_rows;
        std::vector<int> anzc;
        std::vector<char> mark(n, 0);
        // 1: done, 0: the deadline, -1: a failed pivot
        auto dual_push = [&](const std::vector<int>& D) -> int {
        for (int j : D) {
            if (Clock::now() > deadline) return 0;
            if (pos[j] < 0 || z[j] == 0.0) continue;
            const int r = pos[j];
            const double* rho = fac_->row(r);
            anzc.clear();
            auto scatter = [&](int i) {
                const double ri = rho[i];
                if (ri == 0.0) return;
                for (int e = rs[i]; e < rs[i + 1]; ++e) {
                    const int k = rc[e];
                    if (pos[k] >= 0) continue;
                    if (!mark[k]) mark[k] = 1, anzc.push_back(k);
                    arow[k] += ri * rv[e];
                }
            };
            // Keep the dense scan's accumulation and Harris tie order.
            // The factor owns rho and its pattern until the next solve.
            if (const auto* nz = fac_->row_nz(); nz && nz->size() * 16 < (size_t)m) {
                sparse_rows.assign(nz->begin(), nz->end());
                std::sort(sparse_rows.begin(), sparse_rows.end());
                for (int i : sparse_rows) scatter(i);
            } else {
                for (int i = 0; i < m; ++i) scatter(i);
            }
            const double t = z[j], sg = t > 0 ? 1.0 : -1.0;
            // ratio test (two passes, Harris): s >= 0 the step, z_k(s) = z_k - sg s a_k
            double smin = std::fabs(t);
            for (int k : anzc) {
                const double a = arow[k];
                if (std::fabs(a) < 1e-9) continue;
                const double l = M_.lb(k), u = M_.ub(k);
                if (l == u) continue;
                const double dz = -sg * a;
                const bool atl = x[k] == l, atu = x[k] == u;
                double sk;
                if (atl) {
                    if (dz >= 0 || z[k] < 0) continue;
                    sk = (z[k] + ztol) / -dz;
                } else if (atu) {
                    if (dz <= 0 || z[k] > 0) continue;
                    sk = (-z[k] + ztol) / dz;
                } else {
                    sk = ztol / std::fabs(dz);
                }
                smin = std::min(smin, sk);
            }
            int q = -1;
            double sq = 0.0, best = 0.0;
            if (smin < std::fabs(t)) {
                for (int k : anzc) {
                    const double a = arow[k];
                    if (std::fabs(a) < 1e-9) continue;
                    const double l = M_.lb(k), u = M_.ub(k);
                    if (l == u) continue;
                    const double dz = -sg * a;
                    const bool atl = x[k] == l, atu = x[k] == u;
                    double sk;
                    if (atl) {
                        if (dz >= 0 || z[k] < 0) continue;
                        sk = z[k] / -dz;
                    } else if (atu) {
                        if (dz <= 0 || z[k] > 0) continue;
                        sk = -z[k] / dz;
                    } else {
                        sk = 0.0;
                    }
                    if (sk <= smin && std::fabs(a) > best) best = std::fabs(a), q = k, sq = std::max(sk, 0.0);
                }
            }
            const double step = q < 0 ? std::fabs(t) : sq;
            for (int k : anzc) {
                z[k] -= sg * step * arow[k];
                arow[k] = 0.0, mark[k] = 0;
            }
            if (q < 0) {
                z[j] = 0.0;
                ++ps.dual_pushes;
                continue;
            }
            z[j] = t - sg * step;
            z[q] = 0.0;
            ftran_alpha(q);
            if (std::fabs(alpha_[r]) < 1e-9) return -1;
            if (!replace(r, q)) return -1;
            ++ps.dual_pivots;
            // j is pushed again if it is still basic later (it is not: it left)
        }
        return 1;
        };
        if (dual_push(D) <= 0) return ps;
        // ---- primal push
        auto primal_push = [&]() -> int {
        std::vector<int> P;
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD || pos[j] >= 0) continue;
            const double l = M_.lb(j), u = M_.ub(j);
            if (x[j] == l || x[j] == u) continue;
            if (!std::isfinite(l) && !std::isfinite(u)) continue;
            P.push_back(j);
        }
        ps.superbasic += (long long)P.size();
        // Push near-bound variables first on large faces. They can often
        // leave the interior without a pivot while the basics have slack.
        // On very wide faces keep neighboring columns together instead.
        // Sorting by weight scatters their support across the entire LU.
        if (P.size() <= 1000)
            std::sort(P.begin(), P.end(), [&](int a, int b) { return w[a] > w[b]; });
        else if (m < 50000 || P.size() <= (size_t)m)
            std::sort(P.begin(), P.end(), [&](int a, int b) { return w[a] < w[b]; });
        const double ptol = opt.primal_tol;
        // Primal pushes only need forward solves. Store sparse eta
        // columns for a block of pivots on top of a fixed LU. Index by
        // pivot position so each solve visits only reachable updates.
        bool indexed = m >= 50000 && P.size() >= 5000 && P.size() <= (size_t)m;
        struct Eta { int row, begin, end, next; double pivot; };
        std::vector<Eta> eta;
        std::vector<int> first(indexed ? m : 0, -1), last(first), ix, heap;
        std::vector<double> val;
        std::vector<char> seen(first.size(), 0);
        auto pending = [&](int k, int after) {
            while (k >= 0 && k <= after) k = eta[k].next;
            if (k < 0) return;
            heap.push_back(k);
            std::push_heap(heap.begin(), heap.end(), std::greater<int>());
        };
        auto apply = [&]() {
            for (int i : anz_) {
                seen[i] = 1;
                pending(first[i], -1);
            }
            while (!heap.empty()) {
                std::pop_heap(heap.begin(), heap.end(), std::greater<int>());
                const int k = heap.back();
                heap.pop_back();
                const auto& e = eta[k];
                pending(e.next, k);
                if (alpha_[e.row] == 0) continue;
                const double xq = alpha_[e.row] /= e.pivot;
                for (int t = e.begin; t < e.end; ++t) {
                    const int i = ix[t];
                    if (!seen[i]) {
                        seen[i] = 1;
                        anz_.push_back(i);
                        pending(first[i], k);
                    }
                    alpha_[i] -= xq * val[t];
                }
            }
            for (int i : anz_) seen[i] = 0;
        };
        auto add_eta = [&](int r, int j) {
            const int k = (int)eta.size();
            if (first[r] < 0) first[r] = k;
            else eta[last[r]].next = k;
            last[r] = k;
            const int begin = (int)ix.size();
            for (int i : anz_) {
                if (i == r || alpha_[i] == 0) continue;
                ix.push_back(i);
                val.push_back(alpha_[i]);
            }
            eta.push_back({r, begin, (int)ix.size(), -1, alpha_[r]});
            pos[head_[r]] = -1;
            head_[r] = j;
            pos[j] = r;
            ++ps.eta_pivots;
            if (k < 4095 && ix.size() < (size_t)m * 4 && std::fabs(alpha_[r]) >= 1e-5) return true;
            if (!local_refactor()) return false;
            rf_w = stats_.work;
            if (k < 500) indexed = false;
            for (const auto& e : eta) first[e.row] = -1;
            eta.clear();
            ix.clear();
            val.clear();
            return true;
        };
        // LuFT only clears its original output pattern on the next solve.
        // Clear extra entries even when a push exits early.
        struct ClearFill {
            std::vector<double>& col;
            const std::vector<int>& rows;
            size_t original;
            ~ClearFill() {
                for (size_t t = original; t < rows.size(); ++t) col[rows[t]] = 0.0;
            }
        };
        for (int j : P) {
            if (Clock::now() > deadline) return 0;
            if (pos[j] >= 0) continue;
            const double l = M_.lb(j), u = M_.ub(j);
            double target;
            if (z[j] > 0 && std::isfinite(l)) target = l;
            else if (z[j] < 0 && std::isfinite(u)) target = u;
            else if (!std::isfinite(u) || (std::isfinite(l) && x[j] - l <= u - x[j])) target = l;
            else target = u;
            double delta = target - x[j], sd = delta > 0 ? 1.0 : -1.0;
            ftran_alpha(j);
            ClearFill clear{alpha_, anz_, anz_.size()};
            if (!eta.empty()) {
                apply();
                for (int i : anz_) if (!std::isfinite(alpha_[i])) return -1;
            }
            // basics move by -s sd alpha_i, s in [0, |delta|]
            double smin = std::fabs(delta);
            for (int i : anz_) {
                const double a = sd * alpha_[i];
                if (std::fabs(a) < 1e-9) continue;
                const int b = head_[i];
                const double xb = x[b], lo = M_.lb(b), hi = M_.ub(b);
                if (a > 0) {
                    if (!std::isfinite(lo) || xb < lo - ptol) continue;
                    smin = std::min(smin, (xb - lo + ptol) / a);
                } else {
                    if (!std::isfinite(hi) || xb > hi + ptol) continue;
                    smin = std::min(smin, (hi - xb + ptol) / -a);
                }
            }
            // A zero reduced cost allows either bound. If the nearer
            // one is blocked, try the other with the same FTRAN. Only
            // switch for a full feasible step, never for another pivot.
            if (smin < std::fabs(delta) && z[j] == 0.0 && std::isfinite(l) && std::isfinite(u)) {
                const double other = sd > 0 ? l : u;
                const double move = other - x[j];
                bool feasible = true;
                for (int i : anz_) {
                    const int b = head_[i];
                    const double next = x[b] - move * alpha_[i];
                    if (!(next >= M_.lb(b) - ptol && next <= M_.ub(b) + ptol)) {
                        feasible = false;
                        break;
                    }
                }
                if (feasible) {
                    target = other;
                    delta = move;
                    sd = -sd;
                    smin = std::fabs(delta);
                    ++ps.reverse_pushes;
                }
            }
            int r = -1;
            double sr = 0.0, best = 0.0;
            bool r_upper = false;
            if (smin < std::fabs(delta)) {
                for (int i : anz_) {
                    const double a = sd * alpha_[i];
                    if (std::fabs(a) < 1e-9) continue;
                    const int b = head_[i];
                    const double xb = x[b], lo = M_.lb(b), hi = M_.ub(b);
                    double si;
                    bool up;
                    if (a > 0) {
                        if (!std::isfinite(lo) || xb < lo - ptol) continue;
                        si = (xb - lo) / a, up = false;
                    } else {
                        if (!std::isfinite(hi) || xb > hi + ptol) continue;
                        si = (hi - xb) / -a, up = true;
                    }
                    if (si <= smin && std::fabs(a) > best) best = std::fabs(a), r = i, sr = std::max(si, 0.0), r_upper = up;
                }
            }
            const double step = r < 0 ? std::fabs(delta) : sr;
            for (int i : anz_) x[head_[i]] -= step * sd * alpha_[i];
            if (r < 0) {
                x[j] = target;
                ++ps.primal_pushes;
                continue;
            }
            x[j] += sd * step;
            const int b = head_[r];
            x[b] = r_upper ? M_.ub(b) : M_.lb(b);
            if (!(indexed ? add_eta(r, j) : replace(r, j))) return -1;
            ++ps.primal_pivots;
        }
        return 1;
        };
        // (a second dual push for the superbasics that entered blocked with
        // their z, alternating with the primal one, was tried: datt256 then
        // spent its time limit pushing 6.7 k basics whose z the simplex
        // cleanup settles in 0 pivots, and supportcase19 still failed)
        if (primal_push() <= 0) return ps;
        // ---- install
        if (Clock::now() > deadline) return ps;
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD) continue;
            if (pos[j] >= 0) {
                want[j] = BASIC;
                continue;
            }
            const double l = M_.lb(j), u = M_.ub(j);
            want[j] = (std::isfinite(u) && (!std::isfinite(l) || u - x[j] < x[j] - l)) ? AT_UB : AT_LB;
        }
        ps.ok = warm_start(want);
        ps.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
        if (ps.ok && std::getenv("FEDLP_XO_TRACE")) {
            long long pinf = 0, dinf = 0, zdis = 0, dbig[4] = {0, 0, 0, 0};
            double dmax = 0.0;
            double pmax = 0.0, psum = 0.0;
            for (int i = 0; i < m; ++i) {
                const int j = head_[i];
                const double l = M_.lb(j), u = M_.ub(j), v = xb_[i];
                const double e = v < l ? l - v : (v > u ? v - u : 0.0);
                if (e > opt.primal_tol * (1.0 + std::fabs(e > 0 && v < l ? l : u))) ++pinf, psum += e;
                pmax = std::max(pmax, e);
            }
            for (int j = 0; j < n; ++j) {
                const char sj = st_[j];
                if ((sj != AT_LB && sj != AT_UB && sj != FREE) || M_.lb(j) == M_.ub(j)) continue;
                const double d = d_[j];
                if ((sj == AT_LB && d < -dtol(j)) || (sj == AT_UB && d > dtol(j)) || (sj == FREE && std::fabs(d) > dtol(j))) {
                    ++dinf;
                    const double e = std::fabs(d) / (1.0 + std::fabs(M_.obj(j)));
                    dmax = std::max(dmax, e);
                    dbig[0] += e > 1e-6, dbig[1] += e > 1e-5, dbig[2] += e > 1e-4, dbig[3] += e > 1e-3;
                }
                if ((d > 0) != (z[j] > 0) && std::fabs(d - z[j]) > 1e-6 * (1 + std::fabs(z[j]))) ++zdis;
            }
            std::fprintf(stderr, "XO push installed: primal infeasible %lld (max %.2e sum %.2e), dual infeasible %lld (max rel %.2e; >1e-6 %lld >1e-5 %lld >1e-4 %lld >1e-3 %lld), d vs pushed z sign differs %lld\n",
                         pinf, pmax, psum, dinf, dmax, dbig[0], dbig[1], dbig[2], dbig[3], zdis);
        }
        return ps;
    }
    // the column basic at position i
    int head(int i) const { return head_[i]; }
    // row i of B^-1 (dense, m entries; valid until the next factor call)
    const double* btran_row(int i) {
        if (!basis_valid_) return nullptr;
        return fac_->row(i);
    }
    // The reduced cost the basic variable head(i), sitting at a bound (side
    // +1 lower, -1 upper), has at another optimal dual solution (HiGHS's
    // computeBasicDegenerateDuals): the largest theta with
    // z >= z* + theta |x_h - bound| over the current box, from row i of
    // B^-1 A: x_h = beta - sum a_k x_k, and z = z* + sum d_k (x_k - bound_k)
    // needs d_k + theta s a_k >= 0 at lower (<= 0 at upper). 0: none (a
    // free nonbasic, a reduced cost of the wrong sign, a zero ratio);
    // INFINITY: x_h cannot leave its bound. Model scale; O(nnz) a call.
    double degenerate_dual(int i, int side) {
        if (!basis_valid_) return 0.0;
        const int m = M_.rows(), n = M_.cols();
        const double* rr = fac_->row(i);
        rho_.assign(rr, rr + m);
        rho_dense_ = true;
        double theta = INFINITY;
        for (int j = 0; j < n; ++j) {
            const char sj = st_[j];
            if (sj == BASIC || sj == DEAD || M_.lb(j) == M_.ub(j)) continue;
            const double a = side * M_.dot(rho_.data(), j);
            if (std::fabs(a) <= 1e-9) continue;
            if (sj == FREE) return 0.0;
            if (sj == AT_LB && a < 0) theta = std::min(theta, std::max(0.0, d_[j]) / -a);
            else if (sj == AT_UB && a > 0) theta = std::min(theta, std::max(0.0, -d_[j]) / a);
            if (theta <= 1e-12) return 0.0;
        }
        return theta;
    }
    // The nonbasic part of row i of B^-1 A (logicals included), for cut
    // separation: x_head(i) + sum_j abar_j x_j = xbar_i.
    void tableau_row(int i, std::vector<int>& cols, std::vector<double>& vals) {
        cols.clear(), vals.clear();
        if (!basis_valid_) return;
        const int m = M_.rows(), n = M_.cols();
        const double* rr = fac_->row(i);
        rho_.assign(rr, rr + m);
        rho_dense_ = true;
        for (int j = 0; j < n; ++j) {
            const char sj = st_[j];
            if (sj == BASIC || sj == DEAD) continue;
            const double a = M_.dot(rho_.data(), j);
            if (std::fabs(a) > 1e-12) cols.push_back(j), vals.push_back(a);
        }
    }

private:

    // all_d: recompute every column's reduced cost; otherwise only the
    // working set's (primal pivoting looks at no other column, and sifting
    // re-prices the frozen ones before they are considered)
    bool refactor(bool all_d = true) {
        FEDLP_TIME(t_refactor);
        hyp_valid_ = false;
        ++stats_.refactors;
        since_refactor_ = 0;
        rf_base_ = 0.0, rf_excess_ = 0.0, rf_base_n_ = 0;
        // DSE weights belong to basic columns: carry them through the
        // factor's reordering of positions
        const int m = M_.rows();
        const bool keep_w = (int)dse_.size() == m;
        if (keep_w) {
            if ((int)wcol_.size() < M_.cols()) wcol_.resize(M_.cols());
            for (int i = 0; i < m; ++i) wcol_[head_[i]] = dse_[i];
        }
        bool ok = (++fac_version_, fac_->factorize(M_, head_));
        bool repaired = false;
        for (int attempt = 0; !ok && attempt < 3; ++attempt) {
            // basis repair (as HiGHS and Clp): dependent columns leave for
            // their bounds, the logicals of the rows they left uncovered come
            // in; x_B is recomputed below and the running phase restores
            // feasibility
            const auto* sg = fac_->singular();
            if (!sg || sg->empty()) break;
            bool fine = true;
            for (auto [c, r] : *sg)
                if (st_[r] == BASIC) fine = false;
            if (!fine) break;
            for (auto [c, r] : *sg) {
                const int j = head_[c];
                const char sj = default_status(j);
                st_[j] = sj, x_[j] = rest_value(j, sj), pos_[j] = -1;
                head_[c] = r, st_[r] = BASIC;
            }
            ++stats_.basis_repairs;
            repaired = true;
            cand_valid_ = false, next_valid_ = false;
            ok = (++fac_version_, fac_->factorize(M_, head_));
        }
        if (!ok) {
            dse_exact_ = false, dse_approx_ = false;
            return false;
        }
        if (keep_w)
            for (int i = 0; i < m; ++i) dse_[i] = wcol_[head_[i]];
        if (repaired) {   // the repaired positions' weights are not theirs
            hyp_valid_ = false;
            if (keep_w) std::fill(dse_.begin(), dse_.end(), 1.0);
            dse_exact_ = false, dse_approx_ = false;
        }
        for (int i = 0; i < M_.rows(); ++i) pos_[head_[i]] = i;   // the factor may reorder
        compute_xb();
        compute_y();
        if (all_d || !opt.sifting) compute_d();
        else compute_d_work();
        return true;
    }
    // Infeasibility, checked on the model's own data: y (ray_, from the dual
    // ray or phase 1's duals) combines the rows [A I] z = b into
    // sum_j v_j z_j = y'b, v_j = y'a_j over every live column (logicals
    // included). It proves infeasibility when the left side's range over the
    // true bounds (not the working ones) misses y'b, for y or -y, by more
    // than rounding. Independent of the factor: a basis lost to rounding
    // cannot pass a false proof.
    // Each end of the range is held to its own rounding: 1e-9 of the terms
    // it sums, plus what the products y'a_j lose to cancellation. One
    // magnitude for both ends let the end the proof does not use veto it:
    // ns1952667's node LPs, infeasible by 0.0276 with terms of 1.5e5, were
    // refused for the other end's 3.9e7 (a tolerance of 0.0396) and split
    // on as numerical failures.
    std::vector<double> ray_;
    bool certified_infeasible() {
        const int m = M_.rows(), n = M_.cols();
        if ((int)ray_.size() != m) return false;
        constexpr double eps = std::numeric_limits<double>::epsilon();
        double yb = 0.0, yb_abs = 0.0, ymax = 0.0;
        for (int i = 0; i < m; ++i) {
            const double t = ray_[i] * M_.rhs()[i];
            yb += t, yb_abs += std::fabs(t), ymax = std::max(ymax, std::fabs(ray_[i]));
        }
        if (!(ymax > 0.0) || !std::isfinite(ymax)) return false;
        struct End {
            double sum = 0.0, mag = 0.0, err = 0.0;
            bool inf = false;
            void add(double v, double verr, double bound, bool tiny) {
                if (std::isfinite(bound)) sum += v * bound, mag += std::fabs(v * bound), err += verr * std::fabs(bound);
                else if (!tiny) inf = true;
            }
        } lo, hi;
        const double vtiny = 1e-12 * ymax;
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD) continue;
            const int* ix = M_.col_idx(j);
            const double* a = M_.col_val(j);
            const int nz = M_.col_nnz(j);
            double v = 0.0, vabs = 0.0;
            for (int k = 0; k < nz; ++k) {
                const double t = ray_[ix[k]] * a[k];
                v += t, vabs += std::fabs(t);
            }
            if (vabs == 0.0) continue;
            const double verr = (nz + 1) * eps * vabs;
            const bool tiny = std::fabs(v) <= vtiny;   // rounding: does not open an infinite end
            const double l = M_.lb(j), u = M_.ub(j);
            hi.add(v, verr, v > 0 ? u : l, tiny);
            lo.add(v, verr, v > 0 ? l : u, tiny);
        }
        const double yerr = (m + 1) * eps * yb_abs;
        auto tol = [&](const End& e) { return 1e-9 * (1.0 + std::fabs(yb) + e.mag) + e.err + yerr; };
        return (!hi.inf && hi.sum < yb - tol(hi)) || (!lo.inf && lo.sum > yb + tol(lo));
    }

    // The end-of-solve confirmation on the current factor (residual_tol):
    // x_B afresh and its residual b - A x over every column (logicals are
    // columns), relative to 1 + max(|b|_inf, |x_B|_inf). False when it is
    // off: the caller refactorises (which recomputes x_B, y and d again).
    bool fresh_primal_accurate() {
        if (!(opt.residual_tol > 0.0)) return false;
        // nothing moved since the last confirmation (the dual's, then
        // phase 2 without a pivot): it stands
        const std::array<long long, 4> key{solves_, stats_.iterations, stats_.cleanups, stats_.dual_flips};
        if (key == verified_) return true;
        compute_xb();
        const int m = M_.rows(), n = M_.cols();
        res_.assign(M_.rhs().begin(), M_.rhs().end());
        // each row against its own magnitude, 1 + |b_i| + sum |a_ij x_j|: a
        // global max(|b|, |x_B|) let one huge basic slack (a loose capacity
        // row's 1e6) excuse 3e-6 errors in the unit rows - a big-M column
        // left basic at 1.5e-9, the objective 1.5e-3 off
        rmag_.assign(m, 1.0);
        for (int i = 0; i < m; ++i) rmag_[i] += std::fabs(res_[i]);
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD) continue;
            const double v = value(j);
            if (v == 0.0) continue;
            const int* ix = M_.col_idx(j);
            const double* a = M_.col_val(j);
            for (int k = 0, nz = M_.col_nnz(j); k < nz; ++k) {
                const double t = a[k] * v;
                res_[ix[k]] -= t, rmag_[ix[k]] += std::fabs(t);
            }
        }
        bool ok = true;
        for (int i = 0; i < m && ok; ++i) ok = std::fabs(res_[i]) <= opt.residual_tol * rmag_[i];
        ++(ok ? stats_.residual_checks : stats_.residual_refactors);
        if (ok) verified_ = key;
        return ok;
    }
    long long solves_ = 0;   // solve() calls: tells confirmations of different solves apart
    std::array<long long, 4> verified_{-1, -1, -1, -1};
    // the same, then y and every reduced cost afresh with the dual residual
    // c_B - B'y relative to 1 + max(|c_B|_inf, |y|_inf)
    bool fresh_solution_accurate() {
        if (!fresh_primal_accurate()) return false;
        if (!y_current()) compute_y();
        const int m = M_.rows();
        double r = 0.0, scale = std::max(1.0, ymax_);
        for (int i = 0; i < m; ++i) {
            const int j = head_[i];
            scale = std::max(scale, std::fabs(M_.obj(j)));
            r = std::max(r, std::fabs(M_.obj(j) - M_.dot(y_.data(), j)));
        }
        if (r > opt.residual_tol * scale) {
            --stats_.residual_checks, ++stats_.residual_refactors;
            return false;
        }
        if (!d_current()) compute_d();
        else {
            ++stats_.yd_reused;
            if (yd_check_) check_yd();
        }
        return true;
    }
    std::vector<double> res_, rmag_;

    void compute_d_work() {
        for (int j : work_)
            d_[j] = st_[j] == BASIC || st_[j] == DEAD ? 0.0 : M_.obj(j) - M_.dot(y_.data(), j);
        cand_valid_ = false;
    }

    void compute_xb() {
        const int m = M_.rows();
        stats_.work += M_.nnz() + M_.cols();
        std::vector<double> r(M_.rhs());
        for (int j = 0; j < M_.cols(); ++j) {
            if (st_[j] == BASIC || st_[j] == DEAD || x_[j] == 0.0) continue;
            const int* ix = M_.col_idx(j);
            const double* v = M_.col_val(j);
            for (int k = 0, nz = M_.col_nnz(j); k < nz; ++k) r[ix[k]] -= v[k] * x_[j];
        }
        fac_->ftran_inplace(r.data());
        xb_ = r;
        (void)m;
    }
    // y and d as of a basis (factor events), costs and column set: a
    // recomputation on an unchanged stamp gives the same bits, and is
    // skipped (a node LP's solve took y and d afresh 3-4 times, O(nnz)
    // each: at its start, after the dual phase, in the final check)
    long long fac_version_ = 0, cols_version_ = 0;
    struct YdStamp {
        long long fac = -1, obj = -1, cols = -1;
        bool operator==(const YdStamp& o) const { return fac == o.fac && obj == o.obj && cols == o.cols; }
    };
    YdStamp y_stamp_, d_stamp_;
    YdStamp yd_now() const { return {fac_version_, M_.obj_version(), cols_version_}; }
    bool y_current() const { return y_stamp_ == yd_now(); }
    bool d_current() const { return y_current() && d_stamp_ == yd_now(); }
    void ensure_yd() {
        if (!y_current()) compute_y(), compute_d();
        else if (!d_current()) compute_d();
        else {
            ++stats_.yd_reused;
            if (yd_check_) check_yd();
        }
    }
    const bool yd_check_ = std::getenv("FEDLP_YD_CHECK") != nullptr;
    void check_yd() {
        const std::vector<double> y0 = y_, d0 = d_;
        compute_y(), compute_d();
        for (size_t i = 0; i < y0.size(); ++i)
            if (y0[i] != y_[i]) { std::fprintf(stderr, "FEDLP_YD_CHECK: y[%zu] %.17g vs %.17g\n", i, y0[i], y_[i]); std::abort(); }
        for (size_t j = 0; j < d0.size(); ++j)
            if (d0[j] != d_[j]) { std::fprintf(stderr, "FEDLP_YD_CHECK: d[%zu] %.17g vs %.17g st %d\n", j, d0[j], d_[j], (int)st_[j]); std::abort(); }
    }
    void compute_y() {
        const int m = M_.rows();
        stats_.work += 2LL * m;
        y_stamp_ = yd_now();
        y_.assign(m, 0.0);
        for (int i = 0; i < m; ++i) y_[i] = M_.obj(head_[i]);
        fac_->btran_inplace(y_.data());
        update_ymax();
    }
    void compute_d() {
        stats_.work += M_.nnz() + M_.cols();   // (full passes metered: phase setups were most of short node LPs' time)
        d_stamp_ = yd_now();
        for (int j = 0; j < M_.cols(); ++j)
            d_[j] = st_[j] == BASIC || st_[j] == DEAD ? 0.0 : M_.obj(j) - M_.dot(y_.data(), j);
        cand_valid_ = false;
    }

    // largest bound violation of a basic variable, against working bounds
    // the largest bound violation of a basic variable, relative to the
    // bound (v / (1 + |bound|)): the measure every phase's per-row test uses,
    // so a basis one phase accepts the others do too
    double infeasibility() const {
        double v = 0.0;
        for (int i = 0; i < M_.rows(); ++i) {
            const int j = head_[i];
            const double l = lbw(j), u = ubw(j);
            if (xb_[i] < l) v = std::max(v, (l - xb_[i]) / (1.0 + std::fabs(l)));
            else if (xb_[i] > u) v = std::max(v, (xb_[i] - u) / (1.0 + std::fabs(u)));
        }
        return v;
    }

    // ------------------------------------------------------------ pricing
    bool eligible(int j) const {
        // the sign of d_j rejects nearly every column: test it first, the
        // tolerance and the bounds only for the few left
        const char s = st_[j];
        const double d = d_[j];
        if (s == AT_LB) {
            if (d >= 0.0) return false;
        } else if (s == AT_UB) {
            if (d <= 0.0) return false;
        } else if (s == FREE) {
            return std::fabs(d) > dtol(j);
        } else {
            return false;   // basic or removed
        }
        const double t = dtol(j);
        if (s == AT_LB ? d >= -t : d <= t) return false;
        return lbw(j) != ubw(j);
    }
    // Attractive-column list: the working-set columns that price out.
    // Selection scans it (dropping those no longer eligible) instead of the
    // whole working set; after a row-wise pivot only the touched columns
    // can change, so only they are checked for admission. Rebuilt whenever
    // the reduced costs are recomputed.
    void note_attractive(int j) {
        if (cand_valid_ && in_work_[j] && !in_cand_[j] && eligible(j))
            in_cand_[j] = 1, cand_.push_back(j);
    }
    void rebuild_cand() {
        for (int j : cand_) in_cand_[j] = 0;
        cand_.clear();
        for (int j : work_)
            if (!in_cand_[j] && eligible(j)) in_cand_[j] = 1, cand_.push_back(j);
        cand_valid_ = true;
    }
    // Partial pricing: from a rotating position, re-price sections of the
    // working set from the current duals and take the best eligible column
    // of the first section that has one (Dantzig, scaled by 1 + |a_j|^2).
    int select_partial() {
        const size_t n = work_.size();
        if (!n) return -1;
        const size_t sec = std::max<size_t>(1000, n / 8);
        size_t scanned = 0, pos = ppos_ % n;
        while (scanned < n) {
            const size_t end = std::min(n, pos + sec);
            int q = -1;
            double best = 0.0;
            for (size_t k = pos; k < end; ++k) {
                const int j = work_[k];
                const char sj = st_[j];
                if (sj == BASIC || sj == DEAD) continue;
                d_[j] = M_.obj(j) - M_.dot(y_.data(), j);
                if (!eligible(j)) continue;
                const double sc = d_[j] * d_[j] / cnorm(j);
                if (sc > best) best = sc, q = j;
            }
            scanned += end - pos;
            pos = end >= n ? 0 : end;
            if (q >= 0) {
                ppos_ = pos;
                return q;
            }
        }
        return -1;
    }
    // Multiple pricing: the best mp_candidates eligible working columns by
    // Devex score, from fresh reduced costs (a major iteration).
    void mp_major() {
        ++stats_.majors;
        mp_minor_ = 0;
        std::vector<std::pair<double, int>> sc;
        for (int j : work_) {
            const char sj = st_[j];
            if (sj == BASIC || sj == DEAD) continue;
            d_[j] = M_.obj(j) - M_.dot(y_.data(), j);
            if (eligible(j)) sc.push_back({d_[j] * d_[j] / w_[j], j});
        }
        const size_t K = std::min(sc.size(), (size_t)std::max(1, opt.mp_candidates));
        std::nth_element(sc.begin(), sc.begin() + K, sc.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        mp_list_.clear();
        for (size_t k = 0; k < K; ++k) mp_list_.push_back(sc[k].second);
    }
    int select_multi() {
        if (mp_list_.empty() || mp_minor_ >= opt.mp_max_minor) mp_major();
        for (int round = 0; round < 2; ++round) {
            int q = -1;
            double best = 0.0;
            for (int j : mp_list_) {
                if (!eligible(j)) continue;
                const double sc = d_[j] * d_[j] / w_[j];
                if (sc > best) best = sc, q = j;
            }
            if (q >= 0) {
                ++mp_minor_;
                return q;
            }
            if (round == 0) mp_major();   // the candidates ran out: re-price
        }
        return -1;
    }

    double cnorm(int j) const {
        const double* v = M_.col_val(j);
        double s = 1.0;
        for (int k = 0, n = M_.col_nnz(j); k < n; ++k) s += v[k] * v[k];
        return s;
    }

    int select_devex() {
        if (!cand_valid_) rebuild_cand();
        int q = -1;
        double best = 0.0;
        size_t w = 0;
        for (size_t k = 0; k < cand_.size(); ++k) {
            const int j = cand_[k];
            if (!eligible(j)) {
                in_cand_[j] = 0;
                continue;
            }
            cand_[w++] = j;
            const double sc = d_[j] * d_[j] / w_[j];
            if (sc > best) best = sc, q = j;
        }
        cand_.resize(w);
        return q;
    }

    // ------------------------------------------------------------ ratio test
    struct Step {
        int r = -1;          // leaving position, -1: bound flip
        double theta = 0.0;
        bool unbounded = false;
        bool hit_lo = false; // the leaving variable reached lo(r) (else hi(r))
    };

    // Harris two-pass test for entering q moving in direction dir (+1 up).
    // lo/hi(i): bounds the basic variable at position i must respect.
    template <class Lo, class Hi>
    Step ratio_test(int q, double dir, Lo lo, Hi hi) {
        const int m = M_.rows();
        const double tol = opt.primal_tol, piv = opt.pivot_tol;
        const double range = ubw(q) - lbw(q);
        double tmax = range;
        (void)m;
        for (int i : anz_) {
            const double a = dir * alpha_[i];
            if (a > piv) {
                const double l = lo(i);
                if (l > -kInf) tmax = std::min(tmax, (xb_[i] - l + tol) / a);
            } else if (a < -piv) {
                const double u = hi(i);
                if (u < kInf) tmax = std::min(tmax, (u - xb_[i] + tol) / -a);
            }
        }
        Step s;
        if (!(tmax < kInf)) {
            s.unbounded = true;
            return s;
        }
        if (range <= tmax) {   // bound flip of the entering variable
            s.theta = range;
            return s;
        }
        double bestpiv = 0.0;
        for (int i : anz_) {
            const double a = dir * alpha_[i];
            double t;
            if (a > piv) {
                const double l = lo(i);
                if (!(l > -kInf)) continue;
                t = (xb_[i] - l) / a;
            } else if (a < -piv) {
                const double u = hi(i);
                if (!(u < kInf)) continue;
                t = (u - xb_[i]) / -a;
            } else {
                continue;
            }
            // ties (|alpha| = 1 is common in set partitioning) go to the lowest
            // position, independent of the order anz_ lists them in
            const double fa = std::fabs(a);
            if (t <= tmax && (fa > bestpiv || (fa == bestpiv && i < s.r)))
                bestpiv = fa, s.r = i, s.theta = t, s.hit_lo = a > 0;
        }
        if (s.theta < 0.0) s.theta = 0.0;   // the leaving bound gets shifted (see pivot)
        return s;
    }

    // ------------------------------------------------------------ pivoting
    // Pivot q in at position r after a step theta in direction dir. With
    // `maintain`, updates the reduced costs, Devex weights and duals
    // through the row-wise pivot row (phase 2); otherwise they are
    // recomputed later (phase 1). Returns false on numerical failure.
    bool pivot(int q, int r, double dir, double theta, bool maintain, bool to_upper) {
        // a basis change the DSE weights do not follow (stale, kept: dse_keep_stale)
        if (opt.dse_keep_stale && (dse_exact_ || dse_approx_) && (int)dse_.size() == M_.rows()) dse_exact_ = false, dse_approx_ = true;
        else dse_exact_ = false, dse_approx_ = false;
        const bool partial = maintain && partial_;
        const bool multi = maintain && multi_;
        const int m = M_.rows();
        const int l = head_[r];
        // primal update
        for (int i : anz_) xb_[i] -= dir * theta * alpha_[i];
        const double xq = x_[q] + dir * theta;
        // the leaving variable rests at the bound it reached; when Harris
        // let it overshoot, that bound is shifted to its value
        const double xl = xb_[r];
        if (to_upper) {
            if (xl > ubw(l)) pu_[l] += xl - ubw(l), perturbed_ = true;
            x_[l] = ubw(l), st_[l] = AT_UB;
        } else {
            if (xl < lbw(l)) pl_[l] += lbw(l) - xl, perturbed_ = true;
            x_[l] = lbw(l), st_[l] = AT_LB;
        }
        pos_[l] = -1;
        admit(l);
        bool stable = true;
        if (maintain) {
            const double arq = alpha_[r];
            {
                FEDLP_TIME(t_btran);
                const double* rr = fac_->row(r);
                rho_.assign(rr, rr + m);
                rho_dense_ = true;
                rho_pattern();
            }
            const double td = d_[q] / arq;
            const double wq = w_[q];
            const double inv2 = 1.0 / (arq * arq);
            double arq_row = 0.0, wmax = 0.0;
            // The pivot row alpha_r = e_r' B^-1 A over the nonbasic columns:
            // row-wise through the nonzeros of e_r' B^-1 when that is
            // sparse, else column by column (sequential memory), fused with
            // the reduced-cost and Devex updates and the choice of the next
            // entering column (hybrid, as in HiGHS).
            long long rowcost = 0;
            for (int k : rnz_) rowcost += (long long)M_.row(k).size();
            if (partial) {
                // partial pricing: no pivot row; only the duals move
                // (below), and pricing re-prices a section from them
                arq_row = M_.dot(rho_.data(), q);
                d_[l] = -td;
            } else if (multi) {
                // multiple pricing: the pivot row only on the candidates
                arq_row = M_.dot(rho_.data(), q);
                d_[l] = -td;
                w_[l] = std::max(wq * inv2, 1.0);
                for (int j : mp_list_) {
                    if (j == q || j == l || st_[j] == BASIC || st_[j] == DEAD) continue;
                    const double a = M_.dot(rho_.data(), j);
                    if (a == 0.0) continue;
                    d_[j] -= td * a;
                    w_[j] = std::max(w_[j], a * a * inv2 * wq);
                    wmax = std::max(wmax, w_[j]);
                }
            } else if (3 * rowcost < M_.nnz()) {
                FEDLP_TIME(t_rowwise);
                ++stats_.row_pivots;
                for (int k : rnz_) {
                    const double rk = rho_[k];
                    for (const auto& e : M_.row(k)) {
                        const int j = e.col;
                        if (st_[j] == BASIC || st_[j] == DEAD || !in_work_[j]) continue;
                        if (!in_touched_[j]) in_touched_[j] = 1, touched_.push_back(j), acc_[j] = 0.0;
                        acc_[j] += rk * e.val;
                    }
                }
                arq_row = in_touched_[q] ? acc_[q] : 0.0;
                for (int j : touched_) {
                    const double a = acc_[j];
                    if (j != q && j != l) {
                        d_[j] -= td * a;
                        w_[j] = std::max(w_[j], a * a * inv2 * wq);
                        wmax = std::max(wmax, w_[j]);
                    }
                    in_touched_[j] = 0, acc_[j] = 0.0;
                }
                d_[l] = -td;
                w_[l] = std::max(wq * inv2, 1.0);
                for (int j : touched_)
                    if (j != q) note_attractive(j);
                touched_.clear();
            } else {
                FEDLP_TIME(t_colwise);
                ++stats_.col_pivots;
                d_[l] = -td;
                w_[l] = std::max(wq * inv2, 1.0);
                double best = 0.0;
                int bq = -1;
                if (eligible(l)) best = d_[l] * d_[l] / w_[l], bq = l;
                arq_row = M_.dot(rho_.data(), q);
                // one column's share: its pivot-row entry, reduced cost,
                // Devex weight and candidacy (columns are independent)
                // locals, written back once: through the reference
                // parameters the compiler must assume they alias d_ / w_
                auto pass = [&](size_t lo, size_t hi, double& obest, int& obq, double& owmax) {
                    double lbest = obest, lwmax = owmax;
                    int lbq = obq;
                    const double* rho = rho_.data();
                    double* d = d_.data();
                    double* w = w_.data();
                    const char* st = st_.data();
                    const int* wk = work_.data();
                    for (size_t k = lo; k < hi; ++k) {
                        const int j = wk[k];
                        const char sj = st[j];
                        if (sj == BASIC || sj == DEAD || j == l || j == q) continue;
                        const double a = M_.dot(rho, j);
                        if (a != 0.0) {
                            d[j] -= td * a;
                            const double nw2 = a * a * inv2 * wq;
                            if (nw2 > w[j]) w[j] = nw2;
                            if (w[j] > lwmax) lwmax = w[j];
                        }
                        if (eligible(j)) {
                            // ties to the lowest index: the same choice
                            // however the pass is split across threads
                            const double sc = d[j] * d[j] / w[j];
                            if (sc > lbest || (sc == lbest && sc > 0.0 && j < lbq)) lbest = sc, lbq = j;
                        }
                    }
                    obest = lbest, obq = lbq, owmax = lwmax;
                };
                const size_t nw = work_.size();
                if (opt.threads > 1 && work_nnz() > opt.parallel_min_nnz) {
                    ThreadPool& tp = ThreadPool::global(opt.threads - 1);
                    const int chunks = tp.size() * 4;
                    std::vector<double> cb(chunks, 0.0), cw(chunks, 0.0);
                    std::vector<int> cq(chunks, -1);
                    tp.run(chunks, [&](int c) {
                        pass(nw * c / chunks, nw * (c + 1) / chunks, cb[c], cq[c], cw[c]);
                    });
                    for (int c = 0; c < chunks; ++c) {
                        wmax = std::max(wmax, cw[c]);
                        if (cq[c] >= 0 && (cb[c] > best || (cb[c] == best && cq[c] < bq)))
                            best = cb[c], bq = cq[c];
                    }
                    ++stats_.parallel_passes;
                } else {
                    pass(0, nw, best, bq, wmax);
                }
                next_q_ = bq;
                next_valid_ = true;
                cand_valid_ = false;   // every working column was re-priced
            }
            stable = pivots_agree(arq_row, arq);
            for (int k : rnz_) y_[k] += td * rho_[k];
            // exact: a stale (only growing) |y|_inf loosens the tolerance
            // and stops solves early (on rm_M8N40_1 the CG went 137 -> 542
            // iterations)
            update_ymax(rnz_);
            if (wmax > 1e8) {   // reset the reference framework
                std::fill(w_.begin(), w_.end(), 1.0);
                next_valid_ = false;
            }
        }
        {
            FEDLP_TIME(t_fupdate);
            if (!(++fac_version_, fac_->update(r, alpha_.data()))) stable = false;
        }
        head_[r] = q, pos_[q] = r, st_[q] = BASIC, xb_[r] = xq, d_[q] = 0.0;
        if (!stable) {
            ++stats_.stability_refactors;
            if (opt.raise_pivot_threshold && since_refactor_ < 10 && fac_->raise_pivot_threshold()) ++stats_.threshold_raises;
        }
        const int interval = refactor_interval();
        if (!stable || ++since_refactor_ >= interval) {
            next_valid_ = false;   // the reduced costs are recomputed
            if (!refactor(!maintain_work_only_)) return false;
        }
        return true;
    }

    // Optimal on the working set: price the frozen columns with the
    // current duals and admit the eligible ones; evict the least attractive
    // working columns past the cap. Returns whether any column was admitted.
    bool sift() {
        cand_valid_ = false;
        ++stats_.sifts;
        const int m = M_.rows(), n = M_.cols();
        stats_.work += M_.nnz() + n;
        const size_t cap = (size_t)std::max<double>(opt.work_min, opt.work_per_row * m);
        int added = 0;
        for (int j = m; j < n; ++j) {
            if (in_work_[j] || st_[j] == BASIC || st_[j] == DEAD) continue;
            d_[j] = M_.obj(j) - M_.dot(y_.data(), j);
            if (eligible(j)) {
                w_[j] = 1.0;
                admit(j);
                ++added;
            }
        }
        stats_.admitted += added;
        // compact the list; past the cap, evict the nonbasic structurals
        // whose reduced costs keep them furthest from entering
        std::vector<std::pair<double, int>> cand;
        size_t w = 0;
        for (int j : work_) {
            if (st_[j] == DEAD) { in_work_[j] = 0; continue; }
            if (j >= m && st_[j] != BASIC && !eligible(j))
                cand.push_back({st_[j] == AT_LB ? d_[j] : st_[j] == AT_UB ? -d_[j] : 0.0, j});
            work_[w++] = j;
        }
        work_.resize(w);
        if (cand.size() > cap) {
            const size_t drop = cand.size() - cap / 2;
            std::nth_element(cand.begin(), cand.begin() + drop, cand.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            for (size_t k = 0; k < drop; ++k) in_work_[cand[k].second] = 0;
            stats_.evicted += drop;
            w = 0;
            for (int j : work_)
                if (in_work_[j]) work_[w++] = j;
            work_.resize(w);
        }
        return added > 0;
    }

    // After repeated clean-up rounds, primal violations of rounding size (at
    // most feas_accept, relative) are accepted: the basics snapped to the
    // bounds they violate, as phase 1 and the dual ratio test snap what no
    // pivot repairs. Without it the loop ran its 50 rounds out and the solve
    // failed: on neos-4954672-berkel phase 1 (which perturbs) and the
    // clean-up alternated between bases 2e-9 and 1.2e-8 infeasible against
    // primal_tol 1e-9 (every node LP failure, 42 in 60 s); on
    // neos-4387871-tavua phase 1 snapped 5.6e-8 and the fresh x_B undid it,
    // with no pivot in between. False above feas_accept, or before round 3.
    bool snap_after_cleanups(int round) {
        if (round < 3 || infeasibility() > opt.feas_accept) return false;
        for (int i = 0, m = M_.rows(); i < m; ++i) {
            const int j = head_[i];
            const double l = lbw(j), u = ubw(j);
            if (xb_[i] < l) xb_[i] = l;
            else if (xb_[i] > u) xb_[i] = u;
        }
        verified_[0] = -1;   // x_B moved without a pivot
        ++stats_.snapped_cleanups;
        return true;
    }

    // after a fresh compute_d: admit every eligible column; any?
    bool admit_eligible_all() {
        bool any = false;
        for (int j = 0, n = M_.cols(); j < n; ++j)
            if (eligible(j)) admit(j), any = true;
        return any;
    }

    // relax the bounds degenerate basic variables sit on
    void perturb() {
        cand_valid_ = false;
        ++stats_.perturbations;
        perturbed_ = true;
        for (int i = 0; i < M_.rows(); ++i) {
            const int j = head_[i];
            const double l = lbw(j), u = ubw(j);
            const double tl = opt.primal_tol * (1.0 + std::fabs(l));
            if (std::isfinite(l) && std::fabs(xb_[i] - l) <= tl)
                pl_[j] += (1.0 + urand()) * opt.perturb * (1.0 + std::fabs(M_.lb(j)));
            const double tu = opt.primal_tol * (1.0 + std::fabs(u));
            if (std::isfinite(u) && std::fabs(xb_[i] - u) <= tu)
                pu_[j] += (1.0 + urand()) * opt.perturb * (1.0 + std::fabs(M_.ub(j)));
        }
    }
    void unperturb() {
        cand_valid_ = false;
        perturbed_ = false;
        for (int j = 0; j < M_.cols(); ++j) {
            pl_[j] = pu_[j] = 0.0;
            if (st_[j] == AT_LB || st_[j] == AT_UB) x_[j] = rest_value(j, st_[j]);
        }
        compute_xb();
    }

    // ------------------------------------------------------------ phases
    // Phase 2 from a primal feasible basis. Returns Optimal when no
    // column prices out (against the maintained reduced costs).
    Status phase2(bool allow_perturb) {
        int& degenerate = degenerate_;   // the streak spans the rounds of a solve
        next_valid_ = false;
        if (partial_ || multi_) compute_d_work();   // a previous phase priced lazily
        partial_ = multi_ = false;
        mp_list_.clear();
        struct Flag {
            bool& f;
            Flag(bool& x) : f(x) { f = true; }
            ~Flag() { f = false; }
        } only_work(maintain_work_only_);
        while (true) {
            if (out_of_budget()) return Status::IterationLimit;
            int q;
            {
                FEDLP_TIME(t_select);
                const bool was = partial_ || multi_;
                partial_ = opt.partial_min_cols > 0 && (int)work_.size() > opt.partial_min_cols;
                multi_ = !partial_ && opt.mp_min_cols > 0 && (int)work_.size() > opt.mp_min_cols;
                if (was && !partial_ && !multi_) compute_d_work(), next_valid_ = false;   // back to maintained d
                q = partial_ ? select_partial() : multi_ ? select_multi()
                    : next_valid_ ? next_q_ : select_devex();
            }
            next_valid_ = false;
            if (q < 0) {
                bool admitted;
                {
                    FEDLP_TIME(t_sift);
                    admitted = opt.sifting && sift();
                }
                if (!admitted) return Status::Optimal;
                const bool was2 = partial_ || multi_;
                partial_ = opt.partial_min_cols > 0 && (int)work_.size() > opt.partial_min_cols;
                multi_ = !partial_ && opt.mp_min_cols > 0 && (int)work_.size() > opt.mp_min_cols;
                if (was2 && !partial_ && !multi_) compute_d_work();
                mp_list_.clear();   // the working set changed: re-price
                q = partial_ ? select_partial() : multi_ ? select_multi() : select_devex();
                if (q < 0) return Status::Optimal;
            }
            const double dir = d_[q] < 0 ? 1.0 : -1.0;
            {
                FEDLP_TIME(t_ftran);
                ftran_alpha(q);
            }
            Step s;
            {
                FEDLP_TIME(t_ratio);
                s = ratio_test(q, dir, [&](int i) { return lbw(head_[i]); },
                               [&](int i) { return ubw(head_[i]); });
            }
            if (s.unbounded) return Status::Unbounded;
            ++stats_.iterations;
            stats_.work += std::min<long long>(work_nnz(), M_.nnz()) / 4 + (long long)anz_.size();
            if (s.r < 0) {
                for (int i : anz_) xb_[i] -= dir * s.theta * alpha_[i];
                x_[q] = dir > 0 ? ubw(q) : lbw(q);
                st_[q] = dir > 0 ? AT_UB : AT_LB;
                ++stats_.flips;
                continue;
            }
            const bool to_upper = !s.hit_lo;
            const bool degen = s.theta * std::fabs(alpha_[s.r]) <= opt.primal_tol;
            if (degen) ++stats_.degenerate;
            degenerate = degen ? degenerate + 1 : 0;
            bool pivoted;
            {
                FEDLP_TIME(t_pivot);
                pivoted = pivot(q, s.r, dir, s.theta, true, to_upper);
            }
            if (!pivoted) return Status::Numerical;
            if (allow_perturb && degenerate >= opt.degenerate_trigger) {
                perturb();
                degenerate = 0;
            }
        }
    }

    // Sum-of-infeasibilities phase 1: an infeasible basic variable's
    // violated bound is relaxed to infinity and it gets cost -1 (below its
    // lower bound) or +1 (above its upper bound).
    Status phase1() {
        const int m = M_.rows();
        std::vector<double> c1(m), y1(m);
        const long long p1_start = stats_.phase1_iterations;
        // the columns pricing can take this call, ascending: not dead, and
        // basic or not fixed. Within phase 1 only basic columns' bounds move
        // (the leaving variable's Harris shift, perturb()), so a nonbasic
        // fixed one stays out. After a crossover nearly every column is
        // fixed (TI_N100_M2_R0_1: 259598 of 259671) and the pricing scan
        // over them was most of phase 1, 16 % of the root
        std::vector<int> p1cand;
        {
            const int n = M_.cols();
            p1cand.reserve(n);
            for (int j = 0; j < n; ++j) {
                const char s = st_[j];
                if (s != DEAD && (s == BASIC || lbw(j) != ubw(j))) p1cand.push_back(j);
            }
        }
        while (true) {
            if (out_of_budget()) return Status::IterationLimit;
            if (opt.phase1_limit > 0 && stats_.phase1_iterations - p1_start >= opt.phase1_limit)
                return Status::IterationLimit;
            bool any = false;
            for (int i = 0; i < m; ++i) {
                const int j = head_[i];
                const double tl = opt.primal_tol * (1.0 + std::fabs(lbw(j)));
                const double tu = opt.primal_tol * (1.0 + std::fabs(ubw(j)));
                c1[i] = xb_[i] < lbw(j) - tl ? -1.0 : xb_[i] > ubw(j) + tu ? 1.0 : 0.0;
                any |= c1[i] != 0.0;
            }
            if (!any) return Status::Optimal;
            y1 = c1;
            fac_->btran_inplace(y1.data());
            int q = -1;
            double best = 0.0, dq = 0.0;
            // pricing: every column, or with partial pricing (wide LPs) a
            // rotating section, extended section by section until it holds a
            // candidate (each full pass priced 163 k columns per phase-1
            // pivot on AF_N50_M2_R9: 0.85 ms a pivot)
            const int n = M_.cols();
            const bool part = opt.partial_min_cols > 0 && n > 4 * opt.partial_min_cols;
            const int sec = part ? std::max(opt.partial_min_cols, n / 16) : n;
            int scanned = 0;
            int j = part ? (int)(p1pos_ % (size_t)n) : 0;
            // the columns of [a, b) in ascending order, as the scan over
            // every index took them
            auto range = [&](int a, int b) {
                for (auto it = std::lower_bound(p1cand.begin(), p1cand.end(), a); it != p1cand.end() && *it < b; ++it) {
                    const int jj = *it;
                    const char s = st_[jj];
                    if (s == BASIC || s == DEAD || lbw(jj) == ubw(jj)) continue;
                    const double d = -M_.dot(y1.data(), jj);
                    if ((s == AT_LB && d < -1e-12) || (s == AT_UB && d > 1e-12) || (s == FREE && std::fabs(d) > 1e-12)) {
                        const double sc = d * d / w_[jj];
                        if (sc > best) best = sc, q = jj, dq = d;
                    }
                }
            };
            while (scanned < n) {
                const int stop = std::min(n - scanned, sec);
                const int e = j + stop;   // the section [j, j + stop), wrapping at n
                if (e <= n) {
                    range(j, e);
                    j = e;
                } else {
                    range(j, n);
                    range(0, e - n);
                    j = e - n;
                }
                scanned += stop;
                if (q >= 0) break;
            }
            p1pos_ = (size_t)j;
            if (q < 0) {
                // nothing reduces the infeasibility: rounding-sized
                // violations are accepted (snapped), larger ones prove
                // infeasibility
                bool tiny = true;
                for (int i = 0; i < m && tiny; ++i) {
                    if (c1[i] == 0.0) continue;
                    const int j = head_[i];
                    const double b = c1[i] < 0 ? lbw(j) : ubw(j);
                    tiny = std::fabs(xb_[i] - b) <= opt.feas_accept * (1.0 + std::fabs(b));
                }
                if (!tiny) {
                    ray_ = y1;   // c1' B^-1: no column improves the infeasibility sum
                    return Status::Infeasible;
                }
                for (int i = 0; i < m; ++i)
                    if (c1[i] != 0.0) xb_[i] = c1[i] < 0 ? lbw(head_[i]) : ubw(head_[i]);
                verified_[0] = -1;   // x_B moved without a pivot
                return Status::Optimal;
            }
            const double dir = dq < 0 ? 1.0 : -1.0;
            ftran_alpha(q);
            // an infeasible variable may move up to its violated bound (and
            // leaves the basis there), not past it
            Step s = ratio_test(
                q, dir, [&](int i) { return c1[i] < 0 ? -kInf : c1[i] > 0 ? ubw(head_[i]) : lbw(head_[i]); },
                [&](int i) { return c1[i] > 0 ? kInf : c1[i] < 0 ? lbw(head_[i]) : ubw(head_[i]); });
            if (s.unbounded) {   // cannot reduce the infeasibility further
                ray_ = y1;
                return Status::Infeasible;
            }
            ++stats_.iterations, ++stats_.phase1_iterations;
            stats_.work += std::min<long long>(work_nnz(), M_.nnz()) / 4 + (long long)anz_.size();
            if (s.r < 0) {
                for (int i : anz_) xb_[i] -= dir * s.theta * alpha_[i];
                x_[q] = dir > 0 ? ubw(q) : lbw(q);
                st_[q] = dir > 0 ? AT_UB : AT_LB;
                continue;
            }
            // below its lower bound, it stops at it (AT_LB); above its upper, AT_UB
            const bool to_upper = c1[s.r] < 0 ? false : c1[s.r] > 0 ? true : !s.hit_lo;
            if (!pivot(q, s.r, dir, s.theta, false, to_upper)) return Status::Numerical;
        }
    }

    // Bounded dual simplex (dual Dantzig row choice, Harris two-pass dual
    // ratio test), from a dual feasible basis with fresh reduced costs over
    // every column; it keeps them all up to date (no sifting). Optimal when
    // no basic variable is out of bounds; a row with no entering candidate
    // proves primal infeasibility.
    // The dual simplex on cost-perturbed data (opt.dual_perturb): each
    // nonbasic column's cost moves away from dual degeneracy in its feasible
    // direction by ~1e-6 (1 + |c_j|), so the many zero reduced costs of a
    // set-partitioning master stop tying at t = 0 (as HiGHS and Clp do).
    // The true costs come back afterwards, with fresh duals and reduced
    // costs, and the primal path cleans up what they leave.
    // The dual phase under the default perturbation, watched for a stall (the
    // perturbed objective risen by less than 1e-6 relative over max(2000, m/4)
    // pivots); a stalled one starts over under dual_stall_mode. No single
    // perturbation wins: comp07-2idx's cut LP stalls under mode 0 (38.6 k
    // pivots, 20 s) and takes 4.1 k under HiGHS's (mode 2), neos-933966's root
    // likewise (>30 s, 5.2 s), but mzzv11's root takes 0.8 s under mode 0 and
    // never finishes under modes 1 and 2.
    // (a stall goes up to solve(), which starts over cold: the stalled basis
    // under the other mode went nowhere - comp07's cut LP 50 k pivots, where
    // mode 2 from the crash basis takes 4.1 k)
    Status dual_phase() {
        const int alt = opt.dual_stall_mode;
        stall_watch_ = !stall_used_ && opt.dual_perturb && alt >= 0 && alt != opt.dual_perturb_mode;
        Status st = dual_phase_mode(opt.dual_perturb_mode);
        stall_watch_ = false;
        return st;
    }
    bool stall_used_ = false;   // this solve already started over once
    bool stall_watch_ = false;
    long long stall_it0_ = 0;
    double stall_obj_ = 0.0;

    Status dual_phase_mode(int mode) {
        if (!opt.dual_perturb) {
            loop_saved_.clear();
            Status st = dual_phase_core();
            if (!loop_saved_.empty()) {   // the loop's cost shifts (dual_shift_entering) undone
                for (auto it = loop_saved_.rbegin(); it != loop_saved_.rend(); ++it) M_.set_obj_shift(it->first, it->second);
                loop_saved_.clear();
                std::fill(cshift_.begin(), cshift_.end(), 0.0);
                compute_y();
            }
            compute_d();   // fixed columns' reduced costs were not maintained
            return st;
        }
        const int n = M_.cols();
        std::vector<std::pair<int, double>> saved;
        unsigned long long h = 0x9E3779B97F4A7C15ull;
        // the base: dual_perturb_scale (mode 0), or HiGHS's rule (mode 1):
        // 5e-7 bigc with bigc the largest |c_j|, its fourth root above 100,
        // at most 1 with under 1 % boxed columns. On costs far from 1 the
        // fixed base is tens of times smaller, and the dual crawls in steps
        // of its size (trento1, qap10: 7-20x HiGHS's pivots)
        double base = opt.dual_perturb_scale, rlo = 0.5;
        if (mode == 1 || mode == 2) {
            double bigc = 0.0;
            int boxed = 0, live = 0;
            for (int j = M_.rows(); j < n; ++j) {
                if (st_[j] == DEAD) continue;
                ++live;
                bigc = std::max(bigc, std::fabs(M_.obj(j)));
                if (std::isfinite(M_.lb(j)) && std::isfinite(M_.ub(j)) && M_.lb(j) != M_.ub(j)) ++boxed;
            }
            if (bigc > 100.0) bigc = std::sqrt(std::sqrt(bigc));
            if (live > 0 && boxed < 0.01 * live) bigc = std::min(bigc, 1.0);
            base = 5e-7 * bigc, rlo = 1.0;   // (1 + U[0, 1))
        }
        if (mode == 2) {
            // HiGHS's HEkk::initialiseCost: every nonbasic structural (see below
            // for the basic ones) by its bound type (lower: +, upper: -, boxed: the cost's sign,
            // free and fixed: none), a fixed random value per column; logicals
            // +-1e-12. Basics move y, so reduced costs are recomputed and any
            // nonbasic left on the wrong side is shifted to zero (its cost moves
            // by that much more, kept with the perturbation in cshift_)
            if ((int)cshift_.size() != n) cshift_.assign(n, 0.0);
            auto rnd = [](unsigned long long k) {
                k += 0x9E3779B97F4A7C15ull;
                k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ull;
                k = (k ^ (k >> 27)) * 0x94D049BB133111EBull;
                return (double)((k ^ (k >> 31)) >> 11) * (1.0 / 9007199254740992.0);
            };
            for (int j = 0; j < n; ++j) {
                if (st_[j] == DEAD) continue;
                const double l = M_.lb(j), u = M_.ub(j), c = M_.obj(j);
                double sh = 0.0;
                // basic columns keep their cost. From a slack or crash basis
                // they are logicals (never perturbed) and this changes
                // nothing; on a warm, degenerate optimal basis perturbing them
                // moved every dual and put the many zero reduced costs on the
                // wrong side: physiciansched6-2's first cut round re-solve
                // 223 k pivots / 49 s (the round reverted, no cuts at all),
                // 1.5 k / 0.3 s without
                if (st_[j] == BASIC && !opt.dual_perturb_basics) continue;
                if (j < M_.rows()) {
                    continue;   // (logicals carry no cost here: HiGHS's +-1e-12 left out)
                } else {
                    const double xp = (1.0 + rnd(j)) * (std::fabs(c) + 1.0) * base * opt.dual_perturb_mult;
                    if (!std::isfinite(l) && !std::isfinite(u)) sh = 0.0;
                    else if (!std::isfinite(u)) sh = xp;
                    else if (!std::isfinite(l)) sh = -xp;
                    else if (l != u) sh = c >= 0 ? xp : -xp;
                }
                if (sh == 0.0) continue;
                saved.push_back({j, c});
                M_.set_obj(j, c + sh);
                cshift_[j] = sh;
            }
            ensure_yd();
            bool flipped = false;
            for (int j = M_.rows(); j < n; ++j) {
                const char sj = st_[j];
                if (sj == BASIC || sj == DEAD || lbw(j) == ubw(j)) continue;
                const double dj = d_[j];
                const bool bad = (sj == AT_LB && dj < -dtol(j)) || (sj == AT_UB && dj > dtol(j)) || (sj == FREE && std::fabs(dj) > dtol(j));
                if (!bad) continue;
                // a boxed column goes to its other bound, as HiGHS's
                // correctDual flips it, keeping its perturbation (a shift
                // to d_j = 0 made the ties again: neos-3402294-bobin's boxed
                // binaries, 0.3 s under mode 0, never finished)
                if (opt.dual_perturb_flip && std::isfinite(lbw(j)) && std::isfinite(ubw(j))) {
                    st_[j] = sj == AT_LB ? AT_UB : AT_LB;
                    x_[j] = sj == AT_LB ? ubw(j) : lbw(j);
                    flipped = true;
                    continue;
                }
                if (cshift_[j] == 0.0) saved.push_back({j, M_.obj(j)});
                M_.set_obj(j, M_.obj(j) - dj);
                cshift_[j] -= dj;
                d_[j] = 0.0;
            }
            if (flipped) compute_xb();
        } else {
        // (a fixed hashed value per column, as HiGHS draws one per column,
        // was mixed: binkar10_1 +19 % nodes, mc11 -13 %, timtab1 -46 %)
        for (int j = M_.rows(); j < n; ++j) {   // structurals (slacks have no cost)
            const char sj = st_[j];
            if (sj == BASIC || sj == DEAD || sj == FREE || lbw(j) == ubw(j)) continue;
            h ^= h << 13, h ^= h >> 7, h ^= h << 17;
            const double r = rlo + (double)(h >> 11) * (1.0 / 9007199254740992.0);
            const double c = M_.obj(j), dl = base * (1.0 + std::fabs(c)) * r;
            saved.push_back({j, c});
            const double sh = sj == AT_LB ? dl : -dl;
            M_.set_obj(j, c + sh);
            if ((int)cshift_.size() != n) cshift_.assign(n, 0.0);
            cshift_[j] = sh;
            d_[j] += sh;   // nonbasic: y is unchanged
        }
        }
        loop_saved_.clear();
        Status st = dual_phase_core();
        stats_.dual_status = (int)st;
        // (restored in reverse: a column shifted twice keeps its first saved, true cost;
        // the loop's shifts came after the perturbation's)
        for (auto it = loop_saved_.rbegin(); it != loop_saved_.rend(); ++it) M_.set_obj_shift(it->first, it->second);
        loop_saved_.clear();
        for (auto it = saved.rbegin(); it != saved.rend(); ++it) M_.set_obj(it->first, it->second), cshift_[it->first] = 0.0;
        if ((int)cshift_.size() == n) std::fill(cshift_.begin(), cshift_.end(), 0.0);
        ensure_yd();
        cand_valid_ = false, next_valid_ = false;
        return st;
    }

    // primal infeasibility of basis position i (0 when within tolerance;
    // negative below the lower bound): the dual's row choice scans this
    double infeas_of(int i) const {
        const int j = head_[i];
        const double l = lbw(j), u = ubw(j), x = xb_[i];
        if (x < l - opt.primal_tol * (1.0 + std::fabs(l))) return x - l;
        if (x > u + opt.primal_tol * (1.0 + std::fabs(u))) return x - u;
        return 0.0;
    }
    void all_infeas() {
        const int m = M_.rows();
        stats_.work += 2LL * m;
        infeas_.resize(m);
        inf_at_.assign(m, -1);
        inf_list_.clear();
        hyp_valid_ = false;
        for (int i = 0; i < m; ++i) set_inf(i, infeas_of(i));
    }
    // infeas_[i] = v, keeping inf_list_ (the rows with a violation; inf_at_
    // their places in it) current: the dual's row choice scans that list
    // only, not every row (ex10, neos-631710: m 70-170 k, a few hundred
    // violated rows near the end)
    std::vector<int> inf_list_, inf_at_;
    void set_inf(int i, double v) {
        infeas_[i] = v;
        if (hyp_valid_) hyp_touch(i);
        int& at = inf_at_[i];
        if (v != 0.0) {
            if (at < 0) at = (int)inf_list_.size(), inf_list_.push_back(i);
        } else if (at >= 0) {
            const int last = inf_list_.back();
            inf_list_[at] = last, inf_at_[last] = at;
            inf_list_.pop_back();
            at = -1;
        }
    }

    // hyper-sparse CHUZR state: hyp_set_ holds positions (hyp_in_ marks
    // them); every violated row outside scored <= hyp_theta_ at the last
    // rebuild and has not been touched since (or was, and stayed below)
    std::vector<int> hyp_set_;
    std::vector<char> hyp_in_;
    double hyp_theta_ = 0.0;
    bool hyp_valid_ = false, hyp_dse_ = false;
    double hyp_score(int i, bool dse) const {
        const double v = infeas_[i];
        return dse ? v * v / dse_[i] : std::fabs(v);
    }
    void hyp_touch(int i) {
        if (hyp_in_[i] || infeas_[i] == 0.0) return;
        if (hyp_score(i, hyp_dse_) > hyp_theta_) hyp_in_[i] = 1, hyp_set_.push_back(i);
    }
    void hyp_rebuild(bool dse) {
        const int m = M_.rows();
        if ((int)hyp_in_.size() != m) hyp_in_.assign(m, 0);
        for (int i : hyp_set_) hyp_in_[i] = 0;
        hyp_set_.clear();
        hyp_dse_ = dse;
        const size_t K = (size_t)std::max(1, opt.hyper_chuzr_set);
        std::vector<std::pair<double, int>> sc;
        sc.reserve(inf_list_.size());
        stats_.work += 3LL * (long long)inf_list_.size();
        for (int i : inf_list_) {
            const double s = hyp_score(i, dse);
            if (s == s) sc.push_back({s, i});   // NaN scores: the full scan's fallback
        }
        if (sc.size() > K) {
            std::nth_element(sc.begin(), sc.begin() + (K - 1), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            hyp_theta_ = sc[K - 1].first;
            sc.resize(K);
        } else {
            hyp_theta_ = 0.0;
        }
        for (const auto& [s, i] : sc) hyp_in_[i] = 1, hyp_set_.push_back(i);
        hyp_valid_ = true;
        ++stats_.hyper_rebuilds;
    }
    // the set's best (ties: lowest index); rows no longer violated leave it
    void hyp_pick(bool dse, int& r, double& best, double& worst, bool& below) {
        size_t w = 0;
        stats_.work += (long long)hyp_set_.size();
        for (size_t t = 0; t < hyp_set_.size(); ++t) {
            const int i = hyp_set_[t];
            const double v = infeas_[i];
            if (v == 0.0) {
                hyp_in_[i] = 0;
                continue;
            }
            hyp_set_[w++] = i;
            const double s = dse ? v * v / dse_[i] : std::fabs(v);
            if (s > best || (s == best && s > 0.0 && i < r)) best = s, worst = std::fabs(v), r = i, below = v < 0;
        }
        hyp_set_.resize(w);
    }

    bool dual_ws() const { return opt.dual_sift && opt.sifting; }

    // Row-wise copy of the matrix with each row's nonbasic entries first
    // (HiGHS's partitioned row copy): the dual's row-wise PRICE reads only
    // those. Built when a dual phase starts, kept by swapping a column's
    // entries across each row's boundary as it enters or leaves the basis.
    // rp_t_ is an entry's index within its column, cpos_ (by column entry)
    // its position here.
    // The copy is split into rp_blocks_ column blocks (a function of n
    // alone, never of the threads): segment (b, k) holds row k's entries in
    // block b's columns, from rp_start_[b m + k], its nonbasic ones first
    // (rp_nb_[b m + k] of them); rp_nbt_[k] is row k's nonbasic count over
    // the blocks. The row-wise PRICE runs a block at a time, each into its
    // own column range, so the blocks go to threads with the same sums (a
    // column has one entry per row, summed in rho's row order either way).
    std::vector<int> rp_start_, rp_nb_, rp_nbt_, rp_col_, rp_t_, cstart_, cpos_;
    std::vector<double> rp_val_;
    int rp_blocks_ = 1, rp_bw_ = 1;
    std::vector<std::vector<int>> rp_bnz_;   // per block: its pivot-row nonzero columns
    void build_nb_rows() {
        const int m = M_.rows(), n = M_.cols();
        rp_blocks_ = std::max(1, std::min(8, n / 8192));
        stats_.work += 6LL * M_.nnz() + 2LL * n + 4LL * rp_blocks_ * m;
        rp_state_.resize(n);
        for (int j = 0; j < n; ++j) rp_state_[j] = st_[j] == DEAD ? 2 : st_[j] == BASIC ? 1 : 0;
        rp_valid_ = true;
        rp_bw_ = (n + rp_blocks_ - 1) / rp_blocks_;
        const int B = rp_blocks_;
        cstart_.assign(n + 1, 0);
        for (int j = 0; j < n; ++j) cstart_[j + 1] = cstart_[j] + (st_[j] == DEAD ? 0 : M_.col_nnz(j));
        std::vector<int> cnt((size_t)B * m, 0), nbc((size_t)B * m, 0);
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD) continue;
            const size_t bo = (size_t)(j / rp_bw_) * m;
            const int* ix = M_.col_idx(j);
            for (int t = 0, nz = M_.col_nnz(j); t < nz; ++t) {
                ++cnt[bo + ix[t]];
                if (st_[j] != BASIC) ++nbc[bo + ix[t]];
            }
        }
        rp_start_.assign((size_t)B * m + 1, 0);
        for (size_t s2 = 0; s2 < (size_t)B * m; ++s2) rp_start_[s2 + 1] = rp_start_[s2] + cnt[s2];
        const int nnz = rp_start_[(size_t)B * m];
        rp_col_.resize(nnz), rp_t_.resize(nnz), rp_val_.resize(nnz), cpos_.resize(cstart_[n]);
        rp_nb_ = nbc;
        rp_nbt_.assign(m, 0);
        for (int b = 0; b < B; ++b)
            for (int k = 0; k < m; ++k) rp_nbt_[k] += nbc[(size_t)b * m + k];
        std::vector<int> fn((size_t)B * m), fb((size_t)B * m);
        for (size_t s2 = 0; s2 < (size_t)B * m; ++s2) fn[s2] = rp_start_[s2], fb[s2] = rp_start_[s2] + nbc[s2];
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD) continue;
            const bool nb = st_[j] != BASIC;
            const size_t bo = (size_t)(j / rp_bw_) * m;
            const int* ix = M_.col_idx(j);
            const double* v = M_.col_val(j);
            for (int t = 0, nz = M_.col_nnz(j); t < nz; ++t) {
                const size_t sk = bo + ix[t];
                const int at = nb ? fn[sk]++ : fb[sk]++;
                rp_col_[at] = j, rp_t_[at] = t, rp_val_[at] = v[t];
                cpos_[cstart_[j] + t] = at;
            }
        }
        rp_bnz_.resize(B);
    }
    // the row copy persists across dual phases and solves (the model's
    // matrix is fixed for this object's life: rows added or removed rebuild
    // it): a phase moves only the columns whose basic status changed since
    // the copy last saw them (a node LP: a few), not O(nnz) a phase (6.5 %
    // of supportcase12's time, with compute_d's passes most of its short
    // node LPs)
    std::vector<char> rp_state_;   // each column as the copy has it: 0 nonbasic, 1 basic, 2 removed
    std::vector<int> rp_moved_;
    bool rp_valid_ = false;
    void sync_nb_rows() {
        const int n = M_.cols();
        if (!rp_valid_ || (int)rp_state_.size() != n || rp_blocks_ != std::max(1, std::min(8, n / 8192))) return build_nb_rows();
        stats_.work += n;
        rp_moved_.clear();
        long long mnz = 0;
        for (int j = 0; j < n; ++j) {
            const char sj = st_[j] == DEAD ? 2 : st_[j] == BASIC ? 1 : 0;
            if (sj == rp_state_[j]) continue;
            if (sj == 2 || rp_state_[j] == 2) return build_nb_rows();
            rp_moved_.push_back(j), mnz += M_.col_nnz(j);
        }
        if (4 * mnz > M_.nnz()) return build_nb_rows();
        stats_.work += 4 * mnz;
        for (int j : rp_moved_)
            if (st_[j] == BASIC) rp_to_basic(j);
            else rp_to_nonbasic(j);
    }
    void rp_swap(int p, int b) {
        if (p == b) return;
        std::swap(rp_col_[p], rp_col_[b]), std::swap(rp_t_[p], rp_t_[b]), std::swap(rp_val_[p], rp_val_[b]);
        cpos_[cstart_[rp_col_[p]] + rp_t_[p]] = p;
        cpos_[cstart_[rp_col_[b]] + rp_t_[b]] = b;
    }
    void rp_to_basic(int j) {   // j entered the basis
        rp_state_[j] = 1;
        const size_t bo = (size_t)(j / rp_bw_) * M_.rows();
        const int* ix = M_.col_idx(j);
        for (int t = 0, nz = M_.col_nnz(j); t < nz; ++t) {
            const size_t sk = bo + ix[t];
            rp_swap(cpos_[cstart_[j] + t], rp_start_[sk] + --rp_nb_[sk]);
            --rp_nbt_[ix[t]];
        }
    }
    void rp_to_nonbasic(int j) {   // j left it
        rp_state_[j] = 0;
        const size_t bo = (size_t)(j / rp_bw_) * M_.rows();
        const int* ix = M_.col_idx(j);
        for (int t = 0, nz = M_.col_nnz(j); t < nz; ++t) {
            const size_t sk = bo + ix[t];
            rp_swap(cpos_[cstart_[j] + t], rp_start_[sk] + rp_nb_[sk]++);
            ++rp_nbt_[ix[t]];
        }
    }

    // A lower bound on the LP's value with the true costs from the current
    // basis, valid whatever the dual feasibility: c'x + sum_j [min over the
    // model bounds of d_j t - d_j x_j], d the true reduced costs (the
    // maintained ones less the perturbation). -inf when a column with a
    // nonzero true reduced cost lacks the bound it would need.
    double objective_bound() const {
        const int n = M_.cols();
        const bool sh = (int)cshift_.size() == n;
        double v = 0.0;
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD) continue;
            const double s = sh ? cshift_[j] : 0.0, xj = value(j);
            v += (M_.obj(j) - s) * xj;
            const double dt = (st_[j] == BASIC ? 0.0 : d_[j]) - s;
            if (dt == 0.0) continue;
            const double bd = dt > 0 ? M_.lb(j) : M_.ub(j);
            if (!std::isfinite(bd)) return -kInf;
            v += dt * (bd - xj);
        }
        return v;
    }
    bool past_objective_limit() {
        if (!(opt.objective_limit < 1e299)) return false;
        stats_.work += M_.cols();
        if (objective() < opt.objective_limit) return false;   // the perturbed value: a cheap trigger
        stats_.work += 2LL * M_.cols();
        const double b = objective_bound();
        return b > opt.objective_limit + 1e-9 * (1.0 + std::fabs(opt.objective_limit));
    }

    Status dual_phase_core() {
        rf_w_prev_ = stats_.work;   // (adaptive refactoring: this phase's pivots only)
        const int m = M_.rows(), n = M_.cols();
        const bool ws = dual_ws();
        long long checked_at = -1;   // x_B confirmed afresh at this iteration count
        const bool rp = m >= opt.dual_row_copy_min_rows;
        if (rp) sync_nb_rows();
        all_infeas();
        stats_.work += 2LL * n;
        // bounds stay put through a dual phase (no bound shifting here)
        dfix_.resize(n);
        for (int j = 0; j < n; ++j) dfix_[j] = st_[j] == DEAD || lbw(j) == ubw(j);
        // the ELLPACK copy below persists while its columns are a superset
        // of the active ones with at most an eighth fixed since (the pricing
        // filters those): a strong-branching child or a node fixes a few
        // columns, and rebuilding it each phase was O(nnz) a tiny LP
        bool ell_keep = ell_n_ == n && ell_cols_ == cols_version_;
        if (ell_keep) {
            int extra = 0;
            for (int j = 0; j < n && ell_keep; ++j) {
                if (!dfix_[j] && !ell_in_[j]) ell_keep = false;
                extra += dfix_[j] & ell_in_[j];
            }
            ell_keep = ell_keep && 8LL * extra <= (long long)act_.size();
        }
        if (!ell_keep) {
            stats_.work += M_.nnz() + n;
            ell_n_ = n, ell_cols_ = cols_version_;
            ell_in_.assign(n, 0);
            for (int j = 0; j < n; ++j) ell_in_[j] = !dfix_[j];
        }
        if (!ell_keep) {
            const int* cs = M_.col_starts();
            const int* ci = M_.idx_data();
            const double* cv = M_.val_data();
            ell_long_.clear();
            for (int w = 4; w <= kEllWMax; ++w) ellw_col_[w].clear();
            // over the phase's active columns only: fixed ones (dfix_,
            // static through the phase) never enter nor flip, and were 12 %
            // of AF_N50_M2_R4's columns, 28 % of TI_N50_M2_R0's, in their
            // tree's dual phases. Positions p index act_; ELLPACK and
            // buckets by position, the width buckets' entries by position
            // within the chunk (kPriceChunk: the padding slot)
            act_.clear();
            for (int j = 0; j < n; ++j)
                if (!dfix_[j]) act_.push_back(j);
            const int na = (int)act_.size();
            for (int t = 0; t < 3; ++t) ell_i_[t].assign(na, m), ell_v_[t].assign(na, 0.0);
            const int nch = (na + kPriceChunk - 1) / kPriceChunk;
            lofs_.assign(1, 0);
            for (int w = 4; w <= kEllWMax; ++w) wofs_[w].assign(1, 0);
            for (int c = 0; c < nch; ++c) {
                for (int p = c * kPriceChunk, p1 = std::min(na, p + kPriceChunk); p < p1; ++p) {
                    const int j = act_[p], e = cs[j], len = cs[j + 1] - e;
                    if (len > 3) {
                        if (len <= kEllWMax) ellw_col_[len].push_back(p - c * kPriceChunk);
                        else ell_long_.push_back(p);
                        continue;
                    }
                    for (int t = 0; t < len; ++t) ell_i_[t][p] = ci[e + t], ell_v_[t][p] = cv[e + t];
                }
                for (int w = 4; w <= kEllWMax; ++w) {   // whole groups of 4 within the chunk
                    while (ellw_col_[w].size() % 4) ellw_col_[w].push_back(kPriceChunk);
                    wofs_[w].push_back((int)ellw_col_[w].size());
                }
                lofs_.push_back((int)ell_long_.size());
            }
            for (int w = 4; w <= kEllWMax; ++w) {
                const std::vector<int>& cl = ellw_col_[w];
                const size_t sz = cl.size() * (size_t)w;
                ellw_i_[w].assign(sz, m), ellw_v_[w].assign(sz, 0.0);
                for (int c = 0; c < nch; ++c)
                    for (int k = wofs_[w][c]; k < wofs_[w][c + 1]; ++k) {
                        if (cl[k] == kPriceChunk) continue;   // padding: index m (rho 0), value 0
                        const int j = act_[c * kPriceChunk + cl[k]];
                        const size_t b = (size_t)k / 4 * w * 4 + k % 4;
                        for (int t = 0; t < w; ++t) ellw_i_[w][b + 4 * t] = ci[cs[j] + t], ellw_v_[w][b + 4 * t] = cv[cs[j] + t];
                    }
            }
        }
        {
            const int nch = ((int)act_.size() + kPriceChunk - 1) / kPriceChunk;
            pc_cnt_.assign(nch, 0), pc_k_.assign(nch, 0);
            rhop_.assign(m + 1, 0.0);
        }
        std::vector<double> arow(n, 0.0);
        std::vector<int, NoInitAlloc<int>> nzj;
        int stall_refactors = 0;   // refactorisations in a row without a pivot
        std::vector<char> inz(n, 0);
        ++stats_.dual_solves;
        cand_valid_ = false;
        if (past_objective_limit()) return Status::ObjectiveLimit;
        stall_it0_ = stats_.dual_iterations, stall_obj_ = -kInf;
        const long long stall_window = std::max<long long>(2000, m / 4);
        static const bool dtrace = std::getenv("FEDLP_DUAL_TRACE") != nullptr;
        while (true) {
            if (out_of_budget()) return Status::IterationLimit;
            static const long long tr_from = std::getenv("FEDLP_DUAL_TRACE_FROM") ? std::atoll(std::getenv("FEDLP_DUAL_TRACE_FROM")) : -1;
            static const long long tr_to = std::getenv("FEDLP_DUAL_TRACE_TO") ? std::atoll(std::getenv("FEDLP_DUAL_TRACE_TO")) : -1;
            if (dtrace && (stats_.dual_iterations % 250 == 0 || (stats_.dual_iterations >= tr_from && stats_.dual_iterations <= tr_to))) {
                double sinf = 0.0;
                for (int i : inf_list_) sinf += std::fabs(infeas_[i]);
                long long ndi = 0;
                double mdi = 0.0;
                for (int j = 0; j < n; ++j) {
                    if (st_[j] == BASIC || st_[j] == DEAD || dfix_[j]) continue;
                    const double v = st_[j] == AT_LB ? -d_[j] : (st_[j] == AT_UB ? d_[j] : std::fabs(d_[j]));
                    if (v > 1e-9) ++ndi, mdi = std::max(mdi, v);
                }
                std::fprintf(stderr, "dual it %lld repairs %lld dinf %lld max %.2e obj %.12g infeasible rows %zu sum %.3e flips %lld unstable %lld rejected %lld\n", (long long)stats_.dual_iterations, (long long)stats_.basis_repairs, ndi, mdi,
                             objective(), inf_list_.size(), sinf, (long long)stats_.bfrt_flips, (long long)stats_.stability_refactors, (long long)stats_.unstable_rejects);
            }
            if (stall_watch_ && stats_.dual_iterations - stall_it0_ >= stall_window) {
                const double ob = objective();
                if (ob < stall_obj_ + 1e-6 * (1.0 + std::fabs(ob))) return Status::Stalled;
                stall_obj_ = ob, stall_it0_ = stats_.dual_iterations;
            }
            if ((stats_.dual_iterations & 7) == 7 && past_objective_limit()) return Status::ObjectiveLimit;
            FEDLP_LAP_START;
            // leaving row: the largest violation^2 / beta_i (dual steepest
            // edge, beta_i ~ |e_i' B^-1|^2) or the largest violation
            const bool dse = opt.dual_pricing == 1;
            if (dse && ((int)dse_.size() != m || (!dse_exact_ && !dse_approx_ && opt.dse_exact))) {
                // exact weights (one BTRAN per row) for a basis the dual did
                // not build: unit weights are right only for a slack basis,
                // and wrong ones pick rows with dense e_r' B^-1
                hyp_valid_ = false;
                dse_.assign(m, 1.0);
                if (opt.dse_exact) {
                    FEDLP_TIME(t_dseinit);
                    ++stats_.dse_inits;
                    dse_exact_ = exact_dse_weights();
                    dse_approx_ = !dse_exact_;
                } else {
                    dse_exact_ = false;
                }
            }
            int r = -1;
            double worst = 0.0, best = 0.0;
            bool below = false;
            bool any = false;
            if (opt.hyper_chuzr && (int)inf_list_.size() >= opt.hyper_chuzr_min) {
                // hyper-sparse CHUZR (HiGHS's hyperChooseRow): the best rows
                // of the last full scan and every row touched since that
                // passed its threshold; a row outside was at most the
                // threshold and has not changed, so the set's best is the
                // best while it reaches the threshold
                if (!hyp_valid_ || hyp_dse_ != dse) hyp_rebuild(dse);
                hyp_pick(dse, r, best, worst, below);
                if (r < 0 || best < hyp_theta_) {
                    hyp_rebuild(dse);
                    r = -1, best = 0.0;
                    hyp_pick(dse, r, best, worst, below);
                }
                any = !inf_list_.empty();
                ++stats_.hyper_chuzr;
            } else {
                const double* inf = infeas_.data();
                const double* w = dse_.data();
                stats_.work += (long long)inf_list_.size();   // (CHUZR: ~10 % of snp-02-004-104's dual)
                // the violated rows only; ties go to the lowest index, as a
                // scan in index order gives
                // (DSE: v^2 / w_i > best compared as v^2 bw > bv2 w_i, no
                // division a row, as HiGHS's chooseNormal)
                any = !inf_list_.empty();
                if (dse) {
                    double bv2 = 0.0, bw = 1.0;
                    for (int i : inf_list_) {
                        const double v = inf[i], v2 = v * v, wi = w[i];
                        const double lhs = v2 * bw, rhs = bv2 * wi;
                        if (lhs > rhs || (lhs == rhs && v2 > 0.0 && i < r)) bv2 = v2, bw = wi, r = i;
                    }
                    if (r >= 0) best = bv2 / bw, worst = std::fabs(inf[r]), below = inf[r] < 0;
                } else {
                    for (int i : inf_list_) {
                        const double v = inf[i], sc = std::fabs(v);
                        if (sc > best || (sc == best && sc > 0.0 && i < r)) best = sc, worst = sc, r = i, below = v < 0;
                    }
                }
            }
            if (r < 0 && any) {
                // violated rows, none scored: the weights went bad (overflow
                // or NaN). Never stop on that: exact weights, choose again.
                ++stats_.dse_resets;
                if (dse && opt.dse_exact) {
                    exact_dse_weights();
                } else {
                    hyp_valid_ = false;
                    std::fill(dse_.begin(), dse_.end(), 1.0);
                }
                const double* inf = infeas_.data();
                for (int i = 0; i < m; ++i) {
                    const double v = inf[i];
                    if (v == 0.0) continue;
                    const double sc = dse ? v * v / dse_[i] : std::fabs(v);
                    if (!(sc > best)) continue;
                    best = sc, worst = std::fabs(v), r = i, below = v < 0;
                }
                if (r < 0) {   // the scores themselves are not numbers
                    for (int i = 0; i < m; ++i)
                        if (inf[i] != 0.0 && std::fabs(inf[i]) > worst) worst = std::fabs(inf[i]), r = i, below = inf[i] < 0;
                }
            }
            if (r < 0) {
                // primal feasible on x_B carried through updates: confirm on
                // a fresh factor before declaring it (drift over a long
                // interval would otherwise hand the primal a basis it sees as
                // infeasible)
                if (since_refactor_ > 0 && checked_at != stats_.iterations) {
                    checked_at = stats_.iterations;
                    if (!fresh_primal_accurate() && !refactor(!ws)) { stats_.dual_exit = 2; return Status::Numerical; }
                    all_infeas();
                    continue;
                }
#ifdef FEDLP_DEBUG_DUAL
                for (int i = 0, shown = 0; i < m && shown < 8; ++i) {
                    const int j = head_[i];
                    if (xb_[i] < lbw(j) - 1e-6 || xb_[i] > ubw(j) + 1e-6)
                        fprintf(stderr, "dual-opt violation pos %d col %d xb %g [%g, %g] infeas %g st %d\n", i, j, xb_[i], lbw(j), ubw(j), infeas_[i], st_[j]), ++shown;
                }
#endif
                return Status::Optimal;
            }
            FEDLP_LAP(t_dchuzr);
            // pivot row over the nonbasic columns
            {
                const double* rr = fac_->row(r);
                const std::vector<int>* rz = fac_->row_nz();
                if (rz && (int)rz->size() * 8 < m) {
                    copy_by_pattern(rho_, rho_pat_, rho_dense_, rr, *rz, m);   // no O(m) copy
                } else {
                    rho_.assign(rr, rr + m);
                    rho_dense_ = true;
                }
                rho_pattern();
            }
            FEDLP_LAP(t_dbtran);
            int fusedK = -1;   // candidates already collected by a fused PRICE
            bool colwise = false;   // by the chunked column-wise PRICE (ct_ filled, inz untouched)
            long long rowcost = 0;
            if (rp) for (int k : rnz_) rowcost += rp_nbt_[k];
            else for (int k : rnz_) rowcost += (long long)M_.row(k).size();
            // the pass below: row-wise over rho's rows, or column-wise over the candidates
            stats_.work += std::min(3 * rowcost, ws ? work_nnz() : M_.nnz()) + (long long)rnz_.size();
            if (rp && 3 * rowcost < M_.nnz()) {
                // the nonbasic part of each row only: no status tests; a
                // column block at a time, each into its own columns
                auto block = [&](int b) {
                    std::vector<int>& z = rp_bnz_[b];
                    z.clear();
                    const size_t bo = (size_t)b * m;
                    const double* rh = rho_.data();
                    const int* rc = rp_col_.data();
                    const double* rv = rp_val_.data();
                    double* ar = arow.data();
                    char* iz = inz.data();
                    for (int k : rnz_) {
                        const double rk = rh[k];
                        for (int e = rp_start_[bo + k], f = e + rp_nb_[bo + k]; e < f; ++e) {
                            const int j = rc[e];
                            if (ws && !in_work_[j]) continue;
                            if (!iz[j]) iz[j] = 1, z.push_back(j), ar[j] = 0.0;
                            ar[j] += rk * rv[e];
                        }
                    }
                };
                const int B = rp_blocks_;
                if (opt.threads > 1 && B > 1 && rowcost > opt.parallel_min_nnz / 4) ThreadPool::global(opt.threads - 1).run(B, block);
                else for (int b = 0; b < B; ++b) block(b);
                nzj.clear();
                for (int b = 0; b < B; ++b) nzj.insert(nzj.end(), rp_bnz_[b].begin(), rp_bnz_[b].end());
            } else if (3 * rowcost < (ws ? work_nnz() : M_.nnz())) {
                for (int k : rnz_) {
                    const double rk = rho_[k];
                    for (const auto& e : M_.row(k)) {
                        const int j = e.col;
                        if (st_[j] == BASIC || st_[j] == DEAD || (ws && !in_work_[j])) continue;
                        if (!inz[j]) inz[j] = 1, nzj.push_back(j), arow[j] = 0.0;
                        arow[j] += rk * e.val;
                    }
                }
            } else if (ws) {
                for (int j : work_) {
                    if (st_[j] == BASIC || st_[j] == DEAD) continue;
                    const double a = M_.dot(rho_.data(), j);
                    if (a != 0.0) inz[j] = 1, nzj.push_back(j), arow[j] = a;
                }
            } else {
                // Column-wise over every nonbasic column, the dot products
                // inlined on the raw column store and fused with the ratio
                // test's candidate pass: st_, d_ and dfix_ stream in column
                // order here, where the separate pass gathered them at the
                // row's 20-85 k scattered entries (AF_N50_M2_R4: rho is 44 %
                // dense, so this path prices most pivots)
                if ((int)cj_.size() < n) cj_.resize(n), cdd_.resize(n), ca_.resize(n), ct_.resize(n);
                nzj.resize(n);
                std::copy(rho_.begin(), rho_.begin() + m, rhop_.begin());
                const int nch = (int)pc_cnt_.size();
                const bool par = opt.threads > 1 && nch > 1 && M_.nnz() > opt.parallel_min_nnz;
                const bool simd = kern::has_avx2_fma();
                const double sg = below ? 1.0 : -1.0, pv = opt.pivot_tol;
                double* ar = arow.data();
                // one chunk: its pivot-row entries (straight into arow, the
                // ELLPACK slice, its width buckets, its long columns), then its
                // nonbasic columns' nonzeros and ratio-test candidates into
                // the outputs' slice at the chunk's first column
                // outputs at kb (candidates) and zb (nonzeros): the running
                // counts when serial, the chunk's own slice when threaded
                const int na = (int)act_.size();
                auto chunk = [&](int c, int kb, int zb) {
                    const int p0 = c * kPriceChunk, p1 = std::min(na, p0 + kPriceChunk);
                    const double* rh = rhop_.data();
                    alignas(32) double adl[kPriceChunk + 1];   // the chunk's entries by position (+ padding slot)
                    kern::ell3(ell_i_[0].data() + p0, ell_i_[1].data() + p0, ell_i_[2].data() + p0, ell_v_[0].data() + p0,
                               ell_v_[1].data() + p0, ell_v_[2].data() + p0, rh, adl, p1 - p0, simd);
                    for (int w = 4; w <= kEllWMax; ++w) {
                        const int b0 = wofs_[w][c], b1 = wofs_[w][c + 1];
                        if (b1 > b0)
                            kern::ellw(w, b1 - b0, ellw_i_[w].data() + (size_t)b0 * w, ellw_v_[w].data() + (size_t)b0 * w,
                                       ellw_col_[w].data() + b0, rh, adl, simd);
                    }
                    {
                        const int* cs = M_.col_starts();
                        const int* ci = M_.idx_data();
                        const double* cv = M_.val_data();
                        for (int t0 = lofs_[c], t1 = lofs_[c + 1]; t0 < t1; ++t0) {
                            const int p = ell_long_[t0], j = act_[p];
                            double a = 0.0;
                            for (int t = cs[j], f = cs[j + 1]; t < f; ++t) a += rh[ci[t]] * cv[t];
                            adl[p - p0] = a;
                        }
                    }
                    const int* aj = act_.data();
                    const char* fxc = dfix_.data();
                    const char* st = st_.data();
                    const double* dv = d_.data();
                    int* oz = nzj.data() + zb;
                    int* oj = cj_.data() + kb;
                    double* od = cdd_.data() + kb;
                    double* oa = ca_.data() + kb;
                    double* ot = ct_.data() + kb;
                    int K = 0, cnt = 0;
                    // the chunk's nonzero positions first (a branch-free
                    // compaction, ~3 instructions an entry), the rest of the
                    // pass over those only: about half the row's entries are 0,
                    // and the full pass was ~20 instructions an entry, 75 % of
                    // this lambda on AF_N50_M2_R4_1's tree. Zero entries leave
                    // arow alone: it is read at the row's nonzeros only (nzj,
                    // the entering column)
                    int pz[kPriceChunk];
                    int nzc = 0;
                    for (int t = 0, L = p1 - p0; t < L; ++t) pz[nzc] = t, nzc += adl[t] != 0.0;
                    const int* ajc = aj + p0;
                    for (int u = 0; u < nzc; ++u) {
                        const int t = pz[u], j = ajc[t];
                        const char sj = st[j];
                        // (fixed columns never enter nor flip: most are not
                        // active, their d_j goes stale; the phase's end
                        // recomputes d. Those fixed since the copy was built
                        // are filtered here)
                        if (sj == BASIC || sj == DEAD) continue;
                        const double a = adl[t];
                        ar[j] = a;
                        oz[cnt++] = j;
                        const double as = sg * a, fa = std::fabs(a);
                        // (a free column: as at its lower bound for a < 0, its upper for a > 0)
                        const bool fr = sj == FREE, lo = (sj == AT_LB) | (fr & (as < 0));
                        const bool ok = (fa >= pv) & !fxc[j] & ((lo & (as < 0)) | (((sj == AT_UB) | fr) & (as > 0)));
                        const double dd = lo ? dv[j] : -dv[j];
                        oj[K] = j, od[K] = dd, oa[K] = fa, ot[K] = dd > 0.0 ? dd : 0.0;
                        K += ok;
                    }
                    pc_cnt_[c] = cnt, pc_k_[c] = K;
                };
                int K = 0, cnt = 0;
                if (par) {
                    ThreadPool::global(opt.threads - 1).run(nch, [&](int c) { chunk(c, c * kPriceChunk, c * kPriceChunk); });
                    // the slices compacted in chunk order (chunk 0's in place)
                    for (int c = 0; c < nch; ++c) {
                        const int j0 = c * kPriceChunk, kc = pc_k_[c], zc = pc_cnt_[c];
                        if (c > 0 && kc > 0) {
                            std::memmove(cj_.data() + K, cj_.data() + j0, sizeof(int) * kc);
                            std::memmove(cdd_.data() + K, cdd_.data() + j0, sizeof(double) * kc);
                            std::memmove(ca_.data() + K, ca_.data() + j0, sizeof(double) * kc);
                            std::memmove(ct_.data() + K, ct_.data() + j0, sizeof(double) * kc);
                        }
                        if (c > 0 && zc > 0) std::memmove(nzj.data() + cnt, nzj.data() + j0, sizeof(int) * zc);
                        K += kc, cnt += zc;
                    }
                } else {
                    for (int c = 0; c < nch; ++c) chunk(c, K, cnt), K += pc_k_[c], cnt += pc_cnt_[c];
                }
                nzj.resize(cnt);
                fusedK = K;
                colwise = true;
            }
            stats_.d_rho_nnz += (long long)rnz_.size(), stats_.d_row_nnz += (long long)nzj.size();
            FEDLP_LAP(t_dprice);
            // Bound-flipping (long-step) dual ratio test (Fourer 1994; Maros
            // 2003, ch. 10; Koberstein 2005). The breakpoints t_j, ascending:
            // passing one changes d_j's sign, which a boxed column absorbs by
            // flipping to its other bound, lowering the slope (row r's
            // violation) by |a_j| (u_j - l_j). Flip while the slope stays
            // positive; the breakpoint that ends it enters, chosen Harris-style
            // (largest |a| within the relaxed bound) among those not flipped.
            const double sgn = below ? 1.0 : -1.0, piv = opt.pivot_tol;
            // candidates (sign-eligible, pivotable, not fixed), branch-free
            // into compact arrays: the row has ~20 k entries on Kramer's
            // arc-flow masters, where the scattered bound reads of a
            // per-entry test cost more than the rest of the ratio test
            int K = fusedK > 0 ? fusedK : 0;
            if (fusedK < 0) {
                const int nz0 = (int)nzj.size();
                if ((int)cj_.size() < nz0) cj_.resize(nz0), cdd_.resize(nz0), ca_.resize(nz0), ct_.resize(nz0);
                const char* st = st_.data();
                const char* fx = dfix_.data();
                const double* dv = d_.data();
                const double* ar = arow.data();
                int* oj = cj_.data();
                double* od = cdd_.data();
                double* oa = ca_.data();
                // over the row's nonzeros in fixed ranges (as the column-wise
                // chunks: the same candidates in the same order on any threads)
                const int* zj = nzj.data();
                const int nc = (nz0 + kPriceChunk - 1) / kPriceChunk;
                if ((int)pc_k_.size() < nc) pc_k_.resize(nc);
                auto cands = [&](int c, int kb) {
                    int k = 0;
                    for (int t = c * kPriceChunk, f = std::min(nz0, t + kPriceChunk); t < f; ++t) {
                        const int j = zj[t];
                        const double a = ar[j], as = sgn * a, fa = std::fabs(a);
                        const char sj = st[j];
                        const bool fr = sj == FREE, lo = (sj == AT_LB) | (fr & (as < 0));
                        const bool ok = (fa >= piv) & !fx[j] & ((lo & (as < 0)) | (((sj == AT_UB) | fr) & (as > 0)));
                        oj[kb + k] = j, od[kb + k] = lo ? dv[j] : -dv[j], oa[kb + k] = fa;
                        k += ok;
                    }
                    pc_k_[c] = k;
                };
                if (opt.threads > 1 && nc >= kParMinChunks && M_.nnz() > opt.parallel_min_nnz) {
                    ThreadPool::global(opt.threads - 1).run(nc, [&](int c) { cands(c, c * kPriceChunk); });
                    for (int c = 0; c < nc; ++c) {
                        const int kc = pc_k_[c], b = c * kPriceChunk;
                        if (c > 0 && kc > 0) {
                            std::memmove(oj + K, oj + b, sizeof(int) * kc);
                            std::memmove(od + K, od + b, sizeof(double) * kc);
                            std::memmove(oa + K, oa + b, sizeof(double) * kc);
                        }
                        K += kc;
                    }
                } else {
                    for (int c = 0; c < nc; ++c) cands(c, K), K += pc_k_[c];
                }
            }
            bool ct_ready = colwise;
            if (!taboo_.empty() && taboo_var_ == head_[r]) {
                ct_ready = false;
                int K2 = 0;
                for (int k = 0; k < K; ++k) {
                    if (std::find(taboo_.begin(), taboo_.end(), cj_[k]) != taboo_.end()) continue;
                    cj_[K2] = cj_[k], cdd_[K2] = cdd_[k], ca_[K2] = ca_[k], ++K2;
                }
                if (K2 == 0) {   // only noise pivots: no dual-unbounded claim from them
                    for (int j : nzj) inz[j] = 0;
                    stats_.dual_exit = 4;
                    return Status::Numerical;
                }
                K = K2;
            }
            {
                // clamped: t_k = cdd_k / ca_k >= 0 (the raw value stays for
                // Harris's bound, which uses it with the tolerance)
                const double* od = cdd_.data();
                double* ot = ct_.data();
                if (!ct_ready)
                    for (int k = 0; k < K; ++k) ot[k] = od[k] > 0.0 ? od[k] : 0.0;
            }
            if (K == 0) {
                for (int j : nzj) inz[j] = 0;
                const int l = head_[r];
                const double bound = below ? lbw(l) : ubw(l);
                if (worst <= opt.feas_accept * (1.0 + std::fabs(bound))) {
                    xb_[r] = bound;   // rounding no pivot can fix: accept it
                    set_inf(r, 0.0);
                    verified_[0] = -1;
                    nzj.clear();
                    continue;
                }
                // Dual unbounded: no nonbasic move within its bounds can
                // reduce row r's violation, a proof that the LP is primal
                // infeasible (its working bounds contain the true ones). On a
                // fresh factor first (x_B and the row exact), then trust it:
                // handing it to phase 1 cycled for millions of pivots on a
                // degenerate infeasible node LP (csched008).
                if (since_refactor_ > 0) {
                    if (!refactor(!ws)) { stats_.dual_exit = 2; return Status::Numerical; }
                    all_infeas();
                    nzj.clear();
                    continue;
                }
                stats_.dual_exit = 1;
                {
                    const double* rr = fac_->row(r);
                    ray_.assign(rr, rr + m);   // e_r' B^-1: the Farkas vector to check
                }
                return Status::Infeasible;
            }
            // Breakpoints in ascending order, a chunk at a time. The chunks'
            // thresholds are quantiles of a 64-point sample of the t_k
            // (positions 0, 1, 3, 7, .. of the sorted sample), so the first
            // chunk holds ~K/64 of the smallest and is usually all the walk
            // reads: one pass over the candidates and a sort of a few
            // hundred, where a heap over all of them cost ~70 us a pivot.
            // Membership tests t_k <= theta as cdd_k <= theta |a_k| (no
            // division per candidate; monotone in theta, so the chunks
            // partition the candidates); only a chunk's members get t_k.
            thr_.clear();
            if (K > 256) {
                double smp[64];
                const int stride = K / 64;
                for (int i = 0; i < 64; ++i) smp[i] = ct_[(size_t)i * stride] / ca_[(size_t)i * stride];
                std::sort(smp, smp + 64);
                for (int i = 1; i <= 64; i *= 2) thr_.push_back(smp[i - 1]);
            }
            thr_.push_back(kInf);
            int ci = -1;
            size_t cpos = 0, cend = 0;
            int remaining = K;
            if ((int)chunk_.size() < K) chunk_.resize(K), cidx_.resize(K);
            // the next chunk (thr_[ci-1], thr_[ci]], sorted by (t, k); false
            // past the last
            auto refill = [&]() {
                while (cpos == cend) {
                    if (ci + 1 >= (int)thr_.size()) return false;
                    ++ci;
                    const double lo = ci == 0 ? -kInf : thr_[ci - 1], hi = thr_[ci];
                    const double* ct = ct_.data();
                    const double* ca = ca_.data();
                    int* out = cidx_.data();
                    size_t c = 0;
                    if (ci == 0) {
                        for (int k = 0; k < K; ++k) out[c] = k, c += ct[k] <= hi * ca[k];
                    } else {
                        for (int k = 0; k < K; ++k) {
                            const double v = ct[k], a = ca[k];
                            out[c] = k;
                            c += (v > lo * a) & (v <= hi * a);
                        }
                    }
                    for (size_t i = 0; i < c; ++i) chunk_[i] = {ct[out[i]] / ca[out[i]], out[i]};
                    std::sort(chunk_.begin(), chunk_.begin() + c);
                    cpos = 0, cend = c;
                }
                return true;
            };
            flipped_.clear();
            if (opt.bfrt) {
                double slope = worst;
                while (remaining > 1) {
                    if (!refill()) break;
                    const int k = chunk_[cpos].second, j = cj_[k];
                    const double range = ubw(j) - lbw(j);
                    if (!std::isfinite(range)) break;
                    const double ns = slope - ca_[k] * range;
                    if (ns <= 0.0) break;
                    slope = ns;
                    flipped_.push_back(j);
                    ++cpos, --remaining;
                }
#ifdef FEDLP_DEBUG_BFRT
                if (stats_.dual_iterations < 12)
                    std::fprintf(stderr, "it %lld r %d worst %.6g flipped %zu slope_end %.6g K %d\n", stats_.dual_iterations, r, worst, flipped_.size(), slope, K);
#endif
            }
            double tmax = kInf;
            int q = -1;
            double bestpiv = 0.0;
            // Harris over what is left: take in order while within the
            // relaxed bound, which only shrinks
            harris_.clear();
            while (remaining > 0) {
                if (!refill()) break;
                const auto e = chunk_[cpos];
                if (e.first > tmax) break;
                ++cpos, --remaining;
                harris_.push_back(e);
                const int k = e.second;
                tmax = std::min(tmax, (cdd_[k] + dtol(cj_[k])) / ca_[k]);
            }
            for (const auto& e : harris_) {
                if (e.first > tmax) break;   // taken in order
                const double fa = ca_[e.second];
                if (fa > bestpiv) bestpiv = fa, q = cj_[e.second];
            }
            if (q < 0) q = harris_.empty() ? cj_[0] : cj_[harris_.front().second];
            stats_.d_breaks += (long long)remaining;
            FEDLP_LAP(t_dratio);
            ftran_alpha(q);
            FEDLP_LAP(dual_ftran.pivot_column);
            const double arq = alpha_[r];
            const bool stable = pivots_agree(arow[q], arq);
            if (std::fabs(arq) < piv) {
                for (int j : nzj) inz[j] = 0;
                // The row's entry passed the pivot tolerance but the column
                // says it is (nearly) zero: rounding in rho. On an updated
                // factor, refactorise and price again; on a fresh one the
                // same entry comes back, so q is taboo for this leaving
                // variable (HiGHS's bad basis change) and the ratio test
                // runs without it. The flips were not applied yet: applied
                // and left in place, the columns they moved past their
                // breakpoint stayed at the wrong bound for their d_j.
                if (++stall_refactors > 20) { stats_.dual_exit = 4; return Status::Numerical; }
                if (since_refactor_ > 0) {
                    if (!refactor(!ws)) { stats_.dual_exit = 2; return Status::Numerical; }
                    all_infeas();   // x_B recomputed
                } else {
                    if (taboo_var_ != head_[r]) taboo_.clear(), taboo_var_ = head_[r];
                    taboo_.push_back(q);
                    ++stats_.taboo_pivots;
                }
                continue;
            }
            // HiGHS's updateVerify: the pivot from the row (BTRAN, PRICE) and
            // from the column (FTRAN) disagree by more than 1e-7 of the smaller:
            // on an updated factor the basis change is rejected, the factor
            // rebuilt and the iteration priced again. Accepted and refactorised
            // after (the old rule), neos-3402294-bobin's warm re-solve with 31
            // cuts went from 24 such pivots to a dual objective of -1.3e6 and
            // never finished (0.07 s and 115 pivots without them) - that drift
            // turned out not to come from such pivots (2 rejected; see dual_perturb_mode)
            if (opt.dual_reject_unstable && since_refactor_ > 0) {
                const double a1 = std::fabs(arow[q]), a2 = std::fabs(arq);
                if (std::fabs(a1 - a2) > 1e-7 * std::min(a1, a2)) {
                    for (int j : nzj) inz[j] = 0;
                    ++stats_.unstable_rejects;
                    if (++stall_refactors > 20) { stats_.dual_exit = 4; return Status::Numerical; }
                    if (!refactor(!ws)) { stats_.dual_exit = 2; return Status::Numerical; }
                    all_infeas();
                    continue;
                }
            }
            stall_refactors = 0;
            if (!taboo_.empty()) taboo_.clear(), taboo_var_ = -1;
            const size_t k0 = flipped_.size();
            if (k0 > 0 || dse) FEDLP_LAP(t_dupdate);  // separate pivot validation from the optional solves
            if (k0 > 0) {
                // the flips' effect on x_B: one FTRAN of their combined column
                if ((int)flipv_.size() != m || flip_dense_) flipv_.assign(m, 0.0);
                else for (int k : flip_pat_) flipv_[k] = 0.0;   // zero outside the last result's pattern
                fnz_.clear();
                for (const int j : flipped_) {
                    const double nx = st_[j] == AT_LB ? ubw(j) : lbw(j);
                    const double dx = nx - x_[j];
                    st_[j] = st_[j] == AT_LB ? AT_UB : AT_LB;
                    x_[j] = nx;
                    const int* ix = M_.col_idx(j);
                    const double* v = M_.col_val(j);
                    for (int e = 0, nz = M_.col_nnz(j); e < nz; ++e) {
                        if (flipv_[ix[e]] == 0.0) fnz_.push_back(ix[e]);
                        flipv_[ix[e]] += v[e] * dx;
                    }
                }
                if (opt.ftran_complete) fac_->ftran_inplace_complete(flipv_.data(), fnz_);   // zero outside fnz_
                else fac_->ftran_inplace(flipv_.data(), fnz_);
                if (const std::vector<int>* nz = fac_->inplace_nz()) {
                    for (int i : *nz) xb_[i] -= flipv_[i], set_inf(i, infeas_of(i));
                    flip_pat_.assign(nz->begin(), nz->end()), flip_dense_ = false;
                } else {
                    flip_dense_ = true;
                    for (int i = 0; i < m; ++i) xb_[i] -= flipv_[i];
                    all_infeas();
                }
                stats_.bfrt_flips += (long long)k0;
                FEDLP_LAP(dual_ftran.bound_flips);
            }
            if (dse) {
                // tau = B^-1 rho_r, then the Forrest-Goldfarb update over
                // the rows alpha touches
                tau_.resize(m);
                // rnz_ excludes tiny entries. Only rho_pat_ is a complete
                // support from which the factor can scatter the RHS.
                const bool complete = opt.ftran_complete && !rho_dense_;
                fac_->ftran_from(rho_.data(), tau_, complete ? rho_pat_ : rnz_, complete);
                stats_.d_alpha_nnz += (long long)anz_.size();
                stats_.d_tau_nnz += tau_.dense ? (long long)m : (long long)tau_.support.size();
                FEDLP_LAP(dual_ftran.steepest_edge);
                // the pivotal row's weight from rho itself (HiGHS's
                // computed_edge_weight), not the stored one: the update
                // w_i - 2 r tau_i + r^2 w_r cancels to a small value when
                // alpha_i ~ alpha_r, and a stored w_r off by 1e-4 relative
                // became 3 % on such rows and compounded (neos-933966:
                // weights at 1e300 from pivot 10 k on). The old clamp
                // w_i >= (alpha_i / alpha_r)^2 is a primal steepest-edge bound,
                // not valid here (HiGHS clamps at a minimum only). 42 hard
                // root LPs: 23 -> 35 solved, shifted geomean 22.3 -> 12.4 s
                double br = 0.0;
                for (int k : rnz_) br += rho_[k] * rho_[k];
                for (int i : anz_) {
                    if (i == r) continue;
                    const double ratio = alpha_[i] / arq;
                    double b = dse_[i] - 2.0 * ratio * tau_.values[i] + ratio * ratio * br;
                    b = std::max(b, kDseMin);
                    dse_[i] = std::isfinite(b) ? std::min(b, kDseMax) : kDseMax;
                    if (hyp_valid_) hyp_touch(i);
                }
                {
                    const double b = std::max(br / (arq * arq), kDseMin);
                    dse_[r] = std::isfinite(b) ? std::min(b, kDseMax) : kDseMax;
                    if (hyp_valid_) hyp_touch(r);
                }
            }
            const int l = head_[r];
            const double target = below ? lbw(l) : ubw(l);
            // HiGHS's chooseFinal/updateDual: an entering column whose
            // reduced cost is on the wrong side gets theta_d = 0 and a cost
            // shift to d_q = 0 instead of a dual step backwards (bobin's warm
            // re-solve: d_q = -2.6e-9 over a 8.8e-3 pivot stepped 3e-7 the
            // wrong way, 26 reduced costs went infeasible, Harris was left
            // one candidate a pivot and tiny pivots blew x_B up)
            if (opt.dual_shift_entering && (st_[q] == AT_LB ? d_[q] < 0.0 : (st_[q] == AT_UB && d_[q] > 0.0))) {
                if ((int)cshift_.size() != n) cshift_.assign(n, 0.0);
                loop_saved_.push_back({q, M_.obj(q)});
                M_.set_obj_shift(q, M_.obj(q) - d_[q]);
                cshift_[q] -= d_[q];
                d_[q] = 0.0;
                ++stats_.entering_shifts;
            }
            const double tp = (xb_[r] - target) / arq;
            const double td = d_[q] / arq;
            for (int i : anz_) xb_[i] -= tp * alpha_[i];
            const double xq = x_[q] + tp;
            {
                // the row's nonzeros in fixed ranges: disjoint columns, any
                // thread count (inz marks only the row-wise paths' entries)
                const int* zj = nzj.data();
                const double* ar = arow.data();
                double* d = d_.data();
                char* iz = inz.data();
                const int nzc = (int)nzj.size();
                auto upd = [&](int c) {
                    const int k0 = c * kPriceChunk, f = std::min(nzc, k0 + kPriceChunk);
                    for (int k = k0; k < f; ++k) {
                        const int j = zj[k];
                        if (j != q) d[j] -= td * ar[j];
                    }
                    if (!colwise)
                        for (int k = k0; k < f; ++k) iz[zj[k]] = 0;
                };
                const int nc = (nzc + kPriceChunk - 1) / kPriceChunk;
                if (opt.threads > 1 && nc >= kParMinChunks && M_.nnz() > opt.parallel_min_nnz) ThreadPool::global(opt.threads - 1).run(nc, upd);
                else for (int c = 0; c < nc; ++c) upd(c);
            }
            nzj.clear();
            d_[l] = -td;
            for (int k : rnz_) y_[k] += td * rho_[k];
            // exact: a stale (only growing) |y|_inf loosens the tolerance
            // and stops solves early (on rm_M8N40_1 the CG went 137 -> 542
            // iterations)
            update_ymax(rnz_);
            x_[l] = target, st_[l] = below ? AT_LB : AT_UB, pos_[l] = -1;
            admit(l), admit(q);
            if (rp) rp_to_basic(q), rp_to_nonbasic(l);
            FEDLP_LAP(t_dupdate);
            bool ok = (++fac_version_, fac_->update(r, alpha_.data()));
            head_[r] = q, pos_[q] = r, st_[q] = BASIC, xb_[r] = xq, d_[q] = 0.0;
            for (int i : anz_) set_inf(i, infeas_of(i));
            set_inf(r, infeas_of(r));
            ++stats_.iterations, ++stats_.dual_iterations;
            const bool lu = fac_->name()[0] == 'l';
            int interval = lu ? opt.dual_refactor_interval : refactor_interval();
            if (lu && opt.dual_refactor_by_size) interval = std::max(interval, std::min(100 + M_.rows() / 100, 1000));
            if (!stable || !ok) {
                ++stats_.stability_refactors;
                if (opt.raise_pivot_threshold && since_refactor_ < 10 && fac_->raise_pivot_threshold()) ++stats_.threshold_raises;
            }
            bool due;
            ++since_refactor_;
            if (lu && opt.dual_refactor_adaptive && fac_->factor_cost() > 0) {
                const double w = (double)(stats_.work - rf_w_prev_);
                if (rf_base_n_ < 8) rf_base_ += (w - rf_base_) / ++rf_base_n_;
                else rf_excess_ += std::max(0.0, w - rf_base_);
                due = since_refactor_ >= opt.dual_refactor_interval_max ||
                      (since_refactor_ >= opt.dual_refactor_min && rf_excess_ > fac_->factor_cost());
            } else {
                due = since_refactor_ >= interval;
            }
            if (!stable || !ok || due) {
                if (!refactor(!ws)) { stats_.dual_exit = 3; return Status::Numerical; }
                all_infeas();   // x_B recomputed
            }
            rf_w_prev_ = stats_.work;
            FEDLP_LAP(t_dfactor);
        }
    }

    int refactor_interval() const {
        const std::string f = fac_->name();
        return f == "sparse" ? opt.sparse_refactor_interval
             : f == "lu" ? opt.lu_refactor_interval : opt.refactor_interval;
    }

    // every dual-infeasible nonbasic column to its opposite bound, if all
    // have a finite one (else nothing moves); x_B recomputed
    bool flip_to_dual_feasible() {
        std::vector<int> fl;
        for (int j = 0, n = M_.cols(); j < n; ++j) {
            if (!eligible(j)) continue;
            if (dual_ws()) admit(j);
            if (!std::isfinite(st_[j] == AT_LB ? ubw(j) : lbw(j))) return false;
            fl.push_back(j);
        }
        if (fl.empty()) return false;
        for (int j : fl) {
            if (st_[j] == AT_LB) st_[j] = AT_UB, x_[j] = ubw(j);
            else st_[j] = AT_LB, x_[j] = lbw(j);
        }
        stats_.dual_flips += (long long)fl.size();
        compute_xb();
        cand_valid_ = false;
        return true;
    }

    // The dual phase 1 (artificial bounds): every column boxed - boxed and
    // fixed ones at [0, 0], lower-bounded [0, 1], upper-bounded [-1, 0],
    // free [-1000, 1000] - and b = 0, so the box problem is feasible (x = 0),
    // its start dual feasible by flips, and its optimum minimises the dual
    // infeasibility of the true problem. The dual simplex solves it; with
    // the true bounds back, every nonbasic column goes to the bound its
    // reduced cost asks for. True when the basis is then dual feasible.
    bool run_dual_phase1() {
        const int n = M_.cols(), m = M_.rows();
        std::vector<double> lb0(n), ub0(n);
        for (int j = 0; j < n; ++j) lb0[j] = M_.lb(j), ub0[j] = M_.ub(j);
        std::vector<double> rhs(m, 0.0);
        M_.swap_rhs(rhs);
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD) continue;
            const bool fl = std::isfinite(lb0[j]), fu = std::isfinite(ub0[j]);
            const double l = fl && fu ? 0.0 : fl ? 0.0 : fu ? -1.0 : -1000.0;
            const double u = fl && fu ? 0.0 : fl ? 1.0 : fu ? 0.0 : 1000.0;
            M_.set_bounds_raw(j, l, u);
            pl_[j] = pu_[j] = 0.0;
        }
        perturbed_ = false;
        cand_valid_ = false, hyp_valid_ = false;
        ensure_yd();
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD || st_[j] == BASIC) continue;
            if (dual_ws()) admit(j);
            st_[j] = d_[j] < 0.0 ? AT_UB : AT_LB;
            x_[j] = st_[j] == AT_UB ? M_.ub(j) : M_.lb(j);
        }
        compute_xb();
        all_infeas();
        ++stats_.dual_phase1s;
        const long long it0 = stats_.iterations;
        Status s = Status::Optimal;
        const double olim = opt.objective_limit;
        opt.objective_limit = 1e300;   // the box problem's value means nothing to the caller
        if (infeasibility() > opt.primal_tol) s = dual_phase();
        opt.objective_limit = olim;
        stats_.dual_phase1_pivots += stats_.iterations - it0;
        M_.swap_rhs(rhs);
        for (int j = 0; j < n; ++j) M_.set_bounds_raw(j, lb0[j], ub0[j]);
        for (int j = 0; j < n; ++j) pl_[j] = pu_[j] = 0.0;
        perturbed_ = false;
        cand_valid_ = false, hyp_valid_ = false;
        verified_ = {-1, -1, -1, -1};   // confirmed on b = 0: not this problem's
        if (!basis_valid_) return false;
        ensure_yd();
        for (int j = 0; j < n; ++j) {
            if (st_[j] == DEAD || st_[j] == BASIC) continue;
            const bool fl = std::isfinite(M_.lb(j)), fu = std::isfinite(M_.ub(j));
            (void)fl, (void)fu;
            const char want = status_for(j, d_[j] < 0.0 ? AT_UB : AT_LB);
            st_[j] = want, x_[j] = rest_value(j, want);
        }
        compute_xb();
        all_infeas();
        return dual_feasible();
    }

    bool dual_feasible() const {
        for (int j = 0, n = M_.cols(); j < n; ++j)
            if (eligible(j)) return false;
        return true;
    }

    Status solve_impl() {
        bool crashed_here = false;
        bool dual_done = false;   // the dual reached its optimum: the primal below only cleans up
        if (!basis_valid_) {
            crash();
            if (!basis_valid_) { stats_.numerical_exit = 1; return Status::Numerical; }
            crashed_here = true;
        }
        // a warm basis that lost only primal feasibility: dual simplex
        // flips: at any size when the LP is primal infeasible anyway (the
        // dual's case), and from 3000 rows also on a primal-feasible start
        // (lpfirst's flip-start dual). A primal-feasible start with a few
        // dual infeasibilities is a primal phase 2's: flipping it handed
        // TI_N50_M2_R0's node LPs to long dual phases.
        // a cold start: the dual simplex, through its phase 1 when the flips
        // leave dual infeasibilities (free columns aside: the crash's
        // basis-less free column has no artificial-bound answer here)
        bool cold_dual = false;
        if (crashed_here && opt.dual && opt.dual_phase1 && !dual_ws()) {
            ensure_yd();
            bool df = dual_feasible() || flip_to_dual_feasible();
            if (!df) df = run_dual_phase1();
            // dual infeasibilities the phase 1 left (its cost perturbation
            // removed: pilot one column at 1.6e-7, pilot87 194): the dual on
            // shifted costs (mode 2), the primal cleans up after (HiGHS's
            // correctDualInfeasibilities shifts them too)
            bool shift_left = false;
            if (!df && opt.dual_perturb) {
                long long k = 0;
                for (int j = 0, n = M_.cols(); j < n; ++j) k += eligible(j);
                if (k <= opt.dual_shift_start * M_.rows()) df = shift_left = true, ++stats_.dual_shift_starts;
            }
            if (df) {
                cold_dual = true;
                if (infeasibility() > opt.primal_tol || shift_left) {
                    const int keep = opt.dual_perturb_mode;
                    if (shift_left) opt.dual_perturb_mode = 2;
                    Status s = dual_phase();
                    opt.dual_perturb_mode = keep;
                    dual_done = s == Status::Optimal && !shift_left;
                    if (s == Status::ObjectiveLimit || s == Status::Stalled || s == Status::IterationLimit) return s;
                    if (s == Status::Infeasible && certified_infeasible()) return s;
                    if (!basis_valid_) { stats_.numerical_exit = 2; return Status::Numerical; }
                } else {
                    dual_done = true;
                }
            }
        }
        bool infeasible_start = infeasibility() > opt.primal_tol;
        const bool try_flip = opt.dual_flip && M_.rows() >= opt.flip_min_rows() &&
                              (infeasible_start || M_.rows() >= 3000 || opt.force_flip_start);
        if (!cold_dual && opt.dual && (try_flip || infeasible_start)) {
            if (opt.force_flip_start && !infeasible_start) {   // flip, then the dual on what it leaves
                ensure_yd();
                if (!dual_feasible()) flip_to_dual_feasible();
            }
            ensure_yd();
            bool df = dual_feasible();
            if (!df && try_flip) df = flip_to_dual_feasible();
            if (!df && !crashed_here && infeasible_start && opt.dual_shift_start > 0 && opt.dual_perturb && opt.dual_perturb_mode == 2) {
                long long k = 0;
                for (int j = 0, n = M_.cols(); j < n; ++j) k += eligible(j);
                if (k <= opt.dual_shift_start * M_.rows()) df = true, ++stats_.dual_shift_starts;
            }
            // the crash's singleton structurals moved reduced costs of
            // columns with one infinite bound to the wrong side: from the
            // slack basis every such column is flippable or not, by its
            // cost alone. snp-02-004-104's root went to the primal (60 s,
            // unfinished); from the slack basis the dual takes 14 s.
            if (!df && try_flip && crashed_here) {
                crash(true);
                if (!basis_valid_) { stats_.numerical_exit = 3; return Status::Numerical; }
                infeasible_start = infeasibility() > opt.primal_tol;
                ensure_yd();
                df = dual_feasible() || flip_to_dual_feasible();
                ++stats_.slack_restarts;
                // still dual infeasible from the slack basis (one-sided
                // columns with costs of the wrong sign; HiGHS's presolved
                // snp-02-004-104: 6.3 k of them, the primal took 64 s): the
                // dual on shifted costs, then the primal cleans up
                if (!df && opt.dual_shift_after_slack && infeasible_start && opt.dual_perturb) {
                    long long k = 0;
                    for (int j = 0, n = M_.cols(); j < n; ++j) k += eligible(j);
                    if (k <= opt.dual_shift_start * M_.rows()) {
                        const int keep = opt.dual_perturb_mode;
                        opt.dual_perturb_mode = 2;
                        ++stats_.dual_shift_starts;
                        Status s = dual_phase();
                        opt.dual_perturb_mode = keep;
                        if (s == Status::ObjectiveLimit || s == Status::Stalled || s == Status::IterationLimit) return s;
                        if (!basis_valid_) { stats_.numerical_exit = 4; return Status::Numerical; }
                        df = false;   // the primal below finishes on the true costs
                        dual_done = s == Status::Optimal;
                    }
                }
            }
            if (std::getenv("FEDLP_ROUTE_TRACE")) {
                long long nfree = 0, nonesided = 0, ninf = 0;
                for (int j = 0, n = M_.cols(); j < n; ++j) {
                    if (st_[j] == BASIC || st_[j] == DEAD) continue;
                    const double l = lbw(j), u = ubw(j), dj = d_[j];
                    const bool bad = (st_[j] == AT_LB && dj < -opt.dual_tol) || (st_[j] == AT_UB && dj > opt.dual_tol) || (st_[j] != AT_LB && st_[j] != AT_UB && std::fabs(dj) > opt.dual_tol);
                    if (!bad) continue;
                    ++ninf;
                    if (!std::isfinite(l) && !std::isfinite(u)) ++nfree;
                    else if (!std::isfinite(l) || !std::isfinite(u)) ++nonesided;
                }
                std::fprintf(stderr, "ROUTE rows %d infeasible_start %d try_flip %d crashed %d df %d dual_infeas %lld free %lld one_sided %lld pinf %.3g\n", M_.rows(), (int)infeasible_start, (int)try_flip, (int)crashed_here, (int)df, ninf, nfree, nonesided, infeasibility());
            }
            if (df && infeasibility() > opt.primal_tol) {
                Status s = dual_phase();
                dual_done = s == Status::Optimal;
                // out of budget: stop on the dual's basis. Falling through,
                // the primal below made up to 63 phase-1 pivots before its
                // clock check (read every 64 calls) and left a basis no longer
                // dual feasible, so the resumed solve ran the primal:
                // satellites2-60-fs's root after a time-capped probe 25.6 k ->
                // 158 k pivots, 10 -> 86 s
                if (s == Status::ObjectiveLimit || s == Status::Stalled || s == Status::IterationLimit) return s;
                stats_.post_dual_infeas = infeasibility();
                if (s == Status::Infeasible) {
                    if (certified_infeasible()) return s;
                    // the ray does not hold on the model's own data: the
                    // dual ran into a numerically lost basis (an unscaled
                    // LP: neos-3656078-kumeu, satellites2-60-fs reported
                    // infeasible from x_B of 1e12). The primal, from the
                    // slack basis, settles it
                    ++stats_.uncertified_infeasible;
                    crash();
                    if (!basis_valid_) { stats_.numerical_exit = 5; return Status::Numerical; }
                }
                // Optimal, or trouble: the primal path below finishes the job
            }
        }
        bool recrashed = false;
        // the clean-up after the dual runs on the true bounds (HiGHS's
        // HEkkDual switches the primal's bound perturbation off for it):
        // perturbed, its basis took the next warm dual into 1.4 k stability
        // refactorisations (neos-3216931-puriri's first cut round, 36 k dual
        // pivots, a false infeasibility and 73 k primal phase-1 pivots
        // where the re-solve takes 12 k)
        bool allow_perturb = !(dual_done && opt.dual_cleanup_unperturbed);
        int cleanups_here = 0;
        static const long long ptrace = std::getenv("FEDLP_PRIMAL_AFTER") ? std::atoll(std::getenv("FEDLP_PRIMAL_AFTER")) : -1;
        const long long pt_it0 = stats_.iterations, pt_p10 = stats_.phase1_iterations;
        int ndinf0 = -1;
        if (ptrace >= 0) {
            ensure_yd();
            ndinf0 = 0;
            for (int j = 0, n = M_.cols(); j < n; ++j) ndinf0 += eligible(j);
        }
        struct PT {
            const long long& lim; std::function<void()> f;
            ~PT() { if (lim >= 0) f(); }
        } pt_guard{ptrace, [&] {
            const long long d = stats_.iterations - pt_it0;
            if (d > ptrace)
                std::fprintf(stderr, "PRIMAL_AFTER dual_done %d post_dual_pinf %.3e dinf_cols %d primal its %lld (phase1 %lld) cleanups %d rows %d\n",
                             (int)dual_done, infeasibility(), ndinf0, d, stats_.phase1_iterations - pt_p10, cleanups_here, M_.rows());
        }};
        int dual_switches = 0;
        // FEDLP_CLEANUP_TRACE: each clean-up round's way out (debugging)
        static const bool ctrace = std::getenv("FEDLP_CLEANUP_TRACE") != nullptr;
        for (int round = 0; round < 50; ++round) {
            if (ctrace)
                std::fprintf(stderr, "CLEANUP round %d pinf %.3e perturbed %d cleanups %d since_refactor %d its %lld\n", round,
                             infeasibility(), (int)perturbed_, cleanups_here, since_refactor_, stats_.iterations);
            if (round > 0 && opt.dual && dual_switches < opt.cleanup_dual_switches && infeasibility() > opt.primal_tol) {
                ensure_yd();
                if (dual_feasible()) {
                    ++dual_switches, ++stats_.cleanup_dual_switches;
                    Status s = dual_phase();
                    if (s == Status::ObjectiveLimit || s == Status::Stalled || s == Status::IterationLimit) return s;
                    if (s == Status::Infeasible && certified_infeasible()) return s;
                    allow_perturb = false;
                }
            }
            if (infeasibility() > opt.primal_tol) {
                Status s = phase1();
                ensure_yd();
                if (s == Status::Infeasible && !certified_infeasible()) {
                    ++stats_.uncertified_infeasible;
                    if (recrashed) { stats_.numerical_exit = 6; return Status::Numerical; }   // not infeasible, not solved
                    recrashed = true;
                    crash();
                    if (!basis_valid_) { stats_.numerical_exit = 7; return Status::Numerical; }
                    continue;
                }
                if (s != Status::Optimal) { if (s == Status::Numerical) stats_.numerical_exit = 101; return s; }
            }
            Status s = phase2(allow_perturb);
            if (s != Status::Optimal) { if (s == Status::Numerical) stats_.numerical_exit = 102; return s; }
            if (perturbed_) {
                ++stats_.cleanups;
                unperturb();
                // after repeated clean-ups, finish on the true bounds
                allow_perturb = ++cleanups_here < 3;
                if (infeasibility() > opt.primal_tol && !snap_after_cleanups(round)) continue;
            }
            // fresh duals and reduced costs over every column, from a fresh
            // factor when updates have accumulated (their rounding, amplified
            // by big-M costs in c_B, could otherwise hide an improving
            // column), before declaring optimality
            if (since_refactor_ > 0) {
                if (!fresh_solution_accurate() && !refactor()) { stats_.numerical_exit = 8; return Status::Numerical; }
                if (infeasibility() > opt.primal_tol && !snap_after_cleanups(round)) continue;
            } else {
                ensure_yd();
            }
            if (!admit_eligible_all()) return Status::Optimal;
        }
        { stats_.numerical_exit = 9; return Status::Numerical; }
    }
};

}  // namespace fedlp
