// fedlp's interior point method: Mehrotra's predictor-corrector on
//
//     min c'x   s.t.  A x = b,   l <= x <= u
//
// over a Model's columns (the rows' logicals included, so every row is an
// equality; fixed columns move to the right-hand side). The normal
// equations A D^-1 A' dy = r are factorised by a profile (envelope)
// Cholesky: rows ordered by reverse Cuthill-McKee with the dense rows (a
// time-indexed or arc-flow model's job rows) last, so a banded matrix with a
// few dense rows costs about m (band + dense) per row instead of m^2. That
// is the structure barrier needs to pay off; the profile is measured before
// any numeric work, and a matrix whose envelope (or its flop count) is too
// large is refused (status kRefused) for the simplex to take.
//
// The point found is handed to the simplex through a basis (crossover): the
// m columns farthest inside their bounds are basic, the others at their
// nearer bound, and the simplex (warm_start's repair, then primal or dual)
// finishes. Kramer's arc-flow roots: the dual simplex takes 17-120 s, a
// barrier 0.3-2 s (Gurobi's, single thread).
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#include "model.hpp"
#include "lu_ft.hpp"
#include "sparse_chol.hpp"

namespace fedlp {

struct IpmOptions {
    int max_iter = 100;
    double tol = 1e-8;                // relative primal / dual infeasibility and gap
    double time_limit = 1e30;         // seconds
    double max_profile = 8e7;         // envelope entries (doubles) the factor may hold
    double max_flops = 3e9;           // per factorisation
    double dense_row_factor = 10.0;
    // the normal equations' factor: 0 the one of fewer flops, 1 the profile
    // Cholesky (RCM), 2 the supernodal one (approximate minimum degree)
    int chol = 0;
    // starting point: 0 the least-squares x clipped inside its bounds with
    // z = 1 + max(0, +-c); 1 Mehrotra's (1992): least-squares x and y, then
    // shifts making every slack and dual positive and their products balanced
    int start = 1;
    // bound slacks: 0 tied to x (x - l, u - x), 1 their own variables with
    // the residuals l - x + xl, u - x - xu in the Newton system (ipx's
    // form): the start keeps the least-squares x instead of clipping it
    // into its box (s100: every [0,1] column at 0.5, rows of 1e5 entries
    // 3e8 off, one-sided logicals 1 from a bound that had to move 8e4: the
    // primal step stayed at 1e-5 and the dual ran away)
    int slacks = 0;
    // a normal matrix the direct factor refuses (pattern or flops) is
    // solved by preconditioned conjugate gradients instead (ipx's way):
    // a diagonal preconditioner, then once CG needs many steps a basis one,
    // B W_B^2 B' with B the m heaviest columns (LU, dependent ones
    // repaired by logicals). Not under a work budget (the MIP's runs need
    // deterministic costs): those keep refusing. 2: always (tests)
    int iterative = 1;
    // tall LPs (more rows than structural columns): the inequality rows'
    // logicals make A D A' = S + A_x D_x A_x' with S diagonal, so its inverse
    // comes from K = D_x^-1 + A_x' S^-1 A_x, columns x columns (Woodbury).
    // An equality row has no logical: it gets a small S and CG on the true
    // matrix, preconditioned with this inverse, corrects it (a few steps).
    // supportcase10 (166 k rows, 15 k columns): 2.7e14 flops a factorisation
    // by rows. 0 off, 1 where K is the cheaper factor, 2 always (tests).
    // Needs iterative, or tall_direct
    int tall = 1;
    // under a work budget (the MIP's runs): the tall form competes with the
    // rows' direct factor, by estimated work and never by the clock, and
    // iter_work counts the assembly and the solves too. No CG
    bool tall_direct = false;
    bool estimate_only = false;    // analyse, fill iter_work and return kDeferred
    // an equality row's S, relative to its diagonal of A D A' (at most 1:
    // with free or interior columns that reaches 1e12, and an S of 1e4 left
    // the multiplier steps crawling at 0.93 a pass)
    double tall_delta = 1e-8;
    // K's cost per iteration (assembly included): 15 of them within 0.9 of
    // the time limit at chol_rate and the threads there are, and never above tall_flops_max (the alternative is CG)
    // The rows' factor gets the same cap when that is above 10 max_flops
    double chol_rate = 2.5e10;     // multiply-adds a second and thread
    double tall_flops_max = 2e12;
    bool defer_cg = false;         // return kDeferred rather than start on the CG solver
    int threads = 1;               // for the supernodal factors' dense updates
    double tall_nnz = 4e8;         // entries of its factor
    // a scattered entry (assembly, sparse products) costs this many of the
    // dense kernel's multiply-adds: 1.4e9 a second against 2.6e10
    double visit_flops = 18.0;
    // no CG, but the standalone's limits on the analysis (the row system's
    // second try after a tall run that did not converge)
    bool direct_only = false;
    bool allow_crossover = false;  // caller finishes from a basis with the simplex
    double cg_tol = 1e-6;   // CG's relative residual (the direction's refinement passes go further)
    // Gondzio's (1996) multiple centrality correctors per iteration (0: none)
    int correctors = 2;
    // regularisation of A D A' per iteration, relative to its largest
    // diagonal. 0: none (dependent rows go to the tiny-pivot rule). 1e-15
    // (the old value) is ~0.1 absolute once D spans 1e12: rows whose columns
    // all sit at bounds got no primal direction and the primal infeasibility
    // stalled (lotfi, greenbea, maros, pilot4, vtpbase ...: 14 Netlib LPs)
    double reg = 0.0;
    // dense columns (more than max(30, dense_col_mult sqrt(m)) entries, at
    // most max(50, n / 100) of them, a block the direct factor would pay
    // over max_flops / 10 for) stay out of the factor: it holds the sparse
    // part (regularised 1e-10; the dense diagonal on rows it leaves
    // uncovered) and the normal equations are solved by conjugate gradients
    // preconditioned with it. fit2p (23 columns of 3000, refused at 4.5e9
    // flops) runs now but does not converge: CG stalls near the end
    double dense_col_mult = 10.0;   // a row of the normal matrix with this many times the median degree is dense
    // work units (0: none): an iteration costs kIpmWorkPerFlop x its
    // factorisation's flops (symbolic, so the cap is deterministic); a budget
    // for fewer than min_budget_iter iterations refuses after the analysis
    // (dano3_3: 3e9 flops a factorisation, 1.1 s an iteration, 53 iterations
    // ran 58 s on the wall safety net of a 14 s share and did not converge)
    double max_work = 0.0;
    int min_budget_iter = 20;
};
inline constexpr double kIpmWorkPerFlop = 0.25;   // blocked dense kernels: ~4 flops per work unit
// iter_cost's multiply-adds in work units (tall_direct): 4e8 units a second
// over the supernodal kernel's 2.5e10 multiply-adds
inline constexpr double kIpmWorkPerCost = 0.016;
inline constexpr double kOrderWork = 2.0;   // amd_order's work units a visit

struct IpmResult {
    enum Status { kOptimal = 0, kIterationLimit = 1, kRefused = 2, kNumerical = 3, kTimeLimit = 4, kCrossoverReady = 5, kDeferred = 6 };
    int status = kRefused;
    int iterations = 0;
    double primal_obj = 0.0, dual_obj = 0.0, pinf = 0.0, dinf = 0.0;
    bool residuals_measured = false;
    bool ready_for_crossover() const {
        return residuals_measured && pinf < 1e-6 && dinf < 1e-6 &&
               std::fabs(primal_obj - dual_obj) < 1e-5 * (1.0 + std::fabs(primal_obj));
    }
    double seconds = 0.0, analyse_seconds = 0.0;
    double iter_work = 0.0;     // an iteration's work units (estimated from the analysis)
    double analyse_work = 0.0;  // the analysis's
    double profile = 0.0, flops = 0.0;
    int dense_rows = 0;
    bool tall_retried = false;   // the tall run did not converge: the rows' form ran too
    bool supernodal = false;
    int correctors = 0;   // centrality correctors accepted
    int dense_cols = 0;   // columns kept out of the factor (conjugate gradients)
    double basis_seconds = 0.0, basis_factor_seconds = 0.0;
    long long basis_factors = 0, basis_trials = 0, basis_swaps = 0;
    long long cg_iterations = 0;
    bool rel_tiny_on = false;   // the dependent-pivot test was switched on (collapsed steps)
    double factor_seconds = 0.0, solve_seconds = 0.0;   // factorisations, Newton solves (refinement included)
    bool tall = false;          // the columns x columns system (IpmOptions::tall)
    bool iterative = false;     // the normal equations went to preconditioned CG
    std::vector<double> x, y, z;   // per model column / row; z = c - A'y
};

class ProfileCholesky {
public:
    // pattern: for each row, its neighbours (any order); perm[p] = row at
    // position p
    void analyse(int m, const std::vector<std::vector<int>>& adj, const std::vector<int>& perm) {
        m_ = m;
        perm_ = perm;
        pos_.assign(m, 0);
        for (int p = 0; p < m; ++p) pos_[perm[p]] = p;
        first_.assign(m, 0);
        for (int p = 0; p < m; ++p) {
            int f = p;
            for (int r : adj[perm[p]]) f = std::min(f, pos_[r]);
            first_[p] = f;
        }
        off_.assign(m + 1, 0);
        for (int p = 0; p < m; ++p) off_[p + 1] = off_[p] + (long long)(p - first_[p] + 1);
        // flops = sum_p sum_{q in [f_p, p)} (q - max(f_p, f_q))
        //       = sum_p L(L-1)/2  -  sum_p sum_{q in [f_p, p), f_q > f_p} (f_q - f_p)
        // (L = p - f_p); the second sum offline in O(m log m): queries by
        // f_p descending, points q (f_q > f_p) in a Fenwick tree by q
        // holding (count, sum f_q). The direct double loop is O(profile):
        // most of ex10's 15 s analysis (8e8 envelope entries, per ordering)
        long long tot = 0;
        for (int p = 0; p < m; ++p) {
            const long long L = p - first_[p];
            tot += L * (L - 1) / 2;
        }
        std::vector<int> qs(m), pts(m);
        std::iota(qs.begin(), qs.end(), 0);
        std::iota(pts.begin(), pts.end(), 0);
        std::sort(qs.begin(), qs.end(), [&](int a, int b) { return first_[a] > first_[b]; });
        std::vector<long long> bc(m + 1, 0), bs(m + 1, 0);
        auto add = [&](int i, long long v) {
            for (++i; i <= m; i += i & -i) ++bc[i], bs[i] += v;
        };
        auto pre = [&](int i, long long& c, long long& sm) {   // over [0, i)
            c = sm = 0;
            for (; i > 0; i -= i & -i) c += bc[i], sm += bs[i];
        };
        std::sort(pts.begin(), pts.end(), [&](int a, int b) { return first_[a] > first_[b]; });
        size_t ip = 0;
        for (int p : qs) {
            const int f = first_[p];
            while (ip < pts.size() && first_[pts[ip]] > f) add(pts[ip], first_[pts[ip]]), ++ip;
            long long c1, s1, c0, s0;
            pre(p, c1, s1), pre(f, c0, s0);
            tot -= (s1 - s0) - (long long)f * (c1 - c0);
        }
        flops_ = (double)tot;
    }
    double profile() const { return (double)off_[m_]; }
    double flops() const { return flops_; }
    void allocate() { L_.assign(off_[m_], 0.0); }
    void zero() { std::fill(L_.begin(), L_.end(), 0.0); }
    // entry (p, q), q <= p, positions
    double& at(int p, int q) { return L_[off_[p] + (q - first_[p])]; }
    int pos(int row) const { return pos_[row]; }
    int row_at(int p) const { return perm_[p]; }
    int first(int p) const { return first_[p]; }
    // L L' in place; a pivot below tiny * scale becomes huge (its direction
    // component vanishes: a dependent row)
    int factor(double tiny, double rel_tiny = 0.0) {
        int bad = 0;
        for (int p = 0; p < m_; ++p) {
            double* Lp = &L_[off_[p]] - first_[p];   // Lp[q], q in [first_p, p]
            for (int q = first_[p]; q < p; ++q) {
                const int lo = std::max(first_[p], first_[q]);
                const double* Lq = &L_[off_[q]] - first_[q];
                double s = Lp[q];
                for (int k = lo; k < q; ++k) s -= Lp[k] * Lq[k];
                Lp[q] = s / Lq[q];
            }
            const double d0 = Lp[p];
            double d = d0;
            for (int k = first_[p]; k < p; ++k) d -= Lp[k] * Lp[k];
            if (!(d > tiny) || !(d > rel_tiny * d0)) {
                ++bad;
                d = 1e128;
                for (int k = first_[p]; k < p; ++k) Lp[k] = 0.0;
            }
            Lp[p] = std::sqrt(d);
        }
        return bad;
    }
    // solve L L' v = r in place (r indexed by row)
    void solve(std::vector<double>& r) const {
        std::vector<double>& w = work_;
        w.resize(m_);
        for (int p = 0; p < m_; ++p) w[p] = r[perm_[p]];
        for (int p = 0; p < m_; ++p) {
            const double* Lp = &L_[off_[p]] - first_[p];
            double s = w[p];
            for (int k = first_[p]; k < p; ++k) s -= Lp[k] * w[k];
            w[p] = s / Lp[p];
        }
        for (int p = m_ - 1; p >= 0; --p) {
            const double* Lp = &L_[off_[p]] - first_[p];
            const double v = w[p] / Lp[p];
            w[p] = v;
            for (int k = first_[p]; k < p; ++k) w[k] -= Lp[k] * v;
        }
        for (int p = 0; p < m_; ++p) r[perm_[p]] = w[p];
    }

private:
    int m_ = 0;
    std::vector<int> perm_, pos_, first_;
    std::vector<long long> off_;
    std::vector<double> L_;
    mutable std::vector<double> work_;
    double flops_ = 0.0;
};

inline IpmResult ipm_solve_once(const Model& M, const IpmOptions& o) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    auto secs = [&]() { return std::chrono::duration<double>(Clock::now() - t0).count(); };
    IpmResult res;
    const int m = M.rows(), N = M.cols();
    // active columns: alive and not fixed
    std::vector<int> act;
    std::vector<double> b(M.rhs());
    for (int j = 0; j < N; ++j) {
        if (!M.alive(j)) continue;
        if (M.lb(j) == M.ub(j)) {
            const int* ix = M.col_idx(j);
            const double* v = M.col_val(j);
            for (int k = 0, nz = M.col_nnz(j); k < nz; ++k) b[ix[k]] -= v[k] * M.lb(j);
            continue;
        }
        act.push_back(j);
    }
    const int n = (int)act.size();
    // ---- pattern of A A' and the ordering
    std::vector<char> dcol(n, 0);
    int ndcol = 0;
    if (o.dense_col_mult > 0) {
        const double thr = std::max(30.0, o.dense_col_mult * std::sqrt((double)m));
        for (int k = 0; k < n; ++k)
            if (M.col_nnz(act[k]) > thr) dcol[k] = 1, ++ndcol;
        // only when the dense block would cost the direct factor more than
        // a tenth of max_flops (fit1p's 627-row block: the direct factor,
        // 14 iterations; through CG 5.7 k CG steps)
        int maxnz = 0;
        for (int k = 0; k < n; ++k)
            if (dcol[k]) maxnz = std::max(maxnz, M.col_nnz(act[k]));
        const double dense_flops = (double)maxnz * maxnz * maxnz / 6.0;
        if (ndcol > std::max(50, n / 100) || dense_flops <= 0.1 * o.max_flops)
            std::fill(dcol.begin(), dcol.end(), 0), ndcol = 0;
    }
    res.dense_cols = ndcol;
    const bool itr_ok = o.iterative && o.max_work <= 0.0;
    bool itr = itr_ok && o.iterative == 2;   // 2: always (tests)
    // Each column contributes nz^2 visits in the adjacency builder.
    // Decide the cap before materializing hundreds of millions of edges.
    double pattern_work = 0.0;
    for (int k = 0; k < n; ++k) {
        const double nz = M.col_nnz(act[k]);
        if (!dcol[k]) pattern_work += nz * nz;
    }
    // ---- the tall form: K's pattern (the rows' cliques), ordering, cost
    std::vector<int> ts, tid;                       // structural active columns; act index -> K's index
    std::vector<int> trs, tcol, tpos;               // A_x by rows: K's columns, and their positions
    std::vector<double> tval;
    SupernodalCholesky tsn;
    bool tall = false;
    double row_work = 0.0;
    double tall_cost = 0.0;   // an iteration's, in one thread's multiply-adds
    const int threads = ThreadPool::available(o.threads);
    const bool budget = o.tall_direct && o.max_work > 0.0;
    const double budget_cost = budget ? o.max_work / (kIpmWorkPerCost * o.min_budget_iter) : 0.0;
    const double time_flops = budget ? std::min(o.tall_flops_max, budget_cost) : std::min(o.tall_flops_max, 0.06 * o.time_limit * o.chol_rate * threads);
    // the orderings' share of a budget: a visit is about kOrderWork units
    double visits = 0.0;
    const double visit_cap = budget ? 0.1 * o.max_work / kOrderWork : INFINITY;
    const double nnz_cap = budget ? o.max_profile : o.tall_nnz;
    // an iteration by direct factor: its flops, the assembly's entries (one
    // thread), and about 12 solves with their products by A
    auto iter_cost = [&](double flops, double assembly, double lnnz, double annz) {
        return flops / threads + o.visit_flops * (assembly + 12.0 * (2.0 * lnnz + 2.0 * annz));
    };
    const double cost_cap = budget ? budget_cost : 0.06 * o.time_limit * o.chol_rate;
    const bool limited = itr_ok || o.direct_only;   // (the MIP's runs: no clock in the choice)
    bool rows_hopeless = false;   // refused by columns, and the rows' pattern far heavier
    if ((itr_ok || budget) && o.tall && o.iterative != 2) {
        tid.assign(n, -1);
        for (int k = 0; k < n; ++k)
            if (act[k] >= m) tid[k] = (int)ts.size(), ts.push_back(k);
        const int nt = (int)ts.size();
        trs.assign(m + 1, 0);
        for (int k : ts)
            for (int t = 0; t < M.col_nnz(act[k]); ++t) ++trs[M.col_idx(act[k])[t] + 1];
        for (int i = 0; i < m; ++i) row_work += (double)trs[i + 1] * trs[i + 1];
        if (nt > 0 && (o.tall == 2 || ((double)nt < 0.9 * m && row_work < 2e9))) {
            for (int i = 0; i < m; ++i) trs[i + 1] += trs[i];
            tcol.resize(trs[m]), tval.resize(trs[m]);
            std::vector<int> fill(trs.begin(), trs.end() - 1);
            for (int q = 0; q < nt; ++q) {
                const int j = act[ts[q]];
                const int* ix = M.col_idx(j);
                const double* v = M.col_val(j);
                for (int t = 0, nz = M.col_nnz(j); t < nz; ++t) tcol[fill[ix[t]]] = q, tval[fill[ix[t]]++] = v[t];
            }
            std::vector<std::vector<int>> tadj(nt);
            std::vector<int> mk(nt, -1);
            // (the factor holds K's lower half: a K over the cap needs no
            // ordering, nor the memory for the rest of it)
            double entries = 0.0;
            const double assembly = 0.5 * (row_work + trs[m]);
            bool fits = iter_cost(0.0, assembly, 0.0, trs[m]) <= cost_cap;
            for (int q = 0; q < nt && fits; ++q) {
                const int j = act[ts[q]];
                mk[q] = q;
                for (int t = 0, nz = M.col_nnz(j); t < nz; ++t) {
                    const int i = M.col_idx(j)[t];
                    for (int e = trs[i]; e < trs[i + 1]; ++e)
                        if (mk[tcol[e]] != q) mk[tcol[e]] = q, tadj[q].push_back(tcol[e]);
                }
                entries += (double)tadj[q].size();
                if (0.5 * entries > nnz_cap || ((q & 255) == 0 && secs() > 0.15 * o.time_limit)) fits = false;
            }
            if (fits) {
                SymbolicLimit lim;
                lim.flops = time_flops, lim.nnz = nnz_cap, lim.visits = 0.5 * visit_cap, lim.used = &visits;
                lim.stop = [&]() { return secs() > 0.25 * o.time_limit; };
                tall = tsn.analyse(nt, tadj, amd_order(nt, tadj, &lim), &lim);
                tall_cost = iter_cost(tsn.flops(), assembly, tsn.nnz(), trs[m]);
                tall = tall && tsn.flops() <= time_flops && tsn.nnz() <= nnz_cap && tall_cost <= cost_cap;
                if (std::getenv("FEDLP_IPM_LOG"))
                    std::fprintf(stderr, "ipm analysis: tall %d columns, flops %.3e nnz %.3e (%.2fs)\n", nt, tsn.flops(), tsn.nnz(), secs());
            }
        }
    }
    rows_hopeless = !tall && !trs.empty() && !tcol.empty() && pattern_work > 4.0 * row_work;
    if (rows_hopeless && itr_ok) itr = true;
    // clearly tall, by the assembly alone: the rows' system is not even
    // analysed (supportcase10: 26 s)
    const double tall_secs = secs();
    const bool tall_sure = tall && (o.tall == 2 || pattern_work > 4.0 * row_work ||
                                    tall_cost < 0.3 * o.visit_flops * 0.5 * pattern_work);
    if (tall_sure) itr = true;
    if (!itr && pattern_work > 5e8) {
        if (!itr_ok && !tall) {
            res.seconds = secs();
            return res;
        }
        itr = true;
    }
    std::vector<std::vector<int>> adj(m);
    if (!itr) {
        std::vector<int> mark(m, -1);
        std::vector<std::vector<int>> rowcols(m);
        for (int k = 0; k < n; ++k) {
            if (dcol[k]) continue;
            const int j = act[k];
            const int* ix = M.col_idx(j);
            for (int t = 0; t < M.col_nnz(j); ++t) rowcols[ix[t]].push_back(k);
        }
        for (int i = 0; i < m; ++i) {
            for (int k : rowcols[i]) {
                const int j = act[k];
                const int* ix = M.col_idx(j);
                const int nz = M.col_nnz(j);
                for (int t = 0; t < nz; ++t)
                    if (ix[t] != i && mark[ix[t]] != i) mark[ix[t]] = i, adj[i].push_back(ix[t]);
            }
            if (secs() > (limited ? 0.4 : 0.25) * o.time_limit) {
                if (!itr_ok && !tall) {
                    res.status = IpmResult::kRefused;
                    res.seconds = secs();
                    return res;
                }
                itr = true;
                break;
            }
        }
    }
    std::vector<int> deg(m);
    for (int i = 0; i < m; ++i) deg[i] = (int)adj[i].size();
    std::vector<int> sd(deg);
    std::sort(sd.begin(), sd.end());
    // the ordering: reverse Cuthill-McKee over the sparse rows (neighbours
    // by degree), the dense rows last; which rows count as dense is chosen
    // by trying a few degree thresholds (analysis is cheap) and keeping the
    // one of fewest flops
    auto make_order = [&](int thr, std::vector<int>& order, int& nd) {
        std::vector<char> dense(m, 0);
        nd = 0;
        for (int i = 0; i < m; ++i)
            if (deg[i] > thr) dense[i] = 1, ++nd;
        order.clear();
        order.reserve(m);
        std::vector<char> seen(m, 0);
        std::vector<int> rows(m);
        std::iota(rows.begin(), rows.end(), 0);
        std::stable_sort(rows.begin(), rows.end(), [&](int a, int c) { return deg[a] < deg[c]; });
        std::vector<int> nb;
        for (int s0 : rows) {
            if (seen[s0] || dense[s0]) continue;
            size_t head = order.size();
            order.push_back(s0), seen[s0] = 1;
            while (head < order.size()) {
                const int v = order[head++];
                nb.clear();
                for (int w : adj[v])
                    if (!seen[w] && !dense[w]) nb.push_back(w), seen[w] = 1;
                std::sort(nb.begin(), nb.end(), [&](int a, int c) { return deg[a] < deg[c]; });
                for (int w : nb) order.push_back(w);
            }
        }
        std::reverse(order.begin(), order.end());
        for (int i = 0; i < m; ++i)
            if (dense[i]) order.push_back(i);
    };
    // the supernodal (AMD) analysis first: the profile orderings' analyses
    // stop once they took twice its time (ex10: 15 s of analysis, half of
    // it profile orderings that lost by orders of magnitude). The profile
    // factor only wins on small banded matrices, where all of it is cheap
    SupernodalCholesky sn;
    double sn_secs = 0.0;
    if (!itr && o.chol != 1) {
        const double t_sn = secs();
        SymbolicLimit lim;
        if (limited) {
            // past these it is refused, or loses to K, whatever else it has
            lim.flops = std::max(10.0 * o.max_flops, time_flops), lim.nnz = std::max(o.max_profile, o.tall_nnz);
            if (tall) lim.flops = std::min(lim.flops, threads * tall_cost / 0.3);
            const double until = tall ? std::min(0.4 * o.time_limit, secs() + 3.0 * tall_secs + 1.0) : 0.4 * o.time_limit;
            lim.stop = [&, until]() { return secs() > until; };
        }
        if (budget) {
            lim.flops = std::min(10.0 * o.max_flops, budget_cost), lim.nnz = o.max_profile;
            if (tall) lim.flops = std::min(lim.flops, threads * tall_cost / 0.3);
            lim.visits = visit_cap - visits, lim.used = &visits;
            lim.stop = [&]() { return secs() > 0.4 * o.time_limit; };
        }
        const SymbolicLimit* pl = limited || budget ? &lim : nullptr;
        sn.analyse(m, adj, amd_order(m, adj, pl), pl);
        sn_secs = secs() - t_sn;
    }
    ProfileCholesky ch;
    std::vector<int> order, best_order;
    int ndense = 0;
    bool ch_done = false;
    if (!itr && o.chol != 2) {
        const double t_ch = secs();
        double best = INFINITY;
        std::vector<int> thrs = {m + 1};
        for (double q : {0.99, 0.97, 0.94, 0.9, 0.8}) {
            const int t = sd[std::min(m - 1, (int)(q * m))];
            if (t >= 20 && (thrs.empty() || t != thrs.back())) thrs.push_back(t);
        }
        const int med = m ? std::max(1, sd[m / 2]) : 1;
        thrs.push_back((int)(o.dense_row_factor * med));
        for (int thr : thrs) {
            int nd;
            make_order(thr, order, nd);
            ch.analyse(m, adj, order);
            if (ch.flops() < best) best = ch.flops(), best_order = order, ndense = nd;
            if (secs() > (limited ? 0.4 : 0.25) * o.time_limit) break;
            if (o.chol == 0 && secs() - t_ch > 2.0 * sn_secs + 0.01) break;
        }
        ch.analyse(m, adj, best_order);
        ch_done = true;
    }
    // the supernodal factor's kernel runs ~10x the profile one's flop rate:
    // it is kept unless it needs over 4x the flops (scpm1, set-cover-model:
    // dense normal matrices, equal flops, the profile one taken and refused)
    const bool use_sn = o.chol == 2 || (o.chol == 0 && (!ch_done || sn.flops() < 4.0 * ch.flops()));
    if (!itr && std::getenv("FEDLP_IPM_LOG"))
        std::fprintf(stderr, "ipm analysis: supernodal flops %.3e nnz %.3e (%.2fs), profile flops %.3e (%s), %s\n", sn.flops(), o.chol == 1 ? 0.0 : sn.nnz(), sn_secs,
                     ch_done ? ch.flops() : 0.0, ch_done ? "done" : "skipped", use_sn ? "supernodal" : "profile");
    const double cflops = itr ? 0.0 : use_sn ? sn.flops() : ch.flops();
    const double cprofile = itr ? 0.0 : use_sn ? sn.nnz() : ch.profile();
    res.profile = cprofile, res.flops = cflops, res.dense_rows = ndense, res.supernodal = use_sn;
    res.analyse_seconds = secs();
    double annz = 0.0;
    for (int k = 0; k < n; ++k) annz += M.col_nnz(act[k]);
    const double rows_cost = itr ? INFINITY : iter_cost(cflops, 0.5 * pattern_work, cprofile, annz) +
                             (ndcol ? (budget ? 200.0 : 12.0) * o.visit_flops * (2.0 * cprofile + 2.0 * annz) : 0.0);
    double iter_work = budget ? kIpmWorkPerCost * std::max(1.0, itr ? tall_cost : rows_cost) : kIpmWorkPerFlop * std::max(1.0, cflops);
    res.analyse_work = 0.5 * ((itr ? 0.0 : pattern_work) + (tcol.empty() ? 0.0 : row_work)) + kOrderWork * visits;
    if (std::getenv("FEDLP_IPM_LOG")) std::fprintf(stderr, "ipm analysis: pattern %.3e rows %.3e visits %.3e (%.2fs)\n", pattern_work, row_work, visits, secs());
    const bool big = itr_ok && use_sn && time_flops > 10.0 * o.max_flops;
    // the supernodal factor's packed kernel runs ~10x the profile factor's
    // flop rate: its cap is 10 max_flops (qap15: 1.3e10 a factorisation)
    if (!itr && (cprofile > (big ? o.tall_nnz : o.max_profile) || cflops > (big ? time_flops : (use_sn ? 10.0 : 1.0) * o.max_flops) ||
                 (o.max_work > 0.0 && iter_work * o.min_budget_iter > o.max_work))) {
        if (!itr_ok && !tall) {
            res.status = IpmResult::kRefused;
            res.iter_work = iter_work;
            res.seconds = secs();
            return res;
        }
        itr = true;
    }
    // both analysed: K must be clearly cheaper an iteration, assembly and
    // solves included, than the factor by rows (20 k repeated dense rows,
    // 128 columns: 4e5 flops but 1.7e8 entries to assemble). With dense
    // columns the rows' solves are CG's: some 12 steps an iteration
    if (tall && !itr) {
        if (tall_cost < 0.3 * rows_cost) itr = true;
    }
    tall = tall && itr;
    if (tall && budget) iter_work = kIpmWorkPerCost * std::max(1.0, tall_cost);
    res.iter_work = iter_work;
    if (o.estimate_only) {
        if (tall) res.flops = tsn.flops(), res.profile = tsn.nnz();
        res.tall = tall, res.status = IpmResult::kDeferred;
        res.seconds = secs();
        return res;
    }
    res.iterative = itr && !tall, res.tall = tall;
    if (res.iterative && o.defer_cg) {
        res.status = IpmResult::kDeferred;
        res.seconds = secs();
        return res;
    }
    if (tall) {
        res.flops = tsn.flops(), res.profile = tsn.nnz();
        tsn.allocate(), tsn.set_threads(threads);
        tpos.resize(tcol.size());
        {   // each row by descending position
            std::vector<std::pair<int, std::pair<int, double>>> e;
            for (int i = 0; i < m; ++i) {
                e.clear();
                for (int t = trs[i]; t < trs[i + 1]; ++t) e.push_back({-tsn.pos(tcol[t]), {tcol[t], tval[t]}});
                std::sort(e.begin(), e.end());
                for (int t = trs[i]; t < trs[i + 1]; ++t) {
                    const auto& a = e[t - trs[i]];
                    tpos[t] = -a.first, tcol[t] = a.second.first, tval[t] = a.second.second;
                }
            }
        }
        tsn.set_columns(m, trs, tpos, tval, true);
    }
    if (itr) {
        std::fill(dcol.begin(), dcol.end(), 0);
        ndcol = res.dense_cols = 0;
        res.supernodal = false;
    }
    const int max_iter = o.max_work > 0.0 ? std::min<int>(o.max_iter, (int)(o.max_work / iter_work)) : o.max_iter;
    if (!itr) {
        if (use_sn) sn.allocate(), sn.set_threads(threads);
        else ch.allocate();
    }
    auto POS = [&](int r) { return itr ? r : use_sn ? sn.pos(r) : ch.pos(r); };
    auto ROW = [&](int p) { return itr ? p : use_sn ? sn.row_at(p) : ch.row_at(p); };
    adj.clear(), adj.shrink_to_fit();
    // columns' entries by position (sorted descending), for assembly
    std::vector<int> cstart(n + 1, 0), cpos;
    std::vector<double> cval;
    for (int k = 0; k < n; ++k) {
        const int j = act[k];
        const int* ix = M.col_idx(j);
        const double* v = M.col_val(j);
        const int nz = M.col_nnz(j);
        std::vector<std::pair<int, double>> e(nz);
        for (int t = 0; t < nz; ++t) e[t] = {POS(ix[t]), v[t]};
        std::sort(e.begin(), e.end(), [](auto& a, auto& c) { return a.first > c.first; });
        for (auto& [p, a] : e) cpos.push_back(p), cval.push_back(a);
        cstart[k + 1] = (int)cpos.size();
    }
    // ---- data
    std::vector<double> c(n), l(n), u(n);
    std::vector<char> hl(n), hu(n);
    for (int k = 0; k < n; ++k) {
        const int j = act[k];
        c[k] = M.obj(j), l[k] = M.lb(j), u[k] = M.ub(j);
        hl[k] = std::isfinite(l[k]), hu[k] = std::isfinite(u[k]);
    }
    auto Ax = [&](const std::vector<double>& x, std::vector<double>& out) {
        out.assign(m, 0.0);
        for (int k = 0; k < n; ++k) {
            const double xk = x[k];
            if (xk == 0.0) continue;
            for (int t = cstart[k]; t < cstart[k + 1]; ++t) out[ROW(cpos[t])] += cval[t] * xk;
        }
    };
    auto ATy = [&](const std::vector<double>& y, std::vector<double>& out) {
        out.resize(n);
        for (int k = 0; k < n; ++k) {
            double s = 0.0;
            for (int t = cstart[k]; t < cstart[k + 1]; ++t) s += cval[t] * y[ROW(cpos[t])];
            out[k] = s;
        }
    };
    double maxdiag = 0.0;
    auto assemble = [&](const std::vector<double>& dinv, double reg) {
        ch.zero();
        for (int k = 0; k < n; ++k) {
            const double d = dinv[k];
            if (d == 0.0) continue;
            for (int a = cstart[k]; a < cstart[k + 1]; ++a) {
                const int pa = cpos[a];
                const double va = d * cval[a];
                for (int bb = a; bb < cstart[k + 1]; ++bb) ch.at(pa, cpos[bb]) += va * cval[bb];
            }
        }
        maxdiag = 0.0;
        for (int p = 0; p < m; ++p) maxdiag = std::max(maxdiag, ch.at(p, p));
        for (int p = 0; p < m; ++p) ch.at(p, p) += reg * (1.0 + maxdiag);
    };
    if (use_sn && !itr) sn.set_columns(n, cstart, cpos, cval, true);
    // A D A' + reg (1 + max diag) I factorised; pivots under tiny (1 +
    // max diag) replaced (their count returned)
    std::vector<double> dsp, edia;   // dinv without the dense columns; their diagonal by row
    const std::vector<double>* cur_dinv = nullptr;
    // a pivot cancelled to rel_tiny of its assembled diagonal is dependent:
    // 0 until the steps collapse (dfl001, rank deficient: ap, ad ~1e-14
    // from iteration 29 on, 99 iterations unsolved; with 1e-10, 40
    // iterations). Always on it costs 8 of 89 Netlib LPs
    double rel_tiny = 0.0;
    int collapsed = 0;
    std::vector<double> rowreg;
    // row_rel: reg relative to each row's own diagonal, not the largest
    // (the start's least squares on s100: dense rows put the largest
    // diagonal at 1e14 and 1e-8 of it on a singleton row's 1 turned its
    // logical's 8.1e4 into 0.85; the dual then ran away)
    // ---- the iterative KKT solver (itr)
    std::vector<int> kof(N, -1);   // model column -> active index
    for (int k = 0; k < n; ++k) kof[act[k]] = k;
    LuFT kb_lu;
    bool kb_off = false;   // its factorisation ran out of time
    kb_lu.set_lu_auto(true);
    kb_lu.reset(m);
    std::vector<int> kb_head;
    std::vector<double> kb_w2, kp_diag, kreg, k_r, k_z, k_p, k_q, k_x;
    const std::vector<double>* kd = nullptr;
    int kp_mode = 0, k_cg_max = 0;   // 0 diagonal, 1 basis; the last iteration's most CG steps a solve
    // Apply A D A' one column at a time. Singleton columns (including
    // logicals) contribute only to the diagonal, constant for all RHSs.
    std::vector<int> coupled;
    if (itr)
        for (int k = 0; k < n; ++k)
            if (cstart[k + 1] - cstart[k] > 1) coupled.push_back(k);
    auto kkt_matvec = [&](const std::vector<double>& v, std::vector<double>& out) {
        out.resize(m);
        for (int i = 0; i < m; ++i) out[i] = kreg[i] * v[i];
        for (int k : coupled) {
            const int lo = cstart[k], hi = cstart[k + 1];
            double a = 0.0;
            for (int t = lo; t < hi; ++t) a += cval[t] * v[cpos[t]];
            a *= (*kd)[k];
            for (int t = lo; t < hi; ++t) out[cpos[t]] += cval[t] * a;
        }
    };
    std::vector<double> t_s, t_dg, t_w;   // S^-1 by row, D_x^-1 by K's column
    // the equality rows' S is at most tall_delta * tall_cap. Raised x100
    // when the refinement diverges: nearly dependent equalities make K too
    // ill-conditioned at 1e-8 (ns1760995: x150 a pass). Lowered again after
    // 5 calm factorisations: left at the first iterations' 1e8 it kept the
    // last ones from converging (pinf 1e-5 there, optimal this way)
    double tall_cap = 1.0;
    int tall_calm = 0;   // factorisations since the last change
    auto tall_factor = [&]() {
        const std::vector<double>& dv = *kd;
        t_s.assign(m, 0.0);
        for (int k = 0; k < n; ++k)
            if (act[k] < m) t_s[act[k]] = dv[k];   // (a logical's entry is +-1)
        // (only equality rows take the delta: a floor under an active
        // inequality's S would leave its dual residual behind every step)
        for (int i = 0; i < m; ++i) t_s[i] = 1.0 / (t_s[i] > 0.0 ? t_s[i] : o.tall_delta * std::min(kp_diag[i], tall_cap));
        t_dg.resize(ts.size());
        for (size_t q = 0; q < ts.size(); ++q) t_dg[q] = 1.0 / dv[ts[q]];
        return tsn.factor(t_s, 0.0, 1e-300, &t_dg, 1e-15);
    };
    auto tall_solve = [&](std::vector<double>& r) {
        t_w.assign(ts.size(), 0.0);
        for (int i = 0; i < m; ++i) {
            const double v = t_s[i] * r[i];
            if (v == 0.0) continue;
            for (int e = trs[i]; e < trs[i + 1]; ++e) t_w[tcol[e]] += tval[e] * v;
        }
        tsn.solve(t_w);
        for (int i = 0; i < m; ++i) {
            double v = r[i];
            for (int e = trs[i]; e < trs[i + 1]; ++e) v -= tval[e] * t_w[tcol[e]];
            r[i] = t_s[i] * v;
        }
    };
    auto kkt_prec = [&](std::vector<double>& r) {
        if (tall) {
            tall_solve(r);
            return;
        }
        if (kp_mode == 0) {
            for (int i = 0; i < m; ++i) r[i] /= kp_diag[i];
            return;
        }
        kb_lu.ftran_inplace(r.data());
        for (int p = 0; p < m; ++p) r[p] /= kb_w2[p];
        kb_lu.btran_inplace(r.data());
    };
    // the basis: kept across iterations (the first one from the m heaviest
    // columns, dependent ones repaired by logicals), reweighted and
    // improved by max-volume swaps (ipx's Maxvolume): a
    // nonbasic j enters at p when |(B^-1 a_j)_p| w_j / w_Bp > 2. An
    // equality row's logical (no column of A D A') weighs ~nothing, so the
    // first column with any weight through its row takes its place
    auto kb_factor = [&]() -> bool {
        for (int attempt = 0; attempt < 8; ++attempt) {
            const double start = secs();
            if (start >= o.time_limit) return false;
            // a quarter of the time left at most, else the diagonal
            // preconditioner for good (a random sparse 120 k x 60 k basis
            // ran 220 s past a 4 s limit)
            if (o.time_limit < 1e9)
                kb_lu.set_deadline(Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                                      std::chrono::duration<double>(0.25 * std::max(0.0, o.time_limit - secs()))));
            const bool ok = kb_lu.factorize(M, kb_head);
            if (!ok && kb_lu.singular()->empty()) kb_off = true;
            ++res.basis_factors;
            res.basis_factor_seconds += secs() - start;
            if (ok) return true;
            const auto* sg = kb_lu.singular();
            if (!sg || sg->empty()) return false;
            std::vector<char> basic(N, 0);
            for (int j : kb_head) basic[j] = 1;
            for (auto [c, r] : *sg)
                if (c >= 0 && c < m && !basic[r]) basic[kb_head[c]] = 0, kb_head[c] = r, basic[r] = 1;
        }
        return false;
    };
    std::vector<double> kb_alpha;
    bool kb_valid = false;
    auto kkt_basis = [&]() -> bool {
        const std::vector<double>& dv = *kd;
        if (kb_head.empty() && m >= 500000) {
            // A free row for every accepted column makes the pivot block
            // triangular. Fill the remaining positions with logicals.
            // This avoids a huge dense kernel in the first LU (bharat).
            kb_head.resize(m);
            std::iota(kb_head.begin(), kb_head.end(), 0);
            std::vector<char> used(m, 0);
            std::vector<int> order(n);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) { return dv[a] > dv[b]; });
            for (int k : order) {
                const int j = act[k];
                const int* ix = M.col_idx(j);
                const double* val = M.col_val(j);
                int pivot = -1;
                double best = 0, largest = 0;
                for (int t = 0; t < M.col_nnz(j); ++t) {
                    const double a = std::fabs(val[t]);
                    largest = std::max(largest, a);
                    if (!used[ix[t]] && a > best) best = a, pivot = ix[t];
                }
                if (best <= 1e-9 || best < 0.1 * largest) continue;
                kb_head[pivot] = j;
                for (int t = 0; t < M.col_nnz(j); ++t) used[ix[t]] = 1;
            }
        }
        if ((int)kb_head.size() != m) {
            std::vector<int> cand(n);
            std::iota(cand.begin(), cand.end(), 0);
            const int take = std::min(n, m);
            if (take > 0)
                std::nth_element(cand.begin(), cand.begin() + (take - 1), cand.end(), [&](int a, int b2) { return dv[a] > dv[b2]; });
            kb_head.assign(m, -1);
            std::vector<char> inb(N, 0);
            for (int p = 0; p < take; ++p) kb_head[p] = act[cand[p]], inb[act[cand[p]]] = 1;
            for (int p = take, r = 0; p < m; ++p) {   // fewer columns than rows: logicals
                while (r < m && inb[r]) ++r;
                kb_head[p] = r < m ? r : 0, inb[kb_head[p]] = 1;
            }
        }
        // LU factors B itself. Changes to D only require new weights.
        if (secs() >= o.time_limit || (!kb_valid && !kb_factor())) return false;
        kb_valid = false;
        double wmax = 0.0;
        for (int k = 0; k < n; ++k) wmax = std::max(wmax, dv[k]);
        const double wart = 1e-12 * (1.0 + wmax);   // an artificial logical's weight
        auto wof = [&](int j) { const int k = kof[j]; return k >= 0 && dv[k] > 0 ? dv[k] : wart; };
        kb_w2.resize(m);
        std::vector<char> basic(N, 0);
        for (int p = 0; p < m; ++p) kb_w2[p] = wof(kb_head[p]), basic[kb_head[p]] = 1;
        // max-volume passes over the nonbasic columns, heaviest first
        std::vector<int> nb;
        for (int k = 0; k < n; ++k)
            if (!basic[act[k]]) nb.push_back(k);
        std::sort(nb.begin(), nb.end(), [&](int a, int b2) { return dv[a] > dv[b2]; });
        kb_alpha.assign(m, 0.0);
        int swaps = 0, since = 0;
        // candidates evaluated per iteration (an FTRAN each): the heaviest
        // max(2000, m / 4); the basis carries over, later iterations go on
        // improving it (square41, neos-5251015: all n of them took ~500 s
        // in the first iteration)
        long long tried = 0;
        const long long max_tried = std::max<long long>(2000, m / 4);
        // On very tall models a full LU every 50 swaps can cost more
        // than all the CG solves. Still refactor on any unstable update
        // and before applying the preconditioner to the first RHS.
        const int update_limit = std::clamp(m / 500, 50, 500);
        const bool bulk = m >= 100000;
        // Keep the first 64 greedy exchanges sequential for quality,
        // except on the largest bases where even these updates are costly.
        bool batch = m >= 500000;
        std::vector<char> changed(bulk ? m : 0);
        long long visits = 0;
        for (int pass = 0; pass < 2; ++pass) {
            int pass_swaps = 0;
            double wbmin = INFINITY;
            for (double w : kb_w2) wbmin = std::min(wbmin, w);
            for (int k : nb) {
                const int j = act[k];
                if (basic[j]) continue;
                const double wj = dv[k];
                // |alpha| is rarely large: a column far lighter than every
                // basic one cannot pass the test by a factor 2 unless it does
                if (wj * 1e6 < wbmin) break;
                if (++tried > max_tried) break;
                if ((tried & 63) == 0 && secs() > o.time_limit) return false;
                // Bound work on dense FTRAN results as well as trial count.
                if (bulk && visits > 16LL * m) break;
                ++res.basis_trials;
                kb_lu.ftran(M, j, kb_alpha.data());
                int pb = -1;
                double best = 4.0;   // (squared ratio test against 2)
                auto test = [&](int p) {
                    const double a = kb_alpha[p];
                    if (a == 0.0) return;
                    const double r2 = a * a * wj / kb_w2[p];
                    if (r2 > best && std::fabs(a) > 1e-7) best = r2, pb = p;
                };
                const auto& nz = *kb_lu.last_nz();
                visits += nz.size();
                for (int p : nz) test(p);
                if (pb < 0) continue;
                // The old FTRAN is still exact if its coefficients at
                // every replaced position vanish. Other candidates can
                // wait for the next pass on the refactored basis.
                if (batch) {
                    if (std::any_of(nz.begin(), nz.end(), [&](int i) { return changed[i] && kb_alpha[i] != 0; })) continue;
                    changed[pb] = 1;
                }
                ++res.basis_swaps;
                const int jl = kb_head[pb];
                const bool ok = batch || kb_lu.update(pb, kb_alpha.data());
                kb_head[pb] = j, basic[j] = 1, basic[jl] = 0, kb_w2[pb] = wj;
                ++swaps, ++pass_swaps;
                if (bulk && swaps >= 64) batch = true;
                if (!ok || (!batch && ++since >= update_limit)) {
                    since = 0;
                    if (!kb_factor()) return false;
                    for (int p = 0; p < m; ++p) kb_w2[p] = wof(kb_head[p]);
                    std::fill(basic.begin(), basic.end(), 0);
                    for (int jj : kb_head) basic[jj] = 1;
                }
                wbmin = std::min(wbmin, wj);
            }
            if (pass_swaps == 0) break;
            if (batch) {
                if (!kb_factor()) return false;
                since = 0;
                std::fill(changed.begin(), changed.end(), 0);
                std::fill(basic.begin(), basic.end(), 0);
                for (int p = 0; p < m; ++p) kb_w2[p] = wof(kb_head[p]), basic[kb_head[p]] = 1;
            }
        }
        if (secs() >= o.time_limit) return false;
        if (swaps && since) {   // a fresh factor for the solves
            if (!kb_factor()) return false;
            for (int p = 0; p < m; ++p) kb_w2[p] = wof(kb_head[p]);
        }
        kb_valid = true;
        if (std::getenv("FEDLP_IPM_LOG")) std::fprintf(stderr, "    kkt basis: %d max-volume swaps\n", swaps);
        if (std::getenv("FEDLP_KKT_CHECK")) {
            std::vector<double> xr(m), y(m), bx(m, 0.0);
            for (int i = 0; i < m; ++i) xr[i] = std::sin(1.0 + i);
            y = xr;
            kb_lu.ftran_inplace(y.data());
            for (int p = 0; p < m; ++p) {
                const int j = kb_head[p];
                const int* ix = M.col_idx(j);
                const double* v = M.col_val(j);
                for (int t = 0, nz = M.col_nnz(j); t < nz; ++t) bx[ix[t]] += v[t] * y[p];
            }
            double e1 = 0;
            for (int i = 0; i < m; ++i) e1 = std::max(e1, std::fabs(bx[i] - xr[i]));
            // btran: B' w = c (c by position) -> check a_p' w = c_p
            std::vector<double> w(m);
            for (int p = 0; p < m; ++p) w[p] = std::cos(1.0 + p);
            std::vector<double> c0 = w;
            kb_lu.btran_inplace(w.data());
            double e2 = 0;
            for (int p = 0; p < m; ++p) {
                const int j = kb_head[p];
                const int* ix = M.col_idx(j);
                const double* v = M.col_val(j);
                double sdot = 0;
                for (int t = 0, nz = M.col_nnz(j); t < nz; ++t) sdot += v[t] * w[ix[t]];
                e2 = std::max(e2, std::fabs(sdot - c0[p]));
            }
            std::fprintf(stderr, "    kkt check: ftran residual %.2e btran residual %.2e\n", e1, e2);
        }
        return true;
    };
    auto kkt_setup = [&](const std::vector<double>& dinv, double reg, bool row_rel) {
        kd = &dinv;
        std::vector<double> dg(m, 0.0);
        for (int k = 0; k < n; ++k)
            for (int t = cstart[k]; t < cstart[k + 1]; ++t) dg[ROW(cpos[t])] += dinv[k] * cval[t] * cval[t];
        double mx = 0.0;
        for (double v : dg) mx = std::max(mx, v);
        kreg.resize(m), kp_diag.resize(m);
        for (int i = 0; i < m; ++i) {
            kreg[i] = row_rel ? reg * (1.0 + dg[i]) : std::max(reg * (1.0 + mx), 1e-12 * (1.0 + dg[i]));
            kp_diag[i] = dg[i] + kreg[i];
        }
        for (int k = 0; k < n; ++k) {
            const int t = cstart[k];
            if (cstart[k + 1] == t + 1) kreg[cpos[t]] += dinv[k] * cval[t] * cval[t];
        }
        if (tall) {
            if (tall_cap > 1.0 && ++tall_calm >= 5) tall_cap /= 100.0, tall_calm = 0;
            const int bad = tall_factor();
            if (std::getenv("FEDLP_IPM_LOG")) std::fprintf(stderr, "    tall: last iteration's most CG steps %d, CG total %lld, bad %d, %.1fs\n", k_cg_max, (long long)res.cg_iterations, bad, secs());
            k_cg_max = 0;
            return bad;
        }
        // the basis preconditioner once the diagonal one needed many steps
        if (kp_mode == 0 && !kb_off && k_cg_max > (m >= 100000 ? 150 : 50)) kp_mode = 1;
        if (kp_mode == 1) {
            const double start = secs();
            if (!kkt_basis()) kp_mode = 0;
            res.basis_seconds += secs() - start;
        }
        if (std::getenv("FEDLP_IPM_LOG")) std::fprintf(stderr, "    kkt: last iteration's most CG steps %d, preconditioner %s, CG total %lld\n", k_cg_max, kp_mode ? "basis" : "diagonal", (long long)res.cg_iterations);
        k_cg_max = 0;
        return 0;
    };
    auto kkt_solve = [&](std::vector<double>& v, double target) {
        if (secs() >= o.time_limit) return;
        k_r = v;
        k_x.assign(m, 0.0);
        double rn0 = 0.0;
        for (double a : k_r) rn0 = std::max(rn0, std::fabs(a));
        if (rn0 == 0.0) return;
        k_z = k_r;
        kkt_prec(k_z);
        k_p = k_z;
        double rz = 0.0;
        for (int i = 0; i < m; ++i) rz += k_r[i] * k_z[i];
        // Do not oversolve early Newton systems. Refinement below checks
        // the true, unregularized residual against the same target.
        const double tol = std::max(o.cg_tol * rn0, std::min(1e-3 * rn0, 0.5 * target));
        const int maxit = tall ? 60 : kp_mode == 0 ? 500 : 2000;
        int it = 0;
        for (; it < maxit; ++it) {
            // past the limit the outer loop stops at its next check (one CG
            // solve took graph40-40 past 300 s by 380 s)
            if ((it & 3) == 3 && secs() > o.time_limit) break;
            kkt_matvec(k_p, k_q);
            double pq = 0.0;
            for (int i = 0; i < m; ++i) pq += k_p[i] * k_q[i];
            if (!(pq > 0.0)) break;
            const double al = rz / pq;
            double rn = 0.0;
            for (int i = 0; i < m; ++i) k_x[i] += al * k_p[i], k_r[i] -= al * k_q[i], rn = std::max(rn, std::fabs(k_r[i]));
            if (rn <= tol) {
                ++it;
                break;
            }
            k_z = k_r;
            kkt_prec(k_z);
            double rz2 = 0.0;
            for (int i = 0; i < m; ++i) rz2 += k_r[i] * k_z[i];
            const double be = rz2 / rz;
            rz = rz2;
            for (int i = 0; i < m; ++i) k_p[i] = k_z[i] + be * k_p[i];
        }
        res.cg_iterations += it;
        k_cg_max = std::max(k_cg_max, it);
        if (std::getenv("FEDLP_CG_LOG")) {
            double rn = 0.0;
            for (double a2 : k_r) rn = std::max(rn, std::fabs(a2));
            std::fprintf(stderr, "      cg %d steps, rel residual %.2e, prec %d, %.1fs\n", it, rn / rn0, kp_mode, secs());
        }
        v = k_x;
    };
    auto factorize = [&](const std::vector<double>& dinv, double reg, double tiny, bool row_rel = false) {
        if (itr) return kkt_setup(dinv, reg, row_rel);
        cur_dinv = &dinv;
        const std::vector<double>* d = &dinv;
        const std::vector<double>* ed = nullptr;
        if (ndcol) {
            dsp = dinv;
            edia.assign(m, 0.0);
            std::vector<double> sdia(m, 0.0);
            for (int k = 0; k < n; ++k) {
                const bool dk = dcol[k];
                if (dk) dsp[k] = 0.0;
                for (int t = cstart[k]; t < cstart[k + 1]; ++t)
                    (dk ? edia : sdia)[ROW(cpos[t])] += dinv[k] * cval[t] * cval[t];
            }
            // the preconditioner is the sparse part itself (then M^-1 N is
            // the identity plus rank <= dense columns: that many CG steps);
            // the dense diagonal only on rows the sparse part leaves
            // (nearly) uncovered (all of it there broke that structure:
            // fit2p 38 k CG steps, no convergence)
            for (int i = 0; i < m; ++i)
                if (sdia[i] > 1e-8 * edia[i]) edia[i] = 0.0;
            d = &dsp, ed = &edia;
            // a preconditioner may be regularised (CG corrects it): the
            // sparse part alone is often singular (a transportation block
            // once per component), and a replaced tiny pivot zeroes a
            // direction CG then cannot reach
            reg = std::max(reg, 1e-10);
        }
        if (row_rel) {
            rowreg.assign(m, 0.0);
            for (int k = 0; k < n; ++k)
                for (int t = cstart[k]; t < cstart[k + 1]; ++t) rowreg[ROW(cpos[t])] += (*d)[k] * cval[t] * cval[t];
            for (int i = 0; i < m; ++i) rowreg[i] = reg * (1.0 + rowreg[i]) + (ed ? (*ed)[i] : 0.0);
            ed = &rowreg, reg = 0.0;
        }
        if (use_sn) {
            maxdiag = sn.max_diag(*d);
            if (ed) for (double v : *ed) maxdiag = std::max(maxdiag, v);
            return sn.factor(*d, reg * (1.0 + maxdiag), tiny * (1.0 + maxdiag), ed, rel_tiny);
        }
        assemble(*d, reg);
        if (ed)
            for (int p = 0; p < m; ++p) ch.at(p, p) += (*ed)[ROW(p)], maxdiag = std::max(maxdiag, ch.at(p, p));
        return ch.factor(tiny * (1.0 + maxdiag), rel_tiny);
    };
    auto SOLVE0 = [&](std::vector<double>& v) {
        if (use_sn) sn.solve(v);
        else ch.solve(v);
    };
    // A D A' v = r: the factor's solve, or (dense columns) conjugate
    // gradients on the whole matrix preconditioned with it
    std::vector<double> cg_r, cg_z, cg_p, cg_q, cg_t, cg_x;
    auto SOLVE = [&](std::vector<double>& v, double target = 0.0) {
        if (itr) {
            kkt_solve(v, target);
            return;
        }
        if (!ndcol || !cur_dinv) {
            SOLVE0(v);
            return;
        }
        const std::vector<double>& dv = *cur_dinv;
        cg_r = v;
        cg_x.assign(m, 0.0);
        double rn0 = 0.0;
        for (double a : cg_r) rn0 = std::max(rn0, std::fabs(a));
        if (rn0 == 0.0) return;
        cg_z = cg_r;
        SOLVE0(cg_z);
        cg_p = cg_z;
        double rz = 0.0;
        for (int i = 0; i < m; ++i) rz += cg_r[i] * cg_z[i];
        for (int it = 0; it < 10 * ndcol + 50; ++it) {
            ATy(cg_p, cg_t);
            for (int k = 0; k < n; ++k) cg_t[k] *= dv[k];
            Ax(cg_t, cg_q);
            double pq = 0.0;
            for (int i = 0; i < m; ++i) pq += cg_p[i] * cg_q[i];
            if (!(pq > 0.0)) break;
            const double al = rz / pq;
            double rn = 0.0;
            for (int i = 0; i < m; ++i) cg_x[i] += al * cg_p[i], cg_r[i] -= al * cg_q[i], rn = std::max(rn, std::fabs(cg_r[i]));
            ++res.cg_iterations;
            if (rn <= 1e-12 * rn0) break;
            cg_z = cg_r;
            SOLVE0(cg_z);
            double rz2 = 0.0;
            for (int i = 0; i < m; ++i) rz2 += cg_r[i] * cg_z[i];
            const double be = rz2 / rz;
            rz = rz2;
            for (int i = 0; i < m; ++i) cg_p[i] = cg_z[i] + be * cg_p[i];
        }
        v = cg_x;
    };
    // ---- starting point (Mehrotra's: least squares, shifted inside)
    std::vector<double> x(n, 0.0), y(m, 0.0), zl(n, 0.0), zu(n, 0.0), xl(n, 0.0), xu(n, 0.0);
    if (o.start == 1) {
        std::vector<double> one(n, 1.0), w(b), ac, zt;
        factorize(one, 1e-8, 1e-14, true);
        SOLVE(w);
        ATy(w, x);                     // min |x| s.t. A x = b
        Ax(c, ac);
        y = ac;
        SOLVE(y);                      // min |c - A'y|
        ATy(y, zt);
        for (int k = 0; k < n; ++k) zt[k] = c[k] - zt[k];
        // boxed columns inside their box (as the old start), the one-sided
        // ones' slacks and every dual shifted (Mehrotra's delta_x, delta_z)
        double minsl = INFINITY, minz = INFINITY;
        for (int k = 0; k < n; ++k) {
            if (o.slacks) {
                // every slack its own: x stays, the slacks shift
                if (hl[k]) minsl = std::min(minsl, x[k] - l[k]);
                if (hu[k]) minsl = std::min(minsl, u[k] - x[k]);
                if (hl[k] && hu[k]) zl[k] = std::max(zt[k], 0.0), zu[k] = std::max(-zt[k], 0.0);
                else if (hl[k]) zl[k] = zt[k];
                else if (hu[k]) zu[k] = -zt[k];
            } else if (hl[k] && hu[k]) {
                const double th = std::min(1.0, 0.5 * (u[k] - l[k]));
                double v = std::min(std::max(x[k], l[k] + th), u[k] - th);
                if (!(v > l[k] && v < u[k])) v = 0.5 * (l[k] + u[k]);
                x[k] = v;
                zl[k] = std::max(zt[k], 0.0), zu[k] = std::max(-zt[k], 0.0);
            } else if (hl[k]) {
                minsl = std::min(minsl, x[k] - l[k]);
                zl[k] = zt[k];
            } else if (hu[k]) {
                minsl = std::min(minsl, u[k] - x[k]);
                zu[k] = -zt[k];
            }
            if (hl[k]) minz = std::min(minz, zl[k]);
            if (hu[k]) minz = std::min(minz, zu[k]);
        }
        const double dp = std::isfinite(minsl) ? std::max(-1.5 * minsl, 0.0) : 0.0;
        const double dd = std::isfinite(minz) ? std::max(-1.5 * minz, 0.0) : 0.0;
        for (int k = 0; k < n; ++k) {
            xl[k] = hl[k] ? x[k] - l[k] : 0.0, xu[k] = hu[k] ? u[k] - x[k] : 0.0;
        }
        auto slack_l = [&](int k) { return xl[k]; };
        auto slack_u = [&](int k) { return xu[k]; };
        auto shift_x = [&](int k, double d) {   // tied: the slacks follow x
            if (o.slacks) {
                if (hl[k]) xl[k] += d;
                if (hu[k]) xu[k] += d;
            } else {
                if (hl[k] && !hu[k]) x[k] += d, xl[k] += d;
                if (hu[k] && !hl[k]) x[k] -= d, xu[k] += d;
            }
        };
        for (int k = 0; k < n; ++k) {
            shift_x(k, dp);
            if (hl[k]) zl[k] += dd;
            if (hu[k]) zu[k] += dd;
        }
        double sz = 0.0, ss = 0.0, szz = 0.0;
        for (int k = 0; k < n; ++k) {
            if (hl[k]) sz += slack_l(k) * zl[k], ss += slack_l(k), szz += zl[k];
            if (hu[k]) sz += slack_u(k) * zu[k], ss += slack_u(k), szz += zu[k];
        }
        const double hp = szz > 0 ? 0.5 * sz / szz : 0.0, hd = ss > 0 ? 0.5 * sz / ss : 0.0;
        for (int k = 0; k < n; ++k) {
            shift_x(k, hp);
            if (hl[k]) zl[k] += hd;
            if (hu[k]) zu[k] += hd;
            // a degenerate start (all products zero): unit duals, slacks off the bounds
            if (hl[k] && !(zl[k] > 0)) zl[k] = 1.0;
            if (hu[k] && !(zu[k] > 0)) zu[k] = 1.0;
            if (o.slacks) {
                if (hl[k] && !(xl[k] > 0)) xl[k] = 1.0;
                if (hu[k] && !(xu[k] > 0)) xu[k] = 1.0;
            } else {
                if (hl[k] && !hu[k] && !(x[k] > l[k])) x[k] = l[k] + 1.0;
                if (hu[k] && !hl[k] && !(x[k] < u[k])) x[k] = u[k] - 1.0;
                xl[k] = hl[k] ? x[k] - l[k] : 0.0, xu[k] = hu[k] ? u[k] - x[k] : 0.0;
            }
        }
    } else {
        std::vector<double> one(n, 1.0), w(b), ax;
        factorize(one, 1e-8, 1e-14, true);
        SOLVE(w);
        ATy(w, x);
        for (int k = 0; k < n; ++k) {
            double th = 1.0;
            if (hl[k] && hu[k]) th = std::min(1.0, 0.5 * (u[k] - l[k]));
            double v = x[k];
            if (hl[k]) v = std::max(v, l[k] + th);
            if (hu[k]) v = std::min(v, u[k] - th);
            if (hl[k] && hu[k] && !(v > l[k] && v < u[k])) v = 0.5 * (l[k] + u[k]);
            x[k] = v;
            if (hl[k]) zl[k] = 1.0 + std::max(0.0, c[k]);
            if (hu[k]) zu[k] = 1.0 + std::max(0.0, -c[k]);
            xl[k] = hl[k] ? x[k] - l[k] : 0.0, xu[k] = hu[k] ? u[k] - x[k] : 0.0;
        }
    }
    // the bounds' residuals l - x + xl, u - x - xu (zero when tied)
    std::vector<double> rlb(n, 0.0), rub(n, 0.0);
    const double bnorm = [&] { double s = 0; for (double v : b) s = std::max(s, std::fabs(v)); return s; }();
    const double cnorm = [&] { double s = 0; for (double v : c) s = std::max(s, std::fabs(v)); return s; }();
    std::vector<double> rb(m), rc(n), ax, aty, dinv(n), g(n), dx(n), dy(m), dzl(n), dzu(n), rhs(m);
    std::vector<double> dxa(n), dzla(n), dzua(n);
    int nbnd = 0;
    for (int k = 0; k < n; ++k) nbnd += hl[k] + hu[k];
    auto mu_of = [&]() {
        double s = 0.0;
        for (int k = 0; k < n; ++k) {
            if (hl[k]) s += xl[k] * zl[k];
            if (hu[k]) s += xu[k] * zu[k];
        }
        return nbnd ? s / nbnd : 0.0;
    };
    // The Newton system on K itself, not through A D A' (whose right-hand
    // side cancels against its active rows' huge S^-1: CG steps grew to 50 a
    // solve near the end). With s = S^-1, v the logical's entry, g its g:
    //   dy = s (rb - A_x dx) + g_s / v,   dx_s = (rb - A_x dx) / v  (rb met exactly)
    //   K dx = -g_x + A_x' (s rb + g_s / v)
    // An equality row's s = 1 / delta and its multiplier starts at 0: the
    // method of multipliers, y += (rb - A dx) / delta, a few passes, along
    // with the refinement of the dual residual. Its error in a direction of
    // the equalities' Schur complement of size s falls by delta / (s + delta)
    // a pass: nearly dependent equalities (s ~ delta) stall it, and GMRES on
    // the same system, preconditioned by such a pass, takes over (one step
    // for each eigenvalue away from 1).
    std::vector<int> logical_of;   // the row's active logical (act index), -1 none
    std::vector<double> th, tdx, tadx, trk, tdx0, tadx0, tdy0;
    std::vector<int> teq;   // the equality rows
    if (tall) {
        logical_of.assign(m, -1);
        for (int k = 0; k < n; ++k)
            if (act[k] < m) logical_of[act[k]] = k;
        for (int i = 0; i < m; ++i)
            if (logical_of[i] < 0) teq.push_back(i);
    }
    auto tall_direction = [&](std::vector<double>& DX, std::vector<double>& DY, bool feas) {
        const double t_solve = secs();
        const int nt = (int)ts.size();
        th.resize(m), trk.resize(nt), tdx.assign(nt, 0.0), tadx.assign(m, 0.0), DY.resize(m);
        double rbn = 0.0, rcn = 0.0, gn = 0.0;
        if (feas) {
            for (double v : rb) rbn = std::max(rbn, std::fabs(v));
            for (double v : rc) rcn = std::max(rcn, std::fabs(v));
        }
        for (int q = 0; q < nt; ++q) gn = std::max(gn, std::fabs(g[ts[q]]));
        const double tp = std::max(1e-3 * rbn, 0.01 * o.tol * (1.0 + bnorm));
        const double td = std::max({1e-3 * rcn, 0.01 * o.tol * (1.0 + cnorm), 1e-13 * gn});
        for (int i = 0; i < m; ++i) {
            const int k = logical_of[i];
            th[i] = k < 0 ? 0.0 : g[k] / cval[cstart[k]];
        }
        auto RB = [&](int i) { return feas ? rb[i] : 0.0; };
        // the point (tdx, the equality rows' DY): A dx, the inequality rows'
        // DY and the dual residual trk; the score, at most 1 on target.
        // step: the equality rows' DY from their multipliers th first
        auto measure = [&](bool step) {
            double ep = 0.0, ed = 0.0;
            for (int q = 0; q < nt; ++q) trk[q] = -g[ts[q]] - t_dg[q] * tdx[q];
            for (int i = 0; i < m; ++i) {
                double a = 0.0;
                for (int e = trs[i]; e < trs[i + 1]; ++e) a += tval[e] * tdx[tcol[e]];
                tadx[i] = a;
                const double r = RB(i) - a;
                const bool eq = logical_of[i] < 0;
                if (!eq || step) DY[i] = th[i] + t_s[i] * r;
                if (eq) ep = std::max(ep, std::fabs(r));
                const double y0 = DY[i];
                if (y0 != 0.0)
                    for (int e = trs[i]; e < trs[i + 1]; ++e) trk[tcol[e]] += tval[e] * y0;
            }
            for (double v : trk) ed = std::max(ed, std::fabs(v));
            const double sc = std::max(ep / tp, ed / td);
            return std::isfinite(sc) ? sc : INFINITY;
        };
        auto keep = [&]() { tdx0 = tdx, tadx0 = tadx, tdy0 = DY; };
        auto revert = [&]() { tdx.swap(tdx0), tadx.swap(tadx0), DY.swap(tdy0); };
        // every exit leaves tdx, tadx and DY of one point, `score` its own
        double score = INFINITY;
        bool diverged = false;
        for (int pass = 0;; ++pass) {
            const double sc = measure(true);
            if (pass) {
                ++res.cg_iterations;
                if (sc > 1.0 && !(sc < score)) {   // worse: back to the last pass's
                    // (not a residual wandering at rounding level)
                    diverged = !(sc < 2.0 * score) && !(sc < 1e3);
                    revert();
                    break;
                }
                // (a pass is cheaper than a GMRES step and steadier: handing
                // over at a factor 0.5 lost ns1760995)
                const bool slow = !(sc < 0.9 * score);
                score = sc;
                if (sc <= 1.0 || slow || pass >= 20 || secs() >= o.time_limit) break;
                keep();
                // the equality rows' multiplier step
                for (int i : teq) {
                    th[i] = DY[i];
                    const double y0 = t_s[i] * (RB(i) - tadx[i]);
                    for (int e = trs[i]; e < trs[i + 1]; ++e) trk[tcol[e]] += tval[e] * y0;
                }
            }
            tsn.solve(trk);
            for (int q = 0; q < nt; ++q) tdx[q] += trk[q];
        }
        // stalled above target: GMRES (flexible, no restart inside) on
        //   H d - A_e' v = r1,  A_e d = r2,  H = D_x^-1 + A_i' S^-1 A_i
        // for the correction, in units of the targets. Equations stay met by
        // the inequality rows' elimination, as above
        for (int rep = 0; rep < 4 && !diverged && score > 1.0 && std::isfinite(score) && !teq.empty() && secs() < o.time_limit; ++rep) {
            const int ne = (int)teq.size(), len = nt + ne, kmax = 20;
            measure(false);
            std::vector<std::vector<double>> V, Z;
            std::vector<double> H((kmax + 1) * kmax, 0.0), cs(kmax), sn_(kmax), rhs1(kmax + 1, 0.0), w(len);
            for (int q = 0; q < nt; ++q) w[q] = trk[q] / td;
            for (int e = 0; e < ne; ++e) w[nt + e] = (RB(teq[e]) - tadx[teq[e]]) / tp;
            auto norm = [&](const std::vector<double>& v) {
                double s = 0.0;
                for (double a : v) s += a * a;
                return std::sqrt(s);
            };
            const double beta = norm(w);
            if (!(beta > 0.0) || !std::isfinite(beta)) break;
            for (double& a : w) a /= beta;
            V.push_back(w);
            rhs1[0] = beta;
            int k = 0;
            for (; k < kmax && secs() < o.time_limit;) {
                // z = one multiplier pass on v
                std::vector<double> z(len), d(nt);
                const std::vector<double>& v = V[k];
                for (int q = 0; q < nt; ++q) d[q] = v[q] * td;
                for (int e = 0; e < ne; ++e) {
                    const int i = teq[e];
                    const double y0 = t_s[i] * v[nt + e] * tp;
                    for (int t = trs[i]; t < trs[i + 1]; ++t) d[tcol[t]] += tval[t] * y0;
                }
                tsn.solve(d);
                ++res.cg_iterations;
                // w = the system's matrix on z
                for (int q = 0; q < nt; ++q) z[q] = d[q], w[q] = t_dg[q] * d[q];
                for (int i = 0, e = 0; i < m; ++i) {
                    double a = 0.0;
                    for (int t = trs[i]; t < trs[i + 1]; ++t) a += tval[t] * d[tcol[t]];
                    double y0 = t_s[i] * a;
                    if (e < ne && teq[e] == i) {
                        z[nt + e] = t_s[i] * (v[nt + e] * tp - a);
                        w[nt + e] = a / tp;
                        y0 = -z[nt + e], ++e;
                    }
                    if (y0 != 0.0)
                        for (int t = trs[i]; t < trs[i + 1]; ++t) w[tcol[t]] += tval[t] * y0;
                }
                for (int q = 0; q < nt; ++q) w[q] /= td;
                double* h = &H[(size_t)k * (kmax + 1)];
                for (int twice = 0; twice < 2; ++twice)
                    for (int c2 = 0; c2 <= k; ++c2) {
                        double s = 0.0;
                        for (int q = 0; q < len; ++q) s += V[c2][q] * w[q];
                        h[c2] += s;
                        for (int q = 0; q < len; ++q) w[q] -= s * V[c2][q];
                    }
                const double wn = norm(w);
                if (!std::isfinite(wn)) break;
                h[k + 1] = wn;
                for (int c2 = 0; c2 < k; ++c2) {
                    const double t = cs[c2] * h[c2] + sn_[c2] * h[c2 + 1];
                    h[c2 + 1] = -sn_[c2] * h[c2] + cs[c2] * h[c2 + 1], h[c2] = t;
                }
                const double hy = std::hypot(h[k], h[k + 1]);
                if (!(hy > 0.0)) break;
                cs[k] = h[k] / hy, sn_[k] = h[k + 1] / hy, h[k] = hy;
                rhs1[k + 1] = -sn_[k] * rhs1[k], rhs1[k] *= cs[k];
                Z.push_back(std::move(z));
                ++k;
                const double est = std::fabs(rhs1[k]);
                if (est <= 0.5 || wn <= 1e-14 * beta || (k >= 8 && est > 0.5 * beta)) break;
                for (double& a : w) a /= wn;
                V.push_back(w);
            }
            if (!k) break;
            std::vector<double> c1(k);
            for (int i = k - 1; i >= 0; --i) {
                double s = rhs1[i];
                for (int j = i + 1; j < k; ++j) s -= H[(size_t)j * (kmax + 1) + i] * c1[j];
                c1[i] = s / H[(size_t)i * (kmax + 1) + i];
            }
            keep();
            for (int j = 0; j < k; ++j) {
                for (int q = 0; q < nt; ++q) tdx[q] += c1[j] * Z[j][q];
                for (int e = 0; e < ne; ++e) DY[teq[e]] += c1[j] * Z[j][nt + e];
            }
            const double sc = measure(false);
            if (!(sc < score)) {
                revert();
                break;
            }
            const bool slow = !(sc < 0.5 * score);
            score = sc;
            if (slow) break;
        }
        if (diverged && tall_cap < 1e8 && secs() < o.time_limit) {
            tall_cap *= 100.0, tall_calm = 0;
            tall_factor();
            res.solve_seconds += secs() - t_solve;
            return false;
        }
        for (int q = 0; q < nt; ++q) DX[ts[q]] = tdx[q];
        for (int i = 0; i < m; ++i)
            if (const int k = logical_of[i]; k >= 0) DX[k] = (RB(i) - tadx[i]) / cval[cstart[k]];
        res.solve_seconds += secs() - t_solve;
        return true;
    };
    // the Newton direction for complementarity targets (rl, ru per column)
    // feas: the infeasibilities rb, rc in the right-hand side (false: a
    // pure complementarity correction)
    auto direction = [&](const std::vector<double>& rl, const std::vector<double>& ru, std::vector<double>& DX,
                         std::vector<double>& DY, std::vector<double>& DZL, std::vector<double>& DZU, bool feas = true) {
        for (int k = 0; k < n; ++k) {
            double gk = feas ? rc[k] : 0.0;
            if (hl[k]) gk -= (rl[k] + (feas ? zl[k] * rlb[k] : 0.0)) / xl[k];
            if (hu[k]) gk += (ru[k] - (feas ? zu[k] * rub[k] : 0.0)) / xu[k];
            g[k] = gk;
        }
        if (tall) {
            while (!tall_direction(DX, DY, feas)) {}
            for (int k = 0; k < n; ++k) {
                DZL[k] = hl[k] ? (rl[k] - zl[k] * (DX[k] - (feas ? rlb[k] : 0.0))) / xl[k] : 0.0;
                DZU[k] = hu[k] ? (ru[k] + zu[k] * (DX[k] - (feas ? rub[k] : 0.0))) / xu[k] : 0.0;
            }
            return;
        }
        // A D^-1 A' dy = rb + A D^-1 g
        std::vector<double> t(n);
        for (int k = 0; k < n; ++k) t[k] = dinv[k] * g[k];
        Ax(t, rhs);
        if (feas)
            for (int i = 0; i < m; ++i) rhs[i] += rb[i];
        DY = rhs;
        // iterative refinement against the unregularised A D^-1 A': as mu
        // falls D spreads over many decades and one solve leaves residuals
        // the primal infeasibility then stalls at (AF_N100_M2_R0: 8e-7)
        {
            // the residual is rb - A dx: small against rb (not against the
            // right-hand side, whose A D^-1 g part grows like 1/mu)
            std::vector<double> q(n), res_(m);
            double rbn = 0.0;
            if (feas)
                for (double v : rb) rbn = std::max(rbn, std::fabs(v));
            else
                for (double v : rhs) rbn = std::max(rbn, 1e-5 * std::fabs(v));
            const double t_solve = secs();
            struct Lap { double& a; const double t; const decltype(secs)& s; ~Lap() { a += s() - t; } } lap{res.solve_seconds, t_solve, secs};
            const double target = 1e-3 * rbn + 1e-13 * (1.0 + bnorm);
            SOLVE(DY, target);
            for (int pass = 0; pass < 6; ++pass) {
                if (itr && secs() >= o.time_limit) return;
                ATy(DY, q);
                for (int k = 0; k < n; ++k) q[k] *= dinv[k];
                Ax(q, res_);
                double rn = 0.0;
                for (int i = 0; i < m; ++i) res_[i] = rhs[i] - res_[i], rn = std::max(rn, std::fabs(res_[i]));
                if (!(rn > target)) break;
                SOLVE(res_, target);
                for (int i = 0; i < m; ++i) DY[i] += res_[i];
            }
        }
        ATy(DY, t);
        for (int k = 0; k < n; ++k) {
            DX[k] = dinv[k] * (t[k] - g[k]);
            DZL[k] = hl[k] ? (rl[k] - zl[k] * (DX[k] - (feas ? rlb[k] : 0.0))) / xl[k] : 0.0;
            DZU[k] = hu[k] ? (ru[k] + zu[k] * (DX[k] - (feas ? rub[k] : 0.0))) / xu[k] : 0.0;
        }
    };
    auto steps = [&](const std::vector<double>& DX, const std::vector<double>& DZL, const std::vector<double>& DZU,
                     double& ap, double& ad) {
        ap = 1.0, ad = 1.0;
        for (int k = 0; k < n; ++k) {
            if (hl[k]) {
                const double d = DX[k] - rlb[k];
                if (d < 0) ap = std::min(ap, -xl[k] / d);
            }
            if (hu[k]) {
                const double d = rub[k] - DX[k];
                if (d < 0) ap = std::min(ap, -xu[k] / d);
            }
            if (hl[k] && DZL[k] < 0) ad = std::min(ad, -zl[k] / DZL[k]);
            if (hu[k] && DZU[k] < 0) ad = std::min(ad, -zu[k] / DZU[k]);
        }
    };
    std::vector<double> rl(n), ru(n), dxc_(n), dyc_(m), dzlc_(n), dzuc_(n);
    const bool log = std::getenv("FEDLP_IPM_LOG") != nullptr;
    double last_pinf = INFINITY;
    // the best iterate seen (by max of the relative infeasibilities and
    // gap): a run that ends worse (a garbage direction from replaced tiny
    // pivots, supportcase19: gap 1e-7 at iteration 27, then one step of
    // 1e-69 along |dx| 5e65 left pinf 1.4e-3) returns it for the crossover
    double best_score = INFINITY, best_pinf = 0, best_dinf = 0, best_pobj = 0, best_dobj = 0;
    int best_it = -1;
    std::vector<double> bx, by, bzl, bzu, bxl, bxu;
    auto kkt_expired = [&]() {
        if (!itr || secs() < o.time_limit) return false;
        res.status = IpmResult::kTimeLimit;
        return true;
    };
    res.status = IpmResult::kIterationLimit;
    for (int it = 0; it < max_iter; ++it) {
        if (secs() > o.time_limit) {
            res.status = IpmResult::kTimeLimit;
            break;
        }
        Ax(x, ax);
        for (int i = 0; i < m; ++i) rb[i] = b[i] - ax[i];
        ATy(y, aty);
        for (int k = 0; k < n; ++k) rc[k] = c[k] - aty[k] - zl[k] + zu[k];
        double pinf = 0.0, dinf = 0.0, pobj = 0.0, dobj = 0.0;
        for (int i = 0; i < m; ++i) pinf = std::max(pinf, std::fabs(rb[i])), dobj += b[i] * y[i];
        if (o.slacks)
            for (int k = 0; k < n; ++k) {
                rlb[k] = hl[k] ? l[k] - x[k] + xl[k] : 0.0, rub[k] = hu[k] ? u[k] - x[k] - xu[k] : 0.0;
                pinf = std::max(pinf, std::max(std::fabs(rlb[k]), std::fabs(rub[k])));
            }
        for (int k = 0; k < n; ++k) {
            dinf = std::max(dinf, std::fabs(rc[k]));
            pobj += c[k] * x[k];
            if (hl[k]) dobj += l[k] * zl[k];
            if (hu[k]) dobj -= u[k] * zu[k];
        }
        res.iterations = it, res.primal_obj = pobj, res.dual_obj = dobj;
        res.residuals_measured = true;
        res.pinf = pinf / (1.0 + bnorm), res.dinf = dinf / (1.0 + cnorm);
        const double gap = std::fabs(pobj - dobj) / (1.0 + std::fabs(pobj));
        if (res.pinf <= o.tol && res.dinf <= o.tol && gap <= o.tol) {
            res.status = IpmResult::kOptimal;
            break;
        }
        // In late iterative solves a single extra Newton step can cost
        // thousands of CG iterations. Hand off at the existing crossover
        // tolerances. Only a subsequent simplex solve can certify optimality.
        if (itr && !tall && o.allow_crossover && res.ready_for_crossover()) {
            res.status = IpmResult::kCrossoverReady;
            break;
        }
        if (const double sc = std::max({res.pinf, res.dinf, gap}); sc < best_score) {
            best_score = sc, best_pinf = res.pinf, best_dinf = res.dinf, best_pobj = pobj, best_dobj = dobj, best_it = it;
            bx = x, by = y, bzl = zl, bzu = zu, bxl = xl, bxu = xu;
        }
        const double mu = mu_of();
        // stalled: complementarity gone and no feasibility left to win
        if (mu < 1e-13 * (1.0 + std::fabs(pobj)) && it > 10 && res.pinf >= 0.5 * last_pinf) break;
        last_pinf = res.pinf;
        if (log)
            std::fprintf(stderr, "ipm %3d pobj %.10e dobj %.10e pinf %.2e dinf %.2e mu %.2e\n", it, pobj, dobj, res.pinf,
                         res.dinf, mu);
        for (int k = 0; k < n; ++k) {
            double dk = 0.0;
            if (hl[k]) dk += zl[k] / xl[k];
            if (hu[k]) dk += zu[k] / xu[k];
            // (tall: a free column's pivot of 1e-12 would be lost in K's
            // rounding; a proximal 1e-6 instead)
            dinv[k] = 1.0 / (dk + (tall && !hl[k] && !hu[k] ? 1e-6 : 1e-12));
        }
        const double t_fac = secs();
        const int nbad = factorize(dinv, o.reg, 1e-30);
        res.factor_seconds += secs() - t_fac;
        if (kkt_expired()) break;
        // predictor
        for (int k = 0; k < n; ++k) {
            rl[k] = hl[k] ? -xl[k] * zl[k] : 0.0;
            ru[k] = hu[k] ? -xu[k] * zu[k] : 0.0;
        }
        direction(rl, ru, dxa, dy, dzla, dzua);
        if (kkt_expired()) break;
        double apa, ada;
        steps(dxa, dzla, dzua, apa, ada);
        double mua = 0.0;
        for (int k = 0; k < n; ++k) {
            if (hl[k]) mua += (xl[k] + apa * (dxa[k] - rlb[k])) * (zl[k] + ada * dzla[k]);
            if (hu[k]) mua += (xu[k] + apa * (rub[k] - dxa[k])) * (zu[k] + ada * dzua[k]);
        }
        mua = nbnd ? mua / nbnd : 0.0;
        const double sigma = mu > 0 ? std::pow(std::max(0.0, mua) / mu, 3.0) : 0.0;
        // corrector
        for (int k = 0; k < n; ++k) {
            rl[k] = hl[k] ? sigma * mu - xl[k] * zl[k] - (dxa[k] - rlb[k]) * dzla[k] : 0.0;
            ru[k] = hu[k] ? sigma * mu - xu[k] * zu[k] - (rub[k] - dxa[k]) * dzua[k] : 0.0;
        }
        direction(rl, ru, dx, dy, dzl, dzu);
        if (kkt_expired()) break;
        double ap, ad;
        steps(dx, dzl, dzu, ap, ad);
        // Gondzio's centrality correctors: from the trial point a longer
        // step would reach, pull the complementarity products outside
        // [0.1, 10] sigma mu back to that band; kept while both step
        // lengths grow by at least a tenth of the trial increase
        // Additional centering solves are cheap with a direct factor.
        // With long CG runs spend those solves on the next predictor.
        const int correctors = itr && !tall && k_cg_max > 50 ? 0 : o.correctors;
        for (int kc = 0; kc < correctors && (ap < 1.0 || ad < 1.0); ++kc) {
            const double da = 0.2;
            const double at = std::min(1.0, ap + da), adt = std::min(1.0, ad + da);
            const double tg = sigma * mu, lo = 0.1 * tg, hi = 10.0 * tg;
            for (int k = 0; k < n; ++k) {
                rl[k] = ru[k] = 0.0;
                if (hl[k]) {
                    const double v = (xl[k] + at * (dx[k] - rlb[k])) * (zl[k] + adt * dzl[k]);
                    rl[k] = v < lo ? lo - v : v > hi ? std::max(hi - v, -hi) : 0.0;
                }
                if (hu[k]) {
                    const double v = (xu[k] + at * (rub[k] - dx[k])) * (zu[k] + adt * dzu[k]);
                    ru[k] = v < lo ? lo - v : v > hi ? std::max(hi - v, -hi) : 0.0;
                }
            }
            direction(rl, ru, dxc_, dyc_, dzlc_, dzuc_, false);
            if (itr && secs() >= o.time_limit) break;
            for (int k = 0; k < n; ++k) dxc_[k] += dx[k], dzlc_[k] += dzl[k], dzuc_[k] += dzu[k];
            for (int i = 0; i < m; ++i) dyc_[i] += dy[i];
            double ap2, ad2;
            steps(dxc_, dzlc_, dzuc_, ap2, ad2);
            if (!(std::min(ap2, ad2) >= std::min(ap, ad) + 0.1 * da) || !std::isfinite(ap2) || !std::isfinite(ad2)) break;
            dx.swap(dxc_), dy.swap(dyc_), dzl.swap(dzlc_), dzu.swap(dzuc_);
            ap = ap2, ad = ad2;
            ++res.correctors;
        }
        if (kkt_expired()) break;
        ap = std::min(1.0, 0.995 * ap), ad = std::min(1.0, 0.995 * ad);
        if (log) {
            double mdx = 0, mdi = 0, mdy = 0, mz = 0; int kdx = -1;
            for (int k = 0; k < n; ++k) { if (std::fabs(dx[k]) > mdx) mdx = std::fabs(dx[k]), kdx = k; mdi = std::max(mdi, dinv[k]); mz = std::max(mz, std::max(zl[k], zu[k])); }
            for (int i = 0; i < m; ++i) mdy = std::max(mdy, std::fabs(dy[i]));
            std::fprintf(stderr, "    ap %.3e ad %.3e sigma %.2e bad %d |dx| %.2e (k %d dinv %.2e x %.3e) max dinv %.2e |dy| %.2e max z %.2e\n", ap, ad, sigma, nbad, mdx, kdx, kdx >= 0 ? dinv[kdx] : 0.0, kdx >= 0 ? x[kdx] : 0.0, mdi, mdy, mz);
        }
        collapsed = std::max(ap, ad) < 1e-6 ? collapsed + 1 : 0;
        if (collapsed >= 3 && rel_tiny == 0.0) rel_tiny = 1e-10, res.rel_tiny_on = true;
        // a collapsed step along a direction blown up by replaced tiny
        // pivots is not taken: the iterate stays, the dependent-pivot test
        // goes on for the retry (taking it ruined supportcase19's point)
        if (std::max(ap, ad) < 1e-6 && nbad > 0) {
            double mdx = 0.0;
            for (int k = 0; k < n; ++k) mdx = std::max(mdx, std::fabs(dx[k]) / (1.0 + std::fabs(x[k])));
            if (mdx > 1e12) {
                if (rel_tiny != 0.0) {
                    res.status = IpmResult::kNumerical;
                    break;
                }
                rel_tiny = 1e-10, res.rel_tiny_on = true;
                continue;
            }
        }
        // a non-finite step (near the end, as a gap reaches a few ulps of
        // a bound) leaves the last iterate standing
        bool bad = !std::isfinite(ap) || !std::isfinite(ad);
        for (int k = 0; k < n && !bad; ++k)
            if (!std::isfinite(dx[k]) || !std::isfinite(dzl[k]) || !std::isfinite(dzu[k])) bad = true;
        for (int i = 0; i < m && !bad; ++i)
            if (!std::isfinite(dy[i])) bad = true;
        if (bad) {
            res.status = IpmResult::kNumerical;
            break;
        }
        for (int k = 0; k < n; ++k) {
            x[k] += ap * dx[k];
            zl[k] += ad * dzl[k], zu[k] += ad * dzu[k];
            if (o.slacks) {
                if (hl[k]) xl[k] += ap * (dx[k] - rlb[k]);
                if (hu[k]) xu[k] += ap * (rub[k] - dx[k]);
                if (hl[k] && !(xl[k] > 0)) xl[k] = 1e-14 * (1.0 + std::fabs(l[k]));
                if (hu[k] && !(xu[k] > 0)) xu[k] = 1e-14 * (1.0 + std::fabs(u[k]));
            } else {
                // stay strictly inside: a step of 0.995 can round onto a bound
                if (hl[k] && !(x[k] > l[k])) x[k] = l[k] + 1e-14 * (1.0 + std::fabs(l[k]));
                if (hu[k] && !(x[k] < u[k])) x[k] = u[k] - 1e-14 * (1.0 + std::fabs(u[k]));
                xl[k] = hl[k] ? x[k] - l[k] : 0.0, xu[k] = hu[k] ? u[k] - x[k] : 0.0;
            }
            if (hl[k] && !(zl[k] > 0)) zl[k] = 1e-300;
            if (hu[k] && !(zu[k] > 0)) zu[k] = 1e-300;
        }
        for (int i = 0; i < m; ++i) y[i] += ad * dy[i];
    }
    if (res.status != IpmResult::kOptimal && res.status != IpmResult::kCrossoverReady && best_it >= 0 && best_it < res.iterations) {
        const double gap = std::fabs(res.primal_obj - res.dual_obj) / (1.0 + std::fabs(res.primal_obj));
        if (best_score < 0.5 * std::max({res.pinf, res.dinf, gap})) {
            x.swap(bx), y.swap(by), zl.swap(bzl), zu.swap(bzu), xl.swap(bxl), xu.swap(bxu);
            res.pinf = best_pinf, res.dinf = best_dinf, res.primal_obj = best_pobj, res.dual_obj = best_dobj;
        }
    }
    // ---- out: per model column
    res.x.assign(N, 0.0), res.z.assign(N, 0.0), res.y = y;
    for (int j = 0; j < N; ++j)
        if (M.alive(j) && M.lb(j) == M.ub(j)) res.x[j] = M.lb(j);
    for (int k = 0; k < n; ++k) res.x[act[k]] = x[k], res.z[act[k]] = zl[k] - zu[k];
    res.seconds = secs();
    return res;
}

// A tall run that ended short of both convergence and a point worth a
// crossover gets a second one on the rows' own normal equations, where a
// direct factor of those is within the caps
inline IpmResult ipm_solve(const Model& M, const IpmOptions& o = {}) {
    IpmResult r = ipm_solve_once(M, o);
    if (!r.tall || r.status == IpmResult::kOptimal || r.status == IpmResult::kTimeLimit || r.ready_for_crossover()) return r;
    const double gap = std::fabs(r.primal_obj - r.dual_obj) / (1.0 + std::fabs(r.primal_obj));
    if (r.pinf < 1e-4 && r.dinf < 1e-4 && gap < 1e-5) return r;
    IpmOptions o2 = o;
    o2.tall = 0, o2.iterative = 0, o2.direct_only = o.max_work <= 0.0, o2.defer_cg = false;
    if (o.max_work > 0.0) {
        o2.max_work = o.max_work - r.iterations * r.iter_work;
        if (!(o2.max_work > 0.0)) return r;
    }
    o2.time_limit = o.time_limit - r.seconds;
    if (!(o2.time_limit > 0.0)) return r;
    IpmResult r2 = ipm_solve_once(M, o2);
    const double g2 = std::fabs(r2.primal_obj - r2.dual_obj) / (1.0 + std::fabs(r2.primal_obj));
    const bool better = r2.status == IpmResult::kOptimal ||
                        (r2.residuals_measured && std::max({r2.pinf, r2.dinf, g2}) < std::max({r.pinf, r.dinf, gap}));
    IpmResult& out = better ? r2 : r;
    const IpmResult& other = better ? r : r2;
    out.seconds += other.seconds, out.analyse_seconds += other.analyse_seconds;
    // (the work charged: out.iterations at out.iter_work, and the other's)
    out.analyse_work += other.analyse_work + other.iterations * other.iter_work;
    out.factor_seconds += other.factor_seconds, out.solve_seconds += other.solve_seconds;
    out.tall_retried = true;
    return std::move(out);
}

}  // namespace fedlp
