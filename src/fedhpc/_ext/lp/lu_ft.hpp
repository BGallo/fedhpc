// fedlp: sparse LU basis factor with Forrest-Tomlin updates.
//
// M B = U, M = R_t ... R_1 L_k ... L_1:
//   - L etas: column etas from the factorization, v[i] -= l_i v[p];
//   - R etas: row etas from the Forrest-Tomlin updates, v[p] -= sum mu_j v[p_j];
//   - U: upper triangular in the pivot ("rank") order `ord_`. Its columns are
//     the basis positions; position c pivots on row prow_[c] with diagonal
//     diag_[c]. Off-diagonal entries are kept both by column (ucol_) and by
//     row (urow_).
//
// Factorization is left-looking, over the basis columns sparsest first.
// L^-1 a_c gives the column's entries at rows already pivoted (its U column)
// and the remaining rows. Among those it pivots by threshold partial pivoting
// (at least 0.1 of the largest), the sparsest row first.
//
// A Forrest-Tomlin update replaces position c's U column by the "spike"
// M a_q, kept from the entering column's FTRAN, and moves c to the end of
// the order. The rows pivoted after c are then used to eliminate c's pivot
// row (now last), and the multipliers become one row eta R. Factors stay
// compact: one short row eta per pivot, where the product form adds a full
// column eta. Refactorise after `interval` updates, or when a new diagonal
// is tiny.
//
// FTRAN skips etas and U columns whose pivot entry is zero, and BTRAN works
// in rank order, so both cost what the nonzeros they touch cost.
#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <queue>
#include <vector>

#include "factor.hpp"
#include "model.hpp"

namespace fedlp {

class LuFT final : public BasisFactor {
public:
    void reset(int m) override {
        m_ = m;
        clear();
        spike_.assign(m, 0.0);
        spike_nz_.clear();
        tmp_.assign(m, 0.0);
        ftmp_.assign(m, 0.0);
        rowbuf_.assign(m, 0.0), rowbuf_pat_valid_ = false;
        w_.assign(m, 0.0);
        if (lu_auto_) markowitz_ = false;
        nfac_ = 0, mk_early_ = 0, mk_ban_ = false;
        u_edges_ = 0.0, l_etas_ = 0.0;
    }

    // Automatic choice between the left-looking LU and the Markowitz one
    // (lu_auto). Markowitz pays where it cuts fill: 42 hard root LPs, dano3
    // 2.7x less L+U, trento1 2.5x, neos-1354092 2.2x, qap10 2x and 2x faster
    // there; on dense kernels (k1mushroom, var-smallemery) fill is equal and
    // its factorization 3-11x slower. Every kTrialEvery-th factorization
    // factors both ways and keeps Markowitz only for clearly less fill at
    // a comparable time. A Markowitz factor whose updates are rejected early,
    // kMkEarlyMax times in a row, bans it (splice1k1: 1111 refactorizations
    // in 3000 pivots against 19).
    bool factorize(const Model& M, std::vector<int>& head) override {
        const long long f0 = fops_;
        bool ok;
        if (lu_auto_ && !mk_ban_ && ++nfac_ % kTrialEvery == 2) ok = factorize_trial(M, head);
        else {
            if (lu_auto_ && mk_ban_) markowitz_ = false;
            ok = factorize_(M, head);
        }
        // its cost, from sizes and operation counts (deterministic): the
        // eliminations, the fill written and a few passes over the basis
        long long nz = 0;
        for (int j : head) nz += M.col_nnz(j);
        last_cost_ = (double)(fops_ - f0) + (double)factor_fill() + 4.0 * (double)nz + (double)m_;
        fdense_ = 0;
        return ok;
    }
    double factor_cost() const override { return last_cost_; }
    double last_cost_ = 0.0;
    void set_deadline(std::chrono::steady_clock::time_point t) override { deadline_ = t; }
    std::chrono::steady_clock::time_point deadline_ = std::chrono::steady_clock::time_point::max();
    int stop_calls_ = 0;
    bool expired() {   // (the clock on every 16th call)
        return deadline_ != std::chrono::steady_clock::time_point::max() && (++stop_calls_ & 15) == 0 &&
               std::chrono::steady_clock::now() > deadline_;
    }
    size_t factor_fill() const {
        size_t n = lidx_.size();
        for (auto& c : ucol_) n += c.size();
        return n;
    }
    bool factorize_trial(const Model& M, std::vector<int>& head) {
        // the costs compared are operation counts (elimination updates and
        // the fill written), not times: the choice is then the same on any
        // machine under any load (fedmip's work units need determinism)
        std::vector<int> h = head;
        markowitz_ = true;
        fops_ = 0, fdense_ = 0;
        const bool ok1 = factorize_(M, h) && singular_.empty();
        const size_t f1 = factor_fill();
        // (a Markowitz operation is ~half a left-looking one's time: fitted
        // on the trials' measured times, neos-1354092, trento1, qap10; a
        // dense-finish one a quarter: cod105, 75 M operations, 60 M dense,
        // in 12 ms where the left-looking 52 M take 19 ms)
        const double t1 = 0.5 * (double)fops_ + 0.25 * (double)fdense_ + (double)f1 + m_;
        const bool went_dense = fdense_ > 0;
        fdense_ = 0;
        markowitz_ = false;
        fops_ = 0;
        const bool ok0 = factorize_(M, head);
        const size_t f0 = factor_fill();
        const double t_0 = (double)(fops_ + (long long)f0 + m_);
        if (!ok0 || !singular_.empty() || !ok1) return ok0;
        // Markowitz: clearly sparser and not much slower, or about as
        // sparse and clearly faster (a dense finish: cod105's root LP 4.7 ->
        // 2.3 s, where its 6 % more fill had kept the left-looking LU)
        if (((double)f1 < kMkFill * (double)f0 && t1 < kMkTime * t_0) ||
            (went_dense && (double)f1 < 1.1 * (double)f0 && t1 < 0.7 * t_0)) {
            markowitz_ = true;
            return factorize_(M, head);
        }
        return ok0;
    }
    static constexpr int kTrialEvery = 16, kMkEarlyMax = 3, kMkEarlyUpdates = 12;
    static constexpr double kMkFill = 0.75, kMkTime = 2.0;
    bool lu_auto_ = false, mk_ban_ = false;
    mutable long long fops_ = 0;   // elimination operations (lu_auto's cost measure)
    long long fdense_ = 0;         // the dense finish's (contiguous axpys: a fraction of a sparse one's time)
    int nfac_ = 0, mk_early_ = 0;
    bool factorize_(const Model& M, std::vector<int>& head) {
        const int m = m_;
        clear();
        diag_.assign(m, 0.0);
        prow_.assign(m, -1);
        // cleared, not reassigned: each column keeps its capacity (the
        // reallocations were 6 % of a cut-heavy tree search's cycles)
        ucol_.resize(m), urow_.resize(m);
        for (auto& v : ucol_) v.clear();
        for (auto& v : urow_) v.clear();
        if (markowitz_) {
            eta_of_row_.assign(m, -1);
            singular_.clear();
            if (!factor_markowitz(M, head)) return false;
            return finish_factor(m);
        }
        // the triangular part, then the kernel left-looking: its columns
        // sparsest first, each through the kernel's L etas (the triangular
        // ones never reach a kernel row), pivoting by threshold on the
        // kernel row of fewest entries
        eta_of_row_.assign(m, -1);
        singular_.clear();
        triangular(M, head, mk_umax_);
        std::vector<int>& order = mk_kcols_;
        order.clear();
        for (int c = 0; c < m; ++c)
            if (!tcd_[c]) order.push_back(c);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return t_ccnt_[a] < t_ccnt_[b]; });
        const std::vector<int>& rcount = t_rcnt_;
        std::vector<char>& taken = lk_taken_;
        taken = trd_;   // (trd_ keeps the triangular rows alone)
        std::vector<double>& v = tmp_;
        std::fill(v.begin(), v.end(), 0.0);
        std::vector<int>& nz = lk_nz_;
        std::vector<char>& seen = lk_seen_;
        if ((int)seen.size() != m) seen.assign(m, 0);
        std::vector<int> sing_pos;
        for (int c : order) {
            if (expired()) return false;
            nz.clear();
            for (int e = tb_start_[c]; e < tb_start_[c + 1]; ++e) {
                const int i = tb_idx_[e];
                if (trd_[i]) continue;   // a triangular row: in ucol_ already
                v[i] = tb_val_[e];
                seen[i] = 1, nz.push_back(i);
            }
            apply_L_sparse(v.data(), nz, seen);
            fops_ += 2 * (long long)nz.size();
            double mx = 0.0;
            for (int i : nz)
                if (!taken[i]) mx = std::max(mx, std::fabs(v[i]));
            if (mx < 1e-11) {
                // dependent on the columns before it: note the position, go
                // on, and offer the rows left over for a repair
                for (int i : nz) v[i] = 0.0, seen[i] = 0;
                sing_pos.push_back(c);
                continue;
            }
            int p = -1;
            for (int i : nz) {
                if (taken[i] || std::fabs(v[i]) < mk_tol_ * mx) continue;
                if (p < 0 || rcount[i] < rcount[p] ||
                    (rcount[i] == rcount[p] && std::fabs(v[i]) > std::fabs(v[p])))
                    p = i;
            }
            const double inv = 1.0 / v[p];
            diag_[c] = v[p];
            prow_[c] = p;
            lpiv_.push_back(p);
            eta_of_row_[p] = (int)lpiv_.size() - 1;
            for (int i : nz) {
                const double x = v[i];
                if (std::fabs(x) > 1e-14) {
                    if (taken[i]) ucol_[c].push_back({i, x});          // U column
                    else if (i != p) lidx_.push_back(i), lval_.push_back(x * inv);   // L eta
                }
                v[i] = 0.0, seen[i] = 0;
            }
            lstart_.push_back((int)lidx_.size());
            taken[p] = 1;
            ord_.push_back(c);
        }
        if (!sing_pos.empty()) {
            size_t k = 0;
            for (int r = 0; r < m && k < sing_pos.size(); ++r)
                if (!taken[r]) singular_.push_back({sing_pos[k++], r});
            return false;
        }
        return finish_factor(m);
    }

    // after either factorization: U by rows, the row -> position map, L by rows
    bool finish_factor(int m) {
        // U by rows, packed with room for a few update entries a row
        for (int c = 0; c < m; ++c)
            for (int k = 0; k < (int)ucol_[c].size(); ++k) {
                auto& e = ucol_[c][k];
                auto& row = urow_[e.index];
                e.reverse = (int)row.size();
                row.emplace_back(c, e.value, k);
            }
        build_flat_u();
        rowcol_.assign(m, -1);
        for (int c = 0; c < m; ++c) rowcol_[prow_[c]] = c;
        if ((int)mark_.size() != m) mark_.assign(m, 0);
        // L by rows (the etas each row is an off-diagonal entry of), for
        // the scatter-form L' in a hyper-sparse BTRAN
        lrstart_.assign(m + 1, 0);
        for (int i : lidx_) ++lrstart_[i + 1];
        for (int i = 0; i < m; ++i) lrstart_[i + 1] += lrstart_[i];
        lrk_.resize(lidx_.size()), lrval_.resize(lidx_.size());
        {
            std::vector<int> fill(lrstart_.begin(), lrstart_.end() - 1);
            for (int k = 0, ne = (int)lpiv_.size(); k < ne; ++k)
                for (int e = lstart_[k], f = lstart_[k + 1]; e < f; ++e) {
                    const int at = fill[lidx_[e]]++;
                    lrk_[at] = k, lrval_[at] = lval_[e];
                }
        }
        updates_ = 0;
        return true;
    }

    // The triangular part of B (HiGHS's buildSimple), shared by both LUs:
    // column singletons, then row singletons, of the active matrix, found by
    // counts alone on flat column and row copies of B, in O(nnz). Neither
    // changes another active entry (a column singleton has no L multipliers,
    // a row singleton no Schur update), so the kernel left is B's own
    // submatrix on the rows and columns not done (tcd_/trd_ zero; ccnt_/
    // rcnt_ count its entries). Every U entry at a row done here is already
    // in its column's ucol_. Network and staircase bases are all or nearly
    // all triangular: snp-02-004-104's 56 k rows factorised by the
    // left-looking LU through a heap per column, and by vectors of vectors
    // in the Markowitz one, spent a third of its dual simplex there.
    std::vector<int> tb_start_, tb_idx_, tr_start_, tr_col_, t_ccnt_, t_rcnt_, t_q_, t_pos_;
    std::vector<double> tb_val_, tr_val_;
    std::vector<char> tcd_, trd_;
    std::vector<int> lk_nz_;
    std::vector<char> lk_seen_, lk_taken_;
    int triangular(const Model& M, const std::vector<int>& head, std::vector<double>& umax) {
        const int m = m_;
        tb_start_.assign(m + 1, 0);
        tb_idx_.clear(), tb_val_.clear();
        if ((int)t_pos_.size() != m) t_pos_.assign(m, -1);
        t_rcnt_.assign(m, 0);
        for (int c = 0; c < m; ++c) {
            const int j = head[c];
            const int* ix = M.col_idx(j);
            const double* val = M.col_val(j);
            const int b0 = (int)tb_idx_.size();
            // a column may hold a row twice: entries merged
            for (int k = 0, n = M.col_nnz(j); k < n; ++k) {
                if (val[k] == 0.0) continue;
                const int r = ix[k];
                if (t_pos_[r] >= 0) tb_val_[t_pos_[r]] += val[k];
                else t_pos_[r] = (int)tb_idx_.size(), tb_idx_.push_back(r), tb_val_.push_back(val[k]);
            }
            const int b1 = (int)tb_idx_.size();
            for (int e = b0; e < b1; ++e) t_pos_[tb_idx_[e]] = -1, ++t_rcnt_[tb_idx_[e]];
            tb_start_[c + 1] = b1;
        }
        const int nnz = (int)tb_idx_.size();
        fops_ += 2 * (long long)nnz;
        tr_start_.assign(m + 1, 0);
        for (int i = 0; i < m; ++i) tr_start_[i + 1] = tr_start_[i] + t_rcnt_[i];
        tr_col_.resize(nnz), tr_val_.resize(nnz);
        {
            std::vector<int>& fill = t_pos_;   // (restored to -1 below)
            for (int i = 0; i < m; ++i) fill[i] = tr_start_[i];
            for (int c = 0; c < m; ++c)
                for (int e = tb_start_[c]; e < tb_start_[c + 1]; ++e) {
                    const int at = fill[tb_idx_[e]]++;
                    tr_col_[at] = c, tr_val_[at] = tb_val_[e];
                }
            std::fill(fill.begin(), fill.end(), -1);
        }
        t_ccnt_.resize(m);
        tcd_.assign(m, 0), trd_.assign(m, 0);
        umax.assign(m, 0.0);
        t_q_.clear();
        for (int c = 0; c < m; ++c)
            if ((t_ccnt_[c] = tb_start_[c + 1] - tb_start_[c]) == 1) t_q_.push_back(c);
        for (int i = 0; i < m; ++i)
            if (t_rcnt_[i] == 1) t_q_.push_back(m + i);
        int done = 0;
        auto pivot = [&](int c, int r, double a) {
            diag_[c] = a, prow_[c] = r;
            lpiv_.push_back(r);
            eta_of_row_[r] = (int)lpiv_.size() - 1;
            ord_.push_back(c);
            tcd_[c] = 1, trd_[r] = 1, ++done;
        };
        for (size_t h = 0; h < t_q_.size(); ++h) {
            const int item = t_q_[h];
            if (item < m) {   // column singleton: U entries only
                const int c = item;
                if (tcd_[c] || t_ccnt_[c] != 1) continue;
                int r = -1;
                double a = 0.0;
                for (int e = tb_start_[c]; e < tb_start_[c + 1]; ++e)
                    if (!trd_[tb_idx_[e]]) r = tb_idx_[e], a = tb_val_[e];
                if (r < 0 || std::fabs(a) <= 1e-11 || std::fabs(a) < mk_utol_ * umax[c]) continue;
                pivot(c, r, a);
                lstart_.push_back((int)lidx_.size());
                for (int e = tr_start_[r]; e < tr_start_[r + 1]; ++e) {
                    const int c2 = tr_col_[e];
                    if (tcd_[c2]) continue;
                    const double x = tr_val_[e];
                    ucol_[c2].push_back({r, x}), umax[c2] = std::max(umax[c2], std::fabs(x));
                    if (--t_ccnt_[c2] == 1) t_q_.push_back(c2);
                }
            } else {   // row singleton: the column's other active rows are L multipliers
                const int r = item - m;
                if (trd_[r] || t_rcnt_[r] != 1) continue;
                int c = -1;
                double a = 0.0;
                for (int e = tr_start_[r]; e < tr_start_[r + 1]; ++e)
                    if (!tcd_[tr_col_[e]]) c = tr_col_[e], a = tr_val_[e];
                if (c < 0) continue;
                double mx = 0.0;
                for (int e = tb_start_[c]; e < tb_start_[c + 1]; ++e)
                    if (!trd_[tb_idx_[e]]) mx = std::max(mx, std::fabs(tb_val_[e]));
                if (std::fabs(a) <= 1e-11 || std::fabs(a) < mk_tol_ * mx || std::fabs(a) < mk_utol_ * umax[c]) continue;
                pivot(c, r, a);
                for (int e = tb_start_[c]; e < tb_start_[c + 1]; ++e) {
                    const int i = tb_idx_[e];
                    if (trd_[i]) continue;   // (r itself is done now)
                    const double mu = tb_val_[e] / a;
                    if (std::fabs(mu) > 1e-14) lidx_.push_back(i), lval_.push_back(mu);
                    if (--t_rcnt_[i] == 1) t_q_.push_back(m + i);
                }
                lstart_.push_back((int)lidx_.size());
            }
        }
        fops_ += (long long)t_q_.size();
        return done;
    }

    // Right-looking Markowitz LU of the basis (as HiGHS's HFactor builds):
    // column singletons, then row singletons, then the pivot of least
    // (r - 1)(c - 1) among the shortest columns and rows, at least 0.1 of
    // its column's largest entry; the active submatrix updated by columns.
    // It yields L as column etas in pivot order and U by columns, the forms
    // the left-looking code produced. The left-looking one solved L for
    // every column through a heap: with dense cut rows in the basis that was
    // most of a tree search's time (mc11 with cuts in the tree: 2.6 ms a
    // pivot).
    // Off by default: on cvs16r128-89 and ns1208400 its U columns carry
    // entries large against their diagonals, and the Forrest-Tomlin updates
    // refuse the growth (89 refactorisations, 10x the dual pivots); pivots
    // penalised against the whole column fixed one and not the other
    bool markowitz_ = false;
    double mk_tol_ = 0.1;    // pivot >= mk_tol_ x the active column's largest entry
    double mk_utol_ = 0.01;  // and >= mk_utol_ x the column's largest U entry
    std::vector<double> mk_umax_;
    void set_markowitz(bool on) { markowitz_ = on; }
    // HiGHS's reinvertOnNumericalTrouble: an update refused (growth) or a
    // pivot disagreement within a few updates of a fresh factor means the
    // factor's pivots were too small: the next factorisations pivot by a
    // stricter threshold, 0.1 -> 0.5 (kPivotThresholdChangeFactor 5,
    // kMaxPivotThreshold 0.5). pilot87: 535 refused updates, most within
    // 1-3 updates of a fresh factor
    bool raise_pivot_threshold() override {
        if (mk_tol_ >= kMaxPivotThreshold) return false;
        mk_tol_ = std::min(kMaxPivotThreshold, mk_tol_ * 5.0);
        return true;
    }
    void reset_pivot_threshold() override { mk_tol_ = 0.1; }
    double pivot_threshold() const override { return mk_tol_; }
    void set_l_dfs(bool on) { l_dfs_ = on; }
    void set_dense(double d) { mk_dense_ = d; }
    void set_lu_auto(bool on) { lu_auto_ = on; }
    struct Buckets {   // items 0..n-1 in doubly linked lists by count
        std::vector<int> head, next, prev, cnt;
        void init(int n, int maxc) {
            head.assign(maxc + 2, -1), next.assign(n, -1), prev.assign(n, -1), cnt.assign(n, -1);
        }
        void insert(int i, int c) {
            if (c >= (int)head.size()) head.resize(c + 2, -1);
            cnt[i] = c, prev[i] = -1, next[i] = head[c];
            if (head[c] >= 0) prev[head[c]] = i;
            head[c] = i;
        }
        void remove(int i) {
            const int c = cnt[i];
            if (c < 0) return;
            if (prev[i] >= 0) next[prev[i]] = next[i];
            else head[c] = next[i];
            if (next[i] >= 0) prev[next[i]] = prev[i];
            cnt[i] = -1;
        }
        void move(int i, int c) {
            remove(i);
            insert(i, c);
        }
    };
    std::vector<std::vector<int>> mk_cr_, mk_rc_;   // active: rows by column, columns by row
    std::vector<std::vector<double>> mk_cv_, mk_rv_;
    std::vector<double> mk_cmx_;
    std::vector<int> mk_pos_, mk_kcols_;
    Buckets mk_cb_, mk_rb_;

    // The rest of a Markowitz factorisation by dense LU: the active
    // submatrix (columns not done, rows not done; mk_cr_/mk_cv_ hold its
    // entries) into a column-major array, then partial pivoting column by
    // column (the largest entry of the next column, the active rows kept in
    // front so each update is one contiguous axpy), the L etas and U
    // entries in the sparse factor's own form. A column with nothing above
    // 1e-11 left is dependent (sing_cols, as drop_col).
    double mk_dense_ = 0.3;   // active density that switches to dense (0: never)
    std::vector<double> dn_;
    // false: out of time (set_deadline)
    bool dense_finish(std::vector<char>& col_done, std::vector<char>& row_done, int& done, std::vector<int>& sing_cols,
                      std::vector<double>& umax) {
        auto& cr = mk_cr_;
        auto& cv = mk_cv_;
        const int m = m_;
        std::vector<int> cols, rows, rpos(m, -1);
        for (int c = 0; c < m; ++c)
            if (!col_done[c]) cols.push_back(c);
        for (int r = 0; r < m; ++r)
            if (!row_done[r]) rpos[r] = (int)rows.size(), rows.push_back(r);
        const int kc = (int)cols.size(), kr = (int)rows.size();
        dn_.assign((size_t)kc * kr, 0.0);
        for (int a = 0; a < kc; ++a) {
            double* col = dn_.data() + (size_t)a * kr;
            const int c = cols[a];
            for (size_t t = 0; t < cr[c].size(); ++t) col[rpos[cr[c][t]]] += cv[c][t];
            cr[c].clear(), cv[c].clear();
        }
        // rows[0 .. act) are active; a pivot row swaps to position act-1
        int act = kr;
        auto swap_rows = [&](int p, int q) {
            if (p == q) return;
            std::swap(rows[p], rows[q]);
            for (int a = 0; a < kc; ++a) {
                double* col = dn_.data() + (size_t)a * kr;
                std::swap(col[p], col[q]);
            }
        };
        std::vector<double> mul;
        for (int a = 0; a < kc; ++a) {
            if (expired()) return false;
            const int c = cols[a];
            double* col = dn_.data() + (size_t)a * kr;
            int p = -1;
            double mx = 0.0;
            for (int i = 0; i < act; ++i)
                if (std::fabs(col[i]) > mx) mx = std::fabs(col[i]), p = i;
            fdense_ += act;
            if (p < 0 || mx <= 1e-11) {   // dependent
                col_done[c] = 2, sing_cols.push_back(c);
                continue;
            }
            swap_rows(p, act - 1);
            --act;
            const int pr = rows[act];
            const double piv = col[act];
            lpiv_.push_back(pr);
            eta_of_row_[pr] = (int)lpiv_.size() - 1;
            mul.assign(act, 0.0);
            for (int i = 0; i < act; ++i) {
                const double mu = col[i] / piv;
                mul[i] = mu;
                if (std::fabs(mu) > 1e-14) lidx_.push_back(rows[i]), lval_.push_back(mu);
            }
            lstart_.push_back((int)lidx_.size());
            for (int b = a + 1; b < kc; ++b) {
                double* cb2 = dn_.data() + (size_t)b * kr;
                const double apc = cb2[act];
                if (apc == 0.0) continue;
                const int c2 = cols[b];
                ucol_[c2].push_back({pr, apc}), umax[c2] = std::max(umax[c2], std::fabs(apc));
                const double* mp = mul.data();
                for (int i = 0; i < act; ++i) cb2[i] -= mp[i] * apc;
                cb2[act] = 0.0;
            }
            fdense_ += (long long)act * (kc - a);
            diag_[c] = piv, prow_[c] = pr;
            ord_.push_back(c);
            col_done[c] = 1, row_done[pr] = 1, ++done;
        }
        // rows never pivoted stay not done (the caller's singular handling)
        (void)rows;
        return true;
    }

    bool factor_markowitz(const Model& M, std::vector<int>& head) {
        const int m = m_;
        auto& cr = mk_cr_;
        auto& cv = mk_cv_;
        auto& rc = mk_rc_;
        cr.resize(m), cv.resize(m), rc.resize(m);
        for (int i = 0; i < m; ++i) rc[i].clear();
        if ((int)mk_pos_.size() != m) mk_pos_.assign(m, -1);
        for (int c = 0; c < m; ++c) cr[c].clear(), cv[c].clear();
        // the triangular part, then the kernel (B's own submatrix there)
        // into the active lists
        const int tdone = triangular(M, head, mk_umax_);
        for (int c = 0; c < m; ++c) {
            if (tcd_[c]) continue;
            for (int e = tb_start_[c]; e < tb_start_[c + 1]; ++e) {
                const int r = tb_idx_[e];
                if (trd_[r]) continue;
                cr[c].push_back(r), cv[c].push_back(tb_val_[e]), rc[r].push_back(c);
            }
        }
        Buckets& cb = mk_cb_;
        Buckets& rb = mk_rb_;
        std::vector<char> col_done(tcd_), row_done(trd_);
        std::vector<int>& pos = mk_pos_;
        // each column's largest active entry, cached until an elimination
        // changes the column (recomputing it per candidate of a row search
        // was 75 % of k1mushroom's LP time: dense kernel columns)
        std::vector<double>& cmx = mk_cmx_;
        cmx.assign(m, -1.0);
        auto colmax = [&](int c) {
            if (cmx[c] >= 0.0) return cmx[c];
            double mx = 0.0;
            for (double v : cv[c]) mx = std::max(mx, std::fabs(v));
            return cmx[c] = mx;
        };
        auto value = [&](int r, int c) {
            for (size_t t = 0; t < cr[c].size(); ++t)
                if (cr[c][t] == r) return cv[c][t];
            return 0.0;
        };
        auto erase_int = [](std::vector<int>& v, int key) {
            for (size_t t = 0; t < v.size(); ++t)
                if (v[t] == key) {
                    v[t] = v.back(), v.pop_back();
                    return;
                }
        };
        std::vector<int> lrows;
        std::vector<double> lmul;
        std::vector<int> sing_cols;
        long long act_nz = 0;   // entries of the active submatrix (the kernel's, then updated)
        // a dependent column (empty, or no entry above 1e-11, in the active
        // submatrix) leaves without a pivot, as in the left-looking code: only
        // those are offered to the basis repair
        auto drop_col = [&](int c) {
            act_nz -= (long long)cr[c].size();
            for (int i : cr[c]) {
                erase_int(rc[i], c);
                rb.move(i, (int)rc[i].size());
            }
            cr[c].clear(), cv[c].clear();
            cb.remove(c), col_done[c] = 2;
            sing_cols.push_back(c);
        };
        // Each column's largest entry already moved to U: the threshold on
        // the active part alone let U columns grow to 2.5e4 times their
        // diagonal (neos-933966), and a Forrest-Tomlin update's multipliers
        // are those ratios. A pivot must also be mk_utol_ of it.
        std::vector<double>& umax = mk_umax_;
        bool ucheck = true;   // off for the last resort below
        auto u_ok = [&](double a, int c) { return !ucheck || a >= mk_utol_ * umax[c]; };
        int done = tdone;
        {
            cb.init(m, m), rb.init(m, m);
            for (int c = 0; c < m; ++c)
                if (!col_done[c]) cb.insert(c, (int)cr[c].size()), act_nz += (long long)cr[c].size();
            for (int i = 0; i < m; ++i)
                if (!row_done[i]) rb.insert(i, (int)rc[i].size());
        }
        // the kernel's columns in index order: the fallback search below
        // scans these (kept compact), not all m columns a pivot (snp-02-004-
        // 104: that scan was a tenth of the factorisation's time)
        std::vector<int>& kcols = mk_kcols_;
        kcols.clear();
        for (int c = 0; c < m; ++c)
            if (!col_done[c]) kcols.push_back(c);
        bool stopped = false;
        while (done + (int)sing_cols.size() < m) {
            if (expired()) return false;
            int pc = -1, pr = -1;
            ucheck = true;
            {
                // a dense active submatrix: finished by dense LU (BASICLU's
                // switch). cod105's bases (1024 rows, 39 k nonzeros) filled
                // to 241 k here, 320 M operations of sparse bookkeeping, about
                // 100 ms a factorisation and half of its tree search
                const long long k = m - done - (long long)sing_cols.size();
                if (mk_dense_ > 0 && k >= 32 && (double)act_nz >= mk_dense_ * (double)k * (double)k) {
                    stopped = !dense_finish(col_done, row_done, done, sing_cols, umax);
                    break;
                }
            }
            if (cb.head.size() > 0 && cb.head[0] >= 0) {
                drop_col(cb.head[0]);
                continue;
            }
            if (cb.head.size() > 1 && cb.head[1] >= 0) {
                int dead = -1;
                for (int c = cb.head[1]; c >= 0; c = cb.next[c]) {
                    const double a = std::fabs(cv[c][0]);
                    if (a <= 1e-11) { dead = c; break; }
                    if (u_ok(a, c)) { pc = c, pr = cr[c][0]; break; }
                }
                if (dead >= 0) {
                    drop_col(dead);
                    continue;
                }
            }
            if (pc < 0 && rb.head.size() > 1 && rb.head[1] >= 0) {
                for (int r = rb.head[1]; r >= 0 && pc < 0; r = rb.next[r]) {
                    const int c = rc[r][0];
                    const double a = std::fabs(value(r, c));
                    if (a >= mk_tol_ * colmax(c) && a > 1e-11 && u_ok(a, c)) pc = c, pr = r;
                }
            }
            if (pc < 0) {   // Markowitz search
                double best = INFINITY;
                const int maxc = (int)std::max(cb.head.size(), rb.head.size());
                for (int k = 2; k < maxc; ++k) {
                    if (k < (int)cb.head.size()) {
                        int seen = 0;
                        for (int c = cb.head[k]; c >= 0 && seen < 4; c = cb.next[c], ++seen) {
                            fops_ += 2 * (long long)cr[c].size();
                            const double mx = colmax(c);
                            for (size_t t = 0; t < cr[c].size(); ++t) {
                                const double a = std::fabs(cv[c][t]);
                                if (a < mk_tol_ * mx || a <= 1e-11 || !u_ok(a, c)) continue;
                                const double mk = (double)(k - 1) * (double)(rc[cr[c][t]].size() - 1);
                                if (mk < best) best = mk, pc = c, pr = cr[c][t];
                            }
                        }
                        if (pc >= 0 && best <= (double)(k - 1) * (k - 1)) break;
                    }
                    if (k < (int)rb.head.size()) {
                        int seen = 0;
                        for (int r = rb.head[k]; r >= 0 && seen < 4; r = rb.next[r], ++seen)
                            for (int c : rc[r]) {
                                fops_ += 2 + (long long)cr[c].size();   // value(r, c) scans the column
                                const double a = std::fabs(value(r, c));
                                if (a < mk_tol_ * colmax(c) || a <= 1e-11 || !u_ok(a, c)) continue;
                                const double mk = (double)(k - 1) * (double)(cr[c].size() - 1);
                                if (mk < best) best = mk, pc = c, pr = r;
                            }
                        if (pc >= 0 && best <= (double)(k - 1) * k) break;
                    }
                }
            }
            // the limited search found nothing: every active column, then
            // without the U check
            for (int pass = 0; pass < 2 && pc < 0; ++pass) {
                ucheck = pass == 0;
                double best = INFINITY;
                std::vector<int> dead;
                {
                    size_t w = 0;
                    for (int c : kcols)
                        if (!col_done[c]) kcols[w++] = c;
                    kcols.resize(w);
                }
                for (int c : kcols) {
                    const double mx = colmax(c);
                    if (mx <= 1e-11) {
                        dead.push_back(c);
                        continue;
                    }
                    for (size_t t = 0; t < cr[c].size(); ++t) {
                        const double a = std::fabs(cv[c][t]);
                        if (a < mk_tol_ * mx || a <= 1e-11 || !u_ok(a, c)) continue;
                        const double mk = (double)(cr[c].size() - 1) * (double)(rc[cr[c][t]].size() - 1);
                        if (mk < best) best = mk, pc = c, pr = cr[c][t];
                    }
                }
                for (int c : dead) drop_col(c);
            }
            if (pc < 0) break;
            // eliminate: pivot (pr, pc)
            double piv = 0.0;
            lrows.clear(), lmul.clear();
            for (size_t t = 0; t < cr[pc].size(); ++t)
                if (cr[pc][t] == pr) piv = cv[pc][t];
            for (size_t t = 0; t < cr[pc].size(); ++t) {
                const int i = cr[pc][t];
                if (i == pr) continue;
                lrows.push_back(i), lmul.push_back(cv[pc][t] / piv);
            }
            lpiv_.push_back(pr);
            eta_of_row_[pr] = (int)lpiv_.size() - 1;
            for (size_t t = 0; t < lrows.size(); ++t)
                if (std::fabs(lmul[t]) > 1e-14) lidx_.push_back(lrows[t]), lval_.push_back(lmul[t]);
            lstart_.push_back((int)lidx_.size());
            // the pivot column leaves its rows
            for (int i : lrows) {
                erase_int(rc[i], pc);
                rb.move(i, (int)rc[i].size());
            }
            col_done[pc] = 1, cb.remove(pc);
            act_nz -= (long long)cr[pc].size();
            cr[pc].clear(), cv[pc].clear();
            // the pivot row: U entries, and the update of its columns
            for (int c2 : rc[pr]) {
                if (c2 == pc) continue;
                std::vector<int>& R = cr[c2];
                std::vector<double>& V = cv[c2];
                for (size_t t = 0; t < R.size(); ++t) pos[R[t]] = (int)t;
                fops_ += 2 * (long long)R.size() + (long long)lrows.size();
                double apc = 0.0;
                if (pos[pr] < 0) {   // not in this column (cannot happen with merged entries)
                    for (int i : R) pos[i] = -1;
                    continue;
                }
                {
                    const int t = pos[pr];
                    apc = V[t];
                    // remove row pr from column c2
                    const int last = (int)R.size() - 1;
                    pos[R[last]] = t, R[t] = R[last], V[t] = V[last];
                    R.pop_back(), V.pop_back();
                    pos[pr] = -1;
                    --act_nz;
                }
                if (apc != 0.0) ucol_[c2].push_back({pr, apc}), umax[c2] = std::max(umax[c2], std::fabs(apc));
                for (size_t t = 0; t < lrows.size(); ++t) {
                    const int i = lrows[t];
                    const double d = -lmul[t] * apc;
                    if (d == 0.0) continue;
                    if (pos[i] >= 0) {
                        V[pos[i]] += d;
                    } else {
                        pos[i] = (int)R.size();
                        R.push_back(i), V.push_back(d);
                        ++act_nz;
                        rc[i].push_back(c2);
                        rb.move(i, (int)rc[i].size());
                    }
                }
                for (int i : R) pos[i] = -1;
                cmx[c2] = -1.0;
                cb.move(c2, (int)R.size());
            }
            row_done[pr] = 1, rb.remove(pr);
            rc[pr].clear();
            diag_[pc] = piv, prow_[pc] = pr;
            ord_.push_back(pc);
            ++done;
        }
        if (stopped) return false;
        if (done < m) {
            std::vector<int> pcs = sing_cols, rows;
            for (int c = 0; c < m; ++c)
                if (!col_done[c]) pcs.push_back(c);
            for (int r = 0; r < m; ++r)
                if (!row_done[r]) rows.push_back(r);
            for (size_t k = 0; k < pcs.size() && k < rows.size(); ++k) singular_.push_back({pcs[k], rows[k]});
            return false;
        }
        return true;
    }

    void ftran(const Model& M, int j, double* out) override {
        std::vector<double>& v = spike_;
        for (int i : spike_nz_) v[i] = 0.0;   // the last spike's entries: v is zero elsewhere
        const int* ix = M.col_idx(j);
        const double* val = M.col_val(j);
        // Build the saved spike and the triangular solve's input together.
        // The scratch vector is zero between solves.
        auto& pattern = spike_nz_;
        pattern.clear();
        if ((int)seenf_.size() != m_) seenf_.assign(m_, 0);
        spike_sorted_ = l_col_dense_ >= kHyperDensity || !l_sparse_ok();
        if (spike_sorted_) {
            // the spike (L and R applied) has been dense: plain passes, then
            // its pattern by one scan (the heap of the sparse L solve paid
            // per entry it reached: with dense cut rows in the basis it was
            // 37 % of a tree search's cycles, mc11)
            for (int k = 0, n = M.col_nnz(j); k < n; ++k) v[ix[k]] = val[k];
            apply_L(v.data());
            apply_R(v.data());
            for (int i = 0; i < m_; ++i)
                if (v[i] != 0.0) pattern.push_back(i), ftmp_[i] = v[i];
        } else {
            for (int k = 0, n = M.col_nnz(j); k < n; ++k) {
                v[ix[k]] = val[k];
                if (!seenf_[ix[k]]) seenf_[ix[k]] = 1, pattern.push_back(ix[k]);
            }
            apply_L_sparse(v.data(), pattern, seenf_);
            apply_R_pattern(v.data(), pattern, seenf_);
            for (int i : pattern) seenf_[i] = 0, ftmp_[i] = v[i];
        }
        l_col_dense_ = 0.9 * l_col_dense_ + 0.1 * (double)pattern.size() / m_;
        if (hyper() && (int)pattern.size() * kSparseU < m_ && col_dense_ < kHyperDensity && u_sparse_ok()) {
            // the same buffer as the last call, untouched since (the simplex's
            // alpha): zero outside the last result's pattern, cleared by it
            // instead of an O(m) fill (snp-02-004-104, 78 k rows: 8 % of the dual)
            if (out == last_out_ && last_out_m_ == m_) {
                for (int i : out_nz_) out[i] = 0.0;
            } else {
                std::fill(out, out + m_, 0.0);
            }
            out_nz_.clear();
            solve_U_sparse(ftmp_.data(), out, pattern, out_nz_, true);
        } else {
            out_nz_.clear();
            solve_U<true>(ftmp_.data(), out, &out_nz_);
        }
        last_out_ = out, last_out_m_ = m_;
        col_dense_ = 0.9 * col_dense_ + 0.1 * (double)out_nz_.size() / m_;
        have_spike_ = true;
    }
    void ftran_inplace(double* x) override {
        nzf_.clear();
        for (int i = 0; i < m_; ++i)
            if (x[i] != 0.0) nzf_.push_back(i);
        // the pattern is x's whole support here (a caller's nz may leave tiny
        // entries out, see the overload below): the U solve can take x by it
        pattern_complete_ = true;
        ftran_pattern(x);
        pattern_complete_ = false;
    }
    // x's nonzeros are within nz (DSE's rho, the flips' rows): no scan
    void ftran_inplace(double* x, const std::vector<int>& nz) override {
        nzf_.assign(nz.begin(), nz.end());
        ftran_pattern(x);
    }
    void ftran_inplace_complete(double* x, const std::vector<int>& nz) override {
        nzf_.assign(nz.begin(), nz.end());
        pattern_complete_ = true;
        ftran_pattern(x);
        pattern_complete_ = false;
    }
    void ftran_from(const double* rhs, FtranVector& out, const std::vector<int>& nz, bool complete) override {
        double* x = out.values.data();
        inplace_valid_ = false;
        if (!sparse_ftran(nz.size())) {
            // L and R mutate the RHS. Seed their scratch directly and give
            // U a separate destination, avoiding a copy of the LR result.
            std::copy_n(rhs, m_, tmp_.data());
            apply_dense_LR(tmp_.data());
            solve_U(tmp_.data(), x);
            out.dense = true;
            return;
        }

        nzf_.assign(nz.begin(), nz.end());
        if ((int)seenf_.size() != m_) seenf_.assign(m_, 0);
        double* work = complete ? ftmp_.data() : tmp_.data();
        if (complete) {
            for (int i : nzf_) work[i] = rhs[i], seenf_[i] = 1;
        } else {
            // An approximate pattern can omit tiny RHS entries.
            std::copy_n(rhs, m_, work);
            for (int i : nzf_) seenf_[i] = 1;
        }
        apply_sparse_LR(work);
        const bool sparse_upper = sparse_inplace_upper();
        if (sparse_upper) {
            if (out.dense) {
                std::fill_n(x, m_, 0.0);
            } else {
                for (int i : out.support) x[i] = 0.0;
            }
        }
        // Reuse the caller's index storage directly. No copy from the factor's
        // in-place result, which is also used by intervening bound flips.
        out.support.clear();
        if (sparse_upper) {
            solve_U_sparse(work, x, nzf_, out.support, complete);
        } else if (complete) {
            solve_U<true>(work, x, &out.support);
        } else {
            solve_U(work, x, &out.support);
        }
        note_inplace_density(out.support.size());
        out.dense = false;
    }
    // a sparse right-hand side takes only the L etas it reaches and the U
    // columns it reaches; nzf_ holds x's pattern on entry
    void ftran_pattern(double* x) {
        if ((int)seenf_.size() != m_) seenf_.assign(m_, 0);
        if (sparse_ftran(nzf_.size())) {
            for (int i : nzf_) seenf_[i] = 1;
            apply_sparse_LR(x);
            inplace_nz_.clear();
            if (pattern_complete_) {
                // x is zero outside nzf_ (after L and R too): its entries move to
                // ftmp_ (all zero between calls, the U solves clear what they read)
                // (a pattern may list a row twice - the flips' fnz_ when a sum
                // cancelled to 0 - and the second visit must not overwrite)
                for (int i : nzf_)
                    if (x[i] != 0.0) ftmp_[i] = x[i], x[i] = 0.0;
                if (sparse_inplace_upper())
                    solve_U_sparse(ftmp_.data(), x, nzf_, inplace_nz_, true);
                else
                    solve_U<true>(ftmp_.data(), x, &inplace_nz_);
            } else {
                std::copy(x, x + m_, tmp_.begin());
                if (sparse_inplace_upper()) {
                    std::fill(x, x + m_, 0.0);
                    solve_U_sparse(tmp_.data(), x, nzf_, inplace_nz_);
                } else {
                    solve_U(tmp_.data(), x, &inplace_nz_);
                }
            }
            note_inplace_density(inplace_nz_.size());
            inplace_valid_ = true;
            return;
        }
        apply_dense_LR(x);
        std::copy(x, x + m_, tmp_.begin());
        solve_U(tmp_.data(), x);
        inplace_valid_ = false;
    }
private:
    bool sparse_ftran(size_t count) const {
        return hyper() && count * kSparse < (size_t)m_ && l_inplace_dense_ < kHyperDensity && l_sparse_ok();
    }
    bool sparse_inplace_upper() const {
        return nzf_.size() * kSparseU < (size_t)m_ && inplace_dense_ < kHyperDensity && u_sparse_ok();
    }
    void apply_sparse_LR(double* x) {
        apply_L_sparse(x, nzf_, seenf_);
        apply_R_pattern(x, nzf_, seenf_);
        for (int i : nzf_) seenf_[i] = 0;
        l_inplace_dense_ = 0.9 * l_inplace_dense_ + 0.1 * (double)nzf_.size() / m_;
    }
    void apply_dense_LR(double* x) {
        apply_L(x);
        apply_R(x);
        if (hyper()) {   // the spike's density, for the next call's choice
            int c = 0;
            for (int i = 0; i < m_; ++i) c += x[i] != 0.0;
            l_inplace_dense_ = 0.9 * l_inplace_dense_ + 0.1 * (double)c / m_;
        }
    }
    void note_inplace_density(size_t count) {
        inplace_dense_ = 0.9 * inplace_dense_ + 0.1 * (double)count / m_;
    }
public:
    void btran_inplace(double* y) override {
        // y is indexed by position: z' U = y', then z' M
        // row-oriented: once z at c's pivot row is known, take its share off
        // the later columns (urow_), skipping zeros
        // bz_ is all zero between calls: the hyper-sparse path hands its
        // pattern over and clears it, the others clear it whole
        std::vector<double>& z = bz_;
        if ((int)z.size() != m_) z.assign(m_, 0.0);
        if ((int)seenf_.size() != m_) seenf_.assign(m_, 0);
        if (hyper() && !startb_given_) {
            startb_.clear();
            for (int c = 0; c < m_; ++c)
                if (y[c] != 0.0) startb_.push_back(c);
        }
        // In U transpose, fill only reaches later ranks. For a unit RHS
        // the maintained rank includes all column moves since factorization.
        const int first = startb_given_ ? pos_ord_[startb_.front()] : 0;
        startb_given_ = false;
        row_valid_ = false;
        if (hyper() && (int)startb_.size() * 10 < m_) {
            // hyper-sparse: U' over the reach of y's columns, then R' and
            // L' over the rows reached
            reach(startb_, true, topo_);
            nzb_.clear();
            for (int c : topo_) {
                const double zc = y[c] / diag_[c];
                y[c] = 0.0;
                if (zc == 0.0) continue;
                const int p = prow_[c];
                z[p] = zc;
                nzb_.push_back(p), seenf_[p] = 1;
                for (auto [c2, slot, x] : urow_[p]) y[c2] -= x * zc;
            }
            apply_Rt_pattern(z.data(), nzb_, seenf_);
            if ((int)nzb_.size() * 10 < m_ && lt_dense_ < 0.1) {
                apply_Lt_sparse(z.data());   // appends the pivot rows it reaches
                for (int i : nzb_) seenf_[i] = 0;
                row_valid_ = true;
                note_lt_density((double)nzb_.size() / m_);
            } else {
                for (int i : nzb_) seenf_[i] = 0;
                apply_Lt(z.data());
                note_lt_density(z.data());
            }
            if (row_valid_) {
                // y is all zero after U' (each reached position was cleared):
                // z's pattern is the whole result
                for (int i : nzb_) y[i] = z[i], z[i] = 0.0;
            } else {
                std::copy(z.begin(), z.end(), y);
                std::fill(z.begin(), z.end(), 0.0);
            }
            return;
        }
        for (int k = first; k < (int)ord_.size(); ++k) {
            const int c = ord_[k];
            if (c < 0 || y[c] == 0.0) continue;
            const double zc = y[c] / diag_[c];
            z[prow_[c]] = zc;
            if (zc == 0.0) continue;
            for (auto [c2, slot, x] : urow_[prow_[c]]) y[c2] -= x * zc;
        }
        apply_Rt(z.data());
        nzb_.clear();
        if (!hyper()) {
            apply_Lt(z.data());
            std::copy(z.begin(), z.end(), y);
            std::fill(z.begin(), z.end(), 0.0);
            return;
        }
        for (int i = 0; i < m_; ++i)
            if (z[i] != 0.0) nzb_.push_back(i);
        if ((int)nzb_.size() * 10 < m_ && lt_dense_ < 0.1) {
            for (int i : nzb_) seenf_[i] = 1;
            apply_Lt_sparse(z.data());
            for (int i : nzb_) seenf_[i] = 0;
            row_valid_ = true;
            note_lt_density((double)nzb_.size() / m_);
        } else {
            apply_Lt(z.data());
            note_lt_density(z.data());
        }
        std::copy(z.begin(), z.end(), y);
        std::fill(z.begin(), z.end(), 0.0);
    }

    // Predicted density of BTRAN's result (HiGHS's density-driven switch):
    // the scatter-form L' with its heap pays per entry reached, so once the
    // results run dense (AF_N50_M2_R4: rho 44 % of the rows, the heap 6.7 %
    // of the solve) the plain pass over the etas is cheaper. An exponential
    // average of the observed densities; the dense pass measures its result
    // too, so the prediction follows the LP back to sparsity.
    double lt_dense_ = 0.0;
    void note_lt_density(double d) { lt_dense_ = 0.8 * lt_dense_ + 0.2 * d; }
    void note_lt_density(const double* z) {
        int c = 0;
        for (int i = 0; i < m_; ++i) c += z[i] != 0.0;
        note_lt_density((double)c / m_);
    }

    // L' in scatter form over the etas reached: popped in decreasing eta
    // order, a pivot row's value is final (its contributors are rows
    // pivoted later), and it is pushed into the etas it is an entry of
    void apply_Lt_sparse(double* z) {
        if (l_dfs_) {
            apply_Lt_dfs(z);
            return;
        }
        std::vector<int>& heap = lheap_;   // a max-heap of eta indices
        heap.clear();
        if ((int)seenf_.size() != m_) seenf_.assign(m_, 0);
        // each eta enters the heap once (lmark_; an eta reached from many
        // rows was pushed once per entry, 11 % of uccase12's dual in heap ops)
        if (lmark_.size() < lpiv_.size()) lmark_.assign(lpiv_.size(), 0);
        for (int i : nzb_) {
            const int k = eta_of_row_[i];
            if (k >= 0 && !lmark_[k]) lmark_[k] = 1, heap.push_back(k);
        }
        std::make_heap(heap.begin(), heap.end());
        lpopped_.clear();
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end());
            const int k = heap.back();
            heap.pop_back();
            lpopped_.push_back(k);
            const int p = lpiv_[k];
            const double zp = z[p];
            if (!seenf_[p]) seenf_[p] = 1, nzb_.push_back(p);
            if (zp == 0.0) continue;
            for (int e = lrstart_[p], f = lrstart_[p + 1]; e < f; ++e) {
                const int k2 = lrk_[e];
                z[lpiv_[k2]] -= lrval_[e] * zp;
                if (!lmark_[k2]) lmark_[k2] = 1, heap.push_back(k2), std::push_heap(heap.begin(), heap.end());
            }
        }
        for (int k : lpopped_) lmark_[k] = 0;
    }
    const double* row(int r) override {
        // the previous row's pattern zeroed, when known (not O(m) per pivot)
        if (rowbuf_pat_valid_) {
            for (int i : rowbuf_pat_) rowbuf_[i] = 0.0;
        } else {
            std::fill(rowbuf_.begin(), rowbuf_.end(), 0.0);
        }
        rowbuf_[r] = 1.0;
        startb_.assign(1, r), startb_given_ = true;   // e_r: no scan
        btran_inplace(rowbuf_.data());
        rowbuf_pat_valid_ = row_valid_;
        if (row_valid_) rowbuf_pat_.assign(nzb_.begin(), nzb_.end());
        return rowbuf_.data();
    }

    // Forrest-Tomlin: position r takes the column whose spike the last
    // ftran(M, j, out) kept. Returns false when the new diagonal is tiny
    // (the caller refactorises).
    bool update(int r, const double* alpha) override {
        if (!have_spike_) return false;
        have_spike_ = false;
        const int c = r, pk = prow_[c];
        // det(B_new) = alpha_r det(B): the new diagonal must be alpha_r times
        // the old one, which checks the update's accuracy
        const double expected = alpha[r] * diag_[c];
        // 1. drop c's old U column
        for (const auto& e : ucol_[c]) erase_entry(urow_[e.index], e.reverse, ucol_);
        ucol_[c].clear();
        // 2. gather pivot row pk (now last) into w, by position
        std::vector<int>& wnz = wnz_;
        wnz.clear();
        for (auto [c2, slot, x] : urow_[pk]) {
            w_[c2] = x;
            wnz.push_back(c2);
            erase_entry(ucol_[c2], slot, urow_);
            // Mirror the same swap-pop in the flat factor. Its other
            // entries retain their slots until the next factorization.
            const int rank = pos_ord_[c2];
            if (rank < fu_m_) {
                auto& col = fu_cols_[fu_m_ - 1 - rank];
                const int last = --col.end, dest = col.begin + slot;
                fu_row_[dest] = fu_row_[last];
                fu_val_[dest] = fu_val_[last];
            }
        }
        urow_[pk].clear();
        // 3. the spike becomes column c: its entry at pk joins w, the rest U
        // the spike is zero outside its pattern: walk that, in row order
        // (the order the U entries are appended in, so solves sum as before)
        if (!spike_sorted_) std::sort(spike_nz_.begin(), spike_nz_.end());
        for (int p : spike_nz_) {
            const double x = spike_[p];
            if (std::fabs(x) <= 1e-14) continue;
            if (p == pk) {
                w_[c] += x;
                wnz.push_back(c);
            } else {
                const int slot = (int)ucol_[c].size();
                ucol_[c].emplace_back(p, x, (int)urow_[p].size());
                urow_[p].emplace_back(c, x, slot);
            }
        }
        // 4. move c to the end of the order: its old slot becomes a tombstone
        // (-1; the dense loops skip it), its position is the new last one.
        // An erase and a find were O(m) a pivot (uccase12, 88 k rows: the
        // memmove and the scan of step 5 were a fifth of the dual's time)
        const int k = pos_ord_[c];
        if (k < fu_m_) fu_cols_[fu_m_ - 1 - k].column = -1;
        ord_[k] = -1;
        ord_.push_back(c);
        pos_ord_[c] = (int)ord_.size() - 1;
        // Fill always lands at a later rank. A bit per pending rank
        // coalesces duplicate entries on cancellation and reinsertion.
        // For very tall bases a heap avoids scanning empty words.
        double mu_max = 0.0;
        auto eliminate = [&](int i, auto&& enqueue) {
            const int cj = ord_[i];
            const double x = w_[cj];
            if (x == 0.0) return;
            w_[cj] = 0.0;
            const int pj = prow_[cj];
            const double mu = x / diag_[cj];
            for (auto [c2, slot, y] : urow_[pj]) {
                if (w_[c2] == 0.0) {
                    wnz.push_back(c2);
                    if (c2 != c) enqueue(pos_ord_[c2]);
                }
                w_[c2] -= mu * y;
            }
            ridx_.push_back(pj), rval_.push_back(mu);
            mu_max = std::max(mu_max, std::fabs(mu));
        };
        if (ord_.size() <= RankQueue::capacity) {
            RankQueue pending;
            for (int c2 : wnz)
                if (c2 != c && w_[c2] != 0.0) pending.push(pos_ord_[c2]);
            while (pending.words)
                eliminate(pending.pop(), [&](int pos) { pending.push(pos); });
        } else {
            auto& heap = uheap_;
            heap.clear();
            for (int c2 : wnz)
                if (c2 != c && w_[c2] != 0.0) heap.push_back(pos_ord_[c2]);
            std::make_heap(heap.begin(), heap.end(), std::greater<int>());
            while (!heap.empty()) {
                std::pop_heap(heap.begin(), heap.end(), std::greater<int>());
                const int pos = heap.back();
                heap.pop_back();
                eliminate(pos, [&](int p) {
                    heap.push_back(p);
                    std::push_heap(heap.begin(), heap.end(), std::greater<int>());
                });
            }
        }
        // Empty transformations are identities. Keep counting the basis
        // update below, but omit it from both forward and transpose scans.
        if (rstart_.back() != (int)ridx_.size()) {
            rtarget_.push_back(pk);
            rstart_.push_back((int)ridx_.size());
        }
        const double d = w_[c];
        for (int c2 : wnz) w_[c2] = 0.0;
        w_[c] = 0.0;
        ++updates_;
        // the new diagonal: HiGHS takes pivot x alpha_r (exact by the
        // determinant identity) where this elimination accumulates d. Under
        // the Markowitz LU the accumulated one drifted: neos-933966 120 k ->
        // 23 k pivots. On the left-looking LU it only reshuffles paths
        // (42 hard root LPs: 23 vs 25 solved, map10 53 -> 18 s, puriri 1.3 -> 21 s)
        diag_[c] = markowitz_ ? expected : d;
        if (!(std::fabs(d) > 1e-11)) return false;
        // no pivoting is possible in a Forrest-Tomlin elimination: large
        // multipliers mean growth, so refactorise instead of carrying it
        const bool ok = mu_max <= kMaxGrowth && std::fabs(d - expected) <= 1e-9 * (1.0 + std::fabs(expected));
        if (lu_auto_ && markowitz_) {
            if (!ok && updates_ < kMkEarlyUpdates) {
                if (++mk_early_ >= kMkEarlyMax) mk_ban_ = true;
            } else if (updates_ >= kMkEarlyUpdates) {
                mk_early_ = 0;
            }
        }
        return ok;
    }
    const char* name() const override { return "lu"; }
    const std::vector<int>* last_nz() const override { return &out_nz_; }
    const std::vector<std::pair<int, int>>* singular() const override { return &singular_; }
    const std::vector<int>* inplace_nz() const override { return inplace_valid_ ? &inplace_nz_ : nullptr; }
    const std::vector<int>* row_nz() const override { return row_valid_ ? &nzb_ : nullptr; }
    bool save(std::unique_ptr<BasisFactor>& slot) const override {
        auto* s = dynamic_cast<LuFT*>(slot.get());
        if (!s) {
            auto fresh = std::make_unique<LuFT>();
            s = fresh.get();
            slot = std::move(fresh);
        }
        s->m_ = m_;
        s->copy_factor(*this);
        return true;
    }
    bool restore(const BasisFactor& saved) override {
        const auto* s = dynamic_cast<const LuFT*>(&saved);
        if (!s || s->m_ != m_) return false;
        copy_factor(*s);
        have_spike_ = false;   // the live spike belongs to the factor left behind
        return true;
    }
    int updates() const { return updates_; }

private:
    // Two levels of bits give constant-time insert and extract-min.
    // Only initialize a word when its first rank is enqueued.
    struct RankQueue {
        static constexpr size_t capacity = 64 * 64;
        uint64_t words = 0, bits[64];
        void push(int i) {
            const int w = i >> 6;
            const uint64_t mask = uint64_t(1) << w;
            if (!(words & mask)) bits[w] = 0;
            words |= mask;
            bits[w] |= uint64_t(1) << (i & 63);
        }
        int pop() {
            const int w = __builtin_ctzll(words);
            const int i = __builtin_ctzll(bits[w]);
            bits[w] &= bits[w] - 1;
            if (!bits[w]) words &= words - 1;
            return w * 64 + i;
        }
    };
    // L, R and U in every form the solves read, and the density averages
    // that choose between them (so the solves take the same paths). Not the
    // work vectors, nor last_out_ / out_nz_ and the other patterns: they
    // describe the buffers this object's own last solves wrote.
    void copy_factor(const LuFT& o) {
        updates_ = o.updates_, markowitz_ = o.markowitz_, last_cost_ = o.last_cost_;
        lpiv_ = o.lpiv_, lstart_ = o.lstart_, lidx_ = o.lidx_, lval_ = o.lval_;
        lrstart_ = o.lrstart_, lrk_ = o.lrk_, lrval_ = o.lrval_, eta_of_row_ = o.eta_of_row_;
        rtarget_ = o.rtarget_, rstart_ = o.rstart_, ridx_ = o.ridx_, rval_ = o.rval_;
        diag_ = o.diag_, prow_ = o.prow_, rowcol_ = o.rowcol_, ord_ = o.ord_, pos_ord_ = o.pos_ord_;
        ucol_ = o.ucol_, urow_ = o.urow_;
        fu_m_ = o.fu_m_, fu_cols_ = o.fu_cols_, fu_row_ = o.fu_row_, fu_val_ = o.fu_val_;
        col_dense_ = o.col_dense_, inplace_dense_ = o.inplace_dense_, l_col_dense_ = o.l_col_dense_;
        l_inplace_dense_ = o.l_inplace_dense_, lt_dense_ = o.lt_dense_, l_etas_ = o.l_etas_, u_edges_ = o.u_edges_;
        if ((int)mark_.size() != m_) mark_.assign(m_, 0);
    }
    static constexpr double kMaxGrowth = 1e4;
    static constexpr double kMaxPivotThreshold = 0.5;
    int m_ = 0, updates_ = 0;
    bool have_spike_ = false, spike_sorted_ = false;
    std::vector<int> lpiv_, lstart_, lidx_;
    std::vector<double> lval_;
    std::vector<int> rtarget_, rstart_, ridx_;
    std::vector<double> rval_;
    std::vector<double> diag_;
    std::vector<int> prow_, ord_;   // ord_: U's column order; -1 where update() moved one out
    std::vector<int> pos_ord_, uheap_;   // column ranks and update scratch
    bool pattern_complete_ = false;
    const double* last_out_ = nullptr;   // ftran()'s last output buffer: zero outside out_nz_
    int last_out_m_ = -1;   // ftran_pattern's nzf_ is x's whole support
    // The reverse slot occupies the padding between a 32-bit index
    // and the double. Row and column deletions can both swap-pop in O(1).
    struct Entry {
        int index, reverse;
        double value;
        Entry(int i, double v, int r = -1) : index(i), reverse(r), value(v) {}
    };
    using Lines = std::vector<std::vector<Entry>>;
    Lines ucol_, urow_;
    std::vector<int> ur_cnt_;
    std::vector<double> spike_, tmp_, rowbuf_, w_, bz_;
    std::vector<int> rowbuf_pat_;
    bool rowbuf_pat_valid_ = false;
    std::vector<char> lmark_;      // apply_Lt_sparse's etas in its heap (all zero between calls)
    std::vector<int> lpopped_;
    std::vector<double> ftmp_;     // ftran(M, j)'s U work vector, all zero between calls
    std::vector<int> spike_nz_;    // spike_'s pattern (zero outside it)
    std::vector<int> eta_of_row_, nzf_;   // L eta pivoting on each row; ftran's pattern
    std::vector<int> out_nz_;             // last ftran(M, j, out)'s nonzero positions
    std::vector<char> seenf_;
    std::vector<int> lrstart_, lrk_, nzb_;   // L by rows; btran's pattern
    std::vector<int> rowcol_, startf_, startb_, topo_, inplace_nz_;
    std::vector<std::pair<int, int>> stk_;
    std::vector<char> mark_;
    mutable std::vector<int> lheap_;
    // the sparse L solves in a depth-first topological order (reverse
    // postorder over the etas they reach; Gilbert & Peierls, as reach()
    // does for U) instead of a heap of eta indices: no log factor, no heap
    // operations (snp-02-004-104's root LP: heaps 11 % of the dual)
    bool l_dfs_ = false;
    mutable std::vector<char> ldmark_;
    mutable std::vector<std::pair<int, int>> ldstk_;
    mutable std::vector<int> ldtopo_;
    // L: eta k -> the etas of the rows it writes that pivot after it
    void apply_L_dfs(double* v, std::vector<int>& nz, std::vector<char>& seen) const {
        if (ldmark_.size() < lpiv_.size()) ldmark_.assign(lpiv_.size(), 0);
        std::vector<int>& topo = ldtopo_;
        topo.clear();
        const size_t n0 = nz.size();
        for (size_t t = 0; t < n0; ++t) {
            const int s0 = eta_of_row_[nz[t]];
            if (s0 < 0 || ldmark_[s0]) continue;
            ldmark_[s0] = 1;
            ldstk_.push_back({s0, lstart_[s0]});
            while (!ldstk_.empty()) {
                const int k = ldstk_.back().first;
                int& e = ldstk_.back().second;
                int nxt = -1;
                for (const int f = lstart_[k + 1]; e < f;) {
                    const int k2 = eta_of_row_[lidx_[e++]];
                    if (k2 > k && !ldmark_[k2]) {
                        nxt = k2;
                        break;
                    }
                }
                if (nxt >= 0) {
                    ldmark_[nxt] = 1;
                    ldstk_.push_back({nxt, lstart_[nxt]});
                } else {
                    topo.push_back(k);
                    ldstk_.pop_back();
                }
            }
        }
        for (int t = (int)topo.size() - 1; t >= 0; --t) {
            const int k = topo[t];
            ldmark_[k] = 0;
            const double vp = v[lpiv_[k]];
            if (vp == 0.0) continue;
            fops_ += lstart_[k + 1] - lstart_[k];
            for (int e = lstart_[k], f = lstart_[k + 1]; e < f; ++e) {
                const int i = lidx_[e];
                v[i] -= lval_[e] * vp;
                if (!seen[i]) seen[i] = 1, nz.push_back(i);
            }
        }
        fops_ += 4 * (long long)topo.size();
    }
    // L': eta k (row p = lpiv_[k] final) -> the etas its row p is an entry of
    void apply_Lt_dfs(double* z) {
        if ((int)seenf_.size() != m_) seenf_.assign(m_, 0);
        if (ldmark_.size() < lpiv_.size()) ldmark_.assign(lpiv_.size(), 0);
        std::vector<int>& topo = ldtopo_;
        topo.clear();
        const size_t n0 = nzb_.size();
        for (size_t t = 0; t < n0; ++t) {
            const int s0 = eta_of_row_[nzb_[t]];
            if (s0 < 0 || ldmark_[s0]) continue;
            ldmark_[s0] = 1;
            ldstk_.push_back({s0, lrstart_[lpiv_[s0]]});
            while (!ldstk_.empty()) {
                const int k = ldstk_.back().first;
                int& e = ldstk_.back().second;
                int nxt = -1;
                for (const int f = lrstart_[lpiv_[k] + 1]; e < f;) {
                    const int k2 = lrk_[e++];
                    if (!ldmark_[k2]) {
                        nxt = k2;
                        break;
                    }
                }
                if (nxt >= 0) {
                    ldmark_[nxt] = 1;
                    ldstk_.push_back({nxt, lrstart_[lpiv_[nxt]]});
                } else {
                    topo.push_back(k);
                    ldstk_.pop_back();
                }
            }
        }
        for (int t = (int)topo.size() - 1; t >= 0; --t) {
            const int k = topo[t];
            ldmark_[k] = 0;
            const int p = lpiv_[k];
            const double zp = z[p];
            if (!seenf_[p]) seenf_[p] = 1, nzb_.push_back(p);
            if (zp == 0.0) continue;
            for (int e = lrstart_[p], f = lrstart_[p + 1]; e < f; ++e) z[lpiv_[lrk_[e]]] -= lrval_[e] * zp;
        }
    }
    std::vector<std::pair<int, int>> singular_;   // (basis position, free row) of the last failed factorize
    std::vector<int> wnz_;
    bool inplace_valid_ = false, row_valid_ = false, startb_given_ = false;
    // sparse paths below these densities (1/k of m): L and R by pattern,
    // U by its reach (DFS) - which pays off to about a quarter of m
    static constexpr int kSparse = 4, kSparseU = 4;
    // Predicted result density of FTRAN's U solve, per kind (the entering
    // column; in-place solves: DSE's tau, flips), as HiGHS predicts it: the
    // reach DFS costs several times the plain loop per column it visits, so
    // it runs only while recent results stayed under kHyperDensity of m. A
    // sparse right-hand side can fill in: on ex10 (m 70 k) rho is 0.5 %
    // dense and tau 23 %, and the DFS took two thirds of the root LP.
    static constexpr double kHyperDensity = 0.10;
    double col_dense_ = 0.0, inplace_dense_ = 0.0;
    double l_col_dense_ = 0.0, l_inplace_dense_ = 0.0;   // the same for the spike after L and R
    // below this many rows the dense loops win (the reach DFS, heaps and
    // pattern upkeep cost more than they skip): masters of a few hundred
    // rows keep the plain solves, and their pivot paths
    static constexpr int kSparseMinRows = 1000;
    bool hyper() const { return m_ >= kSparseMinRows; }
    std::vector<double> lrval_;

    // L applied to a sparse v whose pattern is nz (seen marks it): only the
    // etas of the touched pivot rows, in eta order (a fill row is always
    // pivoted later than the eta that fills it, so a min-heap keeps order).
    void apply_L_sparse(double* v, std::vector<int>& nz, std::vector<char>& seen) const {
        if (l_dfs_) {
            apply_L_dfs(v, nz, seen);
            return;
        }
        // a min-heap of eta indices in a reused buffer (no allocation)
        std::vector<int>& heap = lheap_;
        heap.clear();
        auto push = [&](int k) { heap.push_back(k), std::push_heap(heap.begin(), heap.end(), std::greater<int>()); };
        for (int i : nz)
            if (eta_of_row_[i] >= 0) heap.push_back(eta_of_row_[i]);
        std::make_heap(heap.begin(), heap.end(), std::greater<int>());
        int last = -1;
        long long popped = 0;
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), std::greater<int>());
            const int k = heap.back();
            heap.pop_back();
            if (k == last) continue;
            last = k;
            ++popped;
            const double vp = v[lpiv_[k]];
            fops_ += 8;   // the heap
            if (vp == 0.0) continue;
            fops_ += lstart_[k + 1] - lstart_[k];
            for (int e = lstart_[k], f = lstart_[k + 1]; e < f; ++e) {
                const int i = lidx_[e];
                v[i] -= lval_[e] * vp;
                if (!seen[i]) {
                    seen[i] = 1, nz.push_back(i);
                    if (eta_of_row_[i] > k) push(eta_of_row_[i]);
                }
            }
        }
        note_l_etas(popped);
    }
    // the L etas a solve uses (running mean): the heap pays ~16x a plain
    // pass's cost an eta, so the sparse solve only while they stay under
    // 1/16 of the etas (datt256's crossover: apply_L_sparse 24 %)
    mutable double l_etas_ = 0.0;
    void note_l_etas(long long k) const { l_etas_ = 0.9 * l_etas_ + 0.1 * (double)k; }
    bool l_sparse_ok() const { return 16.0 * l_etas_ < (double)lpiv_.size(); }

    void clear() {
        lpiv_.clear(), lidx_.clear(), lval_.clear(), lstart_.assign(1, 0);
        rtarget_.clear(), ridx_.clear(), rval_.clear(), rstart_.assign(1, 0);
        ord_.clear();
        have_spike_ = false;
    }
    static void erase_entry(std::vector<Entry>& line, int slot, Lines& opposite) {
        if (slot != (int)line.size() - 1) {
            auto& moved = line[slot] = line.back();
            opposite[moved.index][moved.reverse].reverse = slot;
        }
        line.pop_back();
    }

    void apply_L(double* v) const {
        long long used = 0;
        for (size_t k = 0; k < lpiv_.size(); ++k) {
            const double vp = v[lpiv_[k]];
            if (vp == 0.0) continue;
            ++used;
            for (int e = lstart_[k], f = lstart_[k + 1]; e < f; ++e) v[lidx_[e]] -= lval_[e] * vp;
        }
        note_l_etas(used);
    }
    void apply_Lt(double* z) const {
        for (int k = (int)lpiv_.size() - 1; k >= 0; --k) {
            double s = 0.0;
            for (int e = lstart_[k], f = lstart_[k + 1]; e < f; ++e) s += lval_[e] * z[lidx_[e]];
            z[lpiv_[k]] -= s;
        }
    }
    void apply_R(double* v) const {
        for (size_t k = 0; k < rtarget_.size(); ++k) {
            double s = 0.0;
            for (int e = rstart_[k], f = rstart_[k + 1]; e < f; ++e) s += rval_[e] * v[ridx_[e]];
            v[rtarget_[k]] -= s;
        }
    }
    void apply_Rt(double* z) const {
        for (int k = (int)rtarget_.size() - 1; k >= 0; --k) {
            const double zt = z[rtarget_[k]];
            if (zt == 0.0) continue;
            for (int e = rstart_[k], f = rstart_[k + 1]; e < f; ++e) z[ridx_[e]] -= rval_[e] * zt;
        }
    }
    // R applied with v's pattern kept (seen marks it). Every eta is visited:
    // a row index of the etas, popped from a heap so only those reading a
    // nonzero were applied, doubled R's share of pos_congestion's dual (2 ->
    // 4.6 % of the time) - at most dual_refactor_interval short etas.
    void apply_R_pattern(double* v, std::vector<int>& nz, std::vector<char>& seen) const {
        for (size_t k = 0; k < rtarget_.size(); ++k) {
            double s = 0.0;
            for (int e = rstart_[k], f = rstart_[k + 1]; e < f; ++e) s += rval_[e] * v[ridx_[e]];
            if (s == 0.0) continue;
            const int t = rtarget_[k];
            v[t] -= s;
            if (!seen[t]) seen[t] = 1, nz.push_back(t);
        }
    }
    void apply_Rt_pattern(double* z, std::vector<int>& nz, std::vector<char>& seen) const {
        for (int k = (int)rtarget_.size() - 1; k >= 0; --k) {
            const double zt = z[rtarget_[k]];
            if (zt == 0.0) continue;
            for (int e = rstart_[k], f = rstart_[k + 1]; e < f; ++e) {
                const int i = ridx_[e];
                z[i] -= rval_[e] * zt;
                if (!seen[i]) seen[i] = 1, nz.push_back(i);
            }
        }
    }
    // The columns of U reachable from start, each before every column it
    // updates (reverse DFS postorder; Gilbert & Peierls 1988). FTRAN's
    // graph: c -> the columns pivoting on c's U rows; BTRAN's: c -> the
    // columns in c's pivot row.
    void reach(const std::vector<int>& start, bool transposed, std::vector<int>& topo) {
        topo.clear();
        long long edges = 0;
        for (int s0 : start) {
            if (mark_[s0]) continue;
            mark_[s0] = 1;
            stk_.push_back({s0, 0});
            while (!stk_.empty()) {
                const int c = stk_.back().first;
                int& e = stk_.back().second;
                const auto& E = transposed ? urow_[prow_[c]] : ucol_[c];
                int nxt = -1;
                while (e < (int)E.size()) {
                    const int t = transposed ? E[e].index : rowcol_[E[e].index];
                    ++e, ++edges;
                    if (!mark_[t]) {
                        nxt = t;
                        break;
                    }
                }
                if (nxt >= 0) {
                    mark_[nxt] = 1;
                    stk_.push_back({nxt, 0});
                } else {
                    topo.push_back(c);
                    stk_.pop_back();
                }
            }
        }
        for (int c : topo) mark_[c] = 0;
        std::reverse(topo.begin(), topo.end());
        ops_ += 2 * edges + 2 * (long long)topo.size();   // the DFS, then the solve over the same edges
    }
    long long ops() const override { return ops_; }
    // the U solves' entries per call (a running mean over both kinds of
    // solve): the hyper-sparse one walks them by a DFS through per-column
    // heap blocks, ~4x the flat pass's cost an entry, so it is taken only
    // while they stay under m/4. woodlands09's crossover (195 k rows,
    // results 3.4 % dense, 66 k entries a solve): the DFS was 47 % of
    // the push and 1.45x its pivot rate went to the flat pass
    mutable double u_edges_ = 0.0;
    void note_u_edges(long long ne) const { u_edges_ = 0.9 * u_edges_ + 0.1 * (double)ne; }
    bool u_sparse_ok() const { return 4.0 * u_edges_ < (double)m_; }
    long long ops_ = 0;   // the hyper-sparse U solves' edges (CountingFactor's work)
    // U x = v over the reach of v's rows (rows); x zero on entry
    // clear_rows: zero each pivot row of v once read, leaving v all zero
    // (every row v can hold or receive is a pivot row of the reach)
    void solve_U_sparse(double* v, double* x, const std::vector<int>& rows, std::vector<int>& nz,
                        bool clear_rows = false) {
        startf_.clear();
        for (int p : rows)
            if (v[p] != 0.0) startf_.push_back(rowcol_[p]);
        const long long ops0 = ops_;
        reach(startf_, false, topo_);
        note_u_edges((ops_ - ops0 - 2 * (long long)topo_.size()) / 2);
        for (int c : topo_) {
            const double xc = v[prow_[c]] / diag_[c];
            if (clear_rows) v[prow_[c]] = 0.0;
            if (xc == 0.0) continue;
            x[c] = xc;
            nz.push_back(c);
            for (auto [p, slot, u] : ucol_[c]) v[p] -= u * xc;
        }
    }

    // Pack the original U columns in solve order (descending rank).
    // A single stream supplies the pivot and span. Row IDs and doubles
    // stay separate to avoid padding each coefficient to 16 bytes.
    struct SolveColumn {
        int column, pivot, begin, end;
        double diagonal;
    };
    int fu_m_ = 0;
    std::vector<SolveColumn> fu_cols_;
    std::vector<int> fu_row_;
    std::vector<double> fu_val_;
    void build_flat_u() {
        fu_m_ = (int)ord_.size();
        pos_ord_.resize(m_);
        fu_cols_.resize(fu_m_ + 1);
        size_t nnz = 0;
        for (int c : ord_)
            if (c >= 0) nnz += ucol_[c].size();
        fu_row_.resize(nnz), fu_val_.resize(nnz);
        int e = 0;
        for (int i = 0; i < fu_m_; ++i) {
            const int k = fu_m_ - 1 - i, c = ord_[k];
            auto& col = fu_cols_[i];
            col = {c, 0, e, e, 1.0};
            if (c < 0) continue;
            pos_ord_[c] = k;
            col.pivot = prow_[c];
            col.diagonal = diag_[c];
            for (auto [q, slot, u] : ucol_[c]) fu_row_[e] = q, fu_val_[e] = u, ++e;
            col.end = e;
        }
        fu_cols_[fu_m_].begin = e;  // sentinel for the original span length
    }
    // Keep the original rank lengths for the density predictor so that
    // shortening the active spans does not change sparse solve selection.
    template<bool clear_rows = false>
    void solve_U(double* v, double* x, std::vector<int>* nz = nullptr) const {
        long long ne = 0;
        for (int i = (int)ord_.size() - 1; i >= fu_m_; --i) {   // columns the updates appended
            const int c = ord_[i];
            if (c < 0) continue;
            const int p = prow_[c];
            const double vp = v[p];
            if (vp == 0.0) {
                x[c] = 0.0;
                continue;
            }
            const double xc = vp / diag_[c];
            if (clear_rows) v[p] = 0.0;
            x[c] = xc;
            if (nz) nz->push_back(c);
            ne += (long long)ucol_[c].size();
            for (auto [q, slot, u] : ucol_[c]) v[q] -= u * xc;
        }
        const SolveColumn* cols = fu_cols_.data();
        const int* fr = fu_row_.data();
        const double* fv = fu_val_.data();
        for (int k = 0; k < fu_m_; ++k) {
            const auto& col = cols[k];
            const int c = col.column, p = col.pivot;
            if (c < 0) continue;   // replaced by an update
            const double vp = v[p];
            if (vp == 0.0) {
                x[c] = 0.0;
                continue;
            }
            const double xc = vp / col.diagonal;
            if (clear_rows) v[p] = 0.0;
            x[c] = xc;
            if (nz) nz->push_back(c);
            ne += cols[k + 1].begin - col.begin;
            for (int e = col.begin, f = col.end; e < f; ++e) v[fr[e]] -= fv[e] * xc;
        }
        note_u_edges(ne);
    }
};

}  // namespace fedlp
