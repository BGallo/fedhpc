// fedlp: basis factor interface, and the sparse product-form factor.
//
// The simplex needs, from a factor of the basis B (position i of B holds
// column head[i]):
//   ftran   x <- B^-1 x          (entering column, primal values)
//   btran   y' <- y' B^-1        (duals, pivot rows)
//   row(r)  e_r' B^-1            (the pivot row's BTRAN)
//   update  after column alpha = B^-1 a_q replaces position r
// factorize() may reorder `head` (a sparse factor pivots each basis column
// on a row of its choosing; position i is then the row its column pivots
// on), so the simplex rebuilds its position maps after every factorization.
//
// SparsePFI is a product-form inverse, B^-1 = E_k ... E_1: each eta E_k is
// the identity except column p_k. It is built by left-looking Gauss-Jordan
// over the basis columns, sparsest first, so the many singleton columns of a
// master (slacks, artificials, null columns) give trivial etas and only a
// small bump fills in. Pivot rows are chosen by threshold partial pivoting
// (|x_i| >= 0.1 max), the sparsest row among those. FTRAN skips every eta
// whose pivot entry is zero (hyper-sparsity), so its cost follows the
// nonzeros actually touched. A pivot appends one eta, O(nnz(alpha)), where
// the explicit inverse's update is O(m^2): the factor for masters past a few
// hundred rows.
#pragma once

#include <chrono>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include <memory>

#include "dense_inverse.hpp"
#include "model.hpp"

namespace fedlp {

// Dense values for indexed arithmetic, with a complete support when the
// factor tracks it. The support belongs to this output across other solves.
struct FtranVector {
    std::vector<double> values;
    std::vector<int> support;
    bool dense = true;

    void resize(size_t size) {
        if (size != values.size()) {
            values.resize(size);
            dense = true;
        }
    }
};

class BasisFactor {
public:
    virtual ~BasisFactor() = default;
    virtual void reset(int m) = 0;
    // false when B is numerically singular
    virtual bool factorize(const Model& M, std::vector<int>& head) = 0;
    // from here on a factorisation still running at t gives up: false, with
    // nothing in singular() (one of irish-electricity's crossover bases took
    // 17 s). Off by default, so budgets stay deterministic
    virtual void set_deadline(std::chrono::steady_clock::time_point) {}
    virtual void ftran(const Model& M, int j, double* out) = 0;   // out = B^-1 a_j
    virtual void ftran_inplace(double* x) = 0;
    // the same, with x's nonzeros known to lie within nz
    virtual void ftran_inplace(double* x, const std::vector<int>& nz) {
        (void)nz;
        ftran_inplace(x);
    }
    // the same, with x zero outside nz (a superset of its support): no O(m) pass
    virtual void ftran_inplace_complete(double* x, const std::vector<int>& nz) { ftran_inplace(x, nz); }
    // Solve from a separate RHS into a sized output buffer and its support.
    virtual void ftran_from(const double* rhs, FtranVector& out, const std::vector<int>& nz, bool complete) {
        std::copy_n(rhs, out.values.size(), out.values.data());
        if (complete) ftran_inplace_complete(out.values.data(), nz);
        else ftran_inplace(out.values.data(), nz);
        const auto* support = inplace_nz();
        out.dense = !support;
        if (support) out.support = *support;
    }
    virtual void btran_inplace(double* y) = 0;
    virtual const double* row(int r) = 0;                          // e_r' B^-1
    // false: the factor could not absorb the update (refactorise)
    virtual bool update(int r, const double* alpha) = 0;
    virtual const char* name() const = 0;
    // the last factorisation's cost in work units (0: unknown)
    virtual double factor_cost() const { return 0.0; }
    // operations counted by the factor itself so far (0: none; the
    // hyper-sparse solves' graph walks, whose size the result's does not tell)
    virtual long long ops() const { return 0; }
    // nonzero positions of the last ftran(M, j, out), when the factor
    // tracks them (else null: the caller scans)
    virtual const std::vector<int>* last_nz() const { return nullptr; }
    // the pattern (a superset) of the last ftran_inplace / row() result,
    // when the factor tracked it (else null)
    virtual const std::vector<int>* inplace_nz() const { return nullptr; }
    virtual const std::vector<int>* row_nz() const { return nullptr; }
    // after a failed factorize: (basis position, row) pairs, each position's
    // column dependent on the others and each row covered by none, so the
    // row's logical can take the position (a basis repair); null if untracked
    virtual const std::vector<std::pair<int, int>>* singular() const { return nullptr; }
    // a stricter LU pivot threshold for the next factorisations (false:
    // none, or at its maximum already) / back to the default
    virtual bool raise_pivot_threshold() { return false; }
    virtual void reset_pivot_threshold() {}
    virtual double pivot_threshold() const { return 0.0; }
    // The factor copied into `slot` (its storage reused where it can be), and
    // a copy taken back: every later solve as on the day it was saved, in
    // O(nonzeros) without elimination. Only what represents B^-1 is copied:
    // work vectors, and the patterns that describe callers' buffers, stay
    // the live factor's. False: not supported, or another size.
    virtual bool save(std::unique_ptr<BasisFactor>& slot) const { return (void)slot, false; }
    virtual bool restore(const BasisFactor& saved) { return (void)saved, false; }
};

// The explicit dense inverse behind the interface.
// Deterministic work accounting (fedlp::Stats::work): every call on the
// factor adds an estimate of the entries it touches, from sizes only (the
// result's nonzeros when the factor reports them, else the basis's nonzeros
// for a dense pass), never from the clock: the same solve counts the same
// work on any machine and under any load. Budgets in work units make fedmip
// reproducible (search, heuristics and cut loops stop at the same point).
class CountingFactor final : public BasisFactor {
public:
    CountingFactor(std::unique_ptr<BasisFactor> f, long long* work) : f_(std::move(f)), w_(work) {}
    void reset(int m) override { m_ = m, basis_nnz_ = m, f_->reset(m); }
    double factor_cost() const override { return f_->factor_cost(); }
    void set_deadline(std::chrono::steady_clock::time_point t) override { f_->set_deadline(t); }
    bool raise_pivot_threshold() override { return f_->raise_pivot_threshold(); }
    void reset_pivot_threshold() override { f_->reset_pivot_threshold(); }
    double pivot_threshold() const override { return f_->pivot_threshold(); }
    bool factorize(const Model& M, std::vector<int>& head) override {
        long long nz = 0;
        for (int j : head) nz += M.col_nnz(j);
        basis_nnz_ = std::max<long long>(nz, m_);
        *w_ += 4 * basis_nnz_ + m_;
        return f_->factorize(M, head);
    }
    void ftran(const Model& M, int j, double* out) override {
        f_->ftran(M, j, out);
        *w_ += M.col_nnz(j) + solve_cost(f_->last_nz());
    }
    void ftran_inplace(double* x) override {
        f_->ftran_inplace(x);
        *w_ += solve_cost(f_->inplace_nz());
    }
    void ftran_inplace_complete(double* x, const std::vector<int>& nz) override {
        f_->ftran_inplace_complete(x, nz);
        *w_ += (long long)nz.size() + solve_cost(f_->inplace_nz());
    }
    void ftran_inplace(double* x, const std::vector<int>& nz) override {
        f_->ftran_inplace(x, nz);
        *w_ += (long long)nz.size() + solve_cost(f_->inplace_nz());
    }
    void ftran_from(const double* rhs, FtranVector& out, const std::vector<int>& nz, bool complete) override {
        f_->ftran_from(rhs, out, nz, complete);
        *w_ += (long long)nz.size() + solve_cost(out.dense ? nullptr : &out.support);
    }
    void btran_inplace(double* y) override {
        f_->btran_inplace(y);
        *w_ += basis_nnz_ + m_;
    }
    const double* row(int r) override {
        const double* p = f_->row(r);
        *w_ += solve_cost(f_->row_nz());
        return p;
    }
    bool update(int r, const double* alpha) override {
        *w_ += m_ / 8 + 16;
        return f_->update(r, alpha);
    }
    const char* name() const override { return f_->name(); }
    const std::vector<int>* last_nz() const override { return f_->last_nz(); }
    const std::vector<int>* inplace_nz() const override { return f_->inplace_nz(); }
    const std::vector<int>* row_nz() const override { return f_->row_nz(); }
    const std::vector<std::pair<int, int>>* singular() const override { return f_->singular(); }
    bool save(std::unique_ptr<BasisFactor>& slot) const override {
        auto* s = dynamic_cast<CountingFactor*>(slot.get());
        if (!s) {
            auto fresh = std::make_unique<CountingFactor>(nullptr, nullptr);
            s = fresh.get();
            slot = std::move(fresh);
        }
        s->m_ = m_, s->basis_nnz_ = basis_nnz_;
        *w_ += basis_nnz_ + m_;
        return f_->save(s->f_);
    }
    bool restore(const BasisFactor& saved) override {
        const auto* s = dynamic_cast<const CountingFactor*>(&saved);
        if (!s || !s->f_ || s->m_ != m_ || !f_->restore(*s->f_)) return false;
        basis_nnz_ = s->basis_nnz_;
        *w_ += basis_nnz_ + m_;
        return true;
    }

private:
    // a hyper-sparse result (a tenth of m or less): its size; else a dense pass
    long long solve_cost(const std::vector<int>* nz) {
        const long long o = f_->ops(), d = o - ops_seen_;
        ops_seen_ = o;
        if (nz && (long long)nz->size() * 10 <= m_) return 16 + 4 * (long long)nz->size() + d;
        return basis_nnz_ + m_ + d;
    }
    long long ops_seen_ = 0;
    std::unique_ptr<BasisFactor> f_;
    long long* w_;
    int m_ = 0;
    long long basis_nnz_ = 0;
};

class DenseFactor final : public BasisFactor {
public:
    void reset(int m) override { inv_.reset(m), m_ = m, tmp_.assign(m, 0.0); }
    bool factorize(const Model& M, std::vector<int>& head) override { return inv_.factorize(M, head); }
    void set_deadline(std::chrono::steady_clock::time_point t) override { inv_.deadline_ = t; }
    void ftran(const Model& M, int j, double* out) override { inv_.ftran(M, j, out); }
    void ftran_inplace(double* x) override {
        multiply_inverse(x, tmp_.data());
        std::copy(tmp_.begin(), tmp_.end(), x);
    }
    void ftran_from(const double* rhs, FtranVector& out, const std::vector<int>&, bool) override {
        multiply_inverse(rhs, out.values.data());
        out.dense = true;
    }

    void btran_inplace(double* y) override {
        std::fill(tmp_.begin(), tmp_.end(), 0.0);
        for (int i = 0; i < m_; ++i) {
            const double c = y[i];
            if (c == 0.0) continue;
            const double* bi = inv_.row(i);
            for (int k = 0; k < m_; ++k) tmp_[k] += c * bi[k];
        }
        std::copy(tmp_.begin(), tmp_.end(), y);
    }
    const double* row(int r) override { return inv_.row(r); }
    bool update(int r, const double* alpha) override {
        inv_.update(r, alpha);
        return true;
    }
    const char* name() const override { return "dense"; }
    const std::vector<std::pair<int, int>>* singular() const override { return &inv_.singular(); }
    bool save(std::unique_ptr<BasisFactor>& slot) const override {
        auto* s = dynamic_cast<DenseFactor*>(slot.get());
        if (!s) {
            auto fresh = std::make_unique<DenseFactor>();
            s = fresh.get();
            slot = std::move(fresh);
        }
        s->inv_ = inv_, s->m_ = m_;
        return true;
    }
    bool restore(const BasisFactor& saved) override {
        const auto* s = dynamic_cast<const DenseFactor*>(&saved);
        if (!s || s->m_ != m_) return false;
        const auto deadline = inv_.deadline_;
        inv_ = s->inv_, inv_.deadline_ = deadline;
        return true;
    }

private:
    void multiply_inverse(const double* rhs, double* out) const {
        // Interleave independent dot products while keeping each row's
        // summation order and the inverse's row-major layout for updates.
        int i = 0;
        for (; i + 3 < m_; i += 4) {
            const double* row0 = inv_.row(i);
            const double* row1 = inv_.row(i + 1);
            const double* row2 = inv_.row(i + 2);
            const double* row3 = inv_.row(i + 3);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int k = 0; k < m_; ++k) {
                const double x = rhs[k];
                s0 += row0[k] * x;
                s1 += row1[k] * x;
                s2 += row2[k] * x;
                s3 += row3[k] * x;
            }
            out[i] = s0;
            out[i + 1] = s1;
            out[i + 2] = s2;
            out[i + 3] = s3;
        }
        for (; i < m_; ++i) {
            const double* bi = inv_.row(i);
            double s = 0.0;
            for (int k = 0; k < m_; ++k) s += bi[k] * rhs[k];
            out[i] = s;
        }
    }

    DenseInverse inv_;
    int m_ = 0;
    std::vector<double> tmp_;
};

class SparsePFI final : public BasisFactor {
public:
    void set_deadline(std::chrono::steady_clock::time_point t) override { deadline_ = t; }
    std::chrono::steady_clock::time_point deadline_ = std::chrono::steady_clock::time_point::max();
    int stop_calls_ = 0;
    void reset(int m) override {
        m_ = m;
        clear();
        work_.assign(m, 0.0);
        rowbuf_.assign(m, 0.0);
    }

    bool factorize(const Model& M, std::vector<int>& head) override {
        const int m = m_;
        clear();
        // static row counts of B, to prefer sparse pivot rows
        std::vector<int> rcount(m, 0);
        for (int i = 0; i < m; ++i) {
            const int j = head[i];
            const int* ix = M.col_idx(j);
            for (int k = 0, n = M.col_nnz(j); k < n; ++k) ++rcount[ix[k]];
        }
        std::vector<int> order(m);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return M.col_nnz(head[a]) < M.col_nnz(head[b]); });
        std::vector<char> taken(m, 0);
        std::vector<int> newhead(m, -1);
        std::vector<double>& x = work_;
        for (int oi : order) {
            if (deadline_ != std::chrono::steady_clock::time_point::max() && (++stop_calls_ & 15) == 0 &&
                std::chrono::steady_clock::now() > deadline_)
                return false;
            const int j = head[oi];
            std::fill(x.begin(), x.end(), 0.0);
            const int* ix = M.col_idx(j);
            const double* v = M.col_val(j);
            for (int k = 0, n = M.col_nnz(j); k < n; ++k) x[ix[k]] = v[k];
            apply_ftran(x.data());
            double mx = 0.0;
            for (int i = 0; i < m; ++i)
                if (!taken[i]) mx = std::max(mx, std::fabs(x[i]));
            if (mx < 1e-11) return false;
            int p = -1;
            for (int i = 0; i < m; ++i) {
                if (taken[i] || std::fabs(x[i]) < 0.1 * mx) continue;
                if (p < 0 || rcount[i] < rcount[p] ||
                    (rcount[i] == rcount[p] && std::fabs(x[i]) > std::fabs(x[p])))
                    p = i;
            }
            push_eta(p, x.data());
            taken[p] = 1;
            newhead[p] = j;
        }
        head = newhead;
        n_factor_ = (int)piv_.size();
        return true;
    }

    void ftran(const Model& M, int j, double* out) override {
        std::fill(out, out + m_, 0.0);
        const int* ix = M.col_idx(j);
        const double* v = M.col_val(j);
        for (int k = 0, n = M.col_nnz(j); k < n; ++k) out[ix[k]] = v[k];
        apply_ftran(out);
    }
    void ftran_inplace(double* x) override { apply_ftran(x); }
    void btran_inplace(double* y) override { apply_btran(y); }
    const double* row(int r) override {
        std::fill(rowbuf_.begin(), rowbuf_.end(), 0.0);
        rowbuf_[r] = 1.0;
        apply_btran(rowbuf_.data());
        return rowbuf_.data();
    }
    bool update(int r, const double* alpha) override {
        push_eta(r, alpha);
        return true;
    }
    const char* name() const override { return "sparse"; }
    size_t etas() const { return piv_.size(); }
    size_t eta_nnz() const { return idx_.size(); }

private:
    int m_ = 0, n_factor_ = 0;
    // etas: pivot row, 1/alpha_p, off-pivot entries -alpha_i/alpha_p
    std::vector<int> piv_, start_, idx_;
    std::vector<double> diag_, val_;
    std::vector<double> work_, rowbuf_;

    void clear() {
        piv_.clear(), diag_.clear(), idx_.clear(), val_.clear();
        start_.assign(1, 0);
    }

    void push_eta(int p, const double* x) {
        const double inv = 1.0 / x[p];
        piv_.push_back(p);
        diag_.push_back(inv);
        for (int i = 0; i < m_; ++i) {
            if (i == p) continue;
            const double a = x[i];
            if (std::fabs(a) > 1e-14) idx_.push_back(i), val_.push_back(-a * inv);
        }
        start_.push_back((int)idx_.size());
    }

    void apply_ftran(double* x) const {
        const int ne = (int)piv_.size();
        for (int k = 0; k < ne; ++k) {
            const int p = piv_[k];
            const double xp = x[p];
            if (xp == 0.0) continue;   // hyper-sparse skip
            x[p] = xp * diag_[k];
            for (int e = start_[k], f = start_[k + 1]; e < f; ++e) x[idx_[e]] += val_[e] * xp;
        }
    }

    void apply_btran(double* y) const {
        for (int k = (int)piv_.size() - 1; k >= 0; --k) {
            const int p = piv_[k];
            double s = y[p] * diag_[k];
            for (int e = start_[k], f = start_[k + 1]; e < f; ++e) s += y[idx_[e]] * val_[e];
            y[p] = s;
        }
    }
};

}  // namespace fedlp
