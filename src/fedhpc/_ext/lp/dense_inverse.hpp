// fedlp: explicit dense basis inverse.
//
// Column generation masters have few rows (tens to a few hundred) and many
// columns, so an explicit B^-1 is affordable and gives what the primal
// simplex needs cheaply:
//   - FTRAN of a sparse column: alpha = sum_k a_k B^-1 e_k, O(m nnz(a));
//   - row r of B^-1 (the pivot row's BTRAN) for free;
//   - the update after a pivot is one rank-1 operation, O(m^2), on
//     contiguous rows (vectorised by the compiler).
// Rounding accumulates in the updates, so the simplex refactorises
// periodically and whenever the pivot element computed by row and by
// column disagree.
//
// The interface (factorize / ftran / row / update) is what a sparse LU with
// Forrest-Tomlin updates would provide, for larger masters.
#pragma once

#include <chrono>
#include <algorithm>
#include <cmath>
#include <vector>

#include "model.hpp"

namespace fedlp {

// y -= f * x over n entries: the inverse update's inner loop. Compiled for
// AVX2 and for the baseline, the right one picked at load time.
__attribute__((target_clones("avx2", "default")))
inline void axpy_sub(double* __restrict y, const double* __restrict x, double f, int n) {
    for (int k = 0; k < n; ++k) y[k] -= f * x[k];
}
__attribute__((target_clones("avx2", "default")))
inline void scale(double* __restrict y, double f, int n) {
    for (int k = 0; k < n; ++k) y[k] *= f;
}

class DenseInverse {
public:
    void reset(int m) {
        m_ = m;
        inv_.assign((size_t)m * m, 0.0);
    }
    int size() const { return m_; }
    using Clock = std::chrono::steady_clock;
    Clock::time_point deadline_ = Clock::time_point::max();   // BasisFactor::set_deadline
    std::vector<std::pair<int, int>> singular_;

    // B^-1 of the basis whose position i holds column head[i]. Gauss-Jordan
    // on [B | I] with partial pivoting; zero multipliers are skipped, so the
    // near-identity bases of a master factor in about O(m^2 nnz). Returns
    // false when B is numerically singular.
    bool factorize(const Model& M, const std::vector<int>& head) {
        const int m = m_;
        singular_.clear();
        std::vector<double> B((size_t)m * m, 0.0);
        for (int i = 0; i < m; ++i) {
            const int j = head[i];
            const int* ix = M.col_idx(j);
            const double* v = M.col_val(j);
            for (int k = 0, n = M.col_nnz(j); k < n; ++k) B[(size_t)ix[k] * m + i] = v[k];
        }
        std::fill(inv_.begin(), inv_.end(), 0.0);
        for (int i = 0; i < m; ++i) inv_[(size_t)i * m + i] = 1.0;
        std::vector<int> nz;
        nz.reserve(m);
        for (int c = 0; c < m; ++c) {
            if (deadline_ != Clock::time_point::max() && (c & 15) == 0 && Clock::now() > deadline_) return false;
            int p = c;
            double best = std::fabs(B[(size_t)c * m + c]);
            for (int r = c + 1; r < m; ++r) {
                const double a = std::fabs(B[(size_t)r * m + c]);
                if (a > best) best = a, p = r;
            }
            if (best < 1e-11) {
                diagnose(M, head);
                return false;
            }
            if (p != c) {
                std::swap_ranges(B.begin() + (size_t)p * m, B.begin() + (size_t)(p + 1) * m,
                                 B.begin() + (size_t)c * m);
                std::swap_ranges(inv_.begin() + (size_t)p * m, inv_.begin() + (size_t)(p + 1) * m,
                                 inv_.begin() + (size_t)c * m);
            }
            double* bc = &B[(size_t)c * m];
            double* ic = &inv_[(size_t)c * m];
            const double inv = 1.0 / bc[c];
            // the pivot row's nonzeros, so the eliminations below touch only them
            nz.clear();
            for (int k = 0; k < m; ++k) {
                bc[k] *= inv, ic[k] *= inv;
                if (bc[k] != 0.0 || ic[k] != 0.0) nz.push_back(k);
            }
            for (int r = 0; r < m; ++r) {
                if (r == c) continue;
                const double f = B[(size_t)r * m + c];
                if (f == 0.0) continue;
                double* br = &B[(size_t)r * m];
                double* ir = &inv_[(size_t)r * m];
                for (int k : nz) br[k] -= f * bc[k], ir[k] -= f * ic[k];
            }
        }
        return true;
    }

    // after a failed factorize: (position, row) pairs, each position's
    // column dependent on the columns before it and each row covered by no
    // pivot (BasisFactor::singular), from a rank-revealing elimination with
    // row pivoting; the basis repair swaps in those rows' logicals. Without
    // it a singular basis of a small LP (m <= dense_max_rows) could not be
    // repaired: the crossover's warm start failed on 31 Netlib LPs
    const std::vector<std::pair<int, int>>& singular() const { return singular_; }

    // out = B^-1 a_j
    void ftran(const Model& M, int j, double* out) const {
        std::fill(out, out + m_, 0.0);
        const int* ix = M.col_idx(j);
        const double* v = M.col_val(j);
        for (int k = 0, n = M.col_nnz(j); k < n; ++k) {
            const int c = ix[k];
            const double a = v[k];
            const double* col = inv_.data() + c;
            for (int i = 0; i < m_; ++i) out[i] += col[(size_t)i * m_] * a;
        }
    }

    void diagnose(const Model& M, const std::vector<int>& head) {
        const int m = m_;
        singular_.clear();
        std::vector<double> B((size_t)m * m, 0.0);
        for (int i = 0; i < m; ++i) {
            const int j = head[i];
            const int* ix = M.col_idx(j);
            const double* v = M.col_val(j);
            for (int k = 0, n = M.col_nnz(j); k < n; ++k) B[(size_t)ix[k] * m + i] += v[k];
        }
        std::vector<int> perm(m);
        for (int i = 0; i < m; ++i) perm[i] = i;
        std::vector<int> sing;
        int slot = 0;
        for (int c = 0; c < m; ++c) {
            int p = -1;
            double best = 1e-11;
            for (int r = slot; r < m; ++r) {
                const double a = std::fabs(B[(size_t)r * m + c]);
                if (a > best) best = a, p = r;
            }
            if (p < 0) {
                sing.push_back(c);
                continue;
            }
            if (p != slot) {
                std::swap_ranges(B.begin() + (size_t)p * m, B.begin() + (size_t)(p + 1) * m, B.begin() + (size_t)slot * m);
                std::swap(perm[p], perm[slot]);
            }
            const double* bs = &B[(size_t)slot * m];
            const double piv = bs[c];
            for (int r = slot + 1; r < m; ++r) {
                const double f = B[(size_t)r * m + c] / piv;
                if (f == 0.0) continue;
                double* br = &B[(size_t)r * m];
                for (int k = c; k < m; ++k) br[k] -= f * bs[k];
            }
            ++slot;
        }
        for (size_t t = 0; t < sing.size() && slot + (int)t < m; ++t) singular_.push_back({sing[t], perm[slot + t]});
    }

    // row r of B^-1 (e_r' B^-1)
    const double* row(int r) const { return inv_.data() + (size_t)r * m_; }

    // After column alpha = B^-1 a_q replaces basis position r.
    void update(int r, const double* alpha) {
        const int m = m_;
        double* br = &inv_[(size_t)r * m];
        scale(br, 1.0 / alpha[r], m);
        // the pivot row of B^-1 is often sparse: then update only its
        // nonzero columns in every other row
        nz_.clear();
        for (int k = 0; k < m; ++k)
            if (br[k] != 0.0) nz_.push_back(k);
        const bool sparse = 4 * nz_.size() < (size_t)m;
        for (int i = 0; i < m; ++i) {
            const double f = alpha[i];
            if (i == r || f == 0.0) continue;
            double* bi = &inv_[(size_t)i * m];
            if (sparse) {
                for (int k : nz_) bi[k] -= f * br[k];
            } else {
                axpy_sub(bi, br, f, m);
            }
        }
    }

private:
    int m_ = 0;
    std::vector<double> inv_;   // row-major
    std::vector<int> nz_;
};

}  // namespace fedlp
