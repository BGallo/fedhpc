// The MIP fedmip's components work on: min c'x + offset subject to
// row_lo <= A x <= row_hi, lb <= x <= ub, x_j integer where integer[j]; A
// by rows. The C++ twin of fedhpc.mip.problem.MipProblem (presolved form,
// always a minimisation).
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fedmip {

using Clock = std::chrono::steady_clock;

// A by columns: column j's entries start[j] .. start[j+1], rows ascending
struct Csc {
    std::vector<int> start, row;
    std::vector<double> val;
};

struct MipModel {
    int m = 0, n = 0;
    std::vector<int> rstart, col;     // CSR
    std::vector<double> val;
    std::vector<double> row_lo, row_hi, lb, ub, c;
    std::vector<char> integer;
    double offset = 0.0;
    bool maximize = false;            // only for reporting (values are always minimised)
    std::vector<int> int_idx;         // the integer columns, ascending
    std::string name;

    // the column copy, built on first use (and shared by copies of the
    // model; drop_csc() after changing A)
    const Csc& csc() const {
        if (!csc_) {
            auto C = std::make_shared<Csc>();
            C->start.assign(n + 1, 0);
            for (int j : col) ++C->start[j + 1];
            for (int j = 0; j < n; ++j) C->start[j + 1] += C->start[j];
            C->row.resize(col.size()), C->val.resize(col.size());
            std::vector<int> fill(C->start.begin(), C->start.end() - 1);
            for (int i = 0; i < m; ++i)
                for (int e = rstart[i]; e < rstart[i + 1]; ++e) {
                    const int k = fill[col[e]]++;
                    C->row[k] = i, C->val[k] = val[e];
                }
            csc_ = std::move(C);
        }
        return *csc_;
    }
    void drop_csc() { csc_.reset(); }
    int nnz() const { return (int)col.size(); }
    int row_len(int i) const { return rstart[i + 1] - rstart[i]; }
    bool binary(int j) const { return integer[j] && lb[j] == 0 && ub[j] == 1; }

    // Sort each row's entries by column, summing duplicates and dropping
    // zeros (scipy's canonical CSR, which the Python side always holds).
    void canonicalize() {
        std::vector<std::pair<int, double>> row;
        std::vector<int> rs{0}, cs;
        std::vector<double> vs;
        for (int i = 0; i < m; ++i) {
            row.clear();
            for (int e = rstart[i]; e < rstart[i + 1]; ++e) row.push_back({col[e], val[e]});
            std::stable_sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (size_t k = 0; k < row.size();) {
                size_t u = k;
                double v = 0.0;
                while (u < row.size() && row[u].first == row[k].first) v += row[u++].second;
                if (v != 0.0) cs.push_back(row[k].first), vs.push_back(v);
                k = u;
            }
            rs.push_back((int)cs.size());
        }
        rstart.swap(rs), col.swap(cs), val.swap(vs);
        drop_csc();
    }

    // The step every objective value moves by (HiGHS's objintscale): the
    // nonzero costs all on integer columns and all integral multiples of
    // one value g/s (s <= 1000 the denominator, g the integers' gcd). 0: no
    // such step. n2seq36q's costs are multiples of 200: with a 52200
    // incumbent only 52000 is left to rule out, a step of 1 left every node
    // whose LP bound was above 52000
    double objective_step() const {
        std::vector<double> cs;
        for (int j = 0; j < n; ++j) {
            if (c[j] == 0) continue;
            if (!integer[j]) return 0.0;
            cs.push_back(std::fabs(c[j]));
        }
        if (cs.empty()) return 1.0;
        std::sort(cs.begin(), cs.end());
        cs.erase(std::unique(cs.begin(), cs.end()), cs.end());
        for (long long s = 1; s <= 1000; ++s) {
            bool ok = true;
            for (double v : cs) {
                const double w = (double)s * v;
                if (w > 9e15 || std::fabs(w - std::nearbyint(w)) > 1e-9 * std::max(1.0, w)) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            long long g = 0;
            for (double v : cs) {
                long long a = std::llround((double)s * v), b = g;
                while (b) a %= b, std::swap(a, b);
                g = a;
            }
            return g > 0 ? (double)g / (double)s : 0.0;
        }
        return 0.0;
    }
    // integer costs on integer columns only: every node bound rounds up
    bool objective_is_integral() const {
        for (int j = 0; j < n; ++j) {
            if (c[j] == 0) continue;
            if (!integer[j] || !(std::fabs(c[j] - std::nearbyint(c[j])) < 1e-9)) return false;
        }
        return true;
    }

    void finish() {
        if ((int)rstart.size() != m + 1 || (int)row_lo.size() != m || (int)row_hi.size() != m ||
            (int)lb.size() != n || (int)ub.size() != n || (int)c.size() != n || (int)integer.size() != n ||
            col.size() != val.size() || rstart[m] != (int)col.size())
            throw std::invalid_argument("inconsistent MIP model arrays");
        for (int j : col)
            if (j < 0 || j >= n) throw std::out_of_range("column index");
        for (int i = 0; i < m; ++i)
            if (row_lo[i] > row_hi[i]) throw std::invalid_argument("a row's lower bound exceeds its upper bound");
        int_idx.clear();
        for (int j = 0; j < n; ++j)
            if (integer[j]) int_idx.push_back(j);
        drop_csc();
    }

    double objective(const double* x) const {
        double v = offset;
        for (int j = 0; j < n; ++j) v += c[j] * x[j];
        return v;
    }
    double reported(double v) const { return maximize ? -v : v; }

    // MipProblem.is_feasible: every row and bound violation at most tol
    // relative to 1 + |the bound|, integrality within int_tol; NaN fails
    bool feasible(const double* x, double tol, double int_tol) const {
        for (int j = 0; j < n; ++j) {
            const double v = x[j];
            if (std::isfinite(lb[j]) && !((lb[j] - v) / (1.0 + std::fabs(lb[j])) <= tol)) return false;
            if (std::isfinite(ub[j]) && !((v - ub[j]) / (1.0 + std::fabs(ub[j])) <= tol)) return false;
            if (!(v == v)) return false;
            if (integer[j] && !(std::fabs(v - std::nearbyint(v)) <= int_tol)) return false;
        }
        for (int i = 0; i < m; ++i) {
            double a = 0.0;
            for (int e = rstart[i]; e < rstart[i + 1]; ++e) a += val[e] * x[col[e]];
            if (std::isfinite(row_lo[i]) && !((row_lo[i] - a) / (1.0 + std::fabs(row_lo[i])) <= tol)) return false;
            if (std::isfinite(row_hi[i]) && !((a - row_hi[i]) / (1.0 + std::fabs(row_hi[i])) <= tol)) return false;
        }
        return true;
    }

    // per column: rows forbidding a decrease (down) and an increase (up)
    void locks(std::vector<int>& down, std::vector<int>& up) const {
        down.assign(n, 0), up.assign(n, 0);
        for (int i = 0; i < m; ++i) {
            const bool flo = std::isfinite(row_lo[i]), fhi = std::isfinite(row_hi[i]);
            for (int e = rstart[i]; e < rstart[i + 1]; ++e) {
                const double a = val[e];
                const int j = col[e];
                if ((a > 0 && flo) || (a < 0 && fhi)) ++down[j];
                if ((a > 0 && fhi) || (a < 0 && flo)) ++up[j];
            }
        }
    }

private:
    mutable std::shared_ptr<const Csc> csc_;
};

}  // namespace fedmip
