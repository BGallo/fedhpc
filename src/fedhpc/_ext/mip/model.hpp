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
    // The objective's step: every value it takes at some optimal point of
    // the node is P.offset + a multiple of it (0: none known). Its terms:
    // costs on integer columns, and lattice columns - a continuous column
    // with a cost, in one row only, an inequality that bounds it on the side
    // its cost pushes towards (the other side free), the row's other
    // columns integer: some optimum has it at max(its bound, what the row
    // forces), so its cost term moves in steps of |c| a_k / |a_j| from
    // |c| rhs / |a_j| or |c| bound (an equality row: exactly the row's value).
    // neos-911970: 48 slacks s >= sum a x - 6.5 (a in cents), step 0.01.
    // Also a continuous column in any number of rows when one of them is an
    // equality whose other columns are integral (integer, or in `integral`:
    // integral at every feasible point - primal implied integers, never the
    // dual ones): that row fixes its value at every feasible point (fiball:
    // min z, z = sum +-x over binaries in one of z's six rows, 137.07 -> 138).
    double objective_step(const std::vector<char>* integral = nullptr) const {
        // (value, weight): a term of the objective and the largest magnitude
        // it is multiplied by (1 for a constant). The lattice's error bound
        // below needs both: a value within rounding of a multiple of the
        // step still moves the objective off the lattice by the residual
        // times the column's value
        std::vector<std::pair<double, double>> terms;
        std::vector<int> cnt, row_of, ent_of;
        std::vector<std::vector<int>> eq_ents;   // a costed continuous column's entries in equality rows
        bool counted = false;
        auto mag = [&](int j) { return std::max(std::fabs(lb[j]), std::fabs(ub[j])); };
        auto is_int = [&](int k) { return integer[k] || (integral && (*integral)[k]); };
        for (int j = 0; j < n; ++j) {
            if (c[j] == 0) continue;
            if (integer[j]) {
                terms.push_back({std::fabs(c[j]), mag(j)});
                continue;
            }
            if (!counted) {
                counted = true;
                cnt.assign(n, 0), row_of.assign(n, -1), ent_of.assign(n, -1), eq_ents.assign(n, {});
                for (int i = 0; i < m; ++i) {
                    const bool eqi = row_lo[i] == row_hi[i] && std::isfinite(row_hi[i]);
                    for (int e = rstart[i]; e < rstart[i + 1]; ++e) {
                        const int k = col[e];
                        ++cnt[k], row_of[k] = i, ent_of[k] = e;
                        if (eqi && c[k] != 0 && !integer[k]) eq_ents[k].push_back(e);
                    }
                }
            }
            // a defining equality over integral columns (first that fits)
            int e = -1, i = -1;
            for (int f : eq_ents[j]) {
                const int r = (int)(std::upper_bound(rstart.begin(), rstart.end(), f) - rstart.begin()) - 1;
                bool ok = true;
                for (int g = rstart[r]; g < rstart[r + 1] && ok; ++g)
                    if (g != f && !is_int(col[g])) ok = false;
                if (ok) {
                    e = f, i = r;
                    break;
                }
            }
            if (e < 0) {
                if (cnt[j] != 1) return 0.0;
                e = ent_of[j], i = row_of[j];
            }
            const double aj = val[e], cj = c[j];
            const bool eq = row_lo[i] == row_hi[i] && std::isfinite(row_hi[i]);
            double rhs = 0.0;
            if (eq) {
                rhs = row_hi[i];
            } else {
                // a minimised term (c > 0) needs the row to bound x_j below:
                // a_j < 0 on a <= side, a_j > 0 on a >= side (c < 0: above)
                const bool below = cj > 0;
                const bool le = std::isfinite(row_hi[i]) && !std::isfinite(row_lo[i]);
                const bool ge = std::isfinite(row_lo[i]) && !std::isfinite(row_hi[i]);
                if (le && ((aj < 0) == below)) rhs = row_hi[i];
                else if (ge && ((aj > 0) == below)) rhs = row_lo[i];
                else return 0.0;
                const double bnd = below ? lb[j] : ub[j];
                if (!std::isfinite(bnd)) return 0.0;
                terms.push_back({std::fabs(cj * bnd), 1.0});
            }
            const double r = std::fabs(cj / aj);
            terms.push_back({r * std::fabs(rhs), 1.0});
            for (int f = rstart[i]; f < rstart[i + 1]; ++f) {
                if (f == e) continue;
                if (!is_int(col[f])) return 0.0;
                terms.push_back({r * std::fabs(val[f]), mag(col[f])});
            }
        }
        std::vector<double> cs;
        for (const auto& t : terms)
            if (t.first != 0.0) cs.push_back(t.first);
        if (cs.empty()) return 1.0;
        std::sort(cs.begin(), cs.end());
        cs.erase(std::unique(cs.begin(), cs.end()), cs.end());
        double step = 0.0;
        for (long long s = 1; s <= 1000 && step == 0.0; ++s) {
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
            if (g <= 0) return 0.0;
            step = (double)g / (double)s;
        }
        if (step == 0.0) return 0.0;
        // the lattice is only claimed when its worst-case error over the
        // domain - each term's residual against the nearest multiple of the
        // step times its weight - stays far below the bound rounding's
        // tolerance (1e-6): a cost 3 + 5e-10 on a column up to 1e7 is 5e-3
        // off the lattice, and rounding bounds up to it would pass the optimum
        if (!(lattice_error(terms, step) <= kLatticeTol)) return 0.0;
        return step;
    }
    static constexpr double kLatticeTol = 1e-7;
    static double lattice_error(const std::vector<std::pair<double, double>>& terms, double step) {
        double err = 0.0;
        for (const auto& [v, w] : terms) {
            const double r = std::fabs(v - std::nearbyint(v / step) * step);
            if (r == 0.0) continue;
            if (!std::isfinite(w)) return INFINITY;   // (an unbounded column with any residual)
            err += r * w;
        }
        return err;
    }
    // integer costs on integer columns only: every node bound rounds up
    // (the costs within rounding of integers, their error over the domain
    // bounded as in objective_step)
    bool objective_is_integral() const {
        std::vector<std::pair<double, double>> terms;
        for (int j = 0; j < n; ++j) {
            if (c[j] == 0) continue;
            if (!integer[j] || !(std::fabs(c[j] - std::nearbyint(c[j])) < 1e-9)) return false;
            terms.push_back({c[j], std::max(std::fabs(lb[j]), std::fabs(ub[j]))});
        }
        return lattice_error(terms, 1.0) <= kLatticeTol;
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
    // a candidate solution as the solver and the tree search take it (one
    // copy): integers rounded, every column clipped to its bounds, then
    // feasible within feas_tol / int_tol
    bool candidate(std::vector<double>& y, double feas_tol, double int_tol) const {
        if ((int)y.size() != n) return false;
        for (int j : int_idx) y[j] = std::nearbyint(y[j]);
        for (int j = 0; j < n; ++j) y[j] = std::min(std::max(y[j], lb[j]), ub[j]);
        return feasible(y.data(), feas_tol, int_tol);
    }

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

// The objective's pruning rules, shared by the solver and the tree search
// (one copy: they must agree on bounds and cutoffs). With a lattice (the
// objective takes offset + multiples of step: MipModel::objective_step,
// objective_is_integral) bounds round up to it and the cutoff is the next
// lattice value below the incumbent; otherwise the gap tolerances apply.
struct ObjectiveRules {
    bool lattice = false;
    double step = 1.0, offset = 0.0;
    double gap_abs = 1e-6, gap_rel = 1e-4;
    // the LP value's rounding error grows with its size: an absolute 1e-6
    // took piperout-08's 125055.000007 to a bound of 125056, above the
    // optimum 125055 (no incumbent ever found then)
    static double tol(double v) { return std::max(1e-6, 1e-9 * std::fabs(v)); }
    double round_bound(double v) const {
        if (lattice && std::isfinite(v)) return std::ceil((v - offset - tol(v)) / step) * step + offset;
        return v;
    }
    double gap_tol(double inc) const { return std::max(gap_abs, gap_rel * std::max(1.0, std::fabs(inc))); }
    bool gap_closed(double inc, double bound) const { return std::isfinite(inc) && inc - bound <= gap_tol(inc); }
    double cutoff(double inc) const {
        if (!std::isfinite(inc)) return INFINITY;
        // (an incumbent off the lattice - a lattice column above its least
        // value - rounds up to it first: a better point sits below that)
        return lattice ? round_bound(inc) - step + tol(inc) : inc - gap_tol(inc);
    }
};

}  // namespace fedmip
