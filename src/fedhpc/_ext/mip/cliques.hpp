// Clique table: conflicts between binary literals and what they give, the
// C++ side of fedhpc.mip.cliques (the reference; its notes give the
// sources). A literal is 2 j (x_j) or 2 j + 1 (1 - x_j); a clique is a set
// of literals at most one of which is 1 in a feasible point. Cliques come
// from row sides (the longest prefix, by coefficient, whose last two
// literals conflict) and from probing (x_j = v forcing x_k = w); they give
// clique cuts (greedy heavy cliques of the conflict graph at the LP point,
// extended by zero-weight literals) and propagator rows (the cliques that
// are not rows already).
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <set>
#include <vector>

#include "cuts.hpp"
#include "model.hpp"
#include "propagate.hpp"

namespace fedmip {

class CliqueTable {
public:
    explicit CliqueTable(int n = 0) : n_(n), lit_(2 * (size_t)n) {}

    // a clique of distinct columns (duplicates merged, at least two)
    void add(std::vector<int> lits, bool is_row = false) {
        std::sort(lits.begin(), lits.end());
        lits.erase(std::unique(lits.begin(), lits.end()), lits.end());
        if (lits.size() < 2) return;
        for (size_t k = 1; k < lits.size(); ++k)
            if (lits[k] / 2 == lits[k - 1] / 2) return;   // x_j and 1 - x_j: not a clique of columns
        const int id = (int)cliques_.size();
        for (int l : lits) lit_[l].push_back(id);
        if (first_seen_.size() < lit_.size()) first_seen_.assign(lit_.size(), -1);
        for (int l : lits)
            if (first_seen_[l] < 0) first_seen_[l] = (int)order_.size(), order_.push_back(l);
        cliques_.push_back(std::move(lits));
        from_row_.push_back(is_row);
    }
    int size() const { return (int)cliques_.size(); }
    int n() const { return n_; }
    const std::vector<int>& clique(int k) const { return cliques_[k]; }
    bool from_row(int k) const { return from_row_[k]; }
    const std::vector<int>& lit_cliques(int l) const { return lit_[l]; }
    // literals in order of first appearance (cliques.lit_cliques' keys)
    const std::vector<int>& literals() const { return order_; }

    // the literals sharing a clique with l (sorted)
    void neighbours(int l, std::vector<int>& out) const {
        out.clear();
        for (int k : lit_[l])
            for (int u : cliques_[k])
                if (u != l) out.push_back(u);
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    }

private:
    int n_;
    std::vector<std::vector<int>> cliques_;
    std::vector<char> from_row_;
    std::vector<std::vector<int>> lit_;
    std::vector<int> first_seen_, order_;
};

inline double literal_value(const double* x, int l) { return l & 1 ? 1.0 - x[l >> 1] : x[l >> 1]; }

// cliques.row_cliques: from every row side over binaries (other columns at
// their least contribution); returns how many
inline int row_cliques(const MipModel& P, const double* lb, const double* ub, CliqueTable& t,
                       int max_row_len = 5000) {
    std::vector<char> binary(P.n);
    for (int j = 0; j < P.n; ++j) binary[j] = P.integer[j] && lb[j] == 0 && ub[j] == 1;
    int found = 0;
    std::vector<int> lits, order;
    std::vector<double> w;
    for (int i = 0; i < P.m; ++i) {
        const int rn = P.row_len(i);
        if (rn < 2 || rn > max_row_len) continue;
        for (int side = 0; side < 2; ++side) {
            const double bound = side == 0 ? P.row_hi[i] : P.row_lo[i];
            if (!std::isfinite(bound)) continue;
            const double sgn = side == 0 ? 1.0 : -1.0;
            double b = sgn * bound, others = 0.0, negsum = 0.0;
            bool fin = true, has_other = false;
            lits.clear(), w.clear();
            for (int e = P.rstart[i]; e < P.rstart[i + 1]; ++e) {
                const int j = P.col[e];
                const double c = sgn * P.val[e];
                if (!binary[j]) {
                    has_other = true;
                    const double mn = c > 0 ? c * lb[j] : c * ub[j];
                    if (!std::isfinite(mn)) fin = false;
                    others += mn;
                    continue;
                }
                if (c < 0) negsum += c;
                lits.push_back(2 * j + (c < 0)), w.push_back(std::fabs(c));
            }
            if (!fin) continue;
            b -= others;
            if (lits.size() < 2) continue;
            b -= negsum;   // complemented: a x = a - a (1 - x)
            order.resize(lits.size());
            for (size_t k = 0; k < order.size(); ++k) order[k] = (int)k;
            std::stable_sort(order.begin(), order.end(), [&](int p, int q) { return w[p] > w[q]; });
            if (w[order[0]] + w[order[1]] <= b + 1e-9) continue;   // no pair conflicts
            size_t k = 1;
            while (k + 1 < order.size() && w[order[k]] + w[order[k + 1]] > b + 1e-9) ++k;
            std::vector<int> K;
            for (size_t q = 0; q <= k; ++q) K.push_back(lits[order[q]]);
            // the clique is the row itself only for a set-packing side (b' = w)
            bool same_w = true;
            for (double v : w) same_w &= std::fabs(v - w[0]) <= 1e-8 + 1e-5 * std::fabs(w[0]);
            const bool is_row = k + 1 == lits.size() && !has_other && same_w && std::fabs(b - w[0]) <= 1e-9 * (1 + w[0]);
            t.add(std::move(K), is_row);
            ++found;
        }
    }
    return found;
}

// cliques.probe_cliques: 2-cliques from probing implications on binaries
// (most rows first) within budget propagator entry visits; the propagator
// gets [lb, ub] (its trail cleared) and keeps it
inline int probe_cliques(const MipModel& P, Propagator& prop, const double* lb, const double* ub, CliqueTable& t,
                         long long budget, int max_probes, Clock::time_point deadline) {
    prop.reset(lb, ub);
    std::vector<char> binary(P.n);
    for (int j = 0; j < P.n; ++j) binary[j] = P.integer[j] && lb[j] == 0 && ub[j] == 1;
    const Csc& C = P.csc();
    std::vector<int> order;
    for (int j = 0; j < P.n; ++j)
        if (binary[j]) order.push_back(j);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return C.start[a + 1] - C.start[a] > C.start[b + 1] - C.start[b];
    });
    if ((int)order.size() > max_probes) order.resize(max_probes);
    int found = 0;
    long long work = 0;
    for (int j : order) {
        if (work > budget || Clock::now() > deadline) break;
        for (int v = 0; v < 2; ++v) {
            const size_t lev = prop.level();
            const double val = v;
            const bool ok = prop.change(&j, &val, &val, 1, 10);
            work += prop.work();
            if (ok) {
                const int lit_j = 2 * j + (v == 0);   // the literal "x_j = v"
                for (int k : prop.changed_since(lev)) {
                    if (k == j || !binary[k] || prop.lb()[k] != prop.ub()[k]) continue;
                    // x_j = v forces x_k = w: "x_j = v" and "x_k = 1 - w" conflict
                    const int lit_k = 2 * k + (prop.lb()[k] == 1.0);
                    t.add({lit_j, lit_k});
                    ++found;
                }
            }
            prop.undo(lev);
        }
    }
    return found;
}

// cliques.clique_cuts: greedy heavy cliques at x (literals by LP weight,
// each joining when adjacent to every member), extended to maximal ones by
// zero-weight literals; ties break by literal (Python: set order)
inline std::vector<Cut> clique_cuts(const CliqueTable& t, const double* x, const double* lb, const double* ub,
                                    const CutParams& par, int max_cuts = 200, double tol = 1e-6) {
    std::vector<Cut> out;
    if (t.size() == 0) return out;
    std::vector<int> frac;
    std::vector<double> weight(2 * (size_t)t.n(), 0.0);
    for (int l : t.literals()) {
        const double w = literal_value(x, l);
        if (w > tol) frac.push_back(l), weight[l] = w;
    }
    if (frac.size() < 2) return out;
    std::stable_sort(frac.begin(), frac.end(), [&](int a, int b) { return weight[a] > weight[b]; });
    std::set<std::vector<int>> seen;
    std::vector<int> nb, cand, common, nu, tmp;
    const size_t limit = std::min(frac.size(), (size_t)max_cuts * 4);
    for (size_t q = 0; q < limit; ++q) {
        if ((int)out.size() >= max_cuts) break;
        const int s = frac[q];
        t.neighbours(s, nb);
        cand.clear();
        for (int u : nb)
            if (weight[u] > tol) cand.push_back(u);
        std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return weight[a] > weight[b]; });
        std::vector<int> K{s};
        common = nb;
        for (int u : cand) {
            if (!std::binary_search(common.begin(), common.end(), u)) continue;
            K.push_back(u);
            t.neighbours(u, nu);
            tmp.clear();
            std::set_intersection(common.begin(), common.end(), nu.begin(), nu.end(), std::back_inserter(tmp));
            common.swap(tmp);
        }
        double total = 0.0;
        for (int u : K) total += weight[u];
        if (total <= 1 + 1e-6 || K.size() < 2) continue;
        // maximal: zero-weight literals adjacent to every member
        std::vector<int> ext(common.begin(), common.begin() + std::min<size_t>(common.size(), 50));
        for (int u : ext) {
            if (!std::binary_search(common.begin(), common.end(), u) || std::find(K.begin(), K.end(), u) != K.end())
                continue;
            K.push_back(u);
            t.neighbours(u, nu);
            tmp.clear();
            std::set_intersection(common.begin(), common.end(), nu.begin(), nu.end(), std::back_inserter(tmp));
            common.swap(tmp);
        }
        std::vector<int> key(K);
        std::sort(key.begin(), key.end());
        if (!seen.insert(key).second) continue;
        bool dup = false;
        for (size_t k = 1; k < key.size(); ++k) dup |= key[k] / 2 == key[k - 1] / 2;
        if (dup) continue;
        // sum_pos x + sum_neg (1 - x) <= 1  ->  -sum_pos x + sum_neg x >= #neg - 1
        std::vector<int> cols;
        std::vector<double> coef;
        double rhs = -1.0;
        for (int u : K) cols.push_back(u >> 1), coef.push_back(u & 1 ? 1.0 : -1.0), rhs += u & 1;
        Cut c;
        c.origin = "clique";
        if (finish_cut(lb, ub, std::move(cols), std::move(coef), rhs, par, c) && c.efficacy(x) >= par.min_efficacy)
            out.push_back(std::move(c));
    }
    return out;
}

// cliques.clique_rows: the cliques that are not rows already, as rows
// sum l <= 1 over x (CSR, row_hi = 1 - #negated, row_lo = -inf)
struct ExtraRows {
    std::vector<int> start{0}, col;
    std::vector<double> val, lo, hi;
    int rows() const { return (int)lo.size(); }
};

inline ExtraRows clique_rows(const CliqueTable& t) {
    ExtraRows R;
    for (int k = 0; k < t.size(); ++k) {
        if (t.from_row(k)) continue;
        int neg = 0;
        for (int l : t.clique(k)) R.col.push_back(l >> 1), R.val.push_back(l & 1 ? -1.0 : 1.0), neg += l & 1;
        R.start.push_back((int)R.col.size());
        R.lo.push_back(-INFINITY), R.hi.push_back(1.0 - neg);
    }
    return R;
}

}  // namespace fedmip
