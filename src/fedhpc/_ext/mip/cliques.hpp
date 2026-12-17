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
#include <cstdint>
#include <chrono>
#include <cmath>
#include <functional>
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
    // clique entries neighbours() has scanned so far (before deduplication;
    // the work meter's count)
    long long visits() const { return visits_; }

    // the literals sharing a clique with l (sorted)
    void neighbours(int l, std::vector<int>& out) const {
        out.clear();
        for (int k : lit_[l]) {
            visits_ += (long long)cliques_[k].size();
            for (int u : cliques_[k])
                if (u != l) out.push_back(u);
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    }

private:
    int n_;
    std::vector<std::vector<int>> cliques_;
    std::vector<char> from_row_;
    std::vector<std::vector<int>> lit_;
    std::vector<int> first_seen_, order_;
    mutable long long visits_ = 0;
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
                         long long budget, int max_probes, const Budget& deadline) {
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
        if (work > budget || deadline.over()) break;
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

// HiGHS's clique separation (HighsCliqueTable::separateCliques and
// bronKerboschRecurse): Bron-Kerbosch with pivoting over the literals of
// positive weight at x, pruned by weight (the clique's weight plus the
// candidates' below minW = 1.05 stops a branch) and keeping only the most
// violated maximal cliques found (a heavier one clears the list and raises
// minW), within maxcalls recursions and maxcliques cliques. The candidates'
// adjacency is a bit matrix over their positions (|P|^2 / 8 bytes, P capped
// at max_p), so a neighbourhood query is a row scan with no table walk.
// No zero-weight extension (HiGHS leaves ADD_ZERO_WEIGHT_VARS undefined).
struct BkData {
    std::vector<int> lit;                // candidate literals (positions 0..P-1)
    std::vector<double> w;               // their weights
    std::vector<uint64_t> adj;           // P x words bit matrix
    size_t words = 0;
    std::vector<int> R;
    double wR = 0.0, minW = 1.05, tol = 1e-6;
    int ncalls = 0, maxcalls = 10000, maxcliques = 100;
    std::vector<std::vector<int>> cliques;   // positions
    bool stop() const { return ncalls >= maxcalls || (int)cliques.size() >= maxcliques; }
    bool adjacent(int a, int b) const { return (adj[(size_t)a * words + (b >> 6)] >> (b & 63)) & 1; }
};

inline void bk_recurse(BkData& d, std::vector<int>& P, int Plen, std::vector<int> X) {
    double w = d.wR;
    for (int i = 0; i < Plen; ++i) w += d.w[P[i]];
    if (w < d.minW - d.tol) return;
    if (Plen == 0 && X.empty()) {
        if (d.minW < w - d.tol) {
            d.maxcliques -= (int)d.cliques.size();
            d.cliques.clear();
            d.minW = w;
        }
        d.cliques.push_back(d.R);
        return;
    }
    ++d.ncalls;
    if (d.stop()) return;
    double pw = -1.0;
    int piv = -1;
    for (int v : X)
        if (d.w[v] > pw) {
            pw = d.w[v], piv = v;
            if (pw >= 1.0 - d.tol) break;
        }
    if (pw < 1.0 - d.tol)
        for (int i = 0; i < Plen; ++i)
            if (d.w[P[i]] > pw) {
                pw = d.w[P[i]], piv = P[i];
                if (pw >= 1.0 - d.tol) break;
            }
    std::vector<int> cand;   // P minus the pivot's neighbours
    for (int i = 0; i < Plen; ++i)
        if (!d.adjacent(piv, P[i])) cand.push_back(P[i]);
    std::sort(cand.begin(), cand.end(), [&](int a, int b) {
        return d.w[a] != d.w[b] ? d.w[a] > d.w[b] : d.lit[a] > d.lit[b];
    });
    for (int v : cand) {
        // P's neighbours of v to the front (the order of the rest is free)
        int np = 0;
        for (int i = 0; i < Plen; ++i)
            if (d.adjacent(v, P[i])) std::swap(P[i], P[np++]);
        std::vector<int> nx;
        for (int u : X)
            if (d.adjacent(v, u)) nx.push_back(u);
        // the recursion permutes P[0, np) only; save it for the removal below
        d.R.push_back(v);
        d.wR += d.w[v];
        bk_recurse(d, P, np, std::move(nx));
        if (d.stop()) return;
        d.R.pop_back();
        d.wR -= d.w[v];
        w -= d.w[v];
        if (w < d.minW) return;
        int vpos = -1;
        for (int i = 0; i < Plen; ++i)
            if (P[i] == v) {
                vpos = i;
                break;
            }
        if (vpos < 0) return;
        std::swap(P[vpos], P[--Plen]);
        X.push_back(v);
    }
}

inline std::vector<Cut> clique_cuts_bk(const CliqueTable& t, const double* x, const double* lb, const double* ub,
                                       const CutParams& par, int max_p = 4096, double tol = 1e-6) {
    std::vector<Cut> out;
    if (t.size() == 0) return out;
    BkData d;
    d.tol = tol;
    std::vector<int> pos(2 * (size_t)t.n(), -1);
    std::vector<std::pair<double, int>> lw;
    for (int l : t.literals()) {
        const double v = literal_value(x, l);
        if (v > tol) lw.push_back({v, l});
    }
    if (lw.size() < 2) return out;
    if ((int)lw.size() > max_p) {   // the heaviest max_p literals
        std::partial_sort(lw.begin(), lw.begin() + max_p, lw.end(), [](auto& a, auto& b) { return a.first > b.first; });
        lw.resize(max_p);
    }
    const int np = (int)lw.size();
    for (int k = 0; k < np; ++k) d.lit.push_back(lw[k].second), d.w.push_back(lw[k].first), pos[lw[k].second] = k;
    d.words = ((size_t)np + 63) / 64;
    d.adj.assign((size_t)np * d.words, 0);
    for (int k = 0; k < np; ++k)
        for (int c : t.lit_cliques(d.lit[k]))
            for (int u : t.clique(c)) {
                const int q = pos[u];
                if (q >= 0 && q != k) d.adj[(size_t)k * d.words + (q >> 6)] |= uint64_t{1} << (q & 63);
            }
    std::vector<int> P(np);
    for (int k = 0; k < np; ++k) P[k] = k;
    bk_recurse(d, P, np, {});
    for (const auto& K : d.cliques) {
        std::vector<int> key;
        for (int q : K) key.push_back(d.lit[q]);
        std::sort(key.begin(), key.end());
        bool dup = false;
        for (size_t k = 1; k < key.size(); ++k) dup |= key[k] / 2 == key[k - 1] / 2;
        if (dup || key.size() < 2) continue;
        std::vector<int> cols;
        std::vector<double> coef;
        double rhs = -1.0;
        for (int u : key) cols.push_back(u >> 1), coef.push_back(u & 1 ? 1.0 : -1.0), rhs += u & 1;
        Cut c;
        c.origin = "clique";
        if (finish_cut(lb, ub, std::move(cols), std::move(coef), rhs, par, c) && c.efficacy(x) >= par.min_efficacy)
            out.push_back(std::move(c));
    }
    return out;
}

// Odd-cycle inequalities of the conflict graph (Padberg 1973; separation
// by shortest paths in the bipartite double cover, Grötschel, Lovász &
// Schrijver 1988, as SCIP's sepa_oddcycle and CGL's CglOddHole). For an
// odd cycle of literals l_1 .. l_k (k odd), each consecutive pair in
// conflict, sum l_i <= (k - 1) / 2. With edge weights 1 - x_u - x_v >= 0 on
// conflicting literals of positive value, the inequality is violated
// exactly when the cycle's weight is below 1. A shortest path from (r, 0)
// to (r, 1), each edge crossing sides, is the lightest odd closed walk
// through r; walks repeating a column are skipped. Literals are those with
// value in (tol, 1 - tol) (the heaviest max_p); up to max_roots of them,
// nearest 0.5 first, are roots. Triangles are cliques (the clique
// separators' job) and are skipped. Weights are clamped at 0 (a conflict
// the LP does not hold - from probing - would be negative); efficacy is
// checked on the cut itself. work counts adjacency entries scanned and
// heap operations; the search stops once it passes work_cap.
inline std::vector<Cut> odd_cycle_cuts(const CliqueTable& t, const double* x, const double* lb, const double* ub,
                                       const CutParams& par, long long& work, long long work_cap = 20000000,
                                       int max_p = 3000, int max_roots = 300, int max_cuts = 100, double tol = 1e-6) {
    std::vector<Cut> out;
    if (t.size() == 0) return out;
    const long long work0 = work;
    std::vector<std::pair<double, int>> lw;
    for (int l : t.literals()) {
        const double v = literal_value(x, l);
        if (v > tol && v < 1 - tol) lw.push_back({v, l});
    }
    if (lw.size() < 5) return out;
    if ((int)lw.size() > max_p) {
        std::partial_sort(lw.begin(), lw.begin() + max_p, lw.end(), [](auto& a, auto& b) { return a.first > b.first; });
        lw.resize(max_p);
    }
    const int np = (int)lw.size();
    std::vector<int> pos(2 * (size_t)t.n(), -1);
    for (int k = 0; k < np; ++k) pos[lw[k].second] = k;
    // the candidates' adjacency (CSR), edges of weight below 1 only
    std::vector<int> astart(np + 1, 0), adj, stamp(np, -1);
    std::vector<double> aw;
    for (int k = 0; k < np; ++k) {
        const int l = lw[k].second;
        stamp[k] = k;
        for (int c : t.lit_cliques(l)) {
            const std::vector<int>& C = t.clique(c);
            work += (long long)C.size();
            for (int u : C) {
                const int q = pos[u];
                if (q < 0 || stamp[q] == k || (u >> 1) == (l >> 1)) continue;
                stamp[q] = k;
                const double w = 1.0 - lw[k].first - lw[q].first;
                if (w < 1.0 - 1e-9) adj.push_back(q), aw.push_back(std::max(0.0, w));
            }
        }
        astart[k + 1] = (int)adj.size();
        if (work - work0 > work_cap) return out;
    }
    std::vector<int> roots(np);
    for (int k = 0; k < np; ++k) roots[k] = k;
    std::stable_sort(roots.begin(), roots.end(),
                     [&](int a, int b) { return std::fabs(lw[a].first - 0.5) < std::fabs(lw[b].first - 0.5); });
    roots.resize(std::min<size_t>(roots.size(), (size_t)max_roots));
    // Dijkstra over the double cover: node 2 k + side
    std::vector<double> dist(2 * (size_t)np, INFINITY);
    std::vector<int> pred(2 * (size_t)np, -1), touched;
    std::set<std::vector<int>> seen;
    std::vector<int> walk, col_mark(t.n(), -1);
    using QE = std::pair<double, int>;
    std::vector<QE> heap;
    for (int r : roots) {
        if ((int)out.size() >= max_cuts || work - work0 > work_cap) break;
        for (int v : touched) dist[v] = INFINITY, pred[v] = -1;
        touched.clear();
        heap.clear();
        const int src = 2 * r, dst = 2 * r + 1;
        dist[src] = 0.0, touched.push_back(src), heap.push_back({0.0, src});
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), std::greater<QE>());
            const auto [d, v] = heap.back();
            heap.pop_back();
            ++work;
            if (v == dst) break;
            if (d > dist[v]) continue;
            const int k = v >> 1, side = v & 1;
            work += astart[k + 1] - astart[k];
            for (int e = astart[k]; e < astart[k + 1]; ++e) {
                const int w = 2 * adj[e] + (side ^ 1);
                const double nd = d + aw[e];
                // a violated cycle weighs below 1 (less a margin for the efficacy)
                if (nd >= 1.0 - 1e-6 || nd >= dist[w]) continue;
                if (!std::isfinite(dist[w])) touched.push_back(w);
                dist[w] = nd, pred[w] = v;
                heap.push_back({nd, w});
                std::push_heap(heap.begin(), heap.end(), std::greater<QE>());
            }
        }
        if (!std::isfinite(dist[dst])) continue;
        // the closed walk's literals: dst (r itself) back to src's successor
        walk.clear();
        for (int v = dst; v != src; v = pred[v]) walk.push_back(v >> 1);
        const int k = (int)walk.size();
        if (k < 5 || k % 2 == 0) continue;
        bool simple = true;
        for (int q : walk) {
            const int j = lw[q].second >> 1;
            if (col_mark[j] == r) simple = false;
            col_mark[j] = r;
        }
        if (!simple) continue;
        std::vector<int> key;
        for (int q : walk) key.push_back(lw[q].second);
        std::sort(key.begin(), key.end());
        if (!seen.insert(key).second) continue;
        // sum_pos x + sum_neg (1 - x) <= (k-1)/2  ->  -sum_pos x + sum_neg x >= #neg - (k-1)/2
        std::vector<int> cols;
        std::vector<double> coef;
        double rhs = -0.5 * (k - 1);
        for (int u : key) cols.push_back(u >> 1), coef.push_back(u & 1 ? 1.0 : -1.0), rhs += u & 1;
        Cut c;
        c.origin = "odd_cycle";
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
