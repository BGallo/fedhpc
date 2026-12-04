// Cutting stock / bin packing in Kantorovich's assignment form, turned into
// the arc-flow model arcflow.hpp solves.
//
// Detected shape (on the original model): K identical bins. Bin k has a
// binary y_k, the only columns with a cost (all the same c > 0), and a
// capacity row
//     sum_t w_t x_kt - C y_k <= 0        (w_t > 0 integral, C integral)
// over its item columns x_kt (integral, lb 0). Every item column is also in one
// demand row sum_k v_t x_kt {>=, =} d_r (v_t > 0, d_r > 0); y and x are in
// no other row, and every bin has the same (demand row, w, v) items.
// neos-3381206-awhea: 475 bins, 4 item types, capacity 100; HiGHS closes it
// by symmetry handling in 282 nodes, fedmip's tree sat at 452 for 40 k.
//
// The patterns of one bin are the paths of the knapsack DAG on capacity
// levels 0..C (an item arc u -> u + w_t, a loss arc u -> C, the back arc
// C -> 0 costing c), with covering rows sum v_t (item arcs of t) >= d_r: the
// Gilmore-Gomory bound and the pattern heuristics of ArcFlowSolver apply.
// Item bounds below floor(C / w_t) (binary assignment: an item at most once
// in a bin) are left out of the DAG: the bound is then a relaxation's, and
// a solution breaking them is refused when it is mapped back.
// With equality demand rows the covering relaxes them (a pattern covering
// more loses items and still fits: w >= 0), so the bound holds; a
// solution's surplus is taken out item by item before it is offered.
#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>
#include <vector>

#include "arcflow.hpp"
#include "model.hpp"

namespace fedmip {

struct Kantorovich {
    bool ok = false;
    double cost = 0.0;
    int C = 0;
    std::vector<int> ycol;                       // per bin
    std::vector<std::vector<int>> xcol;          // per bin, per item type: the model column
    std::vector<int> wt, drow;                   // per item type: weight, demand row (model row)
    std::vector<double> vt;                      // per item type: demand coefficient
    std::vector<int> dem_rows;                   // model demand rows
    MipModel Q;                                  // the arc-flow model
    std::vector<int> arc_type;                   // per Q column: item type (-1: loss / back arc)
};

inline Kantorovich detect_kantorovich(const MipModel& P, long long max_arcs = 3000000) {
    Kantorovich K;
    const int m = P.m, n = P.n;
    if (n < 4 || m < 2) return K;
    const Csc& A = P.csc();
    // the bins' binaries: the costed columns
    std::vector<int> cap_of(m, -1);   // capacity row -> bin index
    for (int j = 0; j < n; ++j) {
        if (P.c[j] == 0.0) continue;
        if (!P.integer[j] || P.lb[j] != 0.0 || P.ub[j] != 1.0 || P.c[j] < 0.0) return K;
        if (K.ycol.empty()) K.cost = P.c[j];
        else if (P.c[j] != K.cost) return K;
        if (A.start[j + 1] - A.start[j] != 1) return K;
        const int r = A.row[A.start[j]];
        const double a = A.val[A.start[j]];
        if (!(a < 0.0) || cap_of[r] >= 0 || std::isfinite(P.row_lo[r]) || P.row_hi[r] != 0.0) return K;
        const double cap = -a;
        if (cap != std::floor(cap) || cap < 1.0 || cap > 1e6) return K;
        if (K.ycol.empty()) K.C = (int)cap;
        else if ((int)cap != K.C) return K;
        cap_of[r] = (int)K.ycol.size();
        K.ycol.push_back(j);
    }
    const int nb = (int)K.ycol.size();
    if (nb < 2) return K;
    // item columns: one capacity row and one demand row each
    std::vector<int> dem_idx(m, -1);
    using Sig = std::tuple<int, int, double>;   // (demand row, w, v)
    std::vector<std::vector<std::pair<Sig, int>>> items(nb);
    std::vector<char> is_y(n, 0);
    for (int j : K.ycol) is_y[j] = 1;
    for (int j = 0; j < n; ++j) {
        if (is_y[j]) continue;
        if (!P.integer[j] || P.lb[j] != 0.0 || A.start[j + 1] - A.start[j] != 2) return K;
        int rc = -1, rd = -1;
        double w = 0.0, v = 0.0;
        for (int e = A.start[j]; e < A.start[j + 1]; ++e) {
            const int r = A.row[e];
            if (cap_of[r] >= 0) rc = r, w = A.val[e];
            else rd = r, v = A.val[e];
        }
        if (rc < 0 || rd < 0 || !(w > 0.0) || w != std::floor(w) || !(v > 0.0)) return K;
        if (dem_idx[rd] < 0) {
            if (!(P.row_lo[rd] > 0.0) || (std::isfinite(P.row_hi[rd]) && P.row_hi[rd] != P.row_lo[rd])) return K;
            dem_idx[rd] = (int)K.dem_rows.size(), K.dem_rows.push_back(rd);
        }
        items[cap_of[rc]].push_back({Sig{rd, (int)w, v}, j});
    }
    // demand rows hold item columns only
    for (int r : K.dem_rows)
        for (int e = P.rstart[r]; e < P.rstart[r + 1]; ++e)
            if (is_y[P.col[e]]) return K;
    // identical bins
    for (auto& it : items) std::sort(it.begin(), it.end());
    const int T = (int)items[0].size();
    if (T == 0) return K;
    for (int b = 1; b < nb; ++b) {
        if ((int)items[b].size() != T) return K;
        for (int t = 0; t < T; ++t)
            if (items[b][t].first != items[0][t].first) return K;
    }
    for (int t = 0; t < T; ++t) {
        const auto& [rd, w, v] = items[0][t].first;
        if (w > K.C) return K;
        K.wt.push_back(w), K.drow.push_back(rd), K.vt.push_back(v);
    }
    K.xcol.assign(nb, std::vector<int>(T));
    for (int b = 0; b < nb; ++b)
        for (int t = 0; t < T; ++t) K.xcol[b][t] = items[b][t].second;
    // the knapsack DAG over the reachable capacity levels
    const int C = K.C;
    std::vector<char> reach(C + 1, 0);
    reach[0] = 1;
    for (int u = 0; u <= C; ++u)
        if (reach[u])
            for (int t = 0; t < T; ++t)
                if (u + K.wt[t] <= C) reach[u + K.wt[t]] = 1;
    reach[C] = 1;
    std::vector<int> node(C + 1, -1);
    int nn = 0;
    for (int u = 0; u <= C; ++u)
        if (reach[u]) node[u] = nn++;
    long long arcs = 1;
    for (int u = 0; u < C; ++u)
        if (reach[u]) {
            ++arcs;
            for (int t = 0; t < T; ++t) arcs += u + K.wt[t] <= C;
        }
    if (arcs > max_arcs) return K;
    // Q: rows 0..nn-1 flow (= 0), then one covering row per demand row
    const int D = (int)K.dem_rows.size();
    std::vector<int> head, tail, type;
    auto arc = [&](int a, int b, int t) { tail.push_back(node[a]), head.push_back(node[b]), type.push_back(t); };
    for (int u = 0; u < C; ++u) {
        if (!reach[u]) continue;
        for (int t = 0; t < T; ++t)
            if (u + K.wt[t] <= C) arc(u, u + K.wt[t], t);
        arc(u, C, -1);   // loss
    }
    const int back = (int)head.size();
    arc(C, 0, -1);
    MipModel& Q = K.Q;
    Q.n = (int)head.size(), Q.m = nn + D;
    std::vector<std::vector<std::pair<int, double>>> rows(Q.m);
    for (int j = 0; j < Q.n; ++j) {
        rows[head[j]].push_back({j, 1.0}), rows[tail[j]].push_back({j, -1.0});
        if (type[j] >= 0) rows[nn + dem_idx[K.drow[type[j]]]].push_back({j, K.vt[type[j]]});
    }
    Q.rstart.assign(1, 0);
    for (int r = 0; r < Q.m; ++r) {
        std::sort(rows[r].begin(), rows[r].end());
        for (auto [j, v] : rows[r]) Q.col.push_back(j), Q.val.push_back(v);
        Q.rstart.push_back((int)Q.col.size());
        if (r < nn) Q.row_lo.push_back(0.0), Q.row_hi.push_back(0.0);
        else Q.row_lo.push_back(P.row_lo[K.dem_rows[r - nn]]), Q.row_hi.push_back(INFINITY);
    }
    Q.lb.assign(Q.n, 0.0), Q.ub.assign(Q.n, INFINITY), Q.c.assign(Q.n, 0.0);
    Q.c[back] = K.cost;
    Q.integer.assign(Q.n, 1);
    Q.finish();
    K.arc_type = std::move(type);
    K.ok = true;
    return K;
}

// A solution of Q (one path per bin) as a point of the original model: the
// paths' item counts in bins 0, 1, ...; an equality demand row's surplus
// taken out of the bins (the last ones first). Empty when it does not fit.
inline std::vector<double> kantorovich_point(const MipModel& P, const Kantorovich& K,
                                             const std::vector<std::vector<int>>& paths) {
    const int nb = (int)K.ycol.size(), T = (int)K.wt.size();
    if ((int)paths.size() > nb) return {};
    std::vector<std::vector<double>> cnt(paths.size(), std::vector<double>(T, 0.0));
    for (size_t b = 0; b < paths.size(); ++b)
        for (int j : paths[b])
            if (K.arc_type[j] >= 0) cnt[b][K.arc_type[j]] += 1.0;
    // surplus on equality rows
    std::map<int, double> have;
    for (size_t b = 0; b < paths.size(); ++b)
        for (int t = 0; t < T; ++t) have[K.drow[t]] += K.vt[t] * cnt[b][t];
    for (int r : K.dem_rows) {
        if (P.row_hi[r] != P.row_lo[r]) continue;
        double surplus = have[r] - P.row_lo[r];
        for (int b = (int)paths.size() - 1; b >= 0 && surplus > 1e-9; --b)
            for (int t = 0; t < T && surplus > 1e-9; ++t) {
                if (K.drow[t] != r) continue;
                while (cnt[b][t] > 0.0 && K.vt[t] <= surplus + 1e-9) cnt[b][t] -= 1.0, surplus -= K.vt[t];
            }
        if (std::fabs(surplus) > 1e-9) return {};
    }
    std::vector<double> x(P.n, 0.0);
    for (size_t b = 0; b < paths.size(); ++b) {
        bool used = false;
        for (int t = 0; t < T; ++t) {
            if (cnt[b][t] > P.ub[K.xcol[b][t]] + 1e-9) return {};
            x[K.xcol[b][t]] = cnt[b][t], used |= cnt[b][t] > 0.0;
        }
        x[K.ycol[b]] = used ? 1.0 : 0.0;
    }
    return x;
}

}  // namespace fedmip
