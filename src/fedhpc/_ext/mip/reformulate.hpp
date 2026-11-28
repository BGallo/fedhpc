// LP-side reformulation of interval (consecutive-ones) row blocks as
// network rows, the C++ side of fedhpc.mip.reformulate (the reference).
//
// A block of consecutive rows t0..t1 in which every column's entries form
// one run of consecutive rows with a constant coefficient (time-indexed
// scheduling's capacity rows) is, with explicit slacks a_t'x + sigma_t s_t =
// rhs_t and adjacent rows differenced, a network-like block (Veinott &
// Wagner 1962): a run [a, b] with coefficient v leaves +v at row a and -v at
// row b + 1. The feasible set in x and every simplex tableau are unchanged
// (row operations leave B^-1 A alone); slack s_t is row t's logical in
// fedlp's sign convention, and the differenced rows' own logicals are fixed
// at 0. Only the LP sees it: propagation, heuristics and separation keep
// the original rows.
#pragma once

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "model.hpp"

namespace fedmip {

struct IntervalBlocks {
    std::vector<std::pair<int, int>> blocks;   // inclusive row ranges [t0, t1]
    long long nnz_before = 0, nnz_after = 0;
};

namespace detail {

// nonzeros of rows lo..hi of A after differencing (row lo kept, row t ->
// a_t - a_{t-1}; an entry cancels exactly when the two coefficients are
// equal). Rows must hold sorted column indices.
inline long long differenced_nnz(const MipModel& P, int lo, int hi) {
    long long nnz = P.rstart[lo + 1] - P.rstart[lo];
    for (int t = lo + 1; t <= hi; ++t) {
        int a = P.rstart[t - 1], ae = P.rstart[t], b = P.rstart[t], be = P.rstart[t + 1];
        while (a < ae || b < be) {
            if (b >= be || (a < ae && P.col[a] < P.col[b])) ++nnz, ++a;
            else if (a >= ae || P.col[b] < P.col[a]) ++nnz, ++b;
            else {
                nnz += P.val[a] != P.val[b];
                ++a, ++b;
            }
        }
    }
    return nnz;
}

// the fewest rows c such that every interval (lo_k, hi_k] holds one
// (intervals sorted by hi): the greedy by right end
inline std::vector<int> stab(const std::vector<int>& lo, const std::vector<int>& hi) {
    std::vector<int> cuts;
    int last = -1;
    for (size_t k = 0; k < lo.size(); ++k) {
        if (last > lo[k]) continue;
        cuts.push_back(hi[k]);
        last = hi[k];
    }
    return cuts;
}

}  // namespace detail

// Blocks of consecutive rows with the interval property whose differencing
// at least halves (max_ratio) their nonzeros; adjacent rows chain when at
// least link_share of the smaller row's entries continue a run, and a
// chain is split where a column re-enters it after a gap or changes
// coefficient (reformulate.detect_interval_blocks).
inline IntervalBlocks detect_interval_blocks(const MipModel& P, int min_len = 8, double max_ratio = 0.5,
                                             double link_share = 0.5) {
    IntervalBlocks out;
    const int m = P.m;
    if (m < min_len) return out;
    const Csc& C = P.csc();
    std::vector<int> link(m, 0);
    std::vector<int> bad_lo, bad_hi;
    for (int j = 0; j < P.n; ++j)
        for (int e = C.start[j]; e + 1 < C.start[j + 1]; ++e) {
            const int r0 = C.row[e], r1 = C.row[e + 1];
            if (r1 == r0 + 1 && C.val[e + 1] == C.val[e]) ++link[r1];
            else bad_lo.push_back(r0), bad_hi.push_back(r1);
        }
    std::vector<char> ok_row(m), chained(m, 0);
    for (int i = 0; i < m; ++i) ok_row[i] = std::isfinite(P.row_lo[i]) || std::isfinite(P.row_hi[i]);
    auto rn = [&](int i) { return P.rstart[i + 1] - P.rstart[i]; };
    for (int t = 1; t < m; ++t)
        chained[t] = link[t] >= link_share * std::min(rn(t - 1), rn(t)) && link[t] > 0 && ok_row[t] && ok_row[t - 1];
    {   // bad pairs by their upper row, stable
        std::vector<int> o(bad_hi.size());
        for (size_t k = 0; k < o.size(); ++k) o[k] = (int)k;
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return bad_hi[a] < bad_hi[b]; });
        std::vector<int> l2(o.size()), h2(o.size());
        for (size_t k = 0; k < o.size(); ++k) l2[k] = bad_lo[o[k]], h2[k] = bad_hi[o[k]];
        bad_lo.swap(l2), bad_hi.swap(h2);
    }
    for (int t = 1; t < m;) {
        if (!chained[t]) {
            ++t;
            continue;
        }
        int u = t;
        while (u + 1 < m && chained[u + 1]) ++u;
        const int a = t - 1, b = u;   // the chain's rows
        t = u + 1;
        if (b - a + 1 < min_len) continue;
        const size_t p0 = std::lower_bound(bad_hi.begin(), bad_hi.end(), a + 1) - bad_hi.begin();
        const size_t p1 = std::upper_bound(bad_hi.begin(), bad_hi.end(), b) - bad_hi.begin();
        std::vector<int> sl, sh;
        for (size_t k = p0; k < p1; ++k)
            if (bad_lo[k] >= a) sl.push_back(bad_lo[k]), sh.push_back(bad_hi[k]);
        if (sl.size() > 200000) continue;
        std::vector<int> cuts = detail::stab(sl, sh);
        cuts.push_back(b + 1);
        int lo = a;
        for (int hi_excl : cuts) {
            const int hi = hi_excl - 1;
            if (hi - lo + 1 >= min_len) {
                const long long nb = P.rstart[hi + 1] - P.rstart[lo];
                const long long na = detail::differenced_nnz(P, lo, hi) + 2LL * (hi - lo + 1);
                if (na <= max_ratio * nb) {
                    out.blocks.push_back({lo, hi});
                    out.nnz_before += nb, out.nnz_after += na;
                }
            }
            lo = std::max(lo, hi_excl);
        }
    }
    return out;
}

// The LP's rows after differencing the blocks: A x + S s with the block
// rows equalities; slack k belongs to original row slack_row[k], bounds
// [0, slack_ub[k]], entries sigma at its row and -sigma at the next one
// (inside the block).
struct NetworkForm {
    int m = 0, n = 0;
    std::vector<int> rstart, col;   // A by rows (sorted columns, exact zeros dropped)
    std::vector<double> val;
    std::vector<double> row_lo, row_hi;
    std::vector<int> slack_row;
    std::vector<double> slack_sigma, slack_ub;
    std::vector<char> block_row;
    std::vector<std::pair<int, int>> blocks;
    int slacks() const { return (int)slack_row.size(); }
    // slack k's entries: (row, value), one or two
    int slack_entries(int k, int* rows, double* vals) const {
        const int t = slack_row[k];
        rows[0] = t, vals[0] = slack_sigma[k];
        for (const auto& b : blocks)
            if (t >= b.first && t < b.second) {
                rows[1] = t + 1, vals[1] = -slack_sigma[k];
                return 2;
            }
        return 1;
    }
};

inline NetworkForm network_form(const MipModel& P, const IntervalBlocks& ib) {
    NetworkForm N;
    N.m = P.m, N.n = P.n;
    N.row_lo = P.row_lo, N.row_hi = P.row_hi;
    N.block_row.assign(P.m, 0);
    N.blocks = ib.blocks;
    std::vector<int> blk_of(P.m, -1);
    for (size_t b = 0; b < ib.blocks.size(); ++b)
        for (int t = ib.blocks[b].first; t <= ib.blocks[b].second; ++t) blk_of[t] = (int)b, N.block_row[t] = 1;
    N.rstart.push_back(0);
    for (int t = 0; t < P.m; ++t) {
        const bool diff = blk_of[t] >= 0 && t > ib.blocks[blk_of[t]].first;
        if (!diff) {
            for (int e = P.rstart[t]; e < P.rstart[t + 1]; ++e) N.col.push_back(P.col[e]), N.val.push_back(P.val[e]);
        } else {   // a_t - a_{t-1}, as scipy's (I - shift) @ B: (-a_{t-1}) + a_t
            int a = P.rstart[t - 1], ae = P.rstart[t], b = P.rstart[t], be = P.rstart[t + 1];
            while (a < ae || b < be) {
                if (b >= be || (a < ae && P.col[a] < P.col[b])) N.col.push_back(P.col[a]), N.val.push_back(-P.val[a]), ++a;
                else if (a >= ae || P.col[b] < P.col[a]) N.col.push_back(P.col[b]), N.val.push_back(P.val[b]), ++b;
                else {
                    const double v = -P.val[a] + P.val[b];
                    if (v != 0.0) N.col.push_back(P.col[b]), N.val.push_back(v);
                    ++a, ++b;
                }
            }
        }
        N.rstart.push_back((int)N.col.size());
    }
    for (const auto& blk : ib.blocks) {
        const int lo = blk.first, hi = blk.second;
        std::vector<double> rhs(hi - lo + 1);
        for (int t = lo; t <= hi; ++t) {
            const double l = P.row_lo[t], u = P.row_hi[t];
            double sig, r, ub;
            if (l == u) sig = 1.0, r = u, ub = 0.0;
            else if (!std::isfinite(l)) sig = 1.0, r = u, ub = INFINITY;
            else if (!std::isfinite(u)) sig = -1.0, r = l, ub = INFINITY;
            else sig = 1.0, r = u, ub = u - l;
            rhs[t - lo] = r;
            N.slack_row.push_back(t), N.slack_sigma.push_back(sig), N.slack_ub.push_back(ub);
        }
        for (int t = lo; t <= hi; ++t) {
            const double d = t == lo ? rhs[0] : rhs[t - lo] - rhs[t - lo - 1];
            N.row_lo[t] = N.row_hi[t] = d;
        }
    }
    return N;
}

}  // namespace fedmip
