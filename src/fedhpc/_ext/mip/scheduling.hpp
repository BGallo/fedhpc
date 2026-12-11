// List scheduling on interval and arc-flow structure, a primal heuristic
// for time-indexed and arc-flow models read from the matrix alone; the C++
// side of fedhpc.mip.scheduling (the reference; its notes give the
// structures and the orders).
//
// Interval structure: assignment rows (all coefficients 1, over binaries,
// at least one) partition the binary columns into jobs, and an interval row
// block holds each column as one run [a, e] with a constant coefficient v
// against capacities row_hi. A schedule takes the jobs in a priority order,
// each its cheapest column whose run fits the residual capacity (first fit;
// prefix sums of the rows short of v answer every candidate at once).
//
// Arc-flow structure: equality rows with +-1 entries form a DAG of nodes,
// job arcs are the binaries of assignment rows, the rest idle arcs; machines
// are tokens walked through the nodes in topological order (serial and
// non-delay schedule generation).
//
// Orders: Smith's ratio and release order (before any LP), LP mean starts
// and alpha-points; then insertion local search on the best order within
// max_evals schedules (deterministic) and a deadline (safety net). A
// schedule is returned only when it is feasible for the whole problem.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

#include "model.hpp"
#include "reformulate.hpp"
#include "work.hpp"

namespace fedmip {

namespace detail {

// the least-squares slope of c over s in the closed form (scheduling._slope)
inline double slope(const std::vector<double>& s, const std::vector<double>& c) {
    const size_t k = s.size();
    if (k < 2) return 0.0;
    double lo = s[0], hi = s[0], ss = 0.0, sc = 0.0, s2 = 0.0, cs = 0.0;
    for (size_t t = 0; t < k; ++t) {
        lo = std::min(lo, s[t]), hi = std::max(hi, s[t]);
        ss += s[t], s2 += s[t] * s[t], sc += s[t] * c[t], cs += c[t];
    }
    if (!(hi > lo)) return 0.0;
    const double den = k * s2 - ss * ss;
    return den > 0 ? (k * sc - ss * cs) / den : 0.0;
}

// np.lexsort((secondary, primary)): indices by primary, then secondary, then index
inline std::vector<int> lexsort2(const std::vector<double>& primary, const std::vector<double>& secondary) {
    std::vector<int> o(primary.size());
    std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) {
        if (primary[a] != primary[b]) return primary[a] < primary[b];
        return secondary[a] < secondary[b];
    });
    return o;
}

}  // namespace detail

struct IntervalStructure {
    std::vector<std::vector<int>> job_cols;   // per job: its columns with a run, by start then cost
    std::vector<int> start, end;              // per column: block row of its run (-1: none)
    std::vector<double> coef;                 // the run's coefficient
    int blk_lo = 0, blk_hi = -1;
    std::vector<double> cap;                  // row_hi over the block rows
    std::vector<double> p, w;                 // per job: mean run length, cost slope over start
};

struct FlowStructure {
    std::vector<std::vector<int>> job_cols;   // per job: its arcs (ascending)
    std::vector<int> job_of;                  // per column: its job (-1: idle / not an arc)
    std::vector<int> tail, head;              // per column: node ranks (-1: not a flow arc)
    std::vector<double> supply;               // per node rank
    std::vector<std::vector<int>> out_jobs, out_idle;   // per node rank (idle by head rank)
    std::vector<double> p, w;
};

// either structure, or none
struct ScheduleStructure {
    std::shared_ptr<const IntervalStructure> interval;
    std::shared_ptr<const FlowStructure> flow;
    explicit operator bool() const { return interval || flow; }
    int jobs() const { return interval ? (int)interval->job_cols.size() : flow ? (int)flow->job_cols.size() : 0; }
};

namespace detail {

struct RowKinds {
    std::vector<char> one, allbin, unit;
};
inline RowKinds row_kinds(const MipModel& P) {
    RowKinds k{std::vector<char>(P.m, 1), std::vector<char>(P.m, 1), std::vector<char>(P.m, 1)};
    for (int i = 0; i < P.m; ++i)
        for (int e = P.rstart[i]; e < P.rstart[i + 1]; ++e) {
            k.one[i] &= P.val[e] == 1.0;
            // (0/1 by type: a column fixed at 0 or 1 still is one; a
            // restart's model has many, TI_N100_M10_R0 lost its structure)
            k.allbin[i] &= P.integer[P.col[e]] && P.lb[P.col[e]] >= 0 && P.ub[P.col[e]] <= 1;
            k.unit[i] &= std::fabs(P.val[e]) == 1.0;
        }
    return k;
}

// every column in at most one of the rows flagged
inline bool disjoint_rows(const MipModel& P, const std::vector<char>& rows) {
    std::vector<char> seen(P.n, 0);
    for (int i = 0; i < P.m; ++i) {
        if (!rows[i]) continue;
        for (int e = P.rstart[i]; e < P.rstart[i + 1]; ++e) {
            if (seen[P.col[e]]) return false;
            seen[P.col[e]] = 1;
        }
    }
    return true;
}

}  // namespace detail

// scheduling.detect_interval_structure over the given blocks (the first
// whose rows carry upper capacities and cover the jobs' columns)
inline std::shared_ptr<const IntervalStructure> detect_interval_structure(
    const MipModel& P, const std::vector<std::pair<int, int>>& blocks) {
    if (blocks.empty() || P.nnz() == 0) return nullptr;
    const detail::RowKinds rk = detail::row_kinds(P);
    // and each run of adjacent blocks as one: a restart's presolve can cut
    // the capacity rows in two (TI_N100_M10_R0: rows 99-132 and 133-788,
    // the jobs spanning both; the restart lost its schedule structure, its
    // barrier root and list scheduling, 90 k dual pivots instead of 2.4 k)
    std::vector<std::pair<int, int>> cand(blocks);
    {
        std::vector<std::pair<int, int>> sorted(blocks);
        std::sort(sorted.begin(), sorted.end());
        for (size_t k = 0; k < sorted.size();) {
            size_t l = k;
            while (l + 1 < sorted.size() && sorted[l + 1].first == sorted[l].second + 1) ++l;
            if (l > k) cand.push_back({sorted[k].first, sorted[l].second});
            k = l + 1;
        }
    }
    for (const auto& [lo, hi] : cand) {
        bool fin = true;
        for (int t = lo; t <= hi; ++t) fin &= std::isfinite(P.row_hi[t]);
        if (!fin) continue;
        std::vector<char> assign(P.m, 0);
        bool any = false;
        for (int i = 0; i < P.m; ++i) {
            assign[i] = !(i >= lo && i <= hi) && rk.one[i] && rk.allbin[i] && P.row_len(i) > 0 &&
                        P.row_lo[i] >= 1 - 1e-9 && P.row_hi[i] >= 1;
            any |= assign[i];
        }
        if (!any || !detail::disjoint_rows(P, assign)) continue;
        // runs in the block: per column its first and last block row and count
        std::vector<int> first(P.n, -1), last(P.n, -1), cnt(P.n, 0);
        std::vector<double> v0(P.n, 0.0);
        for (int t = lo; t <= hi; ++t)
            for (int e = P.rstart[t]; e < P.rstart[t + 1]; ++e) {
                const int j = P.col[e];
                if (first[j] < 0) first[j] = t, v0[j] = P.val[e];
                last[j] = t, ++cnt[j];
            }
        bool ok = true;
        auto S = std::make_shared<IntervalStructure>();
        S->start.assign(P.n, -1), S->end.assign(P.n, -1), S->coef.assign(P.n, 0.0);
        for (int j = 0; j < P.n && ok; ++j) {
            if (cnt[j] == 0) continue;
            if (last[j] - first[j] + 1 != cnt[j]) ok = false;
            S->start[j] = first[j], S->end[j] = last[j], S->coef[j] = v0[j];
        }
        if (!ok) continue;
        for (int j = 0; j < P.n && ok; ++j)
            if (cnt[j] && S->coef[j] <= 0) ok = false;
        if (!ok) continue;
        bool complete = true;
        for (int r = 0; r < P.m && complete; ++r) {
            if (!assign[r]) continue;
            // the job's placements: its columns not fixed at 0, or the one
            // fixed at 1 (the list schedule picks among them by cost)
            std::vector<int> cj;
            int fixed1 = -1;
            for (int e = P.rstart[r]; e < P.rstart[r + 1]; ++e) {
                const int j = P.col[e];
                if (S->start[j] < 0 || P.ub[j] < 0.5) continue;
                if (P.lb[j] > 0.5) fixed1 = j;
                cj.push_back(j);
            }
            if (fixed1 >= 0) cj.assign(1, fixed1);
            if (cj.empty()) {
                complete = false;
                break;
            }
            std::stable_sort(cj.begin(), cj.end(), [&](int a, int b) {
                if (S->start[a] != S->start[b]) return S->start[a] < S->start[b];
                return P.c[a] < P.c[b];
            });
            double len = 0.0;
            std::vector<double> st, cc;
            for (int j : cj) len += S->end[j] - S->start[j] + 1, st.push_back(S->start[j]), cc.push_back(P.c[j]);
            S->p.push_back(len / cj.size());
            S->w.push_back(detail::slope(st, cc));
            S->job_cols.push_back(std::move(cj));
        }
        if (!complete) continue;
        S->blk_lo = lo, S->blk_hi = hi;
        S->cap.assign(P.row_hi.begin() + lo, P.row_hi.begin() + hi + 1);
        return S;
    }
    return nullptr;
}

// scheduling.detect_flow_structure
inline std::shared_ptr<const FlowStructure> detect_flow_structure(const MipModel& P) {
    if (P.m == 0 || P.nnz() == 0) return nullptr;
    const detail::RowKinds rk = detail::row_kinds(P);
    std::vector<char> assign(P.m), flow(P.m);
    bool anyf = false, anya = false;
    for (int i = 0; i < P.m; ++i) {
        const double hi = P.row_hi[i];
        const bool eq = P.row_lo[i] == hi && std::isfinite(hi) && std::fabs(hi - std::nearbyint(hi)) < 1e-9;
        assign[i] = rk.one[i] && rk.allbin[i] && P.row_len(i) > 0 && P.row_lo[i] >= 1 - 1e-9 && hi >= 1 && !eq;
        flow[i] = eq && rk.unit[i] && !assign[i];
        anyf |= flow[i], anya |= assign[i];
    }
    if (!anyf || !anya || !detail::disjoint_rows(P, assign)) return nullptr;
    auto S = std::make_shared<FlowStructure>();
    S->job_of.assign(P.n, -1);
    int nj = 0;
    for (int r = 0; r < P.m; ++r) {
        if (!assign[r]) continue;
        for (int e = P.rstart[r]; e < P.rstart[r + 1]; ++e) S->job_of[P.col[e]] = nj;
        ++nj;
    }
    std::vector<int> frow, fidx(P.m, -1);
    for (int i = 0; i < P.m; ++i)
        if (flow[i]) fidx[i] = (int)frow.size(), frow.push_back(i);
    const int nf = (int)frow.size();
    // each column's flow entries: one +1 (tail), one -1 (head)
    const Csc& C = P.csc();
    S->tail.assign(P.n, -1), S->head.assign(P.n, -1);
    std::vector<int> cols;
    for (int j = 0; j < P.n; ++j) {
        int k = 0, r[2] = {-1, -1};
        double a[2] = {0, 0};
        for (int e = C.start[j]; e < C.start[j + 1]; ++e) {
            const int f = fidx[C.row[e]];
            if (f < 0) continue;
            if (k < 2) r[k] = f, a[k] = C.val[e];
            ++k;
        }
        if (k == 0) continue;
        if (k != 2 || a[0] + a[1] != 0) return nullptr;
        S->tail[j] = a[0] > 0 ? r[0] : r[1];
        S->head[j] = a[0] > 0 ? r[1] : r[0];
        cols.push_back(j);
    }
    for (int j = 0; j < P.n; ++j) {
        if (S->job_of[j] >= 0 && S->tail[j] < 0) return nullptr;   // a job column off the network
        if (S->job_of[j] < 0 && S->tail[j] >= 0 && P.integer[j] && P.ub[j] < 1) return nullptr;
    }
    // topological order (Kahn), ties by row index
    std::vector<int> indeg(nf, 0);
    std::vector<std::vector<int>> succ(nf);
    for (int j : cols) ++indeg[S->head[j]], succ[S->tail[j]].push_back(S->head[j]);
    std::priority_queue<int, std::vector<int>, std::greater<int>> ready;
    for (int v = 0; v < nf; ++v)
        if (indeg[v] == 0) ready.push(v);
    std::vector<int> rank(nf, -1);
    int k = 0;
    while (!ready.empty()) {
        const int v = ready.top();
        ready.pop();
        rank[v] = k++;
        for (int u : succ[v])
            if (--indeg[u] == 0) ready.push(u);
    }
    if (k < nf) return nullptr;   // a cycle: not a time network
    for (int j : cols) S->tail[j] = rank[S->tail[j]], S->head[j] = rank[S->head[j]];
    S->supply.assign(nf, 0.0);
    for (int f = 0; f < nf; ++f) S->supply[rank[f]] = P.row_hi[frow[f]];
    for (double v : S->supply)
        if (std::fabs(v - std::nearbyint(v)) > 1e-9) return nullptr;
    for (double& v : S->supply) v = std::nearbyint(v);
    S->out_jobs.assign(nf, {}), S->out_idle.assign(nf, {});
    for (int j : cols) (S->job_of[j] >= 0 ? S->out_jobs : S->out_idle)[S->tail[j]].push_back(j);
    for (auto& o : S->out_idle)
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return S->head[a] < S->head[b]; });
    S->job_cols.assign(nj, {});
    for (int j = 0; j < P.n; ++j)
        if (S->job_of[j] >= 0) S->job_cols[S->job_of[j]].push_back(j);
    for (const auto& cj : S->job_cols) {
        if (cj.empty()) return nullptr;
        double len = 0.0;
        std::vector<double> st, cc;
        for (int j : cj) len += S->head[j] - S->tail[j], st.push_back(S->tail[j]), cc.push_back(P.c[j]);
        S->p.push_back(len / cj.size());
        S->w.push_back(detail::slope(st, cc));
    }
    return S;
}

// scheduling.detect: the interval structure over the blocks, else arc flow
inline ScheduleStructure detect_schedule(const MipModel& P, const std::vector<std::pair<int, int>>& blocks) {
    ScheduleStructure s;
    if (!blocks.empty()) s.interval = detect_interval_structure(P, blocks);
    if (!s.interval) s.flow = detect_flow_structure(P);
    return s;
}

// ------------------------------------------------------------- schedules
// scheduling.schedule: the 0/1 point, or false when a job fits nowhere
inline bool interval_schedule(const MipModel& P, const IntervalStructure& S, const std::vector<int>& order,
                              std::vector<double>& x, double tol = 1e-9) {
    std::vector<double> cap = S.cap;
    const int base = S.blk_lo, T = (int)cap.size();
    x.assign(P.n, 0.0);
    std::vector<int> shortp(T + 1);
    std::vector<double> vals;
    for (int k : order) {
        const std::vector<int>& cj = S.job_cols[k];
        vals.clear();
        for (int j : cj) vals.push_back(S.coef[j]);
        std::sort(vals.begin(), vals.end());
        vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
        int best = -1;
        for (double vv : vals) {
            shortp[0] = 0;
            for (int t = 0; t < T; ++t) shortp[t + 1] = shortp[t] + (cap[t] < vv - tol);
            for (size_t q = 0; q < cj.size(); ++q) {
                const int j = cj[q];
                if (S.coef[j] != vv) continue;
                if (shortp[S.end[j] - base + 1] - shortp[S.start[j] - base] != 0) continue;
                // cheapest fitting (ties: earliest, by the job's column order)
                if (best < 0 || P.c[j] < P.c[cj[best]] || (P.c[j] == P.c[cj[best]] && (int)q < best)) best = (int)q;
            }
        }
        if (best < 0) return false;
        const int j = cj[best];
        x[j] = 1.0;
        for (int t = S.start[j] - base; t <= S.end[j] - base; ++t) cap[t] -= S.coef[j];
    }
    return true;
}

namespace detail {

inline std::unordered_map<int, int> chain(const FlowStructure& S, const std::vector<int>& nxt, int u) {
    std::unordered_map<int, int> out;
    int k = 0;
    while (u >= 0 && !out.count(u)) out[u] = k++, u = nxt[u];
    return out;
}

}  // namespace detail

// scheduling.flow_schedule_serial
inline bool flow_schedule_serial(const MipModel& P, const FlowStructure& S, const std::vector<int>& order,
                                 std::vector<double>& x) {
    const int nf = (int)S.supply.size();
    std::vector<int> nxt(nf, -1);
    for (int v = 0; v < nf; ++v)
        if (!S.out_idle[v].empty()) nxt[v] = S.head[S.out_idle[v][0]];
    std::vector<int> ends;
    for (int v = 0; v < nf; ++v)
        for (int t = 0; t < (int)S.supply[v]; ++t) ends.push_back(v);
    x.assign(P.n, 0.0);
    std::vector<std::unordered_map<int, int>> reach;
    for (int u : ends) reach.push_back(detail::chain(S, nxt, u));
    std::vector<int> cj;
    for (int j : order) {
        cj = S.job_cols[j];
        std::stable_sort(cj.begin(), cj.end(), [&](int a, int b) { return P.c[a] < P.c[b]; });
        int best = -1, bm = -1;
        for (int c : cj) {
            const int t = S.tail[c];
            int pick = -1, steps = 0;
            for (size_t i = 0; i < reach.size(); ++i) {
                auto it = reach[i].find(t);
                if (it != reach[i].end() && (pick < 0 || it->second < steps)) pick = (int)i, steps = it->second;
            }
            if (pick >= 0) {
                best = c, bm = pick;
                break;
            }
        }
        if (best < 0) return false;
        int u = ends[bm];
        const int t = S.tail[best];
        while (u != t) {   // idle along the chain
            const int a = S.out_idle[u][0];
            x[a] += 1.0;
            u = S.head[a];
        }
        x[best] += 1.0;
        ends[bm] = S.head[best];
        reach[bm] = detail::chain(S, nxt, ends[bm]);
    }
    for (int u : ends) {   // idle to the sink
        while (!S.out_idle[u].empty()) {
            const int a = S.out_idle[u][0];
            x[a] += 1.0;
            u = S.head[a];
        }
        if (S.supply[u] >= 0 && !S.out_jobs[u].empty()) return false;
    }
    for (int j = 0; j < P.n; ++j)
        if (x[j] > P.ub[j] + 1e-9) return false;
    return true;
}

// scheduling.flow_schedule_nondelay
inline bool flow_schedule_nondelay(const MipModel& P, const FlowStructure& S, const std::vector<int>& order,
                                   std::vector<double>& x) {
    const int nj = (int)S.job_cols.size(), nf = (int)S.supply.size();
    std::vector<int> prio(nj);
    for (int k = 0; k < (int)order.size(); ++k) prio[order[k]] = k;
    std::vector<long long> tokens(nf);
    for (int v = 0; v < nf; ++v) tokens[v] = (long long)std::max(S.supply[v], 0.0);
    std::vector<char> done(nj, 0);
    x.assign(P.n, 0.0);
    for (int v = 0; v < nf; ++v) {
        const long long k = tokens[v];
        for (long long t = 0; t < k; ++t) {
            int best = -1, bp = nj;
            for (int c : S.out_jobs[v]) {
                const int j = S.job_of[c];
                if (!done[j] && prio[j] < bp) best = c, bp = prio[j];
            }
            if (best < 0) {
                if (S.out_idle[v].empty()) break;   // a sink (or a dead end)
                best = S.out_idle[v][0];
            } else {
                done[S.job_of[best]] = 1;
            }
            x[best] += 1.0;
            ++tokens[S.head[best]];
            --tokens[v];
        }
    }
    for (char d : done)
        if (!d) return false;
    for (int j = 0; j < P.n; ++j)
        if (x[j] > P.ub[j] + 1e-9) return false;
    return true;
}

// scheduling.flow_schedule: the better of the two
inline bool flow_schedule(const MipModel& P, const FlowStructure& S, const std::vector<int>& order,
                          std::vector<double>& x) {
    std::vector<double> y;
    bool found = false;
    double bv = INFINITY;
    for (int k = 0; k < 2; ++k) {
        const bool ok = k == 0 ? flow_schedule_serial(P, S, order, y) : flow_schedule_nondelay(P, S, order, y);
        if (!ok) continue;
        const double v = P.objective(y.data()) - P.offset;
        if (v < bv) bv = v, x = y, found = true;
    }
    return found;
}

inline bool run_schedule(const MipModel& P, const ScheduleStructure& S, const std::vector<int>& order,
                         std::vector<double>& x) {
    return S.interval ? interval_schedule(P, *S.interval, order, x) : flow_schedule(P, *S.flow, order, x);
}

// ---------------------------------------------------------------- orders
namespace detail {

inline std::vector<double> smith(const std::vector<double>& p, const std::vector<double>& w) {
    std::vector<double> s(p.size());
    for (size_t k = 0; k < p.size(); ++k) s[k] = p[k] / (w[k] > 0 ? w[k] : 1e-12);
    return s;
}

// LP mean start and alpha-points of a job: st and x over its columns,
// ordered by start (searchsorted left on the cumulative mass)
inline void lp_points(const std::vector<double>& st, const std::vector<double>& xv, const double* alphas, int na,
                      double& mean, double* apt) {
    double tot = 0.0, dot = 0.0;
    for (size_t t = 0; t < st.size(); ++t) tot += xv[t], dot += xv[t] * st[t];
    // on a 1e-9 grid, so rounding-level differences tie (scheduling._grid)
    mean = tot > 0 ? std::nearbyint(dot / tot * 1e9) * 1e-9 : st[0];
    std::vector<double> cum(st.size());
    double run = 0.0;
    for (size_t t = 0; t < st.size(); ++t) run += xv[t], cum[t] = tot > 0 ? run / tot : 1.0;
    for (int a = 0; a < na; ++a) {
        const size_t k = std::lower_bound(cum.begin(), cum.end(), alphas[a] - 1e-12) - cum.begin();
        apt[a] = st[std::min(k, st.size() - 1)];
    }
}

}  // namespace detail

// scheduling.orders: from the LP point when given, plus the LP-free ones
inline std::vector<std::vector<int>> schedule_orders(const ScheduleStructure& S, const double* x) {
    std::vector<std::vector<int>> out;
    const int nj = S.jobs();
    if (S.interval) {
        const IntervalStructure& I = *S.interval;
        const std::vector<double> sm = detail::smith(I.p, I.w);
        if (x) {
            const double alphas[3] = {0.5, 0.2, 0.8};
            std::vector<double> means(nj);
            std::vector<std::vector<double>> apts(3, std::vector<double>(nj));
            std::vector<double> st, xv;
            for (int k = 0; k < nj; ++k) {
                st.clear(), xv.clear();
                for (int j : I.job_cols[k]) st.push_back(I.start[j]), xv.push_back(std::max(x[j], 0.0));
                double apt[3];
                detail::lp_points(st, xv, alphas, 3, means[k], apt);
                for (int a = 0; a < 3; ++a) apts[a][k] = apt[a];
            }
            out.push_back(detail::lexsort2(means, sm));
            for (int a = 0; a < 3; ++a) out.push_back(detail::lexsort2(apts[a], means));
        }
        if (nj > 1) {
            std::vector<double> first(nj);
            for (int k = 0; k < nj; ++k) first[k] = I.start[I.job_cols[k][0]];
            out.push_back(detail::lexsort2(sm, first));
            out.push_back(detail::lexsort2(first, sm));
        } else {
            out.push_back(std::vector<int>(nj, 0));
        }
        return out;
    }
    const FlowStructure& F = *S.flow;
    if (nj <= 1) return {std::vector<int>(nj, 0)};
    const std::vector<double> sm = detail::smith(F.p, F.w);
    std::vector<double> first(nj);
    for (int k = 0; k < nj; ++k) {
        int t = F.tail[F.job_cols[k][0]];
        for (int j : F.job_cols[k]) t = std::min(t, F.tail[j]);
        first[k] = t;
    }
    if (x) {
        const double alpha = 0.5;
        std::vector<double> means(nj), a5(nj), st, xv;
        for (int k = 0; k < nj; ++k) {
            std::vector<int> cj = F.job_cols[k];
            std::stable_sort(cj.begin(), cj.end(), [&](int a, int b) { return F.tail[a] < F.tail[b]; });
            st.clear(), xv.clear();
            for (int j : cj) st.push_back(F.tail[j]), xv.push_back(std::max(x[j], 0.0));
            detail::lp_points(st, xv, &alpha, 1, means[k], &a5[k]);
        }
        out.push_back(detail::lexsort2(means, sm));
        out.push_back(detail::lexsort2(a5, means));
    }
    out.push_back(detail::lexsort2(sm, first));
    out.push_back(detail::lexsort2(first, sm));
    return out;
}

// scheduling.best_schedule: the best feasible schedule over the orders,
// then insertion local search (one job 1 or 3 places earlier or later) on
// the best order until no move improves, max_evals schedules or the deadline
inline bool best_schedule(const MipModel& P, const ScheduleStructure& S, const std::vector<std::vector<int>>& orders,
                          const Budget& deadline, bool improve, int max_evals, std::vector<double>& best_x,
                          double& best_v, double stop_at = -INFINITY) {
    // stop_at: a value (objective with offset) at which the schedule is
    // proven optimal (the root bound within the gap): no improvement past it
    auto done = [&] { return best_v + P.offset <= stop_at; };
    std::vector<double> x;
    std::vector<int> best_o;
    best_v = INFINITY;
    bool found = false;
    auto value = [&](const std::vector<double>& y) { return P.objective(y.data()) - P.offset; };
    for (const auto& o : orders) {
        if (!run_schedule(P, S, o, x) || !P.feasible(x.data(), 1e-6, 1e-6)) continue;
        const double v = value(x);
        if (v < best_v) best_x = x, best_v = v, best_o = o, found = true;
        if (found && done()) break;
    }
    if (!found || !improve || done()) return found;
    const int n = (int)best_o.size();
    bool improved = true;
    int evals = 0;
    // an evaluation: a schedule over the order and a feasibility check
    const long long eval_work = 4 * (long long)P.nnz() / 3 + P.n;
    while (improved && !deadline.over() && evals < max_evals) {
        improved = false;
        for (int i = 0; i < n; ++i) {
            if (deadline.over() || evals >= max_evals) break;
            for (int d : {-1, 1, -3, 3}) {
                const int k = i + d;
                if (k < 0 || k >= n) continue;
                std::vector<int> o = best_o;
                const int job = o[i];
                o.erase(o.begin() + i);
                o.insert(o.begin() + k, job);
                ++evals, add_work(eval_work);
                if (!run_schedule(P, S, o, x)) continue;
                const double v = value(x);
                if (v < best_v - 1e-9 && P.feasible(x.data(), 1e-6, 1e-6)) {
                    best_x = x, best_v = v, best_o = std::move(o), improved = true;
                    break;
                }
            }
            if (done()) {
                improved = false;
                break;
            }
        }
    }
    return true;
}

}  // namespace fedmip
