// MIP presolve and postsolve, the C++ side of fedhpc.mip.presolve (the
// reference; its notes describe the reductions). Each round applies, until
// nothing changes (or max_rounds):
//
//  1. fixed columns leave (activity into the row bounds, cost into the offset);
//     empty rows leave (or prove infeasibility);
//  2. empty columns are fixed at their cost-best bound;
//  3. singleton rows become bounds;
//  4. propagation tightens bounds; rows whose activity range lies inside
//     their bounds leave;
//  5. dual fixing (no row locks the column's preferred direction);
//  6. coefficient tightening on one-sided rows over binaries (Savelsbergh);
//  7. parallel rows keep one copy with the intersected bounds;
//  8. doubleton equations substitute one column (batched, disjoint pairs);
//  9. implied-free continuous column singletons in equalities leave with
//     their row (their cost moves onto the row's other columns);
// 10. probing on binaries within a work budget (once).
//
// 1-7 and 10 fix, tighten or delete; 8 and 9 push affine records
// x_j = const + sum coef_k x_k replayed in reverse by Postsolve::expand.
// Rows are kept sorted by column, so the reduced model is canonical.
#pragma once

#include <algorithm>
#include <cstring>
#include <functional>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "model.hpp"
#include "propagate.hpp"
#include "cliques.hpp"

namespace fedmip {

struct Postsolve {
    int n_original = 0;
    std::vector<int> kept_cols, kept_rows;   // reduced column k is original kept_cols[k]
    std::vector<double> fixed_value;         // value of every original column not kept
    struct Sub {
        int j;
        std::vector<int> cols;   // original column ids
        std::vector<double> coef;
        double cst;
        // 0: x_j = cst + coef' x[cols]. 1: parallel columns merged, x_t +
        // x_j became x_t (t = cols[0]; coef = t's and j's bounds before):
        // split back, t as far as its bounds allow after j's lower bound
        int kind = 0;
    };
    std::vector<Sub> stack;   // substitutions in the order applied

    static Postsolve identity(int n, int m) {
        Postsolve p;
        p.n_original = n;
        p.kept_cols.resize(n), p.kept_rows.resize(m);
        std::iota(p.kept_cols.begin(), p.kept_cols.end(), 0);
        std::iota(p.kept_rows.begin(), p.kept_rows.end(), 0);
        p.fixed_value.assign(n, 0.0);
        return p;
    }
    std::vector<double> expand(const std::vector<double>& xr) const {
        std::vector<double> x = fixed_value;
        for (size_t k = 0; k < kept_cols.size(); ++k) x[kept_cols[k]] = xr[k];
        for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
            if (it->kind == 1) {
                const int t = it->cols[0];
                const double z = x[t];
                const double xt = std::min(it->coef[1], std::max(it->coef[0], z - it->coef[2]));
                x[t] = xt, x[it->j] = z - xt;
                continue;
            }
            double v = 0.0;
            for (size_t t = 0; t < it->cols.size(); ++t) v += it->coef[t] * x[it->cols[t]];
            x[it->j] = it->cst + v;
        }
        return x;
    }
    std::vector<double> restrict_(const std::vector<double>& x) const {
        // merged columns: the kept one holds their sum (in the order merged:
        // a column merged into another was never a target itself afterwards)
        std::vector<double> y(x);
        for (const Sub& s : stack)
            if (s.kind == 1) y[s.cols[0]] += y[s.j];
        std::vector<double> r(kept_cols.size());
        for (size_t k = 0; k < kept_cols.size(); ++k) r[k] = y[kept_cols[k]];
        return r;
    }
};

#define FEDMIP_PRESOLVE_STAT_FIELDS(X)                                                                  \
    X(rounds) X(fixed_cols) X(removed_rows) X(singleton_rows) X(dual_fixed) X(coef_tightened)           \
    X(bounds_tightened) X(parallel_rows) X(doubletons) X(free_singletons) X(aggregated) X(probed) X(probe_fixed)      \
    X(probe_tightened) X(probe_substituted) X(parallel_cols) X(enumerated) X(enum_tightened) X(enum_substituted) X(clique_lifted) X(clique_rows_removed) X(clique_fixed)

struct PresolveStats {
#define FEDMIP_FIELD(f) long long f = 0;
    FEDMIP_PRESOLVE_STAT_FIELDS(FEDMIP_FIELD)
#undef FEDMIP_FIELD
    double seconds = 0.0;
    std::string status = "reduced";   // or "infeasible", "unbounded"
    std::vector<std::string> notes;
};

#define FEDMIP_PRESOLVE_OPTION_FIELDS(X)                                                                \
    X(int, max_rounds) X(double, feas_tol) X(bool, tighten_coefficients) X(bool, parallel_rows)         \
    X(bool, doubletons) X(bool, free_singletons) X(bool, aggregate) X(bool, probing) X(bool, probe_substitute) X(bool, parallel_cols) X(bool, enumerate) X(bool, clique_merge) X(double, clique_seconds) X(int, enum_max_rows) X(int, enum_max_fails) X(long long, enum_budget) X(double, enum_seconds) X(long long, probe_budget)            \
    X(double, max_ratio)

struct PresolveOptions {
    int max_rounds = 200;   // rounds are cheap; doubletons chain over many (physiciansched6-2: 52)
    double feas_tol = 1e-9;
    bool tighten_coefficients = true, parallel_rows = true, doubletons = true, free_singletons = true;
    bool aggregate = true;   // implied-free continuous columns in a few rows (aggregate())
    bool probing = true;
    long long probe_budget = 2000000;   // propagator entry visits
    bool probe_substitute = true;       // binaries probing ties together substituted out
    bool parallel_cols = true;          // identical columns of equal cost merged
    bool enumerate = true;              // enumeration of short binary rows
    // set-packing rows extended by the clique table, subsumed ones dropped (HiGHS's
    // clique merging; ns1116954: 5875 rows dropped, FJ finds the zero-cost point)
    bool clique_merge = true;
    double clique_seconds = 2.0;        // its time (ns1760995, 506k rows: unbounded before)
    int enum_max_rows = 20000, enum_max_fails = 50;   // rows tried per call; consecutive rows finding nothing
    long long enum_budget = 2000000000;   // propagator entry visits per call
    double enum_seconds = 10.0;         // enumeration time over all calls (ex9 needs 4.4 s; the solver caps it at 15 % of its limit)
    double max_ratio = 1e3;             // largest |a_i / a_j| a doubleton substitution accepts
};

inline bool set_option(PresolveOptions& o, const std::string& name, double v) {
#define FEDMIP_SET(T, f)         \
    if (name == #f) {            \
        o.f = static_cast<T>(v); \
        return true;             \
    }
    FEDMIP_PRESOLVE_OPTION_FIELDS(FEDMIP_SET)
#undef FEDMIP_SET
    return false;
}

struct PresolveResult {
    MipModel reduced;   // valid when stats.status == "reduced"
    Postsolve post;
    PresolveStats stats;
};

namespace presolve_detail {

using Entry = std::pair<int, double>;
using Row = std::vector<Entry>;

class Presolver {
public:
    Presolver(const MipModel& P, const PresolveOptions& o) : P0_(P), o_(o) {
        m_ = P.m, n_ = P.n;
        R_.resize(m_);
        for (int i = 0; i < m_; ++i) {
            for (int e = P.rstart[i]; e < P.rstart[i + 1]; ++e) R_[i].push_back({P.col[e], P.val[e]});
            std::sort(R_[i].begin(), R_[i].end(), [](const Entry& a, const Entry& b) { return a.first < b.first; });
        }
        row_lo_ = P.row_lo, row_hi_ = P.row_hi, lb_ = P.lb, ub_ = P.ub, c_ = P.c, int_ = P.integer;
        offset_ = P.offset;
        col_alive_.assign(n_, 1), row_alive_.assign(m_, 1);
        fixed_.assign(n_, 0.0);
        for (int j = 0; j < n_; ++j)
            if (int_[j]) {
                if (std::isfinite(lb_[j])) lb_[j] = std::ceil(lb_[j] - 1e-9);
                if (std::isfinite(ub_[j])) ub_[j] = std::floor(ub_[j] + 1e-9);
            }
    }

    PresolveResult run() {
        const auto t0 = Clock::now();
        bool probed_once = false, merged_once = false;
        int enum_calls = 0;
        std::string status = "reduced";
        for (int rnd = 0; rnd < o_.max_rounds && status == "reduced"; ++rnd) {
            st_.rounds = rnd + 1;
            bool changed = false;
            build_cur();
            // --- 1. fixed columns
            {
                std::vector<int> fx;
                for (int j = 0; j < n_; ++j)
                    if (col_alive_[j] && lb_[j] == ub_[j]) fx.push_back(j);
                if (!fx.empty()) {
                    std::vector<double> act(m_, 0.0);
                    std::vector<char> isfx(n_, 0);
                    for (int j : fx) isfx[j] = 1;
                    for (int i = 0; i < m_; ++i)
                        for (const Entry& e : cur_[i])
                            if (isfx[e.first]) act[i] += e.second * lb_[e.first];
                    for (int i = 0; i < m_; ++i) row_lo_[i] -= act[i], row_hi_[i] -= act[i];
                    double off = 0.0;
                    for (int j : fx) off += c_[j] * lb_[j], fixed_[j] = lb_[j], col_alive_[j] = 0;
                    offset_ += off;
                    st_.fixed_cols += (long long)fx.size();
                    changed = true;
                    build_cur();
                }
            }
            // --- empty rows
            for (int i = 0; i < m_; ++i) {
                if (!row_alive_[i] || !cur_[i].empty()) continue;
                const double lo = row_lo_[i], hi = row_hi_[i];
                if (lo > o_.feas_tol * (1 + std::fabs(lo)) || hi < -o_.feas_tol * (1 + std::fabs(hi))) {
                    status = "infeasible";
                    break;
                }
                row_alive_[i] = 0, ++st_.removed_rows, changed = true;
            }
            if (status != "reduced") break;
            // --- 2. empty columns
            {
                std::vector<int> cnt(n_, 0);
                for (int i = 0; i < m_; ++i)
                    for (const Entry& e : cur_[i]) ++cnt[e.first];
                for (int j = 0; j < n_ && status == "reduced"; ++j) {
                    if (!col_alive_[j] || cnt[j]) continue;
                    double v;
                    if (c_[j] > 0) v = lb_[j];
                    else if (c_[j] < 0) v = ub_[j];
                    else v = std::isfinite(lb_[j]) ? lb_[j] : (std::isfinite(ub_[j]) ? ub_[j] : 0.0);
                    if (!std::isfinite(v)) {
                        status = "unbounded";
                        break;
                    }
                    fixed_[j] = v, offset_ += c_[j] * v, col_alive_[j] = 0, ++st_.fixed_cols, changed = true;
                }
            }
            if (status != "reduced") break;
            // --- 3. singleton rows -> bounds
            for (int i = 0; i < m_ && status == "reduced"; ++i) {
                if (!row_alive_[i] || cur_[i].size() != 1) continue;
                const int j = cur_[i][0].first;
                const double a = cur_[i][0].second;
                double lo = row_lo_[i] / a, hi = row_hi_[i] / a;
                if (a < 0) std::swap(lo, hi);
                if (int_[j]) {
                    if (std::isfinite(lo)) lo = std::ceil(lo - 1e-9);
                    if (std::isfinite(hi)) hi = std::floor(hi + 1e-9);
                }
                if (lo > lb_[j]) lb_[j] = lo;
                if (hi < ub_[j]) ub_[j] = hi;
                if (lb_[j] > ub_[j] + o_.feas_tol * (1 + std::fabs(ub_[j]))) {
                    status = "infeasible";
                    break;
                }
                ub_[j] = std::max(ub_[j], lb_[j]);
                row_alive_[i] = 0, ++st_.singleton_rows, changed = true;
            }
            if (status != "reduced") break;
            if (changed) continue;   // restart the round on the smaller problem
            // --- 4. propagation and redundant rows; 5. dual fixing
            {
                Sub sub = make_sub();
                Propagator prop(sub.m, sub.n, sub.rstart, sub.col, sub.val, sub.lo, sub.hi, sub.integer);
                prop.opt.feas_tol = 1e-7;
                prop.reset(sub.lb.data(), sub.ub.data());
                if (!prop.propagate_all(10)) {
                    status = "infeasible";
                    break;
                }
                const std::vector<double>& nl = prop.lb();
                const std::vector<double>& nu = prop.ub();
                long long nt = 0;
                for (int k = 0; k < sub.n; ++k) nt += (nl[k] > sub.lb[k]) + (nu[k] < sub.ub[k]);
                if (nt) {
                    st_.bounds_tightened += nt;
                    for (int k = 0; k < sub.n; ++k) lb_[sub.cols[k]] = nl[k], ub_[sub.cols[k]] = nu[k];
                    changed = true;
                }
                std::vector<double> mina(sub.m), maxa(sub.m);
                prop.activity_bounds(mina.data(), maxa.data());
                const double tol = 1e-9;
                for (int r = 0; r < sub.m; ++r) {
                    const double lo = sub.lo[r], hi = sub.hi[r];
                    if (mina[r] >= lo - tol * (1 + std::fabs(lo)) && maxa[r] <= hi + tol * (1 + std::fabs(hi))) {
                        row_alive_[sub.rows[r]] = 0, ++st_.removed_rows, changed = true;
                    }
                }
                // dual fixing over sub's rows (those just found redundant included)
                std::vector<int> down(sub.n, 0), up(sub.n, 0);
                for (int r = 0; r < sub.m; ++r) {
                    const bool flo = std::isfinite(sub.lo[r]), fhi = std::isfinite(sub.hi[r]);
                    for (int e = sub.rstart[r]; e < sub.rstart[r + 1]; ++e) {
                        const double a = sub.val[e];
                        const int k = sub.col[e];
                        if ((a > 0 && flo) || (a < 0 && fhi)) ++down[k];
                        if ((a > 0 && fhi) || (a < 0 && flo)) ++up[k];
                    }
                }
                std::vector<int> to_lb, to_ub;
                for (int k = 0; k < sub.n; ++k) {
                    const int j = sub.cols[k];
                    const double cl = c_[j], l = lb_[j], u = ub_[j];
                    if ((down[k] == 0 && cl > 0 && !std::isfinite(l)) || (up[k] == 0 && cl < 0 && !std::isfinite(u))) {
                        st_.notes.push_back("a column's cost is unbounded along a lock-free direction");
                        status = "unbounded";
                        break;
                    }
                    const bool tl = down[k] == 0 && cl >= 0 && std::isfinite(l) && l < u;
                    const bool tu = !tl && up[k] == 0 && cl <= 0 && std::isfinite(u) && l < u;
                    if (tl) to_lb.push_back(j);
                    if (tu) to_ub.push_back(j);
                }
                if (status != "reduced") break;
                for (int j : to_lb) ub_[j] = lb_[j];
                for (int j : to_ub) lb_[j] = ub_[j];
                if (!to_lb.empty() || !to_ub.empty()) {
                    st_.dual_fixed += (long long)(to_lb.size() + to_ub.size());
                    changed = true;
                }
            }
            // --- 6. coefficient tightening (one-sided rows, binaries)
            if (o_.tighten_coefficients && !changed) {
                const long long k = tighten_coefficients();
                if (k) st_.coef_tightened += k, changed = true;
            }
            // --- 7. parallel rows
            if (o_.parallel_rows && !changed) {
                const long long k = parallel_rows();
                if (k < 0) {
                    status = "infeasible";
                    break;
                }
                if (k) st_.parallel_rows += k, changed = true;
            }
            // --- 7b. parallel columns (identical, of equal cost and type):
            //         merged into one with the bounds summed (HiGHS's
            //         parallel columns; krka: 6435, physiciansched6-2: 30191)
            if (o_.parallel_cols && !changed) {
                const long long k = parallel_cols();
                if (k) st_.parallel_cols += k, changed = true;
            }
            // --- 8. doubleton equations
            if (o_.doubletons && !changed) {
                const long long k = doubletons();
                if (k < 0) {
                    status = "infeasible";
                    break;
                }
                if (k) st_.doubletons += k, changed = true;
            }
            // --- 9. implied-free continuous column singletons in equalities
            if (o_.free_singletons && !changed) {
                const long long k = free_singletons();
                if (k) st_.free_singletons += k, changed = true;
            }
            // --- 9b. implied-free continuous columns in a few rows,
            //         substituted out through an equality (aggregation)
            if (o_.aggregate && !changed) {
                const long long k = aggregate();
                if (k < 0) {
                    status = "infeasible";
                    break;
                }
                if (k) st_.aggregated += k, changed = true;
            }
            // --- 10b. enumeration of short binary rows (a few calls, each
            //          after the rest has settled)
            if (o_.enumerate && !changed && enum_calls < 3) {
                ++enum_calls;
                const long long r = enumerate_rows();
                if (r < 0) {
                    status = "infeasible";
                    break;
                }
                if (r) changed = true;
            }
            // --- 10. probing on binaries, once the rest is done
            if (o_.probing && !changed && !probed_once) {
                probed_once = true;
                const long long r = probe();
                if (r < 0) {
                    status = "infeasible";
                    break;
                }
                if (r) changed = true;
            }
            // --- 10c. clique merging, once, after probing (HiGHS: finaliseProbing)
            if (o_.clique_merge && !changed && probed_once && !merged_once) {
                merged_once = true;
                const long long r = clique_merge();
                if (r < 0) {
                    status = "infeasible";
                    break;
                }
                if (r) changed = true;
            }
            if (!changed) break;
        }
        st_.status = status;
        st_.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
        return finish();
    }

private:
    const MipModel& P0_;
    PresolveOptions o_;
    int m_, n_;
    std::vector<Row> R_, cur_;   // all entries / live ones (dead rows empty)
    std::vector<double> row_lo_, row_hi_, lb_, ub_, c_, fixed_;
    std::vector<char> int_, col_alive_, row_alive_;
    double offset_;
    std::vector<Postsolve::Sub> stack_;
    double enum_seconds_ = 0.0;   // enumeration's time so far
    PresolveStats st_;

    void build_cur() {
        cur_.assign(m_, {});
        for (int i = 0; i < m_; ++i) {
            if (!row_alive_[i]) continue;
            for (const Entry& e : R_[i])
                if (col_alive_[e.first]) cur_[i].push_back(e);
        }
    }

    // the live rows and columns renumbered (presolve's `sub`)
    struct Sub {
        int m = 0, n = 0;
        std::vector<int> rows, cols, rstart{0}, col;
        std::vector<double> val, lo, hi, lb, ub;
        std::vector<char> integer;
    };
    Sub make_sub() const {
        Sub s;
        std::vector<int> pos(n_, -1);
        for (int j = 0; j < n_; ++j)
            if (col_alive_[j]) pos[j] = (int)s.cols.size(), s.cols.push_back(j);
        for (int i = 0; i < m_; ++i) {
            if (!row_alive_[i]) continue;
            s.rows.push_back(i);
            for (const Entry& e : cur_[i]) s.col.push_back(pos[e.first]), s.val.push_back(e.second);
            s.rstart.push_back((int)s.col.size());
            s.lo.push_back(row_lo_[i]), s.hi.push_back(row_hi_[i]);
        }
        s.m = (int)s.rows.size(), s.n = (int)s.cols.size();
        for (int j : s.cols) s.lb.push_back(lb_[j]), s.ub.push_back(ub_[j]), s.integer.push_back(int_[j]);
        return s;
    }

    // ------------------------------------------------ coefficient tightening
    long long tighten_coefficients() {
        long long count = 0;
        std::vector<double> a;
        for (int i = 0; i < m_; ++i) {
            if (!row_alive_[i]) continue;
            const double lo = row_lo_[i], hi = row_hi_[i];
            if (std::isfinite(lo) == std::isfinite(hi)) continue;
            const double sgn = std::isfinite(hi) ? 1.0 : -1.0;   // sgn a x <= sgn bound
            double b = sgn > 0 ? hi : -lo;
            Row& row = R_[i];
            bool any_alive = false, fin = true;
            double maxact = 0.0;
            a.resize(row.size());
            for (size_t k = 0; k < row.size(); ++k) {
                const int j = row[k].first;
                a[k] = sgn * row[k].second;
                if (!col_alive_[j]) continue;
                any_alive = true;
                const double cont = a[k] > 0 ? a[k] * ub_[j] : a[k] * lb_[j];
                if (!std::isfinite(cont)) fin = false;
                maxact += cont;
            }
            if (!any_alive || !fin) continue;
            bool changed_row = false;
            for (size_t k = 0; k < row.size(); ++k) {
                const int j = row[k].first;
                if (!(col_alive_[j] && int_[j] && lb_[j] == 0 && ub_[j] == 1)) continue;
                if (a[k] > 0) {
                    const double rest = maxact - a[k];
                    if (rest < b - 1e-9) {
                        const double d = b - rest;
                        if (d < a[k] - 1e-12 && d > 1e-9) a[k] -= d, b -= d, maxact -= d, changed_row = true, ++count;
                    }
                } else if (a[k] < 0) {
                    // complemented: y' = 1 - y has coefficient -a_k > 0 (a big-M
                    // link x - M y <= 0 with x <= U becomes x - U y <= 0)
                    const double ak = -a[k], bp = b + ak, rest = maxact;
                    if (rest < bp - 1e-9) {
                        const double d = bp - rest;
                        if (d < ak - 1e-12 && d > 1e-9) a[k] += d, changed_row = true, ++count;
                    }
                }
            }
            if (changed_row) {
                for (size_t k = 0; k < row.size(); ++k) row[k].second = sgn * a[k];
                if (sgn > 0) row_hi_[i] = b;
                else row_lo_[i] = -b;
            }
        }
        return count;
    }

    // --------------------------------------------------------- parallel rows
    long long parallel_rows() {
        std::vector<int> rows;
        for (int i = 0; i < m_; ++i)
            if (row_alive_[i] && !cur_[i].empty()) rows.push_back(i);
        if (rows.size() < 2) return 0;
        // presolve._parallel_rows' hash of (columns, normalised coefficients),
        // numpy's int64 arithmetic (wrapping) reproduced in uint64
        std::vector<int64_t> key(rows.size());
        const uint64_t mask = (1ULL << 40) - 1;
        for (size_t t = 0; t < rows.size(); ++t) {
            const Row& r = cur_[rows[t]];
            const double scale = r[0].second;
            uint64_t h = 0;
            for (const Entry& e : r) {
                const int64_t q = (int64_t)std::nearbyint(e.second / scale * 1e6);
                h += ((uint64_t)(int64_t)e.first * 1000003ULL + (uint64_t)q * 7919ULL) & mask;
            }
            key[t] = (int64_t)(h * 131ULL + (uint64_t)r.size());
        }
        std::vector<int> order(rows.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return key[a] < key[b]; });
        long long removed = 0;
        std::unordered_map<int, int> keep_of;
        for (size_t t = 0; t + 1 < order.size(); ++t) {
            if (key[order[t]] != key[order[t + 1]]) continue;
            int r1 = rows[order[t]];
            const int r2 = rows[order[t + 1]];
            auto it = keep_of.find(r1);
            if (it != keep_of.end()) r1 = it->second;
            if (!(row_alive_[r1] && row_alive_[r2]) || r1 == r2) continue;
            const Row &a = cur_[r1], &b = cur_[r2];
            if (a.size() != b.size()) continue;
            bool same = true;
            for (size_t k = 0; k < a.size() && same; ++k) same = a[k].first == b[k].first;
            if (!same) continue;
            const double lam = b[0].second / a[0].second;   // row2 = lam row1
            for (size_t k = 0; k < a.size() && same; ++k)
                same = std::fabs(b[k].second - lam * a[k].second) <= 1e-14 + 1e-12 * std::fabs(lam * a[k].second);
            if (!same) continue;
            double lo2 = row_lo_[r2] / lam, hi2 = row_hi_[r2] / lam;
            if (lam < 0) std::swap(lo2, hi2);
            const double lo = std::max(row_lo_[r1], lo2), hi = std::min(row_hi_[r1], hi2);
            if (lo > hi + 1e-9 * (1 + std::fabs(hi))) return -1;
            row_lo_[r1] = lo, row_hi_[r1] = std::max(hi, lo);
            row_alive_[r2] = 0;
            keep_of[r2] = r1;
            ++removed;
        }
        return removed;
    }

    // ---------------------------------------------------------- substitution
    // x_e = const_e + sum coef x_keep for every e in subs, as A T (scipy's
    // product: per row, contributions in column order), row bounds shifted
    // by A t, costs moved by T' c and the offset by c't
    void substitute(const std::vector<Postsolve::Sub>& subs) {
        std::vector<int> sub_of(n_, -1);
        for (size_t s = 0; s < subs.size(); ++s) sub_of[subs[s].j] = (int)s;
        // order each substitution's terms by column, as T's CSR rows are
        std::vector<std::vector<Entry>> T(subs.size());
        for (size_t s = 0; s < subs.size(); ++s) {
            for (size_t t = 0; t < subs[s].cols.size(); ++t) T[s].push_back({subs[s].cols[t], subs[s].coef[t]});
            std::stable_sort(T[s].begin(), T[s].end(), [](const Entry& a, const Entry& b) { return a.first < b.first; });
        }
        std::vector<double> acc(n_, 0.0);
        std::vector<char> mark(n_, 0);
        std::vector<int> touched;
        for (int i = 0; i < m_; ++i) {
            Row& row = R_[i];
            bool hit = false;
            for (const Entry& e : row) hit |= sub_of[e.first] >= 0;
            if (!hit) continue;
            double shift = 0.0;
            for (const Entry& e : row) {
                const int s = sub_of[e.first];
                if (s < 0) {
                    if (!mark[e.first]) mark[e.first] = 1, touched.push_back(e.first);
                    acc[e.first] += e.second * 1.0;
                } else {
                    shift += e.second * subs[s].cst;
                    for (const Entry& t : T[s]) {
                        if (!mark[t.first]) mark[t.first] = 1, touched.push_back(t.first);
                        acc[t.first] += e.second * t.second;
                    }
                }
            }
            row_lo_[i] -= shift, row_hi_[i] -= shift;
            std::sort(touched.begin(), touched.end());
            row.clear();
            for (int j : touched) {
                if (std::fabs(acc[j]) >= 1e-12) row.push_back({j, acc[j]});
                acc[j] = 0.0, mark[j] = 0;
            }
            touched.clear();
        }
        double off = 0.0;
        for (const auto& s : subs) off += c_[s.j] * s.cst;
        offset_ += off;
        std::vector<double> c2(c_);
        for (const auto& s : subs) {
            c2[s.j] = 0.0;
            for (size_t t = 0; t < s.cols.size(); ++t) c2[s.cols[t]] += c_[s.j] * s.coef[t];
        }
        c_.swap(c2);
    }

    long long doubletons() {
        std::vector<int> cnt(n_, 0);
        for (int i = 0; i < m_; ++i)
            for (const Entry& e : cur_[i]) ++cnt[e.first];
        std::vector<char> used(n_, 0);
        std::vector<Postsolve::Sub> subs;
        std::vector<int> drop;
        for (int i = 0; i < m_; ++i) {
            if (!(row_alive_[i] && cur_[i].size() == 2 && row_lo_[i] == row_hi_[i] && std::isfinite(row_hi_[i])))
                continue;
            const int j = cur_[i][0].first, k = cur_[i][1].first;
            const double aj = cur_[i][0].second, ak = cur_[i][1].second, b = row_hi_[i];
            if (used[j] || used[k]) continue;
            int pe = -1, pq = -1;
            double pr = 0, ps = 0;
            const int E[2] = {j, k}, Q[2] = {k, j};
            const double AE[2] = {aj, ak}, AQ[2] = {ak, aj};
            for (int t = 0; t < 2; ++t) {
                const int e = E[t], q = Q[t];
                const double r = -AQ[t] / AE[t], sft = b / AE[t];
                if (!(1.0 / o_.max_ratio <= std::fabs(r) && std::fabs(r) <= o_.max_ratio) || cnt[e] > 200) continue;
                if (int_[e] && !(int_[q] && std::fabs(r - std::nearbyint(r)) < 1e-9 &&
                                 std::fabs(sft - std::nearbyint(sft)) < 1e-9))
                    continue;
                if (pe < 0 || (int_[pe] && !int_[e])) pe = e, pq = q, pr = r, ps = sft;
            }
            if (pe < 0) continue;
            // x_e = r x_q + sft in [lb_e, ub_e]  ->  bounds on x_q
            double lo = (lb_[pe] - ps) / pr, hi = (ub_[pe] - ps) / pr;
            if (pr < 0) std::swap(lo, hi);
            if (int_[pq]) {
                if (std::isfinite(lo)) lo = std::ceil(lo - 1e-9);
                if (std::isfinite(hi)) hi = std::floor(hi + 1e-9);
            }
            const double nl = std::max(lb_[pq], lo), nu = std::min(ub_[pq], hi);
            if (nl > nu + 1e-9 * (1 + std::fabs(nu))) return -1;
            lb_[pq] = nl, ub_[pq] = std::max(nu, nl);
            used[pe] = used[pq] = 1;
            subs.push_back({pe, {pq}, {pr}, ps});
            drop.push_back(i);
        }
        if (subs.empty()) return 0;
        substitute(subs);
        for (const auto& s : subs) col_alive_[s.j] = 0, stack_.push_back(s);
        for (int i : drop) row_alive_[i] = 0;
        return (long long)subs.size();
    }

    // HiGHS's aggregator / free column substitution (HPresolve), for
    // continuous columns in at most 4 rows: x_j = (b_i - sum_k a_ik x_k) /
    // a_ij from an equality row i whose other columns imply x_j's bounds
    // (so they can be dropped), replaced in j's other rows, row i dropped.
    // A batch keeps substitutions apart: a pivot row unmodified so far, no
    // substituted column in another's pivot row; a stable pivot (|a_ij| at
    // least 1 % of the row's largest) and a bounded fill.
    // neos-1445765: 19.6 k two-row columns.
    long long aggregate() {
        std::vector<std::vector<std::pair<int, double>>> rows_of(n_);
        for (int i = 0; i < m_; ++i)
            if (row_alive_[i])
                for (const Entry& e : cur_[i]) rows_of[e.first].push_back({i, e.second});
        std::vector<char> dirty(m_, 0), pinned(n_, 0), is_sub(n_, 0);
        std::vector<Postsolve::Sub> subs;
        std::vector<int> drop;
        for (int j = 0; j < n_; ++j) {
            if (!col_alive_[j] || int_[j] || pinned[j] || is_sub[j]) continue;
            const auto& rj = rows_of[j];
            if (rj.size() < 2 || rj.size() > 4) continue;
            int best = -1;
            double best_a = 0.0;
            size_t best_len = SIZE_MAX;
            for (auto [i, a] : rj) {
                if (dirty[i] || !(row_lo_[i] == row_hi_[i] && std::isfinite(row_hi_[i]))) continue;
                if (cur_[i].size() < 2 || cur_[i].size() > 64) continue;
                double amax = 0.0;
                for (const Entry& e : cur_[i]) amax = std::max(amax, std::fabs(e.second));
                if (std::fabs(a) < 0.01 * amax) continue;
                if (cur_[i].size() < best_len) best = i, best_a = a, best_len = cur_[i].size();
            }
            if (best < 0) continue;
            const int i = best;
            const double aj = best_a;
            // fill: each other row of j gets row i's other entries
            if ((long long)(rj.size() - 1) * (long long)(cur_[i].size() - 1) > 64) continue;
            std::vector<int> oc;
            std::vector<double> oa;
            bool clash = false;
            double mn = 0.0, mx = 0.0;
            for (const Entry& e : cur_[i]) {
                if (e.first == j) continue;
                if (is_sub[e.first]) clash = true;
                oc.push_back(e.first), oa.push_back(e.second);
                const double l = lb_[e.first], u = ub_[e.first];
                mn += e.second > 0 ? e.second * l : e.second * u;
                mx += e.second > 0 ? e.second * u : e.second * l;
            }
            if (clash || !std::isfinite(mn) || !std::isfinite(mx)) continue;
            // no other substitution of this batch may run through j's rows
            bool busy = false;
            for (auto [r, a] : rj) busy |= dirty[r];
            if (busy) continue;
            const double b = row_hi_[i];
            double lo = (b - mx) / aj, hi = (b - mn) / aj;
            if (aj < 0) std::swap(lo, hi);
            const double tol = 1e-9;
            if (lo < lb_[j] - tol * (1 + std::fabs(lb_[j])) || hi > ub_[j] + tol * (1 + std::fabs(ub_[j]))) continue;
            is_sub[j] = 1;
            for (auto [r, a] : rj) dirty[r] = 1;
            for (int k : oc) pinned[k] = 1;
            std::vector<double> cf(oa.size());
            for (size_t t = 0; t < oa.size(); ++t) cf[t] = -oa[t] / aj;
            subs.push_back({j, std::move(oc), std::move(cf), b / aj});
            drop.push_back(i);
        }
        if (subs.empty()) return 0;
        substitute(subs);
        for (const auto& sb : subs) col_alive_[sb.j] = 0, stack_.push_back(sb);
        for (int i : drop) row_alive_[i] = 0;
        return (long long)subs.size();
    }

    long long free_singletons() {
        std::vector<int> cnt(n_, 0), row_of(n_, -1);
        std::vector<double> a_of(n_, 0.0);
        for (int i = 0; i < m_; ++i)
            for (const Entry& e : cur_[i]) ++cnt[e.first], row_of[e.first] = i, a_of[e.first] = e.second;
        std::vector<char> used_row(m_, 0), is_sub(n_, 0);
        std::vector<Postsolve::Sub> subs;
        std::vector<int> drop;
        for (int j = 0; j < n_; ++j) {
            if (!(col_alive_[j] && !int_[j] && cnt[j] == 1)) continue;
            const int i = row_of[j];
            const double aj = a_of[j];
            if (used_row[i] || !(row_alive_[i] && row_lo_[i] == row_hi_[i] && std::isfinite(row_hi_[i]))) continue;
            std::vector<int> oc;
            std::vector<double> oa;
            bool clash = false;
            double mn = 0.0, mx = 0.0;
            for (const Entry& e : cur_[i]) {
                if (e.first == j) continue;
                if (is_sub[e.first]) clash = true;
                oc.push_back(e.first), oa.push_back(e.second);
                const double l = lb_[e.first], u = ub_[e.first];
                mn += e.second > 0 ? e.second * l : e.second * u;
                mx += e.second > 0 ? e.second * u : e.second * l;
            }
            if (oc.empty() || clash || !std::isfinite(mn) || !std::isfinite(mx)) continue;
            const double b = row_hi_[i];
            double lo = (b - mx) / aj, hi = (b - mn) / aj;
            if (aj < 0) std::swap(lo, hi);
            const double tol = 1e-9;
            if (lo < lb_[j] - tol * (1 + std::fabs(lb_[j])) || hi > ub_[j] + tol * (1 + std::fabs(ub_[j]))) continue;
            used_row[i] = 1, is_sub[j] = 1;
            std::vector<double> cf(oa.size());
            for (size_t t = 0; t < oa.size(); ++t) cf[t] = -oa[t] / aj;
            subs.push_back({j, std::move(oc), std::move(cf), b / aj});
            drop.push_back(i);
        }
        if (subs.empty()) return 0;
        substitute(subs);
        for (const auto& s : subs) col_alive_[s.j] = 0, stack_.push_back(s);
        for (int i : drop) row_alive_[i] = 0;
        return (long long)subs.size();
    }

    long long parallel_cols() {
        std::vector<std::vector<Entry>> C(n_);
        for (int i = 0; i < m_; ++i)
            for (const Entry& e : cur_[i]) C[e.first].push_back({i, e.second});
        std::vector<std::pair<uint64_t, int>> h;
        for (int j = 0; j < n_; ++j) {
            if (!col_alive_[j] || C[j].empty() || lb_[j] == ub_[j]) continue;
            uint64_t x = 1469598103934665603ULL ^ (uint64_t)int_[j];
            auto mix = [&](uint64_t v) { x = (x ^ v) * 1099511628211ULL; };
            double cj = c_[j];
            uint64_t cb;
            std::memcpy(&cb, &cj, 8);
            mix(cb);
            for (const Entry& e : C[j]) {
                uint64_t vb;
                double v = e.second;
                std::memcpy(&vb, &v, 8);
                mix((uint64_t)e.first), mix(vb);
            }
            h.push_back({x, j});
        }
        std::sort(h.begin(), h.end());
        std::vector<char> target(n_, 0);
        long long merged = 0;
        for (size_t a = 0; a < h.size();) {
            size_t b = a;
            while (b < h.size() && h[b].first == h[a].first) ++b;
            for (size_t p = a; p < b; ++p) {
                const int t = h[p].second;
                if (!col_alive_[t]) continue;
                for (size_t q = p + 1; q < b; ++q) {
                    const int k = h[q].second;
                    if (!col_alive_[k] || target[k] || int_[k] != int_[t] || c_[k] != c_[t] || C[k] != C[t]) continue;
                    if (int_[t] && (!std::isfinite(lb_[t]) || !std::isfinite(lb_[k]))) continue;
                    Postsolve::Sub s{k, {t}, {lb_[t], ub_[t], lb_[k], ub_[k]}, 0.0, 1};
                    lb_[t] += lb_[k], ub_[t] += ub_[k];
                    col_alive_[k] = 0, target[t] = 1;
                    stack_.push_back(std::move(s));
                    ++merged;
                }
            }
            a = b;
        }
        return merged;
    }

    // --------------------------------------------------------------- probing
    long long probe() {
        Sub sub = make_sub();
        if (sub.n == 0) return 0;
        Propagator prop(sub.m, sub.n, sub.rstart, sub.col, sub.val, sub.lo, sub.hi, sub.integer);
        prop.opt.feas_tol = 1e-7;
        prop.reset(sub.lb.data(), sub.ub.data());
        if (!prop.propagate_all(20)) return -1;
        std::vector<int> cn(sub.n, 0);
        for (int k : sub.col) ++cn[k];
        std::vector<int> order;
        for (int k = 0; k < sub.n; ++k)
            if (sub.integer[k] && prop.lb()[k] == 0 && prop.ub()[k] == 1) order.push_back(k);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return cn[a] > cn[b]; });
        long long changes = 0, work = 0;
        // binaries probing ties to j both ways (x_a = x_j or x_a = 1 - x_j)
        // are substituted out (HiGHS's probing substitutions; bobin: 2904 ->
        // 792 columns there)
        std::vector<char> substituted(sub.n, 0), representative(sub.n, 0);
        std::vector<Postsolve::Sub> equiv;
        std::vector<int> c0, c1;
        std::vector<double> l0, u0, l1, u1;
        for (int j : order) {
            if (work > o_.probe_budget) break;
            if (prop.lb()[j] == prop.ub()[j]) continue;
            ++st_.probed;
            const size_t lev = prop.level();
            const double zero = 0.0, one = 1.0;
            const bool ok0 = prop.change(&j, &zero, &zero, 1, 20);
            work += prop.work();
            if (ok0) snapshot(prop, lev, c0, l0, u0);
            prop.undo(lev);
            const bool ok1 = prop.change(&j, &one, &one, 1, 20);
            work += prop.work();
            if (ok1) snapshot(prop, lev, c1, l1, u1);
            prop.undo(lev);
            if (!ok0 && !ok1) return -1;
            if (!ok0 || !ok1) {
                const double v = !ok0 ? 1.0 : 0.0;
                if (!prop.change(&j, &v, &v, 1, 20)) return -1;
                ++st_.probe_fixed, ++changes;
                continue;
            }
            // bounds implied by both values (columns changed under both, by column)
            std::vector<int> o0(c0.size()), o1(c1.size());
            std::iota(o0.begin(), o0.end(), 0), std::iota(o1.begin(), o1.end(), 0);
            std::sort(o0.begin(), o0.end(), [&](int a, int b) { return c0[a] < c0[b]; });
            std::sort(o1.begin(), o1.end(), [&](int a, int b) { return c1[a] < c1[b]; });
            std::vector<int> tc;
            std::vector<double> tl, tu;
            for (size_t p = 0, q = 0; p < o0.size() && q < o1.size();) {
                const int a = c0[o0[p]], b = c1[o1[q]];
                if (a < b) ++p;
                else if (b < a) ++q;
                else {
                    const double va = l0[o0[p]], vb = l1[o1[q]];
                    if (o_.probe_substitute && sub.integer[a] && a != j && !substituted[a] && !representative[a] &&
                        !substituted[j] && va == u0[o0[p]] && vb == u1[o1[q]] && prop.lb()[a] == 0.0 &&
                        prop.ub()[a] == 1.0 && ((va == 0.0 && vb == 1.0) || (va == 1.0 && vb == 0.0))) {
                        substituted[a] = 1, representative[j] = 1;
                        equiv.push_back({sub.cols[a], {sub.cols[j]}, {vb - va}, va});
                    }
                    const double nl = std::min(l0[o0[p]], l1[o1[q]]), nu = std::max(u0[o0[p]], u1[o1[q]]);
                    if (nl > prop.lb()[a] + 1e-9 || nu < prop.ub()[a] - 1e-9) tc.push_back(a), tl.push_back(nl), tu.push_back(nu);
                    ++p, ++q;
                }
            }
            if (!tc.empty()) {
                if (!prop.change(tc.data(), tl.data(), tu.data(), (int)tc.size(), 20)) return -1;
                st_.probe_tightened += (long long)tc.size();
                changes += (long long)tc.size();
            }
        }
        if (changes)
            for (int k = 0; k < sub.n; ++k) {
                const int j = sub.cols[k];
                lb_[j] = std::max(lb_[j], prop.lb()[k]), ub_[j] = std::min(ub_[j], prop.ub()[k]);
            }
        // a substituted column fixed later on (or its representative) needs
        // no substitution: drop those
        {
            std::vector<Postsolve::Sub> keep;
            for (auto& e : equiv)
                if (lb_[e.j] < ub_[e.j] && lb_[e.cols[0]] < ub_[e.cols[0]]) keep.push_back(std::move(e));
            equiv.swap(keep);
        }
        if (!equiv.empty()) {
            substitute(equiv);
            for (const auto& e : equiv) col_alive_[e.j] = 0, stack_.push_back(e);
            st_.probe_substituted += (long long)equiv.size();
            changes += (long long)equiv.size();
        }
        return changes;
    }
    // ------------------------------------------------------- enumeration
    // Every assignment of a short pure-binary row's free binaries (at most
    // 8), each propagated through the whole problem (HiGHS's enumeration
    // presolve, HPresolveEnumeration.cpp, MIT): bounds that hold in every
    // feasible assignment are tightened, binaries of the row equal or
    // complementary in all of them substituted. Probing is its one-variable
    // case; ex9 and ex10 need the rows.
    long long enumerate_rows() {
        Sub sub = make_sub();
        if (sub.n == 0) return 0;
        Propagator prop(sub.m, sub.n, sub.rstart, sub.col, sub.val, sub.lo, sub.hi, sub.integer);
        prop.opt.feas_tol = 1e-7;
        prop.reset(sub.lb.data(), sub.ub.data());
        if (!prop.propagate_all(20)) return -1;
        std::vector<double> glb(prop.lb()), gub(prop.ub());
        auto is_bin = [&](int k) { return sub.integer[k] && glb[k] >= 0.0 && gub[k] <= 1.0; };
        std::vector<int> cn(sub.n, 0);
        for (int k : sub.col) ++cn[k];
        // candidate rows: pure binary, 2..8 free entries, most-connected first
        std::vector<std::pair<double, int>> cand;
        for (int r = 0; r < sub.m; ++r) {
            int nf = 0;
            bool ok = true;
            double score = 0.0;
            for (int e = sub.rstart[r]; e < sub.rstart[r + 1] && ok; ++e) {
                const int k = sub.col[e];
                if (glb[k] == gub[k]) continue;
                if (!is_bin(k) || ++nf > 8) ok = false;
                score += cn[k];
            }
            if (ok && nf >= 2) cand.push_back({-score / nf, r});
        }
        std::sort(cand.begin(), cand.end());
        std::vector<char> substituted(sub.n, 0), representative(sub.n, 0);
        std::vector<Postsolve::Sub> equiv;
        std::vector<int> vars;
        std::vector<std::vector<char>> sol;   // sol[i][s]: var i in solution s
        std::vector<double> wlo(sub.n, INFINITY), whi(sub.n, -INFINITY);
        std::vector<char> inw(sub.n, 0), seen(sub.n, 0);
        std::vector<int> wcols;
        long long changes = 0, work = 0;
        int checked = 0, fails = 0;
        const auto te0 = Clock::now();
        struct Add {   // the call's time joins the presolve's enumeration total
            double& tot;
            Clock::time_point t;
            ~Add() { tot += std::chrono::duration<double>(Clock::now() - t).count(); }
        } add_time{enum_seconds_, te0};
        for (const auto& cr : cand) {
            if (checked >= o_.enum_max_rows || fails > o_.enum_max_fails || work > o_.enum_budget) break;
            if ((checked & 15) == 0 &&
                enum_seconds_ + std::chrono::duration<double>(Clock::now() - te0).count() > o_.enum_seconds)
                break;
            const int r = cr.second;
            vars.clear();
            bool ok = true;
            for (int e = sub.rstart[r]; e < sub.rstart[r + 1]; ++e) {
                const int k = sub.col[e];
                if (prop.lb()[k] == prop.ub()[k]) continue;
                if (!is_bin(k)) ok = false;
                vars.push_back(k);
            }
            if (!ok || vars.size() < 2 || vars.size() > 8) continue;
            ++checked, ++st_.enumerated;
            const int nv = (int)vars.size();
            sol.assign(nv, {});
            int nsol = 0;
            wcols.clear();
            const size_t lev0 = prop.level();
            // depth-first over the free row binaries (0 first)
            std::function<void()> dfs = [&]() {
                int b = -1;
                for (int i = 0; i < nv; ++i)
                    if (prop.lb()[vars[i]] < prop.ub()[vars[i]]) {
                        b = i;
                        break;
                    }
                if (b < 0) {   // a feasible assignment
                    std::vector<int> ch = prop.changed_since(lev0);
                    if (nsol == 0) {
                        for (int k : ch)
                            if (prop.lb()[k] > glb[k] || prop.ub()[k] < gub[k])
                                inw[k] = 1, wcols.push_back(k), wlo[k] = prop.lb()[k], whi[k] = prop.ub()[k];
                    } else {
                        for (int k : ch) seen[k] = 1;
                        for (int k : wcols)
                            if (inw[k]) {
                                if (!seen[k]) inw[k] = 0;
                                else wlo[k] = std::min(wlo[k], prop.lb()[k]), whi[k] = std::max(whi[k], prop.ub()[k]);
                                if (wlo[k] <= glb[k] && whi[k] >= gub[k]) inw[k] = 0;
                            }
                        for (int k : ch) seen[k] = 0;
                    }
                    for (int i = 0; i < nv; ++i) sol[i].push_back(prop.lb()[vars[i]] > 0.5 ? 1 : 0);
                    ++nsol;
                    return;
                }
                const int k = vars[b];
                for (int v = 0; v < 2; ++v) {
                    const size_t lev = prop.level();
                    const double x = v;
                    if (prop.change(&k, &x, &x, 1, 20)) dfs();
                    work += prop.work();
                    prop.undo(lev);
                }
            };
            dfs();
            if (nsol == 0) return -1;
            // bounds every assignment implies
            std::vector<int> tc;
            std::vector<double> tl, tu;
            for (int k : wcols)
                if (inw[k]) {
                    inw[k] = 0;
                    if (wlo[k] > glb[k] + 1e-9 || whi[k] < gub[k] - 1e-9)
                        tc.push_back(k), tl.push_back(std::max(wlo[k], glb[k])), tu.push_back(std::min(whi[k], gub[k]));
                }
            bool found = false;
            if (!tc.empty()) {
                const size_t lev = prop.level();
                if (!prop.change(tc.data(), tl.data(), tu.data(), (int)tc.size(), 20)) return -1;
                for (int k : prop.changed_since(lev)) glb[k] = prop.lb()[k], gub[k] = prop.ub()[k];
                st_.enum_tightened += (long long)tc.size();
                changes += (long long)tc.size();
                found = true;
            }
            // equal or complementary row binaries
            if (o_.probe_substitute)
                for (int i = 0; i < nv; ++i)
                    for (int i2 = i + 1; i2 < nv; ++i2) {
                        const int a = vars[i2], j = vars[i];
                        if (substituted[a] || representative[a] || substituted[j]) continue;
                        if (prop.lb()[a] == prop.ub()[a] || prop.lb()[j] == prop.ub()[j]) continue;
                        bool same = true, comp = true;
                        for (int t = 0; t < nsol && (same || comp); ++t)
                            same &= sol[i2][t] == sol[i][t], comp &= sol[i2][t] != sol[i][t];
                        if (!same && !comp) continue;
                        substituted[a] = 1, representative[j] = 1;
                        equiv.push_back({sub.cols[a], {sub.cols[j]}, {same ? 1.0 : -1.0}, same ? 0.0 : 1.0});
                        found = true;
                    }
            fails = found ? 0 : fails + 1;
        }
        if (changes)
            for (int k = 0; k < sub.n; ++k) {
                const int j = sub.cols[k];
                lb_[j] = std::max(lb_[j], prop.lb()[k]), ub_[j] = std::min(ub_[j], prop.ub()[k]);
            }
        {
            std::vector<Postsolve::Sub> keep;
            for (auto& e : equiv)
                if (lb_[e.j] < ub_[e.j] && lb_[e.cols[0]] < ub_[e.cols[0]]) keep.push_back(std::move(e));
            equiv.swap(keep);
        }
        if (!equiv.empty()) {
            substitute(equiv);
            for (const auto& e : equiv) col_alive_[e.j] = 0, stack_.push_back(e);
            st_.enum_substituted += (long long)equiv.size();
            changes += (long long)equiv.size();
        }
        return changes;
    }

    // ---------------------------------------------------- clique merging
    // HiGHS's runCliqueMerging (HighsCliqueTable.cpp, MIT) over the clique
    // table of all live rows: each set-packing row (unit coefficients on
    // binaries, at most one literal active) takes the literals adjacent to all
    // its members - those adjacent to its member in the fewest cliques, kept
    // while adjacent to every other member and to the extensions chosen before.
    // On a partitioning row the extensions are fixed inactive instead. Then a
    // packing row whose literals lie inside another's is dropped.
    long long clique_merge() {
        Sub sub = make_sub();
        if (sub.n == 0 || sub.m == 0) return 0;
        MipModel M;
        M.m = sub.m, M.n = sub.n, M.rstart = sub.rstart, M.col = sub.col, M.val = sub.val;
        M.row_lo = sub.lo, M.row_hi = sub.hi, M.lb = sub.lb, M.ub = sub.ub, M.integer = sub.integer;
        M.c.assign(sub.n, 0.0);
        CliqueTable T(sub.n);
        row_cliques(M, sub.lb.data(), sub.ub.data(), T);
        auto is_bin = [&](int k) { return sub.integer[k] && sub.lb[k] == 0.0 && sub.ub[k] == 1.0; };
        // packing rows: literals (2k: x_k active, 2k+1: 1 - x_k), the side used
        struct Pack {
            int r;              // sub row
            double sgn;         // the row read as sgn a x <= sgn bound
            bool eq;
            std::vector<int> lits;
        };
        std::vector<Pack> packs;
        for (int r = 0; r < sub.m; ++r) {
            const int len = sub.rstart[r + 1] - sub.rstart[r];
            if (len < 2) continue;
            bool ok = true;
            int npos = 0, nneg = 0;
            for (int e = sub.rstart[r]; e < sub.rstart[r + 1] && ok; ++e) {
                const double v = sub.val[e];
                ok = is_bin(sub.col[e]) && std::fabs(v) == 1.0;
                npos += v > 0, nneg += v < 0;
            }
            if (!ok) continue;
            const bool eq = sub.lo[r] == sub.hi[r];
            for (int side = 0; side < 2; ++side) {
                const double sgn = side == 0 ? 1.0 : -1.0;
                const double bound = side == 0 ? sub.hi[r] : sub.lo[r];
                if (!std::isfinite(bound)) continue;
                const int ncomp = side == 0 ? nneg : npos;   // literals with coefficient -1 on this side
                if (std::fabs(sgn * bound - (1.0 - ncomp)) > 1e-9) continue;
                Pack pk{r, sgn, eq, {}};
                for (int e = sub.rstart[r]; e < sub.rstart[r + 1]; ++e)
                    pk.lits.push_back(2 * sub.col[e] + (sgn * sub.val[e] < 0 ? 1 : 0));
                std::sort(pk.lits.begin(), pk.lits.end());
                packs.push_back(std::move(pk));
                break;   // one side per row (an equality's sides are the same clique)
            }
        }
        if (packs.empty()) return 0;
        // a literal pair is adjacent when a clique holds both; neighbourhoods
        // of a literal are cached (the table only grows by the extended cliques)
        std::vector<int> nb, ext, tmp;
        std::vector<char> inrow(sub.n, 0);
        long long work = 0, lifted = 0, fixed = 0;
        const long long budget = 50LL * std::max<long long>(1, (long long)sub.col.size()) + 10000000;
        std::vector<double> fix_lb(sub.lb), fix_ub(sub.ub);
        const auto tc0 = Clock::now();
        // the literals of a clique, counted with repeats: a neighbourhood's cost
        auto nb_cost = [&](int l) {
            size_t c = 0;
            for (int k : T.lit_cliques(l)) c += T.clique(k).size();
            return c;
        };
        const size_t max_nb = 20000, max_ext = 200;
        size_t npk = 0;
        for (Pack& pk : packs) {
            if (work > budget) break;
            if ((++npk & 63) == 0 && std::chrono::duration<double>(Clock::now() - tc0).count() > o_.clique_seconds) break;
            int s = -1;
            size_t best = SIZE_MAX;
            for (int l : pk.lits)
                if (T.lit_cliques(l).size() < best) best = T.lit_cliques(l).size(), s = l;
            if (s < 0 || best == 0) continue;
            if (nb_cost(s) > max_nb) continue;
            for (int l : pk.lits) inrow[l >> 1] = 1;
            T.neighbours(s, ext);
            work += (long long)ext.size();
            ext.erase(std::remove_if(ext.begin(), ext.end(),
                                     [&](int l) { return inrow[l >> 1] || fix_lb[l >> 1] == fix_ub[l >> 1]; }),
                      ext.end());
            if (ext.size() > max_ext) ext.resize(max_ext);
            bool skip = false;
            for (int u : pk.lits) {
                if (ext.empty()) break;
                if (u == s) continue;
                if (nb_cost(u) > 10 * max_nb) {
                    skip = true;
                    break;
                }
                T.neighbours(u, nb);
                work += (long long)nb.size();
                tmp.clear();
                std::set_intersection(ext.begin(), ext.end(), nb.begin(), nb.end(), std::back_inserter(tmp));
                ext.swap(tmp);
            }
            if (skip) ext.clear();
            // pairwise adjacent extensions, greedily in order
            for (size_t i = 0; i < ext.size(); ++i) {
                if (nb_cost(ext[i]) > 10 * max_nb) {   // (kept only if it would be cheap to check)
                    ext.resize(i);
                    break;
                }
                T.neighbours(ext[i], nb);
                work += (long long)nb.size();
                tmp.assign(ext.begin(), ext.begin() + (long)i + 1);
                std::vector<int> rest(ext.begin() + (long)i + 1, ext.end()), keep;
                std::set_intersection(rest.begin(), rest.end(), nb.begin(), nb.end(), std::back_inserter(keep));
                tmp.insert(tmp.end(), keep.begin(), keep.end());
                ext.swap(tmp);
            }
            for (int l : pk.lits) inrow[l >> 1] = 0;
            if (ext.empty()) continue;
            if (pk.eq) {
                // exactly one member is active and each extension conflicts with all
                for (int l : ext) {
                    const int k = l >> 1;
                    const double v = (l & 1) ? 1.0 : 0.0;   // the literal inactive
                    if (fix_lb[k] > v || fix_ub[k] < v) return -1;
                    fix_lb[k] = fix_ub[k] = v, ++fixed;
                }
                continue;
            }
            const int i = sub.rows[pk.r];
            for (int l : ext) {
                const int j = sub.cols[l >> 1];
                if (l & 1) {
                    // 1 - x_j on the sgn side: coefficient -sgn, bound - sgn
                    R_[i].push_back({j, -pk.sgn});
                    if (pk.sgn > 0) row_hi_[i] -= 1.0;
                    else row_lo_[i] += 1.0;
                } else
                    R_[i].push_back({j, pk.sgn});
            }
            std::sort(R_[i].begin(), R_[i].end());
            lifted += (long long)ext.size();
            std::vector<int> K(pk.lits);
            K.insert(K.end(), ext.begin(), ext.end());
            std::sort(K.begin(), K.end());
            pk.lits = K;
            T.add(std::move(K), true);
        }
        // subsumed packing rows (not partitioning ones) dropped
        std::vector<std::vector<int>> by_lit(2 * (size_t)sub.n);
        for (size_t p = 0; p < packs.size(); ++p)
            for (int l : packs[p].lits) by_lit[l].push_back((int)p);
        long long removed = 0;
        std::vector<char> dead(packs.size(), 0);
        for (size_t p = 0; p < packs.size(); ++p) {
            if ((p & 255) == 0 && std::chrono::duration<double>(Clock::now() - tc0).count() > 2 * o_.clique_seconds) break;
            const Pack& a = packs[p];
            if (a.eq) continue;
            int s = a.lits[0];
            for (int l : a.lits)
                if (by_lit[l].size() < by_lit[s].size()) s = l;
            for (int q : by_lit[s]) {
                if ((size_t)q == p || dead[q]) continue;
                const Pack& b = packs[q];
                if (b.lits.size() < a.lits.size() || (b.lits.size() == a.lits.size() && !b.eq && (size_t)q > p))
                    continue;
                work += (long long)a.lits.size();
                if (std::includes(b.lits.begin(), b.lits.end(), a.lits.begin(), a.lits.end())) {
                    dead[p] = 1, row_alive_[sub.rows[a.r]] = 0, ++removed;
                    break;
                }
            }
        }
        for (int k = 0; k < sub.n; ++k) {
            const int j = sub.cols[k];
            lb_[j] = std::max(lb_[j], fix_lb[k]), ub_[j] = std::min(ub_[j], fix_ub[k]);
        }
        st_.clique_lifted += lifted, st_.clique_rows_removed += removed, st_.clique_fixed += fixed;
        return lifted + removed + fixed;
    }

    static void snapshot(Propagator& prop, size_t lev, std::vector<int>& c, std::vector<double>& l,
                         std::vector<double>& u) {
        c = prop.changed_since(lev);
        l.resize(c.size()), u.resize(c.size());
        for (size_t t = 0; t < c.size(); ++t) l[t] = prop.lb()[c[t]], u[t] = prop.ub()[c[t]];
    }

    // ------------------------------------------------------------------ out
    PresolveResult finish() {
        PresolveResult res;
        res.stats = st_;
        Postsolve& post = res.post;
        post.n_original = n_;
        for (int j = 0; j < n_; ++j)
            if (col_alive_[j]) post.kept_cols.push_back(j);
        for (int i = 0; i < m_; ++i)
            if (row_alive_[i]) post.kept_rows.push_back(i);
        post.fixed_value = fixed_;
        post.stack = stack_;
        if (st_.status != "reduced") return res;
        MipModel& Q = res.reduced;
        std::vector<int> pos(n_, -1);
        for (size_t k = 0; k < post.kept_cols.size(); ++k) pos[post.kept_cols[k]] = (int)k;
        Q.m = (int)post.kept_rows.size(), Q.n = (int)post.kept_cols.size();
        Q.rstart.push_back(0);
        for (int i : post.kept_rows) {
            for (const Entry& e : R_[i])
                if (pos[e.first] >= 0 && e.second != 0.0) Q.col.push_back(pos[e.first]), Q.val.push_back(e.second);
            Q.rstart.push_back((int)Q.col.size());
            Q.row_lo.push_back(row_lo_[i]), Q.row_hi.push_back(row_hi_[i]);
        }
        for (int j : post.kept_cols)
            Q.lb.push_back(lb_[j]), Q.ub.push_back(ub_[j]), Q.c.push_back(c_[j]), Q.integer.push_back(int_[j]);
        Q.offset = offset_, Q.maximize = P0_.maximize, Q.name = P0_.name;
        Q.finish();
        return res;
    }
};

}  // namespace presolve_detail

inline PresolveResult presolve(const MipModel& P, const PresolveOptions& o = {}) {
    return presolve_detail::Presolver(P, o).run();
}

}  // namespace fedmip
