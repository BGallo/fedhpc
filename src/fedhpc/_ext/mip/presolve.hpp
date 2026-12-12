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
#include <random>
#include <sys/resource.h>
#include <map>
#include <array>
#include <memory>
#include <cstring>
#include <functional>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <map>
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
    X(bounds_tightened) X(parallel_rows) X(doubletons) X(free_singletons) X(singleton_slacks) X(aggregated) X(probed) X(probe_fixed)      \
    X(probe_tightened) X(probe_substituted) X(parallel_cols) X(enumerated) X(enum_tightened) X(enum_substituted) X(clique_lifted) X(clique_rows_removed) X(clique_fixed) X(dominated_cols) X(dominated_general) X(probe_cliques) X(probe_imp_fixed) X(dual_bounds) X(sparsify_rows) X(sparsify_nz) X(eq_probe_rows) X(eq_probe_subs) X(near_parallel_rows) X(dominated_parallel) X(dual_worst)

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
    X(bool, doubletons) X(bool, free_singletons) X(bool, singleton_slack) X(bool, aggregate) X(bool, probing) X(bool, probe_substitute) X(bool, parallel_cols) X(bool, enumerate) X(bool, clique_merge) X(double, clique_seconds) X(double, clique_lift_share) X(bool, dominated_cols) X(bool, dominated_general) X(double, aggregate_seconds) X(double, max_seconds) X(bool, dual_fix_probing) X(bool, dual_fix_meter) X(double, dual_fix_seconds) X(int, enum_max_rows) X(int, enum_max_fails) X(long long, enum_budget) X(double, enum_seconds) X(long long, probe_budget) X(int, probe_max_calls) X(int, probe_rounds) X(bool, probe_cliques) X(bool, probe_implications) X(bool, probe_after_merge) X(bool, dual_bounds) X(bool, wind_down) X(bool, sparsify) X(double, sparsify_seconds) X(bool, eq_probe) X(bool, near_parallel) X(bool, clique_subsume) X(int, clique_subsume_min_packs) X(bool, dominated_parallel) X(bool, dual_worst)            \
    X(double, max_ratio) X(double, work_rate) X(double, hard_seconds)

struct PresolveOptions {
    // rounds are cheap; doubletons and singletons chain over many, one link
    // a round (physiciansched6-2: 52; irish-electricity stopped at 200 with
    // ~10 rows going a round: 84 k rows left, 44.6 k by 1000, HiGHS 44.5 k)
    int max_rounds = 1000;
    double feas_tol = 1e-9;
    bool tighten_coefficients = true, parallel_rows = true, doubletons = true, free_singletons = true;
    bool singleton_slack = true;   // continuous column singletons of equalities leave, the row ranged
    bool aggregate = true;   // implied-free continuous columns in a few rows (aggregate())
    bool probing = true;
    // probing again while the last call fixed something: a probe
    // fixing helps the columns probed after it, not those before (neos-860300:
    // 8 more binaries fixed by a second call, root LP 2121 -> 2210, HiGHS's
    // value after its separation-time probing)
    int probe_max_calls = 4;
    // propagation rounds within a probe branch (HiGHS propagates to a fixpoint;
    // 20 before: neos-860300's x = 1 reaches an infeasible row in 21)
    int probe_rounds = 1000;
    long long probe_budget = 200000000;   // propagator entry visits (30n20b8: 2e6 probed 59 binaries, 2e8 fixes 3241)
    bool probe_substitute = true;       // binaries probing ties together substituted out
    // binary implications found by probing (x_j = v forcing binary x_k)
    // join the clique table clique merging lifts with (HiGHS: probing adds
    // them to its clique table before finaliseProbing's clique lifting)
    bool probe_cliques = true;
    // implications learned by probing (and their contrapositives) applied in
    // later probe branches (HiGHS probes on its clique table)
    bool probe_implications = true;
    bool probe_after_merge = false;   // physiciansched6-2: nothing more
    // bounds from costs and locks (a lock-free direction the cost opposes
    // needs no more than its rows ask for); see dual bounds in presolve()
    bool dual_bounds = true;
    bool parallel_cols = true;          // identical columns of equal cost merged
    // HiGHS's sparsify: multiples of equations added to rows they cancel
    // nonzeros of (sparsify()); before probing and after each probing call
    bool sparsify = true;
    // simple probing on single equations (Achterberg et al. 2020, sec. 3.6;
    // HiGHS rowPresolve): an equation whose rhs is midway between its
    // activity bounds, with a binary of coefficient half that range, pins
    // every other column to a bound at either value of the binary; they are
    // substituted as affine functions of it (highschool1-aigio: rows
    // x1 + .. + x5 - 5 y = 0 over binaries, 262 k columns)
    bool eq_probe = false;
    // rows parallel but for singleton columns (HiGHS's "nearly parallel"
    // rows, HPresolveParallelRowsAndCols): an equation's multiple added to
    // the other row cancels their shared columns, leaving its singletons
    bool near_parallel = false;
    // clique merging as HiGHS's: candidates not cut to 200 by index before
    // the members' neighbourhoods, a shuffled greedy order, and the rows a
    // lifted clique subsumes dropped at once (not extended themselves)
    bool clique_subsume = true;
    int clique_subsume_min_packs = 1000;
    bool dual_worst = true;   // worst-case dual bounds (dual_worst_bounds)
    bool dominated_parallel = true;   // identical columns of different cost: the dearer fixed where the cheaper absorbs it   // ... on at least this many packing rows, nine in ten pairs
    double sparsify_seconds = 1.0;      // its work over all calls
    bool enumerate = true;              // enumeration of short binary rows
    // set-packing rows extended by the clique table, subsumed ones dropped (HiGHS's
    // clique merging; ns1116954: 5875 rows dropped, FJ finds the zero-cost point)
    bool clique_merge = true;
    double clique_seconds = 2.0;        // its time (ns1760995, 506k rows: unbounded before)
    // lifted entries at most this share of the nonzeros (< 0: no limit).
    // puriri at 0.1: 100 k -> 69 k nonzeros, root LP 8.6 -> 2.8 s; mb5 144 =
    // 144 of 210, ns1116954 lost on 2 of 3 copies (it needs the lifting). Off
    double clique_lift_share = -1.0;
    // binaries dominated by another (covering rows): fixed to 0 (fast0507,
    // set covering: 36.7 k of 63 k columns; HiGHS keeps 26.1 k, Gurobi 22.7 k)
    bool dominated_cols = true;
    bool dual_fix_probing = true;        // dual fixing inside each probe branch (probe())
    bool dual_fix_meter = true;          // its row scans on the work meter (false: uncounted, as before 2026-12-04)
    double dual_fix_seconds = 0.25;      // its time (TI_N100_M10_R4: 9 s for nothing uncapped; Kramer kr_v48 paid ~1 s a model at 1 s)
    // Gamrath et al.'s dominated columns (HiGHS HPresolveDominatedCols): any
    // types, rows of any sense; neos-2987310-joes: HiGHS fixes 9450, which
    // turns its z = x + y rows into doubleton equations
    bool dominated_general = true;
    // the aggregator's time over all rounds: a batch keeps substitutions apart,
    // so chained ones come a few a round (neos-2746589-doon: 200 rounds, 10.7 s)
    double aggregate_seconds = 2.0;
    // the whole presolve's time: no new round past it (the solver gives 10 % of its limit)
    double max_seconds = 1e30;
    // past max_seconds: the cheap rounds to a fixpoint, and an enumeration that
    // reduced keeps its budget (run()); false: max_seconds ends the presolve
    bool wind_down = true;
    int enum_max_rows = 20000, enum_max_fails = 50;   // rows tried per call; consecutive rows finding nothing
    long long enum_budget = 2000000000;   // propagator entry visits per call
    double enum_seconds = 10.0;         // enumeration time over all calls (ex9 needs 4.4 s; the solver caps it at 15 % of its limit)
    double max_ratio = 1e3;             // largest |a_i / a_j| a doubleton substitution accepts
    // The *_seconds budgets above are seconds at this rate of work units
    // (work.hpp: entry visits, deterministic); max_seconds also holds on the
    // clock at 4x (work the counts miss)
    double work_rate = 4e8;
    double hard_seconds = 1e30;   // the solve's limit: no new round or probe past it, on the clock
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
        t_start_ = t0, w_start_ = work_now();
        int probe_calls = 0;
        bool probe_more = true, merged_once = false, dominated_once = false, try_sparsify = true;
        int general_dom_calls = 0;
        int enum_calls = 0;
        // past max_seconds of work the presolve winds down: no new expensive
        // pass (aggregation, probing, dominated columns, clique merging), but
        // the cheap rounds go on until nothing changes, so what the last
        // expensive pass found is used (ex10 at 60 s: the cap fell right after
        // an enumeration that had fixed 3.7 k columns, before the rounds that
        // propagate them; 62.9 k rows left, HiGHS presolves it to 3). An
        // enumeration whose last call reduced keeps its own budget
        // (enum_seconds; HiGHS's has none): ex10's second call takes the model
        // from 12 k columns to 284. Winding down, a round that removed at most
        // 0.01 % of the rows and of the columns has settled the cheap passes
        // (HiGHS's fastPresolveLoop rule): the enumeration's turn, else the end.
        bool wind_down = false, enum_paid = true;
        long long prev_rows = -1, prev_cols = -1;
        std::string status = "reduced";
        for (int rnd = 0; rnd < o_.max_rounds && status == "reduced"; ++rnd) {
            if (rnd > 0 && over_wall_cap()) break;
            if (rnd > 0 && over_max_seconds()) {
                if (!o_.wind_down) break;
                wind_down = true;
            }
            st_.rounds = rnd + 1;
            prof_mark("round head");
            bool changed = false;
            sync();
            {
                long long rows = 0, cols = 0, nz = live_nz_;
                for (int i = 0; i < m_; ++i) rows += row_alive_[i];
                for (int j = 0; j < n_; ++j) cols += col_alive_[j];
                if (std::getenv("FEDMIP_PRESOLVE_ROUNDS"))
                    std::fprintf(stderr, "presolve round %d: %lld rows %lld cols %lld nz, work %.2f s, wall %.2f s%s\n", rnd, rows, cols,
                                 nz, wsecs(work_now() - w_start_), std::chrono::duration<double>(Clock::now() - t_start_).count(),
                                 wind_down ? " (winding down)" : "");
                const bool settled = wind_down && prev_rows >= 0 && 1e4 * (double)(prev_rows - rows) <= (double)prev_rows &&
                                     1e4 * (double)(prev_cols - cols) <= (double)prev_cols;
                prev_rows = rows, prev_cols = cols;
                if (settled) {
                    if (!(o_.enumerate && enum_calls < 3 && enum_paid)) break;
                    ++enum_calls;
                    const long long r = enumerate_rows();
                    enum_paid = r > 0;
                    if (r < 0) {
                        status = "infeasible";
                        break;
                    }
                    if (r == 0) break;
                    st_.rounds = rnd + 1;
                    continue;
                }
            }
            // --- 1.-3. to a fixpoint, without a new round (the rest has
            //     nothing to look at until they stop): fixed columns, empty
            //     rows and columns, singleton rows. Each looks only at the
            //     columns and rows changed since it last looked.
            prof_mark("1.-3. fixed, empty, singletons", changed);
            for (bool again = true; again && status == "reduced";) {
                again = false;
                // --- 1. fixed columns: their rows' sides take them
                {
                    std::vector<int> fx;
                    for (int j = 0; j < n_; ++j)
                        if (col_alive_[j] && lb_[j] == ub_[j]) fx.push_back(j);
                    if (!fx.empty()) {
                        std::vector<char> isfx(n_, 0), rmark(m_, 0);
                        std::vector<int> rows;
                        long long visited = 0;
                        for (int j : fx) {
                            isfx[j] = 1;
                            for (int i : col_rows(j))
                                if (row_alive_[i] && !rmark[i]) rmark[i] = 1, rows.push_back(i);
                        }
                        for (int i : rows) {   // (summed in the row's order, as one pass over it)
                            double act = 0.0;
                            for (const Entry& e : cur_[i])
                                if (isfx[e.first]) act += e.second * lb_[e.first];
                            visited += (long long)cur_[i].size();
                            row_lo_[i] -= act, row_hi_[i] -= act;
                        }
                        add_work(2 * visited + n_ / 4);
                        double off = 0.0;
                        for (int j : fx) off += c_[j] * lb_[j], fixed_[j] = lb_[j], col_alive_[j] = 0;
                        offset_ += off;
                        st_.fixed_cols += (long long)fx.size();
                        changed = again = true;
                        sync();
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
                    row_alive_[i] = 0, ++st_.removed_rows, changed = again = true;
                }
                if (status != "reduced") break;
                // --- 2. empty columns: those in rows whose entries changed (or
                //        dead) since the last look, and changed columns
                {
                    std::vector<int> cand;
                    std::vector<char> cm(n_, 0);
                    long long visited = 0;
                    for (int j = 0; j < n_; ++j)
                        if ((col_ep_[j] > since(ep_empty_cols_, 10) || cent_ep_[j] > since(ep_empty_cols_, 10)) && col_alive_[j])
                            cm[j] = 1, cand.push_back(j);
                    for (int i = 0; i < m_; ++i)
                        if (row_ep_[i] > since(ep_empty_cols_, 10)) {
                            visited += (long long)R_[i].size();
                            for (const Entry& e : R_[i])
                                if (col_alive_[e.first] && !cm[e.first]) cm[e.first] = 1, cand.push_back(e.first);
                        }
                    ep_empty_cols_ = epoch_;
                    std::sort(cand.begin(), cand.end());
                    std::vector<int> cnt;
                    if ((long long)cand.size() * 8 > (long long)n_) {
                        cnt.assign(n_, 0);
                        for (int i = 0; i < m_; ++i)
                            for (const Entry& e : cur_[i]) ++cnt[e.first];
                        visited += live_nz_;
                    }
                    for (int j : cand) {
                        if (status != "reduced") break;
                        bool empty = true;
                        if (!cnt.empty()) empty = cnt[j] == 0;
                        else
                            for (int i : col_rows(j)) {
                                ++visited;
                                if (row_alive_[i] && row_has(cur_[i], j)) {
                                    empty = false;
                                    break;
                                }
                            }
                        if (!empty) continue;
                        double v;
                        if (c_[j] > 0) v = lb_[j];
                        else if (c_[j] < 0) v = ub_[j];
                        else v = std::isfinite(lb_[j]) ? lb_[j] : (std::isfinite(ub_[j]) ? ub_[j] : 0.0);
                        if (!std::isfinite(v)) {
                            status = "unbounded";
                            break;
                        }
                        fixed_[j] = v, offset_ += c_[j] * v, col_alive_[j] = 0, ++st_.fixed_cols, changed = again = true;
                    }
                    add_work(2 * visited + (n_ + m_) / 4);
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
                    row_alive_[i] = 0, ++st_.singleton_rows, changed = again = true;
                }
                if (again) sync();
            }
            if (status != "reduced") break;
            changed = false;   // (the passes below run on the settled problem)
            add_work(6 * live_nz_);   // the passes below that still scan everything (parallel rows), an estimate
            prof_mark("4. propagation and redundant rows; 5. du", changed);
            // --- 4. propagation and redundant rows; 5. dual fixing
            //     over the rows changed since the last look (or holding a
            //     column that changed) and every row of their columns: a
            //     row or column away from them gives what it gave then
            {
                std::vector<int> drows, dcols, srows;
                std::vector<char> cand;
                // (from where the dual bounds last ran: they skip rounds with
                // dual fixings, and their columns must wait for them)
                long long visited = near_changes(since(std::min(ep_prop_, ep_dualb_), 0), drows, dcols, cand);
                ep_prop_ = epoch_;
                {
                    std::vector<char> rin(m_, 0);
                    for (int i : drows) rin[i] = 1, srows.push_back(i);
                    for (int j : dcols)
                        for (int i : col_rows(j))
                            if (row_alive_[i] && !rin[i]) rin[i] = 1, srows.push_back(i);
                    std::sort(srows.begin(), srows.end());
                }
                Sub sub = make_sub_rows(srows);
                add_work(2 * visited + 6 * (long long)sub.col.size() + (n_ + m_) / 4);
                std::unique_ptr<ProfScope> pctor(new ProfScope(this, "  (Propagator ctor+reset)"));
                Propagator prop(sub.m, sub.n, sub.rstart, sub.col, sub.val, sub.lo, sub.hi, sub.integer);
                prop.opt.feas_tol = 1e-7;
                prop.reset(sub.lb.data(), sub.ub.data());
                pctor.reset();
                std::unique_ptr<ProfScope> pprop(new ProfScope(this, "  (propagate_all)"));
                const bool prop_ok = prop.propagate_all(10);
                pprop.reset();
                if (!prop_ok) {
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
                    if (!cand[j]) continue;   // (some of its rows are not in sub)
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
                // dual bounds: a column no row stops from increasing, whose
                // cost does not ask for it, needs at most the largest value
                // one of its rows can ask for (every row holds there whatever
                // the others take; above it only the cost moves). Mirrored
                // for decreasing. neos-3627168-kasai: integers in big-M rows
                // x + w <= 25000 z with z unbounded got z <= 1 (HiGHS's
                // presolve does the same), then coefficient tightening took
                // 25000 -> 9000: root LP 945808 -> 954341
                if (!o_.dual_bounds || (to_lb.empty() && to_ub.empty() && status == "reduced")) ep_dualb_ = ep_prop_;
                if (o_.dual_bounds && to_lb.empty() && to_ub.empty() && status == "reduced") {
                    long long nb = 0;
                    // per column: its (row, coefficient) entries
                    std::vector<int> cstart(sub.n + 1, 0), crow;
                    std::vector<double> cval;
                    for (int e = 0; e < sub.rstart[sub.m]; ++e) ++cstart[sub.col[e] + 1];
                    for (int k = 0; k < sub.n; ++k) cstart[k + 1] += cstart[k];
                    crow.resize(cstart[sub.n]), cval.resize(cstart[sub.n]);
                    {
                        std::vector<int> fill(cstart.begin(), cstart.end() - 1);
                        for (int r = 0; r < sub.m; ++r)
                            for (int e = sub.rstart[r]; e < sub.rstart[r + 1]; ++e)
                                crow[fill[sub.col[e]]] = r, cval[fill[sub.col[e]]++] = sub.val[e];
                    }
                    for (int k = 0; k < sub.n; ++k) {
                        const int j = sub.cols[k];
                        if (!cand[j]) continue;
                        const double cl = c_[j], l = lb_[j], u = ub_[j];
                        const bool upward = up[k] == 0 && cl >= 0 && down[k] > 0;    // a new upper bound
                        const bool downward = down[k] == 0 && cl <= 0 && up[k] > 0;  // a new lower bound
                        if (!upward && !downward) continue;
                        double need = upward ? l : u;   // the bound: max (upward) / min (downward) over rows
                        bool ok = std::isfinite(need);
                        for (int ce = cstart[k]; ce < cstart[k + 1] && ok; ++ce) {
                            const int r = crow[ce];
                            const double a = cval[ce];
                            if (a == 0.0 || sub.rstart[r + 1] - sub.rstart[r] > 1000) {   // (long rows: not worth it)
                                ok = sub.rstart[r + 1] - sub.rstart[r] <= 1000;
                                continue;
                            }
                            // the others' worst activity for this row's finite side
                            const bool use_hi = upward ? (a < 0) : (a > 0);   // the side that locks k
                            const double side = use_hi ? sub.hi[r] : sub.lo[r];
                            if (!std::isfinite(side)) continue;
                            double worst = 0.0;
                            for (int e = sub.rstart[r]; e < sub.rstart[r + 1] && ok; ++e) {
                                const int q = sub.col[e];
                                if (q == k) continue;
                                const double v = sub.val[e];
                                const double bnd = use_hi ? (v > 0 ? nu[q] : nl[q]) : (v > 0 ? nl[q] : nu[q]);
                                if (!std::isfinite(bnd)) ok = false;
                                else worst += v * bnd;
                            }
                            if (!ok) break;
                            // a z (+) worst {<=, >=} side
                            const double z = (side - worst) / a;
                            need = upward ? std::max(need, z) : std::min(need, z);
                        }
                        if (!ok || !std::isfinite(need)) continue;
                        if (sub.integer[k]) need = upward ? std::ceil(need - 1e-9) : std::floor(need + 1e-9);
                        else need = upward ? need + 1e-9 * (1 + std::fabs(need)) : need - 1e-9 * (1 + std::fabs(need));
                        // (an infinite bound: any finite one is tighter; 1e-9 (1 + inf) would be inf - inf)
                        if (upward && (!std::isfinite(u) || need < u - 1e-9 * (1 + std::fabs(u)) - (sub.integer[k] ? 0.5 : 0.0))) {
                            ub_[j] = std::max(need, l), ++nb;
                        } else if (downward && (!std::isfinite(l) || need > l + 1e-9 * (1 + std::fabs(l)) + (sub.integer[k] ? 0.5 : 0.0))) {
                            lb_[j] = std::min(need, u), ++nb;
                        }
                    }
                    if (nb) st_.dual_bounds += nb, changed = true;
                }
            }
            prof_mark("6. coefficient tightening (one-sided row", changed);
            // --- 6. coefficient tightening (one-sided rows, binaries)
            if (o_.tighten_coefficients && !changed) {
                const long long k = tighten_coefficients();
                if (k) st_.coef_tightened += k, changed = true;
            }
            prof_mark("7. parallel rows", changed);
            // --- 7. parallel rows
            if (o_.parallel_rows && !changed) {
                const long long k = parallel_rows();
                if (k < 0) {
                    status = "infeasible";
                    break;
                }
                if (k) st_.parallel_rows += k, changed = true;
            }
            prof_mark("7a. nearly parallel rows (but for single", changed);
            // --- 7a. nearly parallel rows (but for singleton columns)
            if (o_.near_parallel && !changed) {
                const long long k = near_parallel_rows();
                if (k) st_.near_parallel_rows += k, changed = true;
            }
            prof_mark("7b. parallel columns (identical, of equa", changed);
            // --- 7b. parallel columns (identical, of equal cost and type):
            //         merged into one with the bounds summed (HiGHS's
            //         parallel columns; krka: 6435, physiciansched6-2: 30191)
            if (o_.parallel_cols && !changed) {
                const long long k = parallel_cols();
                if (k) st_.parallel_cols += k, changed = true;
            }
            prof_mark("7c. dominated parallel columns (identica", changed);
            // --- 7c. dominated parallel columns (identical, costs differ)
            if (o_.dominated_parallel && !changed) {
                const long long k = dominated_parallel_cols();
                if (k) st_.dominated_parallel += k, changed = true;
            }
            prof_mark("7d. worst-case dual bounds (HiGHS's dual", changed);
            // --- 7d. worst-case dual bounds (HiGHS's dual fixing, bounds)
            if (o_.dual_worst && !changed) {
                const long long k = dual_worst_bounds();
                if (k) st_.dual_worst += k, changed = true;
            }
            prof_mark("8. doubleton equations", changed);
            // --- 8. doubleton equations
            if (o_.doubletons && !changed) {
                const long long k = doubletons();
                if (k < 0) {
                    status = "infeasible";
                    break;
                }
                if (k) st_.doubletons += k, changed = true;
            }
            prof_mark("8b. simple probing on single equations", changed);
            // --- 8b. simple probing on single equations
            if (o_.eq_probe && !changed) {
                const long long k = equation_probing();
                if (k) changed = true;
            }
            prof_mark("9. implied-free continuous column single", changed);
            // --- 9. implied-free continuous column singletons in equalities
            if (o_.free_singletons && !changed) {
                const long long k = free_singletons();
                if (k) st_.free_singletons += k, changed = true;
            }
            prof_mark("9b. implied-free continuous columns in a", changed);
            // --- 9b. implied-free continuous columns in a few rows,
            //         substituted out through an equality (aggregation)
            if (o_.aggregate && !changed && !wind_down && wsecs(agg_work_) < o_.aggregate_seconds) {
                const long long k = aggregate();
                agg_work_ += 3 * agg_visited_ + 50 * std::max(0LL, k);   // its scans, its substitutions (estimate)
                add_work(3 * agg_visited_ + 50 * std::max(0LL, k));
                if (k < 0) {
                    status = "infeasible";
                    break;
                }
                if (k) st_.aggregated += k, changed = true;
            }
            prof_mark("10b. enumeration of short binary rows (a", changed);
            // --- 10b. enumeration of short binary rows (a few calls, each
            //          after the rest has settled)
            if (o_.enumerate && !changed && enum_calls < 3 && (!wind_down || enum_paid)) {
                ++enum_calls;
                const long long r = enumerate_rows();
                enum_paid = r > 0;
                if (r < 0) {
                    status = "infeasible";
                    break;
                }
                if (r) changed = true;
            }
            prof_mark("10a. sparsify", changed);
            // --- 10a. sparsify: once the rest has settled, again after a
            //          probing call (HiGHS)
            if (o_.sparsify && !changed && !wind_down && try_sparsify && wsecs(sparsify_work_) < o_.sparsify_seconds) {
                try_sparsify = false;
                const long long k = sparsify();
                if (k) changed = true;
            }
            prof_mark("10. probing on binaries, once the rest i", changed);
            // --- 10. probing on binaries, once the rest is done
            if (o_.probing && !changed && !wind_down && probe_more && probe_calls < std::max(1, o_.probe_max_calls)) {
                ++probe_calls;
                const long long fixed0 = st_.probe_fixed;
                const long long r = probe();
                // again only after fixings: repeated calls that tightened and
                // substituted (radiationm18-12-05: 1499 vs 453 substituted) left
                // the heuristics without a solution there and on icir97_tension
                probe_more = st_.probe_fixed > fixed0;
                try_sparsify = true;
                if (r < 0) {
                    status = "infeasible";
                    break;
                }
                if (r) changed = true;
            }
            prof_mark("10d. dominated binary columns, once the ", changed);
            // --- 10d. dominated binary columns, once the rest has settled
            if (o_.dominated_cols && !changed && !wind_down && !dominated_once) {
                dominated_once = true;
                const long long k = dominated_columns();
                if (k) st_.dominated_cols += k, changed = true;
            }
            prof_mark("10e. dominated columns in general (a few", changed);
            // --- 10e. dominated columns in general (a few calls: each fixing
            //          makes rows shorter, and doubletons follow)
            if (o_.dominated_general && !changed && !wind_down && general_dom_calls < 3) {
                ++general_dom_calls;
                const long long k = dominated_columns_general();
                if (k) st_.dominated_general += k, changed = true;
            }
            prof_mark("10c. clique merging, once, after probing", changed);
            // --- 10c. clique merging, once, after probing (HiGHS: finaliseProbing)
            if (o_.clique_merge && !changed && !wind_down && probe_calls > 0 && !merged_once) {
                merged_once = true;
                const long long r = clique_merge();
                if (r < 0) {
                    status = "infeasible";
                    break;
                }
                if (r) changed = true;
                // probing once more on the lifted rows (HiGHS probes on its merged clique table)
                if (r && o_.probe_after_merge) probe_more = true;
            }
            if (!changed) break;
        }
        prof_mark("end", false);
        prof_report();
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
    long long enum_work_ = 0;
    long long agg_visited_ = 0;   // aggregate()'s scans in its last call   // enumeration's work so far
    long long sparsify_work_ = 0;   // sparsify()'s work so far
    // probing's binary conflicts, as clique literal pairs over the original
    // columns (2 j: x_j, 2 j + 1: 1 - x_j), for clique_merge
    std::vector<std::pair<int, int>> probe_edges_;
    PresolveStats st_;

    void build_cur() {
        ProfScope ps(this, "  (build_cur)");
        cur_.assign(m_, {});
        for (int i = 0; i < m_; ++i) {
            if (!row_alive_[i]) continue;
            // explicit zeros (coefficient tightening leaves them) are not
            // entries: kept, a row looked longer than it is and rows parallel
            // but for a zero were missed (neos8: 14 k parallel rows left,
            // found only by presolving the output again)
            for (const Entry& e : R_[i])
                if (col_alive_[e.first] && e.second != 0.0) cur_[i].push_back(e);
        }
    }

    // ---- incremental rounds (HiGHS HPresolve's changed rows / columns) ----
    // colidx_[j]: the rows whose R_ holds j (a superset: duplicates and rows
    // that lost j are dropped by col_rows). sync() brings cur_ up to date with
    // R_ and the live rows and columns, rebuilding only the rows that
    // changed, and stamps what changed since the last sync with a new epoch:
    // col_ep_ (bounds, cost, type, alive), row_ep_ (entries, sides, alive),
    // rowd_ep_ (row_ep_, or a bound or alive change of one of its columns).
    // A pass remembers the epoch it last ran at and looks only at what was
    // stamped since: everything else gives what it gave then.
    std::vector<std::vector<int>> colidx_;
    std::vector<int> col_ep_, row_ep_, rowd_ep_;
    std::vector<int> cent_ep_;   // a column's live entries changed (a row of it rewritten, dead or gone)
    std::vector<int> ent_pending_;
    std::vector<long long> rmod_, cval_;   // row_changed counter per row; per column, the counter it was last compacted at
    long long rmod_ctr_ = 0;
    std::vector<char> cunsorted_;   // colidx_[j] appended since it was last sorted   // columns whose entries a pass changed in cur_ directly (sparsify)
    int epoch_ = 0;
    int ep_empty_cols_ = 0;   // the epoch step 2 last looked at
    std::vector<char> dbl_retry_, eqp_retry_;   // rows a batch turned away (doubletons, equation probing)
    int ep_prop_ = 0;         // ... step 4 (propagation, redundant rows, dual fixing)
    int ep_dualb_ = 0;        // ... the dual bounds in step 5
    int ep_pcol_ = 0, ep_dpar_ = 0, ep_dw_ = 0, ep_agg_ = 0, ep_tc_ = 0, ep_dbl_ = 0, ep_eqp_ = 0, ep_fs_ = 0;   // ... the passes
    std::vector<double> s_lb_, s_ub_, s_c_, s_lo_, s_hi_;
    std::vector<char> s_calive_, s_ralive_, s_int_, rtouch_, srefresh_;
    std::vector<int> rtouched_, refresh_;
    long long live_nz_ = 0;
    const bool check_inc_ = std::getenv("FEDMIP_PRESOLVE_CHECK") != nullptr;
    // FEDMIP_PRESOLVE_FULL=<bitmask>: those passes look at everything (debugging)
    const long full_mask_ = std::getenv("FEDMIP_PRESOLVE_FULL") ? std::atol(std::getenv("FEDMIP_PRESOLVE_FULL")) : 0;
    int since(int ep, int bit) const { return (full_mask_ >> bit) & 1 ? 0 : ep; }

    // R_[i] was rewritten (entries or values)
    void row_changed(int i) {
        if (!rtouch_[i]) rtouch_[i] = 1, rtouched_.push_back(i);
        rmod_[i] = ++rmod_ctr_;
        for (const Entry& e : R_[i])
            if (colidx_[e.first].empty() || colidx_[e.first].back() != i) colidx_[e.first].push_back(i), cunsorted_[e.first] = 1;
    }
    static bool row_has(const Row& r, int j) {
        auto it = std::lower_bound(r.begin(), r.end(), j, [](const Entry& e, int c) { return e.first < c; });
        return it != r.end() && it->first == j;
    }
    static const Entry* row_find(const Row& r, int j) {
        auto it = std::lower_bound(r.begin(), r.end(), j, [](const Entry& e, int c) { return e.first < c; });
        return it != r.end() && it->first == j ? &*it : nullptr;
    }
    // the rows whose R_ holds j (dead ones too), compacted
    // (only rows rewritten since the column was last compacted can have lost
    // it; only a row_changed since then can have appended out of order)
    const std::vector<int>& col_rows(int j) {
        std::vector<int>& v = colidx_[j];
        if (cunsorted_[j]) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
            cunsorted_[j] = 0;
        }
        const long long since = cval_[j];
        size_t w = 0;
        for (int i : v)
            if (rmod_[i] <= since || row_has(R_[i], j)) v[w++] = i;
        v.resize(w);
        cval_[j] = rmod_ctr_;
        if (check_inc_)
            for (int i : v)
                if (!row_has(R_[i], j)) {
                    std::fprintf(stderr, "presolve check: colidx_[%d] holds row %d without it\n", j, i);
                    std::abort();
                }
        return v;
    }
    // (the columns of its old and new live entries: theirs changed)
    void refresh_row(int i) {
        live_nz_ -= (long long)cur_[i].size();
        for (const Entry& e : cur_[i]) cent_ep_[e.first] = epoch_;
        cur_[i].clear();
        if (row_alive_[i])
            for (const Entry& e : R_[i])
                if (col_alive_[e.first] && e.second != 0.0) cur_[i].push_back(e), cent_ep_[e.first] = epoch_;
        live_nz_ += (long long)cur_[i].size();
        row_ep_[i] = rowd_ep_[i] = epoch_;
    }
    void sync() {
        ProfScope ps(this, "  (sync)");
        ++epoch_;
        long long visited = 0;
        if (s_lb_.empty()) {
            colidx_.assign(n_, {});
            rmod_.assign(m_, 0), cval_.assign(n_, 0), cunsorted_.assign(n_, 0), rmod_ctr_ = 0;
            for (int i = 0; i < m_; ++i)
                for (const Entry& e : R_[i]) colidx_[e.first].push_back(i);
            col_ep_.assign(n_, epoch_), row_ep_.assign(m_, epoch_), rowd_ep_.assign(m_, epoch_), cent_ep_.assign(n_, epoch_);
            rtouch_.assign(m_, 0), srefresh_.assign(m_, 0), dbl_retry_.assign(m_, 0), eqp_retry_.assign(m_, 0);
            cur_.assign(m_, {});
            live_nz_ = 0;
            for (int i = 0; i < m_; ++i) refresh_row(i), visited += (long long)R_[i].size();
            s_lb_ = lb_, s_ub_ = ub_, s_c_ = c_, s_int_ = int_, s_calive_ = col_alive_;
            s_lo_ = row_lo_, s_hi_ = row_hi_, s_ralive_ = row_alive_;
            add_work(2 * visited);
            return;
        }
        refresh_.clear();
        auto want = [&](int i) {
            if (!srefresh_[i]) srefresh_[i] = 1, refresh_.push_back(i);
        };
        for (int j = 0; j < n_; ++j) {
            const bool alive_ch = col_alive_[j] != s_calive_[j];
            const bool bnd_ch = alive_ch || lb_[j] != s_lb_[j] || ub_[j] != s_ub_[j];
            if (!bnd_ch && c_[j] == s_c_[j] && int_[j] == s_int_[j]) continue;
            col_ep_[j] = epoch_;
            if (bnd_ch) {
                for (int i : colidx_[j]) {
                    rowd_ep_[i] = epoch_;
                    if (alive_ch) want(i);
                }
                visited += (long long)colidx_[j].size();
            }
            s_lb_[j] = lb_[j], s_ub_[j] = ub_[j], s_c_[j] = c_[j], s_int_[j] = int_[j], s_calive_[j] = col_alive_[j];
        }
        for (int i = 0; i < m_; ++i) {
            const bool alive_ch = row_alive_[i] != s_ralive_[i];
            if (!alive_ch && !rtouch_[i] && row_lo_[i] == s_lo_[i] && row_hi_[i] == s_hi_[i]) continue;
            row_ep_[i] = rowd_ep_[i] = epoch_;
            if (alive_ch || rtouch_[i]) want(i);
            s_lo_[i] = row_lo_[i], s_hi_[i] = row_hi_[i], s_ralive_[i] = row_alive_[i];
        }
        for (int i : rtouched_) rtouch_[i] = 0;
        rtouched_.clear();
        for (int j : ent_pending_) cent_ep_[j] = epoch_;
        ent_pending_.clear();
        for (int i : refresh_) srefresh_[i] = 0, refresh_row(i), visited += (long long)R_[i].size();
        add_work(2 * visited + (n_ + m_) / 4);
        if (check_inc_) check_cur();
    }
    void check_cur() {
        for (int i = 0; i < m_; ++i) {
            Row full;
            if (row_alive_[i])
                for (const Entry& e : R_[i])
                    if (col_alive_[e.first] && e.second != 0.0) full.push_back(e);
            if (full != cur_[i]) std::fprintf(stderr, "FEDMIP_PRESOLVE_CHECK: row %d stale (epoch %d)\n", i, epoch_), std::abort();
            for (size_t k = 1; k < R_[i].size(); ++k)
                if (!(R_[i][k - 1].first < R_[i][k].first)) std::fprintf(stderr, "FEDMIP_PRESOLVE_CHECK: row %d unsorted\n", i), std::abort();
            for (const Entry& e : R_[i])
                if (std::find(colidx_[e.first].begin(), colidx_[e.first].end(), i) == colidx_[e.first].end())
                    std::fprintf(stderr, "FEDMIP_PRESOLVE_CHECK: column %d misses row %d\n", e.first, i), std::abort();
        }
    }

    // since an epoch: cand[j] = 1 and cols the live columns changed, in a
    // row that changed or lost an entry (or whose column bounds moved), or
    // in a row that died; rows the live rows among those rows
    long long near_changes(int since, std::vector<int>& rows, std::vector<int>& cols, std::vector<char>& cand) {
        long long visited = 0;
        cand.assign(n_, 0), rows.clear(), cols.clear();
        for (int j = 0; j < n_; ++j)
            if (col_alive_[j] && (col_ep_[j] > since || cent_ep_[j] > since)) cand[j] = 1;
        for (int i = 0; i < m_; ++i) {
            if (rowd_ep_[i] <= since) continue;
            if (row_alive_[i]) rows.push_back(i);
            const Row& r = row_alive_[i] ? cur_[i] : R_[i];
            visited += (long long)r.size();
            for (const Entry& e : r)
                if (col_alive_[e.first]) cand[e.first] = 1;
        }
        for (int j = 0; j < n_; ++j)
            if (cand[j]) cols.push_back(j);
        return visited + (n_ + m_) / 4;
    }

    // a live column's entries (live rows, ascending), from the index
    long long col_entries(int j, std::vector<Entry>& out) {
        out.clear();
        const std::vector<int>& v = col_rows(j);
        for (int i : v)
            if (row_alive_[i])
                if (const Entry* e = row_find(cur_[i], j)) out.push_back({i, e->second});
        return (long long)v.size() * 4;
    }
    // the entries of the given live columns into C[j]: one at a time from
    // the index, or (many of them: the first call, or most changed) in one
    // pass over the live rows
    long long cols_entries(const std::vector<int>& cols, std::vector<std::vector<Entry>>& C) {
        if (C.size() != (size_t)n_) C.assign(n_, {});
        long long visited = 0;
        if ((long long)cols.size() * 8 > (long long)n_) {
            std::vector<char> want(n_, 0);
            for (int j : cols) want[j] = 1, C[j].clear();
            for (int i = 0; i < m_; ++i) {
                if (!row_alive_[i]) continue;
                for (const Entry& e : cur_[i])
                    if (want[e.first]) C[e.first].push_back({i, e.second});
                visited += (long long)cur_[i].size();
            }
            return visited + n_ / 4;
        }
        for (int j : cols) visited += col_entries(j, C[j]);
        return visited;
    }
    // a cached hash of each live column's entries and type (HiGHS's
    // parallel columns), brought up to date for the columns changed since
    std::vector<uint64_t> chash_;
    std::vector<int> clen_;
    int ep_hash_ = 0;
    long long update_hashes() {
        if (chash_.empty()) chash_.assign(n_, 0), clen_.assign(n_, 0);
        std::vector<int> rows, cols;
        std::vector<char> cand;
        long long visited = near_changes(since(ep_hash_, 9), rows, cols, cand);
        ep_hash_ = epoch_;
        std::vector<std::vector<Entry>> CC;
        visited += cols_entries(cols, CC);
        for (int j : cols) {
            const std::vector<Entry>& C = CC[j];
            uint64_t x = 1469598103934665603ULL ^ (uint64_t)int_[j];
            auto mix = [&](uint64_t v) { x = (x ^ v) * 1099511628211ULL; };
            for (const Entry& e : C) {
                uint64_t vb;
                double v = e.second;
                std::memcpy(&vb, &v, 8);
                mix((uint64_t)e.first), mix(vb);
            }
            chash_[j] = x, clen_[j] = (int)C.size();
        }
        return visited;
    }
    // the groups (each ascending) of >= 2 live columns of one hash holding
    // a column with cand set; C filled for their columns
    long long hash_groups(const std::vector<char>& cand, bool finite_lb, std::vector<std::vector<int>>& groups,
                          std::vector<std::vector<Entry>>& C) {
        long long visited = update_hashes();
        std::vector<std::pair<uint64_t, int>> h;
        for (int j = 0; j < n_; ++j)
            if (col_alive_[j] && clen_[j] > 0 && lb_[j] != ub_[j] && (!finite_lb || std::isfinite(lb_[j]))) h.push_back({chash_[j], j});
        std::sort(h.begin(), h.end());
        visited += 2 * (long long)h.size();
        groups.clear();
        std::vector<int> members;
        for (size_t g = 0; g < h.size();) {
            size_t e = g;
            bool any = false;
            while (e < h.size() && h[e].first == h[g].first) any |= cand[h[e].second] != 0, ++e;
            if (e - g >= 2 && any) {
                groups.emplace_back();
                for (size_t t = g; t < e; ++t) groups.back().push_back(h[t].second), members.push_back(h[t].second);
            }
            g = e;
        }
        C.assign(n_, {});
        visited += cols_entries(members, C);
        return visited;
    }
    // row activity bounds (finite part, count of infinite terms) for the given rows
    struct Act {
        std::vector<double> amn, amx;
        std::vector<int> nmn, nmx;
    };
    long long activities(const std::vector<int>& rows, Act& A) {
        if (A.amn.size() != (size_t)m_) A.amn.assign(m_, 0.0), A.amx.assign(m_, 0.0), A.nmn.assign(m_, 0), A.nmx.assign(m_, 0);
        long long visited = 0;
        for (int i : rows) {
            double mn = 0.0, mx = 0.0;
            int imn = 0, imx = 0;
            for (const Entry& e : cur_[i]) {
                const double a = e.second, l = lb_[e.first], u = ub_[e.first];
                const double bmin = a > 0 ? l : u, bmax = a > 0 ? u : l;
                if (std::isfinite(bmin)) mn += a * bmin; else ++imn;
                if (std::isfinite(bmax)) mx += a * bmax; else ++imx;
            }
            A.amn[i] = mn, A.amx[i] = mx, A.nmn[i] = imn, A.nmx[i] = imx;
            visited += (long long)cur_[i].size();
        }
        return visited;
    }
    // the live rows of the given columns' entries (ascending)
    std::vector<int> rows_of_entries(const std::vector<std::vector<Entry>>& C, const std::vector<int>& cols) {
        std::vector<int> rows;
        std::vector<char> in(m_, 0);
        for (int j : cols)
            for (const Entry& e : C[j])
                if (!in[e.first]) in[e.first] = 1, rows.push_back(e.first);
        std::sort(rows.begin(), rows.end());
        return rows;
    }

    // FEDMIP_PRESOLVE_PROF: wall time and work per section of run()
    bool prof_on_ = std::getenv("FEDMIP_PRESOLVE_PROF") != nullptr;
    std::map<std::string, std::array<double, 4>> prof_;   // seconds, work, calls, rounds it changed
    bool prof_attr_ = false;
    std::string prof_cur_;
    Clock::time_point prof_t_{};
    long long prof_w_ = 0;
    void prof_mark(const char* next, bool ch = false) {
        if (!prof_on_) return;
        if (ch && !prof_attr_ && !prof_cur_.empty()) prof_[prof_cur_][3] += 1, prof_attr_ = true;
        if (std::string(next) == "round head") prof_attr_ = false;
        const auto t = Clock::now();
        const long long w = work_now();
        if (!prof_cur_.empty()) {
            auto& v = prof_[prof_cur_];
            v[0] += std::chrono::duration<double>(t - prof_t_).count(), v[1] += (double)(w - prof_w_), v[2] += 1;
        }
        prof_cur_ = next, prof_t_ = t, prof_w_ = w;
    }
    struct ProfScope {
        Presolver* p;
        const char* k;
        Clock::time_point t;
        long long w;
        ProfScope(Presolver* p_, const char* k_) : p(p_), k(k_), t(Clock::now()), w(work_now()) {}
        ~ProfScope() {
            if (!p->prof_on_) return;
            auto& v = p->prof_[k];
            v[0] += std::chrono::duration<double>(Clock::now() - t).count(), v[1] += (double)(work_now() - w), v[2] += 1;
        }
    };
    void prof_report() {
        if (!prof_on_) return;
        struct rusage ru;
        getrusage(RUSAGE_SELF, &ru);
        std::fprintf(stderr, "presolve prof: rounds %d, peak RSS %.0f MB\n", st_.rounds, ru.ru_maxrss / 1024.0);
        for (auto& [k, v] : prof_)
            std::fprintf(stderr, "presolve prof %-34s %8.3f s %10.3g work %6.0f calls %5.0f changed\n", k.c_str(), v[0], v[1], v[2], v[3]);
    }

    // the live rows and columns renumbered (presolve's `sub`)
    struct Sub {
        int m = 0, n = 0;
        std::vector<int> rows, cols, rstart{0}, col;
        std::vector<double> val, lo, hi, lb, ub;
        std::vector<char> integer;
    };
    // the given live rows (ascending) and the columns in them
    Sub make_sub_rows(const std::vector<int>& rows) const {
        ProfScope ps(const_cast<Presolver*>(this), "  (make_sub)");
        Sub s;
        std::vector<int> pos(n_, -1);
        std::vector<char> in(n_, 0);
        for (int i : rows)
            for (const Entry& e : cur_[i]) in[e.first] = 1;
        for (int j = 0; j < n_; ++j)
            if (in[j]) pos[j] = (int)s.cols.size(), s.cols.push_back(j);
        for (int i : rows) {
            s.rows.push_back(i);
            for (const Entry& e : cur_[i]) s.col.push_back(pos[e.first]), s.val.push_back(e.second);
            s.rstart.push_back((int)s.col.size());
            s.lo.push_back(row_lo_[i]), s.hi.push_back(row_hi_[i]);
        }
        s.m = (int)s.rows.size(), s.n = (int)s.cols.size();
        for (int j : s.cols) s.lb.push_back(lb_[j]), s.ub.push_back(ub_[j]), s.integer.push_back(int_[j]);
        return s;
    }
    Sub make_sub() const {
        ProfScope ps(const_cast<Presolver*>(this), "  (make_sub)");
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
        long long count = 0, visited = (n_ + m_) / 4;
        std::vector<double> a;
        const int since = this->since(ep_tc_, 5);
        ep_tc_ = epoch_;
        for (int i = 0; i < m_; ++i) {
            if (!row_alive_[i] || rowd_ep_[i] <= since) continue;
            visited += (long long)R_[i].size();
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
                row_changed(i);
            }
        }
        add_work(2 * visited);
        return count;
    }

    // Rows i, k with the same columns and proportional coefficients but for
    // their singleton columns (columns in no other row), one an equation e:
    // the other row r gets -lam e added (lam = r's coefficient over e's on a
    // shared column), the shared columns cancel and r keeps its singletons
    // plus e's scaled ones (then a singleton row, a doubleton, or rows of
    // singletons only). As HiGHS: at most one singleton in each row unless
    // the equation has none (then nothing is filled in); with one singleton
    // in each, one of the two must be the equation. Each row takes part in
    // one addition a call. Only multiples of equations are added: the
    // feasible set is the same and the postsolve has nothing to undo.
    long long near_parallel_rows() {
        std::vector<int> cnt(n_, 0);
        long long work = 0;
        for (int i = 0; i < m_; ++i)
            for (const Entry& e : cur_[i]) ++cnt[e.first];
        std::vector<int> rows, nsing(m_, 0), nshared(m_, 0);
        std::vector<int64_t> key;
        const uint64_t mask = (1ULL << 40) - 1;
        for (int i = 0; i < m_; ++i) {
            if (!row_alive_[i] || cur_[i].size() < 2) continue;
            work += (long long)cur_[i].size();
            double scale = 0.0;
            uint64_t h = 0;
            int ns = 0, nn = 0;
            for (const Entry& e : cur_[i]) {
                if (cnt[e.first] == 1) {
                    ++ns;
                    continue;
                }
                if (scale == 0.0) scale = e.second;
                const int64_t q = (int64_t)std::nearbyint(e.second / scale * 1e6);
                h += ((uint64_t)(int64_t)e.first * 1000003ULL + (uint64_t)q * 7919ULL) & mask;
                ++nn;
            }
            if (nn == 0) continue;
            nsing[i] = ns, nshared[i] = nn;
            rows.push_back(i);
            key.push_back((int64_t)(h * 131ULL + (uint64_t)nn));
        }
        add_work(4 * work);
        std::vector<int> order(rows.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return key[a] < key[b] || (key[a] == key[b] && rows[a] < rows[b]); });
        auto is_eq = [&](int i) { return row_lo_[i] == row_hi_[i] && std::isfinite(row_hi_[i]); };
        // the non-singleton parts parallel: lam with r = lam e on them
        auto parallel = [&](int e, int r, double& lam) {
            const Row &A = cur_[e], &B = cur_[r];
            size_t a = 0, b = 0;
            lam = 0.0;
            while (true) {
                while (a < A.size() && cnt[A[a].first] == 1) ++a;
                while (b < B.size() && cnt[B[b].first] == 1) ++b;
                if (a == A.size() || b == B.size()) return a == A.size() && b == B.size() && lam != 0.0;
                if (A[a].first != B[b].first) return false;
                if (lam == 0.0) lam = B[b].second / A[a].second;
                else if (std::fabs(B[b].second - lam * A[a].second) > 1e-9 * std::max(1.0, std::fabs(B[b].second))) return false;
                ++a, ++b;
            }
        };
        std::vector<char> busy(m_, 0);
        long long done = 0;
        for (size_t g = 0; g < order.size();) {
            size_t h = g;
            while (h < order.size() && key[order[h]] == key[order[g]]) ++h;
            for (size_t p = g; p < h; ++p)
                for (size_t q = p + 1; q < h; ++q) {
                    const int i = rows[order[p]], k = rows[order[q]];
                    if (busy[i] || busy[k]) continue;
                    const int si = nsing[i], sk = nsing[k];
                    if (si == 0 && sk == 0) continue;   // parallel rows proper (parallel_rows)
                    int e = -1;
                    if (si > 1 || sk > 1) {
                        if (si == 0 && is_eq(i)) e = i;
                        else if (sk == 0 && is_eq(k)) e = k;
                    } else {
                        if (is_eq(i)) e = i;
                        else if (is_eq(k)) e = k;
                    }
                    if (e < 0) continue;
                    const int r = e == i ? k : i;
                    // only when r gets shorter (e's singletons fewer than the
                    // shared columns): two doubleton equations sharing a column,
                    // each with a singleton, went back and forth for every
                    // round (physiciansched3-3: 200 rounds, probing never ran)
                    if (nsing[e] >= nshared[e]) continue;
                    double lam;
                    if (!parallel(e, r, lam) || !(1e-3 <= std::fabs(lam) && std::fabs(lam) <= 1e3)) continue;
                    // r -= lam e over R_ (entries of dead columns kept as they are)
                    std::vector<char> shared(n_, 0);
                    for (const Entry& x : cur_[e]) shared[x.first] = 1;
                    Row nr;
                    for (const Entry& x : R_[r]) {
                        if (!col_alive_[x.first]) nr.push_back(x);
                        else if (!shared[x.first]) nr.push_back(x);
                        else if (cnt[x.first] == 1) nr.push_back(x);   // cannot be: e's and r's columns differ there
                    }
                    for (const Entry& x : cur_[e])
                        if (cnt[x.first] == 1) nr.push_back({x.first, -lam * x.second});
                    std::sort(nr.begin(), nr.end(), [](const Entry& a, const Entry& b) { return a.first < b.first; });
                    const double b = row_hi_[e];
                    row_lo_[r] -= lam * b, row_hi_[r] -= lam * b;
                    R_[r].swap(nr);
                    row_changed(r);
                    busy[e] = busy[r] = 1;
                    ++done;
                }
            g = h;
        }
        if (done) sync();
        return done;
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
        // rows of one key ordered by their content (columns, then normalised
        // coefficients): the key is a sum over the entries, rows with other
        // columns collide (time-indexed (5, 10) and (6, 9)) and, between two
        // parallel rows in the order, hid the pair (neos8: 14 k parallel
        // rows left, turama 17 k)
        auto content_less = [&](int a, int b) {
            const Row &A = cur_[rows[a]], &B = cur_[rows[b]];
            if (A.size() != B.size()) return A.size() < B.size();
            for (size_t k = 0; k < A.size(); ++k)
                if (A[k].first != B[k].first) return A[k].first < B[k].first;
            for (size_t k = 0; k < A.size(); ++k) {
                const int64_t qa = (int64_t)std::nearbyint(A[k].second / A[0].second * 1e6);
                const int64_t qb = (int64_t)std::nearbyint(B[k].second / B[0].second * 1e6);
                if (qa != qb) return qa < qb;
            }
            return rows[a] < rows[b];
        };
        std::sort(order.begin(), order.end(), [&](int a, int b) { return key[a] != key[b] ? key[a] < key[b] : content_less(a, b); });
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
        // the rows holding a substituted column (all rows' R_, dead ones too)
        std::vector<int> hit_rows;
        {
            std::vector<char> seen(m_, 0);
            for (const auto& sb : subs)
                for (int i : col_rows(sb.j))
                    if (!seen[i]) seen[i] = 1, hit_rows.push_back(i);
            std::sort(hit_rows.begin(), hit_rows.end());
        }
        long long visited = 0;
        for (int i : hit_rows) {
            Row& row = R_[i];
            visited += (long long)row.size();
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
            row_changed(i);
        }
        add_work(4 * visited);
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

    // HiGHS's sparsify (HPresolveSparsify.cpp): for each equation e
    // (shortest first), the rows holding its sparsest column (or, when that
    // column is continuous or binary, all its columns but the sparsest one)
    // get e times the scale that cancels the most of their entries, when it
    // cancels more than it fills in: at most one fill (none when a
    // continuous e meets a row with integers, never a general integer), a
    // scale of at most 1e3, no scale that leaves a near-cancelled entry. The
    // feasible set is the same (only multiples of equations added), so the
    // postsolve has nothing to undo. Rows changed here are not used again
    // within the call (the column lists are the call's start's).
    // Returns the nonzeros removed.
    long long sparsify() {
        const long long w0 = work_now();
        std::vector<std::vector<Entry>> colrows(n_);
        std::vector<int> rowint(m_, 0);
        std::vector<std::pair<int, int>> eqs;
        long long work = 0;
        for (int i = 0; i < m_; ++i) {
            if (!row_alive_[i]) continue;
            for (const Entry& e : cur_[i]) colrows[e.first].push_back({i, e.second}), rowint[i] += int_[e.first] ? 1 : 0;
            work += (long long)cur_[i].size();
            if (cur_[i].size() >= 2 && row_lo_[i] == row_hi_[i] && std::isfinite(row_hi_[i])) eqs.push_back({(int)cur_[i].size(), i});
        }
        std::sort(eqs.begin(), eqs.end());
        const double min_nz = std::sqrt(1e-6), small = 1e-9;
        std::vector<char> touched(m_, 0);
        auto find = [&](int r, int j) -> const double* {
            const Row& row = cur_[r];
            auto it = std::lower_bound(row.begin(), row.end(), j, [](const Entry& a, int c) { return a.first < c; });
            return it != row.end() && it->first == j ? &it->second : nullptr;
        };
        std::map<double, int> scales;
        // the scale cancelling the most of row cand's entries against e's;
        // misses: e's columns cand lacks (fill), -1: none acceptable
        auto best_scale = [&](int e, int cand, int skip_col, double skip_val, int max_miss, int& misses) -> std::pair<double, int> {
            scales.clear();
            misses = 0;
            for (const Entry& ne : cur_[e]) {
                double cv;
                if (ne.first == skip_col) cv = skip_val;
                else {
                    const double* p = find(cand, ne.first);
                    ++work;
                    if (!p) {
                        if (int_[ne.first] && ub_[ne.first] - lb_[ne.first] > 1.5) return {0.0, -1};   // no general-integer fill
                        if (++misses > max_miss) return {0.0, -1};
                        continue;
                    }
                    cv = *p;
                }
                const double s = -cv / ne.second;
                if (std::fabs(s) > 1e3) continue;
                const double stol = min_nz / std::fabs(ne.second);
                auto it = scales.lower_bound(s - stol);
                if (it != scales.end() && std::fabs(it->first - s) <= stol) {
                    if (it->second == -1) continue;
                    if (std::fabs(it->first * ne.second + cv) <= small) it->second += 1;
                    else it->second = -1;
                } else {
                    scales.emplace(s, 1);
                }
            }
            double scale = 0.0;
            int ncancel = 0;
            for (const auto& s : scales) {
                if (s.second <= misses) continue;
                if (s.second > ncancel || (s.second == ncancel && std::fabs(s.first) < std::fabs(scale))) scale = s.first, ncancel = s.second;
            }
            return {scale, ncancel};
        };
        long long removed = 0, rows = 0;
        std::vector<std::pair<int, double>> adds;
        std::vector<double> acc(n_, 0.0);
        std::vector<char> mark(n_, 0);
        std::vector<int> cols;
        for (const auto& eq : eqs) {
            if (wsecs(sparsify_work_ + work) >= o_.sparsify_seconds) break;
            const int e = eq.second;
            if (!row_alive_[e] || touched[e]) continue;
            int c1 = -1, c2 = -1;
            size_t l1 = SIZE_MAX, l2 = SIZE_MAX;
            for (const Entry& ne : cur_[e]) {
                const size_t l = colrows[ne.first].size();
                if (l < l1) c2 = c1, l2 = l1, c1 = ne.first, l1 = l;
                else if (l < l2) c2 = ne.first, l2 = l;
            }
            if (c1 < 0 || c2 < 0) continue;
            adds.clear();
            for (const Entry& cr : colrows[c1]) {
                const int cand = cr.first;
                if (cand == e || touched[cand] || !row_alive_[cand]) continue;
                const int max_miss = rowint[e] == 0 && rowint[cand] != 0 ? 0 : 1;
                int misses = 0;
                const auto bs = best_scale(e, cand, c1, cr.second, max_miss, misses);
                if (bs.second > misses) adds.push_back({cand, bs.first});
            }
            if (!int_[c1] || ub_[c1] - lb_[c1] < 1.5) {
                for (const Entry& cr : colrows[c2]) {
                    const int cand = cr.first;
                    if (cand == e || touched[cand] || !row_alive_[cand]) continue;
                    if (rowint[e] == 0 && rowint[cand] != 0) continue;
                    ++work;
                    if (find(cand, c1)) continue;   // done above
                    int misses = 0;
                    const auto bs = best_scale(e, cand, c2, cr.second, 0, misses);
                    if (bs.second > 1) adds.push_back({cand, bs.first});
                }
            }
            if (adds.empty()) continue;
            const double b = row_hi_[e];
            for (const auto& a : adds) {
                const int r = a.first;
                const double s = a.second;
                for (const Entry& x : cur_[r]) mark[x.first] = 1, acc[x.first] = x.second, cols.push_back(x.first);
                for (const Entry& x : cur_[e]) {
                    if (!mark[x.first]) mark[x.first] = 1, acc[x.first] = 0.0, cols.push_back(x.first);
                    acc[x.first] += s * x.second;
                }
                std::sort(cols.begin(), cols.end());
                Row nr;
                for (int j : cols) {
                    if (std::fabs(acc[j]) > small) nr.push_back({j, acc[j]});
                    mark[j] = 0, acc[j] = 0.0;
                }
                work += 2 * (long long)cols.size();
                cols.clear();
                removed += (long long)cur_[r].size() - (long long)nr.size();
                // the row's dead columns' entries (fixed: in its bounds already) kept
                Row full;
                {
                    size_t p = 0;
                    for (const Entry& x : R_[r]) {
                        if (col_alive_[x.first]) continue;
                        while (p < nr.size() && nr[p].first < x.first) full.push_back(nr[p++]);
                        full.push_back(x);
                    }
                    while (p < nr.size()) full.push_back(nr[p++]);
                }
                R_[r].swap(full);
                row_changed(r);
                live_nz_ += (long long)nr.size() - (long long)cur_[r].size();
                for (const Entry& x : cur_[r]) ent_pending_.push_back(x.first);
                cur_[r].swap(nr);
                if (std::isfinite(row_lo_[r])) row_lo_[r] += s * b;
                if (std::isfinite(row_hi_[r])) row_hi_[r] += s * b;
                touched[r] = 1;
                ++rows;
            }
        }
        sparsify_work_ += work;
        add_work(std::max(0LL, work - (work_now() - w0)));
        st_.sparsify_rows += rows, st_.sparsify_nz += removed;
        if (std::getenv("FEDMIP_PRESOLVE_ROUNDS"))
            std::fprintf(stderr, "sparsify: %lld rows changed, %lld nonzeros removed\n", rows, removed);
        return removed > 0 ? removed : 0;
    }

    long long doubletons() {
        // equations of two entries changed since the last call, or with a
        // column changed (its count, bounds; a batch clash rewrites the row)
        std::vector<int> drows, dcols;
        std::vector<char> cand;
        long long visited = near_changes(since(ep_dbl_, 6), drows, dcols, cand);
        const int since = this->since(ep_dbl_, 6);
        ep_dbl_ = epoch_;
        std::vector<int> cnt(n_, -1);
        auto count = [&](int j) {
            if (cnt[j] < 0) {
                int c = 0;
                for (int i : col_rows(j)) c += row_alive_[i] && row_has(cur_[i], j);
                cnt[j] = c, visited += 4 * (long long)colidx_[j].size();
            }
            return cnt[j];
        };
        std::vector<char> used(n_, 0);
        std::vector<Postsolve::Sub> subs;
        std::vector<int> drop;
        for (int i = 0; i < m_; ++i) {
            if (!(row_alive_[i] && cur_[i].size() == 2 && row_lo_[i] == row_hi_[i] && std::isfinite(row_hi_[i])))
                continue;
            const int j = cur_[i][0].first, k = cur_[i][1].first;
            if (rowd_ep_[i] <= since && !cand[j] && !cand[k] && !dbl_retry_[i]) continue;
            dbl_retry_[i] = 0;
            count(j), count(k);
            const double aj = cur_[i][0].second, ak = cur_[i][1].second, b = row_hi_[i];
            if (used[j] || used[k]) {   // (the batch's kept column: unchanged, so the row waits for the next call)
                dbl_retry_[i] = 1;
                continue;
            }
            int pe = -1, pq = -1;
            double pr = 0, ps = 0;
            const int E[2] = {j, k}, Q[2] = {k, j};
            const double AE[2] = {aj, ak}, AQ[2] = {ak, aj};
            for (int t = 0; t < 2; ++t) {
                const int e = E[t], q = Q[t];
                const double r = -AQ[t] / AE[t], sft = b / AE[t];
                if (!(1.0 / o_.max_ratio <= std::fabs(r) && std::fabs(r) <= o_.max_ratio) || count(e) > 200) continue;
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
        add_work(2 * visited + m_ / 4);
        if (subs.empty()) return 0;
        substitute(subs);
        for (const auto& s : subs) col_alive_[s.j] = 0, stack_.push_back(s);
        for (int i : drop) row_alive_[i] = 0;
        return (long long)subs.size();
    }

    // An equation sum_j a_j x_j = b with finite bounds on every column, its
    // activity range [L, U] centred on b (L + U = 2 b), and a binary y
    // (integer, ub - lb = 1) with |a_y| = U - b: y at one end puts the rest
    // of the row at its minimum activity, at the other at its maximum, so
    // each other column sits at the bound giving that: x = ub - (ub - lb)
    // (y - y_lb) when a_x has a_y's sign, x = lb + (ub - lb)(y - y_lb) when
    // not. Each is substituted out (its bounds hold for either y) and the
    // row, now an identity, dropped. One batch: no column in two
    // substitutions, no substituted column as another's y.
    long long equation_probing() {
        std::vector<char> used(n_, 0);
        std::vector<Postsolve::Sub> subs;
        std::vector<int> drop;
        long long scanned = m_ / 4;
        const int since = this->since(ep_eqp_, 7);   // (a row changes, or a bound of one of its columns, or it is not looked at)
        ep_eqp_ = epoch_;
        for (int i = 0; i < m_; ++i) {
            if (!(row_alive_[i] && (rowd_ep_[i] > since || eqp_retry_[i]) && cur_[i].size() >= 3 && row_lo_[i] == row_hi_[i] &&
                  std::isfinite(row_hi_[i])))
                continue;
            eqp_retry_[i] = 0;
            const Row& r = cur_[i];
            scanned += (long long)r.size();
            double L = 0.0, U = 0.0, amax = 0.0;
            bool ok = true;
            for (const Entry& e : r) {
                const double l = lb_[e.first], u = ub_[e.first];
                if (!std::isfinite(l) || !std::isfinite(u) || l == u || used[e.first]) {
                    if (used[e.first]) eqp_retry_[i] = 1;   // (a batch's y: unchanged, the row waits)
                    ok = false;
                    break;
                }
                L += e.second > 0 ? e.second * l : e.second * u;
                U += e.second > 0 ? e.second * u : e.second * l;
                amax = std::max(amax, std::fabs(e.second));
            }
            if (!ok) continue;
            const double b = row_hi_[i], half = U - b;
            const double tol = 1e-9 * std::max({1.0, std::fabs(L), std::fabs(U), amax});
            if (!(half > tol) || std::fabs(L + U - 2.0 * b) > tol) continue;
            int y = -1;
            double ay = 0.0;
            for (const Entry& e : r)
                if (int_[e.first] && std::fabs(ub_[e.first] - lb_[e.first] - 1.0) < 1e-12 &&
                    std::fabs(std::fabs(e.second) - half) <= tol) {
                    y = e.first, ay = e.second;
                    break;
                }
            if (y < 0) continue;
            const double yl = lb_[y];
            for (const Entry& e : r) {
                if (e.first == y) continue;
                const double l = lb_[e.first], u = ub_[e.first], w = u - l;
                if ((e.second > 0) == (ay > 0)) subs.push_back({e.first, {y}, {-w}, u + w * yl});
                else subs.push_back({e.first, {y}, {w}, l - w * yl});
            }
            for (const Entry& e : r) used[e.first] = 1;
            drop.push_back(i);
        }
        add_work(2 * scanned);
        if (subs.empty()) return 0;
        substitute(subs);
        for (const auto& s : subs) col_alive_[s.j] = 0, stack_.push_back(s);
        for (int i : drop) row_alive_[i] = 0;
        st_.eq_probe_rows += (long long)drop.size();
        st_.eq_probe_subs += (long long)subs.size();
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
        // the columns changed since the last call, or in a row that changed:
        // the rest is rejected for what rejected it then (a batch clash
        // rewrites or drops the row it came from, so its columns are here)
        std::vector<int> drows, cols;
        std::vector<char> cand;
        long long visited = near_changes(since(ep_agg_, 4), drows, cols, cand);
        ep_agg_ = epoch_;
        std::vector<std::vector<std::pair<int, double>>> rows_of;
        visited += cols_entries(cols, rows_of);
        std::vector<int> nrows = rows_of_entries(rows_of, cols);
        // row activity bounds (finite part, count of infinite terms)
        Act A;
        visited += activities(nrows, A);
        std::vector<double>&amn = A.amn, &amx = A.amx;
        std::vector<int>&nmn = A.nmn, &nmx = A.nmx;
        // x_j's end (upper or lower) implied by one of its rows, the others at their bounds
        auto implied = [&](int j, bool upper) {
            const double l = lb_[j], u = ub_[j];
            const double end = upper ? u : l;
            if (!std::isfinite(end)) return true;
            const double tol = 1e-9 * (1 + std::fabs(end));
            for (auto [i, a] : rows_of[j]) {
                const double own_min = a > 0 ? a * l : a * u, own_max = a > 0 ? a * u : a * l;
                if (std::isfinite(row_hi_[i]) && nmn[i] - (std::isfinite(own_min) ? 0 : 1) == 0) {
                    const double b = (row_hi_[i] - (amn[i] - (std::isfinite(own_min) ? own_min : 0.0))) / a;
                    if (upper && a > 0 && b <= u + tol) return true;
                    if (!upper && a < 0 && b >= l - tol) return true;
                }
                if (std::isfinite(row_lo_[i]) && nmx[i] - (std::isfinite(own_max) ? 0 : 1) == 0) {
                    const double b = (row_lo_[i] - (amx[i] - (std::isfinite(own_max) ? own_max : 0.0))) / a;
                    if (!upper && a > 0 && b >= l - tol) return true;
                    if (upper && a < 0 && b <= u + tol) return true;
                }
            }
            return false;
        };
        std::vector<char> dirty(m_, 0), pinned(n_, 0), is_sub(n_, 0), mark(n_, 0);
        std::vector<Postsolve::Sub> subs;
        std::vector<int> drop;
        // per row, once (the rows do not change until substitute()): its
        // largest |a|, and whether every column is integer with an integer
        // coefficient and the side integral - then a +-1 pivot is integral
        // without a pass over the row (AF_N100_M2_R9: 662 k columns over
        // ~200-entry rows, 1.4 s a call)
        std::vector<double> ramax(m_, 0.0);
        std::vector<char> rint(m_, 0);
        for (int i : nrows) {
            bool ok = std::isfinite(row_hi_[i]) && std::fabs(row_hi_[i] - std::nearbyint(row_hi_[i])) < 1e-9;
            double mx = 0.0;
            for (const Entry& e : cur_[i]) {
                mx = std::max(mx, std::fabs(e.second));
                ok = ok && int_[e.first] && std::fabs(e.second - std::nearbyint(e.second)) < 1e-9;
            }
            ramax[i] = mx, rint[i] = ok;
        }
        for (int j : cols) {
            if (!col_alive_[j] || pinned[j] || is_sub[j]) continue;
            const auto& rj = rows_of[j];
            if (rj.size() < 2) continue;
            int best = -1;
            double best_a = 0.0;
            size_t best_len = SIZE_MAX;
            for (auto [i, a] : rj) {
                if (dirty[i] || !(row_lo_[i] == row_hi_[i] && std::isfinite(row_hi_[i]))) continue;
                if (cur_[i].size() < 2 || cur_[i].size() > 1000) continue;
                if (std::fabs(a) < 0.01 * ramax[i]) continue;
                // an integer column: the substitution must be integral (implied integer)
                if (int_[j] && !(rint[i] && std::fabs(a) == 1.0)) {
                    bool integral = std::fabs(row_hi_[i] / a - std::nearbyint(row_hi_[i] / a)) < 1e-9;
                    for (const Entry& e : cur_[i]) {
                        if (e.first == j || !integral) continue;
                        const double r = e.second / a;
                        integral = int_[e.first] && std::fabs(r - std::nearbyint(r)) < 1e-9;
                    }
                    if (!integral) continue;
                }
                if (cur_[i].size() < best_len) best = i, best_a = a, best_len = cur_[i].size();
            }
            if (best < 0) continue;
            const int i = best;
            const double aj = best_a;
            // implied free (HiGHS's aggregator): both ends infinite or implied by some row
            if (!implied(j, false) || !implied(j, true)) continue;
            // fill-in as HiGHS counts it: the entries row i adds to j's other rows,
            // less the row and column that go; at most 10 unless either is a doubleton
            bool clash = false;
            for (const Entry& e : cur_[i]) clash |= e.first != j && is_sub[e.first];
            if (clash) continue;
            bool busy = false;
            for (auto [r, a] : rj) busy |= dirty[r];
            if (busy) continue;
            if (cur_[i].size() > 2 && rj.size() > 2) {
                long long fill = -((long long)cur_[i].size() + (long long)rj.size() - 1);
                for (auto [r, a] : rj) {
                    if (r == i) continue;
                    for (const Entry& e : cur_[r]) mark[e.first] = 1;
                    for (const Entry& e : cur_[i]) fill += e.first != j && !mark[e.first];
                    for (const Entry& e : cur_[r]) mark[e.first] = 0;
                    if (fill > 10) break;
                }
                if (fill > 10) continue;
            }
            std::vector<int> oc;
            std::vector<double> oa;
            for (const Entry& e : cur_[i])
                if (e.first != j) oc.push_back(e.first), oa.push_back(e.second);
            const double b = row_hi_[i];
            is_sub[j] = 1;
            for (auto [r, a] : rj) dirty[r] = 1;
            for (int k : oc) pinned[k] = 1;
            std::vector<double> cf(oa.size());
            for (size_t t = 0; t < oa.size(); ++t) cf[t] = -oa[t] / aj;
            subs.push_back({j, std::move(oc), std::move(cf), b / aj});
            drop.push_back(i);
        }
        agg_visited_ = visited;
        if (subs.empty()) return 0;
        substitute(subs);
        for (const auto& sb : subs) col_alive_[sb.j] = 0, stack_.push_back(sb);
        for (int i : drop) row_alive_[i] = 0;
        return (long long)subs.size();
    }

    long long free_singletons() {
        std::vector<int> drows, cols;
        std::vector<char> cand;
        long long visited = near_changes(since(ep_fs_, 8), drows, cols, cand);
        ep_fs_ = epoch_;
        std::vector<int> cnt(n_, 0), row_of(n_, -1);
        std::vector<double> a_of(n_, 0.0);
        {
            std::vector<int> cc;
            for (int j : cols)
                if (!int_[j]) cc.push_back(j);
            std::vector<std::vector<Entry>> C;
            visited += cols_entries(cc, C);
            for (int j : cc) {
                cnt[j] = (int)C[j].size();
                if (!C[j].empty()) row_of[j] = C[j].back().first, a_of[j] = C[j].back().second;
            }
        }
        add_work(2 * visited);
        std::vector<char> used_row(m_, 0), is_sub(n_, 0);
        std::vector<Postsolve::Sub> subs;
        std::vector<int> drop;
        struct Ranged {
            int i;
            double lo, hi;
        };
        std::vector<Ranged> ranged;
        std::vector<std::pair<std::vector<int>, std::vector<double>>> ranged_rows;
        for (int j : cols) {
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
            if (oc.empty() || clash) continue;
            const double b = row_hi_[i];
            const double tol = 1e-9;
            bool implied_free = std::isfinite(mn) && std::isfinite(mx);
            if (implied_free) {
                double lo = (b - mx) / aj, hi = (b - mn) / aj;
                if (aj < 0) std::swap(lo, hi);
                implied_free = !(lo < lb_[j] - tol * (1 + std::fabs(lb_[j])) || hi > ub_[j] + tol * (1 + std::fabs(ub_[j])));
            }
            // otherwise (HiGHS's slack-column singletons) the row keeps z's
            // bounds as a range: a'x in [b - a_j u_j, b - a_j l_j], and z
            // leaves with its cost. physiciansched3-3: z = sum of objective
            // parts, one cost in the model; its dual simplex (HiGHS's too)
            // ran > 300 s on the root LP with z kept
            if (!implied_free && (!o_.singleton_slack || (!std::isfinite(lb_[j]) && !std::isfinite(ub_[j]))))
                continue;
            used_row[i] = 1, is_sub[j] = 1;
            std::vector<double> cf(oa.size());
            for (size_t t = 0; t < oa.size(); ++t) cf[t] = -oa[t] / aj;
            if (!implied_free) {
                double rlo = b - aj * ub_[j], rhi = b - aj * lb_[j];
                if (aj < 0) std::swap(rlo, rhi);
                ranged.push_back({i, rlo, rhi});
                ranged_rows.push_back({oc, oa});
            } else {
                drop.push_back(i);
            }
            subs.push_back({j, std::move(oc), std::move(cf), b / aj});
        }
        if (subs.empty()) return 0;
        substitute(subs);
        for (const auto& s : subs) col_alive_[s.j] = 0, stack_.push_back(s);
        for (int i : drop) row_alive_[i] = 0;
        // the ranged rows get their other columns back (substitute cancelled them)
        for (size_t t = 0; t < ranged.size(); ++t) {
            const int i = ranged[t].i;
            Row& row = R_[i];
            for (size_t k = 0; k < ranged_rows[t].first.size(); ++k) row.push_back({ranged_rows[t].first[k], ranged_rows[t].second[k]});
            std::sort(row.begin(), row.end(), [](const Entry& a, const Entry& b) { return a.first < b.first; });
            row_lo_[i] = ranged[t].lo, row_hi_[i] = ranged[t].hi;
            row_changed(i);
        }
        st_.singleton_slacks += (long long)ranged.size();
        if (!ranged.empty()) sync();
        return (long long)subs.size();
    }

    // Columns a, b with the same entries and type, c_a < c_b (minimised):
    // with U the bound the rows imply on x_a + x_b (the other columns at
    // their bounds), x_b > lb_b moves into x_a (rows unchanged, the cost no
    // higher) whenever U - lb_b <= ub_a, so x_b is fixed at lb_b (HiGHS's
    // dominated parallel columns). nw04 (set partitioning): 31.7 k
    // duplicate columns of higher cost left, 77.9 k columns vs HiGHS 46.2 k.
    long long dominated_parallel_cols() {
        std::vector<int> drows, dcols;
        std::vector<char> cand;
        long long visited = near_changes(since(ep_dpar_, 2), drows, dcols, cand);
        ep_dpar_ = epoch_;
        std::vector<std::vector<int>> groups;
        std::vector<std::vector<Entry>> C;
        visited += hash_groups(cand, true, groups, C);
        // row activity bounds over the groups' rows, before any fixing here
        Act A;
        {
            std::vector<int> gc;
            for (const auto& g : groups) gc.insert(gc.end(), g.begin(), g.end());
            visited += activities(rows_of_entries(C, gc), A);
        }
        std::vector<double>&amn = A.amn, &amx = A.amx;
        std::vector<int>&nmn = A.nmn, &nmx = A.nmx;
        auto activity = [] {};
        bool have_act = false;
        long long fixed = 0;
        for (const std::vector<int>& g0 : groups) {
            {
                std::vector<int> grp(g0);
                std::sort(grp.begin(), grp.end(), [&](int a, int b) { return c_[a] < c_[b] || (c_[a] == c_[b] && a < b); });
                for (size_t p = 0; p < grp.size(); ++p) {
                    const int a = grp[p];
                    if (ub_[a] == lb_[a]) continue;
                    for (size_t q = p + 1; q < grp.size(); ++q) {
                        const int b = grp[q];
                        if (!(c_[b] > c_[a]) || ub_[b] == lb_[b] || C[b] != C[a]) continue;
                        if (int_[a] && lb_[b] != std::floor(lb_[b])) continue;
                        if (!have_act) activity(), have_act = true;
                        // U: the rows' bound on z = x_a + x_b
                        double U = INFINITY;
                        for (const Entry& en : C[a]) {
                            const int i = en.first;
                            const double v = en.second;
                            const double la = lb_[a], ua = ub_[a], lbb = lb_[b], ubb = ub_[b];
                            // the others' least / greatest v-weighted activity
                            auto own_min = [&](double l, double u) { return v > 0 ? v * l : v * u; };
                            auto own_max = [&](double l, double u) { return v > 0 ? v * u : v * l; };
                            if (v > 0 && std::isfinite(row_hi_[i])) {
                                int inf = nmn[i] - (std::isfinite(own_min(la, ua)) ? 0 : 1) - (std::isfinite(own_min(lbb, ubb)) ? 0 : 1);
                                if (inf > 0) continue;
                                const double rest = amn[i] - (std::isfinite(own_min(la, ua)) ? own_min(la, ua) : 0.0) -
                                                    (std::isfinite(own_min(lbb, ubb)) ? own_min(lbb, ubb) : 0.0);
                                U = std::min(U, (row_hi_[i] - rest) / v);
                            } else if (v < 0 && std::isfinite(row_lo_[i])) {
                                int inf = nmx[i] - (std::isfinite(own_max(la, ua)) ? 0 : 1) - (std::isfinite(own_max(lbb, ubb)) ? 0 : 1);
                                if (inf > 0) continue;
                                const double rest = amx[i] - (std::isfinite(own_max(la, ua)) ? own_max(la, ua) : 0.0) -
                                                    (std::isfinite(own_max(lbb, ubb)) ? own_max(lbb, ubb) : 0.0);
                                U = std::min(U, (row_lo_[i] - rest) / v);
                            }
                        }
                        add_work((long long)C[a].size());
                        if (!(U - lb_[b] <= ub_[a] + 1e-9 * (1.0 + std::fabs(ub_[a])))) continue;
                        ub_[b] = lb_[b];   // fixed (step 1 removes it)
                        ++fixed;
                    }
                }
            }
        }
        add_work(2 * visited);
        return fixed;
    }

    // Worst-case dual bounds (Achterberg et al. 4.4; HiGHS's dualFixing,
    // hasTighterBound): a column whose cost does not ask for it to grow
    // (c >= 0) is bounded below only by the rows locking it downwards; L,
    // the largest value one of them needs with the other columns anywhere
    // in their bounds, keeps them all satisfied, and going down to L only
    // eases the other rows and costs no more. So x > L moves to max(L, lb):
    // fixed at lb when L <= lb, else (integers) ub = ceil(L). Mirrored for
    // c <= 0. Each argument moves one column and holds whatever the others
    // take in their boxes, so all apply at once. supportcase12: HiGHS
    // without the rule leaves exactly our 26.9 k x 138 k; with it 14 k x 75 k.
    long long dual_worst_bounds() {
        std::vector<int> drows, cols;
        std::vector<char> cand;
        long long work = near_changes(since(ep_dw_, 3), drows, cols, cand);
        ep_dw_ = epoch_;
        std::vector<std::vector<Entry>> C;
        work += cols_entries(cols, C);
        Act A;
        work += activities(rows_of_entries(C, cols), A);   // (before any change here)
        std::vector<double>&amn = A.amn, &amx = A.amx;
        std::vector<int>&nmn = A.nmn, &nmx = A.nmx;
        long long changes = 0;
        for (int j : cols) {
            if (!col_alive_[j] || lb_[j] == ub_[j] || C[j].empty()) continue;
            work += 2 * (long long)C[j].size();
            for (int dir = 1; dir >= -1; dir -= 2) {   // 1: downwards (new ub), -1: upwards (new lb)
                if (dir * c_[j] < 0) continue;
                // the bound the locking rows need, robustly: dir 1: max of
                // lower bounds, dir -1: min of upper bounds (as -max of -x)
                double need = -INFINITY, tol = 1e-9;
                for (const Entry& en : C[j]) {
                    const int i = en.first;
                    const double a = en.second * dir;   // as a column y = dir x
                    // y's lower bounds come from rows with a > 0 and lo, a < 0 and hi
                    double side, rest;
                    if (a > 0 && std::isfinite(row_lo_[i])) {
                        // a y + others >= lo for any others: others at their minimum
                        const double ownmin = en.second > 0 ? en.second * lb_[j] : en.second * ub_[j];
                        const int inf = nmn[i] - (std::isfinite(ownmin) ? 0 : 1);
                        if (inf > 0) { need = INFINITY; break; }
                        rest = amn[i] - (std::isfinite(ownmin) ? ownmin : 0.0);
                        side = row_lo_[i];
                    } else if (a < 0 && std::isfinite(row_hi_[i])) {
                        const double ownmax = en.second > 0 ? en.second * ub_[j] : en.second * lb_[j];
                        const int inf = nmx[i] - (std::isfinite(ownmax) ? 0 : 1);
                        if (inf > 0) { need = INFINITY; break; }
                        rest = amx[i] - (std::isfinite(ownmax) ? ownmax : 0.0);
                        side = row_hi_[i];
                    } else continue;
                    // a y >= side - rest (a > 0) or a y <= side - rest (a < 0): y >= (side - rest) / a
                    need = std::max(need, (side - rest) / a);
                    tol = std::min(tol, 1e-9 / std::max(1.0, std::fabs(a)));
                }
                if (!(need < INFINITY)) continue;
                const double lj = dir > 0 ? lb_[j] : -ub_[j], uj = dir > 0 ? ub_[j] : -lb_[j];
                if (std::isfinite(lj) && need <= lj + tol) {
                    if (dir > 0) ub_[j] = lb_[j]; else lb_[j] = ub_[j];
                    ++changes;
                    break;
                }
                if (int_[j]) {
                    const double nb = std::ceil(need - tol);
                    if (nb < uj - 0.5 && std::fabs(nb) < 1e9) {
                        if (dir > 0) ub_[j] = std::max(nb, lb_[j]); else lb_[j] = std::min(-nb, ub_[j]);
                        ++changes;
                        break;
                    }
                }
            }
        }
        add_work(work);
        return changes;
    }

    long long parallel_cols() {
        std::vector<int> drows, dcols;
        std::vector<char> cand;
        long long visited = near_changes(since(ep_pcol_, 1), drows, dcols, cand);
        ep_pcol_ = epoch_;
        std::vector<std::vector<int>> groups;
        std::vector<std::vector<Entry>> C;
        visited += hash_groups(cand, false, groups, C);
        std::vector<char> target(n_, 0);
        long long merged = 0;
        for (const std::vector<int>& g : groups) {
            for (size_t p = 0; p < g.size(); ++p) {
                const int t = g[p];
                if (!col_alive_[t]) continue;
                for (size_t q = p + 1; q < g.size(); ++q) {
                    const int k = g[q];
                    if (!col_alive_[k] || target[k] || int_[k] != int_[t] || c_[k] != c_[t] || C[k] != C[t]) continue;
                    if (int_[t] && (!std::isfinite(lb_[t]) || !std::isfinite(lb_[k]))) continue;
                    Postsolve::Sub s{k, {t}, {lb_[t], ub_[t], lb_[k], ub_[k]}, 0.0, 1};
                    lb_[t] += lb_[k], ub_[t] += ub_[k];
                    col_alive_[k] = 0, target[t] = 1;
                    stack_.push_back(std::move(s));
                    ++merged;
                }
            }
        }
        add_work(2 * visited);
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
        // Dual-fixing probing (HiGHS's DualFixProbingPropagation): within a
        // probe branch, rows the branch makes redundant on a side drop their
        // locks; a column whose locks against its cost's direction are all
        // gone goes to that bound in the branch (an optimal solution of the
        // branch has it there; with a cost, every one does). What both
        // branches agree on then holds globally, as probing's other bounds.
        // Zero-cost columns keep one direction across all probes (zdir), as
        // HiGHS does, so the arguments stay consistent. neos-787933: 62 k of
        // 64 k columns (234 k of its 236 k columns cost nothing).
        std::vector<int> dlk(sub.n, 0), ulk(sub.n, 0), rdl(sub.n, 0), rul(sub.n, 0);
        std::vector<signed char> zdir(sub.n, 0);   // zero-cost: 1 to lb, 2 to ub, 0 undecided
        std::vector<double> cost(sub.n);
        for (int k = 0; k < sub.n; ++k) cost[k] = c_[sub.cols[k]];
        for (int r = 0; r < sub.m; ++r)
            for (int e = sub.rstart[r]; e < sub.rstart[r + 1]; ++e) {
                const int k = sub.col[e];
                const double a = sub.val[e];
                if (std::isfinite(sub.lo[r])) (a > 0 ? dlk : ulk)[k]++;
                if (std::isfinite(sub.hi[r])) (a > 0 ? ulk : dlk)[k]++;
            }
        std::vector<char> rmark(sub.m, 0);
        std::vector<int> rtouched, ktouched, fixc;
        std::vector<double> fixv;
        // it stops paying where 500 probes found no dual fixing (Kramer's TI/AF
        // models: 0.6 -> 9 s of presolve for nothing; neos-787933 fixes at once)
        long long dual_fixes = 0, dual_probes = 0;   // (dual_fixes: branch fixings, for tracing)
        long long dual_work = 0;   // the propagator's work in dual fixing (dual_fix_seconds at work_rate)
        auto branch_dual = [&](size_t lev) -> bool {
            // a time budget, not a count: neos-787933's useful probes (its costed
            // binaries, one row each) come last in probing's order
            if (!o_.dual_fix_probing || wsecs(dual_work) > o_.dual_fix_seconds) return true;
            ++dual_probes;
            struct AddWork {
                long long& tot;
                long long w0;
                ~AddWork() { tot += work_now() - w0; }
            } add_work_{dual_work, work_now()};
            for (int round = 0; round < 3; ++round) {
                rtouched.clear();
                for (int k : prop.changed_since(lev))
                    for (int e = prop.col_begin(k); e < prop.col_end(k); ++e) {
                        const int r = prop.col_row(e);
                        if (!rmark[r]) rmark[r] = 1, rtouched.push_back(r);
                    }
                long long scan = (long long)rtouched.size();
                ktouched.clear();
                for (int r : rtouched) {
                    rmark[r] = 0;
                    double mn, mx;
                    prop.row_activity(r, mn, mx);
                    const double lo = prop.row_lo(r), hi = prop.row_hi(r);
                    const bool lored = std::isfinite(lo) && mn >= lo - 1e-9 * (1.0 + std::fabs(lo));
                    const bool hired = std::isfinite(hi) && mx <= hi + 1e-9 * (1.0 + std::fabs(hi));
                    if (!lored && !hired) continue;
                    for (int e = prop.row_begin(r); e < prop.row_end(r); ++e) {
                        const int k = prop.row_col(e);
                        if (prop.lb()[k] == prop.ub()[k]) continue;
                        const double a = prop.row_val(e);
                        if (rdl[k] == 0 && rul[k] == 0) ktouched.push_back(k);
                        if (lored) (a > 0 ? rdl : rul)[k]++;
                        if (hired) (a > 0 ? rul : rdl)[k]++;
                    }
                    scan += prop.row_end(r) - prop.row_begin(r);
                }
                // on the meter too: dual_work (its budget) reads the meter, and
                // these scans were all of it (AF_N100_M2_R9_1: 10.8 s of
                // probing metered as 0.18 s)
                work += scan;
                if (o_.dual_fix_meter) add_work(4 * scan);
                fixc.clear(), fixv.clear();
                for (int k : ktouched) {
                    const double c = cost[k];
                    const bool to_lb = rdl[k] >= dlk[k] && c >= 0 && std::isfinite(prop.lb()[k]) &&
                                       (c > 0 || zdir[k] != 2);
                    const bool to_ub = !to_lb && rul[k] >= ulk[k] && c <= 0 && std::isfinite(prop.ub()[k]) &&
                                       (c < 0 || zdir[k] != 1);
                    if (to_lb) fixc.push_back(k), fixv.push_back(prop.lb()[k]);
                    else if (to_ub) fixc.push_back(k), fixv.push_back(prop.ub()[k]);
                    if (c == 0 && (to_lb || to_ub)) zdir[k] = to_lb ? 1 : 2;
                    rdl[k] = rul[k] = 0;
                }
                if (fixc.empty()) return true;
                dual_fixes += (long long)fixc.size();
                if (!prop.change(fixc.data(), fixv.data(), fixv.data(), (int)fixc.size(), o_.probe_rounds)) return false;
                work += prop.work();
            }
            return true;
        };
        // the budget grows with every probe that reduces something (HiGHS's
        // probing contingent): neos-787933 probed 5.6 k of its 64 k binaries
        // at the fixed budget, every one of them substitutes one out
        // literal 2k + w: x_k = w. imp[L]: literals L forces (learned below)
        std::vector<std::vector<int>> imp(o_.probe_implications ? 2 * (size_t)sub.n : 0);
        long long imp_count = 0;
        auto imp_close = [&](size_t lev) -> bool {
            if (imp.empty() || imp_count == 0) return true;
            size_t from = lev;
            for (int round = 0; round < 100; ++round) {
                fixc.clear(), fixv.clear();
                const size_t to = prop.level();
                for (int k : prop.changed_since(from)) {
                    if (prop.lb()[k] != prop.ub()[k] || !sub.integer[k] || sub.lb[k] != 0.0 || sub.ub[k] != 1.0) continue;
                    const int L = 2 * k + (prop.lb()[k] > 0.5 ? 1 : 0);
                    work += (long long)imp[L].size();
                    for (int t : imp[L]) {
                        const int k2 = t >> 1;
                        const double w = (double)(t & 1);
                        if (prop.lb()[k2] == prop.ub()[k2]) {
                            if (prop.lb()[k2] != w) return false;
                            continue;
                        }
                        fixc.push_back(k2), fixv.push_back(w);
                    }
                }
                if (fixc.empty()) return true;
                st_.probe_imp_fixed += (long long)fixc.size();
                if (!prop.change(fixc.data(), fixv.data(), fixv.data(), (int)fixc.size(), o_.probe_rounds)) return false;
                work += prop.work();
                from = to;
            }
            return true;
        };
        std::vector<int> pc0, pc1;
        std::vector<double> pl0, pu0, pl1, pu1;
        long long budget = o_.probe_budget;
        size_t nprobe = 0;
        for (int j : order) {
            if (work > budget) break;
            if ((++nprobe & 63) == 0 && over_max_seconds()) break;
            if (prop.lb()[j] == prop.ub()[j]) continue;
            const long long work0 = work, changes0 = changes + (long long)equiv.size();
            struct Credit {   // on every way out of this probe
                long long &budget, &work, &changes;
                const long long work0, changes0;
                std::vector<Postsolve::Sub>& equiv;
                ~Credit() {
                    if (changes + (long long)equiv.size() > changes0) budget += 2 * (work - work0);
                }
            } credit{budget, work, changes, work0, changes0, equiv};
            ++st_.probed;
            const size_t lev = prop.level();
            const double zero = 0.0, one = 1.0;
            const bool learn = o_.probe_cliques || !imp.empty();
            bool ok0 = prop.change(&j, &zero, &zero, 1, o_.probe_rounds);
            work += prop.work();
            if (ok0) ok0 = imp_close(lev);
            // (implications from propagation only: a branch's dual fixings
            // keep an optimal solution, they are not implied)
            if (ok0 && learn) snapshot(prop, lev, pc0, pl0, pu0);
            if (ok0) ok0 = branch_dual(lev);
            if (ok0) snapshot(prop, lev, c0, l0, u0);
            prop.undo(lev);
            bool ok1 = prop.change(&j, &one, &one, 1, o_.probe_rounds);
            work += prop.work();
            if (ok1) ok1 = imp_close(lev);
            if (ok1 && learn) snapshot(prop, lev, pc1, pl1, pu1);
            if (ok1) ok1 = branch_dual(lev);
            if (ok1) snapshot(prop, lev, c1, l1, u1);
            prop.undo(lev);
            add_work(4 * (long long)(pc0.size() + pc1.size() + c0.size() + c1.size()));   // the snapshots
            if (!ok0 && !ok1) return -1;
            if (!ok0 || !ok1) {
                const double v = !ok0 ? 1.0 : 0.0;
                if (!prop.change(&j, &v, &v, 1, o_.probe_rounds)) return -1;
                ++st_.probe_fixed, ++changes;
                continue;
            }
            // binary implications: x_j = v forcing binary x_k to w, as the
            // clique {x_j = v, x_k = 1 - w}
            if (learn)
                for (int v = 0; v < 2; ++v) {
                    const std::vector<int>& cc = v ? pc1 : pc0;
                    const std::vector<double>& ll = v ? pl1 : pl0;
                    const std::vector<double>& uu = v ? pu1 : pu0;
                    const int lj = 2 * sub.cols[j] + (v ? 0 : 1);
                    for (size_t t = 0; t < cc.size(); ++t) {
                        const int k = cc[t];
                        if (k == j || !sub.integer[k] || sub.lb[k] != 0.0 || sub.ub[k] != 1.0 || ll[t] != uu[t]) continue;
                        const int w = ll[t] > 0.5 ? 1 : 0;
                        if (o_.probe_cliques && probe_edges_.size() < 4000000)
                            probe_edges_.push_back({lj, 2 * sub.cols[k] + (w ? 1 : 0)});
                        // x_j = v -> x_k = w, and x_k = 1 - w -> x_j = 1 - v
                        if (!imp.empty() && imp_count < 20000000) {
                            imp[2 * j + v].push_back(2 * k + w);
                            imp[2 * k + (1 - w)].push_back(2 * j + (1 - v));
                            imp_count += 2;
                        }
                    }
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
                    // a column fixed under both values: a = va + (vb - va) x_j (any
                    // type and values, as HiGHS's probing substitutions; binaries
                    // 0/1 only before: 30n20b8's general integers were left)
                    if (o_.probe_substitute && a != j && !substituted[a] && !representative[a] &&
                        !substituted[j] && va == u0[o0[p]] && vb == u1[o1[q]] && va != vb &&
                        (!sub.integer[a] || (va == std::floor(va) && vb == std::floor(vb)))) {
                        substituted[a] = 1, representative[j] = 1;
                        equiv.push_back({sub.cols[a], {sub.cols[j]}, {vb - va}, va});
                    }
                    const double nl = std::min(l0[o0[p]], l1[o1[q]]), nu = std::max(u0[o0[p]], u1[o1[q]]);
                    if (nl > prop.lb()[a] + 1e-9 || nu < prop.ub()[a] - 1e-9) tc.push_back(a), tl.push_back(nl), tu.push_back(nu);
                    ++p, ++q;
                }
            }
            if (!tc.empty()) {
                if (!prop.change(tc.data(), tl.data(), tu.data(), (int)tc.size(), o_.probe_rounds)) return -1;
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
        struct Add {   // the call's work joins the presolve's enumeration total
            long long& tot;
            const long long& w;
            ~Add() { tot += w, add_work(w); }
        } add_time{enum_work_, work};
        for (const auto& cr : cand) {
            if (checked >= o_.enum_max_rows || fails > o_.enum_max_fails || work > o_.enum_budget) break;
            if ((checked & 15) == 0 && wsecs(enum_work_ + work) > o_.enum_seconds) break;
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

    // ------------------------------------------------- dominated columns
    // Binary j is fixed to 0 when a kept binary k dominates it: c_k <= c_j,
    // c_j >= 0; every row of j is a >= row (lower side only) with a_ij > 0,
    // where a_ik >= a_ij and x_k = 1 alone satisfies the row (a_ik + the
    // least activity of the rest >= the side); and raising x_k never hurts a
    // row of its own (>= rows with a_ik > 0, <= rows with a_ik < 0). In an
    // optimal solution with x_j = 1, j swaps for k (x_k = 0) or just drops
    // (x_k = 1): rows stay satisfied, the cost does not rise. Dominators are
    // taken best first (cost, longer support, index) and must be kept, so
    // two equal columns do not remove each other. (Set covering: a column
    // whose rows another covers at no greater cost.)
    long long dominated_columns() {
        const int n = n_;
        auto is_bin = [&](int j) { return col_alive_[j] && int_[j] && lb_[j] == 0.0 && ub_[j] == 1.0; };
        // row data over live entries: side, least activity
        std::vector<signed char> kind(m_, 0);   // 1: >= only, -1: <= only, 0: other
        std::vector<double> minact(m_, 0.0);
        std::vector<char> fin(m_, 1);
        for (int i = 0; i < m_; ++i) {
            if (!row_alive_[i]) continue;
            const bool lo = std::isfinite(row_lo_[i]), hi = std::isfinite(row_hi_[i]);
            kind[i] = lo && !hi ? 1 : (hi && !lo ? -1 : 0);
            for (const Entry& e : cur_[i]) {
                const int j = e.first;
                const double b = e.second > 0 ? lb_[j] : ub_[j];
                if (!std::isfinite(b)) fin[i] = 0;
                else minact[i] += e.second * b;
            }
        }
        // column view
        std::vector<std::vector<std::pair<int, double>>> col(n);
        for (int i = 0; i < m_; ++i)
            if (row_alive_[i])
                for (const Entry& e : cur_[i]) col[e.first].push_back({i, e.second});
        // candidates: binaries whose every row is a >= row with a positive entry
        std::vector<char> cand(n, 0), grows(n, 0);
        for (int j = 0; j < n; ++j) {
            if (!is_bin(j) || col[j].empty()) continue;
            bool ok = true, up = true;
            for (auto [i, a] : col[j]) {
                ok &= kind[i] == 1 && a > 0;
                up &= (kind[i] == 1 && a > 0) || (kind[i] == -1 && a < 0);
            }
            cand[j] = ok && c_[j] >= 0.0;
            grows[j] = up;
        }
        std::vector<int> order;
        for (int j = 0; j < n; ++j)
            if (grows[j]) order.push_back(j);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            if (c_[a] != c_[b]) return c_[a] < c_[b];
            return col[a].size() > col[b].size();
        });
        std::vector<int> rank(n, INT32_MAX);
        for (int t = 0; t < (int)order.size(); ++t) rank[order[t]] = t;
        // per row, the kept dominator candidates in it (filled as they are kept)
        std::vector<std::vector<int>> kept_in(m_);
        std::vector<double> ak(m_, 0.0);
        std::vector<char> inj(m_, 0);
        long long fixed = 0, work = 0;
        const long long budget = 200LL * (long long)std::max<size_t>(1, [&] {
            size_t z = 0;
            for (int i = 0; i < m_; ++i) z += cur_[i].size();
            return z;
        }()) + 10000000;
        for (int t = 0; t < (int)order.size(); ++t) {
            const int j = order[t];
            bool dominated = false;
            if (cand[j] && work < budget) {
                if ((t & 255) == 0 && wsecs(work) > 2.0) break;
                // the row of j with the fewest kept dominators
                int r0 = -1;
                for (auto [i, a] : col[j])
                    if (r0 < 0 || kept_in[i].size() < kept_in[r0].size()) r0 = i;
                for (auto [i, a] : col[j]) inj[i] = 1;
                for (int k : kept_in[r0]) {
                    if (c_[k] > c_[j]) continue;
                    ++work;
                    // k must cover every row of j, at least as much, alone
                    size_t hit = 0;
                    for (auto [i, a] : col[k])
                        if (inj[i]) ak[i] = a, ++hit;
                    work += (long long)col[k].size();
                    bool ok = hit == col[j].size();
                    if (ok)
                        for (auto [i, a] : col[j]) {
                            const double akv = ak[i];
                            if (!(akv >= a)) { ok = false; break; }
                            // x_k = 1 alone: a_ik + least activity of the rest >= side
                            if (!fin[i]) { ok = false; break; }
                            const double rest = minact[i] - std::min(0.0, a) - std::min(0.0, akv);   // binaries' least terms are 0 or a<0
                            if (akv + rest < row_lo_[i] - 1e-9 * (1.0 + std::fabs(row_lo_[i]))) { ok = false; break; }
                        }
                    for (auto [i, a] : col[k]) ak[i] = 0.0;
                    if (ok) {
                        dominated = true;
                        break;
                    }
                }
                for (auto [i, a] : col[j]) inj[i] = 0;
            }
            if (dominated) {
                ub_[j] = 0.0;
                ++fixed;
            } else {
                for (auto [i, a] : col[j]) kept_in[i].push_back(j);
            }
        }
        (void)rank;
        return fixed;
    }

    // ------------------------------------------ dominated columns, general
    // Gamrath, Koch, Martin, Miltenberger, Weninger (2015), Def. 1 and Thm 2;
    // HiGHS's HPresolveDominatedCols.cpp (MIT), the fixing part. With rows
    // read as <= (a >= row negated), (sj x_j) dominates (sk x_k), sj, sk in
    // {+1, -1}, when sj c_j <= sk c_k and sj a_ij <= sk a_ik in every row
    // (0 for a missing entry; equal on equality and ranged rows), and x_j is
    // not integer where x_k is continuous. Some optimal solution then has
    // sj x_j at its upper end or sk x_k at its lower end; with x_j's end
    // in the direction sj infinite or implied by its rows, x_k goes to its
    // lower end in the direction sk. A fixed column dominates nothing more.
    long long dominated_columns_general() {
        const int n = n_;
        std::vector<std::vector<std::pair<int, double>>> col(n);
        for (int i = 0; i < m_; ++i)
            if (row_alive_[i])
                for (const Entry& e : cur_[i]) col[e.first].push_back({i, e.second});
        for (auto& c : col) std::sort(c.begin(), c.end());
        // row sense: 0 equality / ranged, +1 <= only, -1 >= only (normalised by -1)
        std::vector<signed char> sense(m_, 0);
        std::vector<double> mn(m_, 0.0), mx(m_, 0.0);
        std::vector<int> nmn(m_, 0), nmx(m_, 0);
        for (int i = 0; i < m_; ++i) {
            if (!row_alive_[i]) continue;
            const bool lo = std::isfinite(row_lo_[i]), hi = std::isfinite(row_hi_[i]);
            sense[i] = (lo && hi) ? 0 : (hi ? 1 : -1);
            if (!lo && !hi) sense[i] = 2;   // free row: no constraint
            for (const Entry& e : cur_[i]) {
                const int j = e.first;
                const double a = e.second, l = lb_[j], u = ub_[j];
                const double bmin = a > 0 ? l : u, bmax = a > 0 ? u : l;
                if (std::isfinite(bmin)) mn[i] += a * bmin; else ++nmn[i];
                if (std::isfinite(bmax)) mx[i] += a * bmax; else ++nmx[i];
            }
        }
        // implied ends of each column from its rows (the others at their bounds)
        auto implied = [&](int j, bool upper) {
            for (auto [i, a] : col[j]) {
                const double l = lb_[j], u = ub_[j];
                // x_j's own least / most contribution, taken out
                const double own_min = a > 0 ? a * l : a * u, own_max = a > 0 ? a * u : a * l;
                // a x_j <= hi - (min of the rest)  /  a x_j >= lo - (max of the rest)
                if (std::isfinite(row_hi_[i])) {
                    const int inf = nmn[i] - (std::isfinite(own_min) ? 0 : 1);
                    if (inf == 0) {
                        const double rest = mn[i] - (std::isfinite(own_min) ? own_min : 0.0);
                        const double b = (row_hi_[i] - rest) / a;   // a > 0: x <= b; a < 0: x >= b
                        if (upper && a > 0 && b <= u + 1e-9 * (1 + std::fabs(u))) return true;
                        if (!upper && a < 0 && b >= l - 1e-9 * (1 + std::fabs(l))) return true;
                    }
                }
                if (std::isfinite(row_lo_[i])) {
                    const int inf = nmx[i] - (std::isfinite(own_max) ? 0 : 1);
                    if (inf == 0) {
                        const double rest = mx[i] - (std::isfinite(own_max) ? own_max : 0.0);
                        const double b = (row_lo_[i] - rest) / a;   // a > 0: x >= b; a < 0: x <= b
                        if (!upper && a > 0 && b >= l - 1e-9 * (1 + std::fabs(l))) return true;
                        if (upper && a < 0 && b <= u + 1e-9 * (1 + std::fabs(u))) return true;
                    }
                }
            }
            return false;
        };
        // row signatures (as HiGHS: 32 hashed bits, per sign of the normalised coefficient)
        std::vector<uint32_t> spos(n, 0), sneg(n, 0);
        auto bit = [](int i) { return uint32_t(1) << (uint32_t)(((uint64_t)i * 0x9E3779B97F4A7C15ull) >> 59); };
        for (int j = 0; j < n; ++j)
            for (auto [i, a] : col[j]) {
                const double an = sense[i] == -1 ? -a : a;
                if (sense[i] == 2) continue;
                if (sense[i] == 0) spos[j] |= bit(i), sneg[j] |= bit(i);
                else if (an > 0) spos[j] |= bit(i);
                else sneg[j] |= bit(i);
            }
        std::vector<char> fixed(n, 0);
        auto dominates = [&](int sj, int j, int sk, int k) {
            if (int_[j] && !int_[k]) return false;
            if (sj * c_[j] > sk * c_[k] + 1e-12) return false;
            uint32_t jp = sj > 0 ? spos[j] : sneg[j], jn = sj > 0 ? sneg[j] : spos[j];
            uint32_t kp = sk > 0 ? spos[k] : sneg[k], kn = sk > 0 ? sneg[k] : spos[k];
            if ((jp & ~kp) != 0 || (kn & ~jn) != 0) return false;
            // merge over both columns' rows
            const auto &cj = col[j], &ck = col[k];
            size_t p = 0, q = 0;
            while (p < cj.size() || q < ck.size()) {
                int i;
                double aj = 0.0, ak = 0.0;
                if (q == ck.size() || (p < cj.size() && cj[p].first < ck[q].first)) i = cj[p].first, aj = cj[p].second, ++p;
                else if (p == cj.size() || ck[q].first < cj[p].first) i = ck[q].first, ak = ck[q].second, ++q;
                else i = cj[p].first, aj = cj[p].second, ak = ck[q].second, ++p, ++q;
                if (sense[i] == 2) continue;
                double vj = sj * aj, vk = sk * ak;
                if (sense[i] == 0) {
                    if (std::fabs(vj - vk) > 1e-12 * (1 + std::fabs(vj))) return false;
                    continue;
                }
                if (sense[i] == -1) vj = -vj, vk = -vk;
                if (vj > vk + 1e-12 * (1 + std::fabs(vk))) return false;
            }
            return true;
        };
        long long nfix = 0, work = 0;
        for (int j = 0; j < n; ++j) {
            if (!col_alive_[j] || fixed[j] || col[j].empty()) continue;
            // 2 s over all calls (nw04, 83 k columns: 6 s at 2 s a call)
            // 1 s, up to 3 s while it fixes (at least 1 % of the columns so far)
            if ((j & 255) == 0) {
                const double el = wsecs(dom_work_ + work);
                if (el > 3.0 || (el > 1.0 && dom_fixed_ + nfix < n / 100)) break;
            }
            for (int sj = -1; sj <= 1; sj += 2) {
                // x_j's end in the direction sj: infinite or implied
                const double end = sj > 0 ? ub_[j] : lb_[j];
                if (std::isfinite(end) && !implied(j, sj > 0)) continue;
                // the shortest row where k can sit: any of j's rows (k must match there or be looser)
                int r0 = -1;
                size_t len = SIZE_MAX;
                for (auto [i, a] : col[j])
                    if (sense[i] != 2 && cur_[i].size() < len) len = cur_[i].size(), r0 = i;
                if (r0 < 0) continue;
                for (const Entry& e : cur_[r0]) {
                    const int k = e.first;
                    if (k == j || fixed[k] || !col_alive_[k]) continue;
                    for (int sk = -1; sk <= 1; sk += 2) {
                        // x_k's lower end in the direction sk must be finite to fix it there
                        const double kend = sk > 0 ? lb_[k] : ub_[k];
                        if (!std::isfinite(kend) || lb_[k] == ub_[k]) continue;
                        work += (long long)(col[j].size() + col[k].size());
                        if (!dominates(sj, j, sk, k)) continue;
                        if (sk > 0) ub_[k] = lb_[k];
                        else lb_[k] = ub_[k];
                        fixed[k] = 1, ++nfix;
                        // the activities move with the fixing (implied ends stay valid)
                        break;
                    }
                }
                if (work > 50LL * (long long)std::max<size_t>(1, col.size()) * 20) break;
            }
        }
        dom_work_ += work, add_work(work);
        dom_fixed_ += nfix;
        return nfix;
    }
    long long dom_work_ = 0;    // dominated_columns_general's work so far
    long long dom_fixed_ = 0;   // and its fixings
    long long agg_work_ = 0;    // aggregate()'s work so far (estimated)
    Clock::time_point t_start_ = Clock::now();   // run()'s start (max_seconds)
    long long w_start_ = 0;                      // the work then
    // work units as seconds at the nominal rate: the budgets' deterministic clock
    double wsecs(long long w) const { return (double)w / (o_.work_rate > 0 ? o_.work_rate : 4e8); }
    // past max_seconds of work, or of 4x the time (work the counts miss)
    bool over_max_seconds() const { return wsecs(work_now() - w_start_) > o_.max_seconds || over_wall_cap(); }
    // the wall safety net: 4x max_seconds of time, or hard_seconds
    bool over_wall_cap() const {
        const double el = std::chrono::duration<double>(Clock::now() - t_start_).count();
        return el > 4.0 * o_.max_seconds || el > o_.hard_seconds;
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
        if (!probe_edges_.empty()) {
            std::vector<int> at(n_, -1);
            for (int k = 0; k < sub.n; ++k) at[sub.cols[k]] = k;
            auto sublit = [&](int l) {
                const int k = at[l >> 1];
                if (k < 0 || !sub.integer[k] || sub.lb[k] != 0.0 || sub.ub[k] != 1.0) return -1;
                return 2 * k + (l & 1);
            };
            for (auto [a, b] : probe_edges_) {
                const int la = sublit(a), lb = sublit(b);
                if (la >= 0 && lb >= 0) T.add({la, lb}), ++st_.probe_cliques;
            }
            // an insertion: a two-literal clique pushed on both literals' lists
            // (~0.1 us: nw04's 4 M in 0.44 s with the lifting below). The
            // lifting's neighbour scans, which these lists feed, are metered
            // where they happen (cod105: 1.7 s for 394 k edges was those scans;
            // a flat 1000 an edge charged nw04 and qap10 4e9 units for 0.4 s)
            add_work(40LL * (long long)probe_edges_.size());
        }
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
        // HiGHS's merging (subsumed rows dropped at once, shuffled greedy,
        // more candidates) where the packing rows are a conflict graph's
        // edges: at least 1000, nine in ten of two literals (sorrell3 0.99,
        // neos-631710 0.92: 54.7 k -> 2.6 k and 159 k -> 4.6 k rows). On
        // longer rows it lifted less (ns1116954 0.09: 62.8 k -> 15.2 k
        // lifted entries, unsolved) or spent the larger budget for nothing
        // (chromaticindex512-7, nursesched-medium-hint03); v81
        bool subsume = false;
        if (o_.clique_subsume && packs.size() >= (size_t)std::max(0, o_.clique_subsume_min_packs)) {
            size_t two = 0;
            for (const Pack& q : packs) two += q.lits.size() == 2;
            subsume = 10 * two >= 9 * packs.size();
        }
        // a literal pair is adjacent when a clique holds both; neighbourhoods
        // of a literal are cached (the table only grows by the extended cliques)
        std::vector<int> nb, ext, tmp;
        std::vector<char> inrow(sub.n, 0);
        long long work = 0, lifted = 0, fixed = 0;
        // (with subsumption the rows a lifted clique covers cost nothing
        // after: sorrell3 stopped at 1 k of 169 k rows with 157 k dropped)
        const long long budget = (subsume ? 4 : 1) * (50LL * std::max<long long>(1, (long long)sub.col.size()) + 10000000);
        std::vector<double> fix_lb(sub.lb), fix_ub(sub.ub);
        // the literals of a clique, counted with repeats: a neighbourhood's cost
        auto nb_cost = [&](int l) {
            size_t c = 0;
            for (int k : T.lit_cliques(l)) c += T.clique(k).size();
            return c;
        };
        const size_t max_nb = 20000, max_ext = 200, max_cand = 2000;
        long long tr_budget = 0, tr_nbskip = 0, tr_empty = 0, tr_lift = 0, tr_other = 0, tr_dead = 0, tr_extsum = 0;
        // packs by literal (their literals as found): the rows a lifted
        // clique subsumes are dropped at once and not extended themselves
        // (HiGHS's cliqueSubsumption inside runCliqueMerging; sorrell3's 169 k
        // edge rows: 54.7 k left without it, HiGHS 2.7 k)
        std::vector<std::vector<int>> by_lit(2 * (size_t)sub.n);
        for (size_t p = 0; p < packs.size(); ++p)
            for (int l : packs[p].lits) by_lit[l].push_back((int)p);
        std::vector<char> dead(packs.size(), 0);
        long long removed = 0;
        std::vector<char> inK(2 * (size_t)sub.n, 0);
        std::mt19937 rng(12345);
        std::vector<int> order, cand;
        size_t npk = 0;
        for (size_t pi = 0; pi < packs.size(); ++pi) {
            Pack& pk = packs[pi];
            if (dead[pi]) { ++tr_dead; continue; }
            if (work > budget) { tr_budget = (long long)(packs.size() - pi); break; }
            if ((++npk & 63) == 0 && wsecs(work) > o_.clique_seconds) break;
            int s = -1;
            size_t best = SIZE_MAX;
            for (int l : pk.lits)
                if (T.lit_cliques(l).size() < best) best = T.lit_cliques(l).size(), s = l;
            if (s < 0 || best == 0) continue;
            if (nb_cost(s) > max_nb) { ++tr_nbskip; continue; }
            for (int l : pk.lits) inrow[l >> 1] = 1;
            T.neighbours(s, ext);
            work += (long long)ext.size();
            ext.erase(std::remove_if(ext.begin(), ext.end(),
                                     [&](int l) { return inrow[l >> 1] || fix_lb[l >> 1] == fix_ub[l >> 1]; }),
                      ext.end());
            if (!subsume && ext.size() > max_ext) ext.resize(max_ext);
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
            if (subsume && !ext.empty()) {
                // pairwise adjacent extensions, greedily in a shuffled order
                // (HiGHS shuffles; by index, every clique grew over the same
                // low literals)
                if (ext.size() > max_cand) ext.resize(max_cand);
                order = ext;
                std::shuffle(order.begin(), order.end(), rng);
                cand = ext;
                std::vector<int> chosen;
                for (int l : order) {
                    if (cand.empty()) break;
                    if (!std::binary_search(cand.begin(), cand.end(), l)) continue;
                    if (nb_cost(l) > 10 * max_nb) continue;
                    chosen.push_back(l);
                    T.neighbours(l, nb);
                    work += (long long)nb.size() + (long long)cand.size();
                    tmp.clear();
                    std::set_intersection(cand.begin(), cand.end(), nb.begin(), nb.end(), std::back_inserter(tmp));
                    cand.swap(tmp);
                }
                std::sort(chosen.begin(), chosen.end());
                ext.swap(chosen);
            }
            // pairwise adjacent extensions, greedily in order
            for (size_t i = 0; i < ext.size() && !subsume; ++i) {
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
            if (ext.empty()) { ++tr_empty; continue; }
            tr_extsum += (long long)ext.size();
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
            // the nonzero budget: lifting stops growing the rows past
            // clique_lift_share of the model's nonzeros (neos-3216931-puriri:
            // probing's 1 M implication edges lifted 35.6 k entries into
            // 62 k, root LP 1.5 -> 8.6 s for a 0.1 % stronger bound; HiGHS's
            // model 65 k). Equations still fix, subsumption still drops
            if (o_.clique_lift_share >= 0.0 && (double)(lifted + (long long)ext.size()) > o_.clique_lift_share * (double)sub.col.size()) continue;
            const int i = sub.rows[pk.r];
            // the lifted literals change the row's activity: its other side
            // holds no longer. It goes when the bounds already imply it (a
            // packing row's 0 <= x_1 + x_2), else the row is not lifted
            // (physiciansched6-2's RENS sub-MIP: 0 <= x_1 + x_2 <= 1 lifted
            // twice by 1 - x_j read 0 <= x_1 + x_2 - x_3 - x_4 <= -1)
            {
                double& other = pk.sgn > 0 ? row_lo_[i] : row_hi_[i];
                if (std::isfinite(other)) {
                    int npos = 0, nneg = 0;
                    for (int l : pk.lits) (l & 1 ? nneg : npos) += 1;   // in sgn a x: +x_k / -x_k entries
                    // sgn a x >= -nneg at its least; the other side reads sgn a x >= sgn other
                    if (!(pk.sgn * other <= -nneg + 1e-9)) { ++tr_other; continue; }
                    other = pk.sgn > 0 ? -INFINITY : INFINITY;
                }
            }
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
            row_changed(i);
            lifted += (long long)ext.size();
            ++tr_lift;
            std::vector<int> K(pk.lits);
            K.insert(K.end(), ext.begin(), ext.end());
            std::sort(K.begin(), K.end());
            pk.lits = K;
            if (subsume) {
                for (int l : K) inK[l] = 1;
                for (int l : K)
                    for (int q : by_lit[l]) {
                        if ((size_t)q == pi || dead[q] || packs[q].eq || packs[q].lits.size() > K.size()) continue;
                        const std::vector<int>& ql = packs[q].lits;
                        work += (long long)ql.size();
                        bool sub_ = true;
                        for (int x : ql) if (!inK[x]) { sub_ = false; break; }
                        if (sub_) dead[q] = 1, row_alive_[sub.rows[packs[q].r]] = 0, ++removed;
                    }
                for (int l : K) inK[l] = 0;
            }
            T.add(std::move(K), true);
        }
        if (std::getenv("FEDMIP_CLIQUE_TRACE"))
            std::fprintf(stderr, "clique_merge: packs %zu dead %lld budget-left %lld nbskip %lld empty %lld other %lld lifted %lld (ext mean %.1f) removed %lld work %lld/%lld\n",
                         packs.size(), tr_dead, tr_budget, tr_nbskip, tr_empty, tr_other, tr_lift, tr_lift ? (double)tr_extsum / tr_lift : 0.0, removed, work, budget);
        // subsumed packing rows (not partitioning ones) dropped
        if (!subsume) {
            for (auto& v : by_lit) v.clear();
            for (size_t p = 0; p < packs.size(); ++p)
                for (int l : packs[p].lits) by_lit[l].push_back((int)p);
        }
        for (size_t p = 0; p < packs.size(); ++p) {
            if (dead[p]) continue;
            if ((p & 255) == 0 && wsecs(work + 4 * (long long)p) > 2 * o_.clique_seconds) break;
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
        // the lifting's and subsumption's scans (entry counts) and the
        // neighbour lists' raw entries
        add_work(2 * work + 4 * T.visits());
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
