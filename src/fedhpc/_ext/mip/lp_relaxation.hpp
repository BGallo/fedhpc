// The LP relaxation: fedlp's Solver in the problem's column ids, the C++
// side of fedhpc.mip.lp.LpRelaxation (the reference).
//
// Built from a MipModel the way lp.py builds it, so the two have the same
// fedlp model, ids and therefore bases: rows (a network form's when
// interval blocks are reformulated), the problem's columns, the negative
// parts of split free columns (x = x+ - x-, fedlp takes no free column),
// then the network form's slacks. Or rebuilt from another solver's export
// (ModelData), as the tree search does when the root ran in Python; that
// form has no cut or network bookkeeping (no tableau rows).
//
// Bounds are installed per problem column and only when they change.
// Cut rows are appended and removed (fedlp rebuilds its model around the
// basis); their coefficients and Chvatal-Gomory ranks are kept for Gomory
// separation. Tableau rows come back over problem columns and row logicals
// (a network slack read as its original row's logical, the differenced
// rows' own logicals - fixed at 0 - left out). Bases are saved compactly:
// statuses per variable and the DSE weights of the basic ones only.
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <numeric>
#include <unordered_map>
#include <vector>

#include "../lp/solver.hpp"
#include "work.hpp"
#include "model.hpp"
#include "reformulate.hpp"

namespace fedmip {

using Clock = std::chrono::steady_clock;

// LP_CUTOFF: the dual proved the value above set_objective_limit's limit and stopped
enum LpStatus { LP_OPTIMAL = 0, LP_INFEASIBLE = 1, LP_UNBOUNDED = 2, LP_ITERATION_LIMIT = 3, LP_NUMERICAL = 5, LP_CUTOFF = 6 };

// why a basis was restored: the counters of RestoreStats
enum class Restore { other, strong_branching, queue, heuristic, count };
struct RestoreStats {
    long long updated = 0, refactored = 0;   // reached by factor updates / by a refactorisation
    long long unfrozen = 0;                  // put back from freeze()'s copy
    long long pivots = 0;                    // the updates' column exchanges
    long long remapped = 0;                  // saved under other cut rows
    long long kept = 0;                      // not mappable: the current basis stayed
    double updated_seconds = 0.0, refactored_seconds = 0.0, frozen_seconds = 0.0;   // (frozen: the copies both ways)
};

struct LpState {
    std::vector<char> status;   // per fedlp variable (logicals first)
    std::vector<float> weight;  // DSE weights of the basic variables in index order; empty: not exact
    // the ids of the cut rows the state was saved with (shared snapshot):
    // a state survives rows appended or removed since (set_state maps by id)
    std::shared_ptr<const std::vector<long long>> cut_ids;
};

// x_basic + sum_k coef_k v_k = value over nonbasic problem columns (kind
// 0, index j) and row logicals (kind 1, row r)
struct TableauRow {
    int basic_col = -1;   // the problem column basic in this row (-1: a logical)
    double value = 0.0;
    std::vector<char> kind, at_upper;
    std::vector<int> index;
    std::vector<double> coef;
};

// a row lo <= a'x <= hi over problem columns
struct LpRow {
    std::vector<int> cols;
    std::vector<double> coef;
    double lo, hi;
    int rank = 1;
};

struct NetworkOptions {
    int min_len = 8;
    double max_ratio = 0.5, link_share = 0.5;
    // the blocks must save this share of the whole LP's nonzeros: a few
    // differenced blocks in a general model made its dual slow (net_ab_v49:
    // bobin root LP 57 -> 0.2 s, mzzv11 56 -> 0.4 s, neos-860300 solved;
    // shares 0.002-0.15 lost or tied, time-indexed ones save 0.6-0.99)
    double min_save_share = 0.2;
    // and the LP must be big enough for its speed to matter: the network
    // form has no B^-1 rows, so tableau cuts and degenerate-dual fixing are
    // off on it. A small model differenced lost them for nothing
    // (mik-250-20-75-4's restart, 1350 nonzeros: 74.7 k nodes and 30 s
    // against 18 k and 8.4 s undifferenced)
    long long min_nnz = 10000;
};

class LpRelaxation {
public:
    // neg_id[j]: the fedlp column of free column j's negative part, or -1
    LpRelaxation(const fedlp::ModelData& data, int n, std::vector<int> neg_id, double offset)
        : S_(fedlp::Solver::from_model(data)), n_(n), neg_(std::move(neg_id)), offset_(offset) {
        if ((int)neg_.size() != n || data.cols() < n) throw std::invalid_argument("LP column map");
        // unknown until the first install: every column reaches fedlp once
        lb_.assign(n, std::nan("")), ub_.assign(n, std::nan(""));
        free_.assign(n, 0);
        for (int j = 0; j < n; ++j) free_[j] = neg_[j] >= 0;
        m0_ = S_.rows();
        slack0_ = data.cols();
    }

    // lp.py's LpRelaxation(P, options, network)
    LpRelaxation(const MipModel& P, const fedlp::Options& options, bool network, NetworkOptions no = {})
        : S_(fedlp::Solver::ranged({}, {})), n_(P.n), offset_(P.offset), m0_(P.m) {
        free_.assign(n_, 0), neg_.assign(n_, -1);
        int k = n_;
        for (int j = 0; j < n_; ++j)
            if (!std::isfinite(P.lb[j]) && !std::isfinite(P.ub[j])) free_[j] = 1, neg_[j] = k++;
        if (network) {
            IntervalBlocks ib = detect_interval_blocks(P, no.min_len, no.max_ratio, no.link_share);
            if (!ib.blocks.empty() && (long long)P.col.size() >= no.min_nnz && (no.min_save_share <= 0 || (double)(ib.nnz_before - ib.nnz_after) >= no.min_save_share * (double)P.col.size())) net_ = std::make_shared<const NetworkForm>(network_form(P, ib));
        }
        slack0_ = k;
        const NetworkForm* N = net_.get();
        S_ = fedlp::Solver::ranged(N ? N->row_lo : P.row_lo, N ? N->row_hi : P.row_hi);
        S_.options() = options;
        if (S_.options().scale < 0) S_.options().scale = 1;   // fedlp scales the MIP's LPs unless told not to
        if (S_.options().dual_flip_min_rows < 0) S_.options().dual_flip_min_rows = 0;   // flips at any size (primal.hpp)
        // the MIP's root barrier keeps refusing what the direct factor
        // cannot take (its iterative fallback has no deterministic cost)
        S_.options().ipm_iterative = 0;
        // the structural columns, by column (rows ascending)
        Csc C;
        if (N) {
            MipModel A2;
            A2.m = N->m, A2.n = N->n, A2.rstart = N->rstart, A2.col = N->col, A2.val = N->val;
            C = A2.csc();
        } else {
            C = P.csc();
        }
        std::vector<double> lb(n_), ub(n_);
        for (int j = 0; j < n_; ++j) {
            lb[j] = free_[j] ? 0.0 : P.lb[j], ub[j] = free_[j] ? INFINITY : P.ub[j];
            // bounds crossed by rounding drift (sub-MIPs of propagated
            // bounds: istanbul-no-cutoff 1 - 3e-16 > 1 - 4e-16) meet
            if (lb[j] > ub[j] && lb[j] - ub[j] <= 1e-9 * (1.0 + std::fabs(ub[j]))) lb[j] = ub[j];
        }
        S_.add_columns(n_, P.c.data(), lb.data(), ub.data(), C.start.data(), C.row.data(), C.val.data());
        if (k > n_) {
            std::vector<int> st{0}, ix;
            std::vector<double> vx, c, z, inf;
            for (int j = 0; j < n_; ++j) {
                if (!free_[j]) continue;
                for (int e = C.start[j]; e < C.start[j + 1]; ++e) ix.push_back(C.row[e]), vx.push_back(-C.val[e]);
                st.push_back((int)ix.size());
                c.push_back(-P.c[j]), z.push_back(0.0), inf.push_back(INFINITY);
            }
            S_.add_columns((int)c.size(), c.data(), z.data(), inf.data(), st.data(), ix.data(), vx.data());
        }
        if (N) {
            const int ks = N->slacks();
            std::vector<int> st{0}, ix;
            std::vector<double> vx, z(ks, 0.0);
            for (int s = 0; s < ks; ++s) {
                int r[2];
                double v[2];
                const int cnt = N->slack_entries(s, r, v);
                for (int t = 0; t < cnt; ++t) ix.push_back(r[t]), vx.push_back(v[t]);
                st.push_back((int)ix.size());
            }
            S_.add_columns(ks, z.data(), z.data(), N->slack_ub.data(), st.data(), ix.data(), vx.data());
        }
        lb_ = P.lb, ub_ = P.ub;
        row_lo_ = P.row_lo, row_hi_ = P.row_hi;
        have_rows_ = true;
    }

    fedlp::Solver& solver() { return S_; }
    const fedlp::Solver& solver() const { return S_; }
    fedlp::Options& options() { return S_.options(); }
    int n() const { return n_; }
    int rows() const { return S_.rows(); }
    int cols() const { return S_.cols(); }
    int base_rows() const { return m0_; }
    double lb(int j) const { return lb_[j]; }
    double ub(int j) const { return ub_[j]; }
    const std::vector<double>& lbs() const { return lb_; }
    const std::vector<double>& ubs() const { return ub_; }
    const std::vector<char>& free_cols() const { return free_; }
    const std::vector<int>& neg_id() const { return neg_; }
    const NetworkForm* network() const { return net_.get(); }
    int slack0() const { return slack0_; }

    // l <= x_j <= u for problem column j (nothing reaches fedlp when unchanged)
    void set_bound(int j, double l, double u) {
        if (l > u && l - u <= 1e-9 * (1.0 + std::fabs(u))) l = u;   // rounding drift
        if (l == lb_[j] && u == ub_[j]) return;   // (NaN: never equal)
        lb_[j] = l, ub_[j] = u;
        if (neg_[j] < 0) {
            S_.set_bounds(j, l, u);
        } else {
            // l <= x+ - x- <= u: x+ in [max(l,0), max(u,0)], x- in [max(-u,0), max(-l,0)]
            S_.set_bounds(j, std::max(l, 0.0), std::max(u, 0.0));
            S_.set_bounds(neg_[j], std::max(-u, 0.0), std::max(-l, 0.0));
        }
    }
    void set_bounds(const std::vector<double>& l, const std::vector<double>& u) {
        for (int j = 0; j < n_; ++j) set_bound(j, l[j], u[j]);
    }

    // the costs of the problem columns (a split column's negative part -c_j)
    void set_costs(const std::vector<double>& c) {
        std::vector<int> ids(n_);
        std::iota(ids.begin(), ids.end(), 0);
        S_.set_costs(ids, c);
        std::vector<int> nid;
        std::vector<double> nc;
        for (int j = 0; j < n_; ++j)
            if (neg_[j] >= 0) nid.push_back(neg_[j]), nc.push_back(-c[j]);
        if (!nid.empty()) S_.set_costs(nid, nc);
    }

    // barrier, crossover and the simplex (fedlp::Solver::barrier) within
    // the deadline; ITERATION_LIMIT with the basis untouched when it refused
    // or did not converge (barrier_status() tells which: 2 refused)
    // ipm_deadline bounds the interior point alone, the crossover runs to deadline
    // ipm_work: the interior point's work units (0: none; fedlp::IpmOptions::max_work)
    int barrier(Clock::time_point deadline, Clock::time_point ipm_deadline, long long ipm_work = 0) {
        const double left = std::chrono::duration<double>(deadline - Clock::now()).count();
        const double ipm_left = std::chrono::duration<double>(ipm_deadline - Clock::now()).count();
        S_.reset_stats();
        const fedlp::Status st = S_.barrier(std::max(0.01, left), 1LL << 62, std::max(0.01, ipm_left), (double)std::max(0LL, ipm_work));
#ifdef FEDLP_PROFILE
        accumulate_timers();
#endif
        ++solves_;
        iterations_ += S_.stats().iterations;
        dual_iterations_ += S_.stats().dual_iterations;
        phase1_ += S_.stats().phase1_iterations;
        cleanups_ += S_.stats().cleanups;
        // the interior point's work: its factorisations' flops (symbolic, deterministic)
        {
            // (blocked dense kernels: ~4 flops per unit; dano3_5 counted 2.3e9 units/s at 1)
            const fedlp::IpmResult& r = S_.last_ipm();
            const long long w = S_.stats().work + (long long)(S_.options().ipm_tall_direct ? r.analyse_work + (double)r.iterations * r.iter_work
                                                                                          : fedlp::kIpmWorkPerFlop * (double)r.iterations * r.flops);
            work_ += w, add_work(w);
        }
        barrier_status_ = S_.crossover_skipped_ ? 5 : S_.last_ipm().status, barrier_iterations_ = S_.last_ipm().iterations;
        barrier_seconds_ = S_.last_ipm().seconds, crossover_seconds_ = S_.crossover_seconds();
        status_ = (int)st;
        return status_;
    }
    // the barrier's estimated work: an iteration's and the analysis's, 0
    // where it does not fit max_work. The analysis is charged here
    std::pair<double, double> barrier_estimate(Clock::time_point deadline, double max_work) {
        const double left = std::chrono::duration<double>(deadline - Clock::now()).count();
        const fedlp::IpmResult r = S_.barrier_estimate(std::max(0.01, left), max_work);
        const long long w = (long long)r.analyse_work;
        work_ += w, add_work(w);
        barrier_status_ = r.status;
        return {r.status == fedlp::IpmResult::kDeferred ? r.iter_work : 0.0, r.analyse_work};
    }
    bool barrier_tall() const { return S_.last_ipm().tall; }
    int barrier_status() const { return barrier_status_; }
    int barrier_iterations() const { return barrier_iterations_; }
    double barrier_seconds() const { return barrier_seconds_; }
    double crossover_seconds() const { return crossover_seconds_; }
    const fedlp::Solver& solver_ref() const { return S_; }

    // one solve, at most iteration_limit pivots (0: none) and not past the
    // deadline; ITERATION_LIMIT also when the deadline passes mid-solve
    // work_limit: at most this many fedlp work units (0: none), the
    // deterministic budget; the deadline is the hard stop
    int solve(long long iteration_limit, Clock::time_point deadline, long long work_limit = 0) {
        const double left = std::chrono::duration<double>(deadline - Clock::now()).count();
        const fedlp::Status st = S_.solve_counted(iteration_limit > 0 ? iteration_limit : (1LL << 62),
                                                  std::max(0.01, left), std::max(0LL, work_limit));
#ifdef FEDLP_PROFILE
        accumulate_timers();
#endif
        ++solves_;
        iterations_ += S_.stats().iterations;
        work_ += S_.stats().work, add_work(S_.stats().work);
        dse_inits_ += S_.stats().dse_inits;
        dual_iterations_ += S_.stats().dual_iterations;
        uncertified_ += S_.stats().uncertified_infeasible;
        phase1_ += S_.stats().phase1_iterations;
        if (S_.stats().dual_exit >= 2) ++dual_gaveup_;
        cleanups_ += S_.stats().cleanups;
        seconds_ += S_.stats().seconds;
        status_ = (int)st;
        return status_;
    }
    // one solve within a phase's budget: its deadline, and no more fedlp work
    // than the budget has left (during the solve only the LP works, so the
    // solve's work counts against it one for one); none left: not started
    int solve(long long iteration_limit, const Budget& b) {
        const long long left = b.work_left();
        if (left <= 0) return status_ = LP_ITERATION_LIMIT;
        return solve(iteration_limit, b.deadline, left == LLONG_MAX ? 0 : left);
    }
    int status() const { return status_; }
    long long iterations() const { return iterations_; }
    long long work() const { return work_; }   // fedlp work units over every solve (deterministic)
    long long dual_iterations() const { return dual_iterations_; }   // of iterations(), by the dual simplex
    long long cleanups() const { return cleanups_; }
    long long uncertified() const { return uncertified_; }
    long long phase1_iterations() const { return phase1_; }
    long long dual_gaveup() const { return dual_gaveup_; }
    // basis restores reached by factor updates / by a refactorisation
    long long restores_updated() const { return restores_updated_; }
    long long restore_failures() const { return restore_failures_; }   // bases fedlp could not take (crashed)
    long long restores_refactored() const { return restores_refactored_; }
    long long dse_inits() const { return dse_inits_; }
    long long dse_ensured() const { return dse_ensured_; }
    double seconds() const { return seconds_; }
#ifdef FEDLP_PROFILE
    enum class FtranPhase { other, root_lp, node_lp, strong_branching, count };
    FtranPhase ftran_phase = FtranPhase::other;
    std::array<fedlp::DualFtranTimes, static_cast<size_t>(FtranPhase::count)> ftran_by_phase{};
    struct FtranPhaseScope {
        LpRelaxation& lp;
        FtranPhase previous;
        FtranPhaseScope(LpRelaxation& lp_, FtranPhase phase) : lp(lp_), previous(lp.ftran_phase) {
            lp.ftran_phase = phase;
        }
        ~FtranPhaseScope() { lp.ftran_phase = previous; }
    };

    // The LP resets its stats on every solve, including strong branching trials.
    fedlp::Stats timers;
    void accumulate_timers() {
        const auto& s = S_.stats();
        timers.t_select += s.t_select;
        timers.t_ftran += s.t_ftran;
        timers.t_ratio += s.t_ratio;
        timers.t_pivot += s.t_pivot;
        timers.t_refactor += s.t_refactor;
        timers.t_sift += s.t_sift;
        timers.t_btran += s.t_btran;
        timers.t_rowwise += s.t_rowwise;
        timers.t_colwise += s.t_colwise;
        timers.t_fupdate += s.t_fupdate;
        timers.t_dchuzr += s.t_dchuzr;
        timers.t_dbtran += s.t_dbtran;
        timers.t_dprice += s.t_dprice;
        timers.t_dratio += s.t_dratio;
        timers.dual_ftran.add(s.dual_ftran);
        ftran_by_phase[static_cast<size_t>(ftran_phase)].add(s.dual_ftran);
        timers.t_dupdate += s.t_dupdate;
        timers.t_dfactor += s.t_dfactor;
        timers.t_dseinit += s.t_dseinit;
    }
#endif
    long long solves() const { return solves_; }
    long long rebuilds() const { return rebuilds_; }

    double objective() const { return S_.objective() + offset_; }
    // the next solves stop (LP_CUTOFF) once their value provably passes v
    // (the model's objective, offset included); infinite: no limit
    // A dual proof (fedlp::Solver::dual_proof) over the problem columns:
    // a split free column's parts share one coefficient (x = x+ - x-), other
    // LP columns (network slacks: row logicals, fixed by the rows) move into
    // the sides through their LP bounds. kind 1's sides are for the limit
    // `limit` (the model's objective, offset included). False when there is
    // no proof or a side became infinite.
    bool dual_proof(int kind, double limit, std::vector<int>& cols, std::vector<double>& vals, double& lo, double& hi) {
        std::vector<double> v;
        if (!S_.dual_proof(kind, v, lo, hi)) return false;
        if (kind == 1) hi += limit - offset_;
        cols.clear(), vals.clear();
        double vmax = 0.0;
        for (int j = 0; j < n_; ++j) vmax = std::max(vmax, std::fabs(v[j]));
        for (int j = 0; j < n_; ++j)
            if (std::fabs(v[j]) > 1e-12 * vmax) cols.push_back(j), vals.push_back(v[j]);
        for (int id = slack0_; id < (int)v.size(); ++id) {
            const double w = v[id];
            if (w == 0.0) continue;
            const double l = S_.lbound(id), u = S_.ubound(id);
            const double tmin = w > 0 ? w * l : w * u, tmax = w > 0 ? w * u : w * l;
            lo = std::isfinite(tmax) ? lo - tmax : -INFINITY;
            hi = std::isfinite(tmin) ? hi - tmin : INFINITY;
        }
        return !cols.empty() && (std::isfinite(lo) || std::isfinite(hi));
    }
    void set_objective_limit(double v) { S_.options().objective_limit = std::isfinite(v) ? v - offset_ : 1e300; }
    void x(std::vector<double>& out) const {
        out.resize(n_);
        for (int j = 0; j < n_; ++j) out[j] = S_.value(j) - (neg_[j] >= 0 ? S_.value(neg_[j]) : 0.0);
    }

    // HiGHS's computeLPDegneracy: how dual degenerate the optimal LP is.
    // Nonbasic columns (and inequality rows' logicals) with a nonzero
    // reduced cost are the ones a branching change can move the objective
    // through; when few of the free directions have one (share >= 0.8) or
    // the LP has many more columns than rows, strong branching measures
    // ties: 10^(10 (share - 0.7)) times 10 * columns/rows (each 1 below its
    // threshold). >= 10: HiGHS skips strong branching at the node.
    std::vector<double> row_duals() const { return S_.duals(); }   // by LP row (cut rows after the model's)
    double degeneracy(double tol = 1e-7) const {
        const int m = S_.rows(), nc = S_.cols();
        const std::vector<double> y = S_.duals();
        long long fixed_rows = 0, ineq = 0, basic_eq = 0, fixed_cols = 0, already = 0;
        for (int r = 0; r < m && r < (int)row_lo_.size(); ++r) {
            const bool basic = S_.var_status(r) == 0;
            if (row_lo_[r] != row_hi_[r]) {
                ++ineq;
                if (!basic && r < (int)y.size() && std::fabs(y[r]) > tol) ++fixed_rows;
            } else if (basic) {
                ++basic_eq;
            }
        }
        for (int id = 0; id < nc; ++id) {
            if (S_.var_status(m + id) == 0) continue;
            if (std::fabs(S_.reduced_cost(id)) > tol) ++fixed_cols;
            else if (S_.lbound(id) == S_.ubound(id)) ++already;
        }
        const double base = (double)(nc - already + ineq + basic_eq - m);
        const double share = base > 0 ? 1.0 - (double)(fixed_cols + fixed_rows) / base : 0.0;
        const double ratio = m > 0 ? (double)(nc + ineq + basic_eq - fixed_cols - fixed_rows - already) / m : 1.0;
        const double f1 = share < 0.8 ? 1.0 : std::pow(10.0, 10.0 * (share - 0.7));
        const double f2 = ratio < 2.0 ? 1.0 : 10.0 * ratio;
        return f1 * f2;
    }

    // per problem column: reduced cost and fedlp status (0 basic, 1 at
    // lower, 2 at upper); a split free column reads as basic (no bound)
    void reduced_costs(std::vector<double>& d, std::vector<char>& status) const {
        d.resize(n_), status.resize(n_);
        const int m = S_.rows();
        for (int j = 0; j < n_; ++j) {
            const bool split = neg_[j] >= 0;
            status[j] = split ? 0 : S_.var_status(m + j);
            d[j] = split ? 0.0 : S_.reduced_cost(j);
        }
    }
    // reduced_costs, and for integer columns basic at a bound the reduced
    // cost they have at another optimal dual solution (HiGHS's
    // computeBasicDegenerateDuals; fedlp::Solver::degenerate_reduced_cost),
    // their status read as the bound they sit at: reduced-cost fixing sees
    // the dual degenerate LP's basic columns too. Returns how many it set.
    int degenerate_reduced_costs(const std::vector<char>& integer, std::vector<double>& d, std::vector<char>& status) {
        reduced_costs(d, status);
        if (!have_rows_ || net_) return 0;
        const int m = S_.rows();
        std::vector<std::pair<int, int>> cand;   // (position, side)
        for (int i = 0; i < m; ++i) {
            const int h = S_.basic_head(i);
            if (h < 0 || h >= n_ || free_[h] || neg_[h] >= 0 || !integer[h]) continue;
            const double v = S_.value(h), l = S_.lbound(h), u = S_.ubound(h);
            if (!(u - l > 1e-9)) continue;
            const double tol = 1e-9 * (1.0 + std::fabs(v));
            const int side = v - l <= tol ? 1 : (u - v <= tol ? -1 : 0);
            if (side) cand.push_back({i, side});
        }
        if (cand.empty() || !S_.refresh_factor()) return 0;
        int set = 0;
        for (auto [i, side] : cand) {
            const int h = S_.basic_head(i);
            if (h < 0 || h >= n_) continue;
            const double t = S_.degenerate_reduced_cost(i, side);
            if (!(t > 0)) continue;
            d[h] = side > 0 ? t : -t, status[h] = side > 0 ? 1 : 2, ++set;
        }
        return set;
    }
    // lp.py's reduced_costs(): fedlp's reduced cost of each problem column
    // (the positive part for a split column) and its status as get_basis reads it
    void raw_reduced_costs(std::vector<double>& d, std::vector<char>& status) const {
        d.resize(n_), status.resize(n_);
        const int m = S_.rows();
        for (int j = 0; j < n_; ++j) d[j] = S_.reduced_cost(j), status[j] = S_.var_status(m + j);
    }

    // A basis from a point (a restart's parent LP optimum): the columns
    // farthest inside their bounds and the slack rows' logicals basic, the
    // rest at their nearer bound, exactly rows() basics (as the barrier's
    // crossover chooses). P: the model this LP was built from, no cut rows
    // yet; not for split free columns or a network form. False: not taken.
    bool start_from_point(const MipModel& P, const std::vector<double>& xp) {
        const int m = S_.rows();
        const int ks = net_ ? net_->slacks() : 0;
        const int tot = (int)S_.statuses().size();
        if (m != m0_ || m0_ != P.m || (int)xp.size() != n_ || tot != m + n_ + ks || (net_ && slack0_ != n_)) return false;
        for (int j = 0; j < n_; ++j)
            if (neg_[j] >= 0) return false;
        std::vector<char> want(tot, 1);
        std::vector<std::pair<double, int>> score;   // (-distance to the nearer bound, variable)
        for (int j = 0; j < n_; ++j) {
            const double l = lb_[j], u = ub_[j], x = std::min(std::max(xp[j], l), u);
            const double dl = std::isfinite(l) ? x - l : INFINITY, du = std::isfinite(u) ? u - x : INFINITY;
            want[m + j] = du < dl ? 2 : 1;
            if (l == u) continue;
            score.push_back({-std::min(dl, du) / (1.0 + std::fabs(x)), m + j});
        }
        std::vector<double> act(m, 0.0);
        for (int r = 0; r < m; ++r)
            for (int e = P.rstart[r]; e < P.rstart[r + 1]; ++e) act[r] += P.val[e] * std::min(std::max(xp[P.col[e]], lb_[P.col[e]]), ub_[P.col[e]]);
        // a block row (network form): its logical fixed at 0, its original
        // row's slack a column (sigma s = r - a x, s in [0, ub])
        for (int k = 0; k < ks; ++k) {
            const int t = net_->slack_row[k];
            const double sig = net_->slack_sigma[k], ub = net_->slack_ub[k];
            const double r = sig > 0 ? P.row_hi[t] : P.row_lo[t];
            const double v = std::min(std::max((r - act[t]) / sig, 0.0), ub);
            const double dl = v, du = std::isfinite(ub) ? ub - v : INFINITY;
            const int id = m + n_ + k;
            want[id] = du < dl ? 2 : 1;
            if (ub == 0.0) continue;
            score.push_back({-std::min(dl, du) / (1.0 + std::fabs(v)), id});
        }
        for (int r = 0; r < m; ++r) {
            if (net_ && net_->block_row[r]) continue;   // fixed at 0
            const double lo = row_lo_[r], hi = row_hi_[r];
            const double dl = std::isfinite(lo) ? act[r] - lo : INFINITY, dh = std::isfinite(hi) ? hi - act[r] : INFINITY;
            if (lo == hi) continue;   // an equality row's logical is fixed: nonbasic unless needed
            score.push_back({-std::max(0.0, std::min(dl, dh)) / (1.0 + std::fabs(act[r])), r});
        }
        std::sort(score.begin(), score.end());
        int basic = 0;
        for (size_t t = 0; t < score.size() && basic < m; ++t) want[score[t].second] = 0, ++basic;
        for (int r = 0; r < m && basic < m; ++r)
            if (want[r] != 0) want[r] = 0, ++basic;
        return install(want, {});
    }

    const std::vector<long long>& cut_ids() const { return *cut_ids_; }
    // (its BTRANs metered like a solve's: fedlp counts them in its stats)
    bool ensure_dual_weights() {
        const long long w0 = S_.stats().work, e0 = S_.stats().dse_ensured;
        const bool ok = S_.ensure_dual_weights();
        const long long w = S_.stats().work - w0;
        work_ += w, add_work(w);
        dse_ensured_ += S_.stats().dse_ensured - e0;
        return ok;
    }
    LpState state() const {
        LpState s;
        s.cut_ids = cut_ids_;
        s.status = S_.statuses();
        const std::vector<double> w = S_.dual_weights();
        if (!w.empty()) {
            s.weight.reserve(S_.rows());
            for (size_t k = 0; k < s.status.size(); ++k)
                if (s.status[k] == 0) s.weight.push_back((float)std::min(w[k], 3e38));
        }
        return s;
    }
    // False when the basis was not usable (fedlp crashed instead) or the
    // rows changed otherwise than by appending since it was saved (the
    // current basis is kept). A state saved before rows were appended
    // (cuts in the tree) gets the new rows' logicals basic, DSE weight 1.
    bool set_state(const LpState& s, Restore why = Restore::other) {
        why_ = why;
        RestoreStats& rs = restore_stats_[(size_t)why];
        const long long done = restores_updated_ + restores_refactored_;
        rs.remapped += s.cut_ids && s.cut_ids != cut_ids_;
        const bool ok = restore(s);
        rs.kept += restores_updated_ + restores_refactored_ == done;
        why_ = Restore::other;
        return ok;
    }
    // A basis returned to many times (strong branching's parent): freeze()
    // it once, then for each return abandon() the trial's basis, reset the
    // bounds and thaw(). s, the same basis's state, is the fallback.
    long long freeze() {
        const auto t0 = Clock::now();
        const long long id = S_.freeze();
        restore_stats_[(size_t)Restore::strong_branching].frozen_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
        return id;
    }
    void abandon(long long id) {
        if (id) S_.abandon_basis();
    }
    bool thaw(long long id, const LpState& s) {
        RestoreStats& rs = restore_stats_[(size_t)Restore::strong_branching];
        const auto t0 = Clock::now();
        const bool ok = id && S_.unfreeze(id);
        rs.frozen_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
        if (ok) return ++rs.unfrozen, true;
        return set_state(s, Restore::strong_branching);
    }
    const RestoreStats& restore_stats(Restore why) const { return restore_stats_[(size_t)why]; }

private:
    bool restore(const LpState& s) {
        const size_t want = (size_t)(S_.rows() + S_.cols());
        if (s.cut_ids && s.cut_ids != cut_ids_) return set_state_mapped(s);
        if (s.status.size() == want) return install(s.status, s.weight);
        const size_t ns = (size_t)S_.cols();
        if (s.status.size() < ns || s.status.size() > want) return false;
        const size_t m_old = s.status.size() - ns, added = want - s.status.size();
        if ((int)m_old < m0_) return false;   // rows were removed
        std::vector<char> st(s.status.begin(), s.status.begin() + m_old);
        st.insert(st.end(), added, (char)0);
        st.insert(st.end(), s.status.begin() + m_old, s.status.end());
        std::vector<float> w;
        if (!s.weight.empty()) {
            size_t old_basic_logicals = 0;
            for (size_t k = 0; k < m_old; ++k) old_basic_logicals += s.status[k] == 0;
            w.assign(s.weight.begin(), s.weight.begin() + std::min(old_basic_logicals, s.weight.size()));
            w.insert(w.end(), added, (float)fedlp::PrimalSimplex::kDseUnknown);
            if (old_basic_logicals < s.weight.size()) w.insert(w.end(), s.weight.begin() + old_basic_logicals, s.weight.end());
        }
        return install(st, w);
    }
public:
    // A state saved with other cut rows: base rows and structurals as saved,
    // cut rows kept since by their saved status, rows added since basic
    // (DSE weight 1), rows removed since dropped. A removed row whose
    // logical was nonbasic leaves one basic too many: a row added since
    // gives up its basic logical (then any basic cut logical); false when
    // none can.
    bool set_state_mapped(const LpState& s) {
        const std::vector<long long>& old_ids = *s.cut_ids;
        const int ns = S_.cols(), m = S_.rows();
        const int m_old = m0_ + (int)old_ids.size();
        if ((int)s.status.size() != m_old + ns) return false;
        // saved row -> current row (base rows map to themselves)
        std::vector<int> cur_of(m_old, -1);
        for (int r = 0; r < m0_; ++r) cur_of[r] = r;
        // (by lookup: rows that come back keep their ids, out of order)
        const std::vector<long long>& ids = *cut_ids_;
        std::unordered_map<long long, int> pos;
        pos.reserve(ids.size() * 2);
        for (size_t b = 0; b < ids.size(); ++b) pos.emplace(ids[b], (int)b);
        for (size_t a = 0; a < old_ids.size(); ++a)
            if (auto it = pos.find(old_ids[a]); it != pos.end()) cur_of[m0_ + a] = m0_ + it->second;
        std::vector<char> st(m + ns, 0);   // rows not in the saved state: basic
        std::vector<char> fresh(m, 1);
        std::vector<double> wv(m + ns, fedlp::PrimalSimplex::kDseUnknown);
        const bool have_w = !s.weight.empty();
        size_t wk = 0;
        int excess = 0;
        for (int r = 0; r < m_old; ++r) {
            const char sr = s.status[r];
            const double w = sr == 0 && have_w && wk < s.weight.size() ? s.weight[wk] : 1.0;
            if (sr == 0) ++wk;
            const int c = cur_of[r];
            if (c < 0) {
                if (sr != 0) ++excess;   // a tight row went away
                continue;
            }
            st[c] = sr, fresh[c] = 0, wv[c] = w;
        }
        for (int k = 0; k < ns; ++k) {
            const char sk = s.status[m_old + k];
            const double w = sk == 0 && have_w && wk < s.weight.size() ? s.weight[wk] : 1.0;
            if (sk == 0) ++wk;
            st[m + k] = sk, wv[m + k] = w;
        }
        // a tight row gone: no repair (an arbitrary logical made nonbasic left
        // a basis neither primal nor dual feasible: mik-250-20-75-4's nodes
        // from the queue took 403 pivots on it, 70-100 from the current
        // basis); the caller goes on from the current basis (HiGHS)
        static const bool repair = std::getenv("FEDMIP_MAPPED_REPAIR") != nullptr;   // the old repair (A/B)
        if (excess > 0 && !repair) return false;
        for (int pass = 0; pass < 2 && excess > 0; ++pass)
            for (int r = m - 1; r >= m0_ && excess > 0; --r)
                if (st[r] == 0 && (pass == 1 || fresh[r])) st[r] = 1, --excess;
        if (excess > 0) return false;
        std::vector<float> w;
        if (have_w)
            for (int k = 0; k < m + ns; ++k)
                if (st[k] == 0) w.push_back((float)wv[k]);
        return install(st, w);
    }

    // ---------------------------------------------------- cut row ageing
    // after an optimal solve: a cut row whose logical is basic (slack) ages
    // by one, a tight one starts again at 0
    void age_cuts() {
        ages_.resize(cuts_.size(), 0);
        for (int r = m0_; r < S_.rows(); ++r) {
            int& a = ages_[r - m0_];
            a = S_.var_status(r) == 0 ? a + 1 : 0;
        }
    }
    int aged_count(int limit) const {
        int k = 0;
        for (int r = m0_; r < S_.rows(); ++r)
            if (r - m0_ < (int)ages_.size() && ages_[r - m0_] >= limit && S_.var_status(r) == 0) ++k;
        return k;
    }
    // Cut rows aged past limit whose logical is basic now leave the LP (its
    // basis stays valid, its point unchanged); returned for a pool
    // (pinned: per cut row, kept anyway - a stored basis holds it tight)
    // (ids_out: the removed rows' cut ids, in the same order)
    std::vector<LpRow> remove_aged(int limit, const std::vector<char>* pinned = nullptr, std::vector<long long>* ids_out = nullptr) {
        std::vector<int> rows;
        for (int r = m0_; r < S_.rows(); ++r)
            if (r - m0_ < (int)ages_.size() && ages_[r - m0_] >= limit && S_.var_status(r) == 0 &&
                !(pinned && r - m0_ < (int)pinned->size() && (*pinned)[r - m0_]))
                rows.push_back(r);
        std::vector<LpRow> out;
        for (int r : rows) out.push_back(cuts_[r - m0_]);
        if (ids_out)
            for (int r : rows) ids_out->push_back((*cut_ids_)[r - m0_]);
        if (!rows.empty()) remove_rows(rows);
        return out;
    }

    // fedlp's crash (an unusable basis: every variable at its lower bound)
    // (crash_in_solve: the solve crashes instead, so fedlp knows the basis is
    // its crash's and may replace it by the slack basis when the crash is not
    // flippable to dual feasible: snp-02-004-104's flow-root dual probe went
    // to the primal and the root LP took 62 s, 203 k pivots - 7407003's rule
    // never fired through set_basis)
    void crash() {
        if (crash_in_solve_) S_.invalidate_basis();
        else S_.set_basis(std::vector<char>(S_.rows() + S_.cols(), 1));
    }
    void set_crash_in_solve(bool v) { crash_in_solve_ = v; }
    // fedlp's crash basis at the next solve (a fresh LP's start, not the slack basis)
    void invalidate_basis() { S_.invalidate_basis(); }
    // the rows' logicals basic; a reformulated block's slacks in place of
    // its differenced rows' logicals (lower bidiagonal, so nonsingular)
    void slack_basis() {
        const int m = S_.rows();
        std::vector<char> st(m + S_.cols(), 1);
        for (int r = 0; r < m; ++r) st[r] = 0;
        if (net_) {
            for (int r = 0; r < m0_; ++r)
                if (net_->block_row[r]) st[r] = 1;
            for (int s = 0; s < net_->slacks(); ++s) st[m + slack0_ + s] = 0;
        }
        S_.set_basis(st);
    }

    // --------------------------------------------------------- cut rows
    // rows beyond the base ones: their problem-column coefficients and ranks
    const LpRow& cut_row(int r) const { return cuts_[r - m0_]; }
    int cut_rank(int r) const { return r < m0_ ? 1 : cuts_[r - m0_].rank; }
    int cut_count() const { return S_.rows() - m0_; }
private:
    bool crash_in_solve_ = true;
public:
    double row_lo(int r) const { return row_lo_[r]; }
    double row_hi(int r) const { return row_hi_[r]; }

    // append rows; returns the first new row's index. ids: the rows' cut
    // ids when they come back (a row the LP shed by age, its id kept so
    // stored bases that had it map to it again); empty: new ids
    int add_rows(const std::vector<LpRow>& rows, const std::vector<long long>& reuse_ids = {}) {
        if (rows.empty()) return S_.rows();
        fedlp::Solver::NewRows nr;
        for (const LpRow& r : rows) {
            nr.lo.push_back(r.lo), nr.hi.push_back(r.hi);
            std::vector<std::pair<int, double>> e;
            for (size_t k = 0; k < r.cols.size(); ++k) {
                const int j = r.cols[k];
                e.push_back({j, r.coef[k]});
                if (neg_[j] >= 0) e.push_back({neg_[j], -r.coef[k]});
            }
            nr.entries.push_back(std::move(e));
        }
        const int first = S_.add_rows(nr);
        ++rebuilds_;
        auto ids = std::make_shared<std::vector<long long>>(*cut_ids_);
        for (size_t k = 0; k < rows.size(); ++k) {
            const LpRow& r = rows[k];
            cuts_.push_back(r), row_lo_.push_back(r.lo), row_hi_.push_back(r.hi);
            ids->push_back(k < reuse_ids.size() ? reuse_ids[k] : next_id_++), ages_.push_back(0);
        }
        cut_ids_ = std::move(ids);
        return first;
    }
    // remove rows (cut rows only: base rows stay); the rest renumber in order
    void remove_rows(std::vector<int> rows) {
        if (rows.empty()) return;
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        for (int r : rows)
            if (r < m0_ || r >= S_.rows()) throw std::out_of_range("only cut rows can be removed");
        S_.remove_rows(rows);
        ++rebuilds_;
        std::vector<char> drop(cuts_.size(), 0);
        for (int r : rows) drop[r - m0_] = 1;
        std::vector<LpRow> keep;
        auto ids = std::make_shared<std::vector<long long>>();
        std::vector<int> ages;
        ages_.resize(cuts_.size(), 0);
        for (size_t k = 0; k < cuts_.size(); ++k)
            if (!drop[k]) keep.push_back(std::move(cuts_[k])), ids->push_back((*cut_ids_)[k]), ages.push_back(ages_[k]);
        cuts_.swap(keep);
        cut_ids_ = std::move(ids), ages_.swap(ages);
        row_lo_.resize(m0_), row_hi_.resize(m0_);
        for (const LpRow& r : cuts_) row_lo_.push_back(r.lo), row_hi_.push_back(r.hi);
    }
    bool row_basic(int r) const { return S_.var_status(r) == 0; }
    // cut rows whose logical is basic (slack at the LP point)
    std::vector<int> slack_cut_rows() const {
        std::vector<int> out;
        for (int r = m0_; r < S_.rows(); ++r)
            if (S_.var_status(r) == 0) out.push_back(r);
        return out;
    }

    // ---------------------------------------------------------- tableau
    // row r's logical in fedlp's form a'x + sigma s = rhs, s in [s_lo, s_hi]
    void logical_info(int r, double& sigma, double& rhs, double& s_lo, double& s_hi) const {
        const double lo = row_lo_[r], hi = row_hi_[r];
        s_lo = 0.0;
        if (lo == hi) sigma = 1.0, rhs = hi, s_hi = 0.0;
        else if (!std::isfinite(lo)) sigma = 1.0, rhs = hi, s_hi = INFINITY;
        else if (!std::isfinite(hi)) sigma = -1.0, rhs = lo, s_hi = INFINITY;
        else sigma = 1.0, rhs = hi, s_hi = hi - lo;
    }
    // per basis position: >= 0 a fedlp structural id, -1 - r the logical of row r
    int basic_head(int i) const { return S_.basic_head(i); }
    // before reading positions and tableau rows (fedlp::Solver::refresh_factor)
    bool refresh_factor() { return S_.refresh_factor(); }
    double raw_value(int id) const { return S_.value(id); }
    double logical_value(int r) const { return S_.logical(r); }

    // row `position` of B^-1: the LP rows' weights in its tableau row
    bool btran_row(int position, std::vector<int>& rows, std::vector<double>& vals) {
        if (!have_rows_ || net_) return false;
        S_.btran_row(position, rows, vals);
        return true;
    }
    // Row `position` of B^-1 A over problem columns and logicals; false
    // when it involves a split free column (no single bound status) or the
    // relaxation has no row bookkeeping
    bool tableau_row(int position, TableauRow& out) {
        if (!have_rows_) return false;
        const int h = S_.basic_head(position);
        if (h >= n_ || (h >= 0 && free_[h])) return false;
        S_.tableau_row(position, ids_, vals_);
        const int m = S_.rows();
        out.kind.clear(), out.at_upper.clear(), out.index.clear(), out.coef.clear();
        for (size_t t = 0; t < ids_.size(); ++t) {
            const int id = ids_[t];
            if (id >= 0) {
                if (id >= n_ && id < slack0_) return false;   // a free column's negative part
                if (id < n_ && free_[id]) return false;
            }
        }
        for (size_t t = 0; t < ids_.size(); ++t) {
            const int id = ids_[t];
            char kind;
            int index;
            char up;
            if (id >= 0) {
                up = S_.var_status(m + id) == 2;
                if (id >= slack0_) kind = 1, index = net_->slack_row[id - slack0_];
                else kind = 0, index = id;
            } else {
                const int r = -1 - id;
                up = S_.var_status(r) == 2;
                if (net_ && r < m0_ && net_->block_row[r]) continue;   // fixed at 0
                kind = 1, index = r;
            }
            out.kind.push_back(kind), out.index.push_back(index), out.coef.push_back(vals_[t]);
            out.at_upper.push_back(up);
        }
        out.basic_col = h >= 0 ? h : -1;
        out.value = h >= 0 ? S_.value(h) : S_.logical(-1 - h);
        return true;
    }

    fedlp::ModelData export_model() const { return S_.export_model(); }

private:
    bool install(const std::vector<char>& status, const std::vector<float>& weight) {
        const long long upd = S_.stats().warm_updated, piv = S_.stats().warm_update_pivots;
        const auto t0 = Clock::now();
        const bool ok = S_.set_basis(status);
        const double dt = std::chrono::duration<double>(Clock::now() - t0).count();
        RestoreStats& rs = restore_stats_[(size_t)why_];
        if (S_.stats().warm_updated > upd) {
            ++restores_updated_, ++rs.updated;
            rs.pivots += S_.stats().warm_update_pivots - piv, rs.updated_seconds += dt;
        } else {
            ++restores_refactored_, ++rs.refactored, rs.refactored_seconds += dt;
        }
        if (!ok) {
            ++restore_failures_;
            return false;
        }
        if (!weight.empty()) {
            std::vector<double> w(status.size(), 0.0);
            size_t t = 0;
            for (size_t k = 0; k < status.size() && t < weight.size(); ++k)
                if (status[k] == 0) w[k] = weight[t++];
            S_.set_dual_weights(w);
        }
        return true;
    }

    fedlp::Solver S_;
    int n_;
    std::vector<int> neg_;
    std::vector<char> free_;
    double offset_;
    int m0_ = 0, slack0_ = 0;
    std::shared_ptr<const NetworkForm> net_;
    std::vector<double> lb_, ub_;   // installed bounds, problem space
    bool have_rows_ = false;
    std::vector<double> row_lo_, row_hi_;   // problem-space row bounds (base rows, then cuts)
    std::vector<LpRow> cuts_;
    // stable ids of the cut rows (in row order: ascending but for rows that
    // came back with their old ids; a new snapshot at every change,
    // shared with the states saved meanwhile) and their ages
    std::shared_ptr<const std::vector<long long>> cut_ids_ = std::make_shared<std::vector<long long>>();
    long long next_id_ = 0;
    std::vector<int> ages_;
    std::vector<int> ids_;
    std::vector<double> vals_;
    long long iterations_ = 0, solves_ = 0, rebuilds_ = 0, work_ = 0;
    long long dse_inits_ = 0, dse_ensured_ = 0;
    long long restores_updated_ = 0, restores_refactored_ = 0, restore_failures_ = 0;
    Restore why_ = Restore::other;
    std::array<RestoreStats, (size_t)Restore::count> restore_stats_{};
    long long dual_iterations_ = 0, cleanups_ = 0, uncertified_ = 0, phase1_ = 0, dual_gaveup_ = 0;
    int barrier_status_ = -1, barrier_iterations_ = 0;
    double barrier_seconds_ = 0.0, crossover_seconds_ = 0.0;
    double seconds_ = 0.0;
    int status_ = -1;
};

}  // namespace fedmip
