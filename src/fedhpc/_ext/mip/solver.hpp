// fedmip's branch-and-cut solver: the whole solve in C++, the side of
// fedhpc.mip.solver.MipSolver (the reference, engine="python") that the
// Python package wraps.
//
//   presolve -> root propagation -> Feasibility Jump -> root LP -> cliques
//   -> cut rounds -> reduced-cost fixing -> root heuristics -> (restart)
//   -> tree search (search.hpp, on the root's own LP) -> postsolve
//
// Every phase is the Python one's port and keeps its option names
// (MipOptions), statistics keys and log lines. RENS, RINS and restarts are
// recursive solves of this class. Python reaches in only through optional
// callbacks: the log, a poll (signals), and a user heuristic.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "alns.hpp"
#include "cliques.hpp"
#include "cuts.hpp"
#include "structured_cuts.hpp"
#include "cutgen.hpp"
#include "fj.hpp"
#include "fj_jump.hpp"
#include "mps.hpp"
#include "heuristics.hpp"
#include "arcflow.hpp"
#include "kantorovich.hpp"
#include "implications.hpp"
#include "machine_sched.hpp"
#include "lp_relaxation.hpp"
#include "model.hpp"
#include "presolve.hpp"
#include "propagate.hpp"
#include "reformulate.hpp"
#include "scheduling.hpp"
#include "search.hpp"
#include "tableau_cuts.hpp"

namespace fedmip {

struct SolverOptions {
    // the numeric and boolean options: options.def (one table for these,
    // SearchOptions' shared fields and Python's MipOptions)
#define FEDMIP_OPTION(scope, T, name, def) T name = def;
#include "options.def"
#undef FEDMIP_OPTION
    // not numbers
    std::string root_lp = "auto";   // "auto", "dual", "primal"
    PresolveOptions presolve_options;
    fedlp::Options lp_options;
    NetworkOptions network_options;
};

inline bool set_option(SolverOptions& o, const std::string& name, double v) {
#define FEDMIP_SET(T, f)         \
    if (name == #f) {            \
        o.f = static_cast<T>(v); \
        return true;             \
    }
#define FEDMIP_OPTION(scope, T, f, def) FEDMIP_IF_PUBLIC_##scope(FEDMIP_SET(T, f))
#include "options.def"
#undef FEDMIP_OPTION
#undef FEDMIP_SET
    return false;
}

// MipResult.stats: named numbers in groups, as the Python solver keeps them
struct SolveStats {
#ifdef FEDLP_PROFILE
    struct Event {
        double seconds, objective, bound;
        long long nodes, open;
        std::string source;
    };
    std::vector<Event> events;
    std::map<std::string, double> fedlp;
#endif
    std::map<std::string, long long> ints;
    std::map<std::string, double> reals;
    std::map<std::string, std::string> strs;
    std::map<std::string, double> time;
    std::map<std::string, long long> pivots;
    std::map<std::string, long long> heuristic_solutions;
    std::map<std::string, long long> cliques;
    bool have_presolve = false;
    PresolveStats presolve;
    std::shared_ptr<SolveStats> restart;
};

struct SolveResult {
    std::string status;
    bool have_x = false;
    double objective = NAN;   // in the model's sense (when have_x)
    double bound = NAN;       // in the model's sense
    std::vector<double> x;    // original columns
    double gap = INFINITY;
    long long nodes = 0;
    double seconds = 0.0;
    SolveStats stats;
};

struct SolverCallbacks {
    std::function<void(const std::string& line)> log;   // a full log line
    std::function<void()> poll;                         // may throw to abort
    // a user heuristic every callback_frequency nodes: true with a point to try
    std::function<bool(const std::vector<double>& x, const std::vector<double>& lb, const std::vector<double>& ub,
                       std::vector<double>& out)>
        user_heuristic;
};

class MipSolver {
public:
    MipSolver(const MipModel& original, SolverOptions opt, SolverCallbacks cb = {})
        : P0_(original), opt_(std::move(opt)), cb_(std::move(cb)), t0_(Clock::now()) {
        deadline_ = t0_ + dur(opt_.time_limit);
        work_limit_ = opt_.work_limit > 0.0 ? opt_.work_limit : opt_.time_limit * opt_.work_rate;
        stats_.ints["nodes"] = 0, stats_.ints["lp_iterations"] = 0, stats_.ints["cuts_added"] = 0;
        stats_.ints["cut_rounds"] = 0, stats_.ints["strong_branches"] = 0, stats_.ints["infeasible_nodes"] = 0;
        stats_.ints["pruned_nodes"] = 0;
    }

    SolveResult solve() {
        WorkScope work_scope(&meter_);
        const SolverOptions& o = opt_;
        if (o.presolve) {
            PresolveOptions po = o.presolve_options;
            po.eq_probe = po.eq_probe || o.eq_probe;
            po.near_parallel = po.near_parallel || o.near_parallel;
            po.clique_subsume = po.clique_subsume && o.clique_subsume;
            po.dominated_parallel = po.dominated_parallel && o.dominated_parallel;
            po.dual_worst = po.dual_worst && o.dual_worst;
            po.enum_seconds = std::min(po.enum_seconds, 0.15 * o.time_limit);
            po.max_seconds = std::min(po.max_seconds, std::max(1.0, 0.1 * o.time_limit));
            po.work_rate = o.work_rate, po.hard_seconds = 0.5 * o.time_limit;
            // restart_cuts_lp: the parent's cut rows stay out of presolve and
            // are mapped onto its result afterwards (map_cut). Presolved with
            // them, they blocked reductions and broke symmetries
            // (nu25-pr12: 101 more columns kept, 12 orbitopes instead of 15,
            // 624 -> 14227 nodes)
            const bool cuts_aside = o.restart_cuts_lp && o.cut_rows_tail > 0 && o.cut_rows_tail < P0_.m;
            PresolveResult pr = [&] {
                Timed t(*this, "presolve");
                if (!cuts_aside) return fedmip::presolve(P0_, po);
                MipModel B = without_tail(P0_, o.cut_rows_tail);
                return fedmip::presolve(B, po);
            }();
            if (cuts_aside && pr.stats.status == "reduced") {
                const MipModel& R = pr.reduced;
                long long dropped = 0;
                for (int i = P0_.m - o.cut_rows_tail; i < P0_.m; ++i) {
                    LpRow r;
                    if (map_cut(pr.post, R.n, P0_, i, r)) seed_cuts_.push_back(std::move(r));
                    else ++dropped;
                }
                stats_.ints["restart_seed_cuts"] = (long long)seed_cuts_.size();
                stats_.ints["restart_seed_cuts_dropped"] = dropped;
            }
            stats_.have_presolve = true, stats_.presolve = pr.stats;
            post_ = std::move(pr.post);
            if (pr.stats.status == "unbounded") return unbounded_if_feasible();
            if (pr.stats.status != "reduced")
                return result(pr.stats.status, false, pr.stats.status == "infeasible" ? INFINITY : -INFINITY);
            P_ = std::move(pr.reduced);
        } else {
            P_ = P0_;
            post_ = Postsolve::identity(P0_.n, P0_.m);
        }
        // presolve keeps rows in order: the cut rows stay the last ones
        cut_tail_ = 0;
        if (seed_cuts_.empty())
            for (int i : post_.kept_rows) cut_tail_ += i >= P0_.m - o.cut_rows_tail;
        if (o.restart_cuts_lp && cut_tail_ > 0 && cut_tail_ < P_.m) {
            for (int i = P_.m - cut_tail_; i < P_.m; ++i) {
                LpRow r;
                for (int e = P_.rstart[i]; e < P_.rstart[i + 1]; ++e) r.cols.push_back(P_.col[e]), r.coef.push_back(P_.val[e]);
                r.lo = P_.row_lo[i], r.hi = P_.row_hi[i];
                seed_cuts_.push_back(std::move(r));
            }
            P_ = without_tail(P_, cut_tail_);
            cut_tail_ = 0;
            stats_.ints["restart_seed_cuts"] = (long long)seed_cuts_.size();
        }
        const MipModel& P = P_;
        if (std::isfinite(o.cutoff)) inc_obj_ = o.cutoff;
        // a start point (a restart's parent incumbent, set_start): the
        // incumbent from the outset when presolve kept it feasible, so the
        // root does not hunt for a first solution (dives, pump) and RINS and
        // the improvement heuristics have their reference point. Its value
        // may equal the cutoff (it is that solution)
        if (!start0_.empty() && (int)start0_.size() == P0_.n && P.n > 0) {
            std::vector<double> y = post_.restrict_(start0_);
            for (int j : P.int_idx) y[j] = std::nearbyint(y[j]);
            std::vector<double> e = post_.expand(y);
            const double v = P.objective(y.data());
            if (P.feasible(y.data(), o.feas_tol, o.int_tol) && P0_.feasible(e.data(), o.feas_tol, o.int_tol) &&
                v <= inc_obj_ + 1e-9 * std::max(1.0, std::fabs(v))) {
                inc_obj_ = std::min(inc_obj_, v), inc_ = std::move(y), have_inc_ = true, start_inc_ = true;
                record_incumbent("start");
                ++stats_.heuristic_solutions["start"];
            } else {
                ++stats_.ints["start_rejected"];
            }
            start0_.clear();
        }
        log("presolved: " + summary(P), true);
        if (P.n == 0) {
            inc_.clear(), inc_obj_ = P.offset, have_inc_ = true;
            record_incumbent("presolve");
            return result("optimal", true, inc_obj_);
        }
        int_obj_ = P.objective_is_integral(), obj_step_ = 1.0;
        if (o.objective_step) {
            // (primal implied integers count as integral: integral at every
            // feasible point; the dual ones only at some optimum)
            const std::vector<char> pimp = implied_integers(P, 5, false, false);
            const double st = P.objective_step(&pimp);
            if (st > 0) int_obj_ = true, obj_step_ = st;
        }
        stats_.reals["objective_step"] = int_obj_ ? obj_step_ : 0.0;   // (0: no objective lattice)
        prop_ = std::make_unique<Propagator>(P.m, P.n, P.rstart, P.col, P.val, P.row_lo, P.row_hi, P.integer);
        prop_->opt.feas_tol = o.feas_tol;
        prop_->reset(P.lb.data(), P.ub.data());
        if (!prop_->propagate_all(20)) return result("infeasible", false, INFINITY);
        root_lb_ = prop_->lb(), root_ub_ = prop_->ub();
        // learned conflicts, shared with the tree's propagator (a copy of
        // this one); the root heuristics' failures on the root domain feed it
        if (o.conflicts) {
            auto pool = std::make_shared<ConflictPool>(P.n);
            const SearchOptions so0{};
            pool->agelim = 5 * so0.pool_age_limit, pool->soft_limit = so0.pool_soft_limit;
            prop_->set_conflict_pool(std::move(pool));
        }
        // the presolved model over the propagated root domain (what the root LP sees)
        if (const char* dump = std::getenv("FEDMIP_DUMP_PRESOLVED"); dump && !o.sub_mip &&
            opt_.restart_depth == (std::getenv("FEDMIP_DUMP_DEPTH") ? std::atoi(std::getenv("FEDMIP_DUMP_DEPTH")) : 0)) {
            MipModel D = P;
            D.lb = root_lb_, D.ub = root_ub_;
            write_mps(D, dump);
        }
        P.locks(down_locks_, up_locks_);
        lp_ = std::make_shared<LpRelaxation>(P, o.lp_options, o.network_lp, o.network_options);
        // The root's few solves end on fresh factors: separation reads their
        // points and tableau rows, and a point carrying the updated factor's
        // rounding changed nursesched-sprint02's cuts into an LP that
        // stalled the dual (20 s -> 119 s of root cuts). The tree, with one
        // solve per node, gets fedlp's residual confirmation (branch_and_bound).
        lp_->options().residual_tol = 0.0;
        lp_->options().dual_stall_mode = o.root_dual_stall_mode;
        lp_->set_crash_in_solve(o.crash_in_solve);
        if (o.root_dual_perturb_mode >= 0) lp_->options().dual_perturb_mode = o.root_dual_perturb_mode;
        if (const NetworkForm* N = lp_->network()) {
            long long k = 0;
            for (char b : N->block_row) k += b;
            stats_.ints["network_rows"] = k;
        }
        lp_->set_bounds(root_lb_, root_ub_);
        if ((o.heuristics && o.schedule_heuristic) || o.time_branching) detect_schedules();
        sched_lp_ = ((bool)sched_ || o.sched_hint) && o.sched_dual_perturb_mode >= 0;
        if (sched_lp_) lp_->options().dual_perturb_mode = o.sched_dual_perturb_mode;
        // Feasibility jump before the root LP, finished there (HiGHS's): its
        // point can close the gap on the trivial bound before an expensive
        // root LP (ns1116954: 3.4 s vs a 60 s root LP) and is the cutoff of
        // the cut loop's probing (hypothyroid-k1). Overlapping it with the
        // root LP (a Worker joined after it, MIPLIB v68) lost both.
        if (o.heuristics && o.fj && !o.sub_mip && !sched_) {
            // (scheduling structure: list scheduling after the LP does better)
            Timed t(*this, "feasibility_jump");
            feasibility_jump(nullptr, 0, 0.0);
        }
        // the bound from the column bounds alone (0 on a feasibility problem):
        // reported when the root LP does not finish, and enough with an incumbent on it
        double trivial = P.offset;
        for (int j = 0; j < P.n; ++j)
            if (P.c[j] != 0.0) trivial += P.c[j] > 0 ? P.c[j] * root_lb_[j] : P.c[j] * root_ub_[j];
        if (!std::isfinite(trivial)) trivial = -INFINITY;
        else trivial = round_bound(trivial);
        // (inc_obj_ alone can be a sub-MIP's cutoff, with no point)
        if (have_inc_ && gap_closed(trivial)) return result("optimal", true, trivial);
        if (o.arcflow && !o.sub_mip && o.restart_depth == 0) {
            double b;
            {
                Timed t(*this, "arcflow");
                b = arcflow_root();
            }
            if (std::isfinite(b)) {
                trivial = std::max(trivial, b);
                if (have_inc_ && gap_closed(trivial)) return result("optimal", true, trivial);
            }
        }
        if (o.heuristics && o.schedule_before_lp && sched_ && o.schedule_heuristic && !o.sub_mip && !have_inc_ &&
            !past_deadline()) {
            std::vector<double> y;
            bool ok;
            {
                Timed t(*this, "list_schedule");
                ok = schedule(nullptr, phase(std::min(1.0 / std::max(1.0, o.time_limit), o.schedule_root_share)), true, 300, 0, y);
            }
            if (ok) try_solution(y, "list_schedule_pre");
            poll();
        }
        int st;
        {
            Timed t(*this, "root_lp");
            const long long w0 = work();
            st = root_lp();
            root_lp_work_ = work() - w0;
        }
        stats_.reals["root_lp_work"] = (double)root_lp_work_;
        if (o.root_lp_only) return result(st == LP_INFEASIBLE ? "infeasible" : "node_limit", have_inc_, st == LP_OPTIMAL ? round_bound(lp_->objective()) : -INFINITY);

        if (o.cliques) {
            Timed t(*this, "cliques");
            build_cliques();
        }
        if (o.machine_sched) init_machine_sched(nullptr);
        // an incumbent found before the root LP (Feasibility Jump) survives
        // a root LP that did not finish (results/mip_bench/analysis_2026-11-27.md:
        // validated incumbents were dropped on root-LP timeouts)
        if (st != LP_OPTIMAL && past_deadline()) return result("time_limit", have_inc_, trivial);
        if (st == LP_INFEASIBLE) return result("infeasible", false, INFINITY);
        if (st == LP_UNBOUNDED) return unbounded_if_feasible();
        if (st != LP_OPTIMAL) return result("numerical", have_inc_, -INFINITY);   // numerical: keep what was found
        double root_obj = round_bound(lp_->objective());
        sched_lb_ = std::max(sched_lb_, root_obj);
        root_lp_pivots_ = lp_->iterations();
        stats_.reals["root_bound_no_cuts"] = P.reported(root_obj);
        record_lurking();
        {
            char buf[160];
            std::snprintf(buf, sizeof buf, "root LP %.6g (%lld its, %.2fs)", P.reported(lp_->objective()),
                          lp_->iterations(), lp_->seconds());
            log(buf, true);
        }
        poll();
        // a schedule from the root LP before the cuts: its incumbent fixes by
        // reduced cost between the rounds (AF_N50_M2_R4_1: 16 rounds on 100 k
        // columns took 22 s; list scheduling after them took 0.6 s and fixed
        // 87 k)
        if (o.heuristics && sched_ && o.schedule_heuristic && o.schedule_before_cuts && !past_deadline()) {
            std::vector<double> x0, y;
            lp_->x(x0);
            long long fixed0 = 0;   // before the incumbent (its lurking-bound fixings count)
            for (int j : P.int_idx) fixed0 += root_lb_[j] == root_ub_[j];
            const double share = std::min(2.0 / std::max(1.0, o.time_limit), o.schedule_root_share);
            bool ok;
            {
                Timed t(*this, "list_schedule");
                ok = schedule(&x0, phase(share), true, 1000, 0, y);
            }
            if (ok) try_solution(y, "list_schedule");
            poll();
            // its incumbent fixes by the root LP's reduced costs; enough fixed,
            // the restart's smaller problem gets the cut loop instead
            if (have_inc_) {
                save_root_duals();
                fixed_before_rc_ = std::min(fixed_before_rc_, fixed0);
                if (!rc_closed_ && !gap_closed(root_obj) && restart_due()) {
                    root_basis_ = std::make_shared<const LpState>(lp_->state());
                    stats_.reals["root_bound"] = P.reported(root_obj);
                    ++stats_.ints["restart_before_cuts"];
                    return do_restart(root_obj);
                }
            }
        }
        if (o.heuristics && o.early_fixprop && !sched_ && !o.sub_mip && !have_inc_ && !past_deadline()) {
            Timed t(*this, "randomized_rounding");
            std::vector<double> x0, y;
            lp_->x(x0);
            const Budget b = phase(0.01);
            HeurConflicts hc(*this);
            for (unsigned long long seed = 0; seed < 8 && !b.over(); ++seed)
                if (randomized_rounding(P, *prop_, *lp_, x0, root_lb_, root_ub_, down_locks_, up_locks_, seed, b, y)) {
                    try_solution(y, "randomized_rounding");
                    ++stats_.ints["randomized_rounding_found"];
                }
            prop_->reset(root_lb_.data(), root_ub_.data());
            poll();
        }
        // the restart counts the integers fixed since the cut loop began:
        // its own reduced-cost fixings (root_cut_rc_fixing, an incumbent or
        // cutoff known early) were taken as fixed before and never counted
        // (h80x6320d with its optimum as cutoff: 10 k columns fixed in the
        // loop, no restart, 4443 nodes; HiGHS restarts at 83 % and needs 9)
        long long fixed_pre_cuts = 0;
        for (int j : P.int_idx) fixed_pre_cuts += root_lb_[j] == root_ub_[j];
        if (have_rc_) fixed_pre_cuts = std::min(fixed_pre_cuts, fixed_before_rc_);
        {
            Timed t(*this, "root_cuts");
            root_obj = root_cuts(root_obj);
        }
        collect_root_cut_rows();
        root_basis_ = std::make_shared<const LpState>(lp_->state());
        save_root_duals();
        if (o.restart_count_cut_fixings) fixed_before_rc_ = std::min(fixed_before_rc_, fixed_pre_cuts);
        stats_.reals["root_bound"] = P.reported(root_obj);
        poll();
        long long fixed_at_cuts = 0;
        for (int j : P.int_idx) fixed_at_cuts += root_lb_[j] == root_ub_[j];
        if (o.heuristics) root_heuristics(root_obj);
        // root_recut: the heuristics' incumbents shrank the root domain by
        // reduced-cost fixing; the LP over it and another cut loop (HiGHS
        // separates on with the domain its heuristics tighten: neos17's root
        // goes 0.117 -> 0.136 there, and 16 % of the columns come free)
        // (not on a schedule: list scheduling's incumbent fixes columns there and
        // the second loop cost Kramer time - TI_N100_M10_R0 30 -> 57 s, kr_v39)
        if (o.root_recut && !sched_ && !rc_closed_ && !gap_closed(root_obj) && !past_deadline()) {
            long long fixed = 0;
            for (int j : P.int_idx) fixed += root_lb_[j] == root_ub_[j];
            if (fixed > fixed_at_cuts) {
                lp_->set_bounds(root_lb_, root_ub_);
                if (lp_->solve(0, deadline_) == LP_OPTIMAL) {
                    root_obj = std::max(root_obj, round_bound(lp_->objective()));
                    record_lurking();
                    {
                        Timed t(*this, "root_cuts");
                        recut_now_ = true;
                        root_obj = root_cuts(root_obj);
                        recut_now_ = false;
                    }
                    collect_root_cut_rows();
                    root_basis_ = std::make_shared<const LpState>(lp_->state());
                    const long long before = fixed_before_rc_;
                    save_root_duals();
                    fixed_before_rc_ = before;   // the restart counts from the first root's domain
                    stats_.reals["root_bound"] = P.reported(root_obj);
                    ++stats_.ints["root_recuts"];
                    char buf[160];
                    std::snprintf(buf, sizeof buf, "root recut: %lld more columns fixed, bound %.6g", fixed - fixed_at_cuts,
                                  P.reported(root_obj));
                    log(buf, true);
                }
            }
        }
        if (!gap_closed(root_obj) && restart_due()) return do_restart(root_obj);
        return branch_and_bound(root_obj);
    }

    const MipModel& presolved() const { return P_; }
    // a point of the original model the root LP starts from (restart_warm)
    void set_root_hint(std::vector<double> x) { hint0_ = std::move(x); }
    // a feasible point of the model given to the constructor (the incumbent to start from)
    void set_start(std::vector<double> x) { start0_ = std::move(x); }
    // pseudocosts over the original model's columns (a restart's parent's)
    void set_pseudocosts(std::shared_ptr<const Pseudocosts::State> s) { pc_init0_ = std::move(s); }

private:
    const MipModel& P0_;
    std::vector<double> start0_;
    bool start_inc_ = false;   // the incumbent is set_start's (a restart's parent's)
    SolverOptions opt_;
    SolverCallbacks cb_;
    Clock::time_point t0_, deadline_;
    double last_log_ = -1e300;
    SolveStats stats_;
    MipModel P_;
    Postsolve post_;
    bool int_obj_ = false;
    double obj_step_ = 1.0;   // with int_obj_: objective values are offset + multiples of this
    std::unique_ptr<Propagator> prop_;
    std::vector<double> root_lb_, root_ub_;
    std::vector<int> down_locks_, up_locks_;
    std::shared_ptr<LpRelaxation> lp_;
    std::vector<double> inc_;
    bool have_inc_ = false;
    // the original-space point standing for inc_ == inc_key_ (a repaired postsolve)
    std::vector<double> inc_key_, inc_orig_;
    double repair_seconds_ = 0.0;
    long long repair_work_ = 0;
    double inc_obj_ = INFINITY;
    ScheduleStructure sched_;
    bool sched_original_ = false;   // the structure was found on the original problem
    CliqueTable cliques_;
    Implications impl_;
    RootDuals rc_;
    std::shared_ptr<const LpState> root_basis_;   // the root LP's final basis (the tree's first node)
    bool have_rc_ = false, rc_closed_ = false;
    long long fixed_before_rc_ = 0;
    // HiGHS's lurking bounds (HighsRedcostFixing::addRootRedcost): every root
    // LP's reduced costs, kept per binary as the objective past which it
    // stays at the bound it sat at - z + |d_j| - the largest over the root's
    // LPs. A cutoff below it fixes the binary. The last LP alone leaves most
    // binaries basic (neos17: 206 of 300, nothing fixed by an optimal
    // incumbent; HiGHS fixes 16 % and restarts)
    std::vector<double> lurk_lo_, lurk_hi_;   // fix to 0 / to 1 when cutoff < value
    void record_lurking() {
        if (!opt_.rc_fixing || !opt_.lurking_bounds) return;
        const MipModel& P = P_;
        std::vector<double> d;
        std::vector<char> status;
        lp_->raw_reduced_costs(d, status);
        const std::vector<double>& lb = lp_->lbs();
        const std::vector<double>& ub = lp_->ubs();
        const std::vector<char>& fr = lp_->free_cols();
        const double z = lp_->objective();
        if (!std::isfinite(z)) return;
        if ((int)lurk_lo_.size() != P.n) lurk_lo_.assign(P.n, -INFINITY), lurk_hi_.assign(P.n, -INFINITY);
        for (int j : P.int_idx) {
            if (fr[j] || lb[j] != 0.0 || ub[j] != 1.0) continue;
            if (status[j] == 1 && d[j] > 1e-9) lurk_lo_[j] = std::max(lurk_lo_[j], z + d[j]);
            else if (status[j] == 2 && d[j] < -1e-9) lurk_hi_[j] = std::max(lurk_hi_[j], z - d[j]);
        }
    }
    double rins_inc_ = INFINITY;
    bool fj_jump_ran_ = false;
    bool sched_lp_ = false;   // the LPs run with sched_dual_perturb_mode
    // dense tableau rows (tableau_dense = 2): off after two unproductive rounds
    bool tab_dense_off_ = false;
    int tab_dense_bad_ = 0;
    bool skip_dense_tableau() const { return opt_.tableau_dense == 1 || (opt_.tableau_dense == 2 && tab_dense_off_); }
    long long root_lp_pivots_ = 0;   // the cold root LP's pivots (cut re-solves' cap)
    long long root_lp_work_ = -1;    // the root LP's work (-1: not solved)
    std::vector<double> hint0_, root_hint_;
    int path_start_row_ = 0;   // path_rotate: where the next root round's path separation starts   // the restart's parent LP point: original space, presolved
    long long rins_work_ = 0;        // RINS sub-MIPs' work so far
    CutPool pool_;                 // the root's and the tree's: a cut is added once
    // the root's cut rows that left its LP (aged out, or slack at its end),
    // for the tree's stash (root_cuts_to_tree); over the current model only
    std::vector<LpRow> root_left_;
    // restart_pseudocosts: the state handed in (P0_'s columns) and the one
    // this solver's tree left for its restart (P_'s columns)
    std::shared_ptr<const Pseudocosts::State> pc_init0_, pc_carry_;
    long long pc_cap() const { return opt_.sb_highs || opt_.sb_adaptive ? opt_.sb_highs_reliability : opt_.reliability; }
    std::vector<char> impint_;     // implied integers (separation)
    VarBounds vb_;
    TreeSearch* tree_ = nullptr;   // while the tree search runs: it owns the incumbent
    double tree_t0_ = 0.0;

    static Clock::duration dur(double s) {
        return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(std::min(s, 1e9)));
    }
    double elapsed() const { return std::chrono::duration<double>(Clock::now() - t0_).count(); }

    // ------------------------------------------------- work (work.hpp)
    WorkMeter meter_;
    double work_limit_ = 0.0;
    long long work() const { return meter_.units; }
    double work_frac() const { return (double)work() / std::max(1.0, work_limit_); }
    long long work_share(double share) const { return (long long)std::min(4e18, std::max(0.0, share) * work_limit_); }
    // a phase from now: share of the work limit; the wall safety net (that
    // share of the time, x work_wall_factor) and the hard stop
    // a sub-MIP's limits: work units, and the wall safety net within the time left
    void sub_limits(SolverOptions& so, long long work_units) const {
        so.work_rate = opt_.work_rate, so.work_wall_factor = opt_.work_wall_factor;
        so.work_limit = (double)std::max(1LL, work_units);
        const double left = std::chrono::duration<double>(deadline_ - Clock::now()).count();
        so.time_limit = std::max(0.05, std::min(left, opt_.work_wall_factor * so.work_limit / opt_.work_rate));
    }
    Budget phase(double share) const {
        const auto safety = Clock::now() + dur(opt_.work_wall_factor * std::max(0.0, share) * opt_.time_limit);
        return Budget(std::min(deadline_, safety), work() + work_share(share));
    }
    bool past_deadline() const { return Clock::now() >= deadline_; }
    void poll() {
        if (cb_.poll) cb_.poll();
    }

    void log(const std::string& msg, bool force = false) {
        if (!opt_.verbose || opt_.sub_mip || !cb_.log) return;
        const double t = elapsed();
        if (!force && t - last_log_ < opt_.log_interval) return;
        last_log_ = t;
        char buf[32];
        std::snprintf(buf, sizeof buf, "[%7.1fs] ", t);
        cb_.log(buf + msg);
    }
    static std::string summary(const MipModel& P) {
        long long nb = 0, ni = 0;
        for (int j = 0; j < P.n; ++j) ni += P.integer[j], nb += P.binary(j);
        char buf[256];
        std::snprintf(buf, sizeof buf, "%s: %d rows, %d columns (%lld binary, %lld general integer, %lld continuous), %d nonzeros",
                      P.name.empty() ? "problem" : P.name.c_str(), P.m, P.n, nb, ni - nb, (long long)P.n - ni, P.nnz());
        return buf;
    }

    // seconds and LP pivots under stats.time[key] / stats.pivots[key]
    struct Timed {
        MipSolver& s;
        const char* key;
        Clock::time_point t0;
        long long it0, w0;
        Timed(MipSolver& s_, const char* k)
            : s(s_), key(k), t0(Clock::now()), it0(s_.lp_ ? s_.lp_->iterations() : 0), w0(work_now()) {}
        ~Timed() {
            s.stats_.time[key] += std::chrono::duration<double>(Clock::now() - t0).count();
            s.stats_.ints[std::string("work.") + key] += work_now() - w0;   // per phase (nested phases count twice)
            if (s.lp_) s.stats_.pivots[key] += s.lp_->iterations() - it0;
        }
    };

    // (model.hpp ObjectiveRules: the same rules as the tree search's)
    ObjectiveRules rules() const { return ObjectiveRules{int_obj_, obj_step_, P_.offset, opt_.gap_abs, opt_.gap_rel}; }
    double round_bound(double v) const { return rules().round_bound(v); }
    double gap_tol() const { return rules().gap_tol(inc_obj_); }
    bool gap_closed(double bound) const { return rules().gap_closed(inc_obj_, bound); }
    double cutoff() const { return rules().cutoff(inc_obj_); }

    // ------------------------------------------------------- incumbents
    // MipSolver._try: rounded on the integers, clipped to the bounds, taken
    // when feasible and strictly better (the tree search's own while it runs)
    // A point feasible in the presolved model can violate the original by
    // more than feas_tol once postsolve expands it (substitutions scale the
    // error: sp150x300d's incumbent was 2.4e-6 off a row): checked there
    // y feasible in the original model (postsolved), or repaired there; obj
    // becomes the objective of the point that will be reported - a repaired
    // one re-solves the continuous columns and its objective differs from
    // y's, so pruning and the reported objective must use it (in P_'s
    // minimisation sense: P0_'s value less the offset presolve folded away)
    bool feasible_in_original(const std::vector<double>& y, double& obj) {
        std::vector<double> x0 = post_.expand(y);
        obj = P_.objective(y.data());
        // (tests: FEDMIP_FORCE_REPAIR sends every point through the repair)
        const bool force_repair = std::getenv("FEDMIP_FORCE_REPAIR") != nullptr;
        if (!force_repair && P0_.feasible(x0.data(), opt_.feas_tol, opt_.int_tol)) return true;
        ++stats_.ints["rejected_postsolve"];
        if (repair_in_original(y, x0)) {
            ++stats_.ints["repaired_postsolve"];
            obj = original_objective(x0);
            inc_key_ = y, inc_orig_ = std::move(x0);
            return true;
        }
        return false;
    }
    // an original-space point's objective in P_'s (minimisation) terms: P0_'s
    // objective is its own; presolve keeps values (P_.objective(y) ==
    // P0_.objective(expand(y)) for an exact postsolve), maximisation shared
    double original_objective(const std::vector<double>& x0) const { return P0_.objective(x0.data()); }
    // HiGHS's repair (HighsMipSolverData::transformNewIntegerFeasibleSolution):
    // y's integers fixed and the continuous columns re-solved, x0 becoming
    // the point the original takes. First over the presolved model, its LP
    // unscaled (fedlp's 1e-9 holds on the scaled rows: unscaled, long rows
    // keep ~1e-6, what refused the polished points), then, in the time left,
    // over the original model. supportcase7 with probing's implications: its
    // optimum came out 2-5e-6 off rows of 1.8 k-2.7 k terms with right-hand
    // side 0, 743 better points refused and the search ended 1e-3 short.
    bool repair_in_original(const std::vector<double>& y, std::vector<double>& x0) {
        if (!(opt_.repair_time_share > 0.0)) return false;
        const auto t0 = Clock::now();
        const long long w0 = work();
        auto left = [&] { return work_share(opt_.repair_time_share) - repair_work_ - (work() - w0); };
        auto fixed_lp = [&](const MipModel& M, const std::vector<double>& p, std::vector<double>& z) {
            MipModel F = M;
            for (int j = 0; j < F.n; ++j)
                if (F.integer[j]) F.lb[j] = F.ub[j] = std::min(std::max(std::nearbyint(p[j]), M.lb[j]), M.ub[j]);
            fedlp::Options lo = opt_.lp_options;
            lo.threads = 1, lo.scale = 0;
            LpRelaxation lp(F, lo, false);
            if (lp.solve(0, Budget(deadline_, work() + std::max(0LL, left()))) != LP_OPTIMAL) return false;
            lp.x(z);
            for (int j = 0; j < F.n; ++j)
                if (F.integer[j]) z[j] = F.lb[j];
            return true;
        };
        bool ok = false;
        std::vector<double> z;
        if (left() > 0 && fixed_lp(P_, y, z)) {
            std::vector<double> e = post_.expand(z);
            if (P0_.feasible(e.data(), opt_.feas_tol, opt_.int_tol)) x0 = std::move(e), ok = true;
        }
        if (!ok && left() > 0 && fixed_lp(P0_, x0, z) && P0_.feasible(z.data(), opt_.feas_tol, opt_.int_tol))
            x0 = std::move(z), ok = true;
        repair_seconds_ += std::chrono::duration<double>(Clock::now() - t0).count();
        repair_work_ += work() - w0;
        ++stats_.ints["repair_lps"];
        return ok;
    }
    void record_incumbent(const char* source) {
#ifdef FEDLP_PROFILE
        const long long nodes = tree_ ? tree_->stats().nodes : stats_.ints["nodes"];
        stats_.events.push_back({elapsed(), P_.reported(inc_obj_), NAN, nodes, -1, source});
#endif
    }
    bool try_solution(const std::vector<double>& x, const char* source) {
        if ((int)x.size() != P_.n) return false;
        if (tree_) return tree_->try_solution(x, source);
        std::vector<double> y(x);
        if (!P_.candidate(y, opt_.feas_tol, opt_.int_tol)) return false;
        if (!(P_.objective(y.data()) < inc_obj_ - 1e-9)) return false;
        double v;
        if (!feasible_in_original(y, v)) return false;
        if (!(v < inc_obj_ - 1e-9)) return false;   // (a repaired point's own objective)
        inc_obj_ = v, inc_ = std::move(y), have_inc_ = true, start_inc_ = false;
        if (opt_.alns && !opt_.sub_mip) alns_.add_solution(inc_);
        record_incumbent(source);
        ++stats_.heuristic_solutions[source];
        char buf[160];
        std::snprintf(buf, sizeof buf, "incumbent %.6g from %s", P_.reported(v), source);
        log(buf, true);
        rc_fix();
        return true;
    }

    // ------------------------------------------- reduced-cost fixing (root)
    // rc_fix over the lurking bounds, then the LP over the root domain it left,
    // repeated while it fixes more (at most 5 re-solves)
    // root_cut_propagation: the root's cuts join the propagator's rows (HiGHS
    // propagates its cut pool, HighsDomain::CutpoolPropagation) - the root
    // domain, reduced-cost fixing's propagation and the tree's nodes use them;
    // 2: only cuts no longer than the longest model row
    void add_cut_propagation(const std::vector<LpRow>& rows) {
        if (prop_max_len_ < 0) {
            prop_max_len_ = 0;
            for (int i = 0; i < P_.m; ++i) prop_max_len_ = std::max(prop_max_len_, P_.row_len(i));
        }
        std::vector<int> start{0}, col;
        std::vector<double> val, lo, hi;
        for (const LpRow& r : rows) {
            if (opt_.root_cut_propagation >= 2 && (int)r.cols.size() > prop_max_len_) continue;
            col.insert(col.end(), r.cols.begin(), r.cols.end());
            val.insert(val.end(), r.coef.begin(), r.coef.end());
            start.push_back((int)col.size());
            lo.push_back(r.lo), hi.push_back(r.hi);
        }
        if (lo.empty()) return;
        prop_->add_rows((int)lo.size(), start.data(), col.data(), val.data(), lo.data(), hi.data());
        stats_.ints["cuts_propagated"] += (long long)lo.size();
        prop_pending_ = true;
    }
    int prop_max_len_ = -1;
    bool prop_pending_ = false;
    // the root domain propagated over the new cut rows; true when it shrank
    bool propagate_root_cuts() {
        if (!prop_pending_) return false;
        prop_pending_ = false;
        prop_->reset(root_lb_.data(), root_ub_.data());
        if (!prop_->propagate_all(20)) {
            if (std::isfinite(inc_obj_)) rc_closed_ = true;
            return false;
        }
        bool changed = false;
        const std::vector<double>& l = prop_->lb();
        const std::vector<double>& u = prop_->ub();
        for (int j = 0; j < P_.n && !changed; ++j) changed = l[j] > root_lb_[j] || u[j] < root_ub_[j];
        if (!changed) return false;
        root_lb_ = l, root_ub_ = u;
        ++stats_.ints["root_cut_prop_tightened"];
        return true;
    }
    void rc_fix_into_lp() {
        if (propagate_root_cuts() && !rc_closed_ && !past_deadline()) {
            lp_->set_bounds(root_lb_, root_ub_);
            const int st = lp_->solve(0, deadline_);
            if (st == LP_INFEASIBLE && std::isfinite(inc_obj_)) rc_closed_ = true;
            if (st != LP_OPTIMAL) return;
            record_lurking();
        }
        if (!std::isfinite(inc_obj_) || lurk_lo_.empty()) return;
        auto nfixed = [&] {
            long long f = 0;
            for (int j : P_.int_idx) f += root_lb_[j] == root_ub_[j];
            return f;
        };
        for (int it = 0; it < 5; ++it) {
            const long long before = nfixed();
            rc_fix();
            if (rc_closed_ || nfixed() == before || past_deadline()) return;
            lp_->set_bounds(root_lb_, root_ub_);
            const int st = lp_->solve(0, deadline_);
            if (st == LP_INFEASIBLE) rc_closed_ = true;   // nothing beats the incumbent
            if (st != LP_OPTIMAL) return;
            ++stats_.ints["root_cut_rc_resolves"];
            record_lurking();
        }
    }
    void save_root_duals() {
        if (!opt_.rc_fixing) return;
        RootDuals rd;
        lp_->raw_reduced_costs(rd.d, rd.status);
        rd.lb = lp_->lbs(), rd.ub = lp_->ubs(), rd.z = lp_->objective();
        rd.free = lp_->free_cols();
        rd.lurk_lo = lurk_lo_, rd.lurk_hi = lurk_hi_;
        rc_ = std::move(rd), have_rc_ = true;
        fixed_before_rc_ = 0;
        for (int j : P_.int_idx) fixed_before_rc_ += root_lb_[j] == root_ub_[j];
        rc_fix();
    }
    // MipSolver._rc_fix (see search.hpp's rc_fix): the root domain shrinks
    void rc_fix() {
        if (!std::isfinite(inc_obj_) || (!have_rc_ && lurk_lo_.empty())) return;
        const double co = cutoff();
        const double gap = have_rc_ ? co - rc_.z : -1.0;
        const double tol = 1e-9;
        std::vector<double> lb = root_lb_, ub = root_ub_;
        long long count = 0;
        if (!lurk_lo_.empty())
            for (int j : P_.int_idx) {
                if (lb[j] == ub[j]) continue;
                const double eps = 1e-9 * (1.0 + std::fabs(co));
                if (co < lurk_lo_[j] - eps && ub[j] > 0.0) ub[j] = std::max(0.0, lb[j]), ++count;
                else if (co < lurk_hi_[j] - eps && lb[j] < 1.0) lb[j] = std::min(1.0, ub[j]), ++count;
            }
        for (int j = 0; j < P_.n && gap >= 0; ++j) {
            if (rc_.free[j]) continue;
            const double d = rc_.d[j];
            if (rc_.status[j] == 1 && d > tol && std::isfinite(rc_.lb[j])) {
                double nu = rc_.lb[j] + gap / d;
                if (P_.integer[j]) nu = std::floor(nu + 1e-9);
                if (nu < ub[j] - 1e-9) ub[j] = std::max(nu, lb[j]), ++count;
            } else if (rc_.status[j] == 2 && d < -tol && std::isfinite(rc_.ub[j])) {
                double nl = rc_.ub[j] - gap / (-d);
                if (P_.integer[j]) nl = std::ceil(nl - 1e-9);
                if (nl > lb[j] + 1e-9) lb[j] = std::min(nl, ub[j]), ++count;
            }
        }
        if (std::getenv("FEDMIP_HEUR_TRACE") && have_rc_) {
            int nlb = 0, nub = 0, nbas = 0;
            double dmax = 0;
            for (int j = 0; j < P_.n; ++j) {
                if (!P_.integer[j]) continue;
                nlb += rc_.status[j] == 1, nub += rc_.status[j] == 2, nbas += rc_.status[j] == 0;
                dmax = std::max(dmax, std::fabs(rc_.d[j]));
            }
            int nlurk = 0;
            for (size_t j = 0; j < lurk_lo_.size(); ++j) nlurk += std::isfinite(lurk_lo_[j]) || std::isfinite(lurk_hi_[j]);
            std::fprintf(stderr, "rc_fix: z %.6g cutoff %.6g gap %.3g fixed %lld; int at lb %d at ub %d basic %d, max |d| %.3g; lurking %d\n",
                         rc_.z, cutoff(), gap, count, nlb, nub, nbas, dmax, nlurk);
        }
        if (count == 0) return;
        prop_->reset(lb.data(), ub.data());
        const bool ok = prop_->propagate_all(20);
        stats_.ints["rc_fixed"] += count;
        if (!ok) {
            rc_closed_ = true;   // nothing beats the incumbent anywhere
            return;
        }
        root_lb_ = prop_->lb(), root_ub_ = prop_->ub();
        long long fixed = 0;
        for (int j = 0; j < P_.n; ++j) fixed += root_lb_[j] == root_ub_[j];
        stats_.ints["rc_fixed_cols"] = fixed;
    }

    double restart_frac() const {
        return (sched_ || opt_.sched_hint) ? opt_.sched_restart_min_fixed : opt_.restart_min_fixed;
    }
    bool restart_due() const {
        if (!(opt_.restart && opt_.rc_fixing) || !std::isfinite(inc_obj_)) return false;
        const long long n_int = (long long)P_.int_idx.size();
        if (n_int == 0 || work_frac() > 0.8 || elapsed() > 0.9 * opt_.time_limit) return false;
        long long fixed = 0;
        for (int j : P_.int_idx) fixed += root_lb_[j] == root_ub_[j];
        return fixed - fixed_before_rc_ >= restart_frac() * n_int;
    }

    // MipSolver._restart: the problem restricted to the root domain solved
    // again from presolve, with the incumbent's value as cutoff
    // An unbounded LP relaxation (or presolve's unbounded column) makes the
    // MIP unbounded only if it has a feasible point (rational data: a
    // feasible MIP with an unbounded relaxation is unbounded); without one it
    // is infeasible. The original model with a zero objective decides it:
    // a point - "unbounded" (that point returned); infeasible - "infeasible";
    // neither within the limits - "infeasible_or_unbounded". (A zero
    // objective cannot be unbounded: no recursion.)
    SolveResult unbounded_if_feasible() {
        MipModel F = P0_;
        std::fill(F.c.begin(), F.c.end(), 0.0);
        F.offset = 0.0;
        SolverOptions so = opt_;
        const double left = std::chrono::duration<double>(deadline_ - Clock::now()).count();
        so.time_limit = std::max(1.0, left);
        if (work_limit_ > 0) so.work_limit = std::max(0.05 * work_limit_, work_limit_ - (double)work());
        so.cutoff = INFINITY;
        so.verbose = false;
        log("unbounded relaxation: checking feasibility", true);
        MipSolver sub(F, so, cb_);
        SolveResult r = sub.solve();
#ifdef FEDLP_PROFILE
        for (const auto& [k, v] : r.stats.fedlp) stats_.fedlp[k] += v;
#endif
        stats_.ints["unbounded_check_nodes"] = r.nodes;
        SolveResult out = result(r.status == "infeasible" ? "infeasible" : r.have_x ? "unbounded" : "infeasible_or_unbounded", false,
                                 r.status == "infeasible" ? INFINITY : -INFINITY);
        if (r.have_x && r.status != "infeasible") {
            out.x = r.x, out.have_x = true;
            out.objective = out.bound = P0_.maximize ? INFINITY : -INFINITY;   // (unbounded along the relaxation's ray)
        }
        return out;
    }

    SolveResult do_restart(double root_obj) {
        root_left_.clear();   // (the old model's columns)
        MipModel Q = P_;
        Q.lb = root_lb_, Q.ub = root_ub_;
        int tail = cut_tail_;
        if (std::count(drop_tail_.begin(), drop_tail_.end(), 1) > 0 && (int)drop_tail_.size() == cut_tail_) {
            MipModel R = Q;
            R.m = 0, R.rstart.assign(1, 0), R.col.clear(), R.val.clear(), R.row_lo.clear(), R.row_hi.clear();
            for (int i = 0; i < Q.m; ++i) {
                const int k = i - (Q.m - cut_tail_);
                if (k >= 0 && drop_tail_[k]) { --tail; continue; }
                for (int e = Q.rstart[i]; e < Q.rstart[i + 1]; ++e) R.col.push_back(Q.col[e]), R.val.push_back(Q.val[e]);
                R.rstart.push_back((int)R.col.size());
                R.row_lo.push_back(Q.row_lo[i]), R.row_hi.push_back(Q.row_hi[i]);
                ++R.m;
            }
            R.drop_csc();
            R.finish();
            Q = std::move(R);
        }
        const bool sched_like = sched_ || opt_.sched_hint || sched_lp_;
        if (opt_.restart_keep_cuts && (sched_like || opt_.restart_keep_cuts_general || opt_.restart_cuts_lp) && !root_cut_rows_.empty()) {
            tail += (int)root_cut_rows_.size();
            for (const LpRow& r : root_cut_rows_) {
                for (size_t k = 0; k < r.cols.size(); ++k) Q.col.push_back(r.cols[k]), Q.val.push_back(r.coef[k]);
                Q.rstart.push_back((int)Q.col.size());
                Q.row_lo.push_back(r.lo), Q.row_hi.push_back(r.hi);
                ++Q.m;
            }
            Q.canonicalize();
            Q.finish();
        }
        long long nfix = 0;
        for (int j = 0; j < Q.n; ++j) nfix += Q.lb[j] == Q.ub[j];
        log("restart: " + std::to_string(nfix) + " of " + std::to_string(P_.n) + " columns fixed", true);
        SolverOptions so = opt_;
        const double left = std::chrono::duration<double>(deadline_ - Clock::now()).count();
        so.time_limit = std::max(1.0, left);
        so.work_limit = std::max(0.05 * work_limit_, work_limit_ - (double)work());
        so.restart = opt_.restart_depth + 1 < opt_.restart_max;
        so.restart_depth = opt_.restart_depth + 1;
        so.cutoff = inc_obj_;
        so.cut_rows_tail = tail;
        if (opt_.restart_cap_rounds && root_rounds_done_ > 0) {
            so.cut_rounds = std::min(so.cut_rounds, root_rounds_done_);
            so.cut_rounds_expensive = std::min(so.cut_rounds_expensive, root_rounds_done_);
        }
        so.rens_retry = opt_.rens_retry && !sched_;
        so.sched_hint = opt_.sched_hint || (bool)sched_;
        if (tab_dense_off_) so.tableau_dense = 1;   // dense tableau rows found unproductive stay off
        MipSolver sub(Q, so, cb_);
        if (have_inc_ && (int)inc_.size() == Q.n) sub.set_start(inc_);
        if (opt_.restart_pseudocosts) {
            // the tree's, or (a restart before any tree) what was handed in,
            // brought to P_'s columns - Q's
            if (pc_carry_ && pc_carry_->n() == Q.n) {
                sub.set_pseudocosts(pc_carry_);
            } else if (pc_init0_ && pc_init0_->n() == P0_.n && (int)post_.kept_cols.size() == P_.n) {
                Pseudocosts tmp(P_.n, 1);
                tmp.import_state(*pc_init0_, post_.kept_cols);
                sub.set_pseudocosts(std::make_shared<const Pseudocosts::State>(tmp.export_state(pc_cap())));
            }
        }
        if (opt_.restart_warm) {   // the LP point (cut-loop columns are Q's too; its rows are the root's and the kept cuts)
            std::vector<double> xh;
            lp_->x(xh);
            if ((int)xh.size() == Q.n) sub.set_root_hint(std::move(xh));
        }
        SolveResult r = sub.solve();
#ifdef FEDLP_PROFILE
        for (const auto& [k, v] : r.stats.fedlp) stats_.fedlp[k] += v;
#endif
#ifdef FEDLP_PROFILE
        // Restarts continue the main search. A heuristic sub-MIP, in
        // contrast, only supplies an incumbent when its solution is accepted.
        for (auto e : r.stats.events) {
            if (e.source == "start") continue;
            e.seconds += std::chrono::duration<double>(sub.t0_ - t0_).count();
            e.nodes += stats_.ints["nodes"];
            stats_.events.push_back(std::move(e));
        }
#endif
        auto rs = std::make_shared<SolveStats>();
        rs->ints["nodes"] = r.nodes;
        if (r.stats.reals.count("root_bound")) rs->reals["root_bound"] = r.stats.reals.at("root_bound");
        rs->ints["lp_iterations"] = r.stats.ints["lp_iterations"];
        rs->have_presolve = r.stats.have_presolve, rs->presolve = r.stats.presolve;
        rs->time = r.stats.time, rs->heuristic_solutions = r.stats.heuristic_solutions;
        rs->ints["columns"] = sub.presolved().n;
        rs->strs = r.stats.strs;
        for (const char* k : {"root_barrier_status", "root_barrier_iterations"})
            if (r.stats.ints.count(k)) rs->ints[k] = r.stats.ints.at(k);
        for (const char* k : {"root_barrier_seconds", "root_crossover_seconds"})
            if (r.stats.reals.count(k)) rs->reals[k] = r.stats.reals.at(k);
        stats_.restart = rs;
        stats_.ints["nodes"] += r.nodes;
        for (const char* k : {"pruned_nodes", "infeasible_nodes", "lp_cutoffs", "proofs", "proofs_rejected", "conflict_rows", "conflict_analyses", "conflict_failed", "conflict_global", "conflict_lits",
                              "strong_branches", "lp_failures", "rc_fixed", "sym_generators", "sym_perms", "sym_orbitopes",
                              "sym_orbitope_fixed", "sym_orbital_fixed", "sym_infeasible", "sym_rejected",
                              // the restarted search's counters (strong_iterations, dive_iterations were lost)
                              "strong_iterations", "dive_iterations", "degeneracy_checks", "degenerate_nodes",
                              "node_lps_cold", "perturb_switches", "time_branches", "tree_cuts", "tree_cut_calls",
                              "cuts_aged", "cuts_readded", "cuts_restored", "node_rc_fixed", "lp_failures", "queue_nodes", "sb_orbital_children", "sb_orbital_fixed", "sb_children_empty", "unresolved_leaves",
                              "sym_node_orbit_cols", "sym_orbit_nodes", "sym_orbits_gone", "sb_lp_infeasible", "sb_lp_cutoff",
                              "sb_calls", "sb_trials", "sb_trial_pivots", "sb_cross_learned", "sb_cross_bounded", "sb_cross_rejected",
                              "sb_winner_changes", "sb_dead_sides", "sb_trial_unfinished", "sb_budget_stops",
                              "sb_yield_n", "sb_withheld", "br_decisions", "br_sb", "br_pc_reliable", "br_pc_budget", "br_pc_degenerate",
                              "br_d0", "br_d1", "br_d2", "br_d3", "br_d4", "br_d5", "br_sb_d0", "br_sb_d1", "br_sb_d2", "br_sb_d3", "br_sb_d4", "br_sb_d5",
                              "sb_children", "sb_partial", "sb_node_bound", "sb_node_pruned", "sb_trial_points", "pc_inherited"})
            if (r.stats.ints.count(k)) stats_.ints[k] += r.stats.ints.at(k);
        for (const auto& [k, v] : r.stats.time) stats_.time[k] += v;
        for (const auto& [k, v] : r.stats.pivots) stats_.pivots[k] += v;
        for (const auto& [k, v] : r.stats.ints)
            if (k.rfind("work.", 0) == 0 || is_transition(k)) stats_.ints[k] += v;
            else if (k.rfind("restore_", 0) == 0) sub_restore_ints_[k] += v;
        for (const auto& [k, v] : r.stats.reals)
            if (is_transition(k) || k == "sb_yield_sum") stats_.reals[k] += v;
            else if (k.rfind("restore_", 0) == 0) sub_restore_reals_[k] += v;
        sub_lp_iterations_ += r.stats.ints["lp_iterations"];
        sub_lp_seconds_ += r.stats.reals.count("lp_seconds") ? r.stats.reals.at("lp_seconds") : 0.0;
        if (r.stats.ints.count("lp_work")) sub_lp_work_ += r.stats.ints.at("lp_work");
        if (r.have_x) try_solution(r.x, "restart");
        const double sub_bound = std::isfinite(r.bound) ? Q.reported(r.bound) : -INFINITY;
        // infeasible under the cutoff: the incumbent is proven. Optimal: the
        // restart closed the gap to its tolerance, and its own bound is the
        // one to report (TI_N100_M10_R0: 103114 with bound 103107, not a
        // proof of 103114; the optimum is 103109)
        if (r.status == "infeasible") return result("optimal", have_inc_, inc_obj_);
        if (r.status == "optimal") return result("optimal", have_inc_, std::min(inc_obj_, std::max(root_obj, sub_bound)));
        const double bound = std::max(root_obj, sub_bound);
        return result(r.status, have_inc_, std::min(bound, inc_obj_));
    }
    // the root's cut rows a restart takes (restart_keep_cuts). restart_cut_filter
    // 1: only those binding at the root LP point; 2: and none longer than the
    // longest model row (AF_N50_M2_R0's second restart: 4547-long fractional
    // cuts made its root LP take 90k iterations, 0.2 s -> 12.7 s)
    void collect_root_cut_rows() {
        root_cut_rows_.clear();
        const int r0 = lp_->rows() - lp_->cut_count();
        std::vector<char> slack(lp_->cut_count(), 0);
        if (opt_.restart_cut_filter >= 1)
            for (int r : lp_->slack_cut_rows()) if (r >= r0) slack[r - r0] = 1;
        int maxlen = 0;
        for (int i = 0; i < P_.m - cut_tail_; ++i) maxlen = std::max(maxlen, P_.rstart[i + 1] - P_.rstart[i]);
        for (int r = r0; r < lp_->rows(); ++r) {
            const LpRow& c = lp_->cut_row(r);
            if (slack[r - r0]) continue;
            if (opt_.restart_cut_filter >= 2 && (int)c.cols.size() > maxlen) continue;
            root_cut_rows_.push_back(c);
        }
        // the cut rows an earlier restart made model rows (P_'s last cut_tail_)
        drop_tail_.assign(cut_tail_, 0);
        if (opt_.restart_cut_filter >= 1)
            for (int k = 0; k < cut_tail_; ++k) {
                const int i = P_.m - cut_tail_ + k;
                drop_tail_[k] = lp_->row_basic(i) || (opt_.restart_cut_filter >= 2 && P_.row_len(i) > maxlen);
            }
    }
    std::vector<char> drop_tail_;
    long long sub_lp_iterations_ = 0, sub_lp_work_ = 0;
    double sub_lp_seconds_ = 0.0;
    std::vector<LpRow> root_cut_rows_;
    std::vector<LpRow> seed_cuts_;   // restart_cuts_lp: the parent's cuts, for the root LP
    int cut_tail_ = 0;   // P_'s last cut_tail_ rows are cut rows (cut_rows_tail)
    // Row i of M (original columns) over the presolved columns: kept columns
    // by their index, fixed ones as constants, substituted ones (x_j = cst +
    // coef'x) expanded. Valid for the presolved model since every presolved
    // point expands to a feasible original one (Postsolve::expand). false:
    // the row meets merged parallel columns (a nonlinear split) or expands
    // too far, or has nothing left.
    static bool map_cut(const Postsolve& post, int nr, const MipModel& M, int i, LpRow& out) {
        const int n0 = (int)post.fixed_value.size();
        std::vector<int> kept(n0, -1), def(n0, -1);
        std::vector<char> merged(n0, 0);
        for (int k = 0; k < nr; ++k) kept[post.kept_cols[k]] = k;
        for (int t = 0; t < (int)post.stack.size(); ++t) {
            const auto& sb = post.stack[t];
            if (sb.kind == 1) merged[sb.j] = 1, merged[sb.cols[0]] = 1;
            else def[sb.j] = t;
        }
        std::vector<double> dense(nr, 0.0);
        std::vector<int> touched;
        double cst = 0.0;
        std::vector<std::pair<int, double>> work;
        for (int e = M.rstart[i]; e < M.rstart[i + 1]; ++e) work.push_back({M.col[e], M.val[e]});
        long long steps = 0;
        while (!work.empty()) {
            if (++steps > 20000) return false;
            auto [c, a] = work.back();
            work.pop_back();
            if (merged[c]) return false;
            if (kept[c] >= 0) {
                const int k = kept[c];
                if (dense[k] == 0.0) touched.push_back(k);
                dense[k] += a;
                if (dense[k] == 0.0) dense[k] = 1e-300;   // (stays touched)
            } else if (def[c] >= 0) {
                const auto& sb = post.stack[def[c]];
                cst += a * sb.cst;
                for (size_t t = 0; t < sb.cols.size(); ++t) work.push_back({sb.cols[t], a * sb.coef[t]});
            } else {
                cst += a * post.fixed_value[c];
            }
        }
        std::sort(touched.begin(), touched.end());
        for (int k : touched)
            if (std::fabs(dense[k]) > 1e-12) out.cols.push_back(k), out.coef.push_back(dense[k]);
        if (out.cols.empty()) return false;
        out.lo = M.row_lo[i] - cst, out.hi = M.row_hi[i] - cst;
        return true;
    }
    // M without its last k rows (k > 0: a restart's cut rows)
    static MipModel without_tail(const MipModel& M, int k) {
        MipModel R = M;
        R.m = M.m - k;
        R.rstart.resize(R.m + 1), R.row_lo.resize(R.m), R.row_hi.resize(R.m);
        R.col.resize(R.rstart[R.m]), R.val.resize(R.rstart[R.m]);
        R.finish();
        return R;
    }   // the LP's cut rows after the root's rounds

    // ------------------------------------------------------ structures
    void detect_schedules() {
        const NetworkForm* N = lp_->network();
        // a restart's cut rows are not part of the shape (a cut sum x >= 1
        // reads as an assignment row): detection runs without them
        if (cut_tail_ > 0) {
            const MipModel S = without_tail(P_, cut_tail_);
            sched_ = detect_schedule(S, detect_interval_blocks(S).blocks);
        } else
            // (the LP's blocks; a small LP is not differenced: its own)
            sched_ = detect_schedule(P_, N ? N->blocks : (opt_.network_lp ? detect_interval_blocks(P_).blocks : std::vector<std::pair<int, int>>{}));
        sched_original_ = false;
        if (!sched_ && opt_.presolve) {
            // presolve can break the shape (a doubleton substitution merging
            // two arcs): detect on the original problem, map schedules back
            if (opt_.cut_rows_tail > 0) {
                const MipModel S = without_tail(P0_, opt_.cut_rows_tail);
                sched_ = detect_schedule(S, detect_interval_blocks(S).blocks);
            } else
                sched_ = detect_schedule(P0_, detect_interval_blocks(P0_).blocks);
            sched_original_ = (bool)sched_;
        }
        if (sched_)
            stats_.strs["schedule_structure"] = std::string(sched_.interval ? "IntervalStructure" : "FlowStructure") +
                                                (sched_original_ ? " (original)" : " (presolved)");
    }

    // MipSolver._schedule: list scheduling in the space the structure was found in
    // a proven lower bound (the root LP's, after cuts once known): list
    // scheduling stops improving at it (AF_N100_M2_R9 reached it at 4.1 s
    // and went on to 5.5 s)
    double sched_lb_ = -INFINITY;
    double sched_stop() const {
        if (!std::isfinite(sched_lb_)) return -INFINITY;
        return sched_lb_ + std::max(opt_.gap_abs, opt_.gap_rel * std::max(1.0, std::fabs(sched_lb_)));
    }
    bool schedule(const std::vector<double>* x, const Budget& deadline, bool improve, int max_evals, int n_orders,
                  std::vector<double>& out) {
        std::vector<double> xs;
        double v;
        if (sched_original_) {
            std::vector<double> x0;
            if (x) x0 = post_.expand(*x);
            auto orders = schedule_orders(sched_, x ? x0.data() : nullptr);
            if (n_orders > 0 && (int)orders.size() > n_orders) orders.resize(n_orders);
            if (!best_schedule(P0_, sched_, orders, deadline, improve, max_evals, xs, v, sched_stop())) return false;
            out = post_.restrict_(xs);
            return true;
        }
        auto orders = schedule_orders(sched_, x ? x->data() : nullptr);
        if (n_orders > 0 && (int)orders.size() > n_orders) orders.resize(n_orders);
        if (!best_schedule(P_, sched_, orders, deadline, improve, max_evals, xs, v, sched_stop())) return false;
        out = std::move(xs);
        return true;
    }

    // HiGHS's feasibility jump (fj_jump.hpp), once, from the incumbent or
    // the bounds: a task over copies of its inputs (it may run on a worker)
    struct FjOut {
        bool got = false;
        std::vector<double> y;
        double seconds = 0.0;
    };
    std::unique_ptr<Worker<FjOut>> start_fj_jump(unsigned long long seed) {
        fj_jump_ran_ = true;
        // a relative budget: the worker's meter starts at 0
        const Budget dl(phase(0.1).deadline, work_share(0.1));
        auto lb = std::make_shared<std::vector<double>>(root_lb_), ub = std::make_shared<std::vector<double>>(root_ub_);
        // (a restart's inherited incumbent is not the start: the parent's own
        // run had it; from the bounds comp07-2idx's restart finds the optimum)
        auto inc = have_inc_ && !start_inc_ ? std::make_shared<std::vector<double>>(inc_) : nullptr;
        const MipModel* Pp = &P_;   // not changed while the root LP solves
        const int restarts = std::max(1, opt_.fj_restarts);
        const double tol = opt_.feas_tol;
        auto task = [=]() {
            const MipModel& P = *Pp;
            FjOut out;
            const auto t0 = Clock::now();
            // restarts with new seeds while nothing feasible is found (one run
            // succeeds for 1-2 of 8 seeds on ns1116954, HiGHS's included)
            for (int t = 0; t < restarts && !out.got && !dl.over(); ++t) {
                out.got = fjump::run_feasibility_jump(P.m, P.n, P.rstart.data(), P.col.data(), P.val.data(), P.row_lo.data(),
                                                      P.row_hi.data(), lb->data(), ub->data(), P.integer.data(), P.c.data(),
                                                      inc ? inc->data() : nullptr, tol, dl, out.y, (int)seed + 7919 * t);
                if (out.got && !P.feasible(out.y.data(), 1e-6, 1e-6)) out.got = false;
                if (inc) break;   // from the incumbent: one run
            }
            out.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
            return out;
        };
        return std::make_unique<Worker<FjOut>>(task, opt_.threads >= 2);
    }
    void finish_fj_jump(FjOut r) {
        stats_.ints["fj_runs"] += 1;
        if (std::getenv("FEDMIP_HEUR_TRACE"))
            std::fprintf(stderr, "fj_jump found %d (%.2fs)\n", (int)r.got, r.seconds);
        if (r.got) try_solution(r.y, "feasibility_jump");
    }

    void feasibility_jump(const std::vector<double>* x0, unsigned long long seed, double obj_weight) {
        const MipModel& P = P_;
        if (opt_.fj_engine == 1) {
            if (fj_jump_ran_) return;
            finish_fj_jump(start_fj_jump(seed)->join());
            return;
        }
        const long long work = std::min(opt_.fj_work, 100LL * std::max(1, P.nnz()));
        FeasibilityJump fj(P.m, P.n, P.rstart.data(), P.col.data(), P.val.data(), P.row_lo.data(), P.row_hi.data(),
                           root_lb_.data(), root_ub_.data(), P.integer.data(), P.c.data());
        FJResult r = fj.run(x0 ? x0->data() : nullptr, work, seed, obj_weight);
        if (r.found && P.feasible(r.x.data(), 1e-6, 1e-6)) try_solution(r.x, "feasibility_jump");
    }

    // probe the fractional binaries not probed yet (fixing a side that is
    // empty), then HiGHS's implied-bound cuts at x
    std::vector<Cut> implied_bound_cuts(const std::vector<double>& x, const CutParams& par) {
        const MipModel& P = P_;
        std::vector<char> binary(P.n, 0);
        std::vector<int> frac;
        for (int j : P.int_idx) {
            binary[j] = root_lb_[j] == 0.0 && root_ub_[j] == 1.0;
            if (binary[j] && x[j] > opt_.int_tol && x[j] < 1.0 - opt_.int_tol) frac.push_back(j);
        }
        const double cap = opt_.impl_probe_work * (double)std::max<long long>(P.nnz(), 1000);
        bool fresh = false;
        std::vector<std::pair<int, double>> fix;
        std::vector<Implications::Impl> tight;   // bounds a column has whichever side a probe takes
        // probing under the incumbent's cutoff c'x <= U (HiGHS probes over its
        // global domain, which propagates the objective): a copy of the
        // propagator with the objective row
        std::unique_ptr<Propagator> objprop;
        Propagator* pp = prop_.get();
        // a cutoff much better than the one the last probes ran under: probe again
        // (hypothyroid-k1: every probe ran in round 1 under feasibility jump's 36;
        // HiGHS's ran under -2692, its rounding's, and closed the root at -2851)
        if (opt_.impl_probe_cutoff && std::isfinite(inc_obj_) && impl_reprobes_ < 3 &&
            (!std::isfinite(impl_cutoff_) ||
             impl_cutoff_ - inc_obj_ > 0.1 * std::max(1.0, std::fabs(inc_obj_ - lp_->objective())))) {
            if (impl_.probes() > 0) impl_.reprobe_all(), ++impl_reprobes_, ++stats_.ints["impl_reprobes"];
            impl_cutoff_ = inc_obj_;
        }
        if (opt_.impl_probe_cutoff && std::isfinite(inc_obj_)) {
            std::vector<int> start{0}, col;
            std::vector<double> val;
            for (int j = 0; j < P.n; ++j)
                if (P.c[j] != 0.0) col.push_back(j), val.push_back(P.c[j]);
            if (!col.empty()) {   // (one column: its bound, through the rows defining it)
                start.push_back((int)col.size());
                const double lo = -INFINITY, hi = cutoff() - P.offset;
                objprop = std::make_unique<Propagator>(*prop_);
                objprop->add_rows(1, start.data(), col.data(), val.data(), &lo, &hi);
                pp = objprop.get();
            }
        }
        for (int j : frac) {
            if (impl_.probed(j)) continue;
            if (impl_.work() > cap || past_deadline()) break;
            if (!fresh) pp->reset(root_lb_.data(), root_ub_.data()), fresh = true;
            const int r = impl_.probe(*pp, j, root_lb_.data(), root_ub_.data(), binary,
                                     cliques_.n() == P.n ? &cliques_ : nullptr, 1000,
                                     opt_.impl_probe_tighten ? &tight : nullptr);
            if (r == -1) {
                if (std::isfinite(inc_obj_)) rc_closed_ = true;
                return {};
            }
            if (r == 0 || r == 1) fix.push_back({j, (double)r});
        }
        stats_.ints["impl_probes"] = impl_.probes(), stats_.ints["implications"] = impl_.implications(); stats_.ints["impl_substitutions"] = impl_.substitutions();
        if (!fix.empty() || !tight.empty()) {
            std::vector<double> lb = root_lb_, ub = root_ub_;
            for (const auto& t : tight) {
                double l = t.lb, u = t.ub;
                if (P.integer[t.col]) l = std::ceil(l - 1e-9), u = std::floor(u + 1e-9);
                lb[t.col] = std::max(lb[t.col], l), ub[t.col] = std::min(ub[t.col], u);
                if (lb[t.col] > ub[t.col] + 1e-9) {
                    if (std::isfinite(inc_obj_)) rc_closed_ = true;
                    return {};
                }
            }
            stats_.ints["impl_probe_tightened"] += (long long)tight.size();
            for (auto [j, v] : fix) lb[j] = ub[j] = v;
            prop_->reset(lb.data(), ub.data());
            if (!prop_->propagate_all(20)) {
                if (std::isfinite(inc_obj_)) rc_closed_ = true;
                return {};
            }
            root_lb_ = prop_->lb(), root_ub_ = prop_->ub();
            lp_->set_bounds(root_lb_, root_ub_);
            stats_.ints["impl_probe_fixed"] += (long long)fix.size();
        }
        return impl_.separate(x.data(), frac, root_lb_.data(), root_ub_.data(), par);
    }

    double impl_cutoff_ = INFINITY;   // the incumbent the root's probes ran under
    int impl_reprobes_ = 0;
    // the share of rows that are flow conservation: equalities of +-1
    // entries with both signs (network / arc-flow structure)
    static double flow_fraction(const MipModel& P) {
        if (P.m == 0) return 0.0;
        long long flow = 0;
        for (int i = 0; i < P.m; ++i) {
            if (P.row_lo[i] != P.row_hi[i] || P.row_len(i) < 2) continue;
            bool unit = true, pos = false, neg = false;
            for (int e = P.rstart[i]; e < P.rstart[i + 1] && unit; ++e) {
                const double v = P.val[e];
                unit = std::fabs(std::fabs(v) - 1.0) < 1e-12;
                pos |= v > 0, neg |= v < 0;
            }
            flow += unit && pos && neg;
        }
        return (double)flow / P.m;
    }

    template <class Take>
    void take_cliques(Take& take, const std::vector<double>& x, const CutParams& par, long long odd_cycle_cap = 20000000) {
        if (opt_.clique_sep != 1) take(clique_cuts(cliques_, x.data(), root_lb_.data(), root_ub_.data(), par));
        if (opt_.clique_sep >= 1) take(clique_cuts_bk(cliques_, x.data(), root_lb_.data(), root_ub_.data(), par));
        if (opt_.odd_cycle_cuts) {
            Timed t(*this, "odd_cycle_cuts");
            long long w = 0;
            auto c = odd_cycle_cuts(cliques_, x.data(), root_lb_.data(), root_ub_.data(), par, w, odd_cycle_cap);
            add_work(w);
            stats_.ints["odd_cycle_generated"] += (long long)c.size();
            take(std::move(c));
        }
    }

    // MipSolver._build_cliques: from rows and probing; the cliques that are
    // not rows join the propagator
    // Arc-flow bin packing (arcflow.hpp): the column-generation bound (the
    // objective's, with the offset; -inf when the structure is absent), its
    // rounding and dives offered as incumbents, and the back arc's lower
    // bound raised to the bound's count
    double arcflow_root() {
        if (past_deadline()) return -INFINITY;
        // on the original model: presolve's substitutions (fixed flows into
        // row sides, the back arc's cost spread over the source's arcs) hide
        // the structure; points go down by restrict_
        const MipModel& P = P0_;
        ArcFlow F = detect_arcflow(P, P.lb.data(), P.ub.data());
        // cutting stock in Kantorovich's form: its patterns are the paths of
        // a knapsack arc-flow model (kantorovich.hpp), solved instead
        Kantorovich KF;
        if (!F.ok) {
            KF = detect_kantorovich(P);
            if (!KF.ok) return -INFINITY;
            F = detect_arcflow(KF.Q, KF.Q.lb.data(), KF.Q.ub.data());
            if (!F.ok) return -INFINITY;
            stats_.ints["kantorovich_bins"] = (long long)KF.ycol.size();
        }
        const MipModel& AP = KF.ok ? KF.Q : P;
        const Budget budget = phase(opt_.arcflow_time_share);
        ArcFlowSolver A(AP, F, AP.ub.data());
        const double lb = A.bound(phase(0.5 * opt_.arcflow_time_share));
        stats_.ints["arcflow_cg_iterations"] = A.iterations();
        if (!std::isfinite(lb)) return -INFINITY;
        const double zlb = std::ceil(lb / F.cb - 1e-6);
        const double bound = F.cb * zlb + P.offset;
        stats_.reals["arcflow_lp"] = lb + P.offset;
        double best = INFINITY;
        long long rejected = 0;
        auto offer = [&](const ArcFlowSolver::Solution& s) {
            if (!s.ok) return;
            std::vector<double> x0 = KF.ok ? kantorovich_point(P, KF, s.paths) : A.point(s);
            if (!x0.empty() && try_solution(post_.restrict_(x0), "arcflow")) best = std::min(best, s.bins);
            else ++rejected;
        };
        offer(A.first_heuristic());
        offer(A.round(A.patterns(), A.lambda(), A.duals()));
        int dives = 0;
        for (unsigned sd = 0; best > zlb && !budget.over(); ++sd, ++dives)
            offer(A.dive(budget, std::isfinite(best) ? best : 1e300, sd));
        stats_.ints["arcflow_dives"] = dives, stats_.ints["arcflow_dive_steps"] = A.dive_steps();
        stats_.ints["arcflow_rejected"] = rejected;
        // the back arc's lower bound, when presolve kept it as it was
        int jb = -1;
        for (size_t k = 0; k < post_.kept_cols.size() && !KF.ok; ++k)
            if (post_.kept_cols[k] == F.back) jb = (int)k;
        for (const auto& sb : post_.stack)
            if (sb.j == F.back || (!sb.cols.empty() && sb.cols[0] == F.back)) jb = -1;
        if (jb >= 0 && zlb > root_lb_[jb]) {
            root_lb_[jb] = std::min(zlb, root_ub_[jb]);
            prop_->reset(root_lb_.data(), root_ub_.data());
            if (prop_->propagate_all(20)) root_lb_ = prop_->lb(), root_ub_ = prop_->ub();
            lp_->set_bounds(root_lb_, root_ub_);
        }
        log("arc-flow: bound " + std::to_string(P.reported(bound)) + ", " + std::to_string(A.iterations()) +
                " pricing rounds, " + std::to_string(dives) + " dives",
            true);
        return bound;
    }

    // HiGHS's machine-scheduling separator: its cuts are kept for the root
    // rounds, its equal-binary cliques go to the table (when given)
    void init_machine_sched(CliqueTable* table) {
        if (ms_done_) return;
        ms_done_ = true;
        MachineSchedCuts ms = machine_sched_structure(P_, root_lb_.data(), root_ub_.data(), table);
        ms_cuts_ = std::move(ms.cuts);
        stats_.ints["machine_sched_jobs"] = ms.jobs, stats_.ints["machine_sched_equal_pairs"] = ms.equal_pairs;
    }
    bool ms_done_ = false;
    std::vector<Cut> ms_cuts_;

    void build_cliques() {
        const MipModel& P = P_;
        cliques_ = CliqueTable(P.n);
        const int nr = row_cliques(P, root_lb_.data(), root_ub_.data(), cliques_);
        int npb = 0;
        if (opt_.clique_probe_budget)
            npb = probe_cliques(P, *prop_, root_lb_.data(), root_ub_.data(), cliques_, opt_.clique_probe_budget, 2000,
                                phase(0.05));
        if (opt_.machine_sched) init_machine_sched(&cliques_);
        stats_.cliques["rows"] = nr, stats_.cliques["probing"] = npb, stats_.cliques["total"] = cliques_.size();
        if (opt_.clique_propagation) {
            ExtraRows R = clique_rows(cliques_);
            if (R.rows() > 0) {
                auto pool = prop_->conflict_pool();   // (the learned conflicts stay)
                prop_ = std::make_unique<Propagator>(P.m, P.n, P.rstart, P.col, P.val, P.row_lo, P.row_hi, P.integer);
                prop_->opt.feas_tol = opt_.feas_tol;
                prop_->set_conflict_pool(std::move(pool));
                prop_->add_rows(R.rows(), R.start.data(), R.col.data(), R.val.data(), R.lo.data(), R.hi.data());
                stats_.cliques["propagator_rows"] = R.rows();
                prop_->reset(root_lb_.data(), root_ub_.data());
                if (prop_->propagate_all(20)) root_lb_ = prop_->lb(), root_ub_ = prop_->ub();
            }
        }
    }

    // ---------------------------------------------------------- root LP
    // MipSolver._root_lp: the cold root LP by root_lp ("auto": the primal on
    // wide LPs, falling back to the dual when its phase 1 runs long)
    int root_lp() {
        const MipModel& P = P_;
        LpRelaxation& lp = *lp_;
#ifdef FEDLP_PROFILE
        LpRelaxation::FtranPhaseScope ftran_phase(lp, LpRelaxation::FtranPhase::root_lp);
#endif
        // a restart's root from its parent's LP point: the same LP but for the
        // fixed columns (TI_N100_M10_R0: 4.8 k pivots at the first root, 90-100 k
        // cold at the restart's)
        if (root_hint_.empty() && !hint0_.empty() && (int)hint0_.size() == P0_.n && (int)post_.kept_cols.size() == P.n) {
            root_hint_.resize(P.n);
            for (int k = 0; k < P.n; ++k) root_hint_[k] = hint0_[post_.kept_cols[k]];
        }
        if (!root_hint_.empty() && opt_.restart_warm && lp.start_from_point(P, root_hint_)) {
            const int st = lp.solve(0, deadline_);
            ++stats_.ints["root_lp_from_hint"];
            if (st == LP_OPTIMAL || st == LP_INFEASIBLE || st == LP_UNBOUNDED || past_deadline()) {
                stats_.strs["root_lp_algorithm"] = "hint";
                return st;
            }
        }
        std::string mode = opt_.root_lp;
        if (mode == "auto") mode = P.n >= opt_.root_primal_ratio * std::max(1, P.m) ? "primal" : "dual";
        stats_.strs["root_lp_algorithm"] = mode;
        auto cold = [&]() {
            if (lp.network()) lp.slack_basis();
            else lp.crash();
        };
        // Barrier first on wide LPs whose normal matrix has a cheap envelope
        // (ipm.hpp measures it and refuses otherwise): Kramer's arc-flow
        // roots, 17-120 s by the simplex, take 1.4-27 s. A converged barrier
        // whose crossover ran past its share goes on by the simplex from
        // the crossover's basis.
        // Only after the dual simplex has had a short probe (pivots and a
        // time share): where the dual finishes quickly the barrier lost
        // (miplib240_v11: neos-1354092 2.6 -> 19.9 s, neos-960392 1.1 ->
        // 14.4 s), where it does not the barrier won (qap10 60 -> 5 s,
        // AF_N100_M5_R0 72 -> 5.5 s, rail507 5.3 -> 1.6 s).
        const bool use_barrier = opt_.root_barrier == 1 || (opt_.root_barrier >= 2 && (bool)sched_) ||
                                 (opt_.root_barrier == 3 && flow_fraction(P) >= opt_.root_barrier_flow_share);
        bool selectable = !use_barrier, probed = false;   // probed: the dual's probe has run
        if (use_barrier && (opt_.root_barrier_network || !lp.network()) && P.n >= 2 * P.m && P.n >= 2000) {
            {
                const auto tp0 = Clock::now();
                cold();
                stats_.reals["root_cold_seconds"] = std::chrono::duration<double>(Clock::now() - tp0).count();
                const long long cap = (long long)(opt_.root_barrier_probe_pivots * lp.rows());
                const auto dlp = phase(opt_.root_barrier_probe_share);
                const int st0 = lp.solve(cap, dlp);
                stats_.reals["root_probe_seconds"] = std::chrono::duration<double>(Clock::now() - tp0).count();
                if (st0 == LP_OPTIMAL || st0 == LP_INFEASIBLE || st0 == LP_UNBOUNDED || past_deadline()) {
                    stats_.strs["root_lp_algorithm"] = "dual-probe";
                    return st0;
                }
            }
            // the share bounds the interior point; its crossover goes on to
            // the deadline: cut at the share (6 runs at once, AF_N100_M2_R4:
            // barrier 9.5 s, crossover 27 s) the face was left unsolved and
            // the simplex from its basis took 30-80 s more where the whole
            // crossover takes 15 s alone
            const auto dlb = phase(0.8 * opt_.root_barrier_time_share);
            // the interior point within the share's work (its iterations'
            // flops: refused when the share cannot pay for a converging run)
            const long long ipm_work = dlb.work_left();
            const auto tb0 = Clock::now();
            int st = lp.barrier(deadline_, dlb.deadline, ipm_work == LLONG_MAX || !opt_.root_barrier_work_cap ? 0 : ipm_work);
            stats_.reals["root_barrier_call_seconds"] = std::chrono::duration<double>(Clock::now() - tb0).count();
            stats_.ints["root_barrier_status"] = lp.barrier_status();
            stats_.ints["root_barrier_iterations"] = lp.barrier_iterations();
            stats_.reals["root_barrier_seconds"] = lp.barrier_seconds();
            stats_.reals["root_crossover_seconds"] = lp.crossover_seconds();
            stats_.reals["root_crossover_face_seconds"] = lp.solver_ref().crossover_face_seconds_;
            stats_.ints["root_crossover_face_pivots"] = lp.solver_ref().crossover_face_pivots_;
            stats_.ints["root_crossover_fixed"] = lp.solver_ref().crossover_fixed_;
            stats_.ints["root_crossover_pivots"] = lp.solver_ref().stats().iterations;
            // converged but its crossover ran past the share: the simplex
            // goes on from the crossover's basis (status 5, crossover
            // skipped: the probe's basis stands, and the paths below take it)
            if (st == LP_ITERATION_LIMIT && lp.barrier_status() == 0 && !past_deadline()) st = lp.solve(0, deadline_);
            if (st == LP_OPTIMAL || st == LP_INFEASIBLE || st == LP_UNBOUNDED || past_deadline()) {
                stats_.strs["root_lp_algorithm"] = "barrier";
                return st;
            }
            selectable = probed = lp.barrier_status() == 2;
        }
        // the race of root_select (options.def). warm: goes on from the
        // current basis. True when st is the root's answer
        bool started = false;   // cold() done
        auto select = [&](bool warm, int& st) {
            const auto done = [&]() { return st == LP_OPTIMAL || st == LP_INFEASIBLE || st == LP_UNBOUNDED || past_deadline(); };
            if (!opt_.root_select || opt_.sub_mip || (lp.network() && !opt_.root_barrier_network)) return false;
            const long long w0 = work();
            if (!warm) {
                if (lp.network()) cold(), started = true;
                if (opt_.root_select_probe_share > 0) {
                    st = lp.solve(0, phase(opt_.root_select_probe_share));
                    if (done()) return true;
                }
            }
            const double budget = opt_.root_select_max_share * work_limit_;
            const auto cap = phase(opt_.root_select_max_share);
            const auto te = Clock::now();
            lp.options().ipm_tall_direct = true;
            const auto [iter, analysis] = lp.barrier_estimate(cap.deadline, budget);
            stats_.reals["root_select_analysis_seconds"] = std::chrono::duration<double>(Clock::now() - te).count();
            stats_.reals["root_select_iter_work"] = iter;
            if (iter <= 0.0) return false;
            const double cost = analysis + opt_.root_select_iterations * iter;
            stats_.reals["root_select_cost"] = cost;
            const double more = opt_.root_select_ratio * cost - (double)(work() - w0);
            if (more > 0.0) {
                st = lp.solve(0, Budget(deadline_, work() + (long long)std::min(4e18, more)));
                if (done()) return true;
            }
            stats_.reals["root_select_dual_work"] = (double)(work() - w0);
            const auto tb = Clock::now();
            const auto b = phase(opt_.root_select_max_share);
            st = lp.barrier(deadline_, b.deadline, (long long)budget);
            stats_.reals["root_barrier_call_seconds"] = std::chrono::duration<double>(Clock::now() - tb).count();
            stats_.ints["root_barrier_status"] = lp.barrier_status();
            stats_.ints["root_barrier_iterations"] = lp.barrier_iterations();
            stats_.ints["root_barrier_tall"] = lp.barrier_tall();
            stats_.reals["root_barrier_seconds"] = lp.barrier_seconds();
            stats_.reals["root_crossover_seconds"] = lp.crossover_seconds();
            stats_.ints["root_crossover_pivots"] = lp.solver_ref().stats().iterations;
            if (st == LP_ITERATION_LIMIT && lp.barrier_status() == 0 && !past_deadline()) st = lp.solve(0, deadline_);
            if (!done()) return false;
            stats_.strs["root_lp_algorithm"] = "select-barrier";
            return true;
        };
        if (mode != "primal") {
            int st = LP_ITERATION_LIMIT;
            if (selectable && select(probed, st)) return st;
            if (lp.network() && !started && !(probed && opt_.root_select)) cold();
            return lp.solve(0, deadline_);
        }
        cold();
        // Race: the dual first, up to root_dual_first_cap x rows pivots, then
        // the primal policy from the slack basis. Which one wins is not
        // predictable from the shape (Kramer's arc-flow, 2.4 k rows, 100 k
        // columns: R4 2.8 s dual / 13.6 s primal, N100_M10_R9 0.22 / 6.3 s,
        // but R0 40 s dual / 5.5 s primal); the dual's budget bounds the
        // loss to about one primal phase where it loses.
        if (opt_.root_dual_first_cap > 0) {
            const long long cap = (long long)(opt_.root_dual_first_cap * lp.rows());
            // and within 3 % of the limit: TI_N100_M2_R0's dual pivots cost
            // enough that the budget alone left no time for an incumbent
            const auto dl = phase(opt_.root_dual_first_time_share);
            const int st = lp.solve(cap, dl);
            if (st == LP_OPTIMAL || st == LP_INFEASIBLE || st == LP_UNBOUNDED || past_deadline()) {
                stats_.strs["root_lp_algorithm"] = "dual-first";
                return st;
            }
            int s2 = st;
            if (selectable && select(true, s2)) return s2;
            cold();
        }
        fedlp::Options& o = lp.options();
        const bool sd = o.dual;
        const int spm = o.partial_min_cols;
        const long long sp1 = o.phase1_limit;
        double cap = lp.network() ? opt_.root_phase1_cap_network : opt_.root_phase1_cap;
        if (P.n >= opt_.root_wide_ratio * std::max(1, P.m)) cap = std::max(cap, opt_.root_phase1_cap_wide);
        o.dual = false, o.partial_min_cols = 2000, o.phase1_limit = (long long)(cap * lp.rows());
        // phase 1 also gets a time budget
        const auto dl1 = phase(opt_.root_phase1_time_share);
        int st = lp.solve(0, dl1);
        const fedlp::Stats& s1 = lp.solver().stats();
        bool in_phase1 = s1.phase1_iterations >= s1.iterations;
        if (st == LP_ITERATION_LIMIT && !past_deadline() && !in_phase1) {
            st = lp.solve(0, deadline_);   // in phase 2: the primal goes on from its feasible basis
            in_phase1 = false;
        }
        o.dual = sd, o.partial_min_cols = spm, o.phase1_limit = sp1;
        if (st == LP_ITERATION_LIMIT && !past_deadline()) {
            stats_.strs["root_lp_algorithm"] = "primal->dual";
            cold();
            st = lp.solve(0, deadline_);
        }
        return st;
    }

    // ------------------------------------------------------- root cuts
    // _CutProgress: a round counts as progress when the bound rose enough,
    // fewer integers are fractional, or the point moved on the integers
    struct CutProgress {
        double z0, z;
        int rounds = 0, best_frac;
        std::vector<int> ii;
        std::vector<double> x;
        const SolverOptions& o;
        CutProgress(double z0_, const std::vector<double>& x0, const MipModel& P, const SolverOptions& o_)
            : z0(z0_), z(z0_), ii(P.int_idx), o(o_) {
            for (int j : ii) x.push_back(x0[j]);
            best_frac = nfrac(x);
        }
        static int nfrac(const std::vector<double>& v) {
            int k = 0;
            for (double a : v) k += std::fabs(a - std::nearbyint(a)) > 1e-6;
            return k;
        }
        bool update(double znew, const std::vector<double>& xnew, std::string& why) {
            ++rounds;
            std::vector<double> xi;
            for (int j : ii) xi.push_back(xnew[j]);
            const double gain = znew - z, mean = std::max(znew - z0, 0.0) / rounds, noise = 1e-9 * (1 + std::fabs(znew));
            why.clear();
            auto add = [&](const char* s) { why += why.empty() ? s : std::string("+") + s; };
            if (gain > noise && gain >= o.cut_gain_share * mean) add("bound");
            const int nf = nfrac(xi);
            if (nf < (1 - o.cut_frac_drop) * best_frac) add("fractionality");
            best_frac = std::min(best_frac, nf);
            double moved = 0.0;
            for (size_t t = 0; t < xi.size(); ++t) moved += std::fabs(xi[t] - x[t]);
            if (moved >= o.cut_move * std::max(1, nf)) add("movement");
            z = znew, x.swap(xi);
            return !why.empty();
        }
    };

    bool has_fractional(const std::vector<double>& x) const {
        for (int j : P_.int_idx)
            if (std::fabs(x[j] - std::nearbyint(x[j])) > opt_.int_tol) return true;
        return false;
    }

    int root_rounds_done_ = 0;
    bool recut_now_ = false;
    int first_loop_rounds_ = 0;
    double first_loop_z0_ = 0.0;
    double root_cuts(double root_obj) {
        // the cut loop's warm re-solves under the tree's perturbation: the
        // root's mode 2 (HiGHS's initialiseCost) is for the cold root LP; on
        // a warm dual degenerate basis it flips many boxed columns at once and
        // the dual drifts (neos-3402294-bobin: the first round's 31 cuts never
        // re-solved, 0.07 s / 115 pivots in mode 0 - and they close the gap)
        if (opt_.cut_warm_perturb && !sched_lp_) lp_->options().dual_perturb_mode = opt_.lp_options.dual_perturb_mode;
        const MipModel& P = P_;
        LpRelaxation& lp = *lp_;
        const SolverOptions& o = opt_;
        CutParams par;
        par.gomory_min_frac = o.gomory_min_frac;
        CutPool& pool = pool_;
        pool.set_store(o.cut_pool_store, o.cut_pool_age_limit);
        pool.set_max_parallelism(o.cut_max_parallelism);
        int stall = 0;
        double best = root_obj;
        // the root LP's cost in seconds at the nominal work rate (deterministic)
        const double lp_secs = root_lp_work_ >= 0 ? (double)root_lp_work_ / o.work_rate : INFINITY;
        const bool cheap = lp_secs < o.cut_cheap_lp_seconds && P.nnz() < o.cut_cheap_max_nnz && !sched_;
        const int patience = cheap ? o.cut_stall_rounds_cheap : o.cut_stall_rounds;
        const int max_rounds = cheap ? o.cut_rounds : std::min(o.cut_rounds, o.cut_rounds_expensive);
        impint_ = implied_integers(P, 5, !o.implied_int_round, o.dual_implied);
        if (o.implied_int_round) {
            // implied integers with fractional bounds: rounded in (they take
            // integral values at every feasible point)
            long long nr = 0;
            for (int j = 0; j < P.n; ++j) {
                if (!impint_[j] || P.integer[j]) continue;
                const double l = std::isfinite(root_lb_[j]) ? std::ceil(root_lb_[j] - 1e-9) : root_lb_[j];
                const double u = std::isfinite(root_ub_[j]) ? std::floor(root_ub_[j] + 1e-9) : root_ub_[j];
                if (l > u) {   // no integral value: leave it as found (the LP or the tree sees the infeasibility)
                    impint_[j] = 0;
                    continue;
                }
                if (l != root_lb_[j] || u != root_ub_[j]) root_lb_[j] = l, root_ub_[j] = u, ++nr;
            }
            if (nr) {
                lp_->set_bounds(root_lb_, root_ub_);
                lp.solve(0, deadline_);
                stats_.ints["implied_int_rounded"] += nr;
            }
        }
        if (!seed_cuts_.empty()) {
            lp.add_rows(seed_cuts_);
            seed_cuts_.clear();
            lp.solve(0, deadline_);
            if (std::getenv("FEDMIP_RESTART_TRACE"))
                std::fprintf(stderr, "restart cuts in the root LP: %d rows, bound %.9g\n", lp.cut_count(), lp.objective());
        }
        std::vector<double> x;
        lp.x(x);
        CutProgress ctl(lp.objective(), x, P, o);
        // root_recut's loop continues the first one (HiGHS has one loop):
        // the progress test against the first LP's bound and the rounds so
        // far, and only the rounds left over
        int rounds_used = 0;
        if (recut_now_ && o.recut_continue && first_loop_rounds_ > 0) {
            ctl.z0 = std::min(ctl.z0, first_loop_z0_);
            ctl.rounds = first_loop_rounds_;
            rounds_used = first_loop_rounds_;
        }
        const auto t_cuts = Clock::now();
        const long long w_cuts = work();
        impl_ = Implications(P.n);
        const std::vector<char>& impint = impint_;
        long long nimp = 0;
        for (int j = 0; j < P.n; ++j) nimp += impint[j] && !P.integer[j];
        stats_.ints["implied_integers"] = nimp;
        if (o.cmir) vb_ = variable_bounds(P);
        VarBounds& vb = vb_;
        GomorySeparator gmi(P, par, impint);
        std::unique_ptr<StructuredCuts> structured;
        const int structured_start = o.path_cuts ? std::max(0, o.structured_cut_delay) : 0;
        // the loop's budget: cut_time_share of the work (the wall safety net:
        // work_wall_factor x that share of the time)
        // (a floor of the root LP's own work, so that puriri's first round's
        // re-solve could finish, lost hypothyroid-k1 and mzzv42z: 2026-12-04)
        const long long budget = work_share(o.cut_time_share);
        // cut_extend: past the budget or the round cap the loop goes on while
        // each round still raises the bound by 0.1 % of the rise so far
        // (HiGHS's root loop has no time share, only that stall test), up to
        // cut_extend times both. unitcal_7: stopped at round 17 of 50 cuts,
        // bound 1.9563e7 still rising; HiGHS 1.9601e7, ours with room 1.9597e7
        const double ext = o.cut_extend > 1.0 ? o.cut_extend : 1.0;
        const Budget sep_deadline(std::min(deadline_, t_cuts + dur(ext * o.work_wall_factor * o.cut_time_share * o.time_limit)),
                                  w_cuts + (long long)(ext * (double)budget));
        std::vector<double> round_obj{lp.objective()};
        auto progressing = [&]() {
            const size_t k = round_obj.size();
            if (k < 3) return false;
            const double total = round_obj[k - 1] - round_obj[0];
            if (!(total > 0)) return false;
            for (size_t t = k - 2; t < k; ++t)
                if (round_obj[t] - round_obj[t - 1] < 1e-3 * total) return false;
            return true;
        };
        long long last_round = 0;
        bool ctl_moving = false;   // the last round passed CutProgress (HiGHS's stall test)
        std::vector<double> y;
        std::vector<int> age;   // LP cut rows' ages (cut_age_limit)
        std::vector<Cut> aged;
        root_left_.clear();
        long long age_epochs = 0;
        for (int rnd = 0; rnd < (int)(ext * max_rounds) - rounds_used; ++rnd) {
            root_rounds_done_ = rnd + 1 + rounds_used;
            if (!recut_now_) first_loop_rounds_ = rnd + 1, first_loop_z0_ = ctl.z0;
            const long long used = work() - w_cuts;
            const bool trace_stop = std::getenv("FEDMIP_CUT_ORIGINS") != nullptr;
            if (work_frac() > 0.5 || sep_deadline.over() || elapsed() > 0.9 * o.time_limit) {
                if (trace_stop) std::fprintf(stderr, "round %d: stop, work %.3f deadline %d\n", rnd + 1, work_frac(), (int)sep_deadline.over());
                break;
            }
            if ((used + last_round > budget || rnd >= max_rounds) &&
                !(ext > 1.0 && (progressing() || (o.cut_extend_moving && ctl_moving)) && used + last_round <= (long long)(ext * (double)budget))) {
                if (trace_stop) std::fprintf(stderr, "round %d: stop, used %lld last %lld budget %lld\n", rnd + 1, used, last_round, budget);
                break;
            }
            poll();
            const long long w_round = work();
            lp.x(x);
            if (!has_fractional(x)) {
                try_solution(x, "root_lp");
                break;
            }
            if (simple_rounding(P, x, down_locks_, up_locks_, y)) try_solution(y, "rounding");
            std::vector<Cut> cuts;
            auto take = [&](std::vector<Cut>&& v) {
                for (Cut& c : v) cuts.push_back(std::move(c));
            };
            if (o.implied_bound_cuts) {
                Timed t(*this, "implied_bounds");
                take(implied_bound_cuts(x, par));
                if (rc_closed_) break;
            }
            for (const Cut& c : ms_cuts_)
                if (c.violation(x.data()) > 10.0 * o.feas_tol) cuts.push_back(c);
            if (rnd >= structured_start && rnd - structured_start < 5 &&
                (o.flow_cover_cuts || o.network_cuts || o.mixing_cuts)) {
                Timed t(*this, "structured_cuts");
                const Budget dl = phase(0.01).min(sep_deadline);
                if (!structured)
                    structured = std::make_unique<StructuredCuts>(P, o.flow_cover_cuts, o.network_cuts, o.mixing_cuts, dl);
                auto candidates = structured->separate(x.data(), par, dl);
                for (const Cut& c : candidates) ++stats_.ints[std::string(c.origin) + "_generated"];
                take(std::move(candidates));
            }
            if (o.gomory) take(gmi.separate(lp, x));
            if (o.tableau_cuts) {
                Timed t(*this, "tableau_cuts");
                int tried = 0;
                take(tableau_cuts(P, lp, x, root_lb_.data(), root_ub_.data(), o.cmir ? &vb : nullptr, impint,
                                  phase(0.03).min(sep_deadline), &tried, o.tableau_score, skip_dense_tableau(), o.tableau_slacks));
                stats_.ints["tableau_rows"] += tried;
            }
            if (o.covers) take(cover_cuts(P, x.data(), root_lb_.data(), root_ub_.data(), par));
            if (o.cliques && cliques_.size()) {
                Timed t(*this, "clique_cuts");
                take_cliques(take, x, par);
            }
            if (o.zerohalf) {
                Timed t(*this, "zerohalf");
                take(zerohalf_cuts(P.m, P.n, P.rstart.data(), P.col.data(), P.val.data(), P.row_lo.data(),
                                   P.row_hi.data(), impint.data(), x.data(), root_lb_.data(), root_ub_.data(), par,
                                   ZeroHalfOptions{}, phase(0.05).min(sep_deadline)));
            }
            if (o.cmir) {
                Timed t(*this, "cmir");
                take(cmir_cuts(P, x.data(), root_lb_.data(), root_ub_.data(), par, &vb, CmirOptions{},
                               phase(0.02).min(sep_deadline)));
            }
            if (o.path_cuts) {
                Timed t(*this, "path_cuts");
                // over the LP's rows, the cuts already in included (HiGHS's path
                // separator aggregates the LP relaxation's rows: cuts on cuts)
                const bool with_cuts = o.path_cut_rows && lp_->rows() > lp_->base_rows();
                const MipModel PC = with_cuts ? with_cut_rows(P, *lp_) : MipModel();
                PathCutOptions pco;
                if (o.path_rotate) pco.start_row = &path_start_row_;
                std::vector<Cut> pc = path_cuts(with_cuts ? PC : P, x.data(), root_lb_.data(), root_ub_.data(), o.cmir ? &vb : nullptr,
                                                pco,
                                                phase(0.03).min(sep_deadline));
                for (Cut& c : pc) {   // fedmip's form: scaled to a largest |coefficient| of 1
                    double amax = 0.0;
                    for (double a : c.coef) amax = std::max(amax, std::fabs(a));
                    if (!(amax > 0) || !std::isfinite(amax)) continue;
                    for (double& a : c.coef) a /= amax;
                    c.rhs /= amax;
                    cuts.push_back(std::move(c));
                }
            }
            std::vector<Cut> sel = o.root_cut_score_mode == 1 ? pool.select(cuts, x, o.cuts_per_round, root_lb_.data(), root_ub_.data())
                                                              : pool.select(cuts, x, o.cuts_per_round);
            if (std::getenv("FEDMIP_CUT_ORIGINS")) {
                std::fprintf(stderr, "round %d dropped: score %lld eff %lld seen %lld parallel %lld\n", rnd + 1,
                             pool.sel_trace_[0], pool.sel_trace_[1], pool.sel_trace_[2], pool.sel_trace_[3]);
                for (long long& v : pool.sel_trace_) v = 0;
                std::map<std::string, std::array<double, 4>> agg;   // generated, selected, total length, max efficacy
                for (const Cut& c : cuts) {
                    auto& a = agg[c.origin];
                    a[0] += 1, a[3] = std::max(a[3], c.efficacy(x.data()));
                }
                for (const Cut& c : sel) agg[c.origin][1] += 1, agg[c.origin][2] += (double)c.cols.size();
                std::fprintf(stderr, "round %d cuts:", rnd + 1);
                for (auto& [k, a] : agg)
                    std::fprintf(stderr, " %s %g/%g len %.0f eff %.3g;", k.c_str(), a[1], a[0], a[1] > 0 ? a[2] / a[1] : 0.0, a[3]);
                std::fprintf(stderr, "\n");
            }
            if (structured || o.odd_cycle_cuts)
                for (const Cut& c : sel)
                    if (!std::strcmp(c.origin, "flow_cover") || !std::strcmp(c.origin, "network") ||
                        !std::strcmp(c.origin, "mixing") || !std::strcmp(c.origin, "odd_cycle"))
                        ++stats_.ints[std::string(c.origin) + "_selected"];
            // aged-out cuts violated again come back (HiGHS separates its pool every round)
            if (!aged.empty()) {
                std::vector<Cut> keep;
                int back = 0;
                for (Cut& c : aged) {
                    if (back < o.cuts_per_round && c.efficacy(x.data()) >= par.min_efficacy) sel.push_back(std::move(c)), ++back;
                    else keep.push_back(std::move(c));
                }
                aged.swap(keep);
                stats_.ints["cuts_readded"] += back;
            }
            if (sel.empty()) {
                if (std::getenv("FEDMIP_CUT_ORIGINS")) std::fprintf(stderr, "round %d: no cut selected of %zu\n", rnd + 1, cuts.size());
                break;
            }
            std::vector<LpRow> rows;
            for (const Cut& c : sel) rows.push_back({c.cols, c.coef, c.rhs, INFINITY, c.rank});
            // the LP before this round, to come back to if its re-solve fails
            const LpState before = lp.state();
            const int first_new = lp.rows();
            lp.add_rows(rows);
            if (o.root_cut_propagation > 0) add_cut_propagation(rows);
            // A re-solve gets the loop's budget again at most (and never the
            // solve's deadline): one LP that stalls must not take the root's
            // whole limit (fiball, graphdraw-domain and ten others spent
            // 60 s of 60 in one cut-loop re-solve, the dual stalling and the
            // primal from the slack basis after it)
            const Budget lp_deadline = Budget(deadline_, work() + std::max(budget, (long long)o.work_rate))
                                           .min(phase(std::max(o.cut_time_share, 1.0 / std::max(1.0, o.time_limit))));
            const long long it0 = lp.iterations();
            const auto ts = Clock::now();
            // the warm re-solve within 3x the cold root LP's pivots (at least 5000);
            // past it, a crash basis and the rest of the budget cold: comp07-2idx's
            // first cut round stalled past 40 k warm pivots where the same LP takes
            // 4.6 k cold (1.3 s), so every round was reverted and the bound stayed 0
            const long long cap = o.cut_resolve_cold ? std::max(5000LL, 3 * root_lp_pivots_) : 0;
            int st = lp.solve(cap, lp_deadline);
            if (cap > 0 && st == LP_ITERATION_LIMIT && !lp_deadline.over()) {
                ++stats_.ints["cut_resolves_cold"];
                lp.invalidate_basis();
                st = lp.solve(0, lp_deadline);
            }
            if (const char* dump = std::getenv("FEDMIP_DUMP_CUTLP"); dump && st != LP_OPTIMAL && !o.sub_mip) {
                // the presolved model plus this LP's cut rows over the root domain, as MPS
                MipModel D = P;
                D.lb = root_lb_, D.ub = root_ub_;
                for (int r = lp.rows() - lp.cut_count(); r < lp.rows(); ++r) {
                    const LpRow& c = lp.cut_row(r);
                    for (size_t t = 0; t < c.cols.size(); ++t) D.col.push_back(c.cols[t]), D.val.push_back(c.coef[t]);
                    D.rstart.push_back((int)D.col.size());
                    D.row_lo.push_back(c.lo), D.row_hi.push_back(c.hi);
                    ++D.m;
                }
                D.canonicalize();
                D.finish();
                write_mps(D, dump);
            }
            if (std::getenv("FEDMIP_CUT_TRACE"))
                std::fprintf(stderr, "cut round %d: %zu cuts, LP status %d, %lld pivots (dual %lld), %.2fs, obj %.12g, cut rows %d\n", rnd + 1,
                             sel.size(), st, lp.iterations() - it0, lp.dual_iterations(),
                             std::chrono::duration<double>(Clock::now() - ts).count(), lp.objective(), lp.rows() - lp.base_rows());
            if (st != LP_OPTIMAL) {
                // this round's cuts out, the previous LP and basis back
                std::vector<int> fresh;
                for (int r = first_new; r < lp.rows(); ++r) fresh.push_back(r);
                lp.remove_rows(fresh);
                lp.set_state(before);
                lp.solve(0, deadline_);
                ++stats_.ints["cut_rounds_reverted"];
                break;
            }
            {
                // the round's bound gain by origin, each new cut's dual x its
                // violation at the old point: dense tableau rows stay while
                // they pay (supportcase6: all of round 1's gain, 64-97 % of
                // most later ones, solved at the root; AF_N50_M2_R4: ~0 %,
                // 10 s of its root)
                static const bool trace = std::getenv("FEDMIP_CUT_ORIGINS") != nullptr;
                const bool judge = o.tableau_cuts && o.tableau_dense == 2 && !tab_dense_off_;
                if (judge || trace) {
                    const std::vector<double> y = lp.row_duals();
                    std::map<std::string, double> g;
                    double tot = 0.0;
                    for (size_t k = 0; k < sel.size(); ++k) {
                        const int r = first_new + (int)k;
                        if (r >= (int)y.size()) break;
                        double a = 0.0;
                        for (size_t t = 0; t < sel[k].cols.size(); ++t) a += sel[k].coef[t] * x[sel[k].cols[t]];
                        const double c = std::fabs(y[r]) * std::max(0.0, sel[k].rhs - a);
                        g[sel[k].origin] += c, tot += c;
                    }
                    if (judge && tot > 0) {
                        tab_dense_bad_ = g["tableau_dense"] < 0.1 * tot ? tab_dense_bad_ + 1 : 0;
                        if (tab_dense_bad_ >= 2) tab_dense_off_ = true, stats_.ints["tableau_dense_off_round"] = rnd + 1;
                    }
                    if (trace) {
                        std::fprintf(stderr, "round %d gain-share:", rnd + 1);
                        for (auto& [k2, v2] : g) std::fprintf(stderr, " %s %.2f;", k2.c_str(), tot > 0 ? v2 / tot : 0.0);
                        std::fprintf(stderr, " (dual-weighted %.4g, obj %.10g)%s\n", tot, lp.objective(), tab_dense_off_ ? " dense off" : "");
                    }
                }
            }
            stats_.ints["cuts_added"] += (long long)sel.size();
            stats_.ints["cut_rounds"] = rnd + 1;
            last_round = work() - w_round;
            round_obj.push_back(lp.objective());
            record_lurking();
            // LP cut aging (HighsLpRelaxation::performAging): a cut whose slack
            // stayed basic for more than root_cut_age_limit rounds leaves the LP every
            // max(limit / 2, 2) rounds, kept aside to come back when violated.
            // mc11: 71 rounds and 6.6 k cuts in the LP took 26 s of LP, HiGHS's
            // 40 rounds 2.8 s
            if (o.root_cut_age_limit > 0) {
                const int m0 = lp.rows() - lp.cut_count();
                age.resize(lp.cut_count(), 0);
                std::vector<char> basic(lp.cut_count(), 0);
                for (int r : lp.slack_cut_rows()) basic[r - m0] = 1;
                for (size_t k = 0; k < age.size(); ++k) age[k] = basic[k] ? age[k] + 1 : 0;
                if (++age_epochs % std::max(o.root_cut_age_limit / 2, 2) == 0) {
                    std::vector<int> del, keep;
                    for (size_t k = 0; k < age.size(); ++k) {
                        if (age[k] > o.root_cut_age_limit) {
                            del.push_back(m0 + (int)k);
                            const LpRow& rw = lp.cut_row(m0 + (int)k);
                            if (std::isfinite(rw.lo) && !std::isfinite(rw.hi)) {
                                Cut c;
                                c.cols = rw.cols, c.coef = rw.coef, c.rhs = rw.lo, c.rank = rw.rank, c.origin = "aged";
                                aged.push_back(std::move(c));
                            }
                        } else {
                            keep.push_back(age[k]);
                        }
                    }
                    if (!del.empty()) {
                        lp.remove_rows(del);
                        age.swap(keep);
                        stats_.ints["cuts_aged"] += (long long)del.size();
                        if (lp.solve(0, deadline_) != LP_OPTIMAL) break;
                    }
                }
            }
            // HiGHS's separation round: with an incumbent, the lurking bounds
            // fix columns, the domain propagates, and the LP is re-solved over it
            // until nothing more is fixed (HighsSeparation::separationRound)
            if (o.root_cut_rc_fixing) rc_fix_into_lp();
            if (rc_closed_) break;
            const double obj = round_bound(lp.objective());
            lp.x(x);
            std::string why;
            const bool progress = ctl.update(lp.objective(), x, why);
            ctl_moving = progress;
            {
                char buf[200];
                std::snprintf(buf, sizeof buf, "cut round %d: %zu cuts, bound %.6g%s%s%s", rnd + 1, sel.size(),
                              P.reported(obj), progress ? "" : " (stall)", why.empty() ? "" : " ", why.c_str());
                log(buf, true);
            }
            if (!progress) {
                if (++stall >= patience) {
                    best = std::max(best, obj);
                    break;
                }
            } else {
                stall = 0;
            }
            best = std::max(best, obj);
            if (gap_closed(best)) break;
        }
        // slack cuts out (their logical basic): smaller node LPs
        if (lp.cut_count() > 0) {
            std::vector<int> slack = lp.slack_cut_rows();
            if (!slack.empty()) {
                if (o.root_cuts_to_tree)
                    for (int r : slack) root_left_.push_back(lp.cut_row(r));
                lp.remove_rows(slack);
                lp.solve(0, deadline_);
            }
        }
        if (o.root_cuts_to_tree)
            for (Cut& c : aged) root_left_.push_back({std::move(c.cols), std::move(c.coef), c.rhs, INFINITY, c.rank});
        return best;
    }

    // -------------------------------------------------- root heuristics
    void root_heuristics(double root_obj) {
        sched_lb_ = std::max(sched_lb_, root_obj);
        if (past_deadline()) return;
        const MipModel& P = P_;
        LpRelaxation& lp = *lp_;
        const SolverOptions& o = opt_;
        std::vector<double> x, y;
        lp.x(x);
        const auto end = phase(0.3);
        if (simple_rounding(P, x, down_locks_, up_locks_, y)) try_solution(y, "rounding");
        if (o.fj && !o.sub_mip && !sched_) {
            Timed t(*this, "feasibility_jump");
            feasibility_jump(&x, 1, have_inc_ ? 1.0 : 0.0);
        }
        if (sched_ && o.schedule_heuristic) {
            const double share = std::min(5.0 / std::max(1.0, o.time_limit), o.schedule_root_share);
            bool ok;
            {
                Timed t(*this, "list_schedule");
                ok = schedule(&x, phase(share).min(end), true, 3000, 0, y);
            }
            if (ok) try_solution(y, "list_schedule");
        }
        poll();
        {
            Timed t(*this, "fix_and_propagate");
            FixPropStats fs;
            HeurConflicts hc(*this);
            if (fix_and_propagate(P, *prop_, lp, x, root_lb_, root_ub_,
                                  phase(o.fp_time_share).min(end), y, &fs))
                try_solution(y, "fix_and_propagate");
            stats_.ints["fp_backjumps"] += fs.backjumps;
        }
        poll();
        DiveOptions dop;
        dop.max_depth = 400, dop.iteration_limit = 2000;
        // proof first (lpfirst's quick proof): on a schedule whose incumbent is
        // already within sched_proof_gap of the root bound, the dive and RENS
        // are skipped for the restart and the tree (AF_N50_M2_R4: 17 s of them
        // at a 0.9 % gap; without RENS it proves at 117 s, with it not in 120)
        // (not on a restart's inherited incumbent: the restart's dive found
        // AF_N100_M10_R0's near-optimal point, 5.7 s; skipped, 36 s)
        const bool proof_first = sched_ && o.sched_proof_gap > 0 && have_inc_ && !start_inc_ &&
                                 inc_obj_ - root_obj <= o.sched_proof_gap * std::max(1.0, std::fabs(inc_obj_));
        if (proof_first) ++stats_.ints["sched_proof_first"];
        if (!proof_first) {
            Timed t(*this, "root_dive");
            // within 5 % of the limit, as the nearest-rounding dive below
            // (with the root heuristics' 30 % it took 25 s of AF_N50_M2_R4's
            // 120 for one guided dive)
            if (root_dive(dop, phase(0.05).min(end), y)) try_solution(y, "dive");
        }
        if (!have_inc_) {
            Timed t(*this, "root_dive");
            dop.round_binaries_up = false;
            if (root_dive(dop, phase(0.05).min(end), y)) try_solution(y, "dive_nearest");
        }
        // HiGHS's rule: the pump only while no upper limit is known (a
        // restart's or a sub-MIP's cutoff is a known solution's value: the
        // pump, which looks for any point, found none better on
        // AF_N50_M5_R4's restart in 1.3 of its 3.8 s), and not in sub-MIPs
        if (!have_inc_ && !std::isfinite(inc_obj_) && !o.sub_mip) {
            Timed t(*this, "feasibility_pump");
            if (feasibility_pump(P, lp, x, root_lb_, root_ub_, end, prop_.get(), y)) try_solution(y, "feasibility_pump");
        }
        poll();
        // the sub-MIPs cannot improve an incumbent within the gap of the root bound
        // (TI_N100_M2_R9: an integral root LP, then 7.8 s of RENS sub-MIPs)
        if (gap_closed(root_obj)) return;
        root_bound_seen_ = root_obj;
        const bool rins_first = o.rins_before_rens && have_inc_;
        if (rins_first) rins(x, root_lb_, root_ub_);
        if (o.rens && (!o.sub_mip || (o.sub_heuristics && o.sub_depth < 16)) && !proof_first) {
            // rens_rounded: HiGHS's RENS - a target share of the open
            // integers fixed by rounding (least fractional first, each
            // propagated), lowered after a sub-MIP that found nothing
            // quickly; else every integral LP value fixed at once (that
            // fixing left drayage-25-23's sub-MIP infeasible at once)
            std::vector<double> nl, nu;
            // a share of the work left (at least a quarter of the limit's)
            const long long share_end = (long long)(o.rens_time_share * std::max(work_limit_ - (double)work(), 0.25 * work_limit_));
            const long long w_rens = work();
            double target = o.rens_rounded_target;
            // on a schedule with an incumbent (list scheduling's, or a restart's
            // cutoff) the lower targets found nothing (AF_N50_M5_R0: 9 s a root);
            // elsewhere they improve one (MIPLIB v17 without them: 5 vs 13 better)
            const bool retry = o.rens_rounded && o.rens_retry && !(sched_ && (have_inc_ || std::isfinite(o.cutoff)));
            // rens_dive: after the rounded attempts found nothing (their
            // sub-MIPs infeasible: timtab1), one more on HiGHS's LP-guided
            // neighbourhood. As the first choice it lost (MIPLIB v51: better
            // objective 34 vs 40, 4 instances without an incumbent).
            const int n_round = retry ? 3 : 1;
            const int n_att = n_round + (o.rens_dive && o.rens_rounded ? 1 : 0);
            for (int attempt = 0; attempt < n_att; ++attempt, target *= 0.6) {
                bool ok;
                if (attempt >= n_round) {
                    target = o.rens_rounded_target;
                    {
                        HeurConflicts hc(*this);
                        ok = rens_bounds_dive(P, *prop_, lp, x, root_lb_, root_ub_, nl, nu, target,
                                              Budget(deadline_, work() + share_end / 2).min(end));
                    }
                    prop_->reset(root_lb_.data(), root_ub_.data());
                } else if (o.rens_rounded) {
                    ok = rens_bounds_rounded(P, *prop_, x, root_lb_, root_ub_, nl, nu, target,
                                             Budget(deadline_, work() + share_end / 2));
                    prop_->reset(root_lb_.data(), root_ub_.data());
                } else
                    ok = rens_bounds(P, x, root_lb_, root_ub_, nl, nu);
                if (!ok) continue;
                const long long used = work() - w_rens;
                const long long budget = share_end - used;
                if (budget < (long long)(0.2 * o.work_rate)) break;
                SolverOptions so;
                sub_limits(so, budget);
                so.node_limit = o.rens_node_limit, so.sub_mip = true, so.verbose = false, so.rens = o.sub_heuristics;
                so.rins = o.rins && o.sub_heuristics;
                so.cut_rounds = 3, so.lp_options = o.lp_options;
                if (have_inc_) so.cutoff = inc_obj_;
                bool got;
                {
                    Timed t(*this, "rens");
                    got = sub_mip(nl, nu, so, y);
                }
                if (std::getenv("FEDMIP_HEUR_TRACE"))
                    std::fprintf(stderr, "rens%s target %.2f found %d (%lld work)\n", attempt >= n_round ? " dive" : "", target, (int)got,
                                 work() - w_rens - used);
                if (got) {
                    try_solution(y, "rens");
                    break;
                }
                // a sub-MIP that ran its budget out: fewer fixings would not be cheaper
                if (work() - w_rens - used > budget / 2) break;
            }
        }
        if (!rins_first) rins(x, root_lb_, root_ub_);
    }

    // heuristics.guided_dive from the root: the propagator reset to the root
    // domain; the LP's bounds follow at the first fixing (as in Python)
    bool root_dive(const DiveOptions& dop, const Budget& deadline, std::vector<double>& y) {
        prop_->reset(root_lb_.data(), root_ub_.data());
        HeurConflicts hc(*this);
        // (not guided by a restart's inherited incumbent: AF_N100_M10_R0's
        // restart dive found 103192 unguided, nothing guided by the parent's point)
        static const std::vector<double> none;
        return guided_dive(P_, *prop_, *lp_, start_inc_ ? none : inc_, dop, deadline, y);
    }
    // while alive, the root propagator's failures are analysed against the
    // root domain (the heuristics HiGHS analyses: rounding, dives,
    // fix-and-propagate; not probing, which fixes what fails itself)
    struct HeurConflicts {
        MipSolver& s;
        explicit HeurConflicts(MipSolver& m) : s(m) {
            if (s.prop_->conflict_pool()) s.prop_->set_conflict_globals(&s.root_lb_, &s.root_ub_);
        }
        ~HeurConflicts() { s.prop_->set_conflict_globals(nullptr, nullptr); }
    };

    // a sub-MIP over P with the bounds [lb, ub] (RENS, RINS): its solution
    // in P's columns
    bool sub_mip(const std::vector<double>& lb, const std::vector<double>& ub, const SolverOptions& so,
                 std::vector<double>& y, const Alns::Neighbourhood* extra = nullptr) {
        sub_finished_ = false;
        // a sub-MIP's presolve cannot stop midway (neos-3402454-bohle: 2.9 M
        // rows, a RENS started at the limit ran 7 s past it)
        if (past_deadline()) return false;
        MipModel Q = P_;
        Q.lb = lb, Q.ub = ub;
        // the LP's cut rows join the sub-MIP's model (HiGHS's RENS and RINS
        // solve heurlp.getLp(), the root LP with its cuts): without them its
        // bound starts below the parent's root bound and it cannot prune
        // (h80x6320d: RENS sub-MIPs at bound 6190-6210 against the root's
        // 6338, each at its node limit with nothing found)
        if (opt_.sub_mip_cuts && lp_ && lp_->cut_count() > 0) {
            const int r0 = lp_->rows() - lp_->cut_count();
            for (int r = r0; r < lp_->rows(); ++r) {
                const LpRow& c = lp_->cut_row(r);
                for (size_t k = 0; k < c.cols.size(); ++k) Q.col.push_back(c.cols[k]), Q.val.push_back(c.coef[k]);
                Q.rstart.push_back((int)Q.col.size());
                Q.row_lo.push_back(c.lo), Q.row_hi.push_back(c.hi);
                ++Q.m;
            }
            Q.drop_csc();
            Q.canonicalize();
            Q.finish();
        }
        if (extra && !extra->cols.empty()) {
            Q.col.insert(Q.col.end(), extra->cols.begin(), extra->cols.end());
            Q.val.insert(Q.val.end(), extra->coef.begin(), extra->coef.end());
            Q.rstart.push_back((int)Q.col.size());
            Q.row_lo.push_back(-INFINITY), Q.row_hi.push_back(extra->hi);
            ++Q.m;
            Q.drop_csc();
            Q.canonicalize();
            Q.finish();
        }
        if (const char* dump = std::getenv("FEDMIP_DUMP_SUB")) {   // debugging: the k-th sub-MIP (FEDMIP_DUMP_SUB_K)
            static thread_local int k = 0;
            const char* want = std::getenv("FEDMIP_DUMP_SUB_K");
            if (k++ == (want ? std::atoi(want) : 0)) write_mps(Q, dump);
        }
        SolverCallbacks scb;
        scb.poll = cb_.poll;
        SolverOptions sd = so;
        sd.sub_depth = opt_.sub_depth + 1;
        MipSolver sub(Q, sd, scb);
        SolveResult r = sub.solve();
        sub_finished_ = r.status == "optimal" || r.status == "infeasible";
#ifdef FEDLP_PROFILE
        for (const auto& [k, v] : r.stats.fedlp) stats_.fedlp[k] += v;
#endif
        if (std::getenv("FEDMIP_SUB_TRACE")) {
            std::fprintf(stderr, "sub-MIP %s obj %g bound %g nodes %lld presolved %d x %d lp_its %lld |", r.status.c_str(), r.objective,
                         r.bound, (long long)r.nodes, sub.presolved().m, sub.presolved().n, (long long)r.stats.ints["lp_iterations"]);
            for (auto& [k, v] : r.stats.time) if (v > 0.1) std::fprintf(stderr, " %s %.2f", k.c_str(), v);
            std::fprintf(stderr, "\n");
        }
        sub_lp_iterations_ += r.stats.ints["lp_iterations"];
        sub_lp_seconds_ += r.stats.reals.count("lp_seconds") ? r.stats.reals.at("lp_seconds") : 0.0;
        if (r.stats.ints.count("lp_work")) sub_lp_work_ += r.stats.ints.at("lp_work");
        if (!r.have_x) return false;
        y = std::move(r.x);
        return true;
    }

    bool sub_finished_ = false;   // the last sub_mip() was solved out

    // One neighbourhood of the adaptive search (Alns) in the tree, within
    // RINS's share. The root's one call stays RINS with its larger budget: at
    // an eighth of the share it ended in the presolve or the root LP on large
    // models (rail507, comp07-2idx, nursesched-medium-hint03).
    // Paced: the share is spent as the work limit is, so late solutions
    // find budget left; each sub-MIP takes at most an eighth of it.
    Alns alns_;
    void alns(const std::vector<double>& x) {
        const SolverOptions& o = opt_;
        if (!o.rins || o.sub_mip || !have_inc_ || past_deadline()) return;
        const long long total = work_share(o.rins_total_share);
        const long long budget = std::max(total / 8, (long long)(0.5 * o.work_rate));
        if (rins_work_ + budget > total) return;
        if (rins_work_ > (long long)((double)total * work_frac())) return;
        const std::vector<double> inc = tree_ ? tree_->incumbent() : inc_;
        const double z = tree_ ? tree_->incumbent_value() : inc_obj_;
        const long long w0 = work();
        Alns::Neighbourhood nb;
        if (!alns_.next(P_, x, inc, root_lb_, root_ub_, nb)) return;
        SolverOptions so;
        sub_limits(so, budget);
        so.node_limit = o.rins_node_limit, so.sub_mip = true, so.verbose = false;
        so.rens = o.sub_heuristics, so.rins = o.sub_heuristics, so.cut_rounds = 3, so.lp_options = o.lp_options;
        so.network_lp = o.network_lp, so.network_options = o.network_options;
        so.cutoff = z;
        std::vector<double> y;
        bool ok;
        {
            Timed t(*this, "alns");
            ok = sub_mip(nb.lb, nb.ub, so, y, &nb);
        }
        const bool finished = sub_finished_;
        const std::string name = Alns::name(nb.kind);
        ok = ok && try_solution(y, ("alns_" + name).c_str());
        const double now = tree_ ? tree_->incumbent_value() : inc_obj_;
        // the gap to the root bound (at least a rounding of the value: a zero gap)
        const double gap = std::max(z - root_bound_seen_, 1e-9 * (1.0 + std::fabs(z)));
        const long long used = work() - w0;
        rins_work_ += used;
        alns_.report(nb.kind, (double)used, (double)budget, ok ? std::max(1e-9, std::isfinite(gap) ? (z - now) / gap : 1.0) : 0.0, finished);
        ++stats_.ints["alns_calls"], ++stats_.ints["alns_" + name + "_calls"];
        stats_.ints["alns_" + name + "_found"] += ok, stats_.ints["alns_" + name + "_finished"] += finished;
        stats_.ints["alns_" + name + "_work"] += used;
        if (std::getenv("FEDMIP_HEUR_TRACE"))
            std::fprintf(stderr, "alns %s open %.3f radius %.0f finished %d: %.9g -> %.9g (%lld work)\n", name.c_str(),
                         alns_.arms()[nb.kind].open, alns_.arms()[nb.kind].radius, (int)finished, z, now, used);
    }
    double root_bound_seen_ = -INFINITY;   // the root LP's value (alns' reward scale)

    // MipSolver._rins: one RINS sub-MIP around the incumbent, within its budget
    void rins(const std::vector<double>& x, const std::vector<double>& lb, const std::vector<double>& ub) {
        const SolverOptions& o = opt_;
        if (o.alns && !o.sub_mip && tree_) return alns(x);
        if (!o.rins || (o.sub_mip && !(o.sub_heuristics && o.sub_depth < 16)) || !have_inc_) return;
        const long long left = work_share(o.rins_total_share) - rins_work_;
        if (left < (long long)(0.5 * o.work_rate)) return;
        std::vector<double> nl, nu, y;
        const std::vector<double> inc = tree_ ? tree_->incumbent() : inc_;
        if (!rins_bounds(P_, x, inc, lb, ub, nl, nu)) {
            if (!o.rins_fill) return;
            // (its own propagator: the tree's is mid-search here)
            Propagator fp(P_.m, P_.n, P_.rstart, P_.col, P_.val, P_.row_lo, P_.row_hi, P_.integer);
            fp.opt.feas_tol = o.feas_tol;
            if (!rins_fill_bounds(P_, fp, x, inc, lb, ub, 0.25, 0.5, nl, nu)) return;
            ++stats_.ints["rins_filled"];
        }
        rins_inc_ = tree_ ? tree_->incumbent_value() : inc_obj_;
        // a quarter of the work left (at least a tenth of the limit's)
        const long long budget = std::min(left, (long long)(0.25 * std::max(work_limit_ - (double)work(), 0.1 * work_limit_)));
        SolverOptions so;
        sub_limits(so, std::max(budget, (long long)(0.5 * o.work_rate)));
        so.node_limit = o.rins_node_limit, so.sub_mip = true;
        if (o.rins_cutoff) so.cutoff = rins_inc_;
        so.verbose = false, so.rens = o.sub_heuristics, so.rins = o.sub_heuristics, so.cut_rounds = 3, so.lp_options = o.lp_options;
        so.network_lp = o.network_lp, so.network_options = o.network_options;
        bool ok;
        {
            Timed t(*this, "rins");
            const long long w0 = work();
            ok = sub_mip(nl, nu, so, y);
            rins_work_ += work() - w0;
        }
        ++stats_.ints["rins_calls"];
        if (ok) try_solution(y, "rins");
    }

    // RENS in the tree while there is no incumbent: around a node dive's
    // deepest LP point x, over the domain [lb, ub] it was solved in
    // (branchings, the dive's fixings and their propagation), the open
    // integers rounded towards rens_rounded_target as at the root. HiGHS
    // runs RENS at its dives' ends until it has an incumbent; here the
    // first comes at tree_rens_start nodes, the gap doubles after each
    // sub-MIP without a solution, all within tree_rens_share of the limit.
    long long tree_rens_next_ = -1, tree_rens_gap_ = 0, tree_rens_work_ = 0;
    void tree_rens(long long nodes, const std::vector<double>& x, const std::vector<double>& lb, const std::vector<double>& ub) {
        const SolverOptions& o = opt_;
        if (!o.tree_rens || have_inc_ || std::isfinite(inc_obj_) || o.sub_mip || past_deadline()) return;
        if (tree_rens_next_ < 0) tree_rens_next_ = o.tree_rens_start, tree_rens_gap_ = std::max(1LL, o.tree_rens_start);
        if (nodes < tree_rens_next_) return;
        const long long left = work_share(o.tree_rens_share) - tree_rens_work_;
        if (left < (long long)(0.25 * o.work_rate)) return;
        tree_rens_next_ = nodes + tree_rens_gap_;
        tree_rens_gap_ *= 2;
        const long long w0 = work();
        // a quarter of the work left (at least a twentieth of the limit's), within the share
        const long long budget = std::min(left, (long long)(0.25 * std::max(work_limit_ - (double)work(), 0.2 * work_limit_)));
        std::vector<double> nl, nu, y;
        bool ok = false;
        // the neighbourhoods, tightest first (as the root's RENS retries):
        // the rounded fixings at falling targets, then the LP point's
        // [floor, ceil] box (HiGHS's RENS; the point is LP-feasible in it),
        // which contains them. The next is tried only after one that failed
        // cheaply (at the dive's dead end the 0.6 rounding was infeasible in
        // presolve on krka and csched007).
        double target = o.rens_rounded_target;
        for (int attempt = 0; attempt < 3 && !ok; ++attempt) {
            const long long wa = work();
            bool nb;
            if (attempt < 2) {
                // (its own propagator: the tree's is mid-search here)
                Propagator fp(P_.m, P_.n, P_.rstart, P_.col, P_.val, P_.row_lo, P_.row_hi, P_.integer);
                fp.opt.feas_tol = o.feas_tol;
                nb = rens_bounds_rounded(P_, fp, x, lb, ub, nl, nu, target, Budget(deadline_, wa + budget / 8));
                target *= 0.6;
            } else {
                nb = rens_bounds(P_, x, lb, ub, nl, nu);
            }
            if (!nb) continue;
            const long long sub_budget = budget - (work() - w0);
            if (sub_budget < (long long)(0.2 * o.work_rate)) break;
            SolverOptions so;
            sub_limits(so, sub_budget);
            so.node_limit = o.rens_node_limit, so.sub_mip = true, so.verbose = false;
            so.rens = o.sub_heuristics, so.rins = o.rins && o.sub_heuristics;
            so.cut_rounds = 3, so.lp_options = o.lp_options;
            so.network_lp = o.network_lp, so.network_options = o.network_options;
            {
                Timed t(*this, "tree_rens");
                ok = sub_mip(nl, nu, so, y);
            }
            ++stats_.ints["tree_rens_subs"];
            if (work() - wa > sub_budget / 4) break;   // not cheap: a looser one would cost more
        }
        ++stats_.ints["tree_rens_calls"];
        tree_rens_work_ += work() - w0;
        if (std::getenv("FEDMIP_HEUR_TRACE"))
            std::fprintf(stderr, "tree rens at node %lld found %d (%lld work)\n", nodes, (int)ok, work() - w0);
        if (ok) {
            ++stats_.ints["tree_rens_found"];
            try_solution(y, "tree_rens");
        }
    }

    // ------------------------------------------------------ the tree
    // MipSolver._time_branch_setup: the interval structure's jobs when
    // start-time branching partitions every optimum - job columns of
    // nonnegative cost whose other rows are <= rows with nonnegative
    // coefficients (a second start can always be dropped)
    bool time_branch_setup(TimeBranching& tb) const {
        if (!sched_.interval || sched_original_) return false;
        const IntervalStructure& S = *sched_.interval;
        const MipModel& P = P_;
        const Csc& C = P.csc();
        std::vector<char> jobrow(P.m, 0), touched(P.m, 0);
        std::vector<int> cnt(P.m, 0);
        for (const auto& cj : S.job_cols) {
            for (int j : cj) {
                if (P.c[j] < 0) return false;
                for (int e = C.start[j]; e < C.start[j + 1]; ++e) ++cnt[C.row[e]], touched[C.row[e]] = 1;
            }
            // the assignment row: the one holding all of the job's columns
            for (int j : cj)
                for (int e = C.start[j]; e < C.start[j + 1]; ++e) {
                    const int r = C.row[e];
                    if (cnt[r] == (int)cj.size()) jobrow[r] = 1;
                }
            for (int j : cj)
                for (int e = C.start[j]; e < C.start[j + 1]; ++e) cnt[C.row[e]] = 0;
        }
        for (int r = 0; r < P.m; ++r)
            if (touched[r] && !jobrow[r] && std::isfinite(P.row_lo[r])) return false;
        for (const auto& cj : S.job_cols)
            for (int j : cj)
                for (int e = C.start[j]; e < C.start[j + 1]; ++e)
                    if (!jobrow[C.row[e]] && C.val[e] < 0) return false;
        tb.job_start.assign(1, 0), tb.job_cols.clear();
        for (const auto& cj : S.job_cols) {
            tb.job_cols.insert(tb.job_cols.end(), cj.begin(), cj.end());
            tb.job_start.push_back((int)tb.job_cols.size());
        }
        tb.start.assign(P.n, 0.0);
        for (int j = 0; j < P.n; ++j) tb.start[j] = S.start[j];
        return true;
    }

    SearchOptions search_options() const {
        const SolverOptions& o = opt_;
        SearchOptions so;
        // the shared options as they are (options.def BOTH), then the search's own
#define FEDMIP_OPTION(scope, T, f, def) FEDMIP_IF_BOTH_##scope(so.f = o.f;)
#include "options.def"
#undef FEDMIP_OPTION
        so.elapsed0 = elapsed();
        so.work_limit = work_limit_;
        so.stop_at_work_limit = (o.sub_mip && o.sub_work_stop) || o.work_stop;
        so.node_cold_cap = o.node_lp_cold ? std::max(5000LL, 3 * root_lp_pivots_) : 0;
        so.int_obj = int_obj_, so.obj_step = obj_step_;
        so.rins_frequency = (o.rins && !o.sub_mip) ? o.rins_frequency : 0;
        so.schedule_frequency = (sched_ && o.schedule_heuristic) ? o.schedule_frequency : 0;
        if (o.node_perturb_switch > 0 && !sched_lp_ && o.lp_options.dual_perturb_mode != 2)
            so.perturb_switch_its = std::max<long long>(2000, (long long)(o.node_perturb_switch * root_lp_pivots_));
        // fault injection for tests: FEDMIP_INJECT_LP_FAIL = "every:K" or
        // "nodes:a,b,..." (the main search only, not sub-MIPs), restricted to
        // restart depth d by FEDMIP_INJECT_LP_FAIL_DEPTH = d (-1: any restarted search)
        if (const char* spec = std::getenv("FEDMIP_INJECT_LP_FAIL"); spec && !o.sub_mip) {
            const char* dspec = std::getenv("FEDMIP_INJECT_LP_FAIL_DEPTH");
            const int dwant = dspec ? std::atoi(dspec) : 0;
            if (!dspec || dwant == o.restart_depth || (dwant < 0 && o.restart_depth >= 1)) {
                const std::string sp(spec);
                if (sp.rfind("every:", 0) == 0) so.inject_lp_fail_every = std::max(1LL, std::atoll(sp.c_str() + 6));
                else if (sp.rfind("nodes:", 0) == 0) {
                    const char* c = sp.c_str() + 6;
                    while (*c) {
                        char* e = nullptr;
                        const long long v = std::strtoll(c, &e, 10);
                        if (e == c) break;
                        so.inject_lp_fail_nodes.push_back(v);
                        c = *e == ',' ? e + 1 : e;
                    }
                }
            }
        }
        so.restart_min_fixed = restart_frac(), so.restart_tree_nodes = (sched_ || o.sched_hint) ? o.sched_restart_tree_nodes : o.restart_tree_nodes;
        so.verbose = o.verbose && !o.sub_mip;
        so.iterations0 = lp_->iterations();
        so.user_frequency = cb_.user_heuristic ? o.callback_frequency : 0;
        so.tree_cut_max_depth = o.tree_cut_max_depth;
        // (gating it on the share of the gap the root's cuts closed failed:
        // after a restart the kept cuts are in the root LP, and against an
        // early incumbent the share is tiny where it helps - 2026-12-04)
        // ... nor on schedules (A/B treeq2: MIPLIB +3 solved and 11 of 12
        // changed objectives better, Kramer -1 and 9 of 11 worse: their node
        // LPs cost hundreds of pivots and the root's cuts close little there)
        const bool sched_struct = (bool)sched_ || o.sched_hint;
        const bool queue = o.tree_cut_queue && !o.sub_mip && (o.tree_cut_queue_sched || !sched_struct);
        so.tree_cut_queue = queue;
        so.tree_cut_max_rows = queue ? std::min(o.tree_cut_max_rows, o.tree_cut_queue_rows) : o.tree_cut_max_rows;
        so.cut_age_limit = queue && o.cut_age_limit <= 0 ? 10 : o.cut_age_limit;
        if (queue) so.tree_cut_max_depth = std::max(so.tree_cut_max_depth, 1 << 20);   // every depth (HiGHS)
        // not on schedule structure: the extra fixings changed AF_N50_M2_R4's
        // tree for the worse (754 -> 1295 nodes, 47 -> 77 s; kh22 lost it)
        so.degenerate_duals = o.degenerate_duals && !sched_struct;
        return so;
    }

    // the cuts in the tree: separators valid for the root domain, through the pool
    std::vector<LpRow> separate_in_tree(const std::vector<double>& x) {
        const MipModel& P = P_;
        const SolverOptions& o = opt_;
        CutParams par;
        std::vector<Cut> cuts;
        auto take = [&](std::vector<Cut>&& v) {
            for (Cut& c : v) cuts.push_back(std::move(c));
        };
        const Budget dl = phase(0.01);
        // HiGHS's tableau separator at nodes too (its main source there): the
        // node LP's tableau rows, over the root domain (globally valid)
        if (o.tableau_cuts && o.tree_tableau_cuts && lp_) {
            Timed t(*this, "tableau_cuts");
            int tried = 0;
            const size_t c0 = cuts.size();
            take(tableau_cuts(P, *lp_, x, root_lb_.data(), root_ub_.data(), o.cmir ? &vb_ : nullptr, impint_, dl, &tried, o.tableau_score, skip_dense_tableau(), o.tableau_slacks));
            if (std::getenv("FEDMIP_TREE_SEP_TRACE"))
                std::fprintf(stderr, "tree tableau: tried %d got %zu (impint %zu, net %d, dl over %d)\n", tried, cuts.size() - c0,
                             impint_.size(), (int)(lp_->network() != nullptr), (int)dl.over());
        }
        if (o.covers) take(cover_cuts(P, x.data(), root_lb_.data(), root_ub_.data(), par));
        if (o.cliques && cliques_.size()) take_cliques(take, x, par, 2000000);
        if (o.zerohalf && !impint_.empty())
            take(zerohalf_cuts(P.m, P.n, P.rstart.data(), P.col.data(), P.val.data(), P.row_lo.data(), P.row_hi.data(),
                               impint_.data(), x.data(), root_lb_.data(), root_ub_.data(), par, ZeroHalfOptions{}, dl));
        if (o.cmir) take(cmir_cuts(P, x.data(), root_lb_.data(), root_ub_.data(), par, &vb_, CmirOptions{}, dl));
        if (o.path_cuts) {   // over the root domain: globally valid
            std::vector<Cut> pc = path_cuts(P, x.data(), root_lb_.data(), root_ub_.data(), o.cmir ? &vb_ : nullptr,
                                            PathCutOptions{}, dl);
            for (Cut& c : pc) {
                double amax = 0.0;
                for (double a : c.coef) amax = std::max(amax, std::fabs(a));
                if (!(amax > 0) || !std::isfinite(amax)) continue;
                for (double& a : c.coef) a /= amax;
                c.rhs /= amax;
                cuts.push_back(std::move(c));
            }
        }
        std::vector<LpRow> rows;
        const size_t ngen = cuts.size();
        for (const Cut& c : pool_.select(cuts, x, o.tree_cuts_per_round)) rows.push_back({c.cols, c.coef, c.rhs, INFINITY, c.rank});
        if (std::getenv("FEDMIP_TREE_SEP_TRACE")) {
            std::map<std::string, int> by;
            double emax = 0.0;
            for (const Cut& c : cuts) ++by[c.origin], emax = std::max(emax, c.efficacy(x.data()));
            std::fprintf(stderr, "tree sep: generated %zu (max eff %.3g) selected %zu stored %zu |", ngen, emax, rows.size(), pool_.stored());
            for (auto& [k, v] : by) std::fprintf(stderr, " %s %d", k.c_str(), v);
            std::fprintf(stderr, "\n");
        }
        return rows;
    }

    // MipSolver._branch_and_bound_cpp, on the root's own LP and a copy of
    // the propagator (cliques and the root domain included)
    SolveResult branch_and_bound(double root_obj) {
        if (rc_closed_) return result("optimal", have_inc_, inc_obj_);
        lp_->options().residual_tol = opt_.lp_options.residual_tol;   // see solve()
        lp_->options().dual_stall_mode = opt_.lp_options.dual_stall_mode;
        lp_->options().dual_perturb_mode = sched_lp_ ? opt_.sched_dual_perturb_mode : opt_.lp_options.dual_perturb_mode;
        if (!opt_.node_dual_perturb) lp_->options().dual_perturb = false;
        // branch_implied: the implied integers become branching candidates
        // (Gurobi's presolve makes them integer)
        MipModel Pb;
        if (opt_.branch_implied && !impint_.empty()) {
            Pb = P_;
            for (int j = 0; j < Pb.n; ++j)
                if (impint_[j] && !Pb.integer[j]) Pb.integer[j] = 1;
            Pb.finish();
        }
        TreeSearch tree(Pb.n ? Pb : P_, *prop_, lp_, search_options());
        tree.set_root_domain(root_lb_, root_ub_);
        if (!root_left_.empty()) tree.seed_stash(std::move(root_left_)), root_left_.clear();
        if (opt_.restart_pseudocosts && pc_init0_ && pc_init0_->n() == P0_.n && (int)post_.kept_cols.size() == P_.n)
            tree.init_pseudocosts(*pc_init0_, post_.kept_cols), stats_.ints["pc_inherited"] = 1;
        if (have_inc_) tree.set_incumbent(inc_, inc_obj_);
        else if (std::isfinite(inc_obj_)) tree.set_cutoff(inc_obj_);
        if (opt_.time_branching) {
            TimeBranching tb;
            if (time_branch_setup(tb)) tree.set_time_branching(std::move(tb));
        }
        if (have_rc_) tree.set_root_duals(rc_, fixed_before_rc_);
        if (root_basis_ && opt_.tree_root_basis) tree.set_root_basis(root_basis_);
        if (opt_.symmetry && !opt_.sub_mip && !past_deadline()) {
            Timed t(*this, "symmetry");
            // (a restart's cut rows left out: valid inequalities, built from an
            // LP point, they break symmetries the problem has)
            const MipModel& PB = Pb.n ? Pb : P_;
            const MipModel PT = cut_tail_ > 0 && cut_tail_ < PB.m ? without_tail(PB, cut_tail_) : PB;
            std::string why;
            // over the model's own bounds, as HiGHS (after presolve, before
            // the root LP): the root's reduced-cost fixings come from the LP
            // point and break symmetries (neos-911970, neos-2978193-inde had
            // none left); fixings since only drop non-improving solutions
            auto S = std::make_shared<Symmetries>(detect_symmetries(
                PT, PT.lb.data(), PT.ub.data(),
                phase(opt_.symmetry_time_share), &why));
            stats_.ints["sym_generators"] = S->numGenerators;
            stats_.ints["sym_perms"] = S->numPerms;
            stats_.ints["sym_orbitopes"] = (long long)S->orbitopes.size();
            if (!why.empty()) ++stats_.ints["sym_rejected"], log("symmetry: " + why, true);
            if (!S->empty()) {
                char buf[160];
                std::snprintf(buf, sizeof buf, "symmetry: %d generators, %d kept, %zu full orbitopes", S->numGenerators,
                              S->numPerms, S->orbitopes.size());
                log(buf, true);
                tree.set_symmetries(std::move(S));
            }
        }
        Callbacks cb;
        cb.incumbent = [this](const std::vector<double>& x, double obj, const std::string& source) {
            inc_ = x, inc_obj_ = obj, have_inc_ = true, start_inc_ = false;
            if (opt_.alns && !opt_.sub_mip) alns_.add_solution(x);
            record_incumbent(source.c_str());
            ++stats_.heuristic_solutions[source];
            char buf[160];
            std::snprintf(buf, sizeof buf, "incumbent %.6g from %s", P_.reported(obj), source.c_str());
            log(buf, true);
        };
        cb.heuristic = [this](const char* kind, long long nodes, const std::vector<double>& x,
                              const std::vector<double>& lb, const std::vector<double>& ub) {
            const std::string k(kind);
            if (k == "rins") {
                if (opt_.alns || nodes % (4LL * opt_.rins_frequency) == 0 || inc_obj_ < rins_inc_) rins(x, lb, ub);
            } else if (k == "rens") {
                tree_rens(nodes, x, lb, ub);
            } else if (k == "schedule") {
                std::vector<double> y;
                bool ok;
                {
                    Timed t(*this, "list_schedule");
                    ok = schedule(&x, phase(0.5 / std::max(1.0, opt_.time_limit)), true, 100, 2, y);
                }
                if (ok) try_solution(y, "list_schedule");
            } else if (k == "user" && cb_.user_heuristic) {
                std::vector<double> y;
                if (cb_.user_heuristic(x, lb, ub, y)) try_solution(y, "callback");
            }
        };
        cb.log = [this](const std::string& msg) { log(msg, true); };
        cb.poll = cb_.poll;
        if (opt_.tree_cut_frequency > 0 || opt_.tree_cut_queue) cb.separate = [this](const std::vector<double>& x) { return separate_in_tree(x); };
        cb.accept = [this](const std::vector<double>& x, double& obj) { return feasible_in_original(x, obj); };
#ifdef FEDLP_PROFILE
        cb.sample = [this](long long nodes, double bound, size_t open) {
            stats_.events.push_back({elapsed(), have_inc_ ? P_.reported(inc_obj_) : NAN,
                                     P_.reported(bound), nodes, (long long)open, ""});
        };
#endif
        tree_ = &tree;
        SearchResult sr;
        try {
            sr = tree.run(root_obj, std::move(cb));
        } catch (...) {
            tree_ = nullptr;
            throw;
        }
        tree_ = nullptr;
        root_lb_ = tree.root_lb(), root_ub_ = tree.root_ub();
        merge_search_stats(tree.stats());
        if (sr.status == "restart" && opt_.restart_pseudocosts)
            pc_carry_ = std::make_shared<const Pseudocosts::State>(tree.export_pseudocosts(pc_cap()));
        if (sr.status == "restart") return do_restart(sr.bound);
        return result(sr.status, have_inc_, sr.bound);
    }

    // SearchStats::transitions' counters (a restarted search's are added)
    static bool is_transition(const std::string& k) {
        for (const char* p : {"node_child_", "node_sibling_", "node_jump_"})
            if (k.rfind(p, 0) == 0) return true;
        return false;
    }
    // the restarted searches' restore_* (result() adds them to lp_'s own)
    std::map<std::string, long long> sub_restore_ints_;
    std::map<std::string, double> sub_restore_reals_;
    void merge_search_stats(const SearchStats& es) {
        auto add = [&](const std::string& k, long long v) {
            if (v || stats_.ints.count(k)) stats_.ints[k] += v;
        };
        add("nodes", es.nodes), add("pruned_nodes", es.pruned_nodes), add("infeasible_nodes", es.infeasible_nodes);
        add("strong_branches", es.strong_branches), add("strong_iterations", es.strong_iterations);
        add("dive_iterations", es.dive_iterations), add("lp_failures", es.lp_failures);
        add("unresolved_leaves", es.unresolved_leaves);
        add("perturb_switches", es.perturb_switches);
        add("node_lps_cold", es.node_lps_cold);
        add("degeneracy_checks", es.degeneracy_checks);
        add("degenerate_nodes", es.degenerate_nodes);
        add("conflict_rows", es.conflict_rows), add("conflict_analyses", es.conflict_analyses), add("conflict_failed", es.conflict_failed), add("conflict_global", es.conflict_global), add("conflict_lits", es.conflict_lits), add("proofs", es.proofs), add("proofs_rejected", es.proofs_rejected), add("lp_cutoffs", es.lp_cutoffs), add("rc_fixed", es.rc_fixed), add("time_branches", es.time_branches);
        add("sb_orbital_children", es.sb_orbital_children), add("sb_orbital_fixed", es.sb_orbital_fixed), add("sb_children_empty", es.sb_children_empty); add("sym_root_orbit_cols", es.sym_root_orbit_cols), add("sym_node_orbit_cols", es.sym_node_orbit_cols), add("sym_orbit_nodes", es.sym_orbit_nodes), add("sym_orbits_gone", es.sym_orbits_gone), add("sb_lp_infeasible", es.sb_lp_infeasible), add("sb_lp_cutoff", es.sb_lp_cutoff); add("degenerate_duals", es.degenerate_duals), add("tree_cuts", es.tree_cuts), add("tree_cut_calls", es.tree_cut_calls), add("tree_cut_period", es.tree_cut_period); add("queue_nodes", es.queue_nodes);
        stats_.ints["cut_pool_hits"] += pool_.store_hits(), stats_.ints["cut_pool_stored"] = (long long)pool_.stored();
        add("cuts_aged", es.cuts_aged), add("cuts_readded", es.cuts_readded), add("cuts_restored", es.cuts_restored);
        if (es.sb.calls) {
            add("sb_calls", es.sb.calls), add("sb_trials", es.sb.trials), add("sb_trial_pivots", es.sb.trial_pivots);
            add("sb_cross_learned", es.sb.cross_learned), add("sb_cross_bounded", es.sb.cross_bounded);
            add("sb_cross_rejected", es.sb.cross_rejected), add("sb_winner_changes", es.sb.winner_changes);
            add("sb_dead_sides", es.sb.dead_sides), add("sb_trial_unfinished", es.sb.trial_unfinished), add("sb_budget_stops", es.sb.budget_stops);
        }
        add("br_decisions", es.br_decisions), add("br_sb", es.br_sb), add("br_pc_reliable", es.br_pc_reliable);
        add("sb_yield_n", es.sb_yield_n), add("sb_withheld", es.sb_withheld);
        if (es.sb_yield_n) stats_.reals["sb_yield_sum"] += es.sb_yield_sum;
        add("br_pc_budget", es.br_pc_budget), add("br_pc_degenerate", es.br_pc_degenerate);
        for (int d = 0; d < 6; ++d)
            add("br_d" + std::to_string(d), es.br_depth[d]), add("br_sb_d" + std::to_string(d), es.br_sb_depth[d]);
        add("sb_children", es.sb_children), add("sb_partial", es.sb_partial), add("sb_node_bound", es.sb_node_bound);
        add("sb_node_pruned", es.sb_node_pruned), add("sb_trial_points", es.sb_trial_points);
        for (int k = 0; k < 2; ++k) {
            if (!es.pred_n[k]) continue;
            const std::string p = k == 0 ? "pred_sb_" : "pred_pc_";
            add(p + "n", es.pred_n[k]), add(p + "above", es.pred_above[k]), add(p + "below", es.pred_below[k]);
            stats_.reals[p + "gain"] += es.pred_gain[k], stats_.reals[p + "actual"] += es.pred_actual[k];
            stats_.reals[p + "abs_err"] += es.pred_abs_err[k];
        }
        static const char* const from[] = {"child", "sibling", "jump"};
        for (size_t k = 0; k < es.transitions.size(); ++k) {
            const auto& t = es.transitions[k];
            const std::string p = std::string("node_") + from[k] + "_";
            add(p + "lps", t.lps), add(p + "pivots", t.pivots), add(p + "refactors", t.refactors);
            if (t.lps) stats_.reals[p + "seconds"] += t.seconds, stats_.reals[p + "restore_seconds"] += t.restore_seconds;
        }
        if (es.strong_seconds || stats_.reals.count("strong_seconds")) stats_.reals["strong_seconds"] += es.strong_seconds;
        if (es.conflicts) stats_.ints["conflicts"] = es.conflicts;
        if (es.rc_fixed_cols >= 0) stats_.ints["rc_fixed_cols"] = es.rc_fixed_cols;
        if (es.node_rc_fixed) stats_.ints["node_rc_fixed"] += es.node_rc_fixed;
        if (es.sym_orbitope_fixed) stats_.ints["sym_orbitope_fixed"] += es.sym_orbitope_fixed;
        if (es.sym_orbital_fixed) stats_.ints["sym_orbital_fixed"] += es.sym_orbital_fixed;
        if (es.sym_infeasible) stats_.ints["sym_infeasible"] += es.sym_infeasible;
        if (es.integral_rejected) stats_.ints["integral_rejected"] += es.integral_rejected;
        if (es.tree_restart_at >= 0) stats_.ints["tree_restart_at"] = es.tree_restart_at;
        for (const auto& [k, v] : es.time) stats_.time[k] += v.first, stats_.pivots[k] += v.second;
        for (const auto& [k, v] : es.work) stats_.ints[std::string("work.") + k] += v;
        stats_.strs["search_engine"] = "cpp";
    }

    // ---------------------------------------------------------- result
    SolveResult result(const std::string& status, bool have_x, double bound_min) {
        SolveResult r;
        r.status = status;
        if (lp_) {
            stats_.ints["lp_iterations"] = lp_->iterations() + sub_lp_iterations_;
            stats_.reals["lp_seconds"] = lp_->seconds() + sub_lp_seconds_;
            stats_.ints["lp_dual_iterations"] = lp_->dual_iterations();
            stats_.ints["lp_cleanups"] = lp_->cleanups();
            stats_.ints["lp_uncertified"] = lp_->uncertified();
            stats_.ints["lp_phase1_iterations"] = lp_->phase1_iterations();
            stats_.ints["lp_dual_gaveup"] = lp_->dual_gaveup();
            stats_.ints["lp_restores_updated"] = lp_->restores_updated();
            stats_.ints["lp_restore_failures"] = lp_->restore_failures();
            stats_.ints["lp_restores_refactored"] = lp_->restores_refactored();
            {
                static const char* const why[] = {"other", "sb", "queue", "heuristic"};
                for (size_t k = 0; k < (size_t)Restore::count; ++k) {
                    const RestoreStats& s = lp_->restore_stats((Restore)k);
                    const std::string p = std::string("restore_") + why[k] + "_";
                    stats_.ints[p + "updated"] = s.updated, stats_.ints[p + "refactored"] = s.refactored;
                    stats_.ints[p + "pivots"] = s.pivots, stats_.ints[p + "remapped"] = s.remapped;
                    stats_.ints[p + "kept"] = s.kept, stats_.ints[p + "unfrozen"] = s.unfrozen;
                    stats_.reals[p + "updated_seconds"] = s.updated_seconds;
                    stats_.reals[p + "refactored_seconds"] = s.refactored_seconds;
                    stats_.reals[p + "frozen_seconds"] = s.frozen_seconds;
                }
                for (const auto& [k, v] : sub_restore_ints_) stats_.ints[k] += v;
                for (const auto& [k, v] : sub_restore_reals_) stats_.reals[k] += v;
            }
#ifdef FEDLP_PROFILE
            stats_.fedlp["solves"] += lp_->solves();
            stats_.fedlp["t_select"] += lp_->timers.t_select;
            stats_.fedlp["t_ftran"] += lp_->timers.t_ftran;
            stats_.fedlp["t_ratio"] += lp_->timers.t_ratio;
            stats_.fedlp["t_pivot"] += lp_->timers.t_pivot;
            stats_.fedlp["t_refactor"] += lp_->timers.t_refactor;
            stats_.fedlp["t_sift"] += lp_->timers.t_sift;
            stats_.fedlp["t_btran"] += lp_->timers.t_btran;
            stats_.fedlp["t_rowwise"] += lp_->timers.t_rowwise;
            stats_.fedlp["t_colwise"] += lp_->timers.t_colwise;
            stats_.fedlp["t_fupdate"] += lp_->timers.t_fupdate;
            stats_.fedlp["t_dchuzr"] += lp_->timers.t_dchuzr;
            stats_.fedlp["t_dbtran"] += lp_->timers.t_dbtran;
            stats_.fedlp["t_dprice"] += lp_->timers.t_dprice;
            stats_.fedlp["t_dratio"] += lp_->timers.t_dratio;
            auto add_ftran = [this](const std::string& prefix, const fedlp::DualFtranTimes& ftran) {
                stats_.fedlp[prefix + "pivot_column"] += ftran.pivot_column;
                stats_.fedlp[prefix + "bound_flips"] += ftran.bound_flips;
                stats_.fedlp[prefix + "steepest_edge"] += ftran.steepest_edge;
            };
            stats_.fedlp["t_dftran"] += lp_->timers.dual_ftran.total();
            add_ftran("t_dftran_", lp_->timers.dual_ftran);
            const char* phases[] = {"other", "root_lp", "node_lp", "strong_branching"};
            for (size_t i = 0; i < lp_->ftran_by_phase.size(); ++i)
                add_ftran(std::string("dftran_") + phases[i] + '_', lp_->ftran_by_phase[i]);
            stats_.fedlp["t_dupdate"] += lp_->timers.t_dupdate;
            stats_.fedlp["t_dfactor"] += lp_->timers.t_dfactor;
            stats_.fedlp["t_dseinit"] += lp_->timers.t_dseinit;
#endif
            stats_.ints["lp_dse_inits"] = lp_->dse_inits();
            stats_.ints["lp_dse_ensured"] = lp_->dse_ensured();
        }
        if (have_x && std::isfinite(inc_obj_)) {
            r.x = !inc_orig_.empty() && inc_ == inc_key_ ? inc_orig_ : post_.expand(inc_);
            r.objective = P0_.reported(P0_.objective(r.x.data()));
            r.have_x = true;
        }
        r.bound = P0_.reported(bound_min);
        if (r.have_x) r.gap = std::isfinite(r.bound) ? std::fabs(r.objective - r.bound) / std::max(1e-10, std::fabs(r.objective)) : INFINITY;
        stats_.ints["lp_work"] = (lp_ ? lp_->work() : 0) + sub_lp_work_;   // the LP work, sub-solves' included
        stats_.ints["work"] = work();
        r.nodes = stats_.ints["nodes"];
        r.seconds = elapsed();
        r.stats = stats_;
        return r;
    }
};

}  // namespace fedmip
