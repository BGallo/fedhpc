// fedmip's tree search: branch and bound over fedlp after the root, the C++
// side of MipSolver._branch_and_bound (fedhpc/mip/solver.py), which stays
// the reference (MipOptions.engine = "python").
//
// Nodes are taken by best bound (ties: deepest, then oldest), plunging
// into a child while its bound stays within plunge_gap of the best one. A
// node is a path segment - its branching bounds - with a shared pointer to
// its parent's segment, so children cost O(1) and a path is never copied.
// Domains live on the propagator's trail: activating a node undoes to the
// deepest segment it shares with the domain the propagator holds and
// applies the rest, one change() per segment (a plunge child applies only
// its own bound). The root domain is the trail's base; reduced-cost fixing
// at a new incumbent tightens it, propagates and commits it as the new
// base. The LP mirrors the propagator through the columns the trail
// touched, so installing a node costs O(changes), not O(n).
//
// Per node: simple rounding; Python heuristics (RINS, list scheduling)
// through callbacks at their frequencies; a guided dive within its pivot
// budget; reliability branching with strong branching within its budget.
// Propagation-infeasible nodes give conflict nogoods (deletion filter)
// batched into the propagator. A node whose LP fails numerically is split
// on its widest open integer column with its parent's bound.
//
// The search never holds the GIL: callbacks are plain std::functions and
// the binding acquires it inside them.
#pragma once

#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

#include "branching.hpp"
#include "heuristics.hpp"
#include "lp_relaxation.hpp"
#include "model.hpp"
#include "propagate.hpp"
#include "symmetry.hpp"
#include "mps.hpp"
#include "tableau_cuts.hpp"

#include "options_scope.hpp"

namespace fedmip {

// SearchOptions' own fields (the shared ones come from options.def), for
// option dictionaries: X(type, name)
#define FEDMIP_SEARCH_OWN_OPTION_FIELDS(X) \
    X(double, elapsed0) X(double, work_limit) X(bool, stop_at_work_limit) \
    X(long long, node_cold_cap) X(bool, int_obj) X(double, obj_step) X(int, rins_frequency) \
    X(int, schedule_frequency) X(double, restart_min_fixed) X(long long, restart_tree_nodes) X(bool, verbose) \
    X(long long, iterations0) X(int, user_frequency) X(bool, degenerate_duals) X(int, tree_cut_max_depth) \
    X(long long, tree_cut_max_rows) X(int, cut_age_limit) X(bool, tree_cut_queue) \
    X(long long, proof_max_rows) X(int, pool_age_limit) X(int, pool_soft_limit) X(bool, symmetry)

struct SearchOptions {
    // the MipOptions fields the search takes as they are (options.def BOTH;
    // MipSolver::search_options copies them)
#define FEDMIP_OPTION(scope, T, name, def) FEDMIP_IF_BOTH_##scope(T name = def;)
#include "options.def"
#undef FEDMIP_OPTION
    // the search's own, set by MipSolver::search_options from the solver's state
    double elapsed0 = 0.0;           // seconds the solve had used when the search started
    // the solve's work limit (work.hpp; the thread's meter counts the whole
    // solve's work), its nominal rate and the phases' wall safety factor
    double work_limit = 0.0;
    bool stop_at_work_limit = false;   // the tree stops at work_limit (sub-MIPs: their budget)
    long long node_cold_cap = 0;       // a warm node LP past this many pivots goes on cold (0: never)
    // a node LP past this many pivots (0: never) switches the tree's dual
    // perturbation to perturb_switch_mode and goes on from where it is
    long long perturb_switch_its = 0;
    int perturb_switch_mode = 2;
    bool int_obj = false;            // integer costs on integer columns only: bounds round up
    double obj_step = 1.0;           // ... to a multiple of this (MipModel::objective_step)
    int rins_frequency = 0;          // 0: no RINS callback
    int schedule_frequency = 0;      // 0: no list-scheduling callback
    double restart_min_fixed = 0.3;
    long long restart_tree_nodes = 500;
    bool verbose = false;
    long long iterations0 = 0;       // LP pivots before the search (the root's), for the budgets
    int user_frequency = 0;                // nodes between "user" heuristic callbacks (0: never)
    // HiGHS's node separation (HighsMipSolver's separateAndStoreBasis): at
    // every node taken from the queue (not a plunge child), rounds while
    // the last one raised the bound by over 1 % of what the rounds have
    // (HighsSeparation::separate), at most tree_cut_rounds
    bool tree_cut_queue = false;
    // cut rows slack at this many node LPs in a row leave the LP (0: never)
    int cut_age_limit = 0;
    int tree_cut_max_depth = 10;
    long long tree_cut_max_rows = 1000;
    // fault injection (tests): node LPs reported failed (LP_NUMERICAL) at
    // every k-th node / at the listed node numbers; set by the solver from
    // FEDMIP_INJECT_LP_FAIL
    long long inject_lp_fail_every = 0;
    std::vector<long long> inject_lp_fail_nodes;
    // reduced-cost fixing at nodes from the queue also on integer columns
    // basic at a bound, by their reduced cost at another optimal dual
    // solution (HiGHS computeBasicDegenerateDuals)
    bool degenerate_duals = true;
    long long proof_max_rows = 20000;
    int pool_age_limit = 30, pool_soft_limit = 10000;
    // symmetry handling (with set_symmetries): orbitopal and orbital fixing
    // at every node (HiGHS's)
    bool symmetry = true;
};

// Start-time branching's jobs (MipSolver._time_branch_setup): per job its
// columns (CSR: start[k] .. start[k+1] in cols), per column the block row
// its run starts at. A job whose LP assignment is spread is split at its LP
// mean start theta: one child forbids the starts after theta, the other
// those at or before it.
struct TimeBranching {
    std::vector<int> job_start, job_cols;
    std::vector<double> start;   // per problem column
    int jobs() const { return job_start.empty() ? 0 : (int)job_start.size() - 1; }
};

inline bool set_option(SearchOptions& o, const std::string& name, double v) {
#define FEDMIP_SET(T, f)         \
    if (name == #f) {            \
        o.f = static_cast<T>(v); \
        return true;             \
    }
    FEDMIP_SEARCH_OWN_OPTION_FIELDS(FEDMIP_SET)
#undef FEDMIP_SET
#define FEDMIP_OPTION(scope, T, f, def) FEDMIP_IF_BOTH_##scope(FEDMIP_SET(T, f))
#define FEDMIP_SET(T, f)         \
    if (name == #f) {            \
        o.f = static_cast<T>(v); \
        return true;             \
    }
#include "options.def"
#undef FEDMIP_SET
#undef FEDMIP_OPTION
    return false;
}

struct SearchStats {
    long long nodes = 0, pruned_nodes = 0, infeasible_nodes = 0, strong_branches = 0;
    long long strong_iterations = 0, dive_iterations = 0, lp_failures = 0;
    long long unresolved_leaves = 0;   // leaves the search could not resolve (failed LP / rejected integral point)
    long long lp_cutoffs = 0;   // node LPs the dual stopped at the cutoff
    long long perturb_switches = 0;   // trees whose node LPs moved to perturb_switch_mode
    long long node_lps_cold = 0;      // warm node LPs past node_cold_cap re-solved cold
    long long degeneracy_checks = 0, degenerate_nodes = 0;   // branchings measured / without strong branching
    long long proofs = 0, proofs_rejected = 0;
    long long conflicts = 0, conflict_rows = 0, rc_fixed = 0, rc_fixed_cols = -1, tree_restart_at = -1;
    long long conflict_analyses = 0, conflict_failed = 0, conflict_global = 0, conflict_lits = 0;   // conflict analysis
    long long node_rc_fixed = 0;   // bounds tightened by node reduced-cost fixing
    long long sym_orbitope_fixed = 0, sym_orbital_fixed = 0, sym_infeasible = 0;   // symmetry handling's
    long long integral_rejected = 0;   // integral node LP points whose rounding broke a row (integral_point)
    long long time_branches = 0;
    long long tree_cut_period = 0;   // the adaptive separation period at the end
    long long tree_cuts = 0, tree_cut_calls = 0;
    long long degenerate_duals = 0;   // basic columns given a degenerate dual for reduced-cost fixing   // rows added in the tree, separation calls
    long long sb_orbital_children = 0, sb_orbital_fixed = 0, sb_children_empty = 0;   // sb_child_domain
    // symmetry kept along the tree: the whole group's orbit columns, and the
    // nodes' stabilizer orbit columns summed (their mean against the first
    // says how much symmetry the branchings broke); nodes left with none
    long long sym_root_orbit_cols = 0, sym_node_orbit_cols = 0, sym_orbit_nodes = 0, sym_orbits_gone = 0;
    // strong-branching children proven empty by their LP (infeasible, or past the cutoff)
    long long sb_lp_infeasible = 0, sb_lp_cutoff = 0;
    long long queue_nodes = 0;   // nodes taken from the queue (not a plunge child)
    // node LPs by where the search came from: the parent (a plunge), the
    // sibling (the same saved basis as the node before), elsewhere in the tree
    struct Transition {
        long long lps = 0, pivots = 0, refactors = 0;   // (refactors: within the solves)
        double seconds = 0.0, restore_seconds = 0.0;
    };
    std::array<Transition, 3> transitions{};   // child, sibling, jump
    long long cuts_aged = 0, cuts_readded = 0;      // cut rows the LP shed by age, and took back
    // the branching mix: decisions by how the variable was chosen - strong
    // branching ran (>= 1 child), pseudocosts with every candidate reliable,
    // pseudocosts because the pivot budget was spent, or because the node
    // LP was dual degenerate; and the strong-branching decisions by depth
    // (0, 1-3, 4-7, 8-15, 16-31, 32+) next to all decisions there
    long long br_decisions = 0, br_sb = 0, br_pc_reliable = 0, br_pc_budget = 0, br_pc_degenerate = 0;
    long long br_depth[6] = {0, 0, 0, 0, 0, 0}, br_sb_depth[6] = {0, 0, 0, 0, 0, 0};
    long long sb_children = 0, sb_partial = 0, sb_node_bound = 0, sb_node_pruned = 0, sb_trial_points = 0;
    // branching predictions against the child's own LP: kind 0 a strong-
    // branching trial solved to optimality, 1 a pseudocost estimate. Per
    // kind: children solved, predicted and actual objective gains summed,
    // |actual - predicted| summed, children above / below the prediction
    // by more than 1e-6 (1 + |gain|) (below: rows the trial had and the
    // child lost, or a partial trial)
    long long pred_n[2] = {0, 0}, pred_above[2] = {0, 0}, pred_below[2] = {0, 0};
    double pred_gain[2] = {0, 0}, pred_actual[2] = {0, 0}, pred_abs_err[2] = {0, 0};
    SbAdaptiveStats sb;                             // select_branch_adaptive's counters
    long long cuts_restored = 0;                    // ... took back for a node's stored basis (cut_age_restore)
    double strong_seconds = 0.0;
    long long sb_yield_n = 0, sb_withheld = 0;   // calls with trials; nodes the controller left to pseudocosts
    double sb_yield_sum = 0.0;                   // their yields (SbCallStats::yield)
    // phase -> (seconds, LP pivots)
    std::map<std::string, std::pair<double, long long>> time;
    std::map<std::string, long long> work;        // phase -> work units (work.hpp)
    std::map<std::string, long long> solutions;   // accepted incumbents by source
};

struct SearchResult {
    std::string status;   // optimal, time_limit, node_limit, infeasible, restart
    double bound;         // minimisation form
};

struct Callbacks {
#ifdef FEDLP_PROFILE
    std::function<void(long long, double, size_t)> sample;
#endif
    // a new incumbent (the search has taken it and fixed by reduced cost)
    std::function<void(const std::vector<double>& x, double obj, const std::string& source)> incumbent;
    // kind "rins", "schedule" or "user" at their frequencies; may call try_solution
    std::function<void(const char* kind, long long nodes, const std::vector<double>& x,
                       const std::vector<double>& lb, const std::vector<double>& ub)>
        heuristic;
    std::function<void(const std::string& msg)> log;
    std::function<void()> poll;   // every ~0.25 s; may throw to abort (signals)
    // globally valid cuts at the node LP point x (rows to append), for the
    // cuts in the tree; may return none
    std::function<std::vector<LpRow>(const std::vector<double>& x)> separate;
    // a last check on a candidate feasible here (the solver's: feasible in
    // the original model after postsolve); false rejects it
    // x acceptable as a solution; obj: the objective of the point reported
    // for it (a repaired postsolve's may differ from x's)
    std::function<bool(const std::vector<double>& x, double& obj)> accept;
};

// root reduced costs for reduced-cost fixing (MipSolver._save_root_duals)
struct RootDuals {
    std::vector<double> d, lb, ub;   // reduced costs and the bounds they were taken at
    std::vector<char> status;        // fedlp status of each problem column: 0 basic, 1 at lb, 2 at ub
    std::vector<char> free;          // split free columns (never fixed)
    double z = 0.0;                  // the root LP's value
    // lurking bounds over all the root's LPs (solver.hpp record_lurking): a
    // binary goes to 0 (lo) / 1 (hi) when the cutoff falls below the value
    std::vector<double> lurk_lo, lurk_hi;
};

class TreeSearch {
public:
    // the LP rebuilt from another solver's export (the root ran in Python)
    TreeSearch(MipModel model, Propagator prop, const fedlp::ModelData& lp, std::vector<int> neg_id,
               SearchOptions opt)
        : TreeSearch(std::move(model), std::move(prop), nullptr, opt) {
        lpp_ = std::make_shared<LpRelaxation>(lp, P_.n, std::move(neg_id), P_.offset);
        lp0_ = lpp_->iterations();
    }
    // the root's own LP, shared (C++ solves: no rebuild)
    TreeSearch(MipModel model, Propagator prop, std::shared_ptr<LpRelaxation> lp, SearchOptions opt)
        : P_(std::move(model)), prop_(std::move(prop)), lpp_(std::move(lp)), opt_(opt), pc_(P_.n, opt.reliability) {
        pc_.set_hybrid(opt.branch_hybrid);
        if (opt.branch_queue_tiebreak) {
            qc_.up.assign(P_.n, 0), qc_.down.assign(P_.n, 0), qc_stamp_.assign(2 * (size_t)P_.n, 0);
            pc_.set_queue_counts(&qc_);
        }
        pc_.set_inference_symmetry(opt.inference_symmetry);
        pc_.set_sb_weights(opt.sb_dual_weights);
        if (prop_.cols() != P_.n) throw std::invalid_argument("propagator and model sizes differ");
        if (lpp_) lp0_ = lpp_->iterations();
        P_.locks(down_locks_, up_locks_);
        n_int_ = (long long)P_.int_idx.size();
        start_ = Clock::now();
        work0_ = work_now();
        deadline_ = start_ + std::chrono::duration_cast<Clock::duration>(
                                 std::chrono::duration<double>(std::max(0.0, opt.time_limit - opt.elapsed0)));
        root_lb_ = P_.lb, root_ub_ = P_.ub;
        // (the tree analyses its own failures, against its root domain)
        prop_.set_conflict_globals(nullptr, nullptr);
        if (opt_.conflicts) {
            if (!prop_.conflict_pool()) prop_.set_conflict_pool(std::make_shared<ConflictPool>(P_.n));
            cpool_ = prop_.conflict_pool();
        } else {
            prop_.set_conflict_pool(nullptr);
        }
    }
    // the learned conflicts (null: conflicts off), shared with the caller's heuristics
    const std::shared_ptr<ConflictPool>& conflict_pool() const { return cpool_; }

    fedlp::Options& lp_options() { return lp().options(); }
    void set_root_domain(std::vector<double> lb, std::vector<double> ub) {
        if ((int)lb.size() != P_.n || (int)ub.size() != P_.n) throw std::invalid_argument("domain size");
        root_lb_ = std::move(lb), root_ub_ = std::move(ub);
        prop_base_ok_ = false;
    }
    bool set_lp_state(const LpState& s) { return lp().set_state(s); }
    void set_incumbent(std::vector<double> x, double obj) { inc_ = std::move(x), inc_obj_ = obj; }
    void set_cutoff(double obj) { inc_obj_ = std::min(inc_obj_, obj); }
    void set_time_branching(TimeBranching tb) {
        if (tb.jobs() > 0 && ((int)tb.start.size() != P_.n || tb.job_start[0] != 0 ||
                              tb.job_start.back() != (int)tb.job_cols.size()))
            throw std::invalid_argument("time branching structure");
        for (int j : tb.job_cols)
            if (j < 0 || j >= P_.n) throw std::out_of_range("time branching column");
        tb_ = std::move(tb);
    }
    // the root LP's final basis: the tree's first node starts from it (the
    // root heuristics leave the LP elsewhere; neos-933966 re-solved the
    // root in 35 k pivots)
    void set_root_basis(std::shared_ptr<const LpState> b) { root_basis_ = std::move(b); }
    // the model's symmetries over the root domain (symmetry.hpp)
    void set_symmetries(std::shared_ptr<const Symmetries> s) { sym_ = std::move(s); }
    void set_root_duals(RootDuals rd, long long fixed_before_rc) {
        rc_ = std::move(rd), have_rc_ = true, fixed_before_rc_ = fixed_before_rc;
    }

    const std::vector<double>& root_lb() const { return root_lb_; }
    const std::vector<double>& root_ub() const { return root_ub_; }
    const std::vector<double>& incumbent() const { return inc_; }
    double incumbent_value() const { return inc_obj_; }
    const SearchStats& stats() const { return stats_; }
    // the search's own LP pivots and seconds (a shared LP's earlier ones excluded)
    long long lp_iterations() const { return lpp_->iterations() - lp0_; }
    double lp_seconds() const { return lpp_->seconds() - lps0_; }
    double elapsed() const { return opt_.elapsed0 + secs(Clock::now() - start_); }

    // MipSolver._try: x rounded on the integers and clipped to the bounds;
    // taken when feasible and strictly better
    bool try_solution(const std::vector<double>& x, const std::string& source) {
        if ((int)x.size() != P_.n) return false;
        std::vector<double> y(x);
        if (!P_.candidate(y, opt_.feas_tol, opt_.int_tol)) return false;
        double v = P_.objective(y.data());
        if (!(v < inc_obj_ - 1e-9)) return false;
        if (cb_.accept && !cb_.accept(y, v)) return false;
        if (!(v < inc_obj_ - 1e-9)) return false;   // (a repaired point's own objective)
        inc_obj_ = v, inc_ = std::move(y);
        ++stats_.solutions[source];
        if (cb_.incumbent) cb_.incumbent(inc_, inc_obj_, source);
        cutoff_changed();
        rc_fix();
        return true;
    }

    // An integral node LP point. Its integers are only within int_tol of
    // integral: rounded with the continuous columns left in place, a row can
    // break (exp-1-500-5-5: node 2717's point 65886.9998, the optimum 65887,
    // rejected and the node dropped; the search ended "optimal" at 66017).
    // A rejected rounding fixes the integers there and re-solves the LP for
    // the continuous columns; if that fails too the node's bound stays in
    // the unresolved leaves rather than vanishing.
    void integral_point(const std::vector<double>& x, double node_obj, const std::vector<double>& lb,
                        const std::vector<double>& ub) {
        if (try_solution(x, "node_lp") || no_better(x)) return;
        std::vector<double> l(lb), u(ub);
        bool fixable = true;
        for (int j : P_.int_idx) {
            const double r = std::nearbyint(x[j]);
            if (r < lb[j] - 1e-9 || r > ub[j] + 1e-9) fixable = false;
            l[j] = u[j] = std::min(std::max(r, lb[j]), ub[j]);
        }
        bool done = false;
        if (fixable) {
            lp().set_bounds(l, u);
            const int st = lp().solve(0, deadline_);
            if (st == LP_OPTIMAL) {
                std::vector<double> z;
                lp().x(z);
                done = try_solution(z, "node_lp_polish") || no_better(z);
            }
            sync_lp(prop_, lp());
        }
        ++stats_.integral_rejected;
        if (!done) add_unresolved(node_obj);
    }
    // x rounded is feasible and no better than the incumbent: nothing lost.
    // (Feasible but better and still refused, the original model rejected
    // its postsolved point: supportcase7's node 669 held the optimum
    // -1132.22, postsolve's substitutions broke a row, and the node went
    // as "feasible"; the search ended "optimal" at -1130.93.)
    bool no_better(const std::vector<double>& x) const {
        if ((int)x.size() != P_.n) return false;
        std::vector<double> y(x);
        for (int j : P_.int_idx) y[j] = std::nearbyint(y[j]);
        for (int j = 0; j < P_.n; ++j) y[j] = std::min(std::max(y[j], P_.lb[j]), P_.ub[j]);
        return P_.feasible(y.data(), opt_.feas_tol, opt_.int_tol) && !(P_.objective(y.data()) < inc_obj_ - 1e-9);
    }

    SearchResult run(double root_obj, Callbacks cb) {
        lp0_ = lpp_->iterations(), lps0_ = lpp_->seconds();
        // the cap counts rows beyond the root's: kasai's root left > 300 cut
        // rows in the LP and the tree never separated (cut_cap_root)
        cut_cap_ = opt_.tree_cut_max_rows + (opt_.cut_cap_root ? (long long)lpp_->cut_count() : 0LL);
        cb_ = std::move(cb);
        struct Reset {   // the callbacks hold Python objects: never past run()
            Callbacks& c;
            ~Reset() { c = Callbacks(); }
        } reset{cb_};
        return search(root_obj);
    }

private:
    struct BoundChange {
        int j;
        bool up;               // x_j >= v (else x_j <= v)
        double v;
        bool derived = false;  // implied by the LP and the cutoff (node reduced-cost fixing), not a decision
    };
    struct PathSeg {
        std::shared_ptr<const PathSeg> parent;
        std::vector<BoundChange> changes;
        bool branch = false;   // a branching's single change (symmetry handling reads these)
    };
    using SegPtr = std::shared_ptr<const PathSeg>;
    struct Node {
        double bound;
        int depth;
        long long seq;
        SegPtr path;                          // null: the root
        std::shared_ptr<const LpState> basis;
        int branch_j = -1;                    // the branching that made it (pseudocost update)
        bool branch_up = false;
        double branch_change = 0.0;
        double parent_obj = -INFINITY;
        double pred_gain = NAN;   // the branching's predicted objective gain (stats only)
        int pred_kind = -1;       // 0 strong branching, 1 pseudocost (SearchStats::pred_n)
    };
    struct Later {   // heap order: the best node on top
        bool operator()(const Node& a, const Node& b) const {
            if (a.bound != b.bound) return a.bound > b.bound;
            if (a.depth != b.depth) return a.depth < b.depth;
            return a.seq > b.seq;
        }
    };

    MipModel P_;
    Propagator prop_;
    std::shared_ptr<LpRelaxation> lpp_;
    long long lp0_ = 0;     // lpp_'s pivots and seconds when the search started
    double lps0_ = 0.0;
    SearchOptions opt_;
    Pseudocosts pc_;
    // the open nodes' path changes per column (branch_queue_tiebreak)
    QueueCounts qc_;
    std::vector<unsigned> qc_stamp_;
    unsigned qc_epoch_ = 0;
    void queue_count(const Node& nd, int delta) {
        if (qc_.up.empty()) return;
        if (++qc_epoch_ == 0) std::fill(qc_stamp_.begin(), qc_stamp_.end(), 0u), qc_epoch_ = 1;
        for (const PathSeg* s = nd.path.get(); s; s = s->parent.get())
            for (const BoundChange& b : s->changes) {
                unsigned& m = qc_stamp_[2 * (size_t)b.j + (b.up ? 1 : 0)];
                if (m == qc_epoch_) continue;   // (a column tightened twice: once)
                m = qc_epoch_;
                (b.up ? qc_.up : qc_.down)[b.j] += delta;
            }
    }
    Callbacks cb_;
    SearchStats stats_;
    std::vector<int> down_locks_, up_locks_;
    long long n_int_ = 0;
    Clock::time_point start_, deadline_, last_log_{}, last_poll_{};

    std::vector<double> root_lb_, root_ub_;
    std::vector<double> inc_;
    double inc_obj_ = INFINITY;
    RootDuals rc_;
    bool have_rc_ = false, rc_closed_ = false;
    int obj_row_ = -1;          // the cutoff row in prop_ (obj_propagation)
    bool obj_dirty_ = false;    // its side moved since the base domain was propagated
    long long fixed_before_rc_ = 0;
    // Unresolved leaves: nodes the search could not resolve (an LP that
    // failed with no open integer left to split, an integral LP point that
    // could not be turned into a solution). Each keeps its valid bound (NaN
    // as -inf) and counts by its presence, not by a sentinel: at the end a
    // leaf is closed only by the cutoff (bound >= cutoff()) or by a proof
    // that the whole domain is empty under it (rc_closed_); an open one
    // stays in the reported bound and the status is "numerical".
    std::vector<double> unresolved_;
    void add_unresolved(double b) {
        unresolved_.push_back(std::isnan(b) ? -INFINITY : b);
        ++stats_.unresolved_leaves;
    }
    // the unresolved leaves still open: their count and least bound
    long long unresolved_open(double& least) const {
        least = INFINITY;
        if (rc_closed_) return 0;
        const double cut = cutoff();
        long long k = 0;
        for (double b : unresolved_)
            if (!(b >= cut)) ++k, least = std::min(least, b);
        return k;
    }
    bool inject_lp_fail(long long node) const {
        if (opt_.inject_lp_fail_every > 0 && node % opt_.inject_lp_fail_every == 0) return true;
        return std::find(opt_.inject_lp_fail_nodes.begin(), opt_.inject_lp_fail_nodes.end(), node) != opt_.inject_lp_fail_nodes.end();
    }
    // cut rows the LP shed by age, with their cut ids (they come back when
    // violated, or with cut_age_restore when a node's stored basis had them tight)
    std::vector<LpRow> stash_;
    std::vector<long long> stash_ids_;
    std::unordered_map<long long, size_t> stash_pos_;   // id -> index in stash_
    void stash_push(LpRow&& r, long long id) {
        stash_pos_[id] = stash_.size();
        stash_.push_back(std::move(r)), stash_ids_.push_back(id);
    }
    // takes stash_[k] out (the last one moves into its place)
    LpRow stash_take(size_t k, long long* id = nullptr) {
        LpRow r = std::move(stash_[k]);
        if (id) *id = stash_ids_[k];
        stash_pos_.erase(stash_ids_[k]);
        if (k + 1 != stash_.size()) {
            stash_[k] = std::move(stash_.back()), stash_ids_[k] = stash_ids_.back();
            stash_pos_[stash_ids_[k]] = k;
        }
        stash_.pop_back(), stash_ids_.pop_back();
        return r;
    }
public:
    // the root's cut rows that left its LP (aged out or slack at its end):
    // offered again where violated, as the tree's own aged rows are (HiGHS
    // keeps them in its cut pool); ids below 0, apart from the LP's
    // pseudocosts across a restart (restart_pseudocosts): out in this
    // model's columns, in from another model's (column j here is map[j])
    Pseudocosts::State export_pseudocosts(long long cap) const { return pc_.export_state(cap); }
    void init_pseudocosts(const Pseudocosts::State& S, const std::vector<int>& map) { pc_.import_state(S, map); }
    void seed_stash(std::vector<LpRow>&& rows) {
        long long id = -1 - (long long)stash_.size();
        for (LpRow& r : rows) stash_push(std::move(r), id--);
        stash_trim(20000);
    }
private:
    void stash_trim(size_t cap) {
        if (stash_.size() <= cap) return;
        const size_t drop = stash_.size() - cap;
        stash_.erase(stash_.begin(), stash_.begin() + drop);
        stash_ids_.erase(stash_ids_.begin(), stash_ids_.begin() + drop);
        stash_pos_.clear();
        for (size_t k = 0; k < stash_ids_.size(); ++k) stash_pos_[stash_ids_[k]] = k;
    }
    // cut_age_restore: the stashed rows a stored basis had tight come back
    // (their old ids) before it is installed
    void restore_tight_rows(const LpState& s) {
        if (!s.cut_ids || stash_.empty()) return;
        const size_t m0 = (size_t)lp().base_rows();
        if (m0 + s.cut_ids->size() > s.status.size()) return;
        std::vector<LpRow> rows;
        std::vector<long long> ids;
        for (size_t a = 0; a < s.cut_ids->size(); ++a) {
            if (s.status[m0 + a] == 0) continue;
            auto it = stash_pos_.find((*s.cut_ids)[a]);
            if (it == stash_pos_.end()) continue;   // in the LP (or gone for good)
            long long id;
            rows.push_back(stash_take(it->second, &id)), ids.push_back(id);
        }
        if (rows.empty()) return;
        stats_.cuts_restored += (long long)rows.size();
        lp().add_rows(rows, ids);
    }

    // the propagator: level 0 is the root domain when prop_base_ok_, and
    // the segments of stack_ are applied above it (each from its level)
    bool prop_base_ok_ = false;
    std::vector<std::pair<SegPtr, size_t>> stack_;
    bool prop_holds_node_ = false;

    TimeBranching tb_;


    static double secs(Clock::duration d) { return std::chrono::duration<double>(d).count(); }
    LpRelaxation& lp() const { return *lpp_; }

    // Tree cuts adapt (structure detection by measurement: the root's closed
    // gap did not tell binkar10_1, where they win, from neos5, where they
    // lose): every 16 separations, the period doubles when fewer than a
    // quarter of them raised the node bound noticeably (or pruned it) or the
    // cut LPs took over 30 % of the search's time, and halves back towards
    // tree_cut_frequency when over half did
    long long cut_period_ = 1;
    long long queue_nodes_ = 0;
    long long cut_cap_ = 0;       // tree_cut_max_rows over the root's cut rows (run())   // nodes taken from the queue (tree_cut_queue's period counts them)
    int cut_tries_ = 0, cut_gains_ = 0;
    long long cut_work_ = 0;
    void adapt_cut_period(bool gained) {
        if (!opt_.tree_cut_adaptive) return;
        ++cut_tries_, cut_gains_ += gained;
        if (cut_tries_ < 16) return;
        const double spent = (double)cut_work_ / (double)std::max(1LL, work_now() - work0_);
        if (4 * cut_gains_ < cut_tries_ || spent > 0.3) cut_period_ = std::min<long long>(cut_period_ * 2, 1 << 16);
        // (at least 1: a period of 0 - halved from 1 - doubled stays 0, and
        // separation could never back off again)
        else if (2 * cut_gains_ > cut_tries_) cut_period_ = std::max<long long>({1LL, (long long)opt_.tree_cut_frequency, cut_period_ / 2});
        stats_.tree_cut_period = cut_period_;
        cut_tries_ = cut_gains_ = 0;
    }

    struct Timer {   // seconds and pivots under stats_.time[key]
        TreeSearch& s;
        const char* key;
        Clock::time_point t0;
        long long it0, w0;
        Timer(TreeSearch& s_, const char* k) : s(s_), key(k), t0(Clock::now()), it0(s_.lp().iterations()), w0(work_now()) {}
        ~Timer() {
            auto& e = s.stats_.time[key];
            e.first += secs(Clock::now() - t0), e.second += s.lp().iterations() - it0;
            s.stats_.work[key] += work_now() - w0;
        }
    };

    // ------------------------------------------------------------ helpers
    bool past_deadline() const { return Clock::now() >= deadline_; }
    // work (work.hpp): the solve's, on the thread's meter
    long long work0_ = 0;   // at the search's start
    double work_frac() const { return opt_.work_limit > 0 ? (double)work_now() / opt_.work_limit : 0.0; }
    Budget phase(double share) const {
        const auto safety = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(
                                               std::min(1e9, opt_.work_wall_factor * share * opt_.time_limit)));
        const long long w = opt_.work_limit > 0 ? (long long)(share * opt_.work_limit) : (long long)(share * opt_.time_limit * opt_.work_rate);
        return Budget(std::min(deadline_, safety), work_now() + w);
    }
    // (model.hpp ObjectiveRules: the same rules as the solver's)
    ObjectiveRules rules() const {
        return ObjectiveRules{opt_.int_obj, opt_.obj_step > 0 ? opt_.obj_step : 1.0, P_.offset, opt_.gap_abs, opt_.gap_rel};
    }
    double round_bound(double v) const { return rules().round_bound(v); }
    double gap_tol() const { return rules().gap_tol(inc_obj_); }
    bool gap_closed(double bound) const { return rules().gap_closed(inc_obj_, bound); }
    double cutoff() const { return rules().cutoff(inc_obj_); }
    // into the preferred child of a node with LP bound obj (the plunge_rule
    // option; heap_ is the open list, best bound first)
    long long plunge_len_ = 0;   // nodes since the last one from the queue
    const std::vector<Node>* heap_ = nullptr;   // search()'s open list
    bool plunge_ok(double obj) const {
        if (opt_.plunge_max_nodes > 0 && plunge_len_ >= opt_.plunge_max_nodes) return false;
        const double others = heap_->empty() ? INFINITY : heap_->front().bound;
        if (obj <= others) return true;
        if (opt_.plunge_rule == 1 && std::isfinite(inc_obj_)) {
            const double co = cutoff();
            return obj <= others + opt_.plunge_quot * std::max(0.0, co - others);
        }
        const double gap_ref = std::max(1.0, std::isfinite(inc_obj_) ? std::fabs(inc_obj_) : std::fabs(obj));
        return obj <= others + opt_.plunge_gap * gap_ref;
    }
    long long total_iterations() const { return opt_.iterations0 + lp_iterations(); }

    void poll() {
        const auto now = Clock::now();
        if (cb_.poll && secs(now - last_poll_) >= 0.25) {
            last_poll_ = now;
            cb_.poll();
        }
    }

    // ------------------------------------------------- the domain (trail)
    void reset_to_root() {
        prop_.reset(root_lb_.data(), root_ub_.data());
        stack_.clear();
        prop_base_ok_ = true;
        prop_holds_node_ = false;
    }
    void to_root() {
        if (!prop_base_ok_) {
            reset_to_root();
            return;
        }
        prop_.undo(0);
        stack_.clear();
        prop_holds_node_ = false;
    }
    bool apply(const std::vector<BoundChange>& ch, int max_rounds) {
        std::vector<int> js(ch.size());
        std::vector<double> lo(ch.size()), hi(ch.size());
        for (size_t t = 0; t < ch.size(); ++t) {
            js[t] = ch[t].j;
            lo[t] = ch[t].up ? ch[t].v : -INFINITY;
            hi[t] = ch[t].up ? INFINITY : ch[t].v;
        }
        return prop_.change(js.data(), lo.data(), hi.data(), (int)ch.size(), max_rounds);
    }
    // the node's domain: the root's (a propagation fixed point) with the
    // path's bounds, propagated from their rows; false when empty
    // FEDMIP_LEAF_TRACE: leaf depths by what closed them (0 queue bound,
    // 1 activation infeasible, 2 LP cutoff, 3 LP infeasible, 4 LP bound)
    std::vector<std::vector<long long>> leaf_hist_ = std::vector<std::vector<long long>>(5);
    void leaf(int why, int depth) {
        static const bool on = std::getenv("FEDMIP_LEAF_TRACE") != nullptr;
        if (!on) return;
        auto& h = leaf_hist_[why];
        if ((int)h.size() <= depth) h.resize(depth + 1, 0);
        ++h[depth];
    }
public:
    ~TreeSearch() { print_leaves(); }
private:
    void print_leaves() const {
        if (!std::getenv("FEDMIP_LEAF_TRACE")) return;
        const char* nm[5] = {"queue", "activate", "lp_cutoff", "lp_infeas", "lp_bound"};
        for (int w = 0; w < 5; ++w) {
            std::fprintf(stderr, "LEAF %-9s", nm[w]);
            long long tot = 0; double sd = 0;
            for (size_t d = 0; d < leaf_hist_[w].size(); ++d) tot += leaf_hist_[w][d], sd += (double)d * leaf_hist_[w][d];
            std::fprintf(stderr, " n %lld mean depth %.1f |", tot, tot ? sd / tot : 0.0);
            for (size_t d = 0; d < leaf_hist_[w].size(); ++d) if (leaf_hist_[w][d]) std::fprintf(stderr, " %zu:%lld", d, leaf_hist_[w][d]);
            std::fprintf(stderr, "\n");
        }
    }
    bool activate(const Node& node) {
        std::vector<SegPtr> chain;
        for (SegPtr s = node.path; s; s = s->parent) chain.push_back(s);
        std::reverse(chain.begin(), chain.end());
        if (!prop_base_ok_) reset_to_root();
        size_t k = 0;
        while (k < stack_.size() && k < chain.size() && stack_[k].first == chain[k]) ++k;
        if (k < stack_.size()) {
            prop_.undo(stack_[k].second);
            stack_.resize(k);
        }
        prop_holds_node_ = false;
        sym_seg_ = nullptr;
        node_orbits_ = StabilizerOrbits{};
        size_t last_lev = prop_.level();
        for (; k < chain.size(); ++k) {
            const size_t lev = prop_.level();
            if (!apply(chain[k]->changes, 10)) {
                analyze_failure();
                prop_.undo(lev);
                return false;
            }
            stack_.push_back({chain[k], lev});
            // HiGHS's inference observation: the bound changes the
            // branching's propagation made
            if (k + 1 == chain.size()) last_lev = lev;
            if (!opt_.inference_symmetry && k + 1 == chain.size() && node.branch_j >= 0 && pc_.hybrid())
                pc_.add_inference(node.branch_j, node.branch_up,
                                  (double)std::max<long long>(0, (long long)(prop_.level() - lev) - (long long)chain[k]->changes.size()));
        }
        prop_holds_node_ = true;
        const bool sym_ok = !(sym_ && opt_.symmetry && tb_.jobs() == 0) || symmetry_fixing(node, chain);
        // HiGHS (evaluateNode): the observation counts the orbital fixings too
        if (opt_.inference_symmetry && !chain.empty() && node.branch_j >= 0 && pc_.hybrid())
            pc_.add_inference(node.branch_j, node.branch_up,
                              (double)std::max<long long>(0, (long long)(prop_.level() - last_lev) - (long long)chain.back()->changes.size()));
        return sym_ok;
    }

    // Orbitopal fixing on the orbitopes the node's branchings touched, then
    // orbital fixing over the stabilizer of its branchings (HighsSearch's
    // order), repeated while propagation adds fixings. The fixings form a
    // segment the node's children inherit (sym_seg_; derived: conflict
    // analysis leaves them out). false: the node is empty.
    StabilizerOrbits node_orbits_;   // the active node's stabilizer orbits (symmetry_fixing)
    // A strong-branching child's domain, as HiGHS's strongBranch: the
    // branching propagated from the node's domain, then orbital fixing over
    // the node's orbits where the branching keeps them valid (a binary
    // branched down, or a column no permutation moves:
    // orbitsValidInChildNode). inde_k18: HiGHS gets 3.3x fewer nodes from
    // its symmetry handling, ours ~nothing - our children were scored on
    // the single bound change alone.
    bool sb_child_domain(int j, bool up, double cl, double cu, std::vector<std::tuple<int, double, double>>& extra, bool& sym) {
        if (!prop_holds_node_) return true;
        const size_t lev = prop_.level();
        double lo = up ? cl : -INFINITY, hi = up ? INFINITY : cu;
        bool ok = prop_.change(&j, &lo, &hi, 1, 10);
        bool sym_fixed = false;   // orbital fixings are no implication of the bounds: no conflict from them
        if (ok && sym_ && opt_.symmetry && !node_orbits_.orbitCols.empty()) {
            const Symmetries& S = *sym_;
            const bool moved = !S.columnPosition.empty() && S.columnPosition[j] >= 0;
            const bool binary = P_.integer[j] && root_lb_[j] == 0.0 && root_ub_[j] == 1.0;
            if (!moved || (binary && !up)) {
                std::vector<std::pair<int, double>> fix;
                for (int round = 0; round < 10 && ok; ++round) {
                    fix.clear();
                    const double* l = prop_.lb().data();
                    const double* u = prop_.ub().data();
                    if (!orbital_fixing(node_orbits_, l, u, fix)) {
                        ok = false;
                        break;
                    }
                    std::vector<BoundChange> ch;
                    for (auto [c, v] : fix)
                        if (l[c] != u[c]) ch.push_back(v >= 0.5 ? BoundChange{c, true, 1.0, true} : BoundChange{c, false, 0.0, true});
                    if (ch.empty()) break;
                    ++stats_.sb_orbital_children, stats_.sb_orbital_fixed += (long long)ch.size();
                    sym_fixed = true;
                    ok = apply(ch, 10);
                }
            }
        }
        if (ok) {
            for (int c : prop_.changed_since(lev))
                if (c != j) extra.emplace_back(c, prop_.lb()[c], prop_.ub()[c]);
        } else {
            ++stats_.sb_children_empty;
            // (HiGHS: conflict analysis on an empty strong-branching child;
            // brazil3 went false 'infeasible' with it after orbital fixing)
            if (!sym_fixed) analyze_failure();
        }
        prop_.undo(lev);
        sym = sym_fixed;
        return ok;
    }
    const ChildDomain sb_child_domain_fn_ = [this](int j, bool up, double cl, double cu,
                                                   std::vector<std::tuple<int, double, double>>& extra, bool& sym) {
        return sb_child_domain(j, up, cl, cu, extra, sym);
    };
    // integral strong-branching child LP points better than the incumbent
    // (HiGHS installs them): kept here, offered once the selector has put
    // the node's LP back (try_solution fixes columns by reduced cost)
    std::vector<std::vector<double>> sb_points_;
    std::vector<double> sb_x_;
    const TrialPoint sb_trial_fn_ = [this](const LpRelaxation& L) {
        if (L.objective() >= inc_obj_ - 1e-9 || sb_points_.size() >= 4) return;
        L.x(sb_x_);
        for (int j : P_.int_idx)
            if (std::fabs(sb_x_[j] - std::nearbyint(sb_x_[j])) > opt_.int_tol) return;
        sb_points_.push_back(sb_x_);
    };
    bool symmetry_fixing(const Node& node, const std::vector<SegPtr>& chain) {
        Timer t_sym(*this, "symmetry_fixing");
        const Symmetries& S = *sym_;
        std::vector<int> brcols, stabilized;
        std::vector<char> brup;
        for (const SegPtr& sg : chain)
            if (sg->branch)
                for (const BoundChange& b : sg->changes) brcols.push_back(b.j), brup.push_back(b.up);
        // (no branching: the whole group's orbits, HiGHS's globalOrbits)
        for (size_t t = 0; t < brcols.size(); ++t) {
            const int c = brcols[t];
            if (S.columnPosition.empty() || S.columnPosition[c] < 0) continue;
            const bool binary = P_.integer[c] && root_lb_[c] == 0.0 && root_ub_[c] == 1.0;
            if (brup[t] || !binary) stabilized.push_back(S.columnPosition[c]);
        }
        // the orbitopes' rows in the order the branchings met them
        std::vector<std::vector<int>> orows(S.orbitopes.size());
        std::vector<std::vector<char>> oused(S.orbitopes.size());
        for (int c : brcols) {
            auto it = S.columnToOrbitope.find(c);
            if (it == S.columnToOrbitope.end()) continue;
            const Orbitope& O = S.orbitopes[it->second];
            auto& used = oused[it->second];
            if (used.empty()) used.assign(O.numRows, 0);
            const int r = O.columnToRow.at(c);
            if (!used[r]) used[r] = 1, orows[it->second].push_back(r);
        }
        StabilizerOrbits so;
        if (S.numPerms > 0) so = stabilizer_orbits(S, stabilized, P_, root_lb_.data(), root_ub_.data());
        node_orbits_ = so;   // the strong-branching children's (sb_child_domain)
        if (S.numPerms > 0) {
            if (brcols.empty()) stats_.sym_root_orbit_cols = std::max<long long>(stats_.sym_root_orbit_cols, (long long)so.orbitCols.size());
            ++stats_.sym_orbit_nodes, stats_.sym_node_orbit_cols += (long long)so.orbitCols.size();
            if (so.orbitCols.empty()) ++stats_.sym_orbits_gone;
        }
        const size_t lev = prop_.level();
        std::vector<BoundChange> all;
        std::vector<std::pair<int, double>> fix;
        bool ok = true;
        for (int round = 0; round < 20 && ok; ++round) {
            fix.clear();
            const double* lb = prop_.lb().data();
            const double* ub = prop_.ub().data();
            long long n_orbitope = 0;
            for (size_t o = 0; o < S.orbitopes.size() && ok; ++o)
                if (!orows[o].empty()) ok = orbitope_fixing(S.orbitopes[o], orows[o], lb, ub, fix);
            n_orbitope = (long long)fix.size();
            if (ok && !so.orbitCols.empty()) ok = orbital_fixing(so, lb, ub, fix);
            if (!ok) break;
            // (the same column twice: the first value; a clash empties the node)
            std::vector<BoundChange> ch;
            std::vector<char> seen;
            for (auto [c, v] : fix) {
                if (lb[c] == ub[c]) continue;
                ch.push_back(v >= 0.5 ? BoundChange{c, true, 1.0, true} : BoundChange{c, false, 0.0, true});
            }
            if (ch.empty()) break;
            stats_.sym_orbitope_fixed += std::min<long long>(n_orbitope, (long long)ch.size());
            stats_.sym_orbital_fixed += std::max<long long>(0, (long long)ch.size() - n_orbitope);
            if (!apply(ch, 10)) {
                analyze_failure();
                ok = false;
                break;
            }
            all.insert(all.end(), ch.begin(), ch.end());
        }
        if (!ok) {
            prop_.undo(lev);
            ++stats_.sym_infeasible;
            return false;
        }
        {
            static const bool otrace = std::getenv("FEDMIP_ORB_TRACE") != nullptr;
            if (otrace && brcols.empty()) {
                long long gfix = 0;
                for (int j : P_.int_idx) gfix += root_lb_[j] == root_ub_[j];
                std::fprintf(stderr, "ORBTRACE root-level node depth %d: orbits %zu orbit cols %zu, global fixed ints %lld, orbital fixed %zu\n",
                             node.depth, so.orbitStarts.empty() ? (size_t)0 : so.orbitStarts.size() - 1, so.orbitCols.size(), gfix, all.size());
            }
        }
        if (all.empty()) return true;
        auto seg = std::make_shared<PathSeg>();
        seg->parent = node.path;
        seg->changes = std::move(all);
        stack_.push_back({seg, lev});
        sym_seg_ = seg;
        return true;
    }
    static void path_changes(const Node& node, std::vector<BoundChange>& out) {
        std::vector<const PathSeg*> chain;
        for (const PathSeg* s = node.path.get(); s; s = s->parent.get()) chain.push_back(s);
        out.clear();
        for (auto it = chain.rbegin(); it != chain.rend(); ++it)
            out.insert(out.end(), (*it)->changes.begin(), (*it)->changes.end());
    }

    // ---------------------------------------------- reduced-cost fixing
    // MipSolver._rc_fix: with the root LP's value z, reduced costs d and
    // the cutoff U, an improving solution has x_j <= l + (U - z) / d_j for a
    // column nonbasic at its lower bound l (symmetrically at an upper one);
    // the root domain shrinks, is propagated and becomes the trail's base.
    void install_obj_row() {
        if (!opt_.obj_propagation || obj_row_ >= 0) return;
        std::vector<int> start{0}, col;
        std::vector<double> val;
        for (int j = 0; j < P_.n; ++j)
            if (P_.c[j] != 0.0) col.push_back(j), val.push_back(P_.c[j]);
        // (one column, a makespan's say: its bound, propagated through the rows defining it)
        if (col.empty()) return;
        start.push_back((int)col.size());
        const double lo = -INFINITY, hi = INFINITY;
        prop_.add_rows(1, start.data(), col.data(), val.data(), &lo, &hi);
        obj_row_ = prop_.rows() - 1;
        if (std::isfinite(inc_obj_)) {
            cutoff_changed();
            rc_fix();
        }
    }
    void cutoff_changed() {
        if (obj_row_ < 0 || !std::isfinite(inc_obj_)) return;
        prop_.set_row_hi(obj_row_, cutoff() - P_.offset);
        obj_dirty_ = true;
    }

    void rc_fix() {
        if (!std::isfinite(inc_obj_)) return;
        const double co = cutoff();
        const double gap = co - rc_.z;
        // gap < 0: the bound is at the incumbent, the tree closes it
        const bool use_rc = have_rc_ && gap >= 0;
        if (!use_rc && !obj_dirty_) return;
        const double tol = 1e-9;
        std::vector<double> lb = root_lb_, ub = root_ub_;
        long long count = 0;
        if (use_rc && (int)rc_.lurk_lo.size() == P_.n) {
            const double eps = 1e-9 * (1.0 + std::fabs(co));
            for (int j : P_.int_idx) {
                if (lb[j] == ub[j]) continue;
                if (co < rc_.lurk_lo[j] - eps && ub[j] > 0.0) ub[j] = std::max(0.0, lb[j]), ++count;
                else if (co < rc_.lurk_hi[j] - eps && lb[j] < 1.0) lb[j] = std::min(1.0, ub[j]), ++count;
            }
        }
        for (int j = 0; use_rc && j < P_.n; ++j) {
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
        if (count == 0 && !obj_dirty_) return;
        obj_dirty_ = false;
        stats_.rc_fixed += count;
        prop_.reset(lb.data(), ub.data());
        stack_.clear();
        prop_holds_node_ = false;
        if (!prop_.propagate_all(20)) {
            rc_closed_ = true;   // nothing beats the incumbent anywhere: the solve is over
            prop_base_ok_ = false;
            return;
        }
        prop_.commit();
        root_lb_ = prop_.lb(), root_ub_ = prop_.ub();
        prop_base_ok_ = true;
        long long fixed = 0;
        for (int j = 0; j < P_.n; ++j) fixed += root_lb_[j] == root_ub_[j];
        stats_.rc_fixed_cols = fixed;
    }

    // Reduced-cost fixing on the node LP (as rc_fix on the root's): with
    // its value z and the cutoff U, an integer column nonbasic at its lower
    // bound l with reduced cost d > 0 is at most l + (U - z) / d in every
    // improving solution of the subtree (symmetrically at an upper bound).
    // The tightenings as a path segment below parent, or null when none.
    std::shared_ptr<const Symmetries> sym_;
    SegPtr sym_seg_;   // the activated node's symmetry fixings (null: none)
    SegPtr node_rc_fix(const SegPtr& parent, double z, const std::vector<double>& lb, const std::vector<double>& ub,
                       bool degenerate = false) {
        const double gap = cutoff() - z;
        if (!(gap >= 0)) return nullptr;
        if (degenerate) {
            if (int_mask_.size() != (size_t)P_.n) {
                int_mask_.assign(P_.n, 0);
                for (int j : P_.int_idx) int_mask_[j] = 1;
            }
            stats_.degenerate_duals += lp().degenerate_reduced_costs(int_mask_, rcd_, rcs_);
        } else {
            lp().reduced_costs(rcd_, rcs_);
        }
        const double tol = 1e-9;
        std::vector<BoundChange> ch;
        for (int j : P_.int_idx) {
            if (lb[j] == ub[j]) continue;
            const double d = rcd_[j];
            if (rcs_[j] == 1 && d > tol && std::isfinite(lb[j])) {
                const double nu = std::floor(lb[j] + gap / d + 1e-9);
                if (nu < ub[j] - 0.5) ch.push_back({j, false, std::max(nu, lb[j]), true});
            } else if (rcs_[j] == 2 && d < -tol && std::isfinite(ub[j])) {
                const double nl = std::ceil(ub[j] - gap / (-d) - 1e-9);
                if (nl > lb[j] + 0.5) ch.push_back({j, true, std::min(nl, ub[j]), true});
            }
        }
        if (ch.empty()) return nullptr;
        stats_.node_rc_fixed += (long long)ch.size();
        auto seg = std::make_shared<PathSeg>();
        seg->parent = parent;
        seg->changes = std::move(ch);
        return seg;
    }
    std::vector<double> rcd_;
    std::vector<char> rcs_, int_mask_;

    bool restart_due() const {
        // (reduced-cost fixing with an incumbent, or conflicts' root fixings without one)
        if (!opt_.restart || !((opt_.rc_fixing && std::isfinite(inc_obj_)) || stats_.conflict_global > 0)) return false;
        if (n_int_ == 0 || work_frac() > 0.8 || elapsed() > 0.9 * opt_.time_limit) return false;
        long long fixed = 0;
        for (int j : P_.int_idx) fixed += root_lb_[j] == root_ub_[j];
        return fixed - fixed_before_rc_ >= opt_.restart_min_fixed * n_int_;
    }

    // ------------------------------------------------- conflict analysis
    // HiGHS's conflict analysis (Propagator::analyze_conflict): a failed
    // propagation on the node's domain (before its undo), or a node LP's
    // dual proof, explained by the trail's reasons into conflicts over
    // bound literals, propagated from the shared pool everywhere. The
    // trail's base must be the root domain (a dive's reset one is not:
    // the analysis refuses it). One-literal conflicts tighten the root
    // domain (at the next node), an empty one ends the search.
    std::shared_ptr<ConflictPool> cpool_;
    std::vector<double> dbg_x_;
    double dbg_obj_ = INFINITY;
    void analyze_failure(const int* cols = nullptr, const double* vals = nullptr, int len = 0, double rhs = 0.0) {
        if (!cpool_ || !prop_base_ok_) return;
        const size_t c0 = cpool_->lits.size(), g0 = cpool_->global.size();
        prop_.analyze_conflict(root_lb_.data(), root_ub_.data(), cols, vals, len, rhs);
        const size_t c1 = cpool_->lits.size(), g1 = cpool_->global.size();
        stats_.conflicts = cpool_->added, stats_.conflict_analyses = cpool_->analyses, stats_.conflict_failed = cpool_->failed;
        for (size_t c = c0; c < c1; ++c) stats_.conflict_lits += (long long)cpool_->lits[c].size();
        if (pc_.hybrid() && (c1 > c0 || g1 > g0)) {
            // HiGHS's conflict scores: a literal x >= v (raised lower bound) the up side
            for (size_t c = c0; c < c1; ++c)
                for (const BoundLit& l : cpool_->lits[c]) pc_.add_conflict(l.j, !l.upper);
            for (size_t g = g0; g < g1; ++g) pc_.add_conflict(cpool_->global[g].j, cpool_->global[g].upper);
            pc_.conflict_done();
        }
        if (!dbg_x_.empty() && dbg_obj_ < cutoff() - 1e-6 * (1.0 + std::fabs(dbg_obj_))) {
            // the debug solution improves on the incumbent: no conflict may exclude it
            for (size_t c = c0; c < c1; ++c) {
                bool all = true;
                for (const BoundLit& l : cpool_->lits[c])
                    all = all && (l.upper ? dbg_x_[l.j] <= l.v + 1e-6 : dbg_x_[l.j] >= l.v - 1e-6);
                if (all) std::fprintf(stderr, "DEBUG_SOL: conflict %zu (%zu literals) excludes the debug solution\n", c, cpool_->lits[c].size());
            }
            for (size_t g = g0; g < g1; ++g) {
                const BoundLit& l = cpool_->global[g];
                if (l.upper ? dbg_x_[l.j] > l.v + 1e-6 : dbg_x_[l.j] < l.v - 1e-6)
                    std::fprintf(stderr, "DEBUG_SOL: conflict global bound col %d %s %g excludes the debug solution (%g)\n", l.j,
                                 l.upper ? "<=" : ">=", l.v, dbg_x_[l.j]);
            }
            if (cpool_->infeasible) std::fprintf(stderr, "DEBUG_SOL: conflict analysis proved infeasibility\n");
        }
        if (cpool_->infeasible) rc_closed_ = true;
    }
    // the one-literal conflicts' bounds into the root domain (as rc_fix)
    void apply_global_conflicts() {
        if (!cpool_ || cpool_->global.empty()) return;
        std::vector<double> lb = root_lb_, ub = root_ub_;
        long long count = 0;
        for (const BoundLit& l : cpool_->global) {
            if (l.upper && l.v < ub[l.j]) ub[l.j] = l.v, ++count;
            if (!l.upper && l.v > lb[l.j]) lb[l.j] = l.v, ++count;
        }
        cpool_->global.clear();
        if (count == 0) return;
        stats_.conflict_global += count;
        for (int j = 0; j < P_.n; ++j)
            if (lb[j] > ub[j]) {   // (two conflicts on one column: nothing improving)
                rc_closed_ = true;
                return;
            }
        prop_.reset(lb.data(), ub.data());
        stack_.clear();
        prop_holds_node_ = false;
        if (!prop_.propagate_all(20)) {
            rc_closed_ = true;
            prop_base_ok_ = false;
            return;
        }
        prop_.commit();
        root_lb_ = prop_.lb(), root_ub_ = prop_.ub();
        prop_base_ok_ = true;
    }
    // HiGHS's dual proof constraints: the node LP's proof (Farkas vector,
    // or the duals against the cutoff) as a row over the problem columns,
    // kept when the node's domain violates it (a numerically weak proof is
    // dropped), tiny coefficients folded into its sides through the root
    // bounds and the sides relaxed by rounding; installed in batches
    void learn_proof(int kind) {
        if (opt_.pool_aging ? prop_.pool_live(1) + (long long)proof_lo_.size() >= opt_.proof_max_rows
                            : stats_.proofs >= opt_.proof_max_rows) return;
        const double limit = kind == 1 ? cutoff() : 0.0;
        if (kind == 1 && !std::isfinite(limit)) return;
        std::vector<int> cols;
        std::vector<double> vals;
        double lo, hi;
        static const bool trace = std::getenv("FEDMIP_PROOF_TRACE") != nullptr;
        if (!lp().dual_proof(kind, limit, cols, vals, lo, hi)) {
            if (trace) std::printf("proof kind %d: none (lo %g hi %g, %zu cols)\n", kind, lo, hi, cols.size());
            return;
        }
        double vmax = 0.0;
        for (double a : vals) vmax = std::max(vmax, std::fabs(a));
        size_t w = 0;
        for (size_t k = 0; k < cols.size(); ++k) {
            const int j = cols[k];
            const double a = vals[k];
            if (std::fabs(a) < 1e-9 * vmax) {
                const double t1 = a * root_lb_[j], t2 = a * root_ub_[j];
                if (std::isfinite(t1) && std::isfinite(t2)) {
                    hi -= std::min(t1, t2), lo -= std::max(t1, t2);
                    continue;
                }
            }
            cols[w] = j, vals[w] = a, ++w;
        }
        cols.resize(w), vals.resize(w);
        if (cols.empty()) return;
        // a'x >= b (the finite side; the hi side negated)
        const bool neg = !std::isfinite(lo);
        if (neg && !std::isfinite(hi)) return;
        double b = neg ? -hi : lo;
        if (neg)
            for (double& a : vals) a = -a;
        if (cpool_ && prop_holds_node_) {
            std::vector<double> nv(vals.size());
            for (size_t k = 0; k < vals.size(); ++k) nv[k] = -vals[k];
            analyze_failure(cols.data(), nv.data(), (int)cols.size(), -b);
        }
        // Conflict reduction (HiGHS's dual proof analysis, simplified): the
        // columns whose node bounds lower the maximum activity, largest
        // reduction first, until the maximum falls below b; the others are
        // relaxed to their root bounds: sum_S a x >= b - sum_{not S} max_root,
        // short, globally valid and violated at the node
        const std::vector<double>& l = prop_.lb();
        const std::vector<double>& u = prop_.ub();
        double gmax = 0.0, mag = std::fabs(b);
        std::vector<std::pair<double, int>> red;   // (reduction, position)
        std::vector<char> must(cols.size(), 0);
        for (size_t k = 0; k < cols.size(); ++k) {
            const int j = cols[k];
            const double a = vals[k];
            const double gm = a > 0 ? a * root_ub_[j] : a * root_lb_[j];
            const double lm = a > 0 ? a * u[j] : a * l[j];
            if (!std::isfinite(lm)) return;   // the node cannot bound it either
            mag += std::fabs(lm);
            if (!std::isfinite(gm)) {
                must[k] = 1;   // unbounded at the root: it stays
                continue;
            }
            gmax += gm;
            if (gm - lm > 0) red.push_back({gm - lm, (int)k});
        }
        const double tol = 1e-9 * (1.0 + mag);
        double lmax = 0.0;   // the maximum with S at node bounds (must + chosen), the rest at root ones
        for (size_t k = 0; k < cols.size(); ++k)
            if (must[k]) lmax += vals[k] > 0 ? vals[k] * u[cols[k]] : vals[k] * l[cols[k]];
        lmax += gmax;
        std::sort(red.begin(), red.end(), [](auto& x, auto& y) { return x.first > y.first; });
        std::vector<char> inS(must);
        double rest = gmax;   // the root maximum of the columns not in S
        for (auto [d, k] : red) {
            if (lmax < b - 1e3 * tol) break;
            inS[k] = 1, lmax -= d;
            rest -= vals[k] > 0 ? vals[k] * root_ub_[cols[k]] : vals[k] * root_lb_[cols[k]];
        }
        if (!(lmax < b - 1e3 * tol)) {
            if (trace) std::printf("proof kind %d: not violated, %zu cols, max %g b %g\n", kind, cols.size(), lmax, b);
            ++stats_.proofs_rejected;
            return;
        }
        if (pc_.hybrid()) {
            // HiGHS's conflict scores from the proof's reason: the integer
            // columns whose node bound tightening the violation needs (a
            // lowered upper bound: the down side; a raised lower one: up)
            bool any = false;
            for (size_t k = 0; k < cols.size(); ++k) {
                if (!inS[k] || must[k] || !P_.integer[cols[k]]) continue;
                const int j = cols[k];
                pc_.add_conflict(j, !(vals[k] > 0)), any = true;   // a > 0: its ub came down
                (void)j;
            }
            if (any) pc_.conflict_done();
        }
        std::vector<int> sc;
        std::vector<double> sv;
        for (size_t k = 0; k < cols.size(); ++k)
            if (inS[k]) sc.push_back(cols[k]), sv.push_back(vals[k]);
        if ((double)sc.size() > 10.0 + opt_.proof_max_share * P_.n) {
            if (trace) std::printf("proof kind %d: %zu of %zu cols, too long (n %d)\n", kind, sc.size(), cols.size(), P_.n);
            ++stats_.proofs_rejected;
            return;
        }
        if (trace) std::printf("proof kind %d: kept %zu of %zu cols\n", kind, sc.size(), cols.size());
        cols.swap(sc), vals.swap(sv);
        lo = b - rest - tol, hi = INFINITY;
        for (size_t k = 0; k < cols.size(); ++k) proof_col_.push_back(cols[k]), proof_val_.push_back(vals[k]);
        proof_start_.push_back((int)proof_col_.size());
        proof_lo_.push_back(lo), proof_hi_.push_back(hi);
        ++stats_.proofs;
        if ((int)proof_lo_.size() >= opt_.conflict_batch) install_proofs();
    }
    std::vector<int> proof_start_{0}, proof_col_;
    std::vector<double> proof_val_, proof_lo_, proof_hi_;
    void install_proofs() {
        if (proof_lo_.empty()) return;
        prop_.add_rows((int)proof_lo_.size(), proof_start_.data(), proof_col_.data(), proof_val_.data(),
                       proof_lo_.data(), proof_hi_.data(), opt_.pool_aging ? 1 : 0);
        proof_start_.assign(1, 0), proof_col_.clear(), proof_val_.clear(), proof_lo_.clear(), proof_hi_.clear();
    }

    // MipSolver._time_branch: the job whose LP assignment is most spread
    // (1 - its largest share, above time_branch_min_spread), theta its LP
    // mean start; late / early: its open columns starting after / at or
    // before theta, mass_left the LP mass at or before theta. False when no
    // job qualifies or a side would be empty.
    bool time_branch(const std::vector<double>& x, const std::vector<double>& lb, const std::vector<double>& ub,
                     std::vector<int>& late, std::vector<int>& early, double& mass_left) const {
        double best = opt_.time_branch_min_spread;
        int bj = -1;
        for (int k = 0; k < tb_.jobs(); ++k) {
            double tot = 0.0, mx = -INFINITY;
            for (int e = tb_.job_start[k]; e < tb_.job_start[k + 1]; ++e) {
                const double v = x[tb_.job_cols[e]];
                tot += v, mx = std::max(mx, v);
            }
            if (tot <= 1e-9) continue;
            const double spread = 1.0 - mx / tot;
            if (spread > best + 1e-9) best = spread, bj = k;   // (tolerances: ties break by job order)
        }
        if (bj < 0) return false;
        double tot = 0.0, mean = 0.0;
        for (int e = tb_.job_start[bj]; e < tb_.job_start[bj + 1]; ++e) {
            const int j = tb_.job_cols[e];
            const double v = std::max(x[j], 0.0);
            tot += v, mean += v * tb_.start[j];
        }
        const double theta = mean / tot;
        late.clear(), early.clear();
        double left = 0.0;
        for (int e = tb_.job_start[bj]; e < tb_.job_start[bj + 1]; ++e) {
            const int j = tb_.job_cols[e];
            const bool after = tb_.start[j] > theta + 1e-9;
            if (!after) left += std::max(x[j], 0.0);
            if (!(ub[j] > lb[j])) continue;
            (after ? late : early).push_back(j);
        }
        if (late.empty() || early.empty()) return false;
        mass_left = left / tot;
        return true;
    }

    // -------------------------------------------------------- the search
    void fractional(const std::vector<double>& x, std::vector<int>& out) const {
        out.clear();
        for (int j : P_.int_idx)
            if (std::fabs(x[j] - std::nearbyint(x[j])) > opt_.int_tol) out.push_back(j);
    }

    void log_progress(long long nodes, size_t open, double best_bound) {
        if (!opt_.verbose || !cb_.log) return;
        const auto now = Clock::now();
        if (secs(now - last_log_) < opt_.log_interval) return;
        last_log_ = now;
        char buf[256];
        char inc[64] = "-";
        if (std::isfinite(inc_obj_)) std::snprintf(inc, sizeof inc, "%.6g", P_.reported(inc_obj_));
        std::snprintf(buf, sizeof buf, "nodes %lld open %zu bound %.6g incumbent %s lp its %lld", nodes, open,
                      P_.reported(best_bound), inc, total_iterations());
        cb_.log(buf);
    }

    SearchResult search(double root_obj) {
        std::vector<Node> heap;
        heap_ = &heap;
        std::fill(qc_.up.begin(), qc_.up.end(), 0), std::fill(qc_.down.begin(), qc_.down.end(), 0);
        Later later;
        auto push = [&](Node&& nd) {
            queue_count(nd, +1);
            heap.push_back(std::move(nd));
            std::push_heap(heap.begin(), heap.end(), later);
        };
        long long seq = 0, nodes = 0, stored = 0;
        push(Node{root_obj, 0, seq++, nullptr, root_basis_});
        if (root_basis_) ++stored;
        std::unique_ptr<Node> nxt;   // a plunge child: the LP continues from its parent
        std::string status = "optimal";
        std::vector<double> x, y, lb, ub;
        std::vector<int> frac;
        last_log_ = Clock::now();
        install_obj_row();
        // debug: a known solution (FEDMIP_DEBUG_SOL, model order) followed through the tree
        static std::vector<double> dbg_x;
        if (dbg_x.empty())
            if (const char* f = std::getenv("FEDMIP_DEBUG_SOL"))
                if (FILE* fp = std::fopen(f, "r")) {
                    double v;
                    while (std::fscanf(fp, "%lf", &v) == 1) dbg_x.push_back(v);
                    std::fclose(fp);
                }
        const bool dbg_on = (int)dbg_x.size() == P_.n;
        double dbg_obj = P_.offset;   // (node LP values carry the offset)
        if (dbg_on) for (int j = 0; j < P_.n; ++j) dbg_obj += P_.c[j] * dbg_x[j];
        auto dbg_in = [&](const std::vector<double>& l, const std::vector<double>& u) {
            if (!dbg_on) return false;
            for (int j = 0; j < P_.n; ++j)
                if (dbg_x[j] < l[j] - 1e-6 || dbg_x[j] > u[j] + 1e-6) return false;
            return true;
        };
        if (dbg_on) std::fprintf(stderr, "DEBUG_SOL tree start: obj %.9g, in global bounds %d\n", dbg_obj,
                                 (int)dbg_in(prop_.lb(), prop_.ub()));
        if (dbg_on) dbg_x_ = dbg_x, dbg_obj_ = dbg_obj;
#ifdef FEDLP_PROFILE
        double next_sample = 0;
#endif
        std::shared_ptr<const LpState> last_basis;   // the node before's saved basis (transitions)
        while (!heap.empty() || nxt) {
            if (cpool_ && !cpool_->global.empty()) apply_global_conflicts();
            if (cpool_ && cpool_->infeasible) rc_closed_ = true;
            if (rc_closed_) {
                heap.clear(), nxt.reset();
                break;
            }
            double best_bound = INFINITY;
            if (!heap.empty()) best_bound = heap.front().bound;
            if (nxt) best_bound = std::min(best_bound, nxt->bound);
#ifdef FEDLP_PROFILE
            if (cb_.sample && elapsed() >= next_sample) {
                double unresolved;
                unresolved_open(unresolved);
                cb_.sample(nodes, std::min(best_bound, unresolved), heap.size() + (nxt ? 1 : 0));
                next_sample = elapsed() + 1.0;
            }
#endif
            if (gap_closed(best_bound)) break;
            if (elapsed() > opt_.time_limit) {
                status = "time_limit";
                break;
            }
            // a sub-MIP's budget is its work (RENS on neos-933966: 9 s of work
            // given, 28 s taken: the tree stopped only on the wall clock)
            if (opt_.stop_at_work_limit && opt_.work_limit > 0 && work_frac() >= 1.0) {
                status = "time_limit";
                break;
            }
            poll();
            if (opt_.restart && nodes && nodes <= opt_.restart_tree_nodes && nodes % 25 == 0 && restart_due()) {
                // new incumbents fixed enough by reduced cost: the caller
                // starts over on the smaller problem; the open nodes' best
                // bound stays valid
                stats_.tree_restart_at = nodes;
                stats_.nodes = nodes;
                double ubound;
                if (unresolved_open(ubound) > 0) best_bound = std::min(best_bound, ubound);
                return {"restart", best_bound};
            }
            if (nodes >= opt_.node_limit) {
                status = "node_limit";
                break;
            }
            Node node;
            bool warm;
            if (nxt) {
                node = std::move(*nxt), warm = true;
                nxt.reset();
                ++plunge_len_;
            } else {
                plunge_len_ = 0;
                std::pop_heap(heap.begin(), heap.end(), later);
                node = std::move(heap.back());
                heap.pop_back();
                queue_count(node, -1);
                warm = false;
                ++stats_.queue_nodes;
                // the learned rows age at each node from the queue (HiGHS
                // ages its cut pool, where dual proofs go as conflict cuts,
                // there; its conflict pool only past the soft limit)
                if (opt_.pool_aging) {
                    prop_.age_pool(1, opt_.pool_age_limit, opt_.pool_soft_limit);
                }
                // (HiGHS ages its conflict pool at every node it evaluates)
                if (cpool_) cpool_->age_all(5 * opt_.pool_age_limit, opt_.pool_soft_limit);
            }
            if (node.basis) --stored;
            bool dbg_path = false;
            if (dbg_on) {
                static std::vector<BoundChange> pc;
                path_changes(node, pc);
                dbg_path = true;
                for (const BoundChange& b : pc)
                    if (b.up ? dbg_x[b.j] < b.v - 1e-6 : dbg_x[b.j] > b.v + 1e-6) dbg_path = false;
                if (dbg_path && node.bound >= cutoff())
                    std::fprintf(stderr, "DEBUG_SOL: node (path holds it) pruned by its bound %.9g >= cutoff %.9g\n", node.bound, cutoff());
            }
            if (node.bound >= cutoff()) {
                ++stats_.pruned_nodes;
                leaf(0, node.depth);
                continue;
            }
            ++nodes;
#ifdef FEDLP_PROFILE
            stats_.nodes = nodes;
#endif
            if (!activate(node)) {
                leaf(1, node.depth);
                if (node.branch_j >= 0 && pc_.hybrid()) pc_.add_cutoff(node.branch_j, node.branch_up);
                ++stats_.infeasible_nodes;
                if (dbg_on && dbg_in(prop_.lb(), prop_.ub()))
                    std::fprintf(stderr, "DEBUG_SOL: node %lld depth %d (holding it) infeasible on activation\n", nodes, node.depth);
                continue;
            }
            lb = prop_.lb(), ub = prop_.ub();
            const bool dbg_here = dbg_on && dbg_in(lb, ub);
            if (dbg_path && !dbg_here) {
                int bad = -1;
                for (int jj = 0; jj < P_.n && bad < 0; ++jj)
                    if (dbg_x[jj] < lb[jj] - 1e-6 || dbg_x[jj] > ub[jj] + 1e-6) bad = jj;
                std::fprintf(stderr, "DEBUG_SOL: node %lld depth %d path holds it, propagation drops it (col %d sol %.6g in [%.6g, %.6g]), cutoff %.9g\n",
                             nodes, node.depth, bad, dbg_x[bad], lb[bad], ub[bad], cutoff());
            }
            SearchStats::Transition& tr = stats_.transitions[warm ? 0 : node.basis && node.basis == last_basis ? 1 : 2];
            last_basis = node.basis;
            const auto tr_t0 = Clock::now();
            sync_lp(prop_, lp());
            if (!warm && node.basis) {
                if (opt_.cut_age_restore) restore_tight_rows(*node.basis);
                lp().set_state(*node.basis, Restore::queue);
            }
            const auto tr_t1 = Clock::now();
            const long long tr_i0 = lp().iterations();
            int st;
            // the dual stops once the node's LP value provably passes the
            // cutoff (HiGHS's objective bound): the node is pruned either way
            if (opt_.node_objective_limit) lp().set_objective_limit(cutoff());
            {
                Timer t(*this, "node_lp");
#ifdef FEDLP_PROFILE
                LpRelaxation::FtranPhaseScope ftran_phase(lp(), LpRelaxation::FtranPhase::node_lp);
#endif
                static const bool trace = std::getenv("FEDMIP_NODE_TRACE") != nullptr;
                const long long i0 = lp().iterations(), d0 = lp().dual_iterations();
                if (opt_.perturb_switch_its > 0 && !perturb_switched_) {
                    st = lp().solve(opt_.perturb_switch_its, deadline_);
                    if (st == LP_ITERATION_LIMIT && !past_deadline()) {
                        // mode 0 crawling on a degenerate LP (neos-933966: a
                        // child of the root 59 k pivots unfinished, 6 k under
                        // HiGHS's perturbation)
                        perturb_switched_ = true, ++stats_.perturb_switches;
                        lp().options().dual_perturb_mode = opt_.perturb_switch_mode;
                        st = lp().solve(0, deadline_);
                    }
                } else {
                    st = lp().solve(opt_.node_cold_cap, deadline_);
                }
                // a warm node LP past node_cold_cap pivots (3x the cold root
                // LP's, at least 5000) goes on cold from a crash basis, as the
                // root's cut re-solves do: a RENS sub-MIP of neos-933966 had a
                // node of 119 k warm pivots where the same LP takes 4.3 k cold
                if (opt_.node_cold_cap > 0 && st == LP_ITERATION_LIMIT && !past_deadline()) {
                    ++stats_.node_lps_cold;
                    lp().invalidate_basis();
                    st = lp().solve(0, deadline_);
                }
                // debugging: a node LP past FEDMIP_NODELP_PROBE pivots re-solved
                // cold (warm start or the LP itself?) and dumped (FEDMIP_NODELP_DUMP)
                if (const char* pr = std::getenv("FEDMIP_NODELP_PROBE"); pr && lp().iterations() - i0 > std::atoll(pr)) {
                    if (const char* dump = std::getenv("FEDMIP_NODELP_DUMP")) {
                        MipModel D = with_cut_rows(P_, lp());
                        D.lb = lb, D.ub = ub;
                        D.finish();
                        write_mps(D, dump);
                    }
                    const double z = lp().objective();
                    const long long c0 = lp().iterations();
                    lp().invalidate_basis();
                    const int st2 = lp().solve(0, deadline_);
                    std::fprintf(stderr, "NODELP node %lld: warm %lld pivots obj %.9g | cold st %d %lld pivots obj %.9g\n", nodes,
                                 c0 - i0, z, st2, lp().iterations() - c0, lp().objective());
                }
                if (trace)
                    std::fprintf(stderr, "node %lld depth %d warm %d basis %d st %d its %lld dual %lld\n", nodes, node.depth,
                                 (int)warm, (int)(bool)node.basis, st, lp().iterations() - i0, lp().dual_iterations() - d0);
            }
            ++tr.lps, tr.pivots += lp().iterations() - tr_i0;
            tr.refactors += lp().solver_ref().stats().refactors;   // (the last solve's: each solve resets them)
            tr.restore_seconds += std::chrono::duration<double>(tr_t1 - tr_t0).count();
            tr.seconds += std::chrono::duration<double>(Clock::now() - tr_t1).count();
            static const bool check_cutoff = std::getenv("FEDMIP_CHECK_CUTOFF") != nullptr;
            if (st == LP_CUTOFF && check_cutoff) {   // debug: the cutoff against the LP's optimum
                const double cut = cutoff();
                lp().set_objective_limit(INFINITY);
                const int s2 = lp().solve(0, deadline_);
                if (s2 == LP_OPTIMAL && lp().objective() < cut - 1e-6 * (1.0 + std::fabs(cut)))
                    std::fprintf(stderr, "CHECK_CUTOFF: node %lld depth %d pruned at cutoff %.9g, LP optimum %.9g\n", nodes,
                                 node.depth, cut, lp().objective());
                lp().set_objective_limit(cut);
                st = LP_CUTOFF;
            }
            if (dbg_here && (st == LP_CUTOFF || st == LP_INFEASIBLE))
                std::fprintf(stderr, "DEBUG_SOL: node %lld depth %d (holding it) LP status %d, cutoff %.9g\n", nodes, node.depth, st, cutoff());
            if (st == LP_CUTOFF) {
                leaf(2, node.depth);
                if (node.branch_j >= 0 && pc_.hybrid()) pc_.add_cutoff(node.branch_j, node.branch_up);
                if (opt_.dual_proofs >= 2) learn_proof(1);
                lp().set_objective_limit(INFINITY);
                ++stats_.pruned_nodes, ++stats_.lp_cutoffs;
                continue;
            }
            if (st != LP_OPTIMAL && st != LP_INFEASIBLE && past_deadline()) {
                lp().set_objective_limit(INFINITY);
                push(std::move(node));   // still open: its bound stands
                status = "time_limit";
                break;
            }
            static const bool fail_trace = std::getenv("FEDMIP_LPFAIL_TRACE") != nullptr;
            const int st_warm = st;
            const fedlp::Stats warm_stats = fail_trace ? lp().solver_ref().stats() : fedlp::Stats{};
            if (st != LP_OPTIMAL && st != LP_INFEASIBLE) {
                lp().set_objective_limit(INFINITY);
                lp().crash();
                Timer t(*this, "node_lp");
#ifdef FEDLP_PROFILE
                LpRelaxation::FtranPhaseScope ftran_phase(lp(), LpRelaxation::FtranPhase::node_lp);
#endif
                st = lp().solve(0, deadline_);
                if (st != LP_OPTIMAL && st != LP_INFEASIBLE && past_deadline()) {
                    push(std::move(node));
                    status = "time_limit";
                    break;
                }
            }
            lp().set_objective_limit(INFINITY);
            if ((opt_.inject_lp_fail_every > 0 || !opt_.inject_lp_fail_nodes.empty()) && inject_lp_fail(nodes)) st = LP_NUMERICAL;
            if (st == LP_INFEASIBLE) {
                leaf(3, node.depth);
                ++stats_.infeasible_nodes;
                if (node.branch_j >= 0 && pc_.hybrid()) pc_.add_cutoff(node.branch_j, node.branch_up);
                if (opt_.dual_proofs >= 1) learn_proof(0);
                continue;
            }
            if (st != LP_OPTIMAL) {
                // the LP failed (numerics): the node keeps its parent's bound,
                // which is valid, and is split on an open integer column -
                // the widest of finite range, else (a chain of failures
                // bounded by the depth) one unbounded on a side - at an
                // integer pivot p with l <= p < u: x <= p | x >= p + 1, both
                // strictly inside the node's domain. With none to split the
                // node is an unresolved leaf.
                ++stats_.lp_failures;
                if (fail_trace) {
                    // the warm attempt and the cold retry: status, pivots, why the dual stopped
                    const fedlp::Stats& c = lp().solver_ref().stats();
                    std::fprintf(stderr,
                                 "LPFAIL node %lld depth %d rows %d | warm st %d nx %d its %lld dual_exit %d dual_st %d uncert %lld "
                                 "refac %lld stab %lld repairs %lld | cold st %d nx %d its %lld ph1 %lld dual_exit %d dual_st %d "
                                 "uncert %lld refac %lld stab %lld repairs %lld\n",
                                 nodes, node.depth, lp().rows(), st_warm, warm_stats.numerical_exit, warm_stats.iterations, warm_stats.dual_exit,
                                 warm_stats.dual_status, warm_stats.uncertified_infeasible, warm_stats.refactors,
                                 warm_stats.stability_refactors, warm_stats.basis_repairs, st, c.numerical_exit, c.iterations, c.phase1_iterations,
                                 c.dual_exit, c.dual_status, c.uncertified_infeasible, c.refactors, c.stability_refactors,
                                 c.basis_repairs);
                }
                int jw = -1, ju = -1;
                double wmax = -1.0;
                for (int j : P_.int_idx) {
                    if (!(ub[j] > lb[j])) continue;
                    const double w = ub[j] - lb[j];
                    if (std::isfinite(w)) {
                        if (w > wmax) wmax = w, jw = j;
                    } else if (ju < 0) {
                        ju = j;
                    }
                }
                if (jw < 0 && ju >= 0 && node.depth < 64 + 2 * (int)P_.int_idx.size()) jw = ju;
                if (dbg_here) std::fprintf(stderr, "DEBUG_SOL: node %lld (holding it) LP failed, status %d\n", nodes, st);
                if (jw < 0) {
                    add_unresolved(node.bound);
                    continue;
                }
                const double l = std::ceil(lb[jw] - 1e-9), u = std::floor(ub[jw] + 1e-9);
                double p;
                if (std::isfinite(l) && std::isfinite(u)) p = std::floor(0.5 * (l + u));
                else if (std::isfinite(l)) p = l;
                else if (std::isfinite(u)) p = u - 1;
                else p = 0.0;   // free in both directions
                if (!(p >= l && p < u) || !std::isfinite(p)) {   // (no integer split inside: unresolved)
                    add_unresolved(node.bound);
                    continue;
                }
                for (int side = 0; side < 2; ++side) {
                    auto seg = std::make_shared<PathSeg>();
                    seg->parent = node.path;
                    seg->changes.push_back(side ? BoundChange{jw, true, p + 1} : BoundChange{jw, false, p});   // x >= p + 1 | x <= p
                    seg->branch = true;
                    push(Node{node.bound, node.depth + 1, seq++, seg, nullptr, -1, false, 0.0, node.parent_obj});
                }
                continue;
            }
            double lp_obj = lp().objective();
            double obj = round_bound(lp_obj);
            if (dbg_here && lp_obj > dbg_obj + 1e-6 * (1.0 + std::fabs(dbg_obj)))
                std::fprintf(stderr, "DEBUG_SOL: node %lld depth %d (holding it) LP value %.9g above the solution's %.9g (cuts %d)\n",
                             nodes, node.depth, lp_obj, dbg_obj, lp().cut_count());
            if (node.pred_kind >= 0 && std::isfinite(node.parent_obj) && std::isfinite(node.pred_gain)) {
                const int k = node.pred_kind;
                const double actual = lp_obj - node.parent_obj, tol = 1e-6 * (1.0 + std::fabs(actual));
                ++stats_.pred_n[k];
                stats_.pred_gain[k] += node.pred_gain, stats_.pred_actual[k] += actual;
                stats_.pred_abs_err[k] += std::fabs(actual - node.pred_gain);
                stats_.pred_above[k] += actual > node.pred_gain + tol;
                stats_.pred_below[k] += actual < node.pred_gain - tol;
            }
            if (node.branch_j >= 0 && std::isfinite(node.parent_obj))
                pc_.update(node.branch_j, node.branch_up, lp_obj - node.parent_obj, node.branch_change);
            if (obj >= cutoff()) {
                leaf(4, node.depth);
                if (node.branch_j >= 0 && pc_.hybrid()) pc_.add_cutoff(node.branch_j, node.branch_up);
                ++stats_.pruned_nodes;
                continue;
            }
            lp().x(x);
            fractional(x, frac);
            if (frac.empty()) {
                integral_point(x, obj, lb, ub);
                continue;
            }
            // cut rows age while slack; aged ones leave the LP in batches
            // (HiGHS's LP ageing: node LPs stay near the model's size) into
            // a stash, from which violated ones come back
            if (cut_period_ < opt_.tree_cut_frequency) cut_period_ = opt_.tree_cut_frequency;
            // (queue nodes under the adaptive period too: where separation
            // rarely raises the bound it backs off; kasai's 2.3 k nodes
            // against 56 k without it)
            const bool sep_queue = cb_.separate && opt_.tree_cut_queue && !warm && node.depth <= opt_.tree_cut_max_depth &&
                                   (queue_nodes_++ % std::max<long long>(1, cut_period_)) == 0;
            const bool separate_here = sep_queue || (cb_.separate && opt_.tree_cut_frequency && node.depth <= opt_.tree_cut_max_depth &&
                                                     nodes % cut_period_ == 0);
            if (opt_.cut_age_limit > 0 && lp().cut_count() > 0) {
                lp().age_cuts();
                // in batches, and only where cuts are separated: every row
                // change rebuilds the LP and refactorises
                if ((separate_here || nodes % 64 == 0) &&
                    lp().aged_count(opt_.cut_age_limit) >= std::max(32, lp().cut_count() / 20)) {
                    // rows tight in an open node's stored basis stay: removed,
                    // the basis no longer maps and the node starts from the
                    // current one (neos-1445765: queue nodes 239 -> 486 pivots)
                    std::vector<char> pinned;
                    const bool pin_rows = opt_.cut_age_pin && !opt_.cut_age_restore;
                    if (pin_rows) {
                        const std::vector<long long>& ids = lp().cut_ids();
                        pinned.assign(ids.size(), 0);
                        const int m0 = lp().base_rows();
                        std::unordered_map<long long, size_t> pos;   // (ids out of order once rows come back)
                        for (size_t b = 0; b < ids.size(); ++b) pos.emplace(ids[b], b);
                        auto pin = [&](const Node& nd) {
                            if (!nd.basis || !nd.basis->cut_ids) return;
                            const std::vector<long long>& old = *nd.basis->cut_ids;
                            if ((size_t)m0 + old.size() > nd.basis->status.size()) return;
                            for (size_t a = 0; a < old.size(); ++a)
                                if (nd.basis->status[m0 + a] != 0)
                                    if (auto it = pos.find(old[a]); it != pos.end()) pinned[it->second] = 1;
                        };
                        // every open node's basis (the default): the counts kept by
                        // store_basis, no walk over the open list
                        if ((size_t)std::max(0, opt_.cut_age_pin_nodes) >= heap.size()) {
                            for (size_t b = 0; b < ids.size(); ++b)
                                if (pin_cnt_->count(ids[b])) pinned[b] = 1;
                            if (nxt) pin(*nxt);
                        } else {
                        // only the nodes next in line (best bound): with many open
                        // nodes almost every row is tight in some basis, nothing
                        // aged out and the cap stopped new cuts (mik)
                        std::vector<const Node*> best;
                        for (const Node& nd : heap)
                            if (nd.basis) best.push_back(&nd);
                        const size_t k = std::min<size_t>(best.size(), (size_t)std::max(0, opt_.cut_age_pin_nodes));
                        std::partial_sort(best.begin(), best.begin() + k, best.end(),
                                          [](const Node* a, const Node* b) { return a->bound < b->bound; });
                        for (size_t t = 0; t < k; ++t) pin(*best[t]);
                        if (nxt) pin(*nxt);
                        }
                    }
                    std::vector<long long> gone_ids;
                    std::vector<LpRow> gone = lp().remove_aged(opt_.cut_age_limit, pin_rows ? &pinned : nullptr, &gone_ids);
                    stats_.cuts_aged += (long long)gone.size();
                    for (size_t k = 0; k < gone.size(); ++k) stash_push(std::move(gone[k]), gone_ids[k]);
                    stash_trim(20000);
                }
            }
            // cuts in the tree: globally valid rows appended to the LP (the
            // stash's violated ones, and new ones every tree_cut_frequency
            // nodes, or at every node from the queue), the node re-solved (a
            // failed re-solve keeps the cut-free values, still a valid bound)
            // (tree_cut_max_rows bounds the cut rows in the LP at a time: with
            // ageing the LP sheds slack ones and separation goes on; without,
            // it ends once that many are in). The stash is looked at only
            // there too: checked at every node it churned rows in and out
            // (neos5: 148 k each way in 60 s).
            if (sep_queue && std::getenv("FEDMIP_TREE_SEP_TRACE"))
                std::fprintf(stderr, "queue node %lld: cut rows %d cap %lld aged %d period %lld\n", nodes, lp().cut_count(), cut_cap_,
                             opt_.cut_age_limit > 0 ? lp().aged_count(opt_.cut_age_limit) : -1, cut_period_);
            bool node_done = false;   // pruned, infeasible or integral by the cuts
            const double first_obj = lp_obj;
            const int sep_rounds = sep_queue ? std::max(1, opt_.tree_cut_rounds) : 1;
            for (int sr = 0; sr < sep_rounds && separate_here && (long long)lp().cut_count() < cut_cap_; ++sr) {
                std::vector<LpRow> rows;
                std::vector<long long> back_ids;   // (the stashed rows', first in rows)
                const long long ws0 = work_now();
                {
                    Timer t(*this, "tree_cuts");
                    // stashed rows violated at x come back first
                    for (size_t k = 0; k < stash_.size() && rows.size() < 50;) {
                        const LpRow& r = stash_[k];
                        double act = 0.0, nrm = 0.0;
                        for (size_t t = 0; t < r.cols.size(); ++t) act += r.coef[t] * x[r.cols[t]], nrm += r.coef[t] * r.coef[t];
                        // back only when clearly violated (efficacy): rows hovering at
                        // their bound went out and in again every few nodes (neos5)
                        const double viol = std::max(r.lo - act, act - r.hi);
                        if (viol > 1e-5 * std::sqrt(std::max(nrm, 1e-12)) + 1e-9) {
                            long long id;
                            rows.push_back(stash_take(k, &id)), back_ids.push_back(id);
                            ++stats_.cuts_readded;
                        } else {
                            ++k;
                        }
                    }
                    {
                        std::vector<LpRow> fresh = cb_.separate(x);
                        ++stats_.tree_cut_calls;
                        const long long room = cut_cap_ - (long long)lp().cut_count() - (long long)rows.size();
                        if ((long long)fresh.size() > room) fresh.resize(std::max(0LL, room));
                        stats_.tree_cuts += (long long)fresh.size();
                        for (LpRow& r : fresh) rows.push_back(std::move(r));
                    }
                }
                cut_work_ += work_now() - ws0;
                if (rows.empty()) {
                    adapt_cut_period(false);
                    break;
                }
                if (!opt_.cut_age_restore) back_ids.clear();   // (new ids, as before)
                lp().add_rows(rows, back_ids);
                int st2;
                const long long wc0 = work_now();
                {
                    Timer t(*this, "tree_cut_lp");
                    st2 = lp().solve(0, deadline_);
                }
                cut_work_ += work_now() - wc0;
                const double before = lp_obj;
                // productive: the round closed a real share of the node's gap
                // to the cutoff (rows that only nudge the bound slow every
                // later LP: rmatr100-p10, 1211 tree cuts, same tree, twice the
                // time); without a cutoff, any clear rise
                const double rise = st2 == LP_OPTIMAL ? lp().objective() - before : 0.0;
                const double co = cutoff();
                const bool gained = st2 == LP_INFEASIBLE ||
                                    (st2 == LP_OPTIMAL && (lp().objective() >= co ||
                                                           (std::isfinite(co) && opt_.tree_cut_gap_close
                                                                ? rise >= 0.01 * (co - before)
                                                                : rise > 1e-4 * (1.0 + std::fabs(before)))));
                adapt_cut_period(gained);
                if (st2 == LP_INFEASIBLE) {
                    ++stats_.infeasible_nodes;
                    node_done = true;
                    break;
                }
                if (dbg_here && (st2 == LP_INFEASIBLE || (st2 == LP_OPTIMAL && lp().objective() > dbg_obj + 1e-6 * (1.0 + std::fabs(dbg_obj)))))
                    std::fprintf(stderr, "DEBUG_SOL: node %lld (holding it) tree cuts: status %d value %.9g\n", nodes, st2, lp().objective());
                if (st2 != LP_OPTIMAL) break;
                lp_obj = lp().objective();
                obj = round_bound(lp_obj);
                if (obj >= cutoff()) {
                    ++stats_.pruned_nodes;
                    node_done = true;
                    break;
                }
                lp().x(x);
                fractional(x, frac);
                if (frac.empty()) {
                    integral_point(x, obj, lb, ub);
                    node_done = true;
                    break;
                }
                // on while the round raised the bound considerably (HiGHS)
                if (lp_obj - first_obj <= std::max(before - first_obj, 1e-6) * 1.01) break;
            }
            if (node_done) continue;
            // the subtree's reduced-cost fixings, read before the heuristics
            // move the LP: a segment both children share
            SegPtr parent_seg = sym_seg_ ? sym_seg_ : node.path;
            if (opt_.node_rc_fixing && std::isfinite(inc_obj_)) {
                // at nodes from the queue also the basic columns at a bound
                // (HiGHS's separate() at those nodes): their degenerate duals
                auto fixes = node_rc_fix(parent_seg, lp_obj, lb, ub, opt_.degenerate_duals && !warm);
                if (fixes) parent_seg = std::move(fixes);
            }
            if (opt_.heuristics) node_heuristics(nodes, x, lb, ub, y);
            // the user's heuristic (independent of the built-in ones)
            if (cb_.heuristic && opt_.user_frequency && nodes % opt_.user_frequency == 0)
                cb_.heuristic("user", nodes, x, lb, ub);
            if (rc_closed_) continue;
            if (tb_.jobs() > 0 && time_branch(x, lb, ub, tb_late_, tb_early_, tb_mass_)) {
                // branch on a job's start time: each child forbids one side
                std::shared_ptr<const LpState> basis;
                if (stored < opt_.max_stored_bases) basis = store_basis(), stored += 2;
                Node kids[2];
                for (int side = 0; side < 2; ++side) {
                    auto seg = std::make_shared<PathSeg>();
                    seg->parent = parent_seg;
                    for (int c : side == 0 ? tb_late_ : tb_early_) seg->changes.push_back({c, false, 0.0});
                    kids[side] = Node{obj, node.depth + 1, seq++, seg, basis, -1, false, 0.0, lp_obj};
                }
                ++stats_.time_branches;
                // first: the side keeping the larger LP mass (kids[0] keeps the starts <= theta)
                const bool left_first = tb_mass_ >= 0.5 - 1e-9;
                Node& first = left_first ? kids[0] : kids[1];
                Node& second = left_first ? kids[1] : kids[0];
                push(std::move(second));
                if (plunge_ok(obj)) nxt = std::make_unique<Node>(std::move(first));
                else push(std::move(first));
                stats_.nodes = nodes;
                continue;
            }
            // strong branching's pivots stay within their share of the node LPs'
            const long long it0 = lp().iterations();
            const double t0 = lp().seconds();
            const long long sb_used = stats_.strong_iterations;
            const long long node_its = total_iterations() - sb_used;
            const double sb_allowed = opt_.strong_budget_start + opt_.strong_budget_ratio * node_its;
            bool sb_ok = sb_used <= (opt_.sb_controller ? sb_control_.share() : 1.0) * sb_allowed;
            if (!sb_ok && sb_used <= sb_allowed) ++stats_.sb_withheld;
            const bool budget_ok = sb_ok;
            bool degen_block = false;
            // HiGHS: no strong branching at a dual degenerate node LP (its
            // children's values tie; Kramer arc-flow nodes spent 40 % of
            // their pivots there where HiGHS spends none)
            if ((sb_ok && opt_.sb_degeneracy > 0) || pc_.hybrid()) {
                const double fac = lp().degeneracy();
                ++stats_.degeneracy_checks;
                if (pc_.hybrid()) pc_.set_degeneracy(fac);
                if (sb_ok && opt_.sb_degeneracy > 0 && fac >= opt_.sb_degeneracy) sb_ok = false, degen_block = true, ++stats_.degenerate_nodes;
            }
            BranchDecision dec;
            SbCallStats cs;
            bool highs_budget_out = false;   // (sb_highs: the reliability slid to 0 on the budget)
            if (opt_.sb_highs || opt_.sb_adaptive) {
                // HiGHS's reliability scheme (HighsSearch::branch): reliable
                // at 8 observations a direction, every unreliable candidate
                // strong-branched to optimality while the budget lasts
                // (100000 + half the other pivots, a quarter of it through the
                // first restarts); past half the budget the reliability slides
                // to 1, past all of it to 0 (pseudocosts alone)
                const long long other = std::max(0LL, total_iterations() - sb_used - stats_.dive_iterations);
                const long long sbmax = (100000 + other / 2) >> 2;
                int minrel = opt_.sb_highs_reliability;
                if (sb_used > sbmax) minrel = 0, highs_budget_out = true;
                else if (sb_used > sbmax / 2) {
                    const double red = (double)(sb_used - sbmax / 2) / (double)std::max(1LL, sbmax - sbmax / 2);
                    minrel = std::min(minrel, (int)(minrel - red * (minrel - 1)));
                }
                if (!sb_ok) minrel = 0;   // a degenerate node LP
                pc_.set_reliability(minrel);
                Timer t(*this, "branching");
#ifdef FEDLP_PROFILE
                LpRelaxation::FtranPhaseScope ftran_phase(lp(), LpRelaxation::FtranPhase::strong_branching);
#endif
                if (opt_.sb_adaptive)
                    dec = select_branch_adaptive(pc_, lp(), x, frac, lb, ub, lp_obj, cutoff(), std::max(0LL, sbmax - sb_used),
                                                 deadline_, opt_.sb_child_domain ? &sb_child_domain_fn_ : nullptr, stats_.sb);
                else
                    dec = select_branch(pc_, lp(), x, frac, lb, ub, lp_obj, cutoff(), minrel > 0 ? 1 << 30 : 0,
                                        opt_.node_cold_cap > 0 ? opt_.node_cold_cap : 0, deadline_, 1 << 30,
                                        std::max(0LL, sbmax - sb_used), opt_.sb_child_domain ? &sb_child_domain_fn_ : nullptr,
                                        opt_.sb_partial_lower, &cs, opt_.sb_learn ? &sb_trial_fn_ : nullptr);
            } else {
                Timer t(*this, "branching");
#ifdef FEDLP_PROFILE
                LpRelaxation::FtranPhaseScope ftran_phase(lp(), LpRelaxation::FtranPhase::strong_branching);
#endif
                dec = select_branch(pc_, lp(), x, frac, lb, ub, lp_obj, cutoff(), sb_ok ? opt_.strong_candidates : 0,
                                    opt_.strong_iteration_limit, deadline_, 4, -1, opt_.sb_child_domain ? &sb_child_domain_fn_ : nullptr,
                                    opt_.sb_partial_lower, &cs, opt_.sb_learn ? &sb_trial_fn_ : nullptr);
            }
            if (cs.trials > 0) {
                sb_control_.report(cs.yield);
                stats_.sb_yield_sum += cs.yield, ++stats_.sb_yield_n;
            }
            stats_.strong_iterations += lp().iterations() - it0;
            stats_.strong_seconds += lp().seconds() - t0;
            ++stats_.strong_branches;
            {   // the branching mix
                const int db = node.depth <= 0 ? 0 : node.depth < 4 ? 1 : node.depth < 8 ? 2 : node.depth < 16 ? 3 : node.depth < 32 ? 4 : 5;
                ++stats_.br_decisions, ++stats_.br_depth[db];
                stats_.sb_children += cs.trials, stats_.sb_partial += cs.partial;
                stats_.sb_lp_infeasible += cs.lp_infeasible, stats_.sb_lp_cutoff += cs.lp_cutoff;
                if (cs.trials > 0 || (opt_.sb_adaptive && lp().iterations() > it0)) ++stats_.br_sb, ++stats_.br_sb_depth[db];
                else if (cs.unreliable == 0 && !opt_.sb_adaptive) ++stats_.br_pc_reliable;
                else if (degen_block) ++stats_.br_pc_degenerate;
                else if (!budget_ok || highs_budget_out) ++stats_.br_pc_budget;
                else ++stats_.br_pc_reliable;
            }
            // integral strong-branching child points, now the node's LP is back
            if (!sb_points_.empty()) {
                std::vector<std::vector<double>> pts;
                pts.swap(sb_points_);
                for (const auto& p : pts) stats_.sb_trial_points += try_solution(p, "sb_trial");
            }
            // every strong-branched candidate's two children bound the node
            if (opt_.sb_learn && dec.node_bound > lp_obj && std::isfinite(dec.node_bound)) {
                const double nb = round_bound(dec.node_bound);
                ++stats_.sb_node_bound;
                if (nb >= cutoff()) {
                    ++stats_.sb_node_pruned, ++stats_.pruned_nodes;
                    leaf(4, node.depth);
                    continue;
                }
                obj = std::max(obj, nb);
            }
            const int j = dec.var;
            const double v = dec.value;
            {
                static const bool btrace = std::getenv("FEDMIP_BRANCH_TRACE") != nullptr;
                if (btrace)
                    std::fprintf(stderr, "BTRACE node %lld depth %d col %d val %.4f nodelb %.4f lpobj %.4f down %.4f up %.4f nfrac %d fix %d%d degen %.2f\n",
                                 nodes, node.depth, j, v, node.bound, lp_obj, dec.down_bound, dec.up_bound, (int)frac.size(),
                                 (int)dec.fix_down, (int)dec.fix_up, pc_.degeneracy());
            }
            if (dbg_here && (dec.fix_down || dec.fix_up)) {
                const bool lost = (dec.fix_down && dec.fix_up) || (dec.fix_down && dbg_x[j] < std::ceil(v) - 1e-6) ||
                                  (dec.fix_up && dbg_x[j] > std::floor(v) + 1e-6);
                if (lost)
                    std::fprintf(stderr, "DEBUG_SOL: node %lld depth %d (holding it) strong branching on %d (x %.6g, sol %.6g) drops it: fix_down %d fix_up %d, cutoff %.9g lp %.9g\n",
                                 nodes, node.depth, j, v, dbg_x[j], (int)dec.fix_down, (int)dec.fix_up, cutoff(), lp_obj);
            }
            if (dec.fix_down && dec.fix_up) continue;
            if (dec.fix_down || dec.fix_up) {
                // one side proven empty: the node continues as the other
                auto seg = std::make_shared<PathSeg>();
                seg->parent = parent_seg;
                seg->changes.push_back(dec.fix_down ? BoundChange{j, true, std::ceil(v)}
                                                    : BoundChange{j, false, std::floor(v)});
                // a branching for symmetry handling (HiGHS branches to the
                // other side): the empty child may owe its emptiness to
                // orbital fixing, so the bound is no implication of the
                // node's domain and an up side must be stabilized
                // (brazil3 went false 'infeasible' without)
                seg->branch = true;
                const double cb = dec.fix_down ? dec.up_bound : dec.down_bound;
                const double cobj = opt_.sb_child_bounds ? std::max(obj, round_bound(cb)) : obj;
                nxt = std::make_unique<Node>(Node{cobj, node.depth, seq++, seg, nullptr, -1, false, 0.0, lp_obj});
                continue;
            }
            std::shared_ptr<const LpState> basis;
            if (stored < opt_.max_stored_bases) basis = store_basis(), stored += 2;
            const double fj = v - std::floor(v);
            auto dseg = std::make_shared<PathSeg>();
            dseg->parent = parent_seg;
            dseg->changes.push_back({j, false, std::floor(v)});
            dseg->branch = true;
            auto useg = std::make_shared<PathSeg>();
            useg->parent = parent_seg;
            useg->changes.push_back({j, true, std::ceil(v)});
            useg->branch = true;
            // the children's strong-branching LP values bound their subtrees
            // (HiGHS's downNodeLb/upNodeLb): best-bound order and the
            // reported bound see them before the children are solved
            const double dobj = opt_.sb_child_bounds ? std::max(obj, round_bound(dec.down_bound)) : obj;
            const double uobj = opt_.sb_child_bounds ? std::max(obj, round_bound(dec.up_bound)) : obj;
            Node down{dobj, node.depth + 1, seq++, dseg, basis, j, false, fj, lp_obj};
            Node upn{uobj, node.depth + 1, seq++, useg, basis, j, true, 1 - fj, lp_obj};
            if (std::isfinite(dec.down_bound)) down.pred_gain = dec.down_bound - lp_obj, down.pred_kind = 0;
            else down.pred_gain = fj * pc_.value(0, j), down.pred_kind = 1;
            if (std::isfinite(dec.up_bound)) upn.pred_gain = dec.up_bound - lp_obj, upn.pred_kind = 0;
            else upn.pred_gain = (1 - fj) * pc_.value(1, j), upn.pred_kind = 1;
            Node& first = fj >= 0.5 ? upn : down;
            Node& second = fj >= 0.5 ? down : upn;
            push(std::move(second));
            // plunge while the child is close to the best bound
            if (plunge_ok(obj)) nxt = std::make_unique<Node>(std::move(first));
            else push(std::move(first));
            stats_.nodes = nodes;
            log_progress(nodes, heap.size() + (nxt ? 1 : 0), best_bound);
        }
        stats_.nodes = nodes;
        double bound = INFINITY;
        const bool open = !heap.empty() || nxt;
        for (const Node& nd : heap) bound = std::min(bound, nd.bound);
        if (nxt) bound = std::min(bound, nxt->bound);
        if (!open) bound = std::isfinite(inc_obj_) ? inc_obj_ : INFINITY;
        // the unresolved leaves join the bound and the proof before any
        // status: an open one leaves the search unproven, whatever else
        double ubound;
        const long long unresolved = unresolved_open(ubound);
        if (unresolved > 0) bound = std::min(bound, ubound);
        if (status == "optimal" && open && !gap_closed(bound)) status = "time_limit";
        if (unresolved > 0) status = "numerical";
        if (status == "optimal" && !std::isfinite(inc_obj_)) status = "infeasible";
        if (std::isfinite(inc_obj_)) bound = std::min(bound, inc_obj_);
        // nodes, reduced-cost fixings and propagation prune at cutoff(), the
        // incumbent less the gap tolerance: what they removed is only known to
        // lie above it (it only falls as the incumbent improves). With an
        // integral objective the cutoff inc - 1 + 1e-6 removes nothing below
        // inc; otherwise the bound cannot claim more (irp, supportcase7 had
        // reported bound = incumbent, above the true optimum).
        if (std::isfinite(inc_obj_) && !opt_.int_obj) bound = std::min(bound, cutoff());
        return {status, bound};
    }

    void node_heuristics(long long nodes, const std::vector<double>& x, const std::vector<double>& lb,
                         const std::vector<double>& ub, std::vector<double>& y) {
        if (simple_rounding(P_, x, down_locks_, up_locks_, y)) try_solution(y, "rounding");
        if (cb_.heuristic && opt_.rins_frequency && !inc_.empty() && nodes % opt_.rins_frequency == 0)
            cb_.heuristic("rins", nodes, x, lb, ub);
        if (cb_.heuristic && opt_.schedule_frequency && nodes % opt_.schedule_frequency == 0)
            cb_.heuristic("schedule", nodes, x, lb, ub);
        if (rc_closed_) return;
        const long long dive_used = stats_.dive_iterations;
        const long long node_its = total_iterations() - dive_used - stats_.strong_iterations;
        if (opt_.dive_frequency && nodes % opt_.dive_frequency == 0 &&
            dive_used <= opt_.dive_budget_start + opt_.dive_budget_ratio * node_its) {
            const long long it0 = lp().iterations();
            Timer t(*this, "node_dive");
            if (!prop_holds_node_) {   // an incumbent's reduced-cost fixing reset the propagator
                prop_.reset(lb.data(), ub.data());
                stack_.clear();
                prop_base_ok_ = false;
                prop_holds_node_ = true;
                sync_lp(prop_, lp());
            }
            const Budget dl = phase(0.05);
            // without an incumbent the dive's deepest point seeds a RENS
            // sub-MIP (the solver budgets and spaces them out)
            const bool want_end = inc_.empty() && cb_.heuristic && opt_.tree_rens;
            const bool found = guided_dive(P_, prop_, lp(), inc_, dive_opt_, dl, y, want_end ? &dive_end_ : nullptr);
            stats_.dive_iterations = dive_used + lp().iterations() - it0;
            if (found) try_solution(y, "dive");
            else if (want_end && opt_.tree_rens_seed == 1) cb_.heuristic("rens", nodes, x, lb, ub);
            else if (want_end && !dive_end_.x.empty()) cb_.heuristic("rens", nodes, dive_end_.x, dive_end_.lb, dive_end_.ub);
        }
    }

    DiveEnd dive_end_;

    const DiveOptions dive_opt_{};
    std::shared_ptr<const LpState> root_basis_;
    // Cut rows nonbasic in a stored node basis, counted by cut id while the
    // basis lives (its shared_ptr's deleter takes them off): aging keeps
    // those rows (cut_age_pin) by a lookup, where it used to walk every open
    // node's basis and sort the open list at each aging (O(open x cuts):
    // 55 % of markshare_4_0's time with ~10^5 open nodes)
    std::shared_ptr<std::unordered_map<long long, int>> pin_cnt_ = std::make_shared<std::unordered_map<long long, int>>();
    std::shared_ptr<const LpState> store_basis() {
        auto* st = new LpState(lp().state());
        std::vector<long long> ids;
        const size_t m0 = (size_t)lp().base_rows();
        if (st->cut_ids && m0 + st->cut_ids->size() <= st->status.size())
            for (size_t a = 0; a < st->cut_ids->size(); ++a)
                if (st->status[m0 + a] != 0) ids.push_back((*st->cut_ids)[a]);
        for (long long id : ids) ++(*pin_cnt_)[id];
        std::shared_ptr<std::unordered_map<long long, int>> cnt = pin_cnt_;
        return std::shared_ptr<const LpState>(st, [cnt, ids = std::move(ids)](const LpState* q) {
            for (long long id : ids) {
                auto it = cnt->find(id);
                if (it != cnt->end() && --it->second <= 0) cnt->erase(it);
            }
            delete q;
        });
    }
    SbController sb_control_;
    bool perturb_switched_ = false;
    std::vector<int> tb_late_, tb_early_;
    double tb_mass_ = 0.0;
};

}  // namespace fedmip
