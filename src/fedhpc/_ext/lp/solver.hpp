// fedlp's Solver façade: Model + PrimalSimplex behind user column ids
// (structural columns numbered from 0 in insertion order; the logicals are
// hidden), with rows appended and removed by rebuilding the model around
// the same basis. Free of Python: the _fedlp module wraps it for numpy, and
// fedmip's tree search (src/fedhpc/_ext/mip) drives it directly.
//
// Scaling (Options::scale = 1): at the first solve or basis install, row
// and column factors (geometric mean passes, rounded to powers of 2, so
// scaling is exact) are fixed when the matrix's coefficient range exceeds
// scale_min_ratio, and the model is rebuilt scaled. Every method takes and
// returns unscaled values (bounds, costs, x, logicals, duals, reduced
// costs, tableau rows, exported models); columns and rows added later get
// their own factors with the others kept. Bases are statuses, so they
// carry across.
//
// ModelData is the LP as plain arrays (rows lo <= a'x <= hi, structural
// columns in CSC), so a solver can be exported from one extension module
// and rebuilt bit-for-bit in another: the same rows, columns, ids and
// therefore the same bases.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "model.hpp"
#include "primal.hpp"
#include "ipm.hpp"

namespace fedlp {

// Every Options field, for bindings and option dictionaries: X(type, name)
#define FEDLP_OPTION_FIELDS(X)                                                                    \
    X(double, primal_tol) X(double, feas_accept) X(double, dual_tol) X(double, pivot_tol)         \
    X(double, perturb) X(int, degenerate_trigger) X(int, refactor_interval)                       \
    X(long long, max_iter) X(long long, phase1_limit) X(int, dse_exact_max_rows)                  \
    X(double, time_limit) X(double, objective_limit) X(bool, sifting) X(int, partial_min_cols) X(int, mp_min_cols)           \
    X(int, mp_candidates) X(int, mp_max_minor) X(int, threads) X(long long, parallel_min_nnz)     \
    X(bool, dual) X(int, dual_pricing) X(bool, dual_flip) X(int, dual_flip_min_rows)              \
    X(bool, dual_sift) X(int, dual_row_copy_min_rows) X(bool, bfrt) X(bool, dse_exact)            \
    X(int, dual_refactor_interval) X(bool, dual_perturb) X(double, dual_perturb_scale)            \
    X(int, factor) X(int, lu_refactor_interval) X(int, dense_max_rows)                            \
    X(int, sparse_refactor_interval) X(int, work_min) X(double, work_per_row)                     \
    X(int, warm_max_updates) X(bool, freeze_basis) X(bool, dse_new_rows) X(double, residual_tol) X(int, scale) X(double, scale_min_ratio) X(int, dual_perturb_mode) X(bool, dual_perturb_flip) X(double, dual_perturb_mult) X(int, dual_stall_mode) X(bool, lu_markowitz) X(double, lu_dense) X(bool, lu_auto) X(bool, dual_perturb_basics) X(bool, crossover_fix_face) X(double, crossover_ztol) X(bool, crossover_flip) X(bool, crossover_primal) X(bool, dual_cleanup_unperturbed) X(int, cleanup_dual_switches) X(double, dual_shift_start) X(bool, ftran_complete) X(int, dual_refactor_adaptive) X(int, dual_refactor_min) X(int, dual_refactor_interval_max) X(bool, network_crash) X(bool, dual_reject_unstable) X(bool, dual_shift_entering) X(double, crossover_min_fixed_share) X(double, crossover_auto_ratio) X(bool, crossover_push) X(bool, crossover_push_dual) X(bool, hyper_chuzr) X(int, hyper_chuzr_min) X(int, hyper_chuzr_set) X(bool, dual_refactor_by_size) X(bool, dual_shift_after_slack) X(bool, dual_phase1) X(double, trouble_tol) X(bool, raise_pivot_threshold) X(int, ipm_chol) X(int, ipm_start) X(int, ipm_slacks) X(int, ipm_tall) X(bool, ipm_tall_direct) X(bool, barrier_fallback) X(double, barrier_probe) X(bool, crossover_cost_scale) X(int, ipm_iterative) X(int, ipm_correctors) X(bool, lu_l_dfs) X(bool, dse_keep_stale)

// Set an option by name from a number; false for an unknown name.
inline bool set_option(Options& o, const std::string& name, double v) {
#define FEDLP_SET(T, f)          \
    if (name == #f) {            \
        o.f = static_cast<T>(v); \
        return true;             \
    }
    FEDLP_OPTION_FIELDS(FEDLP_SET)
#undef FEDLP_SET
    return false;
}

struct ModelData {
    std::vector<double> row_lo, row_hi;       // per row
    std::vector<double> obj, lb, ub;          // per structural column
    std::vector<int> start, idx;              // CSC over structurals (row indices)
    std::vector<double> val;
    std::vector<char> alive;                  // 0: a removed column (its id stays taken)
    int rows() const { return (int)row_lo.size(); }
    int cols() const { return (int)obj.size(); }
};

class Solver {
public:
    Solver(const std::vector<char>& sense, const std::vector<double>& rhs)
        : M_(std::make_unique<Model>(sense, rhs)), S_(std::make_unique<PrimalSimplex>(*M_)), rs_(rhs.size(), 1.0) {}

    // lo <= A x <= hi per row: = when lo == hi, <= / >= for one infinite
    // side, a ranged row (an L row whose logical is bounded) for two finite
    static Solver ranged(const std::vector<double>& lo, const std::vector<double>& hi) {
        if (lo.size() != hi.size()) throw std::invalid_argument("lo and hi lengths differ");
        std::vector<char> sense;
        std::vector<double> rhs, width;
        row_senses(lo, hi, sense, rhs, width);
        Solver S(sense, rhs);
        for (size_t r = 0; r < lo.size(); ++r)
            if (width[r] >= 0) S.M_->set_logical_ub((int)r, width[r]);
        return S;
    }

    // a solver over the exported model (no basis: install one with set_basis)
    static Solver from_model(const ModelData& d) {
        Solver S = ranged(d.row_lo, d.row_hi);
        const int n = d.cols();
        if ((int)d.lb.size() != n || (int)d.ub.size() != n || (int)d.start.size() != n + 1 ||
            d.idx.size() != d.val.size() || (int)d.alive.size() != n)
            throw std::invalid_argument("inconsistent model data");
        S.add_columns(n, d.obj.data(), d.lb.data(), d.ub.data(), d.start.data(), d.idx.data(), d.val.data());
        for (int k = 0; k < n; ++k)
            if (!d.alive[k]) S.remove_columns({k});
        return S;
    }

    ModelData export_model() const {
        ModelData d;
        const int m = M_->rows(), ns = M_->structurals();
        for (int r = 0; r < m; ++r) {
            double lo, hi;
            row_bounds(r, lo, hi);
            d.row_lo.push_back(lo), d.row_hi.push_back(hi);
        }
        d.start.push_back(0);
        for (int id = 0; id < ns; ++id) {
            const int j = id + m;
            const double c = cs_[id];
            d.obj.push_back(M_->obj(j) / c), d.lb.push_back(M_->lb(j) * c), d.ub.push_back(M_->ub(j) * c);
            d.alive.push_back(M_->alive(j) ? 1 : 0);
            const int* ci = M_->col_idx(j);
            const double* cv = M_->col_val(j);
            for (int t = 0, nz = M_->col_nnz(j); t < nz; ++t)
                d.idx.push_back(ci[t]), d.val.push_back(cv[t] / (rs_[ci[t]] * c));
            d.start.push_back((int)d.idx.size());
        }
        return d;
    }

    int rows() const { return M_->rows(); }
    int cols() const { return M_->structurals(); }

    int add_column(double c, double lb, double ub, const int* idx, const double* val, int nnz) {
        const int j = push_column(c, lb, ub, idx, val, nnz);
        S_->sync_columns();
        return j - M_->rows();
    }

    // CSC batch: column k has entries idx[start[k]:start[k+1]]; returns the first id
    int add_columns(int n, const double* c, const double* lb, const double* ub, const int* start, const int* idx,
                    const double* val) {
        if (n > 0 && start[0] != 0) throw std::invalid_argument("bad column starts");
        const int first = M_->structurals();
        for (int k = 0; k < n; ++k) {
            const int a = start[k], b = start[k + 1];
            if (b < a) throw std::invalid_argument("column starts must be nondecreasing");
            push_column(c[k], lb[k], ub[k], idx + a, val + a, b - a);
        }
        S_->sync_columns();
        return first;
    }

    void remove_columns(const std::vector<int>& ids) {
        for (int id : ids) {
            const int j = col(id);
            if (!M_->alive(j)) continue;
            M_->remove_column(j);
            S_->column_removed(j);
        }
    }

    // columns the next crash (the first solve, or one after a basic column
    // was removed) places in the basis first
    void set_crash_hint(const std::vector<int>& ids) {
        std::vector<int> cols;
        for (int id : ids) cols.push_back(col(id));
        S_->set_hint(std::move(cols));
    }

    void set_costs(const std::vector<int>& ids, const std::vector<double>& costs) {
        if (ids.size() != costs.size()) throw std::invalid_argument("ids and costs lengths differ");
        for (size_t k = 0; k < ids.size(); ++k) {
            const int j = col(ids[k]);
            const double old = M_->obj(j);
            M_->set_obj(j, costs[k] * cs_[ids[k]]);
            S_->cost_changed(j, old);
        }
    }

    void set_bounds(int id, double lb, double ub) {
        const int j = col(id);
        const double c = cs_[id];
        M_->set_bounds(j, lb / c, ub / c);
        S_->bounds_changed(j);
    }
    double lb(int id) const { return M_->lb(col(id)) * cs_[id]; }
    double ub(int id) const { return M_->ub(col(id)) * cs_[id]; }

    // one solve with these limits, the stats reset first
    Status solve_counted(long long max_iter, double time_limit, long long max_work = 0) {
        opt_.max_iter = max_iter, opt_.time_limit = time_limit, opt_.max_work = max_work;
        S_->reset_stats();
        return solve();
    }
    Status solve() {
        fix_scaling();
        S_->opt = opt_;
        return S_->solve();
    }

    // Barrier, then crossover: the interior point method (ipm.hpp) on the
    // scaled model, its point turned into a basis (the m columns farthest
    // inside their bounds basic, the rest at their nearer bound; warm_start
    // repairs a singular choice) and the simplex finishing from it. Returns
    // IterationLimit without touching the basis when the barrier refused
    // (envelope too large) or did not converge: last_ipm() tells which.
    // ipm_time_limit (> 0) bounds the interior point alone; the crossover
    // has the rest of time_limit (default: 0.8 of it for the barrier)
    // the barrier's analysis alone, under a work budget: iter_work and
    // analyse_work, status kDeferred (kRefused: it does not fit the budget)
    IpmResult barrier_estimate(double time_limit, double max_work) {
        fix_scaling();
        IpmOptions io;
        io.time_limit = time_limit, io.max_work = max_work;
        io.chol = opt_.ipm_chol, io.iterative = 0;
        io.tall = opt_.ipm_tall, io.tall_direct = opt_.ipm_tall_direct;
        io.threads = opt_.threads, io.estimate_only = true;
        return ipm_solve_once(*M_, io);
    }
    Status barrier(double time_limit, long long max_iter = (1LL << 62), double ipm_time_limit = -1.0, double ipm_max_work = 0.0) {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        fix_scaling();
        S_->opt = opt_;
        push_stats_ = {};
        crossover_fixed_ = crossover_face_pivots_ = 0;
        crossover_seconds_ = crossover_face_seconds_ = 0.0;
        crossover_dual_infeasible_ = -1;
        crossover_skipped_ = false, fallback_ = false;
        IpmOptions io;
        io.time_limit = ipm_time_limit > 0 ? std::min(ipm_time_limit, time_limit) : 0.8 * time_limit;
        io.max_work = ipm_max_work;
        io.chol = opt_.ipm_chol;
        io.start = opt_.ipm_start;
        io.slacks = opt_.ipm_slacks;
        io.iterative = opt_.ipm_iterative;
        io.tall = opt_.ipm_tall, io.tall_direct = opt_.ipm_tall_direct;
        io.threads = opt_.threads;
        io.allow_crossover = true;
        io.correctors = opt_.ipm_correctors;
        const bool standalone = opt_.barrier_fallback && ipm_time_limit <= 0;
        auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - t0).count(); };
        // the simplex for at most `share` seconds, from the basis there is
        auto simplex = [&](double share) {
            const Options keep = opt_;
            opt_.max_iter = max_iter, opt_.time_limit = std::max(0.01, share), opt_.max_work = 0;
            S_->opt = opt_;
            S_->reset_stats();
            fallback_ = true;
            opt_ = keep;   // (the caller's limits; the simplex has its copy)
            return S_->solve();
        };
        io.defer_cg = standalone && opt_.barrier_probe > 0 && opt_.ipm_iterative == 1;
        last_ipm_ = ipm_solve(*M_, io);
        if (last_ipm_.status == IpmResult::kDeferred) {
            if (elapsed() >= time_limit) return Status::IterationLimit;
            const Status st = simplex(std::min(opt_.barrier_probe * time_limit, time_limit - elapsed()));
            if (st == Status::Optimal || st == Status::Infeasible || st == Status::Unbounded || elapsed() >= time_limit) return st;
            fallback_ = false;
            io.defer_cg = false, io.iterative = 2;   // the analysis is known: straight to CG
            io.time_limit = std::max(0.01, 0.8 * time_limit - elapsed());
            last_ipm_ = ipm_solve(*M_, io);
        }
        const IpmResult& r = last_ipm_;
        const double gap = std::fabs(r.primal_obj - r.dual_obj) / (1.0 + std::fabs(r.primal_obj));
        // a numerical stop (a non-finite step near the end) leaves the last
        // finite iterate: the crossover starts from it when it is roughly
        // converged, the simplex finishes (Netlib capri stopped at gap 6e-4,
        // pinf 1e-6, whether it did turned on rounding). A stalled CG
        // solve can also leave a useful point just outside primal tolerance
        // (fit2p). The time-limit case keeps the strict handoff test.
        const bool close = r.status == IpmResult::kOptimal ||
                           r.ready_for_crossover() ||
                           (r.status == IpmResult::kIterationLimit && r.residuals_measured && r.cg_iterations > 0 &&
                            r.pinf < 1e-5 && r.dinf < 1e-6 && gap < 1e-5) ||
                           (r.status == IpmResult::kNumerical && r.pinf < 1e-3 && r.dinf < 1e-3 && gap < 1e-3) ||
                           // standalone, the alternative is the simplex from
                           // scratch: a roughly converged point beats that
                           (standalone && r.residuals_measured && r.pinf < 1e-3 && r.dinf < 1e-3 && gap < 1e-5);
        const double spent = elapsed();
        if (!close && standalone && spent < time_limit) return simplex(time_limit - spent);
        if (!close || spent >= time_limit) return Status::IterationLimit;
        const int m = M_->rows(), n = M_->cols();
        // Include unsuccessful pushes, basis construction and cleanup on
        // every exit, including a skipped face or a deadline during a push.
        struct CrossoverTimer {
            double& elapsed;
            Clock::time_point start = Clock::now();
            ~CrossoverTimer() { elapsed = std::chrono::duration<double>(Clock::now() - start).count(); }
        } timer{crossover_seconds_};
        if (opt_.crossover_push) {
            const auto dl = t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(time_limit));
            const auto t1 = Clock::now();
            auto ps = S_->push_crossover(r.x, r.z, r.y, opt_.crossover_ztol, dl);
            ps.seconds = std::chrono::duration<double>(Clock::now() - t1).count();
            push_stats_ = ps;
            const bool tr = std::getenv("FEDLP_XO_TRACE") != nullptr;
            if (tr)
                std::fprintf(stderr, "XO push ok %d basic_z %lld then %lld dual pushes %lld pivots %lld superbasic %lld primal pushes %lld pivots %lld refactors %lld repairs %lld %.2fs\n",
                             (int)ps.ok, ps.basic_nonzero_z, ps.basic_nonzero_z2, ps.dual_pushes, ps.dual_pivots, ps.superbasic, ps.primal_pushes,
                             ps.primal_pivots, ps.refactors, ps.repairs, ps.seconds);
            if (std::chrono::duration<double>(Clock::now() - t0).count() >= time_limit)
                return Status::IterationLimit;
            if (ps.ok) {
                crossover_fixed_ = 0, crossover_skipped_ = false;
                const double left = time_limit - std::chrono::duration<double>(Clock::now() - t0).count();
                opt_.max_iter = max_iter, opt_.time_limit = std::max(0.01, left), opt_.max_work = 0;
                S_->opt = opt_;
                const char* pd = std::getenv("FEDLP_PUSH_DUAL");
                S_->opt.dual = pd ? std::atoi(pd) != 0 : opt_.crossover_push_dual;
                S_->reset_stats();
                Status st = S_->solve();
                S_->opt.dual = opt_.dual;
                crossover_face_pivots_ = S_->stats().iterations;
                crossover_face_seconds_ = 0.0;
                crossover_seconds_ = std::chrono::duration<double>(Clock::now() - t1).count();
                if (tr) std::fprintf(stderr, "XO push cleanup status %d pivots %lld %.2fs\n", (int)st, (long long)S_->stats().iterations, crossover_seconds_);
                return st;
            }
        }
        // the optimal face: a structural at a bound with a clearly nonzero
        // reduced cost stays there in every optimal solution (strict
        // complementarity). Those are fixed, the simplex solves what is
        // left (the face: a few thousand columns of 70 k on Kramer's
        // arc-flow roots), then the bounds come back and it finishes.
        double zmax = 0.0;
        for (int j = m; j < n; ++j)
            if (M_->alive(j)) zmax = std::max(zmax, std::fabs(r.z[j]));
        std::vector<std::pair<int, std::pair<double, double>>> fixed;   // (model column, old bounds)
        std::vector<char> want(n, 1);
        std::vector<std::pair<double, int>> score;
        for (int j = 0; j < n; ++j) {
            if (!M_->alive(j)) {
                want[j] = 3;
                continue;
            }
            const double l = M_->lb(j), u = M_->ub(j), x = r.x[j], z = r.z[j];
            const double dl = std::isfinite(l) ? x - l : kInf, du = std::isfinite(u) ? u - x : kInf;
            want[j] = du < dl ? 2 : 1;
            if (l == u) continue;
            const double xtol = 1e-6 * (1.0 + std::fabs(x)), ztol = opt_.crossover_ztol * (1.0 + zmax);
            if (j >= m && opt_.crossover_fix_face) {
                if (dl <= xtol && z > ztol) {
                    fixed.push_back({j, {l, u}}), M_->set_bounds(j, l, l), S_->bounds_changed(j), want[j] = 1;
                    continue;
                }
                if (du <= xtol && z < -ztol) {
                    fixed.push_back({j, {l, u}}), M_->set_bounds(j, u, u), S_->bounds_changed(j), want[j] = 2;
                    continue;
                }
            }
            score.push_back({-std::min(dl, du) / (1.0 + std::fabs(x)), j});
        }
        std::sort(score.begin(), score.end());
        int basic = 0;
        for (size_t t = 0; t < score.size() && basic < m; ++t) want[score[t].second] = 0, ++basic;
        for (int r0 = 0; r0 < m && basic < m; ++r0)   // too few: logicals
            if (want[r0] != 0) want[r0] = 0, ++basic;
        crossover_fixed_ = (long long)fixed.size();
        // a face as large as the LP (dual degenerate: few reduced costs away
        // from 0) gives the simplex nothing to start from: neos-1354092 fixed
        // 13 columns, then took 24 k pivots where the dual from a crash
        // takes 2.6 s. The basis is left as it was.
        if (opt_.crossover_fix_face && (double)fixed.size() < opt_.crossover_min_fixed_share * M_->structurals()) {
            for (auto& [j, bb] : fixed) M_->set_bounds(j, bb.first, bb.second), S_->bounds_changed(j);
            crossover_skipped_ = true;
            return Status::IterationLimit;
        }
        crossover_skipped_ = false;
        S_->warm_start(want);
        const auto t1 = Clock::now();
        const double left = time_limit - std::chrono::duration<double>(t1 - t0).count();
        // (no work cap: a previous solve_counted's - the MIP root's dual
        // probe - stayed in opt_ and stopped the face at its budget, 2 k
        // pivots on AF_N100_M2_R0; the simplex after it took 170 k from there)
        opt_.max_iter = max_iter, opt_.time_limit = std::max(0.01, left), opt_.max_work = 0;
        S_->opt = opt_;
        Status st = S_->solve();
        crossover_face_pivots_ = S_->stats().iterations;
        if (std::getenv("FEDLP_XO_TRACE")) std::fprintf(stderr, "XO face status %d pivots %lld stall %lld fixed %zu\n", (int)st, (long long)S_->stats().iterations, (long long)S_->stats().dual_stall_switches, fixed.size());
        crossover_face_seconds_ = std::chrono::duration<double>(Clock::now() - t1).count();
        if (!fixed.empty()) {   // the bounds back, the simplex from the face's optimum
            for (auto& [j, b] : fixed) M_->set_bounds(j, b.first, b.second), S_->bounds_changed(j);
            bool primal_after = opt_.crossover_primal && st == Status::Optimal;
            const bool xo_trace = std::getenv("FEDLP_XO_TRACE") != nullptr;
            if (primal_after && (opt_.crossover_auto_ratio > 0 || xo_trace)) {
                std::vector<int> fc;
                for (auto& [j, b] : fixed) fc.push_back(j);
                const auto [kd, kp] = S_->face_infeasibilities(fc);
                crossover_dual_infeasible_ = kd;
                if (opt_.crossover_auto_ratio > 0 && kd > opt_.crossover_auto_ratio * m) primal_after = false;
                if (xo_trace)
                    std::fprintf(stderr, "XO restore: %lld dual infeasible of %zu fixed, %lld rows primal infeasible if flipped -> %s\n",
                                 kd, fc.size(), kp, primal_after ? "primal" : "dual");
            }
            const double left2 = time_limit - std::chrono::duration<double>(Clock::now() - t0).count();
            opt_.time_limit = std::max(0.01, left2);
            S_->opt = opt_;
            S_->opt.force_flip_start = opt_.crossover_flip;
            // the face's optimum stays primal feasible with the bounds back:
            // the primal simplex from it (only the unfixed columns price in)
            if (primal_after) S_->opt.dual = false;
            st = S_->solve();
            S_->opt.force_flip_start = false;
            S_->opt.dual = opt_.dual;
            if (std::getenv("FEDLP_XO_TRACE")) std::fprintf(stderr, "XO unfix status %d pivots %lld stall %lld\n", (int)st, (long long)S_->stats().iterations, (long long)S_->stats().dual_stall_switches);
        }
        return st;
    }
    const IpmResult& last_ipm() const { return last_ipm_; }
    double crossover_seconds() const { return crossover_seconds_; }

    // --- basis: per variable (rows' logicals, then structurals) 0 basic,
    //     1 at lower, 2 at upper, 3 removed ---------------------------------
    std::vector<char> statuses() const {
        const int n = M_->cols();
        std::vector<char> s(n);
        for (int j = 0; j < n; ++j) s[j] = S_->var_status(j);
        return s;
    }
    char var_status(int j) const { return S_->var_status(j); }   // model index (logicals first)
    // install a basis (as statuses() returns it); false when it was not
    // usable (wrong count of basics, singular) and the crash was taken
    bool set_basis(const std::vector<char>& want) {
        if ((int)want.size() != M_->cols()) throw std::invalid_argument("basis sizes differ from the model");
        fix_scaling();
        S_->opt = opt_;
        return S_->warm_start(want);
    }
    // the current basis kept with its factor, and put back (PrimalSimplex)
    long long freeze() {
        S_->opt = opt_;
        return S_->freeze();
    }
    bool unfreeze(long long id) { return S_->unfreeze(id); }
    void abandon_basis() { S_->abandon_basis(); }
    // DSE weights per variable (0 for nonbasic), empty when not exact
    std::vector<double> dual_weights() const { return S_->dual_weights(); }
    bool set_dual_weights(const std::vector<double>& w) { return S_->set_dual_weights(w); }
    bool ensure_dual_weights() { return S_->ensure_dual_weights(); }
    // a fresh factor before reading tableau rows (PrimalSimplex::refresh_factor);
    // basis positions may change, so read basic_head after it
    bool refresh_factor() { return S_->refresh_factor(); }
    // per basis position: >= 0 a structural id, -1 - r the logical of row r
    int basic_head(int i) const {
        const int j = S_->head(i), m = M_->rows();
        return j >= m ? j - m : -1 - j;
    }
    // row i of B^-1 (the weights of the rows in the tableau row), in the
    // unscaled model's terms as tableau_row's logical entries: rows and values
    void btran_row(int i, std::vector<int>& rows, std::vector<double>& vals) {
        if (i < 0 || i >= M_->rows()) throw std::out_of_range("basis position");
        rows.clear(), vals.clear();
        const double* r = S_->btran_row(i);
        if (!r) return;
        const int m = M_->rows();
        const double vh = scaled_ ? var_scale(S_->head(i)) : 1.0;
        for (int k = 0; k < m; ++k) {
            if (std::fabs(r[k]) <= 1e-14) continue;
            rows.push_back(k), vals.push_back(scaled_ ? r[k] * vh / var_scale(k) : r[k]);
        }
    }
    // row i of B^-1 A over the nonbasic columns, ids encoded as basic_head's
    void tableau_row(int i, std::vector<int>& ids, std::vector<double>& vals) {
        if (i < 0 || i >= M_->rows()) throw std::out_of_range("basis position");
        S_->tableau_row(i, ids, vals);
        const int m = M_->rows();
        if (scaled_) {   // x_h/v_h + sum a'_j x_j/v_j = beta': times v_h
            const double vh = var_scale(S_->head(i));
            for (size_t t = 0; t < ids.size(); ++t) vals[t] *= vh / var_scale(ids[t]);
        }
        for (int& c : ids) c = c >= m ? c - m : -1 - c;
    }

    // --- rows -------------------------------------------------------------
    struct NewRows {
        std::vector<double> lo, hi;
        std::vector<std::vector<std::pair<int, double>>> entries;   // (structural id, value)
    };
    // Append rows; returns the first new row's index. The model is rebuilt
    // with the same column ids, options and basis, the new rows' logicals
    // basic: a dual feasible start, so the dual simplex restores primal
    // feasibility.
    int add_rows(const NewRows& nr) {
        for (const auto& e : nr.entries)
            for (auto [id, v] : e)
                if (id < 0 || id >= M_->structurals()) throw std::out_of_range("column id");
        const int first = M_->rows();
        std::vector<int> keep(first);
        for (int r = 0; r < first; ++r) keep[r] = r;
        std::vector<double> nrs(nr.lo.size(), 1.0);
        if (scaled_)
            for (size_t k = 0; k < nr.entries.size(); ++k) {
                double mx = 0.0, mn = kInf;
                for (auto [id, v] : nr.entries[k]) {
                    const double a = std::fabs(v * cs_[id]);
                    if (a > 0) mx = std::max(mx, a), mn = std::min(mn, a);
                }
                if (mx > 0) nrs[k] = pow2(1.0 / std::sqrt(mx * mn));
            }
        rebuild(keep, nr, nrs);
        return first;
    }
    // remove rows; the remaining rows renumber in order. A removed row
    // whose logical was nonbasic leaves a basis of the wrong size, and the
    // next solve crashes.
    void remove_rows(const std::vector<int>& rows) {
        const int m = M_->rows();
        std::vector<char> drop(m, 0);
        for (int r : rows) {
            if (r < 0 || r >= m) throw std::out_of_range("row");
            drop[r] = 1;
        }
        std::vector<int> keep;
        for (int r = 0; r < m; ++r)
            if (!drop[r]) keep.push_back(r);
        rebuild(keep, NewRows{}, {});
    }

    // --- results ------------------------------------------------------------
    double objective() const { return S_->objective(); }
    double lbound(int id) const { return M_->lb(col(id)) * cs_[id]; }
    double ubound(int id) const { return M_->ub(col(id)) * cs_[id]; }
    double value(int id) const { return S_->value(col(id)) * cs_[id]; }      // a structural's value
    double logical(int r) const { return S_->value(r) / rs_[r]; }            // row r's logical s_r
    double reduced_cost(int id) const { return S_->reduced_cost(col(id)) / cs_[id]; }
    // basis position i's structural, basic at a bound (side +1 lower, -1
    // upper): its reduced cost at another optimal dual solution
    // (PrimalSimplex::degenerate_dual), unscaled; 0 none, INFINITY fixed
    double degenerate_reduced_cost(int i, int side) {
        const int h = S_->head(i), m = M_->rows();
        if (h < m) return 0.0;
        const double t = S_->degenerate_dual(i, side);
        return std::isfinite(t) ? t / cs_[h - m] : t;
    }
    std::vector<double> duals() const {
        std::vector<double> y = S_->duals();
        if (scaled_)
            for (size_t i = 0; i < y.size() && i < rs_.size(); ++i) y[i] *= rs_[i];
        return y;
    }
    // Dual proofs, unscaled. Multipliers y on the rows lo_r <= a_r'x <= hi_r
    // give sum_id v_id x_id = y'A x in [L, U], L = sum_r min(y_r lo_r, y_r hi_r)
    // (an infinite side drops). kind 0: y is the certified Farkas vector of
    // the last infeasible solve (false without one); v holds v_id, [lo, hi]
    // = [L, U], an inequality every feasible point meets that the current
    // column bounds cannot. kind 1: y the current duals, the objective proof
    // sum_id (c_id - v_id) x_id <= limit - L for every point with c'x <=
    // limit: v holds c - v, lo = -inf, hi = -L (the caller adds its limit);
    // y or -y, whichever bounds the objective higher over the current
    // column bounds. Both are valid for any y: only their strength needs
    // the LP's own.
    bool dual_proof(int kind, std::vector<double>& v, double& lo, double& hi) {
        const int m = M_->rows(), ns = M_->structurals();
        std::vector<double> y;
        if (kind == 0) {
            if (!S_->farkas(y)) {
                ++proof_no_farkas_;
                return false;
            }
        } else {
            y = S_->duals();
        }
        if ((int)y.size() != m) return false;
        // y'A x >= L with each row's term on its finite side: a multiplier
        // whose side is infinite (a wrong-signed dual, rounding) becomes 0
        std::vector<double> ys(m), vv;
        double best = -kInf;
        for (double sgn : {1.0, -1.0}) {
            double L = 0.0;
            for (int r = 0; r < m; ++r) {
                double yr = sgn * y[r];
                double a, b;
                row_bounds(r, a, b);
                const double side = yr > 0 ? a : b;
                if (yr == 0.0 || !std::isfinite(side)) yr = 0.0;
                ys[r] = yr;   // scaled-row multiplier
                if (yr != 0.0) L += yr * rs_[r] * side;
            }
            vv.assign(ns, 0.0);
            for (int id = 0; id < ns; ++id) {
                const int j = id + m;
                if (!M_->alive(j)) continue;
                const double vj = M_->dot(ys.data(), j) / cs_[id];
                vv[id] = kind == 1 ? M_->obj(j) / cs_[id] - vj : vj;
            }
            // kind 0: v'x >= L, its violation L - max v'x over the bounds;
            // kind 1: (c - v)'x <= limit - L, the bound min (c - v)'x + L
            double ext = 0.0;
            for (int id = 0; id < ns && std::isfinite(ext); ++id) {
                const int j = id + m;
                const double c = vv[id];
                if (c == 0.0 || !M_->alive(j)) continue;
                const bool up = kind == 0 ? c > 0 : c < 0;
                const double x = (up ? M_->ub(j) : M_->lb(j)) * cs_[id];
                ext = std::isfinite(x) ? ext + c * x : (kind == 0 ? kInf : -kInf);
            }
            const double score = kind == 0 ? L - ext : ext + L;
            if (std::isfinite(score) && score > best) {
                best = score, v = vv;
                if (kind == 0) lo = L, hi = kInf;
                else lo = -kInf, hi = -L;
            }
        }
        if (!std::isfinite(best)) ++proof_infinite_;
        return std::isfinite(best);
    }
    long long proof_no_farkas_ = 0, proof_infinite_ = 0;

    // the factors (1 unless scaled): row r's, column id's (x = cs x')
    double row_scale(int r) const { return rs_[r]; }
    double col_scale(int id) const { return cs_[id]; }
    bool scaled() const { return scaled_; }
    const Stats& stats() const { return S_->stats(); }
    IpmResult last_ipm_;
    double crossover_seconds_ = 0.0;
    long long crossover_fixed_ = 0, crossover_face_pivots_ = 0, crossover_dual_infeasible_ = -1;
    PrimalSimplex::PushStats push_stats_;
    bool crossover_skipped_ = false;
    bool fallback_ = false;   // the last barrier() failed and the simplex took over
    double crossover_face_seconds_ = 0.0;
    void reset_stats() { S_->reset_stats(); }
    // the next solve starts from fedlp's own crash basis (as a fresh model does)
    void invalidate_basis() { S_->invalidate_basis(); }
    Options& options() { return opt_; }
    const Options& options() const { return opt_; }

    static void row_senses(const std::vector<double>& lo, const std::vector<double>& hi, std::vector<char>& sense,
                           std::vector<double>& rhs, std::vector<double>& width) {
        for (size_t r = 0; r < lo.size(); ++r) {
            const double a = lo[r], b = hi[r];
            if (a > b) throw std::invalid_argument("row lower bound above upper");
            if (!std::isfinite(a) && !std::isfinite(b)) throw std::invalid_argument("free rows are not supported");
            if (a == b) sense.push_back('E'), rhs.push_back(a), width.push_back(-1);
            else if (!std::isfinite(a)) sense.push_back('L'), rhs.push_back(b), width.push_back(-1);
            else if (!std::isfinite(b)) sense.push_back('G'), rhs.push_back(a), width.push_back(-1);
            else sense.push_back('L'), rhs.push_back(b), width.push_back(b - a);
        }
    }
    static std::vector<char> senses(const std::vector<std::string>& s) {
        std::vector<char> out;
        for (const auto& x : s) {
            if (x == "<" || x == "<=" || x == "L") out.push_back('L');
            else if (x == ">" || x == ">=" || x == "G") out.push_back('G');
            else if (x == "=" || x == "==" || x == "E") out.push_back('E');
            else throw std::invalid_argument("row sense must be <, = or >");
        }
        return out;
    }

private:
    std::unique_ptr<Model> M_;
    std::unique_ptr<PrimalSimplex> S_;
    Options opt_;   // copied into the simplex at each solve: survives rebuilds
    // scaling: model row r is rs_[r] (row r), model column id is
    // (column id) * cs_[id], so x' = x / cs, s' = rs s, c' = c cs
    std::vector<double> rs_, cs_;
    bool fixed_ = false, scaled_ = false;

    static double pow2(double v) {
        if (!(v > 0) || !std::isfinite(v)) return 1.0;
        return std::exp2(std::round(std::log2(v)));
    }
    // a model variable's factor: x_j = var_scale * x'_j (logicals: s = s' / rs)
    double var_scale(int j) const {
        const int m = M_->rows();
        return j < m ? 1.0 / rs_[j] : cs_[j - m];
    }
    // a column into the model, scaled by the rows' factors and its own
    int push_column(double c, double lb, double ub, const int* idx, const double* val, int nnz) {
        double f = 1.0;
        if (scaled_) {
            double mx = 0.0, mn = kInf;
            for (int k = 0; k < nnz; ++k) {
                const double a = std::fabs(val[k] * rs_[idx[k]]);
                if (a > 0) mx = std::max(mx, a), mn = std::min(mn, a);
            }
            if (mx > 0) f = pow2(1.0 / std::sqrt(mx * mn));
        }
        cs_.push_back(f);
        if (f == 1.0 && !scaled_) return M_->add_column(c, lb, ub, idx, val, nnz);
        sbuf_.resize(nnz);
        for (int k = 0; k < nnz; ++k) sbuf_[k] = val[k] * rs_[idx[k]] * f;
        return M_->add_column(c * f, lb / f, ub / f, idx, sbuf_.data(), nnz);
    }
    std::vector<double> sbuf_;

    // The factors, once (the first solve or basis install): geometric mean
    // passes over the structural entries, rows then columns, rounded to
    // powers of 2; nothing when the coefficient range is within
    // scale_min_ratio (0/1 masters stay as they are)
    void fix_scaling() {
        if (fixed_) return;
        fixed_ = true;
        if (opt_.scale != 1) return;
        const int m = M_->rows(), ns = M_->structurals();
        double amax = 0.0, amin = kInf;
        for (int id = 0; id < ns; ++id) {
            const int j = id + m;
            if (!M_->alive(j)) continue;
            const double* v = M_->col_val(j);
            for (int t = 0, nz = M_->col_nnz(j); t < nz; ++t) {
                const double a = std::fabs(v[t]);
                amax = std::max(amax, a), amin = std::min(amin, a);
            }
        }
        if (!(amax > 0) || amax <= opt_.scale_min_ratio * amin) return;
        std::vector<double> r(m, 1.0), c(ns, 1.0), rmx(m), rmn(m);
        for (int pass = 0; pass < 4; ++pass) {
            std::fill(rmx.begin(), rmx.end(), 0.0), std::fill(rmn.begin(), rmn.end(), kInf);
            for (int id = 0; id < ns; ++id) {
                const int j = id + m;
                if (!M_->alive(j)) continue;
                const int* ix = M_->col_idx(j);
                const double* v = M_->col_val(j);
                for (int t = 0, nz = M_->col_nnz(j); t < nz; ++t) {
                    const double a = std::fabs(v[t]) * c[id];
                    rmx[ix[t]] = std::max(rmx[ix[t]], a), rmn[ix[t]] = std::min(rmn[ix[t]], a);
                }
            }
            for (int i = 0; i < m; ++i)
                if (rmx[i] > 0) r[i] = 1.0 / std::sqrt(rmx[i] * rmn[i]);
            for (int id = 0; id < ns; ++id) {
                const int j = id + m;
                if (!M_->alive(j)) continue;
                const int* ix = M_->col_idx(j);
                const double* v = M_->col_val(j);
                double mx = 0.0, mn = kInf;
                for (int t = 0, nz = M_->col_nnz(j); t < nz; ++t) {
                    const double a = std::fabs(v[t]) * r[ix[t]];
                    mx = std::max(mx, a), mn = std::min(mn, a);
                }
                if (mx > 0) c[id] = 1.0 / std::sqrt(mx * mn);
            }
        }
        for (double& x : r) x = pow2(x);
        for (double& x : c) x = pow2(x);
        bool any = false;
        for (double x : r) any |= x != 1.0;
        for (double x : c) any |= x != 1.0;
        if (!any) return;
        std::vector<int> keep(m);
        for (int i = 0; i < m; ++i) keep[i] = i;
        // the model again with these factors (it was unscaled until now)
        std::vector<double> colf = c;
        cs_.assign(ns, 1.0);
        rebuild(keep, NewRows{}, {}, &r, &colf);
        scaled_ = true;
        ++stats_scalings_;
    }
    long long stats_scalings_ = 0;

    int col(int id) const {
        if (id < 0 || id >= M_->structurals()) throw std::out_of_range("column id");
        return id + M_->rows();
    }
    // row r's bounds, unscaled
    void row_bounds(int r, double& lo, double& hi) const {
        const char sn = M_->sense(r);
        const double f = rs_[r];
        const double b = M_->rhs()[r] / f;
        if (sn == 'E') lo = hi = b;
        else if (sn == 'G') lo = b, hi = kInf;
        else lo = std::isfinite(M_->ub(r)) ? b - M_->ub(r) / f : -kInf, hi = b;
    }

    // The model again with rows keep (old indices, in order) and then nr
    // (their factors new_rs), the same structural columns (removed ones stay
    // removed, so ids hold), and the old basis with the new rows' logicals
    // basic. set_rs / set_cs: new factors for the kept rows / every column
    // (fix_scaling), else the current ones stay.
    void rebuild(const std::vector<int>& keep, const NewRows& nr, const std::vector<double>& new_rs,
                 const std::vector<double>* set_rs = nullptr, const std::vector<double>* set_cs = nullptr) {
        const int m = M_->rows(), ns = M_->structurals();
        const bool had = S_->has_basis();
        std::vector<double> lo, hi, rs2;
        std::vector<int> newrow(m, -1);
        for (int r : keep) {
            double a, b;
            row_bounds(r, a, b);   // unscaled
            newrow[r] = (int)lo.size();
            lo.push_back(a), hi.push_back(b), rs2.push_back(set_rs ? (*set_rs)[r] : rs_[r]);
        }
        for (size_t k = 0; k < nr.lo.size(); ++k)
            lo.push_back(nr.lo[k]), hi.push_back(nr.hi[k]), rs2.push_back(k < new_rs.size() ? new_rs[k] : 1.0);
        const int m2 = (int)lo.size();
        std::vector<double> cs2 = set_cs ? *set_cs : cs_;
        for (int r = 0; r < m2; ++r) lo[r] *= rs2[r], hi[r] *= rs2[r];
        std::vector<char> sense;
        std::vector<double> rhs, width;
        row_senses(lo, hi, sense, rhs, width);
        auto M2 = std::make_unique<Model>(sense, rhs);
        for (int r = 0; r < m2; ++r)
            if (width[r] >= 0) M2->set_logical_ub(r, width[r]);
        // the new rows' entries by column (unscaled)
        std::vector<std::vector<std::pair<int, double>>> extra(ns);
        for (size_t k = 0; k < nr.entries.size(); ++k)
            for (auto [id, v] : nr.entries[k]) extra[id].push_back({m2 - (int)nr.lo.size() + (int)k, v});
        std::vector<int> ix;
        std::vector<double> vx;
        for (int id = 0; id < ns; ++id) {
            const int j = id + m;
            ix.clear(), vx.clear();
            const int* ci = M_->col_idx(j);
            const double* cv = M_->col_val(j);
            const double c0 = cs_[id], c2 = cs2[id];
            for (int t = 0, nz = M_->col_nnz(j); t < nz; ++t)
                if (newrow[ci[t]] >= 0) {
                    const int r2 = newrow[ci[t]];
                    ix.push_back(r2), vx.push_back(cv[t] / (rs_[ci[t]] * c0) * rs2[r2] * c2);
                }
            for (auto [r, v] : extra[id]) ix.push_back(r), vx.push_back(v * rs2[r] * c2);
            M2->add_column(M_->obj(j) / c0 * c2, M_->lb(j) * c0 / c2, M_->ub(j) * c0 / c2, ix.data(), vx.data(),
                           (int)ix.size());
            if (!M_->alive(j)) M2->remove_column(id + m2);
        }
        rs_ = std::move(rs2), cs_ = std::move(cs2);
        // basis: kept logicals and structurals as they were, new logicals basic
        std::vector<char> want(m2 + ns, 1);
        for (int r : keep) want[newrow[r]] = S_->var_status(r);
        for (int r = m2 - (int)nr.lo.size(); r < m2; ++r) want[r] = 0;
        for (int id = 0; id < ns; ++id) want[id + m2] = S_->var_status(id + m);
        // DSE weights by variable carry over (the old rows of B^-1 do not
        // change); the new rows' logicals take one BTRAN each. (HiGHS sets
        // them to 1; exact weights for every row made cuts in the tree cost
        // O(m^2) per call)
        std::vector<double> wnew;
        if (had) {
            const std::vector<double> wold = S_->dual_weights();
            if (!wold.empty()) {
                wnew.assign(m2 + ns, 0.0);
                for (int r : keep) wnew[newrow[r]] = wold[r];
                for (int r = m2 - (int)nr.lo.size(); r < m2; ++r) wnew[r] = PrimalSimplex::kDseUnknown;
                for (int id = 0; id < ns; ++id) wnew[id + m2] = wold[id + m];
            }
        }
        auto S2 = std::make_unique<PrimalSimplex>(*M2);
        for (int id = 0; id < ns; ++id)
            if (!M2->alive(id + m2)) S2->column_removed(id + m2);
        S2->opt = opt_;
        M_.swap(M2);
        S_.swap(S2);   // the old simplex (and its reference to the old model) goes first
        S2.reset();
        M2.reset();
        if (had && S_->warm_start(want) && !wnew.empty()) S_->set_dual_weights(wnew);
    }
};

}  // namespace fedlp
