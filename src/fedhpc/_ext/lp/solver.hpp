// fedlp's Solver façade: Model + PrimalSimplex behind user column ids
// (structural columns numbered from 0 in insertion order; the logicals are
// hidden), with rows appended and removed by rebuilding the model around
// the same basis. Free of Python: the _fedlp module wraps it for numpy, and
// fedmip's tree search (src/fedhpc/_ext/mip) drives it directly.
//
// ModelData is the LP as plain arrays (rows lo <= a'x <= hi, structural
// columns in CSC), so a solver can be exported from one extension module
// and rebuilt bit-for-bit in another: the same rows, columns, ids and
// therefore the same bases.
#pragma once

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "model.hpp"
#include "primal.hpp"

namespace fedlp {

// Every Options field, for bindings and option dictionaries: X(type, name)
#define FEDLP_OPTION_FIELDS(X)                                                                    \
    X(double, primal_tol) X(double, feas_accept) X(double, dual_tol) X(double, pivot_tol)         \
    X(double, perturb) X(int, degenerate_trigger) X(int, refactor_interval)                       \
    X(long long, max_iter) X(long long, phase1_limit) X(int, dse_exact_max_rows)                  \
    X(double, time_limit) X(bool, sifting) X(int, partial_min_cols) X(int, mp_min_cols)           \
    X(int, mp_candidates) X(int, mp_max_minor) X(int, threads) X(long long, parallel_min_nnz)     \
    X(bool, dual) X(int, dual_pricing) X(bool, dual_flip) X(int, dual_flip_min_rows)              \
    X(bool, dual_sift) X(int, dual_row_copy_min_rows) X(bool, bfrt) X(bool, dse_exact)            \
    X(int, dual_refactor_interval) X(bool, dual_perturb) X(double, dual_perturb_scale)            \
    X(int, factor) X(int, lu_refactor_interval) X(int, dense_max_rows)                            \
    X(int, sparse_refactor_interval) X(int, work_min) X(double, work_per_row)                     \
    X(int, warm_max_updates) X(double, residual_tol)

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
        : M_(std::make_unique<Model>(sense, rhs)), S_(std::make_unique<PrimalSimplex>(*M_)) {}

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
            d.obj.push_back(M_->obj(j)), d.lb.push_back(M_->lb(j)), d.ub.push_back(M_->ub(j));
            d.alive.push_back(M_->alive(j) ? 1 : 0);
            const int* ci = M_->col_idx(j);
            const double* cv = M_->col_val(j);
            for (int t = 0, nz = M_->col_nnz(j); t < nz; ++t) d.idx.push_back(ci[t]), d.val.push_back(cv[t]);
            d.start.push_back((int)d.idx.size());
        }
        return d;
    }

    int rows() const { return M_->rows(); }
    int cols() const { return M_->structurals(); }

    int add_column(double c, double lb, double ub, const int* idx, const double* val, int nnz) {
        int j = M_->add_column(c, lb, ub, idx, val, nnz);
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
            M_->add_column(c[k], lb[k], ub[k], idx + a, val + a, b - a);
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
            M_->set_obj(j, costs[k]);
            S_->cost_changed(j, old);
        }
    }

    void set_bounds(int id, double lb, double ub) {
        const int j = col(id);
        M_->set_bounds(j, lb, ub);
        S_->bounds_changed(j);
    }
    double lb(int id) const { return M_->lb(col(id)); }
    double ub(int id) const { return M_->ub(col(id)); }

    // one solve with these limits, the stats reset first
    Status solve_counted(long long max_iter, double time_limit) {
        opt_.max_iter = max_iter, opt_.time_limit = time_limit;
        S_->reset_stats();
        return solve();
    }
    Status solve() {
        S_->opt = opt_;
        return S_->solve();
    }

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
        S_->opt = opt_;
        return S_->warm_start(want);
    }
    // DSE weights per variable (0 for nonbasic), empty when not exact
    std::vector<double> dual_weights() const { return S_->dual_weights(); }
    bool set_dual_weights(const std::vector<double>& w) { return S_->set_dual_weights(w); }
    // a fresh factor before reading tableau rows (PrimalSimplex::refresh_factor);
    // basis positions may change, so read basic_head after it
    bool refresh_factor() { return S_->refresh_factor(); }
    // per basis position: >= 0 a structural id, -1 - r the logical of row r
    int basic_head(int i) const {
        const int j = S_->head(i), m = M_->rows();
        return j >= m ? j - m : -1 - j;
    }
    // row i of B^-1 A over the nonbasic columns, ids encoded as basic_head's
    void tableau_row(int i, std::vector<int>& ids, std::vector<double>& vals) {
        if (i < 0 || i >= M_->rows()) throw std::out_of_range("basis position");
        S_->tableau_row(i, ids, vals);
        const int m = M_->rows();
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
        rebuild(keep, nr);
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
        rebuild(keep, NewRows{});
    }

    // --- results ------------------------------------------------------------
    double objective() const { return S_->objective(); }
    double value(int id) const { return S_->value(col(id)); }           // a structural's value
    double logical(int r) const { return S_->value(r); }                // row r's logical s_r
    double reduced_cost(int id) const { return S_->reduced_cost(col(id)); }
    const std::vector<double>& duals() const { return S_->duals(); }
    const Stats& stats() const { return S_->stats(); }
    void reset_stats() { S_->reset_stats(); }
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

    int col(int id) const {
        if (id < 0 || id >= M_->structurals()) throw std::out_of_range("column id");
        return id + M_->rows();
    }
    void row_bounds(int r, double& lo, double& hi) const {
        const char sn = M_->sense(r);
        const double b = M_->rhs()[r];
        if (sn == 'E') lo = hi = b;
        else if (sn == 'G') lo = b, hi = kInf;
        else lo = std::isfinite(M_->ub(r)) ? b - M_->ub(r) : -kInf, hi = b;
    }

    // The model again with rows keep (old indices, in order) and then nr,
    // the same structural columns (removed ones stay removed, so ids hold),
    // and the old basis with the new rows' logicals basic.
    void rebuild(const std::vector<int>& keep, const NewRows& nr) {
        const int m = M_->rows(), ns = M_->structurals();
        const bool had = S_->has_basis();
        std::vector<double> lo, hi;
        std::vector<int> newrow(m, -1);
        for (int r : keep) {
            double a, b;
            row_bounds(r, a, b);
            newrow[r] = (int)lo.size();
            lo.push_back(a), hi.push_back(b);
        }
        for (size_t k = 0; k < nr.lo.size(); ++k) lo.push_back(nr.lo[k]), hi.push_back(nr.hi[k]);
        const int m2 = (int)lo.size();
        std::vector<char> sense;
        std::vector<double> rhs, width;
        row_senses(lo, hi, sense, rhs, width);
        auto M2 = std::make_unique<Model>(sense, rhs);
        for (int r = 0; r < m2; ++r)
            if (width[r] >= 0) M2->set_logical_ub(r, width[r]);
        // the new rows' entries by column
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
            for (int t = 0, nz = M_->col_nnz(j); t < nz; ++t)
                if (newrow[ci[t]] >= 0) ix.push_back(newrow[ci[t]]), vx.push_back(cv[t]);
            for (auto [r, v] : extra[id]) ix.push_back(r), vx.push_back(v);
            M2->add_column(M_->obj(j), M_->lb(j), M_->ub(j), ix.data(), vx.data(), (int)ix.size());
            if (!M_->alive(j)) M2->remove_column(id + m2);
        }
        // basis: kept logicals and structurals as they were, new logicals basic
        std::vector<char> want(m2 + ns, 1);
        for (int r : keep) want[newrow[r]] = S_->var_status(r);
        for (int r = m2 - (int)nr.lo.size(); r < m2; ++r) want[r] = 0;
        for (int id = 0; id < ns; ++id) want[id + m2] = S_->var_status(id + m);
        auto S2 = std::make_unique<PrimalSimplex>(*M2);
        for (int id = 0; id < ns; ++id)
            if (!M2->alive(id + m2)) S2->column_removed(id + m2);
        S2->opt = opt_;
        M_.swap(M2);
        S_.swap(S2);   // the old simplex (and its reference to the old model) goes first
        S2.reset();
        M2.reset();
        if (had) S_->warm_start(want);
    }
};

}  // namespace fedlp
