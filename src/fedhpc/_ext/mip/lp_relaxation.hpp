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
#include <chrono>
#include <cmath>
#include <memory>
#include <numeric>
#include <vector>

#include "../lp/solver.hpp"
#include "model.hpp"
#include "reformulate.hpp"

namespace fedmip {

using Clock = std::chrono::steady_clock;

enum LpStatus { LP_OPTIMAL = 0, LP_INFEASIBLE = 1, LP_UNBOUNDED = 2, LP_ITERATION_LIMIT = 3, LP_NUMERICAL = 5 };

struct LpState {
    std::vector<char> status;   // per fedlp variable (logicals first)
    std::vector<float> weight;  // DSE weights of the basic variables in index order; empty: not exact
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
            if (!ib.blocks.empty()) net_ = std::make_shared<const NetworkForm>(network_form(P, ib));
        }
        slack0_ = k;
        const NetworkForm* N = net_.get();
        S_ = fedlp::Solver::ranged(N ? N->row_lo : P.row_lo, N ? N->row_hi : P.row_hi);
        S_.options() = options;
        if (S_.options().scale < 0) S_.options().scale = 1;   // fedlp scales the MIP's LPs unless told not to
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
        for (int j = 0; j < n_; ++j) lb[j] = free_[j] ? 0.0 : P.lb[j], ub[j] = free_[j] ? INFINITY : P.ub[j];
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

    // one solve, at most iteration_limit pivots (0: none) and not past the
    // deadline; ITERATION_LIMIT also when the deadline passes mid-solve
    int solve(long long iteration_limit, Clock::time_point deadline) {
        const double left = std::chrono::duration<double>(deadline - Clock::now()).count();
        const fedlp::Status st =
            S_.solve_counted(iteration_limit > 0 ? iteration_limit : (1LL << 62), std::max(0.01, left));
        ++solves_;
        iterations_ += S_.stats().iterations;
        seconds_ += S_.stats().seconds;
        status_ = (int)st;
        return status_;
    }
    int status() const { return status_; }
    long long iterations() const { return iterations_; }
    // basis restores reached by factor updates / by a refactorisation
    long long restores_updated() const { return restores_updated_; }
    long long restores_refactored() const { return restores_refactored_; }
    double seconds() const { return seconds_; }
    long long solves() const { return solves_; }
    long long rebuilds() const { return rebuilds_; }

    double objective() const { return S_.objective() + offset_; }
    void x(std::vector<double>& out) const {
        out.resize(n_);
        for (int j = 0; j < n_; ++j) out[j] = S_.value(j) - (neg_[j] >= 0 ? S_.value(neg_[j]) : 0.0);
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
    // lp.py's reduced_costs(): fedlp's reduced cost of each problem column
    // (the positive part for a split column) and its status as get_basis reads it
    void raw_reduced_costs(std::vector<double>& d, std::vector<char>& status) const {
        d.resize(n_), status.resize(n_);
        const int m = S_.rows();
        for (int j = 0; j < n_; ++j) d[j] = S_.reduced_cost(j), status[j] = S_.var_status(m + j);
    }

    LpState state() const {
        LpState s;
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
    bool set_state(const LpState& s) {
        const size_t want = (size_t)(S_.rows() + S_.cols());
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
            w.insert(w.end(), added, 1.0f);
            if (old_basic_logicals < s.weight.size()) w.insert(w.end(), s.weight.begin() + old_basic_logicals, s.weight.end());
        }
        return install(st, w);
    }
    // fedlp's crash (an unusable basis: every variable at its lower bound)
    void crash() { S_.set_basis(std::vector<char>(S_.rows() + S_.cols(), 1)); }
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
    double row_lo(int r) const { return row_lo_[r]; }
    double row_hi(int r) const { return row_hi_[r]; }

    // append rows; returns the first new row's index
    int add_rows(const std::vector<LpRow>& rows) {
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
        for (const LpRow& r : rows) cuts_.push_back(r), row_lo_.push_back(r.lo), row_hi_.push_back(r.hi);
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
        for (size_t k = 0; k < cuts_.size(); ++k)
            if (!drop[k]) keep.push_back(std::move(cuts_[k]));
        cuts_.swap(keep);
        row_lo_.resize(m0_), row_hi_.resize(m0_);
        for (const LpRow& r : cuts_) row_lo_.push_back(r.lo), row_hi_.push_back(r.hi);
    }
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
        const long long upd = S_.stats().warm_updated;
        const bool ok = S_.set_basis(status);
        (S_.stats().warm_updated > upd ? restores_updated_ : restores_refactored_) += 1;
        if (!ok) return false;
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
    std::vector<int> ids_;
    std::vector<double> vals_;
    long long iterations_ = 0, solves_ = 0, rebuilds_ = 0;
    long long restores_updated_ = 0, restores_refactored_ = 0;
    double seconds_ = 0.0;
    int status_ = -1;
};

}  // namespace fedmip
