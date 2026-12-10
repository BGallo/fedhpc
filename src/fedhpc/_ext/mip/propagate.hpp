// Activity-based domain propagation (feasibility-based bound tightening),
// event driven: a row is examined only when one of its columns' bounds has
// changed since it was last examined (SCIP's and Gurobi's scheme; Achterberg
// 2007, ch. 7), where fedhpc.mip's vectorised Python version re-derived
// every row each round.
//
// Row i, lo_i <= sum_j a_ij x_j <= hi_i. Its activity bounds (finite parts
// and counts of infinite contributions) are kept up to date on every bound
// change and undo, as HiGHS's HighsDomain does, so deciding whether a woken
// row can tighten anything costs O(1) instead of a pass over the row: with
// each row's span fixed at reset() (the loosest domain the propagator sees,
// so it bounds every later span) a row is scanned only when its slack is
// below that span or it looks infeasible, and then its activity is first
// recomputed exactly, so drift never decides a deduction. With
// the entry's own contribution removed (Brearley, Mitra & Williams 1975):
//
//     a > 0:  x_j <= (hi - minact^{-j}) / a,   x_j >= (lo - maxact^{-j}) / a
//     a < 0:  x_j >= (hi - minact^{-j}) / a,   x_j <= (lo - maxact^{-j}) / a
//
// A row whose slack hi - minact (lo side: maxact - lo) is at least its
// largest |a_j| (u_j - l_j) cannot tighten anything from that side and is
// skipped after the first pass. Integer bounds round inwards with int_tol;
// a continuous bound moves only by more than min_rel_change of its width.
// Updates apply at once (Gauss-Seidel): later entries of the same row use
// the activity computed at the scan's start, which holds the looser bounds,
// so every bound is still implied. Sound, incomplete, as the Python one.
//
// The domain lives here with a trail: change() tightens and propagates,
// undo(level) restores every bound changed since level(). Dives and
// backtracking fix-and-propagate push and pop without copying the domain.
#pragma once
#include "work.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace fedmip {

constexpr double kInf = std::numeric_limits<double>::infinity();

struct PropOptions {
    double int_tol = 1e-6;
    double feas_tol = 1e-6;
    double min_rel_change = 1e-3;
    double max_abs_bound = 1e9;
    long long max_work = 0;   // entry visits per call before stopping (0: 200 nnz + 1e6)
};

class Propagator {
public:
    PropOptions opt;

    Propagator(int m, int n, std::vector<int> rstart, std::vector<int> col, std::vector<double> val,
               std::vector<double> row_lo, std::vector<double> row_hi, std::vector<char> integer)
        : m_(m), n_(n), rstart_(std::move(rstart)), col_(std::move(col)), val_(std::move(val)),
          lo_(std::move(row_lo)), hi_(std::move(row_hi)), int_(std::move(integer)) {
        build_columns();
        lb_.assign(n_, 0.0), ub_.assign(n_, 0.0);
        inq_.assign(m_, 0);
        kind_.assign(m_, 0), age_.assign(m_, 0), dead_.assign(m_, 0);
        tmark_.assign(n_, 0);
    }

    // Append rows lo <= a'x <= hi (CSR over columns, start[0] == 0): the
    // domain and its trail are kept; the new rows are examined from the
    // next change() or propagate_all() that reaches them (their span at the
    // base domain is unknown: they are scanned whenever woken).
    // kind: 0 a model row (kept for good), 1 a dual proof, 2 a conflict
    // (learned rows: aged by age_pool, removed when stale)
    void add_rows(int k, const int* start, const int* col, const double* val, const double* lo, const double* hi,
                  int kind = 0) {
        const int m0 = m_;
        for (int r = 0; r < k; ++r) {
            kind_.push_back((char)kind), age_.push_back(0), dead_.push_back(0);
            if (kind) ++live_[kind], live_nnz_ += start[r + 1] - start[r];
        }
        for (int r = 0; r < k; ++r) {
            for (int e = start[r]; e < start[r + 1]; ++e) {
                if (col[e] < 0 || col[e] >= n_) throw std::out_of_range("column");
                col_.push_back(col[e]), val_.push_back(val[e]);
            }
            rstart_.push_back((int)col_.size());
            lo_.push_back(lo[r]), hi_.push_back(hi[r]);
        }
        m_ += k;
        build_columns();
        clear_queue();
        inq_.assign(m_, 0);
        if ((int)act_.size() == m0) {
            act_.resize(m_), span_.resize(m_, kInf);
            for (int i = m0; i < m_; ++i) act_[i] = activity(i);
        }
    }

    int rows() const { return m_; }
    // learned rows alive of a kind (1 proofs, 2 conflicts)
    int pool_live(int kind) const { return live_[kind]; }
    long long pool_removed() const { return pool_removed_; }

    // HiGHS's pool aging (HighsCutPool / HighsConflictPool::performAging):
    // each live learned row of the kind gets a year older; past agelim it
    // goes. While more than soft_limit rows of the kind live, the limit is
    // lowered (not below 5) until the survivors fit. A row's age goes back
    // to 0 whenever it tightens a bound or proves infeasibility (examine).
    // Dead rows are skipped at once and compacted away once their entries
    // outweigh the live learned ones. Call between propagations.
    void age_pool(int kind, int agelim, int soft_limit) {
        if (live_[kind] == 0) return;
        int lim = agelim;
        if (live_[kind] > soft_limit) {
            std::vector<int> dist(agelim + 2, 0);
            for (int i = 0; i < m_; ++i)
                if (kind_[i] == kind && !dead_[i]) ++dist[std::min(age_[i] + 1, agelim + 1)];
            int live = live_[kind];
            for (int a = agelim + 1; a > lim; --a) live -= dist[a];
            while (lim > 5 && live > soft_limit) live -= dist[lim], --lim;
        }
        for (int i = 0; i < m_; ++i) {
            if (kind_[i] != kind || dead_[i]) continue;
            if (++age_[i] > lim) {
                dead_[i] = 1, --live_[kind], ++pool_removed_;
                const int len = rstart_[i + 1] - rstart_[i];
                live_nnz_ -= len, dead_nnz_ += len;
            }
        }
        if (dead_nnz_ > std::max<long long>(4096, live_nnz_)) compact();
    }
    int cols() const { return n_; }
    const std::vector<double>& lb() const { return lb_; }
    const std::vector<double>& ub() const { return ub_; }
    int infeasible_row() const { return bad_row_; }
    long long tightened() const { return tightened_; }
    int rounds() const { return rounds_; }
    long long work() const { return work_; }

    // the columns whose bounds changed since level (each once)
    std::vector<int> changed_since(size_t level) {
        std::vector<int> out;
        for (size_t t = level; t < trail_.size(); ++t) {
            const int j = trail_[t].j;
            if (!inq_col_mark(j)) out.push_back(j);
        }
        for (int j : out) colmark_[j] = 0;
        return out;
    }

    // a fresh domain (clears the trail)
    void reset(const double* lb, const double* ub) {
        lb_.assign(lb, lb + n_), ub_.assign(ub, ub + n_);
        trail_.clear();
        touch_all();
        act_.resize(m_), span_.resize(m_);
        for (int i = 0; i < m_; ++i) {
            act_[i] = activity(i);
            span_[i] = act_[i].inf_span ? kInf : act_[i].span;
        }
    }
    size_t level() const { return trail_.size(); }
    void undo(size_t level) {
        while (trail_.size() > level) {
            const Change& c = trail_.back();
            double& b = (c.upper ? ub_ : lb_)[c.j];
            move_act(c.j, c.upper, b, c.old);
            b = c.old;
            touch(c.j);
            trail_.pop_back();
        }
    }
    // the current domain becomes the base: the trail is dropped (level 0)
    void commit() { trail_.clear(); }

    // The columns whose bounds were set or undone since the last drain (a
    // superset of those that differ; every column after a reset): a
    // consumer mirroring the domain, as the tree search's LP, visits only
    // those. f(j) is called once per column, in column order (so the LP
    // sees bound changes in the order a vector install makes them).
    template <class F>
    void drain_touched(F&& f) {
        if (touched_all_) {
            for (int j = 0; j < n_; ++j) f(j);
            for (int j : touched_) tmark_[j] = 0;
        } else {
            std::sort(touched_.begin(), touched_.end());
            for (int j : touched_) tmark_[j] = 0, f(j);
        }
        touched_.clear();
        touched_all_ = false;
    }
    void touch_all() {
        touched_all_ = true;
        for (int j : touched_) tmark_[j] = 0;
        touched_.clear();
    }

    // Tighten the given bounds (never loosens) and propagate from their
    // rows; false when the domain becomes empty (the caller undoes).
    bool change(const int* js, const double* nl, const double* nu, int k, int max_rounds) {
        clear_queue();
        for (int t = 0; t < k; ++t) {
            const int j = js[t];
            bool moved = false;
            if (nl[t] > lb_[j]) set_bound(j, false, nl[t]), moved = true;
            if (nu[t] < ub_[j]) set_bound(j, true, nu[t]), moved = true;
            if (!moved) continue;
            if (lb_[j] > ub_[j] + opt.feas_tol * (1.0 + std::fabs(ub_[j]))) {
                bad_row_ = -1;
                return false;
            }
            if (lb_[j] > ub_[j]) {   // crossing within tolerance: snap (as tighten)
                const double mid = int_[j] ? std::round(lb_[j]) : 0.5 * (lb_[j] + ub_[j]);
                set_bound(j, false, mid), set_bound(j, true, mid);
            }
            wake(j);
        }
        return run(max_rounds);
    }

    // Propagate the whole current domain (every row, or the given ones).
    bool propagate_all(int max_rounds, const int* rows = nullptr, int nrows = -1) {
        clear_queue();
        if (rows) {
            for (int t = 0; t < nrows; ++t) push(rows[t]);
        } else {
            for (int i = 0; i < m_; ++i) push(i);
        }
        return run(max_rounds);
    }

    // row i's activity bounds under the current domain (cached ones when kept)
    void row_activity(int i, double& mn, double& mx) const {
        const Act a = act_.empty() ? activity(i) : act_[i];
        mn = a.nmin ? -kInf : a.fmin;
        mx = a.nmax ? kInf : a.fmax;
    }
    double row_lo(int i) const { return lo_[i]; }
    double row_hi(int i) const { return hi_[i]; }
    // lower row i's upper side (the cutoff row after a new incumbent); the
    // row is examined by the next propagation that reaches it
    void set_row_hi(int i, double v) {
        if (v < hi_[i]) hi_[i] = v;
    }
    // column j's rows and coefficients
    int col_begin(int j) const { return cstart_[j]; }
    int col_end(int j) const { return cstart_[j + 1]; }
    int col_row(int e) const { return crow_[e]; }
    double col_val(int e) const { return cval_[e]; }
    int row_begin(int i) const { return rstart_[i]; }
    int row_end(int i) const { return rstart_[i + 1]; }
    int row_col(int e) const { return col_[e]; }
    double row_val(int e) const { return val_[e]; }

    // activity bounds of every row under the current domain
    void activity_bounds(double* mn, double* mx) const {
        for (int i = 0; i < m_; ++i) {
            Act a = activity(i);
            mn[i] = a.nmin ? -kInf : a.fmin;
            mx[i] = a.nmax ? kInf : a.fmax;
        }
    }

private:
    struct Change {
        int j;
        bool upper;
        double old;
    };
    struct Act {
        double fmin = 0.0, fmax = 0.0, span = 0.0;   // span: max |a| (u - l) over finite ranges
        int nmin = 0, nmax = 0;
        bool inf_span = false;
    };

    int m_, n_;
    std::vector<int> rstart_, col_, cstart_, crow_;
    std::vector<double> val_, lo_, hi_;
    std::vector<char> int_;
    std::vector<double> lb_, ub_;
    std::vector<Change> trail_;
    std::vector<int> queue_, next_;
    std::vector<char> inq_;
    std::vector<char> colmark_;
    bool inq_col_mark(int j) {
        if ((int)colmark_.size() != n_) colmark_.assign(n_, 0);
        if (colmark_[j]) return true;
        colmark_[j] = 1;
        return false;
    }
    std::vector<int> touched_;
    std::vector<char> tmark_;
    bool touched_all_ = true;
    void touch(int j) {
        if (!touched_all_ && !tmark_[j]) tmark_[j] = 1, touched_.push_back(j);
    }
    void build_columns() {
        // column-wise copy: rows to wake when a bound changes
        cstart_.assign(n_ + 1, 0);
        for (int e = 0, ne = (int)col_.size(); e < ne; ++e) ++cstart_[col_[e] + 1];
        for (int j = 0; j < n_; ++j) cstart_[j + 1] += cstart_[j];
        crow_.resize(col_.size()), cval_.resize(col_.size());
        std::vector<int> fill(cstart_.begin(), cstart_.end() - 1);
        for (int i = 0; i < m_; ++i)
            for (int e = rstart_[i]; e < rstart_[i + 1]; ++e) {
                const int at = fill[col_[e]]++;
                crow_[at] = i, cval_[at] = val_[e];
            }
    }
    std::vector<double> cval_;
    std::vector<Act> act_;       // the rows' activity bounds under the current domain (empty before reset)
    std::vector<double> span_;   // max |a| (u - l) at reset(): bounds every later span
    // the activities of column j's rows as its bound moves from old to nw
    void move_act(int j, bool upper, double old, double nw) {
        if ((int)act_.size() != m_ || old == nw) return;
        for (int e = cstart_[j]; e < cstart_[j + 1]; ++e) {
            const double v = cval_[e];
            Act& a = act_[crow_[e]];
            // a lower bound feeds minact when v > 0 and maxact when v < 0
            const bool to_min = (v > 0) != upper;
            double& f = to_min ? a.fmin : a.fmax;
            int& cnt = to_min ? a.nmin : a.nmax;
            const double co = v * old, cn = v * nw;
            if (std::isfinite(co)) f -= co; else --cnt;
            if (std::isfinite(cn)) f += cn; else ++cnt;
        }
    }
    int bad_row_ = -1, rounds_ = 0;
    std::vector<char> kind_, dead_;
    std::vector<int> age_;
    int live_[3] = {0, 0, 0};
    long long live_nnz_ = 0, dead_nnz_ = 0, pool_removed_ = 0;
    // drop the dead rows (renumbers the rows after the first dead one)
    void compact() {
        clear_queue();
        std::vector<int> rs{0}, cl;
        std::vector<double> vl, lo, hi;
        std::vector<char> kd, dd;
        std::vector<int> ag;
        std::vector<Act> act;
        std::vector<double> span;
        const bool keep_act = (int)act_.size() == m_;
        for (int i = 0; i < m_; ++i) {
            if (dead_[i]) continue;
            for (int e = rstart_[i]; e < rstart_[i + 1]; ++e) cl.push_back(col_[e]), vl.push_back(val_[e]);
            rs.push_back((int)cl.size());
            lo.push_back(lo_[i]), hi.push_back(hi_[i]);
            kd.push_back(kind_[i]), dd.push_back(0), ag.push_back(age_[i]);
            if (keep_act) act.push_back(act_[i]), span.push_back(span_[i]);
        }
        m_ = (int)lo.size();
        rstart_.swap(rs), col_.swap(cl), val_.swap(vl), lo_.swap(lo), hi_.swap(hi);
        kind_.swap(kd), dead_.swap(dd), age_.swap(ag);
        if (keep_act) act_.swap(act), span_.swap(span);
        inq_.assign(m_, 0);
        dead_nnz_ = 0;
        bad_row_ = -1;
        build_columns();
    }
    long long tightened_ = 0, work_ = 0;

    void set_bound(int j, bool upper, double v) {
        double& b = upper ? ub_[j] : lb_[j];
        trail_.push_back({j, upper, b});
        move_act(j, upper, b, v);
        b = v;
        touch(j);
        ++tightened_;
    }
    void push(int i) {
        if (!inq_[i]) inq_[i] = 1, next_.push_back(i);
    }
    void wake(int j) {
        for (int e = cstart_[j]; e < cstart_[j + 1]; ++e) push(crow_[e]);
    }
    void clear_queue() {
        for (int i : next_) inq_[i] = 0;
        for (int i : queue_) inq_[i] = 0;
        next_.clear(), queue_.clear();
        add_work(work_);
        bad_row_ = -1, tightened_ = 0, rounds_ = 0, work_ = 0;
    }

    Act activity(int i) const {
        Act a;
        for (int e = rstart_[i]; e < rstart_[i + 1]; ++e) {
            const int j = col_[e];
            const double v = val_[e], l = lb_[j], u = ub_[j];
            const double cmin = v > 0 ? v * l : v * u, cmax = v > 0 ? v * u : v * l;
            if (std::isfinite(cmin)) a.fmin += cmin; else ++a.nmin;
            if (std::isfinite(cmax)) a.fmax += cmax; else ++a.nmax;
            const double w = std::fabs(v) * (u - l);
            if (std::isfinite(w)) a.span = std::max(a.span, w); else a.inf_span = true;
        }
        return a;
    }

    bool run(int max_rounds) {
        const long long cap = opt.max_work > 0 ? opt.max_work : 200LL * (long long)col_.size() + 1000000;
        while (!next_.empty() && rounds_ < max_rounds) {
            ++rounds_;
            queue_.swap(next_);
            next_.clear();
            for (size_t t = 0; t < queue_.size(); ++t) {
                const int i = queue_[t];
                inq_[i] = 0;
                if (!examine(i)) {
                    for (size_t u = t + 1; u < queue_.size(); ++u) inq_[queue_[u]] = 0;
                    queue_.clear();
                    return false;
                }
                if (work_ > cap) {
                    for (size_t u = t + 1; u < queue_.size(); ++u) inq_[queue_[u]] = 0;
                    queue_.clear();
                    return true;
                }
            }
            queue_.clear();
        }
        return true;
    }

    // examine row i: infeasibility, then the bounds it implies
    bool examine(int i) {
        const int s = rstart_[i], f = rstart_[i + 1];
        const double hi = hi_[i], lo = lo_[i];
        if ((int)act_.size() == m_) {
            // O(1): can this row be infeasible or tighten anything? (the
            // stored activity may carry rounding; the margins absorb it)
            const Act& q = act_[i];
            const double sp = span_[i];
            const double mg = 1e-9 * (1.0 + std::fabs(q.fmin) + std::fabs(q.fmax));
            const bool inf_hi = std::isfinite(hi) && q.nmin == 0 && q.fmin - mg > hi + opt.feas_tol * (1.0 + std::fabs(hi));
            const bool inf_lo = std::isfinite(lo) && q.nmax == 0 && q.fmax + mg < lo - opt.feas_tol * (1.0 + std::fabs(lo));
            const bool may_hi = std::isfinite(hi) && q.nmin <= 1 && (!std::isfinite(sp) || q.nmin == 1 || hi - q.fmin < sp + mg);
            const bool may_lo = std::isfinite(lo) && q.nmax <= 1 && (!std::isfinite(sp) || q.nmax == 1 || q.fmax - lo < sp + mg);
            work_ += 1;
            if (!inf_hi && !inf_lo && !may_hi && !may_lo) return true;
        }
        if (dead_[i]) return true;
        const long long tight0 = tightened_;
        const bool ok = examine_rows(i, s, f, hi, lo);
        if (kind_[i] && (!ok || tightened_ > tight0)) age_[i] = 0;
        return ok;
    }
    bool examine_rows(int i, int s, int f, double hi, double lo) {
        work_ += f - s;
        const Act a = activity(i);
        if ((int)act_.size() == m_) act_[i].fmin = a.fmin, act_[i].fmax = a.fmax, act_[i].nmin = a.nmin, act_[i].nmax = a.nmax;
        const double minact = a.nmin ? -kInf : a.fmin, maxact = a.nmax ? kInf : a.fmax;
        if (minact > hi + opt.feas_tol * (1.0 + std::fabs(hi)) || maxact < lo - opt.feas_tol * (1.0 + std::fabs(lo))) {
            bad_row_ = i;
            return false;
        }
        // which sides can tighten at all
        const bool use_hi = std::isfinite(hi) && a.nmin <= 1 && (a.inf_span || a.nmin == 1 || hi - a.fmin < a.span);
        const bool use_lo = std::isfinite(lo) && a.nmax <= 1 && (a.inf_span || a.nmax == 1 || a.fmax - lo < a.span);
        if (!use_hi && !use_lo) return true;
        work_ += f - s;
        for (int e = s; e < f; ++e) {
            const int j = col_[e];
            const double v = val_[e], l = lb_[j], u = ub_[j];
            double new_lb = -kInf, new_ub = kInf;
            if (use_hi) {
                const double cmin = v > 0 ? v * l : v * u;
                const bool own_inf = !std::isfinite(cmin);
                if (a.nmin - (int)own_inf == 0) {
                    const double b = (hi - (own_inf ? a.fmin : a.fmin - cmin)) / v;
                    if (v > 0) new_ub = b; else new_lb = b;
                }
            }
            if (use_lo) {
                const double cmax = v > 0 ? v * u : v * l;
                const bool own_inf = !std::isfinite(cmax);
                if (a.nmax - (int)own_inf == 0) {
                    const double b = (lo - (own_inf ? a.fmax : a.fmax - cmax)) / v;
                    if (v > 0) new_lb = std::max(new_lb, b); else new_ub = std::min(new_ub, b);
                }
            }
            if (!tighten(j, new_lb, new_ub)) {
                bad_row_ = i;
                return false;
            }
        }
        return true;
    }

    // clean and apply candidate bounds for column j; false when empty
    bool tighten(int j, double nlb, double nub) {
        const double l = lb_[j], u = ub_[j];
        const bool isint = int_[j] != 0;
        if (std::isfinite(nub) && isint) nub = std::floor(nub + opt.int_tol);
        if (std::isfinite(nlb) && isint) nlb = std::ceil(nlb - opt.int_tol);
        if (std::fabs(nub) > opt.max_abs_bound || nub != nub) nub = kInf;
        if (std::fabs(nlb) > opt.max_abs_bound || nlb != nlb) nlb = -kInf;
        double width = u - l;
        if (!std::isfinite(width)) width = std::max(1.0, std::fabs(std::isfinite(u) ? u : std::isfinite(l) ? l : 1.0));
        const double thr = isint ? 0.5 : opt.min_rel_change * std::max(width, 1e-6);
        bool moved = false;
        if (nub < u - thr) set_bound(j, true, nub), moved = true;
        if (nlb > l + thr) set_bound(j, false, nlb), moved = true;
        if (!moved) return true;
        double& L = lb_[j];
        double& U = ub_[j];
        if (L > U + opt.feas_tol * (1.0 + std::fabs(U))) return false;
        if (L > U) {   // crossing within tolerance: snap
            const double mid = isint ? std::round(L) : 0.5 * (L + U);
            set_bound(j, false, mid), set_bound(j, true, mid);
        }
        wake(j);
        return true;
    }
};

}  // namespace fedmip
