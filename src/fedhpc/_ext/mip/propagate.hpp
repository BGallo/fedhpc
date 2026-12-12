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
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <array>
#include <map>
#include <memory>
#include <stdexcept>
#include <unordered_set>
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

// A bound literal: x_j >= v (upper false) or x_j <= v (upper true).
struct BoundLit {
    int j;
    bool upper;
    double v;
};

// Learned conflicts (HiGHS's HighsConflictPool): sets of bound literals
// that cannot all hold in an improving solution. Shared by the
// propagators of one model (the tree's, the heuristics'): each propagates
// them on its own domain (a conflict whose literals but one hold forces
// the last one's negation; all of them hold: the domain is empty). Ids are
// stable; a dead conflict keeps its slot with no literals. Integer
// columns only (a literal's negation is the next integer).
struct ConflictPool {
    std::vector<std::vector<BoundLit>> lits;
    std::vector<int> age;
    std::vector<char> dead;
    // two watched literals per conflict (HiGHS's conflict pool
    // propagation): a conflict wakes only when a bound of a column it
    // watches moves; it then watches two literals not yet true where it
    // can. watch[j]: ids watching column j (stale ones are dropped as met)
    std::vector<std::vector<int>> watch;
    std::vector<std::array<int, 2>> wl;    // the watched literals' positions
    std::unordered_set<uint64_t> keys;     // (duplicates are dropped)
    std::vector<BoundLit> global;          // one-literal conflicts' negations: global bound changes, drained by the owner
    bool infeasible = false;               // an empty conflict: nothing improving exists
    int live = 0;
    long long added = 0, removed = 0, analyses = 0, failed = 0, total_len = 0, dead_watched = 0;
    int agelim = 150, soft_limit = 10000;   // (age_all's when the pool overflows)
    explicit ConflictPool(int n) : watch(n) {}
    bool watches(int c, int j) const { return lits[c][wl[c][0]].j == j || lits[c][wl[c][1]].j == j; }

    static uint64_t key_of(std::vector<BoundLit> c) {
        std::sort(c.begin(), c.end(), [](const BoundLit& a, const BoundLit& b) {
            return a.j != b.j ? a.j < b.j : a.upper < b.upper;
        });
        uint64_t h = 1469598103934665603ull;
        for (const BoundLit& l : c) {
            const uint64_t v = (uint64_t)(int64_t)std::llround(l.v * 1024.0);
            h = (h ^ ((uint64_t)l.j * 2 + l.upper)) * 1099511628211ull;
            h = (h ^ v) * 1099511628211ull;
        }
        return h;
    }
    // id, or -1 (a duplicate, empty or one-literal: those go to infeasible /
    // global). The first two literals are watched (put first those undone
    // first: the deepest)
    int add(std::vector<BoundLit> c) {
        if (c.empty()) {
            infeasible = true;
            return -1;
        }
        if (c.size() == 1) {
            BoundLit l = c[0];
            // the negation of x >= v is x <= v - 1 (integers)
            global.push_back(l.upper ? BoundLit{l.j, false, l.v + 1.0} : BoundLit{l.j, true, l.v - 1.0});
            return -1;
        }
        if (!keys.insert(key_of(c)).second) return -1;
        static const bool tr = std::getenv("FEDMIP_CONFLICT_TRACE") != nullptr;
        if (tr && (added & (added - 1)) == 0) std::fprintf(stderr, "conflict pool: %lld added, %d live, len %zu\n", added, live, c.size());
        const int id = (int)lits.size();
        watch[c[0].j].push_back(id), watch[c[1].j].push_back(id);
        total_len += 2;
        wl.push_back({0, 1});
        lits.push_back(std::move(c)), age.push_back(0), dead.push_back(0);
        ++live, ++added;
        // past twice the soft limit (the root's heuristics, before the tree ages it): age now
        if (live > 2 * soft_limit) age_all(agelim, soft_limit);
        return id;
    }
    // HiGHS's conflict pool aging (as Propagator::age_pool): a year older
    // each call, gone past agelim (lowered while more than soft_limit live)
    void age_all(int agelim, int soft_limit) {
        if (live == 0) return;
        int lim = agelim;
        if (live > soft_limit) {
            std::vector<int> dist(agelim + 2, 0);
            for (size_t c = 0; c < lits.size(); ++c)
                if (!dead[c]) ++dist[std::min(age[c] + 1, agelim + 1)];
            int lv = live;
            for (int a = agelim + 1; a > lim; --a) lv -= dist[a];
            while (lim > 5 && lv > soft_limit) lv -= dist[lim], --lim;
        }
        for (size_t c = 0; c < lits.size(); ++c) {
            if (dead[c] || ++age[c] <= lim) continue;
            dead[c] = 1, --live, ++removed, dead_watched += 2;
            keys.erase(key_of(lits[c]));
            std::vector<BoundLit>().swap(lits[c]);
        }
        if (dead_watched > std::max<long long>(1024, total_len - dead_watched)) {   // the watch lists drop dead ids
            total_len = 0;
            for (size_t j = 0; j < watch.size(); ++j) {
                auto& w = watch[j];
                w.erase(std::remove_if(w.begin(), w.end(), [&](int c) { return dead[c] || !watches(c, (int)j); }), w.end());
                total_len += (long long)w.size();
            }
            dead_watched = 0;
        }
    }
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
        head_.assign(2 * (size_t)n_, -1);
    }

    // the learned conflicts this propagator propagates and adds to (null: none)
    void set_conflict_pool(std::shared_ptr<ConflictPool> p) { cpool_ = std::move(p); }
    // analyse every failed change() / propagate_all() against this global
    // domain (the vectors must outlive the propagator's use; null: only on
    // request, analyze_conflict). A heuristic's propagator, as HiGHS's
    // heuristics analyse their local domains' failures
    void set_conflict_globals(const std::vector<double>* glb, const std::vector<double>* gub) { cglb_ = glb, cgub_ = gub; }
    const std::shared_ptr<ConflictPool>& conflict_pool() const { return cpool_; }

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
        head_.assign(2 * (size_t)n_, -1);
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
            head_[2 * (size_t)c.j + c.upper] = c.prev;
            trail_.pop_back();
        }
    }
    // the current domain becomes the base: the trail is dropped (level 0)
    void commit() {
        for (const Change& c : trail_) head_[2 * (size_t)c.j + c.upper] = -1;
        trail_.clear();
    }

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
        wake_new_conflicts();
        reason_ = kDecision;
        for (int t = 0; t < k; ++t) {
            const int j = js[t];
            bool moved = false;
            if (nl[t] > lb_[j]) set_bound(j, false, nl[t]), moved = true;
            if (nu[t] < ub_[j]) set_bound(j, true, nu[t]), moved = true;
            if (!moved) continue;
            if (lb_[j] > ub_[j] + opt.feas_tol * (1.0 + std::fabs(ub_[j]))) {
                bad_row_ = -1;
                fail_ = {3, -1, j};
                return auto_analyze(false);
            }
            if (lb_[j] > ub_[j]) {   // crossing within tolerance: snap (as tighten)
                const double mid = int_[j] ? std::round(lb_[j]) : 0.5 * (lb_[j] + ub_[j]);
                set_bound(j, false, mid), set_bound(j, true, mid);
            }
            wake(j);
        }
        return auto_analyze(run(max_rounds));
    }

    // Propagate the whole current domain (every row, or the given ones).
    bool propagate_all(int max_rounds, const int* rows = nullptr, int nrows = -1) {
        clear_queue();
        wake_new_conflicts();
        if (rows) {
            for (int t = 0; t < nrows; ++t) push(rows[t]);
        } else {
            for (int i = 0; i < m_; ++i) push(i);
            if (cpool_)
                for (size_t c = 0; c < cpool_->lits.size(); ++c) cpush((int)c);
        }
        return auto_analyze(run(max_rounds));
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
        int reason;   // a row (>= 0), kDecision, kUnknown, or conflict c as -3 - c
        int prev;     // the trail position of the previous change of this bound (-1: none)
        bool upper;
        double old;
    };
    static constexpr int kDecision = -1, kUnknown = -2;
    int reason_ = kUnknown;            // the reason of the set_bound calls under way
    std::vector<int> head_;            // per (column, side): its latest trail position (-1: none)
    // the last failure: kind 1 row i's lo side, 2 its hi side, 3 column j's
    // bounds crossed, 4 conflict c (as i) all true
    struct Fail { int kind = 0, i = -1, j = -1; } fail_;
    std::shared_ptr<ConflictPool> cpool_;
    const std::vector<double>* cglb_ = nullptr;
    const std::vector<double>* cgub_ = nullptr;
    bool auto_analyze(bool ok) {
        if (!ok && cpool_ && cglb_ && (int)cglb_->size() == n_) analyze_conflict(cglb_->data(), cgub_->data());
        return ok;
    }
    std::vector<int> cq_, cqueue_;
    std::vector<char> cinq_;
    size_t cseen_ = 0;   // the pool's conflicts this propagator has looked at
    // conflicts added since the last look: their watches may both be true
    // here (a learned conflict is unit once its deepest level is undone)
    void wake_new_conflicts() {
        if (!cpool_) return;
        const size_t n = cpool_->lits.size();
        for (size_t c = std::min(cseen_, n); c < n; ++c) cpush((int)c);
        cseen_ = n;
    }
    void cpush(int c) {
        if ((int)cinq_.size() <= c) cinq_.resize(cpool_->lits.size() + 64, 0);
        if (!cinq_[c]) cinq_[c] = 1, cq_.push_back(c);
    }
    struct Act {
        double fmin = 0.0, fmax = 0.0, span = 0.0;   // span: max |a| (u - l) over finite ranges
        int nmin = 0, nmax = 0;
        bool inf_span = false;
        // fmin / fmax recomputed from scratch and not moved since (no
        // rounding drift: examine()'s O(1) test needs no margin there)
        bool exact_min = false, exact_max = false;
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
    std::vector<double> span_;   // an upper bound on the row's max |a| (u - l) under the current domain
    // the activities of column j's rows as its bound moves from old to nw
    void move_act(int j, bool upper, double old, double nw) {
        if ((int)act_.size() != m_ || old == nw) return;
        // a loosened bound widens the column's range: its new |a| (u - l)
        // (the other bound is current; NaN-free: inf * |a| stays inf)
        const bool loosen = upper ? nw > old : nw < old;
        const double w = loosen ? (upper ? nw - lb_[j] : ub_[j] - nw) : 0.0;
        for (int e = cstart_[j]; e < cstart_[j + 1]; ++e) {
            const double v = cval_[e];
            Act& a = act_[crow_[e]];
            // a lower bound feeds minact when v > 0 and maxact when v < 0
            const bool to_min = (v > 0) != upper;
            double& f = to_min ? a.fmin : a.fmax;
            int& cnt = to_min ? a.nmin : a.nmax;
            (to_min ? a.exact_min : a.exact_max) = false;
            const double co = v * old, cn = v * nw;
            if (std::isfinite(co)) f -= co; else --cnt;
            if (std::isfinite(cn)) f += cn; else ++cnt;
            if (loosen) {   // span_ stays an upper bound on the row's span
                double& sp = span_[crow_[e]];
                sp = std::max(sp, std::fabs(v) * w);
            }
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
        {   // trail reasons follow their rows (a dropped one: unknown)
            std::vector<int> nid(m_, kUnknown);
            for (int i = 0, k = 0; i < m_; ++i)
                if (!dead_[i]) nid[i] = k++;
            for (Change& c : trail_)
                if (c.reason >= 0) c.reason = c.reason < m_ ? nid[c.reason] : kUnknown;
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
        int& h = head_[2 * (size_t)j + upper];
        trail_.push_back({j, reason_, h, upper, b});
        h = (int)trail_.size() - 1;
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
        if (cpool_) {
            std::vector<int>& w = cpool_->watch[j];
            work_ += (long long)w.size();
            size_t k = 0;
            for (int c : w)
                if (!cpool_->dead[c] && cpool_->watches(c, j)) w[k++] = c, cpush(c);
            w.resize(k);
        }
    }
    void clear_queue() {
        for (int i : next_) inq_[i] = 0;
        for (int i : queue_) inq_[i] = 0;
        next_.clear(), queue_.clear();
        for (int c : cq_) cinq_[c] = 0;
        for (int c : cqueue_) cinq_[c] = 0;
        cq_.clear(), cqueue_.clear();
        fail_ = Fail{};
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
        a.exact_min = a.exact_max = true;
        return a;
    }

    bool run(int max_rounds) {
        const long long cap = opt.max_work > 0 ? opt.max_work : 200LL * (long long)col_.size() + 1000000;
        while ((!next_.empty() || !cq_.empty()) && rounds_ < max_rounds) {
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
            // the conflicts woken (by this round's changes or before)
            cqueue_.swap(cq_);
            cq_.clear();
            for (size_t t = 0; t < cqueue_.size(); ++t) {
                const int c = cqueue_[t];
                cinq_[c] = 0;
                if (!examine_conflict(c)) {
                    for (size_t u = t + 1; u < cqueue_.size(); ++u) cinq_[cqueue_[u]] = 0;
                    cqueue_.clear();
                    return false;
                }
            }
            cqueue_.clear();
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
            // (an exact side: no margin, so the tie hi - fmin == span of a
            // set-partitioning row, which can tighten nothing, is skipped;
            // 99% of air05's row scans were such ties)
            const bool may_hi = std::isfinite(hi) && q.nmin <= 1 && (!std::isfinite(sp) || q.nmin == 1 || hi - q.fmin < sp + (q.exact_min ? 0.0 : mg));
            const bool may_lo = std::isfinite(lo) && q.nmax <= 1 && (!std::isfinite(sp) || q.nmax == 1 || q.fmax - lo < sp + (q.exact_max ? 0.0 : mg));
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
        if ((int)act_.size() == m_) {
            act_[i].fmin = a.fmin, act_[i].fmax = a.fmax, act_[i].nmin = a.nmin, act_[i].nmax = a.nmax;
            act_[i].exact_min = act_[i].exact_max = true;
            // the exact span now; move_act raises it again when undo loosens
            // a bound (a tightening only shrinks it), so examine()'s O(1)
            // test stops rescanning rows whose columns are all fixed
            span_[i] = a.inf_span ? kInf : a.span;
        }
        const double minact = a.nmin ? -kInf : a.fmin, maxact = a.nmax ? kInf : a.fmax;
        if (minact > hi + opt.feas_tol * (1.0 + std::fabs(hi)) || maxact < lo - opt.feas_tol * (1.0 + std::fabs(lo))) {
            bad_row_ = i;
            fail_ = {minact > hi + opt.feas_tol * (1.0 + std::fabs(hi)) ? 2 : 1, i, -1};
            return false;
        }
        // which sides can tighten at all
        const bool use_hi = std::isfinite(hi) && a.nmin <= 1 && (a.inf_span || a.nmin == 1 || hi - a.fmin < a.span);
        const bool use_lo = std::isfinite(lo) && a.nmax <= 1 && (a.inf_span || a.nmax == 1 || a.fmax - lo < a.span);
        if (!use_hi && !use_lo) return true;
        work_ += f - s;
        reason_ = i;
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

    // conflict c on the current domain: all literals true -> empty; all
    // but one true and that one open -> its negation
    bool lit_true(const BoundLit& l) const { return l.upper ? ub_[l.j] <= l.v + opt.feas_tol : lb_[l.j] >= l.v - opt.feas_tol; }
    bool lit_false(const BoundLit& l) const { return l.upper ? lb_[l.j] > l.v + opt.feas_tol : ub_[l.j] < l.v - opt.feas_tol; }
    bool examine_conflict(int c) {
        if (cpool_->dead[c]) return true;
        const std::vector<BoundLit>& L = cpool_->lits[c];
        std::array<int, 2>& W = cpool_->wl[c];
        work_ += 2;
        // both watched literals not true: nothing to do
        if (!lit_true(L[W[0]]) && !lit_true(L[W[1]])) return true;
        if (lit_false(L[W[0]]) || lit_false(L[W[1]])) return true;
        // a true watch moves to a literal not true (a false one: c holds)
        for (int s = 0; s < 2; ++s) {
            if (!lit_true(L[W[s]])) continue;
            const int other = W[1 - s];
            for (int k = 0; k < (int)L.size(); ++k) {
                if (k == W[0] || k == W[1]) continue;
                ++work_;
                if (lit_true(L[k])) continue;
                if (lit_false(L[k])) return true;
                W[s] = k;
                cpool_->watch[L[k].j].push_back(c), ++cpool_->total_len;
                break;
            }
            (void)other;
        }
        const bool t0 = lit_true(L[W[0]]), t1 = lit_true(L[W[1]]);
        if (!t0 && !t1) return true;
        int open = -1;
        if (!t0) open = W[0];
        else if (!t1) open = W[1];
        cpool_->age[c] = 0;
        if (open < 0) {
            fail_ = {4, c, -1};
            bad_row_ = -1;
            return false;
        }
        const BoundLit& l = L[open];
        reason_ = -3 - c;
        const bool ok = l.upper ? tighten(l.j, l.v + 1.0, kInf) : tighten(l.j, -kInf, l.v - 1.0);
        if (!ok) bad_row_ = -1;
        return ok;
    }

public:
    // ---------------------------------------------- conflict analysis
    // HiGHS's HighsDomain::ConflictSet. After a failed change() /
    // propagate_all() (before the undo), or with a proof row sum a x <= rhs
    // that the current domain violates (a node LP's dual proof), explain
    // the failure by the trail's bound changes, resolve those with a row or
    // conflict reason, depth level by depth level from the deepest, and add
    // the conflict cut and the reconvergence cut of each level to the
    // pool. glb / gub: the global domain (the base of the trail must be
    // it: a base bound tighter fails the analysis). Returns the conflicts
    // added (the pool's global / infeasible may change too).
    int analyze_conflict(const double* glb, const double* gub, const int* pcols = nullptr, const double* pvals = nullptr,
                         int plen = 0, double prhs = 0.0) {
        if (!cpool_) return 0;
        ConflictAnalysis A(*this, glb, gub);
        ++cpool_->analyses;
        const int r = A.run(pcols, pvals, plen, prhs);
        if (r < 0) ++cpool_->failed;
        return std::max(r, 0);
    }

private:
    struct ConflictAnalysis {
        Propagator& P;
        const double* glb;
        const double* gub;
        const double ft, eps = 1e-9;
        struct Item { int pos; BoundLit lit; };
        std::map<int, BoundLit> frontier;   // trail position -> literal (its relaxed value)
        std::vector<Item> resolved;
        std::vector<int> bpos;              // the decisions' trail positions
        std::vector<int> queue;             // positions, a max-heap
        bool bad = false;                   // a base bound tighter than the global one
        int added = 0;
        ConflictAnalysis(Propagator& p, const double* l, const double* u) : P(p), glb(l), gub(u), ft(p.opt.feas_tol) {}

        bool is_int(int j) const { return P.int_[j] != 0; }
        // the bound (j, upper) holding before trail position p, and the
        // position of the change that set it (-1: the base)
        double before(int j, bool upper, int p, int& pos) const {
            double v = upper ? P.ub_[j] : P.lb_[j];
            int t = P.head_[2 * (size_t)j + upper];
            while (t >= p) v = P.trail_[t].old, t = P.trail_[t].prev;
            pos = t;
            return v;
        }
        // the earliest change of the chain from t whose value still gives need (-1: the base does)
        int walk(int t, double need, bool upper) const {
            while (t >= 0) {
                const double b = P.trail_[t].old;
                if (upper ? b <= need + eps : b >= need - eps) t = P.trail_[t].prev;
                else break;
            }
            return t;
        }
        double gbound(int j, bool upper) const { return upper ? gub[j] : glb[j]; }

        struct Cand { int pos; int k; int j; bool upper; double bound, base, delta, prio; };
        // sum_k c_k x_k (k != skip) must reach at least Mlower at trail
        // position p; M: its global minimum. The fewest strongest local
        // bounds that do, relaxed as far as they can (HiGHS's resolveLinearLeq).
        bool linear_leq(const std::vector<int>& cols, const std::vector<double>& c, int skip, int p, double M,
                        double Mlower) {
            resolved.clear();
            std::vector<Cand> cand;
            for (int k = 0; k < (int)cols.size(); ++k) {
                if (k == skip || c[k] == 0.0) continue;
                const int j = cols[k];
                const bool upper = c[k] < 0;   // c > 0: the lower bound raises the minimum
                int pos;
                const double b = before(j, upper, p, pos);
                const double g = gbound(j, upper);
                if (upper ? b >= g : b <= g) continue;
                if (pos < 0) {   // tighter than global at the base: cannot explain
                    bad = true;
                    return false;
                }
                const double d = c[k] * (b - g);
                cand.push_back({pos, k, j, upper, b, g, d, std::fabs(d)});
            }
            std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
                return a.prio != b.prio ? a.prio > b.prio : a.pos < b.pos;
            });
            double covered = M - Mlower;
            if (covered >= 0) return true;   // holds globally: nothing needed
            size_t used = 0;
            for (; used < cand.size() && covered < 0; ++used) M += cand[used].delta, covered = M - Mlower;
            if (covered < 0) return false;
            cand.resize(used);
            std::vector<char> drop(used, 0);
            if (covered > ft)
                for (int k = (int)used - 1; k >= 0; --k) {
                    Cand& q = cand[k];
                    const double ck = c[q.k];
                    double relax = (Mlower - (M - q.delta)) / ck + q.base;
                    if (is_int(q.j)) relax = q.upper ? std::floor(relax + 1e-9) : std::ceil(relax - 1e-9);
                    if (q.upper ? relax - q.bound <= ft : relax - q.bound >= -ft) continue;
                    if ((q.upper ? relax - q.base >= -eps : relax - q.base <= eps) && M - q.delta - Mlower >= -ft) {
                        drop[k] = 1, M -= q.delta;
                    } else {
                        M += ck * (relax - q.bound);
                        q.bound = relax;
                    }
                    if (M - Mlower <= ft) break;
                }
            for (size_t k = 0; k < used; ++k) {
                if (drop[k]) continue;
                const Cand& q = cand[k];
                const int pos = walk(q.pos, q.bound, q.upper);
                if (pos < 0) continue;   // the base gives it
                resolved.push_back({pos, {q.j, q.upper, q.bound}});
            }
            return true;
        }
        // global minimum of sum c x over cols (but skip); false: unbounded
        bool gmin(const std::vector<int>& cols, const std::vector<double>& c, int skip, double& M) const {
            M = 0.0;
            for (int k = 0; k < (int)cols.size(); ++k) {
                if (k == skip || c[k] == 0.0) continue;
                const double b = c[k] > 0 ? glb[cols[k]] : gub[cols[k]];
                if (!std::isfinite(b)) return false;
                M += c[k] * b;
            }
            return std::fabs(M) < 1e15;
        }
        void row_leq(int i, bool hi_side, std::vector<int>& cols, std::vector<double>& c, double& rhs) const {
            cols.clear(), c.clear();
            for (int e = P.rstart_[i]; e < P.rstart_[i + 1]; ++e)
                cols.push_back(P.col_[e]), c.push_back(hi_side ? P.val_[e] : -P.val_[e]);
            rhs = hi_side ? P.hi_[i] : -P.lo_[i];
        }
        bool infeasibility_leq(const std::vector<int>& cols, const std::vector<double>& c, double rhs) {
            double M;
            if (!gmin(cols, c, -1, M)) return false;
            return linear_leq(cols, c, -1, (int)P.trail_.size(), M, rhs + std::max(10.0, std::fabs(rhs)) * ft);
        }
        // the literals of conflict c true before p (but the one at skip_j/skip_upper), into resolved
        bool conflict_lits(int c, int p, int skip_j, bool skip_upper, double skip_need) {
            resolved.clear();
            if (c < 0 || c >= (int)P.cpool_->lits.size() || P.cpool_->dead[c]) return false;
            bool found = skip_j < 0;
            for (const BoundLit& l : P.cpool_->lits[c]) {
                // the literal whose negation made the change: x_j >= v forces x_j <= v - 1
                if (!found && l.j == skip_j && l.upper != skip_upper &&
                    (l.upper ? l.v + 1.0 >= skip_need - eps : l.v - 1.0 <= skip_need + eps)) {
                    found = true;
                    continue;
                }
                if (l.upper ? gub[l.j] <= l.v + eps : glb[l.j] >= l.v - eps) continue;   // globally true
                int pos;
                const double b = before(l.j, l.upper, p, pos);
                if (l.upper ? b > l.v + ft : b < l.v - ft) return false;
                if (pos < 0) {
                    bad = true;
                    return false;
                }
                pos = walk(pos, l.v, l.upper);
                if (pos >= 0) resolved.push_back({pos, l});
            }
            return found;
        }
        bool explain_infeasibility(const int* pcols, const double* pvals, int plen, double prhs) {
            std::vector<int> cols;
            std::vector<double> c;
            double rhs;
            if (pcols) {
                cols.assign(pcols, pcols + plen), c.assign(pvals, pvals + plen);
                return infeasibility_leq(cols, c, prhs);
            }
            const Fail& f = P.fail_;
            if (f.kind == 1 || f.kind == 2) {
                row_leq(f.i, f.kind == 2, cols, c, rhs);
                return infeasibility_leq(cols, c, rhs);
            }
            if (f.kind == 4) return conflict_lits(f.i, (int)P.trail_.size(), -1, false, 0.0);
            if (f.kind == 3) {   // x_j >= L and x_j <= U, L > U
                resolved.clear();
                const int j = f.j;
                int pl = P.head_[2 * (size_t)j], pu = P.head_[2 * (size_t)j + 1];
                const double L = P.lb_[j], U = P.ub_[j];
                double needL = L;
                if (is_int(j)) needL = std::max(std::floor(U + 1e-9) + 1.0, std::ceil(U - 1e-9));
                if (needL > L + eps) needL = L;
                if (glb[j] < needL - eps) {
                    if (pl < 0) return bad = true, false;
                    pl = walk(pl, needL, false);
                    if (pl >= 0) resolved.push_back({pl, {j, false, needL}});
                }
                if (gub[j] > U + eps) {
                    if (pu < 0) return bad = true, false;
                    pu = walk(pu, U, true);
                    if (pu >= 0) resolved.push_back({pu, {j, true, U}});
                }
                return true;
            }
            return false;
        }
        bool resolvable(int pos) const {
            const int r = P.trail_[pos].reason;
            return r >= 0 || r <= -3;
        }
        // explain the change at pos (literal l, its relaxed value): resolved = its antecedents
        bool explain(int pos, const BoundLit& l) {
            const Change& ch = P.trail_[pos];
            if (ch.reason <= -3) return conflict_lits(-3 - ch.reason, pos, l.j, l.upper, l.v);
            if (ch.reason < 0 || ch.reason >= P.m_ || P.dead_[ch.reason]) return false;
            const int i = ch.reason;
            int k = -1;
            double a = 0.0;
            for (int e = P.rstart_[i]; e < P.rstart_[i + 1]; ++e)
                if (P.col_[e] == l.j) {
                    k = e - P.rstart_[i], a = P.val_[e];
                    break;
                }
            if (k < 0 || a == 0.0) return false;
            // the side that gives this literal: x <= (a > 0: hi side; a < 0: lo side), x >= the other
            const bool hi_side = (a > 0) == l.upper;
            if (!std::isfinite(hi_side ? P.hi_[i] : P.lo_[i])) return false;
            std::vector<int> cols;
            std::vector<double> c;
            double rhs;
            row_leq(i, hi_side, cols, c, rhs);
            double b0 = l.v;
            if (is_int(l.j)) b0 += l.upper ? (1.0 - 10 * ft) : -(1.0 - 10 * ft);
            else b0 += l.upper ? 1e-9 : -1e-9;
            double M;
            if (!gmin(cols, c, k, M)) return false;
            return linear_leq(cols, c, k, pos, M, rhs - c[k] * b0);
        }
        bool insert(std::map<int, BoundLit>& F, const Item& it) {
            auto [p, fresh] = F.insert({it.pos, it.lit});
            if (!fresh) p->second.v = it.lit.upper ? std::min(p->second.v, it.lit.v) : std::max(p->second.v, it.lit.v);
            return fresh;
        }
        void qpush(int pos) { queue.push_back(pos), std::push_heap(queue.begin(), queue.end()); }
        int qpop() {
            std::pop_heap(queue.begin(), queue.end());
            const int p = queue.back();
            queue.pop_back();
            return p;
        }
        int resolve_depth(std::map<int, BoundLit>& F, int depth, int stop, int min_resolve) {
            queue.clear();
            const int start = depth == 0 ? 0 : bpos[depth - 1] + 1;
            const int end = depth == (int)bpos.size() ? std::numeric_limits<int>::max() : bpos[depth];
            bool empty = true;
            for (auto it = F.lower_bound(start); it != F.end() && it->first <= end; ++it) {
                empty = false;
                if (resolvable(it->first)) qpush(it->first);
            }
            if (empty) return -1;
            int n = 0;
            while ((int)queue.size() > stop || (!queue.empty() && n < min_resolve)) {
                const int pos = qpop();
                auto it = F.find(pos);
                if (it == F.end()) continue;
                if (!explain(pos, it->second)) {
                    if (bad) return -2;
                    continue;
                }
                ++n;
                F.erase(it);
                for (const Item& r : resolved)
                    if (insert(F, r) && r.pos >= start && resolvable(r.pos)) qpush(r.pos);
            }
            return n;
        }
        void add(const std::map<int, BoundLit>& F, const BoundLit* extra = nullptr) {
            std::vector<std::pair<int, BoundLit>> c;   // (trail position, literal)
            for (const auto& [pos, l] : F) {
                if (!P.int_[l.j]) return;   // integer literals only
                c.push_back({pos, l});
            }
            if (extra) {
                if (!P.int_[extra->j]) return;
                c.push_back({std::numeric_limits<int>::max(), *extra});   // (false now: watched first)
            }
            // (the same bound twice: the stronger, at the later position)
            std::sort(c.begin(), c.end(), [](const auto& a, const auto& b) {
                return a.second.j != b.second.j ? a.second.j < b.second.j : a.second.upper < b.second.upper;
            });
            size_t w = 0;
            for (size_t t = 0; t < c.size(); ++t) {
                if (w > 0 && c[w - 1].second.j == c[t].second.j && c[w - 1].second.upper == c[t].second.upper) {
                    BoundLit& q = c[w - 1].second;
                    q.v = c[t].second.upper ? std::min(q.v, c[t].second.v) : std::max(q.v, c[t].second.v);
                    c[w - 1].first = std::max(c[w - 1].first, c[t].first);
                    continue;
                }
                c[w++] = c[t];
            }
            c.resize(w);
            // the deepest first: undone first, so the watches turn open first
            std::sort(c.begin(), c.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            std::vector<BoundLit> lits;
            for (const auto& pl : c) lits.push_back(pl.second);
            const size_t n0 = P.cpool_->global.size();
            const bool inf0 = P.cpool_->infeasible;
            if (P.cpool_->add(std::move(lits)) >= 0 || P.cpool_->global.size() > n0 || P.cpool_->infeasible != inf0) ++added;
        }
        int compute_cuts(int depth) {
            const int n = resolve_depth(frontier, depth, 1, depth == (int)bpos.size() ? 1 : 0);
            if (n < 0) return n;
            int k = 0;
            if (n > 0) add(frontier), ++k;
            if (queue.size() == 1) {
                const int u = qpop();
                queue.clear();
                auto it = frontier.find(u);
                if (it == frontier.end()) return k;
                const BoundLit uip = it->second;
                std::map<int, BoundLit> R{{u, uip}};
                const int nr = resolve_depth(R, depth, 0, 0);
                if (nr == -2) return -2;
                if (nr > 0 && !R.count(u) && P.int_[uip.j]) {
                    // R implies uip: R and not uip cannot hold
                    const BoundLit neg = uip.upper ? BoundLit{uip.j, false, uip.v + 1.0} : BoundLit{uip.j, true, uip.v - 1.0};
                    add(R, &neg), ++k;
                }
            }
            return k;
        }
        int run(const int* pcols, const double* pvals, int plen, double prhs) {
            if (!explain_infeasibility(pcols, pvals, plen, prhs)) return -1;
            int nint = 0;
            for (char t : P.int_) nint += t != 0;
            if (10 * resolved.size() > 1000 + 3 * (size_t)nint) return -1;
            for (const Item& r : resolved) insert(frontier, r);
            for (int t = 0; t < (int)P.trail_.size(); ++t)
                if (P.trail_[t].reason == kDecision) bpos.push_back(t);
            if (frontier.empty()) {   // the failure holds on the global domain
                add(frontier);
                return added;
            }
            int total = 0;
            int last = (int)bpos.size(), d;
            for (d = last; d >= 0; --d) {
                const int k = compute_cuts(d);
                if (k == -2) return -1;
                if (k == -1) {
                    --last;
                    continue;
                }
                total += k;
                if (total == 0) break;
                if (last - d >= 4 && k == 0) break;
            }
            if (d == last) add(frontier);
            return added;
        }
    };

private:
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
        if (L > U + opt.feas_tol * (1.0 + std::fabs(U))) {
            fail_ = {3, -1, j};
            return false;
        }
        if (L > U) {   // crossing within tolerance: snap
            const double mid = isint ? std::round(L) : 0.5 * (L + U);
            set_bound(j, false, mid), set_bound(j, true, mid);
        }
        wake(j);
        return true;
    }
};

}  // namespace fedmip
