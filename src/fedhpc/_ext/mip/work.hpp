// Deterministic work accounting for fedmip.
//
// Budgets inside a solve (cut loop, root heuristics, sub-MIPs, dives,
// detection) are shares of the solve's work limit, counted in work units
// (fedlp's factor solves and pricing passes, the propagator's row visits,
// separators' and heuristics' own loops): sizes, never the clock. The same
// build on the same instance then takes the same path on any machine under
// any load, which wall-clock shares did not (an instance solved in one run
// and not the next; nothing reproducible to debug or to compare versions
// on, and no way to make a parallel search deterministic). The clock stays
// as the hard stop (the time limit) and as a safety net: a phase's deadline
// is a multiple (work_wall_factor) of its share of the time.
//
// Work goes to the thread's current meter (tl_work), set by the solve that
// runs on the thread (WorkScope); a nested solve (sub-MIP) adds its work to
// the parent's when it ends. Components call add_work and need no plumbing.
// 4e8 units per second (work_rate): the geometric mean of the whole
// solve's rate over 60 MIPLIB instances, 6 at a time on an i7-14700KF (the
// bench's load; spread x1.6). Phases whose time counted no work were found
// with the per-phase stats (work.<phase> next to time.<phase>) and metered:
// path cuts' aggregations, presolve rounds and probing's clique insertions,
// FJ moves (x3), the IPM's flops (/4). Before (x1.9 spread, 3.1e8) MIPLIB
// v67/v68 lost 5 instances to phases running long.
#pragma once
#include <chrono>
#include <climits>
#include <exception>
#include <functional>
#include <thread>
#include <utility>

namespace fedmip {

struct WorkMeter {
    long long units = 0;
};

inline thread_local WorkMeter* tl_work = nullptr;
inline void add_work(long long n) {
    if (tl_work) tl_work->units += n;
}
inline long long work_now() { return tl_work ? tl_work->units : 0; }

// Makes m the thread's meter for its lifetime; the previous meter (an
// enclosing solve's) then gets m's work
class WorkScope {
public:
    explicit WorkScope(WorkMeter* m) : prev_(tl_work), m_(m), start_(m->units) { tl_work = m; }
    ~WorkScope() {
        tl_work = prev_;
        if (prev_ && prev_ != m_) prev_->units += m_->units - start_;
    }
    WorkScope(const WorkScope&) = delete;
    WorkScope& operator=(const WorkScope&) = delete;

private:
    WorkMeter* prev_;
    WorkMeter* m_;
    long long start_;
};

// Where a phase stops: past a work mark on the thread's meter
// (deterministic) or past a deadline (the hard stop, the safety net).
// Converts from a bare deadline: callers without a work budget keep their
// meaning.
struct Budget {
    using Clock = std::chrono::steady_clock;
    Clock::time_point deadline = Clock::time_point::max();
    long long work_end = LLONG_MAX;

    Budget() = default;
    Budget(Clock::time_point d) : deadline(d) {}   // NOLINT: implicit on purpose
    Budget(Clock::time_point d, long long end) : deadline(d), work_end(end) {}

    bool over() const { return work_now() >= work_end || Clock::now() >= deadline; }
    bool work_over() const { return work_now() >= work_end; }
    long long work_left() const { return work_end == LLONG_MAX ? LLONG_MAX : work_end - work_now(); }
    // the tighter of two budgets
    Budget min(const Budget& o) const {
        return Budget(deadline < o.deadline ? deadline : o.deadline, work_end < o.work_end ? work_end : o.work_end);
    }
};

// A task on its own thread with its own work meter, joined at a fixed point
// of the caller's sequence: what the caller sees (the result, and the
// task's work added to its meter at the join) does not depend on how the
// threads were scheduled. The task must not touch the caller's state (it
// gets copies). Not async: the task runs at the join, inline (one thread).
template <class R>
class Worker {
public:
    Worker(std::function<R()> f, bool async) : f_(std::move(f)) {
        if (async)
            t_ = std::thread([this] {
                WorkScope s(&m_);   // no enclosing meter on a new thread: the join adds it
                try {
                    r_ = f_();
                } catch (...) {
                    err_ = std::current_exception();
                }
            });
    }
    ~Worker() {
        if (t_.joinable()) t_.join();
    }
    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    R join() {
        if (t_.joinable()) {
            t_.join();
            add_work(m_.units);
            if (err_) std::rethrow_exception(err_);
        } else {
            WorkScope s(&m_);   // inline: the scope hands the work to the caller's meter
            r_ = f_();
        }
        return std::move(r_);
    }

private:
    std::function<R()> f_;
    WorkMeter m_;
    R r_{};
    std::exception_ptr err_;
    std::thread t_;
};

}  // namespace fedmip
