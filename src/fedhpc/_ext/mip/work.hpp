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
// 4e8 units per second: the geometric mean of fedlp's rate over 32 MIPLIB
// instances on an i7-14700KF (spread x1.7).
#pragma once
#include <chrono>
#include <climits>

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

}  // namespace fedmip
