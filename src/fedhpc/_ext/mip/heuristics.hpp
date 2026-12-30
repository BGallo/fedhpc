// Primal heuristics, the C++ side of fedhpc.mip.heuristics (the reference):
//
// - simple_rounding: each fractional integer rounded in a direction no row
//   locks (Achterberg 2007, sec. 9.1);
// - guided_dive: fix the integer closest to integrality (in the
//   incumbent's direction when there is one), propagate, re-solve the LP
//   warm with an iteration limit; the other side once on failure
//   (Achterberg 2007, sec. 9.2; Danna, Rothberg & Le Pape 2005);
// - continuous_completion: the integers fixed, the LP over the rest;
// - fix_and_propagate: integers fixed one decision at a time with
//   propagation, a depth-first search with conflict-directed backjumping
//   (Prosser 1993) on dead ends, then the continuous completion;
// - feasibility_pump: the objective feasibility pump over the binaries
//   (Fischetti, Glover & Lodi 2005; Achterberg & Berthold 2007) with
//   fix-and-propagate rounding of nearly integral points;
// - rens_bounds / rins_bounds: the RENS and RINS sub-MIPs' domains.
//
// The LP mirrors the propagator's domain through sync_lp (the columns the
// propagator touched since the last sync). Every heuristic gives the LP
// and the propagator back as it found them: bounds, basis and trail level.
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#include "lp_relaxation.hpp"
#include "model.hpp"
#include "propagate.hpp"
#include "work.hpp"

namespace fedmip {

// install the propagator's domain in the LP (only the touched columns)
inline void sync_lp(Propagator& prop, LpRelaxation& lp) {
    const std::vector<double>& l = prop.lb();
    const std::vector<double>& u = prop.ub();
    prop.drain_touched([&](int j) { lp.set_bound(j, l[j], u[j]); });
}

inline bool simple_rounding(const MipModel& P, const std::vector<double>& x, const std::vector<int>& down_locks,
                            const std::vector<int>& up_locks, std::vector<double>& y, double tol = 1e-6) {
    y = x;
    for (int j : P.int_idx) {
        const double f = x[j] - std::floor(x[j]);
        if (f > tol && f < 1 - tol) {
            const bool dn = down_locks[j] == 0, up = up_locks[j] == 0;
            if (!dn && !up) return false;
            y[j] = dn ? std::floor(x[j]) : std::ceil(x[j]);
        } else {
            y[j] = std::nearbyint(x[j]);
        }
    }
    return P.feasible(y.data(), tol, 1e-6);
}

// With the integers fixed in [lb, ub], the LP for the rest; the LP's
// bounds and basis come back as they were.
inline bool continuous_completion(const MipModel& P, LpRelaxation& lp, const std::vector<double>& lb,
                                  const std::vector<double>& ub, std::vector<double>& y,
                                  const Budget& deadline) {
    if ((int)P.int_idx.size() == P.n) {
        y = lb;
        return P.feasible(y.data(), 1e-6, 1e-6);
    }
    struct Saved {
        int j;
        double l, u;
    };
    std::vector<Saved> saved;
    for (int j = 0; j < P.n; ++j)
        if (lp.lb(j) != lb[j] || lp.ub(j) != ub[j]) saved.push_back({j, lp.lb(j), lp.ub(j)}), lp.set_bound(j, lb[j], ub[j]);
    const LpState basis = lp.state();
    bool ok = lp.solve(0, deadline) == LP_OPTIMAL;
    if (ok) {
        lp.x(y);
        for (int j : P.int_idx) y[j] = std::nearbyint(y[j]);
        ok = P.feasible(y.data(), 1e-6, 1e-6);
    }
    for (const Saved& s : saved) lp.set_bound(s.j, s.l, s.u);
    lp.set_state(basis, Restore::heuristic);
    return ok;
}

struct DiveOptions {
    int max_depth = 50;
    long long iteration_limit = 300;
    double tol = 1e-6;
    bool round_binaries_up = true;   // rule "up" without an incumbent ("nearest" otherwise)
};

// The deepest LP-feasible point a dive reached and the propagated domain it
// was solved over (HiGHS runs RENS there while it has no incumbent)
struct DiveEnd {
    std::vector<double> x, lb, ub;
    int depth = 0;   // fixings applied on the way down
};

// The dive from the node whose domain the propagator holds and the LP has
// solved (bounds synced); incumbent may be empty. True with y feasible.
// end (optional) receives the deepest LP-feasible point and its domain.
inline bool guided_dive(const MipModel& P, Propagator& prop, LpRelaxation& lp, const std::vector<double>& incumbent,
                        const DiveOptions& o, const Budget& deadline, std::vector<double>& y,
                        DiveEnd* end = nullptr) {
    const LpState basis = lp.state();
    const size_t base = prop.level();
    std::vector<double> x;
    bool found = false;
    // x holds the LP point over prop's domain (false once a fixing's LP
    // solve moved past it)
    bool x_current = false;
    int depth = 0;
    for (; depth < o.max_depth; ++depth) {
        if (deadline.over()) break;
        add_work(2 * (long long)P.n);   // the candidate scan
        lp.x(x);
        x_current = true;
        const std::vector<double>& lb = prop.lb();
        const std::vector<double>& ub = prop.ub();
        int best = -1;
        bool best_up = false;
        double best_dist = INFINITY;
        for (int j : P.int_idx) {
            const double f = x[j] - std::floor(x[j]);
            if (!(f > o.tol && f < 1 - o.tol)) continue;
            bool up;
            double dist;
            if (!incumbent.empty()) {
                up = incumbent[j] > x[j];
                dist = up ? 1 - f : f;
            } else if (o.round_binaries_up && lb[j] == 0 && ub[j] == 1) {
                up = true, dist = 1 - f;   // a partitioning row's member at 1 settles the row
            } else {
                up = f >= 0.5, dist = std::min(f, 1 - f);
            }
            if (dist < best_dist) best_dist = dist, best = j, best_up = up;
        }
        if (best < 0) {   // LP-integral: round, or complete the continuous part
            y = x;
            for (int j : P.int_idx) y[j] = std::nearbyint(y[j]);
            if (P.feasible(y.data(), 1e-6, 1e-6)) {
                found = true;
            } else {
                std::vector<double> l = lb, u = ub;
                for (int j : P.int_idx) l[j] = u[j] = std::min(std::max(y[j], lb[j]), ub[j]);
                found = continuous_completion(P, lp, l, u, y, deadline);
            }
            break;
        }
        const int j = best;
        bool ok = false;
        for (int side = 0; side < 2 && !ok; ++side) {
            const bool up = side == 0 ? best_up : !best_up;
            const size_t lev = prop.level();
            const double v = up ? std::ceil(x[j]) : std::floor(x[j]);
            const double nl = up ? v : -INFINITY, nu = up ? INFINITY : v;
            if (!prop.change(&j, &nl, &nu, 1, 5)) {
                prop.undo(lev);
                continue;
            }
            sync_lp(prop, lp);
            if (lp.solve(o.iteration_limit, deadline) == LP_OPTIMAL) ok = true, x_current = false;
            else prop.undo(lev);
        }
        if (!ok) break;
    }
    if (end && !found) {
        if (!x_current) lp.x(x);   // the last fixing's LP solved optimal
        end->x = x, end->lb = prop.lb(), end->ub = prop.ub(), end->depth = depth;
        add_work(3 * (long long)P.n);
    }
    prop.undo(base);
    sync_lp(prop, lp);
    lp.set_state(basis, Restore::heuristic);
    return found;
}

// --------------------------------------------------- fix-and-propagate
struct FixPropStats {
    long long backjumps = 0;
};

// heuristics.fix_and_propagate over the domain [lb, ub] (a propagation
// fixed point) from the LP point x. Order and values: the LP-integral
// binaries at 1 in one batch; binaries by LP value descending, each at 1
// then 0; general integers nearest-rounded then the other rounding; the
// remaining binaries at 0 in one batch (singly when that fails). A dead
// end jumps back to the latest unflipped decision on a column of the rows
// that failed (their conflict set; chronologically when none is) and flips
// it. The propagator is left reset to [lb, ub] plus the decisions; the LP
// comes back as it was.
inline bool fix_and_propagate(const MipModel& P, Propagator& prop, LpRelaxation& lp, const std::vector<double>& x,
                              const std::vector<double>& lb, const std::vector<double>& ub, const Budget& deadline,
                              std::vector<double>& y, FixPropStats* stats = nullptr, double tol = 1e-6,
                              int max_backjumps = 200) {
    prop.reset(lb.data(), ub.data());
    std::vector<int> one, up, gen, rest;
    std::vector<char> isbin(P.n, 0);
    for (int j : P.int_idx) {
        if (!(lb[j] < ub[j])) continue;
        const bool b = lb[j] == 0 && ub[j] == 1;
        if (b) {
            isbin[j] = 1;
            if (x[j] >= 1 - tol) one.push_back(j);
            else if (x[j] > tol) up.push_back(j);
            else rest.push_back(j);
        } else {
            gen.push_back(j);
        }
    }
    std::stable_sort(up.begin(), up.end(), [&](int a, int b) { return x[a] > x[b]; });
    std::stable_sort(gen.begin(), gen.end(), [&](int a, int b) {
        return std::fabs(x[a] - std::nearbyint(x[a])) < std::fabs(x[b] - std::nearbyint(x[b]));
    });
    if (!one.empty()) {
        std::vector<double> ones(one.size(), 1.0);
        if (!prop.change(one.data(), ones.data(), ones.data(), (int)one.size(), 20)) {
            prop.reset(lb.data(), ub.data());
            one.insert(one.end(), up.begin(), up.end());   // not all together: decide them singly
            up.swap(one);
        }
    }
    std::vector<int> order(up);
    order.insert(order.end(), gen.begin(), gen.end());
    std::vector<double> first(order.size());
    for (size_t k = 0; k < order.size(); ++k) {
        const int j = order[k];
        first[k] = isbin[j] ? 1.0 : std::min(std::max(std::nearbyint(x[j]), lb[j]), ub[j]);
    }
    auto alt = [&](size_t k, double v) {
        const int j = order[k];
        if (lb[j] == 0 && ub[j] == 1 && P.integer[j]) return 1.0 - v;
        const double xj = x[j];
        double w = v > xj ? std::floor(xj) : std::ceil(xj);
        if (w == v) w = v - 1 >= lb[j] ? v - 1 : v + 1;
        return std::min(std::max(w, lb[j]), ub[j]);
    };
    auto decide = [&](size_t k, double v) {
        const int j = order[k];
        return prop.change(&j, &v, &v, 1, 20);
    };
    std::set<int> conflict;
    auto add_conflict = [&]() {
        const int r = prop.infeasible_row();
        if (r < 0 || r >= P.m) return;
        for (int e = P.rstart[r]; e < P.rstart[r + 1]; ++e) conflict.insert(P.col[e]);
    };
    struct Dec {
        size_t level, k;
        double v;
        bool flipped;
    };
    std::vector<Dec> stack;
    size_t k = 0;
    long long jumps = 0;
    while (k < order.size()) {
        if (deadline.over()) return false;
        const int j = order[k];
        const double lj = prop.lb()[j], uj = prop.ub()[j];
        if (lj == uj) {
            ++k;
            continue;
        }
        const double v = std::min(std::max(first[k], lj), uj);
        const size_t lev = prop.level();
        if (decide(k, v)) {
            stack.push_back({lev, k, v, false});
            ++k;
            continue;
        }
        conflict.clear();
        add_conflict();
        prop.undo(lev);
        const double w = alt(k, v);
        if (lj <= w && w <= uj && w != v && decide(k, w)) {
            stack.push_back({lev, k, w, true});
            ++k;
            continue;
        }
        add_conflict();
        prop.undo(lev);
        // dead end at k: jump back to the latest unflipped decision in the conflict
        if (++jumps > max_backjumps) return false;
        int target = -1;
        for (int t = (int)stack.size() - 1; t >= 0 && target < 0; --t)
            if (!stack[t].flipped && conflict.count(order[stack[t].k])) target = t;
        for (int t = (int)stack.size() - 1; t >= 0 && target < 0; --t)
            if (!stack[t].flipped) target = t;
        if (target < 0) return false;   // every decision flipped: give up
        const Dec d = stack[target];
        stack.resize(target);
        prop.undo(d.level);
        const double wt = alt(d.k, d.v);
        if (!decide(d.k, wt)) {
            // the flip fails at once: revisit d.k trying wt first, then d.v
            // again (as flipped), so the next dead end jumps past it
            prop.undo(d.level);
            first[d.k] = wt;
            k = d.k;
            continue;
        }
        stack.push_back({d.level, d.k, wt, true});
        k = d.k + 1;
    }
    // the binaries left open at 0 (one batch; singly when it fails)
    std::vector<int> open_rest;
    for (int j : rest)
        if (prop.lb()[j] < prop.ub()[j]) open_rest.push_back(j);
    if (!open_rest.empty()) {
        const size_t lev = prop.level();
        std::vector<double> zeros(open_rest.size(), 0.0);
        if (!prop.change(open_rest.data(), zeros.data(), zeros.data(), (int)open_rest.size(), 20)) {
            prop.undo(lev);
            const double zero = 0.0, onev = 1.0;
            for (int j : open_rest) {
                if (deadline.over()) return false;
                if (prop.lb()[j] == prop.ub()[j]) continue;
                const size_t lv = prop.level();
                if (!prop.change(&j, &zero, &zero, 1, 20)) {
                    prop.undo(lv);
                    if (!prop.change(&j, &onev, &onev, 1, 20)) return false;
                }
            }
        }
    }
    if (stats) stats->backjumps += jumps;
    return continuous_completion(P, lp, prop.lb(), prop.ub(), y, deadline);
}

// ------------------------------------------------- randomized rounding
// HiGHS's randomizedRounding: the integers in column order, each rounded
// towards its unlocked side (up with no up-locks, down with no down-locks),
// else at a random threshold in [0.1, 0.9]; clamped to the propagated
// domain, fixed and propagated; a dead end ends the try (no backtracking).
// The continuous part completed by the LP. Cheap: one propagation pass.
inline bool randomized_rounding(const MipModel& P, Propagator& prop, LpRelaxation& lp, const std::vector<double>& x,
                                const std::vector<double>& lb, const std::vector<double>& ub,
                                const std::vector<int>& down_locks, const std::vector<int>& up_locks,
                                unsigned long long seed, const Budget& deadline, std::vector<double>& y,
                                double tol = 1e-6) {
    prop.reset(lb.data(), ub.data());
    unsigned long long st = seed * 0x9E3779B97F4A7C15ull + 1;
    auto rnd = [&]() {   // splitmix64 -> [0.1, 0.9)
        unsigned long long z = (st += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        return 0.1 + 0.8 * (double)(z >> 11) * (1.0 / 9007199254740992.0);
    };
    int k = 0;
    for (int j : P.int_idx) {
        if ((++k & 255) == 0 && deadline.over()) return false;
        const double lj = prop.lb()[j], uj = prop.ub()[j];
        if (lj == uj) continue;
        double v;
        if (up_locks[j] == 0) v = std::ceil(x[j] - tol);
        else if (down_locks[j] == 0) v = std::floor(x[j] + tol);
        else v = std::floor(x[j] + rnd());
        v = std::min(uj, std::max(lj, v));
        if (!prop.change(&j, &v, &v, 1, 20)) return false;
    }
    return continuous_completion(P, lp, prop.lb(), prop.ub(), y, deadline);
}

// ------------------------------------------------------- RENS and RINS
// heuristics.rens_problem: the integers bounded to their LP value's floor
// and ceiling (LP-integral ones fixed); false when fewer than min_fixed of
// the open integers are fixed
inline bool rens_bounds(const MipModel& P, const std::vector<double>& x, const std::vector<double>& lb,
                        const std::vector<double>& ub, std::vector<double>& nl, std::vector<double>& nu,
                        double tol = 1e-6, double min_fixed = 0.5) {
    nl = lb, nu = ub;
    long long open = 0, fixed = 0;
    for (int j : P.int_idx) {
        if (!(lb[j] < ub[j])) continue;
        ++open;
        nl[j] = std::max(lb[j], std::floor(x[j] + tol));
        nu[j] = std::min(ub[j], std::ceil(x[j] - tol));
        fixed += nl[j] == nu[j];
    }
    return open > 0 && (double)fixed / open >= min_fixed;
}

// RENS when too few integers are integral at the LP point (as HiGHS's RENS,
// which fixes towards a target rate rather than refusing): the open
// integers fixed to their rounded LP value, the least fractional first,
// each fixing propagated (one that empties the domain is skipped), until
// target of them are fixed; the propagated domain is the sub-MIP's.
// drayage-25-23: 30 % integral at the root, RENS refused, the first good
// incumbent came at 21 s where HiGHS's root sub-MIP had one at 0.5 s.
inline bool rens_bounds_rounded(const MipModel& P, Propagator& prop, const std::vector<double>& x,
                                const std::vector<double>& lb, const std::vector<double>& ub,
                                std::vector<double>& nl, std::vector<double>& nu, double target = 0.5,
                                const Budget& budget = Budget()) {
    prop.reset(lb.data(), ub.data());
    std::vector<int> order;
    for (int j : P.int_idx)
        if (lb[j] < ub[j]) order.push_back(j);
    const long long open = (long long)order.size();
    if (open == 0) return false;
    auto frac = [&](int j) { return std::fabs(x[j] - std::nearbyint(x[j])); };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return frac(a) < frac(b); });
    auto count_fixed = [&]() {
        long long f = 0;
        for (int j : order) f += prop.lb()[j] == prop.ub()[j];
        return f;
    };
    long long since = 0;
    for (int j : order) {
        // each fixing propagates (square47: 35 k binaries over rows of 3.7 k
        // entries ran 100 s past the limit without a budget)
        if (budget.over()) return false;
        if (prop.lb()[j] == prop.ub()[j]) continue;
        const double v = std::min(std::max(std::nearbyint(x[j]), prop.lb()[j]), prop.ub()[j]);
        const size_t lvl = prop.level();
        if (!prop.change(&j, &v, &v, 1, 20)) {
            prop.undo(lvl);
            continue;
        }
        if (++since >= 64) {
            since = 0;
            if ((double)count_fixed() >= target * open) break;
        }
    }
    const long long fixed = count_fixed();
    if ((double)fixed < target * open || fixed == open) return false;
    nl = prop.lb(), nu = prop.ub();
    return true;
}

// HiGHS's RENS neighbourhood (HighsPrimalHeuristics::RENS): an LP-guided
// dive that narrows the open integers to [floor, ceil] of the current LP
// point (least fractional first, each propagated) in batches of 10 % of what
// is still open, re-solving the LP after each; a batch that leaves the LP
// infeasible is undone and retried at half its size (10 backtracks at most).
// Stops at target of the open integers fixed. The rounded fixing all at once
// (rens_bounds_rounded) left timtab1's sub-MIPs infeasible at every target.
// The propagator and the LP come back as they were.
inline bool rens_bounds_dive(const MipModel& P, Propagator& prop, LpRelaxation& lp, const std::vector<double>& xroot,
                             const std::vector<double>& lb, const std::vector<double>& ub, std::vector<double>& nl,
                             std::vector<double>& nu, double target, const Budget& deadline,
                             long long iteration_limit = 1000, double tol = 1e-6) {
    const LpState basis = lp.state();
    prop.reset(lb.data(), ub.data());
    const size_t base = prop.level();
    std::vector<int> open;
    for (int j : P.int_idx)
        if (lb[j] < ub[j]) open.push_back(j);
    const long long n_open = (long long)open.size();
    if (n_open == 0) return false;
    auto n_fixed = [&]() {
        long long f = 0;
        for (int j : open) f += prop.lb()[j] == prop.ub()[j];
        return f;
    };
    std::vector<double> x;
    std::vector<int> order;
    int backtracks = 0;
    double step = 0.1;
    bool ok = true;
    while (!deadline.over()) {
        const double rate = (double)n_fixed() / (double)n_open;
        if (rate >= target) break;
        lp.x(x);
        order.clear();
        for (int j : open)
            if (prop.lb()[j] < prop.ub()[j]) order.push_back(j);
        auto frac = [&](int j) { return std::fabs(x[j] - std::nearbyint(x[j])); };
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return frac(a) < frac(b); });
        const double stop = std::min(1.0 - (1.0 - rate) * (1.0 - step), target);
        const size_t lev = prop.level();
        int narrowed = 0;
        long long since = 0;
        for (int j : order) {
            const double l0 = prop.lb()[j], u0 = prop.ub()[j];
            if (l0 == u0) continue;
            const double dn = std::min(std::floor(x[j] + tol), u0), up = std::max(std::ceil(x[j] - tol), l0);
            const double l = std::max(l0, dn), u = std::min(u0, up);
            if (l <= l0 && u >= u0) continue;
            const size_t lj = prop.level();
            if (!prop.change(&j, &l, &u, 1, 20)) {
                prop.undo(lj);
                continue;
            }
            ++narrowed;
            if (++since >= 8) {
                since = 0;
                if ((double)n_fixed() >= stop * (double)n_open) break;
            }
        }
        if (narrowed == 0) {
            // every open integer sits within [floor, ceil]: fix fractional
            // ones (HiGHS's calcFixVal: away from the root LP point when it
            // moved >= 0.4, else towards the worse objective, nearest at
            // cost 0), least rounding first, until the rounding sums 0.5
            std::vector<std::pair<double, int>> fr;
            std::vector<double> fv(P.n, 0.0);
            for (int j : order) {
                const double f = x[j] - std::floor(x[j]);
                if (!(f > tol && f < 1 - tol)) continue;
                const double ch = x[j] - xroot[j];
                double v = ch >= 0.4 ? std::ceil(x[j]) : ch <= -0.4 ? std::floor(x[j])
                         : P.c[j] > 0 ? std::ceil(x[j]) : P.c[j] < 0 ? std::floor(x[j]) : std::floor(x[j] + 0.5);
                v = std::min(std::max(v, prop.lb()[j]), prop.ub()[j]);
                fv[j] = v;
                fr.push_back({std::fabs(v - x[j]), j});
            }
            std::stable_sort(fr.begin(), fr.end());
            double change = 0.0;
            for (auto [d, j] : fr) {
                if (prop.lb()[j] == prop.ub()[j]) continue;
                const size_t lj = prop.level();
                if (!prop.change(&j, &fv[j], &fv[j], 1, 20)) {
                    prop.undo(lj);
                    continue;
                }
                ++narrowed;
                change += d;
                if (change >= 0.5 || (double)n_fixed() >= target * (double)n_open) break;
            }
            if (narrowed == 0) break;   // LP-integral within the domain: nothing to fix
        }
        sync_lp(prop, lp);
        const int st = lp.solve(iteration_limit, deadline);
        if (st == LP_OPTIMAL) {
            step = 0.1;
            continue;
        }
        prop.undo(lev);
        sync_lp(prop, lp);
        if (++backtracks > 10 || st != LP_INFEASIBLE) {
            ok = false;
            break;
        }
        step *= 0.5;
        lp.solve(iteration_limit, deadline);   // back to the parent's point
    }
    const long long fixed = n_fixed();
    if (std::getenv("FEDMIP_HEUR_TRACE"))
        std::fprintf(stderr, "rens dive: open %lld fixed %lld target %.2f backtracks %d ok %d\n", n_open, fixed, target, backtracks, (int)ok);
    if (ok) ok = (double)fixed >= target * (double)n_open && fixed < n_open;
    if (ok) nl = prop.lb(), nu = prop.ub();
    prop.undo(base);
    sync_lp(prop, lp);
    lp.set_state(basis, Restore::heuristic);
    return ok;
}

// heuristics.rins_problem: the integers on which the LP point and the
// incumbent agree fixed at the incumbent's value; false when fewer than
// min_fixed of the open integers agree, or all do
inline bool rins_bounds(const MipModel& P, const std::vector<double>& x, const std::vector<double>& inc,
                        const std::vector<double>& lb, const std::vector<double>& ub, std::vector<double>& nl,
                        std::vector<double>& nu, double tol = 1e-6, double min_fixed = 0.5) {
    long long open = 0, agree = 0;
    for (int j : P.int_idx)
        if (lb[j] < ub[j]) ++open, agree += std::fabs(x[j] - inc[j]) <= tol;
    if (open == 0 || (double)agree / open < min_fixed || agree == open) return false;
    nl = lb, nu = ub;
    for (int j : P.int_idx)
        if (lb[j] < ub[j] && std::fabs(x[j] - inc[j]) <= tol)
            nl[j] = nu[j] = std::min(std::max(std::nearbyint(inc[j]), lb[j]), ub[j]);
    return true;
}

// RINS's neighbourhood when the LP point and the incumbent agree on too
// few integers (HiGHS's RINS dives on to its fixing rate): the agreeing
// ones fixed at the incumbent's value, then the other open integers at
// the LP point's rounding (nearest to integral first), each through the
// propagator (one that fails is left open), until `target` of the open
// integers are fixed. nl, nu: the propagated domain. False when fewer
// than `min_rate` could be fixed. The propagator is left on that domain.
inline bool rins_fill_bounds(const MipModel& P, Propagator& prop, const std::vector<double>& x, const std::vector<double>& inc,
                             const std::vector<double>& lb, const std::vector<double>& ub, double min_rate, double target,
                             std::vector<double>& nl, std::vector<double>& nu, double tol = 1e-6) {
    prop.reset(lb.data(), ub.data());
    std::vector<int> agree, other;
    long long open = 0;
    for (int j : P.int_idx) {
        if (!(lb[j] < ub[j])) continue;
        ++open;
        (std::fabs(x[j] - inc[j]) <= tol ? agree : other).push_back(j);
    }
    if (open == 0 || other.empty()) return false;
    const std::vector<double>& cl = prop.lb();
    const std::vector<double>& cu = prop.ub();
    auto fixed_now = [&]() {
        long long f = 0;
        for (int j : P.int_idx)
            if (lb[j] < ub[j] && cl[j] == cu[j]) ++f;
        return f;
    };
    auto try_fix = [&](int j, double v) {
        v = std::min(std::max(v, cl[j]), cu[j]);
        if (cl[j] == cu[j]) return;
        const size_t lev = prop.level();
        if (!prop.change(&j, &v, &v, 1, 20)) prop.undo(lev);
    };
    for (int j : agree) try_fix(j, std::nearbyint(inc[j]));
    std::stable_sort(other.begin(), other.end(), [&](int a, int b) {
        return std::fabs(x[a] - std::nearbyint(x[a])) < std::fabs(x[b] - std::nearbyint(x[b]));
    });
    const long long want = (long long)std::ceil(target * (double)open);
    long long f = fixed_now();
    for (size_t k = 0; k < other.size() && f < want; ++k) {
        try_fix(other[k], std::nearbyint(x[other[k]]));
        if ((k & 15) == 15) f = fixed_now();
    }
    f = fixed_now();
    if ((double)f < min_rate * (double)open || f == open) return false;
    nl = cl, nu = cu;
    return true;
}

// ------------------------------------------------------ feasibility pump
struct PumpOptions {
    int max_rounds = 200;
    double alpha0 = 1.0, decay = 0.9, tol = 1e-6;
    unsigned long long seed = 0;
};

// heuristics.feasibility_pump from the LP point x over [lb, ub]; with a
// propagator, a point with few fractional binaries (at most 20, or 5 %)
// is rounded by fix-and-propagate. The LP's costs, bounds and basis come
// back as they were. (The random flips use std::mt19937_64, not numpy's
// generator: the same rule, other draws.)
inline bool feasibility_pump(const MipModel& P, LpRelaxation& lp, const std::vector<double>& x,
                             const std::vector<double>& lb, const std::vector<double>& ub, const Budget& deadline,
                             Propagator* prop, std::vector<double>& y, const PumpOptions& o = {}) {
    std::vector<int> binary;
    for (int j : P.int_idx)
        if (lb[j] == 0 && ub[j] == 1) binary.push_back(j);
    if (binary.empty()) return false;
    const int nb = (int)binary.size();
    std::mt19937_64 rng(o.seed);
    const std::vector<double>& c0 = P.c;
    double cnorm = 0.0;
    for (double v : c0) cnorm += v * v;
    cnorm = std::sqrt(cnorm);
    const double scale = cnorm > 0 ? std::sqrt((double)nb) / cnorm : 0.0;
    const std::vector<double> saved_lb = lp.lbs(), saved_ub = lp.ubs();
    const LpState basis = lp.state();
    std::set<std::vector<char>> seen;
    double alpha = o.alpha0;
    std::vector<double> xt(P.n), cost(P.n), xs, nw;
    for (int j = 0; j < P.n; ++j) xt[j] = std::nearbyint(x[j]);
    bool found = false;
    lp.set_bounds(lb, ub);
    auto key_of = [&](const std::vector<double>& v) {
        std::vector<char> k(nb);
        for (int t = 0; t < nb; ++t) k[t] = v[binary[t]] > 0.5;
        return k;
    };
    for (int rnd = 0; rnd < o.max_rounds && !found; ++rnd) {
        if (deadline.over()) break;
        for (int j = 0; j < P.n; ++j) cost[j] = alpha * scale * c0[j];
        for (int j : binary) cost[j] += xt[j] > 0.5 ? -1.0 : 1.0;
        lp.set_costs(cost);
        if (lp.solve(5000, deadline) != LP_OPTIMAL) break;
        lp.x(xs);
        int nfrac = 0;
        for (int j : binary) nfrac += std::fabs(xs[j] - std::nearbyint(xs[j])) > o.tol;
        if (prop && nfrac > 0 && nfrac <= std::max(20, nb / 20)) {
            lp.set_costs(c0);
            if (fix_and_propagate(P, *prop, lp, xs, lb, ub, deadline, y, nullptr, o.tol)) {
                found = true;
                break;
            }
            lp.set_costs(cost);
        }
        if (nfrac == 0) {
            y = xs;
            for (int j : P.int_idx) y[j] = std::nearbyint(y[j]);
            if (P.feasible(y.data(), 1e-6, 1e-6)) {
                found = true;
                break;
            }
            // integral on the binaries, infeasible for the rest: the true
            // objective's LP with the integers fixed
            lp.set_costs(c0);
            std::vector<double> l = lb, u = ub;
            for (int j : P.int_idx) l[j] = u[j] = std::min(std::max(y[j], lb[j]), ub[j]);
            lp.set_bounds(l, u);
            if (lp.solve(20000, deadline) == LP_OPTIMAL) {
                lp.x(y);
                for (int j : P.int_idx) y[j] = std::nearbyint(y[j]);
                found = P.feasible(y.data(), 1e-6, 1e-6);
            }
            lp.set_bounds(lb, ub);
            if (found) break;
        }
        alpha *= o.decay;
        nw.resize(P.n);
        for (int j = 0; j < P.n; ++j) nw[j] = std::nearbyint(xs[j]);
        bool same = true;
        for (int j : binary) same &= nw[j] == xt[j];
        if (same) {   // stalled: flip the T binaries farthest from the rounding
            std::vector<int> o2(nb);
            std::iota(o2.begin(), o2.end(), 0);
            std::stable_sort(o2.begin(), o2.end(), [&](int a, int b) {
                return std::fabs(xs[binary[a]] - xt[binary[a]]) > std::fabs(xs[binary[b]] - xt[binary[b]]);
            });
            const int T = std::uniform_int_distribution<int>(10, 30)(rng);
            for (int t = 0; t < std::min(T, nb); ++t) nw[binary[o2[t]]] = 1 - xt[binary[o2[t]]];
        }
        if (seen.count(key_of(nw))) {   // a cycle: flip a random handful
            const int kf = std::min(std::max(1, nb / 20), nb);
            std::vector<int> pick(binary);
            std::shuffle(pick.begin(), pick.end(), rng);
            for (int t = 0; t < kf; ++t) nw[pick[t]] = 1 - nw[pick[t]];
        }
        seen.insert(key_of(nw));
        xt = nw;
    }
    lp.set_costs(c0);
    for (int j = 0; j < P.n; ++j) lp.set_bound(j, saved_lb[j], saved_ub[j]);
    lp.set_state(basis, Restore::heuristic);
    return found;
}

}  // namespace fedmip
