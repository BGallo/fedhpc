// Adaptive large neighbourhood search around an incumbent (after Hendel,
// "Adaptive large neighborhood search for mixed integer programming", Math.
// Prog. Comp. 14, 2022): neighbourhoods that all contain the incumbent, each
// solved as a sub-MIP under its value as cutoff, and the choice among them.
//
// Four fix a share of the open integers at the incumbent's values and differ
// in which ones: rins (nearest to the LP point; Danna, Rothberg & Le Pape
// 2005), crossover (most agreed on by the last solutions; Rothberg 2007),
// component (a connected set of columns stays open) and mutation (a random
// set stays open). local_branching (Fischetti & Lodi 2003) fixes nothing and
// bounds the binaries that change.
//
// As the incumbent lies in every neighbourhood and the cutoff excludes it, a
// sub-MIP that ends without a solution proves there is no better one there:
// the next of its kind is larger. One that runs out of budget is smaller.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "model.hpp"

namespace fedmip {

class Alns {
public:
    enum Kind { rins, crossover, component, mutation, local_branching, count };
    static const char* name(int k) {
        static const char* const names[] = {"rins", "crossover", "component", "mutation", "local_branching"};
        return names[k];
    }
    struct Neighbourhood {
        Kind kind = rins;
        std::vector<double> lb, ub;
        // local_branching's row (empty otherwise): sum coef x <= hi
        std::vector<int> cols;
        std::vector<double> coef;
        double hi = 0.0;
    };
    struct Arm {
        long long calls = 0, found = 0, exhausted = 0;   // exhausted: solved out, nothing better
        double n = 0.0, work = 0.0, reward = 0.0;   // discounted at every call (work in budgets)
        double open = 0.3;   // the share of the open integers left free
        double radius = 10;  // local_branching: binaries allowed to change
    };
    const std::array<Arm, count>& arms() const { return arms_; }

    void add_solution(const std::vector<double>& x) {
        pool_.push_back(x);
        if (pool_.size() > kPool) pool_.erase(pool_.begin());
    }

    // The next neighbourhood of `inc` (LP point x) over [lb, ub]; false when
    // none applies. inc may lie outside [lb, ub] in columns that reduced-cost
    // fixing moved past it: those stay open.
    bool next(const MipModel& P, const std::vector<double>& x, const std::vector<double>& inc, const std::vector<double>& lb,
              const std::vector<double>& ub, Neighbourhood& nb) {
        std::array<char, count> tried{};
        for (int t = 0; t < count; ++t) {
            int best = -1;
            double bs = -1.0;
            for (int k = 0; k < count; ++k) {
                if (tried[k]) continue;
                const double s = score(k);
                if (s > bs) bs = s, best = k;
            }
            tried[best] = 1;
            nb = Neighbourhood{};
            nb.kind = (Kind)best;
            if (build(P, x, inc, lb, ub, nb)) return true;
        }
        return false;
    }

    // The outcome: `work` of the `budget` spent; gain in [0, 1], the share of
    // the gap closed (0: no better solution); finished: the sub-MIP was
    // solved out
    void report(Kind k, double work, double budget, double gain, bool finished) {
        for (Arm& b : arms_) b.n *= kDiscount, b.work *= kDiscount, b.reward *= kDiscount;
        Arm& a = arms_[k];
        ++a.calls, a.n += 1.0;
        a.work += std::max(work, 1e-6 * budget) / budget;
        if (gain > 0.0) {
            ++a.found, a.reward += 0.5 + 0.5 * std::min(1.0, gain);
        } else if (finished) {
            ++a.exhausted;
            a.open = std::min(0.9, a.open * kStep), a.radius *= kStep;
        } else {
            a.open = std::max(0.02, a.open / kStep), a.radius = std::max(3.0, a.radius / kStep);
        }
    }

private:
    static constexpr size_t kPool = 8;
    static constexpr double kStep = 1.5;
    static constexpr double kDiscount = 0.9;
    std::array<Arm, count> arms_{};
    std::vector<std::vector<double>> pool_;
    std::mt19937_64 rng_{0x9E3779B97F4A7C15ull};

    // Discounted UCB (Garivier & Moulines, ALT 2011), as what improves an
    // early incumbent stops doing so: reward per unit of work against the
    // best kind's, plus the exploration term. Each kind once first, in the
    // order of the enum.
    double score(int k) const {
        const Arm& a = arms_[k];
        if (a.calls == 0) return 1e9 - k;
        double n = 0.0, top = 0.0;
        for (const Arm& b : arms_) {
            n += b.n;
            if (b.work > 0.0) top = std::max(top, b.reward / b.work);
        }
        return (top > 0.0 ? a.reward / a.work / top : 0.0) + std::sqrt(0.5 * std::log(std::max(n, 1.0)) / a.n);
    }

    bool build(const MipModel& P, const std::vector<double>& x, const std::vector<double>& inc, const std::vector<double>& lb,
               const std::vector<double>& ub, Neighbourhood& nb) {
        std::vector<int> open;
        long long n_open = 0;
        for (int j : P.int_idx) {
            if (!(lb[j] < ub[j])) continue;
            ++n_open;
            const double v = std::nearbyint(inc[j]);
            if (v >= lb[j] - 1e-9 && v <= ub[j] + 1e-9) open.push_back(j);
        }
        if (open.empty()) return false;
        nb.lb = lb, nb.ub = ub;
        const Arm& a = arms_[nb.kind];
        if (nb.kind == local_branching) return local_branch(P, inc, open, (int)a.radius, nb);
        const size_t fix = std::min(open.size(), (size_t)std::llround((1.0 - a.open) * (double)n_open));
        if (fix == 0 || (long long)fix == n_open) return false;
        // the columns ranked by the wish to fix them, ties at random
        std::vector<std::pair<double, std::uint64_t>> key(open.size());
        for (auto& k : key) k = {0.0, rng_()};
        if (nb.kind == rins) {
            for (size_t t = 0; t < open.size(); ++t) {
                const double d = std::fabs(x[open[t]] - inc[open[t]]);
                key[t].first = d <= 1e-6 ? 0.0 : d;
            }
        } else if (nb.kind == crossover) {
            if (pool_.size() < 2) return false;
            bool differ = false;
            for (size_t t = 0; t < open.size(); ++t) {
                for (const auto& s : pool_) key[t].first += std::fabs(s[open[t]] - inc[open[t]]) > 0.5;
                differ |= key[t].first > 0.0;
            }
            if (!differ) return false;
        } else if (nb.kind == component) {
            component_order(P, open, open.size() - fix, key);
        }
        std::vector<int> ord(open.size());
        for (size_t t = 0; t < ord.size(); ++t) ord[t] = (int)t;
        std::nth_element(ord.begin(), ord.begin() + (long)(fix - 1), ord.end(), [&](int p, int q) { return key[p] < key[q]; });
        for (size_t t = 0; t < fix; ++t) {
            const int j = open[ord[t]];
            nb.lb[j] = nb.ub[j] = std::nearbyint(inc[j]);
        }
        return true;
    }

    // breadth first from a random column over the rows it shares with
    // others, short rows only (a row over most columns connects everything);
    // the first `want` columns reached rank last. Another start when a
    // component is used up.
    void component_order(const MipModel& P, const std::vector<int>& open, size_t want, std::vector<std::pair<double, std::uint64_t>>& key) {
        const Csc& C = P.csc();
        std::vector<int> at(P.n, -1);
        for (size_t t = 0; t < open.size(); ++t) at[open[t]] = (int)t;
        std::vector<char> seen(P.n, 0), row_seen(P.m, 0);
        const int longest = (int)std::max<size_t>(16, open.size() / 4);
        std::vector<int> queue, nbrs;
        size_t head = 0, reached = 0;
        std::vector<int> starts(open);
        shuffle(starts);
        size_t s = 0;
        while (reached < want) {
            if (head == queue.size()) {
                while (s < starts.size() && seen[starts[s]]) ++s;
                if (s == starts.size()) return;
                seen[starts[s]] = 1, queue.push_back(starts[s]);
            }
            const int j = queue[head++];
            if (at[j] >= 0) key[at[j]].first = 1.0, ++reached;
            nbrs.clear();
            for (int e = C.start[j]; e < C.start[j + 1]; ++e) {
                const int i = C.row[e];
                if (row_seen[i] || P.row_len(i) > longest) continue;
                row_seen[i] = 1;
                for (int q = P.rstart[i]; q < P.rstart[i + 1]; ++q)
                    if (!seen[P.col[q]]) seen[P.col[q]] = 1, nbrs.push_back(P.col[q]);
            }
            shuffle(nbrs);
            queue.insert(queue.end(), nbrs.begin(), nbrs.end());
        }
    }

    // (std::shuffle's draws are the library's choice: this one is the same everywhere)
    void shuffle(std::vector<int>& v) {
        for (size_t k = v.size(); k > 1; --k) std::swap(v[k - 1], v[rng_() % k]);
    }

    // at most `radius` binaries change; general integers and continuous
    // columns are not counted and stay free
    static bool local_branch(const MipModel& P, const std::vector<double>& inc, const std::vector<int>& open, int radius,
                             Neighbourhood& nb) {
        nb.hi = radius;
        for (int j : open) {
            if (!P.binary(j)) continue;
            const bool one = inc[j] > 0.5;
            nb.cols.push_back(j), nb.coef.push_back(one ? -1.0 : 1.0);
            nb.hi -= one;
        }
        return (int)nb.cols.size() > 2 * radius;
    }
};

}  // namespace fedmip
