// Variable selection: reliability pseudocost branching (Achterberg, Koch &
// Martin 2005), the C++ side of fedhpc.mip.branching.
//
// A pseudocost is the objective gain per unit of change seen when a
// variable was branched on, per direction. A candidate x_j = v with
// fractional part f scores max(f psi_j^-, eps) * max((1 - f) psi_j^+, eps)
// (product rule). A variable branched on fewer than `reliability` times in
// a direction is unreliable: the best few such candidates are
// strong-branched (both children solved with the dual simplex under an
// iteration limit), their gains enter the pseudocosts, and a child proven
// empty (infeasible, or an optimal value past the cutoff) tells the node to
// tighten that bound instead of branching. Only optimal or infeasible
// strong-branch children prune: fedlp's objective at an iteration limit is
// no proven bound. Children solve under the cutoff as objective limit: one
// stopped there (LP_CUTOFF) is empty too, its gain at least cutoff - obj.
#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "lp_relaxation.hpp"
#include "work.hpp"

namespace fedmip {

class Pseudocosts {
public:
    Pseudocosts(int n, int reliability) : reliability_(reliability) {
        for (int d = 0; d < 2; ++d) sum_[d].assign(n, 0.0), cnt_[d].assign(n, 0);
    }
    void update(int j, bool up, double gain, double change) {
        if (!(change > 1e-9) || !std::isfinite(gain)) return;
        const int d = up ? 1 : 0;
        const double g = std::max(gain, 0.0) / change;
        sum_[d][j] += g, cnt_[d][j] += 1;
        tot_sum_[d] += g, tot_cnt_[d] += 1;
    }
    double mean(int d) const { return tot_cnt_[d] > 0 ? tot_sum_[d] / tot_cnt_[d] : 1.0; }
    double value(int d, int j) const { return cnt_[d][j] > 0 ? sum_[d][j] / cnt_[d][j] : mean(d); }
    double score(int j, double f, double eps = 1e-6) const {
        return std::max(f * value(0, j), eps) * std::max((1 - f) * value(1, j), eps);
    }
    bool unreliable(int j) const { return std::min(cnt_[0][j], cnt_[1][j]) < reliability_; }
    void set_reliability(int r) { reliability_ = r; }
    int reliability() const { return reliability_; }

private:
    std::vector<double> sum_[2];
    std::vector<long long> cnt_[2];
    double tot_sum_[2] = {0.0, 0.0};
    long long tot_cnt_[2] = {0, 0};
    int reliability_;
};

struct BranchDecision {
    int var = -1;
    double value = 0.0;
    bool fix_down = false;   // the down child is empty: the node continues as the up child
    bool fix_up = false;
};

// cands: the fractional integer columns; lb, ub: the node's domain (also
// the LP's bounds, which come back as they were, as does the basis)
inline BranchDecision select_branch(Pseudocosts& pc, LpRelaxation& lp, const std::vector<double>& x,
                                    const std::vector<int>& cands, const std::vector<double>& lb,
                                    const std::vector<double>& ub, double obj, double cutoff, int max_strong,
                                    long long iteration_limit, const Budget& deadline, int lookahead = 4,
                                    long long pivot_budget = -1) {
    const int nc = (int)cands.size();
    std::vector<double> f(nc), score(nc);
    for (int k = 0; k < nc; ++k) {
        const double v = x[cands[k]];
        f[k] = v - std::floor(v);
        score[k] = pc.score(cands[k], f[k]);
    }
    std::vector<int> order(nc);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
    std::vector<int> to_test;
    if (max_strong > 0)
        for (int k : order)
            if (pc.unreliable(cands[k])) {
                to_test.push_back(k);
                if ((int)to_test.size() >= max_strong) break;
            }
    BranchDecision dec;
    if (to_test.empty()) {
        dec.var = cands[order[0]], dec.value = x[dec.var];
        return dec;
    }
    const LpState basis = lp.state();
    // children stop once their value provably passes the cutoff (LP_CUTOFF:
    // a proven bound, so the child is empty); the limit goes on every return
    struct LimitGuard {
        LpRelaxation& lp;
        ~LimitGuard() { lp.set_objective_limit(INFINITY); }
    } guard{lp};
    if (std::isfinite(cutoff)) lp.set_objective_limit(cutoff);
    int best_k = order[0], no_better = 0;
    double best_s = -1.0;
    const long long it_start = lp.iterations();
    for (int k : to_test) {
        // HiGHS: strong branching goes on while its pivot budget lasts
        if (pivot_budget >= 0 && lp.iterations() - it_start > pivot_budget && best_s >= 0.0) break;
        const int j = cands[k];
        const double v = x[j];
        double gains[2];
        bool exact[2], cut[2] = {false, false};
        for (int up = 0; up < 2; ++up) {
            const double cl = up ? std::ceil(v) : lb[j], cu = up ? ub[j] : std::floor(v);
            if (cl > cu) {
                // the LP point is outside the node's domain (propagation
                // tightened it after the LP): this child is empty
                // (hypothyroid-k1 and four others threw here once scaled
                // LPs took them down this path)
                gains[up] = INFINITY, exact[up] = true;
                continue;
            }
            lp.set_bound(j, cl, cu);
            const int st = lp.solve(iteration_limit, deadline);
            if (st == LP_INFEASIBLE) {
                gains[up] = INFINITY, exact[up] = true;
            } else if (st == LP_OPTIMAL) {
                gains[up] = std::max(lp.objective() - obj, 0.0), exact[up] = true;
            } else if (st == LP_CUTOFF) {
                gains[up] = std::max(cutoff - obj, 0.0), exact[up] = true, cut[up] = true;   // at least this
            } else {
                const double o = lp.objective();
                gains[up] = std::isfinite(o) ? std::max(o - obj, 0.0) : 0.0, exact[up] = false;
            }
            lp.set_bound(j, lb[j], ub[j]);
            lp.set_state(basis);
        }
        const double fj = v - std::floor(v);
        if (std::isfinite(gains[0])) pc.update(j, false, gains[0], fj);
        if (std::isfinite(gains[1])) pc.update(j, true, gains[1], 1 - fj);
        bool dead[2];
        for (int d = 0; d < 2; ++d) dead[d] = cut[d] || (exact[d] && (!std::isfinite(gains[d]) || obj + gains[d] >= cutoff));
        if (dead[0] || dead[1]) {
            dec.var = j, dec.value = v, dec.fix_down = dead[0], dec.fix_up = dead[1];
            return dec;
        }
        const double s = std::max(gains[0], 1e-6) * std::max(gains[1], 1e-6);
        if (s > best_s) {
            best_s = s, best_k = k, no_better = 0;
        } else if (++no_better >= lookahead) {
            break;
        }
    }
    dec.var = cands[best_k], dec.value = x[dec.var];
    return dec;
}

}  // namespace fedmip
