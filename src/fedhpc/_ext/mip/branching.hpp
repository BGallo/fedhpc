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

#include <functional>
#include <tuple>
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
        for (int d = 0; d < 2; ++d) {
            sum_[d].assign(n, 0.0), cnt_[d].assign(n, 0);
            inf_[d].assign(n, 0.0), ninf_[d].assign(n, 0), ncut_[d].assign(n, 0), conf_[d].assign(n, 0.0);
        }
    }
    // HiGHS's hybrid score (HighsPseudocost::getScore): the cost score
    // first, then 1e-2 conflict and 1e-4 cutoff + inference scores, each
    // against its average and mapped by s / (1 + s); the cost part divided
    // and the rest multiplied by the node LP's degeneracy factor. Where
    // branchings leave the LP value unchanged (neos-2978193-inde: 64
    // binaries over 20 k continuous columns) the cost scores all tie and the
    // others choose
    void set_hybrid(bool on) { hybrid_ = on; }
    void set_sb_weights(bool on) { sb_weights_ = on; }
    bool sb_weights() const { return sb_weights_; }
    bool hybrid() const { return hybrid_; }
    void set_degeneracy(double f) { degeneracy_ = std::max(1.0, f); }
    void add_inference(int j, bool up, double n) {
        const int d = up ? 1 : 0;
        ++ninf_tot_, inf_tot_ += (n - inf_tot_) / (double)ninf_tot_;
        ++ninf_[d][j], inf_[d][j] += (n - inf_[d][j]) / (double)ninf_[d][j];
    }
    void add_cutoff(int j, bool up) { ++ncut_[up ? 1 : 0][j], ++ncut_tot_; }
    void add_conflict(int j, bool up) {
        conf_[up ? 1 : 0][j] += conf_w_, conf_avg_ += conf_w_;
    }
    void conflict_done() {
        conf_w_ *= 1.02;
        if (conf_w_ > 1000.0) {
            const double sc = 1.0 / conf_w_;
            conf_w_ = 1.0, conf_avg_ *= sc;
            for (int d = 0; d < 2; ++d)
                for (double& c : conf_[d]) c *= sc;
        }
    }
    // the hybrid score of costs (gain estimates) down / up
    double hybrid_score(int j, double down, double up) const {
        constexpr double t = 1e-6;
        auto map = [](double v) { return 1.0 - 1.0 / (1.0 + v); };
        const long long nobs = tot_cnt_[0] + tot_cnt_[1];
        const double ctot = nobs > 0 ? (tot_sum_[0] + tot_sum_[1]) / (double)nobs : 1.0;
        const double cost = std::max(up, t) * std::max(down, t) / std::max(t, ctot * ctot);
        const double inf = std::max(inf_[1][j], t) * std::max(inf_[0][j], t) / std::max(t, inf_tot_ * inf_tot_);
        const double cu = ncut_[1][j] / std::max(1.0, (double)(ncut_[1][j] + cnt_[1][j]));
        const double cd = ncut_[0][j] / std::max(1.0, (double)(ncut_[0][j] + cnt_[0][j]));
        const double cavg = ncut_tot_ / std::max(1.0, (double)(ncut_tot_ + nobs));
        const double cut = std::max(cu, t) * std::max(cd, t) / std::max(t, cavg * cavg);
        const double favg = conf_avg_ / (conf_w_ * (double)std::max<size_t>(1, conf_[0].size()));
        const double conf = std::max(conf_[1][j] / conf_w_, t) * std::max(conf_[0][j] / conf_w_, t) / std::max(t, favg * favg);
        return map(cost) / degeneracy_ + degeneracy_ * (1e-2 * map(conf) + 1e-4 * (map(cut) + map(inf)));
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
        if (hybrid_) return hybrid_score(j, f * value(0, j), (1 - f) * value(1, j));
        return std::max(f * value(0, j), eps) * std::max((1 - f) * value(1, j), eps);
    }
    bool unreliable(int j) const { return std::min(cnt_[0][j], cnt_[1][j]) < reliability_; }
    // observations of j in direction d (0 down, 1 up)
    long long count(int d, int j) const { return cnt_[d][j]; }
    double avg_inferences(int j, bool up) const {
        const int d = up ? 1 : 0;
        return ninf_[d][j] > 0 ? inf_[d][j] : inf_tot_;
    }
    void set_reliability(int r) { reliability_ = r; }
    int reliability() const { return reliability_; }

private:
    std::vector<double> sum_[2];
    std::vector<long long> cnt_[2];
    double tot_sum_[2] = {0.0, 0.0};
    long long tot_cnt_[2] = {0, 0};
    int reliability_;
    bool hybrid_ = false;
    bool sb_weights_ = false;
    double degeneracy_ = 1.0;
    std::vector<double> inf_[2], conf_[2];
    std::vector<long long> ninf_[2], ncut_[2];
    double inf_tot_ = 0.0, conf_w_ = 1.0, conf_avg_ = 0.0;
    long long ninf_tot_ = 0, ncut_tot_ = 0;
};

struct BranchDecision {
    int var = -1;
    double value = 0.0;
    bool fix_down = false;   // the down child is empty: the node continues as the up child
    bool fix_up = false;
    // the children's strong-branching LP values (-inf: not solved to
    // optimality): lower bounds of their subtrees (HiGHS's downNodeLb/upNodeLb)
    double down_bound = -INFINITY, up_bound = -INFINITY;
};

// A strong-branching child's domain: given the branching (column, up, its
// new bounds), the other columns whose bounds change (column, lb, ub), or
// false when the child is empty
using ChildDomain = std::function<bool(int j, bool up, double cl, double cu, std::vector<std::tuple<int, double, double>>& extra)>;

// cands: the fractional integer columns; lb, ub: the node's domain (also
// the LP's bounds, which come back as they were, as does the basis)
inline BranchDecision select_branch(Pseudocosts& pc, LpRelaxation& lp, const std::vector<double>& x,
                                    const std::vector<int>& cands, const std::vector<double>& lb,
                                    const std::vector<double>& ub, double obj, double cutoff, int max_strong,
                                    long long iteration_limit, const Budget& deadline, int lookahead = 4,
                                    long long pivot_budget = -1, const ChildDomain* child_domain = nullptr) {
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
    auto tested_mark = [](int) {};
    if (pc.sb_weights()) lp.ensure_dual_weights();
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
    std::vector<std::tuple<int, double, double>> extra;
    std::vector<double> sb_lo(nc, -INFINITY), sb_hi(nc, -INFINITY);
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
            // the child's domain (HiGHS's strongBranch: the bound change
            // propagated, then orbital fixing): its other bound changes go on
            // the LP too; an empty one is an infeasible child
            extra.clear();
            if (child_domain && *child_domain && !(*child_domain)(j, up == 1, cl, cu, extra)) {
                gains[up] = INFINITY, exact[up] = true;
                continue;
            }
            for (const auto& [c, l, u] : extra) lp.set_bound(c, l, u);
            lp.set_bound(j, cl, cu);
            const int st = lp.solve(iteration_limit, deadline);
            if (st == LP_INFEASIBLE) {
                gains[up] = INFINITY, exact[up] = true;
            } else if (st == LP_OPTIMAL) {
                gains[up] = std::max(lp.objective() - obj, 0.0), exact[up] = true;
                (up ? sb_hi : sb_lo)[k] = lp.objective();
            } else if (st == LP_CUTOFF) {
                gains[up] = std::max(cutoff - obj, 0.0), exact[up] = true, cut[up] = true;   // at least this
            } else {
                const double o = lp.objective();
                gains[up] = std::isfinite(o) ? std::max(o - obj, 0.0) : 0.0, exact[up] = false;
            }
            lp.set_bound(j, lb[j], ub[j]);
            for (const auto& [c, l, u] : extra) lp.set_bound(c, lb[c], ub[c]);
            lp.set_state(basis);
        }
        const double fj = v - std::floor(v);
        if (std::isfinite(gains[0])) pc.update(j, false, gains[0], fj);
        if (std::isfinite(gains[1])) pc.update(j, true, gains[1], 1 - fj);
        bool dead[2];
        for (int d = 0; d < 2; ++d) dead[d] = cut[d] || (exact[d] && (!std::isfinite(gains[d]) || obj + gains[d] >= cutoff));
        if (pc.hybrid())
            for (int d = 0; d < 2; ++d)
                if (dead[d]) pc.add_cutoff(j, d == 1);
        if (dead[0] || dead[1]) {
            dec.var = j, dec.value = v, dec.fix_down = dead[0], dec.fix_up = dead[1];
            dec.down_bound = sb_lo[k], dec.up_bound = sb_hi[k];
            return dec;
        }
        const double s = pc.hybrid() ? pc.hybrid_score(j, gains[0], gains[1]) : std::max(gains[0], 1e-6) * std::max(gains[1], 1e-6);
        if (pc.hybrid()) score[k] = s, tested_mark(k);
        if (s > best_s) {
            best_s = s, best_k = k, no_better = 0;
        } else if (++no_better >= lookahead) {
            break;
        }
    }
    if (pc.hybrid()) {
        // HiGHS: the strong-branched candidates' scores from their gains, the
        // others' from their pseudocosts, one comparison over all
        int b = order[0];
        for (int k = 0; k < nc; ++k)
            if (score[k] > score[b]) b = k;
        best_k = b;
    }
    dec.var = cands[best_k], dec.value = x[dec.var];
    dec.down_bound = sb_lo[best_k], dec.up_bound = sb_hi[best_k];
    return dec;
}


// Counters of the adaptive selector (H1/H2 measurements)
struct SbAdaptiveStats {
    long long calls = 0, trials = 0, trial_pivots = 0, cross_learned = 0, cross_bounded = 0, cross_rejected = 0,
              winner_changes = 0, dead_sides = 0, trial_unfinished = 0, budget_stops = 0;
};

// HiGHS's strong branching (HighsSearch::selectBranchingCandidate): every
// fractional candidate starts with a score per direction - its pseudocost
// estimate where that direction is reliable, otherwise unknown (+inf). The
// best candidate by hybrid score is re-picked after every single trial; it
// is returned once both its directions are known (or the pivot budget is
// spent: then unknown directions fall back to pseudocosts). One direction is
// solved at a time - the unknown one, or the larger of the two estimates -
// to optimality (no per-child iteration cap; only the budget and the
// deadline stop it). A trial LP point x* also bounds other candidates'
// children: if x*_k <= floor(v_k) (or >= ceil) and x* satisfies every bound
// that propagating that side implies, x* lies in that child's LP, so the
// child's LP value is at most the trial's: its gain is <= the trial's gain
// (an upper bound only - never a pruning certificate). A zero gain is then
// exact (a child's LP value never falls below its parent's) and marks that
// direction known at this node.
inline BranchDecision select_branch_adaptive(Pseudocosts& pc, LpRelaxation& lp, const std::vector<double>& x,
                                             const std::vector<int>& cands, const std::vector<double>& lb,
                                             const std::vector<double>& ub, double obj, double cutoff,
                                             long long pivot_budget, const Budget& deadline,
                                             const ChildDomain* child_domain, SbAdaptiveStats& st) {
    constexpr double tol = 1e-6;
    const int nc = (int)cands.size();
    const int rel = pc.reliability();
    ++st.calls;
    std::vector<double> f(nc), up(nc, INFINITY), down(nc, INFINITY), upb(nc, -INFINITY), downb(nc, -INFINITY);
    std::vector<char> uprel(nc, 0), downrel(nc, 0);
    for (int k = 0; k < nc; ++k) {
        const int j = cands[k];
        f[k] = x[j] - std::floor(x[j]);
        if (pc.count(1, j) >= rel) up[k] = (1 - f[k]) * pc.value(1, j), uprel[k] = 1;
        if (pc.count(0, j) >= rel) down[k] = f[k] * pc.value(0, j), downrel[k] = 1;
    }
    auto hscore = [&](int k, double d, double u) {
        return pc.hybrid() ? pc.hybrid_score(cands[k], d, u) : std::max(d, 1e-6) * std::max(u, 1e-6);
    };
    double min_score = tol;
    auto select_best = [&](bool final_sel) {
        int best = -1;
        double bests = -1.0;
        const double old_min = min_score;
        for (int k = 0; k < nc; ++k) {
            if (up[k] <= old_min) uprel[k] = 1;
            if (down[k] <= old_min) downrel[k] = 1;
            const double sm = 1e-3 * std::min(uprel[k] ? up[k] : 0.0, downrel[k] ? down[k] : 0.0);
            min_score = std::max(min_score, sm);
            double sc;
            if (up[k] <= old_min || down[k] <= old_min)
                sc = hscore(k, std::min(down[k], old_min), std::min(up[k], old_min));
            else if (!std::isfinite(up[k]) || !std::isfinite(down[k]))
                sc = final_sel ? pc.score(cands[k], f[k]) : INFINITY;
            else
                sc = hscore(k, down[k], up[k]);
            if (sc > bests) bests = sc, best = k;
        }
        return best;
    };
    const LpState basis = lp.state();
    struct LimitGuard {
        LpRelaxation& lp;
        ~LimitGuard() { lp.set_objective_limit(INFINITY); }
    } guard{lp};
    if (std::isfinite(cutoff)) lp.set_objective_limit(cutoff);
    const long long it_start = lp.iterations();
    std::vector<std::tuple<int, double, double>> extra, extra2;
    std::vector<double> sol;
    int last_best = -1;
    BranchDecision dec;
    while (true) {
        const bool must_stop = (pivot_budget >= 0 && lp.iterations() - it_start >= pivot_budget) || deadline.over();
        const int k = select_best(must_stop);
        if (last_best >= 0 && k != last_best) ++st.winner_changes;
        last_best = k;
        if ((uprel[k] && downrel[k]) || must_stop) {
            if (must_stop && !(uprel[k] && downrel[k])) ++st.budget_stops;
            dec.var = cands[k], dec.value = x[cands[k]];
            dec.down_bound = downb[k], dec.up_bound = upb[k];
            return dec;
        }
        const int j = cands[k];
        const double v = x[j];
        // the unknown direction; both unknown: the larger estimate (score, then inferences)
        const bool go_down = !downrel[k] && (uprel[k] || std::make_pair(down[k], pc.avg_inferences(j, false)) >=
                                                             std::make_pair(up[k], pc.avg_inferences(j, true)));
        const int d = go_down ? 0 : 1;
        const double cl = d ? std::ceil(v) : lb[j], cu = d ? ub[j] : std::floor(v);
        auto dead_side = [&](double child_bound) {
            ++st.dead_sides;
            if (pc.hybrid()) pc.add_cutoff(j, d == 1);
            dec.var = j, dec.value = v;
            (d ? dec.fix_up : dec.fix_down) = true;
            dec.down_bound = d ? downb[k] : child_bound;
            dec.up_bound = d ? child_bound : upb[k];
            return dec;
        };
        extra.clear();
        if (cl > cu || (child_domain && *child_domain && !(*child_domain)(j, d == 1, cl, cu, extra)))
            return dead_side(INFINITY);
        if (pc.hybrid()) pc.add_inference(j, d == 1, (double)extra.size());
        for (const auto& [c, l, u] : extra) lp.set_bound(c, l, u);
        lp.set_bound(j, cl, cu);
        const long long i0 = lp.iterations();
        const int stl = lp.solve(0, deadline);
        st.trial_pivots += lp.iterations() - i0;
        ++st.trials;
        bool dead = false;
        double child = -INFINITY;
        if (stl == LP_OPTIMAL) {
            child = lp.objective();
            double gain = std::max(child - obj, 0.0);
            if (gain <= 1e-9 * (1.0 + std::fabs(obj))) gain = 0.0;
            (d ? up : down)[k] = gain, (d ? uprel : downrel)[k] = 1;
            (d ? upb : downb)[k] = child;
            pc.update(j, d == 1, gain, d ? 1 - f[k] : f[k]);
            if (child >= cutoff) dead = true;
            else {
                // cross-candidate information from this LP point
                lp.x(sol);
                for (int q = 0; q < nc; ++q) {
                    if (q == k) continue;
                    const int jq = cands[q];
                    const double vq = x[jq], fl = std::floor(vq), ce = std::ceil(vq);
                    int side = -1;
                    if (sol[jq] <= fl + tol) side = 0;
                    else if (sol[jq] >= ce - tol) side = 1;
                    if (side < 0) continue;
                    if (side == 0 ? downrel[q] && down[q] <= gain : uprel[q] && up[q] <= gain) continue;
                    // x* must lie in that child's (propagated) domain
                    extra2.clear();
                    const double ql = side ? ce : lb[jq], qu = side ? ub[jq] : fl;
                    if (child_domain && *child_domain) {
                        if (!(*child_domain)(jq, side == 1, ql, qu, extra2)) { ++st.cross_rejected; continue; }
                        bool valid = true;
                        for (const auto& [c, l, u] : extra2)
                            if (sol[c] < l - tol || sol[c] > u + tol) { valid = false; break; }
                        if (!valid) { ++st.cross_rejected; continue; }
                    }
                    ++st.cross_bounded;
                    double& sc = side ? up[q] : down[q];
                    sc = std::min(sc, gain);
                    if (gain == 0.0 && !(side ? uprel[q] : downrel[q])) {
                        (side ? uprel : downrel)[q] = 1;
                        pc.update(jq, side == 1, 0.0, side ? 1 - (vq - fl) : vq - fl);
                        ++st.cross_learned;
                    }
                }
            }
        } else if (stl == LP_INFEASIBLE || stl == LP_CUTOFF) {
            dead = true;
            child = INFINITY;
        } else {
            // unfinished (deadline, numerics): HiGHS sets both scores to 0 so
            // this candidate is chosen only if nothing else is
            ++st.trial_unfinished;
            up[k] = down[k] = 0.0, uprel[k] = downrel[k] = 1;
        }
        lp.set_bound(j, lb[j], ub[j]);
        for (const auto& [c, l, u] : extra) lp.set_bound(c, lb[c], ub[c]);
        lp.set_state(basis);
        if (dead) return dead_side(child);
    }
}

}  // namespace fedmip
