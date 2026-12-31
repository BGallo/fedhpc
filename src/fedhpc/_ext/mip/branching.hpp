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
#include <array>
#include <cmath>
#include <numeric>
#include <vector>
#include <cstdio>
#include <cstdlib>

#include "lp_relaxation.hpp"
#include "work.hpp"

namespace fedmip {

struct QueueCounts;
class Pseudocosts {
public:
    Pseudocosts(int n, int reliability) : reliability_(reliability) {
        for (int d = 0; d < 2; ++d) {
            sum_[d].assign(n, 0.0), cnt_[d].assign(n, 0), lsum_[d].assign(n, 0.0), lcnt_[d].assign(n, 0);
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
    double degeneracy() const { return degeneracy_; }
    void set_queue_counts(const QueueCounts* q) { queue_ = q; }
    const QueueCounts* queue_counts() const { return queue_; }
    void set_inference_symmetry(bool on) { inference_symmetry_ = on; }
    bool inference_symmetry() const { return inference_symmetry_; }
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
        const double ctot = pooled_mean();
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
    // (diagnostic) the hybrid score's mapped components: cost, conflict, cutoff, inference
    void score_parts(int j, double down, double up, double out[4]) const {
        constexpr double t = 1e-6;
        auto map = [](double v) { return 1.0 - 1.0 / (1.0 + v); };
        const long long nobs = tot_cnt_[0] + tot_cnt_[1];
        const double ctot = pooled_mean();
        out[0] = map(std::max(up, t) * std::max(down, t) / std::max(t, ctot * ctot));
        const double favg = conf_avg_ / (conf_w_ * (double)std::max<size_t>(1, conf_[0].size()));
        out[1] = map(std::max(conf_[1][j] / conf_w_, t) * std::max(conf_[0][j] / conf_w_, t) / std::max(t, favg * favg));
        const double cu = ncut_[1][j] / std::max(1.0, (double)(ncut_[1][j] + cnt_[1][j]));
        const double cd = ncut_[0][j] / std::max(1.0, (double)(ncut_[0][j] + cnt_[0][j]));
        const double cavg = ncut_tot_ / std::max(1.0, (double)(ncut_tot_ + nobs));
        out[2] = map(std::max(cu, t) * std::max(cd, t) / std::max(t, cavg * cavg));
        out[3] = map(std::max(inf_[1][j], t) * std::max(inf_[0][j], t) / std::max(t, inf_tot_ * inf_tot_));
    }
    void update(int j, bool up, double gain, double change) {
        if (!(change > 1e-9) || !std::isfinite(gain)) return;
        const int d = up ? 1 : 0;
        const double g = std::max(gain, 0.0) / change;
        sum_[d][j] += g, cnt_[d][j] += 1;
        tot_sum_[d] += g, tot_cnt_[d] += 1;
    }
    // A strong-branching child stopped before optimality (iteration limit):
    // the dual simplex objective there is only a lower bound on the child's
    // LP value, so the gain is a lower bound on the true one. It is kept
    // apart from the exact observations: it never enters the mean of exact
    // gains, and a column with no exact one is estimated by the larger of
    // its lower bounds' mean and the prior (the global mean). It counts
    // towards reliability: another trial under the same cap would mostly
    // stop again.
    void update_lower(int j, bool up, double gain, double change) {
        if (!(change > 1e-9) || !std::isfinite(gain)) return;
        const int d = up ? 1 : 0;
        lsum_[d][j] += std::max(gain, 0.0) / change, lcnt_[d][j] += 1;
    }
    double mean(int d) const { return tot_cnt_[d] > 0 ? tot_sum_[d] / tot_cnt_[d] : 1.0; }
    double value(int d, int j) const {
        if (cnt_[d][j] > 0) return sum_[d][j] / cnt_[d][j];
        // A zero mean in one direction would put every unseen candidate
        // on the score floor there, favoring near-integral branches.
        const double prior = pooled_mean();
        if (lcnt_[d][j] > 0) return std::max(lsum_[d][j] / lcnt_[d][j], prior);
        return prior;
    }
    double score(int j, double f, double eps = 1e-6) const {
        if (hybrid_) return hybrid_score(j, f * value(0, j), (1 - f) * value(1, j));
        return std::max(f * value(0, j), eps) * std::max((1 - f) * value(1, j), eps);
    }
    bool unreliable(int j) const { return std::min(cnt_[0][j] + lcnt_[0][j], cnt_[1][j] + lcnt_[1][j]) < reliability_; }
    // observations of j in direction d (0 down, 1 up)
    long long count(int d, int j) const { return cnt_[d][j]; }
    double avg_inferences(int j, bool up) const {
        const int d = up ? 1 : 0;
        return ninf_[d][j] > 0 ? inf_[d][j] : inf_tot_;
    }
    void set_reliability(int r) { reliability_ = r; }
    int reliability() const { return reliability_; }

    // What a restart carries over (HiGHS's HighsPseudocostInitialization):
    // per column the mean gains with their counts capped at cap (observations
    // of another model: reliable, but soon outweighed by new ones), the
    // lower-bound channel likewise, inference means with weight 1, conflict
    // scores normalised to weight 1. Cutoff counts start afresh.
    struct State {
        std::vector<double> sum[2], lsum[2], inf[2], conf[2];
        std::vector<long long> cnt[2], lcnt[2], ninf[2];
        double inf_tot = 0.0;
        int n() const { return (int)sum[0].size(); }
    };
    State export_state(long long cap) const {
        State S;
        const int n = (int)sum_[0].size();
        cap = std::max(1LL, cap);
        for (int d = 0; d < 2; ++d) {
            S.sum[d].assign(n, 0.0), S.cnt[d].assign(n, 0), S.lsum[d].assign(n, 0.0), S.lcnt[d].assign(n, 0);
            S.inf[d].assign(n, 0.0), S.ninf[d].assign(n, 0), S.conf[d].assign(n, 0.0);
            for (int j = 0; j < n; ++j) {
                if (cnt_[d][j] > 0) {
                    const long long c = std::min(cnt_[d][j], cap);
                    S.sum[d][j] = sum_[d][j] / (double)cnt_[d][j] * (double)c, S.cnt[d][j] = c;
                }
                if (lcnt_[d][j] > 0) {
                    const long long c = std::min(lcnt_[d][j], cap);
                    S.lsum[d][j] = lsum_[d][j] / (double)lcnt_[d][j] * (double)c, S.lcnt[d][j] = c;
                }
                if (ninf_[d][j] > 0) S.inf[d][j] = inf_[d][j], S.ninf[d][j] = 1;
                S.conf[d][j] = conf_[d][j] / conf_w_;
            }
        }
        S.inf_tot = inf_tot_;
        return S;
    }
    // From S over another column space: column j here is S's map[j] (-1:
    // none). The totals are those of what was carried, so the prior (the
    // global mean) agrees with the per-column data.
    void import_state(const State& S, const std::vector<int>& map) {
        const int n = (int)sum_[0].size();
        if ((int)map.size() != n) return;
        conf_w_ = 1.0, conf_avg_ = 0.0;
        for (int d = 0; d < 2; ++d) {
            tot_sum_[d] = 0.0, tot_cnt_[d] = 0;
            for (int j = 0; j < n; ++j) {
                const int s = map[j];
                if (s < 0 || s >= S.n()) continue;
                sum_[d][j] = S.sum[d][s], cnt_[d][j] = S.cnt[d][s];
                lsum_[d][j] = S.lsum[d][s], lcnt_[d][j] = S.lcnt[d][s];
                inf_[d][j] = S.inf[d][s], ninf_[d][j] = S.ninf[d][s];
                conf_[d][j] = S.conf[d][s], conf_avg_ += S.conf[d][s];
                tot_sum_[d] += sum_[d][j], tot_cnt_[d] += cnt_[d][j];
            }
        }
        long long ni = 0;
        for (int d = 0; d < 2; ++d)
            for (int j = 0; j < n; ++j) ni += ninf_[d][j];
        ninf_tot_ = ni > 0 ? 1 : 0, inf_tot_ = ni > 0 ? S.inf_tot : 0.0;
    }

private:
    double pooled_mean() const {
        const long long nobs = tot_cnt_[0] + tot_cnt_[1];
        return nobs > 0 ? (tot_sum_[0] + tot_sum_[1]) / (double)nobs : 1.0;
    }

    std::vector<double> sum_[2], lsum_[2];
    std::vector<long long> cnt_[2], lcnt_[2];
    double tot_sum_[2] = {0.0, 0.0};
    long long tot_cnt_[2] = {0, 0};
    int reliability_;
    bool hybrid_ = false;
    bool sb_weights_ = false;
    double degeneracy_ = 1.0;
    bool inference_symmetry_ = false;
    const QueueCounts* queue_ = nullptr;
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
    // a lower bound on the node from every strong-branched candidate k
    // whose two children were both solved: max_k min(down_k, up_k) (the
    // node's feasible set is the union of any split's two children);
    // children shaped by orbital fixing are left out (-inf: none)
    double node_bound = -INFINITY;
};

// What one select_branch call did (the search's branching-mix statistics)
// Per column, the open nodes (the node queue's) whose path moved its lower
// bound up / its upper bound down (HiGHS's colLowerNodes / colUpperNodes)
struct QueueCounts {
    std::vector<int> up, down;
};
// HiGHS's selectBestScore comparison: a higher score, or one within tol
// whose open nodes are more balanced between the directions (then more of them)
struct TieBreak {
    const QueueCounts* q = nullptr;
    double best_s = -1.0, best_nodes = -1.0;
    long long best_num = 0;
    int best = -1;
    bool offer(int k, int j, double s, double tol = 1e-6) {
        double nodes = 0.0;
        long long num = 0;
        if (q) {
            const long long u = q->up[j], d = q->down[j];
            num = u + d;
            if (num > 0) nodes = ((double)d / (double)num) * ((double)u / (double)num);
        }
        if (s > best_s || (q && s > best_s - tol && std::make_pair(nodes, num) > std::make_pair(best_nodes, best_num))) {
            best_s = s, best = k, best_nodes = nodes, best_num = num;
            return true;
        }
        return false;
    }
};

struct SbCallStats {
    int unreliable = 0;    // candidates unreliable when it started
    int trials = 0;        // children solved (or proven empty by propagation)
    int partial = 0;       // ... stopped before optimality (iteration limit)
    int lp_infeasible = 0, lp_cutoff = 0;   // ... proven empty by the LP
    bool node_bound = false;   // node_bound above the parent's LP value
    // what the trials were worth, in [0, 1] (sb_yield)
    double yield = 0.0;
};
// A strong-branching call's worth: how much better the chosen branching's
// gains are than those of the one pseudocosts alone would have taken, as
// 1 - the ratio of the geometric means of the two children's gains (the
// share of the tree's depth it saves were every branching below like it);
// 0 when the choice is the same or nothing gains. A side proven empty
// counts as 1 (the caller's).
inline double sb_yield(double chosen_down, double chosen_up, double alone_down, double alone_up) {
    constexpr double eps = 1e-6;
    const double c = std::max(chosen_down, eps) * std::max(chosen_up, eps);
    const double a = std::max(alone_down, eps) * std::max(alone_up, eps);
    if (!(c > a)) return 0.0;
    return std::isfinite(c) ? 1.0 - std::sqrt(a / c) : 1.0;
}
// Strong branching's pivot allowance scaled by what it has been worth
// (sb_controller): an exponential average of the calls' yields, 1 until
// there is evidence, never under kFloor so that it goes on sampling (the
// allowance grows with the node LPs: calls resume, and a yield that
// recovers raises it again). It decides only whether candidates are
// tested, never what is pruned.
class SbController {
public:
    void report(double yield) { y_ += kStep * (std::min(1.0, std::max(0.0, yield)) - y_), ++calls_; }
    double share() const { return std::max(kFloor, y_); }
    long long calls() const { return calls_; }

private:
    static constexpr double kStep = 0.05, kFloor = 0.1;
    double y_ = 1.0;
    long long calls_ = 0;
};
// Called with the LP after a strong-branching child solved to optimality
// (the search offers an integral point as a solution)
using TrialPoint = std::function<void(const LpRelaxation&)>;

// A strong-branching child's domain: given the branching (column, up, its
// new bounds), the other columns whose bounds change (column, lb, ub), or
// false when the child is empty
// (sym: set when orbital fixing shaped the child - its LP value then bounds
// the child's symmetry-reduced subtree, not the child)
using ChildDomain = std::function<bool(int j, bool up, double cl, double cu, std::vector<std::tuple<int, double, double>>& extra, bool& sym)>;

// cands: the fractional integer columns; lb, ub: the node's domain (also
// the LP's bounds, which come back as they were, as does the basis)
inline BranchDecision select_branch(Pseudocosts& pc, LpRelaxation& lp, const std::vector<double>& x,
                                    const std::vector<int>& cands, const std::vector<double>& lb,
                                    const std::vector<double>& ub, double obj, double cutoff, int max_strong,
                                    long long iteration_limit, const Budget& deadline, int lookahead = 4,
                                    long long pivot_budget = -1, const ChildDomain* child_domain = nullptr,
                                    bool partial_lower = false, SbCallStats* cs = nullptr,
                                    const TrialPoint* on_trial = nullptr) {
    const int nc = (int)cands.size();
    SbCallStats cs_local;
    if (!cs) cs = &cs_local;
    *cs = SbCallStats{};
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
    for (int j : cands) cs->unreliable += pc.unreliable(j);
    if (max_strong > 0)
        for (int k : order)
            if (pc.unreliable(cands[k])) {
                to_test.push_back(k);
                if ((int)to_test.size() >= max_strong) break;
            }
    BranchDecision dec;
    {
        static const bool strace = std::getenv("FEDMIP_SCORE_TRACE") != nullptr;
        if (strace && pc.hybrid()) {
            std::fprintf(stderr, "STRACE nc %d degen %.1f mean_down %.3g mean_up %.3g\n", nc, pc.degeneracy(), pc.mean(0), pc.mean(1));
            for (int r = 0; r < std::min(nc, 6); ++r) {
                const int k = order[r], j = cands[k];
                double pt[4];
                pc.score_parts(j, f[k] * pc.value(0, j), (1 - f[k]) * pc.value(1, j), pt);
                std::fprintf(stderr, "  col %d f %.4f score %.6g cost %.3g conf %.3g cut %.3g inf %.3g n %lld/%lld\n", j, f[k], score[k],
                             pt[0], pt[1], pt[2], pt[3], (long long)pc.count(0, j), (long long)pc.count(1, j));
            }
        }
    }
    if (to_test.empty()) {
        int b = order[0];
        if (pc.queue_counts()) {
            TieBreak tb{pc.queue_counts()};
            for (int k = 0; k < nc; ++k) tb.offer(k, cands[k], score[k]);
            b = tb.best;
        }
        dec.var = cands[b], dec.value = x[dec.var];
        return dec;
    }
    auto tested_mark = [](int) {};
    if (pc.sb_weights()) lp.ensure_dual_weights();
    const LpState basis = lp.state();
    long long frozen = -1;   // the basis kept for the trials' returns, from the first one on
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
    // the gains by candidate for sb_yield: the pseudocosts' estimates as the
    // call starts, the trials' once tested
    const int alone = order[0];
    auto estimate = [&](int k, double g[2]) { g[0] = f[k] * pc.value(0, cands[k]), g[1] = (1 - f[k]) * pc.value(1, cands[k]); };
    double alone_g[2];
    estimate(alone, alone_g);
    std::vector<std::array<double, 2>> tested(nc, {-1.0, -1.0});
    double node_lb = -INFINITY;
    for (int k : to_test) {
        // HiGHS: strong branching goes on while its pivot budget lasts
        if (pivot_budget >= 0 && lp.iterations() - it_start > pivot_budget && best_s >= 0.0) break;
        const int j = cands[k];
        const double v = x[j];
        double gains[2];
        bool exact[2], cut[2] = {false, false}, symc[2] = {false, false};
        // each child's proven lower bound (+inf: empty; -inf: none)
        double child_lb[2] = {-INFINITY, -INFINITY};
        for (int up = 0; up < 2; ++up) {
            const double cl = up ? std::ceil(v) : lb[j], cu = up ? ub[j] : std::floor(v);
            if (cl > cu) {
                // the LP point is outside the node's domain (propagation
                // tightened it after the LP): this child is empty
                // (hypothyroid-k1 and four others threw here once scaled
                // LPs took them down this path)
                gains[up] = INFINITY, exact[up] = true, child_lb[up] = INFINITY;
                continue;
            }
            // the child's domain (HiGHS's strongBranch: the bound change
            // propagated, then orbital fixing): its other bound changes go on
            // the LP too; an empty one is an infeasible child
            extra.clear();
            ++cs->trials;
            if (child_domain && *child_domain && !(*child_domain)(j, up == 1, cl, cu, extra, symc[up])) {
                gains[up] = INFINITY, exact[up] = true, child_lb[up] = INFINITY;
                continue;
            }
            // HiGHS's inference observation: the bound changes the child's
            // propagation implied
            // (with the learning hook - sb_learn - on)
            if (((on_trial && !symc[up]) || pc.inference_symmetry()) && pc.hybrid() && child_domain && *child_domain) pc.add_inference(j, up == 1, (double)extra.size());
            if (frozen < 0) frozen = lp.freeze();
            for (const auto& [c, l, u] : extra) lp.set_bound(c, l, u);
            lp.set_bound(j, cl, cu);
            const int st = lp.solve(iteration_limit, deadline);
            if (st == LP_INFEASIBLE) {
                ++cs->lp_infeasible;
                gains[up] = INFINITY, exact[up] = true, child_lb[up] = INFINITY;
            } else if (st == LP_OPTIMAL) {
                gains[up] = std::max(lp.objective() - obj, 0.0), exact[up] = true;
                (up ? sb_hi : sb_lo)[k] = lp.objective();
                child_lb[up] = lp.objective();
                if (on_trial && *on_trial) (*on_trial)(lp);
            } else if (st == LP_CUTOFF) {
                ++cs->lp_cutoff;
                gains[up] = std::max(cutoff - obj, 0.0), exact[up] = true, cut[up] = true;   // at least this
                child_lb[up] = cutoff;
            } else {
                const double o = lp.objective();
                gains[up] = std::isfinite(o) ? std::max(o - obj, 0.0) : 0.0, exact[up] = false;
                ++cs->partial;
            }
            lp.abandon(frozen);
            lp.set_bound(j, lb[j], ub[j]);
            for (const auto& [c, l, u] : extra) lp.set_bound(c, lb[c], ub[c]);
            lp.thaw(frozen, basis);
        }
        tested[k] = {gains[0], gains[1]};
        const double fj = v - std::floor(v);
        for (int d = 0; d < 2; ++d) {
            if (!std::isfinite(gains[d])) continue;
            if (partial_lower && !exact[d]) pc.update_lower(j, d == 1, gains[d], d ? 1 - fj : fj);
            else pc.update(j, d == 1, gains[d], d ? 1 - fj : fj);
        }
        if (!symc[0] && !symc[1]) node_lb = std::max(node_lb, std::min(child_lb[0], child_lb[1]));
        bool dead[2];
        for (int d = 0; d < 2; ++d) dead[d] = cut[d] || (exact[d] && (!std::isfinite(gains[d]) || obj + gains[d] >= cutoff));
        if (pc.hybrid())
            for (int d = 0; d < 2; ++d)
                if (dead[d]) pc.add_cutoff(j, d == 1);
        if (dead[0] || dead[1]) {
            dec.var = j, dec.value = v, dec.fix_down = dead[0], dec.fix_up = dead[1];
            dec.down_bound = sb_lo[k], dec.up_bound = sb_hi[k];
            dec.node_bound = node_lb, cs->node_bound = node_lb > obj;
            cs->yield = 1.0;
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
        if (pc.queue_counts()) {
            TieBreak tb{pc.queue_counts()};
            for (int k = 0; k < nc; ++k) tb.offer(k, cands[k], score[k]);
            b = tb.best;
        } else {
            for (int k = 0; k < nc; ++k)
                if (score[k] > score[b]) b = k;
        }
        best_k = b;
    }
    dec.var = cands[best_k], dec.value = x[dec.var];
    dec.down_bound = sb_lo[best_k], dec.up_bound = sb_hi[best_k];
    dec.node_bound = node_lb, cs->node_bound = node_lb > obj;
    if (best_k != alone) {
        double g[2];
        estimate(best_k, g);
        if (tested[best_k][0] >= 0.0) g[0] = tested[best_k][0], g[1] = tested[best_k][1];
        if (tested[alone][0] >= 0.0) alone_g[0] = tested[alone][0], alone_g[1] = tested[alone][1];
        cs->yield = sb_yield(g[0], g[1], alone_g[0], alone_g[1]);
    }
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
        TieBreak tb{pc.queue_counts()};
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
            tb.offer(k, cands[k], sc);
        }
        return tb.best;
    };
    const LpState basis = lp.state();
    long long frozen = -1;   // the basis kept for the trials' returns, from the first one on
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
        bool symc = false;
        if (cl > cu || (child_domain && *child_domain && !(*child_domain)(j, d == 1, cl, cu, extra, symc)))
            return dead_side(INFINITY);
        if (pc.hybrid()) pc.add_inference(j, d == 1, (double)extra.size());
        if (frozen < 0) frozen = lp.freeze();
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
                        bool symq = false;
                        if (!(*child_domain)(jq, side == 1, ql, qu, extra2, symq)) { ++st.cross_rejected; continue; }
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
        lp.abandon(frozen);
        lp.set_bound(j, lb[j], ub[j]);
        for (const auto& [c, l, u] : extra) lp.set_bound(c, lb[c], ub[c]);
        lp.thaw(frozen, basis);
        if (dead) return dead_side(child);
    }
}

}  // namespace fedmip
