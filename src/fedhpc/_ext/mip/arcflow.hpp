// Arc-flow bin packing / cutting stock (Valerio de Carvalho 1999; Brandao &
// Pedroso 2016): structure detection, a pattern column-generation bound and
// a pattern rounding heuristic.
//
// Detected shape (on the presolved model): every column is an arc of a
// circulation - in exactly one flow row with +1 (its head) and one with -1
// (its tail), flow rows being equalities with rhs 0 and +-1 entries - with
// lower bound 0 and integral. Exactly one arc has a cost c_b > 0 (the
// back arc z, sink -> source); the others cost 0 and form a DAG. The rows
// that are not flow rows are coverings a'x >= d with a >= 0 over the DAG
// arcs. A unit of circulation is then a source -> sink path, a pattern
// (one bin), and the model is
//     min c_b * #patterns  s.t.  patterns cover d  (+ arc upper bounds).
//
// Bound: the Gilmore-Gomory LP (the arc-flow LP without the arc upper
// bounds, so no larger than it) by column generation: the restricted master
// over the patterns so far, pricing a longest path in the DAG with arc
// weights g_j = sum_r a_rj pi_r. Every pi >= 0 gives Farley's bound
//     c_b * d'pi / max(c_b, V(pi)),  V the longest path,
// so the bound is valid at every iteration, not only at convergence; the
// objective is a multiple of c_b, so it rounds up.
//
// Heuristic, from the master's pattern values lambda (or an LP point's
// circulation decomposed into paths): floor(lambda) copies of each pattern;
// the fractional patterns, largest fraction first, that still fit the
// residual demand exactly; then one bin at a time, a path chosen forward
// with exact demand counts against the best-completion values V(u) of a
// backward DP (weights the duals, over rows still uncovered). Arc upper
// bounds are respected throughout (a saturated arc is skipped).
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <vector>

#include "../lp/solver.hpp"
#include "model.hpp"

namespace fedmip {

struct ArcFlow {
    bool ok = false;
    int back = -1, src = -1, snk = -1;   // back arc column; source / sink flow rows
    double cb = 0.0;                     // back arc cost
    std::vector<int> head, tail;         // per column: flow rows (-1: not an arc)
    std::vector<int> order;              // flow rows in topological order (DAG without the back arc)
    std::vector<int> out_start, out_arc; // flow row -> its outgoing DAG arcs
    std::vector<int> side_start, side_row;   // per column: covering rows (local index) and coefficients
    std::vector<double> side_val;
    std::vector<int> dem_row;            // covering row k -> model row
    std::vector<double> dem;             // covering row k's demand
    int nflow = 0;
};

inline ArcFlow detect_arcflow(const MipModel& P, const double* lb, const double* ub) {
    ArcFlow F;
    const int m = P.m, n = P.n;
    if (n < 3 || m < 3) return F;
    std::vector<char> flow(m, 0);
    std::vector<int> dem_idx(m, -1);
    for (int r = 0; r < m; ++r) {
        const int s = P.rstart[r], e = P.rstart[r + 1];
        if (s == e) continue;
        if (P.row_lo[r] == 0.0 && P.row_hi[r] == 0.0) {
            bool pm = true, pos = false, neg = false;
            for (int k = s; k < e && pm; ++k) {
                pm = std::fabs(P.val[k]) == 1.0;
                (P.val[k] > 0 ? pos : neg) = true;
            }
            if (pm && pos && neg) {
                flow[r] = 1, ++F.nflow;
                continue;
            }
        }
        if (!(std::isfinite(P.row_lo[r]) && P.row_lo[r] > 0 && !std::isfinite(P.row_hi[r]))) return F;
        for (int k = s; k < e; ++k)
            if (P.val[k] <= 0) return F;
        dem_idx[r] = (int)F.dem_row.size();
        F.dem_row.push_back(r), F.dem.push_back(P.row_lo[r]);
    }
    if (F.nflow < 2 || F.dem_row.empty()) return F;
    F.head.assign(n, -1), F.tail.assign(n, -1);
    // the rows of each column: CSR -> per column lists
    const Csc& C = P.csc();
    F.side_start.assign(n + 1, 0);
    for (int j = 0; j < n; ++j) {
        if (!P.integer[j] || lb[j] != 0.0 || !(ub[j] > 0)) return F;
        for (int e = C.start[j]; e < C.start[j + 1]; ++e) {
            const int r = C.row[e];
            const double a = C.val[e];
            if (flow[r]) {
                int& slot = a > 0 ? F.head[j] : F.tail[j];
                if (slot != -1) return F;
                slot = r;
            } else {
                F.side_row.push_back(dem_idx[r]), F.side_val.push_back(a);
            }
        }
        F.side_start[j + 1] = (int)F.side_row.size();
        if (F.head[j] < 0 || F.tail[j] < 0) return F;
        if (P.c[j] != 0.0) {
            if (F.back != -1 || P.c[j] < 0) return F;
            F.back = j, F.cb = P.c[j];
        }
    }
    if (F.back < 0 || F.side_start[F.back + 1] != F.side_start[F.back]) return F;
    F.src = F.head[F.back], F.snk = F.tail[F.back];
    // topological order of the flow rows over the DAG arcs (Kahn)
    std::vector<int> indeg(m, 0);
    F.out_start.assign(m + 1, 0);
    for (int j = 0; j < n; ++j)
        if (j != F.back) ++F.out_start[F.tail[j] + 1], ++indeg[F.head[j]];
    for (int r = 0; r < m; ++r) F.out_start[r + 1] += F.out_start[r];
    F.out_arc.resize(n - 1);
    {
        std::vector<int> fill(F.out_start.begin(), F.out_start.end() - 1);
        for (int j = 0; j < n; ++j)
            if (j != F.back) F.out_arc[fill[F.tail[j]]++] = j;
    }
    std::vector<int> q;
    for (int r = 0; r < m; ++r)
        if (flow[r] && indeg[r] == 0) q.push_back(r);
    for (size_t h = 0; h < q.size(); ++h) {
        const int u = q[h];
        for (int k = F.out_start[u]; k < F.out_start[u + 1]; ++k)
            if (--indeg[F.head[F.out_arc[k]]] == 0) q.push_back(F.head[F.out_arc[k]]);
    }
    if ((int)q.size() != F.nflow) return F;   // a cycle without the back arc
    F.order = std::move(q);
    F.ok = true;
    return F;
}

class ArcFlowSolver {
public:
    using Path = std::vector<int>;   // DAG arcs, source to sink
    struct Solution {
        bool ok = false;
        std::vector<Path> paths;   // one per bin
        double bins = 0.0;
    };


    ArcFlowSolver(const MipModel& P, const ArcFlow& F, const double* ub) : P_(P), F_(F), ub_(ub, ub + P.n) {
        node_val_.resize(P.m), node_arc_.resize(P.m);
    }

    // The longest source -> sink path with arc weights g_j = sum a_rj w_r over
    // the rows k with active[k] (all when empty), saturated arcs (use_j + 1 >
    // ub_j) excluded; V(u) is left in node_val_ (backward: the best value
    // from u to the sink). Returns the path's value (-inf: no path).
    double longest(const std::vector<double>& w, const std::vector<double>* use, const std::vector<char>* active) {
        const int m = P_.m;
        for (int u : F_.order) node_val_[u] = -INFINITY, node_arc_[u] = -1;
        node_val_[F_.snk] = 0.0;
        for (int t = (int)F_.order.size() - 1; t >= 0; --t) {
            const int u = F_.order[t];
            double best = node_val_[u];
            int barc = node_arc_[u];
            for (int k = F_.out_start[u]; k < F_.out_start[u + 1]; ++k) {
                const int j = F_.out_arc[k];
                const double vh = node_val_[F_.head[j]];
                if (vh == -INFINITY || (use && (*use)[j] + 1.0 > ub_[j] + 1e-9)) continue;
                double g = 0.0;
                for (int e = F_.side_start[j]; e < F_.side_start[j + 1]; ++e) {
                    const int r = F_.side_row[e];
                    if (!active || (*active)[r]) g += F_.side_val[e] * w[r];
                }
                if (g + vh > best) best = g + vh, barc = j;
            }
            node_val_[u] = best, node_arc_[u] = barc;
        }
        (void)m;
        return node_val_[F_.src];
    }
    Path trace() const {
        Path p;
        for (int u = F_.src; u != F_.snk;) {
            const int j = node_arc_[u];
            if (j < 0) return {};
            p.push_back(j), u = F_.head[j];
        }
        return p;
    }

    // The column-generation bound; patterns_ and lambda_ hold the last
    // master's columns and values, duals_ its duals. Returns the best
    // Farley bound found (c'x units, without the model offset).
    double bound(double seconds, int max_iter = 5000) {
        const int K = (int)F_.dem.size();
        std::vector<double> lo(F_.dem), hi(K, INFINITY);
        S_ = std::make_unique<fedlp::Solver>(fedlp::Solver::ranged(lo, hi));
        // initial patterns: the completion with unit weights covers every
        // row (when the arcs allow at all)
        std::vector<double> ones(K, 1.0);
        Solution s0 = complete({}, ones);
        if (!s0.ok) return -INFINITY;
        for (auto& p : s0.paths) add_pattern(p);
        best_heur_ = s0;
        double lb = -INFINITY;
        cg(seconds, max_iter, nullptr, &lb);
        return lb;
    }

    // column generation on the current master: pricing over the arcs not
    // saturated by use (when given); lb (when given) gets Farley's bound.
    // Returns false when the master is not optimal.
    bool cg(double seconds, int max_iter, const std::vector<double>* use, double* lb) {
        const auto t0 = std::chrono::steady_clock::now();
        auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
        const int K = (int)F_.dem.size();
        std::vector<double> w(K);
        bool ok = false;
        for (int it = 0; it < max_iter; ++it) {
            const fedlp::Status st = S_->solve();
            ++iters_;
            if (st != fedlp::Status::Optimal) break;
            ok = true;
            duals_ = S_->duals();
            double dsum = 0.0;
            for (int k = 0; k < K; ++k) w[k] = std::max(0.0, duals_[k]), dsum += w[k] * F_.dem[k];
            const double V = longest(w, use, nullptr);
            master_obj_ = S_->objective();
            if (!std::isfinite(V)) break;
            if (lb) *lb = std::max(*lb, F_.cb * dsum / std::max(F_.cb, V));
            if (V <= F_.cb * (1.0 + 1e-9)) {
                converged_ = true;
                break;
            }
            // integral objective: done once the master rounds to the bound
            if (lb && std::ceil(master_obj_ / F_.cb - 1e-6) <= std::ceil(*lb / F_.cb - 1e-6)) {
                converged_ = true;
                break;
            }
            Path p = trace();
            if (p.empty() || elapsed() > seconds) break;
            add_pattern(p);
        }
        lambda_.assign(patterns_.size(), 0.0);
        for (size_t i = 0; i < patterns_.size(); ++i) lambda_[i] = S_->value((int)i);
        return ok;
    }

    // Sequential rounding (diving) on the master: the patterns at >= 1 above
    // their fixed count are fixed at their floor, else the most fractional
    // one rounds up, and column generation continues; stops when the master
    // is integral or cannot beat best_bins. Returns the bins of the solution
    // found (inf: none); its point is left in dive_sol_.
    Solution dive(double seconds, double best_bins, unsigned seed = 0) {
        unsigned rs = seed * 2654435761u + 12345u;
        auto rnd = [&] { rs = rs * 1664525u + 1013904223u; return (rs >> 8) * (1.0 / 16777216.0); };
        const auto t0 = std::chrono::steady_clock::now();
        auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
        Solution out;
        if (!S_) return out;
        std::vector<double> fix(patterns_.size(), 0.0), use(P_.n, 0.0);
        auto fits = [&](int i, double k) {
            for (int j : patterns_[i])
                if (use[j] + k > ub_[j] + 1e-9) return false;
            return true;
        };
        auto set_fix = [&](int i, double v) {
            const double k = v - fix[i];
            for (int j : patterns_[i]) use[j] += k;
            fix[i] = v;
            S_->set_bounds(i, v, INFINITY);
        };
        for (int step = 0; step < 100000 && elapsed() < seconds; ++step) {
            if (!cg(seconds - elapsed(), 1000, &use, nullptr)) break;
            ++dive_steps_;
            if (std::ceil(master_obj_ / F_.cb - 1e-6) >= best_bins) break;
            fix.resize(patterns_.size(), 0.0);
            bool integral = true;
            for (size_t i = 0; i < patterns_.size(); ++i)
                if (std::fabs(lambda_[i] - std::round(lambda_[i])) > 1e-6) integral = false;
            if (integral) {
                // the master's point: every pattern at its value, if the arcs allow
                std::vector<double> u2(P_.n, 0.0);
                for (size_t i = 0; i < patterns_.size(); ++i) {
                    const double k = std::round(lambda_[i]);
                    for (double c = 0; c < k; ++c) out.paths.push_back(patterns_[i]);
                    for (int j : patterns_[i]) u2[j] += k;
                }
                bool ok = true;
                for (int j = 0; j < P_.n; ++j) ok &= u2[j] <= ub_[j] + 1e-9;
                if (ok) out.ok = true, out.bins = (double)out.paths.size();
                else out.paths.clear();
                break;
            }
            bool moved = false;
            for (size_t i = 0; i < patterns_.size(); ++i) {
                const double k = std::floor(lambda_[i] + 1e-6);
                if (k >= fix[i] + 1.0 && fits((int)i, k - fix[i])) set_fix((int)i, k), moved = true;
            }
            if (!moved) {
                int bi = -1;
                double bf = 1e-6;
                for (size_t i = 0; i < patterns_.size(); ++i) {
                    double f = lambda_[i] - std::floor(lambda_[i] + 1e-6);
                    if (f <= 1e-6) continue;
                    if (seed) f *= 0.5 + rnd();
                    if (f > bf && lambda_[i] > fix[i] && fits((int)i, std::ceil(lambda_[i]) - fix[i]))
                        bf = f, bi = (int)i;
                }
                if (bi < 0) break;
                set_fix(bi, std::ceil(lambda_[bi]));
            }
        }
        // the master as left: rounded (floor + residual + completion)
        if (!out.ok && !patterns_.empty()) out = round(patterns_, lambda_, duals_);
        // leave the master unfixed
        for (size_t i = 0; i < fix.size(); ++i)
            if (fix[i] > 0) S_->set_bounds((int)i, 0.0, INFINITY);
        return out;
    }
    int dive_steps() const { return dive_steps_; }

    // floor + residual rounding of (patterns, lambda), then completion with weights w
    Solution round(const std::vector<Path>& pats, const std::vector<double>& lam, const std::vector<double>& w) {
        const int K = (int)F_.dem.size();
        std::vector<double> use(P_.n, 0.0), resid(F_.dem);
        Solution S;
        auto fits = [&](const Path& p, double k, bool exact) {
            std::vector<std::pair<int, double>> need;
            for (int j : p) {
                if (use[j] + k > ub_[j] + 1e-9) return false;
                for (int e = F_.side_start[j]; e < F_.side_start[j + 1]; ++e) need.push_back({F_.side_row[e], F_.side_val[e]});
            }
            if (!exact) return true;
            std::sort(need.begin(), need.end());
            for (size_t a = 0; a < need.size();) {
                size_t b = a;
                double s = 0.0;
                while (b < need.size() && need[b].first == need[a].first) s += need[b++].second;
                if (resid[need[a].first] < k * s - 1e-9) return false;
                a = b;
            }
            return !need.empty();
        };
        auto take = [&](const Path& p, double k) {
            for (int j : p) {
                use[j] += k;
                for (int e = F_.side_start[j]; e < F_.side_start[j + 1]; ++e) resid[F_.side_row[e]] -= k * F_.side_val[e];
            }
            for (double c = 0; c < k; ++c) S.paths.push_back(p);
        };
        std::vector<std::pair<double, int>> frac;
        for (size_t i = 0; i < pats.size(); ++i) {
            double k = std::floor(lam[i] + 1e-9);
            while (k > 0 && !fits(pats[i], k, false)) k -= 1.0;   // an arc bound the master ignores
            if (k > 0) take(pats[i], k);
            const double f = lam[i] - std::floor(lam[i] + 1e-9);
            if (f > 1e-6) frac.push_back({-f, (int)i});
        }
        std::sort(frac.begin(), frac.end());
        for (auto [f, i] : frac)
            if (fits(pats[i], 1.0, true)) take(pats[i], 1.0);
        Solution rest = complete_from(use, resid, w);
        if (!rest.ok) return S;
        for (auto& p : rest.paths) S.paths.push_back(std::move(p));
        S.ok = true;
        S.bins = (double)S.paths.size();
        (void)K;
        return S;
    }

    // completion from nothing
    Solution complete(const std::vector<Path>&, const std::vector<double>& w) {
        std::vector<double> use(P_.n, 0.0), resid(F_.dem);
        Solution S = complete_from(use, resid, w);
        S.bins = (double)S.paths.size();
        return S;
    }

    // one bin at a time until resid <= 0: backward DP values over the rows
    // still uncovered, then a forward walk counting each row's demand exactly
    Solution complete_from(std::vector<double>& use, std::vector<double>& resid, const std::vector<double>& w0) {
        const int K = (int)F_.dem.size();
        Solution S;
        std::vector<double> w(K);
        for (int k = 0; k < K; ++k) w[k] = std::max(w0[k], 1e-6);
        std::vector<char> active(K);
        std::vector<double> used(K, 0.0);
        std::vector<int> touched;
        const int max_bins = 1 << 22;
        for (int bins = 0; bins < max_bins; ++bins) {
            bool any = false;
            for (int k = 0; k < K; ++k) active[k] = resid[k] > 1e-9, any |= active[k];
            if (!any) {
                S.ok = true;
                return S;
            }
            const double V = longest(w, &use, &active);
            if (!(V > 0)) return S;   // the uncovered rows cannot be covered
            Path p;
            for (int u = F_.src; u != F_.snk;) {
                double best = -INFINITY;
                int bj = -1;
                for (int k = F_.out_start[u]; k < F_.out_start[u + 1]; ++k) {
                    const int j = F_.out_arc[k];
                    const double vh = node_val_[F_.head[j]];
                    if (vh == -INFINITY || use[j] + 1.0 > ub_[j] + 1e-9) continue;
                    double g = 0.0;
                    for (int e = F_.side_start[j]; e < F_.side_start[j + 1]; ++e) {
                        const int r = F_.side_row[e];
                        if (resid[r] - used[r] > 1e-9) g += F_.side_val[e] * w[r];
                    }
                    if (g + vh > best + 1e-12) best = g + vh, bj = j;
                }
                if (bj < 0) return S;
                p.push_back(bj);
                for (int e = F_.side_start[bj]; e < F_.side_start[bj + 1]; ++e) {
                    const int r = F_.side_row[e];
                    if (used[r] == 0.0) touched.push_back(r);
                    used[r] += F_.side_val[e];
                }
                u = F_.head[bj];
            }
            for (int r : touched) used[r] = 0.0;
            touched.clear();
            for (int j : p) {
                use[j] += 1.0;
                for (int e = F_.side_start[j]; e < F_.side_start[j + 1]; ++e) resid[F_.side_row[e]] -= F_.side_val[e];
            }
            S.paths.push_back(std::move(p));
        }
        return S;
    }

    // a circulation point x (an LP solution) decomposed into weighted paths,
    // following the largest remaining flow
    void decompose(const double* x, std::vector<Path>& pats, std::vector<double>& lam) const {
        std::vector<double> res(x, x + P_.n);
        pats.clear(), lam.clear();
        for (int guard = 0; res[F_.back] > 1e-9 && guard < 100000; ++guard) {
            Path p;
            double f = res[F_.back];
            int u = F_.src;
            while (u != F_.snk) {
                int bj = -1;
                double bv = 1e-9;
                for (int k = F_.out_start[u]; k < F_.out_start[u + 1]; ++k) {
                    const int j = F_.out_arc[k];
                    if (res[j] > bv) bv = res[j], bj = j;
                }
                if (bj < 0) break;
                p.push_back(bj), f = std::min(f, bv), u = F_.head[bj];
            }
            if (u != F_.snk) break;
            for (int j : p) res[j] -= f;
            res[F_.back] -= f;
            pats.push_back(std::move(p)), lam.push_back(f);
        }
    }

    // the model point of a solution: arc multiplicities and the back arc
    std::vector<double> point(const Solution& s) const {
        std::vector<double> x(P_.n, 0.0);
        for (const Path& p : s.paths)
            for (int j : p) x[j] += 1.0;
        x[F_.back] = (double)s.paths.size();
        return x;
    }

    const std::vector<Path>& patterns() const { return patterns_; }
    const std::vector<double>& lambda() const { return lambda_; }
    const std::vector<double>& duals() const { return duals_; }
    const Solution& first_heuristic() const { return best_heur_; }
    int iterations() const { return iters_; }
    bool converged() const { return converged_; }
    double master_objective() const { return master_obj_; }

private:
    void add_pattern(const Path& p) {
        std::vector<int> idx;
        std::vector<double> val;
        for (int j : p)
            for (int e = F_.side_start[j]; e < F_.side_start[j + 1]; ++e) {
                const int r = F_.side_row[e];
                auto it = std::find(idx.begin(), idx.end(), r);
                if (it == idx.end()) idx.push_back(r), val.push_back(F_.side_val[e]);
                else val[it - idx.begin()] += F_.side_val[e];
            }
        // rows ascending
        std::vector<int> ord(idx.size());
        for (size_t i = 0; i < ord.size(); ++i) ord[i] = (int)i;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return idx[a] < idx[b]; });
        std::vector<int> si;
        std::vector<double> sv;
        for (int o : ord) si.push_back(idx[o]), sv.push_back(val[o]);
        const int start[2] = {0, (int)si.size()};
        const double c = F_.cb, l = 0.0, u = INFINITY;
        S_->add_columns(1, &c, &l, &u, start, si.data(), sv.data());
        patterns_.push_back(p);
    }

    const MipModel& P_;
    const ArcFlow& F_;
    std::vector<double> ub_;
    std::vector<double> node_val_;
    std::vector<int> node_arc_;
    std::vector<Path> patterns_;
    std::vector<double> lambda_, duals_;
    Solution best_heur_;
    std::unique_ptr<fedlp::Solver> S_;
    int iters_ = 0, dive_steps_ = 0;
    bool converged_ = false;
    double master_obj_ = INFINITY;
};

}  // namespace fedmip
