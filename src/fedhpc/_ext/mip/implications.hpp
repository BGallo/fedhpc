// Probing implications and implied-bound cuts, as HiGHS's
// HighsImplications (runProbing, separateImpliedBounds; HiGHS, MIT licence).
//
// A binary x_j is probed lazily, the first time it is fractional in a root
// cut round: x_j = 0 and x_j = 1 are each propagated over the root domain,
// and every column whose bounds tighten records an implication
// (x_j = v) => l'_k <= x_k <= u'_k, for continuous and integer columns
// alike. A side that propagates to an empty domain fixes x_j to the other
// (both: the root is infeasible). Implications on binaries are 2-cliques
// and go to the clique table too.
//
// Implied-bound cuts (HiGHS's separateImpliedBounds) for a fractional binary
// x_j and an implication on x_k with global bounds [L, U]:
//     v = 1, u' < U:  x_k <= U + (u' - U) x_j        v = 1, l' > L:  x_k >= L + (l' - L) x_j
//     v = 0, u' < U:  x_k <= u' + (U - u') x_j       v = 0, l' > L:  x_k >= l' + (L - l') x_j
// each added when violated at x. Cuts are a'x >= rhs (fedmip's form).
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

#include "cliques.hpp"
#include "cuts.hpp"
#include "propagate.hpp"

namespace fedmip {

class Implications {
public:
    struct Impl {
        int col;
        double lb, ub;
    };
    explicit Implications(int n = 0) : n_(n), probed_(n, 0), imp_(2 * (size_t)n) {}

    bool probed(int j) const { return probed_[j] != 0; }
    long long probes() const { return probes_; }
    long long implications() const { return nimpl_; }
    long long substitutions() const { return nsubst_; }

    // Probe binary j over [lb, ub] (the root domain; prop is reset to it by
    // the caller and left there). Returns -1 when both sides are empty (the
    // domain is infeasible), 0/1 when only x_j = 0 / 1 survives (the caller
    // fixes it), 2 when both survive.
    // tight, when given, receives (k, l, u): the bounds column k has whichever
    // side x_j takes (the union of the two sides' domains), where tighter
    // than [lb, ub] (HiGHS's runProbing: a column forced either way is fixed)
    int probe(Propagator& prop, int j, const double* lb, const double* ub, const std::vector<char>& binary,
              CliqueTable* cliques, int max_rounds = 1000, std::vector<Impl>* tight = nullptr) {
        probed_[j] = 1;
        ++probes_;
        imp_[2 * (size_t)j].clear(), imp_[2 * (size_t)j + 1].clear();   // (a re-probe replaces them)
        bool ok[2];
        for (int v = 0; v < 2; ++v) {
            const size_t lev = prop.level();
            const double val = v;
            ok[v] = prop.change(&j, &val, &val, 1, max_rounds);
            work_ += prop.work();
            if (ok[v]) {
                auto& out = imp_[2 * (size_t)j + v];
                const int lit_j = 2 * j + (v == 0);   // the literal "x_j = v"
                for (int k : prop.changed_since(lev)) {
                    if (k == j) continue;
                    const double l = prop.lb()[k], u = prop.ub()[k];
                    if (l <= lb[k] && u >= ub[k]) continue;
                    out.push_back({k, std::max(l, lb[k]), std::min(u, ub[k])});
                    ++nimpl_;
                    if (cliques && binary[k] && l == u)   // x_j = v forces x_k = l: a 2-clique
                        cliques->add({lit_j, 2 * k + (l == 1.0)});
                }
            }
            prop.undo(lev);
        }
        if (ok[0] && ok[1] && tight) {
            const auto& d = imp_[2 * (size_t)j], &u = imp_[2 * (size_t)j + 1];
            if (!d.empty() && !u.empty()) {
                if (mark_.size() < (size_t)n_) mark_.assign(n_, -1);
                for (size_t t = 0; t < d.size(); ++t) mark_[d[t].col] = (int)t;
                for (const Impl& b : u) {
                    const int t = mark_[b.col];
                    if (t < 0) continue;
                    const Impl& a = d[t];
                    if (a.lb == a.ub && b.lb == b.ub && a.lb != b.lb) ++nsubst_;
                    const double l = std::min(a.lb, b.lb), h = std::max(a.ub, b.ub);
                    if (l > lb[b.col] + 1e-9 || h < ub[b.col] - 1e-9) tight->push_back({b.col, l, h});
                }
                for (const Impl& a : d) mark_[a.col] = -1;
            }
        }
        if (!ok[0] && !ok[1]) return -1;
        if (!ok[0]) return 1;
        if (!ok[1]) return 0;
        return 2;
    }

    // implied-bound cuts at x for the fractional binaries in frac (global bounds lb, ub)
    std::vector<Cut> separate(const double* x, const std::vector<int>& frac, const double* lb, const double* ub,
                              const CutParams& par, double feastol = 1e-6) const {
        std::vector<Cut> out;
        auto add = [&](int k, double ck, int j, double cj, double rhs) {
            // ck x_k + cj x_j >= rhs
            if (ck * x[k] + cj * x[j] >= rhs - feastol) return;
            Cut c;
            c.origin = "implbound";
            if (finish_cut(lb, ub, {k, j}, {ck, cj}, rhs, par, c)) out.push_back(std::move(c));
        };
        for (int j : frac) {
            if (!probed_[j] || lb[j] != 0.0 || ub[j] != 1.0) continue;
            for (int v = 0; v < 2; ++v)
                for (const Impl& im : imp_[2 * (size_t)j + v]) {
                    const int k = im.col;
                    const double L = lb[k], U = ub[k];
                    if (k == j || L == U) continue;
                    if (std::isfinite(U) && im.ub < U - feastol) {
                        // v = 1: x_k <= U + (u' - U) x_j;  v = 0: x_k <= u' + (U - u') x_j
                        if (v == 1) add(k, -1.0, j, im.ub - U, -U);
                        else add(k, -1.0, j, U - im.ub, -im.ub);
                    }
                    if (std::isfinite(L) && im.lb > L + feastol) {
                        // v = 1: x_k >= L + (l' - L) x_j;  v = 0: x_k >= l' + (L - l') x_j
                        if (v == 1) add(k, 1.0, j, -(im.lb - L), L);
                        else add(k, 1.0, j, -(L - im.lb), im.lb);
                    }
                }
        }
        return out;
    }
    long long work() const { return work_; }
    // every binary may be probed again (under a better cutoff), the work count restarted
    void reprobe_all() { std::fill(probed_.begin(), probed_.end(), 0), work_ = 0; }

private:
    int n_;
    std::vector<char> probed_;
    std::vector<std::vector<Impl>> imp_;   // per literal "x_j = v" at 2 j + v
    std::vector<int> mark_;                // scratch: column -> position in a side's list
    long long probes_ = 0, nimpl_ = 0, work_ = 0, nsubst_ = 0;
};

}  // namespace fedmip
