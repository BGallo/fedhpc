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

    // Probe binary j over [lb, ub] (the root domain; prop is reset to it by
    // the caller and left there). Returns -1 when both sides are empty (the
    // domain is infeasible), 0/1 when only x_j = 0 / 1 survives (the caller
    // fixes it), 2 when both survive.
    int probe(Propagator& prop, int j, const double* lb, const double* ub, const std::vector<char>& binary,
              CliqueTable* cliques, int max_rounds = 1000) {
        probed_[j] = 1;
        ++probes_;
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

private:
    int n_;
    std::vector<char> probed_;
    std::vector<std::vector<Impl>> imp_;   // per literal "x_j = v" at 2 j + v
    long long probes_ = 0, nimpl_ = 0, work_ = 0;
};

}  // namespace fedmip
