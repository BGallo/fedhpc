// fedmip: cut generation on aggregated rows, as HiGHS does it.
//
// A port of HiGHS's HighsTransformedLp, HighsCutGeneration and
// HighsPathSeparator (HiGHS, MIT licence, Copyright (c) the HiGHS authors;
// https://github.com/ERGO-Code/HiGHS), adapted to fedmip's data:
//
// - The space is the n structural columns and one slack per model row,
//   s_r = a_r x with bounds [row_lo or the minimum activity, row_hi or the
//   maximum one], integral when the row is (integer columns, integral
//   coefficients). Aggregating row r with weight w adds w a_r - w e_{n+r}
//   (right-hand side 0).
// - transform(): every column is shifted to a simple bound, complemented to
//   its upper one, or, for continuous columns, substituted by a variable
//   bound x <= d y + e / x >= d y + e (fedmip's VarBounds) when that bound
//   is closer at the LP point; continuous columns whose coefficient lets
//   their bound relax them are relaxed away. untransform() undoes it and
//   replaces slacks by their rows.
// - generate(): the base inequality sum a_j x_j <= b over nonnegative
//   (transformed) columns is preprocessed (scaling, relaxing small or
//   positive continuous terms, a length cap), then a cover is chosen and
//   lifted (knapsack cover, mixed-binary cover, mixed-integer cover, by the
//   base row's columns), and a c-MIR is tried with several scales and
//   complementations; the more efficacious cut is kept, postprocessed to
//   integral coefficients where the support allows, and returned in model
//   space when it cuts off the LP point.
// - path_cuts(): from every model row tight at the LP point, up to 6 rows
//   aggregated along continuous columns (the one farthest from its bounds
//   is cancelled with a row it appears in with the opposite sign), a cut
//   tried at every step in both directions (HighsPathSeparator, without the
//   path-mixing cuts).
//
// HiGHS's double-double accumulations (HighsCDouble) are long double here.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "cuts.hpp"
#include "model.hpp"
#include "work.hpp"

namespace fedmip {

namespace cg {

constexpr double kFeasTol = 1e-6;   // HiGHS mip_feasibility_tolerance
constexpr double kEps = 1e-9;       // HiGHS small_matrix_value
constexpr double kTiny = 1e-14;
constexpr double kInvMacheps = 1.0 / std::numeric_limits<double>::epsilon();

inline bool term_is_zero(double v, double lb, double ub) {
    const double a = std::fabs(v);
    if (a <= std::numeric_limits<double>::min()) return true;
    return a <= kEps && a * std::max(std::fabs(lb), std::fabs(ub)) <= kEps;
}

inline int64_t gcd64(int64_t a, int64_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    if (a == 0) return b;
    if (b == 0) return a;
    while (b != 0) {
        const int64_t h = a % b;
        a = b, b = h;
    }
    return a;
}

// HighsIntegers::denominator: a rational approximation's denominator
inline int64_t denominator(double x, double eps, int64_t maxdenom) {
    int64_t ai = (int64_t)x;
    int64_t mm[] = {ai, 1, 1, 0};
    long double xi = x;
    long double fraction = xi - (long double)ai;
    while (fraction > eps) {
        xi = 1.0L / fraction;
        if ((double)xi > (double)(int64_t{1} << 53)) break;
        ai = (int64_t)(double)xi;
        int64_t t = mm[2] * ai + mm[3];
        if (t > maxdenom) break;
        mm[3] = mm[2], mm[2] = t;
        t = mm[0] * ai + mm[1];
        mm[1] = mm[0], mm[0] = t;
        fraction = xi - (long double)ai;
    }
    ai = (maxdenom - mm[3]) / mm[2];
    mm[1] += mm[0] * ai, mm[3] += mm[2] * ai;
    const double x0 = (double)mm[0] / (double)mm[2], x1 = (double)mm[1] / (double)mm[3];
    x = std::fabs(x);
    return std::fabs(x - x0) < std::fabs(x - x1) ? mm[2] : mm[3];
}

// HighsIntegers::integralScale: a scale making every value integral (0: none)
inline double integral_scale(const double* vals, int nv, double deltadown, double deltaup) {
    if (nv == 0) return 0.0;
    auto mm = std::minmax_element(vals, vals + nv, [](double a, double b) { return std::fabs(a) < std::fabs(b); });
    const double minval = *mm.first, maxval = *mm.second;
    int expshift = 0;
    if (minval < -deltadown || minval > deltaup) std::frexp(minval, &expshift);
    expshift = std::max(-expshift, 0) + 3;
    int expmax;
    std::frexp(maxval, &expmax);
    expmax = std::min(expmax, 32);
    if (expmax + expshift > 32) expshift = 32 - expmax;
    uint64_t denom = uint64_t{75} << expshift;
    int64_t startdenom = (int64_t)denom;
    long double val = (long double)startdenom * vals[0];
    long double downval = std::floor(val + deltaup);
    long double fraction = val - downval;
    if (fraction > deltadown) {
        denom *= (uint64_t)denominator((double)fraction, deltaup, 1000);
        val = (long double)denom * vals[0];
        downval = std::floor(val + deltaup);
        fraction = val - downval;
        if (fraction > deltadown) return 0.0;
    }
    uint64_t currgcd = (uint64_t)std::fabs((double)downval);
    for (int i = 1; i < nv; ++i) {
        val = (long double)denom * vals[i];
        downval = std::floor(val + deltaup);
        fraction = val - downval;
        if (fraction > deltadown) {
            val = (long double)startdenom * vals[i];
            fraction = val - std::floor(val);
            denom *= (uint64_t)denominator((double)fraction, deltaup, 1000);
            val = (long double)denom * vals[i];
            downval = std::floor(val + deltaup);
            fraction = val - downval;
            if (fraction > deltadown) return 0.0;
        }
        if (currgcd != 1) {
            currgcd = (uint64_t)gcd64((int64_t)currgcd, (int64_t)(double)downval);
            if (denom > std::numeric_limits<unsigned int>::max()) {
                denom /= currgcd;
                if (startdenom != 1) startdenom /= gcd64((int64_t)currgcd, startdenom);
                currgcd = 1;
            }
        }
    }
    if (currgcd == 0) return 0.0;
    return (double)denom / (double)currgcd;
}

// a sparse accumulator over [0, dim)
class VecSum {
public:
    void dim(int d) { val_.assign(d, 0.0), seen_.assign(d, 0), nz_.clear(); }
    void add(int i, double v) {
        if (!seen_[i]) seen_[i] = 1, nz_.push_back(i);
        val_[i] += v;
    }
    template <class Z>
    void cleanup(Z is_zero) {
        size_t w = 0;
        for (int i : nz_) {
            if (is_zero(i, val_[i])) {
                val_[i] = 0.0, seen_[i] = 0;
            } else {
                nz_[w++] = i;
            }
        }
        nz_.resize(w);
    }
    const std::vector<int>& nonzeros() const { return nz_; }
    double value(int i) const { return val_[i]; }
    bool empty() const { return nz_.empty(); }
    void clear() {
        for (int i : nz_) val_[i] = 0.0, seen_[i] = 0;
        nz_.clear();
    }

private:
    std::vector<double> val_;
    std::vector<char> seen_;
    std::vector<int> nz_;
};

}  // namespace cg

// The LP point, bounds and variable bounds over structurals + row slacks
// (HighsTransformedLp)
class TransformedLp {
public:
    enum Bt : char { kUnused = 0, kSimpleLb, kSimpleUb, kVlb, kVub };

    TransformedLp(const MipModel& P, const double* x, const double* lb, const double* ub, const VarBounds* vb)
        : P_(P), n_(P.n), m_(P.m), vb_(vb) {
        const int N = n_ + m_;
        lo_.assign(N, 0.0), hi_.assign(N, 0.0), sol_.assign(N, 0.0), integral_.assign(N, 0);
        lb_dist_.assign(N, 0.0), ub_dist_.assign(N, 0.0), bound_dist_.assign(N, 0.0);
        simple_lb_dist_.assign(N, 0.0), simple_ub_dist_.assign(N, 0.0);
        use_vlb_.assign(n_, 0), use_vub_.assign(n_, 0);
        bt_.assign(N, kUnused);
        vs_.dim(N);
        for (int j = 0; j < n_; ++j) lo_[j] = lb[j], hi_[j] = ub[j], sol_[j] = x[j], integral_[j] = P.integer[j];
        for (int j = 0; j < n_; ++j) {
            if (lo_[j] == hi_[j]) continue;
            simple_ub_dist_[j] = hi_[j] - x[j];
            if (simple_ub_dist_[j] <= cg::kFeasTol) simple_ub_dist_[j] = 0.0;
            simple_lb_dist_[j] = x[j] - lo_[j];
            if (simple_lb_dist_[j] <= cg::kFeasTol) simple_lb_dist_[j] = 0.0;
            double bestub = hi_[j], bestlb = lo_[j];
            if (!P.integer[j] && vb_) {
                best_vub(j, x, bestub);
                best_vlb(j, x, bestlb);
            }
            lb_dist_[j] = x[j] - bestlb;
            if (lb_dist_[j] <= cg::kFeasTol) lb_dist_[j] = 0.0;
            ub_dist_[j] = bestub - x[j];
            if (ub_dist_[j] <= cg::kFeasTol) ub_dist_[j] = 0.0;
            bound_dist_[j] = std::min(lb_dist_[j], ub_dist_[j]);
        }
        // slacks: s_r = a_r x in [row_lo | min activity, row_hi | max activity]
        for (int r = 0; r < m_; ++r) {
            const int s = n_ + r;
            double act = 0.0, mn = 0.0, mx = 0.0;
            bool intg = true;
            for (int e = P.rstart[r]; e < P.rstart[r + 1]; ++e) {
                const int j = P.col[e];
                const double a = P.val[e];
                act += a * x[j];
                mn += a > 0 ? a * lb[j] : a * ub[j];
                mx += a > 0 ? a * ub[j] : a * lb[j];
                intg = intg && P.integer[j] && a == std::nearbyint(a);
            }
            sol_[s] = act;
            lo_[s] = std::isfinite(P.row_lo[r]) ? P.row_lo[r] : mn;
            hi_[s] = std::isfinite(P.row_hi[r]) ? P.row_hi[r] : mx;
            if (!std::isfinite(lo_[s]) && std::isnan(lo_[s])) lo_[s] = -INFINITY;
            if (!std::isfinite(hi_[s]) && std::isnan(hi_[s])) hi_[s] = INFINITY;
            integral_[s] = intg;
            // an integral activity's bounds are integral: rounded in. A row
            // with integral coefficients over integers and a fractional side
            // (a cut row: neos-3004026-krka's s >= -4.571) complemented at
            // its side gave the MIR a "integer" variable taking values in
            // 0.43 + Z, and tableau cuts that cut off the optimum (the tree
            // then found the root infeasible)
            if (intg) {
                if (std::isfinite(lo_[s])) lo_[s] = std::ceil(lo_[s] - cg::kFeasTol);
                if (std::isfinite(hi_[s])) hi_[s] = std::floor(hi_[s] + cg::kFeasTol);
                if (lo_[s] > hi_[s]) integral_[s] = 0, lo_[s] = std::isfinite(P.row_lo[r]) ? P.row_lo[r] : mn, hi_[s] = std::isfinite(P.row_hi[r]) ? P.row_hi[r] : mx;
            }
            if (lo_[s] == hi_[s]) continue;
            lb_dist_[s] = act - lo_[s];
            if (lb_dist_[s] <= cg::kFeasTol) lb_dist_[s] = 0.0;
            ub_dist_[s] = hi_[s] - act;
            if (ub_dist_[s] <= cg::kFeasTol) ub_dist_[s] = 0.0;
            simple_lb_dist_[s] = lb_dist_[s], simple_ub_dist_[s] = ub_dist_[s];
            bound_dist_[s] = std::min(lb_dist_[s], ub_dist_[s]);
        }
    }

    int n() const { return n_; }
    int m() const { return m_; }
    double lb(int c) const { return lo_[c]; }
    double ub(int c) const { return hi_[c]; }
    double sol(int c) const { return sol_[c]; }
    bool integral(int c) const { return integral_[c]; }
    double bound_dist(int c) const { return bound_dist_[c]; }
    const MipModel& model() const { return P_; }

    // HighsTransformedLp::transform (preferVbds = enforceSameBds = false)
    bool transform(std::vector<double>& vals, std::vector<double>& upper, std::vector<double>& solval,
                   std::vector<int>& inds, double& rhs, bool& ints_positive) {
        long double trhs = rhs;
        int nnz = (int)inds.size();
        auto remove = [&](int p) {
            --nnz;
            inds[p] = inds[nnz], vals[p] = vals[nnz];
        };
        int i = 0;
        while (i < nnz) {
            const int c = inds[i];
            const double l = lo_[c], u = hi_[c];
            if (u - l < cg::kEps) {
                trhs -= std::min(l, u) * vals[i];
                remove(i);
                continue;
            }
            if (!std::isfinite(l) && !std::isfinite(u)) {
                vs_.clear();
                return false;
            }
            const char old = bt_[c];
            if (integral_[c]) {
                if (simple_lb_dist_[c] < simple_ub_dist_[c] - cg::kFeasTol) bt_[c] = kSimpleLb;
                else if (simple_ub_dist_[c] < simple_lb_dist_[c] - cg::kFeasTol) bt_[c] = kSimpleUb;
                else if (vals[i] > 0) bt_[c] = kSimpleLb;
                else bt_[c] = kSimpleUb;
                ++i;
                continue;
            }
            const bool hvlb = c < n_ && use_vlb_[c], hvub = c < n_ && use_vub_[c];
            if (lb_dist_[c] < ub_dist_[c] - cg::kFeasTol) {
                if (!hvlb) bt_[c] = kSimpleLb;
                else if (vals[i] > 0 || simple_lb_dist_[c] > lb_dist_[c] + cg::kFeasTol) bt_[c] = kVlb;
                else bt_[c] = kSimpleLb;
            } else if (ub_dist_[c] < lb_dist_[c] - cg::kFeasTol) {
                if (!hvub) bt_[c] = kSimpleUb;
                else if (vals[i] < 0 || simple_ub_dist_[c] > ub_dist_[c] + cg::kFeasTol) bt_[c] = kVub;
                else bt_[c] = kSimpleUb;
            } else if (vals[i] > 0) {
                bt_[c] = hvlb ? kVlb : kSimpleLb;
            } else {
                bt_[c] = hvub ? kVub : kSimpleUb;
            }
            if ((bt_[c] == kSimpleLb && !std::isfinite(l)) || (bt_[c] == kSimpleUb && !std::isfinite(u))) {
                // the side the rule picked is infinite: the other one
                bt_[c] = std::isfinite(l) ? kSimpleLb : kSimpleUb;
            }
            switch (bt_[c]) {
                case kSimpleLb:
                    if (vals[i] > 0) {
                        trhs -= l * vals[i];
                        bt_[c] = old;
                        remove(i);
                        continue;
                    }
                    break;
                case kSimpleUb:
                    if (vals[i] < 0) {
                        trhs -= u * vals[i];
                        bt_[c] = old;
                        remove(i);
                        continue;
                    }
                    break;
                case kVlb:
                    trhs -= vb_->vlb_e[c] * vals[i];
                    vs_.add(vb_->vlb_k[c], vals[i] * vb_->vlb_d[c]);
                    if (vals[i] > 0) {
                        bt_[c] = old;
                        remove(i);
                        continue;
                    }
                    break;
                case kVub:
                    trhs -= vb_->vub_e[c] * vals[i];
                    vs_.add(vb_->vub_k[c], vals[i] * vb_->vub_d[c]);
                    vals[i] = -vals[i];
                    if (vals[i] > 0) {
                        bt_[c] = old;
                        remove(i);
                        continue;
                    }
                    break;
                default:
                    vs_.clear();
                    return false;
            }
            ++i;
        }
        inds.resize(nnz), vals.resize(nnz);
        if (!vs_.empty()) {
            for (int k = 0; k < nnz; ++k)
                if (vals[k] != 0.0) vs_.add(inds[k], vals[k]);
            vs_.cleanup([&](int c, double v) { return cg::term_is_zero(v, lo_[c], hi_[c]); });
            inds = vs_.nonzeros();
            nnz = (int)inds.size();
            vals.resize(nnz);
            for (int k = 0; k < nnz; ++k) vals[k] = vs_.value(inds[k]);
            vs_.clear();
        }
        for (int k = 0; k < nnz; ++k) {
            const int c = inds[k];
            if (!integral_[c] && bt_[c] != kUnused) continue;
            if (bt_[c] == kVlb || bt_[c] == kVub) continue;
            const double l = lo_[c], u = hi_[c];
            if (ints_positive) {
                bt_[c] = ((std::isfinite(l) && vals[k] > 0) || !std::isfinite(u)) ? kSimpleLb : kSimpleUb;
            } else {
                bt_[c] = lb_dist_[c] < ub_dist_[c] ? kSimpleLb : kSimpleUb;
            }
            if (bt_[c] == kSimpleLb && !std::isfinite(l)) bt_[c] = kSimpleUb;
            if (bt_[c] == kSimpleUb && !std::isfinite(u)) bt_[c] = kSimpleLb;
        }
        upper.resize(nnz), solval.resize(nnz);
        for (int k = 0; k < nnz; ++k) {
            const int c = inds[k];
            const double l = lo_[c], u = hi_[c];
            upper[k] = u - l;
            switch (bt_[c]) {
                case kSimpleLb:
                    if (!std::isfinite(l)) return false;
                    trhs -= l * vals[k];
                    solval[k] = lb_dist_[c];
                    break;
                case kSimpleUb:
                    if (!std::isfinite(u)) return false;
                    trhs -= u * vals[k];
                    vals[k] = -vals[k];
                    solval[k] = ub_dist_[c];
                    break;
                case kVlb:
                    solval[k] = lb_dist_[c];
                    break;
                case kVub:
                    solval[k] = ub_dist_[c];
                    break;
                default:
                    return false;
            }
            if (integral_[c]) ints_positive = ints_positive && vals[k] > 0;
        }
        rhs = (double)trhs;
        if (nnz == 0 && rhs >= -cg::kFeasTol) return false;
        return true;
    }

    // HighsTransformedLp::untransform: back to structurals (slacks replaced
    // by their rows); false when a dropped term has an infinite bound
    bool untransform(std::vector<double>& vals, std::vector<int>& inds, double& rhs, bool integral = false) {
        long double trhs = rhs;
        const int nnz = (int)inds.size();
        for (int i = 0; i < nnz; ++i) {
            if (vals[i] == 0.0) continue;
            const int c = inds[i];
            switch (bt_[c]) {
                case kVlb:
                    trhs += vb_->vlb_e[c] * vals[i];
                    vs_.add(vb_->vlb_k[c], -vals[i] * vb_->vlb_d[c]);
                    vs_.add(c, vals[i]);
                    break;
                case kVub:
                    trhs -= vb_->vub_e[c] * vals[i];
                    vs_.add(vb_->vub_k[c], vals[i] * vb_->vub_d[c]);
                    vs_.add(c, -vals[i]);
                    break;
                case kSimpleLb:
                    if (c < n_) {
                        trhs += vals[i] * lo_[c];
                        vs_.add(c, vals[i]);
                    } else {
                        const int r = c - n_;
                        trhs += vals[i] * lo_[c];
                        for (int e = P_.rstart[r]; e < P_.rstart[r + 1]; ++e) vs_.add(P_.col[e], vals[i] * P_.val[e]);
                    }
                    break;
                case kSimpleUb:
                    if (c < n_) {
                        trhs -= vals[i] * hi_[c];
                        vs_.add(c, -vals[i]);
                    } else {
                        const int r = c - n_;
                        trhs -= vals[i] * hi_[c];
                        for (int e = P_.rstart[r]; e < P_.rstart[r + 1]; ++e) vs_.add(P_.col[e], -vals[i] * P_.val[e]);
                    }
                    break;
                default:
                    vs_.clear();
                    return false;
            }
        }
        bool abort = false;
        if (integral) {
            vs_.cleanup([](int, double v) { return std::fabs(v) < 0.5; });
            rhs = std::round((double)trhs);
        } else {
            vs_.cleanup([&](int c, double v) {
                if (cg::term_is_zero(v, lo_[c], hi_[c])) return true;
                if (std::fabs(v) <= cg::kFeasTol) {
                    if (v > 0) {
                        if (!std::isfinite(lo_[c])) abort = true;
                        else trhs -= v * lo_[c];
                    } else {
                        if (!std::isfinite(hi_[c])) abort = true;
                        else trhs -= v * hi_[c];
                    }
                    return true;
                }
                return false;
            });
            rhs = (double)trhs;
        }
        if (abort) {
            vs_.clear();
            return false;
        }
        inds = vs_.nonzeros();
        vals.resize(inds.size());
        for (size_t k = 0; k < inds.size(); ++k)
            vals[k] = integral ? std::round(vs_.value(inds[k])) : vs_.value(inds[k]);
        vs_.clear();
        return true;
    }

private:
    const MipModel& P_;
    int n_, m_;
    const VarBounds* vb_;
    std::vector<double> lo_, hi_, sol_;
    std::vector<char> integral_;
    std::vector<double> lb_dist_, ub_dist_, bound_dist_, simple_lb_dist_, simple_ub_dist_;
    std::vector<char> use_vlb_, use_vub_;
    std::vector<char> bt_;
    cg::VecSum vs_;

    // HighsImplications::getBestVub with one candidate: taken unless the
    // binary's relaxed point is nearer than the bound (kSkipBadVbds)
    void best_vub(int j, const double* x, double& bestub) {
        const int k = vb_->vub_k[j];
        if (k < 0 || lo_[k] == hi_[k]) return;
        const double d = vb_->vub_d[j], e = vb_->vub_e[j];
        const double v = x[k] * d + e;
        const double dist = std::max(0.0, v - x[j]);
        const double ydist = cg::kFeasTol + (d > 0 ? 1 - x[k] : x[k]);
        if (dist * dist > ydist * ydist * (1.0 + d * d)) return;
        use_vub_[j] = 1, bestub = v;
    }
    void best_vlb(int j, const double* x, double& bestlb) {
        const int k = vb_->vlb_k[j];
        if (k < 0 || lo_[k] == hi_[k]) return;
        const double d = vb_->vlb_d[j], e = vb_->vlb_e[j];
        const double v = x[k] * d + e;
        const double dist = std::max(0.0, x[j] - v);
        const double ydist = cg::kFeasTol + (d > 0 ? x[k] : 1 - x[k]);
        if (dist * dist > ydist * ydist * (1.0 + d * d)) return;
        use_vlb_[j] = 1, bestlb = v;
    }
};

// HighsCutGeneration: a cut from one base inequality sum vals_j x_j <= rhs
class CutGenerator {
public:
    explicit CutGenerator(TransformedLp& T) : T_(T) {}

    // base row (model space incl. slacks) -> a cut a'x <= b in structural
    // space that cuts off the LP point; false when none
    bool generate(std::vector<int> inds_, std::vector<double> vals_, double rhs_, std::vector<int>& out_inds,
                  std::vector<double>& out_vals, double& out_rhs) {
        bool ints_positive = true;
        std::vector<double> upper_v, solval_v;
        if (!T_.transform(vals_, upper_v, solval_v, inds_, rhs_, ints_positive)) return false;
        rowlen_ = (int)inds_.size();
        inds_v_ = std::move(inds_), vals_v_ = std::move(vals_);
        upper_ = std::move(upper_v), solval_ = std::move(solval_v);
        rhs_l_ = rhs_;
        compl_.clear();
        bool unbounded_ints = false, general_ints = false, continuous = false;
        if (!preprocess(unbounded_ints, general_ints, continuous)) return false;
        if (!unbounded_ints && !ints_positive) {
            compl_.resize(rowlen_, 0);   // keeps preprocessing's complementation
            for (int i = 0; i < rowlen_; ++i)
                if (vals_v_[i] <= 0 && isint_[i]) flip(i);
        }
        if (!try_generate(unbounded_ints, general_ints, continuous, 10 * cg::kFeasTol)) return false;
        remove_compl();
        compact_zeros();
        std::vector<int> ci(inds_v_.begin(), inds_v_.begin() + rowlen_);
        std::vector<double> cv(vals_v_.begin(), vals_v_.begin() + rowlen_);
        double r = (double)rhs_l_;
        if (!T_.untransform(cv, ci, r)) return false;
        if (!postprocess(ci, cv, r)) return false;
        long double viol = -r;
        for (size_t k = 0; k < ci.size(); ++k) viol += (long double)T_.sol(ci[k]) * cv[k];
        if (viol <= 10 * cg::kFeasTol) return false;
        out_inds = std::move(ci), out_vals = std::move(cv), out_rhs = r;
        return true;
    }

private:
    TransformedLp& T_;
    int rowlen_ = 0;
    std::vector<int> inds_v_;
    std::vector<double> vals_v_, upper_, solval_;
    std::vector<char> isint_, compl_;
    long double rhs_l_ = 0;
    double initial_scale_ = 1.0;
    std::vector<int> cover_;
    long double coverweight_ = 0, lambda_ = 0;
    bool integral_support_ = false, integral_coefs_ = false;
    uint64_t rng_ = 0x853c49e6748fea9bull;

    uint64_t next() {
        rng_ ^= rng_ << 13, rng_ ^= rng_ >> 7, rng_ ^= rng_ << 17;
        return rng_;
    }
    static uint64_t hash2(uint64_t a, uint64_t b) {
        uint64_t h = a * 0x9E3779B97F4A7C15ull ^ (b + 0x632BE59BD9B4E019ull + (a << 6) + (a >> 2));
        h ^= h >> 31, h *= 0xBF58476D1CE4E5B9ull, h ^= h >> 27;
        return h;
    }

    void flip(int i) {
        compl_[i] = !compl_[i];
        solval_[i] = upper_[i] - solval_[i];
        rhs_l_ -= (long double)upper_[i] * vals_v_[i];
        vals_v_[i] = -vals_v_[i];
    }
    void remove_compl() {
        if (compl_.empty()) return;
        for (int i = 0; i < rowlen_; ++i)
            if (compl_[i]) flip(i);
    }
    void compact_zeros() {
        for (int i = rowlen_ - 1; i >= 0; --i)
            if (vals_v_[i] == 0.0) {
                --rowlen_;
                inds_v_[i] = inds_v_[rowlen_], vals_v_[i] = vals_v_[rowlen_];
                upper_[i] = upper_[rowlen_], solval_[i] = solval_[rowlen_];
                if (!isint_.empty()) isint_[i] = isint_[rowlen_];
                if (!compl_.empty()) compl_[i] = compl_[rowlen_];
            }
    }
    double scale_row(double val) {
        int e = 0;
        std::frexp(val, &e);
        e = std::min(10, -e);
        rhs_l_ = std::ldexp((double)rhs_l_, e);
        for (int i = 0; i < rowlen_; ++i) vals_v_[i] = std::ldexp(vals_v_[i], e);
        return std::ldexp(1.0, e);
    }
    void update_viol_norm(int i, double aj, double& viol, double& norm) const {
        viol += aj * solval_[i];
        if (aj > 0 && solval_[i] <= cg::kFeasTol) return;
        if (aj < 0 && solval_[i] >= upper_[i] - cg::kFeasTol) return;
        norm += aj * aj;
    }

    // HighsCutGeneration::preprocessBaseInequality
    bool preprocess(bool& unbounded_ints, bool& general_ints, bool& continuous) {
        unbounded_ints = continuous = general_ints = false;
        int zeros = 0;
        double maxact = -cg::kFeasTol, maxabs = 0.0;
        for (int i = 0; i < rowlen_; ++i) maxabs = std::max(maxabs, std::fabs(vals_v_[i]));
        if (maxabs == 0.0) return false;
        initial_scale_ = scale_row(maxabs);
        isint_.assign(rowlen_, 0);
        for (int i = 0; i < rowlen_; ++i) {
            isint_[i] = T_.integral(inds_v_[i]) && std::fabs(vals_v_[i]) > 10 * cg::kFeasTol;
            if (!isint_[i]) {
                if (upper_[i] < 2 * solval_[i]) {
                    if (compl_.empty()) compl_.assign(rowlen_, 0);
                    flip(i);
                }
                if (vals_v_[i] > 0 || std::fabs(vals_v_[i]) * upper_[i] <= 10 * cg::kFeasTol) {
                    if (vals_v_[i] < 0) {
                        if (!std::isfinite(upper_[i])) return false;
                        rhs_l_ -= (long double)vals_v_[i] * upper_[i];
                    }
                    ++zeros;
                    vals_v_[i] = 0.0;
                    continue;
                }
                continuous = true;
            } else {
                if (std::isfinite(upper_[i]) && std::fabs(vals_v_[i] * upper_[i]) > cg::kInvMacheps) return false;
                if (!std::isfinite(upper_[i]) || upper_[i] >= 1e15) unbounded_ints = general_ints = true;
                else if (upper_[i] != 1.0) general_ints = true;
                if (vals_v_[i] > 0) maxact += vals_v_[i] * upper_[i];
            }
        }
        const int maxlen = 100 + (int)(0.15 * T_.n());
        if (rowlen_ - zeros > maxlen) {
            const int ncancel = rowlen_ - zeros - maxlen;
            std::vector<int> cand;
            for (int i = 0; i < rowlen_; ++i) {
                if (vals_v_[i] == 0.0) continue;
                const double slack = vals_v_[i] > 0 ? solval_[i] : upper_[i] - solval_[i];
                if (slack <= cg::kFeasTol) cand.push_back(i);
            }
            if ((int)cand.size() < ncancel) return false;
            if ((int)cand.size() > ncancel)
                std::partial_sort(cand.begin(), cand.begin() + ncancel, cand.end(),
                                  [&](int a, int b) { return std::fabs(vals_v_[a]) < std::fabs(vals_v_[b]); });
            for (int k = 0; k < ncancel; ++k) {
                const int j = cand[k];
                if (vals_v_[j] < 0) rhs_l_ -= (long double)vals_v_[j] * upper_[j];
                else maxact -= vals_v_[j] * upper_[j];
                vals_v_[j] = 0.0;
            }
            zeros += ncancel;
        }
        if (zeros) compact_zeros();
        return maxact > (double)rhs_l_;
    }

    // HighsCutGeneration::determineCover (lpSol = true)
    bool determine_cover() {
        if (rhs_l_ <= 10 * cg::kFeasTol) return false;
        cover_.clear();
        for (int j = 0; j < rowlen_; ++j)
            if (isint_[j] && solval_[j] > cg::kFeasTol) cover_.push_back(j);
        const int maxsize = (int)cover_.size();
        const uint64_t r = next();
        coverweight_ = 0;
        int size = (int)(std::partition(cover_.begin(), cover_.end(),
                                        [&](int j) { return solval_[j] >= upper_[j] - cg::kFeasTol; }) -
                         cover_.begin());
        for (int i = 0; i < size; ++i) coverweight_ += (long double)vals_v_[cover_[i]] * upper_[cover_[i]];
        std::sort(cover_.begin() + size, cover_.begin() + maxsize, [&](int a, int b) {
            if (upper_[a] < 1.5 && upper_[b] > 1.5) return true;
            if (upper_[a] > 1.5 && upper_[b] < 1.5) return false;
            const double ca = solval_[a] * vals_v_[a], cb = solval_[b] * vals_v_[b];
            if (ca > cb + cg::kFeasTol) return true;
            if (ca < cb - cg::kFeasTol) return false;
            if (std::fabs(vals_v_[a] - vals_v_[b]) <= cg::kFeasTol)
                return hash2((uint64_t)inds_v_[a], r) > hash2((uint64_t)inds_v_[b], r);
            return vals_v_[a] > vals_v_[b];
        });
        const double minlambda = std::max(10 * cg::kFeasTol, cg::kFeasTol * std::fabs((double)rhs_l_));
        for (; size != maxsize; ++size) {
            if ((double)(coverweight_ - rhs_l_) > minlambda) break;
            const int j = cover_[size];
            coverweight_ += (long double)vals_v_[j] * upper_[j];
        }
        if (size == 0) return false;
        lambda_ = coverweight_ - rhs_l_;
        if ((double)lambda_ <= minlambda) return false;
        cover_.resize(size);
        return true;
    }

    void lifted_knapsack_cover() {
        const int cs = (int)cover_.size();
        std::vector<double> S(cs);
        std::vector<signed char> flag(rowlen_, 0);
        std::sort(cover_.begin(), cover_.end(), [&](int a, int b) { return vals_v_[a] > vals_v_[b]; });
        long double abar = vals_v_[cover_[0]], sigma = lambda_;
        for (int i = 1; i < cs; ++i) {
            const long double delta = abar - vals_v_[cover_[i]];
            const long double kd = (long double)i * delta;
            if ((double)kd < (double)sigma) {
                abar = vals_v_[cover_[i]];
                sigma -= kd;
            } else {
                abar -= sigma * (1.0L / i);
                sigma = 0;
                break;
            }
        }
        if ((double)sigma > 0) abar = rhs_l_ / (long double)cs;
        const double ab = (double)abar;
        long double sum = 0;
        int cplus = 0;
        for (int i = 0; i < cs; ++i) {
            sum += std::min(ab, vals_v_[cover_[i]]);
            S[i] = (double)sum;
            if (vals_v_[cover_[i]] > ab + cg::kFeasTol) ++cplus, flag[cover_[i]] = 1;
            else flag[cover_[i]] = -1;
        }
        bool half = false;
        auto g = [&](double z) {
            const double hfrac = z / ab;
            double coef = 0.0;
            int h = (int)std::floor(hfrac + 0.5);
            if (h != 0 && std::fabs(hfrac - h) * std::max(1.0, ab) <= cg::kEps && h <= cplus - 1) half = true, coef = 0.5;
            h = std::max(h - 1, 0);
            for (; h < cs; ++h)
                if (z <= S[h] + cg::kFeasTol) break;
            return coef + h;
        };
        rhs_l_ = cs - 1;
        for (int i = 0; i < rowlen_; ++i) {
            if (vals_v_[i] == 0.0) continue;
            vals_v_[i] = flag[i] == -1 ? 1.0 : g(vals_v_[i]);
        }
        if (half) {
            rhs_l_ *= 2;
            for (int i = 0; i < rowlen_; ++i) vals_v_[i] *= 2;
        }
        integral_support_ = integral_coefs_ = true;
    }

    bool lifted_mixed_binary_cover() {
        integral_support_ = integral_coefs_ = false;
        const int cs = (int)cover_.size();
        if (cs == 0) return false;
        std::vector<double> S(cs);
        std::vector<char> flag(rowlen_, 0);
        for (int i : cover_) flag[i] = 1;
        std::sort(cover_.begin(), cover_.end(), [&](int a, int b) { return vals_v_[a] > vals_v_[b]; });
        long double sum = 0;
        int p = cs;
        for (int i = 0; i < cs; ++i) {
            if (vals_v_[cover_[i]] - lambda_ <= cg::kEps) {
                p = i;
                break;
            }
            sum += vals_v_[cover_[i]];
            S[i] = (double)sum;
        }
        if (p == 0) return false;
        const double lam = (double)lambda_;
        auto phi = [&](double a) {
            for (int i = 0; i < p; ++i) {
                if (a <= S[i] - lam) return i * lam;
                if (a <= S[i]) return (i + 1) * lam + (a - S[i]);
            }
            return p * lam + (a - S[p - 1]);
        };
        rhs_l_ = -lambda_;
        integral_support_ = true;
        for (int i = 0; i < rowlen_; ++i) {
            if (!isint_[i]) {
                if (vals_v_[i] < 0) integral_support_ = false;
                else vals_v_[i] = 0;
                continue;
            }
            if (flag[i]) {
                vals_v_[i] = std::min(vals_v_[i], lam);
                rhs_l_ += vals_v_[i];
            } else {
                vals_v_[i] = phi(vals_v_[i]);
            }
        }
        return true;
    }

    bool lifted_mixed_integer_cover() {
        integral_support_ = integral_coefs_ = false;
        int cs = (int)cover_.size();
        std::vector<char> flag(rowlen_, 0);
        for (int i : cover_) flag[i] = 1;
        std::sort(cover_.begin(), cover_.end(), [&](int a, int b) { return vals_v_[a] > vals_v_[b]; });
        std::vector<long double> a(cs), u(cs + 1), mm(cs + 1);
        long double usum = 0, msum = 0;
        for (int c = 0; c < cs; ++c) {
            const int i = cover_[c];
            u[c] = usum, mm[c] = msum, a[c] = vals_v_[i];
            usum += upper_[i], msum += (long double)upper_[i] * a[c];
        }
        u[cs] = usum, mm[cs] = msum;
        int lpos = -1, best_cplusend = -1;
        double best_lval = 0.0;
        bool best_at_upper = true;
        for (int i = 0; i < cs; ++i) {
            const int j = cover_[i];
            const double ub = upper_[j];
            const bool at_upper = solval_[j] >= ub - cg::kFeasTol;
            if (at_upper && !best_at_upper) continue;
            const double mju = ub * vals_v_[j];
            const long double mu = mju - lambda_;
            if (mu <= 10 * cg::kFeasTol) continue;
            if (std::fabs(vals_v_[j]) < 1000 * cg::kFeasTol) continue;
            const double mudival = (double)(mu / vals_v_[j]);
            if (std::fabs(mudival - std::nearbyint(mudival)) <= cg::kFeasTol) continue;
            const double eta = std::ceil(mudival);
            const long double thr = ((long double)ub - eta + 1.0) * vals_v_[j];
            const int cplusend = (int)(std::upper_bound(cover_.begin(), cover_.end(), (double)thr,
                                                        [&](double t, int ii) { return t > vals_v_[ii]; }) -
                                       cover_.begin());
            long double mcplus = mm[cplusend];
            if (i < cplusend) mcplus -= mju;
            const double jl = (double)(mcplus + eta * vals_v_[j]);
            if (jl > best_lval || (!at_upper && best_at_upper))
                lpos = i, best_cplusend = cplusend, best_lval = jl, best_at_upper = at_upper;
        }
        if (lpos == -1) return false;
        const int l = cover_[lpos];
        const long double al = vals_v_[l];
        const double upperl = upper_[l];
        const long double mlu = upperl * al;
        const long double mu = mlu - lambda_;
        a.resize(best_cplusend), cover_.resize(best_cplusend), u.resize(best_cplusend + 1), mm.resize(best_cplusend + 1);
        if (lpos < best_cplusend) {
            a.erase(a.begin() + lpos), cover_.erase(cover_.begin() + lpos);
            u.erase(u.begin() + lpos + 1), mm.erase(mm.begin() + lpos + 1);
            for (int i = lpos + 1; i < best_cplusend; ++i) u[i] -= upperl, mm[i] -= mlu;
        }
        const int cplus = (int)a.size();
        const double mudival = (double)(mu / al);
        const double eta = std::ceil(mudival);
        long double r = mu - std::floor(mudival) * al;
        if (r < 0) r = 0;
        const long double ulm = (long double)upperl - eta + 1.0;
        const long double thr = ulm * al;
        const int64_t kmin = (int64_t)std::floor(eta - upperl - 0.5);
        auto phi_l = [&](double av) -> double {
            int64_t k = std::min((int64_t)(av / (double)al), (int64_t)-1);
            for (; k >= kmin; --k) {
                if (av >= k * al + r) return (double)(av - (k + 1) * r);
                if (av >= k * al) return (double)(k * (al - r));
            }
            return (double)(kmin * (al - r));
        };
        const int64_t kmax = (int64_t)std::floor(upperl - eta + 0.5);
        auto gamma_l = [&](double z) -> double {
            for (int i = 0; i < cplus; ++i) {
                const int ui = (int)upper_[cover_[i]];
                for (int h = 0; h <= ui; ++h) {
                    const long double mih = mm[i] + h * a[i];
                    const long double uih = u[i] + h;
                    const long double mpd = mih + a[i] - thr;
                    if (z <= mpd) return (double)(uih * ulm * (al - r));
                    int64_t k = ((int64_t)(double)((z - mpd) / al)) - 1;
                    for (; k <= kmax; ++k) {
                        if (z <= mpd + k * al + r) return (double)((uih * ulm + k) * (al - r));
                        if (z <= mpd + (k + 1) * al)
                            return (double)((uih * ulm) * (al - r) + z - mih - a[i] + thr - (k + 1) * r);
                    }
                }
            }
            int64_t p = ((int64_t)(double)((z - mm[cplus]) / al)) - 1;
            for (int guard = 0; guard < 1000000; ++p, ++guard) {
                if (z <= mm[cplus] + p * al + r) return (double)((u[cplus] * ulm + p) * (al - r));
                if (z <= mm[cplus] + (p + 1) * al) return (double)((u[cplus] * ulm) * (al - r) + z - mm[cplus] - (p + 1) * r);
            }
            return NAN;
        };
        rhs_l_ = ((long double)upperl - eta) * r - lambda_;
        integral_support_ = true;
        for (int i = 0; i < rowlen_; ++i) {
            if (vals_v_[i] == 0.0) continue;
            if (!isint_[i]) {
                if (vals_v_[i] < 0.0) integral_support_ = false;
                else vals_v_[i] = 0.0;
                continue;
            }
            if (flag[i]) {
                vals_v_[i] = -phi_l(-vals_v_[i]);
                rhs_l_ += (long double)vals_v_[i] * upper_[i];
            } else {
                vals_v_[i] = gamma_l(vals_v_[i]);
            }
            if (!std::isfinite(vals_v_[i])) return false;
        }
        return true;
    }

    // HighsCutGeneration::cmirCutGenerationHeuristic
    bool cmir(double min_eff) {
        integral_support_ = integral_coefs_ = false;
        double cont_contrib = 0.0, cont_sqr = 0.0;
        std::vector<double> deltas;
        std::vector<int> ints;
        double maxabsdelta = 0.0;
        constexpr double maxscale = 1e6, f0min = 0.005, f0max = 0.995;
        compl_.resize(rowlen_, 0);
        for (int i = 0; i < rowlen_; ++i) {
            if (isint_[i]) {
                ints.push_back(i);
                if (upper_[i] < 2 * solval_[i]) flip(i);
                if (solval_[i] > cg::kFeasTol) {
                    const double d = std::fabs(vals_v_[i]);
                    if (d <= 1e-4 || d == maxabsdelta) continue;
                    maxabsdelta = std::max(maxabsdelta, d);
                    deltas.push_back(d);
                }
            } else {
                update_viol_norm(i, vals_v_[i], cont_contrib, cont_sqr);
            }
        }
        if (cont_sqr == 0 && deltas.size() > 1) {
            const double s = cg::integral_scale(deltas.data(), (int)deltas.size(), cg::kFeasTol, cg::kTiny);
            if (s != 0.0 && s <= 1e4) {
                const double sr = (double)rhs_l_ * s, f0 = sr - std::floor(sr);
                if (f0 >= f0min && f0 <= f0max) deltas.push_back(1.0 / s);
            }
        }
        deltas.push_back(std::min(1.0, initial_scale_));
        deltas.push_back(maxabsdelta + std::min(1.0, initial_scale_));
        std::sort(deltas.begin(), deltas.end());
        {
            double cur = deltas[0];
            for (size_t i = 1; i < deltas.size(); ++i) {
                if (deltas[i] - cur <= 10 * cg::kFeasTol) deltas[i] = 0.0;
                else cur = deltas[i];
            }
            deltas.erase(std::remove(deltas.begin(), deltas.end(), 0.0), deltas.end());
        }
        auto efficacy_of = [&](double delta) -> double {
            const double scale = 1.0 / delta;
            const double sr = (double)rhs_l_ * scale, down = std::floor(sr), f0 = sr - down;
            if (f0 < f0min || f0 > f0max) return -INFINITY;
            const double om = 1.0 / (1.0 - f0);
            if (om > maxscale) return -INFINITY;
            const double cscale = scale * om;
            double sq = cscale * cscale * cont_sqr, viol = cscale * cont_contrib - down;
            for (int j : ints) {
                const double sa = vals_v_[j] * scale, da = std::floor(sa + cg::kTiny), fj = sa - da;
                update_viol_norm(j, da + std::max(0.0, (fj - f0) * om), viol, sq);
            }
            return sq > 0 ? viol / std::sqrt(sq) : -INFINITY;
        };
        double best_delta = -1, best_eff = min_eff;
        for (double d : deltas) {
            const double e = efficacy_of(d);
            if (e > best_eff) best_delta = d, best_eff = e;
        }
        if (best_delta == -1) return false;
        for (int k = 1; k <= 3; ++k) {
            const double d = best_delta * (1 << k);
            const double e = efficacy_of(d);
            if (e > best_eff) best_delta = d, best_eff = e;
        }
        for (int k : ints) {
            if (!std::isfinite(upper_[k]) || solval_[k] <= cg::kFeasTol) continue;
            flip(k);
            const double e = efficacy_of(best_delta);
            if (e > best_eff) best_eff = e;
            else flip(k);
        }
        const long double scale = 1.0L / best_delta;
        const long double sr = rhs_l_ * scale;
        const double down = std::floor((double)sr);
        const long double f0 = sr - down, om = 1.0L / (1.0L - f0);
        rhs_l_ = (long double)down * best_delta;
        integral_support_ = true;
        for (int j = 0; j < rowlen_; ++j) {
            if (vals_v_[j] == 0.0) continue;
            if (!isint_[j]) {
                if (vals_v_[j] > 0.0) {
                    vals_v_[j] = 0.0;
                } else {
                    vals_v_[j] = (double)(vals_v_[j] * om);
                    integral_support_ = false;
                }
            } else {
                const long double sa = scale * vals_v_[j];
                const double da = std::floor((double)(sa + cg::kTiny));
                const long double fj = sa - da;
                long double aj = da;
                if (fj > f0) aj += (fj - f0) * om;
                vals_v_[j] = (double)(aj * best_delta);
            }
        }
        return true;
    }

    // HighsCutGeneration::tryGenerateCut
    bool try_generate(bool unbounded_ints, bool general_ints, bool continuous, double min_eff) {
        if (unbounded_ints) return cmir(min_eff);
        std::vector<double> tvals(vals_v_.begin(), vals_v_.begin() + rowlen_);
        std::vector<int> tinds(inds_v_.begin(), inds_v_.begin() + rowlen_);
        std::vector<char> tcompl = compl_;
        std::vector<double> tsol = solval_;
        long double trhs = rhs_l_;
        bool success = false, s_isup = false, s_icoef = false;
        if (determine_cover()) {
            if (!continuous && !general_ints) {
                lifted_knapsack_cover();
                success = true;
            } else if (general_ints) {
                success = lifted_mixed_integer_cover();
            } else {
                success = lifted_mixed_binary_cover();
            }
        }
        if (!success) rhs_l_ = trhs;   // a lifting that gave up may have moved it
        double min_mir = min_eff;
        std::vector<double> lifted_vals;
        if (success) {
            s_isup = integral_support_, s_icoef = integral_coefs_;
            double viol = -(double)rhs_l_, sq = 0.0;
            for (int i = 0; i < rowlen_; ++i) update_viol_norm(i, vals_v_[i], viol, sq);
            const double eff = sq > 0 ? viol / std::sqrt(sq) : -INFINITY;
            if (eff <= min_eff) {
                success = false;
                rhs_l_ = trhs;
            } else {
                min_mir += eff;
                std::swap(trhs, rhs_l_);   // trhs: the lifted cut's rhs
                lifted_vals.assign(vals_v_.begin(), vals_v_.begin() + rowlen_);
            }
        }
        // the c-MIR from the base inequality (values back)
        std::copy(tvals.begin(), tvals.end(), vals_v_.begin());
        std::copy(tinds.begin(), tinds.end(), inds_v_.begin());
        std::vector<char> lifted_compl = compl_;
        std::vector<double> lifted_sol = solval_;
        if (success) {   // the c-MIR starts from the base row's complementation
            compl_ = tcompl, solval_ = tsol;
        }
        if (cmir(min_mir)) return true;
        if (success) {
            std::copy(lifted_vals.begin(), lifted_vals.end(), vals_v_.begin());
            rhs_l_ = trhs;
            compl_ = lifted_compl, solval_ = lifted_sol;
            integral_support_ = s_isup, integral_coefs_ = s_icoef;
            return true;
        }
        return false;
    }

    // HighsCutGeneration::postprocessCut on a structural-space cut
    bool postprocess(std::vector<int>& inds, std::vector<double>& vals, double& rhs) {
        long double r = rhs;
        if (r < 0 && r > -cg::kEps) r = 0;
        double maxabs = 0.0;
        for (double v : vals) maxabs = std::max(maxabs, std::fabs(v));
        const double minc = 100 * cg::kFeasTol * std::max(maxabs, 1e-3);
        bool isup = true;
        for (size_t i = 0; i < vals.size(); ++i) {
            if (vals[i] == 0) continue;
            if (std::fabs(vals[i]) <= minc) {
                const int c = inds[i];
                if (vals[i] < 0) {
                    if (!std::isfinite(T_.ub(c))) return false;
                    r -= (long double)T_.ub(c) * vals[i];
                } else {
                    if (!std::isfinite(T_.lb(c))) return false;
                    r -= (long double)T_.lb(c) * vals[i];
                }
                vals[i] = 0.0;
                continue;
            }
            if (isup && !T_.integral(inds[i])) isup = false;
        }
        size_t w = 0;
        for (size_t i = 0; i < vals.size(); ++i)
            if (vals[i] != 0.0) inds[w] = inds[i], vals[w] = vals[i], ++w;
        inds.resize(w), vals.resize(w);
        if (w == 0) return false;
        auto shift = [&](double val) {
            int e = 0;
            std::frexp(val, &e);
            e = std::min(10, -e);
            r = std::ldexp((double)r, e);
            for (double& v : vals) v = std::ldexp(v, e);
        };
        if (isup) {
            const double s = cg::integral_scale(vals.data(), (int)w, cg::kFeasTol, cg::kEps);
            bool smallest_to_one = true;
            if (s != 0.0 && s * std::max(1.0, maxabs) <= (double)(uint64_t{1} << 52)) {
                r *= s;
                double mx = std::nearbyint(maxabs * s);
                for (size_t i = 0; i < w; ++i) {
                    const long double sv = (long double)s * vals[i];
                    const double iv = std::nearbyint((double)sv);
                    const double delta = (double)(sv - iv);
                    vals[i] = iv;
                    if (delta < 0.0) {
                        if (!std::isfinite(T_.ub(inds[i]))) return false;
                        r -= (long double)delta * T_.ub(inds[i]);
                    } else {
                        if (!std::isfinite(T_.lb(inds[i]))) return false;
                        r -= (long double)delta * T_.lb(inds[i]);
                    }
                }
                r = std::floor((double)(r + cg::kFeasTol));
                if (s * mx * cg::kFeasTol < 0.5) smallest_to_one = false;
            }
            if (smallest_to_one) {
                double mn = INFINITY;
                for (double v : vals) mn = std::min(mn, std::fabs(v));
                shift(mn - cg::kEps);
            }
        } else {
            shift(maxabs - cg::kEps);
        }
        rhs = (double)r;
        return std::isfinite(rhs);
    }
};

struct PathCutOptions {
    int max_path = 6;          // rows aggregated at most (HighsPathSeparator::maxPathLen)
    int max_cuts = 400;        // cuts returned at most
    // rows visited from here (mod m), cyclically; the row after the last
    // one visited is written back (the next round goes on from there, so a
    // capped round does not always see the same first rows). null: row 0
    int* start_row = nullptr;
};

// HighsPathSeparator::separateLpSolution over the model rows (no
// path-mixing cuts). Cuts are returned in fedmip's form coef'x >= rhs.
inline std::vector<Cut> path_cuts(const MipModel& P, const double* x, const double* lb, const double* ub,
                                  const VarBounds* vb, const PathCutOptions& o, const Budget& deadline) {
    std::vector<Cut> out;
    TransformedLp T(P, x, lb, ub, vb);
    const int n = P.n, m = P.m;
    enum : signed char { kUnusable = -2, kGeq = -1, kEq = 0, kLeq = 1 };
    std::vector<signed char> rowtype(m);
    for (int i = 0; i < m; ++i) {
        if (P.row_lo[i] == P.row_hi[i]) {
            rowtype[i] = kEq;
            continue;
        }
        const double act = T.sol(n + i);
        const double ls = std::isfinite(P.row_lo[i]) ? act - P.row_lo[i] : INFINITY;
        const double us = std::isfinite(P.row_hi[i]) ? P.row_hi[i] - act : INFINITY;
        if (ls > cg::kFeasTol && us > cg::kFeasTol) rowtype[i] = kUnusable;
        else rowtype[i] = ls < us ? kGeq : kLeq;
    }
    const Csc& C = P.csc();
    std::vector<int> ncont(m, 0);
    std::vector<int> cont;
    for (int j = 0; j < n; ++j) {
        if (P.integer[j] || T.bound_dist(j) == 0.0) continue;
        cont.push_back(j);
        for (int e = C.start[j]; e < C.start[j + 1]; ++e) ++ncont[C.row[e]];
    }
    // equality rows with a single such continuous column: always substituted
    std::vector<std::pair<int, double>> subst(n, {-1, 0.0});
    for (int i = 0; i < m; ++i) {
        if (rowtype[i] != kEq || ncont[i] != 1) continue;
        int col = -1;
        double val = 0.0;
        for (int e = P.rstart[i]; e < P.rstart[i + 1]; ++e) {
            const int j = P.col[e];
            if (P.integer[j] || T.bound_dist(j) == 0.0) continue;
            col = j, val = P.val[e];
            break;
        }
        if (col < 0 || subst[col].first != -1) continue;
        subst[col] = {i, val};
        rowtype[i] = kUnusable;
    }
    std::vector<std::pair<int, double>> in_rows, out_rows;
    std::vector<std::pair<int, int>> col_in(n, {0, 0}), col_out(n, {0, 0});
    for (int j : cont) {
        if (subst[j].first != -1) continue;
        col_in[j].first = (int)in_rows.size(), col_out[j].first = (int)out_rows.size();
        for (int e = C.start[j]; e < C.start[j + 1]; ++e) {
            const int r = C.row[e];
            const double a = C.val[e];
            switch (rowtype[r]) {
                case kUnusable:
                    continue;
                case kLeq:
                    (a < 0 ? in_rows : out_rows).push_back({r, a});
                    break;
                case kGeq:
                    (a > 0 ? in_rows : out_rows).push_back({r, a});
                    break;
                case kEq:
                    in_rows.push_back({r, a}), out_rows.push_back({r, a});
                    break;
            }
        }
        col_in[j].second = (int)in_rows.size(), col_out[j].second = (int)out_rows.size();
    }
    CutGenerator gen(T);
    cg::VecSum agg;
    agg.dim(n + m);
    std::vector<int> path;
    uint64_t rng = 0x2545F4914F6CDD1Dull;
    auto rnd = [&](int lo, int hi) {   // [lo, hi)
        rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
        return lo + (int)(rng % (uint64_t)std::max(1, hi - lo));
    };
    auto add_row = [&](int r, double w) {
        for (int e = P.rstart[r]; e < P.rstart[r + 1]; ++e) agg.add(P.col[e], w * P.val[e]);
        agg.add(n + r, -w);
    };
    std::vector<int> bi, ci;
    std::vector<double> bv, cv;
    auto current = [&](bool negate) {
        agg.cleanup([&](int c, double v) { return c < n && cg::term_is_zero(v, lb[c], ub[c]); });
        bi = agg.nonzeros();
        bv.resize(bi.size());
        for (size_t k = 0; k < bi.size(); ++k) bv[k] = negate ? -agg.value(bi[k]) : agg.value(bi[k]);
    };
    auto emit = [&](const std::vector<int>& inds, const std::vector<double>& vals, double rhs) {
        // a'x <= rhs  ->  (-a)'x >= -rhs
        Cut c;
        c.cols = inds, c.coef.resize(vals.size());
        for (size_t k = 0; k < vals.size(); ++k) c.coef[k] = -vals[k];
        c.rhs = -rhs, c.origin = "path";
        out.push_back(std::move(c));
    };
    auto try_cut = [&]() {
        double rhs = 0.0, crhs;
        if (gen.generate(bi, bv, rhs, ci, cv, crhs)) {
            emit(ci, cv, crhs);
            return true;
        }
        return false;
    };
    const double maxw = 1.0 / cg::kFeasTol, minw = cg::kFeasTol;
    auto in_path = [&](int r) { return std::find(path.begin(), path.end(), r) != path.end(); };
    const int i0 = o.start_row && m > 0 ? ((*o.start_row % m) + m) % m : 0;
    int visited = 0;
    for (int t = 0; t < m && (int)out.size() < o.max_cuts; ++t, visited = t) {
        const int i = i0 + t < m ? i0 + t : i0 + t - m;
        if ((t & 31) == 0 && deadline.over()) break;
        add_work(4 * (long long)(P.rstart[i + 1] - P.rstart[i]) + 16);
        double scales[2];
        switch (rowtype[i]) {
            case kUnusable:
                continue;
            case kEq:
            case kLeq:
                scales[0] = 1.0, scales[1] = -1.0;
                break;
            default:
                scales[0] = -1.0, scales[1] = 1.0;
        }
        for (int s = 0; s < 2; ++s) {
            agg.clear();
            add_row(i, scales[s]);
            path.assign(1, i);
            bool try_neg = false;
            auto skip_col = [&](int col, const std::vector<std::pair<int, int>>& arcs,
                                const std::vector<std::pair<int, double>>& rowsv,
                                const std::vector<std::pair<int, int>>& oarcs,
                                const std::vector<std::pair<int, double>>& orows) {
                if (path.size() == 1 && !try_neg) {
                    if (arcs[col].second - arcs[col].first <= (int)path.size()) {
                        for (int k = arcs[col].first; k < arcs[col].second; ++k)
                            if (rowsv[k].first != i) {
                                try_neg = true;
                                break;
                            }
                    } else {
                        try_neg = true;
                    }
                }
                if (oarcs[col].first == oarcs[col].second) return true;
                if (oarcs[col].second - oarcs[col].first <= (int)path.size()) {
                    for (int k = oarcs[col].first; k < oarcs[col].second; ++k)
                        if (!in_path(orows[k].first)) return false;
                    return true;
                }
                return false;
            };
            auto find_row = [&](int col, double val, const std::vector<std::pair<int, int>>& arcs,
                                const std::vector<std::pair<int, double>>& rowsv, int& row, double& w) {
                const int a0 = rnd(arcs[col].first, arcs[col].second);
                auto ok = [&](int k) {
                    const int r = rowsv[k].first;
                    const double ww = -val / rowsv[k].second;
                    if (!in_path(r) && std::fabs(ww) <= maxw && std::fabs(ww) >= minw) {
                        row = r, w = ww;
                        return true;
                    }
                    return false;
                };
                if (ok(a0)) return true;
                for (int k = a0 + 1; k < arcs[col].second; ++k)
                    if (ok(k)) return true;
                for (int k = arcs[col].first; k < a0; ++k)
                    if (ok(k)) return true;
                return false;
            };
            while ((int)path.size() != o.max_path) {
                if (deadline.over()) break;
                current(false);
                // the aggregation's update, the candidate scan, the MIR tried on it
                add_work(16 * (long long)bi.size() + 256);
                bool substituted = false;
                int best_out = -1, best_in = -1;
                double out_val = 0.0, out_dist = 0.0, in_val = 0.0, in_dist = 0.0;
                const std::vector<int> cols = bi;
                const std::vector<double> vals = bv;
                for (size_t k = 0; k < cols.size(); ++k) {
                    const int col = cols[k];
                    if (col >= n || T.bound_dist(col) == 0.0 || P.integer[col]) continue;
                    if (subst[col].first != -1) {
                        substituted = true;
                        add_row(subst[col].first, -vals[k] / subst[col].second);
                        continue;
                    }
                    if (substituted) continue;
                    if (vals[k] < 0) {
                        if (skip_col(col, col_out, out_rows, col_in, in_rows)) continue;
                        if (best_out == -1 || T.bound_dist(col) > out_dist)
                            best_out = col, out_val = vals[k], out_dist = T.bound_dist(col);
                    } else {
                        if (skip_col(col, col_in, in_rows, col_out, out_rows)) continue;
                        if (best_in == -1 || T.bound_dist(col) > in_dist)
                            best_in = col, in_val = vals[k], in_dist = T.bound_dist(col);
                    }
                }
                if (substituted) continue;
                bool success = try_cut();
                current(true);   // the reverse orientation
                success |= try_cut();
                if (success || (best_out == -1 && best_in == -1)) break;
                int row = -1;
                double w = 0.0;
                if (best_in == -1 || (best_out != -1 && out_dist >= in_dist - cg::kFeasTol)) {
                    if (!find_row(best_out, out_val, col_in, in_rows, row, w)) {
                        if (best_in == -1 || !find_row(best_in, in_val, col_out, out_rows, row, w)) break;
                    }
                } else {
                    if (!find_row(best_in, in_val, col_out, out_rows, row, w)) break;
                }
                path.push_back(row);
                add_row(row, w);
            }
            agg.clear();
            if (!try_neg) break;
        }
    }
    if (o.start_row && m > 0) *o.start_row = (i0 + visited) % m;
    return out;
}

}  // namespace fedmip
