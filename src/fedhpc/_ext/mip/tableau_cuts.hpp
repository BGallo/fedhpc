// HiGHS's tableau separator (HighsTableauSeparator, HiGHS, MIT licence) on
// fedmip's cut generation port (cutgen.hpp).
//
// For a basic integer column x_h fractional at the LP point, its tableau row
//     x_h + sum_k abar_k v_k = beta    (v_k the nonbasic columns and logicals)
// is an identity over the LP. Logicals of model rows are l_r = sigma_r (rhs_r
// - s_r) with s_r = a_r x the cut generator's slack column n + r, so the row
// becomes a base equation over structurals and model slacks (HiGHS builds
// the same one from e_h' B^-1 by aggregation). Logicals of cut rows have no
// column there: in each direction their term is relaxed to the logical's
// finite bound, or the direction is skipped. Each direction goes to
// CutGenerator::generate (bound substitution, complementation, cover
// lifting, c-MIR over scales), whose cut a'x <= b is returned in fedmip's
// form coef'x >= rhs, scaled to a largest |coefficient| of 1.
//
// Candidates: fractionality >= 1000 feastol, best f (1 - f) first, at most
// 200 + 0.1 min(m, integer columns) tried (HiGHS's maxTries without its
// call history); rows whose structural coefficients span more than 1e6 are
// skipped, as HiGHS does.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cutgen.hpp"
#include "lp_relaxation.hpp"
#include "work.hpp"

namespace fedmip {

// P with the LP's cut rows appended (their logicals become slack columns
// of the cut generator, integral where the cut is)
inline MipModel with_cut_rows(const MipModel& P, const LpRelaxation& lp) {
    MipModel A = P;
    for (int r = lp.base_rows(); r < lp.rows(); ++r) {
        const LpRow& c = lp.cut_row(r);
        for (size_t k = 0; k < c.cols.size(); ++k) A.col.push_back(c.cols[k]), A.val.push_back(c.coef[k]);
        A.rstart.push_back((int)A.col.size());
        A.row_lo.push_back(c.lo), A.row_hi.push_back(c.hi);
        ++A.m;
    }
    A.drop_csc();
    return A;
}

inline std::vector<Cut> tableau_cuts(const MipModel& P0, LpRelaxation& lp, const std::vector<double>& x,
                                     const double* lb, const double* ub, const VarBounds* vb,
                                     const std::vector<char>& isint, const Budget& deadline,
                                     int* tried = nullptr) {
    std::vector<Cut> out;
    if (lp.network() || !lp.refresh_factor()) return out;
    const MipModel P = lp.rows() > lp.base_rows() ? with_cut_rows(P0, lp) : P0;
    const int n = P.n, m = P.m;
    struct Cand {
        int pos;
        double score;
    };
    std::vector<Cand> cand;
    int nint = 0;
    for (int j = 0; j < n; ++j) nint += isint[j] != 0;
    for (int i = 0, rows = lp.rows(); i < rows; ++i) {
        const int h = lp.basic_head(i);
        if (h < 0 || h >= n || !isint[h]) continue;
        const double f = x[h] - std::floor(x[h]);
        const double fr = std::min(f, 1.0 - f);
        if (fr < 1000 * cg::kFeasTol) continue;
        cand.push_back({i, f * (1.0 - f)});
    }
    if (cand.empty()) return out;
    std::stable_sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
    const size_t max_tries = (size_t)(200 + 0.1 * std::min(m, nint));
    if (cand.size() > max_tries) cand.resize(max_tries);
    if (tried) *tried += (int)cand.size();

    TransformedLp T(P, x.data(), lb, ub, vb);
    CutGenerator gen(T);
    std::vector<double> acc(n + m, 0.0);
    std::vector<char> mark(n + m, 0);
    std::vector<int> touched;
    auto add = [&](int c, double v) {
        if (!mark[c]) mark[c] = 1, touched.push_back(c);
        acc[c] += v;
    };
    TableauRow row;
    int st_row = 0, st_dyn = 0, st_dir = 0, st_fail = 0;
    std::vector<std::pair<double, std::pair<double, double>>> cut_terms;   // (coef, (l_lo, l_hi))
    std::vector<int> bi, ci;
    std::vector<double> bv, cv;
    for (const Cand& c : cand) {
        if (deadline.over()) break;
        add_work(2LL * lp.rows() + (long long)row.index.size());   // the BTRAN and the (previous) row's PRICE: an estimate
        if (!lp.tableau_row(c.pos, row) || row.basic_col < 0) {
            ++st_row;
            continue;
        }
        for (int t : touched) acc[t] = 0.0, mark[t] = 0;
        touched.clear(), cut_terms.clear();
        double rhs = 0.0;   // the base equation's right-hand side
        bool ok = true;
        add(row.basic_col, 1.0);
        rhs += x[row.basic_col];
        for (size_t k = 0; k < row.coef.size() && ok; ++k) {
            const double a = row.coef[k];
            if (row.kind[k] == 0) {
                const int j = row.index[k];
                add(j, a);
                rhs += a * x[j];
                continue;
            }
            const int r = row.index[k];
            double sig, rr, slo, shi;
            lp.logical_info(r, sig, rr, slo, shi);
            const double lval = row.at_upper[k] ? shi : slo;
            if (!std::isfinite(lval)) {
                ok = false;
                break;
            }
            rhs += a * lval;   // the logical's value in beta
            if (r < m) {
                // a l_r = a sigma rhs_r - a sigma s_r
                add(n + r, -a * sig);
                rhs -= a * sig * rr;
            } else {
                cut_terms.push_back({a, {slo, shi}});
            }
        }
        if (!ok) {
            ++st_row;
            continue;
        }
        // dynamism of the structural part
        double amax = 0.0, amin = INFINITY;
        for (int t : touched)
            if (t < n && acc[t] != 0.0 && !cg::term_is_zero(acc[t], lb[t], ub[t]))
                amax = std::max(amax, std::fabs(acc[t])), amin = std::min(amin, std::fabs(acc[t]));
        if (!(amax > 0) || amax / amin > 1e6) {
            ++st_dyn;
            continue;
        }
        for (double d : {1.0, -1.0}) {
            double r2 = d * rhs;
            bool usable = true;
            for (const auto& [a, b] : cut_terms) {
                const double g = d * a;   // g l on the left: g l >= g * (g > 0 ? lo : hi)
                const double bnd = g > 0 ? b.first : b.second;
                if (!std::isfinite(bnd)) {
                    usable = false;
                    break;
                }
                r2 -= g * bnd;
            }
            if (!usable) continue;
            bi.clear(), bv.clear();
            for (int t : touched) {
                const double v = acc[t];
                if (std::fabs(v) <= 1e-12) continue;
                if (t < n && cg::term_is_zero(v, lb[t], ub[t])) {
                    // a negligible term: relaxed at its smaller value over the bounds
                    const double lo = std::min(d * v * lb[t], d * v * ub[t]);
                    if (!std::isfinite(lo)) {
                        usable = false;
                        break;
                    }
                    r2 -= lo;
                    continue;
                }
                bi.push_back(t), bv.push_back(d * v);
            }
            if (!usable || bi.empty()) {
                ++st_dir;
                continue;
            }
            double crhs;
            if (!gen.generate(bi, bv, r2, ci, cv, crhs)) {
                ++st_fail;
                continue;
            }
            double cmax = 0.0;
            for (double v : cv) cmax = std::max(cmax, std::fabs(v));
            if (!(cmax > 0) || !std::isfinite(cmax)) continue;
            Cut cut;
            cut.cols = ci, cut.coef.resize(cv.size());
            for (size_t k = 0; k < cv.size(); ++k) cut.coef[k] = -cv[k] / cmax;
            cut.rhs = -crhs / cmax, cut.origin = "tableau";
            out.push_back(std::move(cut));
        }
    }
    if (const char* dbg = std::getenv("FEDMIP_DEBUG_SOL")) {   // a known solution (one value per line, model order)
        static std::vector<double> xs;
        if (xs.empty())
            if (FILE* f = std::fopen(dbg, "r")) {
                double v;
                while (std::fscanf(f, "%lf", &v) == 1) xs.push_back(v);
                std::fclose(f);
            }
        if ((int)xs.size() >= P0.n)
            for (const Cut& c : out) {
                double act = 0.0, sc = 0.0;
                for (size_t k = 0; k < c.cols.size(); ++k) act += c.coef[k] * xs[c.cols[k]], sc += std::fabs(c.coef[k]);
                if (act < c.rhs - 1e-6 * (1.0 + sc))
                    std::fprintf(stderr, "DEBUG_SOL: tableau cut violated by %.3g (act %.9g rhs %.9g, %zu terms, %d cut rows)\n",
                                 c.rhs - act, act, c.rhs, c.cols.size(), lp.rows() - lp.base_rows());
            }
    }
    if (std::getenv("FEDMIP_TABLEAU_TRACE"))
        std::fprintf(stderr, "tableau: %zu candidates, %d skipped (row), %d dynamism, %d dir-unusable, %d gen-fail, %zu cuts\n",
                     cand.size(), st_row, st_dyn, st_dir, st_fail, out.size());
    return out;
}

}  // namespace fedmip
