// Cutting planes in C++ (fedhpc.mip.cuts is the reference). A cut is
// sum_k coef_k x_{cols_k} >= rhs over the problem's columns, valid for the
// integer hull (globally: separated with root bounds).
//
// Separators: Gomory mixed-integer from fedlp's tableau rows, knapsack
// covers, c-MIR with aggregation and variable bounds, zero-half; implied
// integers strengthen GMI and zero-half; CutPool picks the efficacious,
// non-parallel, unseen ones. The Python module's notes give the formulas;
// each function here names its reference.
//
// Zero-half ({0, 1/2}-Chvatal-Gomory) cuts (Caprara & Fischetti 1996) by
// Gaussian elimination over GF(2) (Koster, Zymolka & Kutschka 2009). Rows
// with integral coefficients over (implied) integer columns and an
// integral right-hand side, in <= form, columns complemented to their
// nearest bound (v >= 0, value y*). Half the sum of a row set S, rounded
// down, is valid; with u = sum_S a_i (v-space) and beta = sum_S b_i odd,
//
//     sum_j floor(u_j / 2) v_j <= (beta - 1) / 2,
//
// violated by (1 - sum_S slack_i - sum_{u_j odd} y*_j) / 2. Rows of slack
// >= 1 never help and columns at their bound cost nothing. The columns with
// y* > 0 are eliminated by decreasing y* (the pivot: the holder of least
// slack, XORed into the other holders); after every elimination the rows
// of odd parity and weight < 1 give cuts. Row and column sets are bitsets
// of 64-bit words; the work limit (row visits) keeps it deterministic.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include <cstring>
#include <unordered_set>

#include "lp_relaxation.hpp"
#include "model.hpp"
#include "work.hpp"

namespace fedmip {

struct CutParams {
    double max_dynamism = 1e6;
    double tiny = 1e-9;
    double rhs_relax = 1e-9;
    double min_efficacy = 1e-4;
    double max_parallelism = 0.99;
    int gomory_rows = 100;
    double gomory_min_frac = 0.01;
    double gomory_max_support = 0.5;     // fraction of columns ...
    int gomory_min_support_cap = 1000;   // ... but never below this many
    double gomory_row_factor = 2.0;      // ... nor below this many times the longest model row
    int gomory_max_rank = 1000;
};

#define FEDMIP_CUT_PARAM_FIELDS(X)                                                                  \
    X(double, max_dynamism) X(double, tiny) X(double, rhs_relax) X(double, min_efficacy)            \
    X(double, max_parallelism) X(int, gomory_rows) X(double, gomory_min_frac)                       \
    X(double, gomory_max_support) X(int, gomory_min_support_cap) X(double, gomory_row_factor)       \
    X(int, gomory_max_rank)

inline bool set_option(CutParams& o, const std::string& name, double v) {
#define FEDMIP_SET(T, f)         \
    if (name == #f) {            \
        o.f = static_cast<T>(v); \
        return true;             \
    }
    FEDMIP_CUT_PARAM_FIELDS(FEDMIP_SET)
#undef FEDMIP_SET
    return false;
}

struct Cut {
    std::vector<int> cols;
    std::vector<double> coef;
    double rhs = 0.0;
    const char* origin = "";
    int rank = 1;   // Chvatal-Gomory rank: 1 + the largest rank of the cuts it was derived from
    // CutPool's duplicate key, computed on the pool's first look (0: not
    // yet); a stored cut comes back round after round and kept being
    // re-keyed (sorted and hashed) each time
    mutable unsigned long long pool_key = 0;
    double violation(const double* x) const {
        double act = 0.0;
        for (size_t k = 0; k < cols.size(); ++k) act += coef[k] * x[cols[k]];
        return rhs - act;
    }
    double efficacy(const double* x) const {
        double act = 0.0, nrm = 0.0;
        for (size_t k = 0; k < cols.size(); ++k) act += coef[k] * x[cols[k]], nrm += coef[k] * coef[k];
        nrm = std::sqrt(nrm);
        return nrm > 0 ? (rhs - act) / nrm : 0.0;
    }
};

// cuts.py's _finish: tiny coefficients out (the right-hand side relaxed
// through their bounds), the dynamism check, the right-hand side relaxed,
// scaled to a largest coefficient of 1; false when the cut is unusable
inline bool finish_cut(const double* lb, const double* ub, std::vector<int> cols, std::vector<double> coef, double rhs,
                       const CutParams& par, Cut& out) {
    if (cols.empty()) return false;
    double amax = 0.0;
    for (double a : coef) amax = std::max(amax, std::fabs(a));
    if (amax == 0 || !std::isfinite(amax) || !std::isfinite(rhs)) return false;
    size_t w = 0;
    for (size_t k = 0; k < cols.size(); ++k) {
        const double a = coef[k];
        if (std::fabs(a) < par.tiny * amax) {
            const double t1 = a * lb[cols[k]], t2 = a * ub[cols[k]];
            if (!std::isfinite(t1) || !std::isfinite(t2)) return false;   // (NaN too)
            rhs -= std::max(t1, t2);
            continue;
        }
        cols[w] = cols[k], coef[w] = a, ++w;
    }
    cols.resize(w), coef.resize(w);
    if (cols.empty()) return false;
    double amin = INFINITY;
    for (double a : coef) amin = std::min(amin, std::fabs(a));
    if (amax / amin > par.max_dynamism) return false;
    rhs -= par.rhs_relax * std::max(1.0, std::fabs(rhs));
    const double s = 1.0 / amax;
    for (double& a : coef) a *= s;
    out.cols = std::move(cols), out.coef = std::move(coef), out.rhs = rhs * s;
    return true;
}

class Bits {
public:
    explicit Bits(size_t n = 0) : w_((n + 63) / 64, 0) {}
    void set(size_t i) { w_[i >> 6] |= 1ULL << (i & 63); }
    bool test(size_t i) const { return (w_[i >> 6] >> (i & 63)) & 1ULL; }
    void xor_with(const Bits& o) {
        for (size_t k = 0; k < w_.size(); ++k) w_[k] ^= o.w_[k];
    }
    bool none() const {
        for (uint64_t v : w_)
            if (v) return false;
        return true;
    }
    template <class F>
    void each(F&& f) const {   // set bits ascending; f returns false to stop
        for (size_t k = 0; k < w_.size(); ++k)
            for (uint64_t v = w_[k]; v; v &= v - 1)
                if (!f((k << 6) + (size_t)__builtin_ctzll(v))) return;
    }
    bool operator<(const Bits& o) const { return w_ < o.w_; }

private:
    std::vector<uint64_t> w_;
};

struct ZeroHalfOptions {
    int max_rows = 4000, max_cols = 4000;
    long long max_work = 2000000;
    int max_cuts = 200;
};

// A: CSR (m rows, n columns); impint: integer or implied-integer columns
inline std::vector<Cut> zerohalf_cuts(int m, int n, const int* rstart, const int* col, const double* val,
                                      const double* row_lo, const double* row_hi, const char* impint, const double* x,
                                      const double* lb, const double* ub, const CutParams& par,
                                      const ZeroHalfOptions& o, const Budget& deadline) {
    std::vector<Cut> out;
    std::vector<char> use_up(n);
    std::vector<double> y(n), bnd_v(n);
    for (int j = 0; j < n; ++j) {
        use_up[j] = std::isfinite(ub[j]) && (!std::isfinite(lb[j]) || ub[j] - x[j] < x[j] - lb[j]);
        double v = use_up[j] ? ub[j] - x[j] : x[j] - lb[j];
        y[j] = std::fabs(v) < 1e-9 ? 0.0 : v;
        bnd_v[j] = use_up[j] ? ub[j] : lb[j];
    }
    struct Side {
        int row;
        double sgn, rhs, slack;
    };
    std::vector<Side> sides;
    std::vector<char> ok_row(m);
    std::vector<double> act(m, 0.0);
    for (int i = 0; i < m; ++i) {
        bool ok = rstart[i + 1] > rstart[i];
        for (int e = rstart[i]; e < rstart[i + 1]; ++e) {
            const int j = col[e];
            act[i] += val[e] * x[j];
            if (!(std::fabs(val[e] - std::nearbyint(val[e])) < 1e-9 && impint[j] && std::isfinite(bnd_v[j]))) ok = false;
        }
        ok_row[i] = ok;
    }
    for (int pass = 0; pass < 2; ++pass) {
        const double sgn = pass == 0 ? 1.0 : -1.0;
        const double* bnd = pass == 0 ? row_hi : row_lo;
        for (int i = 0; i < m; ++i) {
            const double b = bnd[i];
            if (!std::isfinite(b) || !ok_row[i] || !(std::fabs(b - std::nearbyint(b)) < 1e-9)) continue;
            if (pass == 1 && row_lo[i] == row_hi[i]) continue;   // an equality once
            const double sl = sgn * (b - act[i]);
            if (sl < 1 - 1e-6) sides.push_back({i, sgn, sgn * b, std::max(sl, 0.0)});
        }
    }
    if (sides.empty()) return out;
    std::stable_sort(sides.begin(), sides.end(), [](const Side& a, const Side& b) { return a.slack < b.slack; });
    if ((int)sides.size() > o.max_rows) sides.resize(o.max_rows);
    // tracked columns: y* > 0, the max_cols largest
    std::vector<int> fr;
    for (int j = 0; j < n; ++j)
        if (y[j] > 1e-9) fr.push_back(j);
    if ((int)fr.size() > o.max_cols) {
        std::stable_sort(fr.begin(), fr.end(), [&](int a, int b) { return y[a] > y[b]; });
        fr.resize(o.max_cols);
    }
    std::vector<int> pos(n, -1);
    for (size_t k = 0; k < fr.size(); ++k) pos[fr[k]] = (int)k;
    std::vector<double> yw(fr.size());
    for (size_t k = 0; k < fr.size(); ++k) yw[k] = y[fr[k]];
    struct Row {
        Bits cols;
        int parity;
        double slack;
        Bits rows;
    };
    std::vector<Row> rows;
    rows.reserve(sides.size());
    for (size_t k = 0; k < sides.size(); ++k) {
        const Side& sd = sides[k];
        Row r{Bits(fr.size()), 0, sd.slack, Bits(sides.size())};
        double bv = sd.rhs;
        for (int e = rstart[sd.row]; e < rstart[sd.row + 1]; ++e) {
            const int j = col[e];
            const double a = sd.sgn * val[e];
            bv -= a * bnd_v[j];
            const double av = use_up[j] ? -a : a;
            if (((long long)std::nearbyint(av)) % 2 != 0 && pos[j] >= 0) r.cols.set(pos[j]);
        }
        r.parity = (int)(((long long)std::nearbyint(bv) % 2 + 2) % 2);
        r.rows.set(k);
        rows.push_back(std::move(r));
    }
    std::set<Bits> seen;
    std::vector<double> dense(n, 0.0);
    std::vector<char> in_dense(n, 0);
    auto weight = [&](const Row& r) {
        double w = r.slack;
        r.cols.each([&](size_t c) {
            w += yw[c];
            return w < 1;
        });
        return w;
    };
    auto emit = [&](const Row& r) {
        if (!seen.insert(r.rows).second) return;
        // the cut of the side set, back in x-space
        std::vector<int> cols;
        double beta = 0.0;
        r.rows.each([&](size_t k) {
            const Side& sd = sides[k];
            for (int e = rstart[sd.row]; e < rstart[sd.row + 1]; ++e) {
                const int j = col[e];
                if (!in_dense[j]) in_dense[j] = 1, cols.push_back(j);
                dense[j] += sd.sgn * val[e];
            }
            beta += sd.rhs;
            return true;
        });
        double bv = beta;
        for (int j : cols) bv -= dense[j] * bnd_v[j];
        const long long bvi = (long long)std::nearbyint(bv);
        std::vector<int> kc;
        std::vector<double> kv;
        double bt = (double)(bvi - 1) / 2;
        if (bvi % 2 != 0) {
            for (int j : cols) {
                const double u = dense[j];
                const double uv = use_up[j] ? -u : u;
                const double g = std::floor(std::nearbyint(uv) / 2.0);
                const double pi = use_up[j] ? -g : g;
                bt += use_up[j] ? -g * ub[j] : g * lb[j];
                if (pi != 0) kc.push_back(j), kv.push_back(-pi);
            }
        }
        for (int j : cols) dense[j] = 0.0, in_dense[j] = 0;
        if (bvi % 2 == 0 || kc.empty()) return;
        Cut c;
        c.origin = "zerohalf";
        if (finish_cut(lb, ub, std::move(kc), std::move(kv), -bt, par, c) && c.efficacy(x) >= par.min_efficacy)
            out.push_back(std::move(c));
    };
    std::vector<Row*> active;
    for (Row& r : rows)
        if (r.slack < 1 - 1e-6) active.push_back(&r);
    for (Row* r : active)
        if (r->parity == 1 && r->cols.none()) emit(*r);
    std::vector<int> order(fr.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return yw[a] > yw[b]; });
    long long work = 0;
    std::vector<Row*> next;
    for (int c : order) {
        work += (long long)active.size(), add_work((long long)active.size());
        if (work > o.max_work || deadline.over() || (int)out.size() >= o.max_cuts) break;
        if (active.empty()) break;
        Row* piv = nullptr;
        for (Row* r : active)
            if (r->cols.test(c) && (!piv || r->slack < piv->slack)) piv = r;
        if (!piv) continue;
        next.clear();
        for (Row* r : active) {
            if (r == piv) continue;
            if (r->cols.test(c)) {   // rows are owned by `rows`: XOR in place (each row is in active once)
                r->cols.xor_with(piv->cols), r->parity ^= piv->parity, r->slack += piv->slack;
                r->rows.xor_with(piv->rows);
                if (r->slack >= 1 - 1e-6) continue;
            }
            next.push_back(r);
        }
        active.swap(next);
        for (Row* r : active)
            if (r->parity == 1 && r->slack < 1 - 1e-6 && (r->cols.none() || weight(*r) < 1 - 1e-6)) emit(*r);
    }
    return out;
}

// ------------------------------------------------------- implied integers
// cuts.implied_integers: the integers, and a continuous column with
// integral bounds that sits in an equality row with an integral right-hand
// side whose other entries are integral coefficients on such columns, its
// own coefficient +-1; repeated, as one detection can enable another
inline std::vector<char> implied_integers(const MipModel& P, int rounds = 5, bool require_int_bounds = true, bool dual = false) {
    std::vector<int> cnt, ent, row;
    std::vector<char> imp(P.integer);
    auto integral = [](double v) { return std::fabs(v - std::nearbyint(v)) < 1e-9; };
    std::vector<char> eq(P.m), int_bounds(P.n);
    for (int i = 0; i < P.m; ++i) eq[i] = P.row_lo[i] == P.row_hi[i] && std::isfinite(P.row_hi[i]) && integral(P.row_hi[i]);
    for (int j = 0; j < P.n; ++j)
        int_bounds[j] = (!std::isfinite(P.lb[j]) || integral(P.lb[j])) && (!std::isfinite(P.ub[j]) || integral(P.ub[j]));
    std::vector<int> fresh;
    for (int rnd = 0; rnd < rounds; ++rnd) {
        fresh.clear();
        for (int i = 0; i < P.m; ++i) {
            if (!eq[i]) continue;
            int nbad = 0, bad_e = -1;
            for (int e = P.rstart[i]; e < P.rstart[i + 1]; ++e)
                if (!(integral(P.val[e]) && imp[P.col[e]])) ++nbad, bad_e = e;
            if (nbad != 1) continue;
            const int j = P.col[bad_e];
            // (its bounds need not be integral: it is integral at every
            // feasible point, so the caller may round them - a restart's
            // presolve left 600 such columns at ub 1.76 on AF_N50_M2_R4,
            // and every row with one was lost to zero-half)
            if (std::fabs(std::fabs(P.val[bad_e]) - 1.0) < 1e-12 && !imp[j] && (int_bounds[j] || !require_int_bounds)) fresh.push_back(j);
        }
        // the dual rule (HiGHS's dual implied integers): a continuous column
        // with a cost, in one row only, an inequality bounding it on the side
        // its cost pushes towards, coefficient +-1, the other entries
        // integral on such columns, the right-hand side and that bound
        // integral: some optimum has it at max(bound, the row's value), an
        // integer. Valid for separation (each cut keeps that optimum) and
        // for rounding its bounds, not as a feasibility test
        // (neos-911970: 24 slacks s >= sum a x - 65)
        if (dual) {
            if (cnt.empty()) {
                cnt.assign(P.n, 0), ent.assign(P.n, -1), row.assign(P.n, -1);
                for (int i = 0; i < P.m; ++i)
                    for (int e = P.rstart[i]; e < P.rstart[i + 1]; ++e) ++cnt[P.col[e]], ent[P.col[e]] = e, row[P.col[e]] = i;
            }
            for (int j = 0; j < P.n; ++j) {
                if (imp[j] || P.c[j] == 0 || cnt[j] != 1) continue;
                const int e = ent[j], i = row[j];
                const double aj = P.val[e];
                if (std::fabs(std::fabs(aj) - 1.0) > 1e-12) continue;
                const bool below = P.c[j] > 0;
                const bool le = std::isfinite(P.row_hi[i]) && !std::isfinite(P.row_lo[i]);
                const bool ge = std::isfinite(P.row_lo[i]) && !std::isfinite(P.row_hi[i]);
                double rhs;
                if (le && ((aj < 0) == below)) rhs = P.row_hi[i];
                else if (ge && ((aj > 0) == below)) rhs = P.row_lo[i];
                else continue;
                const double bnd = below ? P.lb[j] : P.ub[j];
                if (!std::isfinite(bnd) || !integral(bnd) || !integral(rhs)) continue;
                bool ok = true;
                for (int f = P.rstart[i]; f < P.rstart[i + 1] && ok; ++f)
                    if (f != e && !(integral(P.val[f]) && imp[P.col[f]])) ok = false;
                if (ok) fresh.push_back(j);
            }
        }
        if (fresh.empty()) break;
        for (int j : fresh) imp[j] = 1;
    }
    return imp;
}

// ---------------------------------------------------------------- Gomory
// GMI cuts from the tableau rows of fractional (implied) integer basics,
// best f (1 - f) first (cuts.gomory_cuts / _gmi_from_row). Nonbasic columns
// sit at the LP's installed bounds, which the cuts are valid for; logicals
// are substituted through s_r = sigma_r (rhs_r - a_r'x), base rows from A,
// cut rows from their stored coefficients (ranks add up).
class GomorySeparator {
public:
    GomorySeparator(const MipModel& P, const CutParams& par, const std::vector<char>& integer)
        : P_(P), par_(par), int_(integer), dense_(P.n, 0.0), tmp_(P.n, 0.0), mark_(P.n, 0) {
        int maxrow = 0;
        for (int i = 0; i < P.m; ++i) maxrow = std::max(maxrow, P.row_len(i));
        cap_ = (int)std::max({(double)par.gomory_min_support_cap, par.gomory_max_support * P.n + 10,
                              par.gomory_row_factor * maxrow});
    }

    std::vector<Cut> separate(LpRelaxation& lp, const std::vector<double>& x) {
        std::vector<Cut> out;
        struct Cand {
            int pos;
            double score;
        };
        std::vector<Cand> cand;
        if (!lp.refresh_factor()) return out;   // rows from a fresh factor (cuts.py does the same)
        for (int i = 0, m = lp.rows(); i < m; ++i) {
            const int h = lp.basic_head(i);
            if (h < 0 || h >= P_.n || !int_[h]) continue;
            const double f = x[h] - std::floor(x[h]);
            if (f >= par_.gomory_min_frac && f <= 1 - par_.gomory_min_frac) cand.push_back({i, f * (1 - f)});
        }
        std::stable_sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
        if ((int)cand.size() > par_.gomory_rows) cand.resize(par_.gomory_rows);
        TableauRow row;
        for (const Cand& c : cand) {
            if (!lp.tableau_row(c.pos, row)) continue;
            Cut cut;
            if (from_row(lp, row, cut) && cut.efficacy(x.data()) >= par_.min_efficacy) out.push_back(std::move(cut));
        }
        return out;
    }

    // the GMI cut of one tableau row
    bool from_row(const LpRelaxation& lp, const TableauRow& row, Cut& out) {
        const double beta = row.value;
        const double f0 = beta - std::floor(beta);
        if (f0 < par_.gomory_min_frac || f0 > 1 - par_.gomory_min_frac) return false;
        const size_t K = row.coef.size();
        g_.resize(K);
        int ncols = 0, rank = 1;
        for (size_t k = 0; k < K; ++k) {
            const double a = row.at_upper[k] ? -row.coef[k] : row.coef[k];
            if (std::fabs(a) > 1e8) return false;
            const bool isint = row.kind[k] == 0 && int_[row.index[k]];
            double g;
            if (isint) {
                const double fk = a - std::floor(a);
                g = fk <= f0 ? fk / f0 : (1 - fk) / (1 - f0);
            } else {
                g = a >= 0 ? a / f0 : -a / (1 - f0);
            }
            g_[k] = g;
            if (!(g > 1e-12)) continue;
            if (row.kind[k] == 0) ++ncols;
            else if (row.index[k] >= lp.base_rows()) rank = std::max(rank, 1 + lp.cut_rank(row.index[k]));
        }
        if (rank > par_.gomory_max_rank) return false;
        if (ncols > cap_) return false;   // too dense before the logicals add more
        const std::vector<double>& lb = lp.lbs();
        const std::vector<double>& ub = lp.ubs();
        double cst = 0.0;
        // sum g_k v'_k >= 1  ->  pi'x >= 1 - const; v = bound + v' (lower) or bound - v' (upper)
        for (size_t k = 0; k < K; ++k) {
            if (!(g_[k] > 1e-12) || row.kind[k] != 0) continue;
            const int j = row.index[k];
            if (row.at_upper[k] ? !std::isfinite(ub[j]) : !std::isfinite(lb[j])) return clear(false);
            const double g = g_[k];
            cst += row.at_upper[k] ? g * ub[j] : -g * lb[j];
            add(dense_, j, row.at_upper[k] ? -g : g);
        }
        for (size_t k = 0; k < K; ++k) {
            if (!(g_[k] > 1e-12) || row.kind[k] != 1) continue;
            const int r = row.index[k];
            double sig, rhs, slo, shi;
            lp.logical_info(r, sig, rhs, slo, shi);
            const bool up = row.at_upper[k];
            if (up && !std::isfinite(shi)) return clear(false);
            const double g = g_[k];
            // upper: v' = s_hi - s = s_hi - sigma rhs + sigma a'x; lower: v' = sigma rhs - sigma a'x - s_lo
            const double w = up ? g * sig : -g * sig;
            cst += up ? g * (shi - sig * rhs) : g * (sig * rhs - slo);
            if (r < lp.base_rows()) {
                for (int e = P_.rstart[r]; e < P_.rstart[r + 1]; ++e) add(tmp_, P_.col[e], P_.val[e] * w);
            } else {
                pending_.push_back({r, w});
            }
        }
        for (int j : touched_) dense_[j] += tmp_[j], tmp_[j] = 0.0;   // (A_base' w as one product, then added)
        for (const auto& [r, w] : pending_) {
            const LpRow& cr = lp.cut_row(r);
            for (size_t t = 0; t < cr.cols.size(); ++t) add(dense_, cr.cols[t], w * cr.coef[t]);
        }
        pending_.clear();
        std::sort(touched_.begin(), touched_.end());
        std::vector<int> cols;
        std::vector<double> coef;
        for (int j : touched_)
            if (dense_[j] != 0.0) cols.push_back(j), coef.push_back(dense_[j]);
        clear(true);
        if (cols.empty() || (int)cols.size() > cap_) return false;
        out.origin = "gomory";
        if (!finish_cut(lb.data(), ub.data(), std::move(cols), std::move(coef), 1.0 - cst, par_, out)) return false;
        out.rank = rank;
        return true;
    }

private:
    const MipModel& P_;
    CutParams par_;
    const std::vector<char>& int_;
    int cap_ = 0;
    std::vector<double> dense_, tmp_, g_;
    std::vector<char> mark_;
    std::vector<int> touched_;
    std::vector<std::pair<int, double>> pending_;

    void add(std::vector<double>& v, int j, double a) {
        if (!mark_[j]) mark_[j] = 1, touched_.push_back(j);
        v[j] += a;
    }
    bool clear(bool r) {
        for (int j : touched_) dense_[j] = 0.0, tmp_[j] = 0.0, mark_[j] = 0;
        touched_.clear(), pending_.clear();
        return r;
    }
};

// -------------------------------------------------------- knapsack covers
// cuts.cover_cuts: extended covers from one-sided rows over binaries, the
// columns fixed by lb == ub moved to the right-hand side (valid for [lb, ub])
inline std::vector<Cut> cover_cuts(const MipModel& P, const double* x, const double* lb, const double* ub,
                                   const CutParams& par, int max_rows = 2000) {
    std::vector<Cut> out;
    const int n = P.n;
    std::vector<char> binary(n);
    bool any = false;
    for (int j = 0; j < n; ++j) {
        binary[j] = P.integer[j] && lb[j] >= 0 && ub[j] <= 1;
        any |= binary[j] && std::fabs(x[j] - std::nearbyint(x[j])) > 1e-6;
    }
    if (!any) return out;
    const Csc& C = P.csc();
    std::vector<char> rmark(P.m, 0);
    for (int j = 0; j < n; ++j)
        if (binary[j] && std::fabs(x[j] - std::nearbyint(x[j])) > 1e-6)
            for (int e = C.start[j]; e < C.start[j + 1]; ++e) rmark[C.row[e]] = 1;
    std::vector<int> cols, order, Cs;
    std::vector<double> a, xs, w, key;
    std::vector<char> neg, inC;
    int nrows = 0;
    for (int i = 0; i < P.m && nrows < max_rows; ++i) {
        if (!rmark[i]) continue;
        ++nrows;
        for (int side = 0; side < 2; ++side) {
            const double sgn = side == 0 ? 1.0 : -1.0;
            const double b = side == 0 ? P.row_hi[i] : -P.row_lo[i];
            if (!std::isfinite(b)) continue;
            bool ok = true;
            double fixed_act = 0.0;
            cols.clear(), a.clear();
            for (int e = P.rstart[i]; e < P.rstart[i + 1]; ++e) {
                const int j = P.col[e];
                const bool fx = lb[j] == ub[j];
                if (!(binary[j] || fx)) {
                    ok = false;
                    break;
                }
                if (fx) fixed_act += sgn * P.val[e] * lb[j];
                else cols.push_back(j), a.push_back(sgn * P.val[e]);
            }
            if (!ok || cols.size() < 2) continue;
            double bb = b - fixed_act;
            const size_t k = cols.size();
            neg.assign(k, 0), xs.resize(k), w.resize(k), key.resize(k);
            double wsum = 0.0, negsum = 0.0;
            for (size_t t = 0; t < k; ++t) {
                neg[t] = a[t] < 0;
                xs[t] = neg[t] ? 1 - x[cols[t]] : x[cols[t]];
                w[t] = std::fabs(a[t]);
                wsum += w[t];
                if (neg[t]) negsum += a[t];
            }
            bb += -negsum;   // b' = b - sum_{a<0} a
            if (bb < 0 || wsum <= bb + 1e-9) continue;
            order.resize(k);
            for (size_t t = 0; t < k; ++t) order[t] = (int)t, key[t] = (1 - xs[t]) / w[t];
            std::stable_sort(order.begin(), order.end(), [&](int p, int q) { return key[p] < key[q]; });
            double tot = 0.0;
            Cs.clear();
            for (int t : order) {
                Cs.push_back(t);
                tot += w[t];
                if (tot > bb + 1e-9) break;
            }
            if (tot <= bb + 1e-9) continue;
            double slack = 0.0, amax = 0.0;
            for (int t : Cs) slack += 1 - xs[t], amax = std::max(amax, w[t]);
            if (slack >= 1 - 1e-6) continue;   // not violated
            inC.assign(k, 0);
            for (int t : Cs) inC[t] = 1;
            std::vector<int> S(Cs);
            for (size_t t = 0; t < k; ++t)
                if (w[t] >= amax && !inC[t]) S.push_back((int)t);
            // sum_S xs_k <= |C| - 1 as -sum ... >= 1 - |C|
            std::vector<int> cc;
            std::vector<double> cf;
            double rhs = 1.0 - (double)Cs.size();
            for (int t : S) {
                cc.push_back(cols[t]), cf.push_back(neg[t] ? 1.0 : -1.0);
                rhs += neg[t];
            }
            Cut c;
            c.origin = "cover";
            if (finish_cut(lb, ub, std::move(cc), std::move(cf), rhs, par, c) && c.efficacy(x) >= par.min_efficacy)
                out.push_back(std::move(c));
        }
    }
    return out;
}

// ----------------------------------------------------------------- c-MIR
// Variable bounds x_j >= d y_k + e (vlb) and x_j <= d y_k + e (vub) of
// continuous columns, read off two-entry rows over a continuous and an
// integer column (cuts.variable_bounds); k = -1: none
struct VarBounds {
    std::vector<int> vlb_k, vub_k;
    std::vector<double> vlb_d, vlb_e, vub_d, vub_e;
};

inline VarBounds variable_bounds(const MipModel& P) {
    const int n = P.n;
    VarBounds vb{std::vector<int>(n, -1), std::vector<int>(n, -1), std::vector<double>(n, 0.0),
                 std::vector<double>(n, 0.0), std::vector<double>(n, 0.0), std::vector<double>(n, 0.0)};
    for (int i = 0; i < P.m; ++i) {
        if (P.row_len(i) != 2) continue;
        const int s0 = P.rstart[i];
        const int c0 = P.col[s0], c1 = P.col[s0 + 1];
        const double a0 = P.val[s0], a1 = P.val[s0 + 1];
        if ((bool)P.integer[c0] == (bool)P.integer[c1]) continue;
        const bool i0 = P.integer[c0];
        const int j = i0 ? c1 : c0, k = i0 ? c0 : c1;
        const double aj = i0 ? a1 : a0, ak = i0 ? a0 : a1;
        for (int side = 0; side < 2; ++side) {
            const double bound = side == 0 ? P.row_hi[i] : P.row_lo[i];
            if (!std::isfinite(bound)) continue;
            const double d = -ak / aj, e = bound / aj;
            const bool upper = (aj > 0) == (side == 0);   // aj x + ak y <= hi with aj > 0: x <= ...
            if (upper && vb.vub_k[j] < 0) vb.vub_k[j] = k, vb.vub_d[j] = d, vb.vub_e[j] = e;
            else if (!upper && vb.vlb_k[j] < 0) vb.vlb_k[j] = k, vb.vlb_d[j] = d, vb.vlb_e[j] = e;
        }
    }
    return vb;
}

namespace detail {

// an insertion-ordered sparse accumulator over columns
class SparseAcc {
public:
    explicit SparseAcc(int n) : pos_(n, -1) {}
    void add(int j, double v) {
        if (pos_[j] < 0) pos_[j] = (int)keys_.size(), keys_.push_back(j), vals_.push_back(0.0);
        vals_[pos_[j]] += v;
    }
    const std::vector<int>& keys() const { return keys_; }
    const std::vector<double>& vals() const { return vals_; }
    void clear() {
        for (int j : keys_) pos_[j] = -1;
        keys_.clear(), vals_.clear();
    }

private:
    std::vector<int> pos_, keys_;
    std::vector<double> vals_;
};

}  // namespace detail

// cuts._cmir_from_row: the best c-MIR of coef'x <= rhs (bound substitution
// to the nearest simple or variable bound, integers complemented to their
// nearer bound, MIR with divisors from the inner integers' |a|, the best
// one also halved up to three times); false when none is violated
class CmirSeparator {
public:
    CmirSeparator(const MipModel& P, const CutParams& par, const VarBounds* vb)
        : P_(P), par_(par), vb_(vb), intc_(P.n), dense_(P.n) {}

    bool from_row(const std::vector<int>& cols, const std::vector<double>& coef, double rhs, const double* x,
                  const double* lb, const double* ub, double& eff, Cut& out) {
        intc_.clear();
        wterms_.clear();
        double b = rhs;
        for (size_t t = 0; t < cols.size(); ++t) {
            const int j = cols[t];
            const double a = coef[t];
            if (P_.integer[j]) {
                intc_.add(j, a);
                continue;
            }
            const double xj = x[j], l = lb[j], u = ub[j];
            // options: (distance, kind); kind 0 lb, 1 ub, 2 vlb, 3 vub; ties prefer variable bounds
            int kind = -1;
            double kd = INFINITY;
            int kp = 2;
            auto consider = [&](double dist, int prio, int k) {
                const double key = dist - 1e-9 * (prio == 0);
                if (kind < 0 || key < kd || (key == kd && prio < kp)) kind = k, kd = key, kp = prio;
            };
            if (std::isfinite(l)) consider(xj - l, 1, 0);
            if (std::isfinite(u)) consider(u - xj, 1, 1);
            if (vb_ && vb_->vlb_k[j] >= 0) consider(xj - (vb_->vlb_d[j] * x[vb_->vlb_k[j]] + vb_->vlb_e[j]), 0, 2);
            if (vb_ && vb_->vub_k[j] >= 0) consider(vb_->vub_d[j] * x[vb_->vub_k[j]] + vb_->vub_e[j] - xj, 0, 3);
            if (kind < 0) return false;
            WTerm w;
            if (kind == 0) {
                b -= a * l;
                w = {a, -l, j, 1.0, -1, 0.0};
            } else if (kind == 1) {
                b -= a * u;
                w = {-a, u, j, -1.0, -1, 0.0};
            } else if (kind == 2) {
                const int k = vb_->vlb_k[j];
                const double d = vb_->vlb_d[j], e = vb_->vlb_e[j];
                intc_.add(k, a * d);
                b -= a * e;
                w = {a, -e, j, 1.0, k, -d};
            } else {
                const int k = vb_->vub_k[j];
                const double d = vb_->vub_d[j], e = vb_->vub_e[j];
                intc_.add(k, a * d);
                b -= a * e;
                w = {-a, e, j, -1.0, k, d};
            }
            wterms_.push_back(w);
        }
        ic_.clear(), ia_.clear();
        for (size_t t = 0; t < intc_.keys().size(); ++t)
            if (std::fabs(intc_.vals()[t]) > 1e-12) ic_.push_back(intc_.keys()[t]), ia_.push_back(intc_.vals()[t]);
        if (ic_.empty()) return false;
        const size_t ni = ic_.size();
        up_.resize(ni), az_.resize(ni);
        double bdot = 0.0;
        bool inner = false;
        cand_.clear();
        for (size_t t = 0; t < ni; ++t) {
            const int k = ic_[t];
            const double l = lb[k], u = ub[k], xv = x[k];
            up_[t] = std::isfinite(u) && (!std::isfinite(l) || u - xv < xv - l);
            if (!up_[t] && !std::isfinite(l)) return false;
            bdot += ia_[t] * (up_[t] ? u : l);
            az_[t] = up_[t] ? -ia_[t] : ia_[t];
            const double zs = up_[t] ? u - xv : xv - l;
            if (zs > 1e-6 && (u - l) - zs > 1e-6) inner = true, cand_.push_back(std::fabs(az_[t]));
        }
        b -= bdot;
        if (!std::isfinite(b) || !inner) return false;
        std::sort(cand_.begin(), cand_.end());
        cand_.erase(std::unique(cand_.begin(), cand_.end()), cand_.end());
        std::vector<double> deltas;
        for (double d : cand_)
            if (d > 1e-6) deltas.push_back(d);
        if (deltas.size() > 8) deltas.erase(deltas.begin(), deltas.end() - 8);
        deltas.push_back(1.0);
        double best = -1.0, bd = 0.0;
        bool found = false;
        for (double d : deltas) {
            double e;
            if (evaluate(d, b, x, lb, ub, e) && (!found || e > best)) best = e, bd = d, found = true, keep();
        }
        if (!found) return false;
        const double d0 = bd;
        for (double k : {2.0, 4.0, 8.0}) {
            double e;
            if (evaluate(d0 / k, b, x, lb, ub, e) && e > best) best = e, keep();
        }
        // pi'x <= bt  as  -pi'x >= -bt
        std::vector<double> neg(bpi_.size());
        for (size_t t = 0; t < bpi_.size(); ++t) neg[t] = -bpi_[t];
        out.origin = "cmir";
        if (!finish_cut(lb, ub, bcc_, std::move(neg), -bbt_, par_, out)) return false;
        eff = out.efficacy(x);
        return true;
    }

private:
    struct WTerm {
        double aw, cst;
        int j;
        double cj;   // w = cst + cj x_j (+ ck x_k)
        int k;
        double ck;
    };
    const MipModel& P_;
    CutParams par_;
    const VarBounds* vb_;
    detail::SparseAcc intc_, dense_;
    std::vector<WTerm> wterms_;
    std::vector<int> ic_, cc_, bcc_;
    std::vector<double> ia_, az_, cand_, pi_, bpi_;
    std::vector<char> up_;
    double bt_ = 0.0, bbt_ = 0.0;

    void keep() { bcc_ = cc_, bpi_ = pi_, bbt_ = bt_; }

    // cuts._mir and evaluate(): the MIR of sum a z + sum a_w w <= b divided by delta
    bool evaluate(double delta, double b, const double* x, const double* lb, const double* ub, double& eff) {
        const double bd = b / delta;
        const double f0 = bd - std::floor(bd);
        if (f0 < par_.gomory_min_frac || f0 > 1 - par_.gomory_min_frac) return false;
        dense_.clear();
        double bt = std::floor(bd);
        for (size_t t = 0; t < ic_.size(); ++t) {
            const double ad = az_[t] / delta;
            const double fl = std::floor(ad);
            const double g = fl + std::max(ad - fl - f0, 0.0) / (1 - f0);
            if (g == 0.0) continue;
            const int k = ic_[t];
            if (up_[t]) dense_.add(k, -g), bt -= g * ub[k];
            else dense_.add(k, g), bt += g * lb[k];
        }
        for (const WTerm& w : wterms_) {
            const double g = w.aw < 0 ? w.aw / (delta * (1 - f0)) : 0.0;
            if (g == 0.0) continue;
            bt -= g * w.cst;
            dense_.add(w.j, g * w.cj);
            if (w.k >= 0) dense_.add(w.k, g * w.ck);
        }
        cc_.clear(), pi_.clear();
        double act = 0.0, nrm = 0.0;
        for (size_t t = 0; t < dense_.keys().size(); ++t) {
            const double v = dense_.vals()[t];
            if (!(std::fabs(v) > 1e-12)) continue;
            cc_.push_back(dense_.keys()[t]), pi_.push_back(v);
            act += v * x[dense_.keys()[t]], nrm += v * v;
        }
        if (cc_.empty()) return false;
        nrm = std::sqrt(nrm);
        const double viol = act - bt;
        if (nrm <= 0 || viol <= 0) return false;
        bt_ = bt;
        eff = viol / nrm;
        return true;
    }
};

struct CmirOptions {
    int max_rows = 300, max_aggr = 5;
};

// cuts.cmir_cuts: from each tight row (side) holding fractional integers
// (or a continuous column with a variable bound on one), a path of up to
// max_aggr aggregations, each cancelling the continuous column farthest
// inside its bounds with the tight row of fewest entries through it; the
// most efficacious c-MIR of the path is kept. Ties among columns break by
// column index (the Python version iterates a set).
inline std::vector<Cut> cmir_cuts(const MipModel& P, const double* x, const double* lb, const double* ub,
                                  const CutParams& par, const VarBounds* vb, const CmirOptions& o,
                                  const Budget& deadline) {
    std::vector<Cut> out;
    const int m = P.m, n = P.n;
    std::vector<char> tight_hi(m), tight_lo(m), fracint(n);
    for (int i = 0; i < m; ++i) {
        double act = 0.0;
        for (int e = P.rstart[i]; e < P.rstart[i + 1]; ++e) act += P.val[e] * x[P.col[e]];
        const double hi = P.row_hi[i], lo = P.row_lo[i];
        tight_hi[i] = std::isfinite(hi) && hi - act <= 1e-6 * (1 + std::fabs(hi));
        tight_lo[i] = std::isfinite(lo) && act - lo <= 1e-6 * (1 + std::fabs(lo));
    }
    bool any = false;
    for (int j = 0; j < n; ++j) any |= (fracint[j] = P.integer[j] && std::fabs(x[j] - std::nearbyint(x[j])) > 1e-6);
    if (!any) return out;
    std::vector<char> seed(fracint);
    if (vb)
        for (int j = 0; j < n; ++j)
            if ((vb->vlb_k[j] >= 0 && fracint[vb->vlb_k[j]]) || (vb->vub_k[j] >= 0 && fracint[vb->vub_k[j]])) seed[j] = 1;
    const Csc& C = P.csc();
    std::vector<char> rmark(m, 0);
    for (int j = 0; j < n; ++j)
        if (seed[j])
            for (int e = C.start[j]; e < C.start[j + 1]; ++e) rmark[C.row[e]] = 1;
    std::vector<int> rows;
    for (int i = 0; i < m; ++i) {
        if (!rmark[i] || !(tight_hi[i] || tight_lo[i])) continue;
        if (vb && P.row_len(i) == 2) {   // a variable-bound row: a substitution, not a base
            const int s0 = P.rstart[i];
            if ((bool)P.integer[P.col[s0]] != (bool)P.integer[P.col[s0 + 1]]) continue;
        }
        rows.push_back(i);
    }
    if (rows.empty()) return out;
    std::stable_sort(rows.begin(), rows.end(), [&](int a, int b) { return P.row_len(a) < P.row_len(b); });
    if ((int)rows.size() > o.max_rows) rows.resize(o.max_rows);
    // continuous columns strictly inside every bound they could be substituted by
    std::vector<double> dist(n, 0.0);
    std::vector<char> inside(n, 0);
    for (int j = 0; j < n; ++j) {
        if (P.integer[j]) continue;
        double d = std::min(std::isfinite(lb[j]) ? x[j] - lb[j] : INFINITY, std::isfinite(ub[j]) ? ub[j] - x[j] : INFINITY);
        if (vb) {
            if (vb->vlb_k[j] >= 0) d = std::min(d, x[j] - (vb->vlb_d[j] * x[vb->vlb_k[j]] + vb->vlb_e[j]));
            if (vb->vub_k[j] >= 0) d = std::min(d, vb->vub_d[j] * x[vb->vub_k[j]] + vb->vub_e[j] - x[j]);
        }
        if (d > 1e-6 && std::isfinite(d)) inside[j] = 1, dist[j] = d;
    }
    CmirSeparator sep(P, par, vb);
    std::vector<double> dense(n, 0.0);
    std::vector<char> mark(n, 0);
    std::vector<int> touched, cols;
    std::vector<double> coef;
    std::vector<int> used;
    std::vector<std::pair<int, double>> colrows;
    for (int i : rows) {
        if (deadline.over()) break;
        add_work(4 * (long long)(P.rstart[i + 1] - P.rstart[i]) + 16);   // aggregation and the MIR's scan (estimate)
        for (int side = 0; side < 2; ++side) {
            double rhs;
            double sgn;
            if (side == 0) {
                if (!tight_hi[i]) continue;
                sgn = 1.0, rhs = P.row_hi[i];
            } else {
                if (!(tight_lo[i] && P.row_lo[i] != P.row_hi[i])) continue;
                sgn = -1.0, rhs = -P.row_lo[i];
            }
            used.assign(1, i);
            for (int e = P.rstart[i]; e < P.rstart[i + 1]; ++e) {
                const int j = P.col[e];
                if (!mark[j]) mark[j] = 1, touched.push_back(j);
                dense[j] += sgn * P.val[e];
            }
            bool have = false;
            double best_eff = 0.0;
            Cut best;
            for (int step = 0; step <= o.max_aggr; ++step) {
                std::sort(touched.begin(), touched.end());
                cols.clear(), coef.clear();
                for (int j : touched)
                    if (std::fabs(dense[j]) > 1e-12) cols.push_back(j), coef.push_back(dense[j]);
                Cut c;
                double eff;
                if (sep.from_row(cols, coef, rhs, x, lb, ub, eff, c) && (!have || eff > best_eff))
                    have = true, best_eff = eff, best = std::move(c);
                // aggregate along the continuous column farthest inside
                int jbest = -1;
                for (int j : cols)
                    if (inside[j] && (jbest < 0 || dist[j] > dist[jbest])) jbest = j;
                if (jbest < 0 || step == o.max_aggr) break;
                const double aj = dense[jbest];
                colrows.clear();
                for (int e = C.start[jbest]; e < C.start[jbest + 1]; ++e) colrows.push_back({C.row[e], C.val[e]});
                std::stable_sort(colrows.begin(), colrows.end(),
                                 [&](const auto& a, const auto& b) { return P.row_len(a.first) < P.row_len(b.first); });
                int pr = -1;
                double lam = 0.0, bound = 0.0;
                for (const auto& [r, v] : colrows) {
                    if (std::find(used.begin(), used.end(), r) != used.end()) continue;
                    const double l = -aj / v;
                    if (P.row_lo[r] == P.row_hi[r] && tight_hi[r]) {
                        pr = r, lam = l, bound = P.row_hi[r];
                        break;
                    }
                    if (l > 0 && tight_hi[r]) {
                        pr = r, lam = l, bound = P.row_hi[r];
                        break;
                    }
                    if (l < 0 && tight_lo[r]) {
                        pr = r, lam = l, bound = P.row_lo[r];
                        break;
                    }
                }
                if (pr < 0) break;
                for (int e = P.rstart[pr]; e < P.rstart[pr + 1]; ++e) {
                    const int j = P.col[e];
                    if (!mark[j]) mark[j] = 1, touched.push_back(j);
                    dense[j] += lam * P.val[e];
                }
                dense[jbest] = 0.0;   // exact cancellation
                rhs += lam * bound;
                used.push_back(pr);
            }
            for (int j : touched) dense[j] = 0.0, mark[j] = 0;
            touched.clear();
            if (have && best_eff >= par.min_efficacy) out.push_back(std::move(best));
        }
    }
    return out;
}

// ------------------------------------------------------------------- pool
// cuts.CutPool.select: the most efficacious cuts (ties: the later one
// first), skipping those seen before and near-parallel ones (|cos| >
// max_parallelism with a chosen cut); `seen` persists across rounds
class CutPool {
public:
    explicit CutPool(CutParams par = {}) : par_(par) {}
    void set_max_parallelism(double v) { par_.max_parallelism = v; }

    // lb/ub given: HiGHS's score (HighsCutPool::separate): the violation over
    // the active entries' count times their norm (an entry at the bound that
    // minimises its contribution to the violated side is inactive), and only
    // the cuts within min_score_factor_ of the best score seen (adapted as HiGHS)
    // Store (HiGHS's cut pool): generated cuts that were not selected stay,
    // and every later call offers the violated ones again with its fresh
    // cuts; one not violated for store_age_limit calls leaves. (Without it
    // a round kept 1-2 of mik's 225 candidates and dropped the rest; HiGHS
    // with mip_pool_age_limit=0: 5.5 k -> 19 k nodes.) A selected cut leaves
    // the store: the LP (and its aged-row stash) has it.
    void set_store(bool on, int age_limit = 30, size_t limit = 10000) {
        store_on_ = on, store_age_limit_ = age_limit, store_limit_ = limit;
    }
    size_t stored() const { return store_.size(); }
    long long store_hits() const { return store_hits_; }

    std::vector<Cut> select(std::vector<Cut>& fresh, const std::vector<double>& x, int max_cuts,
                            const double* lb = nullptr, const double* ub = nullptr) {
        if (!store_on_) return select_from(fresh, x, max_cuts, lb, ub);
        // candidates: the fresh cuts, then the stored ones violated at x
        std::vector<Cut> cand;
        cand.reserve(fresh.size());
        for (Cut& c : fresh) cand.push_back(c);
        const size_t nfresh = cand.size();
        {
            size_t w = 0;
            for (size_t k = 0; k < store_.size(); ++k) {
                if (store_[k].violation(x.data()) > 1e-6) {
                    cand.push_back(std::move(store_[k]));
                    continue;
                }
                if (++store_age_[k] > store_age_limit_) {
                    store_keys_.erase(make_key(store_[k]));
                    continue;
                }
                if (w != k) store_[w] = std::move(store_[k]), store_age_[w] = store_age_[k];
                ++w;
            }
            store_.resize(w), store_age_.resize(w);
        }
        std::vector<int> chosen_idx;
        std::vector<Cut> out = select_from(cand, x, max_cuts, lb, ub, &chosen_idx);
        std::vector<char> chosen(cand.size(), 0);
        for (int k : chosen_idx) chosen[k] = 1;
        for (size_t k = 0; k < cand.size(); ++k) {
            if (chosen[k]) {
                if (k >= nfresh) ++store_hits_, store_keys_.erase(make_key(cand[k]));
                continue;
            }
            if (k < nfresh) {   // a fresh cut not taken: stored once
                Key key = make_key(cand[k]);
                if (seen_.count(key) || !store_keys_.insert(key).second) continue;
            }
            store_.push_back(std::move(cand[k])), store_age_.push_back(0);
        }
        if (store_.size() > store_limit_) {   // the oldest leave
            const size_t drop = store_.size() - store_limit_;
            for (size_t k = 0; k < drop; ++k) store_keys_.erase(make_key(store_[k]));
            store_.erase(store_.begin(), store_.begin() + (long)drop);
            store_age_.erase(store_age_.begin(), store_age_.begin() + (long)drop);
        }
        return out;
    }

    std::vector<Cut> select_from(std::vector<Cut>& cuts, const std::vector<double>& x, int max_cuts,
                                 const double* lb = nullptr, const double* ub = nullptr,
                                 std::vector<int>* chosen_out = nullptr) {
        std::vector<std::pair<double, int>> scored;
        size_t keep = cuts.size();
        if (lb && ub) {
            const double tol = 1e-6;
            for (size_t k = 0; k < cuts.size(); ++k) {
                const Cut& c = cuts[k];
                const double viol = c.violation(x.data());
                if (!(viol > tol)) continue;
                double nrm = 0.0;
                int nact = 0;
                for (size_t t = 0; t < c.cols.size(); ++t) {
                    const int j = c.cols[t];
                    const double a = c.coef[t];
                    // a.x >= rhs: a > 0 helps the violation below ub, a < 0 above lb
                    if ((a > 0 && x[j] < ub[j] - tol) || (a < 0 && x[j] > lb[j] + tol)) nrm += a * a, ++nact;
                }
                if (nact == 0) continue;
                scored.push_back({viol / (nact * std::sqrt(nrm)), (int)k});
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second > b.second;
            });
            if (scored.empty()) return {};
            best_score_ = std::max(best_score_, scored[0].first);
            const double min_score = min_score_factor_ * best_score_;
            size_t num = 0;
            while (num < scored.size() && scored[num].first >= min_score) ++num;
            const size_t lower = scored.size() / 20, upper = scored.size() - 1;
            if (num <= lower) {
                num = std::max<size_t>(scored.size() / 2, 1);
                min_score_factor_ = scored[num - 1].first / best_score_;
            } else if (num > upper) {
                min_score_factor_ = scored[upper].first / best_score_;
            }
            keep = num;
            sel_trace_[0] += (long long)(scored.size() - keep);   // below the score threshold
            scored.resize(keep);
        } else {
            for (size_t k = 0; k < cuts.size(); ++k) scored.push_back({cuts[k].efficacy(x.data()), (int)k});
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second > b.second;
            });
        }
        const bool by_score = lb && ub;
        std::vector<int> chosen;
        std::vector<double> norms;
        if ((int)dense_.size() < (int)x.size()) dense_.assign(x.size(), 0.0);
        for (const auto& [eff, k] : scored) {
            if ((int)chosen.size() >= max_cuts) break;
            if (by_score ? cuts[k].efficacy(x.data()) < par_.min_efficacy : eff < par_.min_efficacy) {
                ++sel_trace_[1];
                if (by_score) continue;
                break;
            }
            const Cut& c = cuts[k];
            Key key = make_key(c);
            if (seen_.count(key)) {
                ++sel_trace_[2];
                continue;
            }
            double nc = 0.0;
            for (double a : c.coef) nc += a * a;
            nc = std::sqrt(nc);
            for (size_t t = 0; t < c.cols.size(); ++t) dense_[c.cols[t]] = c.coef[t];
            const double lim = par_.max_parallelism * nc;
            bool parallel = false;
            for (size_t q = 0; q < chosen.size() && !parallel; ++q) {
                const Cut& d = cuts[chosen[q]];
                double dot = 0.0;
                for (size_t t = 0; t < d.cols.size(); ++t) dot += d.coef[t] * dense_[d.cols[t]];
                parallel = std::fabs(dot) > lim * norms[q];
            }
            for (int j : c.cols) dense_[j] = 0.0;
            if (parallel) {
                ++sel_trace_[3];
                continue;
            }
            seen_.insert(key);
            chosen.push_back(k);
            norms.push_back(nc);
        }
        std::vector<Cut> out;
        for (int k : chosen) out.push_back(cuts[k]);
        if (chosen_out) *chosen_out = chosen;
        return out;
    }

    // selection drops since the last call: below score, efficacy, seen, parallel
    long long sel_trace_[4] = {0, 0, 0, 0};

private:
    bool store_on_ = false;
    int store_age_limit_ = 30;
    size_t store_limit_ = 10000;
    std::vector<Cut> store_;
    std::vector<int> store_age_;
    long long store_hits_ = 0;
    // A cut's identity for duplicate tests: a 64-bit hash of its entries
    // by column, coefficients and rhs rounded to 1e-9 (a collision only
    // drops a cut as a duplicate). It was a std::set of the sorted entry
    // vectors, each key built by sorting: 18 % of nu25-pr12's root.
    using Key = unsigned long long;
    static double r9(double v) { return std::nearbyint(v * 1e9) / 1e9; }
    static Key mix(Key h, Key v) {
        v *= 0x9E3779B97F4A7C15ull;
        v ^= v >> 32;
        h ^= v + 0x632BE59BD9B4E019ull + (h << 6) + (h >> 2);
        return h;
    }
    static Key bits(double v) {
        v = r9(v);
        if (v == 0.0) v = 0.0;   // -0 as 0
        Key b;
        std::memcpy(&b, &v, sizeof b);
        return b;
    }
    static Key make_key(const Cut& c) {
        if (c.pool_key == 0) c.pool_key = compute_key(c) | 1ull;   // never 0 once set
        return c.pool_key;
    }
    static Key compute_key(const Cut& c) {
        const size_t L = c.cols.size();
        Key h = mix(0xCBF29CE484222325ull, (Key)L);
        bool sorted = true;
        for (size_t t = 1; t < L && sorted; ++t) sorted = c.cols[t - 1] < c.cols[t];
        if (sorted) {
            for (size_t t = 0; t < L; ++t) h = mix(mix(h, (Key)(unsigned)c.cols[t]), bits(c.coef[t]));
        } else {
            std::vector<int> o(L);
            std::iota(o.begin(), o.end(), 0);
            std::sort(o.begin(), o.end(), [&](int a, int b) { return c.cols[a] < c.cols[b]; });
            for (int t : o) h = mix(mix(h, (Key)(unsigned)c.cols[t]), bits(c.coef[t]));
        }
        return mix(h, bits(c.rhs));
    }
    CutParams par_;
    double best_score_ = 0.0, min_score_factor_ = 0.9;
    std::unordered_set<Key> seen_, store_keys_;
    std::vector<double> dense_;
};

}  // namespace fedmip
