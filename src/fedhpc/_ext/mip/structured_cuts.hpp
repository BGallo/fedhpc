// Root separators using only original model rows and global variable bounds.
// Each row side is oriented as a*x <= b. No inferred graph edge, LP value
// or local bound is used as a premise of an inequality.
#pragma once
#include "cuts.hpp"
#include <tuple>

namespace fedmip {

class StructuredCuts {
    struct Link {
        int gate = -1;
        bool complement = false;
        double cap = 0;
    };
    struct Side {
        int row, sign;
        double rhs;
    };
    struct Term {
        int col;
        double a;
    };
    struct Mix {
        int shared, dir;
        double step; // zero groups binary thresholds of different heights
        int gate, sign;
        double height, offset;
    };
    const MipModel& P;
    std::vector<Link> links;
    std::vector<Side> sides;
    std::vector<Mix> mix;
    bool flow, network, mixing;
    static constexpr int max_width = 64, limit = 64;

    void inspect_pair(Side s) {
        int e = P.rstart[s.row], f = e + 1;
        if (P.integer[P.col[e]]) std::swap(e, f);
        const int j = P.col[e], z = P.col[f];
        if (P.integer[j] || !P.integer[z]) return;
        const double a = s.sign * P.val[e], c = s.sign * P.val[f];
        if (!a || !c || !std::isfinite(a) || !std::isfinite(c)) return;
        // y <= U*z or y <= U*(1-z). Exact zero at the off state is essential.
        if ((flow || network) && P.binary(z) && a > 0 && P.lb[j] >= 0 &&
            ((c < 0 && s.rhs == 0) || (c > 0 && s.rhs == c))) {
            const double u = std::nextafter(std::fabs(c) / a, INFINITY);
            if (u > 0 && u <= 1e10) {
                if (links.empty()) links.resize(P.n);
                if (links[j].gate < 0 || u < links[j].cap) links[j] = {z, c > 0, u};
            }
        }
        if (!mixing) return;
        // t = dir*(x_j-base) >= 0, t + d*sign*z >= b.
        const int dir = a < 0 ? 1 : -1, sign = c < 0 ? 1 : -1;
        const double base = dir > 0 ? P.lb[j] : P.ub[j];
        if (!(std::fabs(base) <= 1e8)) return;
        const long double d = std::fabs((long double)c) / std::fabs(a);
        if (!(d >= 1e-7 && d <= 1e8)) return;
        const long double b = ((long double)a * base - s.rhs) / std::fabs(a);
        if (P.binary(z)) {
            // If the relaxing literal is off then t >= h. Otherwise t >= 0.
            const long double h = b + (sign < 0 ? d : 0);
            if (h > 1e-7 && h <= 1e8) mix.push_back({j, dir, 0, z, sign, (double)h, sign > 0 ? 1.0 : 0.0});
        } else if (std::fabs(a) == 1 && std::fabs(b / d) <= 1e6) {
            // Equal, exactly represented steps for general integers.
            const long double k = std::ceil(b / d), h = b - (k - 1) * d;
            if (h > 1e-7 && h <= d) mix.push_back({j, dir, (double)d, z, sign, (double)h, (double)k});
        }
    }

    struct Output {
        const MipModel& p;
        const double* x;
        const CutParams& par;
        std::vector<Cut> cuts;

        // A gate may control multiple arcs. Merge before efficacy and pooling.
        void emit(const char* origin, std::vector<Term> terms, double rhs) {
            if (cuts.size() >= limit || !std::isfinite(rhs)) return;
            std::sort(terms.begin(), terms.end(), [](Term a, Term b) { return a.col < b.col; });
            std::vector<int> cols;
            std::vector<double> coef;
            for (Term t : terms) {
                if (!std::isfinite(t.a)) return;
                if (!cols.empty() && cols.back() == t.col)
                    coef.back() += t.a;
                else
                    cols.push_back(t.col), coef.push_back(t.a);
            }
            Cut cut;
            cut.origin = origin;
            if (finish_cut(p.lb.data(), p.ub.data(), std::move(cols), std::move(coef), rhs, par, cut) &&
                cut.efficacy(x) >= par.min_efficacy)
                cuts.push_back(std::move(cut));
        }
    };

    void separate_mix(Output& out, const Budget& budget) const {
        // t >= h_i*w_i for binary w_i. For general integer w_i,
        // t >= h_i + step*(w_i-1). Write t=q*step+r, then
        // w_i <= q + [h_i <= r]. Thus sum (h_i-h_prev)*w_i <= t
        // for any increasing chain. At the LP point use suffix maxima
        // of positive w_i to maximize this sum over all subsequences.
        std::vector<const Mix*> chain;
        for (size_t i = 0; i < mix.size() && out.cuts.size() < limit;) {
            if (budget.over()) return;
            const auto& m = mix[i];
            size_t end = i + 1;
            while (end < mix.size() && key(mix[end]) == key(m)) ++end;
            add_work(10 * (end - i));
            chain.clear();
            double best = 0;
            for (size_t k = end; k-- > i;) {
                const auto& a = mix[k];
                const double w = a.offset - a.sign * out.x[a.gate];
                if (w > best) {
                    best = w;
                    if (!chain.empty() && chain.back()->height == a.height) chain.pop_back();
                    chain.push_back(&a);
                }
            }
            i = end;
            if (chain.size() < 2 || chain.size() > max_width) continue;
            std::vector<Term> terms{{m.shared, (double)m.dir}};
            long double rhs = m.dir > 0 ? P.lb[m.shared] : -P.ub[m.shared];
            double prev = 0;
            for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
                const auto& a = **it;
                const double delta = a.height - prev;
                terms.push_back({a.gate, delta * a.sign});
                rhs += (long double)delta * a.offset;
                prev = a.height;
            }
            // Extend a common-step chain to height d using w_last-1.
            const auto& last = *chain.front();
            if (m.step > prev && last.offset - last.sign * out.x[last.gate] > 1) {
                terms.back().a += (m.step - prev) * last.sign;
                rhs += (long double)(m.step - prev) * (last.offset - 1);
            }
            out.emit("mixing", std::move(terms), std::nextafter((double)rhs, -INFINITY));
        }
    }
    static std::tuple<int, int, double> key(const Mix& m) { return std::make_tuple(m.shared, m.dir, m.step); }

    struct Arc {
        int col;
        double a, cap, value;
    };
    void flow_cover(Output& out, const std::vector<Term>& row, double b) const {
        if (b <= 0 || b > 1e10) return;
        std::vector<Arc> arcs;
        std::vector<Term> other;
        for (Term t : row) {
            if (t.a < 0) {
                other.push_back({t.col, -t.a});
                continue;
            }
            const Link& l = links[t.col];
            if (l.gate < 0) continue; // drop nonnegative non-cover flows
            const double u = std::nextafter(l.cap * t.a, INFINITY);
            if (!(u > 0 && u <= 1e10)) return;
            arcs.push_back({t.col, t.a, u, out.x[t.col] / l.cap});
        }
        // Prefer arcs carrying a large fraction of capacity. For a cover
        // with excess lambda, the penalty for closing a set S is bounded
        // by max(0, sum_S U - lambda). Keep opposing flows on the RHS.
        std::sort(arcs.begin(), arcs.end(), [](Arc a, Arc b) { return a.value > b.value; });
        long double excess = -b;
        for (size_t k = 0; k < arcs.size(); ++k) {
            excess += arcs[k].cap;
            if (excess <= 1e-7) continue;
            long double rhs = -b;
            auto terms = other;
            bool lifted = false;
            for (size_t i = 0; i <= k; ++i) {
                const auto& arc = arcs[i];
                terms.push_back({arc.col, -arc.a});
                const auto& l = links[arc.col];
                const double lift = std::nextafter((double)(arc.cap - excess), -INFINITY);
                if (lift <= 0) continue;
                lifted = true;
                terms.push_back({l.gate, l.complement ? -lift : lift});
                if (!l.complement) rhs += lift;
            }
            if (!lifted) break;
            out.emit("flow_cover", std::move(terms), std::nextafter((double)rhs, -INFINITY));
            if (out.cuts.size() >= limit) return;
        }
    }

    void cutset(Output& out, const std::vector<Term>& row, double rhs) const {
        // After dropping nonnegative outflows, the inflows supply D. Each gated
        // inflow may be kept at its actual value or replaced by min(U,D)*z:
        // a selected arc of capacity >= D covers D by itself when open.
        if (!(rhs < -1e-7 && rhs >= -1e10)) return;
        long double demand = -rhs;
        std::vector<Arc> arcs;
        std::vector<Term> free_flows;
        long double available = 0;
        for (Term t : row) {
            if (t.a > 0) continue;
            const auto& l = links[t.col];
            if (l.gate < 0) {
                free_flows.push_back({t.col, -t.a});
                available += (long double)(-t.a) * P.ub[t.col];
                continue;
            }
            const double cap = std::nextafter(-t.a * l.cap, INFINITY);
            if (!(cap > 0 && cap <= 1e10)) return;
            arcs.push_back({t.col, -t.a, cap, l.complement ? 1 - out.x[l.gate] : out.x[l.gate]});
        }
        if (arcs.empty()) return;
        std::sort(arcs.begin(), arcs.end(), [](Arc a, Arc b) { return a.value > b.value; });
        // Give a prefix of the most open gates its full capacity. Limit the
        // number of residual demands tested for high-degree balance rows.
        for (size_t i = 0; i < arcs.size() && i < 8 && demand > 1e-7; ++i) {
            auto terms = free_flows;
            double b = std::nextafter((double)demand, -INFINITY);
            const double d = b;
            bool truncated = false;
            for (size_t k = i; k < arcs.size(); ++k) {
                const auto& a = arcs[k];
                const auto& l = links[a.col];
                if (d * a.value < a.a * out.x[a.col] && a.cap > d) {
                    terms.push_back({l.gate, l.complement ? -d : d});
                    if (l.complement) b -= d;
                    truncated = true;
                } else
                    terms.push_back({a.col, a.a});
            }
            if (truncated) out.emit("network", std::move(terms), b);

            // A second projection counts how many of the largest remaining arcs
            // are necessary even with every unlinked supply at its upper bound.
            long double remain = demand - available;
            if (remain > 1e-7) {
                std::vector<double> caps;
                std::vector<Term> gates;
                int need = 0;
                for (size_t k = i; k < arcs.size(); ++k) {
                    const auto& l = links[arcs[k].col];
                    caps.push_back(arcs[k].cap);
                    gates.push_back({l.gate, l.complement ? -1.0 : 1.0});
                    if (l.complement) --need;
                }
                std::sort(caps.begin(), caps.end(), std::greater<double>());
                for (double cap : caps) {
                    if (remain <= 1e-7) break;
                    remain -= cap;
                    ++need;
                }
                out.emit("network", std::move(gates), need);
            }
            if (out.cuts.size() >= limit) return;
            demand -= arcs[i].cap;
        }
    }

    void append(Side s, std::vector<Term>& row) const {
        for (int e = P.rstart[s.row]; e < P.rstart[s.row + 1]; ++e) row.push_back({P.col[e], s.sign * P.val[e]});
    }
    void balances(Output& out, const Budget& budget) const {
        // Cache one earlier side per orientation for each internal arc.
        // This bounds pair exploration even on high-degree columns.
        std::vector<int> last(network ? 2 * (size_t)P.n : 0, -1);
        std::vector<Term> row, pair;
        int pairs = 0;
        for (int i = 0; i < (int)sides.size(); ++i) {
            if (out.cuts.size() >= limit || budget.over()) return;
            const Side s = sides[i];
            row.clear();
            append(s, row);
            add_work(10 * row.size() * row.size());
            if (flow) flow_cover(out, row, s.rhs);
            if (!network) continue;
            cutset(out, row, s.rhs);
            if (pairs >= 2048) continue;
            for (Term t : row) {
                const size_t slot = 2 * (size_t)t.col + (t.a > 0);
                const int prev = last[slot ^ 1];
                last[slot] = i;
                if (prev < 0 || sides[prev].row == s.row || pairs >= 2048) continue;
                const Side other = sides[prev];
                if (s.rhs + other.rhs >= 0 || P.row_len(other.row) + row.size() > max_width) continue;
                ++pairs;
                pair = row;
                append(other, pair);
                add_work(10 * pair.size() * pair.size());
                std::sort(pair.begin(), pair.end(), [](Term a, Term b) { return a.col < b.col; });
                // Cancel exactly opposite coefficients. Reject any other
                // overlap rather than dropping a small nonzero residual.
                size_t n = 0;
                bool ok = true;
                for (size_t k = 0; k < pair.size(); ++k) {
                    if (k + 1 < pair.size() && pair[k].col == pair[k + 1].col) {
                        if (pair[k].a != -pair[k + 1].a) {
                            ok = false;
                            break;
                        }
                        ++k;
                    } else
                        pair[n++] = pair[k];
                }
                if (!ok) continue;
                pair.resize(n);
                cutset(out, pair, std::nextafter(s.rhs + other.rhs, INFINITY));
                if (out.cuts.size() >= limit || budget.over()) return;
            }
        }
    }

public:
    StructuredCuts(const MipModel& p, bool fc, bool net, bool mx, const Budget& budget)
        : P(p), flow(fc), network(net), mixing(mx) {
        if ((!flow && !network && !mixing) || budget.over()) return;
        for (int i = 0; i < P.m; ++i) {
            if ((i & 255) == 0 && budget.over()) {
                mix.clear();
                return;
            }
            if (P.row_len(i) != 2) continue;
            if (std::isfinite(P.row_hi[i])) inspect_pair({i, 1, P.row_hi[i]});
            if (std::isfinite(P.row_lo[i])) inspect_pair({i, -1, -P.row_lo[i]});
        }
        add_work(4LL * P.m + 20LL * (long long)mix.size());
        std::sort(mix.begin(), mix.end(), [](const Mix& a, const Mix& b) {
            return std::make_tuple(key(a), a.height, a.gate) < std::make_tuple(key(b), b.height, b.gate);
        });
        if (links.empty()) return;
        for (int i = 0; i < P.m && sides.size() < 16000; ++i) {
            if ((i & 255) == 0 && budget.over()) break;
            if (P.row_len(i) < 1 || P.row_len(i) > max_width) continue;
            bool ok = true;
            for (int e = P.rstart[i]; e < P.rstart[i + 1]; ++e) {
                const int j = P.col[e];
                if (P.binary(j) || !(P.lb[j] >= 0) || !std::isfinite(P.val[e])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            if (std::isfinite(P.row_hi[i])) sides.push_back({i, 1, P.row_hi[i]});
            if (std::isfinite(P.row_lo[i])) sides.push_back({i, -1, -P.row_lo[i]});
        }
    }

    std::vector<Cut> separate(const double* x, const CutParams& par, const Budget& budget) const {
        Output out{P, x, par, {}};
        if (!mix.empty()) separate_mix(out, budget);
        if (!sides.empty() && !budget.over()) balances(out, budget);
        return std::move(out.cuts);
    }
};
} // namespace fedmip
