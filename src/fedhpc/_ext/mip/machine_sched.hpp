// Single-machine release-date cuts: a port of HiGHS's
// HighsMachineSchedSeparator (HiGHS, MIT licence; Wijfjes, "Recognition and
// Exploitation of Single-Machine Scheduling Subproblems in Mixed Integer
// Programs", MSc thesis 2022, sec. 4.1; Nemhauser & Savelsbergh 1992).
//
// Rows with exactly three entries, two start-time columns with
// coefficients +1 / -1 (finite lower bounds) and one binary,
// M y_ji + s_i - s_j >= p_ji, are big-M ordering rows: y_ji = v forces
// s_i >= s_j + p_ji. Each gives an arc j -> i (the larger implied delay
// over the two values of y, kept per ordered pair) with its binary and the
// value of y that orders them.
//
// - Binaries that order the same pair the same way in both directions are
//   equal (or complementary): two 2-cliques each (HiGHS adds them to its
//   clique table; here they go to the caller's table).
// - From the job of largest in-degree, jobs are added greedily (in-degree
//   descending) while every pair of chosen jobs is ordered both ways by one
//   binary with opposite values: a single machine. Each job's processing
//   time is its smallest delay to the others, r the smallest release date
//   (lower bound of a start), and per job j
//       s_j >= r + sum_{i != j} p_i [i before j]
//   with [i before j] = y or 1 - y as the arc says.
// The structure is searched once (HiGHS: already_tried); the cuts are added
// when violated by 10 feastol.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "cliques.hpp"
#include "cuts.hpp"
#include "model.hpp"

namespace fedmip {

struct MachineSchedCuts {
    std::vector<Cut> cuts;     // a'x >= rhs, fedmip's form
    int jobs = 0;              // jobs on the machine found (0: none)
    int equal_pairs = 0;       // binary pairs found equal
};

inline MachineSchedCuts machine_sched_structure(const MipModel& P, const double* lb, const double* ub,
                                                CliqueTable* cliques) {
    MachineSchedCuts out;
    enum ArcType : char { kWhenOne = 0, kWhenZero = 1 };
    struct Arc {
        double p;
        int bin;
        ArcType t;
    };
    auto key2 = [](int a, int b) { return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; };
    std::unordered_map<uint64_t, Arc> adjacency;   // (j, i): arc j -> i
    std::unordered_map<uint64_t, std::vector<int>> arc_to_bin;   // (u < v): binaries ordering them
    // (u, v, bin) -> bit field: 1 (u,v) y = 0, 2 (u,v) y = 1, 4 (v,u) y = 0, 8 (v,u) y = 1
    struct Key3Hash {
        size_t operator()(const std::array<int, 3>& k) const {
            return std::hash<uint64_t>()(((uint64_t)(uint32_t)k[0] << 32) ^ ((uint64_t)(uint32_t)k[1] << 11) ^
                                         (uint64_t)(uint32_t)k[2]);
        }
    };
    std::unordered_map<std::array<int, 3>, uint8_t, Key3Hash> job_order;
    std::vector<int> degrees(P.n, 0);
    int largest_degree = 0, largest_col = -1, num_rows = 0;
    const int max_rows = std::min(50000, 2 * P.m);
    auto is_binary = [&](int j) { return P.integer[j] && lb[j] == 0.0 && ub[j] == 1.0; };

    auto add_entry = [&](int pos, int negc, int bin, double p, ArcType t) {
        if (p < 0) return;
        auto it = adjacency.find(key2(negc, pos));
        if (it != adjacency.end()) {
            if (it->second.p < p) it->second = {p, bin, t};
        } else {
            ++degrees[pos];
            if (degrees[pos] > largest_degree || (degrees[pos] == largest_degree && pos < largest_col))
                largest_col = pos, largest_degree = degrees[pos];
            adjacency.emplace(key2(negc, pos), Arc{p, bin, t});
        }
        const int u = std::min(negc, pos), v = std::max(negc, pos);
        job_order.emplace(std::array<int, 3>{u, v, bin}, 0);
        if (negc < pos) {
            arc_to_bin[key2(negc, pos)].push_back(bin);
            job_order[{negc, pos, bin}] |= t == kWhenOne ? 2 : 1;
        } else {
            job_order[{pos, negc, bin}] |= t == kWhenOne ? 8 : 4;
        }
    };
    auto try_add_arc = [&](int pos, int negc, int bin, double rhs0, double rhs1) {
        if (rhs0 > 0 || rhs1 > 0) {
            if (rhs0 > rhs1) add_entry(pos, negc, bin, rhs0, kWhenZero);
            else add_entry(pos, negc, bin, rhs1, kWhenOne);
            ++num_rows;
        }
    };
    for (int r = 0; r < P.m; ++r) {
        const double lo = P.row_lo[r], hi = P.row_hi[r];
        if (lo == hi) continue;
        const int s = P.rstart[r], e = P.rstart[r + 1];
        if (e - s != 3) continue;
        bool ok = true;
        int posc = -1, negc = -1, bin = -1;
        double bcoef = 0.0;
        for (int k = s; k < e && ok; ++k) {
            const int j = P.col[k];
            const double a = P.val[k];
            if (!std::isfinite(lb[j])) ok = false;
            else if (is_binary(j)) {
                if (bin != -1) ok = false;
                bin = j, bcoef = a;
            } else if (a == -1.0) {
                if (negc != -1) ok = false;
                negc = j;
            } else if (a == 1.0) {
                if (posc != -1) ok = false;
                posc = j;
            } else {
                ok = false;
            }
        }
        if (!ok || bin == -1 || negc == -1 || posc == -1) continue;
        if (std::isfinite(hi)) try_add_arc(negc, posc, bin, -hi, -hi + bcoef);
        if (std::isfinite(lo)) try_add_arc(posc, negc, bin, lo, lo - bcoef);
        if (num_rows >= max_rows) break;
    }
    // binaries that imply the same job order: equal (or complementary)
    if (cliques && cliques->n() == P.n) {
        // deterministic order over the arcs
        std::vector<uint64_t> keys;
        for (const auto& kv : arc_to_bin) keys.push_back(kv.first);
        std::sort(keys.begin(), keys.end());
        for (uint64_t k : keys) {
            const int u = (int)(k >> 32), v = (int)(uint32_t)k;
            int base = -1;
            bool base_one = false;
            for (int b : arc_to_bin[k]) {
                const uint8_t code = job_order[{u, v, b}];
                bool implies = false, when_one = false;
                if ((code & 9) == 9) implies = true;
                else if ((code & 6) == 6) implies = true, when_one = true;
                if (!implies || b == base) continue;
                if (base == -1) {
                    base = b, base_one = when_one;
                    continue;
                }
                // CliqueVar(col, val): the literal "x_col = val"; fedmip's
                // literal 2 j is x_j (= 1), 2 j + 1 is 1 - x_j (= 0)
                auto lit = [](int col, bool val) { return 2 * col + (val ? 0 : 1); };
                const int stay = lit(base, base_one), subst = lit(b, when_one);
                cliques->add({stay, subst ^ 1});
                cliques->add({stay ^ 1, subst});
                ++out.equal_pairs;
            }
        }
    }
    if (num_rows <= 5 || largest_col < 0) return out;
    std::vector<int> cand;
    for (const auto& kv : adjacency)
        if ((int)(uint32_t)kv.first == largest_col) cand.push_back((int)(kv.first >> 32));
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) {
        return degrees[a] != degrees[b] ? degrees[a] > degrees[b] : a < b;
    });
    std::vector<int> nb{largest_col};
    double release = lb[largest_col];
    std::vector<double> ptime(largest_degree + 1, INFINITY);
    for (int col : cand) {
        bool valid = true;
        for (int q : nb) {
            auto from = adjacency.find(key2(col, q)), to = adjacency.find(key2(q, col));
            if (from == adjacency.end() || to == adjacency.end() || from->second.bin != to->second.bin ||
                from->second.t == to->second.t) {
                valid = false;
                break;
            }
        }
        if (!valid) continue;
        double minp = INFINITY;
        for (size_t i = 0; i < nb.size(); ++i) {
            const Arc& from = adjacency.at(key2(col, nb[i]));
            const Arc& to = adjacency.at(key2(nb[i], col));
            minp = std::min(minp, from.p);
            ptime[i] = std::min(ptime[i], to.p);
        }
        release = std::min(release, lb[col]);
        if (nb.size() >= ptime.size()) ptime.resize(nb.size() + 1, INFINITY);
        ptime[nb.size()] = minp;
        nb.push_back(col);
    }
    if (nb.size() < 3) return out;
    out.jobs = (int)nb.size();
    std::vector<int> pos(P.n, -1);
    for (size_t i = 0; i < nb.size(); ++i) {
        // HiGHS: sum vals x <= rhs with vals p_j on y (or -p_j, rhs -= p_j)
        // and -1 on s_i, rhs = -r - ...; fedmip's form is its negation
        std::vector<int> inds;
        std::vector<double> vals;
        double rhs = -release;
        const int col = nb[i];
        for (size_t j = 0; j < nb.size(); ++j) {
            if (i == j) continue;
            const Arc& to = adjacency.at(key2(nb[j], col));
            double v = ptime[j];
            if (to.t == kWhenZero) rhs -= v, v = -v;
            int& p = pos[to.bin];
            if (p == -1) p = (int)inds.size(), inds.push_back(to.bin), vals.push_back(v);
            else vals[p] += v;
        }
        Cut c;
        c.origin = "machine_sched";
        for (size_t k = 0; k < inds.size(); ++k) {
            pos[inds[k]] = -1;
            if (vals[k] != 0.0) c.cols.push_back(inds[k]), c.coef.push_back(-vals[k]);
        }
        c.cols.push_back(col), c.coef.push_back(1.0);
        c.rhs = -rhs;
        out.cuts.push_back(std::move(c));
    }
    return out;
}

}  // namespace fedmip
