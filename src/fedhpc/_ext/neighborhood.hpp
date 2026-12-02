/**
 * FED-HPC — slot-genome neighbourhoods behind one Move interface, plus a
 * checker that verifies them (and the documented contracts of the existing
 * repair operators) against a full evaluate().
 *
 * Ideas taken from OptFrame (github.com/optframe/optframe): a move is a value
 * that can be generated, evaluated by delta, applied and undone; a checker
 * (OptFrame's CheckCommand) samples moves and compares each delta with a full
 * re-evaluation. The data layout is this repo's own (Problem / EvalWorkspace),
 * with no virtual dispatch or allocation per move.
 *
 * Move
 * ----
 * A move rewrites at most two genes (job -> slot index).  Every generator here
 * places its job(s) at the *earliest start that fits everyone else* on the
 * target type, so a move never adds capacity excess:
 *
 *     cv(after) <= cv(before),   and   cv(before) == 0  =>  cv(after) == 0,
 *
 * and d1 / d2 are the exact f1 / f2 changes.  check_moves() asserts all three.
 *
 * Neighbourhoods (base genome loaded into an EvalWorkspace's occupancy):
 *   RELOCATE(j)    j moves to the earliest fitting slot on each of its types.
 *   SWAP(j, i)     i sits on a finite type m inside the window j would like on
 *                  m; j takes the earliest fitting slot on m, then i takes the
 *                  earliest fitting slot on j's old type.  With equal types this
 *                  is an order exchange on one pool.
 *   EJECT(j, i)    as SWAP, but i goes to its own best other type (one move for
 *                  the fastest option and one for the cheapest).  Neither half
 *                  alone is usually non-dominated, so RELOCATE can't chain it.
 */
#pragma once

#include "ga_common.hpp"

enum MoveKind : int { MV_RELOCATE = 0, MV_SWAP = 1, MV_EJECT = 2, MV_N_KINDS = 3 };
constexpr int MV_ALL = (1 << MV_N_KINDS) - 1;

struct Move {
    int    kind;
    int    j1, k1;       // gene rewrite: genes[j1] = k1
    int    j2, k2;       // optional second rewrite (j2 < 0: none)
    double d1, d2;       // exact f1 / f2 change
};

inline void apply_move(std::vector<int>& genes, const Move& mv) {
    genes[mv.j1] = mv.k1;
    if (mv.j2 >= 0) genes[mv.j2] = mv.k2;
}

// ── Occupancy helpers (finite-capacity types only) ───────────────────────────

inline void occ_add(const Problem& prob, EvalWorkspace& ws, const SlotInfo& s, int delta) {
    if (prob.type_cap[s.type_id] < 0) return;
    const int base = s.type_id * (prob.max_slot + 1);
    for (int t = s.start; t < s.start + s.p_occ; t++) {
        const int idx = base + t;
        if (ws.occ[idx] == 0 && delta > 0) ws.dirty.push_back(idx);
        ws.occ[idx] += delta;
    }
}

// Load the occupancy of every job in `genes` (ws.dirty is only used to zero
// the grid later, so duplicate indices in it are harmless).
inline void load_occupancy(const Problem& prob, const std::vector<int>& genes,
                           EvalWorkspace& ws) {
    for (int idx : ws.dirty) ws.occ[idx] = 0;
    ws.dirty.clear();
    for (int j = 0; j < prob.n_jobs; j++)
        occ_add(prob, ws, prob.job_slots[j][genes[j]], +1);
}

// Earliest slot of job j inside the type block span = {type, begin, end} that
// fits the occupancy currently in ws; -1 if none.  Slots in a block share
// p_occ and are start-ascending, so after a full cell at time t every slot
// starting at or before t also covers t and can be skipped.
inline int earliest_fit(const Problem& prob, const EvalWorkspace& ws, int j,
                        const std::array<int, 3>& span) {
    const int m = span[0], b = span[1], e = span[2];
    const int cap = prob.type_cap[m];
    if (cap < 0) return b < e ? b : -1;
    const auto& slots = prob.job_slots[j];
    const int base = m * (prob.max_slot + 1);
    int k = b;
    while (k < e) {
        const SlotInfo& s = slots[k];
        int full_at = -1;
        for (int t = s.start; t < s.start + s.p_occ; t++)
            if (ws.occ[base + t] + prob.init_occ_flat[base + t] >= cap) { full_at = t; break; }
        if (full_at < 0) return k;
        while (k < e && slots[k].start <= full_at) k++;
    }
    return -1;
}

inline const std::array<int, 3>* span_of(const Problem& prob, int j, int type_id) {
    for (const auto& sp : prob.job_type_span[j])
        if (sp[0] == type_id) return &sp;
    return nullptr;
}

// ── Move generation ──────────────────────────────────────────────────────────

struct NeighbourhoodScratch {
    // by_type[m] = (start, job) of the base genome's jobs on finite type m,
    // start-ascending; max_p[m] = their largest p_occ.
    std::vector<std::vector<std::pair<int, int>>> by_type;
    std::vector<int> max_p;
    std::vector<int> partners;
};

// Generate the neighbourhood of `genes` into `out` (appended).  `ws` must hold
// exactly the base genome's occupancy (load_occupancy) and is restored on
// return.  `partners` caps the SWAP/EJECT partners per (job, finite type).
// prune_dominated drops moves with d1 >= 0 and d2 >= 0 (the neighbour is
// weakly dominated by the base); the checker keeps them.
//
// bound(lb_d1, lb_d2) -> true skips a move *before* its capacity scan: lb_* are
// optimistic deltas (each job at the first slot of its target type, as if no
// capacity were in use; cost is per type, so lb_d2 is usually exact).  The PLS
// passes "base + lb is weakly dominated by the archive", which only removes
// moves its archive filter would reject anyway.  For EJECT the bound takes the
// best f1 and best cost over i's candidate types separately, so k_fast /
// k_cheap are still chosen among all of them.
// Partner index of a genome: its jobs per finite type, start-ascending.
inline void build_by_type(const Problem& prob, const std::vector<int>& genes,
                          NeighbourhoodScratch& sc) {
    sc.by_type.assign(prob.n_types, {});
    sc.max_p.assign(prob.n_types, 0);
    for (int i = 0; i < prob.n_jobs; i++) {
        const SlotInfo& s = prob.job_slots[i][genes[i]];
        if (prob.type_cap[s.type_id] < 0) continue;
        sc.by_type[s.type_id].emplace_back(s.start, i);
        sc.max_p[s.type_id] = std::max(sc.max_p[s.type_id], s.p_occ);
    }
    for (auto& v : sc.by_type) std::sort(v.begin(), v.end());
}

struct NoBound { bool operator()(double, double) const { return false; } };

template <class Bound = NoBound>
inline void generate_moves(const Problem& prob, const std::vector<int>& genes,
                           EvalWorkspace& ws, NeighbourhoodScratch& sc,
                           int partners, bool prune_dominated,
                           std::vector<Move>& out, int mask = MV_ALL,
                           const Bound& bound = Bound{}) {
    constexpr double eps = 1e-9;
    const auto skip = [&](double lb1, double lb2) {
        return (prune_dominated && lb1 >= -eps && lb2 >= -eps) || bound(lb1, lb2);
    };
    const auto push = [&](Move mv) {
        if (!(mask & (1 << mv.kind))) return;
        if (prune_dominated && mv.d1 >= -eps && mv.d2 >= -eps) return;
        out.push_back(mv);
    };

    // RELOCATE.
    for (int j = 0; (mask & (1 << MV_RELOCATE)) && j < prob.n_jobs; j++) {
        const int g = genes[j];
        const SlotInfo& cur = prob.job_slots[j][g];
        occ_add(prob, ws, cur, -1);
        for (const auto& sp : prob.job_type_span[j]) {
            const SlotInfo& f = prob.job_slots[j][sp[1]];
            if (skip(f.f1_contrib - cur.f1_contrib, f.cost - cur.cost)) continue;
            const int k = earliest_fit(prob, ws, j, sp);
            if (k < 0 || k == g) continue;
            const SlotInfo& s = prob.job_slots[j][k];
            push({MV_RELOCATE, j, k, -1, -1, s.f1_contrib - cur.f1_contrib, s.cost - cur.cost});
        }
        occ_add(prob, ws, cur, +1);
    }
    if (partners <= 0 || !(mask & ((1 << MV_SWAP) | (1 << MV_EJECT)))) return;

    build_by_type(prob, genes, sc);

    for (int j = 0; j < prob.n_jobs; j++) {
        const int gj = genes[j];
        const SlotInfo& cj = prob.job_slots[j][gj];
        for (const auto& spm : prob.job_type_span[j]) {
            const int m = spm[0];
            if (prob.type_cap[m] < 0) continue;
            const SlotInfo& first = prob.job_slots[j][spm[1]];
            const int r = first.start, p = first.p_occ;
            if (cj.type_id == m && cj.start <= r) continue;  // already at release on m

            // Jobs on m whose interval overlaps [r, r + p): the ones in j's way.
            sc.partners.clear();
            const auto& lst = sc.by_type[m];
            auto it = std::lower_bound(lst.begin(), lst.end(),
                                       std::make_pair(r - sc.max_p[m], -1));
            for (; it != lst.end() && it->first < r + p
                   && (int)sc.partners.size() < partners; ++it) {
                const int i = it->second;
                if (i == j) continue;
                const SlotInfo& si = prob.job_slots[i][genes[i]];
                if (si.start + si.p_occ > r) sc.partners.push_back(i);
            }

            const double lbj1 = first.f1_contrib - cj.f1_contrib, lbj2 = first.cost - cj.cost;
            for (int i : sc.partners) {
                const int gi = genes[i];
                const SlotInfo& ci = prob.job_slots[i][gi];
                const auto* sp_swap = (mask & (1 << MV_SWAP)) ? span_of(prob, i, cj.type_id)
                                                              : nullptr;
                if (sp_swap) {
                    const SlotInfo& fi = prob.job_slots[i][(*sp_swap)[1]];
                    if (skip(lbj1 + fi.f1_contrib - ci.f1_contrib, lbj2 + fi.cost - ci.cost))
                        sp_swap = nullptr;
                }
                bool do_eject = false;
                if (mask & (1 << MV_EJECT)) {
                    double b1 = std::numeric_limits<double>::infinity(), b2 = b1;
                    for (const auto& spi : prob.job_type_span[i]) {
                        if (spi[0] == m || spi[0] == cj.type_id) continue;
                        const SlotInfo& fi = prob.job_slots[i][spi[1]];
                        b1 = std::min(b1, fi.f1_contrib - ci.f1_contrib);
                        b2 = std::min(b2, fi.cost - ci.cost);
                    }
                    do_eject = b1 < std::numeric_limits<double>::infinity()
                               && !skip(lbj1 + b1, lbj2 + b2);
                }
                if (!sp_swap && !do_eject) continue;
                occ_add(prob, ws, cj, -1);
                occ_add(prob, ws, ci, -1);
                const int kj = earliest_fit(prob, ws, j, spm);
                if (kj >= 0) {
                    const SlotInfo& nj = prob.job_slots[j][kj];
                    occ_add(prob, ws, nj, +1);
                    const double dj1 = nj.f1_contrib - cj.f1_contrib, dj2 = nj.cost - cj.cost;

                    // SWAP: i to j's old type.
                    if (const auto* spi = sp_swap) {
                        const int ki = earliest_fit(prob, ws, i, *spi);
                        if (ki >= 0 && !(kj == gj && ki == gi)) {
                            const SlotInfo& ni = prob.job_slots[i][ki];
                            push({MV_SWAP, j, kj, i, ki,
                                  dj1 + ni.f1_contrib - ci.f1_contrib, dj2 + ni.cost - ci.cost});
                        }
                    }
                    // EJECT: i to its fastest / cheapest other type.
                    int k_fast = -1, k_cheap = -1;
                    for (const auto& spi : prob.job_type_span[i]) {
                        if (!do_eject) break;
                        if (spi[0] == m || spi[0] == cj.type_id) continue;
                        const int ki = earliest_fit(prob, ws, i, spi);
                        if (ki < 0) continue;
                        const SlotInfo& ni = prob.job_slots[i][ki];
                        if (k_fast < 0 || ni.f1_contrib < prob.job_slots[i][k_fast].f1_contrib - eps
                            || (ni.f1_contrib < prob.job_slots[i][k_fast].f1_contrib + eps
                                && ni.cost < prob.job_slots[i][k_fast].cost))
                            k_fast = ki;
                        if (k_cheap < 0 || ni.cost < prob.job_slots[i][k_cheap].cost - eps
                            || (ni.cost < prob.job_slots[i][k_cheap].cost + eps
                                && ni.f1_contrib < prob.job_slots[i][k_cheap].f1_contrib))
                            k_cheap = ki;
                    }
                    for (int ki : {k_fast, k_cheap}) {
                        if (ki < 0) continue;
                        const SlotInfo& ni = prob.job_slots[i][ki];
                        push({MV_EJECT, j, kj, i, ki,
                              dj1 + ni.f1_contrib - ci.f1_contrib, dj2 + ni.cost - ci.cost});
                        if (k_cheap == k_fast) break;
                    }
                    occ_add(prob, ws, nj, -1);
                }
                occ_add(prob, ws, ci, +1);
                occ_add(prob, ws, cj, +1);
            }
        }
    }
}

// ── Checker ──────────────────────────────────────────────────────────────────
//
// Base genomes: the deterministic heuristic seeds and n_random random genomes,
// each both raw and after local_search + schedule_repair (so the set mixes
// infeasible and feasible bases).
inline std::vector<Individual> checker_bases(const Problem& prob, int n_random,
                                             std::mt19937& rng, EvalWorkspace& ws) {
    std::vector<Individual> raw = make_heuristic_seeds(prob);
    for (int r = 0; r < n_random; r++) raw.push_back(make_random(prob, rng));
    std::vector<Individual> out;
    for (auto& ind : raw) {
        Individual rep = ind;
        local_search(rep, prob, ws);
        schedule_repair(rep, prob, ws);
        evaluate(ind, prob, ws);
        evaluate(rep, prob, ws);
        out.push_back(std::move(ind));
        out.push_back(std::move(rep));
    }
    return out;
}

struct MoveCheck {
    long checked = 0;
    long delta_f1_err = 0, delta_f2_err = 0;   // |base + d - evaluate| > tol
    long cv_increase = 0;                       // cv(after) > cv(before)
    long feasible_broken = 0;                   // base cv 0, neighbour cv > 0
    long undo_err = 0;                          // undo did not restore base
    double max_f1_err = 0.0, max_f2_err = 0.0;
    std::array<long, MV_N_KINDS> by_kind{};
    long n_bases = 0, n_feasible_bases = 0;
};

inline MoveCheck check_moves(const Problem& prob, int n_random, int samples_per_base,
                             int partners, int seed) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    EvalWorkspace ws, ews;
    ws.reset(prob.n_types, prob.max_slot);
    ews.reset(prob.n_types, prob.max_slot);
    NeighbourhoodScratch sc;
    MoveCheck st;
    std::vector<Move> moves;

    for (const Individual& base : checker_bases(prob, n_random, rng, ews)) {
        st.n_bases++;
        if (base.cv == 0) st.n_feasible_bases++;
        load_occupancy(prob, base.genes, ws);
        moves.clear();
        generate_moves(prob, base.genes, ws, sc, partners, /*prune=*/false, moves);
        std::shuffle(moves.begin(), moves.end(), rng);
        if ((int)moves.size() > samples_per_base) moves.resize(samples_per_base);

        const double tol1 = 1e-7 * std::max(1.0, std::abs(base.f1));
        const double tol2 = 1e-7 * std::max(1.0, std::abs(base.f2));
        for (const Move& mv : moves) {
            Individual nb = base;
            apply_move(nb.genes, mv);
            evaluate(nb, prob, ews);
            st.checked++;
            st.by_kind[mv.kind]++;
            const double e1 = std::abs(base.f1 + mv.d1 - nb.f1);
            const double e2 = std::abs(base.f2 + mv.d2 - nb.f2);
            st.max_f1_err = std::max(st.max_f1_err, e1);
            st.max_f2_err = std::max(st.max_f2_err, e2);
            if (e1 > tol1) st.delta_f1_err++;
            if (e2 > tol2) st.delta_f2_err++;
            if (nb.cv > base.cv) st.cv_increase++;
            if (base.cv == 0 && nb.cv > 0) st.feasible_broken++;

            // Undo: restore the two genes from the base, re-evaluate.
            nb.genes[mv.j1] = base.genes[mv.j1];
            if (mv.j2 >= 0) nb.genes[mv.j2] = base.genes[mv.j2];
            evaluate(nb, prob, ews);
            if (nb.genes != base.genes || nb.f1 != base.f1 || nb.f2 != base.f2 || nb.cv != base.cv)
                st.undo_err++;
        }
    }
    return st;
}

// Contracts the repair operators' own comments state, checked on the same bases:
//   schedule_repair (every order_mode, free_pool_balance 0/1):
//       f1 and cv never rise; f2 never rises, and is unchanged when fpb == 0.
//   local_search on a feasible base: stays feasible, f1 and f2 never rise.
//   finish_decode (decode_order 1/2, fbi 0/2): f1 and cv never rise.
// local_search on an *infeasible* base promises only per-job "marginal
// violation" descent, not total cv descent, so it is counted, not asserted.
struct OperatorCheck {
    long n_bases = 0;
    long repair_f1_up = 0, repair_f2_up = 0, repair_f2_changed = 0, repair_cv_up = 0;
    long ls_feasible_broken = 0, ls_f1_up = 0, ls_f2_up = 0;
    long ls_infeasible_cv_up = 0, ls_infeasible_runs = 0;
    long finish_f1_up = 0, finish_cv_up = 0;
};

inline OperatorCheck check_operators(const Problem& prob, int n_random, int seed) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    EvalWorkspace ws;
    ws.reset(prob.n_types, prob.max_slot);
    OperatorCheck st;

    for (const Individual& base : checker_bases(prob, n_random, rng, ws)) {
        st.n_bases++;
        const double tol1 = 1e-7 * std::max(1.0, std::abs(base.f1));
        const double tol2 = 1e-7 * std::max(1.0, std::abs(base.f2));

        for (int mode = 0; mode <= 2; mode++)
            for (int fpb = 0; fpb <= 1; fpb++) {
                Individual w = base;
                schedule_repair(w, prob, ws, 2, fpb, mode);
                evaluate(w, prob, ws);
                if (w.f1 > base.f1 + tol1) st.repair_f1_up++;
                if (w.f2 > base.f2 + tol2) st.repair_f2_up++;
                if (fpb == 0 && std::abs(w.f2 - base.f2) > tol2) st.repair_f2_changed++;
                if (w.cv > base.cv) st.repair_cv_up++;
            }

        {
            Individual w = base;
            local_search(w, prob, ws);
            evaluate(w, prob, ws);
            if (base.cv == 0) {
                if (w.cv > 0) st.ls_feasible_broken++;
                if (w.f1 > base.f1 + tol1) st.ls_f1_up++;
                if (w.f2 > base.f2 + tol2) st.ls_f2_up++;
            } else {
                st.ls_infeasible_runs++;
                if (w.cv > base.cv) st.ls_infeasible_cv_up++;
            }
        }

        for (int order : {1, 2})
            for (int fbi : {0, 2}) {
                Individual w = base;
                finish_decode(w, prob, ws, order, fbi, 0);
                evaluate(w, prob, ws);
                if (w.f1 > base.f1 + tol1) st.finish_f1_up++;
                if (w.cv > base.cv) st.finish_cv_up++;
            }
    }
    return st;
}
