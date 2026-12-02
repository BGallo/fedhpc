/**
 * FED-HPC — Pareto Local Search (PLS) over the slot genome.
 *
 * Paquete, Chiarandini & Stützle (2004) PLS, in the two-phase form of Lust &
 * Teghem (2010, 2PPLS): start from a set of good solutions (supported points,
 * an EA front, or the heuristic seeds), keep a non-dominated archive, and
 * repeatedly take an unexplored archive member, generate its whole
 * neighbourhood (neighborhood.hpp: RELOCATE / SWAP / EJECT) and offer every
 * non-dominated neighbour to the archive.  It stops when every member has been
 * explored, or at the time / exploration limit.
 *
 * Specifics:
 *  - Only feasible (cv == 0) solutions enter the archive; the neighbourhood
 *    keeps feasibility by construction, so no penalty is needed.
 *  - The archive is a vector sorted by f1 ascending (f2 strictly descending):
 *    the dominance test is a binary search, insertion removes a contiguous run.
 *  - compress: before an accepted neighbour is offered, schedule_repair
 *    left-shifts the rest of the schedule into the room the move freed.  That
 *    never worsens f1 / f2 / cv, so the result weakly dominates the raw neighbour.
 *  - Exploration runs in batches of `batch` members chosen at random among the
 *    unexplored ones, explored in parallel (OpenMP) against a read-only archive
 *    snapshot and merged in batch order: for a fixed seed and no time limit the
 *    result is the same for any thread count.
 *  - max_archive > 0 caps the archive; above it the member with the smallest
 *    normalised crowding distance (never an end point) is dropped.
 */
#pragma once

#include "neighborhood.hpp"

struct PlsEntry {
    std::vector<int> genes;
    double f1, f2;
    bool   explored = false;
    long   stamp = 0;          // insertion order
};

class ParetoArchive {
public:
    std::vector<PlsEntry> e;   // f1 ascending, f2 strictly descending
    double eps = 1e-7;

    // True if some member weakly dominates (f1, f2), equal points included.
    bool dominated(double f1, double f2) const {
        auto it = std::upper_bound(e.begin(), e.end(), f1 + eps,
                                   [](double v, const PlsEntry& x) { return v < x.f1; });
        return it != e.begin() && std::prev(it)->f2 <= f2 + eps;
    }

    bool insert(PlsEntry&& c) {
        if (dominated(c.f1, c.f2)) return false;
        auto pos = std::lower_bound(e.begin(), e.end(), c.f1 - eps,
                                    [](const PlsEntry& x, double v) { return x.f1 < v; });
        auto last = pos;
        while (last != e.end() && last->f2 >= c.f2 - eps) ++last;
        pos = e.erase(pos, last);
        e.insert(pos, std::move(c));
        return true;
    }

    void thin(size_t cap) {
        while (cap >= 2 && e.size() > cap) {
            const double r1 = std::max(e.back().f1 - e.front().f1, 1e-12);
            const double r2 = std::max(e.front().f2 - e.back().f2, 1e-12);
            size_t worst = 1;
            double best = std::numeric_limits<double>::infinity();
            for (size_t i = 1; i + 1 < e.size(); i++) {
                const double c = (e[i + 1].f1 - e[i - 1].f1) / r1
                               + (e[i - 1].f2 - e[i + 1].f2) / r2;
                if (c < best) { best = c; worst = i; }
            }
            e.erase(e.begin() + worst);
        }
    }
};

struct PlsParams {
    double time_limit = 10.0;     // seconds, <= 0: none
    long   max_explore = -1;      // archive members to explore, < 0: none
    int    max_archive = 0;       // > 0: crowding-thin above this
    int    partners = 4;          // SWAP / EJECT partners per (job, finite type)
    int    move_mask = MV_ALL;    // bits (1 << MoveKind)
    int    compress = 1;          // 0 none, 1 schedule_repair SPT, 2 + free-pool
                                  // balance, 3 = 1 + finish_decode(SRPT),
                                  // 4 local: left-shift only the freed types
    int    redecode = 0;          // re-schedule from scratch (types kept, keep
                                  // the better schedule): 0 off, 1 SRPT order,
                                  // 2 SRPT + forward-backward (4 passes).
                                  // Applied to the seeds and the final archive,
    int    redecode_every = 0;    // and to the whole archive every N rounds (0: never)
    bool   bound_prune = false;   // skip moves whose optimistic bound the
                                  // archive already dominates (same output)
    int    select = 0;            // 0 random, 1 largest gap first, 2 newest first
    int    batch = 8;
    int    seed = 42;
    int    n_threads = 0;
    std::vector<double> snapshots;   // seconds at which to record the front
};

struct PlsStats {
    long explored = 0, moves = 0, offered = 0, inserted = 0, seeds_feasible = 0;
    long materialised = 0;
    double ms = 0.0, seed_ms = 0.0;
    // Summed over threads (CPU ms): move generation, filtering + materialising,
    // compress, evaluate.  Wall ms: merge into the archive, selection.
    double gen_ms = 0.0, mat_ms = 0.0, compress_ms = 0.0, eval_ms = 0.0;
    double merge_ms = 0.0, select_ms = 0.0, parallel_ms = 0.0, redecode_ms = 0.0;
    long redecoded = 0;      // archive members a re-decode improved
    bool converged = false;    // every archive member explored
    long max_archive_seen = 0;
    std::vector<std::pair<double, std::vector<std::pair<double, double>>>> snaps;
};

// Re-schedule from scratch keeping every job's type: SRPT-order decode
// (+ forward-backward passes at level 2), keeping whichever schedule is better.
// f2 never changes, f1 and cv never rise.  Leaves `ind` evaluated.
inline void pls_redecode(Individual& ind, const Problem& prob, EvalWorkspace& ws, int level) {
    evaluate(ind, prob, ws);
    if (level <= 0) return;
    finish_decode(ind, prob, ws, /*decode_order=*/1, /*fbi=*/level >= 2 ? 4 : 0, 0);
    evaluate(ind, prob, ws);
}

inline void pls_compress(Individual& ind, const Problem& prob, EvalWorkspace& ws, int mode) {
    if (mode <= 0) return;
    schedule_repair(ind, prob, ws, 2, mode == 2 ? 1 : 0, 0);
    if (mode == 3 || mode == 5) {
        evaluate(ind, prob, ws);
        finish_decode(ind, prob, ws, /*decode_order=*/1, /*fbi=*/mode == 5 ? 2 : 0, 0);
    }
}

// Local compress (compress = 4).  A move only frees room on the finite types
// its jobs left, so only jobs on those types can left-shift: take them in SPT
// order (as schedule_repair does) and move each to its earliest fitting slot,
// two passes.  `ws` holds the *base* occupancy and `sc.by_type` the base's
// jobs per finite type; both are restored before returning.
inline void compress_local(Individual& nb, const std::vector<int>& base_genes,
                           const Move& mv, const Problem& prob, EvalWorkspace& ws,
                           const NeighbourhoodScratch& sc, std::vector<int>& cand,
                           std::vector<std::pair<int, int>>& log) {
    log.clear();
    const auto move_job = [&](int j, int k_new) {
        occ_add(prob, ws, prob.job_slots[j][nb.genes[j]], -1);
        occ_add(prob, ws, prob.job_slots[j][k_new], +1);
        log.emplace_back(j, nb.genes[j]);
        nb.genes[j] = k_new;
    };
    // Bring ws to the neighbour's occupancy (nb.genes already has the move).
    int freed[2] = {-1, -1};
    for (int w = 0; w < 2; w++) {
        const int j = w == 0 ? mv.j1 : mv.j2;
        if (j < 0) continue;
        const SlotInfo& old_s = prob.job_slots[j][base_genes[j]];
        occ_add(prob, ws, old_s, -1);
        occ_add(prob, ws, prob.job_slots[j][nb.genes[j]], +1);
        if (prob.type_cap[old_s.type_id] >= 0) freed[w] = old_s.type_id;
    }
    cand.clear();
    for (int w = 0; w < 2; w++) {
        const int m = freed[w];
        if (m < 0 || (w == 1 && m == freed[0])) continue;
        for (const auto& [st, i] : sc.by_type[m])
            if (i != mv.j1 && i != mv.j2) cand.push_back(i);
    }
    for (int w = 0; w < 2; w++) {
        const int j = w == 0 ? mv.j1 : mv.j2;
        if (j >= 0 && prob.type_cap[prob.job_slots[j][nb.genes[j]].type_id] >= 0) cand.push_back(j);
    }
    std::sort(cand.begin(), cand.end(), [&](int a, int b) {
        const SlotInfo& sa = prob.job_slots[a][nb.genes[a]];
        const SlotInfo& sb = prob.job_slots[b][nb.genes[b]];
        if (sa.p_occ != sb.p_occ) return sa.p_occ < sb.p_occ;
        if (sa.start != sb.start) return sa.start < sb.start;
        return a < b;
    });
    for (int pass = 0; pass < 2; pass++) {
        bool moved = false;
        for (int j : cand) {
            const SlotInfo& cur = prob.job_slots[j][nb.genes[j]];
            const auto* sp = span_of(prob, j, cur.type_id);
            occ_add(prob, ws, cur, -1);
            const int k = earliest_fit(prob, ws, j, *sp);
            occ_add(prob, ws, cur, +1);
            if (k >= 0 && prob.job_slots[j][k].start < cur.start) { move_job(j, k); moved = true; }
        }
        if (!moved) break;
    }
    // Restore the base occupancy: every changed job's final slot out, its base
    // slot back in (occupancy is additive, so the net is the base grid).
    cand.clear();
    for (const auto& jl : log) cand.push_back(jl.first);
    if (mv.j1 >= 0) cand.push_back(mv.j1);
    if (mv.j2 >= 0) cand.push_back(mv.j2);
    std::sort(cand.begin(), cand.end());
    cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
    for (int j : cand) {
        occ_add(prob, ws, prob.job_slots[j][nb.genes[j]], -1);
        occ_add(prob, ws, prob.job_slots[j][base_genes[j]], +1);
    }
}

inline std::pair<ResultList, PlsStats> run_pls(
    const Problem& prob,
    const std::vector<std::vector<int>>& seed_genomes,
    bool use_heuristic_seeds,
    const PlsParams& P) {
    set_num_threads(P.n_threads);
    const auto t0 = Clock::now();
    std::mt19937 rng(static_cast<uint32_t>(P.seed));
    PlsStats st;
    ParetoArchive arc;
    std::vector<long> born;   // insertion counter per archive entry (select 2)

    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
#endif
    std::vector<EvalWorkspace> gen_ws(nt), eval_ws(nt);
    std::vector<NeighbourhoodScratch> scratch(nt);
    std::vector<std::array<double, 4>> tms(nt);
    for (int t = 0; t < nt; t++) {
        gen_ws[t].reset(prob.n_types, prob.max_slot);
        eval_ws[t].reset(prob.n_types, prob.max_slot);
    }

    std::vector<Individual> seeds = make_seeds(prob, seed_genomes, !use_heuristic_seeds);
    long stamp = 0;
    for (Individual& s : seeds) {
        evaluate(s, prob, eval_ws[0]);
        if (s.cv > 0) {
            local_search(s, prob, eval_ws[0]);
            schedule_repair(s, prob, eval_ws[0]);
            evaluate(s, prob, eval_ws[0]);
        }
        if (s.cv > 0) continue;
        if (P.redecode > 0) pls_redecode(s, prob, eval_ws[0], P.redecode);
        st.seeds_feasible++;
        arc.insert({std::move(s.genes), s.f1, s.f2, false, stamp++});
    }
    if (P.max_archive > 0) arc.thin(static_cast<size_t>(P.max_archive));
    st.seed_ms = ms_since(t0);

    // Re-decode every archive member in parallel; improved ones replace the
    // originals (same f2, lower f1) and are marked unexplored.
    std::vector<PlsEntry> redone;
    const auto redecode_archive = [&] {
        if (P.redecode <= 0) return;
        const auto tr = Clock::now();
        const int n = (int)arc.e.size();
        std::vector<char> better(n, 0);
        std::vector<Individual> work(n);
        #pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < n; i++) {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            work[i].genes = arc.e[i].genes;
            pls_redecode(work[i], prob, eval_ws[tid], P.redecode);
            better[i] = work[i].cv == 0 && work[i].f1 < arc.e[i].f1 - 1e-7
                        && work[i].f2 <= arc.e[i].f2 + 1e-7;
        }
        for (int i = 0; i < n; i++)
            if (better[i]) {
                st.redecoded++;
                if (arc.insert({std::move(work[i].genes), work[i].f1, work[i].f2, false, stamp++}))
                    st.inserted++;
            }
        st.redecode_ms += ms_since(tr);
    };

    size_t next_snap = 0;
    const auto snap = [&](bool force) {
        const double el = ms_since(t0) / 1000.0;
        while (next_snap < P.snapshots.size() && (force || el >= P.snapshots[next_snap])) {
            std::vector<std::pair<double, double>> pts;
            pts.reserve(arc.e.size());
            for (const auto& x : arc.e) pts.emplace_back(x.f1, x.f2);
            st.snaps.emplace_back(force ? P.snapshots[next_snap] : el, std::move(pts));
            next_snap++;
        }
    };
    const auto out_of_time = [&] {
        return P.time_limit > 0 && ms_since(t0) > P.time_limit * 1000.0;
    };
    const int batch = std::max(1, P.batch);
    std::vector<PlsEntry> bases;
    std::vector<std::vector<PlsEntry>> found(batch);
    std::vector<long> n_moves(batch);
    std::vector<int> unexplored;
    std::vector<double> score;

    long round = 0;
    while (true) {
        if (P.redecode_every > 0 && round > 0 && round % P.redecode_every == 0)
            redecode_archive();
        round++;
        snap(false);
        if (out_of_time() || (P.max_explore >= 0 && st.explored >= P.max_explore)) break;
        auto ts = Clock::now();
        unexplored.clear();
        for (int i = 0; i < (int)arc.e.size(); i++)
            if (!arc.e[i].explored) unexplored.push_back(i);
        if (unexplored.empty()) { st.converged = true; break; }

        int nb = std::min<int>(batch, (int)unexplored.size());
        if (P.max_explore >= 0) nb = (int)std::min<long>(nb, P.max_explore - st.explored);
        if (P.select == 0) {
            std::shuffle(unexplored.begin(), unexplored.end(), rng);
        } else {
            // 1: normalised gap to the archive neighbours (end points first);
            // 2: most recently inserted first.
            const size_t n = arc.e.size();
            const double r1 = std::max(arc.e.back().f1 - arc.e.front().f1, 1e-12);
            const double r2 = std::max(arc.e.front().f2 - arc.e.back().f2, 1e-12);
            score.resize(n);
            for (int i : unexplored) {
                if (P.select == 2) { score[i] = (double)arc.e[i].stamp; continue; }
                if (i == 0 || i + 1 == (int)n) { score[i] = 1e300; continue; }
                score[i] = (arc.e[i + 1].f1 - arc.e[i - 1].f1) / r1
                         + (arc.e[i - 1].f2 - arc.e[i + 1].f2) / r2;
            }
            std::partial_sort(unexplored.begin(), unexplored.begin() + nb, unexplored.end(),
                              [&](int a, int b) { return score[a] > score[b]; });
        }
        bases.clear();
        for (int b = 0; b < nb; b++) {
            PlsEntry& x = arc.e[unexplored[b]];
            x.explored = true;
            bases.push_back({x.genes, x.f1, x.f2, true, x.stamp});
        }
        st.select_ms += ms_since(ts);

        ts = Clock::now();
        #pragma omp parallel for schedule(dynamic, 1)
        for (int b = 0; b < nb; b++) {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            auto& tm = tms[tid];
            const PlsEntry& base = bases[b];
            EvalWorkspace& gws = gen_ws[tid];
            EvalWorkspace& ews = eval_ws[tid];
            std::vector<Move> moves;
            std::vector<int> cand;
            std::vector<std::pair<int, int>> shift_log;
            auto tg = Clock::now();
            load_occupancy(prob, base.genes, gws);
            if (P.bound_prune) {
                const auto bnd = [&](double lb1, double lb2) {
                    return arc.dominated(base.f1 + lb1, base.f2 + lb2);
                };
                generate_moves(prob, base.genes, gws, scratch[tid], P.partners, true, moves,
                               P.move_mask, bnd);
            } else {
                generate_moves(prob, base.genes, gws, scratch[tid], P.partners, true, moves,
                               P.move_mask);
            }
            if (P.compress == 4) build_by_type(prob, base.genes, scratch[tid]);
            n_moves[b] = static_cast<long>(moves.size());
            tm[0] += ms_since(tg);

            tg = Clock::now();
            // Full tie-break so the kept move never depends on generation order.
            std::sort(moves.begin(), moves.end(), [](const Move& a, const Move& c) {
                return std::tie(a.d1, a.d2, a.j1, a.k1, a.j2, a.k2, a.kind)
                     < std::tie(c.d1, c.d2, c.j1, c.k1, c.j2, c.k2, c.kind);
            });
            auto& outb = found[b];
            outb.clear();
            double best_d2 = std::numeric_limits<double>::infinity();
            for (const Move& mv : moves) {
                if (mv.d2 >= best_d2 - 1e-9) continue;
                best_d2 = mv.d2;
                if (arc.dominated(base.f1 + mv.d1, base.f2 + mv.d2)) continue;
                Individual nbh;
                nbh.genes = base.genes;
                apply_move(nbh.genes, mv);
                auto tc = Clock::now();
                if (P.compress == 4)
                    compress_local(nbh, base.genes, mv, prob, gws, scratch[tid], cand, shift_log);
                else
                    pls_compress(nbh, prob, ews, P.compress);
                tm[2] += ms_since(tc);
                tc = Clock::now();
                evaluate(nbh, prob, ews);
                tm[3] += ms_since(tc);
                if (nbh.cv > 0) continue;   // cannot happen (checked by check_moves)
                outb.push_back({std::move(nbh.genes), nbh.f1, nbh.f2, false, 0});
            }
            tm[1] += ms_since(tg);
        }
        st.parallel_ms += ms_since(ts);

        ts = Clock::now();
        for (int b = 0; b < nb; b++) {
            st.explored++;
            st.moves += n_moves[b];
            for (PlsEntry& c : found[b]) {
                st.offered++;
                c.stamp = stamp++;
                if (arc.insert(std::move(c))) st.inserted++;
            }
        }
        if (P.max_archive > 0) arc.thin(static_cast<size_t>(P.max_archive));
        st.max_archive_seen = std::max<long>(st.max_archive_seen, (long)arc.e.size());
        st.merge_ms += ms_since(ts);
    }
    redecode_archive();
    snap(true);

    for (const auto& tm : tms) {
        st.gen_ms += tm[0];
        st.mat_ms += tm[1] - tm[2] - tm[3];
        st.compress_ms += tm[2];
        st.eval_ms += tm[3];
    }
    st.materialised = st.offered;
    ResultList out;
    out.reserve(arc.e.size());
    Individual tmp;
    for (const PlsEntry& x : arc.e) {
        tmp.genes = x.genes;
        out.emplace_back(extract_assignment(tmp, prob), x.f1, x.f2);
    }
    st.ms = ms_since(t0);
    return {std::move(out), st};
}
