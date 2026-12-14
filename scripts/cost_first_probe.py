"""Probe cost-first (f1_0) estimators against the exact value on a few generated
instances, for the GA reference-point study (MOSPACE review). On these
instances every job has an on-prem option, so the cost-first extreme is
min f1 on premises only (f2_0 = 0).

    uv run python scripts/cost_first_probe.py NAME [NAME ...]
"""
from __future__ import annotations

import bisect
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fedhpc import baselines, moea  # noqa: E402
from fedhpc import instance_gen as gen  # noqa: E402
from fedhpc.data import Instance  # noqa: E402

GAMID = dict(shortlist=48, pop_size=16, n_gen=120, adapt=215)
URGENT = 1 << 22


def onprem_instance(name):
    d = json.loads((gen.DATA / "generated" / f"{name}.json").read_text())
    d["instance_types"] = [t for t in d["instance_types"] if t["kind"] == "on-prem"]
    return Instance.from_dict(d)


def spt_promote(inst, max_rounds=50):
    """Serial earliest-start list schedule on the on-prem types in SPT order
    (shortest min p_occ first, then arrival); jobs it cannot place are moved to
    the front and the schedule rebuilt, until every job fits."""
    onprem = baselines._onprem_ids(inst)
    pmin = {j.id: min(inst.p_occ[j.id, m] for m in inst.F[j.id] if m in onprem) for j in inst.jobs}
    arr = {j.id: j.arrival for j in inst.jobs}
    promoted: list[int] = []
    rounds = 0
    while True:
        rounds += 1
        rest = sorted((j for j in pmin if j not in set(promoted)), key=lambda j: (pmin[j], arr[j], j))
        state = baselines._Capacity.fresh(inst)
        asg, miss = {}, []
        for jid in promoted + rest:
            best = None
            for mid in inst.F[jid]:
                if mid not in onprem:
                    continue
                t = state.earliest_start(jid, mid)
                if t is not None and (best is None or t + inst.p_occ[jid, mid] < best[0]):
                    best = (t + inst.p_occ[jid, mid], t, mid)
            if best is None:
                miss.append(jid)
                continue
            state.place(jid, best[2], best[1])
            asg[jid] = (best[2], best[1])
        if not miss or rounds >= max_rounds:
            sol = baselines.make_solution(inst, asg)
            return sol.f1, len(asg), rounds
        promoted += sorted(miss, key=lambda j: pmin[j], reverse=True)


def _latest_start(state, inst, jid, mid):
    """Latest feasible start of a one-node job on a finite type, or None."""
    rng, p = inst.T[jid, mid], inst.p_occ[jid, mid]
    fs = state.full[mid]
    t = rng.stop - 1
    while t >= rng.start:
        j = bisect.bisect_left(fs, t + p) - 1
        if j >= 0 and fs[j] >= t:
            t = fs[j] - p                              # jump before the blocking slot
        else:
            return t
    return None


def _unplace(state, inst, jid, mid, t):
    row, c, fs = state.occ[mid], state.cap[mid], state.full[mid]
    for s in range(t, t + inst.p_occ[jid, mid]):
        before = row[s]
        row[s] -= 1
        if before >= c > row[s]:
            fs.pop(bisect.bisect_left(fs, s))


def spt_alap_shift(inst, max_rounds=200):
    """Like spt_promote, but promoted (window-tight) jobs are placed as late as
    their window allows, the rest in SPT order at their earliest start; then a
    left-shift pass moves every job, in start order, to its earliest feasible
    start on any on-prem type (never later, so f1 can only fall)."""
    onprem = baselines._onprem_ids(inst)
    pmin = {j.id: min(inst.p_occ[j.id, m] for m in inst.F[j.id] if m in onprem) for j in inst.jobs}
    arr = {j.id: j.arrival for j in inst.jobs}
    promoted: list[int] = []
    for rounds in range(1, max_rounds + 1):
        state = baselines._Capacity.fresh(inst)
        asg, miss = {}, []
        for jid in promoted:
            best = None
            for mid in inst.F[jid]:
                if mid in onprem:
                    t = _latest_start(state, inst, jid, mid)
                    if t is not None and (best is None or t + inst.p_occ[jid, mid] < best[0]):
                        best = (t + inst.p_occ[jid, mid], t, mid)
            if best is None:
                miss.append(jid); continue
            state.place(jid, best[2], best[1]); asg[jid] = (best[2], best[1])
        pset = set(promoted)
        for jid in sorted((j for j in pmin if j not in pset), key=lambda j: (pmin[j], arr[j], j)):
            best = None
            for mid in inst.F[jid]:
                if mid in onprem:
                    t = state.earliest_start(jid, mid)
                    if t is not None and (best is None or t + inst.p_occ[jid, mid] < best[0]):
                        best = (t + inst.p_occ[jid, mid], t, mid)
            if best is None:
                miss.append(jid); continue
            state.place(jid, best[2], best[1]); asg[jid] = (best[2], best[1])
        if not miss:
            break
        promoted += sorted((j for j in miss if j not in pset), key=lambda j: pmin[j], reverse=True)
    for _ in range(3):                                  # left-shift passes
        moved = 0
        for jid in sorted(asg, key=lambda j: asg[j][1]):
            mid0, t0 = asg[jid]
            _unplace(state, inst, jid, mid0, t0)
            best = (t0 + inst.p_occ[jid, mid0], t0, mid0)
            for mid in inst.F[jid]:
                if mid in onprem:
                    t = state.earliest_start(jid, mid)
                    if t is not None and t + inst.p_occ[jid, mid] < best[0]:
                        best = (t + inst.p_occ[jid, mid], t, mid)
            state.place(jid, best[2], best[1])
            moved += asg[jid] != (best[2], best[1])
            asg[jid] = (best[2], best[1])
        if not moved:
            break
    sol = baselines.make_solution(inst, asg)
    return sol.f1, len(asg), rounds


def gamid_raw(inst, w1, w2, seed, flags, threads=4):
    a, f1, f2, _g, _s = moea._ext.weighted_memetic(
        n_jobs=len(inst.jobs), job_slots=moea._job_slots_ext(inst, require_unit=False),
        type_cap=moea._type_cap(inst, require_unit=False), init_occ=moea._init_occ(inst),
        H=inst.horizon, jobs=moea._dispatch_jobs(inst), w1=w1, w2=w2, f1_cap=1e18, seed=seed,
        n_threads=threads, ls_moves=8, restart_patience=6, xover_mode=2, mu=-1.0, ablate=0,
        nodes=moea._dispatch_nodes(inst), flags=flags, **GAMID)
    return f1, len(a)


def ils_raw(inst, seed, flags, threads=4):
    a, f1, f2, _g, _st = moea._ext.weighted_dispatch(
        H=inst.horizon, jobs=moea._dispatch_jobs(inst), type_cap=moea._type_cap(inst, require_unit=False),
        init_occ=moea._init_occ(inst), w1=1.0, w2=0.0, f1_cap=1e18, seed=seed, n_threads=threads,
        K=64, n_kicks=16, kick_size=16, flags=flags, mu=-1.0, kick_patience=5, K_max=256,
        nodes=moea._dispatch_nodes(inst))
    return f1, len(a)


def main():
    bench = {(r := json.loads(l))["name"]: r for l in
             (ROOT / "results/generated_bench/bench_io_noreduc.jsonl").read_text().splitlines() if l.strip()}
    for name in sys.argv[1:]:
        ex = bench[name]["lex_f2"]
        inst = onprem_instance(name)
        n = len(inst.jobs)
        print(f"== {name}: exact f1_0 {ex['f1']:.0f} ({ex['status']}), n {n}", flush=True)
        rows = []
        t = time.perf_counter(); s = baselines.onprem_only_spt(inst)
        rows.append(("onprem least-slack (current)", s.f1, len(s.assignment), time.perf_counter() - t))
        t = time.perf_counter(); f1, k, rd = spt_promote(inst)
        rows.append((f"SPT + promote ({rd} rounds)", f1, k, time.perf_counter() - t))
        t = time.perf_counter(); f1, k, rd = spt_alap_shift(inst)
        rows.append((f"SPT + ALAP promote + shift ({rd})", f1, k, time.perf_counter() - t))
        for lab, fl in (("GA-mid", 12352), ("GA-mid + urgent", 12352 | URGENT)):
            t = time.perf_counter(); f1, k = gamid_raw(inst, 1.0, 0.0, 42, fl)
            rows.append((lab, f1, k, time.perf_counter() - t))
        for lab, fl in (("ILS", 64 | 4096 | 8192), ("ILS + urgent", 64 | 4096 | 8192 | URGENT)):
            t = time.perf_counter(); f1, k = ils_raw(inst, 42, fl)
            rows.append((lab, f1, k, time.perf_counter() - t))
        for lab, f1, k, dt in rows:
            gap = 100 * (f1 - ex["f1"]) / ex["f1"]
            print(f"   {lab:30s} f1 {f1:10.0f}  gap {gap:7.2f}%  placed {k}/{n}  {dt:6.1f}s", flush=True)


if __name__ == "__main__":
    main()
