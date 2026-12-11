"""Where does PLS lose to the exact front?  Per instance:

1. Solve a few exact ε points (min f2 s.t. f1 <= ε, lex f1) WITH their
   schedules (cached in OUT/exact_<name>.json).
2. Decoder test: keep each exact solution's job -> type choice, drop its start
   times and re-schedule with every decoder (decode_variants).  The f1 excess
   over the exact f1 is the part of the gap the *scheduling* step alone loses.
3. PLS (NSGA-II seeds, TL seconds): for each exact point, the PLS solution with
   the least f1 among those with f2 <= f2*; report its f1 excess, how many jobs
   sit on a different type than in the exact solution, and the f1 excess of
   re-decoding PLS's own types (scheduling quality of PLS's solution).
4. PLS seeded with the exact solutions only: exact hits kept / front filled.

usage: pls_gap_diagnosis.py OUT_DIR INSTANCE.json [...]   env: TL (10), NEPS (4)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from fedhpc import moea as M
from fedhpc.data import Instance
from fedhpc.formulations import SpaceTimeFormulation, configure_env
from fedhpc.metrics import compare_fronts
from fedhpc.pareto import _make_lexmin_bounded

TL = float(os.environ.get("TL", 10))
NEPS = int(os.environ.get("NEPS", 4))
FRONTS = "results/generated_bench/moea_vs_sampled/fronts"


def exact_solutions(out, name, inst):
    p = os.path.join(out, f"exact_{name}.json")
    if os.path.exists(p):
        return json.load(open(p))
    fr = json.load(open(os.path.join(FRONTS, name + ".json")))
    eps = [float(l["tag"].split("<=")[1]) for l in fr["log"]
           if l["tag"].startswith("f1<=") and l["status"] == "optimal"]
    eps = [eps[i] for i in np.linspace(0, len(eps) - 1, min(NEPS, len(eps))).round().astype(int)]
    lb, _ = _make_lexmin_bounded(inst, SpaceTimeFormulation(), {"OutputFlag": 0},
                                 per_solve_time_limit=300, n_seed_retries=2)
    sols = []
    for e in eps:
        s = lb("f2", "f1", "f1", e)
        if s.status != "optimal":
            continue
        sols.append(dict(eps=e, f1=s.f1, f2=s.f2,
                         assignment={str(k): list(v) for k, v in s.assignment.items()}))
        print(f"  exact f1<={e:.0f}: f1={s.f1:.2f} f2={s.f2:.4f}", flush=True)
    json.dump(sols, open(p, "w"))
    return sols


class _S:
    def __init__(self, asg):
        self.assignment = asg


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    os.makedirs(out, exist_ok=True)
    configure_env(verbose=False)
    report = []
    for path in paths:
        name = os.path.basename(path).removesuffix(".json")
        inst = Instance.from_file(path)
        print(f"\n=== {name} ({len(inst.jobs)} jobs)", flush=True)
        ex = exact_solutions(out, name, inst)
        if not ex:
            continue
        args = dict(n_jobs=len(inst.jobs), job_slots=M._job_slots_ext(inst),
                    type_cap=M._type_cap(inst), init_occ=M._init_occ(inst))
        slots = M._job_slots(inst)
        ex_g = M.genomes_from_solutions(
            inst, [_S({int(k): tuple(v) for k, v in e["assignment"].items()}) for e in ex])
        assert len(ex_g) == len(ex), "exact solution not representable in the slot genome"
        dec = M._ext.decode_variants(**args, genomes=ex_g)

        # PLS from NSGA-II seeds.
        ea = M.nsga2_frontier(inst, pop_size=200, n_gen=300, seed=42)
        pls = M.pareto_local_search(inst, ea, time_limit=TL, seed=42)
        pls_g = M.genomes_from_solutions(inst, pls)
        pls_pts = np.array([(s.f1, s.f2) for s in pls])

        # PLS from the exact solutions only.
        pe, st = M.pareto_local_search(inst, ex_g, heuristic_seeds=False, time_limit=TL,
                                       seed=42, return_stats=True)
        ref = np.array(json.load(open(os.path.join(FRONTS, name + ".json")))["points"])
        m_ex = compare_fronts(np.array([(s.f1, s.f2) for s in pe]), ref,
                              ideal=ref.min(0), nadir=ref.max(0))
        m_pl = compare_fronts(pls_pts, ref, ideal=ref.min(0), nadir=ref.max(0))
        f1_span = ref[:, 0].max() - ref[:, 0].min()

        for e, g, d in zip(ex, ex_g, dec):
            f1s = e["f1"]
            row = dict(instance=name, eps=e["eps"], f1=f1s, f2=e["f2"],
                       given_f1=d["given"][0],
                       decoder_gap={k: (v[0] - f1s) / f1_span for k, v in d.items()
                                    if k != "given" and v[2] == 0 and abs(v[1] - e["f2"]) < 1e-6})
            ok = np.where(pls_pts[:, 1] <= e["f2"] + 1e-6)[0]
            if len(ok):
                i = ok[np.argmin(pls_pts[ok, 0])]
                pg = pls_g[i]
                types_e = [slots[j][g[j]][0] for j in range(len(g))]
                types_p = [slots[j][pg[j]][0] for j in range(len(g))]
                ddp = M._ext.decode_variants(**args, genomes=[pg])[0]
                row.update(
                    pls_f1_gap=(pls_pts[i, 0] - f1s) / f1_span,
                    pls_f2=float(pls_pts[i, 1]),
                    jobs_other_type=int(sum(a != b for a, b in zip(types_e, types_p))),
                    pls_redecode_gain=min((v[0] - pls_pts[i, 0]) / f1_span for k, v in ddp.items()
                                          if k != "given" and v[2] == 0
                                          and v[1] <= pls_pts[i, 1] + 1e-6))
            report.append(row)
            best_dec = min(row["decoder_gap"].items(), key=lambda kv: kv[1]) if row["decoder_gap"] else None
            print(f"  ε={e['eps']:.0f}: exact f1={f1s:.1f} f2={e['f2']:.3f} | "
                  f"decoders on exact types: best {best_dec[0]}={best_dec[1]:+.4f}, "
                  f"repair_o0={row['decoder_gap'].get('repair_o0', float('nan')):+.4f} | "
                  f"PLS f1 gap {row.get('pls_f1_gap', float('nan')):+.4f}, "
                  f"jobs on other type {row.get('jobs_other_type')}, "
                  f"PLS re-decode gain {row.get('pls_redecode_gain', float('nan')):+.4f}", flush=True)
        print(f"  PLS(NSGA-II seeds): IGD+={m_pl['igd_plus']:.4f} exact={m_pl['exact']}; "
              f"PLS(exact seeds): IGD+={m_ex['igd_plus']:.4f} exact={m_ex['exact']} "
              f"card={m_ex['card']} conv={st['converged']}", flush=True)
        report.append(dict(instance=name, summary=True, pls_igd_plus=m_pl["igd_plus"],
                           exactseeded_igd_plus=m_ex["igd_plus"], exactseeded_exact=m_ex["exact"],
                           exactseeded_card=m_ex["card"]))
    with open(os.path.join(out, "gap_report.jsonl"), "a") as f:
        for r in report:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
