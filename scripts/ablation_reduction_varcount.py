"""Ablation of the SpaceTime reductions on the 108 generated instances: how many
variables each exact reduction removes (docs/formulation_reductions.tex:
N1 normal patterns, R1 collapse_unbounded, R2 pareto_unbounded,
R3 rejection_deadlines, LX lex_deadlines).

Variables are counted the way SpaceTimeFormulation.build creates them, without
building the Gurobi model:
  x[j,m,t]  binary   one per allowed start after the reductions;
  y[m,t]    integer  H per flow type (types dropped by R1 have none);
  z[m]      binary   one per type with a fixed cost (unchanged by every rule).
``--validate NAME ...`` builds the real models for those instances and checks
the count against Gurobi's NumVars.

R3 and LX depend on the objective the model is built for, so every instance is
counted in five solve contexts, as the bench (bench_generated.py) builds them:
  lex_f2      objective None       (R1, R2, N1 apply)
  lex_f1      objective LEX_F1     (+ LX)
  ws_0.25/0.5/0.75  objective (w1, w2) of the weighted sum, from the reference
              points of results/generated_bench/bench_io_noreduc.jsonl (+ R3).
              Degenerate references (f1_0 == f1_T) are solved as min f2 with
              objective None, so R3 does not apply there.
Per context: no reduction, each reduction alone, all, and all but one.

    uv run python scripts/ablation_reduction_varcount.py [--workers 8]
    uv run python scripts/ablation_reduction_varcount.py --validate A_fedhpc_n100_lE_iH
Output: results/generated_bench/reduction_ablation/varcount.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT_DIR = ROOT / "results/generated_bench/reduction_ablation"
BENCH = ROOT / "results/generated_bench/bench_io_noreduc.jsonl"
LAMS = (0.25, 0.5, 0.75)
FLAGS = {"N1": "normal_patterns", "R1": "collapse_unbounded", "R2": "pareto_unbounded",
         "R3": "rejection_deadlines", "LX": "lex_deadlines"}
OFF = dict(normal_patterns=False, collapse_unbounded=False, pareto_unbounded=False,
           rejection_deadlines=False, lex_deadlines=False)


def configs(rules: list[str]) -> dict[str, frozenset]:
    out = {"none": frozenset(), "all": frozenset(rules)}
    for r in rules:
        out[r] = frozenset([r])
        out["all-" + r] = frozenset(rules) - {r}
    return out


def formulation(on: frozenset):
    from fedhpc.formulations import SpaceTimeFormulation
    return SpaceTimeFormulation(**{**OFF, **{FLAGS[r]: True for r in on}})


def count_vars(fmt, inst, objective) -> dict:
    """Mirror of SpaceTimeFormulation.build's variable creation (grid flow)."""
    from fedhpc.formulations import _normal_pattern_graph_data, nonnegative_data, unbounded_types
    assert not fmt.compressed_flow
    S = _normal_pattern_graph_data(inst)[0] if fmt.normal_patterns else inst.T
    reducing = any((fmt.collapse_unbounded, fmt.pareto_unbounded,
                    fmt.rejection_deadlines, fmt.lex_deadlines))
    reduced = reducing and nonnegative_data(inst)
    if reduced:
        S, _ = fmt._reduce(inst, S, objective)
    else:
        S = {(j.id, m): S[j.id, m] for j in inst.jobs for m in inst.F[j.id]}
    no_flow = unbounded_types(inst) if reduced and fmt.collapse_unbounded else set()
    nx = sum(len(S[j.id, m]) for j in inst.jobs for m in inst.F[j.id] if (j.id, m) in S)
    ny = (len(inst.instance_types) - len(no_flow)) * inst.horizon
    nz = sum(1 for m in inst.instance_types if m.fixed_cost)
    return dict(x=nx, y=ny, z=nz, total=nx + ny + nz)


def contexts(rec: dict) -> dict:
    from fedhpc.formulations import LEX_F1
    from fedhpc.model import weighted_sum_degenerate, weighted_sum_terms
    f1_T, f2_T = rec["lex_f1"]["f1"], rec["lex_f1"]["f2"]
    f1_0, f2_0 = rec["lex_f2"]["f1"], rec["lex_f2"]["f2"]
    out = {"lex_f2": (None, ["N1", "R1", "R2"]), "lex_f1": (LEX_F1, ["N1", "R1", "R2", "LX"])}
    degenerate = weighted_sum_degenerate(f1_T, f2_T, f1_0, f2_0)
    for lam in LAMS:
        if degenerate:
            out[f"ws_{lam}"] = (None, ["N1", "R1", "R2"])
        else:
            w1, w2, _ = weighted_sum_terms(lam, f1_T, f2_T, f1_0, f2_0)
            out[f"ws_{lam}"] = ((w1, w2), ["N1", "R1", "R2", "R3"])
    return out


def load(name: str):
    from fedhpc import instance_gen as g
    from fedhpc.data import Instance
    path = g.DATA / "generated" / f"{name}.json"
    return Instance.from_file(path) if path.exists() else g.build(name)


def run_one(name: str, rec: dict) -> list[dict]:
    inst = load(name)
    rows, cache = [], {}
    base = dict(name=name, cls=rec["cls"], workload=rec["workload"], count=rec["count"],
                load=rec["load"], io=rec["io"], n_jobs=len(inst.jobs), horizon=inst.horizon,
                n_types=len(inst.instance_types))
    for ctx, (objective, rules) in contexts(rec).items():
        for cfg, on in configs(rules).items():
            key = (on, objective)
            if key not in cache:
                cache[key] = count_vars(formulation(on), inst, objective)
            rows.append(dict(base, context=ctx, degenerate="R3" not in rules and ctx.startswith("ws"),
                             config=cfg, on=sorted(on), **cache[key]))
    return rows


def validate(names: list[str], bench: dict) -> None:
    for name in names:
        inst = load(name)
        for ctx, (objective, rules) in contexts(bench[name]).items():
            for cfg, on in configs(rules).items():
                fmt = formulation(on)
                mdl, _ = fmt.build(inst, objective=objective)
                mdl.update()
                c = count_vars(fmt, inst, objective)
                ok = c["total"] == mdl.NumVars and c["x"] + c["z"] == mdl.NumBinVars
                print(f"{name} {ctx:8s} {cfg:8s} counted {c['total']:>10,} gurobi {mdl.NumVars:>10,}"
                      f" {'ok' if ok else 'MISMATCH'}", flush=True)
                mdl.dispose()
                if not ok:
                    raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--validate", nargs="*")
    args = ap.parse_args()
    bench = {r["name"]: r for r in map(json.loads, BENCH.read_text().splitlines())}
    if args.validate:
        validate(args.validate, bench)
        return
    names = sorted(json.loads((ROOT / "data/generated/manifest.json").read_text()))
    assert len(names) == 108 and set(names) <= set(bench), "bench anchors missing"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "varcount.jsonl"
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(run_one, n, bench[n]): n for n in names}
        for i, f in enumerate(as_completed(futs), 1):
            rows += f.result()
            print(f"[{i}/{len(names)}] {futs[f]}", flush=True)
    rows.sort(key=lambda r: (r["name"], r["context"], r["config"]))
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(out)


if __name__ == "__main__":
    main()
