"""Re-run the <EA>-long controls of compare_pls_vs_sampled_front.py so their
wall time actually matches <EA>+PLS (EA time is not linear in n_gen: seeding
and the final polish are fixed costs).  Iterates n_gen until the run takes at
least 90% of the hybrid's time (max 4 tries), and appends <EA>-eqtime rows.

usage: pls_equal_time_control.py OUT_DIR
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from compare_pls_vs_sampled_front import EAS, FRONTS, NGEN, score  # noqa: E402

from fedhpc.data import Instance  # noqa: E402

out = sys.argv[1]
rp = os.path.join(out, "results.jsonl")
rows = [json.loads(l) for l in open(rp)]
done = {(r["instance"], r["seed"], r["algo"]) for r in rows}
hyb = {(r["instance"], r["seed"], r["algo"].removesuffix("+PLS")): r["t"]
       for r in rows if r["algo"].endswith("+PLS")}
for (name, seed, ea), t_target in sorted(hyb.items()):
    if (name, seed, ea + "-eqtime") in done:
        continue
    ref = np.array(json.load(open(os.path.join(FRONTS, name + ".json")))["points"], float)
    inst = Instance.from_file(f"data/generated/{name}.json")
    n_gen = NGEN
    for _ in range(4):
        t = time.time()
        fr = EAS[ea](inst, seed, n_gen)
        dt, n_run = time.time() - t, n_gen
        if dt >= 0.9 * t_target:
            break
        n_gen = int(n_gen * min(8.0, max(1.2, t_target / max(dt, 1e-3))))
    print(name, end="")
    row = score(name, ea + "-eqtime", seed, fr, dt, ref, dict(n_gen=n_run, t_target=t_target))
    with open(rp, "a") as f:
        f.write(json.dumps(row) + "\n")
