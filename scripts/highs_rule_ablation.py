"""Which HiGHS presolve rules remove the columns: each rule off in turn.

    uv run python scripts/highs_rule_ablation.py name [name ...]
"""
import sys

import highspy

NAMES = {5: "dominated col", 6: "forcing row", 7: "forcing col", 8: "free col subst", 9: "doubleton eq",
         10: "dep eqs", 11: "dep free cols", 12: "aggregator", 13: "parallel", 14: "sparsify", 15: "probing",
         16: "enumeration", 17: "dual fixing", 18: "zero-cost singleton", 19: "col stuffing",
         20: "dual-fix probing", 21: "initial sweep", 22: "fourier-motzkin", 23: "weakly dominated col"}


def cols(path, off):
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    if off:
        h.setOptionValue("presolve_rule_off", off)
    h.readModel(path)
    h.presolve()
    return h.getPresolvedLp().num_col_


for name in sys.argv[1:]:
    path = f"benchmarks/mip/miplib2017/benchmark-v2/{name}.mps.gz"
    base = cols(path, 0)
    hits = []
    for b, nm in NAMES.items():
        c = cols(path, 1 << b)
        if c - base > max(20, 0.01 * base):
            hits.append(f"{nm} +{c - base}")
    print(name, "highs cols", base, "|", ", ".join(hits) or "(none alone)", flush=True)
