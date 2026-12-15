"""Paired inference for the full branching rerun. One row of contrasts per model."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from mip_branch_bench import CASES, VARIANTS
from mip_branch_summary import load, solved


# The archived factorial experiment predates the unconditional pooled prior.
HISTORICAL = "B P I Q PI PQ IQ PIQ A".split()


def clean(block):
    return all((solved(r) or r["work"] >= r["budget"]) and r["work"] <= 1.05*r["budget"]
               for r in block.values())


def comparisons(blocks, fraction=1.0, common_stop=False, variants=VARIANTS):
    # Use the same resampling indices for all paired contrasts.
    costs, finishes = [], []
    for _, block in sorted(blocks.items()):
        budget = block["B"]["budget"] * fraction
        assert len({r["budget"] for r in block.values()}) == 1
        if common_stop:
            # Right-censor all paths at the first unfinished search's stop.
            # Do not change phase allocations by solving with a smaller work_limit.
            budget = min([budget] + [r["work"] for r in block.values() if not solved(r)])
            if budget <= 0:
                raise ValueError("Cannot compare a zero-work timeout")
        success = [solved(block[v]) and block[v]["work"] <= budget for v in variants]
        costs.append([max(1, block[v]["work"]) / budget if ok else 1.
                      for v, ok in zip(variants, success)])
        finishes.append(success)
    costs, finishes = np.array(costs), np.array(finishes)
    delta = np.log(costs[:, 1:] / costs[:, :1])
    rng = np.random.default_rng(115)
    sims = np.vstack([delta[rng.integers(0, len(delta), (500, len(delta)))].mean(axis=1)
                      for _ in range(100)])
    # Conservative family-wise 95% coverage across comparisons to B.
    alpha = .025 / delta.shape[1]
    lower, upper = np.exp(np.quantile(sims, [alpha, 1-alpha], axis=0))
    ratios = np.exp(delta.mean(axis=0))
    for i, v in enumerate(variants[1:]):
        w = int((finishes[:, i+1] & ~finishes[:, 0]).sum())
        l = int((finishes[:, 0] & ~finishes[:, i+1]).sum())
        p = binomtest(w, w+l, .5).pvalue if w+l else 1.
        yield dict(variant=v, models=len(delta), baseline=int(finishes[:, 0].sum()),
                   proofs=int(finishes[:, i+1].sum()), gained=w, lost=l,
                   ratio=round(float(ratios[i]), 5), lower=round(float(lower[i]), 5),
                   upper=round(float(upper[i]), 5), adjusted_sign_p=round(min(1., p*len(ratios)), 6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--partial", action="store_true", help="Use only complete blocks")
    args = parser.parse_args()
    blocks = load(args.file)
    variants = HISTORICAL if any("P" in v for b in blocks.values() for v in b) else VARIANTS
    expected = set(variants)
    if args.partial:
        blocks = {k: b for k, b in blocks.items() if set(b) == expected}
    else:
        assert len(blocks) == 240 and all(set(b) == expected for b in blocks.values())
    assert all(k[1] == 0 for k in blocks)
    subsets = dict(all=blocks, common=blocks,
                   remaining={k: b for k, b in blocks.items() if k[0] not in CASES},
                   clean={k: b for k, b in blocks.items() if clean(b)},
                   tree={k: b for k, b in blocks.items() if b["B"]["decisions"] > 0})
    rows = []
    for group, subset in subsets.items():
        if not subset:
            continue
        for fraction in ([1., .75, .5] if group == "all" else [1.]):
            print(group, len(subset), fraction)
            for r in comparisons(subset, fraction, common_stop=group == "common", variants=variants):
                rows.append(dict(group=group, budget_fraction=fraction, **r))
                print(r["variant"], r["proofs"], r["gained"], r["lost"], r["ratio"],
                      r["lower"], r["upper"], r["adjusted_sign_p"])
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
