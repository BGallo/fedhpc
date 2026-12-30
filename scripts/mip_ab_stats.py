"""Paired A/B statistics of MIP runs repeated over row/column orderings.

Input: JSONL rows with arm, instance, order, status, objective, bound, nodes,
seconds, work (minimisation or maximisation; the sense is read from the
values). Both arms of a pair ran the same ordering. Orderings of one model
are repeats, models the independent units: each model gives the mean of its
paired differences, and the test and interval are over models.

  python scripts/mip_ab_stats.py rows.jsonl base candidate [--undecided 0.05]

Positive differences favour the candidate:
  bound    bound gap closed: the bounds' difference over the distance from the
           weakest bound to the best objective seen on the model
  primal   primal gap to that best objective (1 without a solution)
  work     log(base work / candidate work), pairs both arms solve
  solved   +1 only the candidate solves the pair, -1 only the base
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np
from scipy import stats


def solved(r):
    return r["status"] in ("optimal", "infeasible")


def differences(rows, a, b):
    """{metric: {instance: [paired differences]}}."""
    runs = defaultdict(dict)
    for r in rows:
        runs[r["instance"]][r["order"], r["arm"]] = r
    out = {k: {} for k in ("bound", "primal", "work", "solved")}
    for m, R in sorted(runs.items()):
        pairs = [(R[o, a], R[o, b]) for o, arm in sorted(R) if arm == a and (o, b) in R]
        objs = [r["objective"] for r in R.values() if r["objective"] is not None]
        bounds = [r["bound"] for r in R.values() if r["bound"] is not None and math.isfinite(r["bound"])]
        if not pairs:
            continue
        out["solved"][m] = [float(solved(y)) - float(solved(x)) for x, y in pairs]
        w = [math.log(x["work"] / y["work"]) for x, y in pairs if solved(x) and solved(y)]
        if w:
            out["work"][m] = w
        if not objs:
            continue
        gaps = [r["bound"] - r["objective"] for r in R.values()
                if r["objective"] is not None and r["bound"] is not None and math.isfinite(r["bound"])]
        sign = -1.0 if gaps and np.median(gaps) > 0 else 1.0   # maximisation: the bound lies above
        best = min(sign * v for v in objs)

        def primal(r):
            if r["objective"] is None:
                return 1.0
            v = sign * r["objective"]
            return 0.0 if v == best else min(1.0, abs(v - best) / max(abs(v), abs(best)))
        out["primal"][m] = [primal(x) - primal(y) for x, y in pairs]
        if bounds:
            weakest = min(sign * v for v in bounds)
            span = best - weakest
            if span > 1e-9 * (1 + abs(best)):
                def closed(r):
                    v = sign * r["bound"] if r["bound"] is not None and math.isfinite(r["bound"]) else weakest
                    return min(1.0, max(0.0, (v - weakest) / span))
                out["bound"][m] = [closed(y) - closed(x) for x, y in pairs]
    return out


def summary(d, seed=0):
    """Over models: mean of the per-model means, 95 % bootstrap interval,
    Wilcoxon signed-rank p, and the spread within and between models."""
    mean = np.array([np.mean(v) for v in d.values()])
    if not len(mean):
        return None
    rng = np.random.default_rng(seed)
    boot = mean[rng.integers(0, len(mean), (10000, len(mean)))].mean(axis=1)
    within = [np.var(v, ddof=1) for v in d.values() if len(v) > 1]
    nz = mean[np.abs(mean) > 1e-12]
    return dict(models=len(mean), pairs=sum(map(len, d.values())), mean=mean.mean(), low=np.quantile(boot, 0.025),
                high=np.quantile(boot, 0.975), p=stats.wilcoxon(nz).pvalue if len(nz) else 1.0,
                better=int((mean > 1e-12).sum()), worse=int((mean < -1e-12).sum()),
                sd_within=math.sqrt(np.mean(within)) if within else 0.0, sd_between=mean.std(ddof=1) if len(mean) > 1 else 0.0)


def by_model(d):
    """(instance, mean, sd, n, t-test p, Holm-adjusted p), smallest p first."""
    t = []
    for m, v in d.items():
        v = np.asarray(v)
        sd = v.std(ddof=1) if len(v) > 1 else math.nan
        p = 1.0 if len(v) < 2 or np.allclose(v, 0) else 0.0 if sd == 0 else stats.ttest_1samp(v, 0.0).pvalue
        t.append([m, v.mean(), sd, len(v), p])
    t.sort(key=lambda r: r[-1])
    top = 0.0
    for k, r in enumerate(t):
        top = max(top, min(1.0, r[-1] * (len(t) - k)))
        r.append(top)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows")
    ap.add_argument("base")
    ap.add_argument("candidate")
    ap.add_argument("--models", type=int, default=8, help="models listed per metric")
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.rows)]
    for k, d in differences(rows, a.base, a.candidate).items():
        s = summary(d)
        if not s:
            continue
        print("{0}: {mean:+.4f} [{low:+.4f}, {high:+.4f}] p={p:.3f} | {models} models, {pairs} pairs, {better} better {worse} worse"
              " | sd within {sd_within:.3f} between {sd_between:.3f}".format(k, **s))
        for m, mean, sd, n, p, ph in by_model(d)[:a.models]:
            if mean:
                print(f"    {m:28s} {mean:+.4f} sd {sd:.4f} n {n} p {p:.4f} adjusted {ph:.3f}")


if __name__ == "__main__":
    main()
