"""Compare paired branching runs, resampling whole instances including all orderings."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

SOLUTIONS = Path("benchmarks/mip/miplib2017/miplib2017-v37.solu")


def load(path):
    blocks = defaultdict(dict)
    for line in Path(path).read_text().splitlines():
        d = json.loads(line)
        if "variant" not in d:  # Existing deg240 wall-clock benchmark
            labels = {"fedmip": "B", "fedmip[pc_prior_combined=True]": "P",
                      "fedmip[sb_adaptive=True]": "A",
                      "fedmip[pc_prior_combined=True;inference_symmetry=True;branch_queue_tiebreak=True]": "PIQ"}
            d.update(variant=labels[d["solver"]], seed=0, budget=d["time_limit"],
                     work=d["seconds"], root=d["extra"].get("root_bound"),
                     feasible=(d.get("check") or {}).get("feasible"))
        key = d["instance"], d["seed"]
        assert d["variant"] not in blocks[key], key
        blocks[key][d["variant"]] = d
    return blocks


def solved(d):
    return d["status"] in ("optimal", "infeasible")


def cost(d):
    return min(1, d["work"] / d["budget"]) if solved(d) else 1


def closure(d, optimum):
    if optimum is None or d["root"] is None or not math.isfinite(d["root"]):
        return np.nan
    gap = abs(optimum - d["root"])
    if gap <= 1e-6 * max(1, abs(optimum)):
        return np.nan
    if solved(d):
        return 1.
    if d["bound"] is None:
        return 0.
    return float(np.clip(1 - abs(optimum - d["bound"]) / gap, 0, 1))


def summary(blocks):
    refs = {s[1]: (s[0], float(s[2]) if s[0] == "=opt=" else None)
            for s in map(str.split, SOLUTIONS.read_text().splitlines()) if len(s) >= 2}
    variants = set(next(iter(blocks.values())))
    assert all(set(b) == variants and len({d["budget"] for d in b.values()}) == 1 for b in blocks.values())
    issues, early = [], []
    for (name, seed), block in blocks.items():
        kind, opt = refs[name]
        for v, d in block.items():
            if d["status"] == "time_limit" and "cpu" in d and d["work"] < d["budget"]:
                early.append((name, seed, v))
            if (d["feasible"] is False or (d["status"] == "infeasible" and kind != "=inf=")
                    or (kind == "=inf=" and d["objective"] is not None)
                    or d["status"] not in ("optimal", "time_limit", "infeasible")
                    or (opt is not None and d["status"] == "optimal" and
                        abs(d["objective"] - opt) > 1.01e-4 * max(1, abs(opt)))):
                issues.append((name, seed, v))
    print(len(blocks), "blocks, issues:", issues, "early stops:", early)
    print("arm solved wins losses capped ratio [95% CI] mean closure delta (pp) [95% CI] incumbent wins/losses")
    for variant in sorted(variants):
        groups = defaultdict(list)
        wins = losses = proofs = better = worse = 0
        for (name, _), block in sorted(blocks.items()):
            a, b = block[variant], block["B"]
            opt = refs[name][1]
            proofs += solved(a)
            wins += solved(a) and not solved(b)
            losses += solved(b) and not solved(a)
            x, y = a["objective"], b["objective"]
            if x is None or y is None:
                better += y is None and x is not None
                worse += x is None and y is not None
            else:
                diff = (x-y) * (-1 if a.get("maximize") else 1)
                tol = 1e-6 * max(1, abs(x), abs(y))
                better += diff < -tol
                worse += diff > tol
            groups[name].append([math.log(cost(a)/cost(b)), 100*(closure(a, opt)-closure(b, opt))])
        cols = []
        for i in (0, 1):
            data = [[r[i] for r in rows if math.isfinite(r[i])] for rows in groups.values()]
            means = np.array([np.mean(x) for x in data if x])
            if not len(means):
                cols.append("NA")
                continue
            samples = np.random.default_rng(115).choice(means, (10000, len(means))).mean(axis=1)
            values = np.r_[means.mean(), np.quantile(samples, [.025, .975])]
            cols.append(np.round(np.exp(values) if i == 0 else values, 4).tolist())
        print(variant, proofs, wins, losses, *cols, better, worse)
    if set("B P I Q PI PQ IQ PIQ".split()) <= variants:
        print("Marginal effect over four backgrounds: flag, proof gains/losses, ratio [95% CI]")
        for flag in "PIQ":
            gains = losses = 0
            paired = defaultdict(list)
            for (name, _), block in sorted(blocks.items()):
                for enabled in sorted(variants):
                    if flag not in enabled or "A" in enabled:
                        continue
                    on, off = block[enabled], block[enabled.replace(flag, "") or "B"]
                    gains += solved(on) and not solved(off)
                    losses += solved(off) and not solved(on)
                    paired[name].append(math.log(cost(on) / cost(off)))
            means = np.array([np.mean(values) for values in paired.values()])
            samples = np.random.default_rng(115).choice(means, (10000, len(means))).mean(axis=1)
            print(flag, gains, losses, np.exp(np.r_[means.mean(), np.quantile(samples, [.025, .975])]).round(4))


def repeat_check(original, repeat):
    fields = ("status", "nodes", "objective", "bound", "work", "lp", "root", "decisions")
    changed, noise = [], []
    for key, block in repeat.items():
        for variant, d in block.items():
            first = original[key][variant]
            assert d["budget"] == first["budget"]
            if any(first[k] != d[k] for k in fields):
                changed.append((key, variant))
            noise.append(abs(d["seconds"] / first["seconds"] - 1))
    print(len(noise), "replays, changed:", changed, "median absolute time change:", np.median(noise))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--max-overrun", type=float, help="Drop whole blocks above this fractional excess")
    args = parser.parse_args()
    if args.replay:
        if len(args.files) != 2:
            parser.error("--replay needs an original and a repeat file")
        repeat_check(*map(load, args.files))
    else:
        for filename in args.files:
            print(filename)
            blocks = load(filename)
            for key, block in list(blocks.items()):
                if key[0] in args.exclude or (args.max_overrun is not None and any(
                        d["work"] > d["budget"] * (1 + args.max_overrun) for d in block.values())):
                    print("Excluded", key)
                    del blocks[key]
            summary(blocks)
