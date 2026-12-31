# Strong-branching controller (30 December 2026)

`sb_controller`: strong branching's pivot allowance is multiplied by a moving
average of what its recent calls were worth, from 1 down to a floor of 0.1. A
call is worth 1 when it proves a side empty, otherwise 1 - sqrt(a / c), with c
and a the products of the two children's gains for the variable chosen and for
the one pseudocosts alone would have taken. It decides only whether candidates
are tested, never what is pruned.

Arms: `base` (allowance 20000 + half the node LPs' pivots), `ctl` (the
controller on that allowance), `low` (a fixed 2000 + a twentieth). One thread,
`work_stop=1`, 20 runs at a time, the same row and column permutation for the
arms of a pair. Rows: `sb_controller_20261230.jsonl` (`stage`, `set`).
Statistics: `scripts/mip_ab_stats.py`. Models are the units, orderings their
repeats; intervals are 95 % bootstrap, p is Wilcoxon's signed-rank test over
models. Positive favours the second arm.

## Stage 1: all candidate models

75 models that time out (4 orderings, 6e9 work) and 21 that solve (6 orderings,
2.4e10 work), 150 s cap. Controller against base: bound gap closed +0.002
[-0.020, +0.017] on 54 models with a known objective, though 24 better and 3
worse (p < 0.001); log work +0.020 [-0.011, +0.052]. Not decided. Most of the
loss is snp-02-004-104, whose controller runs ended at the clock, not at their
work.

## Stage 2: the undecided models, fresh orderings

The 33 and 18 models on which the controller changed a result in stage 1, 12
new orderings, 500 s cap. Stage 1 chose the models, so only the new runs count
here, and the effects are those on models the controller touches. No timeout
run reached the cap; 14 of the solved set's did.

| Set, measure | ctl against base | low against base | ctl against low |
|---|---|---|---|
| Timeouts, bound gap closed | **+0.015 [+0.007, +0.026]**, p < 0.001, 20 / 4 | +0.008 [-0.018, +0.031], 21 / 6 | +0.007 [-0.009, +0.030], p = 0.31 |
| Timeouts, primal gap | **+0.009 [+0.002, +0.017]**, p = 0.006, 21 / 7 | +0.015 [+0.001, +0.029], p = 0.002, 25 / 6 | -0.006 [-0.019, +0.004], p = 0.10 |
| Solved, log work | +0.027 [+0.005, +0.052], p = 0.083, 11 / 5 | +0.006 [-0.067, +0.078], p = 0.80 | +0.034 [-0.036, +0.109], p = 0.56 |
| Solved, bound gap closed | -0.003 [-0.027, +0.019], p = 0.97 | -0.031 [-0.067, +0.002], p = 0.013, 1 / 12 | +0.028 [-0.004, +0.063], p = 0.15 |

Runs solved in the solved set, of 216: base 182, ctl 182, low 176. No objective
differs between arms.

Standard deviation of a paired difference within a model / between model means:
0.039 / 0.028 for the timeouts' bound, 0.150 / 0.050 for log work.

Decision: on by default. The gain is small and it holds on the timeouts; the
work saved on models that solve is not established (the interval leaves out
zero, the signed-rank test does not reject it). `low` gains as much on many
timeouts but loses heavily on some (neos-3627168-kasai -0.27, rococoC10-001000
-0.14 of the bound gap), where the controller keeps testing. The direct
comparison of the two is undecided.
