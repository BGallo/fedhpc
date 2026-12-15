# FedMILP branching defaults, 15 December 2026

The implementation under test is fef2e03, with benchmark data through 78638d0.
The question is whether a switch should be enabled for general MIPs. The case
that motivated the changes, ns1208400, is also reported separately.

**Current behavior.** FedMILP now pools the unit gains from both directions
for a direction with no exact observations. This fixes a scoring bias toward
near-integral candidates on degenerate LPs. The old prior switch has been
removed. The other three switches remain off. New benchmark rows record
`prior="pooled"`, and B now corresponds to historical P.

**Historical performance recommendation.** None improved proof counts
consistently across the full benchmark, the screen and the fresh orderings.
The combined prior has the best full-suite point estimate, but gains one
proof in the archive and loses one on fresh orderings. Use adaptive strong
branching selectively on the original ns1208400 ordering.

## Design

The [existing 60-second benchmark](../results/mip_bench/deg240.jsonl) covers
240 MIPLIB models. It includes the baseline B, combined pseudocost prior P,
the three new switches together PIQ, and adaptive strong branching A.
The new runs isolate inference observations with symmetry (I) and queue
tie-breaking (Q), and test interactions with the prior. B sets all four switches
to false. A sets only `sb_adaptive`. I also enables observations in strong
branching trials, so its effect extends to models with no symmetry.

- [Screen](../results/mip_bench/branch_paired.jsonl). 25 models selected to
  reach branching quickly, including ns1208400. Original ordering and two
  independent row and column shuffles. Each of nine configurations gets
  2.4 billion work units per ordering, or 8 billion on ns1208400.
- [Confirmation](../results/mip_bench/branch_confirm.jsonl). Six models
  with three fresh shuffles each and 8 billion work units per configuration.
  Five were chosen for reachable proofs and the sixth was ns1208400.
  The orderings are held out. The models are drawn from the screen.
- [Replay](../results/mip_bench/branch_repeat.jsonl). Four original
  orderings, all eight configurations, a different core and a reshuffled
  configuration order. Replays are excluded from all performance estimates.

Each worker stays on a single physical core with one solver thread. The
configuration order is randomized within a model and ordering. All variants
in that block see the same matrix, work allowance and core. This machine
has both performance and efficiency cores. Elapsed seconds are diagnostic.
Work measures solver operations, so it can miss differences in overhead.
The 120-second wall limit is a fallback. The solver reports a work stop
as `time_limit`. Some operations can run past the budget before it is checked.

The main outcomes are proof count (including infeasibility) and geometric
mean of paired cost ratios against B. An unfinished run costs the full budget.
Finished runs cost the smaller of reported work and budget. For the archive
the same calculation uses elapsed seconds capped at 60. Ratios below 1 favor
the variant. Both timeouts count as a tie, regardless of node count. As a
secondary measure, bound progress is the fraction of the root-to-known-optimum
distance closed, clipped to [0, 1], with completed proofs scoring 1. Models
without a known optimum or with negligible initial distance are omitted from
that measure. Incumbent comparisons use a relative tolerance of 1e-6.

The analysis averages log ratios or progress differences over orderings
within an instance, then weights each instance equally. Percentile intervals
resample whole instances 10,000 times with seed 115. These are exploratory
95% intervals for the selected models, without a multiple-comparison
adjustment. Reordering an instance does not create another independent model.

## Paired screen

| Enabled | Proofs / 75 | Gains / losses vs B | Capped work ratio (95% interval) | Incumbent wins / losses |
|---|---:|---:|---:|---:|
| B | 7 | — | 1 | — |
| P | 7 | 0 / 0 | 1.0030 (0.9995–1.0093) | 15 / 13 |
| I | 6 | 0 / 1 | 1.0274 (1.0000–1.0839) | 14 / 16 |
| Q | 7 | 0 / 0 | 1.0001 (1.0000–1.0004) | 10 / 10 |
| PI | 8 | 1 / 0 | 0.9787 (0.9319–1.0058) | 15 / 18 |
| PQ | 8 | 1 / 0 | 1.0015 (0.9952–1.0093) | 16 / 16 |
| IQ | 6 | 0 / 1 | 1.0275 (1.0000–1.0840) | 16 / 15 |
| PIQ | 9 | 2 / 0 | 0.9770 (0.9304–1.0041) | 14 / 19 |
| A | 11 | 5 / 1 | 0.9824 (0.9058–1.0439) | 12 / 22 |

Averaging each switch over all four combinations of the other two gives
the following paired work ratios. P scored 0.9766 (0.9269–1.0059), I
1.0012 (0.9989–1.0045) and Q 0.9993 (0.9978–1.0000). The six paired proof
gains for P come from just two models, neos859080 and neos17, with the
same orderings contributing under multiple settings. P alone tied B on
every proof outcome.

All 75 baseline blocks branched. Only seven finished, so this short screen
has limited power to rank proof speed. The two PIQ gains come from one
ordering each of neos17 and neos859080. A gained two ns1208400 proofs and
one each on mik-250-20-75-4, neos-3083819-nubu and nu25-pr12. It lost the
original neos859080 infeasibility proof and produced worse incumbents more
often than better ones. Its average change in bound progress was +3.31
percentage points (−3.88 to +11.94).

All 32 replays matched status, objective, bound, root bound, work, LP
iterations, node count and branching decision count exactly. The median
absolute elapsed time change was 23.7%. Three screen blocks exceeded their
allowance by over 5% in at least one arm. Excluding ns1208400 seeds 1 and 2
and glass4 seed 2 leaves B at 7 proofs and A at 10, with A's work ratio
0.9633 (0.8530–1.0433). Other proof counts are unchanged.

## Confirmation on fresh orderings

| Enabled | Proofs / 18 | Capped work ratio (95% interval) |
|---|---:|---:|
| B | 14 | 1 |
| P | 13 | 0.9830 (0.8976–1.0567) |
| I | 14 | 0.9700 (0.9047–1.0090) |
| Q | 14 | 0.9977 (0.9708–1.0234) |
| PIQ | 14 | 1.0149 (0.9105–1.1140) |
| A | 15 | 0.9857 (0.7446–1.2495) |

P lost neos-3083819-nubu seed 5. A won nu25-pr12 seed 4, and used more
work than B on all three fresh orderings of both mik-250-20-75-4 and neos17.
The PIQ advantage in the screen did not carry over. The confirmation
intervals are wide because only six independent models contribute.

On ns1208400 the six orderings all had the same 8-billion-unit budget.
A proved optimality in two nodes on the original and seed 2. It found
objective 2 but retained bound 0 on seeds 1, 3, 4 and 5. B, P, I, Q and
PIQ proved none of the six. The two-node proof depends on the search path.
The larger 60-second archive also shows the win on the original ordering.

## Existing full MIPLIB run

| Enabled | Optimal | Infeasible | Gains / losses vs B | Capped time ratio (95% interval) |
|---|---:|---:|---:|---:|
| B | 52 | 1 | — | 1 |
| P | 53 | 1 | 2 / 1 | 0.9955 (0.9884–1.0010) |
| PIQ | 51 | 1 | 0 / 1 | 0.9978 (0.9912–1.0049) |
| A | 52 | 0 | 3 / 4 | 1.0054 (0.9699–1.0501) |

P gained fiball and neos-3402294-bobin but lost air05. A gained fiball,
swath3 and ns1208400, losing air05, neos-1445765, neos-4413714-turia and
neos859080. PIQ lost neos-933966.

The [binkar10_1 follow-up](milp_serial_profile_2026-12-15.md#checking-the-binkar10_1-reference) explains the tolerance discrepancy in v37.
All four archived binkar10_1 objectives (6742.20–6742.224) exceed the
bundled v37 reference (6741.380024) by slightly more than the relative
gap target. The saved primal checks pass. Excluding this model gives
ratios of 0.9953 for P, 0.9976 for PIQ and 1.0025 for A, with identical
win and loss counts. No default decision depends on this row.

## Validation

The 815 fresh runs include 675 screen runs, 108 confirmations and 32
replays. All returned incumbents passed the feasibility check on their
input model. All completed proofs passed the reference checks in the
summary script. No work-limited run stopped below its budget. The two
branching test modules passed all 132 tests.

## Reproduction

For the historical commands below, check out commit `8c70639` and build
its native extensions in a Linux environment. The old checkpoint requires
that revision. The current runner uses a separate output file. These commands
recreate the matrix in a scratch directory. CPU placement can vary by host.
To reproduce the historical replay, keep its eight variants as listed.
The IQ supplement was added after the first eight variants, on the same
core as each original block. The runner now interleaves all nine by default.

```bash
out=$(mktemp -d)
bench=.venv/bin/python
"$bench" scripts/mip_branch_bench.py > "$out/screen.jsonl"
"$bench" scripts/mip_branch_bench.py --cases mik-250-20-75-4 neos-3083819-nubu neos17 nu25-pr12 pg ns1208400 \
    --seeds 3 4 5 --budget 8000000000 --variants B P I Q PIQ A > "$out/confirm.jsonl"
"$bench" scripts/mip_branch_bench.py --repeat 1 --seeds 0 --cases app1-1 neos859080 mik-250-20-75-4 mas76 \
    --variants B P I Q PI PQ PIQ A --cpus 0 > "$out/repeat.jsonl"
"$bench" scripts/mip_branch_summary.py "$out/screen.jsonl" "$out/confirm.jsonl" results/mip_bench/deg240.jsonl
"$bench" scripts/mip_branch_summary.py --replay "$out/screen.jsonl" "$out/repeat.jsonl"
"$bench" scripts/mip_branch_summary.py --max-overrun 0.05 "$out/screen.jsonl" "$out/confirm.jsonl"
"$bench" scripts/mip_branch_summary.py --exclude binkar10_1 results/mip_bench/deg240.jsonl
"$bench" -m pytest -q tests/test_mip_branch_degenerate.py tests/test_mip_sb_adaptive.py
```

## Longer benchmark stopped on 15 December 2026

The [checkpoint](../results/mip_bench/branch_full.jsonl)
contains 1,020 of 2,160 planned solves. The 104 complete sets contain 936
records, including 96 models outside the original screen. The other 84 records
cover 20 models. The runner prioritized historically slow models, so these
results are biased toward difficult instances. It did not reach ns1208400.
All returned incumbents passed the feasibility check.

The allowance was 48 billion work units and 360 seconds per solve. In 62
of the 104 complete sets at least one search ran out of time below the work
limit. Only 61 baseline searches branched. For the common-work proof count
each model's cap is the minimum of 48 billion and the work used by its
earliest stopped unfinished search. A proof above the cap is censored.
This comparison counts observed proofs and cannot reconstruct intermediate
incumbents or bounds.

| Setting | Proofs / 104 | Proofs at common work | Mean change in bound progress, pp (95% interval) | Incumbent wins / losses |
|---|---:|---:|---:|---:|
| B | 1 | 1 | — | — |
| P | 3 | 2 | +0.57 (−1.07 to +2.30) | 6 / 6 |
| I | 3 | 2 | +0.61 (−0.78 to +2.67) | 3 / 7 |
| Q | 3 | 2 | −2.89 (−8.22 to +0.06) | 2 / 8 |
| PI | 1 | 1 | −1.63 (−7.69 to +2.72) | 3 / 7 |
| PQ | 3 | 2 | +0.85 (−0.65 to +2.50) | 7 / 7 |
| IQ | 2 | 2 | −1.59 (−7.48 to +2.50) | 2 / 8 |
| PIQ | 1 | 1 | −0.02 (−2.78 to +2.83) | 4 / 7 |
| A | 2 | 2 | +2.29 (−1.53 to +6.81) | 5 / 9 |

Incumbents use the 41 baseline-branching models where every configuration
finished or reached the work allowance. Progress uses the 36 of those with a
known optimum and a measurable root gap. Intervals use the exploratory
bootstrap above. The [sensitivity analysis](../results/mip_bench/branch_partial.csv)
uses 50,000 model resamples with Bonferroni adjustment for eight work-ratio
comparisons. Every common-work interval includes 1. The proof comparison
has very little power because only fiball distinguishes configurations at
common work. Omitting fiball leaves every setting tied on proof count.

- All settings solved ns1116954 before branching.
- On netdiversion the fastest proof in work units required 24.38 billion.
  The first unfinished stop was 23.35 billion. No proof survives that cap.
- On fiball six variants proved 138. The baseline finished its allowance
  with incumbent 139 and bound 138. IQ proved 138 in 18.97 billion units.
- On the incomplete swath3 block A proved optimality in 12.90 billion
  units while B, PI and PQ exhausted 48 billion. This corroborates the
  archived adaptive win. It is excluded from the table.

Reproduce the CSV without running any solver jobs.

```bash
.venv/bin/python scripts/mip_branch_precision.py --partial results/mip_bench/branch_full.jsonl --csv results/mip_bench/branch_partial.csv
```
