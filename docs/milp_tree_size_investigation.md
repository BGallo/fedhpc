# Why does FedMILP explore more nodes than HiGHS?

## Decision to make

Determine whether to invest first in strong branching, node separation, domain propagation or search order. **Start with a branching × node-separation experiment.** The two solvers already use nearly the same hybrid score formula. They differ substantially in how they choose trials, learn from them and decide which nodes receive cuts.

This is a static comparison and a plan for future experiments. The reference is the local diagnostic HiGHS 1.16.1 checkout at `../highs-custom/highs_src/highs/mip/`. HiGHS file names and line numbers below refer to that directory. Record the actual benchmark binary and source revisions before comparing new results. The archived runs may use other revisions.

## 1. Establish where the gap exists

The [December 10 paired diagnostic](../results/mip_bench/diag_vs_highs_2026-12-10.json) includes the following cases marked solved by both. The last column comes from a [separate HiGHS ablation](../results/mip_bench/highs_ablate2.jsonl) with node cut separation disabled.

| Instance | FedMILP nodes | HiGHS nodes | Fed / HiGHS | HiGHS without node separation |
|---|---:|---:|---:|---:|
| mik-250-20-75-4 | 40,911 | 4,831 | 8.47× | 20,766 |
| binkar10_1 | 8,232 | 1,402 | 5.87× | 40,160 at timeout |
| neos-3083819-nubu | 4,012 | 429 | 9.35× | 2,463 |
| neos17 | 1,859 | 349 | 5.33× | — |
| rmatr100-p10 | 1,278 | 1,287 | 0.99× | — |
| app1-1 | 225 | 1,538 | 0.15× | — |

Use the first four as discovery cases and the last two as controls. Hold out pg, swath1, nu25-pr12, neos-1445765 and n5-3 for confirmation. Keep scheduling instances as a separate regression stratum because queue separation is disabled there by default. Cases where one solver finishes at the root belong in a root-strength study. A timeout node count measures work completed by the deadline and is censored as a measure of tree size.

On mik, removing HiGHS node separation alone raises its node count 4.30×. On nubu it rises 5.74×. On binkar the ablation already exceeds the entire FedMILP tree before finishing. These observations justify testing cuts first. They do not quantify the percentage of the cross-solver gap explained by cuts. Disabling separation also changes LP vertices, pseudocost history and future branch choices.

## 2. Source comparison

FedMILP references are [options.def](../src/fedhpc/_ext/mip/options.def), [branching.hpp](../src/fedhpc/_ext/mip/branching.hpp), [search.hpp](../src/fedhpc/_ext/mip/search.hpp) and [solver.hpp](../src/fedhpc/_ext/mip/solver.hpp). Compare functions by name as these files evolve.

| Decision | FedMILP default | HiGHS 1.16.1 | Diagnostic consequence |
|---|---|---|---|
| Candidate construction | TreeSearch::fractional scans integer indices and keeps values outside integrality tolerance. | HighsLpRelaxation.cpp:1498–1629 follows eligible clique substitutions, can remap symmetric columns and aggregates values by representative. | Compare canonical disjunctions. Different column IDs can encode equivalent decisions. |
| Hybrid score | Pseudocosts::hybrid_score normalizes products, applies s/(1+s), divides the cost component by degeneracy and multiplies the other components by it. | HighsPseudocost.h:290–356 uses the same 10⁻⁶ floor, 10⁻² conflict and 10⁻⁴ cutoff/inference weights. Missing directional samples use one pooled mean. FedMILP uses separate directional means. | First replay identical inputs through both formulas. Investigate how observations are generated before tuning weights. |
| Reliability and effort | Four observations per direction, up to six unreliable variables, 100 pivots per child, four non-improving candidates of lookahead. Budget check uses 20,000 + 0.5 × non-strong iterations. | HighsSearch.cpp:1110–1146 starts at eight, reduces reliability after half the budget and disables it past budget or at degeneracy ≥10. Budget is 100,000 + half non-heuristic, non-strong iterations, quartered through restart count two. | The larger nominal constant does not imply more trial work at every depth. Compare actual trial pivots by restart and degeneracy. |
| Trial scheduling | Stable-sort once by predicted score. Probe down then up for the selected variables. The hybrid final pass compares measured scores against previously computed estimates. | HighsSearch.cpp:252–417, 701–716 tracks reliability by direction at the node. Unknown directions can receive infinite priority. Reconsider the best candidate after each direction, discount weak directions and use queued branch balance and counts for near ties. | Compare directions evaluated per decision, wasted second trials, candidate churn and forced fixings. |
| Information from another candidate's trial | select_branch updates the tested variable. | HighsSearch.cpp:418–537 checks whether the trial solution also satisfies other candidate sides after propagation. It caps estimated gains and can mark zero-gain directions reliable at this node. | One LP can resolve many questions on a degenerate face. Measure additional directions learned per trial. |
| Trial outcomes | Child-domain propagation and conditional orbital fixing are present. Finite gains from incomplete LPs can enter pseudocost means and counts. They cannot directly certify a prune. The selector restores the parent without offering the trial primal point as an incumbent. | HighsSearch.cpp:538–700 records trial inferences, can install feasible incumbents, learns conflicts from infeasible or bound-exceeding LPs, and handles other LP failures by suppressing the candidate locally. | Track samples by status, how often incomplete trials establish reliability, missed incumbents and reusable conflicts. Distinguish a certified cutoff from an exact gain. |
| Child order and queue | Preferred child rounds to the nearer integer. Plunging compares the parent bound to the best queued bound with a 2% allowance. The heap orders by bound, depth and sequence. | HighsSearch.cpp:35, 1177–1219 uses root/subroot displacement and inference history in the main search. HighsMipSolver.cpp:661–687 mixes ordinary queue selection with periodic best-bound selection. | Same variable can produce different incumbent timing, queue traffic and separation opportunities. Test preferred side and queue policy independently. |

**The existing `sb_highs=True` switch is a partial comparison.** It changes reliability, candidate and iteration limits and the budget. Its budget remains quartered in the inspected code. It still calls the same FedMILP selector. The degeneracy gate is a separate option, disabled by default. This switch cannot test the whole HiGHS branching algorithm.

### Three implementation questions worth answering immediately

1. How often is an interrupted trial trusted? In [select_branch](../src/fedhpc/_ext/mip/branching.hpp#L201), an incomplete solve can yield a finite objective estimate, or zero when unavailable. Both can advance counts. Test a separate estimate channel that never advances exact reliability. Keep cutoff observations separately tagged.
2. How stale is the ranking? During a trial sequence the global cost mean and cutoff counts change. FedMILP retains old scores for untested candidates and scores tested candidates at different times. Recompute every final score against a single statistics snapshot, keeping measured gains where available. Log how often the winner changes.
3. Does the preferred child deserve the plunge? [Search](../src/fedhpc/_ext/mip/search.hpp#L1756) computes certified child bounds, then tests the parent's objective against the queue. Count cases where the preferred child's stronger bound would disallow that plunge. This can also change whether a node gets queue cuts.

## 3. Measurement plan

### Phase A — Reproduce and normalize

* Use [mip_bench.py](../scripts/mip_bench.py) as the baseline. Pin one core per process, set both MIP and LP threads to one, record build flags, solver versions, input hashes, tolerances, seed, limits and effective options. Reproduce the 60-second comparison, then allow longer runs for the six discovery/control models to close. Preserve censored results separately.
* Validate incumbent feasibility and objective on the original model. Record the effective absolute cutoff, objective offset, lattice rounding and stopping gap. Separate a default run from a proof-only run with a common validated incumbent and matched improvement threshold. A user cutoff alone is insufficient to claim feasibility.
* Reconcile node definitions by counting actual binary splits, forced one-sided continuations, queue prunes, LP-evaluated nodes, trial LPs, restarts and sub-MIP nodes separately. Check counter resets across restarts. A completed binary tree with unary continuations contracted has leaves = splits + 1 per root when every terminal outcome is counted. Audit discrepancies before comparing trees.
* Record root LP before and after cuts, first incumbent and time, fractional candidate count, root domain and matrix sizes. On very different roots, export the same reduced problem with globally valid root cuts, column map and original-space solution mapping. Disable further presolve and root separation in both via diagnostic hooks. Compare root objectives, fractionality and LP points. Equal objectives need not give the same vertex.

**Deliverable:** one paired table with the above fields, a separate table of unresolved comparisons and a list of instances eligible for branching replay.

### Phase B — Trace the first divergence

Extend the existing FedMILP hooks `FEDMIP_NODE_TRACE`, `FEDMIP_BRANCH_TRACE`, `FEDMIP_LEAF_TRACE`, `FEDMIP_TREE_SEP_TRACE` and the custom HiGHS `HTRACE`. Store structured records with full floating-point precision. Start with the first 200 decisions per instance and aggregate counters thereafter. Use separate untraced timing runs.

| Record | Minimum fields |
|---|---|
| Node | restart, parent, canonical decision path, depth, queue/plunge, pre/post propagation domain hash, LP bound before/after cuts, incumbent, cutoff, degeneracy, candidate count, LP pivots |
| Candidate | canonical column and split, LP value, two predicted gains, sample counts by source, component scores, directional reliability, inferred changes, queue tie-breaks, rank before and after trials |
| Trial | direction, domain outcome, LP status, iterations, objective estimate, certified bound, fractionality, candidate solution, cross-candidate deductions, conflict, stop reason |
| Closure | true split or forced continuation, preferred side, inherited bounds, pruning reason, separation rounds, active rows, learned constraints and their scope |

Do not align traces by node number. Match by model generation and mapped path. At the first divergence classify the earliest difference as domain, cut set, LP vertex, candidate set, scoring, probe policy, child order or queue. Once paths diverge, switch to replay. The existing FedMILP `strong_branches` counter increments after selector calls even if no child LP ran. Use actual trial counts.

### Phase C — Isolate branching on identical states

1. Save representative states from both solvers at the root, depths 1–5 and deeper nodes, split by degeneracy and whether separation just ran. Include the local LP rows, bounds, objective, incumbent, LP point, basis where portable, candidate list, pseudocosts and node-local history.
2. Replay both scorers on exactly the same observations. Then replay each trial scheduler using one LP backend and identical parent restoration. Repeat a subset with the other backend. Keep solver-specific policies separate from the numerical backend.
3. On a bounded sample, evaluate both children to certified completion for the union of both policies' top candidates and a small random control set. For minimization define directional gains as max(0, child LP − parent LP). Report weaker-child gain, gain product, dead sides, inferred bounds and trial pivots. Separate infeasible, cutoff-only and unresolved children. Never substitute an interrupted primal objective for a lower bound.
4. For material disagreements force each proposed first split in the same solver from the same state, then return to a common policy. Compare closure of both children, descendants and bound progress after equal LP-pivot budgets. Use completed small subtrees where possible. A larger immediate product alone does not establish a smaller tree.

**Mathematical guardrail.** A trial solution feasible for another child supplies an upper bound on that child's minimum. A feasible point at the parent optimum establishes zero gain within tolerance. A positive cross-candidate estimate cannot certify pruning. Never promote local symmetry restrictions or cutoff-dependent conflicts to unconditional global deductions.

### Phase D — Controlled interventions

First run four FedMILP cells on the frozen roots. Keep a common incumbent, no restarts, no primal heuristics and fixed node selection. Verify actual cut rows and rounds rather than relying on option names.

| | Node separation off | Node separation on |
|---|---|---|
| Default branching | A | B |
| Existing `sb_highs=True, sb_degeneracy=10` | C | D |

Use `tree_cut_queue=False, tree_cut_frequency=0` for the off column. Keep root rows and propagation fixed. In HiGHS repeat the separation toggle with its native policy. The local diagnostic build also exposes `HNODE_OFF` masks for individual families, pool cuts and propagation/re-solve, plus separate cut- and conflict-propagation toggles. Use these to isolate any large separation effect.

Compare C/A and D/B for the branching effect, B/A and D/C for the separation effect. Use binary splits plus one for ratios. A large difference between C/A and D/B indicates interaction. Repeat with separation at fixed path depths independent of queue visits to isolate the influence of plunging.

Next test one change at a time, ordered by what the traces show.

1. Exact-only reliability, pooled fallback, final rescoring and degeneracy gate as separate switches.
2. Adaptive one-direction trial scheduling, then cross-candidate zero-gain reuse. Match total trial pivots against the baseline before allowing additional work.
3. Trial inference observations, validated trial incumbents and scoped LP conflicts separately. Re-enable incumbent discovery for the incumbent experiment.
4. Root-guided child ordering, child-bound plunge test and estimate-based queue selection separately.
5. If separation dominates, compare families, reactivation and propagation at matched nodes. Measure bound lift, new fixings, conflicts and later reoptimization pivots per retained row. If branch choices agree but domains diverge, prioritize propagation and conflict replay.

Restore normal heuristics, restarts, root processing and scheduling exceptions incrementally. Check whether pseudocost history survives restarts in each solver. Re-run successful variants with identical row/column permutations and mapped solutions, then on held-out models.

## 4. Decide what to ship

Report paired geometric means of splits + 1 and total LP pivots + 1 on completed pairs, alongside per-instance results, solved counts, incumbent and bound trajectories, time to target and peak memory. Report fixed-budget gaps for censored runs. Show trial pivots, ordinary node pivots and separation pivots separately. Compare against the same baseline on every variant.

* **Prioritize branching** if replay shows systematically weaker decisions and replacing those decisions reduces descendants at comparable LP cost under fixed cuts.
* **Prioritize separation or propagation** if matched decisions produce similar children until cuts or inferred bounds diverge, and the corresponding ablation reproduces the gap.
* **Prioritize search order or primal discovery** if the gap largely disappears with a common incumbent or fixed traversal.
* **Keep a smaller-tree variant experimental** if it buys fewer nodes with higher total time or loses solved cases. Require correct bounds at interruption, validated solutions, stable results across permutations and improvement on the held-out set before changing defaults.

The first milestone is a causal account of mik, binkar and nubu with rmatr100-p10 and app1-1 as controls. A complete HiGHS port is unnecessary to reach that milestone.

## 5. Findings (2026-12-12)

All runs are same-session, one thread, gap 1e-4, verified with the uniform-gap checker. Commits are named next to each result.

### Reproduction (tree8_v1, ae9f092; 300 s, original + 2 permuted copies)

| Instance | FedMILP nodes | HiGHS nodes | Time Fed / HiGHS |
|---|---:|---:|---:|
| mik-250-20-75-4 | 74.7k / 30.1k / 32.4k | 4.8k / 4.2k / 4.5k | 3.8 / 1.1 / 1.8 |
| binkar10_1 | 5.2k / 14.3k / 8.0k | 1.4k / 3.8k / 2.0k | 0.95 / 1.15 / 1.20 |
| neos-3083819-nubu | 1.1k / 6.5k / 4.3k | 0.4k / 0.6k / 4.3k | noisy |
| neos17 | 2.2k / 2.6k / 1.2k | 0.3k / 1.0k / 1.3k | noisy |
| controls (rmatr100-p10, app1-1, n5-3, supportcase7) | parity or fewer | | parity or faster |

All 48 runs were optimal. The robust gaps are mik (7–15×) and binkar (about 3.8×). The nubu and neos17 gaps vary with row and column order.

### H1 and H2: strong branching (fc6cf1e, tree8_sba)

`sb_adaptive` ports HiGHS's selectBranchingCandidate:
- per-direction reliability with unknown sides scored +inf;
- the winner re-picked after each one-direction trial;
- the reliability threshold sliding with the budget;
- the degeneracy cutoff;
- cross-candidate reuse through analyzeSolution.

The cross-candidate reuse is restricted to its valid form. A trial point that lies in another candidate's propagated child only upper-bounds that child's gain. Only a zero gain counts as exact, and a positive estimate never prunes. Tests are in tests/test_mip_sb_adaptive.py.

Result: neutral (nodes geo-mean 1.07 vs default; `sb_highs` alone 0.84). HiGHS's strong-branching LP pivots on mik and binkar equal ours. **Strong branching is not the cause of the gap on these instances.**

### Ruled out on mik

| Hypothesis | Test | Result |
|---|---|---|
| Node separation everywhere | 9,261 separation calls | 277 cuts, no change |
| Primal side | optimal objective as cutoff | no change |
| Branching quality | near-full strong branching | 28k nodes, still about 5× |
| Conflict propagation | HiGHS with conflict propagation off | only 1.4× more HiGHS nodes |
| Dual-proof length cap | `proof_max_share=1` (exposed in b1bd319) | 74.7k → 61.4k nodes; broad A/B still pending |

### Root cause on mik: a structure detector fired on the wrong model (476ea70)

After the restart, the 1,350-nonzero reduced model was put into the differenced network LP form. That form has no B⁻¹ rows, so it silently turns off tableau cuts, degenerate reduced-cost fixing and btran-based rows.

Fix: `NetworkOptions.min_nnz = 10000`. The network form is built only when the model has at least that many nonzeros. On tree8_v2 (d890c18), mik needs 18k / 27.7k / 9.6k nodes and 8.5 / 14.3 / 5.2 s, against HiGHS's 8.0 / 11.1 / 8.7 s. The Kramer set is neutral (45/45). A MIPLIB survey found only mik and bppc4-08 affected.

**Lesson: on a losing instance, first check which structure detectors fired, before hunting causes in the search algorithm.**

### binkar10_1: node separation, but not at a profitable cost

- Our root bound (6705.6) is better than HiGHS's (6701), and a known cutoff doesn't help, so the gap is in the tree.
- HiGHS separates at every queue node, mainly with tableau cuts, and keeps going while the gap closes by 1% per round.
- Our `tree_tableau_cuts` is off. With it on and the gap-close criterion (`tree_cut_gap_close`, e2612a3), binkar needs 3.4k instead of 5.2k nodes but 17.6 s instead of 11.5 s.
- Our per-node cost (2.2 ms) is already well below HiGHS's (about 8 ms). At equal time, binkar is at parity.

MIPLIB-240 at 60 s (tsep240, 42ee0ef):

| Setting | Solved | sgm time (s) |
|---|---:|---:|
| default | 52 | 39.65 |
| tree tableau cuts + gap close | 51 | 39.97 |

The variant had no wrong answers but one numerical status (snp-02-004-104). It never ran more than 20% faster and was 1.3–1.55× slower on neos-1445765, supportcase7, nubu, binkar and rmatr100-p10. It stays off.

A side fix (e2612a3): the adaptive tree-cut period could fall to 0 and stay there. It now has a floor of 1.

### Answers to the three implementation questions (section 2)

1. Incomplete trials: `sb_adaptive` counts only finished trials toward reliability. It was neutral.
2. Stale ranking: `sb_adaptive` re-picks the winner after every trial. `winner_changes` is counted, and the result was neutral.
3. Plunge test: not separately tested. The earlier root-guided child-selection prototype (avg inferences × root-LP side) was neutral on the five systematic loss instances.

### Where the tree gap remains

- binkar: about 3.7× HiGHS's nodes at equal time.
- nubu and neos17: within permutation noise.
- The five HiGHS-only systematic losses (neos-911970, kasai, inde, mc11, n2seq36q): strong-branching effort there is the next test (loss5_sba).

## 6. Branching changes and the subsystem gap vs Gurobi (2026-12-13)

### Branching changes (all off by default, sbl240, MIPLIB-240, 60 s)

| Variant | Solved | sgm (s) |
|---|---|---|
| default | 53 | 39.55 |
| restart_pseudocosts | 53 | 39.51 |
| sb_learn | 53 | 40.04 |
| sb_learn + sb_partial_lower | 52 | 40.24 |

No wrong answers. None is a gain, so all stay off.

### When we strong branch vs rely on pseudocosts

Across the 60 instances Gurobi solves and we don't (1.2M branching decisions in 60 s each):

- 90 % of decisions use pseudocosts with every candidate reliable; 8 % are budget-blocked; 2.6 % strong branch.
- By depth, the share of strong-branched decisions is 100 % at the root, 83 % at depth 1-3, 36 % at 4-7, 3 % at 8-15, 1 % at 16-31 and 10 % at 32+.
- Two regimes:
  - Big trees (markshare, murg, neos5, mas76, pk1): everything is reliable and strong branching is nearly absent.
  - About 26 instances where most decisions are budget-blocked: candidates are unreliable, but strong branching has used its share (20-40 % of LP pivots). Each strong-branching child costs 40-70 % of a node LP, and half of them stop at the 100-pivot cap.
- Lifting the budget, or full strong branching, on those 26: trees 2-30x smaller, but the 60 s dual gap does not move. Scaled geometric means 0.0059 / 0.0059 / 0.0041; 1-2 better and 1-2 worse of 26.
- So branching is not the lacking subsystem.

### Decomposition of the 60 Gurobi-solved, fedmip-unsolved instances

- **Primal:** 13 solve once the optimum is given as a lattice-aligned cutoff (60 s); 6 of them at the root.
  - Pitfall: a cutoff of opt + eps on a lattice objective rounds up a step, so the run must still find the optimum. Give the exact optimum.
- **Throughput:** 12 more solve at 240 s, standing in for 4x node speed. Gurobi's node rate is 3.9x ours (geometric mean); ours is mostly faster than HiGHS's.
- **Bounding:** the rest (about 35) stay open even with the optimum known and 240 s.
  - 19 of 50 close less than 2 % of the root gap in the tree.
  - 8 are root separation failures, where Gurobi's root closure is much higher (see the table below).
  - 4 have a root LP that does not finish (cygnet, triptim1, k1mushroom, buildingenergy).

Root closure on the 8 root separation failures:

| Instance | Gurobi | Ours | Gurobi's main cuts |
|---|---|---|---|
| ns1208400 | 1.00 | 0.00 | StrongCG |
| rahue | 0.99 | 0.00 | RLT, BQP |
| fiball | 1.00 | 0.00 | (fixed, see below) |
| n2seq36q | 1.00 | 0.00 | Cover, RLT, zero-half |
| murg | 0.97 | 0.09 | relax-and-lift |
| istanbul | 0.74 | 0.01 | RLT |
| lectsched | 0.51 | 0.02 | Cover, MIR |
| waihi | 0.38 | -0.13 | Cover, relax-and-lift |

**Conclusion: bounding (root and node separation) is the most lacking subsystem. Primal heuristics are second, node throughput third.**

### Fixed

- fiball: objective lattice through a defining equality row (7320531). The objective is a free continuous z = sum +-x over binaries in one of z's six rows, so z is integral and the bound rounds 137.07 -> 138 = optimum, as Gurobi does.
  - lat240: 53 = 53 solved, sgm 39.29 vs 39.55, no wrong answers.

### n2seq36q

- Gurobi proves 52200 optimal at the root with the LP bound at 52000 (the costs' gcd is 200).
- Ours, with cutoff 52200 and even with c'x <= 52000 added as an explicit row, stays at 52000 for 1.9k nodes.
- HiGHS solves it in about 100 nodes through node separation.

### ns1208400: the exception

- HiGHS's root also stays at 0, and HiGHS solves in 344-2079 nodes under every single ablation: node separation off, pool off, symmetry off, pscost_minreliable=0, heuristics off, no conflict or cut propagation.
- Ours, in proof mode with cutoff 2, leaves the bound at 0 under every variant except full strong branching, which proves it in 635 nodes (34 s).
- The objective is degenerate (every child LP stays at 0), so the hybrid score's tie-breakers decide the branching. The score itself and the inference counting match HiGHS.
- Next: compare the per-candidate observations (cutoff and conflict counts) against an HTRACE run.

### ns1208400: root cause confirmed (2026-12-14)

- Earlier HiGHS "proof mode" runs were invalid: HiGHS ignores `objective_bound` in a MIP ("interpreted incorrectly ... resetting to inf"). Like for like means giving HiGHS the optimum as a start solution (`--read_solution_file`). With it, HiGHS proves the optimum in 1 node (symmetry), 343 nodes (symmetry and restart off) and 350 nodes (default).
- Ours branches on near-integral values (min(f, 1-f) < 0.01) in 53% of decisions; HiGHS does in 3-10%. Our plunges go 824 deep (HiGHS max 76), the LP stays at 0, and nfrac does not fall.
- Mechanism: every down-branch gain on this degenerate LP is 0, so the down-direction mean pseudocost is exactly 0 (mean_up is about 0.06). An unobserved column's down estimate f·mean_down falls to the 1e-6 floor for every candidate. The product score is then proportional to the up side (1-f)·mean_up, which is largest as f → 0. Conflict, cutoff and inference scores are all at their floors, so nothing else separates candidates.
- HiGHS's getPseudocostUp/Down price an unobserved side with cost_total, the mean over both directions. The product is then proportional to f(1-f), which is largest at f = 0.5.
- Test (FEDMIP_PC_COMBINED, cutoff 2, 120 s): combined prior proven in 3175 nodes / 61 s with near-int share 2.4% and max depth 135. Per-direction prior unproven at 1873 nodes, 53%, depth 824. With symmetry off, the shape is also fixed (near-int 29% -> 3%, depth 1122 -> 214) but the run is still open at 120 s; HiGHS needs 343 nodes there. The remaining difference is HiGHS's 1e-6 score tie tolerance with its node-queue balance tie-break (numNodesUp/Down), which we do not have.

### deg240 analysis (2026-12-15; MIPLIB-240, 60 s, fef2e03 options)

- Solved: base 52, pc_prior_combined 53, prior + inference_symmetry + queue tie-break 51, sb_adaptive 52. No wrong answers. The default's solved set is identical to lat240's, so solved-status noise between sessions is low.
- pc_prior_combined changes 156 of the 173 tree runs but is neutral where both solve (time ratio 1.00, node ratio 1.02). Real gain: fiball (9564 nodes open -> 6856 nodes, 33.7 s). bobin (+) and air05 (-) are boundary flips with near-identical trees at 55-61 s. ns1208400 needs about 61 s.
- The combined variant adds nothing; neos-933966 is a real loss (119 -> 484 nodes).
- sb_adaptive: wins ns1208400 (5.9 s), swath3, fiball; cod105 is 4x faster. Losses: neos-4413714-turia, neos-1445765 and air05, all with large candidate lists (nfrac 241-861) and costly node LPs; binkar10_1 and mik are 2x slower. It raises tree gap closure on unsolved instances with a known optimum: degenerate roots mean 0.117 -> 0.192 (median 0.025 -> 0.084); non-degenerate 0.271 -> 0.326.
- A root gate on degeneracy and symmetry (recommendation 3) selects only ns1208400 among adaptive's movers; the other wins and all losses have degeneracy 1. Root degeneracy and symmetry do not predict where it helps.
- Cluster: 44 of the default's 150 unsolved tree instances have a dual degenerate root (factor >= 10). None of them is solved by any variant except ns1208400. Their tree closes a median 2.5% of the gap, against 26% on non-degenerate roots.
