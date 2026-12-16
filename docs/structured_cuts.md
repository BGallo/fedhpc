# Root flow-cover, network and mixing cuts

Commit 8b29187 adds three [native separators](../src/fedhpc/_ext/mip/structured_cuts.hpp). All use global model rows and bounds. They share the existing cut normalization, efficacy filter, pool, selection and aging. Only the root cut loop generates these cuts. The solver can reuse selected global rows in the tree.

## Controls

All three families are enabled by default. With path aggregation active, the first two rounds run the established separators alone. The next five rounds can generate up to 64 new candidates per round across these families. A loop that stops earlier may never call them. With path aggregation disabled, they start immediately. Set the delay to zero to try all families from the first round.

```python
result = solve(problem, flow_cover_cuts=True, network_cuts=True,
               mixing_cuts=True, structured_cut_delay=0)
```

The counters in `result.stats` use the prefixes `flow_cover`, `network` and `mixing` followed by `_generated` or `_selected`. Missing counters mean zero. Selection counts pool choices before possible round rollback. The inclusive `time.structured_cuts` measurement covers indexing and generation. The LP reoptimization and effects on other cut families appear elsewhere.

## Validity and scope

**Flow covers.** Extract nonnegative continuous flows with explicit two-term constraints giving an upper bound of U times a binary literal z. The literal may be complemented. Require an exact zero intercept in the off state. In a balance row, absorb each positive coefficient into its flow and capacity. For a candidate cover C with excess λ = Σ Uᵢ − b > 0, generate

    Σ(C) yᵢ + Σ(C) max(0, Uᵢ − λ) (1 − zᵢ) ≤ b + opposing flows.

Closing a set S of arcs leaves at most b + λ − Σ(S) Uᵢ of cover capacity. The extra terms sum to at most max(0, Σ(S) Uᵢ − λ). When that penalty is zero the original row suffices. Test prefixes by descending used capacity fraction, retaining opposing flows and dropping only nonnegative non-cover flows.

**Network cutsets.** Inspect a single balance or a pair sharing an exactly cancelling internal arc. Reject ambiguous overlaps. Nonnegative outflows can be dropped to obtain a demand D. Grant some of the most open gates full capacity and subtract that from D. For the remaining positive demand, a gated inflow can be replaced by D times its literal if its capacity exceeds D. If that literal is one it covers the entire residual requirement, and otherwise its flow is zero. Keep unlinked supplies explicitly. A second cut counts the minimum number of gated arcs needed even after all unlinked supplies contribute their upper bounds. Repeated gates retain their multiplicity. This is a bounded search over small cutsets, with at most 64 terms before cancellation and 2,048 pair attempts per call. Wider partitions and multicommodity structure remain open.

**Mixing.** Group two-term inequalities by a common nonnegative distance t from a continuous variable's lower or upper bound. For binary literals wᵢ the rows imply t ≥ hᵢ wᵢ. For general integers, use rows with a unit continuous coefficient and a common positive integer-variable coefficient magnitude d. Rewrite them as t ≥ hᵢ + d(wᵢ − 1), where wᵢ is integral and 0 < hᵢ ≤ d. With heights in increasing order and h₀ = 0, generate

    t ≥ Σᵢ (hᵢ − hᵢ₋₁) wᵢ.

For binary literals the sum cannot exceed the largest active height. In the general case write t = qd + r. Then wᵢ ≤ q + 1 when hᵢ ≤ r and wᵢ ≤ q otherwise. The sum is at most qd + r. The optional final interval from the largest height to d uses the last w minus one. At the LP point, scan heights backward for positive suffix maxima to choose a violated chain.

## Measurements

The [18 paired root runs](../results/mip_bench/structured_cuts_root.jsonl) used the same release binary on CPU 4, one LP thread, a one-node limit and a 10-second soft limit. Each pair ran with all three switches off, then on with the default delay. The sample includes models with capacity links and controls. The comparison uses `stats["root_bound"]` before further node processing. Stronger individual inequalities can change which other cuts survive, so the final root relaxation can weaken.

| Model | Root bound before | Root bound after |
|---|---:|---:|
| lotsize | 1,361,486.04 | 1,363,950.36 |
| neos-3627168-kasai | 963,186.63 | 963,449.61 |
| neos-4387871-tavua | 22.735 | 23.372 |
| ran14x18-disj-8 | 3,473.300 | 3,474.877 |
| mc11 | 11,171 | 11,039 |

The other 13 root bounds matched within 1e-6. The pool selected 16 flow covers from 408 candidates and 237 network cuts from 996 candidates. It generated no mixing candidates at the default delay. All 32 returned incumbents passed original-model checks. The incumbent improved on lotsize and worsened on mc11 and ran14x18-disj-8. Combined time increased from 51.64 to 52.68 seconds, with only 0.009 seconds spent directly in the new separators. This single pass measures root behavior. Whole-tree solve counts and speed still need a full-suite run.

In a [four-pair mixing experiment](../results/mip_bench/structured_cuts_mixing.jsonl), the enabled run switched on mixing from round one and the paired baseline disabled it. Flow covers and network cuts stayed off. Only momentum1 produced mixing cuts, with 17 generated and four selected. Its root bound improved by 0.0001255, while the bound after one node fell from 96,259.50 to 96,257.41. The controlled examples show that mixing can close gaps, but this sample gives little evidence of a practical gain from enabling it earlier.

The [tests](../tests/test_mip_structured_cuts.py) enumerate small integer domains and minimize each cut's activity over the remaining continuous region. They also exercise each family alone in the native solver. All three isolated examples close the gap at the root.
