# Bin packing / cutting stock (BPPLIB)

Source: <https://site.unibo.it/operations-research/en/research/bpplib-a-bin-packing-problem-library>,
downloaded 2026-12-02: the CSP-format archives Falkenauer_CSP, Scholl_CSP, Hard28_CSP,
Schwerin_CSP and Waescher_CSP, extracted under `bpplib/` (kept locally, not in Git).
Each file: number of item types, bin capacity, then one `size demand` line per type.

`scripts/build_extra_benchmarks.py bpp` writes their arc-flow models (Valerio de Carvalho
1999) to `results/mip_bench/mps/BPP_*.mps.gz` and the list `results/mip_bench/sets/bpp_af.txt`.
