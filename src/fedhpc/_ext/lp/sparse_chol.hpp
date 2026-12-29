// A general sparse Cholesky for the barrier's normal equations A D A' (the
// profile Cholesky in ipm.hpp only pays off on banded matrices):
//
//  * ordering: approximate minimum degree on the quotient graph (Amestoy,
//    Davis & Duff 1996): eliminated variables become elements, element
//    absorption, aggressive absorption, indistinguishable variables merged
//    into supervariables, the approximate external degree bound; dense rows
//    (degree > 10 sqrt(n)) are ordered last
//  * symbolic: elimination tree (Liu), postorder, column counts by row
//    subtrees (O(nnz L)), fundamental supernodes, relaxed amalgamation with
//    CHOLMOD's thresholds, each supernode's row structure
//  * numeric: multifrontal; a front assembles its columns of A D A' straight
//    from A's columns, extend-adds its children's update matrices and runs
//    a dense partial Cholesky (the trailing update a column-blocked SYRK)
//  * solves: supernodal forward / backward substitution
//
// A pivot below tiny becomes huge with its column zeroed (as the profile
// Cholesky: a dependent row's component of the direction vanishes).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <vector>

#include "parallel.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define FEDLP_CHOL_X86 1
#endif

namespace fedlp {

// The dense kernel of the multifrontal factor (a lower SYRK):
//   C[b ldc + a] -= sum_{k < nk} A[k lda + a] A[k lda + b],  b < nb, b <= a < nr
// (A column-major; entries above the diagonal in the diagonal's 8-row
// tile, a in [8 floor(b / 8), b), are written too: callers ignore or
// clear them).
// GotoBLAS-style: a k-chunk of the panel is packed into 8-row tiles
// (contiguous, no TLB walk per k: the unpacked loop ran at 1 GFlop/s on
// qap15's fronts), the 8 x 4 micro-kernel (AVX2/FMA by runtime dispatch;
// the build targets baseline x86-64) streams L2-sized row chunks of it
namespace chol_detail {
constexpr int KC = 256, MT = 16;   // k-chunk; tiles (of 8 rows) per row chunk
inline void kernel_scalar(const double* At, const double* Bt, int kc, double acc[4][8]) {
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.0;
    for (int k = 0; k < kc; ++k, At += 8, Bt += 8)
        for (int j = 0; j < 4; ++j) {
            const double l = Bt[j];
            for (int i = 0; i < 8; ++i) acc[j][i] += l * At[i];
        }
}
#ifdef FEDLP_CHOL_X86
__attribute__((target("avx2,fma"))) inline void kernel_avx2(const double* At, const double* Bt, int kc, double acc[4][8]) {
    __m256d c00 = _mm256_setzero_pd(), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00, c30 = c00, c31 = c00;
    for (int k = 0; k < kc; ++k, At += 8, Bt += 8) {
        const __m256d x0 = _mm256_loadu_pd(At), x1 = _mm256_loadu_pd(At + 4);
        __m256d l = _mm256_broadcast_sd(Bt);
        c00 = _mm256_fmadd_pd(l, x0, c00), c01 = _mm256_fmadd_pd(l, x1, c01);
        l = _mm256_broadcast_sd(Bt + 1);
        c10 = _mm256_fmadd_pd(l, x0, c10), c11 = _mm256_fmadd_pd(l, x1, c11);
        l = _mm256_broadcast_sd(Bt + 2);
        c20 = _mm256_fmadd_pd(l, x0, c20), c21 = _mm256_fmadd_pd(l, x1, c21);
        l = _mm256_broadcast_sd(Bt + 3);
        c30 = _mm256_fmadd_pd(l, x0, c30), c31 = _mm256_fmadd_pd(l, x1, c31);
    }
    _mm256_storeu_pd(acc[0], c00), _mm256_storeu_pd(acc[0] + 4, c01);
    _mm256_storeu_pd(acc[1], c10), _mm256_storeu_pd(acc[1] + 4, c11);
    _mm256_storeu_pd(acc[2], c20), _mm256_storeu_pd(acc[2] + 4, c21);
    _mm256_storeu_pd(acc[3], c30), _mm256_storeu_pd(acc[3] + 4, c31);
}
#endif
}  // namespace chol_detail
inline void chol_syrk(const double* A, size_t lda, int nk, int nr, int nb, double* C, size_t ldc, std::vector<double>& pack,
                      int threads = 1) {
    using namespace chol_detail;
    if (nk <= 0 || nb <= 0) return;
#ifdef FEDLP_CHOL_X86
    static const bool fast = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    const bool fast = false;
#endif
    const int nt = (nr + 7) / 8;
    // threaded over the row chunks (disjoint parts of C: the same result on
    // any number of threads) once the update is worth a dispatch
    const int nc = (nt + MT - 1) / MT;
    const bool par = threads > 1 && nc > 1 && (double)nk * nr * nb > 2e7;
    for (int k0 = 0; k0 < nk; k0 += KC) {
        const int kc = std::min(KC, nk - k0);
        pack.resize((size_t)nt * kc * 8);
        // pack: tile t holds rows 8t..8t+7, k-major (zeros past nr)
        auto pack_tile = [&](int t) {
            double* P = &pack[(size_t)t * kc * 8];
            const int a0 = 8 * t, na = std::min(8, nr - a0);
            for (int k = 0; k < kc; ++k) {
                const double* Ak = A + (size_t)(k0 + k) * lda + a0;
                double* Pk = P + (size_t)k * 8;
                int i = 0;
                for (; i < na; ++i) Pk[i] = Ak[i];
                for (; i < 8; ++i) Pk[i] = 0.0;
            }
        };
        auto chunk = [&](int tc) {
            double acc[4][8];
            const int tend = std::min(nt, tc + MT);
            const int bend = std::min(nb, 8 * tend);
            for (int b = 0; b < bend; b += 4) {
                const int w = std::min(4, nb - b);
                const double* Bt = &pack[(size_t)(b / 8) * kc * 8 + (b % 8)];
                for (int t = std::max(tc, b / 8); t < tend; ++t) {
#ifdef FEDLP_CHOL_X86
                    if (fast) kernel_avx2(&pack[(size_t)t * kc * 8], Bt, kc, acc);
                    else
#endif
                        kernel_scalar(&pack[(size_t)t * kc * 8], Bt, kc, acc);
                    const int a0 = 8 * t, na = std::min(8, nr - a0);
                    for (int j = 0; j < w; ++j) {
                        double* Cj = C + (size_t)(b + j) * ldc + a0;
                        for (int i = 0; i < na; ++i) Cj[i] -= acc[j][i];
                    }
                }
            }
        };
        if (par) {
            ThreadPool& tp = ThreadPool::global(threads - 1);
            tp.run(nc, [&](int c) {
                for (int t = c * MT, e = std::min(nt, t + MT); t < e; ++t) pack_tile(t);
            });
            tp.run(nc, [&](int c) { chunk((nc - 1 - c) * MT); });   // the longest rows first
        } else {
            for (int t = 0; t < nt; ++t) pack_tile(t);
            for (int tc = 0; tc < nt; tc += MT) chunk(tc);
        }
    }
}

// Where an ordering or a symbolic analysis gives up: the factor is known to
// need more than flops or nnz, or stop() says so (a clock). On bharat (590 k
// columns, 6e13 flops) both ran to their end, 7.3 s of an 8 s limit, for a
// factor then refused
struct SymbolicLimit {
    double visits = std::numeric_limits<double>::infinity();   // amd_order's quotient-graph entries (deterministic, unlike stop)
    double* used = nullptr;   // out: the visits made
    double flops = std::numeric_limits<double>::infinity(), nnz = std::numeric_limits<double>::infinity();
    std::function<bool()> stop;
    bool over(double f, double z) const { return f > flops || z > nnz || (stop && stop()); }
};

// Approximate minimum degree. With a limit, an empty order when it is
// passed: an eliminated variable's degree is exact, so the running flops and
// entries are lower bounds of the factor's. adj[i]: i's neighbours (symmetric, no self
// loops, no duplicates). Returns order[k] = the k-th row eliminated.
inline std::vector<int> amd_order(int n, const std::vector<std::vector<int>>& adj, const SymbolicLimit* lim = nullptr,
                                  double dense_mult = 10.0) {
    enum : char { VAR = 0, ELEM = 1, MERGED = 2, DENSE = 3, DEAD = 4 };
    std::vector<int> order;
    order.reserve(n);
    if (n == 0) return order;
    const int dense_thr = std::max(16, (int)(dense_mult * std::sqrt((double)n)));
    std::vector<char> state(n, VAR);
    std::vector<int> nv(n, 1), deg(n, 0), esz(n, 0);
    std::vector<std::vector<int>> V(n), E(n), L(n), members(n);
    int nlive = 0;
    for (int i = 0; i < n; ++i)
        if ((int)adj[i].size() > dense_thr) state[i] = DENSE;
        else ++nlive;
    for (int i = 0; i < n; ++i) {
        if (state[i] != VAR) continue;
        for (int j : adj[i])
            if (state[j] == VAR) V[i].push_back(j);
        deg[i] = (int)V[i].size();
    }
    // degree buckets (doubly linked)
    std::vector<int> head(n + 1, -1), nxt(n, -1), prv(n, -1), inb(n, 0);
    int mindeg = n;
    auto bucket_in = [&](int i) {
        const int d = std::min(std::max(deg[i], 0), n);
        nxt[i] = head[d], prv[i] = -1;
        if (head[d] >= 0) prv[head[d]] = i;
        head[d] = i, inb[i] = 1;
        mindeg = std::min(mindeg, d);
    };
    auto bucket_out = [&](int i) {
        if (!inb[i]) return;
        const int d = std::min(std::max(deg[i], 0), n);
        if (prv[i] >= 0) nxt[prv[i]] = nxt[i];
        else head[d] = nxt[i];
        if (nxt[i] >= 0) prv[nxt[i]] = prv[i];
        inb[i] = 0;
    };
    for (int i = 0; i < n; ++i)
        if (state[i] == VAR) bucket_in(i);
    std::vector<int> mark(n, 0), wtag(n, 0), wv(n, 0), lp;
    int mtag = 0, wt = 0;
    int remaining = nlive;   // weight of uneliminated variables
    std::vector<std::pair<uint64_t, int>> hs;
    double lflops = 0.0, lnnz = 0.0, visits = 0.0;
    struct Report {
        const SymbolicLimit* lim;
        const double& v;
        ~Report() { if (lim && lim->used) *lim->used += v; }
    } report{lim, visits};
    while (remaining > 0) {
        while (mindeg <= n && head[mindeg] < 0) ++mindeg;
        if (mindeg > n) break;
        const int p = head[mindeg];
        bucket_out(p);
        // the new element's variables: p's elements' and its variables
        ++mtag;
        mark[p] = mtag;
        lp.clear();
        int lpdeg = 0;
        for (int e : E[p]) {
            if (state[e] != ELEM) continue;
            for (int v : L[e])
                if (state[v] == VAR && mark[v] != mtag) mark[v] = mtag, lp.push_back(v), lpdeg += nv[v];
            state[e] = DEAD;   // absorbed into p
            std::vector<int>().swap(L[e]);
        }
        for (int v : V[p])
            if (state[v] == VAR && mark[v] != mtag) mark[v] = mtag, lp.push_back(v), lpdeg += nv[v];
        std::vector<int>().swap(E[p]);
        std::vector<int>().swap(V[p]);
        state[p] = ELEM;
        esz[p] = lpdeg;
        if (lim) {
            for (int k = 0; k < nv[p]; ++k) {
                const double below = (double)lpdeg + (nv[p] - 1 - k);
                lflops += below + 0.5 * below * (below + 1), lnnz += below + 1;
            }
            if (lim->over(lflops, lnnz) || visits > lim->visits) return {};
        }
        order.push_back(p);
        for (int v : members[p]) order.push_back(v);
        std::vector<int>().swap(members[p]);
        remaining -= nv[p];
        for (int v : lp) bucket_out(v);
        // w(e) = |Le \ Lp| for every element next to Lp (an alive element's
        // weight never changes: a variable leaves it only by elimination,
        // which absorbs it, or by a merge, which keeps the weight)
        ++wt;
        for (int i : lp) visits += 1.0 + (double)E[i].size() + (double)V[i].size();
        for (int i : lp)
            for (int e : E[i]) {
                if (state[e] != ELEM) continue;
                if (wtag[e] != wt) wtag[e] = wt, wv[e] = esz[e];
                wv[e] -= nv[i];
            }
        for (int i : lp) {
            int ext = 0, k = 0;
            for (int e : E[i]) {
                if (state[e] != ELEM) continue;
                if (wv[e] <= 0) {   // Le inside Lp: aggressive absorption
                    state[e] = DEAD;
                    std::vector<int>().swap(L[e]);
                    continue;
                }
                ext += wv[e];
                E[i][k++] = e;
            }
            E[i].resize(k);
            E[i].push_back(p);
            int vd = 0;
            k = 0;
            for (int v : V[i]) {
                if (state[v] != VAR || mark[v] == mtag) continue;
                V[i][k++] = v;
                vd += nv[v];
            }
            V[i].resize(k);
            const int d = vd + (lpdeg - nv[i]) + ext;
            deg[i] = std::min({d, remaining - nv[i], deg[i] + lpdeg - nv[i]});
            if (deg[i] < 0) deg[i] = 0;
        }
        // indistinguishable variables (same elements, same variables): merge
        if (lp.size() > 1) {
            hs.clear();
            for (int i : lp) {
                if (state[i] != VAR) continue;
                uint64_t h = 0x9E3779B97F4A7C15ull * (E[i].size() + 31 * V[i].size());
                for (int e : E[i]) h += (uint64_t)e * 0xBF58476D1CE4E5B9ull;
                for (int v : V[i]) h += (uint64_t)v * 0x94D049BB133111EBull;
                hs.push_back({h, i});
            }
            std::sort(hs.begin(), hs.end());
            for (size_t a = 0; a < hs.size();) {
                size_t b = a + 1;
                while (b < hs.size() && hs[b].first == hs[a].first) ++b;
                for (size_t x = a; x < b; ++x) {
                    const int i = hs[x].second;
                    if (state[i] != VAR) continue;
                    ++mtag;
                    for (int e : E[i]) mark[e] = mtag;
                    for (int v : V[i]) mark[v] = mtag;
                    mark[i] = mtag;   // i and j may be each other's neighbours
                    for (size_t y = x + 1; y < b; ++y) {
                        const int j = hs[y].second;
                        if (state[j] != VAR || E[j].size() != E[i].size()) continue;
                        // V[i] may hold j and V[j] i: compare without them
                        const bool ij = std::find(V[i].begin(), V[i].end(), j) != V[i].end();
                        const bool ji = std::find(V[j].begin(), V[j].end(), i) != V[j].end();
                        if (V[i].size() - ij != V[j].size() - ji) continue;
                        bool same = true;
                        for (int e : E[j])
                            if (mark[e] != mtag) { same = false; break; }
                        if (same)
                            for (int v : V[j])
                                if (v != i && mark[v] != mtag) { same = false; break; }
                        if (!same) continue;
                        // j into i
                        nv[i] += nv[j];
                        deg[i] = std::max(0, deg[i] - nv[j]);
                        members[i].push_back(j);
                        for (int v : members[j]) members[i].push_back(v);
                        std::vector<int>().swap(members[j]);
                        nv[j] = 0;
                        state[j] = MERGED;
                        std::vector<int>().swap(E[j]);
                        std::vector<int>().swap(V[j]);
                    }
                }
                a = b;
            }
        }
        for (int i : lp)
            if (state[i] == VAR) bucket_in(i);
        // the element keeps only principal variables (stale ones filtered later)
        int k = 0;
        for (int v : lp)
            if (state[v] == VAR) lp[k++] = v;
        lp.resize(k);
        L[p] = lp;
    }
    for (int i = 0; i < n; ++i)
        if (state[i] == DENSE) order.push_back(i);
    // a safety net: any row missed (should not happen) goes last
    if ((int)order.size() != n) {
        std::vector<char> in(n, 0);
        for (int v : order) in[v] = 1;
        for (int i = 0; i < n; ++i)
            if (!in[i]) order.push_back(i);
    }
    return order;
}

class SupernodalCholesky {
public:
    // pattern adj (symmetric, no self loops); order[k] = row eliminated k-th
    // (amd_order's). Builds the postordered permutation, supernodes and
    // their row structures; flops() and nnz() are known after this.
    // With a limit: false, and nothing usable, once it is passed (or for the
    // empty order of an amd_order that passed it).
    bool analyse(int m, const std::vector<std::vector<int>>& adj, const std::vector<int>& order,
                 const SymbolicLimit* lim = nullptr) {
        m_ = m;
        ns_ = 0, loff_.assign(1, 0);
        flops_ = std::numeric_limits<double>::infinity();
        if ((int)order.size() != m) return false;
        std::vector<int> P(m);
        for (int k = 0; k < m; ++k) P[order[k]] = k;
        // elimination tree on the ordered pattern (cs_etree)
        std::vector<int> parent(m, -1), anc(m, -1);
        for (int k = 0; k < m; ++k)
            for (int r : adj[order[k]]) {
                int j = P[r];
                while (j != -1 && j < k) {
                    const int nx = anc[j];
                    anc[j] = k;
                    if (nx == -1) { parent[j] = k; break; }
                    j = nx;
                }
            }
        // postorder
        std::vector<int> chead(m, -1), cnext(m, -1);
        for (int j = m - 1; j >= 0; --j)
            if (parent[j] >= 0) cnext[j] = chead[parent[j]], chead[parent[j]] = j;
        std::vector<int> post;
        post.reserve(m);
        std::vector<int> stk;
        for (int j = 0; j < m; ++j) {
            if (parent[j] != -1) continue;
            stk.push_back(j);
            while (!stk.empty()) {
                const int t = stk.back();
                if (chead[t] >= 0) {
                    const int c = chead[t];
                    chead[t] = cnext[c];
                    stk.push_back(c);
                } else {
                    stk.pop_back();
                    post.push_back(t);
                }
            }
        }
        std::vector<int> ipost(m);
        for (int k = 0; k < m; ++k) ipost[post[k]] = k;
        perm_.assign(m, 0);
        for (int k = 0; k < m; ++k) perm_[k] = order[post[k]];
        pos_.assign(m, 0);
        for (int k = 0; k < m; ++k) pos_[perm_[k]] = k;
        std::vector<int> par(m, -1);
        for (int j = 0; j < m; ++j)
            if (parent[j] >= 0) par[ipost[j]] = ipost[parent[j]];
        // column counts by row subtrees: row k of L is the union of the
        // tree paths from each lower neighbour j < k up to k
        std::vector<int> cnt(m, 1), mk(m, -1), nchild(m, 0);
        for (int j = 0; j < m; ++j)
            if (par[j] >= 0) ++nchild[par[j]];
        double entries = m;
        for (int k = 0; k < m; ++k) {
            if (lim && (k & 63) == 0 && lim->over(0.0, entries)) return false;
            mk[k] = k;
            for (int r : adj[perm_[k]]) {
                int j = pos_[r];
                if (j >= k) continue;
                while (mk[j] != k) {
                    mk[j] = k;
                    ++cnt[j], ++entries;
                    j = par[j];
                }
            }
        }
        // fundamental supernodes, then relaxed amalgamation (CHOLMOD:
        // merge while <= 4 columns; <= 16 with < 80 % zeros; <= 48 with
        // < 10 %; else < 5 %) of a supernode with its last child
        std::vector<int> sfirst, sncol, srow0;   // first column, columns, rows of the first column
        std::vector<double> sstored, strue;
        std::vector<int> snode_of(m);
        for (int j = 0; j < m; ++j) {
            const bool join = j > 0 && par[j - 1] == j && cnt[j - 1] == cnt[j] + 1 && nchild[j] == 1;
            if (join) {
                const int s = (int)sfirst.size() - 1;
                ++sncol[s];
                strue[s] += cnt[j];
                sstored[s] += cnt[j];
                snode_of[j] = s;
            } else {
                sfirst.push_back(j), sncol.push_back(1), srow0.push_back(cnt[j]);
                sstored.push_back(cnt[j]), strue.push_back(cnt[j]);
                snode_of[j] = (int)sfirst.size() - 1;
            }
        }
        // amalgamation, bottom-up: s absorbs the supernode ending at its
        // first column - 1 when that one's parent column is inside s
        {
            const int ns0 = (int)sfirst.size();
            std::vector<int> alive(ns0, 1);
            std::vector<int> f(sfirst), nc(sncol), r0(srow0);
            std::vector<double> st(sstored), tr(strue);
            std::vector<int> last_of(m, -1);   // supernode ending at column j
            for (int s = 0; s < ns0; ++s) last_of[f[s] + nc[s] - 1] = s;
            for (int s = 0; s < ns0; ++s) {
                while (f[s] > 0) {
                    const int c = last_of[f[s] - 1];
                    if (c < 0 || !alive[c]) break;
                    const int lc = f[c] + nc[c] - 1;
                    if (par[lc] < f[s] || par[lc] >= f[s] + nc[s]) break;
                    // merged: columns nc[c] + nc[s], first column rows nc[c] + r0[s]
                    const int ncol = nc[c] + nc[s];
                    const double r = (double)nc[c] + r0[s];
                    const double stored = ncol * r - 0.5 * (double)ncol * (ncol - 1);
                    const double truen = tr[c] + tr[s];
                    const double z = 1.0 - truen / stored;
                    const bool ok = ncol <= 4 || (ncol <= 16 && z < 0.8) || (ncol <= 48 && z < 0.1) || z < 0.05;
                    if (!ok) break;
                    alive[c] = 0;
                    last_of[lc] = -1;
                    f[s] = f[c], nc[s] = ncol, r0[s] = (int)r, st[s] = stored, tr[s] = truen;
                }
            }
            sfirst.clear(), sncol.clear(), srow0.clear();
            for (int s = 0; s < ns0; ++s)
                if (alive[s]) sfirst.push_back(f[s]), sncol.push_back(nc[s]), srow0.push_back(r0[s]);
            // supernodes in column order (children before parents)
            std::vector<int> idx(sfirst.size());
            std::iota(idx.begin(), idx.end(), 0);
            std::sort(idx.begin(), idx.end(), [&](int a, int b) { return sfirst[a] < sfirst[b]; });
            std::vector<int> a1, a2, a3;
            for (int i : idx) a1.push_back(sfirst[i]), a2.push_back(sncol[i]), a3.push_back(srow0[i]);
            sfirst = a1, sncol = a2, srow0 = a3;
        }
        const int ns = (int)sfirst.size();
        ns_ = ns;
        sf_ = sfirst;
        sf_.push_back(m);
        for (int s = 0; s < ns; ++s)
            for (int j = sf_[s]; j < sf_[s + 1]; ++j) snode_of[j] = s;
        // supernode tree and row structures (children first: own columns,
        // A's rows below, the children's rows past their own columns)
        sparent_.assign(ns, -1);
        for (int s = 0; s < ns; ++s) {
            const int l = sf_[s + 1] - 1;
            if (par[l] >= 0) sparent_[s] = snode_of[par[l]];
        }
        std::vector<std::vector<int>> kids(ns);
        for (int s = 0; s < ns; ++s)
            if (sparent_[s] >= 0) kids[sparent_[s]].push_back(s);
        rstart_.assign(ns + 1, 0);
        rows_.clear();
        std::vector<int> mark(m, -1), buf;
        for (int s = 0; s < ns; ++s) {
            if (lim && (s & 63) == 0 && lim->over(0.0, 0.0)) {
                ns_ = 0, loff_.assign(1, 0);
                return false;
            }
            const int f = sf_[s], l = sf_[s + 1] - 1;
            buf.clear();
            for (int j = f; j <= l; ++j) buf.push_back(j), mark[j] = s;
            for (int j = f; j <= l; ++j)
                for (int r : adj[perm_[j]]) {
                    const int q = pos_[r];
                    if (q > l && mark[q] != s) mark[q] = s, buf.push_back(q);
                }
            for (int c : kids[s])
                for (int t = rstart_[c] + (sf_[c + 1] - sf_[c]); t < rstart_[c + 1]; ++t) {
                    const int q = rows_[t];
                    if (q > l && mark[q] != s) mark[q] = s, buf.push_back(q);
                }
            std::sort(buf.begin() + (l - f + 1), buf.end());
            rows_.insert(rows_.end(), buf.begin(), buf.end());
            rstart_[s + 1] = (int)rows_.size();
        }
        // storage offsets and the flop count (per column k of a front with
        // r rows: r - k below the diagonal, a rank-1 update of that size)
        loff_.assign(ns + 1, 0);
        flops_ = 0.0;
        max_front_ = 0;
        for (int s = 0; s < ns; ++s) {
            const long long r = rstart_[s + 1] - rstart_[s], nc = sf_[s + 1] - sf_[s];
            loff_[s + 1] = loff_[s] + r * nc;
            max_front_ = std::max<long long>(max_front_, r);
            for (long long k = 0; k < nc; ++k) {
                const double below = (double)(r - k - 1);
                flops_ += below + 0.5 * below * (below + 1);   // multiply-adds: scale + lower-half update (the profile's unit)
            }
        }
        return true;
    }
    double flops() const { return flops_; }
    double nnz() const { return (double)loff_[ns_]; }
    double profile() const { return nnz(); }
    int pos(int row) const { return pos_[row]; }
    int row_at(int p) const { return perm_[p]; }
    int supernodes() const { return ns_; }
    void allocate() { L_.assign(loff_[ns_], 0.0); }
    void set_threads(int t) { threads_ = std::max(1, t); }

    // L L' = A D A' + reg_diag I, A's columns given by positions (cpos,
    // cval over cstart; any order) and d per column (0: skipped). Rows of A
    // by position: rstartA / rcol (columns k touching position q) built by
    // set_columns. Returns the number of tiny pivots replaced.
    // sorted: every column's positions descend (the assembly stops at the diagonal)
    void set_columns(int n, const std::vector<int>& cstart, const std::vector<int>& cpos, const std::vector<double>& cval,
                     bool sorted = false) {
        sorted_ = sorted;
        n_ = n;
        cstart_ = &cstart, cpos_ = &cpos, cval_ = &cval;
        std::vector<int> c(m_ + 1, 0);
        for (int k = 0; k < n; ++k)
            for (int t = cstart[k]; t < cstart[k + 1]; ++t) ++c[cpos[t] + 1];
        for (int q = 0; q < m_; ++q) c[q + 1] += c[q];
        arstart_ = c;
        arcol_.assign(c[m_], 0);
        artk_.assign(c[m_], 0);
        for (int k = 0; k < n; ++k)
            for (int t = cstart[k]; t < cstart[k + 1]; ++t) {
                const int q = cpos[t];
                arcol_[c[q]] = k, artk_[c[q]] = t, ++c[q];
            }
    }
    // diag of A D A' (for the caller's regularisation scale)
    double max_diag(const std::vector<double>& d) const {
        double mx = 0.0;
        for (int q = 0; q < m_; ++q) {
            double s = 0.0;
            for (int t = arstart_[q]; t < arstart_[q + 1]; ++t) {
                const double a = (*cval_)[artk_[t]];
                s += d[arcol_[t]] * a * a;
            }
            mx = std::max(mx, s);
        }
        return mx;
    }
    // extra (optional): a diagonal added per row (original index)
    // rel_tiny: a pivot at most rel_tiny times its column's assembled
    // diagonal (all of it cancelled: a dependent row) is replaced too
    int factor(const std::vector<double>& d, double reg_diag, double tiny, const std::vector<double>* extra = nullptr,
               double rel_tiny = 0.0) {
        const auto& cstart = *cstart_;
        const auto& cpos = *cpos_;
        const auto& cval = *cval_;
        int bad = 0;
        std::vector<int>& loc = loc_;
        loc.assign(m_, -1);
        // update-matrix stack: (supernode, offset into ustk_)
        ustk_.clear();
        std::vector<std::pair<int, size_t>> us;
        std::vector<double>& F = front_;   // (odg_: the front columns' assembled diagonals)
        for (int s = 0; s < ns_; ++s) {
            const int f = sf_[s], nc = sf_[s + 1] - f;
            const int* R = &rows_[rstart_[s]];
            const int r = rstart_[s + 1] - rstart_[s];
            for (int a = 0; a < r; ++a) loc[R[a]] = a;
            F.assign((size_t)r * r, 0.0);   // column-major, lower part used
            // A D A' columns f..f+nc-1: entries (p, q), p >= q
            for (int c = 0; c < nc; ++c) {
                const int q = f + c;
                double* Fc = &F[(size_t)c * r];
                Fc[c] += reg_diag;
                if (extra) Fc[c] += (*extra)[perm_[q]];
                for (int t = arstart_[q]; t < arstart_[q + 1]; ++t) {
                    const int k = arcol_[t];
                    const double dk = d[k];
                    if (dk == 0.0) continue;
                    const double v = dk * cval[artk_[t]];
                    for (int u = cstart[k]; u < cstart[k + 1]; ++u) {
                        const int p = cpos[u];
                        if (p < q) {
                            if (sorted_) break;
                            continue;
                        }
                        Fc[loc[p]] += v * cval[u];
                    }
                }
            }
            odg_.resize(std::max<size_t>(odg_.size(), nc));
            for (int c = 0; c < nc; ++c) odg_[c] = F[(size_t)c * r + c];
            // extend-add the children's update matrices (on the stack top)
            while (!us.empty() && sparent_[us.back().first] == s) {
                const int c = us.back().first;
                const size_t off = us.back().second;
                us.pop_back();
                const int ncc = sf_[c + 1] - sf_[c];
                const int* Rc = &rows_[rstart_[c] + ncc];
                const int ru = rstart_[c + 1] - rstart_[c] - ncc;
                const double* U = &ustk_[off];
                for (int b = 0; b < ru; ++b) {
                    const int lb = loc[Rc[b]];
                    double* Fb = &F[(size_t)lb * r];
                    const double* Ub = U + (size_t)b * ru;
                    for (int a = b; a < ru; ++a) Fb[loc[Rc[a]]] += Ub[a];
                }
                ustk_.resize(off);
            }
            // dense partial Cholesky of the front's first nc columns, left
            // looking in blocks of 32: the block takes the columns before it
            // through the kernel, then factors itself with rank-1 steps
            // within blocks of 256, each then applied to the columns right of
            // it at once: left looking all the way packed the whole panel
            // again for every 32 columns (4 Gflop/s on a 12 k front)
            for (int J0 = 0; J0 < nc; J0 += 256) {
            const int J1 = std::min(nc, J0 + 256);
            for (int j0 = J0; j0 < J1; j0 += 32) {
                const int w = std::min(32, J1 - j0);
                if (j0 > J0 && nc <= 256) {
                    chol_syrk(&F[(size_t)J0 * r + j0], r, j0 - J0, r - j0, w, &F[(size_t)j0 * r + j0], r, pack_, threads_);
                    for (int j = 1; j < w; ++j)   // the kernel wrote above the diagonal
                        for (int a = j0 + (j & ~7); a < j0 + j; ++a) F[(size_t)(j0 + j) * r + a] = 0.0;
                }
                for (int k = j0; k < j0 + w; ++k) {
                    double* Fk = &F[(size_t)k * r];
                    double dg = Fk[k];
                    if (!(dg > tiny) || !(dg > rel_tiny * odg_[k])) {
                        ++bad;
                        Fk[k] = 1e64;
                        for (int a = k + 1; a < r; ++a) Fk[a] = 0.0;
                        continue;
                    }
                    dg = std::sqrt(dg);
                    Fk[k] = dg;
                    const double inv = 1.0 / dg;
                    for (int a = k + 1; a < r; ++a) Fk[a] *= inv;
                    for (int j = k + 1; j < j0 + w; ++j) {
                        const double lj = Fk[j];
                        if (lj == 0.0) continue;
                        double* Fj = &F[(size_t)j * r];
                        for (int a = j; a < r; ++a) Fj[a] -= lj * Fk[a];
                    }
                }
                // a wide front: the 32 columns applied to the rest of their
                // block at once, each packed once
                if (const int j1 = j0 + w; nc > 256 && j1 < J1)
                    chol_syrk(&F[(size_t)j0 * r + j1], r, w, r - j1, J1 - j1, &F[(size_t)j1 * r + j1], r, pack_, threads_);
            }
            if (J1 < nc) chol_syrk(&F[(size_t)J0 * r + J1], r, J1 - J0, r - J1, nc - J1, &F[(size_t)J1 * r + J1], r, pack_, threads_);
            }
            // the update matrix: F22 - L21 L21' (columns nc..r-1), column
            // blocked over the supernode's columns
            const int ru = r - nc;
            for (int a = 0; a < r; ++a) loc[R[a]] = -1;
            {
                double* Ls = &L_[loff_[s]];
                for (int k = 0; k < nc; ++k) std::copy(&F[(size_t)k * r], &F[(size_t)k * r] + r, Ls + (size_t)k * r);
            }
            if (ru > 0 && sparent_[s] >= 0) {
                const size_t off = ustk_.size();
                ustk_.resize(off + (size_t)ru * ru);
                double* U = &ustk_[off];
                for (int b = 0; b < ru; ++b) {
                    double* Ub = U + (size_t)b * ru;
                    const double* Fb = &F[(size_t)(nc + b) * r + nc];
                    std::copy(Fb + b, Fb + ru, Ub + b);
                }
                // (above the diagonal of columns b+1..b+3 the kernel writes
                // what the extend-add never reads)
                chol_syrk(&F[nc], r, nc, ru, ru, U, ru, pack_, threads_);
                us.push_back({s, off});
            }
        }
        return bad;
    }
    // solve L L' v = rhs in place (rhs indexed by row)
    void solve(std::vector<double>& rhs) const {
        std::vector<double>& w = work_;
        w.resize(m_);
        for (int p = 0; p < m_; ++p) w[p] = rhs[perm_[p]];
        for (int s = 0; s < ns_; ++s) {
            const int f = sf_[s], nc = sf_[s + 1] - f;
            const int* R = &rows_[rstart_[s]];
            const int r = rstart_[s + 1] - rstart_[s];
            const double* Ls = &L_[loff_[s]];
            for (int k = 0; k < nc; ++k) {
                const double* Lk = Ls + (size_t)k * r;
                const double v = w[f + k] / Lk[k];
                w[f + k] = v;
                if (v == 0.0) continue;
                for (int a = k + 1; a < r; ++a) w[R[a]] -= Lk[a] * v;
            }
        }
        for (int s = ns_ - 1; s >= 0; --s) {
            const int f = sf_[s], nc = sf_[s + 1] - f;
            const int* R = &rows_[rstart_[s]];
            const int r = rstart_[s + 1] - rstart_[s];
            const double* Ls = &L_[loff_[s]];
            for (int k = nc - 1; k >= 0; --k) {
                const double* Lk = Ls + (size_t)k * r;
                double v = w[f + k];
                for (int a = k + 1; a < r; ++a) v -= Lk[a] * w[R[a]];
                w[f + k] = v / Lk[k];
            }
        }
        for (int p = 0; p < m_; ++p) rhs[perm_[p]] = w[p];
    }

private:
    int m_ = 0, n_ = 0, ns_ = 0;
    int threads_ = 1;
    bool sorted_ = false;
    long long max_front_ = 0;
    std::vector<int> perm_, pos_, sf_, sparent_, rstart_, rows_;
    std::vector<long long> loff_;
    std::vector<double> L_;
    double flops_ = 0.0;
    const std::vector<int>* cstart_ = nullptr;
    const std::vector<int>* cpos_ = nullptr;
    const std::vector<double>* cval_ = nullptr;
    std::vector<int> arstart_, arcol_, artk_, loc_;
    std::vector<double> odg_, pack_;
    std::vector<double> front_, ustk_;
    mutable std::vector<double> work_;
};

}  // namespace fedlp
