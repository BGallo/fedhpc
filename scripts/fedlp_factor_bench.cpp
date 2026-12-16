// Time repeated solves and basis changes on reproducible sparse triangular
// models. Compile with -O3 -DNDEBUG -std=c++17 -Isrc/fedhpc/_ext/lp.
// Arguments are row count, extra entries per column and refactorizations.
// Append --check for forward and transpose residual checks at each pivot.
// Output gives the program, rows, width, factor seconds, solve seconds,
// update seconds and a checksum over both solutions.
#include "lu_ft.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
int main(int argc, char **argv) {
    const bool check = argc == 5 && std::strcmp(argv[4], "--check") == 0;
    if (argc != 4 && !check)
        return 1;
    int m = atoi(argv[1]), width = atoi(argv[2]), repeats = atoi(argv[3]);
    if (m <= 0 || width < 0 || repeats <= 0)
        return 1;
    using namespace fedlp;
    Model M(std::vector<char>(m, 'E'), std::vector<double>(m, 1.0));
    std::mt19937 gen(42);
    for (int b = 0; b < 2; ++b)
        for (int j = 0; j < m; ++j) {
            std::vector<int> ix{j};
            std::vector<double> val{1.0};
            for (int k = 0; k < width && j > 0; ++k) {
                int p = gen() % j;
                if (std::find(ix.begin(), ix.end(), p) == ix.end()) {
                    ix.push_back(p);
                    val.push_back((1. + gen() % 20) / 128.);
                }
            }
            M.add_column(0, 0, 1, ix.data(), val.data(), ix.size());
        }
    LuFT f;
    f.reset(m);
    std::vector<int> h(m);
    std::iota(h.begin(), h.end(), m);
    using Clock = std::chrono::steady_clock;
    double F = 0, U = 0, B = 0, checksum = 0;
    std::vector<double> alpha(m), v(m);
    std::vector<double> residual(check ? m : 0);
    auto add_column = [&](int j, double weight) {
        for (int e = 0; e < M.col_nnz(j); ++e)
            residual[M.col_idx(j)[e]] += weight * M.col_val(j)[e];
    };
    for (int k = 0; k < repeats; ++k) {
        auto t0 = Clock::now();
        if (!f.factorize(M, h))
            return 2;
        B += std::chrono::duration<double>(Clock::now() - t0).count();
        for (int z = 0; z < 100; z++) {
            int i = gen() % m, q = (h[i] == m + i ? 2 * m : m) + i;
            auto t = Clock::now();
            f.ftran(M, q, alpha.data());
            const double* row = f.row(i);
            std::copy_n(row, m, v.begin());
            f.ftran_inplace(v.data());
            auto end = Clock::now();
            F += std::chrono::duration<double>(end - t).count();
            if (check) {
                // Reconstruct both products from the original basis, before
                // the incoming column replaces h[i].
                for (const auto* solution : {&alpha, &v}) {
                    std::fill(residual.begin(), residual.end(), 0.0);
                    if (solution == &alpha)
                        add_column(q, -1.0);
                    else
                        for (int r = 0; r < m; ++r) residual[r] = -row[r];
                    for (int j = 0; j < m; ++j) add_column(h[j], (*solution)[j]);
                    for (int r = 0; r < m; ++r)
                        if (!(std::fabs(residual[r]) <= 1e-9)) {
                            std::fprintf(stderr, "FTRAN %s residual %g at repeat %d pivot %d row %d\n",
                                         solution == &alpha ? "column" : "in-place", residual[r], k, z, r);
                            return 5;
                        }
                }
                end = Clock::now();
            }
            if (!f.update(i, alpha.data()))
                return 3;
            U += std::chrono::duration<double>(Clock::now() - end).count();
            checksum +=
                std::accumulate(v.begin(), v.end(), 0.) + std::accumulate(alpha.begin(), alpha.end(), 0.);
            h[i] = q;
            if (check) {
                // Probe the moved column, then alternate between dense and
                // unit right-hand sides to catch stale scratch entries.
                for (int r : {i, -1, 0, m - 1}) {
                    const double* y;
                    if (r < 0) {
                        std::fill(v.begin(), v.end(), 1.0);
                        f.btran_inplace(v.data());
                        y = v.data();
                    } else {
                        y = f.row(r);
                    }
                    for (int j = 0; j < m; ++j) {
                        const double rhs = r < 0 || r == j ? 1.0 : 0.0;
                        const double error = M.dot(y, h[j]) - rhs;
                        if (!(std::fabs(error) <= 1e-9)) {
                            std::fprintf(stderr, "BTRAN residual %g at repeat %d pivot %d rhs %d column %d\n",
                                         error, k, z, r, j);
                            return 4;
                        }
                    }
                }
            }
        }
    }
    printf("%s %d %d %.6f %.6f %.6f %.12g\n", argv[0], m, width, B, F, U, checksum);
}
