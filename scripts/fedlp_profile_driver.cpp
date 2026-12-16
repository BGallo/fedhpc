// fedlp root-LP profile driver (phase timers): drv file.mps [seconds] [option=value ...]
// g++ -O3 -DNDEBUG -DFEDLP_PROFILE -std=c++17 -Isrc/fedhpc/_ext scripts/fedlp_profile_driver.cpp -o drv
// (no -march=native: FMA changes the rounding, and these LPs' pivot paths with it - neos-933966
// took 21 k pivots with it and 150 k without, as the extension does)
// (an MPS from FEDMIP_DUMP_PRESOLVED=path, uncompressed)
#include <fstream>
#include <sstream>
#include <cstdio>
#include "mip/mps.hpp"
#include "mip/lp_relaxation.hpp"
int main(int argc, char** argv) {
    std::ifstream f(argv[1]); std::stringstream ss; ss << f.rdbuf();
    auto D = fedmip::parse_mps(ss.str());
    fedlp::Options o; o.threads = 1;
    for (int a = 3; a < argc; ++a) {
        std::string kv = argv[a]; auto e = kv.find('=');
        if (e == std::string::npos || !fedlp::set_option(o, kv.substr(0, e), atof(kv.c_str() + e + 1))) { std::fprintf(stderr, "bad option %s\n", argv[a]); return 2; }
    }
    fedmip::LpRelaxation lp(D.model, o, false);
    const double tl = argc > 2 ? atof(argv[2]) : 30;
    auto t0 = fedmip::Clock::now();
    int st = lp.solve(0, t0 + std::chrono::duration_cast<fedmip::Clock::duration>(std::chrono::duration<double>(tl)));
    double sec = std::chrono::duration<double>(fedmip::Clock::now() - t0).count();
    const auto& s = lp.solver().stats();
    std::printf("status %d obj %.10g its %lld %.2fs (%.1f us/it)\n", st, lp.objective(), lp.iterations(), sec, 1e6 * sec / std::max(1LL, lp.iterations()));
    std::printf("stall switches %lld; ", s.dual_stall_switches);
    std::printf("dual its %lld (solves %lld) phase1 %lld flips %lld bfrt %lld perturbations %lld dual_exit %d dse_resets %lld refactors %lld (stability %lld)\n", s.dual_iterations, s.dual_solves, s.phase1_iterations, s.dual_flips, s.bfrt_flips, s.perturbations, s.dual_exit, s.dse_resets, s.refactors, s.stability_refactors);
    std::printf("dseinit %.2f chuzr %.2f btran %.2f price %.2f ratio %.2f ftran %.2f update %.2f factor %.2f\n", s.t_dseinit, s.t_dchuzr, s.t_dbtran, s.t_dprice, s.t_dratio, s.dual_ftran.total(), s.t_dupdate, s.t_dfactor);
    std::printf("dual ftran: pivot column %.2f bound flips %.2f steepest edge %.2f\n",
                s.dual_ftran.pivot_column, s.dual_ftran.bound_flips, s.dual_ftran.steepest_edge);
    const double it = std::max(1LL, lp.iterations());
    std::printf("per it: rho %.0f row %.0f breaks %.0f alpha %.0f tau %.0f  (m %d)\n", s.d_rho_nnz / it, s.d_row_nnz / it, s.d_breaks / it, s.d_alpha_nnz / it, s.d_tau_nnz / it, D.model.m);
}
