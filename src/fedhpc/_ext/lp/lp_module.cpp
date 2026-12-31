// fedlp Python bindings (module fedhpc._fedlp): numpy wrappers over the
// Solver façade of solver.hpp. Column ids are the user's: structural
// columns numbered from 0 in insertion order (the logicals are hidden).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "solver.hpp"

namespace py = pybind11;
using namespace fedlp;

namespace {

template <class T>
using arr = py::array_t<T, py::array::c_style | py::array::forcecast>;

template <class T>
py::array_t<T> to_numpy(const std::vector<T>& v) {
    py::array_t<T> a(v.size());
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

template <class T>
std::vector<T> from_numpy(const arr<T>& a) {
    return std::vector<T>(a.data(), a.data() + a.size());
}

Solver make(const std::vector<std::string>& sense, const std::vector<double>& rhs) {
    return Solver(Solver::senses(sense), rhs);
}

int add_columns(Solver& S, arr<double> c, arr<double> lb, arr<double> ub, arr<int> start, arr<int> idx,
                arr<double> val) {
    const py::ssize_t n = c.size();
    if (lb.size() != n || ub.size() != n || start.size() != n + 1 || idx.size() != val.size())
        throw std::invalid_argument("inconsistent CSC arrays");
    if (start.data()[0] != 0 || start.data()[n] != idx.size()) throw std::invalid_argument("bad column starts");
    return S.add_columns((int)n, c.data(), lb.data(), ub.data(), start.data(), idx.data(), val.data());
}

int add_column(Solver& S, double c, double lb, double ub, const std::vector<int>& idx,
               const std::vector<double>& val) {
    if (idx.size() != val.size()) throw std::invalid_argument("idx and val lengths differ");
    return S.add_column(c, lb, ub, idx.data(), val.data(), (int)idx.size());
}

// many columns at once: branch and bound installs a node's domain in one call
void set_bounds_many(Solver& S, arr<int> ids, arr<double> lb, arr<double> ub) {
    if (lb.size() != ids.size() || ub.size() != ids.size()) throw std::invalid_argument("sizes differ");
    for (py::ssize_t k = 0; k < ids.size(); ++k) S.set_bounds(ids.data()[k], lb.data()[k], ub.data()[k]);
}

// one crossing per LP solve: limits in, stats reset, solve, (status, pivots, seconds) out
py::tuple solve_counted(Solver& S, long long max_iter, double time_limit) {
    Status st;
    {
        py::gil_scoped_release nogil;
        st = S.solve_counted(max_iter, time_limit);
    }
    const Stats& s = S.stats();
    return py::make_tuple((int)st, s.iterations, s.seconds);
}

// (row statuses, column statuses): 0 basic, 1 at lower, 2 at upper, 3 removed
py::tuple get_basis(const Solver& S) {
    const int m = S.rows(), ns = S.cols();
    py::array_t<int8_t> rs(m), cs(ns);
    auto R = rs.mutable_unchecked<1>();
    auto C = cs.mutable_unchecked<1>();
    for (int r = 0; r < m; ++r) R(r) = S.var_status(r);
    for (int k = 0; k < ns; ++k) C(k) = S.var_status(k + m);
    return py::make_tuple(rs, cs);
}

bool set_basis(Solver& S, arr<int8_t> rs, arr<int8_t> cs) {
    const int m = S.rows(), ns = S.cols();
    if (rs.size() != m || cs.size() != ns) throw std::invalid_argument("basis sizes differ from the model");
    std::vector<char> want(m + ns);
    for (int r = 0; r < m; ++r) want[r] = (char)rs.data()[r];
    for (int k = 0; k < ns; ++k) want[k + m] = (char)cs.data()[k];
    return S.set_basis(want);
}

py::array_t<int> basic_heads(const Solver& S) {
    py::array_t<int> out(S.rows());
    for (int i = 0; i < S.rows(); ++i) out.mutable_data()[i] = S.basic_head(i);
    return out;
}

py::tuple tableau_row(Solver& S, int i) {
    std::vector<int> ids;
    std::vector<double> vals;
    S.tableau_row(i, ids, vals);
    return py::make_tuple(to_numpy(ids), to_numpy(vals));
}

int add_rows(Solver& S, arr<double> lo, arr<double> hi, arr<int> start, arr<int> idx, arr<double> val) {
    const py::ssize_t k = lo.size();
    if (hi.size() != k || start.size() != k + 1 || idx.size() != val.size())
        throw std::invalid_argument("inconsistent CSR arrays");
    const int* St = start.data();
    if (St[0] != 0 || St[k] != idx.size()) throw std::invalid_argument("bad row starts");
    Solver::NewRows nr;
    for (py::ssize_t r = 0; r < k; ++r) {
        nr.lo.push_back(lo.data()[r]), nr.hi.push_back(hi.data()[r]);
        std::vector<std::pair<int, double>> e;
        for (int t = St[r]; t < St[r + 1]; ++t) e.push_back({idx.data()[t], val.data()[t]});
        nr.entries.push_back(std::move(e));
    }
    return S.add_rows(nr);
}

py::array_t<double> structural_values(const Solver& S, double (Solver::*get)(int) const) {
    py::array_t<double> out(S.cols());
    for (int k = 0; k < S.cols(); ++k) out.mutable_data()[k] = (S.*get)(k);
    return out;
}

py::array_t<double> logicals(const Solver& S) {
    py::array_t<double> out(S.rows());
    for (int r = 0; r < S.rows(); ++r) out.mutable_data()[r] = S.logical(r);
    return out;
}

py::dict stats(const Solver& S) {
    const Stats& s = S.stats();
    py::dict d;
    d["iterations"] = s.iterations, d["phase1_iterations"] = s.phase1_iterations;
    d["flips"] = s.flips, d["degenerate"] = s.degenerate, d["refactors"] = s.refactors;
    d["stability_refactors"] = s.stability_refactors, d["perturbations"] = s.perturbations;
    d["cleanups"] = s.cleanups, d["seconds"] = s.seconds;
    d["cleanup_dual_switches"] = s.cleanup_dual_switches;
    d["dual_shift_starts"] = s.dual_shift_starts;
    d["network_crashes"] = s.network_crashes;
    d["row_pivots"] = s.row_pivots, d["col_pivots"] = s.col_pivots;
    d["sifts"] = s.sifts, d["admitted"] = s.admitted, d["evicted"] = s.evicted;
    d["dual_iterations"] = s.dual_iterations, d["dual_solves"] = s.dual_solves;
    d["majors"] = s.majors, d["parallel_passes"] = s.parallel_passes;
    d["dual_flips"] = s.dual_flips, d["bfrt_flips"] = s.bfrt_flips;
    d["threshold_raises"] = s.threshold_raises;
    d["dual_phase1s"] = s.dual_phase1s, d["dual_phase1_pivots"] = s.dual_phase1_pivots;
    d["dual_exit"] = s.dual_exit, d["dual_status"] = s.dual_status;
    d["post_dual_infeas"] = s.post_dual_infeas, d["dse_resets"] = s.dse_resets;
    d["basis_repairs"] = s.basis_repairs;
    d["unfreezes"] = s.unfreezes, d["warm_updated"] = s.warm_updated, d["warm_update_pivots"] = s.warm_update_pivots;
    d["warm_refactored"] = s.warm_refactored;
    d["residual_checks"] = s.residual_checks, d["residual_refactors"] = s.residual_refactors;
    d["uncertified_infeasible"] = s.uncertified_infeasible;
    d["t_select"] = s.t_select, d["t_ftran"] = s.t_ftran, d["t_ratio"] = s.t_ratio;
    d["t_pivot"] = s.t_pivot, d["t_refactor"] = s.t_refactor, d["t_sift"] = s.t_sift;
    d["t_btran"] = s.t_btran, d["t_rowwise"] = s.t_rowwise, d["t_colwise"] = s.t_colwise;
    d["t_fupdate"] = s.t_fupdate;
    d["t_dchuzr"] = s.t_dchuzr, d["t_dbtran"] = s.t_dbtran, d["t_dprice"] = s.t_dprice;
    d["t_dratio"] = s.t_dratio, d["t_dupdate"] = s.t_dupdate;
    d["t_dftran"] = s.dual_ftran.total();
    d["t_dftran_pivot_column"] = s.dual_ftran.pivot_column;
    d["t_dftran_bound_flips"] = s.dual_ftran.bound_flips;
    d["t_dftran_steepest_edge"] = s.dual_ftran.steepest_edge;
    d["t_dfactor"] = s.t_dfactor, d["t_dseinit"] = s.t_dseinit;
    d["d_rho_nnz"] = s.d_rho_nnz, d["d_row_nnz"] = s.d_row_nnz, d["d_breaks"] = s.d_breaks;
    d["d_alpha_nnz"] = s.d_alpha_nnz, d["d_tau_nnz"] = s.d_tau_nnz;
    return d;
}

// the LP as arrays (ModelData), for rebuilding it in another module
py::dict export_model(const Solver& S) {
    ModelData d = S.export_model();
    py::dict out;
    out["row_lo"] = to_numpy(d.row_lo), out["row_hi"] = to_numpy(d.row_hi);
    out["obj"] = to_numpy(d.obj), out["lb"] = to_numpy(d.lb), out["ub"] = to_numpy(d.ub);
    out["start"] = to_numpy(d.start), out["idx"] = to_numpy(d.idx), out["val"] = to_numpy(d.val);
    std::vector<int8_t> alive(d.alive.begin(), d.alive.end());
    out["alive"] = to_numpy(alive);
    return out;
}

Solver from_model(const py::dict& m) {
    ModelData d;
    d.row_lo = from_numpy(m["row_lo"].cast<arr<double>>()), d.row_hi = from_numpy(m["row_hi"].cast<arr<double>>());
    d.obj = from_numpy(m["obj"].cast<arr<double>>()), d.lb = from_numpy(m["lb"].cast<arr<double>>());
    d.ub = from_numpy(m["ub"].cast<arr<double>>()), d.start = from_numpy(m["start"].cast<arr<int>>());
    d.idx = from_numpy(m["idx"].cast<arr<int>>()), d.val = from_numpy(m["val"].cast<arr<double>>());
    arr<int8_t> alive = m["alive"].cast<arr<int8_t>>();
    d.alive.assign(alive.data(), alive.data() + alive.size());
    return Solver::from_model(d);
}

py::dict option_values(const Solver& S) {
    py::dict d;
    const Options& o = S.options();
#define FEDLP_GET(T, f) d[#f] = o.f;
    FEDLP_OPTION_FIELDS(FEDLP_GET)
#undef FEDLP_GET
    return d;
}

}  // namespace

PYBIND11_MODULE(_fedlp, mod) {
    mod.doc() = "fedlp: primal simplex for column generation masters (see src/fedhpc/_ext/lp)";
    py::enum_<Status>(mod, "Status")
        .value("OPTIMAL", Status::Optimal)
        .value("INFEASIBLE", Status::Infeasible)
        .value("UNBOUNDED", Status::Unbounded)
        .value("ITERATION_LIMIT", Status::IterationLimit)
        .value("NUMERICAL", Status::Numerical);
    py::class_<Options> opts(mod, "Options");
#define FEDLP_BIND(T, f) opts.def_readwrite(#f, &Options::f);
    FEDLP_OPTION_FIELDS(FEDLP_BIND)
#undef FEDLP_BIND
    py::class_<Solver>(mod, "Solver")
        .def(py::init(&make), py::arg("sense"), py::arg("rhs"))
        .def_static("ranged", &Solver::ranged, py::arg("lo"), py::arg("hi"),
                    "rows lo <= A x <= hi (equal, one-sided or ranged)")
        .def("get_basis", &get_basis)
        .def("set_basis", &set_basis, py::arg("row_status"), py::arg("col_status"))
        .def("get_dual_weights", [](const Solver& S) { return to_numpy(S.dual_weights()); })
        .def("set_dual_weights",
             [](Solver& S, arr<double> w) { return S.set_dual_weights(from_numpy(w)); }, py::arg("weights"))
        .def("freeze", &Solver::freeze, "keep the current basis with its factor; an id for unfreeze (0: not kept)")
        .def("unfreeze", &Solver::unfreeze, py::arg("id"),
             "back to that basis exactly; False when bounds, costs or columns changed since")
        .def("abandon_basis", &Solver::abandon_basis, "an unfreeze follows: bound changes need not update x_B")
        .def("scaled", &Solver::scaled, "whether the model was scaled (Options.scale)")
        .def("row_scale", &Solver::row_scale, py::arg("row"))
        .def("col_scale", &Solver::col_scale, py::arg("id"))
        .def("refresh_factor", &Solver::refresh_factor,
             "a fresh factor of the current basis (call before basic_heads / tableau_row)")
        .def("basic_heads", &basic_heads)
        .def("tableau_row", &tableau_row, py::arg("position"))
        .def("logicals", &logicals)
        .def("add_rows", &add_rows, py::arg("lo"), py::arg("hi"), py::arg("start"), py::arg("idx"), py::arg("val"))
        .def("remove_rows", &Solver::remove_rows, py::arg("rows"))
        .def_property_readonly("rows", &Solver::rows)
        .def_property_readonly("cols", &Solver::cols)
        .def("add_column", &add_column, py::arg("obj"), py::arg("lb"), py::arg("ub"), py::arg("idx"),
             py::arg("val"))
        .def("add_columns", &add_columns, py::arg("obj"), py::arg("lb"), py::arg("ub"), py::arg("start"),
             py::arg("idx"), py::arg("val"))
        .def("remove_columns", &Solver::remove_columns, py::arg("ids"))
        .def("set_bounds", &Solver::set_bounds, py::arg("id"), py::arg("lb"), py::arg("ub"))
        .def("set_bounds_many", &set_bounds_many, py::arg("ids"), py::arg("lb"), py::arg("ub"))
        .def("set_costs", &Solver::set_costs, py::arg("ids"), py::arg("costs"))
        .def("set_crash_hint", &Solver::set_crash_hint, py::arg("ids"))
        .def("solve", [](Solver& S) { return (int)S.solve(); }, py::call_guard<py::gil_scoped_release>())
        .def("barrier", [](Solver& S, double time_limit) { return (int)S.barrier(time_limit); }, py::arg("time_limit") = 1e30,
             py::call_guard<py::gil_scoped_release>(),
             "interior point method, then crossover to a basis and the simplex; IterationLimit (3) when it "
             "refused or did not converge (see ipm_info)")
        .def("ipm_info", [](const Solver& S) {
            const IpmResult& r = S.last_ipm();
            py::dict d;
            d["status"] = r.status, d["iterations"] = r.iterations, d["seconds"] = r.seconds;
            d["analyse_seconds"] = r.analyse_seconds, d["profile"] = r.profile, d["flops"] = r.flops;
            d["dense_rows"] = r.dense_rows, d["primal_obj"] = r.primal_obj, d["dual_obj"] = r.dual_obj;
            d["supernodal"] = r.supernodal, d["correctors"] = r.correctors;
            d["dense_cols"] = r.dense_cols, d["cg_iterations"] = r.cg_iterations;
            d["rel_tiny_on"] = r.rel_tiny_on, d["iterative"] = r.iterative, d["tall"] = r.tall, d["tall_retried"] = r.tall_retried, d["factor_seconds"] = r.factor_seconds, d["solve_seconds"] = r.solve_seconds, d["fallback"] = S.fallback_;
            d["pinf"] = r.pinf, d["dinf"] = r.dinf, d["crossover_seconds"] = S.crossover_seconds();
            d["reverse_pushes"] = S.push_stats_.reverse_pushes;
            d["basis_trials"] = r.basis_trials, d["basis_swaps"] = r.basis_swaps;
            d["basis_factors"] = r.basis_factors, d["basis_factor_seconds"] = r.basis_factor_seconds;
            d["eta_pivots"] = S.push_stats_.eta_pivots, d["push_refactors"] = S.push_stats_.refactors;
            d["basis_seconds"] = r.basis_seconds;
            d["push_seconds"] = S.push_stats_.seconds, d["push_ok"] = S.push_stats_.ok;
            d["dual_push_pivots"] = S.push_stats_.dual_pivots, d["primal_push_pivots"] = S.push_stats_.primal_pivots;
            d["crossover_fixed"] = S.crossover_fixed_;
            d["crossover_skipped"] = S.crossover_skipped_;
            d["face_pivots"] = S.crossover_face_pivots_, d["face_seconds"] = S.crossover_face_seconds_;
            return d;
        })
        .def("solve_counted", &solve_counted, py::arg("max_iter"), py::arg("time_limit"))
        .def_property_readonly("objective", &Solver::objective)
        .def("x", [](const Solver& S) { return structural_values(S, &Solver::value); })
        .def("duals", [](const Solver& S) { return to_numpy(S.duals()); })
        .def("slacks", &logicals)
        .def("reduced_costs", [](const Solver& S) { return structural_values(S, &Solver::reduced_cost); })
        .def("basis_status",
             [](const Solver& S) {
                 py::array_t<int8_t> out(S.cols());
                 for (int k = 0; k < S.cols(); ++k) out.mutable_data()[k] = S.var_status(k + S.rows());
                 return out;
             })
        .def("stats", &stats)
        .def("reset_stats", &Solver::reset_stats)
        .def("export_model", &export_model, "the LP as arrays (rows, CSC columns, bounds, costs)")
        .def_static("from_model", &from_model, py::arg("model"), "a solver over export_model()'s arrays, no basis")
        .def("option_values", &option_values)
        .def_property_readonly("options", py::overload_cast<>(&Solver::options),
                               py::return_value_policy::reference_internal);
}
