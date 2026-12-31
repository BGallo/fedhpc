// fedhpc._fedmip: fedhpc.mip's C++ core - domain propagation, Feasibility
// Jump and the tree search (search.hpp) with its fedlp relaxation.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <exception>

#include "cliques.hpp"
#include "cuts.hpp"
#include "cutgen.hpp"
#include "fj.hpp"
#include "mps.hpp"
#include "presolve.hpp"
#include "propagate.hpp"
#include "scheduling.hpp"
#include "search.hpp"
#include "solver.hpp"

namespace py = pybind11;
using fedmip::Propagator;

namespace {

template <class T>
using arr = py::array_t<T, py::array::c_style | py::array::forcecast>;

template <class T>
std::vector<T> vec(const arr<T>& a) {
    return std::vector<T>(a.data(), a.data() + a.size());
}

py::array_t<double> out(const std::vector<double>& v) {
    py::array_t<double> a(v.size());
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

void check(const Propagator& p, const arr<double>& lb, const arr<double>& ub) {
    if (lb.size() != p.cols() || ub.size() != p.cols()) throw std::invalid_argument("bounds of the wrong size");
}

template <class T>
std::vector<T> sized(const arr<T>& a, py::ssize_t n, const char* what) {
    if (a.size() != n) throw std::invalid_argument(std::string(what) + " has the wrong size");
    return vec(a);
}

// ------------------------------------------------------------ tree search
fedlp::ModelData model_data(const py::dict& d) {
    fedlp::ModelData m;
    m.row_lo = vec(d["row_lo"].cast<arr<double>>()), m.row_hi = vec(d["row_hi"].cast<arr<double>>());
    m.obj = vec(d["obj"].cast<arr<double>>()), m.lb = vec(d["lb"].cast<arr<double>>());
    m.ub = vec(d["ub"].cast<arr<double>>()), m.start = vec(d["start"].cast<arr<int>>());
    m.idx = vec(d["idx"].cast<arr<int>>()), m.val = vec(d["val"].cast<arr<double>>());
    arr<int8_t> alive = d["alive"].cast<arr<int8_t>>();
    m.alive.assign(alive.data(), alive.data() + alive.size());
    return m;
}

// The search plus what its Python callbacks raised: run() rethrows it once
// the search has unwound (the search itself never holds the GIL).
struct PySearch {
    std::unique_ptr<fedmip::TreeSearch> s;
    std::exception_ptr error;
};

PySearch* make_search(int m, int n, arr<int> indptr, arr<int> indices, arr<double> data, arr<double> row_lo,
                      arr<double> row_hi, arr<double> lb, arr<double> ub, arr<double> c, arr<int8_t> integer,
                      double offset, bool maximize, const Propagator& prop, py::dict lp_model, arr<int> neg_id,
                      py::dict options, py::dict lp_options) {
    fedmip::MipModel P;
    P.m = m, P.n = n;
    P.rstart = sized(indptr, m + 1, "indptr"), P.col = vec(indices), P.val = sized(data, indices.size(), "data");
    P.row_lo = sized(row_lo, m, "row_lo"), P.row_hi = sized(row_hi, m, "row_hi");
    P.lb = sized(lb, n, "lb"), P.ub = sized(ub, n, "ub"), P.c = sized(c, n, "c");
    P.integer.assign(integer.data(), integer.data() + integer.size());
    P.offset = offset, P.maximize = maximize;
    P.finish();
    fedmip::SearchOptions o;
    for (auto kv : options) {
        const std::string k = kv.first.cast<std::string>();
        if (!fedmip::set_option(o, k, kv.second.cast<double>())) throw std::invalid_argument("unknown search option " + k);
    }
    auto* ps = new PySearch;
    ps->s = std::make_unique<fedmip::TreeSearch>(std::move(P), prop, model_data(lp_model),
                                                 sized(neg_id, n, "neg_id"), o);
    for (auto kv : lp_options) {
        const std::string k = kv.first.cast<std::string>();
        if (!fedlp::set_option(ps->s->lp_options(), k, kv.second.cast<double>()))
            throw std::invalid_argument("unknown LP option " + k);
    }
    return ps;
}

// a Python callable as a search callback: the GIL taken inside, an
// exception stored for run() and rethrown into the search to unwind it
template <class... A, class F>
std::function<void(A...)> guarded(PySearch& ps, py::object f, F call) {
    if (f.is_none()) return {};
    return [&ps, f, call](A... a) {
        py::gil_scoped_acquire g;
        try {
            py::object fn = f;
            call(fn, a...);
        } catch (...) {
            if (!ps.error) ps.error = std::current_exception();
            throw;
        }
    };
}

py::tuple run_search(PySearch& ps, double root_obj, py::object on_incumbent, py::object on_heuristic,
                     py::object on_log) {
    fedmip::Callbacks cb;
    cb.incumbent = guarded<const std::vector<double>&, double, const std::string&>(
        ps, on_incumbent,
        [](py::object& f, const std::vector<double>& x, double obj, const std::string& src) { f(out(x), obj, src); });
    cb.heuristic = guarded<const char*, long long, const std::vector<double>&, const std::vector<double>&,
                           const std::vector<double>&>(
        ps, on_heuristic,
        [](py::object& f, const char* kind, long long nodes, const std::vector<double>& x,
           const std::vector<double>& lb, const std::vector<double>& ub) { f(kind, nodes, out(x), out(lb), out(ub)); });
    cb.log = guarded<const std::string&>(ps, on_log, [](py::object& f, const std::string& msg) { f(msg); });
    cb.poll = [&ps]() {
        py::gil_scoped_acquire g;
        if (PyErr_CheckSignals() != 0) {
            if (!ps.error) ps.error = std::make_exception_ptr(py::error_already_set());
            throw std::runtime_error("interrupted");
        }
    };
    ps.error = nullptr;
    fedmip::SearchResult r;
    try {
        py::gil_scoped_release nogil;
        r = ps.s->run(root_obj, std::move(cb));
    } catch (...) {
        std::exception_ptr e = ps.error ? ps.error : std::current_exception();
        ps.error = nullptr;
        std::rethrow_exception(e);
    }
    return py::make_tuple(r.status, r.bound);
}

py::dict search_stats(const fedmip::TreeSearch& s) {
    const fedmip::SearchStats& st = s.stats();
    py::dict d;
    d["nodes"] = st.nodes, d["pruned_nodes"] = st.pruned_nodes, d["infeasible_nodes"] = st.infeasible_nodes;
    d["strong_branches"] = st.strong_branches, d["strong_iterations"] = st.strong_iterations;
    d["strong_seconds"] = st.strong_seconds, d["dive_iterations"] = st.dive_iterations;
    d["lp_failures"] = st.lp_failures, d["conflicts"] = st.conflicts, d["conflict_rows"] = st.conflict_rows;
    d["rc_fixed"] = st.rc_fixed, d["rc_fixed_cols"] = st.rc_fixed_cols, d["tree_restart_at"] = st.tree_restart_at;
    d["node_rc_fixed"] = st.node_rc_fixed, d["time_branches"] = st.time_branches;
    py::dict t, pv, sol;
    for (const auto& [k, v] : st.time) t[py::str(k)] = v.first, pv[py::str(k)] = v.second;
    for (const auto& [k, v] : st.solutions) sol[py::str(k)] = v;
    d["time"] = t, d["pivots"] = pv, d["solutions"] = sol;
    d["lp_iterations"] = s.lp_iterations(), d["lp_seconds"] = s.lp_seconds();
    return d;
}

// cuts as (cols, coef, rhs) tuples
py::list cuts_out(const std::vector<fedmip::Cut>& cuts) {
    py::list L;
    for (const fedmip::Cut& c : cuts) {
        py::array_t<int64_t> cols(c.cols.size());
        std::copy(c.cols.begin(), c.cols.end(), cols.mutable_data());
        L.append(py::make_tuple(cols, out(c.coef), c.rhs));
    }
    return L;
}

void bind_cuts(py::module_& mod) {
    mod.def(
        "zerohalf_cuts",
        [](arr<int> indptr, arr<int> indices, arr<double> data, arr<double> row_lo, arr<double> row_hi,
           arr<int8_t> impint, arr<double> x, arr<double> lb, arr<double> ub, double max_dynamism, double tiny,
           double rhs_relax, double min_efficacy, int max_rows, int max_cols, long long max_work, int max_cuts,
           double seconds) {
            const py::ssize_t m = row_lo.size(), n = x.size();
            if (indptr.size() != m + 1 || row_hi.size() != m || impint.size() != n || lb.size() != n ||
                ub.size() != n || indices.size() != data.size() || indptr.data()[m] != indices.size())
                throw std::invalid_argument("inconsistent sizes");
            for (py::ssize_t e = 0; e < indices.size(); ++e)
                if (indices.data()[e] < 0 || indices.data()[e] >= n) throw std::out_of_range("column index");
            fedmip::CutParams par{max_dynamism, tiny, rhs_relax, min_efficacy};
            fedmip::ZeroHalfOptions o{max_rows, max_cols, max_work, max_cuts};
            const auto deadline = fedmip::Clock::now() + std::chrono::duration_cast<fedmip::Clock::duration>(
                                                             std::chrono::duration<double>(std::min(seconds, 1e9)));
            std::vector<fedmip::Cut> cuts;
            {
                py::gil_scoped_release nogil;
                cuts = fedmip::zerohalf_cuts((int)m, (int)n, indptr.data(), indices.data(), data.data(),
                                             row_lo.data(), row_hi.data(),
                                             reinterpret_cast<const char*>(impint.data()), x.data(), lb.data(),
                                             ub.data(), par, o, deadline);
            }
            return cuts_out(cuts);
        },
        py::arg("indptr"), py::arg("indices"), py::arg("data"), py::arg("row_lo"), py::arg("row_hi"),
        py::arg("impint"), py::arg("x"), py::arg("lb"), py::arg("ub"), py::arg("max_dynamism"), py::arg("tiny"),
        py::arg("rhs_relax"), py::arg("min_efficacy"), py::arg("max_rows"), py::arg("max_cols"),
        py::arg("max_work"), py::arg("max_cuts"), py::arg("seconds"),
        "{0, 1/2}-cuts (cuts.hpp): a list of (cols, coef, rhs), coef'x >= rhs");
}


// ------------------------------------------------------------ components
// the C++ components one by one, for the tests that hold them against
// their Python references (and for Python code that wants one alone)
fedmip::MipModel make_model(int m, int n, arr<int> indptr, arr<int> indices, arr<double> data, arr<double> row_lo,
                            arr<double> row_hi, arr<double> lb, arr<double> ub, arr<double> c, arr<int8_t> integer,
                            double offset, bool maximize) {
    fedmip::MipModel P;
    P.m = m, P.n = n;
    P.rstart = sized(indptr, m + 1, "indptr"), P.col = vec(indices), P.val = sized(data, indices.size(), "data");
    P.row_lo = sized(row_lo, m, "row_lo"), P.row_hi = sized(row_hi, m, "row_hi");
    P.lb = sized(lb, n, "lb"), P.ub = sized(ub, n, "ub"), P.c = sized(c, n, "c");
    if (integer.size() != n) throw std::invalid_argument("integer has the wrong size");
    P.integer.assign(integer.data(), integer.data() + integer.size());
    P.offset = offset, P.maximize = maximize;
    P.finish();
    return P;
}

template <class O>
O options_from(const py::dict& d, const char* what) {
    O o;
    for (auto kv : d) {
        const std::string k = kv.first.cast<std::string>();
        if (!fedmip::set_option(o, k, kv.second.cast<double>()))
            throw std::invalid_argument(std::string("unknown ") + what + " " + k);
    }
    return o;
}

fedlp::Options lp_options_from(const py::dict& d) {
    fedlp::Options o;
    for (auto kv : d) {
        const std::string k = kv.first.cast<std::string>();
        if (!fedlp::set_option(o, k, kv.second.cast<double>())) throw std::invalid_argument("unknown LP option " + k);
    }
    return o;
}

py::array_t<int64_t> out_int(const std::vector<int>& v) {
    py::array_t<int64_t> a(v.size());
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

py::array_t<int8_t> out_bool(const std::vector<char>& v) {
    py::array_t<int8_t> a(v.size());
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

std::vector<double> sized_vec(const arr<double>& a, int n, const char* what) { return sized(a, n, what); }

// cuts as (cols, coef, rhs, origin, rank) tuples
py::list cuts_full(const std::vector<fedmip::Cut>& cuts) {
    py::list L;
    for (const fedmip::Cut& c : cuts) L.append(py::make_tuple(out_int(c.cols), out(c.coef), c.rhs, c.origin, c.rank));
    return L;
}

std::vector<fedmip::Cut> cuts_in(const py::list& L) {
    std::vector<fedmip::Cut> v;
    for (auto h : L) {
        py::tuple t = h.cast<py::tuple>();
        fedmip::Cut c;
        c.cols = vec(t[0].cast<arr<int>>()), c.coef = vec(t[1].cast<arr<double>>()), c.rhs = t[2].cast<double>();
        if (c.cols.size() != c.coef.size()) throw std::invalid_argument("cut sizes");
        v.push_back(std::move(c));
    }
    return v;
}

using LpPtr = std::shared_ptr<fedmip::LpRelaxation>;

void bind_components(py::module_& mod) {
    py::class_<fedmip::MipModel>(mod, "Model")
        .def(py::init(&make_model), py::arg("m"), py::arg("n"), py::arg("indptr"), py::arg("indices"),
             py::arg("data"), py::arg("row_lo"), py::arg("row_hi"), py::arg("lb"), py::arg("ub"), py::arg("c"),
             py::arg("integer"), py::arg("offset") = 0.0, py::arg("maximize") = false,
             "a MIP (CSR rows, sorted column indices): min c'x + offset, row_lo <= Ax <= row_hi, lb <= x <= ub")
        .def_readonly("m", &fedmip::MipModel::m)
        .def_readonly("n", &fedmip::MipModel::n)
        .def("arrays", [](const fedmip::MipModel& P) {
            py::dict d;
            py::array_t<int> rs(P.rstart.size()), cs(P.col.size());
            std::copy(P.rstart.begin(), P.rstart.end(), rs.mutable_data());
            std::copy(P.col.begin(), P.col.end(), cs.mutable_data());
            d["indptr"] = rs, d["indices"] = cs, d["data"] = out(P.val), d["row_lo"] = out(P.row_lo);
            d["row_hi"] = out(P.row_hi), d["lb"] = out(P.lb), d["ub"] = out(P.ub), d["c"] = out(P.c);
            d["integer"] = out_bool(P.integer), d["offset"] = P.offset, d["maximize"] = P.maximize;
            return d;
        });

    mod.def(
        "detect_interval_blocks",
        [](const fedmip::MipModel& P, int min_len, double max_ratio, double link_share) {
            fedmip::IntervalBlocks b = fedmip::detect_interval_blocks(P, min_len, max_ratio, link_share);
            return py::make_tuple(b.blocks, b.nnz_before, b.nnz_after);
        },
        py::arg("model"), py::arg("min_len") = 8, py::arg("max_ratio") = 0.5, py::arg("link_share") = 0.5);
    mod.def(
        "network_form",
        [](const fedmip::MipModel& P, std::vector<std::pair<int, int>> blocks) {
            fedmip::IntervalBlocks ib;
            ib.blocks = std::move(blocks);
            for (auto [a, b] : ib.blocks)
                if (a < 0 || b >= P.m || a > b) throw std::out_of_range("block");
            fedmip::NetworkForm N = fedmip::network_form(P, ib);
            py::dict d;
            py::array_t<int> rs(N.rstart.size());
            std::copy(N.rstart.begin(), N.rstart.end(), rs.mutable_data());
            d["indptr"] = rs, d["indices"] = out_int(N.col), d["data"] = out(N.val);
            d["row_lo"] = out(N.row_lo), d["row_hi"] = out(N.row_hi), d["slack_row"] = out_int(N.slack_row);
            d["slack_sigma"] = out(N.slack_sigma), d["slack_ub"] = out(N.slack_ub);
            d["block_row"] = out_bool(N.block_row);
            return d;
        },
        py::arg("model"), py::arg("blocks"));
    mod.def("sb_yield", &fedmip::sb_yield, py::arg("chosen_down"), py::arg("chosen_up"), py::arg("alone_down"), py::arg("alone_up"));
    mod.def("sb_controller_shares", [](const std::vector<double>& yields) {
        fedmip::SbController c;
        std::vector<double> out;
        for (double y : yields) c.report(y), out.push_back(c.share());
        return out;
    }, py::arg("yields"));
    // alns.hpp: successive neighbourhoods of inc, each reported as solved out
    // without a solution (finished) or out of budget: (name, lb, ub, cols, coef, hi)
    mod.def(
        "alns_neighbourhoods",
        [](const fedmip::MipModel& P, arr<double> x, arr<double> inc, std::vector<std::vector<double>> pool, int count, bool finished) {
            fedmip::Alns A;
            for (const auto& s : pool) A.add_solution(s);
            py::list out;
            fedmip::Alns::Neighbourhood nb;
            for (int k = 0; k < count && A.next(P, vec(x), vec(inc), P.lb, P.ub, nb); ++k) {
                out.append(py::make_tuple(fedmip::Alns::name(nb.kind), nb.lb, nb.ub, nb.cols, nb.coef, nb.hi));
                A.report(nb.kind, 1.0, 1.0, 0.0, finished);
            }
            return out;
        },
        py::arg("model"), py::arg("x"), py::arg("inc"), py::arg("pool"), py::arg("count"), py::arg("finished"));
    mod.def("implied_integers", [](const fedmip::MipModel& P) { return out_bool(fedmip::implied_integers(P)); });

    py::class_<fedmip::LpRelaxation, LpPtr>(mod, "LpRelaxation")
        .def(py::init([](const fedmip::MipModel& P, py::dict options, bool network, py::dict net_options) {
                 fedmip::NetworkOptions no;
                 no.min_save_share = 0.0;   // the Python LP's blocks, as reformulate.py finds them
                 no.min_nnz = 0;
                 for (auto kv : net_options) {
                     const std::string k = kv.first.cast<std::string>();
                     if (k == "min_len") no.min_len = kv.second.cast<int>();
                     else if (k == "max_ratio") no.max_ratio = kv.second.cast<double>();
                     else if (k == "link_share") no.link_share = kv.second.cast<double>();
                     else if (k == "min_save_share") no.min_save_share = kv.second.cast<double>();
                     else if (k == "min_nnz") no.min_nnz = kv.second.cast<long long>();
                     else throw std::invalid_argument("unknown network option " + k);
                 }
                 return std::make_shared<fedmip::LpRelaxation>(P, lp_options_from(options), network, no);
             }),
             py::arg("model"), py::arg("options") = py::dict(), py::arg("network") = true,
             py::arg("network_options") = py::dict())
        .def_property_readonly("rows", &fedmip::LpRelaxation::rows)
        .def_property_readonly("cols", &fedmip::LpRelaxation::cols)
        .def_property_readonly("network", [](const fedmip::LpRelaxation& lp) { return lp.network() != nullptr; })
        .def("set_bounds",
             [](fedmip::LpRelaxation& lp, arr<double> lb, arr<double> ub) {
                 lp.set_bounds(sized_vec(lb, lp.n(), "lb"), sized_vec(ub, lp.n(), "ub"));
             })
        .def("solve",
             [](fedmip::LpRelaxation& lp, long long iteration_limit, double seconds) {
                 py::gil_scoped_release nogil;
                 const auto dl = fedmip::Clock::now() + std::chrono::duration_cast<fedmip::Clock::duration>(
                                                             std::chrono::duration<double>(std::min(seconds, 1e9)));
                 return lp.solve(iteration_limit, dl);
             },
             py::arg("iteration_limit") = 0, py::arg("seconds") = 1e9)
        .def_property_readonly("objective", &fedmip::LpRelaxation::objective)
        .def_property_readonly("iterations", &fedmip::LpRelaxation::iterations)
        .def("x", [](const fedmip::LpRelaxation& lp) {
            std::vector<double> x;
            lp.x(x);
            return out(x);
        })
        .def("add_rows",
             [](fedmip::LpRelaxation& lp, py::list rows) {
                 std::vector<fedmip::LpRow> v;
                 for (auto h : rows) {
                     py::tuple t = h.cast<py::tuple>();
                     fedmip::LpRow r;
                     r.cols = vec(t[0].cast<arr<int>>()), r.coef = vec(t[1].cast<arr<double>>());
                     r.lo = t[2].cast<double>(), r.hi = t[3].cast<double>();
                     if (t.size() > 4) r.rank = t[4].cast<int>();
                     for (int j : r.cols)
                         if (j < 0 || j >= lp.n()) throw std::out_of_range("column");
                     if (r.cols.size() != r.coef.size()) throw std::invalid_argument("row sizes");
                     v.push_back(std::move(r));
                 }
                 return lp.add_rows(v);
             })
        .def("remove_rows", [](fedmip::LpRelaxation& lp, std::vector<int> rows) { lp.remove_rows(std::move(rows)); })
        .def("slack_cut_rows", &fedmip::LpRelaxation::slack_cut_rows)
        .def("statuses", [](const fedmip::LpRelaxation& lp) { return out_bool(lp.solver().statuses()); })
        .def("gomory_cuts",
             [](fedmip::LpRelaxation& lp, const fedmip::MipModel& P, arr<int8_t> impint, py::dict params) {
                 if (P.n != lp.n() || P.m != lp.base_rows()) throw std::invalid_argument("model and LP differ");
                 std::vector<char> ii(impint.data(), impint.data() + impint.size());
                 if ((int)ii.size() != P.n) throw std::invalid_argument("impint size");
                 fedmip::GomorySeparator sep(P, options_from<fedmip::CutParams>(params, "cut parameter"), ii);
                 std::vector<double> x;
                 lp.x(x);
                 return cuts_full(sep.separate(lp, x));
             },
             py::arg("model"), py::arg("impint"), py::arg("params") = py::dict())
        .def("tableau_cuts",
             [](fedmip::LpRelaxation& lp, const fedmip::MipModel& P, arr<int8_t> impint, arr<double> lb, arr<double> ub) {
                 if (P.n != lp.n() || P.m != lp.base_rows()) throw std::invalid_argument("model and LP differ");
                 std::vector<char> ii(impint.data(), impint.data() + impint.size());
                 if ((int)ii.size() != P.n) throw std::invalid_argument("impint size");
                 auto l = sized_vec(lb, P.n, "lb"), u = sized_vec(ub, P.n, "ub");
                 std::vector<double> x;
                 lp.x(x);
                 return cuts_full(fedmip::tableau_cuts(P, lp, x, l.data(), u.data(), nullptr, ii, fedmip::Budget()));
             },
             py::arg("model"), py::arg("impint"), py::arg("lb"), py::arg("ub"));

    mod.def(
        "structured_cuts",
        [](const fedmip::MipModel& P, arr<double> x, bool flow, bool network, bool mixing) {
            auto xv = sized_vec(x, P.n, "x");
            fedmip::StructuredCuts sep(P, flow, network, mixing, {});
            return cuts_full(sep.separate(xv.data(), {}, {}));
        },
        py::arg("model"), py::arg("x"), py::arg("flow_cover") = true, py::arg("network") = true,
        py::arg("mixing") = true);
    mod.def(
        "cover_cuts",
        [](const fedmip::MipModel& P, arr<double> x, arr<double> lb, arr<double> ub, py::dict params, int max_rows) {
            auto xv = sized_vec(x, P.n, "x"), l = sized_vec(lb, P.n, "lb"), u = sized_vec(ub, P.n, "ub");
            return cuts_full(fedmip::cover_cuts(P, xv.data(), l.data(), u.data(),
                                                options_from<fedmip::CutParams>(params, "cut parameter"), max_rows));
        },
        py::arg("model"), py::arg("x"), py::arg("lb"), py::arg("ub"), py::arg("params") = py::dict(),
        py::arg("max_rows") = 2000);
    mod.def(
        "cmir_cuts",
        [](const fedmip::MipModel& P, arr<double> x, arr<double> lb, arr<double> ub, py::dict params,
           bool use_vb, int max_rows, int max_aggr, double seconds) {
            auto xv = sized_vec(x, P.n, "x"), l = sized_vec(lb, P.n, "lb"), u = sized_vec(ub, P.n, "ub");
            fedmip::VarBounds vb;
            if (use_vb) vb = fedmip::variable_bounds(P);
            const auto dl = fedmip::Clock::now() + std::chrono::duration_cast<fedmip::Clock::duration>(
                                                        std::chrono::duration<double>(std::min(seconds, 1e9)));
            const fedmip::CutParams par = options_from<fedmip::CutParams>(params, "cut parameter");
            std::vector<fedmip::Cut> cuts;
            {
                py::gil_scoped_release nogil;
                cuts = fedmip::cmir_cuts(P, xv.data(), l.data(), u.data(), par, use_vb ? &vb : nullptr,
                                         fedmip::CmirOptions{max_rows, max_aggr}, dl);
            }
            return cuts_full(cuts);
        },
        py::arg("model"), py::arg("x"), py::arg("lb"), py::arg("ub"), py::arg("params") = py::dict(),
        py::arg("variable_bounds") = true, py::arg("max_rows") = 300, py::arg("max_aggr") = 5,
        py::arg("seconds") = 1e9);
    mod.def(
        "path_cuts",
        [](const fedmip::MipModel& P, arr<double> x, arr<double> lb, arr<double> ub, bool use_vb, int max_path,
           int max_cuts, double seconds) {
            auto xv = sized_vec(x, P.n, "x"), l = sized_vec(lb, P.n, "lb"), u = sized_vec(ub, P.n, "ub");
            fedmip::VarBounds vb;
            if (use_vb) vb = fedmip::variable_bounds(P);
            const auto dl = fedmip::Clock::now() + std::chrono::duration_cast<fedmip::Clock::duration>(
                                                        std::chrono::duration<double>(std::min(seconds, 1e9)));
            std::vector<fedmip::Cut> cuts;
            {
                py::gil_scoped_release nogil;
                cuts = fedmip::path_cuts(P, xv.data(), l.data(), u.data(), use_vb ? &vb : nullptr,
                                         fedmip::PathCutOptions{max_path, max_cuts}, dl);
            }
            return cuts_full(cuts);
        },
        py::arg("model"), py::arg("x"), py::arg("lb"), py::arg("ub"), py::arg("variable_bounds") = true,
        py::arg("max_path") = 6, py::arg("max_cuts") = 400, py::arg("seconds") = 1e9,
        "cutgen.hpp: HiGHS-style path aggregation cuts (coef'x >= rhs)");
    mod.def(
        "select_cuts",
        [](py::list cuts, arr<double> x, int max_cuts, py::dict params) {
            std::vector<fedmip::Cut> v = cuts_in(cuts);
            fedmip::CutPool pool(options_from<fedmip::CutParams>(params, "cut parameter"));
            std::vector<double> xv = vec(x);
            for (const auto& c : v)
                for (int j : c.cols)
                    if (j < 0 || j >= (int)xv.size()) throw std::out_of_range("cut column");
            // the indices of the chosen cuts, in the order chosen
            std::vector<fedmip::Cut> chosen = pool.select(v, xv, max_cuts);
            py::list L;
            for (const auto& c : chosen)
                for (size_t k = 0; k < v.size(); ++k)
                    if (v[k].cols == c.cols && v[k].coef == c.coef && v[k].rhs == c.rhs) {
                        L.append(k);
                        break;
                    }
            return L;
        },
        py::arg("cuts"), py::arg("x"), py::arg("max_cuts"), py::arg("params") = py::dict());
    mod.def(
        "cliques",
        [](const fedmip::MipModel& P, arr<double> lb, arr<double> ub, long long probe_budget, int max_probes) {
            auto l = sized_vec(lb, P.n, "lb"), u = sized_vec(ub, P.n, "ub");
            fedmip::CliqueTable t(P.n);
            const int nr = fedmip::row_cliques(P, l.data(), u.data(), t);
            int np = 0;
            if (probe_budget > 0) {
                Propagator prop(P.m, P.n, P.rstart, P.col, P.val, P.row_lo, P.row_hi, P.integer);
                np = fedmip::probe_cliques(P, prop, l.data(), u.data(), t, probe_budget, max_probes,
                                           fedmip::Clock::time_point::max());
            }
            py::list L;
            for (int k = 0; k < t.size(); ++k) L.append(py::make_tuple(out_int(t.clique(k)), t.from_row(k)));
            return py::make_tuple(L, nr, np);
        },
        py::arg("model"), py::arg("lb"), py::arg("ub"), py::arg("probe_budget") = 0, py::arg("max_probes") = 2000,
        "the clique table: ([(literals, is_row)], row cliques, probing cliques)");
    mod.def(
        "clique_cuts",
        [](int n, py::list cliques, arr<double> x, arr<double> lb, arr<double> ub, py::dict params, int max_cuts) {
            fedmip::CliqueTable t(n);
            for (auto h : cliques) {
                py::tuple tp = h.cast<py::tuple>();
                std::vector<int> lits = vec(tp[0].cast<arr<int>>());
                for (int l : lits)
                    if (l < 0 || l >= 2 * n) throw std::out_of_range("literal");
                t.add(std::move(lits), tp[1].cast<bool>());
            }
            auto xv = sized_vec(x, n, "x"), l = sized_vec(lb, n, "lb"), u = sized_vec(ub, n, "ub");
            return cuts_full(fedmip::clique_cuts(t, xv.data(), l.data(), u.data(),
                                                 options_from<fedmip::CutParams>(params, "cut parameter"), max_cuts));
        },
        py::arg("n"), py::arg("cliques"), py::arg("x"), py::arg("lb"), py::arg("ub"), py::arg("params") = py::dict(),
        py::arg("max_cuts") = 200);
    mod.def(
        "odd_cycle_cuts",
        [](int n, py::list cliques, arr<double> x, arr<double> lb, arr<double> ub, py::dict params, int max_roots,
           int max_cuts) {
            fedmip::CliqueTable t(n);
            for (auto h : cliques) {
                py::tuple tp = h.cast<py::tuple>();
                std::vector<int> lits = vec(tp[0].cast<arr<int>>());
                for (int l : lits)
                    if (l < 0 || l >= 2 * n) throw std::out_of_range("literal");
                t.add(std::move(lits), tp[1].cast<bool>());
            }
            auto xv = sized_vec(x, n, "x"), l = sized_vec(lb, n, "lb"), u = sized_vec(ub, n, "ub");
            long long work = 0;
            return cuts_full(fedmip::odd_cycle_cuts(t, xv.data(), l.data(), u.data(),
                                                    options_from<fedmip::CutParams>(params, "cut parameter"), work,
                                                    20000000, 3000, max_roots, max_cuts));
        },
        py::arg("n"), py::arg("cliques"), py::arg("x"), py::arg("lb"), py::arg("ub"), py::arg("params") = py::dict(),
        py::arg("max_roots") = 300, py::arg("max_cuts") = 100,
        "odd-cycle cuts of the conflict graph the cliques give, at x");
}


fedmip::Clock::time_point deadline_in(double seconds) {
    return fedmip::Clock::now() + std::chrono::duration_cast<fedmip::Clock::duration>(
                                      std::chrono::duration<double>(std::min(std::max(seconds, 0.0), 1e9)));
}

void bind_heuristics(py::module_& mod) {
    py::class_<fedmip::ScheduleStructure>(mod, "ScheduleStructure")
        .def_property_readonly("kind",
                               [](const fedmip::ScheduleStructure& s) -> py::object {
                                   if (s.interval) return py::str("interval");
                                   if (s.flow) return py::str("flow");
                                   return py::none();
                               })
        .def_property_readonly("jobs", &fedmip::ScheduleStructure::jobs)
        .def("job_cols", [](const fedmip::ScheduleStructure& s) {
            py::list L;
            const auto& jc = s.interval ? s.interval->job_cols : s.flow->job_cols;
            for (const auto& c : jc) L.append(out_int(c));
            return L;
        })
        .def("start", [](const fedmip::ScheduleStructure& s) {
            std::vector<double> v;
            if (s.interval)
                for (int t : s.interval->start) v.push_back(t);
            return out(v);
        })
        .def("orders", [](const fedmip::ScheduleStructure& s, py::object x) {
            std::vector<double> xv;
            if (!x.is_none()) xv = vec(x.cast<arr<double>>());
            py::list L;
            for (const auto& o : fedmip::schedule_orders(s, xv.empty() ? nullptr : xv.data())) L.append(out_int(o));
            return L;
        }, py::arg("x") = py::none());
    mod.def(
        "detect_schedule",
        [](const fedmip::MipModel& P, std::vector<std::pair<int, int>> blocks) {
            for (auto [a, b] : blocks)
                if (a < 0 || b >= P.m || a > b) throw std::out_of_range("block");
            return fedmip::detect_schedule(P, blocks);
        },
        py::arg("model"), py::arg("blocks"), "interval structure over the blocks, else arc flow (kind None: neither)");
    mod.def(
        "best_schedule",
        [](const fedmip::MipModel& P, const fedmip::ScheduleStructure& S, py::list orders, double seconds,
           bool improve, int max_evals) -> py::object {
            if (!S) return py::make_tuple(py::none(), INFINITY);
            std::vector<std::vector<int>> os;
            for (auto h : orders) {
                std::vector<int> o = vec(h.cast<arr<int>>());
                if ((int)o.size() != S.jobs()) throw std::invalid_argument("an order must hold every job");
                std::vector<char> seen(S.jobs(), 0);
                for (int k : o) {
                    if (k < 0 || k >= S.jobs() || seen[k]) throw std::invalid_argument("an order must be a permutation");
                    seen[k] = 1;
                }
                os.push_back(std::move(o));
            }
            std::vector<double> x;
            double v;
            bool ok;
            {
                py::gil_scoped_release nogil;
                ok = fedmip::best_schedule(P, S, os, deadline_in(seconds), improve, max_evals, x, v);
            }
            if (!ok) return py::make_tuple(py::none(), INFINITY);
            return py::make_tuple(out(x), v);
        },
        py::arg("model"), py::arg("structure"), py::arg("orders"), py::arg("seconds"), py::arg("improve") = true,
        py::arg("max_evals") = 3000);
    mod.def(
        "fix_and_propagate",
        [](const fedmip::MipModel& P, fedmip::LpRelaxation& lp, arr<double> x, arr<double> lb, arr<double> ub,
           double seconds) -> py::object {
            if (lp.n() != P.n) throw std::invalid_argument("model and LP differ");
            auto xv = sized_vec(x, P.n, "x"), l = sized_vec(lb, P.n, "lb"), u = sized_vec(ub, P.n, "ub");
            Propagator prop(P.m, P.n, P.rstart, P.col, P.val, P.row_lo, P.row_hi, P.integer);
            std::vector<double> y;
            fedmip::FixPropStats st;
            bool ok;
            {
                py::gil_scoped_release nogil;
                ok = fedmip::fix_and_propagate(P, prop, lp, xv, l, u, deadline_in(seconds), y, &st);
            }
            return py::make_tuple(ok ? py::object(out(y)) : py::none(), st.backjumps);
        },
        py::arg("model"), py::arg("lp"), py::arg("x"), py::arg("lb"), py::arg("ub"), py::arg("seconds") = 1e9);
    mod.def(
        "guided_dive",
        [](const fedmip::MipModel& P, fedmip::LpRelaxation& lp, arr<double> lb, arr<double> ub, py::object inc,
           int max_depth, long long iteration_limit, bool round_up, double seconds) -> py::object {
            auto l = sized_vec(lb, P.n, "lb"), u = sized_vec(ub, P.n, "ub");
            std::vector<double> incumbent;
            if (!inc.is_none()) incumbent = sized_vec(inc.cast<arr<double>>(), P.n, "incumbent");
            Propagator prop(P.m, P.n, P.rstart, P.col, P.val, P.row_lo, P.row_hi, P.integer);
            prop.reset(l.data(), u.data());
            fedmip::DiveOptions o;
            o.max_depth = max_depth, o.iteration_limit = iteration_limit, o.round_binaries_up = round_up;
            std::vector<double> y;
            bool ok;
            {
                py::gil_scoped_release nogil;
                fedmip::sync_lp(prop, lp);
                ok = fedmip::guided_dive(P, prop, lp, incumbent, o, deadline_in(seconds), y);
            }
            return ok ? py::object(out(y)) : py::none();
        },
        py::arg("model"), py::arg("lp"), py::arg("lb"), py::arg("ub"), py::arg("incumbent") = py::none(),
        py::arg("max_depth") = 400, py::arg("iteration_limit") = 2000, py::arg("round_binaries_up") = true,
        py::arg("seconds") = 1e9);
    mod.def(
        "feasibility_pump",
        [](const fedmip::MipModel& P, fedmip::LpRelaxation& lp, arr<double> x, arr<double> lb, arr<double> ub,
           bool use_prop, double seconds, unsigned long long seed) -> py::object {
            auto xv = sized_vec(x, P.n, "x"), l = sized_vec(lb, P.n, "lb"), u = sized_vec(ub, P.n, "ub");
            Propagator prop(P.m, P.n, P.rstart, P.col, P.val, P.row_lo, P.row_hi, P.integer);
            fedmip::PumpOptions o;
            o.seed = seed;
            std::vector<double> y;
            bool ok;
            {
                py::gil_scoped_release nogil;
                ok = fedmip::feasibility_pump(P, lp, xv, l, u, deadline_in(seconds), use_prop ? &prop : nullptr, y, o);
            }
            return ok ? py::object(out(y)) : py::none();
        },
        py::arg("model"), py::arg("lp"), py::arg("x"), py::arg("lb"), py::arg("ub"), py::arg("propagate") = true,
        py::arg("seconds") = 1e9, py::arg("seed") = 0);
}


py::dict post_out(const fedmip::Postsolve& p) {
    py::dict d;
    d["n_original"] = p.n_original, d["kept_cols"] = out_int(p.kept_cols), d["kept_rows"] = out_int(p.kept_rows);
    d["fixed_value"] = out(p.fixed_value);
    py::list st;
    for (const auto& s : p.stack) st.append(py::make_tuple(s.j, out_int(s.cols), out(s.coef), s.cst, s.kind));
    d["stack"] = st;
    return d;
}

py::dict presolve_stats_out(const fedmip::PresolveStats& s) {
    py::dict d;
#define FEDMIP_OUT(f) d[#f] = s.f;
    FEDMIP_PRESOLVE_STAT_FIELDS(FEDMIP_OUT)
#undef FEDMIP_OUT
    d["seconds"] = s.seconds, d["status"] = s.status;
    py::list notes;
    for (const auto& n : s.notes) notes.append(n);
    d["notes"] = notes;
    return d;
}

void bind_presolve(py::module_& mod) {
    mod.def(
        "presolve",
        [](const fedmip::MipModel& P, py::dict options) {
            const fedmip::PresolveOptions o = options_from<fedmip::PresolveOptions>(options, "presolve option");
            fedmip::PresolveResult r;
            {
                py::gil_scoped_release nogil;
                r = fedmip::presolve(P, o);
            }
            py::object Q = py::none();
            if (r.stats.status == "reduced") Q = py::cast(std::move(r.reduced));
            return py::make_tuple(Q, post_out(r.post), presolve_stats_out(r.stats));
        },
        py::arg("model"), py::arg("options") = py::dict(),
        "presolve.hpp: (reduced Model or None, postsolve dict, stats dict)");
}


void bind_mps(py::module_& mod) {
    mod.def(
        "parse_mps",
        [](py::bytes text, const std::string& default_name) {
            char* buf;
            py::ssize_t len;
            if (PyBytes_AsStringAndSize(text.ptr(), &buf, &len) != 0) throw py::error_already_set();
            fedmip::MpsData d;
            {
                py::gil_scoped_release nogil;
                d = fedmip::parse_mps(std::string_view(buf, (size_t)len), default_name);
            }
            const std::string name = d.model.name;
            return py::make_tuple(py::cast(std::move(d.model)), d.col_names, d.row_names, name);
        },
        py::arg("text"), py::arg("default_name") = "", "mps.hpp: (Model, column names, row names, name)");
}


py::dict solve_stats_out(const fedmip::SolveStats& st) {
    py::dict d;
    for (const auto& [k, v] : st.ints) d[py::str(k)] = v;
    for (const auto& [k, v] : st.reals) d[py::str(k)] = v;
    for (const auto& [k, v] : st.strs) d[py::str(k)] = v;
    for (const char* k : {"root_bound", "root_bound_no_cuts"})
        if (!st.reals.count(k)) d[k] = py::none();
    py::dict t, pv, hs;
    for (const auto& [k, v] : st.time) t[py::str(k)] = v;
    for (const auto& [k, v] : st.pivots) pv[py::str(k)] = v;
    for (const auto& [k, v] : st.heuristic_solutions) hs[py::str(k)] = v;
    d["time"] = t, d["pivots"] = pv, d["heuristic_solutions"] = hs;
    if (!st.cliques.empty()) {
        py::dict c;
        for (const auto& [k, v] : st.cliques) c[py::str(k)] = v;
        d["cliques"] = c;
    }
    if (st.have_presolve) d["presolve"] = presolve_stats_out(st.presolve);
#ifdef FEDLP_PROFILE
    py::list events;
    for (const auto& e : st.events)
        events.append(py::make_tuple(e.seconds, e.nodes, e.objective, e.bound, e.open, e.source));
    d["profile_events"] = events;
    d["fedlp"] = st.fedlp;
#endif
    if (st.restart) d["restart"] = solve_stats_out(*st.restart);
    return d;
}

void bind_solver(py::module_& mod) {
    mod.def(
        "solve",
        [](const fedmip::MipModel& P, py::dict options, py::dict presolve_options, py::dict lp_options,
           py::dict network_options, const std::string& root_lp, py::object on_log, py::object user_heuristic) {
            fedmip::SolverOptions o = options_from<fedmip::SolverOptions>(options, "solver option");
            o.presolve_options = options_from<fedmip::PresolveOptions>(presolve_options, "presolve option");
            o.lp_options = lp_options_from(lp_options);
            for (auto kv : network_options) {
                const std::string k = kv.first.cast<std::string>();
                if (k == "min_len") o.network_options.min_len = kv.second.cast<int>();
                else if (k == "max_ratio") o.network_options.max_ratio = kv.second.cast<double>();
                else if (k == "link_share") o.network_options.link_share = kv.second.cast<double>();
                else if (k == "min_save_share") o.network_options.min_save_share = kv.second.cast<double>();
                else if (k == "min_nnz") o.network_options.min_nnz = kv.second.cast<long long>();
                else throw std::invalid_argument("unknown network option " + k);
            }
            if (root_lp != "auto" && root_lp != "dual" && root_lp != "primal")
                throw std::invalid_argument("root_lp must be auto, dual or primal");
            o.root_lp = root_lp;
            // Python callbacks: the GIL taken inside, an exception kept and
            // rethrown once the solve has unwound
            auto error = std::make_shared<std::exception_ptr>();
            fedmip::SolverCallbacks cb;
            if (!on_log.is_none())
                cb.log = [on_log, error](const std::string& line) {
                    py::gil_scoped_acquire g;
                    try {
                        on_log(line);
                    } catch (...) {
                        if (!*error) *error = std::current_exception();
                        throw;
                    }
                };
            if (!user_heuristic.is_none())
                cb.user_heuristic = [user_heuristic, error](const std::vector<double>& x, const std::vector<double>& lb,
                                                            const std::vector<double>& ub, std::vector<double>& y) {
                    py::gil_scoped_acquire g;
                    try {
                        py::object r = user_heuristic(out(x), out(lb), out(ub));
                        if (r.is_none()) return false;
                        y = vec(r.cast<arr<double>>());
                        return true;
                    } catch (...) {
                        if (!*error) *error = std::current_exception();
                        throw;
                    }
                };
            auto last = std::make_shared<fedmip::Clock::time_point>(fedmip::Clock::now());
            cb.poll = [error, last]() {
                const auto now = fedmip::Clock::now();
                if (std::chrono::duration<double>(now - *last).count() < 0.25) return;
                *last = now;
                py::gil_scoped_acquire g;
                if (PyErr_CheckSignals() != 0) {
                    if (!*error) *error = std::make_exception_ptr(py::error_already_set());
                    throw std::runtime_error("interrupted");
                }
            };
            fedmip::SolveResult r;
            try {
                py::gil_scoped_release nogil;
                fedmip::MipSolver S(P, std::move(o), std::move(cb));
                r = S.solve();
            } catch (...) {
                std::exception_ptr e = *error ? *error : std::current_exception();
                std::rethrow_exception(e);
            }
            py::dict d;
            d["status"] = r.status;
            d["objective"] = r.have_x ? py::object(py::float_(r.objective)) : py::none();
            d["x"] = r.have_x ? py::object(out(r.x)) : py::none();
            d["bound"] = r.bound, d["gap"] = r.gap, d["nodes"] = r.nodes, d["seconds"] = r.seconds;
            d["stats"] = solve_stats_out(r.stats);
            return d;
        },
        py::arg("model"), py::arg("options") = py::dict(), py::arg("presolve_options") = py::dict(),
        py::arg("lp_options") = py::dict(), py::arg("network_options") = py::dict(), py::arg("root_lp") = "auto",
        py::arg("on_log") = py::none(), py::arg("user_heuristic") = py::none(),
        "solver.hpp: the whole branch-and-cut solve; a dict (status, objective, bound, x, gap, nodes, seconds, stats)");
}

void bind_search(py::module_& mod) {
    py::class_<PySearch>(mod, "TreeSearch")
        .def(py::init(&make_search), py::arg("m"), py::arg("n"), py::arg("indptr"), py::arg("indices"),
             py::arg("data"), py::arg("row_lo"), py::arg("row_hi"), py::arg("lb"), py::arg("ub"), py::arg("c"),
             py::arg("integer"), py::arg("offset"), py::arg("maximize"), py::arg("propagator"),
             py::arg("lp_model"), py::arg("neg_id"), py::arg("options"), py::arg("lp_options"),
             "the tree search over the presolved problem; the propagator is copied, the LP rebuilt from "
             "_fedlp.Solver.export_model()")
        .def("set_root_domain",
             [](PySearch& ps, arr<double> lb, arr<double> ub) { ps.s->set_root_domain(vec(lb), vec(ub)); })
        .def("set_lp_state",
             [](PySearch& ps, arr<int8_t> rs, arr<int8_t> cs, py::object w) {
                 fedmip::LpState st;
                 st.status.assign(rs.data(), rs.data() + rs.size());
                 st.status.insert(st.status.end(), cs.data(), cs.data() + cs.size());
                 if (!w.is_none()) {
                     arr<double> wa = w.cast<arr<double>>();
                     if (wa.size() == (py::ssize_t)st.status.size())
                         for (size_t k = 0; k < st.status.size(); ++k)
                             if (st.status[k] == 0) st.weight.push_back((float)wa.data()[k]);
                 }
                 return ps.s->set_lp_state(st);
             },
             py::arg("row_status"), py::arg("col_status"), py::arg("weights"))
        .def("set_incumbent", [](PySearch& ps, arr<double> x, double obj) { ps.s->set_incumbent(vec(x), obj); })
        .def("set_cutoff", [](PySearch& ps, double v) { ps.s->set_cutoff(v); })
        .def("set_time_branching",
             [](PySearch& ps, arr<int> job_start, arr<int> job_cols, arr<double> start) {
                 fedmip::TimeBranching tb;
                 tb.job_start = vec(job_start), tb.job_cols = vec(job_cols), tb.start = vec(start);
                 ps.s->set_time_branching(std::move(tb));
             },
             py::arg("job_start"), py::arg("job_cols"), py::arg("start"),
             "start-time branching over these jobs (per job its columns, per column its start)")
        .def("set_root_duals",
             [](PySearch& ps, arr<double> d, double z, arr<double> lb, arr<double> ub, arr<int8_t> status,
                arr<int8_t> free, long long fixed_before_rc) {
                 fedmip::RootDuals rd;
                 rd.d = vec(d), rd.lb = vec(lb), rd.ub = vec(ub), rd.z = z;
                 rd.status.assign(status.data(), status.data() + status.size());
                 rd.free.assign(free.data(), free.data() + free.size());
                 const size_t n = ps.s->root_lb().size();
                 if (rd.d.size() != n || rd.lb.size() != n || rd.ub.size() != n || rd.status.size() != n ||
                     rd.free.size() != n)
                     throw std::invalid_argument("root duals of the wrong size");
                 ps.s->set_root_duals(std::move(rd), fixed_before_rc);
             })
        .def("try_solution",
             [](PySearch& ps, arr<double> x, const std::string& source) { return ps.s->try_solution(vec(x), source); },
             py::arg("x"), py::arg("source"))
        .def("run", &run_search, py::arg("root_bound"), py::arg("on_incumbent") = py::none(),
             py::arg("on_heuristic") = py::none(), py::arg("on_log") = py::none())
        .def("root_lb", [](const PySearch& ps) { return out(ps.s->root_lb()); })
        .def("root_ub", [](const PySearch& ps) { return out(ps.s->root_ub()); })
        .def("incumbent",
             [](const PySearch& ps) -> py::object {
                 if (ps.s->incumbent().empty()) return py::none();
                 return out(ps.s->incumbent());
             })
        .def_property_readonly("incumbent_value", [](const PySearch& ps) { return ps.s->incumbent_value(); })
        .def("stats", [](const PySearch& ps) { return search_stats(*ps.s); });
}

}  // namespace

PYBIND11_MODULE(_fedmip, mod) {
    // options.def's public entries (MipOptions fields): (name, kind, default)
    // in table order; kind "float", "int" or "bool"
    mod.def("option_table", []() {
        py::list out;
        auto kind = [](const char* t) {
            const std::string s(t);
            return s == "bool" ? "bool" : s == "double" ? "float" : "int";
        };
#define FEDMIP_OPTION(scope, T, name, def) \
    FEDMIP_IF_PUBLIC_##scope(out.append(py::make_tuple(#name, kind(#T), py::cast(static_cast<T>(def))));)
#include "options.def"
#undef FEDMIP_OPTION
        return out;
    });
    mod.def(
        "feasibility_jump",
        [](int m, int n, arr<int> indptr, arr<int> indices, arr<double> data, arr<double> row_lo, arr<double> row_hi,
           arr<double> lb, arr<double> ub, arr<int8_t> integer, arr<double> c, py::object x0, long long max_work,
           unsigned long long seed, double obj_weight) {
            if (indptr.size() != m + 1 || row_lo.size() != m || lb.size() != n || c.size() != n)
                throw std::invalid_argument("inconsistent sizes");
            std::vector<char> it(integer.data(), integer.data() + n);
            fedmip::FeasibilityJump fj(m, n, indptr.data(), indices.data(), data.data(), row_lo.data(),
                                       row_hi.data(), lb.data(), ub.data(), it.data(), c.data());
            std::vector<double> start;
            if (!x0.is_none()) {
                arr<double> a = x0.cast<arr<double>>();
                start.assign(a.data(), a.data() + a.size());
            }
            fedmip::FJResult r;
            {
                py::gil_scoped_release nogil;
                r = fj.run(start.empty() ? nullptr : start.data(), max_work, seed, obj_weight);
            }
            return py::make_tuple(r.found, r.found ? out(r.x) : py::array_t<double>(0), r.objective, r.steps, r.work);
        },
        py::arg("m"), py::arg("n"), py::arg("indptr"), py::arg("indices"), py::arg("data"), py::arg("row_lo"),
        py::arg("row_hi"), py::arg("lb"), py::arg("ub"), py::arg("integer"), py::arg("c"), py::arg("x0"),
        py::arg("max_work"), py::arg("seed") = 0, py::arg("obj_weight") = 0.0);
    mod.doc() = "fedhpc.mip's C++ core: domain propagation with a bound trail, Feasibility Jump, tree search";
    bind_search(mod);
    bind_cuts(mod);
    bind_components(mod);
    bind_heuristics(mod);
    bind_presolve(mod);
    bind_mps(mod);
    bind_solver(mod);
    py::class_<Propagator>(mod, "Propagator")
        .def(py::init([](int m, int n, arr<int> indptr, arr<int> indices, arr<double> data, arr<double> row_lo,
                         arr<double> row_hi, arr<int8_t> integer) {
                 if (indptr.size() != m + 1 || row_lo.size() != m || row_hi.size() != m || integer.size() != n)
                     throw std::invalid_argument("inconsistent sizes");
                 std::vector<char> it(integer.data(), integer.data() + n);
                 return new Propagator(m, n, vec(indptr), vec(indices), vec(data), vec(row_lo), vec(row_hi),
                                       std::move(it));
             }),
             py::arg("m"), py::arg("n"), py::arg("indptr"), py::arg("indices"), py::arg("data"), py::arg("row_lo"),
             py::arg("row_hi"), py::arg("integer"))
        .def_property(
            "int_tol", [](const Propagator& p) { return p.opt.int_tol; }, [](Propagator& p, double v) { p.opt.int_tol = v; })
        .def_property(
            "feas_tol", [](const Propagator& p) { return p.opt.feas_tol; },
            [](Propagator& p, double v) { p.opt.feas_tol = v; })
        .def_property(
            "min_rel_change", [](const Propagator& p) { return p.opt.min_rel_change; },
            [](Propagator& p, double v) { p.opt.min_rel_change = v; })
        .def_property(
            "max_abs_bound", [](const Propagator& p) { return p.opt.max_abs_bound; },
            [](Propagator& p, double v) { p.opt.max_abs_bound = v; })
        .def_property(
            "max_work", [](const Propagator& p) { return p.opt.max_work; },
            [](Propagator& p, long long v) { p.opt.max_work = v; })
        // stateless: (feasible, lb, ub, tightened, rounds, infeasible_row)
        .def("propagate",
             [](Propagator& p, arr<double> lb, arr<double> ub, int max_rounds, py::object rows) {
                 check(p, lb, ub);
                 p.reset(lb.data(), ub.data());
                 bool ok;
                 if (rows.is_none()) {
                     ok = p.propagate_all(max_rounds);
                 } else {
                     arr<int> r = rows.cast<arr<int>>();
                     ok = p.propagate_all(max_rounds, r.data(), (int)r.size());
                 }
                 return py::make_tuple(ok, out(p.lb()), out(p.ub()), p.tightened(), p.rounds(), p.infeasible_row());
             },
             py::arg("lb"), py::arg("ub"), py::arg("max_rounds") = 20, py::arg("rows") = py::none())
        // stateful domain with a trail
        .def("reset", [](Propagator& p, arr<double> lb, arr<double> ub) {
            check(p, lb, ub);
            p.reset(lb.data(), ub.data());
        })
        .def("propagate_domain", [](Propagator& p, int max_rounds) { return p.propagate_all(max_rounds); },
             py::arg("max_rounds") = 20)
        .def("level", &Propagator::level)
        .def("undo", &Propagator::undo, py::arg("level"))
        .def("change",
             [](Propagator& p, arr<int> cols, arr<double> nl, arr<double> nu, int max_rounds) {
                 if (nl.size() != cols.size() || nu.size() != cols.size()) throw std::invalid_argument("sizes");
                 for (ssize_t t = 0; t < cols.size(); ++t)
                     if (cols.data()[t] < 0 || cols.data()[t] >= p.cols()) throw std::out_of_range("column");
                 return p.change(cols.data(), nl.data(), nu.data(), (int)cols.size(), max_rounds);
             },
             py::arg("cols"), py::arg("lb"), py::arg("ub"), py::arg("max_rounds") = 20)
        .def("changed_since",
             [](Propagator& p, size_t level) {
                 std::vector<int> js = p.changed_since(level);
                 py::array_t<int> j(js.size());
                 py::array_t<double> l(js.size()), u(js.size());
                 for (size_t t = 0; t < js.size(); ++t)
                     j.mutable_data()[t] = js[t], l.mutable_data()[t] = p.lb()[js[t]], u.mutable_data()[t] = p.ub()[js[t]];
                 return py::make_tuple(j, l, u);
             },
             py::arg("level"))
        .def("lb", [](const Propagator& p) { return out(p.lb()); })
        .def("ub", [](const Propagator& p) { return out(p.ub()); })
        .def("bound", [](const Propagator& p, int j) { return py::make_tuple(p.lb()[j], p.ub()[j]); })
        .def("activity_bounds",
             [](const Propagator& p) {
                 std::vector<double> mn(p.rows()), mx(p.rows());
                 p.activity_bounds(mn.data(), mx.data());
                 return py::make_tuple(out(mn), out(mx));
             })
        .def_property_readonly("infeasible_row", &Propagator::infeasible_row)
        .def_property_readonly("tightened", &Propagator::tightened)
        .def_property_readonly("work", &Propagator::work);
}
