// MPS reader (fixed and free format), the C++ side of fedhpc.mip.mps (the
// reference; its notes give the conventions: RANGES as CPLEX, Gurobi and
// HiGHS read them, integer columns without bounds [0, inf), UP < 0 on a
// zero lower bound making it -inf, bound types UP LO FX FR MI PL BV LI UI,
// semi-continuous columns rejected). Parses a text buffer (decompression is
// the caller's); fields are whitespace separated.
#pragma once

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <cstdio>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "model.hpp"

namespace fedmip {

struct MpsData {
    MipModel model;
    std::vector<std::string> col_names, row_names;
};

namespace mps_detail {

inline std::string upper(std::string_view s) {
    std::string u(s);
    for (char& ch : u) ch = (char)std::toupper((unsigned char)ch);
    return u;
}

inline std::string_view strip_quotes(std::string_view s) {
    while (!s.empty() && s.front() == '\'') s.remove_prefix(1);
    while (!s.empty() && s.back() == '\'') s.remove_suffix(1);
    return s;
}

inline double number(std::string_view s) {
    std::string t(s);
    char* end = nullptr;
    const double v = std::strtod(t.c_str(), &end);
    if (end == t.c_str() || *end != '\0') throw std::invalid_argument("could not convert string to float: '" + t + "'");
    return v;
}

}  // namespace mps_detail

inline MpsData parse_mps(std::string_view text, const std::string& default_name = "") {
    using namespace mps_detail;
    MpsData out;
    MipModel& P = out.model;
    P.name = default_name;
    bool maximize = false;
    enum Section { NONE, OBJSENSE, ROWS, COLUMNS, RHS, RANGES, BOUNDS } section = NONE;
    std::string obj_row;
    bool have_obj = false;
    std::unordered_map<std::string, int> row_index, col_index;
    std::unordered_map<std::string, char> drop_rows;
    std::vector<char> row_sense, is_int;
    std::vector<double> obj, rhs, ranges;
    std::vector<char> has_range;
    std::vector<int> ri, ci;
    std::vector<double> vals;
    double obj_rhs = 0.0;
    struct Bound {
        std::string kind;
        int j;
        double v;
    };
    std::vector<Bound> bounds;
    bool integer_block = false;
    std::vector<std::string_view> tok;
    auto col = [&](std::string_view name) {
        std::string key(name);
        auto it = col_index.find(key);
        if (it != col_index.end()) return it->second;
        const int j = (int)out.col_names.size();
        col_index.emplace(key, j);
        out.col_names.push_back(std::move(key));
        is_int.push_back(integer_block);
        obj.push_back(0.0);
        return j;
    };
    auto row_of = [&](std::string_view name, const char* what) {
        auto it = row_index.find(std::string(name));
        if (it == row_index.end()) throw std::invalid_argument(std::string(what) + " names unknown row " + std::string(name));
        return it->second;
    };
    size_t pos = 0;
    while (pos < text.size()) {
        size_t eol = text.find('\n', pos);
        if (eol == std::string_view::npos) eol = text.size();
        std::string_view line = text.substr(pos, eol - pos);
        pos = eol + 1;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        tok.clear();
        for (size_t i = 0; i < line.size();) {
            while (i < line.size() && std::isspace((unsigned char)line[i])) ++i;
            size_t k = i;
            while (k < line.size() && !std::isspace((unsigned char)line[k])) ++k;
            if (k > i) tok.push_back(line.substr(i, k - i));
            i = k;
        }
        if (tok.empty() || line[0] == '*') continue;   // a comment has '*' in column 1 (names may start with one)
        if (!std::isspace((unsigned char)line[0])) {   // a section header
            const std::string head = upper(tok[0]);
            if (head == "NAME") {
                if (tok.size() > 1) P.name = std::string(tok[1]);
                section = NONE;
            } else if (head == "OBJSENSE" || head == "OBJSENCE") {
                section = OBJSENSE;
                if (tok.size() > 1) {
                    const std::string v = upper(tok[1]);
                    maximize = v == "MAX" || v == "MAXIMIZE";
                }
            } else if (head == "ROWS") section = ROWS;
            else if (head == "COLUMNS") section = COLUMNS;
            else if (head == "RHS") section = RHS;
            else if (head == "RANGES") section = RANGES;
            else if (head == "BOUNDS") section = BOUNDS;
            else if (head == "ENDATA") break;
            else if (section == OBJSENSE && (head == "MAX" || head == "MAXIMIZE" || head == "MIN" || head == "MINIMIZE"))
                maximize = head.rfind("MAX", 0) == 0;
            else throw std::invalid_argument("unknown MPS section '" + head + "'");
            continue;
        }
        switch (section) {
        case OBJSENSE: {
            const std::string v = upper(tok[0]);
            maximize = v == "MAX" || v == "MAXIMIZE";
            break;
        }
        case ROWS: {
            if (tok.size() < 2) throw std::invalid_argument("bad ROWS line");
            const std::string kind = upper(tok[0]);
            std::string rname(tok[1]);
            if (kind == "N") {
                if (!have_obj) obj_row = rname, have_obj = true;
                else drop_rows.emplace(rname, 1);
                break;
            }
            if (kind != "L" && kind != "G" && kind != "E") throw std::invalid_argument("unknown row type '" + kind + "'");
            row_index.emplace(rname, (int)out.row_names.size());
            out.row_names.push_back(std::move(rname));
            row_sense.push_back(kind[0]);
            break;
        }
        case COLUMNS: {
            if (tok.size() >= 3 && upper(strip_quotes(tok[1])) == "MARKER") {
                const std::string mk = upper(strip_quotes(tok[2]));
                if (mk == "INTORG") integer_block = true;
                else if (mk == "INTEND") integer_block = false;
                break;
            }
            const int j = col(tok[0]);
            for (size_t k = 1; k + 1 < tok.size(); k += 2) {
                const std::string_view rname = tok[k];
                const double v = number(tok[k + 1]);
                if (have_obj && rname == obj_row) obj[j] += v;
                else if (drop_rows.count(std::string(rname))) continue;
                else ri.push_back(row_of(rname, ("column " + std::string(tok[0])).c_str())), ci.push_back(j), vals.push_back(v);
            }
            break;
        }
        case RHS:
        case RANGES: {
            const size_t start = tok.size() % 2 == 1 ? 1 : 0;   // the set name is optional
            for (size_t k = start; k + 1 < tok.size(); k += 2) {
                const std::string_view rname = tok[k];
                const double v = number(tok[k + 1]);
                const bool is_obj = have_obj && rname == obj_row;
                if (section == RHS && is_obj) {
                    obj_rhs = v;
                    continue;
                }
                if (is_obj || drop_rows.count(std::string(rname))) continue;
                const int r = row_of(rname, section == RHS ? "RHS" : "RANGES");
                if (section == RHS) {
                    if ((int)rhs.size() < (int)out.row_names.size()) rhs.resize(out.row_names.size(), 0.0);
                    rhs[r] = v;
                } else {
                    if ((int)ranges.size() < (int)out.row_names.size())
                        ranges.resize(out.row_names.size(), 0.0), has_range.resize(out.row_names.size(), 0);
                    ranges[r] = v, has_range[r] = 1;
                }
            }
            break;
        }
        case BOUNDS: {
            const std::string kind = upper(tok[0]);
            std::string_view cname;
            double v = 0.0;
            if (kind == "FR" || kind == "MI" || kind == "PL" || kind == "BV") {
                if (tok.size() < 2) throw std::invalid_argument("bad bound line");
                cname = tok.size() >= 3 ? tok[2] : tok[1];
                if (kind == "BV" && tok.size() >= 4) v = number(tok[3]);
            } else if (tok.size() == 4) {
                cname = tok[2], v = number(tok[3]);
            } else if (tok.size() == 3) {
                cname = tok[1], v = number(tok[2]);
            } else {
                throw std::invalid_argument("bad bound line: '" + std::string(line) + "'");
            }
            if (kind == "SC") throw std::invalid_argument("semi-continuous columns are not supported");
            auto it = col_index.find(std::string(cname));
            if (it == col_index.end()) throw std::invalid_argument("bound on unknown column " + std::string(cname));
            bounds.push_back({kind, it->second, v});
            break;
        }
        case NONE:
            throw std::invalid_argument("data line outside a section: '" + std::string(line) + "'");
        }
    }
    const int m = (int)out.row_names.size(), n = (int)out.col_names.size();
    rhs.resize(m, 0.0), ranges.resize(m, 0.0), has_range.resize(m, 0);
    P.m = m, P.n = n;
    // A by rows, duplicates summed, zeros dropped (scipy's canonical CSR)
    {
        std::vector<int> cnt(m + 1, 0);
        for (int r : ri) ++cnt[r + 1];
        for (int i = 0; i < m; ++i) cnt[i + 1] += cnt[i];
        P.rstart = cnt;
        P.col.resize(ri.size()), P.val.resize(ri.size());
        std::vector<int> fill(cnt.begin(), cnt.end() - 1);
        for (size_t t = 0; t < ri.size(); ++t) {
            const int k = fill[ri[t]]++;
            P.col[k] = ci[t], P.val[k] = vals[t];
        }
        P.canonicalize();
    }
    P.row_lo.assign(m, -INFINITY), P.row_hi.assign(m, INFINITY);
    for (int r = 0; r < m; ++r) {
        const double b = rhs[r];
        const char s = row_sense[r];
        if (s == 'E') P.row_lo[r] = P.row_hi[r] = b;
        else if (s == 'L') P.row_hi[r] = b;
        else P.row_lo[r] = b;
        if (has_range[r]) {
            const double R = ranges[r];
            if (s == 'L') P.row_lo[r] = b - std::fabs(R);
            else if (s == 'G') P.row_hi[r] = b + std::fabs(R);
            else if (R > 0) P.row_hi[r] = b + R;
            else P.row_lo[r] = b + R;
        }
    }
    P.integer = is_int;
    P.lb.assign(n, 0.0), P.ub.assign(n, INFINITY);
    for (const Bound& bd : bounds) {
        const int j = bd.j;
        const double v = bd.v;
        const std::string& k = bd.kind;
        if (k == "UP") {
            P.ub[j] = v;
            if (v < 0 && P.lb[j] == 0) P.lb[j] = -INFINITY;
        } else if (k == "LO") P.lb[j] = v;
        else if (k == "FX") P.lb[j] = P.ub[j] = v;
        else if (k == "FR") P.lb[j] = -INFINITY, P.ub[j] = INFINITY;
        else if (k == "MI") P.lb[j] = -INFINITY;
        else if (k == "PL") P.ub[j] = INFINITY;
        else if (k == "BV") P.lb[j] = 0.0, P.ub[j] = 1.0, P.integer[j] = 1;
        else if (k == "LI") P.lb[j] = v, P.integer[j] = 1;
        else if (k == "UI") {
            P.ub[j] = v, P.integer[j] = 1;
            if (v < 0 && P.lb[j] == 0) P.lb[j] = -INFINITY;
        } else throw std::invalid_argument("unknown bound type '" + k + "'");
    }
    P.c = obj;
    P.offset = -obj_rhs;
    if (maximize) {
        for (double& v : P.c) v = -v;
        P.offset = -P.offset;
    }
    P.maximize = maximize;
    P.finish();
    return out;
}

// a free-format MPS of P (minimised; debugging: FEDMIP_DUMP_PRESOLVED)
inline void write_mps(const MipModel& P, const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return;
    std::fprintf(f, "NAME %s\nROWS\n N obj\n", P.name.empty() ? "model" : P.name.c_str());
    for (int i = 0; i < P.m; ++i) {
        const bool lo = std::isfinite(P.row_lo[i]), hi = std::isfinite(P.row_hi[i]);
        std::fprintf(f, " %c r%d\n", lo && hi && P.row_lo[i] == P.row_hi[i] ? 'E' : hi ? 'L' : lo ? 'G' : 'N', i);
    }
    std::fprintf(f, "COLUMNS\n");
    const Csc& C = P.csc();
    bool in_int = false;
    for (int j = 0; j < P.n; ++j) {
        if ((bool)P.integer[j] != in_int) {
            std::fprintf(f, " M%d 'MARKER' '%s'\n", j, P.integer[j] ? "INTORG" : "INTEND");
            in_int = P.integer[j];
        }
        if (P.c[j] != 0.0) std::fprintf(f, " c%d obj %.17g\n", j, P.c[j]);
        for (int e = C.start[j]; e < C.start[j + 1]; ++e) std::fprintf(f, " c%d r%d %.17g\n", j, C.row[e], C.val[e]);
        if (P.c[j] == 0.0 && C.start[j] == C.start[j + 1]) std::fprintf(f, " c%d obj 0\n", j);
    }
    if (in_int) std::fprintf(f, " Mend 'MARKER' 'INTEND'\n");
    std::fprintf(f, "RHS\n");
    if (P.offset != 0.0) std::fprintf(f, " rhs obj %.17g\n", -P.offset);
    for (int i = 0; i < P.m; ++i) {
        const bool lo = std::isfinite(P.row_lo[i]), hi = std::isfinite(P.row_hi[i]);
        if (hi) std::fprintf(f, " rhs r%d %.17g\n", i, P.row_hi[i]);
        else if (lo) std::fprintf(f, " rhs r%d %.17g\n", i, P.row_lo[i]);
    }
    std::fprintf(f, "RANGES\n");
    for (int i = 0; i < P.m; ++i)
        if (std::isfinite(P.row_lo[i]) && std::isfinite(P.row_hi[i]) && P.row_lo[i] != P.row_hi[i])
            std::fprintf(f, " rng r%d %.17g\n", i, P.row_hi[i] - P.row_lo[i]);
    std::fprintf(f, "BOUNDS\n");
    for (int j = 0; j < P.n; ++j) {
        const double l = P.lb[j], u = P.ub[j];
        if (l == u) {
            std::fprintf(f, " FX bnd c%d %.17g\n", j, l);
            continue;
        }
        if (!std::isfinite(l)) std::fprintf(f, " MI bnd c%d\n", j);
        else if (l != 0.0) std::fprintf(f, " LO bnd c%d %.17g\n", j, l);
        if (std::isfinite(u)) std::fprintf(f, " UP bnd c%d %.17g\n", j, u);
        else if (P.integer[j]) std::fprintf(f, " PL bnd c%d\n", j);
    }
    std::fprintf(f, "ENDATA\n");
    std::fclose(f);
}

}  // namespace fedmip
