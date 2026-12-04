// Feasibility Jump (Luteberget & Sartor, "Feasibility Jump: an LP-free
// Lagrangian MIP heuristic", 2023), ported from HiGHS's copy
// (highs/mip/feasibilityjump.hh, MIT licence; the reference code is MIT too):
// weighted violation scores kept incrementally per variable, the jump value
// minimising each variable's piecewise-linear violation, a "good variables"
// set sampled 25 at a time, and constraint weights bumped at local minima.
// Changes: no logging, a deadline check with the effort callback, the
// problem read from CSR rows.
#pragma once

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "work.hpp"

namespace fedmip {
namespace fjump {

enum RowType { Equal, Lte, Gte };
enum VarType { Continuous, Integer };

inline bool eq(double a, double b, double tol) { return std::fabs(a - b) < tol; }

struct IdxCoeff {
    uint32_t idx;
    double coeff;
    IdxCoeff(uint32_t i, double c) : idx(i), coeff(c) {}
};

struct Var {
    VarType vartype;
    double lb, ub, objectiveCoeff;
    std::vector<IdxCoeff> coeffs;
};

struct Constraint {
    RowType sense;
    double rhs;
    std::vector<IdxCoeff> coeffs;
    double weight;
    double incumbentLhs;
    int32_t violatedIdx;
    double score(double lhs) const {
        if (sense == Equal) return -std::fabs(lhs - rhs);
        if (sense == Lte) return -std::max(0., lhs - rhs);
        return -std::max(0., rhs - lhs);
    }
};

struct Move {
    double value;
    double score;
    static Move undef() { return {NAN, -std::numeric_limits<double>::infinity()}; }
};

struct LhsModification {
    uint32_t varIdx, constraintIdx;
    double coeff, oldLhs, newLhs;
};

class Problem {
   public:
    const double equalityTolerance, violationTolerance;
    std::vector<Var> vars;
    std::vector<Constraint> constraints;
    std::vector<double> incumbentAssignment;
    std::vector<uint32_t> violatedConstraints;
    size_t nNonzeros = 0;
    double incumbentObjective = NAN;

    Problem(double et, double vt) : equalityTolerance(et), violationTolerance(vt) {}

    int addVar(VarType t, double lb, double ub, double c) {
        Var v;
        v.vartype = t, v.lb = lb, v.ub = ub, v.objectiveCoeff = c;
        vars.push_back(std::move(v));
        incumbentAssignment.push_back(lb);
        return (int)vars.size() - 1;
    }

    // false: a row without columns that is violated
    bool addConstraint(RowType sense, double rhs, int n, const int* idx, const double* val) {
        std::vector<IdxCoeff> coeffs;
        coeffs.reserve(n);
        for (int i = 0; i < n; ++i)
            if (val[i] != 0.0) coeffs.emplace_back((uint32_t)idx[i], val[i]);
        if (coeffs.empty()) {
            if (sense == Lte) return 0 <= rhs + equalityTolerance;
            if (sense == Gte) return equalityTolerance >= rhs;
            return eq(0, rhs, equalityTolerance);
        }
        const uint32_t ci = (uint32_t)constraints.size();
        for (auto& c : coeffs) vars[c.idx].coeffs.emplace_back(ci, c.coeff);
        nNonzeros += coeffs.size();
        Constraint k;
        k.sense = sense, k.rhs = rhs, k.coeffs = std::move(coeffs), k.weight = 1.0, k.incumbentLhs = NAN,
        k.violatedIdx = -1;
        constraints.push_back(std::move(k));
        return true;
    }

    void resetIncumbent(const double* x0) {
        if (x0)
            for (size_t i = 0; i < vars.size(); ++i) incumbentAssignment[i] = x0[i];
        incumbentObjective = 0;
        for (size_t i = 0; i < vars.size(); ++i) incumbentObjective += vars[i].objectiveCoeff * incumbentAssignment[i];
        violatedConstraints.clear();
        for (size_t ci = 0; ci < constraints.size(); ++ci) {
            Constraint& c = constraints[ci];
            c.incumbentLhs = 0.0;
            for (auto& vc : c.coeffs) c.incumbentLhs += vc.coeff * incumbentAssignment[vc.idx];
            if (c.score(c.incumbentLhs) < -violationTolerance) {
                c.violatedIdx = (int32_t)violatedConstraints.size();
                violatedConstraints.push_back((uint32_t)ci);
            } else
                c.violatedIdx = -1;
        }
    }

    template <typename F>
    size_t setValue(uint32_t varIdx, double newValue, F f) {
        size_t dt = 0;
        const double oldValue = incumbentAssignment[varIdx];
        const double delta = newValue - oldValue;
        incumbentAssignment[varIdx] = newValue;
        incumbentObjective += vars[varIdx].objectiveCoeff * delta;
        for (auto& cc : vars[varIdx].coeffs) {
            Constraint& c = constraints[cc.idx];
            const double oldLhs = c.incumbentLhs;
            const double newLhs = oldLhs + cc.coeff * delta;
            c.incumbentLhs = newLhs;
            const double newCost = c.score(newLhs);
            if (newCost < -violationTolerance && c.violatedIdx == -1) {
                c.violatedIdx = (int32_t)violatedConstraints.size();
                violatedConstraints.push_back(cc.idx);
            }
            if (newCost >= -violationTolerance && c.violatedIdx != -1) {
                const size_t last = violatedConstraints.size() - 1;
                const uint32_t lastC = violatedConstraints[last];
                const int32_t here = c.violatedIdx;
                std::swap(violatedConstraints[here], violatedConstraints[last]);
                constraints[lastC].violatedIdx = here;
                c.violatedIdx = -1;
                violatedConstraints.pop_back();
            }
            dt += c.coeffs.size();
            for (auto& vc : c.coeffs)
                if (vc.idx != varIdx) f(LhsModification{vc.idx, cc.idx, vc.coeff, oldLhs, newLhs});
        }
        return dt;
    }
};

inline void modifyMove(const LhsModification& mod, Problem& p, Move& move) {
    const Constraint& c = p.constraints[mod.constraintIdx];
    const double inc = p.incumbentAssignment[mod.varIdx];
    const double oldM = mod.oldLhs + mod.coeff * (move.value - inc);
    const double oldTerm = c.weight * (c.score(oldM) - c.score(mod.oldLhs));
    const double newM = mod.newLhs + mod.coeff * (move.value - inc);
    const double newTerm = c.weight * (c.score(newM) - c.score(mod.newLhs));
    move.score += newTerm - oldTerm;
}

class JumpMove {
    const double equalityTolerance;
    std::vector<std::pair<double, double>> buf;

   public:
    std::vector<Move> moves;
    explicit JumpMove(double et) : equalityTolerance(et) {}
    void init(const Problem& p) { moves.assign(p.vars.size(), Move::undef()); }

    void updateValue(const Problem& p, uint32_t varIdx) {
        buf.clear();
        const double inc = p.incumbentAssignment[varIdx];
        const double lower = p.vars[varIdx].lb, upper = p.vars[varIdx].ub;
        double currentValue = lower;   // can be -inf
        double currentSlope = 0.0;
        const double inf = std::numeric_limits<double>::infinity();
        for (auto& cell : p.vars[varIdx].coeffs) {
            const Constraint& c = p.constraints[cell.idx];
            std::pair<double, double> bounds[2];
            int nb = 0;
            if (c.sense == Lte) bounds[nb++] = {-inf, c.rhs};
            else if (c.sense == Gte) bounds[nb++] = {c.rhs, inf};
            else bounds[nb++] = {-inf, c.rhs}, bounds[nb++] = {c.rhs, inf};
            for (int b = 0; b < nb; ++b) {
                const double resid = c.incumbentLhs - cell.coeff * inc;
                double lo, hi;
                if (cell.coeff < 0.) lo = bounds[b].second, hi = bounds[b].first;
                else lo = bounds[b].first, hi = bounds[b].second;
                std::pair<double, double> r = {(1.0 / cell.coeff) * (lo - resid), (1.0 / cell.coeff) * (hi - resid)};
                if (p.vars[varIdx].vartype == Integer)
                    r = {std::ceil(r.first - equalityTolerance), std::floor(r.second + equalityTolerance)};
                if (r.first > currentValue) {
                    currentSlope -= c.weight;
                    if (r.first < upper) buf.emplace_back(r.first, c.weight);
                }
                if (r.second <= currentValue) currentSlope += c.weight;
                else if (r.second < upper) buf.emplace_back(r.second, c.weight);
            }
        }
        if (std::isfinite(lower)) buf.emplace_back(lower, 0);
        if (std::isfinite(upper)) buf.emplace_back(upper, 0);
        std::sort(buf.begin(), buf.end());
        double currentScore = 0.0;
        currentValue = buf.empty() ? inc : buf[0].first;
        double bestScore = currentScore, bestValue = currentValue;
        for (auto& item : buf) {
            currentScore += (item.first - currentValue) * currentSlope;
            currentSlope += item.second;
            currentValue = item.first;
            if (eq(bestValue, inc, equalityTolerance) ||
                (!eq(currentValue, inc, equalityTolerance) && currentScore < bestScore))
                bestScore = currentScore, bestValue = currentValue;
            if (!eq(bestValue, inc, equalityTolerance) && currentSlope >= 0.) break;
        }
        moves[varIdx].value = bestValue;
    }
};

struct Status {
    size_t totalEffort, effortSinceLastImprovement;
    const double* solution;   // non-null: a new feasible point
    double objective;
};

class Solver {
    Problem problem;
    JumpMove jumpMove;
    std::vector<uint32_t> goodVarsSet;
    std::vector<int32_t> goodVarsSetIdx;
    std::mt19937 rng;
    double bestObjective = std::numeric_limits<double>::infinity();
    double objectiveWeight = 0.0;
    size_t bestViolationScore = SIZE_MAX;
    size_t effortAtLastCallback = 0, effortAtLastImprovement = 0, totalEffort = 0;
    double weightUpdateDecay = 1.0, weightUpdateIncrement = 1.0;
    static constexpr double randomVarProbability = 0.001, randomCellProbability = 0.01;
    static constexpr size_t maxMovesToEvaluate = 25;
    static constexpr double kMinRelativeObjectiveImprovement = 1e-4;

   public:
    Solver(int seed, double et, double vt) : problem(et, vt), jumpMove(et), rng((unsigned)seed) {}

    int addVar(VarType t, double lb, double ub, double c) {
        goodVarsSetIdx.push_back(-1);
        return problem.addVar(t, lb, ub, c);
    }
    bool addConstraint(RowType s, double rhs, int n, const int* idx, const double* val) {
        return problem.addConstraint(s, rhs, n, idx, val);
    }

    // callback(Status) -> true to stop
    template <typename CB>
    void solve(const double* x0, CB callback) {
        init(x0);
        for (int step = 0; step < INT_MAX; ++step) {
            if (user_terminate(callback, nullptr)) break;
            if (problem.violatedConstraints.size() < bestViolationScore) {
                effortAtLastImprovement = totalEffort;
                bestViolationScore = problem.violatedConstraints.size();
            }
            if (problem.violatedConstraints.empty() && problem.incumbentObjective < bestObjective) {
                const double rel = (bestObjective - problem.incumbentObjective) /
                                   std::max(1.0, std::fabs(problem.incumbentObjective));
                if (rel > kMinRelativeObjectiveImprovement) {
                    effortAtLastImprovement = totalEffort;
                    bestObjective = problem.incumbentObjective;
                    if (user_terminate(callback, problem.incumbentAssignment.data())) break;
                }
            }
            if (problem.vars.empty()) break;
            const uint32_t var = selectVariable();
            if (var == UINT_MAX) break;
            doVariableMove(var);
        }
    }

   private:
    void init(const double* x0) {
        problem.resetIncumbent(x0);
        jumpMove.init(problem);
        totalEffort += problem.nNonzeros;
        goodVarsSet.clear();
        for (size_t i = 0; i < problem.vars.size(); ++i) resetMoves((uint32_t)i);
    }

    uint32_t selectVariable() {
        if (!goodVarsSet.empty()) {
            if (std::uniform_real_distribution<double>(0., 1.)(rng) < randomVarProbability)
                return goodVarsSet[rng() % goodVarsSet.size()];
            const size_t k = std::min(maxMovesToEvaluate, goodVarsSet.size());
            totalEffort += k;
            double bestScore = -std::numeric_limits<double>::infinity();
            uint32_t bestVar = UINT_MAX;
            for (size_t i = 0; i < k; ++i) {
                const uint32_t v = goodVarsSet[rng() % goodVarsSet.size()];
                const double s = jumpMove.moves[v].score;
                if (s > bestScore) bestScore = s, bestVar = v;
            }
            return bestVar;
        }
        updateWeights();
        if (!problem.violatedConstraints.empty()) {
            const uint32_t ci = problem.violatedConstraints[rng() % problem.violatedConstraints.size()];
            const Constraint& c = problem.constraints[ci];
            if (std::uniform_real_distribution<double>(0., 1.)(rng) < randomCellProbability)
                return c.coeffs[rng() % c.coeffs.size()].idx;
            double bestScore = -std::numeric_limits<double>::infinity();
            uint32_t best = UINT_MAX;
            for (auto& cell : c.coeffs) {
                const double s = jumpMove.moves[cell.idx].score;
                if (s > bestScore) bestScore = s, best = cell.idx;
            }
            return best;
        }
        return (uint32_t)(rng() % problem.vars.size());
    }

    void updateWeights() {
        bool rescale = false;
        size_t dt = 0;
        if (problem.violatedConstraints.empty()) {
            objectiveWeight += weightUpdateIncrement;
            if (objectiveWeight > 1.0e20) rescale = true;
            dt += problem.vars.size();
            for (size_t v = 0; v < problem.vars.size(); ++v) {
                Move& m = jumpMove.moves[v];
                m.score -= weightUpdateIncrement * problem.vars[v].objectiveCoeff *
                           (m.value - problem.incumbentAssignment[v]);
            }
        } else {
            for (uint32_t ci : problem.violatedConstraints) {
                Constraint& c = problem.constraints[ci];
                c.weight += weightUpdateIncrement;
                if (c.weight > 1.0e20) rescale = true;
                dt += c.coeffs.size();
                for (auto& cell : c.coeffs) {
                    Move& m = jumpMove.moves[cell.idx];
                    const double cand = c.incumbentLhs + cell.coeff * (m.value - problem.incumbentAssignment[cell.idx]);
                    m.score += weightUpdateIncrement * (c.score(cand) - c.score(c.incumbentLhs));
                    updateGoodMoves(cell.idx);
                }
            }
        }
        weightUpdateIncrement /= weightUpdateDecay;
        if (rescale) {
            weightUpdateIncrement *= 1.0e-20;
            objectiveWeight *= 1.0e-20;
            for (auto& c : problem.constraints) c.weight *= 1.0e-20;
            dt += problem.constraints.size();
            for (size_t i = 0; i < problem.vars.size(); ++i) resetMoves((uint32_t)i);
        }
        totalEffort += dt;
    }

    void doVariableMove(uint32_t v) {
        const double newValue = jumpMove.moves[v].value;
        totalEffort += problem.setValue(v, newValue, [&](const LhsModification& mod) {
            modifyMove(mod, problem, jumpMove.moves[mod.varIdx]);
            updateGoodMoves(mod.varIdx);
        });
        resetMoves(v);
    }

    void updateGoodMoves(uint32_t v) {
        const bool good = jumpMove.moves[v].score > 0.;
        if (good && goodVarsSetIdx[v] == -1) {
            goodVarsSetIdx[v] = (int32_t)goodVarsSet.size();
            goodVarsSet.push_back(v);
        } else if (!good && goodVarsSetIdx[v] != -1) {
            const size_t last = goodVarsSet.size() - 1;
            const uint32_t lastV = goodVarsSet[last];
            const int32_t here = goodVarsSetIdx[v];
            std::swap(goodVarsSet[here], goodVarsSet[last]);
            goodVarsSetIdx[lastV] = here;
            goodVarsSetIdx[v] = -1;
            goodVarsSet.pop_back();
        }
    }

    void resetMoves(uint32_t v) {
        totalEffort += problem.vars[v].coeffs.size();
        jumpMove.updateValue(problem, v);
        Move& m = jumpMove.moves[v];
        m.score = -objectiveWeight * problem.vars[v].objectiveCoeff * (m.value - problem.incumbentAssignment[v]);
        for (auto& cell : problem.vars[v].coeffs) {
            const Constraint& c = problem.constraints[cell.idx];
            const double cand = c.incumbentLhs + cell.coeff * (m.value - problem.incumbentAssignment[v]);
            m.score += c.weight * (c.score(cand) - c.score(c.incumbentLhs));
        }
        updateGoodMoves(v);
    }

    template <typename CB>
    bool user_terminate(CB& callback, const double* solution) {
        constexpr size_t CALLBACK_EFFORT = 500000;
        if (solution != nullptr || totalEffort - effortAtLastCallback > CALLBACK_EFFORT) {
            effortAtLastCallback = totalEffort;
            Status s{totalEffort, totalEffort - effortAtLastImprovement, solution, problem.incumbentObjective};
            return callback(s);
        }
        return false;
    }
};

// HiGHS's driver (HighsFeasibilityJump.cpp): columns start at the incumbent
// or their lower (else upper) bound; effort nnz << 10 in all, nnz << 8 since
// the last improvement. Returns the best feasible point found, if any.
inline bool run_feasibility_jump(int m, int n, const int* rstart, const int* col, const double* val,
                                 const double* row_lo, const double* row_hi, const double* lb, const double* ub,
                                 const char* integer, const double* c, const double* start, double feastol,
                                 const fedmip::Budget& deadline, std::vector<double>& x,
                                 int seed = 0) {
    Solver s(seed, 1e-9, feastol);
    std::vector<double> x0(n);
    for (int j = 0; j < n; ++j) {
        double lo = lb[j], hi = ub[j];
        if (integer[j]) lo = std::ceil(lo - feastol), hi = std::floor(hi + feastol);
        if (!(lo <= hi)) return false;
        s.addVar(integer[j] ? Integer : Continuous, lo, hi, c[j]);
        double v = 0.0;
        if (start && std::isfinite(start[j])) v = std::max(lo, std::min(hi, start[j]));
        else if (std::isfinite(lo)) v = lo;
        else if (std::isfinite(hi)) v = hi;
        x0[j] = v;
    }
    long long nnz = 0;
    for (int i = 0; i < m; ++i) {
        const int len = rstart[i + 1] - rstart[i];
        nnz += len;
        // (as HiGHS: an equality row is two inequalities)
        if (std::isfinite(row_lo[i]) && !s.addConstraint(Gte, row_lo[i], len, col + rstart[i], val + rstart[i]))
            return false;
        if (std::isfinite(row_hi[i]) && !s.addConstraint(Lte, row_hi[i], len, col + rstart[i], val + rstart[i]))
            return false;
    }
    const size_t maxTotal = (size_t)std::max(1LL, nnz) << 10, maxSince = (size_t)std::max(1LL, nnz) << 8;
    bool found = false;
    size_t counted = 0;
    s.solve(x0.data(), [&](const Status& st) {
        if (st.solution) found = true, x.assign(st.solution, st.solution + n);
        // effort counts entries; a move's bookkeeping costs ~3x one (bohle: 9.7 s at 9.6e7 units/s)
        fedmip::add_work(3 * (long long)(st.totalEffort - counted)), counted = st.totalEffort;
        return st.effortSinceLastImprovement > maxSince || st.totalEffort > maxTotal || deadline.over();
    });
    return found;
}

}  // namespace fjump
}  // namespace fedmip
