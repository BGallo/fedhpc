// Symmetry detection and orbital fixing, after HiGHS's HighsSymmetry
// (presolve/HighsSymmetry.cpp, Leona Gottwald; HiGHS, MIT licence).
//
// Detection: the model as a coloured graph (a vertex per column, coloured by
// cost, bounds, integrality and length; a vertex per row, coloured by its
// sides and length; an edge per nonzero, coloured by the coefficient), whose
// automorphisms are searched by partition refinement and backtracking
// (HighsSymmetryDetection::run). Each permutation found is checked on the
// model itself (verify_permutation): costs, bounds and integrality kept, every
// row mapped onto a row with the same coefficients and sides. One that is not
// drops the lot, so a mistake here costs speed, never a wrong answer.
//
// Components acting as a full orbitope (a 0/1 matrix whose columns any
// permutation of keeps the model; identical machines, bins, vehicles) are
// handled by orbitopal fixing; the rest by orbital fixing over the stabilizer
// of the node's branchings (HighsSearch / StabilizerOrbits::orbitalFixing).
//
// The hash used in refinement differs from HiGHS's (any hash that does not
// depend on the order of the entries does); the certificates only order the
// search.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <map>
#include <numeric>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "model.hpp"
#include "work.hpp"

namespace fedmip {

namespace symdetail {
using u64 = std::uint64_t;
using u32 = std::uint32_t;

inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
// hash += term(index, value): the order the entries come in does not matter
inline void sparse_combine(u64& h, int index, u64 value) {
    h += mix64(((u64)(u32)index << 32) ^ mix64(value + 0x51ed270b27f0b3d5ULL));
}
template <int k>
inline u64 pair_hash(u32 a, u32 b) {
    static constexpr u64 c[6] = {0xc8497d2a400d9551ULL, 0x80c8963be3e4c2f3ULL, 0x042d8680e260ae5bULL,
                                 0x8a183895eeac1536ULL, 0xa94e9c75f80ad6deULL, 0x7e92251dec62835eULL};
    return ((u64)a + c[2 * k]) * ((u64)b + c[2 * k + 1]);
}

class Coloring {
public:
    explicit Coloring(double tol) : map_({{0.0, 1}, {1.0, 2}, {-INFINITY, 3}, {INFINITY, 4}}), tol_(tol) {}
    u32 color(double v) {
        auto it = map_.lower_bound(v - tol_);
        if (it == map_.end() || it->first > v + tol_) it = map_.emplace_hint(it, v, (u32)map_.size() + 1);
        return it->second;
    }

private:
    std::map<double, u32> map_;
    double tol_;
};

struct DisjointSets {
    std::vector<int> parent, size;
    void reset(int n) {
        parent.resize(n), size.assign(n, 1);
        std::iota(parent.begin(), parent.end(), 0);
    }
    int get(int i) {
        int r = i;
        while (parent[r] != r) r = parent[r];
        while (parent[i] != r) {
            const int nx = parent[i];
            parent[i] = r, i = nx;
        }
        return r;
    }
    int set_size(int s) const { return size[s]; }
    void merge(int a, int b) {
        a = get(a), b = get(b);
        if (a == b) return;
        if (size[a] < size[b]) std::swap(a, b);
        parent[b] = a, size[a] += size[b];
    }
};

struct Triplet {
    int a, b;
    u32 c;
    bool operator==(const Triplet& o) const { return a == o.a && b == o.b && c == o.c; }
};
struct TripletHash {
    size_t operator()(const Triplet& t) const { return (size_t)mix64(((u64)(u32)t.a << 32 | (u32)t.b) ^ mix64(t.c)); }
};
using TripletSet = std::unordered_set<Triplet, TripletHash>;
}  // namespace symdetail

// A full orbitope: matrix(i, j) (numRows x rowLength, column major) of binary
// columns; any permutation of its columns j keeps the model.
struct Orbitope {
    int numRows = 0, rowLength = 0;
    std::vector<int> matrix;
    std::unordered_map<int, int> columnToRow;
    int& operator()(int i, int j) { return matrix[i + (size_t)j * numRows]; }
    int operator()(int i, int j) const { return matrix[i + (size_t)j * numRows]; }
};

struct Symmetries {
    std::vector<int> permutationColumns;   // the columns the permutations act on
    std::vector<int> permutations;         // numPerms x permutationColumns.size()
    std::vector<int> columnPosition;       // column -> position in permutationColumns (-1: none)
    std::vector<Orbitope> orbitopes;
    std::unordered_map<int, int> columnToOrbitope;
    int numPerms = 0, numGenerators = 0;
    bool empty() const { return numPerms == 0 && orbitopes.empty(); }
};

class SymmetryDetection {
    using u64 = symdetail::u64;
    using u32 = symdetail::u32;

public:
    // the model with the bounds lb, ub; coefficients equal within eps share a colour
    void load(const MipModel& P, const double* lb, const double* ub, double eps = 1e-9) {
        P_ = &P, lb_ = lb, ub_ = ub;
        numCol = P.n, numRow = P.m;
        numVertices = numRow + numCol;
        cellInRefinementQueue.assign(numVertices, 0);
        vertexToCell.assign(numVertices, 0);
        refinementQueue.reserve(numVertices);
        currNodeCertificate.reserve(numVertices);
        symdetail::Coloring coloring(eps);
        const Csc& A = P.csc();
        const int numNz = A.start[numCol];
        Gedge.resize(2 * (size_t)numNz);
        for (int e = 0; e < numNz; ++e) Gedge[e] = {A.row[e] + numCol, 0u};
        Gstart.assign(numVertices + 1, 0);
        for (int j = 0; j <= numCol; ++j) Gstart[j] = A.start[j];
        std::vector<int> rowSizes(numRow, 0);
        for (int j = 0; j < numCol; ++j)
            for (int e = Gstart[j]; e < Gstart[j + 1]; ++e) {
                Gedge[e].second = coloring.color(A.val[e]);
                rowSizes[A.row[e]] += 1;
            }
        int offset = numNz;
        for (int i = 0; i < numRow; ++i) Gstart[numCol + i] = offset, offset += rowSizes[i];
        Gstart[numCol + numRow] = offset;
        Gend.assign(Gstart.begin() + 1, Gstart.end());
        for (int j = 0; j < numCol; ++j)
            for (int e = Gstart[j]; e < Gstart[j + 1]; ++e) {
                const int row = A.row[e];
                const int pos = Gstart[numCol + row + 1] - rowSizes[row];
                rowSizes[row] -= 1;
                Gedge[pos].first = j;
                Gedge[pos].second = Gedge[e].second;
            }
        // column and row cells (binary columns' cells first)
        std::map<std::tuple<u32, u32, u32, u32, u32>, int> columnSet;
        int indexOffset = numCol + 1;
        for (int j = 0; j < numCol; ++j) {
            auto key = std::make_tuple(coloring.color(P.c[j]), coloring.color(lb[j]), coloring.color(ub[j]),
                                       (u32)(P.integer[j] ? 1 : 0), (u32)(Gstart[j + 1] - Gstart[j]));
            auto it = columnSet.find(key);
            int cell;
            if (it == columnSet.end()) {
                cell = (int)columnSet.size() + 1;
                if (lb[j] != 0.0 || ub[j] != 1.0 || !P.integer[j]) cell += indexOffset;
                columnSet.emplace(key, cell);
            } else {
                cell = it->second;
            }
            vertexToCell[j] = cell;
        }
        std::map<std::tuple<u32, u32, u32>, int> rowSet;
        indexOffset = 2 * numCol + 1;
        for (int i = 0; i < numRow; ++i) {
            auto key = std::make_tuple(coloring.color(P.row_lo[i]), coloring.color(P.row_hi[i]),
                                       (u32)(Gstart[numCol + i + 1] - Gstart[numCol + i]));
            auto it = rowSet.find(key);
            int cell;
            if (it == rowSet.end()) cell = (int)rowSet.size() + 1, rowSet.emplace(key, cell);
            else cell = it->second;
            vertexToCell[numCol + i] = indexOffset + cell;
        }
        currentPartition.resize(numVertices);
        std::iota(currentPartition.begin(), currentPartition.end(), 0);
        std::sort(currentPartition.begin(), currentPartition.end(),
                  [&](int v1, int v2) { return vertexToCell[v1] < vertexToCell[v2] || (vertexToCell[v1] == vertexToCell[v2] && v1 < v2); });
        currentPartitionLinks.resize(numVertices);
        int cellStart = 0, cellNumber = 0;
        for (int i = 0; i < numVertices; ++i) {
            const int vertex = currentPartition[i];
            if (cellNumber != vertexToCell[vertex]) {
                cellNumber = vertexToCell[vertex];
                currentPartitionLinks[cellStart] = i;
                cellStart = i;
            }
            vertexToCell[vertex] = cellStart;
            currentPartitionLinks[i] = cellStart;
        }
        currentPartitionLinks[cellStart] = numVertices;
        vertexHash_.assign(numVertices, 0), hasHash_.assign(numVertices, 0), hashed_.clear();
    }

    bool initialize() {
        if (numVertices == 0) return false;
        initializeHashValues();
        partitionRefinement();
        removeFixPoints();
        return numActiveCols != 0;
    }

    // false: stopped by the deadline or the work limit (what was found is kept)
    bool run(Symmetries& symmetries, const Budget& deadline) {
        initializeGroundSet();
        currNodeCertificate.clear();
        cellCreationStack.clear();
        createNode();
        const int maxPerms = std::max(1, 64000000 / std::max(1, numActiveCols));
        bool complete = true;
        long long iter = 0;
        while (!nodeStack.empty()) {
            if ((++iter & 255) == 0 && (add_work(256LL * (numActiveCols + 16)), deadline.over())) {
                complete = false;
                break;
            }
            const int targetCell = selectTargetCell();
            if (targetCell == -1) {
                if (firstLeavePartition.empty()) {
                    firstLeavePartition = currentPartition;
                    firstLeaveCertificate = currNodeCertificate;
                    bestLeaveCertificate = currNodeCertificate;
                    firstLeaveGraph = dumpCurrentGraph();
                    firstPathDepth = (int)nodeStack.size();
                    bestPathDepth = (int)nodeStack.size();
                    firstLeavePrefixLen = (int)currNodeCertificate.size();
                    bestLeavePrefixLen = (int)currNodeCertificate.size();
                    int backtrackDepth = firstPathDepth - 1;
                    while (backtrackDepth > 0 && !isFromBinaryColumn(nodeStack[backtrackDepth - 1].targetCell))
                        --backtrackDepth;
                    switchToNextNode(backtrackDepth);
                } else {
                    int wrongCell = -1;
                    int backtrackDepth = (int)nodeStack.size() - 1;
                    const int cs = (int)currNodeCertificate.size();
                    if (firstLeavePrefixLen == cs || bestLeavePrefixLen == cs) {
                        if (firstLeavePrefixLen == cs && compareCurrentGraph(firstLeaveGraph, wrongCell)) {
                            if (recordAutomorphism(firstLeavePartition, symmetries, maxPerms, firstPathDepth, backtrackDepth)) {
                                complete = false;
                                break;
                            }
                        } else if (!bestLeavePartition.empty() && bestLeavePrefixLen == cs &&
                                   compareCurrentGraph(bestLeaveGraph, wrongCell)) {
                            if (recordAutomorphism(bestLeavePartition, symmetries, maxPerms, bestPathDepth, backtrackDepth)) {
                                complete = false;
                                break;
                            }
                        } else if (bestLeavePrefixLen < cs &&
                                   currNodeCertificate[bestLeavePrefixLen] > bestLeaveCertificate[bestLeavePrefixLen]) {
                            int possibleBacktrackDepth = firstPathDepth - 1;
                            while (nodeStack[possibleBacktrackDepth].certificateEnd <= bestLeavePrefixLen)
                                ++possibleBacktrackDepth;
                            backtrackDepth = std::min(possibleBacktrackDepth, backtrackDepth);
                        } else {
                            for (int d = backtrackDepth; d >= 0; --d)
                                if (nodeStack[d].targetCell == wrongCell) {
                                    backtrackDepth = d;
                                    break;
                                }
                        }
                    } else {
                        bestLeaveCertificate = currNodeCertificate;
                        bestLeaveGraph = dumpCurrentGraph();
                        bestLeavePartition = currentPartition;
                        bestPathDepth = (int)nodeStack.size();
                        bestLeavePrefixLen = (int)currNodeCertificate.size();
                    }
                    switchToNextNode(backtrackDepth);
                }
            } else {
                Node& currNode = nodeStack.back();
                currNode.targetCell = targetCell;
                if (!determineNextToDistinguish()) {   // (HiGHS asserts it succeeds)
                    switchToNextNode((int)nodeStack.size() - 1);
                    continue;
                }
                if (!distinguishVertex(targetCell)) {
                    switchToNextNode((int)nodeStack.size() - 1);
                    continue;
                }
                if (!partitionRefinement()) {
                    switchToNextNode((int)nodeStack.size());
                    continue;
                }
                createNode();
            }
        }
        symmetries.numGenerators = symmetries.numPerms;
        if (symmetries.numPerms > 0) finish(symmetries);
        else symmetries.columnPosition.assign(numCol, -1);
        return complete;
    }

private:
    struct Node {
        int stackStart, certificateEnd, targetCell, lastDistiguished;
    };
    const MipModel* P_ = nullptr;
    const double *lb_ = nullptr, *ub_ = nullptr;
    std::vector<int> Gstart, Gend;
    std::vector<std::pair<int, u32>> Gedge;
    std::vector<int> currentPartition, currentPartitionLinks, vertexToCell, vertexPosition, vertexGroundSet;
    std::vector<int> orbitPartition, orbitSize, cellCreationStack;
    std::vector<char> cellInRefinementQueue;
    std::vector<int> refinementQueue;
    std::vector<int*> distinguishCands;
    std::vector<int> automorphisms, linkCompressionStack;
    std::vector<u32> currNodeCertificate, firstLeaveCertificate, bestLeaveCertificate;
    std::vector<int> firstLeavePartition, bestLeavePartition;
    std::vector<u64> vertexHash_;
    std::vector<char> hasHash_;
    std::vector<int> hashed_;
    symdetail::TripletSet firstLeaveGraph, bestLeaveGraph;
    int firstLeavePrefixLen = 0, bestLeavePrefixLen = 0, firstPathDepth = 0, bestPathDepth = 0;
    int numAutomorphisms = 0, numCol = 0, numRow = 0, numVertices = 0, numActiveCols = 0;
    std::vector<Node> nodeStack;

    int cellSize(int cell) const { return currentPartitionLinks[cell] - cell; }

    u64& hashRef(int v) {
        if (!hasHash_[v]) hasHash_[v] = 1, vertexHash_[v] = 0, hashed_.push_back(v);
        return vertexHash_[v];
    }
    bool hasHash(int v) const { return hasHash_[v] != 0; }
    u64 getVertexHash(int v) const { return hasHash_[v] ? vertexHash_[v] : 0; }
    void clearHashes() {
        for (int v : hashed_) hasHash_[v] = 0;
        hashed_.clear();
    }

    void removeFixPoints() {
        Gend.resize(numVertices);
        for (int i = 0; i < numVertices; ++i) {
            Gend[i] = (int)(std::partition(Gedge.begin() + Gstart[i], Gedge.begin() + Gstart[i + 1],
                                           [&](const std::pair<int, u32>& edge) {
                                               return cellSize(vertexToCell[edge.first]) > 1;
                                           }) -
                            Gedge.begin());
        }
        int unitCellIndex = numVertices;
        currentPartition.erase(std::remove_if(currentPartition.begin(), currentPartition.end(),
                                              [&](int vertex) {
                                                  if (cellSize(vertexToCell[vertex]) == 1) {
                                                      --unitCellIndex;
                                                      vertexToCell[vertex] = unitCellIndex;
                                                      return true;
                                                  }
                                                  return false;
                                              }),
                               currentPartition.end());
        for (int i = 0; i < numVertices; ++i) {
            if (Gend[i] == Gstart[i + 1]) continue;
            for (int j = Gend[i]; j < Gstart[i + 1]; ++j) Gedge[j].first = vertexToCell[Gedge[j].first];
        }
        if ((int)currentPartition.size() < numVertices) {
            numVertices = (int)currentPartition.size();
            if (numVertices == 0) {
                numActiveCols = 0;
                return;
            }
            currentPartitionLinks.resize(numVertices);
            cellInRefinementQueue.assign(numVertices, 0);
            refinementQueue.clear();
            int cellStart = 0, cellNumber = 0;
            for (int i = 0; i < numVertices; ++i) {
                const int vertex = currentPartition[i];
                if (cellNumber != vertexToCell[vertex]) {
                    cellNumber = vertexToCell[vertex];
                    currentPartitionLinks[cellStart] = i;
                    cellStart = i;
                }
                updateCellMembership(i, cellStart, false);
            }
            currentPartitionLinks[cellStart] = numVertices;
            numActiveCols = (int)(std::partition_point(currentPartition.begin(), currentPartition.end(),
                                                       [&](int v) { return v < numCol; }) -
                                  currentPartition.begin());
        } else {
            numActiveCols = numCol;
        }
    }

    void initializeGroundSet() {
        vertexGroundSet = currentPartition;
        std::sort(vertexGroundSet.begin(), vertexGroundSet.end());
        vertexPosition.assign(vertexToCell.size(), -1);
        for (int i = 0; i < numVertices; ++i) vertexPosition[vertexGroundSet[i]] = i;
        orbitPartition.resize(numVertices);
        std::iota(orbitPartition.begin(), orbitPartition.end(), 0);
        orbitSize.assign(numVertices, 1);
        automorphisms.resize((size_t)numVertices * 64);
        numAutomorphisms = 0;
    }

    bool mergeOrbits(int v1, int v2) {
        if (v1 == v2) return false;
        const int o1 = getOrbit(v1), o2 = getOrbit(v2);
        if (o1 == o2) return false;
        if (o1 < o2) orbitPartition[o2] = o1, orbitSize[o1] += orbitSize[o2];
        else orbitPartition[o1] = o2, orbitSize[o2] += orbitSize[o1];
        return true;
    }
    int getOrbit(int vertex) {
        int i = vertexPosition[vertex];
        int orbit = orbitPartition[i];
        if (orbit != orbitPartition[orbit]) {
            do {
                linkCompressionStack.push_back(i);
                i = orbit;
                orbit = orbitPartition[orbit];
            } while (orbit != orbitPartition[orbit]);
            do {
                i = linkCompressionStack.back();
                linkCompressionStack.pop_back();
                orbitPartition[i] = orbit;
            } while (!linkCompressionStack.empty());
        }
        return orbit;
    }

    void initializeHashValues() {
        for (int i = 0; i != numVertices; ++i) {
            const int cell = vertexToCell[i];
            for (int j = Gstart[i]; j != Gend[i]; ++j) symdetail::sparse_combine(hashRef(Gedge[j].first), cell, Gedge[j].second);
            markCellForRefinement(cell);
        }
    }

    bool updateCellMembership(int i, int cell, bool markForRefinement = true) {
        const int vertex = currentPartition[i];
        if (vertexToCell[vertex] != cell) {
            vertexToCell[vertex] = cell;
            if (i != cell) currentPartitionLinks[i] = cell;
            if (markForRefinement) {
                for (int j = Gstart[vertex]; j != Gend[vertex]; ++j) {
                    const int dest = vertexToCell[Gedge[j].first];
                    if (cellSize(dest) == 1) continue;
                    symdetail::sparse_combine(hashRef(Gedge[j].first), cell, Gedge[j].second);
                    markCellForRefinement(dest);
                }
            }
            return true;
        }
        return false;
    }

    bool splitCell(int cell, int splitPoint) {
        const u32 hSplit = (u32)getVertexHash(currentPartition[splitPoint]);
        const u32 hCell = (u32)getVertexHash(currentPartition[cell]);
        const u32 certificateVal =
            (u32)((symdetail::pair_hash<0>(hSplit, hCell) +
                   symdetail::pair_hash<1>((u32)cell, (u32)(currentPartitionLinks[cell] - splitPoint)) +
                   symdetail::pair_hash<2>((u32)splitPoint, (u32)(splitPoint - cell))) >>
                  32);
        if (!firstLeaveCertificate.empty()) {
            const int cs = (int)currNodeCertificate.size();
            firstLeavePrefixLen += (firstLeavePrefixLen == cs) * (certificateVal == firstLeaveCertificate[cs]);
            bestLeavePrefixLen += (bestLeavePrefixLen == cs) * (certificateVal == bestLeaveCertificate[cs]);
            if (firstLeavePrefixLen <= cs && bestLeavePrefixLen <= cs) {
                const u32 diffVal = bestLeavePrefixLen == cs ? certificateVal : currNodeCertificate[bestLeavePrefixLen];
                if (diffVal > bestLeaveCertificate[bestLeavePrefixLen]) return false;
            }
        }
        currentPartitionLinks[splitPoint] = currentPartitionLinks[cell];
        currentPartitionLinks[cell] = splitPoint;
        cellCreationStack.push_back(splitPoint);
        currNodeCertificate.push_back(certificateVal);
        return true;
    }

    void markCellForRefinement(int cell) {
        if (cellSize(cell) == 1 || cellInRefinementQueue[cell]) return;
        cellInRefinementQueue[cell] = 1;
        refinementQueue.push_back(cell);
        std::push_heap(refinementQueue.begin(), refinementQueue.end(), std::greater<int>());
    }

    void clearRefinementState() {
        for (int c : refinementQueue) cellInRefinementQueue[c] = 0;
        refinementQueue.clear();
        clearHashes();
    }

    bool partitionRefinement() {
        while (!refinementQueue.empty()) {
            std::pop_heap(refinementQueue.begin(), refinementQueue.end(), std::greater<int>());
            int cellStart = refinementQueue.back();
            const int firstCellStart = cellStart;
            refinementQueue.pop_back();
            cellInRefinementQueue[cellStart] = 0;
            if (cellSize(cellStart) == 1) continue;
            const int cellEnd = currentPartitionLinks[cellStart];
            const size_t startCreationStackSize = cellCreationStack.size();
            const size_t startCertificateSize = currNodeCertificate.size();
            const int refineStart = (int)(std::partition(currentPartition.begin() + cellStart,
                                                         currentPartition.begin() + cellEnd,
                                                         [&](int v) { return !hasHash(v); }) -
                                          currentPartition.begin());
            if (refineStart == cellEnd) continue;
            std::sort(currentPartition.begin() + refineStart, currentPartition.begin() + cellEnd,
                      [&](int v1, int v2) {
                          const u64 h1 = vertexHash_[v1], h2 = vertexHash_[v2];
                          return h1 < h2 || (h1 == h2 && v1 < v2);
                      });
            if (refineStart != cellStart) {
                if (!splitCell(cellStart, refineStart)) {
                    clearRefinementState();
                    return false;
                }
                cellStart = refineStart;
                updateCellMembership(cellStart, cellStart);
            }
            bool prune = false;
            int i;
            u64 lastHash = vertexHash_[currentPartition[cellStart]];
            for (i = cellStart + 1; i < cellEnd; ++i) {
                const int vertex = currentPartition[i];
                const u64 hash = vertexHash_[vertex];
                if (hash != lastHash) {
                    if (!splitCell(cellStart, i)) {
                        prune = true;
                        break;
                    }
                    cellStart = i;
                    lastHash = hash;
                }
                updateCellMembership(i, cellStart);
            }
            if (prune) {
                clearRefinementState();
                currentPartitionLinks[firstCellStart] = cellEnd;
                for (--i; i >= refineStart; --i) updateCellMembership(i, firstCellStart, false);
                cellCreationStack.resize(startCreationStackSize);
                currNodeCertificate.resize(startCertificateSize);
                if (!firstLeaveCertificate.empty()) {
                    firstLeavePrefixLen = std::min(firstLeavePrefixLen, (int)startCertificateSize);
                    bestLeavePrefixLen = std::min(bestLeavePrefixLen, (int)startCertificateSize);
                }
                return false;
            }
        }
        clearHashes();
        return true;
    }

    int selectTargetCell() const {
        int i = 0;
        if (nodeStack.size() > 1) i = nodeStack[nodeStack.size() - 2].targetCell;
        while (i < numVertices) {
            if (cellSize(i) > 1) return i;
            ++i;
        }
        return -1;
    }

    bool checkStoredAutomorphism(int vertex) const {
        const int numCheck = std::min(numAutomorphisms, 64);
        for (int i = 0; i < numCheck; ++i) {
            const int* automorphism = automorphisms.data() + (size_t)i * numVertices;
            bool useful = true;
            for (int j = (int)nodeStack.size() - 2; j >= firstPathDepth; --j) {
                const int fixPos = vertexPosition[nodeStack[j].lastDistiguished];
                if (automorphism[fixPos] != vertexGroundSet[fixPos]) {
                    useful = false;
                    break;
                }
            }
            if (!useful) continue;
            if (automorphism[vertexPosition[vertex]] < vertex) return false;
        }
        return true;
    }

    bool determineNextToDistinguish() {
        Node& currNode = nodeStack.back();
        distinguishCands.clear();
        auto cellStart = currentPartition.begin() + currNode.targetCell;
        auto cellEnd = currentPartition.begin() + currentPartitionLinks[currNode.targetCell];
        if (currNode.lastDistiguished == -1) {
            auto pos = std::min_element(cellStart, cellEnd);
            distinguishCands.push_back(&*pos);
        } else if ((int)nodeStack.size() > firstPathDepth) {
            for (auto i = cellStart; i != cellEnd; ++i)
                if (*i > currNode.lastDistiguished && checkStoredAutomorphism(*i)) distinguishCands.push_back(&*i);
            if (distinguishCands.empty()) return false;
            auto pos = std::min_element(distinguishCands.begin(), distinguishCands.end(), [](int* a, int* b) { return *a < *b; });
            std::swap(*distinguishCands.begin(), *pos);
            distinguishCands.resize(1);
        } else {
            for (auto i = cellStart; i != cellEnd; ++i)
                if (*i > currNode.lastDistiguished && vertexGroundSet[getOrbit(*i)] == *i) distinguishCands.push_back(&*i);
            if (distinguishCands.empty()) return false;
            auto pos = std::min_element(distinguishCands.begin(), distinguishCands.end(), [](int* a, int* b) { return *a < *b; });
            std::swap(*distinguishCands.begin(), *pos);
            distinguishCands.resize(1);
        }
        return true;
    }

    bool distinguishVertex(int targetCell) {
        const int targetCellEnd = currentPartitionLinks[targetCell];
        const int newCell = targetCellEnd - 1;
        std::swap(*distinguishCands[0], currentPartition[newCell]);
        nodeStack.back().lastDistiguished = currentPartition[newCell];
        if (!splitCell(targetCell, newCell)) return false;
        updateCellMembership(newCell, newCell);
        return true;
    }

    void backtrack(int newEnd, int end) {
        for (int stackPos = end - 1; stackPos >= newEnd; --stackPos) {
            const int cell = cellCreationStack[stackPos];
            const int newStart = getCellStart(cell - 1);
            const int currEnd = currentPartitionLinks[cell];
            currentPartitionLinks[cell] = newStart;
            currentPartitionLinks[newStart] = currEnd;
        }
    }

    void cleanupBacktrack(int cellCreationStackPos) {
        for (int stackPos = (int)cellCreationStack.size() - 1; stackPos >= cellCreationStackPos; --stackPos) {
            const int cell = cellCreationStack[stackPos];
            const int cellStart = getCellStart(cell);
            const int cellEnd = currentPartitionLinks[cellStart];
            for (int v = cell; v < cellEnd && vertexToCell[currentPartition[v]] == cell; ++v)
                updateCellMembership(v, cellStart, false);
        }
        cellCreationStack.resize(cellCreationStackPos);
    }

    int getCellStart(int pos) {
        int startPos = currentPartitionLinks[pos];
        if (startPos > pos) return pos;
        if (currentPartitionLinks[startPos] < startPos) {
            do {
                linkCompressionStack.push_back(pos);
                pos = startPos;
                startPos = currentPartitionLinks[startPos];
            } while (currentPartitionLinks[startPos] < startPos);
            do {
                currentPartitionLinks[linkCompressionStack.back()] = startPos;
                linkCompressionStack.pop_back();
            } while (!linkCompressionStack.empty());
        }
        return startPos;
    }

    void createNode() {
        nodeStack.push_back(Node{(int)cellCreationStack.size(), (int)currNodeCertificate.size(), -1, -1});
    }

    symdetail::TripletSet dumpCurrentGraph() {
        symdetail::TripletSet g;
        for (int i = 0; i < numCol; ++i) {
            const int colCell = vertexToCell[i];
            for (int j = Gstart[i]; j != Gend[i]; ++j) g.insert({vertexToCell[Gedge[j].first], colCell, Gedge[j].second});
            for (int j = Gend[i]; j != Gstart[i + 1]; ++j) g.insert({Gedge[j].first, colCell, Gedge[j].second});
        }
        return g;
    }

    void switchToNextNode(int backtrackDepth) {
        int stackEnd = (int)cellCreationStack.size();
        nodeStack.resize(backtrackDepth);
        if (backtrackDepth == 0) return;
        do {
            Node& currNode = nodeStack.back();
            backtrack(currNode.stackStart, stackEnd);
            stackEnd = currNode.stackStart;
            firstPathDepth = std::min((int)nodeStack.size(), firstPathDepth);
            bestPathDepth = std::min((int)nodeStack.size(), bestPathDepth);
            firstLeavePrefixLen = std::min(currNode.certificateEnd, firstLeavePrefixLen);
            bestLeavePrefixLen = std::min(currNode.certificateEnd, bestLeavePrefixLen);
            currNodeCertificate.resize(currNode.certificateEnd);
            if (!determineNextToDistinguish()) {
                nodeStack.pop_back();
                continue;
            }
            cleanupBacktrack(stackEnd);
            const int targetCell = currNode.targetCell;
            if (!distinguishVertex(targetCell)) {
                nodeStack.pop_back();
                continue;
            }
            if (!partitionRefinement()) {
                stackEnd = (int)cellCreationStack.size();
                continue;
            }
            createNode();
            break;
        } while (!nodeStack.empty());
    }

    bool compareCurrentGraph(const symdetail::TripletSet& other, int& wrongCell) const {
        for (int i = 0; i < numCol; ++i) {
            const int colCell = vertexToCell[i];
            for (int j = Gstart[i]; j != Gend[i]; ++j)
                if (!other.count({vertexToCell[Gedge[j].first], colCell, Gedge[j].second})) {
                    wrongCell = colCell;
                    return false;
                }
            for (int j = Gend[i]; j != Gstart[i + 1]; ++j)
                if (!other.count({Gedge[j].first, colCell, Gedge[j].second})) {
                    wrongCell = colCell;
                    return false;
                }
        }
        return true;
    }

    bool isFromBinaryColumn(int pos) const {
        if (pos < 0 || pos >= numActiveCols) return false;
        const int col = currentPartition[pos];
        return lb_[col] == 0.0 && ub_[col] == 1.0 && P_->integer[col];
    }

    bool recordAutomorphism(const std::vector<int>& leavePartition, Symmetries& symmetries, int maxPerms, int pathDepth,
                            int& backtrackDepth) {
        const int k = (numAutomorphisms++) & 63;
        int* permutation = automorphisms.data() + (size_t)k * numVertices;
        for (int i = 0; i < numVertices; ++i) permutation[vertexPosition[currentPartition[i]]] = leavePartition[i];
        bool report = false;
        for (int i = 0; i < numVertices; ++i)
            if (mergeOrbits(permutation[i], vertexGroundSet[i]) && i < numActiveCols) report = true;
        if (report) {
            symmetries.permutations.insert(symmetries.permutations.end(), permutation, permutation + numActiveCols);
            ++symmetries.numPerms;
            if (symmetries.numPerms == maxPerms) return true;
        }
        backtrackDepth = std::min(backtrackDepth, pathDepth);
        return false;
    }

    // ---- components and full orbitopes (HighsSymmetryDetection::run's tail)
    struct ComponentData {
        symdetail::DisjointSets components;
        std::vector<int> componentStarts, componentSets, componentNumOrbits, componentNumber;
        std::vector<int> permComponentStarts, permComponents, firstUnfixed, numUnfixed;
        int numComponents() const { return (int)componentStarts.size() - 1; }
        int componentSize(int c) const { return componentStarts[c + 1] - componentStarts[c]; }
    };

    ComponentData computeComponentData(const Symmetries& symmetries) {
        ComponentData cd;
        cd.components.reset(numActiveCols);
        cd.firstUnfixed.assign(symmetries.numPerms, -1);
        cd.numUnfixed.assign(symmetries.numPerms, 0);
        for (int i = 0; i < symmetries.numPerms; ++i) {
            const int* perm = symmetries.permutations.data() + (size_t)i * numActiveCols;
            for (int j = 0; j < numActiveCols; ++j) {
                if (perm[j] != vertexGroundSet[j]) {
                    const int pos = vertexPosition[perm[j]];
                    cd.numUnfixed[i] += 1;
                    if (cd.firstUnfixed[i] != -1) cd.components.merge(cd.firstUnfixed[i], pos);
                    else cd.firstUnfixed[i] = pos;
                }
            }
        }
        cd.componentSets.assign(vertexGroundSet.begin(), vertexGroundSet.begin() + numActiveCols);
        std::sort(cd.componentSets.begin(), cd.componentSets.end(), [&](int u, int v) {
            const int uc = cd.components.get(vertexPosition[u]), vc = cd.components.get(vertexPosition[v]);
            return std::make_tuple(cd.components.set_size(uc) == 1, uc, u) < std::make_tuple(cd.components.set_size(vc) == 1, vc, v);
        });
        int currentComponent = -1;
        std::unordered_set<int> currComponentOrbits;
        for (int i = 0; i < numActiveCols; ++i) {
            const int comp = cd.components.get(vertexPosition[cd.componentSets[i]]);
            if (cd.components.set_size(comp) == 1) break;
            if (comp != currentComponent) {
                currentComponent = comp;
                cd.componentStarts.push_back(i);
                cd.componentNumber.push_back(comp);
                cd.componentNumOrbits.emplace_back(0);
                currComponentOrbits.clear();
            }
            if (currComponentOrbits.insert(getOrbit(cd.componentSets[i])).second) ++cd.componentNumOrbits.back();
        }
        for (int i = 0; i < symmetries.numPerms; ++i)
            if (cd.firstUnfixed[i] != -1) cd.permComponents.push_back(i);
        std::sort(cd.permComponents.begin(), cd.permComponents.end(), [&](int i, int j) {
            const int si = cd.components.get(cd.firstUnfixed[i]), sj = cd.components.get(cd.firstUnfixed[j]);
            return std::make_tuple(si, cd.numUnfixed[i], i) < std::make_tuple(sj, cd.numUnfixed[j], j);
        });
        currentComponent = -1;
        const int numUsedPerms = (int)cd.permComponents.size();
        for (int i = 0; i < numUsedPerms; ++i) {
            const int p = cd.permComponents[i];
            const int comp = cd.components.get(cd.firstUnfixed[p]);
            if (comp != currentComponent) currentComponent = comp, cd.permComponentStarts.push_back(i);
        }
        cd.permComponentStarts.push_back(numUsedPerms);
        cd.componentStarts.push_back(numActiveCols);
        return cd;
    }

    bool isFullOrbitope(const ComponentData& cd, int component, Symmetries& symmetries) {
        const int componentSize = cd.componentStarts[component + 1] - cd.componentStarts[component];
        if (componentSize == 1) return false;
        if ((int)cd.permComponentStarts.size() != (int)cd.componentStarts.size()) return false;
        for (int i = cd.componentStarts[component]; i < cd.componentStarts[component + 1]; ++i) {
            const int col = cd.componentSets[i];
            if (!P_->integer[col] || lb_[col] != 0.0 || ub_[col] != 1.0) return false;
        }
        const int p0 = cd.permComponents[cd.permComponentStarts[component]];
        if (cd.numUnfixed[p0] & 1) return false;
        for (int k = cd.permComponentStarts[component] + 1; k < cd.permComponentStarts[component + 1]; ++k)
            if (cd.numUnfixed[cd.permComponents[k]] != cd.numUnfixed[p0]) return false;
        const int numRows = cd.numUnfixed[p0] >> 1;
        if (numRows == 0) return false;
        const int rowLength = componentSize / numRows;
        if (rowLength * numRows != componentSize) return false;
        const int componentNumPerms = cd.permComponentStarts[component + 1] - cd.permComponentStarts[component];
        if (componentNumPerms != rowLength - 1) return false;
        Orbitope O;
        O.matrix.assign(componentSize, -1);
        O.numRows = numRows, O.rowLength = rowLength;
        const int* perm = symmetries.permutations.data() + (size_t)p0 * numActiveCols;
        std::unordered_set<int> colSet;
        int m = 0;
        for (int j = 0; j < numActiveCols; ++j) {
            const int jImagePos = vertexPosition[perm[j]];
            if (jImagePos <= j) continue;
            if (m == numRows) return false;
            if (perm[jImagePos] != vertexGroundSet[j]) return false;
            O.matrix[m] = vertexGroundSet[j];
            O.matrix[numRows + m] = perm[j];
            if (!colSet.insert(vertexGroundSet[j]).second) return false;
            if (!colSet.insert(perm[j]).second) return false;
            ++m;
        }
        int numColsAdded = 2;
        bool triedLeftExtension = false;
        while (numColsAdded < rowLength) {
            if ((int)colSet.size() != numColsAdded * numRows) return false;
            int* thisCol = &O(0, numColsAdded);
            int* prevCol = &O(0, numColsAdded - 1);
            bool foundCand = false;
            while (true) {
                const int movePos = vertexPosition[prevCol[0]];
                perm = nullptr;
                for (int k = cd.permComponentStarts[component] + 1; k < cd.permComponentStarts[component + 1]; ++k) {
                    const int p = cd.permComponents[k];
                    perm = symmetries.permutations.data() + (size_t)p * numActiveCols;
                    if (perm[movePos] != vertexGroundSet[movePos] && !colSet.count(perm[movePos])) {
                        foundCand = true;
                        break;
                    }
                }
                if (!foundCand && !triedLeftExtension) {
                    prevCol = &O(0, 0);
                    triedLeftExtension = true;
                    continue;
                }
                break;
            }
            if (!foundCand) return false;
            for (int j = 0; j < numRows; ++j) {
                const int nextVertex = perm[vertexPosition[prevCol[j]]];
                thisCol[j] = nextVertex;
                if (perm[vertexPosition[nextVertex]] != prevCol[j]) return false;
                if (!colSet.insert(thisCol[j]).second) return false;
            }
            ++numColsAdded;
        }
        if ((int)colSet.size() != componentSize) return false;
        for (int i = 0; i < numRows; ++i)
            for (int j = 0; j < rowLength; ++j) O.columnToRow[O(i, j)] = i;
        for (int col : O.matrix) symmetries.columnToOrbitope[col] = (int)symmetries.orbitopes.size();
        symmetries.orbitopes.push_back(std::move(O));
        return true;
    }

    void finish(Symmetries& symmetries) {
        vertexPosition.resize(numCol);
        ComponentData cd = computeComponentData(symmetries);
        for (int i = 0; i < cd.numComponents(); ++i) {
            if (cd.componentSize(i) == 1) continue;
            isFullOrbitope(cd, i, symmetries);
        }
        std::unordered_set<int> deletedPerms;
        for (int p = 0; p < symmetries.numPerms; ++p) {
            const int* perm = symmetries.permutations.data() + (size_t)p * numActiveCols;
            for (int i = 0; i < numActiveCols; ++i)
                if (perm[i] != vertexGroundSet[i] && symmetries.columnToOrbitope.count(perm[i])) {
                    deletedPerms.insert(p);
                    break;
                }
        }
        int numFixed = 0;
        for (int i = 0; i < numActiveCols; ++i) {
            if (orbitSize[getOrbit(vertexGroundSet[i])] == 1 || symmetries.columnToOrbitope.count(vertexGroundSet[i])) {
                vertexPosition[vertexGroundSet[i]] = -1;
                vertexGroundSet[i] = -1;
                numFixed += 1;
            }
        }
        if (numFixed != 0) {
            std::vector<int> out;
            int kept = 0;
            for (int p = 0; p < symmetries.numPerms; ++p) {
                if (deletedPerms.count(p)) continue;
                const int* perm = symmetries.permutations.data() + (size_t)p * numActiveCols;
                for (int i = 0; i < numActiveCols; ++i)
                    if (vertexGroundSet[i] != -1) out.push_back(perm[i]);
                ++kept;
            }
            symmetries.permutations.swap(out);
            symmetries.numPerms = kept;
            int outPos = 0;
            for (int i = 0; i < numActiveCols; ++i) {
                if (vertexGroundSet[i] == -1) continue;
                vertexGroundSet[outPos] = vertexGroundSet[i];
                vertexPosition[vertexGroundSet[outPos]] = outPos;
                ++outPos;
            }
            numActiveCols -= numFixed;
        }
        vertexGroundSet.resize(numActiveCols);
        symmetries.permutationColumns = vertexGroundSet;
        symmetries.columnPosition.assign(numCol, -1);
        for (int i = 0; i < numActiveCols; ++i) symmetries.columnPosition[vertexGroundSet[i]] = i;
        symmetries.permutations.resize((size_t)symmetries.numPerms * numActiveCols);
    }
};

// ---------------------------------------------------------------- checks
// sigma (a full column map) keeps the model with bounds lb, ub: costs,
// bounds and integrality, and every row r's image {(sigma(j), a_rj)} is a
// row with the same sides (within tol)
class SymmetryChecker {
public:
    SymmetryChecker(const MipModel& P, const double* lb, const double* ub, double tol = 1e-9)
        : P_(P), lb_(lb), ub_(ub), tol_(tol) {
        for (int r = 0; r < P.m; ++r) {
            std::vector<int> cols(P.col.begin() + P.rstart[r], P.col.begin() + P.rstart[r + 1]);
            std::sort(cols.begin(), cols.end());
            buckets_[key(cols)].push_back(r);
        }
    }
    bool check(const std::vector<int>& sigma) const {
        const int n = P_.n;
        auto same = [&](double a, double b) {
            if (a == b) return true;
            if (!std::isfinite(a) || !std::isfinite(b)) return false;
            return std::fabs(a - b) <= tol_ * (1.0 + std::max(std::fabs(a), std::fabs(b)));
        };
        for (int j = 0; j < n; ++j) {
            const int k = sigma[j];
            if (k == j) continue;
            if (k < 0 || k >= n) return false;
            if (!same(P_.c[j], P_.c[k]) || !same(lb_[j], lb_[k]) || !same(ub_[j], ub_[k]) || P_.integer[j] != P_.integer[k])
                return false;
        }
        std::vector<std::pair<int, double>> img, tgt;
        std::vector<int> cols;
        for (int r = 0; r < P_.m; ++r) {
            bool moved = false;
            img.clear();
            for (int e = P_.rstart[r]; e < P_.rstart[r + 1]; ++e) {
                const int k = sigma[P_.col[e]];
                moved |= k != P_.col[e];
                img.push_back({k, P_.val[e]});
            }
            if (!moved) continue;
            std::sort(img.begin(), img.end());
            cols.clear();
            for (auto& [k, v] : img) cols.push_back(k);
            auto it = buckets_.find(key(cols));
            if (it == buckets_.end()) return false;
            bool found = false;
            for (int s : it->second) {
                if (!same(P_.row_lo[r], P_.row_lo[s]) || !same(P_.row_hi[r], P_.row_hi[s])) continue;
                if (P_.rstart[s + 1] - P_.rstart[s] != (int)img.size()) continue;
                tgt.clear();
                for (int e = P_.rstart[s]; e < P_.rstart[s + 1]; ++e) tgt.push_back({P_.col[e], P_.val[e]});
                std::sort(tgt.begin(), tgt.end());
                bool eq = true;
                for (size_t t = 0; t < img.size() && eq; ++t) eq = img[t].first == tgt[t].first && same(img[t].second, tgt[t].second);
                if (eq) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    }

private:
    static symdetail::u64 key(const std::vector<int>& cols) {
        symdetail::u64 h = 0x12345;
        for (int c : cols) h = symdetail::mix64(h ^ (symdetail::u64)(unsigned)c);
        return h;
    }
    const MipModel& P_;
    const double *lb_, *ub_;
    double tol_;
    std::unordered_map<symdetail::u64, std::vector<int>> buckets_;
};

// Detect and check. Empty when nothing is found, the search ran out of time
// before finding anything, or a check failed.
inline Symmetries detect_symmetries(const MipModel& P, const double* lb, const double* ub,
                                    const Budget& deadline, std::string* why = nullptr) {
    Symmetries S;
    if (P.n == 0) return S;
    SymmetryDetection D;
    D.load(P, lb, ub);
    if (!D.initialize()) {
        S.columnPosition.assign(P.n, -1);
        return S;
    }
    const auto t_run = std::chrono::steady_clock::now();
    D.run(S, deadline);
    if (std::getenv("FEDMIP_SYM_TRACE"))
        std::fprintf(stderr, "sym: search %.2fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t_run).count());
    if (S.empty()) return S;
    SymmetryChecker C(P, lb, ub);
    std::vector<int> sigma(P.n);
    // each check reads the whole model: counted, and within the budget
    // (neos-3402454-bohle, 9 M nonzeros: the orbitope checks ran 18 s past the limit)
    const long long check_work = 2LL * P.nnz() + P.n + P.m;
    auto out_of_budget = [&](const char* what) {
        add_work(check_work);
        if (!deadline.over()) return false;
        if (why) *why = what;
        return true;
    };
    const int L = (int)S.permutationColumns.size();
    for (int p = 0; p < S.numPerms; ++p) {
        std::iota(sigma.begin(), sigma.end(), 0);
        const int* perm = S.permutations.data() + (size_t)p * L;
        for (int i = 0; i < L; ++i) sigma[S.permutationColumns[i]] = perm[i];
        if (out_of_budget("generator checks out of budget")) return Symmetries{};
        if (!C.check(sigma)) {
            if (why) *why = "a generator failed its check";
            return Symmetries{};
        }
    }
    for (const Orbitope& O : S.orbitopes) {
        // adjacent column swaps generate every column permutation
        for (int j = 0; j + 1 < O.rowLength; ++j) {
            std::iota(sigma.begin(), sigma.end(), 0);
            for (int i = 0; i < O.numRows; ++i) sigma[O(i, j)] = O(i, j + 1), sigma[O(i, j + 1)] = O(i, j);
            if (out_of_budget("orbitope checks out of budget")) return Symmetries{};
            if (!C.check(sigma)) {
                if (why) *why = "an orbitope failed its check";
                return Symmetries{};
            }
        }
    }
    return S;
}

// ------------------------------------------------------------ in the tree
// Full orbitope fixing (HighsOrbitopeMatrix::orbitalFixingForFullOrbitope):
// over the orbitope's rows in the order the node's branchings first met them,
// the lexicographically minimal and maximal completions of the fixed
// entries; entries where they agree are fixed. Appends (col, value); false
// when no completion exists (the node is empty).
inline bool orbitope_fixing(const Orbitope& O, const std::vector<int>& rows, const double* lb, const double* ub,
                            std::vector<std::pair<int, double>>& fix) {
    const int R = (int)rows.size(), L = O.rowLength;
    if (R == 0 || L < 2) return true;
    std::vector<signed char> Mmin((size_t)R * L, -1);
    for (int j = 0; j < L; ++j)
        for (int i = 0; i < R; ++i) {
            const int c = O(rows[i], j);
            if (lb[c] == 1.0) Mmin[i + (size_t)j * R] = 1;
            else if (ub[c] == 0.0) Mmin[i + (size_t)j * R] = 0;
        }
    std::vector<signed char> Mmax = Mmin;
    signed char* minLast = Mmin.data() + (size_t)R * (L - 1);
    signed char* maxFirst = Mmax.data();
    for (int k = 0; k < R; ++k) {
        if (minLast[k] == -1) minLast[k] = 0;
        if (maxFirst[k] == -1) maxFirst[k] = 1;
    }
    auto i_fixed = [&](const signed char* c0, const signed char* c1) {
        for (int i = 0; i < R; ++i)
            if (c0[i] != -1 && c1[i] != -1 && c0[i] != c1[i]) return i;
        return R;
    };
    auto i_discr = [&](const signed char* c0, const signed char* c1, int i_f) {
        for (int i = i_f; i >= 0; --i)
            if (c0[i] != 0 && c1[i] != 1) return i;
        return -1;
    };
    bool infeasible = false;
    auto propagateColumns = [&](signed char* M, int jStart, int jEnd, int dir, signed char fixedVal, signed char fillAbove) {
        for (int j = jStart; j != jEnd; j += dir) {
            signed char* c0 = M + (size_t)j * R;
            signed char* c1 = c0 - (ptrdiff_t)dir * R;
            const signed char* first = dir < 0 ? c0 : c1;
            const signed char* second = dir < 0 ? c1 : c0;
            const int i_f = i_fixed(first, second);
            if (i_f == R) {
                for (int k = 0; k < R; ++k) {
                    const signed char isFree = c0[k] == -1;
                    c0[k] += (isFree & c1[k]) + isFree;
                }
            } else {
                const int i_d = i_discr(first, second, i_f);
                if (i_d == -1) {
                    infeasible = true;
                    return;
                }
                for (int k = 0; k < i_d; ++k) {
                    const signed char isFree = c0[k] == -1;
                    c0[k] += (isFree & c1[k]) + isFree;
                }
                c0[i_d] = fixedVal;
                for (int k = i_d + 1; k < R; ++k) c0[k] += fillAbove * (c0[k] == -1);
            }
        }
    };
    propagateColumns(Mmin.data(), L - 2, -1, -1, 1, 1);
    if (infeasible) return false;
    propagateColumns(Mmax.data(), 1, L, 1, 0, 2);
    if (infeasible) return false;
    for (int j = 0; j < L; ++j) {
        const signed char* cmax = Mmax.data() + (size_t)j * R;
        const signed char* cmin = Mmin.data() + (size_t)j * R;
        for (int i = 0; i < R; ++i) {
            if (cmin[i] != cmax[i]) break;
            const int c = O(rows[i], j);
            if (lb[c] == ub[c]) {
                if (lb[c] != (double)cmin[i]) return false;
                continue;
            }
            fix.push_back({c, (double)cmin[i]});
        }
    }
    return true;
}

// The orbits of the permutations that keep every stabilized position
// (HighsSymmetries::computeStabilizerOrbits): orbitCols grouped by orbit
// (orbitStarts), binary columns of the root domain in orbits of 2 or more.
struct StabilizerOrbits {
    std::vector<int> orbitCols, orbitStarts;
};
inline StabilizerOrbits stabilizer_orbits(const Symmetries& S, const std::vector<int>& stabilized, const MipModel& P,
                                          const double* root_lb, const double* root_ub) {
    StabilizerOrbits so;
    const int L = (int)S.permutationColumns.size();
    if (S.numPerms == 0 || L == 0) return so;
    symdetail::DisjointSets ds;
    ds.reset(L);
    for (int p = 0; p < S.numPerms; ++p) {
        const int* perm = S.permutations.data() + (size_t)p * L;
        bool keeps = true;
        for (int i : stabilized)
            if (perm[i] != S.permutationColumns[i]) {
                keeps = false;
                break;
            }
        if (!keeps) continue;
        for (int j = 0; j < L; ++j)
            if (perm[j] != S.permutationColumns[j]) ds.merge(j, S.columnPosition[perm[j]]);
    }
    std::vector<std::pair<int, int>> oc;   // (orbit, column)
    for (int i = 0; i < L; ++i) {
        const int c = S.permutationColumns[i];
        if (!P.integer[c] || root_lb[c] != 0.0 || root_ub[c] != 1.0) continue;
        const int o = ds.get(i);
        if (ds.set_size(o) > 1) oc.push_back({o, c});
    }
    std::sort(oc.begin(), oc.end());
    for (size_t k = 0; k < oc.size(); ++k) {
        if (k == 0 || oc[k].first != oc[k - 1].first) so.orbitStarts.push_back((int)so.orbitCols.size());
        so.orbitCols.push_back(oc[k].second);
    }
    so.orbitStarts.push_back((int)so.orbitCols.size());
    return so;
}

// Orbital fixing (StabilizerOrbits::orbitalFixing): an orbit with a fixed
// column gets every column fixed to that value. Appends (col, value); false
// when an orbit holds columns fixed to both values (the node is empty).
inline bool orbital_fixing(const StabilizerOrbits& so, const double* lb, const double* ub,
                           std::vector<std::pair<int, double>>& fix) {
    const int no = (int)so.orbitStarts.size() - 1;
    for (int i = 0; i < no; ++i) {
        int fixcol = -1;
        for (int j = so.orbitStarts[i]; j < so.orbitStarts[i + 1]; ++j)
            if (lb[so.orbitCols[j]] == ub[so.orbitCols[j]]) {
                fixcol = so.orbitCols[j];
                break;
            }
        if (fixcol < 0) continue;
        const double v = lb[fixcol] == 1.0 ? 1.0 : 0.0;
        for (int j = so.orbitStarts[i]; j < so.orbitStarts[i + 1]; ++j) {
            const int c = so.orbitCols[j];
            if (lb[c] == ub[c]) {
                if (lb[c] != v) return false;
                continue;
            }
            fix.push_back({c, v});
        }
    }
    return true;
}

}  // namespace fedmip
