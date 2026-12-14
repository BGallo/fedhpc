// Shortest-path pricing kernels for the benchmark reference implementations.
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
const double inf = std::numeric_limits<double>::infinity();
struct Label {
    double value = inf;
    std::uint64_t seen = 0;
    int last = -1;
    int predecessor = -1;
    int rank = 0;
    int arc = -1;
};

void insert(Label value, std::array<Label, 2>& labels, bool elementary) {
    if (elementary) {
        if (value.value < labels[0].value) labels[0] = value;
        return;
    }
    if (value.last == labels[0].last) {
        if (value.value < labels[0].value) labels[0] = value;
    } else if (value.value < labels[0].value) {
        labels[1] = labels[0];
        labels[0] = value;
    } else if (value.value < labels[1].value) {
        labels[1] = value;
    }
}
}

extern "C" double kramer_price(
    int source, int sink, const int* first, const int* end,
    const int* job, const int* idle, const double* cost,
    const int* lo, const int* hi, bool elementary, int* path, int* length) {
    std::vector<std::array<Label, 2>> labels(sink + 1);
    labels[source][0].value = 0;
    for (int t = source; t < sink; ++t) {
        for (int k = 0; k < (elementary ? 1 : 2); ++k) {
            Label current = labels[t][k];
            if (current.value == inf) continue;
            current.predecessor = t;
            current.rank = k;
            current.arc = -1;
            if (idle[t] > t) insert(current, labels[idle[t]], elementary);
        }
        for (int a = first[t]; a < first[t + 1]; ++a) {
            const int j = job[a];
            if (t < lo[j] || t > hi[j]) continue;
            const int k = !elementary && labels[t][0].last == j ? 1 : 0;
            Label candidate = labels[t][k];
            if (candidate.value == inf) continue;
            const std::uint64_t bit = std::uint64_t{1} << j;
            if (elementary && (candidate.seen & bit)) continue;
            candidate.value += cost[a];
            candidate.seen |= bit;
            candidate.last = j;
            candidate.predecessor = t;
            candidate.rank = k;
            candidate.arc = a;
            insert(candidate, labels[end[a]], elementary);
        }
    }
    *length = 0;
    int t = sink, k = 0;
    while (labels[t][k].predecessor >= 0) {
        const Label& label = labels[t][k];
        if (label.arc >= 0) path[(*length)++] = label.arc;
        t = label.predecessor;
        k = label.rank;
    }
    return labels[sink][0].value;
}

extern "C" double predecessor_price(
    int n, int source, int sink, const int* first, const int* end,
    const double* cost, const unsigned char* blocked, double* forward,
    double* backward, int* path, int* length) {
    std::vector<int> parent(n, -1), tail(n, -1);
    for (int t = 0; t < n; ++t) forward[t] = backward[t] = inf;
    forward[source] = 0;
    for (int t = source; t < sink; ++t) {
        if (forward[t] == inf) continue;
        for (int a = first[t]; a < first[t + 1]; ++a) {
            if (blocked[a]) continue;
            const double value = forward[t] + cost[a];
            if (value < forward[end[a]]) {
                forward[end[a]] = value;
                parent[end[a]] = a;
                tail[end[a]] = t;
            }
        }
    }
    backward[sink] = 0;
    for (int t = sink - 1; t >= source; --t) {
        for (int a = first[t]; a < first[t + 1]; ++a) {
            if (blocked[a]) continue;
            const double value = backward[end[a]] + cost[a];
            if (value < backward[t]) backward[t] = value;
        }
    }
    *length = 0;
    for (int t = sink; parent[t] >= 0; t = tail[t]) path[(*length)++] = parent[t];
    return forward[sink];
}
