#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace librpa::reader
{
struct CsReadBlock
{
    std::array<int,5> key; // I, J, physical R
    std::uint64_t bytes;
};

// The file reader can collocate translations without transferring any tensors.
// Equal residues identify the same BvK cell for both positive and negative R.
inline std::vector<int> periodic_Cs_owners(const std::vector<CsReadBlock>& blocks,
                                          const std::array<int,3>& period, int nranks)
{
    using Key = std::array<int,5>;
    if (nranks <= 1 || std::any_of(period.begin(), period.end(), [](int n) { return n <= 0; }))
        return {};
    std::set<Key> physical;
    std::map<Key,std::uint64_t> group_bytes;
    auto periodic_key = [&](Key key) {
        for (int i = 0; i < 3; ++i)
        {
            int& x = key[i+2];
            x %= period[i];
            if (x < 0) x += period[i];
        }
        return key;
    };
    for (const auto& block : blocks)
    {
        // Repeated physical keys use the original reader's ownership semantics.
        if (!physical.insert(block.key).second) return {};
        auto& size = group_bytes[periodic_key(block.key)];
        if (size > std::numeric_limits<std::uint64_t>::max() - block.bytes)
            throw std::overflow_error("Cs group byte count exceeded uint64");
        size += block.bytes;
    }
    if (physical.size() == group_bytes.size()) return {};

    std::vector<std::pair<Key,std::uint64_t>> groups(group_bytes.begin(), group_bytes.end());
    std::sort(groups.begin(), groups.end(), [](const auto& a, const auto& b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    // Place the largest groups first on the least-loaded ranks. Physical-key
    // and rank tie breaks keep the result independent of directory traversal.
    std::set<std::pair<std::uint64_t,int>> loads;
    for (int rank = 0; rank < nranks; ++rank) loads.emplace(0, rank);
    std::map<Key,int> owners;
    for (const auto& group : groups)
    {
        const auto [load, rank] = *loads.begin();
        loads.erase(loads.begin());
        if (load > std::numeric_limits<std::uint64_t>::max() - group.second)
            throw std::overflow_error("Cs rank byte count exceeded uint64");
        loads.emplace(load + group.second, rank);
        owners.emplace(group.first, rank);
    }
    std::vector<int> assignment;
    assignment.reserve(blocks.size());
    for (const auto& block : blocks) assignment.push_back(owners.at(periodic_key(block.key)));
    return assignment;
}
}
