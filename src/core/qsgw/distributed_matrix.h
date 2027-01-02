#pragma once

#include <cstddef>
#include <vector>

#include "../../mpi/base_mpi.h"
#include "matrix_map.h"

namespace librpa_int
{
namespace qsgw
{

constexpr int SPIN_K_BROADCAST_PANEL_CAP = (16u << 20) / sizeof(cplxdb);

struct SpinKBroadcastBatch
{
    int begin = 0;
    int end = 0;
    int elements = 0;
};

struct SpinKBroadcastStats
{
    std::vector<int> payload_counts;
    std::size_t panel_elements = 0;
};

// Partition ordered block element counts into batched panels (up to cap) and direct transfers.
std::vector<SpinKBroadcastBatch> plan_spin_k_broadcast_batches(
    const std::vector<int>& block_elements, int cap = SPIN_K_BROADCAST_PANEL_CAP);

void broadcast_spin_k_matrix_map(SpinKMatrixMap& values,
                                 int root,
                                 const MpiCommHandler& communicator,
                                 SpinKBroadcastStats* stats = nullptr);

} // namespace qsgw
} // namespace librpa_int
