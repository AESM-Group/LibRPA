#pragma once

#include "../math/spatial_fft.h"
#include "atom.h"

namespace librpa_int
{
// Serial LibRI builders normally stream one dense AO matrix at a time.
// Only stage a full mesh when the temporary matrices fit in 64 MiB.
inline std::vector<Vector3_Order<int>> batch_mean_field_cells(
    const std::map<Vector3_Order<int>, std::vector<atpair_t>> &requests,
    const std::vector<Vector3_Order<double>> &ks, int nao)
{
    constexpr std::size_t max_values = 64 * 1024 * 1024 / sizeof(std::complex<double>);
    if (ks.size() <= 1 || requests.size() != ks.size() || nao <= 0 ||
        ks.size() > max_values / nao / nao || !SpatialFFT::mesh_period(ks))
        return {};
    std::vector<Vector3_Order<int>> cells;
    for (const std::pair<const Vector3_Order<int>, std::vector<atpair_t>> &request : requests)
        cells.push_back(request.first);
    return cells;
}
}  // namespace librpa_int
