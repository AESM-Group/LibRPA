#pragma once

#include <string>
#include <vector>

#include "../math/vector3_order.h"
#include "testutils.h"

// Keep the target under test at the same index (and hence with the same
// wave functions). Moving only its partner off the mesh forces a direct sum.
template <class Matrices, class Project, class Compare>
void check_shifted_projections(const std::string &timer, const Matrices &result,
                               Project project, Compare compare)
{
    using Points = std::vector<librpa_int::Vector3_Order<double>>;
    const Points mesh{{1. / 16, 0, 0}, {-7. / 16, 0, 0}};
    require_fft_path(timer, [&] { project(mesh); });
    const auto fft = result.at(0);
    for (int ik = 0; ik < 2; ++ik)
    {
        Points direct = mesh;
        direct[1 - ik].x = .3;
        require_fft_path(timer, [&] { project(direct); }, false);
        compare(fft.at(ik), result.at(0).at(ik));
    }
}
