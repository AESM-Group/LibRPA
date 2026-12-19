#pragma once

#include "../math/matrix_m.h"
#include "../math/spatial_fft.h"
#include "atom.h"
#include "pbc.h"

namespace librpa_int
{
// EXX and Sigma_c project rank-local R blocks before routing (I,J,ik).
// Keep the actual remapped translations for the phase on shifted meshes.
template <class Matrix>
void project_bvk_pair(SpatialFFT &fft, const AtomPairBvKRemap<atom_t> &remap,
                      const atpair_t &ij, const std::map<Vector3_Order<int>, Matrix> &blocks,
                      int ni, int nj, int nk, std::map<std::pair<atom_t, int>, Matz> &out)
{
    std::vector<Vector3_Order<int>> cells;
    std::vector<const typename Matrix::type *> src;
    std::vector<Matrix> converted;
    for (const std::pair<const Vector3_Order<int>, Matrix> &entry : blocks)
    {
        const Vector3_Order<int> &r = entry.first;
        const Matrix &block = entry.second;
        if (block.nr() != ni || block.nc() != nj)
            throw std::invalid_argument("BvK matrix shape differs from the AO block");
        const typename AtomPairBvKRemap<atom_t>::R_remap_type *images = remap.find_R_bvk(ij, r);
        const std::size_t count = images && !images->empty() ? images->size() : 1;
        const typename Matrix::type *data = block.ptr();
        if (block.is_col_major() || count > 1)
        {
            Matrix &copy = converted.emplace_back(block.copy());
            copy.swap_to_row_major();
            if (count > 1) copy *= 1. / count;
            data = copy.ptr();
        }
        if (images && !images->empty())
            cells.insert(cells.end(), images->begin(), images->end());
        else
            cells.push_back(r);
        src.insert(src.end(), count, data);
    }
    std::vector<cplxdb *> dst;
    for (int ik = 0; ik < nk; ++ik)
    {
        Matz &block = out[{ij.second, ik}];
        block = Matz(ni, nj, MAJOR::ROW);
        dst.push_back(block.ptr());
    }
    fft.r_to_q(cells, src, dst, static_cast<std::size_t>(ni) * nj, 1.);
}
}  // namespace librpa_int
