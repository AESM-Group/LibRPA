#pragma once

#include <algorithm>
#include <map>
#include <set>
#include <utility>
#include <stdexcept>
#include <vector>
#include "../math/spatial_fft.h"
#include "symmetry_types.h"
#include "pbc.h"

namespace librpa_int
{
// Collect each rotated q-star member once. Reuse its private row-major
// blocks for R output, releasing each pair as soon as it has been emitted.
class SymmetryFFT
{
    std::vector<Vector3_Order<double>> qs;
    std::vector<symmetry_atom_block_matrix_map_t> members;

public:
    void append(const Vector3_Order<double> &q, symmetry_atom_block_matrix_map_t &&blocks)
    {
        qs.push_back(q);
        members.push_back(std::move(blocks));
    }

    template <class Store>
    void transform(const PeriodicBoundaryData &pbc, const std::vector<Vector3_Order<int>> &cells,
                   const std::set<atpair_t> &pairs, const std::map<atom_t, std::size_t> &sizes,
                   Store store)
    {
        if (pairs.empty()) return;
        SpatialFFT fft(SpatialFFT::Kind::q_to_r, pbc.period_array, pbc.latvec, qs);
        for (const auto &[i, j] : pairs)
        {
            const int nr = sizes.at(i), nc = sizes.at(j);
            std::vector<ComplexMatrix> blocks(std::max(qs.size(), cells.size()));
            std::vector<SpatialFFT::QSource> src;
            std::vector<std::complex<double> *> dst;
            for (std::size_t k = 0; k < qs.size(); ++k)
            {
                auto &block = blocks[k];
                block = std::move(members[k][i][j]);
                if (block.c && (block.nr != nr || block.nc != nc))
                    throw std::invalid_argument("Inconsistent q-star block dimensions");
                src.push_back({block.c, false});
            }
            for (std::size_t k = 0; k < cells.size(); ++k)
            {
                if (!blocks[k].c) blocks[k].create(nr, nc);
                dst.push_back(blocks[k].c);
            }
            fft.q_to_r(cells, src, dst, std::size_t(nr) * nc);
            for (std::size_t k = 0; k < cells.size(); ++k)
                store(i, j, cells[k], blocks[k]);
        }
    }
};
}  // namespace librpa_int
