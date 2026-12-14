#pragma once

#include "atom.h"
#include "pbc.h"
#include "../math/complexmatrix.h"
#include "../math/matrix_m.h"
#include "../math/lapack_connector.h"
#include <algorithm>
#include <vector>

namespace librpa_int::gw_repro
{
// Assign the Cartesian product I x J exactly once, even when a
// communicator has idle ranks. The sender keeps no partial R sum.
template<class Owners>
inline void distribute_pairs(Owners &owners, int atoms, int ranks, int rank)
{
    owners.first.clear();
    owners.second.clear();
    if (atoms <= 0 || ranks <= 0) return;
    const int rows = std::min(atoms, ranks);
    const int cols = std::min(atoms, ranks / rows);
    if (rank >= rows * cols) return;
    for (int a = 0; a < atoms; ++a)
    {
        if (a % rows == rank / cols) owners.first.insert(a);
        if (a % cols == rank % cols) owners.second.insert(a);
    }
}

// A cell can have several equally close images. Assign the weight before
// multiplying by the phase, then iterate over the remapped cells in key
// order on both replicated and k-distributed wavefunction paths.
template <class Source, class Destination>
void shift_bvk(const Source &source, Destination &dest, const atpair_t &pair,
               const AtomPairBvKRemap<atom_t> &remap)
{
    for (const auto &[cell, mat] : source)
    {
        const auto *images = remap.find_R_bvk(pair, cell);
        if (!images || images->empty())
        {
            dest[cell] = mat;
        }
        else if (images->size() == 1)
        {
            dest[images->front()] = mat;
        }
        else
        {
            const double weight = 1.0 / static_cast<double>(images->size());
            for (const auto &image : *images)
            {
                auto weighted = mat.copy();
                weighted *= weight;
                auto [it, inserted] = dest.emplace(image, weighted);
                if (!inserted) it->second += weighted;
            }
        }
    }
}

// On the irreducible mesh the replicated route uses row-major dense
// GEMMs. Use the same operands, transpose flags and multiplication order
// on the owner of a small k-local tile within the k-point group.
inline void project_ibz_tile(const cplxdb *bra, const cplxdb *ket, const Matz &ao,
                             Matz &ks, int n_aos, int n_bands, bool exchange)
{
    ComplexMatrix left(n_bands, n_aos, false);
    ComplexMatrix right(n_aos, n_bands, false);
    ComplexMatrix block(n_aos, n_aos, false);
    for (int i = 0; i < n_aos; ++i)
    {
        for (int b = 0; b < n_bands; ++b)
        {
            left(b, i) = std::conj(bra[b * n_aos + i]);
            right(i, b) = ket[b * n_aos + i];
        }
        for (int j = 0; j < n_aos; ++j) block(i, j) = ao(i, j);
    }
    const auto projected = left * block * right;
    for (int i = 0; i < n_bands; ++i)
        for (int j = 0; j < n_bands; ++j)
            ks(i, j) = exchange ? -projected(i, j) : projected(i, j);
}

// On a full mesh the reference uses a column-major projection with
// an explicit conjugated bra. Keeping the transpose flags identical
// matters even for a single rank (e.g. 5x5 complex kernels).
inline void project_full_tile(const cplxdb *bra, const cplxdb *ket, const Matz &ao,
                              Matz &work, Matz &ks, int n_aos, int n_bands, bool exchange)
{
    const bool same = bra == ket;
    const bool conjugate_ket = same || exchange;
    std::vector<cplxdb> left(n_aos * n_bands), right;
    if (!same) right.resize(left.size());
    for (int i = 0; i < n_aos; ++i)
        for (int b = 0; b < n_bands; ++b)
        {
            const int src = b * n_aos + i;
            const int dst = i * n_bands + b;
            left[dst] = std::conj(bra[src]);
            if (!same) right[dst] = conjugate_ket ? std::conj(ket[src]) : ket[src];
        }
    LapackConnector::gemm_f('N', 'N', n_bands, n_aos, n_aos, 1.0, left.data(), n_bands,
                            ao.ptr(), n_aos, 0.0, work.ptr(), n_bands);
    LapackConnector::gemm_f('N', conjugate_ket ? 'C' : 'T', n_bands, n_bands, n_aos,
                            exchange ? -1.0 : 1.0, work.ptr(), n_bands,
                            same ? left.data() : right.data(), n_bands, 0.0, ks.ptr(), n_bands);
}

} // namespace librpa_int::gw_repro
