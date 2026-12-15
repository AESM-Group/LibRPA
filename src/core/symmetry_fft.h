#pragma once

#include <functional>
#include "symmetry_context.h"

namespace librpa_int
{
// Gather and symmetrize once per representative. Only the current target
// pair needs a full mesh of rotated complex blocks for its inverse FFT.
class SymmetryFFT
{
    struct Star;
    std::vector<Star> stars;
    const SymmetryContext& ctx;
    const PeriodicBoundaryData& pbc;
    const std::vector<SpeciesBasisLayout>& layouts;
    const std::map<atom_t, std::size_t>& sizes;
    const std::set<atpair_t>& pairs;
    symmetry_kstar_member_kfrac_targets_t targets;
    std::vector<Vector3_Order<double>> qs;

public:
    SymmetryFFT(const SymmetryContext& ctx, const PeriodicBoundaryData& pbc,
                const std::vector<SpeciesBasisLayout>& layouts,
                const std::map<atom_t, std::size_t>& sizes, const std::set<atpair_t>& pairs);
    ~SymmetryFFT();

    void append(const SymmetryKStarGridMappingEntry& mapping,
                symmetry_atom_block_matrix_map_t&& blocks);
    void transform(const std::vector<Vector3_Order<int>>& cells,
                   const std::function<void(atom_t, atom_t, const Vector3_Order<int>&,
                                            const ComplexMatrix&)>& store);
};
}  // namespace librpa_int
