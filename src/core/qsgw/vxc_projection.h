#pragma once
#include "../../math/matrix_m.h"
#include "../meanfield.h"

namespace librpa_int
{
namespace qsgw
{
enum class VxcBasis
{
    Nao,
    State,
};

// The covariant AO matrix includes every spinor block. Its row/column order
// is ao * n_spinor + spinor, matching the complete reference coefficients.
Matz project_vxc_nao_to_fixed_basis(const Matz& vxc_nao,
                                    const MeanField& reference,
                                    int spin,
                                    int kpoint);

// Recompute one projected entry in the original nested-loop summation order.
// Used only as a whole-context fallback when validating saved checkpoints written before BLAS projection.
cplxdb project_vxc_nao_entry_legacy_order(const Matz& vxc_nao,
                                          const MeanField& reference,
                                          int spin,
                                          int kpoint,
                                          int bra,
                                          int ket);

Matz prepare_vxc_in_fixed_state_basis(const Matz& input,
                                      VxcBasis basis,
                                      const MeanField& reference,
                                      int spin,
                                      int kpoint);

} // namespace qsgw
} // namespace librpa_int
