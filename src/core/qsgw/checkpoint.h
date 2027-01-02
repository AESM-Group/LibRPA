#pragma once
#include <string>

#include "../ri.h"
#include "distributed_matrix.h"
#include "headwing_velocity.h"
#include "iteration_trace.h"
namespace librpa_int::qsgw
{
struct CheckpointContext
{
    const MeanField& reference;
    const MeanField* band_reference;
    const std::vector<Vector3_Order<double>>& kpoints;
    const std::vector<Vector3_Order<double>>& band_kpoints;
    const std::vector<double>& k_weights;
    const SpinKMatrixMap& dft_vxc;
    const SpinKMatrixMap& dft_vxc_band;
    int cut_mode;
    int unoccupied_keep;
    double cut_shift_ha;
    double mixing_beta;
    int nfreq;
    int head_mode;
    std::string velocity_mode = "reference";
    const HeadwingAoOperators* ao_operators = nullptr;
    const VelocityMatrix* reference_velocity = nullptr;
    const Vector3_Order<int>* velocity_period = nullptr;
    const Matrix3* velocity_lattice = nullptr;
    // Non-null together enables fixed-DFT-density Hartree feedback. Bind the
    // physical kernel and unwrapped fit, rather than input filenames.
    const Matz* hartree_coulomb_q0 = nullptr;
    const Cs_LRI* hartree_cs_raw = nullptr;
    int hartree_bvk_remap = 0;
    const AtomPairBvKRemap<atom_t>* hartree_remap = nullptr;
    bool hartree_inner = false;
    // Optional raw AO Vxc inputs used solely as a whole-context legacy-order
    // fallback when validating saved checkpoints written before BLAS projection.
    const SpinKMatrixMap* dft_vxc_nao = nullptr;
    const SpinKMatrixMap* dft_vxc_band_nao = nullptr;
    const MeanField* dft_vxc_source_reference = nullptr;
    const std::vector<int>* dft_vxc_expanded_source_k = nullptr;
    const std::vector<bool>* dft_vxc_expanded_antiunitary = nullptr;
};

IterationSummary read_qsgw_checkpoint(const std::string&, const CheckpointContext&, MeanField&,
                                      MeanField*, SpinKMatrixMap&, SpinKMatrixMap&);
void write_qsgw_checkpoint(const std::string&, const CheckpointContext&, const IterationSummary&,
                           const MeanField&, const MeanField*, const SpinKMatrixMap&,
                           const SpinKMatrixMap&);
void broadcast_checkpoint_meanfield(MeanField&, const MpiCommHandler&);
}  // namespace librpa_int::qsgw
