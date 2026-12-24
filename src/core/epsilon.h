#pragma once
#include <complex>
#include <map>
#include <string>
#include <vector>

#include "../math/matrix_m.h"
#include "../mpi/base_blacs.h"
#include "atom.h"
#include "atomic_basis.h"
#include "chi0.h"
#include "dielecmodel.h"
#include "pbc.h"
#include "qpoint_view.h"
#include "ri.h"
#include "symmetry_context.h"

namespace librpa_int {

bool strict_2d_complete_wc_requested(bool replace_w_head, int option_dielect_func,
                                     bool use_2d_dielectric);
void validate_strict_2d_complete_wc_runtime(bool strict_2d_requested, bool headwing_data_available,
                                            bool strict_2d_metadata_configured);
bool use_strict_2d_complete_wc_gamma_route(bool replace_w_head, int option_dielect_func,
                                           bool use_2d_dielectric, bool gamma_point,
                                           bool headwing_data_available);
//! Largest-eigenvalue vector of the real Gamma s-Coulomb block, zero-padded
//! to the full ABF space. Uses the upper triangle; desc=nullptr means dense.
//! Requires l-shell metadata, including all s shells regardless of monopole.
std::vector<double> compute_gamma_s_head_vector(
    const AtomicBasis &basis, const matrix_m<std::complex<double>> &coulomb,
    const ArrayDesc *desc = nullptr);

struct CorrEnergy
{
    enum type { RPA, MP2 };
    type etype;
    cplxdb value;
    std::map<Vector3_Order<double>, cplxdb> qcontrib;
};

ComplexMatrix build_dense_symmetry_hermitian_matrix_from_local_blocks(
    const symmetry_atom_block_matrix_map_t &local_blocks, const std::map<atom_t, size_t> &atom_nabf,
    bool hermitize_diagonal_atom_blocks);

CorrEnergy compute_RPA_correlation(LibrpaParallelRouting routing, const Chi0 &chi0, const atpair_k_cplx_mat_t &coulmat);

CorrEnergy compute_RPA_correlation_blacs_2d(Chi0 &chi0, atpair_k_cplx_mat_t &coulmat,
                                            const std::vector<atpair_t> &local_atpair,
                                            const BlacsCtxtHandler &blacs_h,
                                            const RpaHeadwingSettings &headwing_settings = {},
                                            diele_func *df_headwing = nullptr);
CorrEnergy compute_RPA_correlation_blacs_2d_gamma_only(Chi0 &chi0, atpair_k_cplx_mat_t &coulmat,
                                                       const std::vector<atpair_t> &local_atpair,
                                                       const BlacsCtxtHandler &blacs_h, bool use_gpu_replace_scalapack = false,
                                                       const std::string &linear_algorithm = "scalapack");

std::map<double, std::map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> compute_Pi_q(
    const Chi0 &chi0, const atpair_k_cplx_mat_t &coulmat);
std::map<double, std::map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> compute_Pi_q_MPI(
    const Chi0 &chi0, const atpair_k_cplx_mat_t &coulmat);

atom_mapping<ComplexMatrix>::pair_t_old gather_vq_row_q(const AtomicBasis &atbasis_abf,
                                                        const MpiCommHandler &comm_h, const int &I,
                                                        const atpair_k_cplx_mat_t &coulmat,
                                                        const Vector3_Order<double> &ik_vec);

// Allocation-free projections through the leading retained Coulomb columns.
// matrix is overwritten; scratch must not alias matrix/eigenvectors. All
// storage follows desc's owning backend. Complete-Wc conventions are external.
void project_to_retained_coulomb_basis(std::complex<double>* matrix,
    const std::complex<double>* eigenvectors, std::complex<double>* scratch,
    int retained, const ArrayDesc& desc);
void project_from_retained_coulomb_basis(std::complex<double>* matrix,
    const std::complex<double>* eigenvectors, std::complex<double>* scratch,
    int retained, const ArrayDesc& desc);

//! Collectively reject local W tiles beyond matrix_m's int indexing limit.
//! Checks descriptor dimensions only; no matrix storage is allocated.
void validate_wc_local_matrix_size(const ArrayDesc &desc, const MpiCommHandler &dataset_comm);

template <typename T>
using WcFreqQ = std::map<double, std::map<Vector3_Order<double>, matrix_m<T>>>;

struct WcFreqQResult
{
    WcFreqQ<double> real_q;
    WcFreqQ<std::complex<double>> complex_q;
};

//! Only eligible scalar single-Gamma real-basis calculations populate real_q.
//! Spinor, multi-k, full head/wing and symmetry-restored calculations populate complex_q.
//! Imaginary-frequency scalar head targets are real, matching the public dielectric input.
WcFreqQResult compute_Wc_freq_q(
    Chi0 &chi0, const atpair_k_cplx_mat_t &coulmat_eps, const atpair_k_cplx_mat_t &coulmat_wc,
    double sqrt_coulomb_threshold, const bool replace_w_head, int option_dielect_func,
    const std::vector<double> &epsmac_LF_imagfreq, diele_func *df_headwing,
    const BlacsCtxtHandler &blacs_h, const librpa_int::ArrayDesc &ad, bool debug = false,
    const char *output_dir = ".",
    bool use_gpu_replace_scalapack = false, const std::string &eigensolver_method = "scalapack",
    const std::string &linear_algorithm = "scalapack");

void unfold_Wc_freq_q_blacs(
    std::map<double, std::map<Vector3_Order<double>, Matz>> &Wc_freq_q,
    std::map<Vector3_Order<double>, ComplexMatrix> &sinvS,
    const std::vector<Vector3_Order<double>> &qlist,
    const BlacsCtxtHandler &blacs_h,
    const librpa_int::ArrayDesc &desc_small,
    const librpa_int::ArrayDesc &desc_full);

// Restore symmetry-reduced W(q) before the compressed atom-pair route consumes
// an explicitly full input q grid. The dense route uses the same rotation.
std::map<Vector3_Order<double>, Matz> restore_symmetry_dense_wq_map(
    const std::map<Vector3_Order<double>, Matz> &Wq_rep_map, const PeriodicBoundaryData &pbc,
    const SymmetryQPointView &qpoint_view, const SymmetryContext &symmetry_context,
    const AtomicBasis &atbasis_Wc, const ArrayDesc &ad_Wc);

//! Fourier transform screened Coulomb in q-space to R-space, but still in frequency domain
std::map<double, std::map<Vector3_Order<int>, Matz>> FT_Wc_freq_q(
    const MpiCommHandler &comm_h,
    std::map<double, std::map<Vector3_Order<double>, Matz>> &Wc_freq_q,
    const PeriodicBoundaryData &pbc, bool remove_freq_q = true,
    const SymmetryQPointView *qpoint_view = nullptr,
    const SymmetryContext *symmetry_context = nullptr,
    const AtomicBasis *atbasis_Wc = nullptr,
    const ArrayDesc *ad_Wc = nullptr);

//! Check both map keys collectively before building or transforming Wc.
void validate_wc_transform_grid(const TFGrids &tfg, MPI_Comm comm);

//! Dense Wc(q,iw) -> complex Wc(R,tau).
std::map<double, std::map<Vector3_Order<int>, Matz>> CT_FT_Wc_freq_q(
    const MpiCommHandler &comm_h,
    std::map<double, std::map<Vector3_Order<double>, Matz>> &Wc_freq_q,
    const PeriodicBoundaryData &pbc, const TFGrids &tfg, bool remove_freq_q = true,
    bool output_wc_rf = false, int ifreq_output_wc_start = 0,
    int ifreq_output_wc_end = -1, bool output_wc_rf_atom_pair = false,
    const std::string &output_dir = ".", const ArrayDesc *ad_Wc = nullptr,
    const AtomicBasis *atbasis_Wc = nullptr,
    const SymmetryQPointView *qpoint_view = nullptr,
    const SymmetryContext *symmetry_context = nullptr);

//! Cosine-transform real Gamma Wc at R=0, consuming the frequency tiles.
std::map<double, std::map<Vector3_Order<int>, Matd>> CT_Wc_gamma_real(
    std::map<double, std::map<Vector3_Order<int>, Matd>> &Wc_freq_R,
    const PeriodicBoundaryData &pbc, const TFGrids &tfg, bool output_wc_rf,
    int ifreq_output_wc_start, int ifreq_output_wc_end, bool output_wc_rf_atom_pair,
    const std::string &output_dir, const ArrayDesc &ad_Wc, const AtomicBasis &atbasis_Wc);

//! Dense Wc(q,iw) -> real Wc(R,tau), consuming Wc_freq_q.
std::map<double, std::map<Vector3_Order<int>, Matd>> CT_FT_Wc_freq_q_real(
    const MpiCommHandler &comm_h,
    std::map<double, std::map<Vector3_Order<double>, Matz>> &Wc_freq_q,
    const PeriodicBoundaryData &pbc, const TFGrids &tfg,
    const ArrayDesc *ad_Wc = nullptr,
    const AtomicBasis *atbasis_Wc = nullptr,
    const SymmetryQPointView *qpoint_view = nullptr,
    const SymmetryContext *symmetry_context = nullptr);

// @brief Fourier transform screened Coulomb Wc(q,w) -> Wc(R,w) -> W(R,t)
// @details transform step by step to output Wc_freq_R, and return full atom-pair matrix
// @attention CT_FT_Wc_freq_q only return upper atom-pair, but final Wc_libri should be same
std::map<double, atom_mapping<std::map<Vector3_Order<int>, matrix_m<std::complex<double>>>>::pair_t_old>
CT_FT_Wc_q2R_freq2time(
    const MpiCommHandler &comm_h,
    const AtomicBasis &atbasis_abf,
    std::map<double,
        atom_mapping<std::map<Vector3_Order<double>, matrix_m<cplxdb>>>::pair_t_old>
        &Wc_freq_q,  // upper atom-pair input
    const TFGrids &tfg, const PeriodicBoundaryData &pbc, const std::vector<Vector3_Order<int>> &Rlist,
    const std::string &output_dir);

/// @brief Wc(q,w) -> Wc(q,t). Move the input map to reuse its tiles.
std::map<double, atom_mapping<std::map<Vector3_Order<double>, matrix_m<std::complex<double>>>>::pair_t_old>
CT_Wc_freq2time_q(
    const MpiCommHandler &comm_h,
    const AtomicBasis &atbasis_abf,
    std::map<double,
              atom_mapping<std::map<Vector3_Order<double>, matrix_m<cplxdb>>>::pair_t_old>
        Wc_freq_q,
    const TFGrids &tfg, const int &n_kpoints, const std::vector<Vector3_Order<int>> &Rlist,
    const std::vector<Vector3_Order<double>> &qlist);

/// @brief Wc(q,w) -> Wc(R,w) or Wc(q,t) -> Wc(R,t). Move the map to allow reuse of private blocks.
/// Move in the previous output to reuse its row-major blocks after all readers finish.
atom_mapping<std::map<Vector3_Order<int>, matrix_m<std::complex<double>>>>::pair_t_old FT_Wc_q2R(
    const MpiCommHandler &comm_h,
    const AtomicBasis &atbasis_abf,
    const SymmetryContext &symmetry_context,
    atom_mapping<std::map<Vector3_Order<double>, matrix_m<cplxdb>>>::pair_t_old Wc_q,
    const TFGrids &tfg, const PeriodicBoundaryData &pbc, const std::vector<Vector3_Order<int>> &Rlist, const bool is_freq,
    const std::string &output_dir, bool use_symmetry_context = true,
    ap_n_map<std::map<Vector3_Order<int>, Matz>> &&previous = {});



cplxdb compute_pi_det_blacs_2d(Matz &loc_piT, const librpa_int::ArrayDesc &arrdesc_pi,
                              int *ipiv, int &info, Matz* solve_rhs = nullptr,
                              const ArrayDesc* rhs_desc = nullptr);
cplxdb compute_rpa_response_trace_logdet_blacs_2d(
    const Matz &response, const librpa_int::ArrayDesc &response_desc);

// void test_libcomm_for_system(const atpair_k_cplx_mat_t &coulmat);
}
