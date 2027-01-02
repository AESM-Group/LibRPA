#pragma once
/**
 * @file librpa_options.h
 * @brief Runtime options for LibRPA calculations.
 *
 * This file defines the LibrpaOptions structure that controls runtime behavior
 * for RPA, exact exchange, and G0W0 calculations.
 */

#include "librpa_enums.h"

// C APIs
#ifdef __cplusplus
extern "C" {
#endif

/** Maximum length for string parameters (e.g., output directory path). */
#define LIBRPA_MAX_STRLEN 200

// NOTE: in case the data layout of LibrpaOptions is changed,
// its Fortran binding should be adapted accordingly.

/**
 * @brief Runtime options structure for LibRPA calculations.
 *
 * This structure contains all configurable parameters for controlling
 * RPA, exact exchange (EXX), and G0W0 calculations. Initialize with
 * librpa_init_options() and modify as needed before passing to
 * computation functions.
 *
 * @note The data layout must match the Fortran binding.
 *       Use utilities/check_librpa_options.py for inter-binding check.
 */
typedef struct
{
    /* ============================================================================= */
    /* Common runtime control */

    //! Output directory for results.
    //! @par Details
    //! Set with `librpa_set_output_dir()` or `librpa::Options::set_output_dir()`
    //! so directory normalization is applied.
    //! @par Default
    //! librpa.d/
    char output_dir[LIBRPA_MAX_STRLEN];

    //! Directory to read restart checkpoint files from. Empty uses output_dir.
    //! @par Details
    //! Set with `librpa_set_restart_from_dir()` or `librpa::Options::set_restart_from_dir()`
    //! so directory normalization is applied.
    //! @par Default
    //! empty
    //! @par Status
    //! Experimental
    char restart_from_dir[LIBRPA_MAX_STRLEN];

    //! Scheme of parallelization.
    /*!
     * Available driver values: `auto`, `atompair`, `rtau`, `libri`.
     *
     * @par Default
     * LIBRPA_ROUTING_AUTO
     */
    LibrpaParallelRouting parallel_routing;

    //! Input screening threshold for reciprocal-space atom-pair Coulomb blocks V(q).
    //! @par Details
    //! Applied by the driver and atom-pair Coulomb input functions before any
    //! Fourier transform: a block at a given q-point is discarded when every
    //! entry has complex modulus strictly below `vq_threshold`, and equality is
    //! retained. This is distinct from `libri_exx_threshold_V`, which screens
    //! real-space Coulomb matrices inside LibRI EXX.
    //! @par Default
    //! 0.0
    double vq_threshold;

    //! Parallel distribution of SCF eigenvectors and screened-interaction W.
    //! When enabled, W uses the SCF k-point process-group decomposition.
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch use_kpara_scf_eigvec;

    //! Type of time/frequency grids.
    /*!
     * Available driver values: `GL`, `GC-I`, `GL-II`, `minimax`, `evenspaced`, `evenspaced_tf`.
     * The driver maps the unset API value to `minimax`.
     * Only `minimax` and `evenspaced_tf` have time nodes.
     * The other grids have frequency nodes only. See `chi0_method`.
     *
     * @par Default
     * LIBRPA_TFGRID_UNSET
     */
    LibrpaTimeFreqGrid tfgrids_type;

    //! Number of time/frequency points.
    //! @par Default
    //! 16
    int nfreq;

    /* ============================================================================= */
    /* Parameters for time and freqeuncy grids.
     * Different grid types will use none/part/all of the parameters. */
    //! Minimum frequency for grid generation, in Hartree.
    //! @par Default
    //! 0.005
    double tfgrids_freq_min;

    //! Frequency interval for even-spaced grids, in Hartree.
    //! @par Default
    //! 0.0
    double tfgrids_freq_interval;

    //! Maximum frequency for grid generation, in Hartree.
    //! @par Default
    //! 1000.0
    double tfgrids_freq_max;

    //! Minimum time for grid generation, in Hartree^-1.
    //! @par Default
    //! 0.005
    double tfgrids_time_min;

    //! Time interval for even-spaced grids, in Hartree^-1.
    //! @par Default
    //! 0.0
    double tfgrids_time_interval;

    //! Minimal transition energy when generating minimax grids.
    /*!
     * When set negative (the default), the minimal energy is decided by the mean-field input
     * and set to the energy gap.
     * For now, it is suggested to manually set this option for gapless systems.
     *
     * @par Default
     * -1.0
     * @par Status
     * Experimental
     */
    double minimax_emin;

    //! Maximal transition energy when generating minimax grids.
    /*!
     * This option is introduced for test of supercell to fix the minimax frequency points
     *
     * @par Default
     * -1.0
     * @par Status
     * Experimental
     */
    double minimax_emax;

    //! Regulation for minimax grids generation.
    //! @par Default
    //! 0.0
    //! @par Status
    //! Experimental
    double minimax_regulation;

    /* ============================================================================= */
    /* Coulomb matrices usage */

    //! Switch of using full Coulomb interaction in exact-exchange operator.
    //! @par Default
    //! false
    LibrpaSwitch use_fullcoul_exx;

    //! Switch of using full Coulomb interaction in \f$\varepsilon = 1 - v \chi^0\f$.
    //! The strict 2D analytic head/wing path requires this switch to be true so that
    //! the fixed Gamma Coulomb eigenbasis is defined by the full Ewald matrix.
    //! @par Default
    //! true
    LibrpaSwitch use_fullcoul_eps;

    //! Switch of using full Coulomb interaction in \f$W^c = (\varepsilon^{-1} - 1) v\f$.
    //! The strict 2D analytic head/wing path requires this switch to be true. It uses
    //! the full 2D Ewald interaction at every finite q and analytically replaces the
    //! singular Gamma head/wing of the complete Wc matrix.
    //! @par Default
    //! false
    LibrpaSwitch use_fullcoul_wc;

    //! Switch of using the symmetry context in exact-exchange paths.
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch use_symmetry_exx;

    //! Switch of using the symmetry context in GW paths.
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch use_symmetry_gw;

    //! Switch of using the symmetry context in RPA/chi0 paths.
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch use_symmetry_rpa;

    //! Switch of outputting ABACUS-compatible GW Green's-function data.
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch output_abacus_gw_gf;

    /* ============================================================================= */
    /* Sum of states */

    //! Maximal number of bands for computing response function.
    //! @par Default
    //! -1 (< 0 for all bands)
    //! @par Status
    //! Experimental
    int n_bands_chi0;

    //! Maximal number of bands for computing correlation self-energy.
    //! @par Default
    //! -1 (< 0 for all bands)
    //! @par Status
    //! Experimental
    int n_bands_sigc;

    //! Number of lowest bands excluded from both Green's functions forming the response function.
    //!
    //! Applies independently at each input k-point and spin, for both signs of imaginary time.
    //! Valid range: 0 through the number of input bands. The input band ordering is retained.
    //! Does not modify occupations, EXX, output state ranges, or analytic/external head corrections.
    //! @par Default
    //! 0
    int n_bands_exclude_chi0;

    //! Number of lowest bands excluded from the Green's function multiplying Wc in the correlation self-energy.
    //!
    //! Applies independently at each input k-point and spin, for both signs of imaginary time.
    //! Valid range: 0 through the number of input bands. The input band ordering is retained.
    //! Does not modify occupations, EXX, output state ranges, or analytic/external head corrections.
    //! @par Default
    //! 0
    int n_bands_exclude_sigc;

    //! BvK remapping convention for band interpolation.
    /*!
     * Available values:
     * - 0: map each atom-pair R to one nearest BvK image; equally split
     *   inconsistent opposite-pair ties to preserve the adjoint relation.
     * - 1: Wigner-Seitz remapping; split over all nearest BvK images at equal distance.
     *
     * @par Default
     * 1
     */
    int option_bvk_remap;

    /* ============================================================================= */
    /* RPA specific */

    //! Method to compute the response function chi0.
    /*!
     * Available driver values: `auto`, `space_time`, `conventional`.
     * `auto` selects `space_time` for grids with time nodes, and `conventional` for
     * frequency-only grids. The unset value is the same as `auto`.
     *
     * `space_time` uses the real-space Green's function at the time nodes, and needs a grid
     * with time nodes.
     *
     * `conventional` sums over band transitions at the frequency nodes of any grid.
     * It is available for RPA energies only. It requires replicated scalar or collinear
     * eigenvectors on the full k mesh, `use_symmetry_rpa = false`, and
     * `use_shrink_abfs = false`.
     *
     * GW and cRPA use `space_time`, and stop on a frequency-only grid or with `conventional`.
     *
     * @par Default
     * LIBRPA_METHOD_AUTO
     */
    LibrpaMethod chi0_method;

    //! Threshold for real-space Green's function in response function calculation.
    //! @par Default
    //! 0.0
    double gf_threshold;

    //! Number of first-index atoms per LibRI chi0 collection chunk; 0 keeps one-shot collection.
    //! @par Default
    //! 0
    //! @par Status
    //! Experimental
    int libri_chi0_collect_s0_chunk;

    //! Maximum estimated local chi0 tensor bytes per LibRI collection chunk; 0 keeps one-shot collection.
    //! @par Default
    //! 0
    //! @par Status
    //! Experimental
    long long libri_chi0_collect_max_bytes;

    /* ============================================================================= */
    /* ABF compression */

    //! Flag to use a compressed auxiliary basis.
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch use_shrink_abfs;

    //! Flag to compress response function using shrinked basis.
    //! @par Default
    //! true
    //! @par Status
    //! Experimental
    LibrpaSwitch use_shrink_chi;

    /* ============================================================================= */
    /* GW specific */

    //! Analytic continuation method for GW energies, spectra and QSGW matrices.
    //! Available driver values: `pade`, `aaa`, `ridge`.
    //! @par Default
    //! LIBRPA_ANACON_PADE
    LibrpaAnalyContMethod anacon_method;

    //! Relative maximum source residual requested by AAA.
    //! @par Default
    //! 1.0e-13
    double anacon_aaa_tolerance;

    //! Ridge penalty on scaled nonconstant rational coefficients.
    //! @par Default
    //! 1.0e-12
    double anacon_ridge_lambda;

    //! Relative ridge penalty on denominator coefficients.
    //! @par Default
    //! 10.0
    double anacon_ridge_den_weight;

    //! Pade selected-node count, AAA support cap, or ridge coefficient count.
    //! @par Default
    //! -1 (uses the source point count)
    int n_params_anacon;

    //! Number of parameters for the source-grid fit used to resample GW analytic continuation.
    //! Negative values use `n_params_anacon`.
    //! This parameter only works when resampling imaginary-frequency grids is enabled via
    //! a different frequency grids type (`anacon_tfgrids_type`) or number of grids points
    //! (`anacon_nfreq`) from the direct evaluation of \f$\Sigma_c(i\omega)\f$.
    //! @par Default
    //! -1
    //! @par Status
    //! Experimental
    int n_params_anacon_resample;

    //! Type of optional frequency grid used for GW analytic continuation.
    /*!
     * When unset and `anacon_nfreq` does not request a different grid size,
     * analytic continuation uses the original GW self-energy grid.
     *
     * @par Default
     * LIBRPA_TFGRID_UNSET
     * @par Status
     * Experimental
     */
    LibrpaTimeFreqGrid anacon_tfgrids_type;

    //! Number of points in the optional GW analytic-continuation frequency grid.
    /*!
     * Negative values use the source grid `nfreq` when the analytic-continuation
     * grid is built. Zero is invalid. Positive values select that many points;
     * if this equals the source `nfreq` and no new grid type is selected, the
     * original grid is reused.
     *
     * @par Default
     * -1
     * @par Status
     * Experimental
     */
    int anacon_nfreq;

    //! Quasi-particle equation solver option.
    /*!
     * Available values:
     * - 0: damped residual-mixing self-consistent solver
     * - 1: quasi-Newton self-consistent solver using the selected continuation derivative
     * - 2: perturbative solver linearized at the mean-field energy
     *
     * @par Default
     * 0
     */
    int option_qpe_solver;

    //! Convergence threshold for the quasi-particle equation solver, in Hartree.
    //! @par Default
    //! 1.0e-6
    double qpe_solver_thres;

    //! Maximum number of iterations for the quasi-particle equation solver; must be positive.
    //! @par Default
    //! 10000
    int qpe_solver_n_iter_max;

    //! Damping factor for quasi-particle equation solver updates.
    //! Used as the initial and maximum factor when adaptive damping is enabled.
    //! @par Default
    //! 0.1
    double qpe_solver_damp_factor;

    //! If enabled, adapt the QPE damping factor during the solve.
    //! @par Default
    //! false
    LibrpaSwitch use_qpe_adaptive_damp;

    //! Test-only switch to recover the legacy non-adaptive QPE update.
    //! Ignored when adaptive damping is enabled.
    //! @par Default
    //! false
    //! @par Status
    //! Diagnostic
    LibrpaSwitch use_qpe_legacy_update;

    //! If enabled, keep the final unconverged QPE iterate instead of outputting NaN.
    //! @par Default
    //! false
    //! @par Status
    //! Diagnostic
    LibrpaSwitch override_qpe_solver_nan;

    //! Compute and apply Hedin shifts in QP solves.
    //! @par Details
    //! \f[
    //! \Delta_{rks} = \mathrm{Re}\,\Sigma_c(\epsilon_{rks} - E_F)
    //!        + \Sigma_x(rks) - v_{xc}(rks)
    //! \f]
    //! and evaluate the correlation self-energy in QP solves at
    //! \f[
    //! \Sigma_c(E - E_F - \Delta_{rks}).
    //! \f]
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch use_hedin_shift;

    //! Absolute zero-based reference state index for Hedin shifts.
    //! @par Details
    //! This index is not relative to i_state_low. A negative value applies a per-state shift; a nonnegative
    //! value uses that state at each k-point and spin channel for all states in
    //! the same channel.
    //! @par Default
    //! -1
    //! @par Status
    //! Experimental
    int istate_ref_hedin_shift;

    //! Broadening/shift used for Green's function in spectral-function output, in Hartree.
    //! @par Default
    //! 0.01
    //! @par Status
    //! Experimental
    double sf_gf_omega_shift;

    //! Broadening/shift used for correlation self-energy in spectral-function output, in Hartree.
    //! @par Default
    //! 0.01
    //! @par Status
    //! Experimental
    double sf_sigc_omega_shift;

    //! GPU acceleration of screened Coulomb, EXX, self-energy and mean-field matrix operations.
    //! For screened Coulomb, selects the distributed Wc route and promotes
    //! ScaLAPACK linear operations to DDLA and ScaLAPACK eigenvectors to ELPA
    //! (DDLA when ELPA is not built). Requires a CUDA/HIP build.
    //! @par Default
    //! Build-dependent: true when a CUDA/HIP build detects a device, false otherwise.
    //! @par Status
    //! Experimental
    LibrpaSwitch use_gpu_replace_scalapack;

    //! Distributed screened-Coulomb matrix operations: scalapack or ddla.
    //! ScaLAPACK selection uses local BLAS/LAPACK on a one-rank host grid.
    //! DDLA uses CPU arrays when use_gpu_replace_scalapack is false.
    //! Unbuilt CPU DDLA falls back to ScaLAPACK.
    //! @par Default
    //! scalapack
    //! @par Status
    //! Experimental
    char linear_algorithm[LIBRPA_MAX_STRLEN];

    //! Eigensolver for distributed Coulomb matrix powers: scalapack, ddla, or elpa.
    //! Unbuilt DDLA/ELPA choices fall back to ScaLAPACK. CPU-only DDLA uses CPU;
    //! use_gpu_replace_scalapack selects CPU or GPU execution.
    //! Replaces use_elpa_sqrt_coulomb. Recompile C and Fortran clients after this ABI change.
    //! @par Default
    //! Build-dependent: elpa with `LIBRPA_USE_ELPA`, scalapack otherwise.
    //! @par Status
    //! Experimental
    char eigensolver_method[LIBRPA_MAX_STRLEN];

    //! Flag of replacing head of screened interaction by macroscopic dielectric function.
    //! @par Default
    //! false
    LibrpaSwitch replace_w_head;

    //! Option of computing dielectric function on imaginary axis.
    /*!
     * Available values:
     * - 0: use data directly read from input
     * - 1: cubic-spline interpolation from input data
     * - 2: dielectric model fitting from input data
     * - 3: analytic head and wing correction
     * - 4: analytic head correction
     * - 5: use input data directly; replace the head along the largest-eigenvalue
     *   vector of the Gamma s-only Coulomb submatrix, zero-padded to all ABFs.
     *   Includes all s shells, preserves wings, and requires auxiliary l-shell
     *   metadata. Input data must match the current frequency grid.
     * - 53: analytic head and wing correction along the Gamma s-submatrix
     *   head direction, projected onto the retained Coulomb space and normalized.
     *   Requires auxiliary l-shell metadata and the ScaLAPACK Wc path.
     *   Supported for three-dimensional G0W0 and G0W0 band calculations only.
     *
     * The standalone driver selects the velocity source with `option_velocity`:
     * `pyatb` reads an external velocity matrix, `native` differentiates the
     * real-space H/S/r blocks. QSGW uses its own `qsgw_headwing_velocity`
     * selector with the `reference`, `rotate_reference`, and `current_hr`
     * conventions. API callers supply velocity or numerical H/S/r blocks.
     *
     * @note Single-Gamma real Wc screening requires scalar real-valued orbitals
     * and a real auxiliary basis in the representation used for screening,
     * including after auxiliary-basis compression or transformation. This is
     * an input contract, not a matrix-value test; Gamma sampling and absence
     * of SOC alone do not guarantee it. Arbitrary complex-rephased auxiliary
     * representations have no automatic complex fallback in this real path.
     * Full head/wing screening retains its existing complex implementation.
     *
     * @note When a Gamma head correction is supplied, options 5 and 53 require
     * the s-only submatrix of the bare Coulomb used in the dielectric to have
     * a real symmetric representation in the active auxiliary basis, including
     * after compression or transformation. Complex storage of real entries is
     * allowed. Auxiliary l-shell metadata must match that basis, with at least
     * one s shell and a positive s-head mode. This requirement also applies to
     * Gamma on a multi-k mesh with complex Wc. The s-head construction extracts
     * real components and uses a real symmetric eigensolver; it has no
     * imaginary-part tolerance diagnostic or automatic complex s-head fallback.
     * A complex-rephased s block with nonzero imaginary entries is unsupported.
     * This is separate from real-Wc selection; option 3 does not use the s-only
     * head construction, and full head/wing screening remains complex.
     *
     * @par Default
     * 0
     */
    int option_dielect_func;

    //! Switch of using the strict 2D analytic dielectric function.
    //! With `replace_w_head=true` and `option_dielect_func=3`, the Gamma-cell average
    //! uses the 2D \f$2\pi/q\f$ asymptotics in the fixed full-Ewald Coulomb eigenbasis.
    //! Both dielectric screening and finite-q Wc use full 2D Ewald Coulomb; no cut
    //! Coulomb matrix is used by this path. The standalone reader-v1 driver obtains
    //! the auxiliary-basis monopole norm from producer metadata and computes the
    //! PW-to-auxiliary normalization internally; it is not a runtime parameter.
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch use_2d_dielectric;

    //! Quadrature method for the 3D Gamma-point Wigner-Seitz cell average.
    /*!
     * Available driver values: `lebedev_norm` (default), `lebedev_raw`, `voronoi`.
     * - `lebedev_norm`: 3D Lebedev angular grid with weights normalized by their
     *   numerical cell volume sum so every constant integrand is exact.
     * - `lebedev_raw`: unnormalized 3D Lebedev angular weights
     *   \f$w_j q_{\max,j}^3 / (3 V_\Gamma)\f$.
     * - `voronoi`: exact 3D Wigner-Seitz Voronoi polyhedron face triangulation via
     *   Voro++ with symmetric positive-weight triangle quadrature (requires
     *   `LIBRPA_USE_VORO=ON`).
     *
     * Strict 2D calculations retain their separate analytic planar radial average.
     *
     * @par Default
     * LIBRPA_GAMMA_QUAD_LEBEDEV_NORM
     * @par Status
     * Experimental
     */
    LibrpaGammaCellQuad gamma_cell_quad;

    //! First regular Coulomb-eigenbasis channel used by RPA head/wing correction.
    //! Zero uses channel 1 in the current analytic 3D/2D head/wing path.
    //! Minus one is reserved for Sternheimer finite-part Coulomb input and keeps
    //! every retained positive Coulomb eigenchannel as a regular body channel.
    //! @par Default
    //! 0
    //! @par Status
    //! Experimental
    int rpa_headwing_body_start;

    //! Flag of reading NAO correlation self-energy matrix in real-space/frequency form.
    //! Reads indexed SigcRF .bin checkpoints. The file of rank 0 gives the number of
    //! ranks and the run_id of the checkpoint; files of higher ranks in the directory are
    //! ignored with a warning, and a missing file, a file of another run, or a rank
    //! count that disagrees with the header stops the run. The number of ranks of the
    //! restart job may differ. Legacy .dat checkpoints remain readable but are
    //! deprecated and will be removed in a future release; for them the number of
    //! ranks is still taken from the largest rank in the file names.
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch read_sigc_mat_rf;

    //! RPA Gamma correction mode: "qavg" keeps the current head/wing q-average,
    //! "head_only" replaces only the analytic head before the ordinary trace-log.
    char rpa_headwing_mode[LIBRPA_MAX_STRLEN];

    //! Threshold of eigenvalues to perform square root of Coulomb matrices.
    //! @par Default
    //! 0.0
    double sqrt_coulomb_threshold;

    /* ============================================================================= */
    /* LibRI related */

    //! Threshold of real-space LRI triple coefficients to compute response function using LibRI.
    //! @par Default
    //! 0.0
    double libri_chi0_threshold_C;

    //! Threshold of real-space Green's function to compute response function using LibRI.
    //! @par Default
    //! 0.0
    double libri_chi0_threshold_G;

    //! Threshold of real-space LRI triple coefficients to compute exact exchange using LibRI.
    //! @par Default
    //! 0.0
    double libri_exx_threshold_C;

    //! Threshold of real-space density matrices to compute exact exchange using LibRI.
    //! @par Default
    //! 0.0
    double libri_exx_threshold_D;

    //! Threshold of real-space Coulomb matrices to compute exact exchange using LibRI.
    //! @par Default
    //! 0.0
    double libri_exx_threshold_V;

    //! Threshold of real-space LRI triple coefficients to compute GW correlation self-energy using LibRI.
    //! @par Default
    //! 0.0
    double libri_g0w0_threshold_C;

    //! Threshold of real-space Green's function to compute GW correlation self-energy using LibRI.
    //! @par Default
    //! 0.0
    double libri_g0w0_threshold_G;

    //! Threshold of correlation screened Coulomb matrix to compute GW correlation self-energy using LibRI.
    //! @par Default
    //! 0.0
    double libri_g0w0_threshold_Wc;

    /* Output controls */
    //! Output KS-diagonal correlation self-energy in k-space, imaginary frequency domain.
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch output_gw_sigc_ks_kf;

    //! Output correlation self-energy matrix in KS basis (k-space, imaginary frequency domain).
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch output_gw_sigc_ks_mat_kf;

    //! Output exact-exchange matrix in KS basis and k-space.
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch output_exx_ks_mat_k;

    //! Output exact-exchange matrix in NAO basis and k-space as dense binary files.
    //! Files in output_dir are named ExxK_kgrid_ispin_S_ik_K.bin or
    //! ExxK_band_B_ispin_S_ik_K.bin, with zero-based indices. Spinor blocks
    //! include _spinor_BRA_KET before _ik. Values are in Hartree and include
    //! the exchange minus sign. All NAOs are exported, independently of the
    //! KS-state output range, when the k-space EXX potential is constructed.
    //! Binary layout: native-endian int32 dimension and int32 scalar byte size (8),
    //! then row-major real/imaginary float64 pairs, without threshold filtering.
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch output_exx_mat_k;

    //! Output real-space NAO exact-exchange blocks after symmetry restoration,
    //! before redistribution for k-space projection. One file per MPI rank and
    //! spin/spinor channel in output_dir:
    //! ExxR_ispin_SS_s_BK_myid_NNNNN.bin (B, K: bra and ket spinor indices).
    //! Shares the indexed layout of the Sigma_c(R,iw) output. Native byte order.
    //! Header (48 bytes, fields in this order): char[8] magic "LIBRPAIJ", uint32
    //! endian marker 0x01020304, int32 version (1), int32 kind (0 for ExxR), int32
    //! nprocs and int32 myid (size of the writing MPI communicator and the rank of this
    //! file), int32 scalar type (0 double, 1 complex double), uint64 run_id, uint64
    //! block count. Then one record per block with int32[7] (R1, R2, R3, I, J, rows,
    //! columns) and the uint64 absolute payload offset, followed by the row-major
    //! payloads. Scalar-spinor runs store real doubles; spinor runs store complex
    //! doubles. Values are in Hartree and include the exchange minus sign. Only stored
    //! blocks are written, without additional threshold filtering. After MPI summation
    //! each (I,J,R) block is written by exactly one rank, so the partition into files
    //! depends on the number of ranks.
    //! The run_id is nonzero and equal in all files of one output. Files of an earlier
    //! run in the same directory are not removed. A reader must take the file set from
    //! the file of rank 0: its nprocs and run_id; use exactly the ranks 0..nprocs-1 with
    //! this run_id; ignore files of higher ranks; and reject duplicate (I,J,R) blocks.
    //! Independent of the KS-state output range.
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch output_exx_mat_r;

    //! First zero-based KS state included in both dimensions when exporting the
    //! KS-basis exact-exchange and correlation self-energy matrices. Matrix
    //! construction is unaffected.
    //! @par Default
    //! 0
    //! @par Status
    //! Experimental
    int istate_output_mat_start;

    //! Half-open KS-state end index when exporting KS-basis matrices; negative
    //! means all remaining states.
    //! @par Default
    //! -1
    //! @par Status
    //! Experimental
    int istate_output_mat_end;

    //! Output correlation self-energy matrix in NAO basis (k-space, imaginary frequency domain).
    //! Dense binary files in output_dir use the same layout as output_exx_mat_k:
    //! SigcKF_kgrid_ispin_S_ik_K_ifreq_F.bin or
    //! SigcKF_band_B_ispin_S_ik_K_ifreq_F.bin, with zero-based indices.
    //! Spinor blocks include _spinor_BRA_KET before _ik. Values are in Hartree;
    //! all NAOs are exported without threshold filtering.
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch output_gw_sigc_mat_kf;

    //! Output correlation self-energy matrix in NAO basis (real space, imaginary time domain).
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch output_gw_sigc_mat_rt;

    //! Output correlation self-energy matrix in NAO basis (real space, imaginary frequency domain).
    //! One file per MPI rank, spin/spinor channel and frequency in output_dir:
    //! SigcRF_ispin_SS_s_BK_iomega_FFF_myid_NNNNN.bin. The layout and the rules for
    //! readers are those of output_exx_mat_r, with kind 1 and a header of 56 bytes: the
    //! frequency (double) follows the block count. Payloads are complex doubles. The
    //! run_id is the same in all files of the output, whatever the spin, spinor and
    //! frequency.
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch output_gw_sigc_mat_rf;

    //! Output Wc matrix in ABFs (real space, imaginary frequency domain).
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch output_wc_rf;

    //! Output Wc(R, iw) as atom-pair blocks instead of full matrices.
    //! @par Default
    //! true
    //! @par Status
    //! Experimental
    LibrpaSwitch output_wc_rf_atom_pair;

    //! First zero-based Wc frequency index to output.
    //! @par Default
    //! 0
    //! @par Status
    //! Experimental
    int ifreq_output_wc_start;

    //! Half-open Wc frequency output end index; negative means all remaining frequencies.
    //! @par Default
    //! -1
    //! @par Status
    //! Experimental
    int ifreq_output_wc_end;

    //! Export bare chi0 at the grid node of smallest |omega|, in the full auxiliary basis, to output_dir/chi0_lowest (task rpa and g0w0 only).
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch output_chi0_rf;

    //! Export bare chi0 at omega = 0 from a separate build on the rescaled minimax time grid, in the full auxiliary basis, to output_dir/chi0_static (task rpa and g0w0 only).
    //! @par Default
    //! false
    //! @par Status
    //! Experimental
    LibrpaSwitch output_chi0_static;

} LibrpaOptions;

/**
 * @brief Initialize runtime options to default values.
 *
 * Sets all options to their default settings. Must be called before
 * modifying options and passing to computation functions.
 *
 * @param[out] opts Pointer to the options structure to initialize.
 */
void librpa_init_options(LibrpaOptions *opts);

/**
 * @brief Set the output directory for LibRPA results.
 *
 * @param[in,out] opts      Pointer to the options structure.
 * @param[in]     output_dir Path to directory where output files will be written.
 */
void librpa_set_output_dir(LibrpaOptions *opts, const char *output_dir);

/**
 * @brief Set the directory to read restart checkpoint files from.
 *
 * @param[in,out] opts           Pointer to the options structure.
 * @param[in]     restart_from_dir Path to directory containing restart files. Empty uses output_dir.
 */
void librpa_set_restart_from_dir(LibrpaOptions *opts, const char *restart_from_dir);

/** QSGW runtime controls. Energies are Hartree unless a field says eV.
 * String and numeric values are copied when the task is created.
 */
typedef struct
{
    int min_iterations, max_iterations, unoccupied_keep, cut_mode;
    /** Convergence requires min_iterations and a maximum eigenvalue step below
     * convergence_tolerance_ev; the reported Hamiltonian residual is not part
     * of the stopping gate. */
    double mixing_beta, cut_shift_ha, convergence_tolerance_ev;
    const char *mixer, *velocity_mode, *restart_file, *checkpoint_file;
    int output_matrices, output_qp, export_hamiltonian;
    int state_low, state_high, interband_velocity;
    /** Request expansion of IBZ SCF states to the full grid during preparation.
     * Default 0. IBZ input is also expanded when export_hamiltonian or
     * update_hartree is enabled, or when analytic head/wing uses
     * velocity_mode="current_hr"; setting this field to 0 does not suppress
     * those cases. Expansion requires EXX/GW/RPA
     * symmetry, complete k stars and valid symmetry operations, including
     * explicit magnetic spin operations for SOC. K weights are normalized
     * star multiplicities; the source mean-field occupations must carry the
     * same k weights. See librpa_set_wg_ekb_efermi for its input convention. */
    int expand_ibz;
    /** Rebuild the Hartree density difference at each update. Default on.
     * Requires dedicated bare q=0 metric and full-precision RI inputs. */
    int update_hartree;
    /** At fixed XC, iterate the Hartree potential to self-consistency.
     * Ignored when update_hartree is zero. Defaults 1, 80 and 1e-9 eV. */
    int hartree_inner, hartree_max_iter;
    double hartree_tol_ev;
} LibrpaQsgwControls;

/** Defaults: min/max=1/10, unoccupied_keep=10, uncut, mixer=none,
 * beta=0.2 (used only for single-k linear mixing), shift=2 eV,
 * convergence=1e-4 eV, reference velocity, QP/HR outputs on, matrices off,
 * restart=none and checkpoint=qsgw_checkpoint.bin, Hartree updates on.
 * Indices are zero-based. */
void librpa_init_qsgw_controls(LibrpaQsgwControls *);

/** Controls for the cRPA companion attached to a QSGW task.
 * Initialize with librpa_init_qsgw_crpa_controls before assigning fields.
 * Values and tracking_definition are copied by librpa_set_qsgw_crpa. */
    typedef struct
    {
        int interval, track_orbitals, output_analysis;
        const char* tracking_definition;
    } LibrpaQsgwCrpaControls;

    void librpa_init_qsgw_crpa_controls(LibrpaQsgwCrpaControls* controls);

#ifdef __cplusplus
}
#endif
