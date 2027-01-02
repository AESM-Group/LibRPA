/*!
 * @file      dev_options.h
 * @brief     Internal options for development and prototype in C++.
 * @date      2026-06-24
 */

#pragma once

#include <string>

namespace librpa_int {

struct DevOptions
{
    bool use_chi0_q_uhap_split;
    bool use_delayed_ft_shrink;
    bool use_chi0_q_batch;
    bool use_wc_q_batch;
    bool use_gpu_q_batch;
    bool use_real_dense_gw_wc;
    // Experimental FP64 real/complex products; no public C/Fortran ABI field.
    bool use_mixed_type_ddla;
    // Solve (I - V chi0) Wc = V chi0 V directly without full Coulomb diagonalization.
    bool use_direct_wc;
    // Direct Wc linear solver variant: bpiv, nopiv, lu, or cholesky_v.
    std::string wc_direct_solver;

    // Finite-temperature and tetrahedron prototype paths.
    bool tetra_full_gw;
    bool tetra_source_g;
    bool tetra_q2r_diag;
    bool tetra_gamma_cell_average;
    //! Positive odd image factor of the tetrahedron unfolded k grid.
    int tetra_image_factor;
    bool thermal_real_tensor;
    bool thermal_kms_fold;

    // Diagnostic and A-B comparison paths, disabled by default.
    bool direct_chi0_bandpair_diag;
    bool direct_chi0_bandpair_vertex_export;
    bool direct_chi0_bandpair_tetra_diag;
    bool direct_chi0_bandpair_tetra_reference;
    bool direct_compressed_sigc_diag;
    bool disable_sigc_rspace_symmetry_diag;
    bool strict2d_qmember_diag;
    bool metal_2d_static_body_audit;
    bool use_gamma_shrink_transform_diag;

    // Prototype acceleration paths, enabled by default.
    bool wing_gpu;
    bool headwing_fast_full_bz;
    bool exx_gpu;
    bool sigc_ks_fast;
    bool chi0_q_batch_auto;
    bool chi0_q_batch_auto_gpu;
    bool wc_q_pool;

    //! Prototype coupling constant of finite-temperature AC-RPA, in [0, 1].
    double rpa_lambda;

    DevOptions();
};

namespace global {

extern DevOptions dev_opts;

}  // namespace global

}  // namespace librpa_int
