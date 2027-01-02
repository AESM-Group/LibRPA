#include "dev_options.h"

namespace librpa_int
{

DevOptions::DevOptions() :
    use_chi0_q_uhap_split(false),
    use_delayed_ft_shrink(false),
    use_chi0_q_batch(false),
    use_wc_q_batch(false),
    use_gpu_q_batch(false),
    use_real_dense_gw_wc(false),
    use_mixed_type_ddla(false),
    use_direct_wc(false),
    wc_direct_solver("bpiv"),
    tetra_full_gw(false),
    tetra_source_g(false),
    tetra_q2r_diag(false),
    tetra_gamma_cell_average(false),
    tetra_image_factor(3),
    thermal_real_tensor(true),
    thermal_kms_fold(true),
    direct_chi0_bandpair_diag(false),
    direct_chi0_bandpair_vertex_export(false),
    direct_chi0_bandpair_tetra_diag(false),
    direct_chi0_bandpair_tetra_reference(false),
    direct_compressed_sigc_diag(false),
    disable_sigc_rspace_symmetry_diag(false),
    strict2d_qmember_diag(false),
    metal_2d_static_body_audit(false),
    use_gamma_shrink_transform_diag(false),
    wing_gpu(true),
    headwing_fast_full_bz(true),
    exx_gpu(true),
    sigc_ks_fast(true),
    chi0_q_batch_auto(true),
    chi0_q_batch_auto_gpu(true),
    wc_q_pool(true),
    rpa_lambda(1.0)
{}

namespace global
{

DevOptions dev_opts;

}  // namespace global

}  // namespace librpa_int
