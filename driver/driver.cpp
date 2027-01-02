#include "driver.h"

#include <ios>
#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <sstream>
#include <string>
#include "librpa_enums.h"
#include "../src/io/global_io.h"

namespace driver
{

DriverParams::DriverParams():
    task("unset"),
    constants_choice("internal"),
    input_preset("fhi-aims"),
    input_dir("./"),
    output_level(LIBRPA_VERBOSE_INFO),
    use_spinor_wfc(false),
    prefix_lri_coeff("Cs_data"),
    prefix_lri_coeff_shrink("Cs_shrinked_data"),
    prefix_lri_coeff_hartree(""),
    prefix_shrink_sinvS("shrink_sinvS_"),
    prefix_coul_full("coulomb_mat"),
    prefix_coul_hartree(""),
    hartree_fn_reference(""),
    hartree_reference_scale(0.5),
    hartree_check_tolerance(-1.0),
    prefix_sternheimer_chi0("v1_sternheimer_chi0_iq_"),
    fn_sternheimer_qpoints(""),
    fn_sternheimer_partial_manifest(""),
    fn_sternheimer_symmetry_routes(""),
    fn_sternheimer_qstar_routes(""),
    prefix_sternheimer_reconstructed(""),
    prefix_sternheimer_kresolved(""),
    prefix_sternheimer_symmetry_diagnostic(""),
    sternheimer_iq(1),
    sternheimer_qweight(1.0),
    use_rpa_gamma(true),
    sternheimer_matrix_only(false),
    prefix_coul_cut("coulomb_cut"),
    prefix_eigvecs_scf("KS_eigenvector"),
    fn_stru("stru_out"),
    fn_bz_sampling("bz_sampling_out"),
    fn_basis("basis_out"),
    fn_basis_wfc("basis_wfc_out"),
    fn_basis_aux("basis_aux_out"),
    fn_basis_aux_shrink("basis_aux_shrink_out"),
    fn_eigocc_scf("band_out"),
    fn_dielfunc("dielecfunc_out"),
    fn_vxc_scf("vxc_out"),
    prefix_velocity("mommat_ks_kpt_"),
    option_velocity("pyatb"),
    g0w0_fn_hr(""),
    g0w0_fn_hr_spin1(""),
    g0w0_fn_sr(""),
    g0w0_fn_rr(""),
    g0w0_hr_unit("Ry"),
    g0w0_rr_unit("Bohr"),
    fn_band_kpath_info("band_kpath_info"),
    version_coul_reader(-1),
    version_lri_reader(-1),
    cs_threshold(1e-6),
    output_energy_qp(false),
    i_state_low(0),
    i_state_high(default_i_state_high),
    output_hamgnn(false),
    output_gw_spec_func(false),
    sf_omega_start(0.0),
    sf_omega_end(1.0),
    sf_omega_step(0.1),
    sf_state_start(-1),
    sf_state_end(-1),
    prefix_vxc_scf(""),
    prefix_vxc_band(""),
    qsgw_vxc_basis("state"),
    qsgw_mixer("none"),
    qsgw_mixing_beta(0.2),
    qsgw_min_iter(1),
    qsgw_max_iter(10),
    qsgw_unoccupied_keep(10),
    qsgw_cut_mode(0),
    qsgw_cut_shift_ha(2.0 / 27.211386245988),
    qsgw_write_iteration_matrices(false),
    qsgw_update_hartree(true),
    qsgw_hartree_inner(true),
    qsgw_hartree_max_iter(80),
    qsgw_hartree_tol_ev(1.0e-9),
    qsgw_output_qp(true),
    qsgw_export_hamiltonian_for_pyatb(true),
    qsgw_headwing_velocity("reference"),
    qsgw_fn_sr("srs1_nao.csr"),
    qsgw_fn_rr("rr.csr"),
    qsgw_restart_file("none"),
    qsgw_checkpoint_file("qsgw_checkpoint.bin"),
    qsgw_convergence_tolerance_ev(1.0e-4),
    crpa_output_analysis(true),
    crpa_analysis_only(false),
    crpa_pdos_reference("vbm"),
    crpa_pdos_min_ev(-10),
    crpa_pdos_max_ev(14),
    crpa_pdos_step_ev(0.02),
    crpa_pdos_sigma_ev(0.15)
{
}

void DriverParams::apply_input_preset()
{
    if (input_preset == "aims")
        input_preset = "fhi-aims";

    if (input_preset != "fhi-aims" && input_preset != "abacus" &&
        input_preset != "abacus-legacy")
        throw std::invalid_argument("Unsupported input_preset: " + input_preset
                                    + "; expected fhi-aims (alias aims), abacus, or abacus-legacy");

    // The FHI-aims preset preserves the historical LibRPA driver defaults.
    fn_stru = "stru_out";
    fn_bz_sampling = "bz_sampling_out";
    fn_basis = "basis_out";
    fn_basis_wfc = "basis_wfc_out";
    fn_basis_aux = "basis_aux_out";
    fn_basis_aux_shrink = "basis_aux_shrink_out";
    fn_eigocc_scf = "band_out";
    fn_dielfunc = "dielecfunc_out";
    fn_vxc_scf = "vxc_out";
    prefix_lri_coeff = "Cs_data";
    prefix_lri_coeff_shrink = "Cs_shrinked_data";
    prefix_shrink_sinvS = "shrink_sinvS_";
    prefix_coul_full = "coulomb_mat";
    prefix_coul_cut = "coulomb_cut";
    prefix_eigvecs_scf = "KS_eigenvector";
    prefix_velocity = "mommat_ks_kpt_";
    fn_band_kpath_info = "band_kpath_info";

    if (input_preset == "abacus")
    {
        fn_stru = "stru_out.txt";
        fn_bz_sampling = "bz_sample.txt";
        fn_basis = "basis_map.txt";
        fn_basis_wfc = "wfc_basis.txt";
        fn_basis_aux = "aux_basis.txt";
        fn_basis_aux_shrink = "aux_basis_s.txt";
        fn_eigocc_scf = "band_out.txt";
        fn_vxc_scf = "vxc.txt";
        prefix_lri_coeff = "Cs_";
        prefix_lri_coeff_shrink = "Cs_shrink_";
        prefix_shrink_sinvS = "sinvS_";
        prefix_coul_full = "V_full_";
        prefix_coul_cut = "V_cut_";
        prefix_eigvecs_scf = "KS_wfc_";
    }
    if (input_preset == "abacus" || input_preset == "abacus-legacy")
        prefix_velocity = "velocity_matrix";
}

std::string DriverParams::format()
{
    std::stringstream ss;

#define normal_pair(name) {#name, name}
    const std::vector<std::pair<std::string, std::string>> str_params
        {
            normal_pair(task),
            normal_pair(constants_choice),
            normal_pair(input_preset),
            normal_pair(input_dir),
            normal_pair(prefix_lri_coeff),
            normal_pair(prefix_lri_coeff_shrink),
            normal_pair(prefix_lri_coeff_hartree),
            normal_pair(prefix_shrink_sinvS),
            normal_pair(prefix_coul_full),
            normal_pair(prefix_coul_hartree),
            normal_pair(hartree_fn_reference),
            normal_pair(prefix_sternheimer_chi0),
            normal_pair(fn_sternheimer_qpoints),
            normal_pair(fn_sternheimer_partial_manifest),
            normal_pair(fn_sternheimer_symmetry_routes),
            normal_pair(fn_sternheimer_qstar_routes),
            normal_pair(prefix_sternheimer_reconstructed),
            normal_pair(prefix_sternheimer_kresolved),
            normal_pair(prefix_sternheimer_symmetry_diagnostic),
            normal_pair(prefix_coul_cut),
            normal_pair(prefix_eigvecs_scf),
            normal_pair(fn_stru),
            normal_pair(fn_bz_sampling),
            normal_pair(fn_basis),
            normal_pair(fn_basis_wfc),
            normal_pair(fn_basis_aux),
            normal_pair(fn_basis_aux_shrink),
            normal_pair(fn_eigocc_scf),
            normal_pair(fn_dielfunc),
            normal_pair(fn_vxc_scf),
            normal_pair(prefix_velocity),
            normal_pair(fn_band_kpath_info),
        };
    for (const auto &[k, v]: str_params)
        ss << k << " = " << v << std::endl;
    ss << "output_level = " << get_verbose_string(output_level) << std::endl;

    const std::vector<std::pair<std::string, bool>> bool_params
        {
            normal_pair(use_spinor_wfc),
            normal_pair(use_rpa_gamma),
            normal_pair(sternheimer_matrix_only),
            normal_pair(output_energy_qp),
            normal_pair(output_gw_spec_func),
            normal_pair(output_hamgnn),
        };
    for (const auto &[k, v]: bool_params)
        ss << k << " = " << std::boolalpha << v << std::endl;
#undef normal_pair

    ss << "version_coul_reader = " << version_coul_reader << std::endl;
    ss << "version_lri_reader = " << version_lri_reader << std::endl;
    ss << "sternheimer_iq = " << sternheimer_iq << std::endl;
    ss << "sternheimer_qweight = " << sternheimer_qweight << std::endl;
    ss << "cs_R_threshold = " << cs_threshold << std::endl;
    ss << "i_state_low = " << i_state_low << std::endl;
    ss << "i_state_high = " << i_state_high << std::endl;
    std::string normalized_task = task;
    std::transform(normalized_task.begin(), normalized_task.end(),
                   normalized_task.begin(), [](unsigned char c) { return std::tolower(c); });
    if (normalized_task == "hartree")
    {
        ss << "hartree_reference_scale = " << hartree_reference_scale << '\n';
        ss << "hartree_check_tolerance = " << hartree_check_tolerance << '\n';
    }
    if (normalized_task == "g0w0" || normalized_task == "g0w0_band")
    {
        ss << "option_velocity = " << option_velocity << std::endl;
        if (option_velocity == "native")
        {
            ss << "g0w0_fn_hr = " << g0w0_fn_hr << std::endl;
            ss << "g0w0_fn_hr_spin1 = " << g0w0_fn_hr_spin1 << std::endl;
            ss << "g0w0_fn_sr = " << g0w0_fn_sr << std::endl;
            ss << "g0w0_fn_rr = " << g0w0_fn_rr << std::endl;
            ss << "g0w0_hr_unit = " << g0w0_hr_unit << std::endl;
            ss << "g0w0_rr_unit = " << g0w0_rr_unit << std::endl;
        }
    }
    if (normalized_task == "qsgw")
    {
        const bool aims_input = constants_choice == "aims";
        ss << "prefix_vxc_scf = " << (prefix_vxc_scf.empty()
            ? (aims_input ? "xc_matr" : "vxc") : prefix_vxc_scf) << std::endl;
        ss << "prefix_vxc_band = " << (prefix_vxc_band.empty()
            ? (aims_input ? "band_vxc_mat" : "band_vxc") : prefix_vxc_band) << std::endl;
        ss << "qsgw_vxc_basis = " << qsgw_vxc_basis << std::endl;
        ss << "crpa_enabled = " << std::boolalpha << crpa_enabled << std::endl;
        ss << "qsgw_headwing_velocity = " << qsgw_headwing_velocity << std::endl;
        ss << "qsgw_fn_sr = " << qsgw_fn_sr << std::endl;
        ss << "qsgw_fn_rr = " << qsgw_fn_rr << std::endl;
        ss << "qsgw_mixer = " << qsgw_mixer << std::endl;
        ss << "qsgw_mixing_beta = " << qsgw_mixing_beta << std::endl;
        ss << "qsgw_min_iter = " << qsgw_min_iter << std::endl;
        ss << "qsgw_max_iter = " << qsgw_max_iter << std::endl;
        ss << "qsgw_unoccupied_keep = " << qsgw_unoccupied_keep << std::endl;
        ss << "qsgw_cut_mode = " << qsgw_cut_mode << std::endl;
        ss << "qsgw_cut_shift_ha = " << qsgw_cut_shift_ha << std::endl;
        ss << "qsgw_convergence_tolerance_ev = "
           << qsgw_convergence_tolerance_ev << std::endl;
        ss << "qsgw_write_iteration_matrices = " << std::boolalpha
           << qsgw_write_iteration_matrices << std::endl;
        ss << "qsgw_update_hartree = " << std::boolalpha << qsgw_update_hartree << std::endl;
        ss << "qsgw_hartree_inner = " << qsgw_hartree_inner << std::endl;
        ss << "qsgw_hartree_max_iter = " << qsgw_hartree_max_iter << std::endl;
        ss << "qsgw_hartree_tol_ev = " << qsgw_hartree_tol_ev << std::endl;
        ss << "qsgw_output_qp = " << std::boolalpha << qsgw_output_qp << std::endl;
        ss << "qsgw_export_hamiltonian_for_pyatb = " << std::boolalpha
           << qsgw_export_hamiltonian_for_pyatb << std::endl;
        ss << "qsgw_restart_file = " << qsgw_restart_file << std::endl;
        ss << "qsgw_checkpoint_file = " << qsgw_checkpoint_file << std::endl;
    }
    if (output_gw_spec_func)
    {
        ss << "sf_omega_start = " << sf_omega_start << std::endl;
        ss << "sf_omega_end   = " << sf_omega_end << std::endl;
        ss << "sf_omega_step  = " << sf_omega_step << std::endl;
        ss << "sf_state_start = " << sf_state_start << std::endl;
        ss << "sf_state_end   = " << sf_state_end << std::endl;
    }
    if (normalized_task == "crpa" || crpa_enabled)
    {
        ss << "crpa_interval = " << crpa_interval << '\n';
        ss << "crpa_model_file = " << crpa_model_file << '\n';
        ss << "crpa_output_analysis = " << std::boolalpha << crpa_output_analysis << '\n';
        ss << "crpa_output_model = " << std::boolalpha << crpa_output_model << '\n';
        ss << "crpa_output_raw = " << std::boolalpha << crpa_output_raw << '\n';
        ss << "crpa_output_static = " << std::boolalpha << crpa_output_static << '\n';
        ss << "crpa_fit_tol_ev = " << crpa_fit_tol_ev << '\n';
        ss << "crpa_eta_ev = " << crpa_eta_ev << '\n';
        ss << "crpa_real_frequencies_ev =";
        for (double value : crpa_real_frequencies_ev) ss << ' ' << value;
        ss << '\n';
        ss << "crpa_analysis_only = " << crpa_analysis_only << '\n';
        ss << "crpa_pdos_reference = " << crpa_pdos_reference << '\n';
        ss << "crpa_pdos_min_ev = " << crpa_pdos_min_ev << '\n';
        ss << "crpa_pdos_max_ev = " << crpa_pdos_max_ev << '\n';
        ss << "crpa_pdos_step_ev = " << crpa_pdos_step_ev << '\n';
        ss << "crpa_pdos_sigma_ev = " << crpa_pdos_sigma_ev << '\n';
        ss << "crpa_overlap_file = " << crpa_overlap_file << '\n';
        ss << "crpa_species_labels = " << crpa_species_labels << '\n';
        ss << "crpa_correlated_species = " << crpa_correlated_species << '\n';
        ss << "crpa_ligand_species = " << crpa_ligand_species << '\n';
        ss << "crpa_parent_orbitals = " << crpa_parent_orbitals << '\n';
        ss << "crpa_output_orbitals = " << crpa_output_orbitals << '\n';
        ss << "crpa_response_mode = " << crpa_response_mode << '\n';
        ss << "crpa_track_orbitals = " << std::boolalpha << crpa_track_orbitals << '\n';
        ss << "crpa_tracking_min_capture = " << crpa_tracking_min_capture << '\n';
        ss << "crpa_residual_tol = " << crpa_residual_tol << '\n';
        ss << "crpa_response_windows_ha =";
        for (const double value : crpa_response_windows_ha) ss << ' ' << value;
        ss << "\ncrpa_orbital_windows_ha =";
        for (const double value : crpa_orbital_windows_ha) ss << ' ' << value;
        ss << "\ncrpa_response_bands =";
        for (const int value : crpa_response_bands) ss << ' ' << value;
        ss << "\ncrpa_orbital_bands =";
        for (const int value : crpa_orbital_bands) ss << ' ' << value;
        ss << '\n';
    }
    return ss.str();
}

DriverParams driver_params;

const std::string input_filename = "librpa.in";

// Preserve the driver metadata names while sharing their storage with readers.
librpa::reader::ReaderState reader_state;
std::vector<int> &atom_types = reader_state.atom_types;
size_t &n_atoms = reader_state.n_atoms;
int &n_spins = reader_state.n_spins;
int &n_kpoints = reader_state.n_kpoints;
int &n_ibz_kpoints = reader_state.n_ibz_kpoints;
int &n_kpoints_band = reader_state.n_kpoints_band;
int &n_states = reader_state.n_states;
int &n_basis_wfc = reader_state.n_basis_wfc;
int &n_basis_ao = reader_state.n_basis_ao;
int &n_spinor = reader_state.n_spinor;
std::vector<size_t> &nbs_wfc = reader_state.nbs_wfc;
std::vector<size_t> &nbs_aux = reader_state.nbs_aux;
std::vector<size_t> &nbs_aux_shrink = reader_state.nbs_aux_shrink;
std::vector<int> &iks_eigvec_this = reader_state.iks_eigvec_this;
std::vector<int> &iks_band_eigvec_this = reader_state.iks_band_eigvec_this;
std::vector<librpa_int::Vector3_Order<double>> &ibz_kpoints = reader_state.ibz_kpoints;
std::vector<librpa_int::Vector3_Order<double>> &kfrac_band = reader_state.kfrac_band;
bool &is_basis_convention_read = reader_state.is_basis_convention_read;
std::string &basis_convention_label = reader_state.basis_convention_label;

// Used to read Coulomb matrix data.
// Should be consistent with the internal `atpairs_local` of the Dataset object
std::vector<std::pair<size_t, size_t>> local_atpair;

librpa::Handler h;

librpa::Options opts;

#define normal_pair(name) {#name, opts.name}
#define bool_pair(name) {#name, get_bool(opts.name)}

std::string format_runtime_options(const librpa::Options &opts) noexcept
{
    using std::endl;
    using std::boolalpha;

    std::stringstream ss;
    const std::vector<std::pair<std::string, double>> double_params
        {
            {"gf_R_threshold", opts.gf_threshold},
            normal_pair(vq_threshold),
            normal_pair(minimax_emin),
            normal_pair(minimax_emax),
            normal_pair(minimax_regulation),
            normal_pair(sqrt_coulomb_threshold),
            normal_pair(libri_chi0_threshold_C),
            normal_pair(libri_chi0_threshold_G),
            normal_pair(libri_exx_threshold_C),
            normal_pair(libri_exx_threshold_D),
            normal_pair(libri_exx_threshold_V),
            normal_pair(libri_g0w0_threshold_C),
            normal_pair(libri_g0w0_threshold_G),
            normal_pair(libri_g0w0_threshold_Wc),
            normal_pair(qpe_solver_thres),
            normal_pair(qpe_solver_damp_factor),
            normal_pair(anacon_aaa_tolerance),
            normal_pair(anacon_ridge_lambda),
            normal_pair(anacon_ridge_den_weight),
            normal_pair(sf_gf_omega_shift),
            normal_pair(sf_sigc_omega_shift),
        };

    const std::vector<std::pair<std::string, int>> int_params
        {
            normal_pair(nfreq),
            normal_pair(n_bands_chi0),
            normal_pair(n_bands_sigc),
            normal_pair(n_bands_exclude_chi0),
            normal_pair(n_bands_exclude_sigc),
            normal_pair(n_params_anacon),
            normal_pair(n_params_anacon_resample),
            normal_pair(anacon_nfreq),
            normal_pair(option_qpe_solver),
            normal_pair(option_dielect_func),
            normal_pair(option_bvk_remap),
            normal_pair(rpa_headwing_body_start),
            normal_pair(qpe_solver_n_iter_max),
            normal_pair(libri_chi0_collect_s0_chunk),
            normal_pair(istate_ref_hedin_shift),
            normal_pair(ifreq_output_wc_start),
            normal_pair(ifreq_output_wc_end),
            normal_pair(istate_output_mat_start),
            normal_pair(istate_output_mat_end),
        };

    const std::vector<std::pair<std::string, std::string>> str_params
        {
            {"output_dir", opts.output_dir},
            {"restart_from_dir", opts.restart_from_dir[0] ? opts.restart_from_dir : "<output_dir>"},
            {"tfgrids_type", get_tfgrid_string(opts.tfgrids_type)},
            {"anacon_tfgrids_type", get_tfgrid_string(opts.anacon_tfgrids_type)},
            {"parallel_routing", get_routing_string(opts.parallel_routing)},
            {"chi0_method", get_method_string(opts.chi0_method)},
            {"rpa_headwing_mode", opts.rpa_headwing_mode},
            {"eigensolver_method", opts.eigensolver_method},
            {"linear_algorithm", opts.linear_algorithm},
        };

    const std::vector<std::pair<std::string, bool>> bool_params
        {
            {"debug", librpa_int::global::should_output(LIBRPA_VERBOSE_DEBUG)},
            bool_pair(replace_w_head),
            bool_pair(use_fullcoul_eps),
            bool_pair(use_fullcoul_exx),
            bool_pair(use_fullcoul_wc),
            bool_pair(use_symmetry_exx),
            bool_pair(use_symmetry_gw),
            bool_pair(use_symmetry_rpa),
            bool_pair(output_abacus_gw_gf),
            bool_pair(use_shrink_abfs),
            bool_pair(use_shrink_chi),
            bool_pair(use_gpu_replace_scalapack),
            bool_pair(use_kpara_scf_eigvec),
            bool_pair(read_sigc_mat_rf),
            bool_pair(output_gw_sigc_ks_kf),
            bool_pair(output_gw_sigc_ks_mat_kf),
            bool_pair(output_exx_ks_mat_k),
            bool_pair(output_exx_mat_k),
            bool_pair(output_exx_mat_r),
            bool_pair(output_gw_sigc_mat_kf),
            bool_pair(output_gw_sigc_mat_rf),
            bool_pair(output_gw_sigc_mat_rt),
            bool_pair(output_wc_rf),
            bool_pair(output_wc_rf_atom_pair),
            bool_pair(output_chi0_rf),
            bool_pair(output_chi0_static),
            bool_pair(use_qpe_adaptive_damp),
            bool_pair(use_qpe_legacy_update),
            bool_pair(override_qpe_solver_nan),
            bool_pair(use_hedin_shift),
        };

    for (const auto &[k, v] : str_params) ss << k << " = " << v << endl;
    ss << "anacon_method = " << get_anacon_string(opts.anacon_method) << endl;
    ss << "gamma_cell_quad = " << get_gamma_cell_quad_string(opts.gamma_cell_quad) << endl;

    for (const auto &[k, v] : int_params) ss << k << " = " << v << endl;

    ss << "libri_chi0_collect_max_bytes = "
       << opts.libri_chi0_collect_max_bytes << endl;

    for (const auto &[k, v] : double_params) ss << k << " = " << v << endl;

    for (const auto &[k, v] : bool_params) ss << k << " = " << boolalpha << v << endl;

    return ss.str();
}

#undef normal_pair
#undef bool_pair

LibrpaAnalyContMethod get_anacon_method(const std::string &method)
{
    if (method == "pade") return LIBRPA_ANACON_PADE;
    if (method == "aaa") return LIBRPA_ANACON_AAA;
    if (method == "ridge") return LIBRPA_ANACON_RIDGE;
    throw std::runtime_error("anacon_method must be pade, aaa or ridge");
}

std::string get_anacon_string(LibrpaAnalyContMethod method) noexcept
{
    if (method == LIBRPA_ANACON_PADE) return "pade";
    if (method == LIBRPA_ANACON_AAA) return "aaa";
    if (method == LIBRPA_ANACON_RIDGE) return "ridge";
    return "unset";
}

LibrpaGammaCellQuad get_gamma_cell_quad(const std::string &method)
{
    if (method == "lebedev_norm") return LIBRPA_GAMMA_QUAD_LEBEDEV_NORM;
    if (method == "lebedev_raw") return LIBRPA_GAMMA_QUAD_LEBEDEV_RAW;
    if (method == "voronoi") return LIBRPA_GAMMA_QUAD_VORONOI;
    throw std::runtime_error("gamma_cell_quad must be lebedev_norm, lebedev_raw or voronoi");
}

std::string get_gamma_cell_quad_string(LibrpaGammaCellQuad method) noexcept
{
    if (method == LIBRPA_GAMMA_QUAD_LEBEDEV_NORM) return "lebedev_norm";
    if (method == LIBRPA_GAMMA_QUAD_LEBEDEV_RAW) return "lebedev_raw";
    if (method == LIBRPA_GAMMA_QUAD_VORONOI) return "voronoi";
    return "unset";
}

LibrpaTimeFreqGrid get_tfgrid_type(const std::string& grid_str)
{
    if (grid_str == "unset")
        return LIBRPA_TFGRID_UNSET;
    if (grid_str == "GL")
        return LIBRPA_TFGRID_GAUSS_LEGENDRE;
    if (grid_str == "split-GL")
        return LIBRPA_TFGRID_SPLIT_GAUSS_LEGENDRE;
    if (grid_str == "GC-I")
        return LIBRPA_TFGRID_GAUSS_CHEBYSHEV_I;
    if (grid_str == "GL-II")
        return LIBRPA_TFGRID_GAUSS_CHEBYSHEV_II;
    if (grid_str == "minimax")
        return LIBRPA_TFGRID_MINIMAX;
    if (grid_str == "evenspaced")
        return LIBRPA_TFGRID_EVEN_SPACED;
    if (grid_str == "evenspaced_tf")
        return LIBRPA_TFGRID_EVEN_SPACED_TF;
    throw std::runtime_error("Unknown time-frequency grid string: " + grid_str);
}

std::string get_tfgrid_string(const LibrpaTimeFreqGrid& grid_type) noexcept
{
    if (grid_type == LIBRPA_TFGRID_GAUSS_LEGENDRE)
        return "GL";
    if (grid_type == LIBRPA_TFGRID_SPLIT_GAUSS_LEGENDRE)
        return "split-GL";
    if (grid_type == LIBRPA_TFGRID_GAUSS_CHEBYSHEV_I)
        return "GC-I";
    if (grid_type == LIBRPA_TFGRID_GAUSS_CHEBYSHEV_II)
        return "GL-II";
    if (grid_type == LIBRPA_TFGRID_MINIMAX)
        return "minimax";
    if (grid_type == LIBRPA_TFGRID_EVEN_SPACED)
        return "evenspaced";
    if (grid_type == LIBRPA_TFGRID_EVEN_SPACED_TF)
        return "evenspaced_tf";
    return "unset";
}

LibrpaParallelRouting get_parallel_routing(const std::string& routing_str_low)
{
    if (routing_str_low == "auto") return LIBRPA_ROUTING_AUTO;
    if (routing_str_low == "rtau") return LIBRPA_ROUTING_RTAU;
    if (routing_str_low == "atompair") return LIBRPA_ROUTING_ATOMPAIR;
    if (routing_str_low == "libri") return LIBRPA_ROUTING_LIBRI;
    throw std::runtime_error("Unknown parallel routing string: " + routing_str_low);
}

std::string get_routing_string(LibrpaParallelRouting routing)
{
    if (routing == LIBRPA_ROUTING_AUTO) return "auto";
    if (routing == LIBRPA_ROUTING_ATOMPAIR) return "atompair";
    if (routing == LIBRPA_ROUTING_RTAU) return "rtau";
    if (routing == LIBRPA_ROUTING_LIBRI) return "libri";
    return "unset";
}

LibrpaMethod get_method(const std::string& method_str_low)
{
    if (method_str_low == "auto") return LIBRPA_METHOD_AUTO;
    if (method_str_low == "space_time") return LIBRPA_METHOD_SPACE_TIME;
    if (method_str_low == "conventional") return LIBRPA_METHOD_CONVENTIONAL;
    throw std::runtime_error("Unknown method string: " + method_str_low);
}

std::string get_method_string(LibrpaMethod method)
{
    if (method == LIBRPA_METHOD_AUTO) return "auto";
    if (method == LIBRPA_METHOD_SPACE_TIME) return "space_time";
    if (method == LIBRPA_METHOD_CONVENTIONAL) return "conventional";
    return "unset";
}

std::string get_verbose_string(LibrpaVerbose verbose)
{
    if (verbose == LIBRPA_VERBOSE_DEBUG) return "debug";
    if (verbose == LIBRPA_VERBOSE_WARN) return "warn";
    if (verbose == LIBRPA_VERBOSE_INFO) return "info";
    if (verbose == LIBRPA_VERBOSE_CRITICAL) return "critical";
    return "silent";
}

LibrpaVerbose get_verbose(const std::string& verbose_str_low)
{
    if (verbose_str_low == "debug") return LIBRPA_VERBOSE_DEBUG;
    if (verbose_str_low == "warn") return LIBRPA_VERBOSE_WARN;
    if (verbose_str_low == "warning") return LIBRPA_VERBOSE_WARN;
    if (verbose_str_low == "info") return LIBRPA_VERBOSE_INFO;
    if (verbose_str_low == "critical") return LIBRPA_VERBOSE_CRITICAL;
    if (verbose_str_low == "silent") return LIBRPA_VERBOSE_SILENT;
    throw std::runtime_error("Unknown verbose level string: " + verbose_str_low);
}

}
