#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <valarray>
#include <vector>

#include "../core/epsilon.h"
#include "../io/global_io.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../utils/constants.h"
#include "mpi_test_config.h"

using namespace librpa_int;

namespace
{
Matz inverse(const Matz &input)
{
    auto matrix = input.copy();
    const int n = matrix.nr();
    std::vector<int> pivots(n);
    std::vector<std::complex<double>> work(n * n);
    int info = 0;
    LapackConnector::getrf_f(n, n, matrix.ptr(), n, pivots.data(), info);
    assert(info == 0);
    LapackConnector::getri_f(n, matrix.ptr(), n, pivots.data(), work.data(), n * n, info);
    assert(info == 0);
    return matrix;
}

Matz collect_matrix(const Matz &local, const ArrayDesc &desc)
{
    Matz result(desc.m(), desc.n(), MAJOR::COL);
    for (int i = 0; i != local.nr(); ++i)
        for (int j = 0; j != local.nc(); ++j)
            result(desc.indx_l2g_r(i), desc.indx_l2g_c(j)) = local(i, j);
    MPI_Allreduce(MPI_IN_PLACE, result.ptr(), result.size(), MPI_CXX_DOUBLE_COMPLEX, MPI_SUM,
                  desc.comm());
    return result;
}

Matz collect_response(const Chi0 &response, double frequency, const Vector3_Order<double> &q,
                      int naux)
{
    Matz result(naux, naux, MAJOR::COL);
    int owners = 0;
    const auto &blocks = response.get_chi0_q();
    if (blocks.count(frequency) && blocks.at(frequency).count(q))
    {
        const auto &pairs = blocks.at(frequency).at(q);
        if (pairs.count(0) && pairs.at(0).count(0))
        {
            owners = 1;
            for (int i = 0; i != naux; ++i)
                for (int j = 0; j != naux; ++j) result(i, j) = pairs.at(0).at(0)(i, j);
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &owners, 1, MPI_INT, MPI_SUM, response.comm_h.comm);
    MPI_Allreduce(MPI_IN_PLACE, result.ptr(), result.size(), MPI_CXX_DOUBLE_COMPLEX, MPI_SUM,
                  response.comm_h.comm);
    assert(owners == 1);
    return result;
}

double check_matrix(const Matz &actual, const Matz &expected)
{
    double error = 0.0;
    for (std::size_t i = 0; i != actual.size(); ++i)
    {
        assert(std::isfinite(actual.ptr()[i].real()));
        assert(std::isfinite(actual.ptr()[i].imag()));
        error = std::max(error, std::abs(actual.ptr()[i] - expected.ptr()[i]));
    }
    if (error > 1e-10)
    {
        std::cerr << "strict-2D production Wc error: " << error << '\n';
        for (int i = 0; i != actual.nr(); ++i)
            for (int j = 0; j != actual.nc(); ++j)
                std::cerr << i << ',' << j << " actual=" << actual(i, j)
                          << " expected=" << expected(i, j) << '\n';
    }
    assert(error < 1e-10);
    return error;
}

void test_complete_wc(const BlacsCtxtHandler &blacs_h, const Matz &rotation,
                       bool gpu = false, bool filtered = false, bool kpara = false)
{
    const int naux = rotation.nr();
    const int retained = filtered ? naux - 1 : naux;
    const int nbody = retained - 1;
    const double threshold = filtered ? 0.5 : 0.;
    PeriodicBoundaryData pbc;
    pbc.set_latvec({4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 12.0});
    pbc.set_kgrids_kvec(2, 1, 1, {0.0, 0.0, 0.0, PI / 4.0, 0.0, 0.0});
    pbc.set_kq_mapping({0, 1});
    AtomicBasis basis_wfc({2});
    AtomicBasis basis_abf({static_cast<std::size_t>(naux)});
    MeanField mf(1, 2, 2, 2);
    for (int k = 0; k != 2; ++k)
    {
        mf.get_eigenvals()[0](k, 0) = -0.5;
        mf.get_eigenvals()[0](k, 1) = 0.5;
        mf.get_weight()[0](k, 0) = 1.0;
        mf.get_weight()[0](k, 1) = 0.0;
        auto &wfc = mf.get_eigenvectors()[0][0][k];
        wfc.create(2, 2);
        wfc.zero_out();
        wfc(0, 0) = wfc(1, 1) = 1.0;
    }
    TFGrids grids(6);
    grids.generate_minimax(1.0, 8.0);
    const auto frequencies = grids.get_freq_nodes();
    velocity_matrix_t velocity;
    initialize_velocity_matrix(velocity, 1, 2, 2);
    for (int k = 0; k != 2; ++k)
        for (int alpha = 0; alpha != 2; ++alpha)
            velocity[0][k][alpha](0, 1) = velocity[0][k][alpha](1, 0) = 0.2 + 0.1 * alpha;

    // Distinct regular eigenvalues and a mixed head eigenvector expose basis errors.
    Matz root(naux, naux, MAJOR::COL);
    for (int i = 0; i != naux; ++i) root(i, i) = 4.0 * std::pow(0.5, i);
    const auto scaled_eigenvectors = rotation * root;
    const auto full_root = scaled_eigenvectors * rotation.get_transpose(true);
    const auto coulomb = full_root * full_root;
    auto retained_root = root.copy();
    if (filtered) retained_root(naux - 1, naux - 1) = 0.;
    const auto sqrt_coulomb = filtered ? rotation * retained_root * rotation.get_transpose(true) : full_root;
    atpair_k_cplx_mat_t coulomb_blocks;
    // LibRI collects unique owner blocks; replicated inputs would be summed.
    for (const auto &q : pbc.klist_coul)
    {
        if (blacs_h.myid != 0) continue;
        auto block = std::make_shared<ComplexMatrix>(naux, naux);
        for (int i = 0; i != naux; ++i)
            for (int j = 0; j != naux; ++j) (*block)(i, j) = coulomb(i, j);
        coulomb_blocks[0][0][q] = block;
    }
    Cs_LRI coefficients;
    coefficients.use_libri = true;
    RI::Tensor<double> tensor({static_cast<std::size_t>(naux), 2UL, 2UL});
    const double transition[4] = {0.2, -0.1, 0.3, 0.15};
    for (int mu = 0; mu != naux; ++mu)
        for (int lambda = 0; lambda != naux; ++lambda)
        {
            const double value = rotation(mu, lambda).real() * transition[lambda];
            tensor(mu, 0, 1) += value;
            tensor(mu, 1, 0) += value;
        }
    if (blacs_h.myid == 0) coefficients.data_libri[0][{0, {0, 0, 0}}] = tensor;
    KPointBlacsParallelContext kctx(KPointBlacsProcessShape(kpara ? std::min(2, blacs_h.nprocs) : 1,
        kpara ? blacs_h.nprocs / std::min(2, blacs_h.nprocs) : blacs_h.nprocs, true),
                                    MPI_COMM_WORLD, 2);
    ArrayDesc desc_wfc(kctx.blacs_h);
    desc_wfc.init(2, 2, 1, 1, 0, 0);
    ArrayDesc desc(blacs_h);
    desc.init(naux, naux, 1, 1, 0, 0);
    SymmetryContext symmetry;
    Chi0 response(mf, basis_wfc, basis_abf, pbc, symmetry, grids, kctx, desc_wfc, false, false);
    std::map<Vector3_Order<double>, ComplexMatrix> no_shrink;
    const std::vector<atpair_t> local_pairs =
        blacs_h.myid == 0 ? std::vector<atpair_t>{{0, 0}} : std::vector<atpair_t>{};
    response.build(LIBRPA_ROUTING_LIBRI, LIBRPA_METHOD_AUTO, coefficients, local_pairs, basis_abf,
                   no_shrink, blacs_h);

    diele_func headwing(mf, velocity, pbc.kfrac_list, basis_wfc, basis_abf, frequencies, 2, 2, 1,
                        naux, pbc, global::mpi_comm_global_h, blacs_h);
    headwing.configure_strict_2d_coulomb_head(true, TWO_PI);
    headwing.init(0.0, coulomb_blocks);
    headwing.cal_head();
    headwing.cal_wing(coefficients, 0.0, coulomb_blocks);
    diele_func reference = headwing;
    auto scaled_local = get_local_mat(scaled_eigenvectors, desc);
    reference.wing_mu_to_lambda(scaled_local, desc, retained);
    ArrayDesc desc_body(blacs_h);
    desc_body.init_square_blk(nbody, nbody, 0, 0);
    ArrayDesc desc_wing(blacs_h);
    desc_wing.init(nbody, 3, desc_body.mb(), 1, 0, 0);

    std::vector<double> qx(5000), qy(5000), weights(5000, TWO_PI / 5000), qmax(5000);
    for (int i = 0; i != 5000; ++i)
    {
        qx[i] = std::cos(TWO_PI * i / 5000);
        qy[i] = std::sin(TWO_PI * i / 5000);
        qmax[i] = TWO_PI * std::min(pbc.G.e11 / (4.0 * std::abs(qx[i])),
                                    pbc.G.e22 / (2.0 * std::abs(qy[i])));
    }
    const double gamma_area = TWO_PI * TWO_PI * pbc.G.e11 * pbc.G.e22 / 2.0;
    Matz regular_root(nbody, nbody, MAJOR::COL);
    for (int i = 0; i != nbody; ++i) regular_root(i, i) = root(i + 1, i + 1);
    std::map<double, std::map<Vector3_Order<double>, Matz>> expected;
    for (std::size_t f = 0; f != frequencies.size(); ++f)
    {
        auto wing = collect_matrix(reference.get_rpa_chi0v_wing(f), desc_wing);
        wing *= -1.0;
        assert(wing.absmax() > 1e-6);
        // The velocity inputs fix y/x = 1.5 and z = 0 independently of the
        // auxiliary basis. This detects a wrong Cartesian block distribution.
        for (int i = 0; i != nbody; ++i)
        {
            assert(std::abs(wing(i, 1) - 1.5 * wing(i, 0)) < 1e-12);
            assert(std::abs(wing(i, 2)) < 1e-12);
        }
        auto head = reference.get_rpa_chi0v_head(f);
        head *= -1.0;
        for (int i = 0; i != 3; ++i) head(i, i) += 1.0;
        for (const auto &q : pbc.klist_coul)
        {
            const auto chi = collect_response(response, frequencies[f], q, naux);
            auto epsilon = sqrt_coulomb * chi * sqrt_coulomb;
            epsilon *= -1.0;
            for (int i = 0; i != naux; ++i) epsilon(i, i) += 1.0;
            if (is_gamma_point(q))
            {
                const auto coulomb_epsilon = rotation.get_transpose(true) * epsilon * rotation;
                Matz body(nbody, nbody, MAJOR::COL);
                for (int i = 0; i != nbody; ++i)
                    for (int j = 0; j != nbody; ++j) body(i, j) = coulomb_epsilon(i + 1, j + 1);
                const auto body_inv = inverse(body);
                const auto bw = body_inv * wing;
                const auto wb = wing.get_transpose(true) * body_inv;
                const auto lind = head - wing.get_transpose(true) * bw;
                auto wc = strict_2d_average_wc_coulomb_basis(body_inv, bw, wb, lind, regular_root,
                                                             qx, qy, weights, qmax, gamma_area);
                wc = strict_2d_transform_pw_wc_to_auxiliary_basis(
                    wc, reference.get_strict_2d_pw_to_auxiliary_scale());
                if (filtered)
                {
                    Matz embedded(naux, naux, MAJOR::COL);
                    for (int i = 0; i < retained; ++i)
                        for (int j = 0; j < retained; ++j) embedded(i, j) = wc(i, j);
                    expected[frequencies[f]][q] = rotation * embedded * rotation.get_transpose(true);
                }
                else expected[frequencies[f]][q] = rotation * wc * rotation.get_transpose(true);
            }
            else
            {
                auto eps_inv = inverse(epsilon);
                for (int i = 0; i != naux; ++i) eps_inv(i, i) -= 1.0;
                expected[frequencies[f]][q] = sqrt_coulomb * eps_inv * sqrt_coulomb;
            }
        }
    }
    const auto head_values = headwing.get_head_vec();
    const std::vector<double> epsmac(head_values.begin(), head_values.end());
    auto wc_coulomb_blocks = coulomb_blocks;
    if (blacs_h.myid == 0)
        std::cout << "STRICT_2D_GW_CALLER backend=" << (gpu ? "gpu" : "cpu")
                  << " projections=cpu"
                  << " naux=" << naux << " nfreq=" << frequencies.size()
                  << " retained=" << retained << " cutoff=" << threshold
                  << " nq=" << pbc.klist_coul.size()
                  << " cpu_body=physical_radial_oracle" << std::endl;
    // The independent response/oracle above is unchanged. Select W's SCF
    // state explicitly here to test the k-group context boundary in isolation.
    Chi0 screened(mf, basis_wfc, basis_abf, pbc, symmetry, grids, kctx, desc_wfc, kpara, false);
    auto response_data = response.take_chi0_q();
    screened.swap_chi0_q(response_data);
    const auto actual =
        compute_Wc_freq_q(screened, coulomb_blocks, wc_coulomb_blocks, threshold, true, 3, epsmac,
                                &headwing, blacs_h, desc, false, ".",
                                gpu, "scalapack", gpu ? "ddla" : "scalapack").complex_q;
    assert(actual.size() == frequencies.size());
    double maximum_error = 0.;
    for (const auto &frequency : expected)
    {
        assert(actual.at(frequency.first).size() == pbc.klist_coul.size());
        for (const auto &q : frequency.second)
            maximum_error = std::max(maximum_error,
                check_matrix(collect_matrix(actual.at(frequency.first).at(q.first), desc), q.second));
    }
    if (blacs_h.myid == 0)
        std::cout << "STRICT_2D_GW_CALLER_PASS backend=" << (gpu ? "gpu" : "cpu")
                  << " projections=cpu"
                  << " retained=" << retained
                  << " max_error=" << maximum_error << std::endl;
}

void test_anisotropic_zero_wing_constant_body(const BlacsCtxtHandler &blacs_h,
                                              bool gpu = false, bool kpara = false)
{
    // Direct rows (0,5,0), (-80,0,0), (0,0,20) Bohr with 1x16x1 mesh give
    // Gamma-cell widths (0.00078125, 0.2) and raw 5000-point area ratio ~1.004105.
    // With zero velocity (vanishing wings), the regular body Wc must equal the
    // exact constant v * (1 / (1 + t) - 1) with zero numerical-area bias.
    constexpr int naux = 2;
    constexpr int nk = 16;
    PeriodicBoundaryData pbc;
    pbc.set_latvec({0.0, 5.0, 0.0, -80.0, 0.0, 0.0, 0.0, 0.0, 20.0});
    std::vector<double> kvecs;
    kvecs.reserve(3 * nk);
    for (int j = 0; j != nk; ++j)
    {
        const double frac_y = static_cast<double>(j) / nk;
        const auto kcart = Vector3<double>(0.0, frac_y, 0.0) * pbc.G;
        kvecs.push_back(kcart.x * TWO_PI);
        kvecs.push_back(kcart.y * TWO_PI);
        kvecs.push_back(kcart.z * TWO_PI);
    }
    pbc.set_kgrids_kvec(1, nk, 1, kvecs);
    std::vector<int> kq_map(nk);
    for (int j = 0; j != nk; ++j) kq_map[j] = j;
    pbc.set_kq_mapping(kq_map);

    AtomicBasis basis_wfc({2});
    AtomicBasis basis_abf({naux});
    MeanField mf(1, nk, 2, 2);
    for (int k = 0; k != nk; ++k)
    {
        mf.get_eigenvals()[0](k, 0) = -0.5;
        mf.get_eigenvals()[0](k, 1) = 0.5;
        mf.get_weight()[0](k, 0) = 2.0 / nk;
        mf.get_weight()[0](k, 1) = 0.0;
        auto &wfc = mf.get_eigenvectors()[0][0][k];
        wfc.create(2, 2);
        wfc.zero_out();
        wfc(0, 0) = wfc(1, 1) = 1.0;
    }
    TFGrids grids(1);
    grids.generate_evenspaced_tf(0.5, 0.5, 0.5, 0.5);
    const auto frequencies = grids.get_freq_nodes();
    velocity_matrix_t velocity;
    initialize_velocity_matrix(velocity, 1, nk, 2);

    const double v_head = 16.0;
    const double v_body = 4.0;
    atpair_k_cplx_mat_t coulomb_blocks;
    for (const auto &q : pbc.klist_coul)
    {
        if (blacs_h.myid != 0) continue;
        auto block = std::make_shared<ComplexMatrix>(naux, naux);
        block->zero_out();
        (*block)(0, 0) = v_head;
        (*block)(1, 1) = v_body;
        coulomb_blocks[0][0][q] = block;
    }

    KPointBlacsParallelContext kctx(
        KPointBlacsProcessShape(kpara ? std::min(2, blacs_h.nprocs) : 1,
                                kpara ? blacs_h.nprocs / std::min(2, blacs_h.nprocs)
                                      : blacs_h.nprocs,
                                true),
        MPI_COMM_WORLD, nk);
    ArrayDesc desc_wfc(kctx.blacs_h);
    desc_wfc.init(2, 2, 1, 1, 0, 0);
    ArrayDesc desc(blacs_h);
    desc.init(naux, naux, 1, 1, 0, 0);
    SymmetryContext symmetry;
    Chi0 response(mf, basis_wfc, basis_abf, pbc, symmetry, grids, kctx, desc_wfc, kpara, false);
    const double chi_body = -0.15;
    using ResponseMap =
        std::map<double, std::map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>>;
    auto &response_blocks = const_cast<ResponseMap &>(response.get_chi0_q());
    if (blacs_h.myid == 0)
    {
        for (const auto &q : pbc.klist_coul)
        {
            auto &chi = response_blocks[frequencies[0]][q][0][0];
            chi.create(naux, naux);
            chi.zero_out();
            chi(1, 1) = chi_body;
        }
    }

    diele_func headwing(mf, velocity, pbc.kfrac_list, basis_wfc, basis_abf, frequencies, 2, 2, 1,
                        naux, pbc, global::mpi_comm_global_h, blacs_h);
    headwing.configure_strict_2d_coulomb_head(true, TWO_PI);
    headwing.init(0.0, coulomb_blocks);
    headwing.cal_head();
    headwing.init_wing(0.0, coulomb_blocks);
    headwing.set_0_wing();

    const auto head_values = headwing.get_head_vec();
    const std::vector<double> epsmac(head_values.begin(), head_values.end());
    auto wc_coulomb_blocks = coulomb_blocks;
    const auto actual =
        compute_Wc_freq_q(response, coulomb_blocks, wc_coulomb_blocks, 0.0, true, 3, epsmac,
                          &headwing, blacs_h, desc, false, ".", gpu, "scalapack",
                          gpu ? "ddla" : "scalapack")
            .complex_q;
    const auto gamma_wc = collect_matrix(actual.at(frequencies[0]).at(pbc.klist_coul[0]), desc);
    const double t = -v_body * chi_body;
    Matz expected(naux, naux, MAJOR::COL);
    expected(1, 1) = v_body * (1.0 / (1.0 + t) - 1.0);
    const double err = check_matrix(gamma_wc, expected);
    if (blacs_h.myid == 0)
        std::cout << "STRICT_2D_GW_ANISOTROPIC_CONSTANT_BODY_PASS max_error=" << err << std::endl;
}
}  // namespace

int main(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, LIBRPA_MPI_THREAD_LEVEL, &provided);
    global::init_global_mpi(MPI_COMM_WORLD);
    global::init_global_io(false, "stdout", false);
    bool gpu = false;
    bool kpara = false;
    bool valid = true;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg(argv[i]);
        if (arg == "--gpu") gpu = true;
        else if (arg == "--kpara") kpara = true;
        else valid = false;
    }
    if (!valid)
    {
        if (global::mpi_comm_global_h.is_root()) std::cerr << "Expected --gpu and/or --kpara\n";
        global::finalize_global_io(); global::finalize_global_mpi(); MPI_Finalize();
        return 2;
    }
#if !defined(LIBRPA_USE_CUDA) && !defined(LIBRPA_USE_HIP)
    if (gpu)
    {
        if (global::mpi_comm_global_h.is_root())
            std::cerr << "--gpu requires a CUDA/HIP build and an allocated GPU owning handle; CPU fallback is not a GPU test\n";
        global::finalize_global_io(); global::finalize_global_mpi(); MPI_Finalize();
        return 2;
    }
#endif
    {
        BlacsCtxtHandler blacs_h(MPI_COMM_WORLD);
        blacs_h.init();
        blacs_h.set_square_grid();
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
        if (gpu)
        {
            blacs_h.init_ddla_handle(ddla::DdlaBackend::GPU);
            if (blacs_h.ddla_handle == nullptr ||
                ddla::ddlaGetBackend(blacs_h.ddla_handle) != ddla::DdlaBackend::GPU)
                throw std::runtime_error("Strict-2D full GPU caller requires the initialized owning GPU handle");
            ddla::DDLA_CHECK(ddla::ddlaSetDevice(blacs_h.ddla_handle));
        }
#endif
        // Three regular channels make a 2x2 MPI grid expose Cartesian block
        // sizes of 1 versus 2, which a two-channel body cannot distinguish.
        Matz identity(4, 4, MAJOR::COL);
        for (int i = 0; i != 4; ++i) identity(i, i) = 1.0;
        Matz rotation(4, 4, MAJOR::COL);
        const double values[3][3] = {{0.36, -0.8, 0.48}, {0.48, 0.6, 0.64}, {-0.8, 0.0, 0.6}};
        for (int i = 0; i != 3; ++i)
            for (int j = 0; j != 3; ++j) rotation(i, j) = values[i][j];
        rotation(3, 3) = 1.0;
        test_complete_wc(blacs_h, identity, gpu, false, kpara);
        test_complete_wc(blacs_h, rotation, gpu, false, kpara);
        test_anisotropic_zero_wing_constant_body(blacs_h, gpu, kpara);
        if (gpu)
        {
            test_complete_wc(blacs_h, identity, true, true, kpara);
            test_complete_wc(blacs_h, rotation, true, true, kpara);
        }
        if (gpu && blacs_h.myid == 0)
            std::cout << "STRICT_2D_GW_GPU_FULL_CALLER_PASS cases=4" << std::endl;
    }
    global::finalize_global_io();
    global::finalize_global_mpi();
    MPI_Finalize();
    return 0;
}
