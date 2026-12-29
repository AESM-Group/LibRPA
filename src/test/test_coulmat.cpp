#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "librpa_compute.h"
#include "librpa_input.h"
#include "../api/instance_manager.h"
#include "../core/coulmat.h"
#include "../io/global_io.h"
#include "../mpi/base_mpi.h"
#include "../utils/constants.h"
#include "fft_test_log.h"

using namespace librpa_int;

namespace
{

void add_scalar_vq_block(atpair_k_cplx_mat_t& vq, const atom_t atom_i, const atom_t atom_j,
                         const Vector3_Order<double>& q, const std::complex<double> value)
{
    auto block = std::make_shared<ComplexMatrix>(1, 1);
    (*block)(0, 0) = value;
    vq[atom_i][atom_j][q] = std::move(block);
}

void add_scalar_vq_blocks(atpair_k_cplx_mat_t& vq, const Vector3_Order<double>& q,
                          const std::map<atom_t, std::map<atom_t, std::complex<double>>>& blocks)
{
    for (const auto& [atom_i, row] : blocks)
    {
        for (const auto& [atom_j, value] : row)
        {
            add_scalar_vq_block(vq, atom_i, atom_j, q, value);
        }
    }
}

void scale_replicated_collective_input(atpair_k_cplx_mat_t& vq)
{
    const double scale = 1.0 / static_cast<double>(global::mpi_comm_global_h.nprocs);
    for (auto& [atom_i, row] : vq)
    {
        (void)atom_i;
        for (auto& [atom_j, q_blocks] : row)
        {
            (void)atom_j;
            for (auto& [q, block] : q_blocks)
            {
                (void)q;
                *block *= scale;
            }
        }
    }
}

PeriodicBoundaryData make_full_pbc()
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    const std::vector<double> kvecs{0.0, 0.0, 0.0, TWO_PI / 3.0, 0.0, 0.0, TWO_PI * 2.0 / 3.0,
                                    0.0, 0.0};
    pbc.set_kgrids_kvec(3, 1, 1, kvecs);
    return pbc;
}

PeriodicBoundaryData make_reduced_pbc()
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    const std::vector<double> kvecs_ibz{0.0, 0.0, 0.0, TWO_PI / 3.0, 0.0, 0.0};
    const std::vector<std::vector<Vector3_Order<double>>> full_kstars{
        {{0.0, 0.0, 0.0}}, {{1.0 / 3.0, 0.0, 0.0}, {-1.0 / 3.0, 0.0, 0.0}}};
    pbc.set_irreducible_kgrids_kvec(3, 1, 1, kvecs_ibz, full_kstars);
    return pbc;
}

SymmetryContext make_two_atom_inversion_context(const PeriodicBoundaryData& pbc)
{
    SymmetryContext ctx;
    const Matrix3 lattice(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    ctx.set_crystal_structure(lattice, lattice, {{0, 0}, {1, 0}},
                              {{0, {0.25, 0.0, 0.0}}, {1, {0.75, 0.0, 0.0}}});

    SymmetryOperation identity;
    identity.rotation.Identity();
    identity.translation = {0.0, 0.0, 0.0};

    SymmetryOperation inversion;
    inversion.rotation = Matrix3(-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    inversion.translation = {0.0, 0.0, 0.0};

    ctx.set_rspace_operations({identity, inversion});
    ctx.set_available();
    ctx.build_periodic_mappings(pbc, pbc.Rlist);
    ctx.build_rsh_rotations(
        {-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M}, 0);
    ctx.build_kstar_member_rotations(0);
    return ctx;
}

SymmetryContext make_single_atom_antiunitary_context(const PeriodicBoundaryData& pbc)
{
    SymmetryContext ctx;
    const Matrix3 lattice(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    ctx.set_crystal_structure(lattice, lattice, {{0, 0}}, {{0, {0.0, 0.0, 0.0}}});

    SymmetryOperation identity;
    identity.rotation.Identity();
    identity.translation = {0.0, 0.0, 0.0};
    ctx.set_rspace_operations({identity});

    SymmetrySpinOperation spin_unitary;
    SymmetrySpinOperation spin_antiunitary;
    spin_antiunitary.antiunitary = true;
    ctx.set_symmetry_spin_operations({spin_unitary, spin_antiunitary}, false);

    ctx.set_available();
    ctx.build_periodic_mappings(pbc, pbc.Rlist);
    ctx.build_rsh_rotations(
        {-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M}, 0);
    ctx.build_kstar_member_rotations(0);
    return ctx;
}

void assert_full_vr_matches_full(const atpair_R_mat_t& actual, const atpair_R_mat_t& expected,
                                 const double tolerance = 1e-12)
{
    assert(!actual.empty());
    assert(actual.size() == expected.size());
    for (const auto& [atom_i, row] : actual)
    {
        assert(expected.count(atom_i) != 0);
        assert(row.size() == expected.at(atom_i).size());
        for (const auto& [atom_j, R_blocks] : row)
        {
            assert(expected.at(atom_i).count(atom_j) != 0);
            assert(R_blocks.size() == expected.at(atom_i).at(atom_j).size());
            for (const auto& [R, block] : R_blocks)
            {
                assert(expected.at(atom_i).at(atom_j).count(R) != 0);
                const auto& reference = expected.at(atom_i).at(atom_j).at(R);
                assert(block != nullptr && reference != nullptr);
                assert(block->nr == reference->nr && block->nc == reference->nc);
                for (std::size_t index = 0; index != block->size; ++index)
                {
                    const double difference = std::abs(block->c[index] - reference->c[index]);
                    if (difference >= tolerance)
                    {
                        std::cerr << "V(R) mismatch for atom_pair=(" << atom_i << "," << atom_j
                                  << ") R=(" << R.x << "," << R.y << "," << R.z
                                  << ") index=" << index << " actual=" << block->c[index]
                                  << " expected=" << reference->c[index]
                                  << " difference=" << difference << std::endl;
                    }
                    assert(difference < tolerance);
                }
            }
        }
    }
}

void test_vq_to_full_vr_inversion_matches_full_bz()
{
    const auto pbc_full = make_full_pbc();
    const auto pbc_symmetry = make_reduced_pbc();
    auto symmetry_context = make_two_atom_inversion_context(pbc_symmetry);

    AtomicBasis basis_abf(std::vector<std::size_t>{1, 1});
    basis_abf.set_l_shells({{0}, {0}});

    const std::map<atom_t, std::map<atom_t, std::complex<double>>> gamma_blocks{
        {0, {{0, {1.5, 0.0}}, {1, {0.4, 0.0}}}}, {1, {{1, {1.5, 0.0}}}}};
    const std::map<atom_t, std::map<atom_t, std::complex<double>>> representative_blocks{
        {0, {{0, {2.1, 0.0}}, {1, {-0.7, 0.5}}}}, {1, {{1, {1.4, 0.0}}}}};
    const std::map<atom_t, std::map<atom_t, std::complex<double>>> inversion_blocks{
        {0, {{0, {1.4, 0.0}}, {1, {-0.7, -0.5}}}}, {1, {{1, {2.1, 0.0}}}}};

    atpair_k_cplx_mat_t vq_symmetry;
    add_scalar_vq_blocks(vq_symmetry, pbc_symmetry.klist.at(0), gamma_blocks);
    add_scalar_vq_blocks(vq_symmetry, pbc_symmetry.klist.at(1), representative_blocks);
    scale_replicated_collective_input(vq_symmetry);

    atpair_k_cplx_mat_t vq_full;
    add_scalar_vq_blocks(vq_full, pbc_full.klist.at(0), gamma_blocks);
    add_scalar_vq_blocks(vq_full, pbc_full.klist.at(1), representative_blocks);
    add_scalar_vq_blocks(vq_full, pbc_full.klist.at(2), inversion_blocks);

    SymmetryContext no_symmetry;
    bool full_result_replicated = true;
    const auto expected = FT_Vq(global::mpi_comm_global_h, basis_abf, no_symmetry, vq_full,
                                pbc_full, false, false, &full_result_replicated);
    FFTTestLog log;
    bool symmetry_result_replicated = false;
    const auto actual = FT_Vq(global::mpi_comm_global_h, basis_abf, symmetry_context, vq_symmetry,
                              pbc_symmetry, false, true, &symmetry_result_replicated);

    assert(!full_result_replicated);
    assert(symmetry_result_replicated);
    log.check_fft("FFT Coulomb q->R blocks: ");
    assert_full_vr_matches_full(actual, expected);
}

void test_vq_to_full_vr_antiunitary_matches_full_bz()
{
    const auto pbc_full = make_full_pbc();
    const auto pbc_symmetry = make_reduced_pbc();
    auto symmetry_context = make_single_atom_antiunitary_context(pbc_symmetry);

    AtomicBasis basis_abf(std::vector<std::size_t>{1});
    basis_abf.set_l_shells({{0}});

    atpair_k_cplx_mat_t vq_symmetry;
    add_scalar_vq_block(vq_symmetry, 0, 0, pbc_symmetry.klist.at(0), {1.5, 0.0});
    add_scalar_vq_block(vq_symmetry, 0, 0, pbc_symmetry.klist.at(1), {2.1, -0.7});
    scale_replicated_collective_input(vq_symmetry);

    atpair_k_cplx_mat_t vq_full;
    add_scalar_vq_block(vq_full, 0, 0, pbc_full.klist.at(0), {1.5, 0.0});
    add_scalar_vq_block(vq_full, 0, 0, pbc_full.klist.at(1), {2.1, -0.7});
    add_scalar_vq_block(vq_full, 0, 0, pbc_full.klist.at(2), {2.1, 0.7});

    SymmetryContext no_symmetry;
    const auto expected =
        FT_Vq(global::mpi_comm_global_h, basis_abf, no_symmetry, vq_full, pbc_full, false, false);
    const auto actual = FT_Vq(global::mpi_comm_global_h, basis_abf, symmetry_context, vq_symmetry,
                              pbc_symmetry, false, true);

    assert_full_vr_matches_full(actual, expected);
}

void test_ordered_vq_with_time_reversal()
{
    // A non-square block crosses a transform tile. The Gamma block is
    // screened out. R = -2 is its own inverse on this even grid.
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1, 0, 0, 0, 1, 0, 0, 0, 1});
    pbc.set_period(4, 1, 1);
    std::reverse(pbc.Rlist.begin(), pbc.Rlist.end());
    const Vector3_Order<double> q{0.25, 0, 0}, edge{0.5, 0, 0};
    pbc.map_irk_ks = {{{0, 0, 0}, {{0, 0, 0}}}, {q, {-q, q}}, {edge, {edge}}};
    AtomicBasis basis(std::vector<std::size_t>{5, 7});
    atpair_k_cplx_mat_t vq;
    std::shared_ptr<ComplexMatrix> v = std::make_shared<ComplexMatrix>(5, 7);
    std::shared_ptr<ComplexMatrix> w = std::make_shared<ComplexMatrix>(5, 7);
    for (int k = 0; k < 35; ++k)
    {
        v->c[k] = {0.2 * k, 1.0 - 0.3 * k};
        w->c[k] = {2.0 + k, 0.0};
    }
    const MpiCommHandler &comm = global::mpi_comm_global_h;
    // In the MPI test only the last rank owns this pair.
    const bool owner = comm.myid == comm.nprocs - 1;
    if (owner)
    {
        vq[0][1][q] = v;
        vq[0][1][edge] = w;
    }
    std::function<atpair_R_mat_t(bool)> transform = [&](bool ordered) {
        FFTTestLog log;
        bool replicated = true;
        atpair_R_mat_t vr = FT_Vq(comm, basis, {}, vq, pbc, ordered, false, &replicated);
        log.check_fft("FFT Coulomb q->R blocks: ", owner);
        assert(!replicated && vr.empty() == !owner);
        return vr;
    };
    const atpair_R_mat_t unordered = transform(false);
    assert(!unordered.count(1));
    const atpair_R_mat_t vr = transform(true);
    if (!owner) return;
    assert_full_vr_matches_full(unordered, {{0, vr.at(0)}});
    for (const Vector3_Order<int> &r : pbc.Rlist)
    {
        const cplxdb phase = std::polar(1., -TWO_PI * 0.25 * r.x);
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 7; ++j)
            {
                const double e = (*w)(i, j).real() * std::cos(TWO_PI * 0.5 * r.x);
                const cplxdb z = (*v)(i, j);
                const matrix &ij = *vr.at(0).at(1).at(r);
                const matrix &ji = *vr.at(1).at(0).at(r);
                assert(std::abs(ij(i, j) - (2 * (z * phase).real() + e) / 4) < 1.e-12);
                assert(std::abs(ji(j, i) - (2 * (std::conj(z) * phase).real() + e) / 4) < 1.e-12);
            }
    }
    // An explicit reverse pair takes precedence over reconstruction.
    vq[1][0][edge] = std::make_shared<ComplexMatrix>(7, 5);
    (*vq[1][0][edge])(1, 0) = 12.;
    const atpair_R_mat_t explicit_vr = transform(true);
    for (const Vector3_Order<int> &r : pbc.Rlist)
        assert(std::abs((*explicit_vr.at(1).at(0).at(r))(1, 0) -
                        3. * std::cos(TWO_PI * 0.5 * r.x)) < 1.e-12);

    // Removing or shifting a screened point must leave the FFT result unchanged.
    pbc.map_irk_ks.erase({0, 0, 0});
    assert_full_vr_matches_full(transform(true), explicit_vr);
    const Vector3_Order<double> shifted{0.125, 0, 0};
    pbc.map_irk_ks[shifted] = {shifted};
    assert_full_vr_matches_full(transform(true), explicit_vr);

    // For a shifted mode at the even boundary, -R and its periodic
    // representative differ in phase. Check the missing reverse explicitly.
    vq.clear();
    vq[0][1][shifted] = v;
    const atpair_R_mat_t off_grid = transform(true);
    for (const Vector3_Order<int> &r : pbc.Rlist)
    {
        const cplxdb phase = std::polar(0.25, -TWO_PI * shifted.x * r.x);
        const cplxdb z = (*v)(1, 2);
        assert(std::abs((*off_grid.at(0).at(1).at(r))(1, 2) - (z * phase).real()) < 1.e-12);
        assert(std::abs((*off_grid.at(1).at(0).at(r))(2, 1) - (std::conj(z) * phase).real()) < 1.e-12);
    }
}

void test_symmetry_message_on_reordered_communicator()
{
    // Rank 0 of this communicator is the last rank of MPI_COMM_WORLD.
    MPI_Comm split;
    MPI_Comm_split(MPI_COMM_WORLD, 0, -global::myid_global, &split);
    const MpiCommHandler comm(split, true);
    const auto pbc = make_reduced_pbc();
    const auto symmetry = make_single_atom_antiunitary_context(pbc);
    AtomicBasis basis(std::vector<std::size_t>{1});
    basis.set_l_shells({{0}});
    atpair_k_cplx_mat_t vq;
    for (const auto &q : pbc.klist) add_scalar_vq_block(vq, 0, 0, q, 1.0);
    scale_replicated_collective_input(vq);

    auto *log = std::tmpfile();
    assert(log);
    auto *previous = global::pfile_redirect;
    const auto level = global::output_level;
    global::pfile_redirect = log;
    global::output_level = LIBRPA_VERBOSE_INFO;
    FT_Vq(comm, basis, symmetry, vq, pbc, false, true);
    global::output_level = level;
    global::pfile_redirect = previous;
    std::rewind(log);
    int messages = 0;
    char line[256];
    while (std::fgets(line, sizeof(line), log))
        if (std::string(line).find("EXX symmetry restores IBZ q-stars") != std::string::npos)
            ++messages;
    std::fclose(log);
    assert(messages == (comm.myid == 0 ? 1 : 0));
    MPI_Comm_free(&split);
}

void test_malformed_symmetry_block_fails_collectively()
{
    const auto &comm = global::mpi_comm_global_h;
    if (comm.nprocs == 1) return;
    const auto pbc = make_reduced_pbc();
    auto symmetry = make_two_atom_inversion_context(pbc);
    AtomicBasis basis(std::vector<std::size_t>{1, 1});
    basis.set_l_shells({{0}, {0}});
    atpair_k_cplx_mat_t vq;
    const bool owner = comm.myid == comm.nprocs - 1;
    if (owner) vq[0][1][pbc.klist.at(0)] = std::make_shared<ComplexMatrix>(2, 1);

    std::string failure;
    try
    {
        FT_Vq(comm, basis, symmetry, vq, pbc, true, true);
    }
    catch (const std::runtime_error &error)
    {
        failure = error.what();
    }
    int failed = failure.empty() ? 0 : 1;
    int failed_ranks = 0;
    comm.allreduce(&failed, &failed_ranks, 1, MPI_SUM);
    assert(failed_ranks == comm.nprocs);
    assert(failure.find(owner ? "block dimension mismatch" : "failed on another rank")
           != std::string::npos);
}

auto make_exx_handler(const MpiCommHandler &comm)
{
    std::unique_ptr<LibrpaHandler, decltype(&librpa_destroy_handler)> handler(
        librpa_create_handler(comm.comm), librpa_destroy_handler);
    const auto ds = api::get_dataset_instance(handler.get());
    ds->pbc = make_full_pbc();
    ds->basis_wfc.set(std::vector<std::size_t>{1, 1});
    ds->basis_aux.set(std::vector<std::size_t>{1, 1});
    ds->mf.set(1, 3, 2, 2, 1);
    ds->mf.get_efermi() = 0.;
    for (int ik = 0; ik < 3; ++ik)
    {
        ds->mf.get_eigenvals()[0](ik, 0) = -0.5;
        ds->mf.get_eigenvals()[0](ik, 1) = 0.5 + ik;
        ds->mf.get_weight()[0](ik, 0) = 2. / 3.;
        ds->mf.get_weight()[0](ik, 1) = 0.;
        ComplexMatrix wfc(2, 2);
        wfc(0, 0) = wfc(1, 1) = 1.;
        ds->mf.get_eigenvectors()[0][0][ik] = std::move(wfc);
    }
    ds->scfk_blacs_ctxt.init({1, comm.nprocs}, comm.comm, 3);
    ds->desc_wfc_kb_full = ds->scfk_blacs_ctxt.create_array_desc(2, 2, 1, 1);
#ifdef LIBRPA_USE_LIBRI
    ds->cs_data.use_libri = true;
    if (comm.is_root())
    {
        RI::Tensor<double> c({1, 1, 1});
        c(0, 0, 0) = 0.5;
        ds->cs_data.data_libri[0][{0, {0, 0, 0}}] = c;
    }
#endif
    return handler;
}

void test_malformed_block_fails_collectively(bool gw)
{
    const auto &comm = global::mpi_comm_global_h;
    auto handler = make_exx_handler(comm);
    const auto ds = api::get_dataset_instance(handler.get());
    const bool owner = comm.myid == comm.nprocs - 1;
    if (owner)
        ds->vq_cut[0][0][ds->pbc.klist.at(2)] = std::make_shared<ComplexMatrix>(2, 1);

    LibrpaOptions opts;
    librpa_init_options(&opts);
#ifdef LIBRPA_USE_LIBRI
    opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
#else
    opts.parallel_routing = LIBRPA_ROUTING_ATOMPAIR;
#endif
    opts.tfgrids_type = LIBRPA_TFGRID_MINIMAX;
    opts.nfreq = 6;
    // In restart mode GW prepares EXX before reading files or building chi0.
    opts.read_sigc_mat_rf = LIBRPA_SWITCH_ON;
    std::string failure;
    try
    {
        if (gw)
            librpa_build_g0w0_sigma(handler.get(), &opts);
        else
            librpa_build_exx(handler.get(), &opts);
    }
    catch (const std::exception &error)
    {
        failure = error.what();
    }
    int failed = failure.empty() ? 0 : 1;
    int failed_ranks = 0;
    comm.allreduce(&failed, &failed_ranks, 1, MPI_SUM);
    assert(failed_ranks == comm.nprocs);
    if (owner)
        assert(failure.find("Invalid EXX Coulomb q block") != std::string::npos);
    else
        assert(failure.find("EXX Coulomb Fourier transform failed on another rank") != std::string::npos);
    assert(!ds->p_exx);

#ifdef LIBRPA_USE_LIBRI
    // Correct the same block via the public setter. The lazy getter must rebuild EXX.
    auto evaluate = [&](LibrpaHandler *h) {
        const int iks[] = {0, 1, 2};
        const double re = 2., im = 0.;
        if (owner)
            for (int ik : iks)
                librpa_set_aux_cut_coulomb_k_atom_pair(h, ik, 0, 0, 1, 1, &re, &im, 0.);
        std::array<double, 3> values{};
        librpa_get_exx_pot_kgrid(h, &opts, 1, 3, iks, 0, 1, values.data());
        return values;
    };
    const auto retried = evaluate(handler.get());
    auto fresh = make_exx_handler(comm);
    const auto expected = evaluate(fresh.get());
    for (std::size_t ik = 0; ik < expected.size(); ++ik)
    {
        assert(std::abs(expected[ik]) > 1.e-12);
        assert(std::abs(retried[ik] - expected[ik]) < 1.e-12);
    }
#endif
}

void test_vq_to_full_vr_c4_pshell_qsgw_expanded_matches_full_bz()
{
    // 2x2x1 square slab (latvec = diag(4, 4, 12)) with C4 around +z: X=(1/2,0,0) -> Y=(0,1/2,0).
    // Real auxiliary p shell (l=1, NATURAL order: {p_y, p_z, p_x}) has unequal in-plane diagonal
    // entries (a, c, b) = (0.6, 1.1, 1.8) at X, which must rotate to (b, c, a) = (1.8, 1.1, 0.6)
    // at Y even after QSGW expands pbc.klist/pbc.kfrac_list to the full 4-point mesh while keeping
    // pbc.klist_coul on the 3 IBZ representatives {Gamma, X, M}.
    AtomicBasis basis_abf(std::vector<std::size_t>{3});
    basis_abf.set_l_shells({{1}});
    const std::vector<double> lat_mat{4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 12.0};
    const double gx = TWO_PI / 4.0, gy = TWO_PI / 4.0;

    PeriodicBoundaryData pbc_full;
    pbc_full.set_latvec(lat_mat);
    pbc_full.set_kgrids_kvec(
        2, 2, 1,
        {0.0, 0.0, 0.0, 0.5 * gx, 0.0, 0.0, 0.0, 0.5 * gy, 0.0, 0.5 * gx, 0.5 * gy, 0.0});

    PeriodicBoundaryData pbc_expanded;
    pbc_expanded.set_latvec(lat_mat);
    const std::vector<double> kvecs_ibz{0.0, 0.0, 0.0, 0.5 * gx, 0.0, 0.0, 0.5 * gx, 0.5 * gy, 0.0};
    const std::vector<std::vector<Vector3_Order<double>>> stars{
        {{0.0, 0.0, 0.0}},
        {{0.5 / 4.0, 0.0, 0.0}, {0.0, 0.5 / 4.0, 0.0}},
        {{0.5 / 4.0, 0.5 / 4.0, 0.0}}};
    pbc_expanded.set_irreducible_kgrids_kvec(2, 2, 1, kvecs_ibz, stars);
    // Simulate QSGW Task::prepare() IBZ expansion: live KS grid is full (4 points),
    // while klist_coul retains the 3 IBZ representatives.
    pbc_expanded.klist = pbc_expanded.klist_full;
    pbc_expanded.kfrac_list = pbc_expanded.kfrac_list_full;

    SymmetryContext ctx;
    ctx.set_crystal_structure(pbc_expanded.latvec, pbc_expanded.G, {{0, 0}},
                              {{0, {0.0, 0.0, 0.0}}});
    SymmetryOperation e_op, c4_op, c2_op, c4m_op;
    e_op.rotation.Identity();
    c4_op.rotation = Matrix3(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    c2_op.rotation = Matrix3(-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0);
    c4m_op.rotation = Matrix3(0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    ctx.set_rspace_operations({e_op, c4_op, c2_op, c4m_op});
    ctx.set_available();
    ctx.build_periodic_mappings(pbc_expanded, pbc_expanded.Rlist);
    ctx.build_rsh_rotations(
        {1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M}, 1);
    ctx.build_kstar_member_rotations(1);

    auto make_diag3 = [](double d0, double d1, double d2) {
        auto m = std::make_shared<ComplexMatrix>(3, 3);
        (*m)(0, 0) = d0;
        (*m)(1, 1) = d1;
        (*m)(2, 2) = d2;
        return m;
    };

    atpair_k_cplx_mat_t vq_full;
    vq_full[0][0][pbc_full.klist[0]] = make_diag3(1.5, 1.2, 1.5);  // Gamma
    vq_full[0][0][pbc_full.klist[1]] = make_diag3(0.6, 1.1, 1.8);  // X: (a, c, b)
    vq_full[0][0][pbc_full.klist[2]] = make_diag3(1.8, 1.1, 0.6);  // Y: rotated (b, c, a)
    vq_full[0][0][pbc_full.klist[3]] = make_diag3(0.9, 0.7, 0.9);  // M

    atpair_k_cplx_mat_t vq_ibz;
    vq_ibz[0][0][pbc_expanded.klist_coul[0]] = make_diag3(1.5, 1.2, 1.5);  // Gamma
    vq_ibz[0][0][pbc_expanded.klist_coul[1]] = make_diag3(0.6, 1.1, 1.8);  // X
    vq_ibz[0][0][pbc_expanded.klist_coul[2]] = make_diag3(0.9, 0.7, 0.9);  // M
    scale_replicated_collective_input(vq_ibz);

    SymmetryContext no_symmetry;
    const auto vr_expected = FT_Vq(global::mpi_comm_global_h, basis_abf, no_symmetry, vq_full,
                                   pbc_full, true, false);
    const auto vr_expanded_sym = FT_Vq(global::mpi_comm_global_h, basis_abf, ctx, vq_ibz,
                                       pbc_expanded, true, true);
    assert_full_vr_matches_full(vr_expanded_sym, vr_expected);
    // Explicitly check R=0 xx and yy entries equal (1.5 + 0.6 + 1.8 + 0.9)/4 = 1.2,
    // distinguishing rotated (1.5 + 0.6 + 1.8 + 0.9)/4 = 1.2 from conjugated
    // (1.5 + 0.6 + 0.6 + 0.9)/4 = 0.9 and (1.5 + 1.8 + 1.8 + 0.9)/4 = 1.5.
    const auto& r0 = *vr_expanded_sym.at(0).at(0).at({0, 0, 0});
    assert(std::abs(r0(0, 0) - 1.2) < 1.0e-12);
    assert(std::abs(r0(2, 2) - 1.2) < 1.0e-12);
}

void test_expanded_c4_dense_symmetry_gather_overflow_rejected()
{
    using namespace librpa_int;

    if (global::mpi_comm_global_h.nprocs <= 1) return;

    constexpr std::size_t n_sites = 512;
    constexpr std::size_t n_aux_per_site = 96;  // total = 49152, 49152^2 = 2415919104 > INT_MAX
    std::vector<std::size_t> nbs(n_sites, n_aux_per_site);
    AtomicBasis basis_abf(nbs);
    basis_abf.set_l_shells(
        std::vector<std::vector<int>>(n_sites, std::vector<int>(n_aux_per_site, 0)));
    const double gx = TWO_PI / 4.0;
    const double gy = TWO_PI / 4.0;
    const std::vector<double> lat_mat{4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 2048.0};

    PeriodicBoundaryData pbc_expanded;
    pbc_expanded.set_latvec(lat_mat);
    const std::vector<double> kvecs_ibz{0.0, 0.0, 0.0, 0.5 * gx, 0.0, 0.0, 0.5 * gx, 0.5 * gy, 0.0};
    const std::vector<std::vector<Vector3_Order<double>>> stars{
        {{0.0, 0.0, 0.0}},
        {{0.5 / 4.0, 0.0, 0.0}, {0.0, 0.5 / 4.0, 0.0}},
        {{0.5 / 4.0, 0.5 / 4.0, 0.0}}};
    pbc_expanded.set_irreducible_kgrids_kvec(2, 2, 1, kvecs_ibz, stars);
    pbc_expanded.klist = pbc_expanded.klist_full;
    pbc_expanded.kfrac_list = pbc_expanded.kfrac_list_full;

    std::map<atom_t, int> atom_types;
    std::map<atom_t, Vector3<double>> atom_coords;
    for (atom_t i = 0; i < n_sites; ++i)
    {
        atom_types[i] = static_cast<int>(i);
        atom_coords[i] = Vector3<double>(0.0, 0.0, 2.0 * static_cast<double>(i));
    }
    SymmetryContext ctx;
    ctx.set_crystal_structure(pbc_expanded.latvec, pbc_expanded.G, atom_types, atom_coords);
    SymmetryOperation e_op, c4_op, c2_op, c4m_op;
    e_op.rotation.Identity();
    c4_op.rotation = Matrix3(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    c2_op.rotation = Matrix3(-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0);
    c4m_op.rotation = Matrix3(0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    ctx.set_rspace_operations({e_op, c4_op, c2_op, c4m_op});
    ctx.set_available();
    ctx.build_periodic_mappings(pbc_expanded, pbc_expanded.Rlist);
    ctx.build_rsh_rotations(
        {1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M}, 1);
    ctx.build_kstar_member_rotations(1);

    // Only a tiny single-pair block is materialized; total basis 49152x49152 must be
    // rejected collectively before allocating either dense matrix.
    atpair_k_cplx_mat_t vq_ibz;
    if (global::mpi_comm_global_h.is_root())
    {
        for (const auto& q : pbc_expanded.klist_coul)
        {
            auto blk = std::make_shared<ComplexMatrix>(
                static_cast<int>(n_aux_per_site), static_cast<int>(n_aux_per_site));
            (*blk)(0, 0) = 1.0;
            vq_ibz[0][0][q] = std::move(blk);
        }
    }

    int local_rejected = 0;
    try
    {
        (void)FT_Vq(global::mpi_comm_global_h, basis_abf, ctx, vq_ibz, pbc_expanded, true, true);
    }
    catch (const std::exception& e)
    {
        const std::string msg = e.what();
        if (msg.find("exceeds int/MPI limits") != std::string::npos ||
            msg.find("failed on another rank") != std::string::npos)
            local_rejected = 1;
    }
    int all_rejected = 0;
    global::mpi_comm_global_h.allreduce(&local_rejected, &all_rejected, 1, MPI_MIN);
    assert(all_rejected == 1);
}
}  // namespace

int main(int argc, char* argv[])
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    global::init_global_mpi(MPI_COMM_WORLD);
    global::init_global_io(false, "stdout", false);

    test_ordered_vq_with_time_reversal();
    test_vq_to_full_vr_inversion_matches_full_bz();
    test_vq_to_full_vr_antiunitary_matches_full_bz();
    test_vq_to_full_vr_c4_pshell_qsgw_expanded_matches_full_bz();
    test_expanded_c4_dense_symmetry_gather_overflow_rejected();
    test_symmetry_message_on_reordered_communicator();
    test_malformed_symmetry_block_fails_collectively();
    test_malformed_block_fails_collectively(false);
    test_malformed_block_fails_collectively(true);

    global::finalize_global_io();
    global::finalize_global_mpi();
    MPI_Finalize();
    return 0;
}
