#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <valarray>
#include <vector>

#include "../core/epsilon.h"
#include "../utils/dev_options.h"
#include "../core/qpoint_view.h"
#include "../io/global_io.h"
#include "../math/lebedev_laikov.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../mpi/base_blacs.h"
#include "../mpi/base_mpi.h"
#include "../utils/constants.h"
#include "mpi_test_config.h"
#include "fft_test_log.h"

using namespace librpa_int;

namespace
{

void assert_complex_close(const std::complex<double> &actual, const std::complex<double> &expected,
                          const double tolerance)
{
    if (!(std::abs(actual - expected) < tolerance))
    {
        std::cerr << "actual=" << actual << " expected=" << expected
                  << " diff=" << std::abs(actual - expected) << std::endl;
        assert(false);
    }
}

void test_gamma_s_head_vector(const BlacsCtxtHandler &blacs_h)
{
    const std::vector<double> frequencies{0.1, 1.0}, dielectric{12.0, 4.0};
    assert(interpolate_dielec_func(5, frequencies, dielectric, frequencies) == dielectric);
    assert(interpolate_dielec_func(0, frequencies, dielectric, frequencies) == dielectric);
    AtomicBasis basis(std::vector<std::size_t>{5, 5});
    basis.set_l_shells({{0, 1, 0}, {0, 1, 0}});
    const std::vector<double> expected{0.5, 0, 0, 0, -0.5, 0.5, 0, 0, 0, -0.5};
    matrix_m<std::complex<double>> dense(10, 10, MAJOR::COL);
    for (int j = 0; j < 10; ++j)
        for (int i = 0; i < 10; ++i)
            dense(i, j) = (i == j ? (expected[i] == 0 ? 20.0 : 1.0) : 0.0)
                          + 6.0 * expected[i] * expected[j];
    // The full leading mode is p-like; nonzero s-p wings also make the desired
    // zero-padded vector different from any full Coulomb eigenvector.
    dense(0, 1) = dense(1, 0) = 0.2;
    const auto serial = compute_gamma_s_head_vector(basis, dense);
    ArrayDesc desc(blacs_h);
    desc.init(10, 10, 2, 2, 0, 0);
    auto local = init_local_mat<std::complex<double>>(desc, MAJOR::COL);
    for (int j = 0; j < desc.n_loc(); ++j)
        for (int i = 0; i < desc.m_loc(); ++i)
        {
            const int gi = desc.indx_l2g_r(i), gj = desc.indx_l2g_c(j);
            // Distributed Coulomb assembly only guarantees the upper triangle.
            local(i, j) = gi <= gj ? dense(gi, gj) : std::complex<double>{99.0, 0.0};
        }
    const auto parallel = compute_gamma_s_head_vector(basis, local, &desc);
    for (const auto &actual : {serial, parallel})
    {
        double overlap = 0.0, norm = 0.0;
        for (int i = 0; i < 10; ++i)
        {
            overlap += actual[i] * expected[i];
            norm += actual[i] * actual[i];
            if (expected[i] == 0.0) assert(actual[i] == 0.0);
        }
        assert(std::abs(norm - 1.0) < 1e-12);
        assert(std::abs(std::abs(overlap) - 1.0) < 1e-12);
    }
    for (bool missing_metadata : {false, true})
    {
        AtomicBasis invalid(std::vector<std::size_t>{3});
        if (!missing_metadata) invalid.set_l_shells({{1}});
        matrix_m<std::complex<double>> matrix(3, 3, MAJOR::COL);
        bool rejected = false;
        try { compute_gamma_s_head_vector(invalid, matrix); }
        catch (const std::exception &) { rejected = true; }
        assert(rejected);
    }
}

void test_head_only_trace_logdet_can_use_reduced_response(const BlacsCtxtHandler &blacs_h)
{
    ArrayDesc desc(blacs_h);
    desc.init_square_blk(3, 3, 0, 0);

    auto response = init_local_mat<std::complex<double>>(desc, MAJOR::COL);
    for (int i = 0; i != 3; ++i)
    {
        const int ilo = desc.indx_g2l_r(i);
        if (ilo < 0) continue;
        for (int j = 0; j != 3; ++j)
        {
            const int jlo = desc.indx_g2l_c(j);
            if (jlo < 0) continue;
            response(ilo, jlo) =
                std::complex<double>{0.02 * (i + 1) + 0.01 * (j + 1), 0.002 * (i - j)};
        }
    }

    const auto actual = librpa_int::compute_rpa_response_trace_logdet_blacs_2d(response, desc);

    const matrix_m<std::complex<double>> dense_response(
        std::vector<std::vector<std::complex<double>>>{
            {{0.03, 0.0}, {0.04, -0.002}, {0.05, -0.004}},
            {{0.05, 0.002}, {0.06, 0.0}, {0.07, -0.002}},
            {{0.07, 0.004}, {0.08, 0.002}, {0.09, 0.0}}},
        MAJOR::COL);
    std::complex<double> trace = 0.0;
    for (int i = 0; i != 3; ++i)
    {
        trace += dense_response(i, i);
    }
    const auto a = 1.0 - dense_response(0, 0);
    const auto b = -dense_response(0, 1);
    const auto c = -dense_response(0, 2);
    const auto d = -dense_response(1, 0);
    const auto e = 1.0 - dense_response(1, 1);
    const auto f = -dense_response(1, 2);
    const auto g = -dense_response(2, 0);
    const auto h = -dense_response(2, 1);
    const auto i = 1.0 - dense_response(2, 2);
    const auto det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    const auto expected = trace + std::log(det);

    assert_complex_close(actual, expected, 1e-12);

    ArrayDesc desc_full(blacs_h);
    desc_full.init_square_blk(5, 5, 0, 0);
    auto full_response = init_local_mat<std::complex<double>>(desc_full, MAJOR::COL);
    for (int i = 0; i != 3; ++i)
    {
        const int ilo = desc_full.indx_g2l_r(i);
        if (ilo < 0) continue;
        for (int j = 0; j != 3; ++j)
        {
            const int jlo = desc_full.indx_g2l_c(j);
            if (jlo < 0) continue;
            full_response(ilo, jlo) = dense_response(i, j);
        }
    }
    const auto full_actual =
        librpa_int::compute_rpa_response_trace_logdet_blacs_2d(full_response, desc_full);

    assert_complex_close(full_actual, actual, 1e-12);
}

void test_trace_logdet_accounts_for_complex_row_pivot(const BlacsCtxtHandler &blacs_h)
{
    ArrayDesc desc(blacs_h);
    desc.init_square_blk(2, 2, 0, 0);

    // response = I - A, where A = [[1, 2i], [-2i, 5]] is positive definite
    // with det(A) = 1. PZGETRF must pivot the first row because |-2i| > |1|.
    const std::complex<double> response_dense[2][2] = {{{0.0, 0.0}, {0.0, -2.0}},
                                                       {{0.0, 2.0}, {-4.0, 0.0}}};
    auto response = init_local_mat<std::complex<double>>(desc, MAJOR::COL);
    for (int i = 0; i != 2; ++i)
    {
        const int ilo = desc.indx_g2l_r(i);
        if (ilo < 0) continue;
        for (int j = 0; j != 2; ++j)
        {
            const int jlo = desc.indx_g2l_c(j);
            if (jlo >= 0) response(ilo, jlo) = response_dense[i][j];
        }
    }

    const auto actual = librpa_int::compute_rpa_response_trace_logdet_blacs_2d(response, desc);
    assert_complex_close(actual, {-4.0, 0.0}, 1e-12);
}

void add_scalar_wq_block(
    atom_mapping<std::map<Vector3_Order<double>, matrix_m<std::complex<double>>>>::pair_t_old
        &wq,
    const atom_t atom_i,
    const atom_t atom_j,
    const Vector3_Order<double> &q,
    const std::complex<double> value)
{
    auto &block = wq[atom_i][atom_j][q];
    block = matrix_m<std::complex<double>>(1, 1, MAJOR::ROW);
    block(0, 0) = value;
}

librpa_int::symmetry_atom_block_matrix_map_t scalar_wq_to_blocks(
    const std::map<atom_t, std::map<atom_t, std::complex<double>>> &values)
{
    librpa_int::symmetry_atom_block_matrix_map_t blocks;
    for (const auto &[atom_i, row] : values)
    {
        for (const auto &[atom_j, value] : row)
        {
            blocks[atom_i][atom_j] = ComplexMatrix(1, 1);
            blocks[atom_i][atom_j](0, 0) = value;
        }
    }
    return blocks;
}

void add_scalar_wq_blocks(
    atom_mapping<std::map<Vector3_Order<double>, matrix_m<std::complex<double>>>>::pair_t_old
        &wq,
    const Vector3_Order<double> &q,
    const librpa_int::symmetry_atom_block_matrix_map_t &blocks)
{
    for (const auto &[atom_i, row] : blocks)
    {
        for (const auto &[atom_j, block] : row)
        {
            add_scalar_wq_block(wq, atom_i, atom_j, q, block(0, 0));
        }
    }
}

PeriodicBoundaryData make_wq_full_pbc()
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1.0, 0.0, 0.0,
                    0.0, 1.0, 0.0,
                    0.0, 0.0, 1.0});
    const std::vector<double> kvecs{
        0.0, 0.0, 0.0,
        librpa_int::TWO_PI / 3.0, 0.0, 0.0,
        librpa_int::TWO_PI * 2.0 / 3.0, 0.0, 0.0};
    pbc.set_kgrids_kvec(3, 1, 1, kvecs);
    return pbc;
}

PeriodicBoundaryData make_wq_reduced_pbc()
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1.0, 0.0, 0.0,
                    0.0, 1.0, 0.0,
                    0.0, 0.0, 1.0});
    const std::vector<double> kvecs_ibz{
        0.0, 0.0, 0.0,
        librpa_int::TWO_PI / 3.0, 0.0, 0.0};
    const std::vector<std::vector<Vector3_Order<double>>> full_kstars{
        {{0.0, 0.0, 0.0}},
        {{1.0 / 3.0, 0.0, 0.0}, {-1.0 / 3.0, 0.0, 0.0}}};
    pbc.set_irreducible_kgrids_kvec(3, 1, 1, kvecs_ibz, full_kstars);
    return pbc;
}

SymmetryContext make_two_atom_inversion_context(const PeriodicBoundaryData &pbc)
{
    SymmetryContext ctx;
    const Matrix3 lattice(1.0, 0.0, 0.0,
                          0.0, 1.0, 0.0,
                          0.0, 0.0, 1.0);
    ctx.set_crystal_structure(
        lattice, lattice,
        {{0, 0}, {1, 0}},
        {{0, {0.25, 0.0, 0.0}}, {1, {0.75, 0.0, 0.0}}});

    SymmetryOperation identity;
    identity.rotation.Identity();
    identity.translation = {0.0, 0.0, 0.0};

    SymmetryOperation inversion;
    inversion.rotation = Matrix3(-1.0, 0.0, 0.0,
                                  0.0, 1.0, 0.0,
                                  0.0, 0.0, 1.0);
    inversion.translation = {0.0, 0.0, 0.0};

    ctx.set_rspace_operations({identity, inversion});
    ctx.set_available();
    ctx.build_periodic_mappings(pbc, pbc.Rlist);
    ctx.build_rsh_rotations({-1,
                             0,
                             LIBRPA_ANGULAR_ORDER_NATURAL,
                             LIBRPA_RSH_COEFF_1_M,
                             LIBRPA_RSH_COEFF_1_M},
                            0);
    ctx.build_kstar_member_rotations(0);
    return ctx;
}

void assert_wq_rspace_maps_close(
    const atom_mapping<std::map<Vector3_Order<int>, matrix_m<std::complex<double>>>>::pair_t_old
        &actual,
    const atom_mapping<std::map<Vector3_Order<int>, matrix_m<std::complex<double>>>>::pair_t_old
        &expected,
    double scale = 1.0)
{
    for (const auto &[atom_i, expected_row] : expected)
    {
        assert(actual.count(atom_i) != 0);
        for (const auto &[atom_j, expected_Rs] : expected_row)
        {
            assert(actual.at(atom_i).count(atom_j) != 0);
            for (const auto &[R, expected_block] : expected_Rs)
            {
                assert(actual.at(atom_i).at(atom_j).count(R) != 0);
                const auto &actual_block = actual.at(atom_i).at(atom_j).at(R);
                const auto target = scale * expected_block(0, 0);
                if (!(std::abs(actual_block(0, 0) - target) < 1e-12))
                {
                    std::cerr << "atom_pair=(" << atom_i << "," << atom_j << ") R=("
                              << R.x << "," << R.y << "," << R.z << ")" << std::endl;
                }
                assert_complex_close(actual_block(0, 0), target, 1e-12);
            }
        }
    }
}

// One Bloch phase gives a delta at R = -1. A wrong sign moves the peak
// to +1 and a missing normalization changes its height by a factor of three.
void test_wc_fourier_single_mode()
{
    const PeriodicBoundaryData pbc = make_wq_full_pbc();
    const MpiCommHandler &comm = global::mpi_comm_global_h;
    const AtomicBasis basis(std::vector<std::size_t>{2, 19});
    std::map<double, std::map<Vector3_Order<double>, Matz>> dense;
    atom_mapping<std::map<Vector3_Order<double>, Matz>>::pair_t_old pairs;
    for (const Vector3_Order<double> &q : pbc.klist)
    {
        Matz row(2, 19, MAJOR::ROW), col(2, 19, MAJOR::COL);
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 19; ++j)
                row(i, j) = col(i, j) =
                    std::complex<double>(i + 1, j - 3) * std::polar(1., -TWO_PI * q.x);
        pairs[0][1][q] = std::move(row);
        dense[0.5][q] = std::move(col);
    }
    FFTTestLog log;
    const std::map<double, std::map<Vector3_Order<int>, Matz>> wr =
        FT_Wc_freq_q(comm, dense, pbc, false);
    const atom_mapping<std::map<Vector3_Order<int>, Matz>>::pair_t_old shared =
        FT_Wc_q2R(comm, basis, SymmetryContext{}, pairs, TFGrids{}, pbc,
                  pbc.Rlist, false, "", false);
    for (const Vector3_Order<double> &q : pbc.klist)
    {
        const std::complex<double> expected =
            std::complex<double>(1, -3) * std::polar(1., -TWO_PI * q.x);
        assert_complex_close(pairs.at(0).at(1).at(q)(0, 0), expected, 1.e-12);
        assert_complex_close(dense.at(0.5).at(q)(0, 0), expected, 1.e-12);
    }

    // A weak reference observes reuse without making the tile shared.
    std::vector<std::weak_ptr<std::valarray<cplxdb>>> original;
    for (const std::pair<const Vector3_Order<double>, Matz> &q_entry : pairs.at(0).at(1))
        original.push_back(q_entry.second.sptr());
    const atom_mapping<std::map<Vector3_Order<int>, Matz>>::pair_t_old atom =
        FT_Wc_q2R(comm, basis, SymmetryContext{}, std::move(pairs), TFGrids{},
                  pbc, pbc.Rlist, false, "", false);
    log.check_fft("FFT dense Wc q->R batches: ");
    log.check_fft("FFT atom-pair Wc q->R blocks: ");
    for (std::size_t i = 0; i < original.size(); ++i)
        assert(original[i].lock() == atom.at(0).at(1).at(pbc.Rlist[i]).sptr());
    for (const Vector3_Order<int> &r : pbc.Rlist)
    {
        const Matz &x = wr.at(0.5).at(r);
        const Matz &y = atom.at(0).at(1).at(r);
        assert(x.major() == MAJOR::COL && y.major() == MAJOR::ROW);
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 19; ++j)
            {
                const std::complex<double> expected =
                    (r.x + 1) % 3 == 0 ? std::complex<double>(i + 1, j - 3)
                                       : std::complex<double>{};
                assert_complex_close(x(i, j), expected, 1.e-12);
                assert_complex_close(y(i, j), expected, 1.e-12);
                assert_complex_close(shared.at(0).at(1).at(r)(i, j), expected, 1.e-12);
            }
    }

    // Translated representatives must give the same periodic FFT output.
    PeriodicBoundaryData translated = pbc;
    for (Vector3_Order<int> &r : translated.Rlist) r.x += 6;
    FFTTestLog periodic;
    const std::map<double, std::map<Vector3_Order<int>, Matz>> shifted =
        FT_Wc_freq_q(comm, dense, translated, true);
    assert(dense.empty());
    periodic.check_fft("FFT dense Wc q->R batches: ");
    for (const Vector3_Order<int> &r : translated.Rlist)
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 19; ++j)
                assert_complex_close(shifted.at(0.5).at(r)(i, j),
                                     wr.at(0.5).at({r.x - 6, r.y, r.z})(i, j), 1.e-12);
}

void test_wc_time_reversal_fft()
{
    const PeriodicBoundaryData pbc = make_wq_reduced_pbc();
    const AtomicBasis basis(std::vector<std::size_t>{1});
    atom_mapping<std::map<Vector3_Order<double>, Matz>>::pair_t_old input;
    const cplxdb z{0.25, 0.75};
    add_scalar_wq_block(input, 0, 0, pbc.klist.at(0), {1., 0.});
    add_scalar_wq_block(input, 0, 0, pbc.klist.at(1), z);
    FFTTestLog log;
    const atom_mapping<std::map<Vector3_Order<int>, Matz>>::pair_t_old wr =
        FT_Wc_q2R(global::mpi_comm_global_h, basis, {}, std::move(input),
                  TFGrids{}, pbc, pbc.Rlist, false, "", false);
    log.check_fft("FFT atom-pair Wc q->R blocks: ");
    for (const Vector3_Order<int> &r : pbc.Rlist)
    {
        const cplxdb phase = std::polar(1., -TWO_PI * r.x / 3.);
        const double expected = (1. + 2. * (z * phase).real()) / 3.;
        assert_complex_close(wr.at(0).at(0).at(r)(0, 0), expected, 1.e-12);
    }
}

void test_wq_to_wr_reuses_ordered_blocks()
{
    const auto &comm = global::mpi_comm_global_h;
    const auto pbc = make_wq_full_pbc();
    const AtomicBasis basis(std::vector<std::size_t>{2, 3});
    const TFGrids tfg;
    const SymmetryContext ctx;
    ap_n_map<std::map<Vector3_Order<double>, Matz>> wq;
    for (const auto &q : pbc.klist)
    {
        auto &block = wq[0][1][q] = Matz(2, 3, MAJOR::ROW);
        if (q == pbc.klist.at(1))
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 3; ++j)
                    block(i, j) = {1.0 + 3 * i + j, 2.0 * i - j};
        wq[1][0][q] = block.get_transpose(true);
    }

    auto wr = FT_Wc_q2R(comm, basis, ctx, wq, tfg, pbc, pbc.Rlist, false, "", false);
    auto &input = wq.at(0).at(1).at(pbc.klist.at(1));
    const auto check_ordered_blocks = [&]()
    {
        for (const auto &r : pbc.Rlist)
        {
            const auto &ij = wr.at(0).at(1).at(r);
            const auto &ji = wr.at(1).at(0).at((-r) % pbc.period);
            assert(ij.nr() == 2 && ij.nc() == 3 && ij.is_row_major());
            assert(ji.nr() == 3 && ji.nc() == 2 && ji.is_row_major());
            const auto phase = std::polar(1.0 / 3.0, -TWO_PI * r.x / 3.0);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 3; ++j)
                {
                    const auto expected = input(i, j) * phase;
                    assert_complex_close(ij(i, j), expected, 1e-12);
                    assert_complex_close(ji(j, i), std::conj(expected), 1e-12);
                }
        }
    };
    check_ordered_blocks();

    // A weak reference distinguishes reuse from a fresh allocation at the same address.
    const auto r = pbc.Rlist.front();
    const auto &block = wr.at(0).at(1).at(r);
    const std::weak_ptr<std::valarray<cplxdb>> storage = block.sptr();
    const auto *values = block.ptr();

    // A new nonzero input must overwrite the old data in both directions.
    input *= cplxdb{0.25, -0.75};
    wq.at(1).at(0).at(pbc.klist.at(1)) = input.get_transpose(true);
    // Move private q tiles as in GW. The reverse output still has a reader.
    const auto held = wr.at(1).at(0).at(r);
    const auto snapshot = held.copy();
    auto next = wq;
    for (auto &[i, row] : next)
        for (auto &[j, tiles] : row)
            for (auto &[q, tile] : tiles)
                tile = tile.copy();
    wr = FT_Wc_q2R(comm, basis, ctx, std::move(next), tfg, pbc, pbc.Rlist, false, "", false,
                   std::move(wr));
    assert(held.sptr() != wr.at(1).at(0).at(r).sptr());
    for (std::size_t i = 0; i < held.size(); ++i)
        assert(held.ptr()[i] == snapshot.ptr()[i]);
    assert(storage.lock() == wr.at(0).at(1).at(r).sptr());
    assert(wr.at(0).at(1).at(r).ptr() == values);
    check_ordered_blocks();

    wq.erase(1);
    input.zero_out();
    wr = FT_Wc_q2R(comm, basis, ctx, wq, tfg, pbc, {r}, false, "", false, std::move(wr));
    assert(wr.size() == 1 && wr.at(0).at(1).size() == 1);
    const auto &updated = wr.at(0).at(1).at(r);
    assert(storage.lock() == updated.sptr() && updated.ptr() == values);
    for (std::size_t i = 0; i < updated.size(); ++i)
        assert(updated.ptr()[i] == cplxdb{});
}

void test_wq_to_wr_symmetry_reduced_q_matches_full_bz()
{
    const auto pbc_full = make_wq_full_pbc();
    const auto pbc_sym = make_wq_reduced_pbc();
    auto ctx = make_two_atom_inversion_context(pbc_sym);

    AtomicBasis basis_abf(std::vector<std::size_t>{1, 1});
    basis_abf.set_l_shells({{0}, {0}});
    const auto layouts = basis_abf.build_species_basis_layouts(ctx.atom_to_type);
    const std::map<atom_t, size_t> atom_nabf{{0, 1}, {1, 1}};

    atom_mapping<std::map<Vector3_Order<double>, matrix_m<std::complex<double>>>>::pair_t_old
        wq_sym;
    const auto q_gamma_sym = pbc_sym.klist.at(0);
    const auto q_rep_sym = pbc_sym.klist.at(1);
    const auto gamma_blocks = scalar_wq_to_blocks({
        {0, {{0, {1.5, 0.0}}, {1, {0.4, 0.0}}}},
        {1, {{0, {0.4, 0.0}}, {1, {1.5, 0.0}}}}});
    const auto rep_blocks = scalar_wq_to_blocks({
        {0, {{0, {2.1, 0.0}}, {1, {-0.7, 0.5}}}},
        {1, {{0, {-0.7, -0.5}}, {1, {1.4, 0.0}}}}});
    add_scalar_wq_blocks(wq_sym, q_gamma_sym, gamma_blocks);
    add_scalar_wq_blocks(wq_sym, q_rep_sym, rep_blocks);
    const double symmetry_collective_scale =
        1.0 / static_cast<double>(librpa_int::global::mpi_comm_global_h.nprocs);
    for (auto &[atom_i, row] : wq_sym)
    {
        for (auto &[atom_j, q_blocks] : row)
        {
            for (auto &[q, block] : q_blocks)
            {
                block *= symmetry_collective_scale;
            }
        }
    }

    atom_mapping<std::map<Vector3_Order<double>, matrix_m<std::complex<double>>>>::pair_t_old
        wq_full;
    add_scalar_wq_blocks(wq_full, pbc_full.klist.at(0), gamma_blocks);
    add_scalar_wq_blocks(wq_full, pbc_full.klist.at(1), rep_blocks);
    const auto inversion_minus_blocks = scalar_wq_to_blocks({
        {0, {{0, {1.4, 0.0}}, {1, {-0.7, -0.5}}}},
        {1, {{0, {-0.7, 0.5}}, {1, {2.1, 0.0}}}}});
    add_scalar_wq_blocks(wq_full, pbc_full.klist.at(2), inversion_minus_blocks);

    const TFGrids dummy_tfg;
    SymmetryContext no_symmetry;
    const auto expected = librpa_int::FT_Wc_q2R(
        librpa_int::global::mpi_comm_global_h, basis_abf, no_symmetry, wq_full,
        dummy_tfg, pbc_full, pbc_full.Rlist, false, "", false);
    FFTTestLog log;
    auto actual = librpa_int::FT_Wc_q2R(
        librpa_int::global::mpi_comm_global_h, basis_abf, ctx, wq_sym,
        dummy_tfg, pbc_sym, pbc_sym.Rlist, false, "", true);

    log.check_fft("FFT atom-pair Wc q->R blocks: ");
    assert_wq_rspace_maps_close(actual, expected);

    const auto r = pbc_sym.Rlist.front();
    const std::weak_ptr<std::valarray<cplxdb>> storage = actual.at(0).at(1).at(r).sptr();
    const auto *values = actual.at(0).at(1).at(r).ptr();

    // The q-star transform is linear. Repeating the same input would
    // also pass if the transform simply returned the previous output.
    constexpr double SCALE = 0.375;
    for (auto &[i, row] : wq_sym)
        for (auto &[j, blocks] : row)
            for (auto &[q, block] : blocks)
                block *= SCALE;
    actual = FT_Wc_q2R(global::mpi_comm_global_h, basis_abf, ctx, wq_sym, dummy_tfg,
                       pbc_sym, pbc_sym.Rlist, false, "", true, std::move(actual));
    assert(storage.lock() == actual.at(0).at(1).at(r).sptr());
    assert(actual.at(0).at(1).at(r).ptr() == values);
    assert_wq_rspace_maps_close(actual, expected, SCALE);
}

/*!
 * Single-atom s-orbital toy with an explicit antiunitary-only "magnetic"
 * table {E, Theta}: the q-star of q=1/3 gains the member -1/3 through Theta
 * (k -> -k, no spatial rotation), so W(-1/3) must be the plain complex
 * conjugate of W(1/3). Verifies that the member time_reversal flag produced
 * by the explicit spin-operation table drives the conjugation in the
 * symmetry W(q)->W(R) accumulation.
 */
SymmetryContext make_single_atom_antiunitary_context(const PeriodicBoundaryData &pbc)
{
    SymmetryContext ctx;
    const Matrix3 lattice(1.0, 0.0, 0.0,
                          0.0, 1.0, 0.0,
                          0.0, 0.0, 1.0);
    ctx.set_crystal_structure(
        lattice, lattice,
        {{0, 0}},
        {{0, {0.0, 0.0, 0.0}}});

    SymmetryOperation identity;
    identity.rotation.Identity();
    identity.translation = {0.0, 0.0, 0.0};
    ctx.set_rspace_operations({identity});

    SymmetrySpinOperation spin_unitary;  // E, identity spin
    SymmetrySpinOperation spin_anti;     // Theta: k -> -k, conjugation
    spin_anti.antiunitary = true;
    ctx.set_symmetry_spin_operations({spin_unitary, spin_anti}, false);

    ctx.set_available();
    ctx.build_periodic_mappings(pbc, pbc.Rlist);
    ctx.build_rsh_rotations({-1,
                             0,
                             LIBRPA_ANGULAR_ORDER_NATURAL,
                             LIBRPA_RSH_COEFF_1_M,
                             LIBRPA_RSH_COEFF_1_M},
                            0);
    ctx.build_kstar_member_rotations(0);
    return ctx;
}

void test_wq_to_wr_antiunitary_member_conjugates()
{
    const auto pbc_full = make_wq_full_pbc();
    const auto pbc_sym = make_wq_reduced_pbc();
    auto ctx = make_single_atom_antiunitary_context(pbc_sym);

    AtomicBasis basis_abf(std::vector<std::size_t>{1});
    basis_abf.set_l_shells({{0}});

    const auto q_gamma_sym = pbc_sym.klist.at(0);
    const auto q_rep_sym = pbc_sym.klist.at(1);
    const auto gamma_blocks = scalar_wq_to_blocks({{0, {{0, {1.5, 0.0}}}}});
    const auto rep_blocks = scalar_wq_to_blocks({{0, {{0, {2.1, -0.7}}}}});

    atom_mapping<std::map<Vector3_Order<double>, matrix_m<std::complex<double>>>>::pair_t_old
        wq_sym;
    add_scalar_wq_blocks(wq_sym, q_gamma_sym, gamma_blocks);
    add_scalar_wq_blocks(wq_sym, q_rep_sym, rep_blocks);
    const double symmetry_collective_scale =
        1.0 / static_cast<double>(librpa_int::global::mpi_comm_global_h.nprocs);
    for (auto &[atom_i, row] : wq_sym)
    {
        for (auto &[atom_j, q_blocks] : row)
        {
            for (auto &[q, block] : q_blocks)
            {
                block *= symmetry_collective_scale;
            }
        }
    }

    atom_mapping<std::map<Vector3_Order<double>, matrix_m<std::complex<double>>>>::pair_t_old
        wq_full;
    add_scalar_wq_blocks(wq_full, pbc_full.klist.at(0), gamma_blocks);
    add_scalar_wq_blocks(wq_full, pbc_full.klist.at(1), rep_blocks);
    // Theta maps q=1/3 to q=-1/3 with conjugation and no orbital rotation.
    const auto tr_blocks = scalar_wq_to_blocks({{0, {{0, {2.1, 0.7}}}}});
    add_scalar_wq_blocks(wq_full, pbc_full.klist.at(2), tr_blocks);

    const TFGrids dummy_tfg;
    SymmetryContext no_symmetry;
    const auto expected = librpa_int::FT_Wc_q2R(
        librpa_int::global::mpi_comm_global_h, basis_abf, no_symmetry, wq_full,
        dummy_tfg, pbc_full, pbc_full.Rlist, false, "", false);
    const auto actual = librpa_int::FT_Wc_q2R(
        librpa_int::global::mpi_comm_global_h, basis_abf, ctx, wq_sym,
        dummy_tfg, pbc_sym, pbc_sym.Rlist, false, "", true);

    assert_wq_rspace_maps_close(actual, expected);
}

// Inversion swaps the two diagonal blocks, which can live on different
// ranks. The reversed off-diagonal comes from the conjugate upper block.
void test_symmetry_wr_distributed_pairs_partial_cells()
{
    const PeriodicBoundaryData pbc = make_wq_reduced_pbc();
    const SymmetryContext ctx = make_two_atom_inversion_context(pbc);
    const MpiCommHandler& comm = global::mpi_comm_global_h;
    AtomicBasis basis(std::vector<std::size_t>{1, 1});
    basis.set_l_shells({{0}, {0}});
    const std::vector<Vector3_Order<int>> cells{{1, 0, 0}, {-1, 0, 0}};
    const std::vector<atpair_t> pairs{{0, 0}, {1, 1}, {0, 1}};
    const std::vector<cplxdb> gamma{1.5, 1.5, 0.4};
    const std::vector<cplxdb> plus{2.1, 1.4, {-0.7, 0.5}};
    const std::vector<cplxdb> minus{1.4, 2.1, {-0.7, -0.5}};
    atom_mapping<std::map<Vector3_Order<double>, Matz>>::pair_t_old inputs;
    for (std::size_t p = global::myid_global; p < pairs.size(); p += comm.nprocs)
    {
        const atom_t i = pairs[p].first;
        const atom_t j = pairs[p].second;
        add_scalar_wq_block(inputs, i, j, pbc.klist[0], gamma[p]);
        add_scalar_wq_block(inputs, i, j, pbc.klist[1], plus[p]);
    }
    const atom_mapping<std::map<Vector3_Order<int>, Matz>>::pair_t_old result =
        FT_Wc_q2R(comm, basis, ctx, inputs, TFGrids{}, pbc, cells, false, "", true);
    assert(result.size() == inputs.size());
    for (std::size_t p = 0; p < pairs.size(); ++p)
    {
        const atom_t i = pairs[p].first;
        const atom_t j = pairs[p].second;
        if (p % comm.nprocs != static_cast<std::size_t>(global::myid_global))
        {
            assert(!result.count(i) || !result.at(i).count(j));
            continue;
        }
        const std::map<Vector3_Order<int>, Matz>& blocks = result.at(i).at(j);
        assert(blocks.size() == cells.size());
        assert(inputs.at(i).at(j).at(pbc.klist[1])(0, 0) == plus[p]);
        for (const Vector3_Order<int>& r : cells)
        {
            const cplxdb phase = std::polar(1., -TWO_PI * r.x / 3.);
            const cplxdb expected =
                (gamma[p] + phase * plus[p] + std::conj(phase) * minus[p]) / 3.;
            assert(std::abs(blocks.at(r)(0, 0) - expected) < 1e-12);
        }
    }
}

void test_wq_to_wr_symmetry_collective_handles_empty_local_rank()
{
    const auto pbc_full = make_wq_full_pbc();
    const auto pbc_sym = make_wq_reduced_pbc();
    auto ctx = make_two_atom_inversion_context(pbc_sym);

    AtomicBasis basis_abf(std::vector<std::size_t>{1, 1});
    basis_abf.set_l_shells({{0}, {0}});

    atom_mapping<std::map<Vector3_Order<double>, matrix_m<std::complex<double>>>>::pair_t_old
        wq_sym;
    atom_mapping<std::map<Vector3_Order<double>, matrix_m<std::complex<double>>>>::pair_t_old
        wq_full;
    if (librpa_int::global::mpi_comm_global_h.is_root())
    {
        const auto gamma_blocks = scalar_wq_to_blocks({
            {0, {{0, {1.5, 0.0}}, {1, {0.4, 0.0}}}},
            {1, {{0, {0.4, 0.0}}, {1, {1.5, 0.0}}}}});
        const auto rep_blocks = scalar_wq_to_blocks({
            {0, {{0, {2.1, 0.0}}, {1, {-0.7, 0.5}}}},
            {1, {{0, {-0.7, -0.5}}, {1, {1.4, 0.0}}}}});
        const auto inversion_minus_blocks = scalar_wq_to_blocks({
            {0, {{0, {1.4, 0.0}}, {1, {-0.7, -0.5}}}},
            {1, {{0, {-0.7, 0.5}}, {1, {2.1, 0.0}}}}});

        add_scalar_wq_blocks(wq_sym, pbc_sym.klist.at(0), gamma_blocks);
        add_scalar_wq_blocks(wq_sym, pbc_sym.klist.at(1), rep_blocks);
        add_scalar_wq_blocks(wq_full, pbc_full.klist.at(0), gamma_blocks);
        add_scalar_wq_blocks(wq_full, pbc_full.klist.at(1), rep_blocks);
        add_scalar_wq_blocks(wq_full, pbc_full.klist.at(2), inversion_minus_blocks);
    }

    const TFGrids dummy_tfg;
    SymmetryContext no_symmetry;
    const auto expected = librpa_int::FT_Wc_q2R(
        librpa_int::global::mpi_comm_global_h, basis_abf, no_symmetry, wq_full,
        dummy_tfg, pbc_full, pbc_full.Rlist, false, "", false);
    const auto actual = librpa_int::FT_Wc_q2R(
        librpa_int::global::mpi_comm_global_h, basis_abf, ctx, wq_sym,
        dummy_tfg, pbc_sym, pbc_sym.Rlist, false, "", true);

    assert_wq_rspace_maps_close(actual, expected);
    if (!librpa_int::global::mpi_comm_global_h.is_root())
    {
        assert(expected.empty());
        assert(actual.empty());
    }

    // Empty ranks request no rotations, but must reject malformed owner metadata collectively.
    ctx.kstars.front().members.front().atom_rotations.clear();
    bool rejected = false;
    try
    {
        librpa_int::FT_Wc_q2R(librpa_int::global::mpi_comm_global_h, basis_abf, ctx, wq_sym,
                              dummy_tfg, pbc_sym, pbc_sym.Rlist, false, "", true);
    }
    catch (const std::exception&)
    {
        rejected = true;
    }
    assert(rejected);

}

Matz dense_wq_from_scalar_blocks(const librpa_int::symmetry_atom_block_matrix_map_t &blocks,
                                 const ArrayDesc &desc)
{
    Matz mat(desc.m_loc(), desc.n_loc(), MAJOR::COL);
    for (int i_local = 0; i_local < desc.m_loc(); ++i_local)
    {
        const int atom_i = desc.indx_l2g_r(i_local);
        for (int j_local = 0; j_local < desc.n_loc(); ++j_local)
        {
            const int atom_j = desc.indx_l2g_c(j_local);
            mat(i_local, j_local) = blocks.at(static_cast<atom_t>(atom_i))
                                        .at(static_cast<atom_t>(atom_j))(0, 0);
        }
    }
    return mat;
}

void assert_dense_wq_rspace_maps_close(
    const std::map<double, std::map<Vector3_Order<int>, Matz>> &actual,
    const std::map<double, std::map<Vector3_Order<int>, Matz>> &expected)
{
    for (const auto &[freq, expected_Rs] : expected)
    {
        assert(actual.count(freq) != 0);
        for (const auto &[R, expected_mat] : expected_Rs)
        {
            assert(actual.at(freq).count(R) != 0);
            const auto diff = actual.at(freq).at(R) - expected_mat;
            double max_abs = 0.0;
            for (int i = 0; i < diff.nr(); ++i)
            {
                for (int j = 0; j < diff.nc(); ++j)
                {
                    max_abs = std::max(max_abs, std::abs(diff(i, j)));
                }
            }
            if (max_abs >= 1e-12)
            {
                std::cerr << "freq=" << freq << " R=(" << R.x << "," << R.y << "," << R.z
                          << ") max_abs=" << max_abs << std::endl;
                for (int i = 0; i < diff.nr(); ++i)
                {
                    for (int j = 0; j < diff.nc(); ++j)
                    {
                        std::cerr << "  (" << i << "," << j << ") actual="
                                  << actual.at(freq).at(R)(i, j) << " expected="
                                  << expected_mat(i, j) << " diff=" << diff(i, j) << std::endl;
                    }
                }
            }
            assert(max_abs < 1e-12);
        }
    }
}

void test_dense_wq_to_wr_symmetry_reduced_q_matches_full_bz(const BlacsCtxtHandler &blacs_h)
{
    const auto pbc_full = make_wq_full_pbc();
    const auto pbc_sym = make_wq_reduced_pbc();
    auto ctx = make_two_atom_inversion_context(pbc_sym);
    const auto qpoint_view = build_symmetry_qpoint_view(ctx, pbc_sym, true);
    assert(qpoint_view.restore_mode == SymmetryQPointRestoreMode::FULL_CRYSTAL);

    AtomicBasis basis_abf(std::vector<std::size_t>{1, 1});
    basis_abf.set_l_shells({{0}, {0}});
    const auto layouts = basis_abf.build_species_basis_layouts(ctx.atom_to_type);
    const std::map<atom_t, size_t> atom_nabf{{0, 1}, {1, 1}};
    ArrayDesc ad_Wc(blacs_h);
    ad_Wc.init(2, 2, 2, 2, 0, 0);

    const auto gamma_blocks = scalar_wq_to_blocks({
        {0, {{0, {1.5, 0.0}}, {1, {0.4, 0.0}}}},
        {1, {{0, {0.4, 0.0}}, {1, {1.5, 0.0}}}}});
    const auto rep_blocks = scalar_wq_to_blocks({
        {0, {{0, {2.1, 0.0}}, {1, {-0.7, 0.5}}}},
        {1, {{0, {-0.7, -0.5}}, {1, {1.4, 0.0}}}}});

    constexpr double freq = 0.25;
    std::map<double, std::map<Vector3_Order<double>, Matz>> wq_sym;
    wq_sym[freq][pbc_sym.klist.at(0)] = dense_wq_from_scalar_blocks(gamma_blocks, ad_Wc);
    wq_sym[freq][pbc_sym.klist.at(1)] = dense_wq_from_scalar_blocks(rep_blocks, ad_Wc);

    std::map<double, std::map<Vector3_Order<double>, Matz>> wq_full;
    wq_full[freq][pbc_full.klist.at(0)] = dense_wq_from_scalar_blocks(gamma_blocks, ad_Wc);
    wq_full[freq][pbc_full.klist.at(1)] = dense_wq_from_scalar_blocks(rep_blocks, ad_Wc);
    const auto inversion_minus_blocks = scalar_wq_to_blocks({
        {0, {{0, {1.4, 0.0}}, {1, {-0.7, -0.5}}}},
        {1, {{0, {-0.7, 0.5}}, {1, {2.1, 0.0}}}}});
    wq_full[freq][pbc_full.klist.at(2)] =
        dense_wq_from_scalar_blocks(inversion_minus_blocks, ad_Wc);

    const auto expected = librpa_int::FT_Wc_freq_q(
        librpa_int::global::mpi_comm_global_h, wq_full, pbc_full, false);
    const auto actual = librpa_int::FT_Wc_freq_q(
        librpa_int::global::mpi_comm_global_h, wq_sym, pbc_sym, false,
        &qpoint_view, &ctx, &basis_abf, &ad_Wc);

    assert_dense_wq_rspace_maps_close(actual, expected);
}

void test_dense_wc_real_ct_matches_complex_real_part(const MAJOR major = MAJOR::COL,
                                                     const bool empty_last_rank = false)
{
    const auto pbc = make_wq_full_pbc();
    TFGrids tfg(2);
    tfg.generate_evenspaced_tf(0.1, 0.2, 0.3, 0.4);

    std::map<double, std::map<Vector3_Order<double>, Matz>> input;
    const auto freq_nodes = tfg.get_freq_nodes();
    for (std::size_t ifreq = 0; ifreq != freq_nodes.size(); ++ifreq)
    {
        for (std::size_t iq = 0; iq != pbc.klist.size(); ++iq)
        {
            const bool empty = empty_last_rank &&
                librpa_int::global::myid_global == librpa_int::global::size_global - 1;
            Matz mat(empty ? 0 : 2, empty ? 0 : 3, major);
            for (std::size_t i = 0; i != mat.size(); ++i)
            {
                const double real = 1.0 + ifreq + 0.1 * i;
                const double imag = 0.2 + 0.05 * i;
                if (iq == 0)
                    mat.ptr()[i] = {real, 0.0};
                else if (iq == 1)
                    mat.ptr()[i] = {real, imag};
                else
                    mat.ptr()[i] = {real, -imag};
            }
            input[freq_nodes[ifreq]][pbc.klist[iq]] = std::move(mat);
        }
    }

    auto complex_input = input;
    auto real_input = input;
    const auto complex_result = librpa_int::CT_FT_Wc_freq_q(
        librpa_int::global::mpi_comm_global_h, complex_input, pbc, tfg);
    auto retained_input = input;
    for (auto &[freq, blocks] : retained_input)
        for (auto &[q, tile] : blocks)
            tile = tile.copy();
    const auto retained_result = librpa_int::CT_FT_Wc_freq_q(
        librpa_int::global::mpi_comm_global_h, retained_input, pbc, tfg, false);
    assert_dense_wq_rspace_maps_close(retained_result, complex_result);
    assert(retained_input.size() == input.size());
    for (const auto &[freq, blocks] : input)
    {
        assert(retained_input.at(freq).size() == blocks.size());
        for (const auto &[q, expected] : blocks)
        {
            const auto &retained = retained_input.at(freq).at(q);
            assert(retained.major() == expected.major());
            assert(retained.nr() == expected.nr() && retained.nc() == expected.nc());
            for (std::size_t i = 0; i != expected.size(); ++i)
                assert(retained.ptr()[i] == expected.ptr()[i]);
        }
    }
    const auto actual = librpa_int::CT_FT_Wc_freq_q_real(
        librpa_int::global::mpi_comm_global_h, real_input, pbc, tfg);
    assert(complex_input.empty());
    assert(real_input.empty());

    for (const auto &[tau, expected_Rs] : complex_result)
    {
        assert(actual.count(tau) != 0);
        for (const auto &[R, expected] : expected_Rs)
        {
            assert(actual.at(tau).count(R) != 0);
            const auto &result = actual.at(tau).at(R);
            assert(result.major() == expected.major());
            assert(result.size() == expected.size());
            for (std::size_t i = 0; i != result.size(); ++i)
                assert(std::abs(result.ptr()[i] - expected.ptr()[i].real()) < 1e-12);
        }
    }
}

void test_dense_wc_gamma_ct_matches_frequency_sum(const BlacsCtxtHandler &blacs_h,
                                                   const bool share_input_storage = false)
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1.0, 0.0, 0.0,
                   0.0, 1.0, 0.0,
                   0.0, 0.0, 1.0});
    pbc.set_kgrids_kvec(1, 1, 1, {0.0, 0.0, 0.0});
    TFGrids tfg(6);
    tfg.generate_evenspaced_tf(0.1, 0.2, 0.3, 0.4);

    // A partial last slice on the owner and empty tiles on the other ranks.
    ArrayDesc desc(blacs_h);
    desc.init(65, 65, 65, 65, 0, 0);
    const AtomicBasis basis_aux(std::vector<std::size_t>{65});
    const auto &q = pbc.klist.front();
    const auto &R = pbc.Rlist.front();
    const auto &freq = tfg.get_freq_nodes();
    const auto &time = tfg.get_time_nodes();
    const auto &weights = tfg.get_costrans_f2t();
    std::map<double, std::map<Vector3_Order<double>, Matz>> input;
    std::map<double, std::map<Vector3_Order<double>, Matz>> real_input;
    std::map<double, std::map<Vector3_Order<int>, Matd>> native_input;
    std::vector<std::weak_ptr<std::valarray<double>>> native_storage;
    Matd retained_frequency_tile;
    for (std::size_t i = 0; i < freq.size(); ++i)
    {
        Matz tile(desc.m_loc(), desc.n_loc(), MAJOR::ROW);
        Matz real_tile(desc.m_loc(), desc.n_loc(), MAJOR::ROW);
        Matd native_tile(desc.m_loc(), desc.n_loc(), MAJOR::ROW);
        for (std::size_t j = 0; j < tile.size(); ++j)
        {
            const double real = 0.1 * i + 0.001 * j;
            tile.ptr()[j] = {real, 0.02 * i * i - 0.0001 * j};
            real_tile.ptr()[j] = real;
            native_tile.ptr()[j] = real;
        }
        input[freq[i]][q] = std::move(tile);
        real_input[freq[i]][q] = std::move(real_tile);
        native_storage.emplace_back(native_tile.sptr());
        if (share_input_storage && i == 0)
            retained_frequency_tile = native_tile;
        native_input[freq[i]][R] = std::move(native_tile);
    }

    const auto result = librpa_int::CT_FT_Wc_freq_q(
        librpa_int::global::mpi_comm_global_h, input, pbc, tfg, false);
    const auto real_result = librpa_int::CT_FT_Wc_freq_q_real(
        librpa_int::global::mpi_comm_global_h, real_input, pbc, tfg);
    const auto native_result = librpa_int::CT_Wc_gamma_real(
        native_input, pbc, tfg, false, 0, -1, false, ".", desc, basis_aux);
    assert(input.size() == freq.size());
    assert(real_input.empty());
    assert(native_input.empty());
    assert(result.size() == time.size());
    assert(real_result.size() == time.size());
    assert(native_result.size() == time.size());
    for (std::size_t itau = 0; itau < time.size(); ++itau)
    {
        const auto &output = result.at(time[itau]).at(R);
        const auto &real_output = real_result.at(time[itau]).at(R);
        const auto &native_output = native_result.at(time[itau]).at(R);
        assert(output.nr() == desc.m_loc());
        assert(output.nc() == desc.n_loc());
        assert(output.major() == MAJOR::ROW);
        assert(real_output.nr() == output.nr() && real_output.nc() == output.nc());
        assert(real_output.major() == output.major());
        assert(native_output.nr() == output.nr() && native_output.nc() == output.nc());
        assert(native_output.major() == output.major());
        if (native_output.size() && !share_input_storage)
            assert(native_storage[itau].lock() == native_output.sptr());
        for (std::size_t i = 0; i < output.size(); ++i)
        {
            std::complex<double> expected = 0.0;
            for (std::size_t ifreq = 0; ifreq < freq.size(); ++ifreq)
                expected += weights(itau, ifreq) * input.at(freq[ifreq]).at(q).ptr()[i];
            assert_complex_close(output.ptr()[i], expected, 1e-12);
            assert(std::abs(real_output.ptr()[i] - expected.real()) < 1e-12);
            assert(std::abs(native_output.ptr()[i] - expected.real()) < 1e-12);
        }
    }
    if (share_input_storage)
        for (std::size_t i = 0; i < retained_frequency_tile.size(); ++i)
            assert(retained_frequency_tile.ptr()[i] == input.at(freq.front()).at(q).ptr()[i].real());
}

void test_dense_wc_gamma_atom_pair_export(const BlacsCtxtHandler &blacs_h, bool atom_pairs = true)
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    pbc.set_kgrids_kvec(1, 1, 1, {0.0, 0.0, 0.0});
    TFGrids tfg(2);
    tfg.generate_evenspaced_tf(0.1, 0.2, 0.3, 0.4);
    const auto value = [](int ifreq, int i, int j) {
        return 1.0 + 10.0 * ifreq + (i + 1) * (j + 1) + (i == j ? 0.1 * (i + 1) : 0.0);
    };
    // Unequal atom blocks cross process boundaries; the small case has empty owners.
    for (const std::vector<std::size_t> counts : {std::vector<std::size_t>{2, 3, 2}, {1, 1}})
    {
        const AtomicBasis basis(counts);
        const int n = basis.nb_total;
        ArrayDesc desc(blacs_h);
        desc.init(n, n, n <= 2 ? n : (n + blacs_h.nprows - 1) / blacs_h.nprows,
                  n <= 2 ? n : (n + blacs_h.npcols - 1) / blacs_h.npcols, 0, 0);
        for (const auto major : {MAJOR::COL, MAJOR::ROW})
        {
            std::map<double, std::map<Vector3_Order<int>, Matd>> input;
            for (int ifreq = 0; ifreq != 2; ++ifreq)
            {
                auto tile = init_local_mat<double>(desc, major);
                for (int j = 0; j != desc.n_loc(); ++j)
                    for (int i = 0; i != desc.m_loc(); ++i)
                        tile(i, j) = value(ifreq, desc.indx_l2g_r(i), desc.indx_l2g_c(j));
                input[tfg.get_freq_nodes()[ifreq]][pbc.Rlist.front()] = std::move(tile);
            }
            const auto output = CT_Wc_gamma_real(input, pbc, tfg, true, 1, 2, atom_pairs, ".", desc, basis);
            assert(input.empty());
            assert(output.begin()->second.begin()->second.major() == major);
            blacs_h.comm_h().barrier();
            if (blacs_h.myid == 0)
                for (int I = 0; I != (atom_pairs ? as_int(counts.size()) : 1); ++I)
                    for (int J = 0; J != (atom_pairs ? as_int(counts.size()) : 1); ++J)
                    {
                        const auto name = atom_pairs
                            ? "Wc_Mu_" + std::to_string(I) + "_Nu_" + std::to_string(J) + "_iR_0_ifreq_1.mtx"
                            : "Wc_iR_0_ifreq_1.mtx";
                        std::ifstream file(name);
                        std::string line;
                        assert(std::getline(file, line));
                        assert(line == "%%MatrixMarket matrix coordinate complex general");
                        do { assert(std::getline(file, line)); } while (line.empty() || line.front() == '%');
                        int nr, nc, nnz;
                        std::istringstream dimensions(line);
                        assert(dimensions >> nr >> nc >> nnz);
                        assert(nr == (atom_pairs ? as_int(counts[I]) : n));
                        assert(nc == (atom_pairs ? as_int(counts[J]) : n) && nnz == nr * nc);
                        std::vector<bool> seen(nr * nc, false);
                        for (int k = 0; k != nnz; ++k)
                        {
                            int i, j;
                            double real, imag;
                            assert(file >> i >> j >> real >> imag);
                            assert(i >= 1 && i <= nr && j >= 1 && j <= nc);
                            const int index = (i - 1) * nc + j - 1;
                            assert(!seen[index]);
                            seen[index] = true;
                            const int gi = atom_pairs ? basis.get_global_index(I, i - 1) : i - 1;
                            const int gj = atom_pairs ? basis.get_global_index(J, j - 1) : j - 1;
                            assert_complex_close({real, imag}, {value(1, gi, gj), 0.0}, 1e-12);
                        }
                        std::string extra;
                        assert(!(file >> extra));
                        file.close();
                        assert(std::remove(name.c_str()) == 0);
                    }
            blacs_h.comm_h().barrier();
        }
    }
    global::lib_printf_root("Gamma %s export: COL/ROW entries match reference, including empty owners\n",
                           atom_pairs ? "atom-pair" : "full-matrix");
}

void test_parallel_matrix_export(const BlacsCtxtHandler &blacs_h)
{
    const auto check = [&](auto one) {
        using T = decltype(one);
        for (const auto shape : {std::pair<int, int>{2, 2}, {7, 7}, {7, 5}})
        {
            const int nr = shape.first, nc = shape.second;
            const int block = nr == 2 ? 2 : 1;
            const int rsrc = nr == 2 ? 0 : blacs_h.nprows - 1;
            const int csrc = nr == 2 ? 0 : blacs_h.npcols - 1;
            ArrayDesc desc(blacs_h);
            desc.init(nr, nc, block, block, rsrc, csrc);
            matrix_m<T> expected(nr, nc, MAJOR::COL);
            for (int j = 0; j != nc; ++j)
                for (int i = 0; i != nr; ++i)
                {
                    expected(i, j) = one * (1.0 + 2.0 * i + 3.0 * j);
                    if constexpr (std::is_same_v<T, std::complex<double>>)
                        expected(i, j) += T(0.0, 0.3 * i - 0.7 * j);
                }
            for (const auto major : {MAJOR::COL, MAJOR::ROW})
            {
                const auto local = get_local_mat(expected, desc, major);
                std::ostringstream actual_mm, expected_mm;
                print_matrix_mm_parallel(actual_mm, local, desc, "", 0.0, true, true);
                if (desc.is_src())
                {
                    print_matrix_mm(expected, expected_mm, "", 0.0, true, true);
                    assert(actual_mm.str() == expected_mm.str());
                }
                if (nr == nc)
                {
                    const std::string actual_name = "parallel_matrix.csc", expected_name = "serial_matrix.csc";
                    write_matrix_elsi_csc_parallel(actual_name, local, desc, 0.0, true);
                    if (desc.is_src())
                    {
                        write_matrix_elsi_csc(expected, expected_name, 0.0, true);
                        std::ifstream actual(actual_name, std::ios::binary), reference(expected_name, std::ios::binary);
                        assert(actual && reference);
                        const std::string actual_bytes((std::istreambuf_iterator<char>(actual)), {});
                        const std::string expected_bytes((std::istreambuf_iterator<char>(reference)), {});
                        assert(actual_bytes == expected_bytes);
                        actual.close(); reference.close();
                        assert(std::remove(actual_name.c_str()) == 0);
                        assert(std::remove(expected_name.c_str()) == 0);
                    }
                }
                assert(local.major() == major);
                for (int j = 0; j != desc.n_loc(); ++j)
                    for (int i = 0; i != desc.m_loc(); ++i)
                        assert(local(i, j) == expected(desc.indx_l2g_r(i), desc.indx_l2g_c(j)));
                blacs_h.comm_h().barrier();
            }
        }
    };
    check(1.0);
    check(std::complex<double>(1.0, 0.0));
    global::lib_printf_root("Parallel Matrix Market/CSC export: real/complex COL/ROW controls passed\n");
}

void test_wc_rejects_invalid_nodes(const BlacsCtxtHandler &blacs, bool repeat_time)
{
    const auto &comm = blacs.comm_h();
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1., 0., 0., 0., 1., 0., 0., 0., 1.});
    pbc.set_kgrids_kvec(1, 1, 1, {0., 0., 0.});
    const AtomicBasis basis(std::vector<std::size_t>{1});
    ArrayDesc desc(blacs);
    desc.init(1, 1, 1, 1, 0, 0);
    const auto &q = pbc.klist.front();
    const auto &r = pbc.Rlist.front();

    // Only the owner repeats a node. Empty ranks must also throw.
    TFGrids grid(2);
    grid.generate_evenspaced_tf(0.005, comm.is_root() && !repeat_time ? 0. : 0.5,
                                0.005, comm.is_root() && repeat_time ? 0. : 0.5);
    std::map<double, ap_n_map<std::map<Vector3_Order<double>, Matz>>> pairs;
    std::map<double, std::map<Vector3_Order<double>, Matz>> dense;
    std::map<double, std::map<Vector3_Order<int>, Matd>> gamma;
    for (double freq : grid.get_freq_nodes())
    {
        if (comm.is_root()) pairs[freq][0][0][q] = Matz(1, 1, MAJOR::ROW);
        dense[freq][q] = Matz(desc.m_loc(), desc.n_loc(), MAJOR::ROW);
        gamma[freq][r] = Matd(desc.m_loc(), desc.n_loc(), MAJOR::ROW);
    }
    const auto expected = repeat_time ? "distinct finite time nodes"
                                      : "distinct finite frequency nodes";
    const auto expect_rejection = [expected](auto transform) {
        try
        {
            transform();
        }
        catch (const std::runtime_error &error)
        {
            if (std::string(error.what()).find(expected) != std::string::npos)
                return;
            throw;
        }
        throw std::runtime_error("Wc accepted invalid grid nodes");
    };
#ifdef LIBRPA_USE_LIBRI
    if (!repeat_time)
    {
        // Screening also consumes frequency-keyed response tiles directly.
        MeanField mf(1, 1, 1, 1, 1);
        const SymmetryContext symmetry;
        KPointBlacsParallelContext ctx(KPointBlacsProcessShape{1, comm.nprocs}, comm.comm, 1);
        Chi0 chi0(mf, basis, basis, pbc, symmetry, grid, ctx, desc, false, false);
        expect_rejection([&] {
            compute_Wc_freq_q(chi0, {}, {}, 0., false, 0, {}, nullptr, blacs, desc);
        });
    }
#endif
    expect_rejection([&] {
        CT_FT_Wc_q2R_freq2time(comm, basis, pairs, grid, pbc, pbc.Rlist, ".");
    });
    expect_rejection([&] {
        CT_Wc_freq2time_q(comm, basis, std::move(pairs), grid, 1, pbc.Rlist, pbc.klist);
    });
    expect_rejection([&] { CT_FT_Wc_freq_q(comm, dense, pbc, grid, true); });
    expect_rejection([&] { CT_FT_Wc_freq_q_real(comm, dense, pbc, grid); });
    expect_rejection([&] { CT_Wc_gamma_real(gamma, pbc, grid, false, 0, -1, false, ".", desc, basis); });

    TFGrids nonfinite(1);
    const auto inf = std::numeric_limits<double>::infinity();
    nonfinite.generate_evenspaced_tf(repeat_time ? 0.005 : inf, 0., repeat_time ? inf : 0.005, 0.);
    expect_rejection([&] { CT_FT_Wc_freq_q(comm, dense, pbc, nonfinite, true); });
    const std::size_t expected_keys = comm.is_root() && !repeat_time ? 1 : 2;
    assert(dense.size() == expected_keys && gamma.size() == expected_keys);

    // Zero intervals are unambiguous for a single node.
    TFGrids single(1);
    single.generate_evenspaced_tf(0.005, 0., 0.005, 0.);
    if (gamma.size() == 2) gamma.erase(grid.get_freq_nodes()[1]);
    const auto out = CT_Wc_gamma_real(gamma, pbc, single, false, 0, -1, false, ".", desc, basis);
    assert(out.size() == 1 && out.count(0.005) == 1);
}

void test_compressed_wc_cosine_consumes_frequency_tiles()
{
    const auto pbc = make_wq_full_pbc();
    const AtomicBasis basis(std::vector<std::size_t>{2, 2});
    TFGrids tfg(6);
    tfg.generate_minimax(1.0, 8.0);
    const auto &freq = tfg.get_freq_nodes();
    const auto &tau = tfg.get_time_nodes();
    std::map<double, atom_mapping<std::map<Vector3_Order<double>, Matz>>::pair_t_old> input;
    std::weak_ptr<std::valarray<cplxdb>> first_storage;
    Matz shared;
    const auto value = [](std::size_t k, std::size_t j) { return cplxdb(1.0 + k, 0.125 * j); };
    if (global::mpi_comm_global_h.is_root())
        for (std::size_t k = 0; k < freq.size(); ++k)
            for (std::size_t iq = 0; iq < pbc.klist.size(); ++iq)
            {
                if (iq == 1 && k == 0) continue;
                auto &tile = input[freq[k]][0][1][pbc.klist[iq]];
                tile = Matz(2, 2, MAJOR::ROW);
                for (std::size_t j = 0; j < tile.size(); ++j) tile.ptr()[j] = value(k, j);
                if (k == 0 && iq == 0) first_storage = tile.sptr();
                if (k == 0 && iq == 2) shared = tile;
            }
    const auto output = CT_Wc_freq2time_q(global::mpi_comm_global_h, basis, std::move(input), tfg,
                                           pbc.get_n_cells_bvk(), pbc.Rlist, pbc.klist);
    assert(input.empty());
    if (!global::mpi_comm_global_h.is_root())
    {
        assert(output.empty());
        return;
    }
    assert(first_storage.lock() == output.at(tau[0]).at(0).at(1).at(pbc.klist[0]).sptr());
    for (std::size_t j = 0; j < shared.size(); ++j) assert(shared.ptr()[j] == value(0, j));
    for (std::size_t k = 0; k < tau.size(); ++k)
        for (std::size_t iq = 0; iq < pbc.klist.size(); ++iq)
        {
            const auto &tile = output.at(tau[k]).at(0).at(1).at(pbc.klist[iq]);
            for (std::size_t j = 0; j < tile.size(); ++j)
            {
                cplxdb expected{};
                for (std::size_t f = 0; f < freq.size(); ++f)
                {
                    if (iq == 1 && f == 0) continue;
                    expected += tfg.get_costrans_f2t()(k, f) * value(f, j);
                }
                assert_complex_close(tile.ptr()[j], expected, 1e-12);
            }
        }
}

void test_dense_wc_gamma_ct_handles_default_empty_tiles()
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1.0, 0.0, 0.0,
                   0.0, 1.0, 0.0,
                   0.0, 0.0, 1.0});
    pbc.set_kgrids_kvec(1, 1, 1, {0.0, 0.0, 0.0});
    TFGrids tfg(2);
    tfg.generate_evenspaced_tf(0.1, 0.2, 0.3, 0.4);

    // Also exercise an entirely empty input tile in the one-rank test.
    const bool empty = librpa_int::global::myid_global ==
                       librpa_int::global::size_global - 1;
    const auto &q = pbc.klist.front();
    const auto &R = pbc.Rlist.front();
    const auto &freq = tfg.get_freq_nodes();
    const auto &time = tfg.get_time_nodes();
    const auto &weights = tfg.get_costrans_f2t();
    std::map<double, std::map<Vector3_Order<double>, Matz>> original;
    for (std::size_t ifreq = 0; ifreq != freq.size(); ++ifreq)
    {
        Matz tile;
        if (!empty)
        {
            tile = Matz(2, 3, MAJOR::COL);
            for (std::size_t i = 0; i != tile.size(); ++i)
                tile.ptr()[i] = 1.0 + ifreq + 0.1 * i;
        }
        assert(!empty || tile.sptr() == nullptr);
        original[freq[ifreq]][q] = std::move(tile);
    }

    for (const bool remove_freq_q : {false, true})
    {
        auto input = original;
        const auto result = librpa_int::CT_FT_Wc_freq_q(
            librpa_int::global::mpi_comm_global_h, input, pbc, tfg, remove_freq_q);
        assert(input.size() == (remove_freq_q ? 0 : freq.size()));
        if (!remove_freq_q)
            for (const auto &[f, q_tiles] : original)
            {
                const auto &retained = input.at(f).at(q);
                assert(input.at(f).size() == 1);
                assert(retained.sptr() == q_tiles.at(q).sptr());
            }
        assert(result.size() == time.size());
        for (std::size_t itau = 0; itau != time.size(); ++itau)
        {
            assert(result.at(time[itau]).size() == 1);
            const auto &output = result.at(time[itau]).at(R);
            const auto &first = original.at(freq.front()).at(q);
            assert(output.nr() == first.nr() && output.nc() == first.nc());
            assert(output.major() == first.major());
            assert(output.size() == first.size());
            if (empty) assert(output.sptr() && output.is_data_dummy());
            for (std::size_t i = 0; i != output.size(); ++i)
            {
                std::complex<double> expected = 0.0;
                for (std::size_t ifreq = 0; ifreq != freq.size(); ++ifreq)
                    expected += weights(itau, ifreq) * original.at(freq[ifreq]).at(q).ptr()[i];
                assert_complex_close(output.ptr()[i], expected, 1e-12);
            }
        }
    }
}

void test_dense_wc_real_ct_projects_large_imaginary_residual()
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1.0, 0.0, 0.0,
                    0.0, 1.0, 0.0,
                    0.0, 0.0, 1.0});
    pbc.set_kgrids_kvec(1, 1, 1, {0.0, 0.0, 0.0});
    TFGrids tfg(1);
    tfg.generate_evenspaced_tf(0.1, 0.1, 0.2, 0.1);

    std::map<double, std::map<Vector3_Order<double>, Matz>> input;
    Matz gamma(1, 1, MAJOR::COL);
    gamma(0, 0) = {1.0, 1e-4};
    input[tfg.get_freq_nodes().front()][pbc.klist.front()] = std::move(gamma);

    const auto projected = librpa_int::CT_FT_Wc_freq_q_real(
        librpa_int::global::mpi_comm_global_h, input, pbc, tfg);
    assert(input.empty());
    assert(std::abs(projected.at(tfg.get_time_nodes().front()).at({0, 0, 0})(0, 0) - 1.0) <
           1e-12);
}

#ifdef LIBRPA_USE_LIBRI

Matz serial_inverse(const Matz &input)
{
    const int n = input.nr();
    auto factor = input.copy();
    Matz inverse(n, n, MAJOR::COL);
    for (int i = 0; i != n; ++i) inverse(i, i) = 1.0;
    for (int k = 0; k != n; ++k)
    {
        int pivot = k;
        for (int i = k + 1; i != n; ++i)
            if (std::abs(factor(i, k)) > std::abs(factor(pivot, k))) pivot = i;
        assert(std::abs(factor(pivot, k)) > 1e-12);
        for (int j = 0; j != n; ++j)
        {
            std::swap(factor(k, j), factor(pivot, j));
            std::swap(inverse(k, j), inverse(pivot, j));
        }
        const auto diagonal = factor(k, k);
        for (int j = 0; j != n; ++j)
        {
            factor(k, j) /= diagonal;
            inverse(k, j) /= diagonal;
        }
        for (int i = 0; i != n; ++i)
        {
            if (i == k) continue;
            const auto multiplier = factor(i, k);
            for (int j = 0; j != n; ++j)
            {
                factor(i, j) -= multiplier * factor(k, j);
                inverse(i, j) -= multiplier * inverse(k, j);
            }
        }
    }
    return inverse;
}

// vq_threshold can remove the Coulomb block between two atoms.
void test_gamma_rpa_with_screened_block(const BlacsCtxtHandler &blacs_h)
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    pbc.set_kgrids_kvec(1, 1, 1, {0.0, 0.0, 0.0});
    AtomicBasis wfc_basis({2}), aux_basis(std::vector<std::size_t>{1, 1});
    MeanField mf(1, 1, 2, 2);
    mf.get_eigenvals()[0](0, 0) = -1.0;
    mf.get_eigenvals()[0](0, 1) = 1.0;
    TFGrids grids(1);
    grids.generate_evenspaced_tf(0.1, 0.1, 0.1, 0.1);
    KPointBlacsParallelContext kctx(KPointBlacsProcessShape(1, blacs_h.nprocs), MPI_COMM_WORLD, 1);
    ArrayDesc desc_wfc(blacs_h);
    desc_wfc.init(2, 2, 1, 1, 0, 0);
    const SymmetryContext context;
    Chi0 chi0(mf, wfc_basis, aux_basis, pbc, context, grids, kctx, desc_wfc, false, false);
    using ResponseMap =
        std::map<double, std::map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>>;
    auto &response_blocks = const_cast<ResponseMap &>(chi0.get_chi0_q());
    atpair_k_cplx_mat_t coulomb;
    if (blacs_h.myid == 0)
    {
        const auto q = pbc.klist.front();
        for (int i = 0; i != 2; ++i)
        {
            coulomb[i][i][q] = std::make_shared<ComplexMatrix>(1, 1);
            (*coulomb[i][i][q])(0, 0) = 2.0 - i;
            for (int j = i; j != 2; ++j)
            {
                auto &block = response_blocks[grids.get_freq_nodes().front()][q][i][j];
                block.create(1, 1);
                block(0, 0) = i == j ? -1.0 : 0.0;
            }
        }
    }
    const auto energy =
        compute_RPA_correlation_blacs_2d_gamma_only(chi0, coulomb, {}, blacs_h, false, "scalapack");
    // det(1 - V chi0) = 3 * 2 and Tr(V chi0) = -3, with unit quadrature weight.
    assert(blacs_h.myid != 0 ||
           std::abs(energy.value - (std::log(6.0) - 3.0) / TWO_PI) < 1e-12);
}

void test_wc_layout(const BlacsCtxtHandler &blacs_h, const std::string &linear_algorithm,
                    bool complex_gamma = false,
                    const std::vector<double> &head = {},
                    bool gamma_only = false, bool complex_coulomb = false,
                    bool shared_coulomb = false, bool gpu = false, bool only_gamma_q = false,
                    int dielectric_option = 0, int nspinor = 1)
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    const int nk = gamma_only ? 1 : 3;
    pbc.set_kgrids_kvec(nk, 1, 1, gamma_only ? std::vector<double>{0.0, 0.0, 0.0}
        : std::vector<double>{2.0 * PI / 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0 * PI / 3.0, 0.0, 0.0});
    if (only_gamma_q)
        pbc.klist_coul = {Vector3_Order<double>{0.0, 0.0, 0.0}};
    AtomicBasis wfc_basis({2}), aux_basis(std::vector<std::size_t>{1, 1});
    if (dielectric_option == 5)
        aux_basis.set_l_shells({{0}, {0}});
    MeanField mf(1, nk, 2, 2, nspinor);
    for (int ik = 0; ik != nk; ++ik)
    {
        mf.get_eigenvals()[0](ik, 0) = -1.0;
        mf.get_eigenvals()[0](ik, 1) = 1.0;
    }
    TFGrids grids(3);
    grids.generate_evenspaced_tf(0.1, 0.1, 0.25, 0.1);
    KPointBlacsParallelContext kctx(KPointBlacsProcessShape(1, blacs_h.nprocs), MPI_COMM_WORLD, nk);
    ArrayDesc desc_wfc(blacs_h), desc_aux(blacs_h);
    desc_wfc.init(2, 2, 1, 1, 0, 0);
    desc_aux.init(2, 2, 1, 1, 0, 0);
    const SymmetryContext context;
    Chi0 chi0(mf, wfc_basis, aux_basis, pbc, context, grids, kctx, desc_wfc, false, false);
    using ResponseMap =
        std::map<double, std::map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>>;
    // Inject a fixed response to test the production Wc paths independently of chi0 construction.
    auto &response_blocks = const_cast<ResponseMap &>(chi0.get_chi0_q());
    atpair_k_cplx_mat_t bare_blocks, cut_blocks;
    std::map<double, std::map<Vector3_Order<double>, Matz>> expected;
    const bool expect_real_gamma = gamma_only && nspinor == 1;
    for (const auto &q : chi0.active_qpoints())
    {
        const bool gamma = is_gamma_point(q);
        const double phase = gamma ? (complex_coulomb ? 1.0 : 0.0) : (q.x > 0.0 ? 1.0 : -1.0);
        // Positive-definite, noncommuting square roots. At +/-q the matrices are conjugates.
        const Matz s({{{2.0, 0.0}, {0.2, 0.3 * phase}}, {{0.2, -0.3 * phase}, {1.5, 0.0}}},
                     MAJOR::COL);
        const Matz t = shared_coulomb ? s : Matz({{{1.1, 0.0}, {-0.1, 0.2 * phase}}, {{-0.1, -0.2 * phase}, {0.8, 0.0}}},
                     MAJOR::COL);
        Matz bare(2, 2, MAJOR::COL), cut(2, 2, MAJOR::COL);
        for (int i = 0; i != 2; ++i)
            for (int j = 0; j != 2; ++j)
                for (int k = 0; k != 2; ++k)
                {
                    bare(i, j) += s(i, k) * s(k, j);
                    cut(i, j) += t(i, k) * t(k, j);
                }
        for (int i = 0; i != 2; ++i)
            for (int j = i; j != 2; ++j)
            {
                bare_blocks[i][j][q] = std::make_shared<ComplexMatrix>(1, 1);
                cut_blocks[i][j][q] = std::make_shared<ComplexMatrix>(1, 1);
                (*bare_blocks[i][j][q])(0, 0) = bare(i, j);
                (*cut_blocks[i][j][q])(0, 0) = cut(i, j);
            }
        for (std::size_t iw = 0; iw != grids.get_freq_nodes().size(); ++iw)
        {
            const double freq = grids.get_freq_nodes()[iw];
            const double imag = gamma && complex_gamma ? 0.05 : (gamma ? 0.0 : 0.05 * phase);
            Matz response(
                {{{-0.3, 0.0}, {0.04, imag}}, {{0.04, -imag}, {-0.2, 0.0}}},
                MAJOR::COL);
            response *= iw == 2 ? 0.0 : 1.0 / (iw + 1);
            for (int i = 0; i != 2; ++i)
                for (int j = i; j != 2; ++j)
                {
                    auto &block = response_blocks[freq][q][i][j];
                    block.create(1, 1);
                    block(0, 0) = response(i, j);
                    // A tiny imaginary component scaled to the response distinguishes the
                    // selected real solve from a complex solve on the same Gamma input.
                    if (gamma && expect_real_gamma && i != j)
                        block(0, 0) += std::complex<double>(0.0, 5e-13 * std::abs(response(0, 0)));
                }
            // Wc = T [(I - S chi0 S)^(-1) - I] T. Use scalar products and
            // the explicit 2x2 inverse, independent of the production BLAS/eigensolver calls.
            Matz eps(2, 2, MAJOR::COL);
            for (int i = 0; i != 2; ++i)
                for (int j = 0; j != 2; ++j)
                {
                    eps(i, j) = i == j ? 1.0 : 0.0;
                    for (int k = 0; k != 2; ++k)
                        for (int l = 0; l != 2; ++l)
                            eps(i, j) -= s(i, k) * response(k, l) * s(l, j);
                }
            if (gamma && !head.empty())
            {
                // Analytic leading eigenvector of the positive 2x2 Coulomb root.
                const double angle = 0.5 * std::atan2(2.0 * std::abs(s(0, 1)),
                    s(0, 0).real() - s(1, 1).real());
                const std::array<std::complex<double>, 2> u{
                    std::cos(angle), std::sin(angle) * s(1, 0) / std::abs(s(0, 1))};
                std::complex<double> projection{};
                for (int i = 0; i != 2; ++i)
                    for (int j = 0; j != 2; ++j)
                        projection += std::conj(u[i]) * eps(i, j) * u[j];
                for (int i = 0; i != 2; ++i)
                    for (int j = 0; j != 2; ++j)
                        eps(i, j) += (head.at(iw) - projection) * u[i] * std::conj(u[j]);
            }
            const auto det = eps(0, 0) * eps(1, 1) - eps(0, 1) * eps(1, 0);
            Matz inverse({{eps(1, 1) / det - 1.0, -eps(0, 1) / det},
                          {-eps(1, 0) / det, eps(0, 0) / det - 1.0}},
                         MAJOR::COL);
            auto &wc = expected[freq][q];
            wc = Matz(2, 2, MAJOR::COL);
            for (int i = 0; i != 2; ++i)
                for (int j = 0; j != 2; ++j)
                    for (int k = 0; k != 2; ++k)
                        for (int l = 0; l != 2; ++l) wc(i, j) += t(i, k) * inverse(k, l) * t(l, j);
        }
    }
    // The shared solver collects atom blocks additively from their owners.
    if (blacs_h.myid != 0)
    {
        bare_blocks.clear();
        cut_blocks.clear();
        response_blocks.clear();
    }
    const auto parallel =
        compute_Wc_freq_q(chi0, bare_blocks, shared_coulomb ? bare_blocks : cut_blocks, 0.0,
                          !head.empty(), dielectric_option, head, nullptr, blacs_h, desc_aux, false, ".",
                          gpu, "scalapack", linear_algorithm);
    assert(parallel.real_q.empty() == !expect_real_gamma);
    assert(parallel.complex_q.empty() == expect_real_gamma);
    double local_error = 0.0;
    const auto compare =
        [&](const std::complex<double> actual, const std::complex<double> reference)
    {
        if (!std::isfinite(actual.real()) || !std::isfinite(actual.imag()) ||
            !std::isfinite(reference.real()) || !std::isfinite(reference.imag()))
            local_error = std::numeric_limits<double>::infinity();
        else
            local_error = std::max(local_error, std::abs(actual - reference));
    };
    for (const auto &[freq, q_wc] : expected)
        for (const auto &entry : q_wc)
        {
            const auto &q = entry.first;
            const auto &reference = entry.second;
            const auto check_tile = [&](const auto &tile) {
                assert(tile.major() == MAJOR::COL);
                for (int i = 0; i != desc_aux.m_loc(); ++i)
                    for (int j = 0; j != desc_aux.n_loc(); ++j)
                    {
                        const std::complex<double> value = tile(i, j);
                        if (expect_real_gamma)
                            assert(value.imag() == 0.0);
                        compare(value, reference(desc_aux.indx_l2g_r(i), desc_aux.indx_l2g_c(j)));
                    }
            };
            if (expect_real_gamma)
                check_tile(parallel.real_q.at(freq).at(q));
            else
                check_tile(parallel.complex_q.at(freq).at(q));
        }
    double max_error = 0.0;
    MPI_Allreduce(&local_error, &max_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (blacs_h.myid == 0)
        std::cout << "Wc analytic layout control (" << linear_algorithm << ", nk=" << nk
                  << ", nspinor=" << nspinor << ", nq=" << chi0.active_qpoints().size() << ", head_only=" << !head.empty()
                  << "): max_error=" << max_error << std::endl;
    assert(max_error < 1e-12);
}

void test_wc_small_gamma_mesh_contract(const BlacsCtxtHandler &blacs_h, const std::string &linear_algorithm)
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    pbc.set_kgrids_kvec(1, 1, 1, {0.0, 0.0, 0.0});
    AtomicBasis wfc_basis({2}), aux_basis(std::vector<std::size_t>{1, 1});
    TFGrids grids(1);
    grids.generate_evenspaced_tf(0.1, 0.1, 0.25, 0.1);
    ArrayDesc desc_wfc(blacs_h), desc_aux(blacs_h);
    desc_wfc.init(2, 2, 1, 1, 0, 0);
    desc_aux.init(2, 2, 1, 1, 0, 0);
    const SymmetryContext context;
    const auto q = pbc.klist.front();
    const double freq = grids.get_freq_nodes().front();
    const std::array<std::complex<double>, 2> phase{{{1.0, 0.0}, {0.0, -1.0}}};
    const Matz base_response({{{-1.0e-12, 0.0}, {0.5e-12, 0.0}},
                              {{0.5e-12, 0.0}, {-1.0e-12, 0.0}}},
                             MAJOR::COL);

    const auto analytic_wc = [&](const Matz &response) {
        Matz eps(2, 2, MAJOR::COL);
        for (int i = 0; i != 2; ++i)
            for (int j = 0; j != 2; ++j)
                eps(i, j) = (i == j ? 1.0 : 0.0) - 1.0e6 * response(i, j);
        const auto det = eps(0, 0) * eps(1, 1) - eps(0, 1) * eps(1, 0);
        Matz wc({{eps(1, 1) / det - 1.0, -eps(0, 1) / det},
                 {-eps(1, 0) / det, eps(0, 0) / det - 1.0}},
                MAJOR::COL);
        wc *= 1.0e6;
        return wc;
    };

    const auto run_case = [&](const Matz &response, bool expect_real) {
        PeriodicBoundaryData case_pbc;
        case_pbc.set_latvec({1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
        const int nk = expect_real ? 1 : 3;
        case_pbc.set_kgrids_kvec(nk, 1, 1, expect_real ? std::vector<double>{0.0, 0.0, 0.0}
            : std::vector<double>{2.0 * PI / 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0 * PI / 3.0, 0.0, 0.0});
        case_pbc.klist_coul = {q};
        MeanField mf(1, nk, 2, 2);
        for (int ik = 0; ik != nk; ++ik)
        {
            mf.get_eigenvals()[0](ik, 0) = -1.0;
            mf.get_eigenvals()[0](ik, 1) = 1.0;
        }
        KPointBlacsParallelContext kctx(KPointBlacsProcessShape(1, blacs_h.nprocs), MPI_COMM_WORLD, nk);
        Chi0 chi0(mf, wfc_basis, aux_basis, case_pbc, context, grids, kctx, desc_wfc, false, false);
        using ResponseMap =
            std::map<double, std::map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>>;
        auto &response_blocks = const_cast<ResponseMap &>(chi0.get_chi0_q());
        atpair_k_cplx_mat_t bare_blocks, cut_blocks;
        if (blacs_h.myid == 0)
        {
            for (int i = 0; i != 2; ++i)
                for (int j = i; j != 2; ++j)
                {
                    const std::complex<double> v = i == j ? 1.0e6 : 0.0;
                    bare_blocks[i][j][q] = std::make_shared<ComplexMatrix>(1, 1);
                    cut_blocks[i][j][q] = std::make_shared<ComplexMatrix>(1, 1);
                    (*bare_blocks[i][j][q])(0, 0) = v;
                    (*cut_blocks[i][j][q])(0, 0) = v;
                    auto &block = response_blocks[freq][q][i][j];
                    block.create(1, 1);
                    block(0, 0) = response(i, j);
                }
        }
        const auto result = compute_Wc_freq_q(chi0, bare_blocks, cut_blocks, 0.0, false, 0, {},
                                              nullptr, blacs_h, desc_aux, false, ".", false,
                                              "scalapack", linear_algorithm);
        assert(result.real_q.empty() == !expect_real);
        assert(result.complex_q.empty() == expect_real);
        return result;
    };

    // Control 1: real small response takes real FP64 and matches analytic inversion.
    Matz real_input(base_response);
    // The single-Gamma real-basis contract discards roundoff in complex storage.
    real_input(0, 1) += std::complex<double>(0.0, 5.0e-25);
    real_input(1, 0) += std::complex<double>(0.0, -5.0e-25);
    const auto real_ref = analytic_wc(base_response);
    const auto real_res = run_case(real_input, true);

    // Control 2: q=Gamma on a multi-k mesh stays complex, including a rephased
    // auxiliary representation U = diag(1, -i), and gives U Wc U^dag.
    Matz rephased_input(2, 2, MAJOR::COL);
    for (int i = 0; i != 2; ++i)
        for (int j = 0; j != 2; ++j)
            rephased_input(i, j) = phase[i] * base_response(i, j) * std::conj(phase[j]);
    const auto complex_ref = analytic_wc(rephased_input);
    const auto complex_res = run_case(rephased_input, false);

    double local_errors[2]{};
    const auto update_error = [](double &bucket, std::complex<double> actual, std::complex<double> ref) {
        if (!std::isfinite(actual.real()) || !std::isfinite(actual.imag()) ||
            !std::isfinite(ref.real()) || !std::isfinite(ref.imag()))
            bucket = std::numeric_limits<double>::infinity();
        else
            bucket = std::max(bucket, std::abs(actual - ref));
    };
    const auto &real_tile = real_res.real_q.at(freq).at(q);
    const auto &complex_tile = complex_res.complex_q.at(freq).at(q);
    for (int i = 0; i != desc_aux.m_loc(); ++i)
        for (int j = 0; j != desc_aux.n_loc(); ++j)
        {
            const int gi = desc_aux.indx_l2g_r(i);
            const int gj = desc_aux.indx_l2g_c(j);
            double &bucket = local_errors[gi == gj ? 0 : 1];
            update_error(bucket, real_tile(i, j), real_ref(gi, gj));
            update_error(bucket, complex_tile(i, j), complex_ref(gi, gj));
            const auto rotated_ref = phase[gi] * real_ref(gi, gj) * std::conj(phase[gj]);
            const auto rotated_computed =
                phase[gi] * std::complex<double>(real_tile(i, j)) * std::conj(phase[gj]);
            update_error(bucket, complex_tile(i, j), rotated_ref);
            update_error(bucket, complex_tile(i, j), rotated_computed);
        }
    double max_errors[2]{};
    MPI_Allreduce(local_errors, max_errors, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (blacs_h.myid == 0)
        std::cout << "Wc small Gamma mesh contract (" << linear_algorithm
                  << "): diag_error=" << max_errors[0]
                  << ", offdiag_error=" << max_errors[1] << std::endl;
    // Subtracting I from eps^-1 before scaling by V = 1e6 leaves O(1e-10) diagonal
    // rounding error, whereas off-diagonal entries avoid identity cancellation.
    assert(max_errors[0] < 1e-9);
    assert(max_errors[1] < 1e-12);
}

double rectangular_gamma_volume_ratio()
{
    // The fixture's 2x1x1 mesh in a unit reciprocal cube has Gamma box
    // half-widths (1/4, 1/2, 1/2) and volume 1/2. Finite angular quadrature
    // does not give exactly 1 even at zero response; retain that independent
    // head residual rather than changing the production quadrature.
    const auto grid = lebedev_laikov::grid(5810);
    double volume = 0.0;
    for (std::size_t i = 0; i != grid.weights.size(); ++i)
    {
        const double inverse_radius = std::max(
            {4.0 * std::abs(grid.x[i]), 2.0 * std::abs(grid.y[i]), 2.0 * std::abs(grid.z[i])});
        volume +=
            4.0 * PI * grid.weights[i] / (3.0 * inverse_radius * inverse_radius * inverse_radius);
    }
    return volume / 0.5;
}

void verify_gamma_wc_retained_identity(const BlacsCtxtHandler &blacs_h, const bool rank_deficient,
                                       const bool zero_response, const int dielectric_option,
                                       const int block_size = 1,
                                       const bool ordinary_screening = false, const bool gpu = false,
                                       const bool mixed_shell_head = false, const int n = 4,
                                       const bool gamma_only = false,
                                       const std::string &linear_algorithm = "scalapack")
{
    if (mixed_shell_head &&
        (dielectric_option != 53 || !rank_deficient || !zero_response || ordinary_screening))
        throw std::invalid_argument("mixed-shell head oracle requires filtered option53 and zero response");
    const int retained = rank_deficient ? n - 1 : n;
    std::vector<double> eigenvalues{4.0, 2.0, 1.0, 0.5};
    eigenvalues.resize(n);
    if (rank_deficient) eigenvalues.back() = -0.2;
    Matz eigenvectors({{{0.5, 0.0}, {0.5, 0.0}, {0.5, 0.0}, {0.5, 0.0}},
                             {{0.5, 0.0}, {-0.5, 0.0}, {0.5, 0.0}, {-0.5, 0.0}},
                             {{0.5, 0.0}, {0.5, 0.0}, {-0.5, 0.0}, {-0.5, 0.0}},
                             {{0.5, 0.0}, {-0.5, 0.0}, {-0.5, 0.0}, {0.5, 0.0}}},
                            MAJOR::COL);
    if (n < 4)
    {
        eigenvectors.resize(n, n);
        eigenvectors.zero_out();
        for (int i = 0; i != n; ++i) eigenvectors(i, i) = 1.0;
    }
    Matz diagonal(n, n, MAJOR::COL), sqrt_diagonal(n, n, MAJOR::COL);
    Matz cut_root_channels(n, n, MAJOR::COL), response_channels(n, n, MAJOR::COL);
    const double cut_diagonal[]{1.2, 1.1, 1.4, 0.9};
    for (int i = 0; i != n; ++i)
    {
        diagonal(i, i) = eigenvalues[i];
        sqrt_diagonal(i, i) = std::sqrt(std::max(0.0, eigenvalues[i]));
        cut_root_channels(i, i) = cut_diagonal[i];
    }
    // The positive cut root couples retained and discarded bare-Coulomb
    // channels. Projecting the cut interaction too would fail this control.
    if (n == 4)
    {
        cut_root_channels(1, 3) = cut_root_channels(3, 1) = 0.21;
        cut_root_channels(2, 3) = cut_root_channels(3, 2) = -0.13;
    }
    if (!zero_response)
    {
        if (n > 1) response_channels(1, 1) = -0.07;
        if (n == 4)
        {
            response_channels(2, 2) = -0.09;
            response_channels(3, 3) = -0.11;
            const bool real_head_only = dielectric_option == 5;
            response_channels(1, 2) = {0.012, real_head_only ? 0.0 : 0.009};
            response_channels(2, 1) = std::conj(response_channels(1, 2));
            response_channels(2, 3) = {0.006, real_head_only ? 0.0 : -0.005};
            response_channels(3, 2) = std::conj(response_channels(2, 3));
        }
    }
    const auto adjoint = transpose(eigenvectors, true);
    const auto bare = eigenvectors * diagonal * adjoint;
    const auto cut_root = eigenvectors * cut_root_channels * adjoint;
    const auto cut = cut_root * cut_root;
    const auto response = eigenvectors * response_channels * adjoint;
    if (mixed_shell_head)
    {
        // One s orbital followed by a p shell selects the embedded head e0.
        // The known discarded eigenvector has |U_f^H e0|^2=1/4, so this
        // fixture detects either missing product in the GPU head deflation.
        const double filtered_overlap2 = std::norm(adjoint(retained, 0));
        double sp_coupling2 = 0.0, cut_filtered_norm2 = 0.0;
        for (int i = 0; i != n; ++i)
        {
            if (i != 0) sp_coupling2 += std::norm(bare(i, 0));
            std::complex<double> value = 0.0;
            for (int j = 0; j != n; ++j)
                value += cut_root(i, j) * eigenvectors(j, retained);
            cut_filtered_norm2 += std::norm(value);
        }
        if (std::abs(filtered_overlap2 - 0.25) > 1e-14 ||
            sp_coupling2 <= 0.1 || cut_filtered_norm2 <= 0.1)
            throw std::runtime_error("mixed-shell fixture lost its noncommuting filtered-head control");
        if (blacs_h.myid == 0)
            std::cout << "Option53 mixed-shell control: filtered_overlap2=" << filtered_overlap2
                      << " sp_coupling2=" << sp_coupling2
                      << " cut_filtered_norm2=" << cut_filtered_norm2 << std::endl;
    }
    auto dielectric_channels = sqrt_diagonal * response_channels * sqrt_diagonal;
    dielectric_channels *= -1.0;
    for (int i = 0; i != n; ++i) dielectric_channels(i, i) += 1.0;
    const auto inverse = serial_inverse(dielectric_channels);

    PeriodicBoundaryData pbc;
    pbc.set_latvec({1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    if (gamma_only)
        pbc.set_kgrids_kvec(1, 1, 1, {0.0, 0.0, 0.0});
    else
        pbc.set_kgrids_kvec(2, 1, 1, {0.0, 0.0, 0.0, PI, 0.0, 0.0});
    AtomicBasis wfc_basis({2}), aux_basis({static_cast<std::size_t>(n)});
    // With every auxiliary s-like, option53's s-block is the full Coulomb
    // matrix. Its unique leading head is the same first eigenchannel as the
    // option3 oracle below. The separate mixed-shell zero-response control
    // instead selects e0 and requires a nonzero filtered-head projection.
    if (dielectric_option == 53)
        aux_basis.set_l_shells(mixed_shell_head ? std::vector<std::vector<int>>{{0, 1}}
                                             : std::vector<std::vector<int>>{{0, 0, 0, 0}});
    if (dielectric_option == 5)
        aux_basis.set_l_shells({{0, 1}});
    const int nk = as_int(pbc.klist.size());
    MeanField mf(1, nk, 2, 2);
    for (int ik = 0; ik != nk; ++ik)
    {
        mf.get_eigenvals()[0](ik, 0) = -1.0;
        mf.get_eigenvals()[0](ik, 1) = 1.0;
    }
    TFGrids grids(ordinary_screening ? 3 : 1);
    grids.generate_evenspaced_tf(0.1, 0.1, 0.25, 0.1);
    KPointBlacsParallelContext kctx(KPointBlacsProcessShape(1, blacs_h.nprocs), MPI_COMM_WORLD, nk);
    ArrayDesc desc_wfc(blacs_h), desc_aux(blacs_h);
    desc_wfc.init(2, 2, 1, 1, 0, 0);
    desc_aux.init(n, n, block_size, block_size, 0, 0);
    const SymmetryContext context;
    Chi0 chi0(mf, wfc_basis, aux_basis, pbc, context, grids, kctx, desc_wfc, false, false);
    atpair_k_cplx_mat_t bare_blocks, cut_blocks;
    using ResponseMap =
        std::map<double, std::map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>>;
    // Inject fixed numerical response data in this non-const fixture so the
    // complete production Wc path is exercised without coupling this test to
    // Green-function contraction or a new production input API.
    auto &response_blocks = const_cast<ResponseMap &>(chi0.get_chi0_q());
    if (blacs_h.myid == 0)
    {
        for (const auto &q : pbc.klist)
        {
            auto &v = bare_blocks[0][0][q];
            auto &vc = cut_blocks[0][0][q];
            v = std::make_shared<ComplexMatrix>(n, n);
            vc = std::make_shared<ComplexMatrix>(n, n);
            for (int i = 0; i != n; ++i)
                for (int j = 0; j != n; ++j)
                {
                    (*v)(i, j) = bare(i, j);
                    (*vc)(i, j) = cut(i, j);
                }
            for (const auto freq : grids.get_freq_nodes())
            {
                auto &chi = response_blocks[freq][q][0][0];
                chi.create(n, n);
                const double scale = 1.0 + 0.25 * grids.get_freq_index(freq);
                for (int i = 0; i != n; ++i)
                    for (int j = 0; j != n; ++j) chi(i, j) = scale * response(i, j);
            }
        }
    }
    velocity_matrix_t velocity;
    initialize_velocity_matrix(velocity, 1, nk, 2);
    diele_func headwing(mf, velocity, pbc.kfrac_list, wfc_basis, aux_basis, grids.get_freq_nodes(),
                        2, 2, 1, n, pbc, global::mpi_comm_global_h, blacs_h);
    headwing.init(0.0, bare_blocks);
    headwing.cal_head();
    headwing.init_wing(0.0, bare_blocks);
    headwing.set_0_wing();
    const auto actual =
        compute_Wc_freq_q(chi0, bare_blocks, cut_blocks, 0.0, !ordinary_screening, dielectric_option,
                                ordinary_screening ? std::vector<double>{} : std::vector<double>{1.0},
                                ordinary_screening ? nullptr : &headwing, blacs_h,
                                desc_aux, false, ".", gpu, "scalapack",
                                ordinary_screening ? "ddla" : linear_algorithm);
    if (gamma_only)
    {
        assert(actual.complex_q.empty());
        assert(actual.real_q.size() == grids.get_freq_nodes().size());
        for (const auto freq : grids.get_freq_nodes())
            assert(actual.real_q.at(freq).count(pbc.klist.front()) == 1);
    }

    for (std::size_t iq = 0; iq != pbc.klist.size(); ++iq)
    for (const auto freq : grids.get_freq_nodes())
    {
        auto expected_channels = inverse.copy();
        if (grids.get_freq_index(freq) != 0)
        {
            auto frequency_dielectric = sqrt_diagonal * response_channels * sqrt_diagonal;
            frequency_dielectric *= -(1.0 + 0.25 * grids.get_freq_index(freq));
            for (int i = 0; i != n; ++i) frequency_dielectric(i, i) += 1.0;
            expected_channels = serial_inverse(frequency_dielectric);
        }
        if (dielectric_option == 5 && iq == 0)
        {
            // One s auxiliary selects e0 in ABF space. In the known Coulomb
            // eigenbasis this direction overlaps all four channels.
            auto eps = dielectric_channels.copy();
            std::complex<double> projection{};
            for (int i = 0; i != n; ++i)
                for (int j = 0; j != n; ++j)
                    projection += adjoint(i, 0) * eps(i, j) * eigenvectors(0, j);
            for (int i = 0; i != n; ++i)
                for (int j = 0; j != n; ++j)
                    eps(i, j) += (1.0 - projection) * adjoint(i, 0) * eigenvectors(0, j);
            expected_channels = serial_inverse(eps);
        }
        if (mixed_shell_head && iq == 0)
        {
            // chi=0 gives E=I; zero velocity/wing gives H=I and Z=A=0.
            // For h=P_ret e0/||P_ret e0|| and F=U_f U_f^H, the rewrite
            // returns I-hh^H-F+a0*hh^H. Caller cleanup adds F-I, leaving
            // (a0-1)hh^H before the two Sc products. Compute h from the
            // fixture's known eigenbasis, never from production eigenvectors.
            expected_channels.zero_out();
            double retained_norm2 = 0.0;
            for (int i = 0; i != retained; ++i)
                retained_norm2 += std::norm(adjoint(i, 0));
            const double coefficient = (rectangular_gamma_volume_ratio() - 1.0) / retained_norm2;
            for (int i = 0; i != retained; ++i)
                for (int j = 0; j != retained; ++j)
                    expected_channels(i, j) = coefficient * adjoint(i, 0) * std::conj(adjoint(j, 0));
        }
        else if (!ordinary_screening && iq == 0 && (dielectric_option == 3 || dielectric_option == 53))
        {
            expected_channels(0, 0) = rectangular_gamma_volume_ratio();
            for (int i = 0; i != n; ++i)
                for (int j = 0; j != n; ++j)
                    if (i >= retained || j >= retained) expected_channels(i, j) = 0.0;
            for (int i = 0; i != retained; ++i) expected_channels(i, i) -= 1.0;
        }
        else
            for (int i = 0; i != n; ++i) expected_channels(i, i) -= 1.0;
        const auto expected = cut_root * eigenvectors * expected_channels * adjoint * cut_root;
        const auto &q = pbc.klist[iq];
        double local_error = 0.0;
        for (int i = 0; i != desc_aux.m_loc(); ++i)
            for (int j = 0; j != desc_aux.n_loc(); ++j)
            {
                const auto actual_value = actual.real_q.empty()
                    ? actual.complex_q.at(freq).at(q)(i, j)
                    : std::complex<double>(actual.real_q.at(freq).at(q)(i, j));
                const auto expected_value = expected(desc_aux.indx_l2g_r(i),
                                                     desc_aux.indx_l2g_c(j));
                const double error = std::abs(actual_value - expected_value);
                // Reduce a failure on any rank before asserting, including non-finite data.
                if (!std::isfinite(actual_value.real()) || !std::isfinite(actual_value.imag()) ||
                    !std::isfinite(expected_value.real()) ||
                    !std::isfinite(expected_value.imag()) || !std::isfinite(error))
                    local_error = std::numeric_limits<double>::infinity();
                else
                    local_error = std::max(local_error, error);
            }
        double max_error = 0.0;
        MPI_Allreduce(&local_error, &max_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if (blacs_h.myid == 0)
            std::cout << "Gamma Wc dense control: rank=" << retained
                      << " zero_response=" << zero_response << " option=" << dielectric_option
                      << " block_size=" << block_size
                      << " gpu=" << gpu << " ordinary_screening=" << ordinary_screening
                      << " mixed_shell_head=" << mixed_shell_head
                      << " gamma_only=" << gamma_only
                      << " linear_algorithm=" << (ordinary_screening ? "ddla" : linear_algorithm)
                      << " iq=" << iq << " ifreq=" << grids.get_freq_index(freq)
                      << " max_error=" << max_error << std::endl;
        assert(max_error < 1e-10);
    }
}

void test_direct_wc_parity(const BlacsCtxtHandler &blacs_h, bool gpu)
{
#ifdef LIBRPA_USE_LIBRI
    struct DevOptsGuard
    {
        bool prev_use;
        std::string prev_solver;
        DevOptsGuard()
            : prev_use(global::dev_opts.use_direct_wc),
              prev_solver(global::dev_opts.wc_direct_solver) {}
        ~DevOptsGuard()
        {
            global::dev_opts.use_direct_wc = prev_use;
            global::dev_opts.wc_direct_solver = prev_solver;
        }
    };

    const int n = 4;
    Matz eigenvectors(n, n, MAJOR::COL);
    const double c1 = 0.6, s1 = 0.8, c2 = 0.8, s2 = -0.6;
    Matz u1(n, n, MAJOR::COL), u2(n, n, MAJOR::COL);
    for (int i = 0; i < n; ++i) u1(i, i) = u2(i, i) = 1.0;
    u1(0, 0) = c1; u1(0, 1) = -s1; u1(1, 0) = s1; u1(1, 1) = c1;
    u1(2, 2) = c2; u1(2, 3) = -s2; u1(3, 2) = s2; u1(3, 3) = c2;
    u2(1, 1) = c1; u2(1, 2) = -s1; u2(2, 1) = s1; u2(2, 2) = c1;
    u2(0, 0) = c2; u2(0, 3) = -s2; u2(3, 0) = s2; u2(3, 3) = c2;
    eigenvectors = u1 * u2;
    const auto adjoint = transpose(eigenvectors, true);

    using ResponseMap =
        std::map<double, std::map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>>;

    auto make_coulomb = [&](const std::array<double, 4> &evals) {
        Matz diag(n, n, MAJOR::COL);
        for (int i = 0; i < n; ++i) diag(i, i) = evals[i];
        return eigenvectors * diag * adjoint;
    };

    auto check_against_reference = [&](const WcFreqQResult &ref, const WcFreqQResult &got,
                                       const ArrayDesc &desc_aux, bool is_real, double tol, const char *label) {
        double local_err = 0.0;
        assert(got.real_q.empty() == ref.real_q.empty());
        assert(got.complex_q.empty() == ref.complex_q.empty());
        if (is_real)
        {
            for (const auto &[freq, qmap] : ref.real_q)
                for (const auto &[q, rmat] : qmap)
                {
                    const auto &gmat = got.real_q.at(freq).at(q);
                    for (int i = 0; i < desc_aux.m_loc(); ++i)
                        for (int j = 0; j < desc_aux.n_loc(); ++j)
                        {
                            const double d = std::abs(gmat(i, j) - rmat(i, j));
                            local_err = std::isfinite(d) ? std::max(local_err, d) : std::numeric_limits<double>::infinity();
                        }
                }
        }
        else
        {
            for (const auto &[freq, qmap] : ref.complex_q)
                for (const auto &[q, rmat] : qmap)
                {
                    const auto &gmat = got.complex_q.at(freq).at(q);
                    for (int i = 0; i < desc_aux.m_loc(); ++i)
                        for (int j = 0; j < desc_aux.n_loc(); ++j)
                        {
                            const double d = std::abs(gmat(i, j) - rmat(i, j));
                            local_err = std::isfinite(d) ? std::max(local_err, d) : std::numeric_limits<double>::infinity();
                        }
                }
        }
        double max_err = 0.0;
        MPI_Allreduce(&local_err, &max_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if (blacs_h.myid == 0)
            std::cout << "Direct Wc parity [" << label << " gpu=" << gpu << "]: max_err=" << max_err << std::endl;
        if (!(max_err < tol))
            throw std::runtime_error(std::string("Direct Wc parity mismatch in ") + label +
                                     ": max_err=" + std::to_string(max_err));
    };

    const std::string base_alg = gpu ? "ddla" : "scalapack";
    std::vector<std::pair<std::string, std::string>> lu_variants = {{"lu", base_alg}};
#ifdef LIBRPA_USE_DDLA
    lu_variants.push_back({"bpiv", "ddla"});
    lu_variants.push_back({"nopiv", "ddla"});
#endif

    // Case 1 & 2: Single-Gamma real FP64 with exact zero eigenvalue {5.0, 1.8, 0.7, 0.0}
    // (both without head and with negative head + zero chi0 frequency).
    // The negative last eigenvalue checks that the direct solve drops this mode like sqrt(V).
    for (const double last_mode : {0.0, -0.4})
    for (const bool with_head : {false, true})
    {
        PeriodicBoundaryData pbc;
        pbc.set_latvec({4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 12.0});
        pbc.set_kgrids_kvec(1, 1, 1, {0.0, 0.0, 0.0});
        AtomicBasis wfc_basis({2}), aux_basis({static_cast<std::size_t>(n)});
        MeanField mf(1, 1, 2, 2);
        mf.get_eigenvals()[0](0, 0) = -1.0;
        mf.get_eigenvals()[0](0, 1) = 1.0;
        TFGrids grids(3);
        grids.generate_evenspaced_tf(0.1, 0.1, 0.25, 0.1);
        KPointBlacsParallelContext kctx(KPointBlacsProcessShape(1, blacs_h.nprocs), MPI_COMM_WORLD, 1);
        ArrayDesc desc_wfc(blacs_h), desc_aux(blacs_h);
        desc_wfc.init(2, 2, 1, 1, 0, 0);
        desc_aux.init(n, n, 2, 2, 0, 0);
        const SymmetryContext symmetry;
        const auto bare = make_coulomb({5.0, 1.8, 0.7, last_mode});
        Matz chi_ch(n, n, MAJOR::COL);
        chi_ch(0, 0) = -0.22; chi_ch(1, 1) = -0.15; chi_ch(2, 2) = -0.09; chi_ch(3, 3) = -0.06;
        chi_ch(0, 3) = chi_ch(3, 0) = 0.03;
        chi_ch(1, 2) = chi_ch(2, 1) = -0.02;
        const auto chi_abf = eigenvectors * chi_ch * adjoint;

        atpair_k_cplx_mat_t bare_blocks;
        ResponseMap template_chi0;
        const auto q = pbc.klist.front();
        if (blacs_h.myid == 0)
        {
            bare_blocks[0][0][q] = std::make_shared<ComplexMatrix>(n, n);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) (*bare_blocks[0][0][q])(i, j) = bare(i, j);
            const auto freqs = grids.get_freq_nodes();
            for (std::size_t iw = 0; iw < freqs.size(); ++iw)
            {
                auto &m = template_chi0[freqs[iw]][q][0][0];
                m.create(n, n);
                const double s = iw == 2 ? 0.0 : 1.0 / (iw + 1);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j) m(i, j) = s * chi_abf(i, j);
            }
        }
        const std::vector<double> head_vals = with_head ? std::vector<double>{1.25, -0.5, 1.1} : std::vector<double>{};
        auto run_real = [&](bool direct_wc, const std::string &solver, const std::string &alg) {
            DevOptsGuard guard;
            global::dev_opts.use_direct_wc = direct_wc;
            global::dev_opts.wc_direct_solver = solver;
            Chi0 chi0(mf, wfc_basis, aux_basis, pbc, symmetry, grids, kctx, desc_wfc, false, false);
            auto copy = template_chi0;
            chi0.swap_chi0_q(copy);
            return compute_Wc_freq_q(chi0, bare_blocks, bare_blocks, 0.0, with_head, 0, head_vals,
                                     nullptr, blacs_h, desc_aux, false, ".", gpu, "scalapack", alg);
        };
        const auto ref = run_real(false, "bpiv", base_alg);
        for (const auto &[solver, alg] : lu_variants)
        {
            const auto got = run_real(true, solver, alg);
            check_against_reference(ref, got, desc_aux, true, 1e-11,
                (std::string(with_head ? "real_head_" : "real_nohead_") + solver).c_str());
        }
    }

    // Case 3 & 4: Multi-k Complex (Gamma + q=(PI/4,0,0), 3D option=3 full head/wing vs option=0 head-only)
    // with non-zero head & wing AND exact zero Coulomb mode + Cholesky_v check on SPD V.
    for (const bool test_3d_headwing : {true, false})
    {
        for (const bool cholesky_spd : {false, true})
        {
            if (test_3d_headwing && cholesky_spd) continue;
            PeriodicBoundaryData pbc;
            pbc.set_latvec({4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 6.0});
            pbc.set_kgrids_kvec(2, 1, 1, {0.0, 0.0, 0.0, PI / 4.0, 0.0, 0.0});
            pbc.set_kq_mapping({0, 1});
            AtomicBasis wfc_basis({2}), aux_basis({static_cast<std::size_t>(n)});
            MeanField mf(1, 2, 2, 2);
            for (int k = 0; k < 2; ++k)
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
            TFGrids grids(2);
            grids.generate_evenspaced_tf(0.2, 0.2, 0.4, 0.2);
            const auto freqs = grids.get_freq_nodes();
            velocity_matrix_t velocity;
            initialize_velocity_matrix(velocity, 1, 2, 2);
            for (int k = 0; k < 2; ++k)
                for (int a = 0; a < 3; ++a)
                    velocity[0][k][a](0, 1) = velocity[0][k][a](1, 0) = 0.18 + 0.07 * a;

            const auto bare = make_coulomb(cholesky_spd ? std::array<double, 4>{5.0, 1.8, 0.7, 0.4}
                                                        : std::array<double, 4>{5.0, 1.8, 0.7, test_3d_headwing ? -0.4 : 0.0});
            atpair_k_cplx_mat_t bare_blocks;
            ResponseMap template_chi0;
            for (std::size_t iq = 0; iq < pbc.klist_coul.size(); ++iq)
            {
                const auto &q = pbc.klist_coul[iq];
                if (blacs_h.myid != 0) continue;
                bare_blocks[0][0][q] = std::make_shared<ComplexMatrix>(n, n);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j) (*bare_blocks[0][0][q])(i, j) = bare(i, j);
                const double phase = iq == 0 ? 0.0 : 0.02;
                Matz chi_ch(n, n, MAJOR::COL);
                chi_ch(0, 0) = -0.20; chi_ch(1, 1) = -0.14; chi_ch(2, 2) = -0.09; chi_ch(3, 3) = -0.05;
                chi_ch(0, 2) = {0.02, phase}; chi_ch(2, 0) = {0.02, -phase};
                chi_ch(1, 3) = {-0.015, -0.5 * phase}; chi_ch(3, 1) = {-0.015, 0.5 * phase};
                const auto chi_abf = eigenvectors * chi_ch * adjoint;
                for (std::size_t iw = 0; iw < freqs.size(); ++iw)
                {
                    auto &m = template_chi0[freqs[iw]][q][0][0];
                    m.create(n, n);
                    const double s = 1.0 / (iw + 1);
                    for (int i = 0; i < n; ++i)
                        for (int j = 0; j < n; ++j) m(i, j) = s * chi_abf(i, j);
                }
            }
            Cs_LRI coefficients;
            coefficients.use_libri = true;
            if (blacs_h.myid == 0)
            {
                RI::Tensor<double> tensor({static_cast<std::size_t>(n), 2UL, 2UL});
                const double transition[4] = {0.22, -0.13, 0.19, 0.11};
                for (int mu = 0; mu < n; ++mu)
                    for (int lam = 0; lam < n; ++lam)
                    {
                        const double val = eigenvectors(mu, lam).real() * transition[lam];
                        tensor(mu, 0, 1) += val;
                        tensor(mu, 1, 0) += val;
                    }
                coefficients.data_libri[0][{0, {0, 0, 0}}] = tensor;
            }
            ArrayDesc desc_wfc(blacs_h), desc_aux(blacs_h);
            desc_wfc.init(2, 2, 1, 1, 0, 0);
            desc_aux.init(n, n, 1, 1, 0, 0);
            KPointBlacsParallelContext kctx(KPointBlacsProcessShape(1, blacs_h.nprocs), MPI_COMM_WORLD, 2);
            const SymmetryContext symmetry;
            diele_func headwing(mf, velocity, pbc.kfrac_list, wfc_basis, aux_basis, freqs,
                                2, 2, 1, n, pbc, global::mpi_comm_global_h, blacs_h);
            headwing.use_2d_dielectric = false;
            headwing.init(0.0, bare_blocks);
            headwing.cal_head();
            headwing.cal_wing(coefficients, 0.0, bare_blocks);
            const auto &hv = headwing.get_head_vec();
            const std::vector<double> epsmac = test_3d_headwing
                ? std::vector<double>(hv.begin(), hv.end())
                : std::vector<double>{1.25, -0.5};
            const int opt = test_3d_headwing ? 3 : 0;
            const bool rep_w_head = true;

            auto run_complex = [&](bool direct_wc, const std::string &solver, const std::string &alg) {
                DevOptsGuard guard;
                global::dev_opts.use_direct_wc = direct_wc;
                global::dev_opts.wc_direct_solver = solver;
                Chi0 chi0(mf, wfc_basis, aux_basis, pbc, symmetry, grids, kctx, desc_wfc, false, false);
                auto copy = template_chi0;
                chi0.swap_chi0_q(copy);
                return compute_Wc_freq_q(chi0, bare_blocks, bare_blocks, 0.0, rep_w_head, opt,
                                         epsmac, test_3d_headwing ? &headwing : nullptr,
                                         blacs_h, desc_aux, false, ".", gpu, "scalapack", alg);
            };
            const auto ref = run_complex(false, "bpiv", base_alg);
            auto variants = lu_variants;
            if (cholesky_spd) variants.push_back({"cholesky_v", base_alg});
            for (const auto &[solver, alg] : variants)
            {
                const auto got = run_complex(true, solver, alg);
                check_against_reference(ref, got, desc_aux, false, 1e-10,
                    (std::string(test_3d_headwing ? "3d_hw_" : (cholesky_spd ? "spd_" : "zmode_")) + solver).c_str());
            }
        }
    }

    // Case 5: Single-Gamma real FP64 full head/wing (both 3D and strict 2D) vs complex sqrt(V) reference.
    for (const bool strict_2d : {false, true})
    {
        for (const double last_mode : {0.4, -0.4})
        {
            PeriodicBoundaryData pbc;
            pbc.set_latvec({4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 12.0});
            pbc.set_kgrids_kvec(1, 1, 1, {0.0, 0.0, 0.0});
            pbc.set_kq_mapping({0});
            AtomicBasis wfc_basis({2}), aux_basis({static_cast<std::size_t>(n)});
            MeanField mf(1, 1, 2, 2);
            mf.get_eigenvals()[0](0, 0) = -0.5;
            mf.get_eigenvals()[0](0, 1) = 0.5;
            mf.get_weight()[0](0, 0) = 1.0;
            mf.get_weight()[0](0, 1) = 0.0;
            auto &wfc = mf.get_eigenvectors()[0][0][0];
            wfc.create(2, 2);
            wfc.zero_out();
            wfc(0, 0) = wfc(1, 1) = 1.0;
            TFGrids grids(2);
            grids.generate_evenspaced_tf(0.2, 0.2, 0.4, 0.2);
            const auto freqs = grids.get_freq_nodes();
            velocity_matrix_t velocity;
            initialize_velocity_matrix(velocity, 1, 1, 2);
            for (int a = 0; a < (strict_2d ? 2 : 3); ++a)
                velocity[0][0][a](0, 1) = velocity[0][0][a](1, 0) = 0.18 + 0.07 * a;

            const auto bare = make_coulomb({5.0, 1.8, 0.7, last_mode});
            const auto q = pbc.klist_coul.front();
            atpair_k_cplx_mat_t bare_blocks;
            ResponseMap template_chi0;
            if (blacs_h.myid == 0)
            {
                bare_blocks[0][0][q] = std::make_shared<ComplexMatrix>(n, n);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j) (*bare_blocks[0][0][q])(i, j) = bare(i, j);
                Matz chi_ch(n, n, MAJOR::COL);
                chi_ch(0, 0) = -0.20; chi_ch(1, 1) = -0.14; chi_ch(2, 2) = -0.09; chi_ch(3, 3) = -0.05;
                chi_ch(0, 2) = chi_ch(2, 0) = 0.02;
                chi_ch(1, 3) = chi_ch(3, 1) = -0.015;
                const auto chi_abf = eigenvectors * chi_ch * adjoint;
                for (std::size_t iw = 0; iw < freqs.size(); ++iw)
                {
                    auto &m = template_chi0[freqs[iw]][q][0][0];
                    m.create(n, n);
                    const double s = 1.0 / (iw + 1);
                    for (int i = 0; i < n; ++i)
                        for (int j = 0; j < n; ++j) m(i, j) = s * chi_abf(i, j);
                }
            }
            Cs_LRI coefficients;
            coefficients.use_libri = true;
            if (blacs_h.myid == 0)
            {
                RI::Tensor<double> tensor({static_cast<std::size_t>(n), 2UL, 2UL});
                const double transition[4] = {0.22, -0.13, 0.19, 0.11};
                for (int mu = 0; mu < n; ++mu)
                    for (int lam = 0; lam < n; ++lam)
                    {
                        const double val = eigenvectors(mu, lam).real() * transition[lam];
                        tensor(mu, 0, 1) += val;
                        tensor(mu, 1, 0) += val;
                    }
                coefficients.data_libri[0][{0, {0, 0, 0}}] = tensor;
            }
            ArrayDesc desc_wfc(blacs_h), desc_aux(blacs_h);
            desc_wfc.init(2, 2, 1, 1, 0, 0);
            desc_aux.init(n, n, 1, 1, 0, 0);
            KPointBlacsParallelContext kctx(KPointBlacsProcessShape(1, blacs_h.nprocs), MPI_COMM_WORLD, 1);
            const SymmetryContext symmetry;
            diele_func headwing(mf, velocity, pbc.kfrac_list, wfc_basis, aux_basis, freqs,
                                2, 2, 1, n, pbc, global::mpi_comm_global_h, blacs_h);
            if (strict_2d)
                headwing.configure_strict_2d_coulomb_head(true, TWO_PI);
            else
                headwing.use_2d_dielectric = false;
            headwing.init(0.0, bare_blocks);
            headwing.cal_head();
            headwing.cal_wing(coefficients, 0.0, bare_blocks);
            const auto &hv = headwing.get_head_vec();
            const std::vector<double> epsmac(hv.begin(), hv.end());

            auto run_gamma_hw = [&](bool direct_wc, const std::string &solver, const std::string &alg) {
                DevOptsGuard guard;
                global::dev_opts.use_direct_wc = direct_wc;
                global::dev_opts.wc_direct_solver = solver;
                Chi0 chi0(mf, wfc_basis, aux_basis, pbc, symmetry, grids, kctx, desc_wfc, false, false);
                auto copy = template_chi0;
                chi0.swap_chi0_q(copy);
                diele_func hw_copy = headwing;
                return compute_Wc_freq_q(chi0, bare_blocks, bare_blocks, 0.0, true, 3,
                                         epsmac, &hw_copy, blacs_h, desc_aux, false, ".",
                                         gpu, "scalapack", alg);
            };
            const auto ref = run_gamma_hw(false, "bpiv", base_alg);
            assert(ref.real_q.empty() && !ref.complex_q.empty());
            for (const auto &[solver, alg] : lu_variants)
            {
                const auto got = run_gamma_hw(true, solver, alg);
                assert(!got.real_q.empty() && got.complex_q.empty());
                double local_err = 0.0;
                for (const auto &[freq, qmap] : ref.complex_q)
                    for (const auto &[qv, rmat] : qmap)
                    {
                        const auto &gmat = got.real_q.at(freq).at(qv);
                        for (int i = 0; i < desc_aux.m_loc(); ++i)
                            for (int j = 0; j < desc_aux.n_loc(); ++j)
                            {
                                const double d = std::abs(std::complex<double>(gmat(i, j), 0.0) - rmat(i, j));
                                local_err = std::isfinite(d) ? std::max(local_err, d) : std::numeric_limits<double>::infinity();
                            }
                    }
                double max_err = 0.0;
                MPI_Allreduce(&local_err, &max_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                const std::string label = std::string(strict_2d ? "real_gamma_2d_hw_" : "real_gamma_3d_hw_")
                    + (last_mode < 0 ? "neg_" : "spd_") + solver;
                if (blacs_h.myid == 0)
                    std::cout << "Direct Wc parity [" << label << " gpu=" << gpu << "]: max_err=" << max_err << std::endl;
                if (!(max_err < 1e-10))
                    throw std::runtime_error("Direct Wc parity mismatch in " + label +
                                             ": max_err=" + std::to_string(max_err));
            }
        }
    }
#else
    (void)blacs_h;
    (void)gpu;
#endif
}

void verify_scalar_gamma_wc(const BlacsCtxtHandler &blacs_h, bool gpu, bool filtered)
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    pbc.set_kgrids_kvec(1, 1, 1, {0.0, 0.0, 0.0});
    AtomicBasis wfc_basis({2}), aux_basis({1});
    MeanField mf(1, 1, 2, 2);
    mf.get_eigenvals()[0](0, 0) = -1.0;
    mf.get_eigenvals()[0](0, 1) = 1.0;
    TFGrids grids(3);
    grids.generate_evenspaced_tf(0.1, 0.1, 0.25, 0.1);
    KPointBlacsParallelContext kctx(KPointBlacsProcessShape(1, blacs_h.nprocs), MPI_COMM_WORLD, 1);
    ArrayDesc wfc_desc(blacs_h), aux_desc(blacs_h);
    wfc_desc.init(2, 2, 1, 1, 0, 0);
    aux_desc.init(1, 1, 1, 1, 0, 0);
    const SymmetryContext symmetry;
    Chi0 chi0(mf, wfc_basis, aux_basis, pbc, symmetry, grids, kctx, wfc_desc, false, false);
    using ResponseMap = std::map<double, std::map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>>;
    auto &responses = const_cast<ResponseMap &>(chi0.get_chi0_q());
    atpair_k_cplx_mat_t bare,cut;
    const auto q=pbc.klist.front();
    const double v=filtered ? -0.2 : 4.0;
    const auto response=[&](double freq) {
        return std::complex<double>(-0.1, 0.0)*(1.0+grids.get_freq_index(freq));
    };
    if (blacs_h.myid == 0)
    {
        bare[0][0][q]=std::make_shared<ComplexMatrix>(1,1);
        cut[0][0][q]=std::make_shared<ComplexMatrix>(1,1);
        (*bare[0][0][q])(0,0)=v;
        (*cut[0][0][q])(0,0)=9.0;
        for (const auto freq:grids.get_freq_nodes())
        {
            auto &chi=responses[freq][q][0][0];
            chi.create(1,1); chi(0,0)=response(freq);
        }
    }
    const auto result=compute_Wc_freq_q(chi0,bare,cut,0.0,false,3,{},nullptr,
        blacs_h,aux_desc,false,".",gpu,"scalapack","ddla");
    double error=0;
    for (const auto freq:grids.get_freq_nodes())
    {
        const auto expected=9.0*(1.0/(1.0-std::max(0.0,v)*response(freq))-1.0);
        assert(result.complex_q.empty());
        const auto &local=result.real_q.at(freq).at(q);
        for (size_t i=0;i<local.size();++i)
        {
            const double e=std::abs(local.ptr()[i]-expected);
            error=std::isfinite(e) ? std::max(error,e) : std::numeric_limits<double>::infinity();
        }
    }
    double maximum=0;
    MPI_Allreduce(&error,&maximum,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    assert(maximum<1e-12);
}

void test_gamma_wc_retained_identity(const BlacsCtxtHandler &blacs_h, const bool gpu = false)
{
    for (const bool rank_deficient : {true, false})
        for (const bool zero_response : {true, false})
            verify_gamma_wc_retained_identity(blacs_h, rank_deficient, zero_response, 3, 1, false, gpu);
    verify_gamma_wc_retained_identity(blacs_h, true, false, 1, 1, false, gpu);
    verify_gamma_wc_retained_identity(blacs_h, true, false, 5, 1, false, gpu);
    // Reuse the mixed s/p oracle at a single Gamma point: the s-head e0
    // differs from the leading eigenvector of the full Coulomb matrix.
    for (const bool filtered : {false, true})
    {
        verify_gamma_wc_retained_identity(blacs_h, filtered, false, 5, 1, false, gpu,
                                          false, 4, true);
#ifdef LIBRPA_USE_DDLA
        verify_gamma_wc_retained_identity(blacs_h, filtered, false, 5, 2, false, gpu,
                                          false, 4, true, "ddla");
#endif
    }
    // The filtered eigenvector starts inside a block, rather than at its edge.
    verify_gamma_wc_retained_identity(blacs_h, true, false, 3, 2, false, gpu);
    // Exercise wing scratch larger than the full matrix, including empty MPI owners.
    for (int n : {1, 2})
        verify_gamma_wc_retained_identity(blacs_h, false, false, 3, 1, false, gpu, false, n);
}

#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
void test_rectangular_gpu_headwing(const int rows, const int cols)
{
    BlacsCtxtHandler grid(MPI_COMM_WORLD);
    grid.init();
    if (rows < 1 || cols < 1 || rows == cols ||
        grid.nprocs % rows != 0 || cols != grid.nprocs / rows)
        throw std::invalid_argument("GPU head/wing test requires a rectangular grid covering all ranks");
    grid.set_grid(rows, cols);
    grid.init_ddla_handle(ddla::DdlaBackend::GPU);

    // Check the production projection and rank-one update against the analytic Wc,
    // including Cholesky-to-LU retry when the scalar head is negative.
    const std::vector<double> head{1.25, -0.5, 1.1};
    test_wc_layout(grid, "ddla", false, head, true, false, false, true);
    test_wc_layout(grid, "ddla", true, head, true, false, false, true, false, 0, 2);
    verify_gamma_wc_retained_identity(grid, true, false, 5, 2, false, true,
                                      false, 4, true, "ddla");

    // Full head/wing follows an independent route, including filtered modes.
    verify_gamma_wc_retained_identity(grid, true, false, 3, 2, false, true);
    verify_gamma_wc_retained_identity(grid, true, true, 53, 2, false, true, true);
    if (grid.myid == 0)
        std::cout << "GPU rectangular head/wing checks passed on "
                  << rows << 'x' << cols << std::endl;
}
#endif

#endif

}  // namespace

int main(int argc, char *argv[])
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, LIBRPA_MPI_THREAD_LEVEL, &provided);
    librpa_int::global::init_global_mpi(MPI_COMM_WORLD);
    librpa_int::global::init_global_io(false, "stdout", false);

    int status = 0;
    if (argc > 1 && std::string(argv[1]) == "--headwing-gpu-grid")
    {
        if (argc != 4)
        {
            if (global::mpi_comm_global_h.is_root())
                std::cerr << "Usage: test_epsilon --headwing-gpu-grid ROWS COLS\n";
            status = 2;
        }
        else
        {
#if defined(LIBRPA_USE_LIBRI) && (defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP))
            test_rectangular_gpu_headwing(std::stoi(argv[2]), std::stoi(argv[3]));
#else
            if (global::mpi_comm_global_h.is_root())
                std::cerr << "--headwing-gpu-grid requires LibRI and a CUDA/HIP build\n";
            status = 2;
#endif
        }
    }
    else
    {
        BlacsCtxtHandler blacs_h(MPI_COMM_WORLD);
        blacs_h.init();
        blacs_h.set_square_grid();

        test_gamma_s_head_vector(blacs_h);
        test_head_only_trace_logdet_can_use_reduced_response(blacs_h);
        test_trace_logdet_accounts_for_complex_row_pivot(blacs_h);
        test_wc_fourier_single_mode();
        test_wc_time_reversal_fft();
        test_wq_to_wr_reuses_ordered_blocks();
        test_wq_to_wr_symmetry_reduced_q_matches_full_bz();
        test_wq_to_wr_antiunitary_member_conjugates();
        test_symmetry_wr_distributed_pairs_partial_cells();
        test_wq_to_wr_symmetry_collective_handles_empty_local_rank();
        test_dense_wq_to_wr_symmetry_reduced_q_matches_full_bz(blacs_h);
#ifdef LIBRPA_USE_DDLA
        blacs_h.init_ddla_handle(ddla::DdlaBackend::CPU);
#endif
        test_dense_wc_real_ct_matches_complex_real_part();
        test_dense_wc_real_ct_matches_complex_real_part(MAJOR::ROW);
        test_dense_wc_real_ct_matches_complex_real_part(MAJOR::COL, true);
        test_dense_wc_gamma_ct_matches_frequency_sum(blacs_h);
        test_dense_wc_gamma_ct_matches_frequency_sum(blacs_h, true);
        test_parallel_matrix_export(blacs_h);
        test_dense_wc_gamma_atom_pair_export(blacs_h);
        test_dense_wc_gamma_atom_pair_export(blacs_h, false);
        test_wc_rejects_invalid_nodes(blacs_h, true);
        test_wc_rejects_invalid_nodes(blacs_h, false);
        test_compressed_wc_cosine_consumes_frequency_tiles();
        test_dense_wc_gamma_ct_handles_default_empty_tiles();
        test_dense_wc_real_ct_projects_large_imaginary_residual();
#ifdef LIBRPA_USE_LIBRI
        // A negative head forces the real Cholesky-to-LU retry.
        const std::vector<double> real_head{1.25, -0.5, 1.1};
        test_gamma_rpa_with_screened_block(blacs_h);
        test_wc_layout(blacs_h, "scalapack");
        test_wc_layout(blacs_h, "scalapack", true);
        // A single requested q=0 on a three-k-point mesh must use complex Wc.
        test_wc_layout(blacs_h, "scalapack", false, real_head, false, false, false, false, true);
        test_wc_layout(blacs_h, "scalapack", false, real_head);
        test_wc_layout(blacs_h, "scalapack", false, real_head, true);
        // SOC/spinor inputs retain complex Wc even on a single-Gamma mesh.
        test_wc_layout(blacs_h, "scalapack", true, {}, true, false, false, false, false, 0, 2);
        test_wc_layout(blacs_h, "scalapack", true, real_head, true, false, false, false, false, 0, 2);
        test_wc_layout(blacs_h, "scalapack", false, {}, false, true);
        test_wc_layout(blacs_h, "scalapack", false, real_head, false, true);
        test_wc_layout(blacs_h, "scalapack", false, real_head, true, false, false, false, false, 5);
        test_wc_layout(blacs_h, "scalapack", false, real_head, false, false, true);
        test_wc_small_gamma_mesh_contract(blacs_h, "scalapack");
#ifdef LIBRPA_USE_DDLA
        test_wc_layout(blacs_h, "ddla");
        test_wc_layout(blacs_h, "ddla", false, real_head);
        test_wc_layout(blacs_h, "ddla", false, real_head, true);
        test_wc_layout(blacs_h, "ddla", true, {}, true, false, false, false, false, 0, 2);
        test_wc_layout(blacs_h, "ddla", true, real_head, true, false, false, false, false, 0, 2);
        test_wc_layout(blacs_h, "ddla", false, real_head, true, false, false, false, false, 5);
        test_wc_small_gamma_mesh_contract(blacs_h, "ddla");
#endif
#ifdef LIBRPA_USE_DDLA
        for (bool filtered : {false, true})
        {
            verify_gamma_wc_retained_identity(blacs_h, filtered, false, 3, 1, true);
            verify_scalar_gamma_wc(blacs_h, false, filtered);
        }
#endif
        test_gamma_wc_retained_identity(blacs_h);
        test_direct_wc_parity(blacs_h, false);
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
        if (argc > 1 && std::string(argv[1]) == "--headwing-gpu")
        {
            blacs_h.init_ddla_handle(ddla::DdlaBackend::GPU);
            test_wc_layout(blacs_h, "ddla", false, real_head, false, false, true, true);
            test_wc_layout(blacs_h, "ddla", false, real_head, true, false, false, true);
            test_wc_layout(blacs_h, "ddla", false, {}, false, true, false, true);
            test_wc_layout(blacs_h, "ddla", false, real_head, true, false, false, true, false, 5);
            test_wc_layout(blacs_h, "ddla", true, {}, true, false, false, true, false, 0, 2);
            test_wc_layout(blacs_h, "ddla", true, real_head, true, false, false, true, false, 0, 2);
            test_gamma_wc_retained_identity(blacs_h, true);
            test_direct_wc_parity(blacs_h, true);
            for (bool filtered : {false, true})
            {
                verify_gamma_wc_retained_identity(blacs_h, filtered, false, 3, 1, true, true);
                verify_scalar_gamma_wc(blacs_h, true, filtered);
                for (int block_size : {1, 2})
                    verify_gamma_wc_retained_identity(blacs_h, filtered, false, 53, block_size, false, true);
            }
            for (int block_size : {1, 2})
                verify_gamma_wc_retained_identity(blacs_h, true, true, 53, block_size, false, true, true);
        }
#endif
#endif
    }

    librpa_int::global::finalize_global_io();
    librpa_int::global::finalize_global_mpi();
    MPI_Finalize();
    return status;
}
