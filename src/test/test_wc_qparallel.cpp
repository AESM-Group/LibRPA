#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "../core/epsilon.h"
#include "../io/global_io.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../utils/constants.h"
#include "mpi_test_config.h"

using namespace librpa_int;
using Z = std::complex<double>;

namespace
{
void check_matrix_size_limit(const BlacsCtxtHandler &grid)
{
    BlacsCtxtHandler single(MPI_COMM_SELF);
    single.init();
    single.set_square_grid();
    // Descriptor-only checks: never allocate the multi-GiB matrix payloads.
    for (int n : {46340, 46341, 65536})
    {
        ArrayDesc desc(single);
        desc.init(n, n, 1, 1, 0, 0);
        bool rejected = false;
        try { validate_wc_local_matrix_size(desc, grid.comm_h()); }
        catch (const std::exception &e)
        {
            assert(std::string(e.what()).find("INT_MAX element limit") != std::string::npos);
            rejected = true;
        }
        assert(rejected == (n > 46340));
    }
    ArrayDesc uneven(single);
    const int n = grid.myid == 0 ? 46341 : 46340;
    uneven.init(n, n, 1, 1, 0, 0);
    bool rejected = false;
    try { validate_wc_local_matrix_size(uneven, grid.comm_h()); }
    catch (const std::exception &e)
    {
        assert(std::string(e.what()).find("INT_MAX element limit") != std::string::npos);
        rejected = true;
    }
    assert(rejected); // One unsafe rank must reject the layout on every rank.
    if (grid.myid == 0) std::cout << "WC_SIZE_LIMIT_PASS\n";
}

Matz dense_response(int iq, int f)
{
    Matz chi(3, 3, MAJOR::COL);
    for (int j = 0; j != 3; ++j)
        for (int i = 0; i != 3; ++i)
            chi(i, j) = i == j ? Z(-.2 * (i + 1) / (f + 1)) :
                Z(.01 * (iq + 1) / (f + 1), iq ? .003 * (i - j) : 0.);
    return chi;
}

Matz reference(int iq, int f)
{
    // Independent dense inverse, with diagonal Veps and a different Vwc.
    auto eps = dense_response(iq, f);
    for (int j = 0; j != 3; ++j)
        for (int i = 0; i != 3; ++i)
            eps(i, j) = (i == j ? 1. : 0.) -
                std::sqrt((2. + i + iq) * (2. + j + iq)) * eps(i, j);
    int piv[3], info = 0;
    Z work[9];
    LapackConnector::getrf_f(3, 3, eps.ptr(), 3, piv, info);
    assert(info == 0);
    LapackConnector::getri_f(3, eps.ptr(), 3, piv, work, 9, info);
    assert(info == 0);
    for (int j = 0; j != 3; ++j)
        for (int i = 0; i != 3; ++i)
            eps(i, j) = std::sqrt((1. + i + iq) * (1. + j + iq)) *
                (eps(i, j) - (i == j ? 1. : 0.));
    return eps;
}

void check(const BlacsCtxtHandler &grid, int nq, int groups, bool gpu, bool ddla_cpu,
           bool enabled, bool inconsistent = false, bool factor_failure = false,
           bool interleaved = false, bool oversized = false)
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({4., 0., 0., 0., 5., 0., 0., 0., 6.});
    std::vector<double> points;
    for (int q = 0; q != nq; ++q)
        points.insert(points.end(), {TWO_PI * q / (4. * nq), 0., 0.});
    pbc.set_kgrids_kvec(nq, 1, 1, points);
    std::vector<int> mapping(nq);
    for (int q = 0; q != nq; ++q) mapping[q] = q;
    pbc.set_kq_mapping(mapping);
    const int naux = oversized ? 65536 : 3;
    AtomicBasis wfc({2}), aux({static_cast<std::size_t>(naux)});
    MeanField mf(1, nq, 2, 2);
    TFGrids times(6);
    times.generate_minimax(1., 8.);
    SymmetryContext symmetry;
    KPointBlacsParallelContext kctx(KPointBlacsProcessShape(groups, grid.nprocs / groups, true), grid.comm(), nq,
        CTXT_LAYOUT::R, interleaved ? KPointBlacsRankLayout::CONTIGUOUS_KPOINT :
                                    KPointBlacsRankLayout::CONTIGUOUS_BLACS);
    ArrayDesc wd(kctx.blacs_h), ad(grid);
    wd.init(2, 2, 1, 1, 0, 0);
    ad.init(naux, naux, 1, 1, 0, 0);
    if (oversized)
        assert(static_cast<std::size_t>(ad.m_loc()) * ad.n_loc() <=
               static_cast<std::size_t>(std::numeric_limits<int>::max()));
    Chi0 chi(mf, wfc, aux, pbc, symmetry, times, kctx, wd, inconsistent && grid.myid != 0 ? !enabled : enabled, false);
    Chi0QMap response;
    atpair_k_cplx_mat_t veps, vwc;
    // Oversized controls intentionally retain tiny input blocks. The size guard
    // must run before block validation; a missing guard fails safely there.
    for (int iq = 0; iq != nq; ++iq)
    {
        const auto q = pbc.klist_coul.at(iq);
        if (grid.myid == 0)
        {
            auto a = std::make_shared<ComplexMatrix>(3, 3);
            auto b = std::make_shared<ComplexMatrix>(3, 3);
            for (int i = 0; i != 3; ++i) { (*a)(i, i) = 2. + i + iq; (*b)(i, i) = 1. + i + iq; }
            veps[0][0][q] = a;
            vwc[0][0][q] = b;
        }
        for (int f = 0; f != times.get_freq_nodes().size(); ++f)
            if (grid.myid == iq % grid.nprocs)
            {
                auto &block = response[times.get_freq_nodes()[f]][q][0][0];
                block.create(3, 3);
                const auto dense = dense_response(iq, f);
                for (int j = 0; j != 3; ++j)
                    for (int i = 0; i != 3; ++i) block(i, j) = factor_failure && iq == 1 ? (i == j ? Z(10.) : Z{}) : dense(i, j);
            }
    }
    chi.swap_chi0_q(response);
    bool rejected = false;
    try
    {
        const auto wc = compute_Wc_freq_q(chi, veps, vwc, 0., false, 0, {}, nullptr,
            grid, ad, false, ".", gpu, "scalapack", gpu || ddla_cpu ? "ddla" : "scalapack");
        assert(!inconsistent && !factor_failure && !oversized);
        const auto check_tiles = [&](const auto &tiles)
        {
            for (int f = 0; f != times.get_freq_nodes().size(); ++f)
                for (int iq = 0; iq != nq; ++iq)
                {
                    const auto expected = reference(iq, f);
                    const auto &actual = tiles.at(times.get_freq_nodes()[f]).at(pbc.klist_coul[iq]);
                    assert(actual.nr() == ad.m_loc() && actual.nc() == ad.n_loc());
                    for (int j = 0; j != ad.n_loc(); ++j)
                        for (int i = 0; i != ad.m_loc(); ++i)
                        {
                            const double error = std::abs(actual(i, j) - expected(ad.indx_l2g_r(i), ad.indx_l2g_c(j)));
                            assert(std::isfinite(error) && error < 1.e-11);
                        }
                }
        };
        assert(wc.real_q.empty() != wc.complex_q.empty());
        if (!wc.real_q.empty()) check_tiles(wc.real_q);
        else check_tiles(wc.complex_q);
        for (const auto &frequency : chi.get_chi0_q())
            for (const auto &q : frequency.second) assert(q.second.empty());
    }
    catch (const std::exception &e)
    {
        if (!(inconsistent || factor_failure || oversized)) std::cerr << e.what() << '\n';
        assert(inconsistent || factor_failure || oversized);
        if (oversized) assert(std::string(e.what()).find("INT_MAX element limit") != std::string::npos);
        else if (!factor_failure) assert(std::string(e.what()).find("use_kpara_scf_eigvec") != std::string::npos);
        rejected = true;
    }
    assert(rejected == (inconsistent || factor_failure || oversized));
    if (grid.myid == 0)
        std::cout << "WC_KPARA_PASS nq=" << nq << " groups=" << groups
                  << " enabled=" << enabled << " interleaved=" << interleaved << " gpu=" << gpu << " ddla_cpu=" << ddla_cpu
                  << " oversized=" << oversized << " rejected=" << rejected << '\n';
}
}

int main(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, LIBRPA_MPI_THREAD_LEVEL, &provided);
    assert(provided >= LIBRPA_MPI_THREAD_LEVEL);
    global::init_global_mpi(MPI_COMM_WORLD);
    global::init_global_io(false, "stdout", false);
    {
        bool gpu = false, cpu = false;
        for (int i = 1; i < argc; ++i)
        {
            const std::string arg(argv[i]);
            assert(arg == "--gpu" || arg == "--cpu-ddla");
            gpu |= arg == "--gpu"; cpu |= arg == "--cpu-ddla";
        }
        assert(!(gpu && cpu));
#if !defined(LIBRPA_USE_CUDA) && !defined(LIBRPA_USE_HIP)
        assert(!gpu);
#endif
#ifndef LIBRPA_USE_DDLA
        assert(!cpu);
#endif
        BlacsCtxtHandler grid(MPI_COMM_WORLD);
        grid.init(); grid.set_square_grid();
        check_matrix_size_limit(grid);
#ifdef LIBRPA_USE_DDLA
        if (gpu) grid.init_ddla_handle(ddla::DdlaBackend::GPU);
        if (cpu) grid.init_ddla_handle(ddla::DdlaBackend::CPU);
#endif
        for (int groups : {1, 2, 4})
            if (grid.nprocs % groups == 0)
                for (int nq : {1, 3, 5})
                    if (groups <= nq)
                        for (bool enabled : {false, true})
                            check(grid, nq, groups, gpu, cpu, enabled);
        if (grid.nprocs % 2 == 0)
        {
            check(grid, 3, 2, gpu, cpu, true, false, true);
            check(grid, 3, 2, gpu, cpu, true, false, false, true);
        }
        if (grid.nprocs > 1) check(grid, 3, 1, gpu, cpu, true, true);
        if (grid.nprocs == 4)
            for (bool interleaved : {false, true})
                check(grid, 5, 4, gpu, cpu, true, false, false, interleaved, true);

    }
    global::finalize_global_io();
    global::finalize_global_mpi();
    MPI_Finalize();
}
