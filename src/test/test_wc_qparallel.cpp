#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include "../core/epsilon.h"
#include "../core/gw_reproducibility.h"
#include "../io/global_io.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../utils/constants.h"
#include "mpi_test_config.h"

namespace
{
struct AllocationFault
{
    std::size_t bytes = 0;
    int remaining = 0;
    int hits = 0;
};
thread_local AllocationFault allocation_fault;
struct PreparationBadAlloc : std::bad_alloc
{
    const char *what() const noexcept override { return "W_ALLOC_TEST"; }
};
}

// Test-only, one-shot failure of an actual matrix-payload allocation. It is
// armed only around W preparation on one rank, not while building the fixture.
void *operator new(std::size_t bytes)
{
    if (bytes == allocation_fault.bytes && allocation_fault.remaining > 0 &&
        --allocation_fault.remaining == 0)
    {
        allocation_fault.bytes = 0;
        ++allocation_fault.hits;
        std::fputs("W_ALLOC_TEST_FIRED\n", stderr);
        std::fflush(stderr);
        throw PreparationBadAlloc{};
    }
    if (void *p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc{};
}
void *operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }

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

Matz dense_response(int iq, int f, int n = 3)
{
    Matz chi(n, n, MAJOR::COL);
    for (int j = 0; j != n; ++j)
        for (int i = 0; i != n; ++i)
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

int check(const BlacsCtxtHandler &grid, int nq, int groups, bool gpu, bool ddla_cpu,
           bool enabled, bool inconsistent = false, bool factor_failure = false,
           bool interleaved = false, bool oversized = false, int allocation_attempt = 0,
           bool dense_symmetry = false, bool shell_metadata = true, bool fail_output = false)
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
    const int naux = oversized ? 65536 : fail_output ? 39 : allocation_attempt ? 17 : 3;
    const int ninput = oversized ? 3 : naux;
    AtomicBasis wfc({2}), aux({static_cast<std::size_t>(naux)});
    MeanField mf(1, nq, 2, 2);
    TFGrids times(6);
    times.generate_minimax(1., 8.);
    SymmetryContext symmetry;
    if (dense_symmetry)
    {
        // A unitary identity group keeps every q distinct while exercising
        // collective symmetry restoration and dense chi0 materialization.
        if (shell_metadata) aux.set_l_shells({{0, 0, 0}});
        symmetry.set_crystal_structure(pbc.latvec, pbc.G, {{0, 0}}, {{0, {0., 0., 0.}}});
        symmetry.set_rspace_operations({SpaceGroupSymOp::IDENTITY});
        symmetry.set_symmetry_spin_operations({SymmetrySpinOperation{}}, false);
        symmetry.set_available();
        symmetry.build_periodic_mappings(pbc, pbc.Rlist);
        symmetry.build_rsh_rotations(
            {-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M}, 0);
        symmetry.build_kstar_member_rotations(0);
        assert(symmetry.kstars.size() == pbc.kfrac_list.size());
    }
    KPointBlacsParallelContext kctx(KPointBlacsProcessShape(groups, grid.nprocs / groups, true), grid.comm(), nq,
        CTXT_LAYOUT::R, interleaved ? KPointBlacsRankLayout::CONTIGUOUS_KPOINT :
                                    KPointBlacsRankLayout::CONTIGUOUS_BLACS);
    ArrayDesc wd(kctx.blacs_h), ad(grid);
    wd.init(2, 2, 1, 1, 0, 0);
    ad.init(naux, naux, 1, 1, 0, 0);
    if (oversized)
        assert(static_cast<std::size_t>(ad.m_loc()) * ad.n_loc() <=
               static_cast<std::size_t>(std::numeric_limits<int>::max()));
    Chi0 chi(mf, wfc, aux, pbc, symmetry, times, kctx, wd, inconsistent && grid.myid != 0 ? !enabled : enabled, dense_symmetry);
    Chi0QMap response;
    atpair_k_cplx_mat_t veps, vwc;
    // Oversized controls intentionally retain tiny input blocks. The size guard
    // must run before block validation; a missing guard fails safely there.
    for (int iq = 0; iq != nq; ++iq)
    {
        const auto q = pbc.klist_coul.at(iq);
        if (grid.myid == 0)
        {
            auto a = std::make_shared<ComplexMatrix>(ninput, ninput);
            auto b = std::make_shared<ComplexMatrix>(ninput, ninput);
            for (int i = 0; i != ninput; ++i) { (*a)(i, i) = 2. + i + iq; (*b)(i, i) = 1. + i + iq; }
            veps[0][0][q] = a;
            vwc[0][0][q] = b;
        }
        for (int f = 0; f != times.get_freq_nodes().size(); ++f)
            if (grid.myid == iq % grid.nprocs)
            {
                auto &block = response[times.get_freq_nodes()[f]][q][0][0];
                block.create(ninput, ninput);
                // Keep the enlarged fault-injection fixture positive definite
                // in the screening solve so it reaches output redistribution.
                const auto dense = dense_response(fail_output ? 0 : iq, f, ninput);
                for (int j = 0; j != ninput; ++j)
                    for (int i = 0; i != ninput; ++i) block(i, j) = factor_failure && iq == 1 ? (i == j ? Z(10.) : Z{}) : dense(i, j);
            }
    }
    chi.swap_chi0_q(response);
    allocation_fault = {};
    const bool failing_rank = fail_output ? grid.myid == grid.nprocs - 1 :
                              kctx.kpoint_group_id() == 1 && kctx.blacs_h.myid == 0;
    if (allocation_attempt && failing_rank)
    {
        ArrayDesc target(kctx.blacs_h);
        target.init(naux, naux, 1, 1, 0, 0);
        const auto &layout = fail_output ? ad : target;
        allocation_fault.bytes = static_cast<std::size_t>(layout.m_loc()) * layout.n_loc() *
                                 (nq == 1 ? sizeof(double) : sizeof(Z));
        allocation_fault.remaining = allocation_attempt;
    }
    int allocation_stage = 0, factor_error = 0;
    bool rejected = false;
    try
    {
        const auto wc = compute_Wc_freq_q(chi, veps, vwc, 0., false, 0, {}, nullptr,
            grid, ad, false, ".", gpu, "scalapack", gpu || ddla_cpu ? "ddla" : "scalapack");
        assert(!inconsistent && !factor_failure && !oversized && !allocation_attempt);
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
        assert(wc.real_q.empty() == (nq != 1)); // Preserve upstream single-Gamma real dispatch.
        if (!wc.real_q.empty()) check_tiles(wc.real_q);
        else check_tiles(wc.complex_q);
        for (const auto &frequency : chi.get_chi0_q())
            for (const auto &q : frequency.second) assert(q.second.empty());
    }
    catch (const std::exception &e)
    {
        allocation_fault.bytes = 0;
        if (!(inconsistent || factor_failure || oversized || allocation_attempt)) std::cerr << e.what() << '\n';
        assert(inconsistent || factor_failure || oversized || allocation_attempt);
        if (allocation_attempt)
        {
            const std::string message(e.what());
            assert(message.find(failing_rank ? "W_ALLOC_TEST" : "another rank rejected") != std::string::npos);
            if (message.find("bare Coulomb materialization") != std::string::npos) allocation_stage = 1;
            if (message.find("truncated Coulomb materialization") != std::string::npos) allocation_stage = 2;
            if (message.find("chi0 materialization") != std::string::npos) allocation_stage = 3;
            if (message.find("output redistribution") != std::string::npos) allocation_stage = 4;
            assert(allocation_stage != 0);
            global::profiler.terminate();
        }
        else if (oversized) assert(std::string(e.what()).find("INT_MAX element limit") != std::string::npos);
        else if (factor_failure)
        {
            const std::string message(e.what());
            const bool owner = kctx.kpoint_group_id() == 1; // The injected failure is at iq == 1.
            const bool factor = message.find("Cholesky factorization failed") != std::string::npos;
            const bool peer = message.find("another rank rejected") != std::string::npos;
            assert(factor == owner && peer == !owner);
            factor_error = factor ? 1 : 2;
        }
        else assert(std::string(e.what()).find("use_kpara_scf_eigvec") != std::string::npos);
        rejected = true;
    }
    allocation_fault.bytes = 0;
    assert(rejected == (inconsistent || factor_failure || oversized || allocation_attempt));
    if (factor_failure)
    {
        const int local[2] = {factor_error == 1, factor_error == 2};
        int counts[2]{};
        grid.comm_h().allreduce(local, counts, 2, MPI_SUM);
        assert(counts[0] == grid.nprocs / groups);
        assert(counts[1] == grid.nprocs - counts[0]);
        if (grid.myid == 0)
            std::cout << "WC_FACTOR_FAILURE_PASS interleaved=" << interleaved
                      << " owners=" << counts[0] << " peers=" << counts[1] << '\n';
    }
    if (allocation_attempt)
    {
        int hits = 0;
        grid.comm_h().allreduce(&allocation_fault.hits, &hits, 1, MPI_SUM);
        assert(hits == 1);
        grid.comm_h().barrier(); // Every rank survived and can communicate again.
        if (grid.myid == 0)
            std::cout << "WC_PREP_FAILURE_PASS attempt=" << allocation_attempt
                      << " stage=" << allocation_stage << " interleaved=" << interleaved << '\n';
    }
    if (grid.myid == 0)
        std::cout << "WC_KPARA_PASS nq=" << nq << " groups=" << groups
                  << " enabled=" << enabled << " interleaved=" << interleaved << " gpu=" << gpu << " ddla_cpu=" << ddla_cpu
                  << " symmetry=" << dense_symmetry << " shells=" << shell_metadata
                  << " oversized=" << oversized << " rejected=" << rejected << '\n';
    return allocation_stage;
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
        bool gpu = false, cpu = false, preparation_only = false;
        for (int i = 1; i < argc; ++i)
        {
            const std::string arg(argv[i]);
            assert(arg == "--gpu" || arg == "--cpu-ddla" || arg == "--preparation-failures");
            gpu |= arg == "--gpu"; cpu |= arg == "--cpu-ddla";
            preparation_only |= arg == "--preparation-failures";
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
        if (!gpu && !cpu)
        {
            gw_repro::Scope scope;
            if (gw_repro::active())
            {
                // The individual tile fits, but the replicated R stack does not.
                assert(gw_repro::whole_tile(512, 512, false, false, 2, 16));
                assert(!gw_repro::whole_tile(512, 512, false, false, 512, 16));
                assert(!gw_repro::whole_tile(512, 512, false, false, 512, 1));
                assert(gw_repro::whole_tile(512, 512, false, true, 512, 16));
                if (grid.nprocs == 4)
                    for (int nq : {1, 3})
                    {
                        // Rank 3 allocates the first output tile but owns no
                        // input for it. All ranks must exit before pgemr2d.
                        const int stage = check(grid, nq, 1, false, false, false, false,
                                                false, false, false, 1, false, true, true);
                        assert(stage == 4);
                    }
            }
        }
#ifdef LIBRPA_USE_DDLA
        if (gpu) grid.init_ddla_handle(ddla::DdlaBackend::GPU);
        if (cpu) grid.init_ddla_handle(ddla::DdlaBackend::CPU);
#endif
        if (!preparation_only)
        {
            for (int groups : {1, 2, 4})
                if (grid.nprocs % groups == 0)
                    for (int nq : {1, 3, 5})
                        if (groups <= nq)
                            for (bool enabled : {false, true})
                                check(grid, nq, groups, gpu, cpu, enabled);
            if (grid.nprocs % 2 == 0)
            {
                for (bool interleaved : {false, true})
                    check(grid, 3, 2, gpu, cpu, true, false, true, interleaved);
                check(grid, 3, 2, gpu, cpu, true, false, false, true);
            }
            if (grid.nprocs > 1) check(grid, 3, 1, gpu, cpu, true, true);
            if (grid.nprocs == 4)
                for (bool interleaved : {false, true})
                    check(grid, 5, 4, gpu, cpu, true, false, false, interleaved, true);
        }
        assert(!preparation_only || (grid.nprocs == 4 && !gpu && !cpu));
        if (!preparation_only && grid.nprocs % 2 == 0)
            for (bool interleaved : {false, true})
                for (bool enabled : {false, true})
                    for (bool shell_metadata : {false, true})
                        // Missing shell metadata must retain the ordinary
                        // collection fallback, just as full-grid W does.
                        check(grid, 3, 2, gpu, cpu, enabled, false, false,
                              interleaved, false, 0, true, shell_metadata);
        if (grid.nprocs == 4 && !gpu && !cpu)
            for (bool interleaved : {false, true})
            {
                unsigned covered = 0;
                for (int attempt = 1; attempt <= 16 && covered != 7; ++attempt)
                {
                    const int stage = check(grid, 3, 2, false, false, true,
                                            false, false, interleaved, false, attempt);
                    covered |= 1u << (stage - 1);
                }
                assert(covered == 7);
            }

    }
    global::finalize_global_io();
    global::finalize_global_mpi();
    MPI_Finalize();
}
