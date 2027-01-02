#ifdef NDEBUG
#undef NDEBUG
#endif

#include <mpi.h>

#include <cassert>
#include <complex>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "../core/qsgw/distributed_matrix.h"
#include "../io/global_io.h"
#include "../math/lapack_connector.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../math/utils_matrix_mpi.h"
#include "../mpi/global_mpi.h"
#include "../mpi/utils_blacs.h"

using librpa_int::ArrayDesc;
using librpa_int::BlacsCtxtHandler;
using librpa_int::collect_blacs_matrix_root;
using librpa_int::cplxdb;
using librpa_int::init_local_mat;
using librpa_int::MAJOR;
using librpa_int::Matz;
using librpa_int::ScalapackConnector;
using librpa_int::qsgw::broadcast_spin_k_matrix_map;
using librpa_int::qsgw::SpinKBroadcastStats;
using librpa_int::qsgw::SpinKMatrixMap;

namespace
{

void assert_close(const cplxdb actual, const cplxdb expected)
{
    assert(std::abs(actual - expected) < 1.0e-13);
}

Matz make_global_matrix(const int rows, const int columns)
{
    Matz result(rows, columns, MAJOR::COL);
    for (int row = 0; row < rows; ++row)
    {
        for (int column = 0; column < columns; ++column)
        {
            result(row, column) = cplxdb(10.0 * row + column + 0.25, row - 2.0 * column + 0.5);
        }
    }
    return result;
}

void test_distributed_complex_matrix_is_collected_exactly_once_on_root(BlacsCtxtHandler& blacs)
{
    blacs.set_square_grid();
    assert(blacs.nprocs == 4);
    assert(blacs.nprows == 2);
    assert(blacs.npcols == 2);

    constexpr int rows = 5;
    constexpr int columns = 4;
    ArrayDesc distributed_desc(blacs);
    distributed_desc.init(rows, columns, 2, 2, 0, 0);
    ArrayDesc root_desc(blacs);
    root_desc.init(rows, columns, rows, columns, 0, 0);

    Matz global(1, 1, MAJOR::COL);
    if (root_desc.is_src())
    {
        global = make_global_matrix(rows, columns);
    }
    auto local = init_local_mat<cplxdb>(distributed_desc, MAJOR::COL);
    ScalapackConnector::pgemr2d_f(rows, columns, global.ptr(), 1, 1, root_desc.desc, local.ptr(), 1,
                                  1, distributed_desc.desc, distributed_desc.ictxt());

    const auto collected = collect_blacs_matrix_root(local, distributed_desc);
    if (root_desc.is_src())
    {
        assert(collected.nr() == rows);
        assert(collected.nc() == columns);
        const auto expected = make_global_matrix(rows, columns);
        for (int row = 0; row < rows; ++row)
        {
            for (int column = 0; column < columns; ++column)
            {
                assert_close(collected(row, column), expected(row, column));
            }
        }
    }
    else
    {
        assert(collected.nr() == 0);
        assert(collected.nc() == 0);
    }
    distributed_desc.barrier();
}

void test_spin_k_matrix_map_is_broadcast_with_layout(const librpa_int::MpiCommHandler& communicator)
{
    SpinKMatrixMap values;
    decltype(Matz().sptr()) root_first_sptr;
    decltype(Matz().sptr()) root_second_sptr;
    if (communicator.myid == 0)
    {
        Matz first(2, 2, MAJOR::ROW);
        first(0, 0) = {1.0, 0.0};
        first(0, 1) = {2.0, 3.0};
        first(1, 0) = {4.0, 5.0};
        first(1, 1) = {6.0, 0.0};
        root_first_sptr = first.sptr();
        values[0][1] = std::move(first);

        Matz second(1, 3, MAJOR::COL);
        second(0, 0) = {-1.0, 0.5};
        second(0, 1) = {-2.0, 1.5};
        second(0, 2) = {-3.0, 2.5};
        root_second_sptr = second.sptr();
        values[2][4] = std::move(second);
    }
    else
    {
        Matz poison(1, 1, MAJOR::ROW);
        poison(0, 0) = 99.0;
        values[9][9] = std::move(poison);
    }

    broadcast_spin_k_matrix_map(values, 0, communicator);
    if (communicator.myid == 0)
    {
        assert(values.at(0).at(1).sptr() == root_first_sptr);
        assert(values.at(2).at(4).sptr() == root_second_sptr);
    }
    assert(values.size() == 2);
    assert(values.count(9) == 0);
    const auto& first = values.at(0).at(1);
    assert(first.nr() == 2 && first.nc() == 2);
    assert(first.major() == MAJOR::ROW);
    assert_close(first(0, 1), {2.0, 3.0});
    assert_close(first(1, 0), {4.0, 5.0});
    const auto& second = values.at(2).at(4);
    assert(second.nr() == 1 && second.nc() == 3);
    assert(second.major() == MAJOR::COL);
    assert_close(second(0, 2), {-3.0, 2.5});

    // Reject MAJOR::AUTO on both single-rank and multi-rank communicators.
    SpinKMatrixMap auto_layout;
    if (communicator.myid == 0)
    {
        Matz bad(1, 1, MAJOR::AUTO);
        bad.ptr()[0] = {1.0, 0.0};
        auto_layout[0][0] = std::move(bad);
    }
    bool auto_rejected = false;
    try
    {
        broadcast_spin_k_matrix_map(auto_layout, 0, communicator);
    }
    catch (const std::exception&)
    {
        auto_rejected = true;
    }
    assert(auto_rejected);
}

void test_spin_k_panels(const librpa_int::MpiCommHandler& comm)
{
    // 16 MiB panel, oversized block, direct tail and a nonzero root.
    const int root = comm.nprocs - 1;
    SpinKMatrixMap blocks;
    const int sizes[] = {257, 257, 1025, 719, 719, 719};
    std::vector<decltype(Matz().sptr())> root_sptrs;
    if (comm.myid == root)
        for (int k = 0; k < 6; ++k)
        {
            Matz m(sizes[k], sizes[k], k % 2 ? MAJOR::COL : MAJOR::ROW);
            for (std::size_t i = 0; i < m.size(); ++i)
                m.ptr()[i] = cplxdb(double(k), double(i));
            root_sptrs.push_back(m.sptr());
            blocks[0][k] = std::move(m);
        }
    SpinKBroadcastStats stats;
    broadcast_spin_k_matrix_map(blocks, root, comm, &stats);
    if (comm.myid == root)
    {
        for (int k = 0; k < 6; ++k) assert(blocks.at(0).at(k).sptr() == root_sptrs[k]);
    }
    if (comm.nprocs > 1)
    {
        const std::vector<int> expected_payloads{132098, 1050625, 1033922, 516961};
        assert(stats.payload_counts == expected_payloads);
        assert(stats.panel_elements == 1033922u);
    }
    else
    {
        assert(stats.payload_counts.empty());
        assert(stats.panel_elements == 0u);
    }
    for (int k = 0; k < 6; ++k)
    {
        const auto& m = blocks.at(0).at(k);
        assert(m.nr() == sizes[k] && m.nc() == sizes[k]);
        assert(m.major() == (k % 2 ? MAJOR::COL : MAJOR::ROW));
        for (std::size_t i = 0; i < m.size(); ++i)
            assert(m.ptr()[i] == cplxdb(double(k), double(i)));
    }
    // Two 800x800 blocks individually fit the 16 MiB cap (640000 <= 1048576)
    // but cannot be paired (1280000 > 1048576); every transfer is direct and
    // no staging panel should be allocated.
    SpinKMatrixMap direct_pair;
    if (comm.myid == root)
        for (int k = 0; k < 2; ++k)
        {
            Matz m(800, 800, k == 0 ? MAJOR::ROW : MAJOR::COL);
            m.ptr()[0] = cplxdb(double(k + 1), -0.5);
            m.ptr()[m.size() - 1] = cplxdb(-double(k + 1), 0.25);
            direct_pair[0][k] = std::move(m);
        }
    SpinKBroadcastStats direct_stats;
    broadcast_spin_k_matrix_map(direct_pair, root, comm, &direct_stats);
    assert(direct_stats.panel_elements == 0u);
    if (comm.nprocs > 1)
        assert((direct_stats.payload_counts == std::vector<int>{640000, 640000}));
    for (int k = 0; k < 2; ++k)
    {
        const auto& m = direct_pair.at(0).at(k);
        assert(m.nr() == 800 && m.nc() == 800);
        assert(m.ptr()[0] == cplxdb(double(k + 1), -0.5));
        assert(m.ptr()[m.size() - 1] == cplxdb(-double(k + 1), 0.25));
    }
    if (comm.myid == root)
        blocks.at(0).at(5)(0, 0) = std::numeric_limits<double>::infinity();
    bool rejected = false;
    try
    {
        broadcast_spin_k_matrix_map(blocks, root, comm);
    }
    catch (const std::exception&)
    {
        rejected = true;
    }
    assert(rejected);
}

}  // namespace

int main(int argc, char** argv)
{
    int provided = 0;
    // The matrix collectives run on the initializing thread.
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    assert(provided >= MPI_THREAD_FUNNELED);
    librpa_int::global::init_global_mpi(MPI_COMM_WORLD);
    librpa_int::global::init_global_io();

    // The collection fixture requires a 2x2 BLACS grid. Broadcasts also
    // exercise the single-rank fast path and a two-rank communicator.
    if (argc == 1)
    {
        BlacsCtxtHandler blacs(librpa_int::global::mpi_comm_global);
        blacs.init();
        test_distributed_complex_matrix_is_collected_exactly_once_on_root(blacs);
        blacs.exit();
    }
    else
    {
        assert(argc == 2 && std::string(argv[1]) == "--broadcast-only");
    }
    test_spin_k_matrix_map_is_broadcast_with_layout(librpa_int::global::mpi_comm_global_h);
    test_spin_k_panels(librpa_int::global::mpi_comm_global_h);

    const int rank = librpa_int::global::myid_global;
    librpa_int::global::finalize_global_io();
    librpa_int::global::finalize_global_mpi();
    MPI_Finalize();
    if (rank == 0)
    {
        std::cout << "test_qsgw_distributed_matrix: all tests passed\n";
    }
    return 0;
}
