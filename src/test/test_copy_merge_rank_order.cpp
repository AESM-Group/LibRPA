#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <functional>

#include <Comm/Comm_Tools.h>

#ifdef LIBCOMM_HAS_SCOPED_COPY_MERGE_RANK_ORDER
#include <Comm/Comm_Trans/Comm_Trans.h>

namespace
{
double merge(int rank, bool ordered)
{
    constexpr int start_tag = 41;
    const std::array<double, 4> values{1.0e16, -1.0e16, 1.0, 0.0};
    const std::array<int, 4> next_sender{2, 3, 1, MPI_PROC_NULL};
    // Release each sender after root has decoded the preceding contribution.
    // This enforces 0, 2, 1, 3 without relying on sleeps or network timing.
    if (rank != 0)
        MPI_Recv(nullptr, 0, MPI_BYTE, 0, start_tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    const MPI_Comm comm = MPI_COMM_WORLD;
    Comm::Comm_Trans<int, double, double, double> exchange(comm);
    exchange.flag_lock_set_value = Comm::Comm_Tools::Lock_Type::Copy_merge;
    exchange.traverse_isend = [](const double& value, int destination,
                                  std::function<void(const int&, const double&)>& put)
    {
        if (destination == 0) put(0, value);
    };
    exchange.init_datas_local = [](int) { return 0.0; };
    exchange.set_value_recv = [&](int&&, double&& value, double& contribution)
    {
        contribution = value;
        const int sender = std::find(values.begin(), values.end(), value) - values.begin();
        MPI_Send(nullptr, 0, MPI_BYTE, next_sender.at(sender), start_tag, MPI_COMM_WORLD);
    };
    exchange.add_datas = [](double&& contribution, double& result) { result += contribution; };

    double result = 0.0;
    if (ordered)
    {
        const Comm::Comm_Tools::ScopedCopyMergeRankOrder rank_order;
        exchange.communicate(values[rank], result);
    }
    else
    {
        exchange.communicate(values[rank], result);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    return result;
}
}
#endif

int main(int argc, char** argv)
{
#ifndef LIBCOMM_HAS_SCOPED_COPY_MERGE_RANK_ORDER
    return 77;
#else
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    if (provided < MPI_THREAD_MULTIPLE)
    {
        MPI_Finalize();
        return 77;
    }
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 4)
    {
        MPI_Finalize();
        return 1;
    }
    const double ordered = merge(rank, true);
    const double arrival_order = merge(rank, false);
    if (rank == 0)
        std::printf("Copy_merge: ordered=%g, arrival order=%g\n", ordered, arrival_order);
    const int failed = rank == 0 && (ordered != 1.0 || arrival_order != 0.0);
    MPI_Finalize();
    return failed;
#endif
}
