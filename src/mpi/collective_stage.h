#pragma once

#include <exception>
#include <string>

#include "../io/global_io.h"
#include "../utils/error.h"
#include "base_mpi.h"

namespace librpa_int
{

// Propagate rank-local preparation errors before entering the next collective.
// The supplied operation must itself preserve collective participation.
template <typename Function>
void collective_all_stage(const MpiCommHandler &comm, const std::string &label,
                          Function &&operation)
{
    std::exception_ptr local_error;
    std::string message;
    try
    {
        operation();
    }
    catch (const std::exception &error)
    {
        local_error = std::current_exception();
        message = error.what();
    }
    catch (...)
    {
        local_error = std::current_exception();
        message = "unknown exception";
    }
    int failed = local_error ? 1 : 0;
    int any_failed = 0;
    comm.allreduce(&failed, &any_failed, 1, MPI_MAX);
    if (any_failed)
    {
        printf_comm_coll(comm, LIBRPA_VERBOSE_CRITICAL, local_error ? "%s failed on rank %d: %s\n" : "",
                         label.c_str(), comm.myid, message.c_str());
        if (local_error) std::rethrow_exception(local_error);
        throw LIBRPA_RUNTIME_ERROR(label + " failed on another rank");
    }
}

}  // namespace librpa_int
