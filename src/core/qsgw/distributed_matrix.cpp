#include "distributed_matrix.h"

#include "../../mpi/collective_stage.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace librpa_int
{
namespace qsgw
{

void broadcast_spin_k_matrix_map(SpinKMatrixMap& values,
                                 const int root,
                                 const MpiCommHandler& communicator)
{
    communicator.check_initialized();
    if (root < 0 || root >= communicator.nprocs)
    {
        throw std::invalid_argument("QSGW matrix broadcast root is invalid");
    }

    const bool sending = communicator.myid == root;
    int count = 0;
    std::vector<int> metadata;
    collective_all_stage(communicator, "QSGW matrix broadcast metadata", [&] {
        if (!sending) return;
        if (values.empty()) throw std::invalid_argument("QSGW root matrix map is empty");
        for (const auto& [spin, by_kpoint] : values)
        {
            if (by_kpoint.empty()) throw std::invalid_argument("QSGW root spin map is empty");
            for (const auto& [kpoint, matrix] : by_kpoint)
            {
                if (matrix.nr() <= 0 || matrix.nc() <= 0 ||
                    matrix.nr() > std::numeric_limits<int>::max() / matrix.nc() ||
                    count >= std::numeric_limits<int>::max() / 5)
                    throw std::invalid_argument("QSGW matrix broadcast exceeds MPI limits");
                for (std::size_t i = 0; i < matrix.size(); ++i)
                {
                    const auto z = matrix.ptr()[i];
                    if (!std::isfinite(z.real()) || !std::isfinite(z.imag()))
                        throw std::invalid_argument("QSGW root matrix contains non-finite data");
                }
                metadata.insert(metadata.end(), {spin, kpoint, matrix.nr(), matrix.nc(),
                                                 static_cast<int>(matrix.major())});
                ++count;
            }
        }
    });
    if (communicator.nprocs == 1) return;
    communicator.bcast(&count, 1, root);
    collective_all_stage(communicator, "QSGW matrix broadcast key storage", [&] {
        if (!sending) metadata.resize(5 * count);
    });
    communicator.bcast(metadata.data(), 5 * count, root);

    // Preserve mixed layouts and arbitrary spin/k keys. Keep large matrices
    // on the direct path and bound the staging buffer independently of nk.
    constexpr int cap = (16u << 20) / sizeof(cplxdb);
    SpinKMatrixMap received;
    std::vector<Matz*> blocks;
    std::vector<cplxdb> panel;
    collective_all_stage(communicator, "QSGW matrix broadcast storage", [&] {
        int space = 0;
        blocks.reserve(count);
        for (int i = 0; i < count; ++i)
        {
            const int* key = metadata.data() + 5 * i;
            const int spin = key[0], k = key[1], rows = key[2], columns = key[3];
            if (key[4] != static_cast<int>(MAJOR::ROW) && key[4] != static_cast<int>(MAJOR::COL))
                throw std::runtime_error("QSGW matrix broadcast layout is invalid");
            if (!sending)
            {
                const auto inserted =
                    received[spin].try_emplace(k, rows, columns, static_cast<MAJOR>(key[4]));
                if (!inserted.second)
                    throw std::runtime_error("QSGW matrix broadcast contains duplicate keys");
            }
            blocks.push_back(&(sending ? values : received).at(spin).at(k));
            if (count > 1 && rows * columns <= cap)
                space = std::min(cap, space + rows * columns);
        }
        panel.resize(space);
    });

    for (int begin = 0; begin < count;)
    {
        int end = begin, used = 0;
        while (end < count && blocks[end]->size() <= panel.size() - used)
        {
            used += blocks[end]->size();
            ++end;
        }
        if (end - begin <= 1)
        {
            auto& block = *blocks[begin++];
            communicator.bcast(block.ptr(), static_cast<int>(block.size()), root);
            continue;
        }
        int at = 0;
        if (sending)
            for (int i = begin; i < end; ++i)
            {
                std::copy_n(blocks[i]->ptr(), blocks[i]->size(), panel.data() + at);
                at += blocks[i]->size();
            }
        communicator.bcast(panel.data(), used, root);
        if (!sending)
            for (int i = begin; i < end; ++i)
            {
                std::copy_n(panel.data() + at, blocks[i]->size(), blocks[i]->ptr());
                at += blocks[i]->size();
            }
        begin = end;
    }
    if (!sending) values = std::move(received);
}

} // namespace qsgw
} // namespace librpa_int
