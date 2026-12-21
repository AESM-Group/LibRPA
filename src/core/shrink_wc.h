#pragma once

#include <array>
#include <cmath>
#include <complex>
#include <map>
#include <type_traits>
#include <utility>

#include <RI/global/Tensor.h>
#include "../math/matrix_m.h"
#include "../math/vector3_order.h"
#include "atom.h"

namespace librpa_int
{

// Full-basis Wc(R) for one time node. Only the active map is passed to
// LibRI. Its tensors borrow storage until the next call to prepare().
template <typename T>
class ShrinkWcSlice
{
public:
    using TensorMap = std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<T>>>;

    TensorMap prepare(const ap_n_map<std::map<Vector3_Order<int>, Matz>> &blocks,
                      const Vector3_Order<int> &period)
    {
        // Support may change with tau. Never forward a block left over from
        // the previous slice when it is now absent or below the cutoff.
        TensorMap active;
        for (const auto &[I, rights] : blocks)
            for (const auto &[J, cells] : rights)
                for (const auto &[R, block] : cells)
                {
                    if (is_zero(block)) continue;
                    store(active, I, J, R, block, false);
                    if (I == J) continue;

                    // W_JI(R) = W_IJ(-R)^H, including periodic wraparound.
                    const auto other = cells.find((-R) % period);
                    if (other != cells.end() && !is_zero(other->second))
                        store(active, J, I, R, other->second, true);
                }
        return active;
    }

private:
    TensorMap buffers_;

    static bool is_zero(const Matz &block)
    {
        const auto data = block.sptr();
        if (!data) return true;
        for (std::size_t i = 0; i < block.size(); ++i)
            if (std::abs((*data)[i]) > 1e-15) return false;
        return true;
    }

    void store(TensorMap &active, atom_t I, atom_t J, const Vector3_Order<int> &R,
               const Matz &block, bool adjoint)
    {
        const auto key = std::make_pair(as_int(J), std::array<int, 3>{R.x, R.y, R.z});
        auto &tensor = buffers_[as_int(I)][key];
        const std::size_t rows = adjoint ? block.nc() : block.nr();
        const std::size_t cols = adjoint ? block.nr() : block.nc();
        if (tensor.empty() || tensor.shape[0] != rows || tensor.shape[1] != cols)
            tensor = RI::Tensor<T>({rows, cols});

        auto *dst = tensor.ptr();
        for (int i = 0; i < block.nr(); ++i)
            for (int j = 0; j < block.nc(); ++j)
            {
                const auto k = adjoint ? j * cols + i : i * cols + j;
                if constexpr (std::is_same_v<T, double>)
                    dst[k] = block(i, j).real();
                else
                    dst[k] = adjoint ? std::conj(block(i, j)) : block(i, j);
            }
        active[as_int(I)][key] = tensor;
    }
};

} // namespace librpa_int
