#pragma once

#include <array>
#include <complex>
#include <memory>
#include <vector>

#include "matrix3.h"
#include "vector3_order.h"

namespace librpa_int
{
// A local batch of independent matrix elements on a Born-von Karman grid.
// One caller owns the plan and its scratch space for the duration of a transform.
class SpatialFFT
{
    using Z = std::complex<double>;
    using Cells = std::vector<Vector3_Order<int>>;
    struct Plan;
    std::unique_ptr<Plan> plan_;

public:
    enum class Kind
    {
        real_r_to_q,
        complex_r_to_q,
        q_to_r
    };

    SpatialFFT(Kind kind, const std::array<int, 3> &period, const Matrix3 &lat,
               const std::vector<Vector3_Order<double>> &qs);
    ~SpatialFFT();
    bool available() const { return bool(plan_); }
    std::size_t scratch_bytes() const;

    // Sources and destinations follow the caller's R and q orders. A false
    // return leaves the destination untouched for the direct transform.
    template <class T>
    bool r_to_q(const Cells &rs, const std::vector<const T *> &src, const std::vector<Z *> &dst,
                std::size_t elements, double scale);
    // Coulomb blocks can be sparse in q. Read a missing block as zero and
    // conjugate time-reversal partners while packing the worker's tile.
    struct QSource
    {
        const Z *data;
        bool conjugate;
    };
    bool q_to_r_real(const Cells &rs, const std::vector<QSource> &src,
                     const std::vector<double *> &dst, std::size_t elements);
    bool q_to_r(const Cells &rs, const std::vector<QSource> &src, const std::vector<Z *> &dst,
                std::size_t elements);
    // A complete tile is gathered before any scatter. The destination may
    // reuse the same distinct full blocks at identical element offsets.
    // Partial overlaps between different tiles are not supported.
    bool q_to_r(const Cells &rs, const std::vector<const Z *> &src, const std::vector<Z *> &dst,
                std::size_t elements);
};

// Exact residual for grids that cannot be indexed by the local FFT. Plain
// pointers are R inputs, QSource entries are q inputs. Outputs must be
// disjoint from the inputs. The caller supplies the full-grid normalization.
template <class Source, class T>
void sum_unmatched_modes(const Matrix3 &lat, const std::vector<Vector3_Order<int>> &rs,
                         const std::vector<Vector3_Order<double>> &qs,
                         const std::vector<Source> &src, const std::vector<T *> &dst,
                         std::size_t elements, double scale);
}  // namespace librpa_int
