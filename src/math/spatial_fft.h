#pragma once

#include <array>
#include <complex>
#include <memory>
#include <optional>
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

    // Infer a complete Cartesian product in fractional coordinates, modulo
    // reciprocal lattice vectors. A single common shift and any order are valid.
    static std::optional<std::array<int, 3>> mesh_period(
        const std::vector<Vector3_Order<double>> &points);

    SpatialFFT(Kind kind, const std::array<int, 3> &period, const Matrix3 &lat,
               const std::vector<Vector3_Order<double>> &qs);
    ~SpatialFFT();
    std::size_t scratch_bytes() const;

    // Missing inputs are zero. Only the requested outputs are scattered.
    // The inverse always normalizes by the full period, even for a subset.
    template <class T>
    void r_to_q(const Cells &rs, const std::vector<const T *> &src, const std::vector<Z *> &dst,
                std::size_t elements, double scale);
    // Coulomb blocks can be sparse in q. Read a missing block as zero and
    // conjugate time-reversal partners while packing the worker's tile.
    struct QSource
    {
        const Z *data;
        bool conjugate;
    };
    void q_to_r_real(const Cells &rs, const std::vector<QSource> &src,
                     const std::vector<double *> &dst, std::size_t elements);
    // A complete tile is gathered before any scatter. The destination may
    // reuse the same distinct full blocks at identical element offsets.
    // Partial overlaps between different tiles are not supported.
    // scale multiplies the normalized inverse (use N for preweighted input).
    void q_to_r(const Cells &rs, const std::vector<QSource> &src, const std::vector<Z *> &dst,
                std::size_t elements, double scale = 1.);
    // Column-major BLACS staging buffers have shape (local k or R, elements).
    void q_to_r_interleaved(const Cells &rs, const Z *src, Z *dst,
                            std::size_t elements, double scale);
};

}  // namespace librpa_int
