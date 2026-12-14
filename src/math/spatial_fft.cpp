#include "spatial_fft.h"

#include <fftw3.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <type_traits>

namespace librpa_int
{
namespace
{
constexpr int width = 32;
constexpr std::size_t scratch_limit = 64 * 1024 * 1024;
std::mutex planner_mutex;
using Cell = std::array<int, 3>;

int index_on_grid(Cell v, const Cell &dims)
{
    int ix = 0;
    for (int i = 0; i < 3; ++i) ix = ix * dims[i] + (v[i] % dims[i] + dims[i]) % dims[i];
    return ix;
}
}  // namespace

struct SpatialFFT::Plan
{
    Kind kind;
    Cell dims;
    int n, threads;
    std::vector<int> q_index;
    std::vector<bool> conjugate;
    std::size_t stride;
    std::unique_ptr<double, decltype(&fftw_free)> buffers{nullptr, &fftw_free};
    fftw_plan handle = nullptr;

    Plan(Kind direction, Cell shape, int size) : kind(direction), dims(shape), n(size) {}
    ~Plan()
    {
        if (handle)
        {
            std::lock_guard<std::mutex> lock(planner_mutex);
            fftw_destroy_plan(handle);
        }
    }

    bool prepare(const Matrix3 &lat, const std::vector<Vector3_Order<double>> &qs)
    {
        const bool real = kind == Kind::real_r_to_q;
        std::vector<bool> seen(n);
        for (const auto &q : qs)
        {
            const auto f = (lat * q).to_array();
            Cell mode;
            for (int d = 0; d < 3; ++d)
            {
                const double x = f[d] * dims[d];
                if (!std::isfinite(x) || std::abs(x) > std::numeric_limits<int>::max() ||
                    std::abs(x - std::round(x)) > 1.e-12)
                    return false;
                mode[d] = static_cast<int>(std::round(x));
            }
            int k = index_on_grid(mode, dims);
            if (seen[k]) return false;
            seen[k] = true;
            if (real)
            {
                // r2c has the negative exponent. For the positive phase use
                // conj(F(q)) if stored, otherwise read F(-q) directly.
                const bool stored = k % dims[2] <= dims[2] / 2;
                conjugate.push_back(stored);
                if (!stored) k = index_on_grid({-mode[0], -mode[1], -mode[2]}, dims);
                k = (k / dims[2]) * (dims[2] / 2 + 1) + k % dims[2];
            }
            q_index.push_back(k);
        }
        const int output = real ? dims[0] * dims[1] * (dims[2] / 2 + 1) : n;
        stride = std::size_t(width) * ((real ? 1 : 2) * n + 2 * output);
        threads =
            std::min<std::size_t>(omp_get_max_threads(), scratch_limit / (sizeof(double) * stride));
        if (!threads) return false;
        buffers.reset(fftw_alloc_real(threads * stride));
        if (!buffers) return false;
        // Each worker starts on the same alignment boundary as the planner.
        auto *in = buffers.get();
        auto *out = reinterpret_cast<fftw_complex *>(in + (real ? 1 : 2) * n * width);
        std::lock_guard<std::mutex> lock(planner_mutex);
        if (real)
            handle = fftw_plan_many_dft_r2c(3, dims.data(), width, in, nullptr, width, 1, out,
                                            nullptr, width, 1, FFTW_ESTIMATE);
        else
            handle = fftw_plan_many_dft(3, dims.data(), width, reinterpret_cast<fftw_complex *>(in),
                                        nullptr, width, 1, out, nullptr, width, 1,
                                        kind == Kind::q_to_r ? FFTW_FORWARD : FFTW_BACKWARD,
                                        FFTW_ESTIMATE);
        return handle != nullptr;
    }

    template <class Source, class Destination>
    bool run(const Cells &rs, const std::vector<Source> &src, const std::vector<Destination> &dst,
             std::size_t elements, double scale)
    {
        constexpr bool real = std::is_same_v<Source, const double *>;
        const bool q_to_r = kind == Kind::q_to_r;
        if (rs.size() != q_index.size() || src.size() != rs.size() || dst.size() != rs.size())
            return false;
        std::vector<int> r_index;
        std::vector<bool> seen(n);
        for (const auto &r : rs)
        {
            const auto cell = r.to_array();
            for (int d = 0; d < 3; ++d)
                if (cell[d] < -dims[d] || cell[d] > dims[d]) return false;
            const int k = index_on_grid(cell, dims);
            if (seen[k]) return false;
            seen[k] = true;
            r_index.push_back(k);
        }
        const auto &from = q_to_r ? q_index : r_index;
        const auto &to = q_to_r ? r_index : q_index;
        if (!elements) return true;
        const std::size_t count = std::min<std::size_t>(threads, 1 + (elements - 1) / width);
#pragma omp parallel for schedule(static) num_threads(count)
        for (std::size_t e = 0; e < elements; e += width)
        {
            const int len = std::min<std::size_t>(elements - e, width);
            auto *in = buffers.get() + omp_get_thread_num() * stride;
            auto *out = reinterpret_cast<fftw_complex *>(in + (real ? 1 : 2) * n * width);
            if (len < width) std::fill_n(in, (real ? 1 : 2) * n * width, 0.);
            for (int a = 0; a < n; ++a)
            {
                auto *target = in + (real ? 1 : 2) * from[a] * width;
                if constexpr (real)
                    std::copy_n(src[a] + e, len, target);
                else if constexpr (std::is_same_v<Source, QSource>)
                {
                    const auto &q = src[a];
                    if (!q.data)
                        std::fill_n(target, 2 * len, 0.);
                    else if (q.conjugate)
                        for (int k = 0; k < len; ++k)
                        {
                            target[2 * k] = q.data[e + k].real();
                            target[2 * k + 1] = -q.data[e + k].imag();
                        }
                    else
                        std::copy_n(reinterpret_cast<const double *>(q.data + e), 2 * len, target);
                }
                else
                    std::copy_n(reinterpret_cast<const double *>(src[a] + e), 2 * len, target);
            }
            if constexpr (real)
                fftw_execute_dft_r2c(handle, in, out);
            else
                fftw_execute_dft(handle, reinterpret_cast<fftw_complex *>(in), out);
            for (int b = 0; b < n; ++b)
            {
                const auto *values = out + to[b] * width;
                const double imag = real && conjugate[b] ? -scale : scale;
                if constexpr (std::is_same_v<Destination, double *>)
                    for (int k = 0; k < len; ++k) dst[b][e + k] = scale * values[k][0];
                else
                    for (int k = 0; k < len; ++k)
                        dst[b][e + k] = Z(scale * values[k][0], imag * values[k][1]);
            }
        }
        return true;
    }
};

SpatialFFT::SpatialFFT(Kind kind, const Cell &period, const Matrix3 &lat,
                       const std::vector<Vector3_Order<double>> &qs)
{
    // Bound grid indices, FFTW strides and the minimum one-thread scratch.
    int n = 1;
    for (int d : period)
    {
        if (d <= 0 || d > int(scratch_limit / (4 * width * sizeof(double))) / n) return;
        n *= d;
    }
    if (n < 2 || qs.size() != std::size_t(n)) return;
    auto plan = std::make_unique<Plan>(kind, period, n);
    if (plan->prepare(lat, qs)) plan_ = std::move(plan);
}
SpatialFFT::~SpatialFFT() = default;
std::size_t SpatialFFT::scratch_bytes() const
{
    return plan_ ? plan_->stride * plan_->threads * sizeof(double) : 0;
}
template <class T>
bool SpatialFFT::r_to_q(const Cells &rs, const std::vector<const T *> &src,
                        const std::vector<Z *> &dst, std::size_t elements, double scale)
{
    constexpr auto kind = std::is_same_v<T, double> ? Kind::real_r_to_q : Kind::complex_r_to_q;
    return plan_ && plan_->kind == kind && plan_->run(rs, src, dst, elements, scale);
}
template bool SpatialFFT::r_to_q(const Cells &, const std::vector<const double *> &,
                                 const std::vector<Z *> &, std::size_t, double);
template bool SpatialFFT::r_to_q(const Cells &, const std::vector<const Z *> &,
                                 const std::vector<Z *> &, std::size_t, double);

bool SpatialFFT::q_to_r_real(const Cells &rs, const std::vector<QSource> &src,
                             const std::vector<double *> &dst, std::size_t elements)
{
    return plan_ && plan_->kind == Kind::q_to_r &&
           plan_->run(rs, src, dst, elements, 1. / plan_->n);
}

bool SpatialFFT::q_to_r(const Cells &rs, const std::vector<const Z *> &src,
                        const std::vector<Z *> &dst, std::size_t elements)
{
    return plan_ && plan_->kind == Kind::q_to_r &&
           plan_->run(rs, src, dst, elements, 1. / plan_->n);
}
}  // namespace librpa_int
