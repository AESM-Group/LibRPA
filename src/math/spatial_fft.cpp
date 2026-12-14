#include "spatial_fft.h"

#include "fft_gpu/kernel.h"
#include "../utils/constants.h"
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <type_traits>

namespace librpa_int
{
namespace
{
constexpr int width = 32;
constexpr std::size_t scratch_limit = 64 * 1024 * 1024;
using spatial::Value;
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
    int n, threads = 1;
    std::vector<int> q_index;
    std::vector<int> permutation, opposite;
    std::unique_ptr<Value[]> buffers;
    std::size_t capacity = 0;
#ifdef LIBRPA_ENABLE_GPU_FFT
    spatial::DeviceBuffer device;
    int root_count = 0;
#endif

    struct Stage
    {
        int radix, span, step;
        std::vector<Value> roots;
    };
    std::vector<Stage> stages;
    static constexpr int max_radix = 31;

    Plan(Kind direction, Cell shape, int size) : kind(direction), dims(shape), n(size) {}

    // Decimation in time along each axis. The input packing folds in
    // digit reversal, leaving the output in ordinary grid order.
    bool prepare_axes()
    {
        permutation.resize(n);
        const double sign = kind == Kind::q_to_r ? -1. : 1.;
        int step = 1;
        for (int axis = 2; axis >= 0; --axis)
        {
            const int length = dims[axis];
            for (int span = 1; span < length; )
            {
                int radix = 2;
                while (radix <= max_radix && (length / span) % radix) ++radix;
                if (radix > max_radix) return false;
                stages.push_back({radix, span, step, {}});
                auto &roots = stages.back().roots;
                for (int k = 0; k < span * radix; ++k)
                {
                    const double angle = sign * TWO_PI * k / (span * radix);
                    roots.push_back({std::cos(angle), std::sin(angle)});
                }
                for (int i = 0; i < n; ++i)
                {
                    const int digit = (i / step % length) / (length / (span * radix)) % radix;
                    permutation[i] += step * span * digit;
                }
                span *= radix;
            }
            step *= length;
        }
        return true;
    }

    static Value multiply(Value a, Value b)
    {
        return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
    }

    static void butterfly(Value *a, Value *b, Value w)
    {
        for (int k = 0; k < width; ++k)
        {
            const Value u = a[k], v = multiply(b[k], w);
            a[k] = {u.re + v.re, u.im + v.im};
            b[k] = {u.re - v.re, u.im - v.im};
        }
    }

    void execute(Value *data) const
    {
        for (const auto &s : stages)
        {
            const int spacing = s.span * s.step;
            for (int base = 0; base < n; base += spacing * s.radix)
                for (int j = 0; j < spacing; ++j)
                {
                    const int phase = j / s.step;
                    auto *a = data + (base + j) * width;
                    if (s.radix == 2)
                    {
                        butterfly(a, a + spacing * width, s.roots[phase]);
                        continue;
                    }
                    // Small odd prime factors. Combine the stage twiddle
                    // and the radix DFT in a single root lookup.
                    Value tmp[max_radix][width];
                    for (int out = 0; out < s.radix; ++out)
                    {
                        std::copy_n(a, width, tmp[out]);
                        for (int in = 1; in < s.radix; ++in)
                        {
                            const int k = (phase + out * s.span) * in % (s.span * s.radix);
                            const auto *b = a + in * spacing * width;
                            for (int e = 0; e < width; ++e)
                            {
                                const auto z = multiply(b[e], s.roots[k]);
                                tmp[out][e].re += z.re;
                                tmp[out][e].im += z.im;
                            }
                        }
                    }
                    for (int out = 0; out < s.radix; ++out)
                        std::copy_n(tmp[out], width, a + out * spacing * width);
                }
        }
    }

    bool prepare(const Matrix3 &lat, const std::vector<Vector3_Order<double>> &qs)
    {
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
            q_index.push_back(k);
            if (kind == Kind::real_r_to_q)
                opposite.push_back(index_on_grid({-mode[0], -mode[1], -mode[2]}, dims));
        }
        if (!prepare_axes()) return false;
#ifdef LIBRPA_ENABLE_GPU_FFT
        if ((n & (n - 1)) == 0 && n <= 1024)
        {
            // The longest power-of-two axis contains all smaller roots.
            const auto &roots = std::max_element(stages.begin(), stages.end(),
                [](const Stage &a, const Stage &b) { return a.roots.size() < b.roots.size(); })->roots;
            root_count = static_cast<int>(roots.size());
            capacity = std::size_t(n) * 1024;
            device.allocate(capacity, roots.data(), root_count);
            return true;
        }
#endif
        const auto stride = std::size_t(width) * n;
        threads = std::min<std::size_t>(omp_get_max_threads(), scratch_limit / (sizeof(Value) * stride));
        if (!threads) return false;
        capacity = threads * stride;
        buffers.reset(new (std::nothrow) Value[capacity]);
        return bool(buffers);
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
        // Two real fields share one complex transform. For H = FFT(A+iB),
        // H(k) and conj(H(-k)) give twice FFT(A) by addition and twice
        // i FFT(B) by subtraction, including the self-inverse modes.
        constexpr int fields = real ? 2 : 1;
        const auto pack = [&](Value *data, std::size_t e, int lanes, int len, int a) {
            auto *target = data + permutation[from[a]] * lanes;
            if constexpr (real)
            {
                for (int k = 0; k < len / 2; ++k)
                    target[k] = {src[a][e + 2 * k], src[a][e + 2 * k + 1]};
                if (len % 2) target[len / 2] = {src[a][e + len - 1], 0.};
            }
            else
            {
                const auto q = [&]() -> QSource {
                    if constexpr (std::is_same_v<Source, QSource>) return src[a];
                    else return {src[a], false};
                }();
                for (int k = 0; k < len; ++k)
                {
                    const auto z = q.data ? q.data[e + k] : Z{};
                    target[k] = {z.real(), q.conjugate ? -z.imag() : z.imag()};
                }
            }
            std::fill(target + (len + fields - 1) / fields, target + lanes, Value{});
        };
        const auto unpack = [&](const Value *data, std::size_t e, int lanes, int len, int b) {
            const auto *v = data + to[b] * lanes;
            if constexpr (real)
            {
                const auto *w = data + opposite[b] * lanes;
                for (int k = 0; k < (len + 1) / 2; ++k)
                {
                    dst[b][e + 2 * k] = (scale * 0.5) * Z(v[k].re + w[k].re, v[k].im - w[k].im);
                    if (2 * k + 1 < len)
                        dst[b][e + 2 * k + 1] = (scale * 0.5) * Z(v[k].im + w[k].im, w[k].re - v[k].re);
                }
            }
            else
            {
                for (int k = 0; k < len; ++k)
                    if constexpr (std::is_same_v<Destination, double *>)
                        dst[b][e + k] = scale * v[k].re;
                    else
                        dst[b][e + k] = Z(scale * v[k].re, scale * v[k].im);
            }
        };
#ifdef LIBRPA_ENABLE_GPU_FFT
        if (device.data)
        {
            for (std::size_t e = 0; e < elements; )
            {
                const int len = std::min<std::size_t>(capacity / n * fields, elements - e);
                const int lanes = (len + fields - 1) / fields;
#pragma omp parallel for schedule(static)
                for (int a = 0; a < n; ++a) pack(device.host, e, lanes, len, a);
                device.transform(lanes, dims[0], dims[1], dims[2], root_count);
#pragma omp parallel for schedule(static)
                for (int b = 0; b < n; ++b) unpack(device.host, e, lanes, len, b);
                e += len;
            }
            return true;
        }
#endif
        constexpr int tile = fields * width;
        const std::size_t count = std::min<std::size_t>(threads, 1 + (elements - 1) / tile);
#pragma omp parallel for schedule(static) num_threads(count)
        for (std::size_t e = 0; e < elements; e += tile)
        {
            const int len = std::min<std::size_t>(elements - e, tile);
            auto *data = buffers.get() + std::size_t(omp_get_thread_num()) * width * n;
            for (int a = 0; a < n; ++a) pack(data, e, width, len, a);
            execute(data);
            for (int b = 0; b < n; ++b) unpack(data, e, width, len, b);
        }
        return true;
    }
};

SpatialFFT::SpatialFFT(Kind kind, const Cell &period, const Matrix3 &lat,
                       const std::vector<Vector3_Order<double>> &qs)
{
    // Bound grid indices and the minimum one-thread scratch.
    int n = 1;
    for (int d : period)
    {
        if (d <= 0 || d > int(scratch_limit / (width * sizeof(Value))) / n) return;
        n *= d;
    }
    if (n < 2 || qs.size() != std::size_t(n)) return;
    auto plan = std::make_unique<Plan>(kind, period, n);
    if (plan->prepare(lat, qs)) plan_ = std::move(plan);
}
SpatialFFT::~SpatialFFT() = default;
std::size_t SpatialFFT::scratch_bytes() const
{
    return plan_ ? plan_->capacity * sizeof(Value) : 0;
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
