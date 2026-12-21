#include "spatial_fft.h"

#include "../utils/constants.h"
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace librpa_int
{
namespace
{
constexpr int tile = 32;
constexpr std::size_t scratch_limit = 64 * 1024 * 1024;
struct Value
{
    double re, im;
};
using Cell = std::array<int, 3>;

int index_on_grid(Cell v, const Cell &dims)
{
    int ix = 0;
    for (int i = 0; i < 3; ++i)
    {
        const int rem = v[i] % dims[i];
        ix = ix * dims[i] + (rem < 0 ? rem + dims[i] : rem);
    }
    return ix;
}

// Bluestein reduces an axis with a large prime factor to a power-of-two
// convolution. Its chirp and transformed kernel are shared by all tiles.
struct Chirp
{
    using Z = std::complex<double>;
    std::vector<Z> phase, kernel, roots;

    void radix2(Z *a, bool inverse) const
    {
        const std::size_t n = kernel.size();
        for (std::size_t i = 1, j = 0; i < n; ++i)
        {
            std::size_t bit = n / 2;
            for (; j & bit; bit /= 2) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(a[i], a[j]);
        }
        for (std::size_t len = 2; len <= n; len *= 2)
            for (std::size_t base = 0; base < n; base += len)
                for (std::size_t k = 0; k < len / 2; ++k)
                {
                    Z w = roots[k * (n / len)];
                    const Z x = a[base + k];
                    const Z y = a[base + k + len / 2] * (inverse ? std::conj(w) : w);
                    a[base + k] = x + y;
                    a[base + k + len / 2] = x - y;
                }
    }

    Chirp(std::size_t length, double sign)
    {
        std::size_t n = 1;
        while (n < 2 * length - 1) n *= 2;
        kernel.resize(n);
        for (std::size_t i = 0; i < n / 2; ++i)
            roots.push_back(std::polar(1., -TWO_PI * i / n));
        for (std::size_t i = 0; i < length; ++i)
        {
            phase.push_back(std::polar(1., sign * TWO_PI * (i * i % (2 * length)) / (2 * length)));
            kernel[i] = std::conj(phase.back()) / double(n);
            if (i) kernel[n - i] = kernel[i];
        }
        radix2(kernel.data(), false);
    }

    void apply(Value *a, std::size_t step, Z *work) const
    {
        for (std::size_t i = 0; i < phase.size(); ++i)
            work[i] = Z(a[i * step].re, a[i * step].im) * phase[i];
        std::fill(work + phase.size(), work + kernel.size(), Z{});
        radix2(work, false);
        for (std::size_t i = 0; i < kernel.size(); ++i) work[i] *= kernel[i];
        radix2(work, true);
        for (std::size_t i = 0; i < phase.size(); ++i)
        {
            const Z z = work[i] * phase[i];
            a[i * step] = {z.real(), z.imag()};
        }
    }
};
}  // namespace

struct SpatialFFT::Plan
{
    Kind kind;
    Cell dims;
    int n, threads = 1;
    // q_frac = mode / dims + shift. A common offset needs one FFT,
    // with a phase on the actual R representatives, before or after it.
    struct Grid
    {
        std::array<double, 3> shift;
        std::vector<std::pair<std::size_t, int>> modes;

        Value phase(const Vector3_Order<int> &r, double sign) const
        {
            // Drop whole cycles before multiplication by the rounded value of 2 pi.
            const double cycles = shift[0] * r.x + shift[1] * r.y + shift[2] * r.z;
            const double angle = sign * TWO_PI * std::remainder(cycles, 1.);
            return {std::cos(angle), std::sin(angle)};
        }
    };
    struct Mode
    {
        std::array<double, 3> shift;
        int index;
    };
    std::vector<Mode> modes;
    std::vector<Grid> grids;
    std::array<double, 3> grouped_extent{};
    std::size_t nq = 0, stride = 0, work_size = 0;
    std::vector<Z> work;
    std::vector<int> permutation;
    std::unique_ptr<Value[]> buffers;
    int lanes = tile;

    struct Stage
    {
        int radix, span, step;
        std::vector<Value> roots;
        std::unique_ptr<Chirp> chirp;
    };
    std::vector<Stage> stages;
    static constexpr int max_radix = 31;

    Plan(Kind direction, Cell shape, int size) : kind(direction), dims(shape), n(size) {}

    // Decimation in time along each axis. The input packing folds in
    // digit reversal, leaving the output in ordinary grid order.
    void prepare_axes()
    {
        permutation.resize(n);
        const double sign = kind == Kind::q_to_r ? -1. : 1.;
        int step = 1;
        for (int axis = 2; axis >= 0; --axis)
        {
            const int length = dims[axis];
            int rest = length;
            for (int r = 2; r <= max_radix; ++r)
                while (rest % r == 0) rest /= r;
            if (rest > 1)
            {
                std::unique_ptr<Chirp> chirp = std::make_unique<Chirp>(length, sign);
                work_size = std::max(work_size, chirp->kernel.size());
                stages.push_back({length, 1, step, {}, std::move(chirp)});
                for (int i = 0; i < n; ++i) permutation[i] += (i / step % length) * step;
                step *= length;
                continue;
            }
            for (int span = 1; span < length; )
            {
                int radix = 2;
                while ((length / span) % radix) ++radix;
                stages.push_back({radix, span, step, {}, nullptr});
                std::vector<Value> &roots = stages.back().roots;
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
    }

    static Value multiply(Value a, Value b)
    {
        return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
    }

    template <int width>
    static void butterfly(Value *a, Value *b, Value w)
    {
        for (int k = 0; k < width; ++k)
        {
            const Value u = a[k], v = multiply(b[k], w);
            a[k] = {u.re + v.re, u.im + v.im};
            b[k] = {u.re - v.re, u.im - v.im};
        }
    }

    template <int width>
    void execute(Value *data, Z *scratch, int len) const
    {
        for (const Stage &s : stages)
        {
            const int spacing = s.span * s.step;
            for (int base = 0; base < n; base += spacing * s.radix)
                for (int j = 0; j < spacing; ++j)
                {
                    const int phase = j / s.step;
                    Value *a = data + (base + j) * width;
                    if (s.chirp)
                    {
                        for (int k = 0; k < len; ++k)
                            s.chirp->apply(a + k, std::size_t(spacing) * width, scratch);
                        continue;
                    }
                    if (s.radix == 2)
                    {
                        butterfly<width>(a, a + spacing * width, s.roots[phase]);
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
                            const int k = std::size_t(phase + out * s.span) * in % (s.span * s.radix);
                            const Value *b = a + in * spacing * width;
                            for (int e = 0; e < width; ++e)
                            {
                                const Value z = multiply(b[e], s.roots[k]);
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

    void prepare(const Matrix3 &lat, const std::vector<Vector3_Order<double>> &qs)
    {
        nq = qs.size();
        modes.reserve(nq);
        bool may_split = false;
        for (std::size_t i = 0; i < nq; ++i)
        {
            const std::array<double, 3> f = (lat * qs[i]).to_array();
            Cell mode;
            std::array<double, 3> shift;
            for (int d = 0; d < 3; ++d)
            {
                const double x = f[d] * dims[d];
                if (!std::isfinite(x) || std::abs(x) > std::numeric_limits<int>::max())
                    throw std::invalid_argument("Invalid spatial FFT coordinate");
                const double nearest = std::round(x);
                const bool near_integer = std::abs(x - nearest) <= 1.e-12;
                mode[d] = static_cast<int>(near_integer ? nearest : std::floor(x));
                // Rounding selects the FFT mode. The residual still contributes to the phase at R.
                shift[d] = std::fma(f[d], double(dims[d]), -double(mode[d])) / dims[d];
            }
            if (i && shift != modes.front().shift) may_split = true;
            modes.push_back({shift, index_on_grid(mode, dims)});
        }
        prepare_axes();
        // Reserve space for an in-place inverse before the caller queries scratch_bytes().
        // Distinct shifts can require separate transforms for sufficiently large R.
        const std::size_t slots = n + (kind == Kind::q_to_r && may_split ? nq : 0);
        if (slots * tile * sizeof(Value) + work_size * sizeof(Z) > scratch_limit) lanes = 1;
        stride = slots * lanes;
        const std::size_t bytes = stride * sizeof(Value) + work_size * sizeof(Z);
        threads = omp_in_parallel() ? 1 : std::min<std::size_t>(
            omp_get_max_threads(), std::max<std::size_t>(1, scratch_limit / bytes));
        buffers.reset(new Value[threads * stride]);
        work.resize(threads * work_size);
    }

    void group_modes(const std::array<double, 3> &extent)
    {
        if (!grids.empty() && extent == grouped_extent) return;
        grids.clear();
        for (std::size_t i = 0; i < nq; ++i)
        {
            const Mode &mode = modes[i];
            // Bound the phase error in radians for every actual translation in this batch.
            std::vector<Grid>::iterator it =
                std::find_if(grids.begin(), grids.end(),
                             [&](const Grid &g)
                             {
                                 double bound = 0.;
                                 for (int d = 0; d < 3; ++d)
                                     bound += extent[d] * std::abs(mode.shift[d] - g.shift[d]);
                                 return TWO_PI * bound <= 1.e-12;
                             });
            if (it == grids.end())
            {
                grids.push_back({mode.shift, {}});
                it = grids.end() - 1;
            }
            it->modes.emplace_back(i, mode.index);
        }
        if (grids.empty()) grids.push_back({});
        grouped_extent = extent;
    }

    template <int width, bool interleaved, class Source, class Destination>
    void run(const Cells &rs, const std::vector<Source> &src, const std::vector<Destination> &dst,
             std::size_t elements, double scale)
    {
        constexpr bool inverse = std::is_same_v<Source, QSource>;
        if (src.size() != (inverse ? nq : rs.size()) || dst.size() != (inverse ? rs.size() : nq))
            throw std::invalid_argument("Inconsistent spatial FFT dimensions");
        if (!elements || dst.empty()) return;
        std::vector<int> r_index;
        r_index.reserve(rs.size());
        std::array<double, 3> extent{};
        for (const Vector3_Order<int> &r : rs)
        {
            const Cell cell = r.to_array();
            r_index.push_back(index_on_grid(cell, dims));
            for (int d = 0; d < 3; ++d) extent[d] = std::max(extent[d], std::abs(double(cell[d])));
        }
        group_modes(extent);

        struct Loader
        {
            const std::vector<Source> &src;
            std::size_t nq;
            Value operator()(std::size_t i, std::size_t e) const
            {
                if constexpr (std::is_same_v<Source, QSource>)
                {
                    const QSource &entry = src[i];
                    if (!entry.data) return {};
                    if constexpr (interleaved) e *= nq;
                    return {entry.data[e].real(),
                            entry.conjugate ? -entry.data[e].imag() : entry.data[e].imag()};
                }
                else if constexpr (std::is_same_v<Source, const double *>)
                    return {src[i][e], 0.};
                else
                    return {src[i][e].real(), src[i][e].imag()};
            }
        };
        const Loader load{src, nq};

        // Tiny meshes cost less than a worker wake-up. Keep the same FFT
        // and require at least one 8-cell, 16x16 block of work per worker.
        const std::size_t workers = std::max<std::size_t>(1, elements * n / 2048);
        const std::size_t count = std::min({std::size_t(threads), 1 + (elements - 1) / width, workers});
#pragma omp parallel for schedule(static) num_threads(count) if(count > 1)
        for (std::size_t e = 0; e < elements; e += width)
        {
            const int len = std::min<std::size_t>(elements - e, width);
            const std::size_t tid = std::size_t(omp_get_thread_num());
            Value *data = buffers.get() + tid * stride;
            Value *saved = data + std::size_t(n) * width;
            if (inverse && grids.size() > 1)
                for (std::size_t i = 0; i < nq; ++i)
                    for (int k = 0; k < len; ++k) saved[i * width + k] = load(i, e + k);

            for (const Grid &grid : grids)
            {
                const bool shifted = grid.shift != std::array<double, 3>{};
                std::fill(data, saved, Value{});
                // Pack independent fields. Intermediate zeros represent
                // screened cells and modes that belong to another rank.
                if constexpr (inverse)
                {
                    for (const std::pair<std::size_t, int> &mode_entry : grid.modes)
                    {
                        const std::size_t i = mode_entry.first;
                        const int mode = mode_entry.second;
                        Value *a = data + permutation[mode] * width;
                        for (int k = 0; k < len; ++k)
                        {
                            const Value z = grids.size() > 1 ? saved[i * width + k] : load(i, e + k);
                            a[k].re += z.re;
                            a[k].im += z.im;
                        }
                    }
                }
                else
                {
                    for (std::size_t i = 0; i < rs.size(); ++i)
                    {
                        Value *a = data + permutation[r_index[i]] * width;
                        const Value w = shifted ? grid.phase(rs[i], 1.) : Value{1., 0.};
                        for (int k = 0; k < len; ++k)
                        {
                            Value z = load(i, e + k);
                            if (shifted) z = multiply(z, w);
                            a[k].re += z.re;
                            a[k].im += z.im;
                        }
                    }
                }
                execute<width>(data, work_size ? work.data() + tid * work_size : nullptr, len);
                if constexpr (inverse)
                {
                    for (std::size_t i = 0; i < rs.size(); ++i)
                    {
                        const Value *v = data + r_index[i] * width;
                        const Value w = shifted ? grid.phase(rs[i], -1.) : Value{1., 0.};
                        for (int k = 0; k < len; ++k)
                        {
                            const Value z = shifted ? multiply(v[k], w) : v[k];
                            typename std::remove_pointer<Destination>::type &out =
                                dst[i][(e + k) * (interleaved ? rs.size() : 1)];
                            if (&grid == &grids.front()) out = {};
                            if constexpr (std::is_same_v<Destination, double *>) out += scale * z.re;
                            else out += Z(scale * z.re, scale * z.im);
                        }
                    }
                }
                else
                    for (const std::pair<std::size_t, int> &mode_entry : grid.modes)
                    {
                        const std::size_t i = mode_entry.first;
                        const int mode = mode_entry.second;
                        const Value *v = data + mode * width;
                        for (int k = 0; k < len; ++k)
                            dst[i][e + k] = Z(scale * v[k].re, scale * v[k].im);
                    }
            }
        }
    }

    template <bool interleaved = false, class Source, class Destination>
    void transform(Kind direction, const Cells &rs, const std::vector<Source> &src,
                   const std::vector<Destination> &dst, std::size_t elements, double scale)
    {
        if (direction != kind) throw std::invalid_argument("Inconsistent spatial FFT direction");
        if (lanes == tile) run<tile, interleaved>(rs, src, dst, elements, scale);
        else run<1, interleaved>(rs, src, dst, elements, scale);
    }
};

std::optional<std::array<int, 3>> SpatialFFT::mesh_period(
    const std::vector<Vector3_Order<double>> &points)
{
    if (points.empty() || points.size() > std::numeric_limits<int>::max()) return std::nullopt;
    const std::array<double, 3> origin = points.front().to_array();
    std::array<double, 3> step{1., 1., 1.};
    for (const Vector3_Order<double> &point : points)
    {
        const std::array<double, 3> p = point.to_array();
        for (int d = 0; d < 3; ++d)
        {
            const double delta = p[d] - origin[d];
            if (!std::isfinite(delta)) return std::nullopt;
            const double distance = std::abs(delta - std::round(delta));
            if (distance > 1.e-12) step[d] = std::min(step[d], distance);
        }
    }
    Cell dims;
    std::size_t remaining = points.size();
    for (int d = 0; d < 3; ++d)
    {
        const double count = std::round(1. / step[d]);
        if (count > remaining) return std::nullopt;
        dims[d] = static_cast<int>(count);
        if (remaining % dims[d]) return std::nullopt;
        remaining /= dims[d];
    }
    if (remaining != 1) return std::nullopt;
    std::vector<bool> seen(points.size());
    for (const Vector3_Order<double> &point : points)
    {
        const std::array<double, 3> p = point.to_array();
        Cell mode;
        for (int d = 0; d < 3; ++d)
        {
            const double delta = p[d] - origin[d];
            const double x = (delta - std::round(delta)) * dims[d];
            if (std::abs(x - std::round(x)) > 1.e-12) return std::nullopt;
            mode[d] = static_cast<int>(std::round(x));
        }
        const int index = index_on_grid(mode, dims);
        if (seen[index]) return std::nullopt;
        seen[index] = true;
    }
    return dims;
}

SpatialFFT::SpatialFFT(Kind kind, const Cell &period, const Matrix3 &lat,
                       const std::vector<Vector3_Order<double>> &qs)
{
    int n = 1;
    for (int d : period)
    {
        if (d <= 0 || d > std::numeric_limits<int>::max() / n)
            throw std::invalid_argument("Invalid spatial FFT period");
        n *= d;
    }
    plan_ = std::make_unique<Plan>(kind, period, n);
    plan_->prepare(lat, qs);
}
SpatialFFT::~SpatialFFT() = default;
std::size_t SpatialFFT::scratch_bytes() const
{
    return plan_->threads * (plan_->stride * sizeof(Value) + plan_->work_size * sizeof(Z));
}
template <class T>
void SpatialFFT::r_to_q(const Cells &rs, const std::vector<const T *> &src,
                        const std::vector<Z *> &dst, std::size_t elements, double scale)
{
    constexpr Kind kind = std::is_same_v<T, double> ? Kind::real_r_to_q : Kind::complex_r_to_q;
    plan_->transform(kind, rs, src, dst, elements, scale);
}
template void SpatialFFT::r_to_q(const Cells &, const std::vector<const double *> &,
                                 const std::vector<Z *> &, std::size_t, double);
template void SpatialFFT::r_to_q(const Cells &, const std::vector<const Z *> &,
                                 const std::vector<Z *> &, std::size_t, double);

void SpatialFFT::q_to_r_real(const Cells &rs, const std::vector<QSource> &src,
                             const std::vector<double *> &dst, std::size_t elements)
{
    plan_->transform(Kind::q_to_r, rs, src, dst, elements, 1. / plan_->n);
}

void SpatialFFT::q_to_r(const Cells &rs, const std::vector<QSource> &src,
                        const std::vector<Z *> &dst, std::size_t elements, double scale)
{
    plan_->transform(Kind::q_to_r, rs, src, dst, elements, scale / plan_->n);
}

void SpatialFFT::q_to_r_interleaved(const Cells &rs, const Z *src, Z *dst,
                                    std::size_t elements, double scale)
{
    std::vector<QSource> modes;
    std::vector<Z *> cells;
    for (std::size_t i = 0; i < plan_->nq; ++i) modes.push_back({src + i, false});
    for (std::size_t i = 0; i < rs.size(); ++i) cells.push_back(dst + i);
    plan_->transform<true>(Kind::q_to_r, rs, modes, cells, elements, scale / plan_->n);
}
}  // namespace librpa_int
