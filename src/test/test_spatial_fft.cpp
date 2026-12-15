#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <random>
#include <type_traits>
#include <vector>

#ifdef LIBRPA_TEST_GPU_FFT
#include "../math/fft_gpu/kernel.h"
#endif
#include "../math/spatial_fft.h"
#include "../utils/constants.h"

using namespace librpa_int;

namespace
{
using Z = std::complex<double>;
using Cell = std::array<int, 3>;
using Q = Vector3_Order<double>;
using R = Vector3_Order<int>;

// A strong adjacent field must not set the error floor of a weak one.
void check_independent_real_fields()
{
    const std::vector<R> cells{{0,0,0}, {1,0,0}, {-2,0,0}, {-1,0,0}};
    const std::vector<Q> qs{{0,0,0}, {0.25,0,0}, {-0.5,0,0}, {-0.25,0,0}};
    SpatialFFT fft(SpatialFFT::Kind::real_r_to_q, {4,1,1}, Matrix3::IDENTITY, qs);
    const double origin[] = {0, 1.e-9, 1.e-9, 0, 0, 0, 1.e-9};
    const double shifted[] = {1.e8, 0, 0, 1.e8, 1.e8, 0, 0};
    const double zero[7]{};
    const std::vector<const double *> src{origin, shifted, zero, zero};
    Z modes[4][7];
    assert(fft.r_to_q(cells, src, {modes[0], modes[1], modes[2], modes[3]}, 7, 1.));
    for (int k = 0; k < 4; ++k)
        for (int e = 0; e < 7; ++e)
        {
            const auto expected = origin[e] + std::polar(shifted[e], TWO_PI * qs[k].x);
            assert(std::abs(modes[k][e] - expected) <= 1.e-12 * std::abs(expected));
        }
}

// A subset of q owners, sparse R inputs and off-grid phases cannot
// assume a complete local mesh. Use analytic phases for both directions.
void check_unmatched_modes()
{
    const std::vector<R> cells{{1,0,0}, {-1,0,0}};
    const std::vector<Q> qs{{0.125,0,0}};
    const double x = 2., y = -1.;
    const Z a(2., 1.), b(-1., 3.);
    Z result;
    const std::vector<Z *> out{&result};
    const auto phase = std::polar(1., TWO_PI / 8);
    sum_unmatched_modes(Matrix3::IDENTITY, cells, qs,
                        std::vector<const double *>{&x, &y}, out, 1, 2.);
    assert(std::abs(result - 2. * (x * phase + y * std::conj(phase))) < 1.e-12);
    sum_unmatched_modes(Matrix3::IDENTITY, cells, qs,
                        std::vector<const Z *>{&a, &b}, out, 1, 1.);
    assert(std::abs(result - (a * phase + b * std::conj(phase))) < 1.e-12);
    const std::vector<SpatialFFT::QSource> input{{&a, true}};
    Z first, second;
    const std::vector<Z *> values{&first, &second};
    sum_unmatched_modes(Matrix3::IDENTITY, cells, qs, input, values, 1, 0.25);
    assert(std::abs(first - std::conj(a * phase) / 4.) < 1.e-12);
    assert(std::abs(second - std::conj(a) * phase / 4.) < 1.e-12);
}

template <class T, int ne = 37>
void check(Cell dims, double scale, [[maybe_unused]] std::size_t expected_gpu_batches)
{
    // Non-orthogonal lattice, independently shuffled real and reciprocal grids.
    const Matrix3 lat(2, 1, 0, 0, 3, 1, 1, 0, 4);
    std::vector<Q> fractional;
    std::vector<Q> qs;
    std::vector<R> cells;
    for (int i = 0; i < dims[0]; ++i)
        for (int j = 0; j < dims[1]; ++j)
            for (int k = 0; k < dims[2]; ++k)
            {
                const int a = i - dims[0] / 2, b = j - dims[1] / 2, c = k - dims[2] / 2;
                const double x = double(a) / dims[0], y = double(b) / dims[1],
                             z = double(c) / dims[2];
                fractional.emplace_back(x, y, z);
                cells.emplace_back(a, b, c);
            }

    std::mt19937 gen(19);
    std::shuffle(fractional.begin(), fractional.end(), gen);
    std::shuffle(cells.begin(), cells.end(), gen);
    // Solve lat * q_cart = q_frac explicitly. The reference phases below use
    // the original fractional coordinates, independent of the matrix routines.
    for (const auto &f : fractional)
        qs.emplace_back((12 * f.x - 4 * f.y + f.z) / 25, (f.x + 8 * f.y - 2 * f.z) / 25,
                        (-3 * f.x + f.y + 6 * f.z) / 25);
    const auto n = qs.size();
    const auto angle = [&](std::size_t k, std::size_t r) {
        const auto &f = fractional[k];
        const auto &cell = cells[r];
        return TWO_PI * (f.x * cell.x + f.y * cell.y + f.z * cell.z);
    };
    std::vector<std::array<T, ne>> field(n);
    std::vector<std::array<Z, ne>> modes(n), back(n);
    std::vector<const T*> input;
    std::vector<SpatialFFT::QSource> freq;
    std::vector<Z*> result, real_space;
    for (std::size_t i = 0; i < n; ++i)
    {
        for (int e = 0; e < ne; ++e)
        {
            auto sample = [&]() { return 2. * gen() / gen.max() - 1.; };
            if constexpr (std::is_same_v<T, double>)
                field[i][e] = sample();
            else
                field[i][e] = Z(sample(), sample());
        }
        input.push_back(field[i].data());
        result.push_back(modes[i].data());
        freq.push_back({modes[i].data(), false});
        real_space.push_back(back[i].data());
    }
    constexpr auto kind = std::is_same_v<T, double> ? SpatialFFT::Kind::real_r_to_q
                                                    : SpatialFFT::Kind::complex_r_to_q;
    SpatialFFT forward(kind, dims, lat, qs);
    assert(forward.available());
#ifdef LIBRPA_TEST_GPU_FFT
    const auto before_forward = spatial::completed_gpu_batches();
#endif
    assert(forward.r_to_q(cells, input, result, ne, scale));
#ifdef LIBRPA_TEST_GPU_FFT
    assert(spatial::completed_gpu_batches() - before_forward == expected_gpu_batches);
#endif
    for (std::size_t k = 0; k < n; ++k)
    {
        std::array<Z, ne> expected{};
        for (std::size_t r = 0; r < n; ++r)
        {
            const auto phase = std::polar(scale, angle(k, r));
            for (int e = 0; e < ne; ++e) expected[e] += phase * field[r][e];
        }
        for (int e = 0; e < ne; ++e) assert(std::abs(expected[e] - modes[k][e]) < 3.e-12);
    }
    SpatialFFT inverse(SpatialFFT::Kind::q_to_r, dims, lat, qs);
#ifdef LIBRPA_TEST_GPU_FFT
    const auto before_inverse = spatial::completed_gpu_batches();
#endif
    assert(inverse.q_to_r(cells, freq, real_space, ne));
#ifdef LIBRPA_TEST_GPU_FFT
    assert(spatial::completed_gpu_batches() - before_inverse == expected_gpu_batches);
#endif
    for (std::size_t r = 0; r < n; ++r)
    {
        std::array<Z, ne> expected{};
        for (std::size_t k = 0; k < n; ++k)
        {
            const auto phase = std::polar(1. / n, -angle(k, r));
            for (int e = 0; e < ne; ++e) expected[e] += phase * modes[k][e];
        }
        for (int e = 0; e < ne; ++e)
        {
            assert(std::abs(back[r][e] - expected[e]) < 1.e-12);
            assert(std::abs(back[r][e] - scale * field[r][e]) < 1.e-12);
        }
    }

    const auto saved = modes;
    // Gather a whole tile before scattering into the same buffers in R order.
    auto duplicate = cells;
    duplicate[0] = duplicate[1];
    assert(!inverse.q_to_r(duplicate, freq, result, ne));
    assert(modes == saved);
    assert(!forward.r_to_q(duplicate, input, result, ne, scale));
    assert(inverse.q_to_r(cells, freq, result, ne));
    for (std::size_t r = 0; r < n; ++r)
        for (int e = 0; e < ne; ++e)
            assert(std::abs(modes[r][e] - back[r][e]) < 1.e-12);
    const auto transformed = modes;
    cells.pop_back();
    input.pop_back();
    result.pop_back();
    assert(!forward.r_to_q(cells, input, result, ne, scale));
    assert(modes == transformed);
    const auto first_q = qs[0];
    qs[0] = qs[1];
    assert(!SpatialFFT(kind, dims, lat, qs).available());
    qs[0] = first_q;
    qs[0].x += 1.e-5;
    assert(!SpatialFFT(kind, dims, lat, qs).available());
    qs[0] = first_q;
    qs.pop_back();
    assert(!SpatialFFT(kind, dims, lat, qs).available());
}
}  // namespace

int main()
{
    check_independent_real_fields();
    check_unmatched_modes();
    // The last argument is the expected number of completed GPU batches
    // per direction in a GPU build. The first case has a partial second batch.
    check<double, 1027>({2, 4, 2}, 2., 2);
    check<Z, 1027>({2, 4, 2}, 1., 2);
    check<double>({8, 8, 8}, 2., 1);
    check<double>({3, 5, 7}, 1., 0);
    check<Z>({3, 4, 2}, 1., 0);
    check<Z>({6, 10, 3}, 1., 0);
    check<double>({9, 2, 1}, 2., 0);
    check<Z>({1, 1, 11}, 1., 0);
    check<Z>({4, 1, 1}, 1., 1);
    // The device kernel holds up to 1024 grid points. Both sides of
    // that boundary must still agree with the independent phase sum.
    check<double, 3>({16, 8, 8}, 2., 1);
    check<Z, 1>({16, 16, 8}, 1., 0);
    std::vector<Q> prime;
    for (int i = 0; i < 37; ++i) prime.emplace_back(i / 37., 0., 0.);
    assert(!SpatialFFT(SpatialFFT::Kind::q_to_r, {37, 1, 1}, Matrix3::IDENTITY, prime).available());
    std::cout << "Spatial FFT direct sums and round trips passed\n";
}
