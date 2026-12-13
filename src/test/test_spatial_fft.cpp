#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <random>
#include <type_traits>
#include <vector>

#include "../math/spatial_fft.h"
#include "../utils/constants.h"

using namespace librpa_int;

namespace
{
using Z = std::complex<double>;
using Cell = std::array<int, 3>;
using Q = Vector3_Order<double>;
using R = Vector3_Order<int>;

template <class T>
void check(Cell dims, double scale)
{
    // Non-orthogonal lattice, independently shuffled real and reciprocal grids.
    Matrix3 lat(1, 1, 0, 1, 0, 1, 0, 1, 1);
    std::vector<Q> qs;
    std::vector<R> cells;
    for (int i = 0; i < dims[0]; ++i)
        for (int j = 0; j < dims[1]; ++j)
            for (int k = 0; k < dims[2]; ++k)
            {
                const int a = i - dims[0] / 2, b = j - dims[1] / 2, c = k - dims[2] / 2;
                const double x = double(a) / dims[0], y = double(b) / dims[1],
                             z = double(c) / dims[2];
                qs.emplace_back((x + y - z) / 2, (x + z - y) / 2, (y + z - x) / 2);
                cells.emplace_back(a, b, c);
            }

    std::mt19937 gen(19);
    std::shuffle(qs.begin(), qs.end(), gen);
    std::shuffle(cells.begin(), cells.end(), gen);
    const auto n = qs.size();
    constexpr int ne = 37;  // Exercise a partial final tile.
    std::vector<std::array<T, ne>> field(n);
    std::vector<std::array<Z, ne>> modes(n), back(n);
    std::vector<const T*> input;
    std::vector<const Z*> freq;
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
        freq.push_back(modes[i].data());
        real_space.push_back(back[i].data());
    }
    constexpr auto kind = std::is_same_v<T, double> ? SpatialFFT::Kind::real_r_to_q
                                                    : SpatialFFT::Kind::complex_r_to_q;
    SpatialFFT forward(kind, dims, lat, qs);
    assert(forward.available());
    assert(forward.r_to_q(cells, input, result, ne, scale));
    for (std::size_t k = 0; k < n; ++k)
    {
        std::array<Z, ne> expected{};
        for (std::size_t r = 0; r < n; ++r)
        {
            const auto phase = std::polar(scale, TWO_PI * (qs[k] * (cells[r] * lat)));
            for (int e = 0; e < ne; ++e) expected[e] += phase * field[r][e];
        }
        for (int e = 0; e < ne; ++e) assert(std::abs(expected[e] - modes[k][e]) < 3.e-12);
    }
    SpatialFFT inverse(SpatialFFT::Kind::q_to_r, dims, lat, qs);
    assert(inverse.q_to_r(cells, freq, real_space, ne));
    for (std::size_t r = 0; r < n; ++r)
        for (int e = 0; e < ne; ++e) assert(std::abs(back[r][e] - scale * field[r][e]) < 1.e-12);

    const auto saved = modes;
    auto duplicate = cells;
    duplicate[0] = duplicate[1];
    assert(!forward.r_to_q(duplicate, input, result, ne, scale));
    cells.pop_back();
    assert(!forward.r_to_q(cells, input, result, ne, scale));
    assert(modes == saved);
    qs[0] = qs[1];
    assert(!SpatialFFT(kind, dims, lat, qs).available());
    qs[0].x += 1.e-5;
    assert(!SpatialFFT(kind, dims, lat, qs).available());
    qs.pop_back();
    assert(!SpatialFFT(kind, dims, lat, qs).available());
}
}  // namespace

int main()
{
    check<double>({8, 8, 8}, 2.);
    check<double>({3, 5, 7}, 1.);
    check<Z>({3, 4, 2}, 1.);
    check<Z>({4, 1, 1}, 1.);
    std::cout << "Spatial FFT direct sums and round trips passed\n";
}
