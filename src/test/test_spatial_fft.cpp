#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <limits>
#include <type_traits>
#include <vector>

#include "../math/spatial_fft.h"
#include "../core/bvk_fft.h"
#include "../utils/constants.h"

using namespace librpa_int;

namespace
{
using Z = std::complex<double>;
using Cell = std::array<int, 3>;
using Q = Vector3_Order<double>;
using R = Vector3_Order<int>;

void check_local_interleaved_inverse()
{
    // Unequal local k/R counts and a partial last tile. The negative sign
    // models the occupied Green function with k weights already applied.
    const std::vector<Q> ks{{.125,0,0}, {-.375,0,0}, {.375,0,0}};
    const std::vector<R> rs{{-1,0,0}, {2,0,0}};
    constexpr int elements = 39;
    std::vector<Z> input(ks.size() * elements), output(rs.size() * elements);
    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = Z(std::sin(.12 * i), std::cos(.43 * i));
    SpatialFFT fft(SpatialFFT::Kind::q_to_r, {4,1,1}, Matrix3::IDENTITY, ks);
    fft.q_to_r_interleaved(rs, input.data(), output.data(), elements, -4.);
    for (int e = 0; e < elements; ++e)
        for (std::size_t i = 0; i < rs.size(); ++i)
        {
            Z expected{};
            for (std::size_t j = 0; j < ks.size(); ++j)
                expected -= std::polar(1., -TWO_PI * (ks[j] * rs[i])) * input[e * ks.size() + j];
            assert(std::abs(output[e * rs.size() + i] - expected) < 1.e-12);
        }
}

void check_fractional_mesh()
{
    const Cell expected{2, 3, 1};
    const std::vector<Q> ks{{.75, 0., 0.}, {.25, 1./3, 0.}, {-.25, -1./3, 0.},
                            {.25, 0., 0.}, {-.25, 1./3, 0.}, {.25, 2./3, 0.}};
    assert(SpatialFFT::mesh_period(ks) == expected);
    assert(!SpatialFFT::mesh_period({}));
    assert(!SpatialFFT::mesh_period({{0,0,0}, {.5,0,0}, {1,0,0}, {1.5,0,0}}));
    assert(!SpatialFFT::mesh_period({{0,0,0}, {.5,.5,0}}));
    assert(!SpatialFFT::mesh_period({{0,0,0}, {.2,0,0}, {.5,0,0}}));
}

template <class Matrix>
void check_bvk_projection(const std::vector<Q> &ks)
{
    // R = +2 and R = -2 are both images of the same BvK translation; their
    // phases must be averaged with equal weight.
    const std::vector<R> rs{{0,0,0}, {1,0,0}, {2,0,0}};
    const AtomPairBvKRemap<atom_t> remap(std::map<atom_t, Q>{{0,{0,0,0}}}, rs,
                                         {4,1,1}, Matrix3::IDENTITY);
    assert(remap.at({0,0}).at(rs.back()).size() == 2);
    std::map<R, Matrix> blocks;
    for (const R &r : rs)
    {
        Matrix &block = blocks[r];
        block = Matrix(3, 13, r.x ? MAJOR::COL : MAJOR::ROW);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 13; ++j)
            {
                block(i,j) = i + j * .2 + r.x;
                if constexpr (std::is_same_v<Matrix, Matz>) block(i,j) += Z(0., i - r.x);
            }
    }
    const Matrix boundary = blocks.at(rs.back()).copy();
    constexpr SpatialFFT::Kind kind =
        std::is_same_v<Matrix, Matd> ? SpatialFFT::Kind::real_r_to_q
                                     : SpatialFFT::Kind::complex_r_to_q;
    SpatialFFT fft(kind, *SpatialFFT::mesh_period(ks), Matrix3::IDENTITY, ks);
    std::map<std::pair<atom_t, int>, Matz> result;
    project_bvk_pair(fft, remap, {0,0}, blocks, 3, 13, 4, result);
    for (int ik = 0; ik < 4; ++ik)
    {
        const Matz &out = result.at({0,ik});
        assert(out.is_row_major());
        const double angle = TWO_PI * ks[ik].x;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 13; ++j)
            {
                assert(blocks.at(rs.back())(i,j) == boundary(i,j));
                const Z ref = blocks.at(rs[0])(i,j) + std::polar(1., angle) * blocks.at(rs[1])(i,j)
                            + std::cos(2 * angle) * boundary(i,j);
                assert(std::abs(out(i,j) - ref) < 1.e-12);
            }
    }
}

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
    fft.r_to_q(cells, src, {modes[0], modes[1], modes[2], modes[3]}, 7, 1.);
    for (int k = 0; k < 4; ++k)
        for (int e = 0; e < 7; ++e)
        {
            const Z expected = origin[e] + std::polar(shifted[e], TWO_PI * qs[k].x);
            assert(std::abs(modes[k][e] - expected) <= 1.e-12 * std::abs(expected));
        }
}

// A subset of q owners, sparse R inputs and off-grid phases cannot
// assume a complete local mesh. Use analytic phases for both directions.
void check_sparse_shifted_fft()
{
    const std::vector<R> cells{{1,0,0}, {-1,0,0}};
    const std::vector<Q> qs{{0.125,0,0}};
    const double x = 2., y = -1.;
    const Z a(2., 1.), b(-1., 3.);
    Z result;
    const std::vector<Z *> out{&result};
    const Z phase = std::polar(1., TWO_PI / 8);
    SpatialFFT real(SpatialFFT::Kind::real_r_to_q, {4,1,1}, Matrix3::IDENTITY, qs);
    real.r_to_q(cells, std::vector<const double *>{&x, &y}, out, 1, 2.);
    assert(std::abs(result - 2. * (x * phase + y * std::conj(phase))) < 1.e-12);
    SpatialFFT forward(SpatialFFT::Kind::complex_r_to_q, {4,1,1}, Matrix3::IDENTITY, qs);
    forward.r_to_q(cells, std::vector<const Z *>{&a, &b}, out, 1, 1.);
    assert(std::abs(result - (a * phase + b * std::conj(phase))) < 1.e-12);
    const std::vector<SpatialFFT::QSource> input{{&a, true}};
    Z first, second;
    const std::vector<Z *> values{&first, &second};
    SpatialFFT inverse(SpatialFFT::Kind::q_to_r, {4,1,1}, Matrix3::IDENTITY, qs);
    inverse.q_to_r(cells, input, values, 1);
    assert(std::abs(first - std::conj(a * phase) / 4.) < 1.e-12);
    assert(std::abs(second - std::conj(a) * phase / 4.) < 1.e-12);
}

template <class T, int ne = 37>
void check(Cell dims, double scale)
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
    for (const Q &f : fractional)
        qs.emplace_back((12 * f.x - 4 * f.y + f.z) / 25, (f.x + 8 * f.y - 2 * f.z) / 25,
                        (-3 * f.x + f.y + 6 * f.z) / 25);
    const std::size_t n = qs.size();
    std::function<double(std::size_t, std::size_t)> angle = [&](std::size_t k, std::size_t r) {
        const Q &f = fractional[k];
        const R &cell = cells[r];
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
            std::function<double()> sample = [&]() { return 2. * gen() / gen.max() - 1.; };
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
    constexpr SpatialFFT::Kind kind =
        std::is_same_v<T, double> ? SpatialFFT::Kind::real_r_to_q
                                  : SpatialFFT::Kind::complex_r_to_q;
    SpatialFFT forward(kind, dims, lat, qs);
    forward.r_to_q(cells, input, result, ne, scale);
    for (std::size_t k = 0; k < n; ++k)
    {
        std::array<Z, ne> expected{};
        for (std::size_t r = 0; r < n; ++r)
        {
            const Z phase = std::polar(scale, angle(k, r));
            for (int e = 0; e < ne; ++e) expected[e] += phase * field[r][e];
        }
        for (int e = 0; e < ne; ++e) assert(std::abs(expected[e] - modes[k][e]) < 3.e-12);
    }
    SpatialFFT inverse(SpatialFFT::Kind::q_to_r, dims, lat, qs);
    inverse.q_to_r(cells, freq, real_space, ne);
    for (std::size_t r = 0; r < n; ++r)
    {
        std::array<Z, ne> expected{};
        for (std::size_t k = 0; k < n; ++k)
        {
            const Z phase = std::polar(1. / n, -angle(k, r));
            for (int e = 0; e < ne; ++e) expected[e] += phase * modes[k][e];
        }
        for (int e = 0; e < ne; ++e)
        {
            assert(std::abs(back[r][e] - expected[e]) < 1.e-12);
            assert(std::abs(back[r][e] - scale * field[r][e]) < 1.e-12);
        }
    }

    // Gather a whole tile before scattering into the same buffers in R order.
    inverse.q_to_r(cells, freq, result, ne);
    for (std::size_t r = 0; r < n; ++r)
        for (int e = 0; e < ne; ++e)
            assert(std::abs(modes[r][e] - back[r][e]) < 1.e-12);
}

// A full 32-lane tile would exceed the normal scratch budget.
void check_large_sparse_grid()
{
    SpatialFFT fft(SpatialFFT::Kind::real_r_to_q, {64,64,64}, Matrix3::IDENTITY,
                   {{0.25,0.,0.}});
    const double input = 2.;
    Z mode;
    fft.r_to_q({{1,0,0}}, std::vector<const double *>{&input}, {&mode}, 1, 1.);
    assert(std::abs(mode - Z(0., 2.)) < 1.e-12);
}

void check_small_shifts()
{
    constexpr double delta = 0x1p-41;
    for (const double first : {delta, 0.})
    {
        const std::vector<Q> qs{{first, 0, 0}, {.5 + delta, 0, 0}};
        const Cell dims{2, 1, 1};
        assert(SpatialFFT::mesh_period(qs) == dims);
        SpatialFFT forward(SpatialFFT::Kind::real_r_to_q, dims, Matrix3::IDENTITY, qs);
        SpatialFFT inverse(SpatialFFT::Kind::q_to_r, dims, Matrix3::IDENTITY, qs);
        // The shifts are indistinguishable at x = 0. Reuse each plan at translated cells.
        for (int x : {0, 1024, -1024})
        {
            const std::vector<R> cells{{0, 1, 0}, {x, 0, 0}};
            const double zero = 0., one = 1.;
            Z a, b;
            forward.r_to_q(cells, std::vector<const double *>{&zero, &one}, {&a, &b}, 1, 1.);
            // x is even, so the half-grid contribution to the phase is unity.
            const Z p = std::polar(1., TWO_PI * first * x);
            const Z q = std::polar(1., TWO_PI * delta * x);
            assert(std::abs(a - p) < 1.e-12);
            assert(std::abs(b - q) < 1.e-12);

            a = 1.;
            b = 2.;
            inverse.q_to_r(cells, {{&a, false}, {&b, false}}, {&a, &b}, 1, 2.);
            assert(std::abs(a - 3.) < 1.e-12);
            assert(std::abs(b - std::conj(p + 2. * q)) < 1.e-12);
        }
    }
}

void check_mixed_offsets()
{
    const std::vector<R> cells{{0,0,0}, {1,0,0}, {-2,0,0}, {7,0,0}};
    const std::vector<Q> qs{{0,0,0}, {0.125,0,0}, {-0.375,0,0}, {0.17,0,0}};
    Z input[] = {{2.,-1.}, {-1.,3.}, {4.,1.}, {-3.,0.}};
    std::function<Z(Q, R)> phase = [](Q q, R r) { return std::polar(1., TWO_PI * q.x * r.x); };
    Z forward[4], inverse[4];
    SpatialFFT ft(SpatialFFT::Kind::complex_r_to_q, {4,1,1}, Matrix3::IDENTITY, qs);
    ft.r_to_q(cells, std::vector<const Z*>{input, input+1, input+2, input+3},
              {forward, forward+1, forward+2, forward+3}, 1, 1.);
    for (int i = 0; i < 4; ++i)
    {
        Z expected{};
        for (int j = 0; j < 4; ++j) expected += input[j] * phase(qs[i], cells[j]);
        assert(std::abs(forward[i] - expected) < 1.e-12);
        inverse[i] = input[i];
    }
    SpatialFFT back(SpatialFFT::Kind::q_to_r, {4,1,1}, Matrix3::IDENTITY, qs);
    back.q_to_r(cells, {{inverse,false},{inverse+1,false},{inverse+2,false},{inverse+3,false}},
                {inverse, inverse+1, inverse+2, inverse+3}, 1);
    for (int i = 0; i < 4; ++i)
    {
        Z expected{};
        for (int j = 0; j < 4; ++j) expected += input[j] * std::conj(phase(qs[j], cells[i]));
        assert(std::abs(inverse[i] - expected / 4.) < 1.e-12);
    }
    try
    {
        back.q_to_r(cells, {}, {inverse}, 1);
        assert(false);
    }
    catch (const std::invalid_argument &) {}
    try
    {
        SpatialFFT bad(SpatialFFT::Kind::q_to_r, {4,1,1}, Matrix3::IDENTITY,
                       {{std::numeric_limits<double>::infinity(),0,0}});
        assert(false);
    }
    catch (const std::invalid_argument &) {}
}
}  // namespace

int main()
{
    check_local_interleaved_inverse();
    check_fractional_mesh();
    // The first mesh cancels the boundary contribution at every k point;
    // the second gives a nonzero average and catches lost/unweighted images.
    for (const std::vector<Q> &ks :
         {std::vector<Q>{{.375,0,0}, {-.375,0,0}, {.125,0,0}, {-.125,0,0}},
          std::vector<Q>{{1./16,0,0}, {5./16,0,0}, {-7./16,0,0}, {-3./16,0,0}}})
    {
        check_bvk_projection<Matd>(ks);
        check_bvk_projection<Matz>(ks);
    }
    check_independent_real_fields();
    check_sparse_shifted_fft();
    // Exercise multiple OpenMP tiles and a partial final tile.
    check<double, 1027>({2, 4, 2}, 2.);
    check<Z, 1027>({2, 4, 2}, 1.);
    check<double>({8, 8, 8}, 2.);
    check<double>({3, 5, 7}, 1.);
    check<Z>({3, 4, 2}, 1.);
    check<Z>({6, 10, 3}, 1.);
    check<double>({9, 2, 1}, 2.);
    check<Z>({1, 1, 11}, 1.);
    check<Z>({4, 1, 1}, 1.);
    check<double, 3>({16, 8, 8}, 2.);
    check<Z, 1>({16, 16, 8}, 1.);
    check<double>({1, 1, 1}, 2.);
    check<Z>({2, 37, 3}, 1.);
    check<double, 3>({1, 1, 74}, 2.);
    check_small_shifts();
    check_mixed_offsets();
    check_large_sparse_grid();
    std::cout << "Spatial FFT direct sums and round trips passed\n";
}
