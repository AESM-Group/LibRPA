#include <cassert>
#include <cmath>
#include <complex>
#include <vector>

#include "../reader/reader_nao_overlap.h"
#include "../../src/test/testutils.h"
#include "../../src/utils/constants.h"

using namespace librpa_int;
using namespace librpa::reader;

static ComplexMatrix scalar_block(const std::complex<double> value)
{
    ComplexMatrix block(1, 1);
    block(0, 0) = value;
    return block;
}

static void assert_close(const ComplexMatrix &actual, const std::complex<double> expected)
{
    const std::complex<double> difference = actual(0, 0) - expected;
    assert(std::isfinite(std::abs(difference)) && std::abs(difference) < 1e-12);
}

int main()
{
    NaoOverlapRealSpace overlap;
    overlap.dimension = 1;
    overlap.blocks[{0, 0, 0}] = scalar_block({1.0, 1.0});
    overlap.blocks[{1, 0, 0}] = scalar_block({2.0, -0.5});

    // Two points on a complete mesh and more than one R block select the FFT.
    std::vector<ComplexMatrix> mesh_result;
    require_fft_path("nao_overlap_fourier_fft", [&] {
        mesh_result = fourier_nao_overlap(overlap, {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}});
    });
    assert(mesh_result.size() == 2);
    assert_close(mesh_result[0], {3.0, 0.5});
    assert_close(mesh_result[1], {-1.0, 1.5});

    // One point does not form a multi-point mesh, so the reader sums the phases directly.
    std::vector<ComplexMatrix> point_result;
    require_fft_path("nao_overlap_fourier_fft", [&] {
        point_result = fourier_nao_overlap(overlap, {{0.25, 0.0, 0.0}});
    }, false);
    assert(point_result.size() == 1);
    assert_close(point_result[0], {1.5, 3.0});

    // Two arbitrary points are not a complete mesh either.
    std::vector<ComplexMatrix> off_mesh_result;
    require_fft_path("nao_overlap_fourier_fft", [&] {
        off_mesh_result = fourier_nao_overlap(overlap, {{0.0, 0.0, 0.0}, {0.3, 0.0, 0.0}});
    }, false);
    assert(off_mesh_result.size() == 2);
    const std::complex<double> phase = std::polar(1.0, TWO_PI * 0.3);
    assert_close(off_mesh_result[0], {3.0, 0.5});
    const std::complex<double> expected_off_mesh =
        std::complex<double>{1.0, 1.0} + phase * std::complex<double>{2.0, -0.5};
    assert_close(off_mesh_result[1], expected_off_mesh);

    // A complete mesh with only one R block cannot use the R-to-q transform.
    NaoOverlapRealSpace single_block;
    single_block.dimension = overlap.dimension;
    single_block.blocks[{0, 0, 0}] = overlap.blocks.at({0, 0, 0});
    std::vector<ComplexMatrix> single_block_result;
    require_fft_path("nao_overlap_fourier_fft", [&] {
        single_block_result = fourier_nao_overlap(single_block,
                                                  {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}});
    }, false);
    assert(single_block_result.size() == 2);
    assert_close(single_block_result[0], {1.0, 1.0});
    assert_close(single_block_result[1], {1.0, 1.0});

    return 0;
}
