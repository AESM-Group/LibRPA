#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "../core/qsgw/hamiltonian_cut.h"

using librpa_int::cplxdb;
using librpa_int::MAJOR;
using librpa_int::Matz;
using librpa_int::MeanField;
using librpa_int::qsgw::apply_hamiltonian_cut;
using librpa_int::qsgw::hamiltonian_cut_mode_from_int;
using librpa_int::qsgw::HamiltonianCutMode;
using librpa_int::qsgw::HamiltonianCutOptions;
using librpa_int::qsgw::SpinKMatrixMap;

namespace
{

void assert_close(const cplxdb actual, const cplxdb expected, const double tolerance = 1.0e-13)
{
    assert(std::abs(actual - expected) < tolerance);
}

Matz make_matrix(const int dimension, const double diagonal_offset)
{
    Matz result(dimension, dimension, MAJOR::ROW);
    for (int row = 0; row < dimension; ++row)
    {
        result(row, row) = diagonal_offset + row;
        for (int column = row + 1; column < dimension; ++column)
        {
            const cplxdb value(0.1 * (row + 1), 0.05 * (column + 1));
            result(row, column) = value;
            result(column, row) = std::conj(value);
        }
    }
    return result;
}

MeanField make_live_meanfield()
{
    MeanField live(1, 1, 5, 1, 1);
    live.get_efermi() = 0.0;
    live.get_eigenvals()[0](0, 0) = -2.0;
    live.get_eigenvals()[0](0, 1) = -0.5;
    live.get_eigenvals()[0](0, 2) = 0.0;
    live.get_eigenvals()[0](0, 3) = 0.4;
    live.get_eigenvals()[0](0, 4) = 0.8;
    return live;
}

void test_mode_zero_is_an_exact_uncut_copy()
{
    MeanField live = make_live_meanfield();
    live.get_efermi() = std::numeric_limits<double>::quiet_NaN();
    live.get_eigenvals()[0](0, 0) = std::numeric_limits<double>::quiet_NaN();
    SpinKMatrixMap raw;
    SpinKMatrixMap reference;
    raw[0][0] = make_matrix(5, 10.0);
    reference[0][0] = make_matrix(5, -3.0);
    const Matz raw_before = raw.at(0).at(0).copy();

    HamiltonianCutOptions options;
    options.mode = HamiltonianCutMode::Uncut;
    options.unoccupied_keep = 0;
    options.shift_ha = 123.0;
    const auto result = apply_hamiltonian_cut(raw, reference, live, options);

    for (int row = 0; row < 5; ++row)
    {
        for (int column = 0; column < 5; ++column)
        {
            assert_close(result.at(0).at(0)(row, column), raw_before(row, column));
            assert_close(raw.at(0).at(0)(row, column), raw_before(row, column));
        }
    }
}

void test_default_cut_retains_ten_empty_states()
{
    MeanField live(1, 1, 14, 1, 1);
    live.get_efermi() = 0.0;
    for (int band = 0; band < 14; ++band) live.get_eigenvals()[0](0, band) = band - 1.5;

    SpinKMatrixMap raw;
    SpinKMatrixMap reference;
    raw[0][0] = make_matrix(14, 10.0);
    reference[0][0] = make_matrix(14, -3.0);
    const auto result = apply_hamiltonian_cut(raw, reference, live, HamiltonianCutOptions{});

    // Two occupied plus ten empty states retain the complete active block.
    for (int row = 0; row < 14; ++row)
        for (int column = 0; column < 14; ++column)
        {
            const cplxdb expected =
                row < 12 && column < 12
                    ? raw.at(0).at(0)(row, column)
                    : (row == column ? reference.at(0).at(0)(row, column) + 0.00367493 : cplxdb{});
            assert_close(result.at(0).at(0)(row, column), expected);
        }
}

void test_mode_one_adds_hartree_shift_to_reference_diagonal()
{
    const MeanField live = make_live_meanfield();
    SpinKMatrixMap raw;
    SpinKMatrixMap reference;
    raw[0][0] = make_matrix(5, 10.0);
    reference[0][0] = make_matrix(5, -3.0);

    HamiltonianCutOptions options;
    options.mode = HamiltonianCutMode::ShiftedReferenceDiagonal;
    options.unoccupied_keep = 1;
    options.shift_ha = 2.0 / 27.211386245988;
    const auto result = apply_hamiltonian_cut(raw, reference, live, options);
    const Matz& cut = result.at(0).at(0);

    assert_close(cut(2, 2), raw.at(0).at(0)(2, 2));
    assert_close(cut(3, 3), reference.at(0).at(0)(3, 3) + options.shift_ha);
    assert_close(cut(4, 4), reference.at(0).at(0)(4, 4) + options.shift_ha);
    assert_close(cut(2, 3), 0.0);
    assert_close(cut(3, 2), 0.0);
}

void test_keep_covering_all_bands_is_uncut()
{
    const MeanField live = make_live_meanfield();
    SpinKMatrixMap raw;
    SpinKMatrixMap reference;
    raw[0][0] = make_matrix(5, 10.0);
    reference[0][0] = make_matrix(5, -3.0);

    for (const int keep : {5, std::numeric_limits<int>::max()})
    {
        HamiltonianCutOptions options;
        options.mode = HamiltonianCutMode::ShiftedReferenceDiagonal;
        options.unoccupied_keep = keep;
        assert(librpa_int::qsgw::active_band_count(live, 0, 0, options) == 5);
        const auto result = apply_hamiltonian_cut(raw, reference, live, options);
        for (int row = 0; row < 5; ++row)
            for (int column = 0; column < 5; ++column)
                assert_close(result.at(0).at(0)(row, column), raw.at(0).at(0)(row, column));
    }
}

}  // namespace

int main()
{
    test_mode_zero_is_an_exact_uncut_copy();
    test_default_cut_retains_ten_empty_states();
    test_mode_one_adds_hartree_shift_to_reference_diagonal();
    test_keep_covering_all_bands_is_uncut();
    std::cout << "test_qsgw_hamiltonian_cut: all tests passed\n";
    return 0;
}
