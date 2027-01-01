#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cassert>
#include <cmath>
#include <complex>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../core/qsgw/checkpoint.h"
#include "../core/qsgw/fixed_basis.h"
#include "../core/qsgw/vxc_projection.h"
#include "test_qsgw_fixed_basis_helpers.h"

using librpa_int::ComplexMatrix;
using librpa_int::cplxdb;
using librpa_int::Matz;
using librpa_int::MeanField;
using librpa_int::qsgw::align_velocity_to_reference_wfc;
using librpa_int::qsgw::diagonalize_in_reference_basis;
using librpa_int::qsgw::ScopedReferenceEigenvectors;
using librpa_int::qsgw::SpinKMatrixMap;
using librpa_int::qsgw::VelocityMatrix;

namespace
{

void assert_close(const cplxdb actual, const cplxdb expected, const double tolerance = 1.0e-12)
{
    assert(std::abs(actual - expected) < tolerance);
}

void assert_meanfield_equal(const MeanField& actual, const MeanField& expected)
{
    assert(actual.get_n_spins() == expected.get_n_spins());
    assert(actual.get_n_kpoints() == expected.get_n_kpoints());
    assert(actual.get_n_bands() == expected.get_n_bands());
    assert(actual.get_n_aos() == expected.get_n_aos());
    assert(actual.get_n_spinor() == expected.get_n_spinor());
    assert_close(actual.get_efermi(), expected.get_efermi());

    for (int spin = 0; spin < actual.get_n_spins(); ++spin)
    {
        for (int kpoint = 0; kpoint < actual.get_n_kpoints(); ++kpoint)
        {
            for (int band = 0; band < actual.get_n_bands(); ++band)
            {
                assert_close(actual.get_eigenvals()[spin](kpoint, band),
                             expected.get_eigenvals()[spin](kpoint, band));
                assert_close(actual.get_weight()[spin](kpoint, band),
                             expected.get_weight()[spin](kpoint, band));
            }
            for (int spinor = 0; spinor < actual.get_n_spinor(); ++spinor)
            {
                const auto& actual_wfc = actual.get_eigenvectors().at(spin).at(spinor).at(kpoint);
                const auto& expected_wfc =
                    expected.get_eigenvectors().at(spin).at(spinor).at(kpoint);
                assert(actual_wfc.nr == expected_wfc.nr);
                assert(actual_wfc.nc == expected_wfc.nc);
                for (int row = 0; row < actual_wfc.nr; ++row)
                {
                    for (int column = 0; column < actual_wfc.nc; ++column)
                    {
                        assert_close(actual_wfc(row, column), expected_wfc(row, column));
                    }
                }
            }
        }
    }
}

void assert_velocity_equal(const VelocityMatrix& actual, const VelocityMatrix& expected)
{
    assert(actual.size() == expected.size());
    for (std::size_t spin = 0; spin < actual.size(); ++spin)
    {
        assert(actual[spin].size() == expected[spin].size());
        for (std::size_t kpoint = 0; kpoint < actual[spin].size(); ++kpoint)
        {
            assert(actual[spin][kpoint].size() == expected[spin][kpoint].size());
            for (std::size_t direction = 0; direction < actual[spin][kpoint].size(); ++direction)
            {
                const auto& actual_matrix = actual[spin][kpoint][direction];
                const auto& expected_matrix = expected[spin][kpoint][direction];
                assert(actual_matrix.nr == expected_matrix.nr);
                assert(actual_matrix.nc == expected_matrix.nc);
                for (int row = 0; row < actual_matrix.nr; ++row)
                {
                    for (int column = 0; column < actual_matrix.nc; ++column)
                    {
                        assert_close(actual_matrix(row, column), expected_matrix(row, column));
                    }
                }
            }
        }
    }
}

void initialize_velocity_matrix(VelocityMatrix& velocity, const int spins, const int kpoints,
                                const int states)
{
    velocity.assign(spins, {});
    for (int spin = 0; spin < spins; ++spin)
    {
        velocity[spin].assign(kpoints, {});
        for (int kpoint = 0; kpoint < kpoints; ++kpoint)
        {
            velocity[spin][kpoint].assign(3, ComplexMatrix(states, states));
        }
    }
}

Matz collect_wfc_rows(const MeanField& meanfield)
{
    Matz output(meanfield.get_n_bands(), meanfield.get_n_aos() * meanfield.get_n_spinor());
    for (int band = 0; band < meanfield.get_n_bands(); ++band)
    {
        for (int spinor = 0; spinor < meanfield.get_n_spinor(); ++spinor)
        {
            const auto& block = meanfield.get_eigenvectors().at(0).at(spinor).at(0);
            for (int ao = 0; ao < meanfield.get_n_aos(); ++ao)
            {
                output(band, ao * meanfield.get_n_spinor() + spinor) = block(band, ao);
            }
        }
    }
    return output;
}

void initialize_identity_wfc(MeanField& meanfield, const int kpoint = 0)
{
    ComplexMatrix identity(2, 2);
    identity(0, 0) = 1.0;
    identity(1, 1) = 1.0;
    meanfield.get_eigenvectors()[0][0][kpoint] = identity;
}

void test_scoped_reference_eigenvectors_restores_live_state()
{
    MeanField reference(1, 1, 2, 2, 1);
    initialize_identity_wfc(reference);
    reference.get_eigenvals()[0](0, 0) = -0.5;
    reference.get_eigenvals()[0](0, 1) = 0.5;
    const MeanField reference_before = reference;

    MeanField live = reference;
    live.get_eigenvals()[0](0, 0) = -0.25;
    live.get_eigenvals()[0](0, 1) = 0.75;
    live.get_weight()[0](0, 0) = 2.0;
    live.get_efermi() = 0.125;
    auto& live_wfc = live.get_eigenvectors()[0][0][0];
    live_wfc(0, 0) = 0.0;
    live_wfc(0, 1) = 1.0;
    live_wfc(1, 0) = -1.0;
    live_wfc(1, 1) = 0.0;
    const MeanField live_before = live;

    {
        ScopedReferenceEigenvectors scope(live, reference);
        const Matz projected_wfc = collect_wfc_rows(live);
        const Matz reference_wfc = collect_wfc_rows(reference);
        for (int row = 0; row < 2; ++row)
        {
            for (int column = 0; column < 2; ++column)
            {
                assert_close(projected_wfc(row, column), reference_wfc(row, column));
            }
        }
        assert_close(live.get_eigenvals()[0](0, 0), -0.25);
        assert_close(live.get_eigenvals()[0](0, 1), 0.75);
        assert_close(live.get_weight()[0](0, 0), 2.0);
        assert_close(live.get_efermi(), 0.125);
    }
    assert_meanfield_equal(live, live_before);
    assert_meanfield_equal(reference, reference_before);
}

void test_fixed_reference_updates_live_wfc_from_mf0_each_iteration()
{
    MeanField reference(1, 1, 2, 2, 1);
    initialize_identity_wfc(reference);
    reference.get_eigenvals()[0](0, 0) = -0.5;
    reference.get_eigenvals()[0](0, 1) = 0.5;
    reference.get_weight()[0](0, 0) = 2.0;
    reference.get_efermi() = 0.25;
    const MeanField reference_before = reference;

    MeanField live = reference;
    SpinKMatrixMap hamiltonian;
    hamiltonian[0][0] = Matz(2, 2);
    hamiltonian[0][0](0, 0) = 1.0;
    hamiltonian[0][0](0, 1) = cplxdb(0.0, 0.4);
    hamiltonian[0][0](1, 0) = cplxdb(0.0, -0.4);
    hamiltonian[0][0](1, 1) = 2.0;

    const auto result = diagonalize_in_reference_basis(live, reference, hamiltonian);
    const Matz& unitary = result.unitary.at(0).at(0);
    const Matz unitary_transpose = transpose(unitary, false);
    const Matz unitary_dagger = transpose(unitary, true);

    // MeanField stores ket coefficients as band-by-AO rows, so a basis
    // rotation whose eigenvectors are columns of U is C_live = U^T C_0.
    const Matz expected_wfc = unitary_transpose * collect_wfc_rows(reference);
    const Matz actual_wfc = collect_wfc_rows(live);
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            assert_close(actual_wfc(row, column), expected_wfc(row, column));
        }
    }

    assert_meanfield_equal(reference, reference_before);

    // The immutable reference remains the producer basis after live updates.
    const Matz reference_after_wfc = collect_wfc_rows(reference);
    const Matz reference_before_wfc = collect_wfc_rows(reference_before);
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            assert_close(reference_after_wfc(row, column), reference_before_wfc(row, column));
        }
    }

    const Matz diagonal = unitary_dagger * hamiltonian.at(0).at(0) * unitary;
    assert_close(diagonal(0, 1), 0.0);
    assert_close(diagonal(1, 0), 0.0);
    assert_close(live.get_eigenvals()[0](0, 0), diagonal(0, 0).real());
    assert_close(live.get_eigenvals()[0](0, 1), diagonal(1, 1).real());

    // A restart may carry independent complex phases. Recover its actual
    // saved gauge rather than choosing new eigenvectors of the Hamiltonian.
    MeanField phased_live = live;
    const cplxdb phases[2] = {std::polar(1.0, 0.37), std::polar(1.0, -0.61)};
    auto& phased_wfc = phased_live.get_eigenvectors()[0][0][0];
    for (int row = 0; row < 2; ++row)
        for (int column = 0; column < 2; ++column) phased_wfc(row, column) *= phases[row];
    const auto recovered = librpa_int::qsgw::reference_basis_rotation(phased_live, reference);
    for (int row = 0; row < 2; ++row)
        for (int column = 0; column < 2; ++column)
            assert_close(recovered.at(0).at(0)(row, column), unitary(row, column) * phases[column]);
    const Matz recovered_diagonal =
        transpose(recovered.at(0).at(0), true) * hamiltonian.at(0).at(0) * recovered.at(0).at(0);
    assert_close(recovered_diagonal(0, 0), diagonal(0, 0));
    assert_close(recovered_diagonal(1, 1), diagonal(1, 1));

    // A second iteration must rotate directly from the immutable reference,
    // not compound the first iteration's live wavefunction.
    hamiltonian[0][0](0, 0) = 2.0;
    hamiltonian[0][0](0, 1) = cplxdb(0.3, 0.2);
    hamiltonian[0][0](1, 0) = cplxdb(0.3, -0.2);
    hamiltonian[0][0](1, 1) = 0.5;

    const auto second_result = diagonalize_in_reference_basis(live, reference, hamiltonian);
    const Matz& second_unitary = second_result.unitary.at(0).at(0);
    const Matz second_unitary_transpose = transpose(second_unitary, false);
    const Matz second_unitary_dagger = transpose(second_unitary, true);
    const Matz second_expected_wfc = second_unitary_transpose * collect_wfc_rows(reference);
    const Matz second_actual_wfc = collect_wfc_rows(live);
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            assert_close(second_actual_wfc(row, column), second_expected_wfc(row, column));
        }
    }

    const Matz second_diagonal = second_unitary_dagger * hamiltonian.at(0).at(0) * second_unitary;
    assert_close(second_diagonal(0, 1), 0.0);
    assert_close(second_diagonal(1, 0), 0.0);
    assert_close(live.get_eigenvals()[0](0, 0), second_diagonal(0, 0).real());
    assert_close(live.get_eigenvals()[0](0, 1), second_diagonal(1, 1).real());

    const Matz reference_after_second = collect_wfc_rows(reference);
    for (int row = 0; row < 2; ++row)
    {
        for (int column = 0; column < 2; ++column)
        {
            assert_close(reference_after_second(row, column), reference_before_wfc(row, column));
        }
    }
    assert_meanfield_equal(reference, reference_before);
    assert_close(live.get_weight()[0](0, 0), 2.0);
    assert_close(live.get_weight()[0](0, 1), 0.0);
    assert_close(live.get_efermi(), 0.25);
}

void test_velocity_basis_unitary_is_aligned_to_fixed_reference()
{
    MeanField reference(1, 1, 2, 2, 1);
    initialize_identity_wfc(reference);
    MeanField source_basis = reference;
    const std::vector<cplxdb> phases{cplxdb(0.0, 1.0), cplxdb(0.6, -0.8)};
    for (int band = 0; band < 2; ++band)
    {
        for (int ao = 0; ao < 2; ++ao)
        {
            source_basis.get_eigenvectors()[0][0][0](band, ao) *=
                phases[static_cast<std::size_t>(band)];
        }
    }

    VelocityMatrix reference_velocity;
    initialize_velocity_matrix(reference_velocity, 1, 1, 2);
    reference_velocity[0][0][0](0, 0) = 1.0;
    reference_velocity[0][0][0](0, 1) = cplxdb(0.2, 0.3);
    reference_velocity[0][0][0](1, 0) = cplxdb(0.2, -0.3);
    reference_velocity[0][0][0](1, 1) = -0.5;
    reference_velocity[0][0][1](0, 1) = cplxdb(-0.4, 0.1);
    reference_velocity[0][0][1](1, 0) = cplxdb(-0.4, -0.1);
    reference_velocity[0][0][2](0, 0) = 0.75;
    reference_velocity[0][0][2](1, 1) = 1.25;

    VelocityMatrix source_velocity = reference_velocity;
    for (int direction = 0; direction < 3; ++direction)
    {
        for (int row = 0; row < 2; ++row)
        {
            for (int column = 0; column < 2; ++column)
            {
                source_velocity[0][0][direction](row, column) =
                    std::conj(phases[static_cast<std::size_t>(row)]) *
                    reference_velocity[0][0][direction](row, column) *
                    phases[static_cast<std::size_t>(column)];
            }
        }
    }

    const auto alignment =
        align_velocity_to_reference_wfc(source_basis, reference, source_velocity);
    assert(alignment.maximum_relative_wfc_residual < 1.0e-14);
    assert(alignment.maximum_unitarity_residual < 1.0e-14);
    assert(alignment.maximum_basis_inverse_residual < 1.0e-14);
    assert(alignment.maximum_transform_deviation_from_identity > 1.0);
    assert_velocity_equal(source_velocity, reference_velocity);

    MeanField mixed_basis = reference;
    const double inverse_sqrt_two = 1.0 / std::sqrt(2.0);
    mixed_basis.get_eigenvectors()[0][0][0](0, 0) = inverse_sqrt_two;
    mixed_basis.get_eigenvectors()[0][0][0](0, 1) = inverse_sqrt_two;
    mixed_basis.get_eigenvectors()[0][0][0](1, 0) = -inverse_sqrt_two;
    mixed_basis.get_eigenvectors()[0][0][0](1, 1) = inverse_sqrt_two;

    ComplexMatrix transform(2, 2);
    transform(0, 0) = inverse_sqrt_two;
    transform(0, 1) = inverse_sqrt_two;
    transform(1, 0) = -inverse_sqrt_two;
    transform(1, 1) = inverse_sqrt_two;
    VelocityMatrix mixed_velocity = reference_velocity;
    for (int direction = 0; direction < 3; ++direction)
    {
        mixed_velocity[0][0][direction] = librpa_int::conj(transform) *
                                          reference_velocity[0][0][direction] *
                                          transpose(transform, false);
    }
    const auto mixed_alignment =
        align_velocity_to_reference_wfc(mixed_basis, reference, mixed_velocity);
    assert(mixed_alignment.maximum_relative_wfc_residual < 1.0e-14);
    assert(mixed_alignment.maximum_unitarity_residual < 1.0e-14);
    assert(mixed_alignment.maximum_transform_deviation_from_identity > 0.7);
    assert_velocity_equal(mixed_velocity, reference_velocity);

    MeanField rounded_basis = reference;
    rounded_basis.get_eigenvectors()[0][0][0](0, 0) = 1.0 + 2.0e-10;
    rounded_basis.get_eigenvectors()[0][0][0](1, 1) = 1.0 - 1.0e-10;
    VelocityMatrix rounded_velocity = reference_velocity;
    const auto rounded_alignment =
        align_velocity_to_reference_wfc(rounded_basis, reference, rounded_velocity);
    assert(rounded_alignment.maximum_relative_wfc_residual > 1.0e-11);
    assert(rounded_alignment.maximum_relative_wfc_residual < 1.0e-8);
    assert(rounded_alignment.maximum_unitarity_residual < 1.0e-14);
    assert(rounded_alignment.maximum_raw_unitarity_residual > 1.0e-10);
    assert(rounded_alignment.maximum_unitary_projection_correction > 1.0e-11);
    assert_velocity_equal(rounded_velocity, reference_velocity);
}

void test_complex_nao_projection_in_fixed_basis()
{
    // Two KS states in four AO components. In the spinor case the order is
    // (0 up, 0 down, 1 up, 1 down), and V includes spin-flip terms.
    const cplxdb i(0.0, 1.0);
    const cplxdb states[2][4] = {{1.0, 0.0, 0.0, i}, {0.0, i, 1.0, 0.0}};
    const cplxdb v[4][4] = {{2.0, 2.0, 1.0 + i, i},
                            {2.0, 4.0, -2.0 * i, 0.0},
                            {1.0 - i, 2.0 * i, 6.0, 0.0},
                            {-i, 0.0, 0.0, 8.0}};
    for (const int spinors : {1, 2})
    {
        const int aos = 4 / spinors;
        MeanField reference(1, 1, 2, aos, spinors);
        for (int s = 0; s < spinors; ++s)
        {
            ComplexMatrix block(2, aos);
            for (int b = 0; b < 2; ++b)
                for (int a = 0; a < aos; ++a)
                    block(b, a) = states[b][a * spinors + s] / std::sqrt(2.0);
            reference.get_eigenvectors()[0][s][0] = block;
        }
        for (const auto order : {librpa_int::MAJOR::ROW, librpa_int::MAJOR::COL})
        {
            Matz potential(4, 4, order);
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) potential(r, c) = v[r][c];
            const auto projected = librpa_int::qsgw::project_vxc_nao_to_fixed_basis(
                potential, reference, 0, 0);
            assert(projected.nr() == 2 && projected.nc() == 2 && projected.is_row_major());
            assert_close(projected(0, 0), 4.0);
            assert_close(projected(0, 1), cplxdb(0.5, 1.5));
            assert_close(projected(1, 0), cplxdb(0.5, -1.5));
            assert_close(projected(1, 1), 3.0);
        }
    }
}

void test_rectangular_reference_frame_preserves_saved_rotation()
{
    for (const int spinors : {1, 2})
    {
        const int aos = 3;
        const int components = aos * spinors;
        MeanField reference(1, 1, 2, aos, spinors);
        // Full row rank without assuming orthonormal AO coordinates.
        Matz rows(2, components, librpa_int::MAJOR::ROW);
        rows(0, 0) = 1.2;
        rows(0, 1) = cplxdb(0.2, 0.3);
        rows(1, 0) = cplxdb(-0.1, 0.4);
        rows(1, 1) = 0.9;
        rows(1, components - 1) = cplxdb(0.3, -0.2);
        for (int spinor = 0; spinor < spinors; ++spinor)
        {
            ComplexMatrix block(2, aos);
            for (int band = 0; band < 2; ++band)
                for (int ao = 0; ao < aos; ++ao)
                    block(band, ao) = rows(band, ao * spinors + spinor);
            reference.get_eigenvectors()[0][spinor][0] = block;
        }
        const MeanField before = reference;
        const auto initial = librpa_int::qsgw::reference_basis_rotation(reference, reference);
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) assert_close(initial.at(0).at(0)(i, j), i == j ? 1.0 : 0.0);

        SpinKMatrixMap hamiltonian;
        Matz h(2, 2, librpa_int::MAJOR::ROW);
        h(0, 0) = -0.5;
        h(1, 1) = 0.7;
        h(0, 1) = cplxdb(0.2, -0.3);
        h(1, 0) = std::conj(h(0, 1));
        hamiltonian[0][0] = h;
        MeanField live = reference;
        const auto diagonalization = diagonalize_in_reference_basis(live, reference, hamiltonian);
        const cplxdb phases[2] = {std::polar(1.0, 0.37), std::polar(1.0, -0.61)};
        for (int spinor = 0; spinor < spinors; ++spinor)
        {
            auto& block = live.get_eigenvectors()[0][spinor][0];
            for (int band = 0; band < 2; ++band)
                for (int ao = 0; ao < aos; ++ao) block(band, ao) *= phases[band];
        }
        const auto saved = live;
        const auto rotation = librpa_int::qsgw::reference_basis_rotation(live, reference);
        const auto& u = rotation.at(0).at(0);
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                assert_close(u(i, j), diagonalization.unitary.at(0).at(0)(i, j) * phases[j]);
        const auto reconstructed = transpose(u, false) * rows;
        const auto actual = collect_wfc_rows(live);
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < components; ++j) assert_close(reconstructed(i, j), actual(i, j));
        const auto diagonal = transpose(u, true) * h * u;
        assert_close(diagonal(0, 1), 0.0);
        assert_close(diagonal(1, 0), 0.0);
        assert_close(diagonal(0, 0), live.get_eigenvals()[0](0, 0));
        assert_close(diagonal(1, 1), live.get_eigenvals()[0](0, 1));
        assert_meanfield_equal(reference, before);
        assert_meanfield_equal(live, saved);
    }
}

void test_cancellation_sensitive_nao_projection_preserves_hermiticity()
{
    // Two S-orthonormal states in 5 AOs where binary64 BLAS row products lose a half-ulp
    // 2^-42 term against +-3072 in p^H (V q) but not in q^H (V p), creating ~1.164e-10 Ha
    // asymmetry despite an exactly Hermitian AO matrix V.
    MeanField reference(1, 1, 2, 5, 1);
    reference.get_eigenvals()[0](0, 0) = -0.5;
    reference.get_eigenvals()[0](0, 1) = 0.5;
    reference.get_weight()[0](0, 0) = 2.0;
    reference.get_weight()[0](0, 1) = 0.0;
    ComplexMatrix wfc(2, 5);
    const double p[5] = {512.0, -512.0, 0.0, 0.0, 0.0};
    const double q[5] = {0.0, 0.0, 512.0, 0.5, -512.0};
    for (int a = 0; a < 5; ++a)
    {
        wfc(0, a) = p[a];
        wfc(1, a) = q[a];
    }
    reference.get_eigenvectors()[0][0][0] = wfc;

    auto make_potential = [](const librpa_int::MAJOR order)
    {
        Matz v(5, 5, order);
        for (int i = 0; i < 5; ++i) v(i, i) = -8.0;
        const double s12 = 1.0 - std::ldexp(1.0, -19);
        const double s35 = 1.0 - 3.0 * std::ldexp(1.0, -21);
        v(0, 1) = v(1, 0) = -8.0 * s12;
        v(2, 4) = v(4, 2) = -8.0 * s35;
        const double block[2][3] = {{-6.0, std::ldexp(1.0, -41), -6.0}, {-6.0, 0.0, -6.0}};
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 3; ++c)
            {
                v(r, 2 + c) = block[r][c];
                v(2 + c, r) = block[r][c];
            }
        return v;
    };

    const double expected_cross = std::ldexp(1.0, -33);
    for (const auto order : {librpa_int::MAJOR::ROW, librpa_int::MAJOR::COL})
    {
        const Matz v = make_potential(order);
        const Matz projected =
            librpa_int::qsgw::project_vxc_nao_to_fixed_basis(v, reference, 0, 0);
        assert(projected.nr() == 2 && projected.nc() == 2 && projected.is_row_major());
        assert_close(projected(0, 0), -8.0, 1.0e-12);
        assert_close(projected(1, 1), -8.0, 1.0e-12);
        assert_close(projected(0, 1), expected_cross, 1.0e-15);
        assert_close(projected(1, 0), expected_cross, 1.0e-15);
        assert(std::abs(projected(0, 1) - std::conj(projected(1, 0))) == 0.0);
    }

    // Genuinely non-Hermitian AO input must still be rejected.
    Matz non_hermitian_ao = make_potential(librpa_int::MAJOR::ROW);
    non_hermitian_ao(0, 2) += 1.0e-9;
    bool rejected_ao = false;
    try
    {
        (void)librpa_int::qsgw::project_vxc_nao_to_fixed_basis(non_hermitian_ao, reference, 0, 0);
    }
    catch (const std::invalid_argument&)
    {
        rejected_ao = true;
    }
    assert(rejected_ao);

    // An AO asymmetry under 1e-10 that magnifies past 1e-10 in the projected basis
    // must still be rejected by the high-precision projected Hermiticity gate.
    Matz amplified_non_hermitian = make_potential(librpa_int::MAJOR::ROW);
    amplified_non_hermitian(0, 2) += 5.0e-11;
    bool rejected_projected = false;
    try
    {
        (void)librpa_int::qsgw::project_vxc_nao_to_fixed_basis(
            amplified_non_hermitian, reference, 0, 0);
    }
    catch (const std::invalid_argument&)
    {
        rejected_projected = true;
    }
    assert(rejected_projected);

    // Symmetric cancellation control (6 AOs): binary64 BLAS loses 2^-33 Ha equally in both
    // (0,1) and (1,0), yielding a zero Hermiticity residual unless contraction scale triggers
    // high-precision re-evaluation.
    {
        MeanField sym_ref(1, 1, 2, 6, 1);
        sym_ref.get_eigenvals()[0](0, 0) = -0.5;
        sym_ref.get_eigenvals()[0](0, 1) = 0.5;
        sym_ref.get_weight()[0](0, 0) = 2.0;
        sym_ref.get_weight()[0](0, 1) = 0.0;
        const double a_scale = std::ldexp(1.0, 17);
        const double t_small = std::ldexp(1.0, -67);
        const double r_vec[3] = {0.5, a_scale, -a_scale};
        ComplexMatrix sym_wfc(2, 6);
        for (int i = 0; i < 3; ++i)
        {
            sym_wfc(0, i) = r_vec[i];
            sym_wfc(1, 3 + i) = r_vec[i];
        }
        sym_ref.get_eigenvectors()[0][0][0] = sym_wfc;

        auto make_sym_v = [&](bool include_lower_t, bool deterministic_offdiag)
        {
            Matz v(6, 6, librpa_int::MAJOR::ROW);
            const double s23 = 1.0 - 3.0 * std::ldexp(1.0, -37);
            for (int blk = 0; blk < 2; ++blk)
            {
                const int o = blk * 3;
                v(o + 0, o + 0) = -32.0;
                v(o + 1, o + 1) = -32.0;
                v(o + 2, o + 2) = -32.0;
                v(o + 1, o + 2) = v(o + 2, o + 1) = -32.0 * s23;
            }
            const double t_blk[3][3] = {
                {0.0, -16.0, -16.0},
                {-16.0, 0.0, 0.0},
                {-16.0, deterministic_offdiag ? t_small : 0.0,
                 deterministic_offdiag ? 0.0 : t_small}};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                {
                    v(r, 3 + c) = t_blk[r][c];
                    const bool skip_t = !include_lower_t &&
                                        ((deterministic_offdiag && r == 2 && c == 1) ||
                                         (!deterministic_offdiag && r == 2 && c == 2));
                    v(3 + c, r) = skip_t ? 0.0 : t_blk[r][c];
                }
            return v;
        };

        // 1. Symmetric loss recovery: exact r^T T r = A^2 * t = 2^-33 Ha.
        const Matz sym_proj = librpa_int::qsgw::project_vxc_nao_to_fixed_basis(
            make_sym_v(true, false), sym_ref, 0, 0);
        assert_close(sym_proj(0, 1), std::ldexp(1.0, -33), 1.0e-15);
        assert_close(sym_proj(1, 0), std::ldexp(1.0, -33), 1.0e-15);

        // 2. Asymmetric input with AO residual t = 2^-67 << 1e-10 but projected asymmetry 2^-33 > 1e-10.
        bool rejected_asym = false;
        try
        {
            (void)librpa_int::qsgw::project_vxc_nao_to_fixed_basis(
                make_sym_v(false, false), sym_ref, 0, 0);
        }
        catch (const std::invalid_argument&)
        {
            rejected_asym = true;
        }
        assert(rejected_asym);

        // 3. Deterministic positive recovery: moving t to (3,2) yields exact -2^-33 Ha.
        const Matz det_proj = librpa_int::qsgw::project_vxc_nao_to_fixed_basis(
            make_sym_v(true, true), sym_ref, 0, 0);
        assert_close(det_proj(0, 1), -std::ldexp(1.0, -33), 1.0e-15);
        assert_close(det_proj(1, 0), -std::ldexp(1.0, -33), 1.0e-15);
    }

    // Real-diagonal BLAS reduction-order independence control (4 AOs):
    // exact p^T V p = -8 + 2^-31 Ha; binary64 AO-order products can lose 2^-32 Ha on the real diagonal.
    {
        MeanField diag_ref(1, 1, 2, 4, 1);
        diag_ref.get_eigenvals()[0](0, 0) = -0.5;
        diag_ref.get_eigenvals()[0](0, 1) = 0.5;
        diag_ref.get_weight()[0](0, 0) = 2.0;
        diag_ref.get_weight()[0](0, 1) = 0.0;
        ComplexMatrix diag_wfc(2, 4);
        const double pv[4] = {512.0, 0.5, -512.0, 0.0};
        const double qv[4] = {0.0, 0.0, 0.0, 1.0};
        for (int a = 0; a < 4; ++a)
        {
            diag_wfc(0, a) = pv[a];
            diag_wfc(1, a) = qv[a];
        }
        diag_ref.get_eigenvectors()[0][0][0] = diag_wfc;

        Matz v(4, 4, librpa_int::MAJOR::ROW);
        v(0, 0) = v(2, 2) = -8.0 - 3.0 * std::ldexp(1.0, -18);
        v(1, 1) = v(3, 3) = -8.0;
        v(0, 2) = v(2, 0) = -8.0;
        v(1, 2) = v(2, 1) = -std::ldexp(1.0, -40);
        const Matz proj = librpa_int::qsgw::project_vxc_nao_to_fixed_basis(v, diag_ref, 0, 0);
        assert_close(proj(0, 0), -8.0 + std::ldexp(1.0, -31), 1.0e-15);
        assert_close(proj(1, 1), -8.0, 1.0e-15);
    }

    // Scale-boundary control (4 AOs, A=2^17): crossing the contraction-bound threshold
    // must not switch between averaged and unaveraged validated entries.
    {
        MeanField sb_ref(1, 1, 2, 4, 1);
        sb_ref.get_eigenvals()[0](0, 0) = -0.5;
        sb_ref.get_eigenvals()[0](0, 1) = 0.5;
        sb_ref.get_weight()[0](0, 0) = 2.0;
        sb_ref.get_weight()[0](0, 1) = 0.0;
        const double a = std::ldexp(1.0, 17);
        const double p[4] = {a, -a, 0.5, 0.0};
        const double q[4] = {0.0, 0.0, 0.0, 1.0};
        ComplexMatrix sb_wfc(2, 4);
        for (int i = 0; i < 4; ++i)
        {
            sb_wfc(0, i) = p[i];
            sb_wfc(1, i) = q[i];
        }
        sb_ref.get_eigenvectors()[0][0][0] = sb_wfc;

        Matz v(4, 4, librpa_int::MAJOR::ROW);
        const double s12 = 1.0 - 3.0 * std::ldexp(1.0, -37);
        for (int i = 0; i < 4; ++i) v(i, i) = -8.0;
        v(0, 1) = v(1, 0) = -8.0 * s12;
        const double t = -0.000536870912;
        v(0, 3) = v(1, 3) = v(3, 1) = t;
        v(3, 0) = (2.0 + t) - 2.0;
        v(2, 3) = v(3, 2) = std::ldexp(1.0, -46);

        const Matz proj = librpa_int::qsgw::project_vxc_nao_to_fixed_basis(v, sb_ref, 0, 0);
        const cplxdb leg_01 =
            librpa_int::qsgw::project_vxc_nao_entry_legacy_order(v, sb_ref, 0, 0, 0, 1);
        const cplxdb leg_10 =
            librpa_int::qsgw::project_vxc_nao_entry_legacy_order(v, sb_ref, 0, 0, 1, 0);
        // Exact unaveraged upper/lower entries differ by ~7.52e-12 Ha; averaging would halve both.
        assert_close(proj(0, 1), leg_01, 1.0e-12);
        assert_close(proj(1, 0), leg_10, 1.0e-12);
        assert(std::abs(proj(0, 1) - proj(1, 0)) > 5.0e-12);
    }

    // Hermiticity boundary rejection control (4 AOs): binary64 rounding moves the residual
    // just below 1e-10 Ha while exact projected entries differ by D = 1.00000005e-10 Ha > 1e-10.
    {
        MeanField hb_ref(1, 1, 2, 4, 1);
        hb_ref.get_eigenvals()[0](0, 0) = -0.5;
        hb_ref.get_eigenvals()[0](0, 1) = 0.5;
        hb_ref.get_weight()[0](0, 0) = 2.0;
        hb_ref.get_weight()[0](0, 1) = 0.0;
        const double p[4] = {4.0, -4.0, 0.0, 0.0};
        const double q[4] = {0.0, 0.0, 1.0, 0.5};
        ComplexMatrix hb_wfc(2, 4);
        for (int i = 0; i < 4; ++i)
        {
            hb_wfc(0, i) = p[i];
            hb_wfc(1, i) = q[i];
        }
        hb_ref.get_eigenvectors()[0][0][0] = hb_wfc;

        Matz v(4, 4, librpa_int::MAJOR::ROW);
        for (int i = 0; i < 4; ++i) v(i, i) = -8.0;
        v(0, 1) = v(1, 0) = -8.0 * (31.0 / 32.0);
        v(2, 3) = v(3, 2) = -8.0 * (-0.25);
        v(0, 2) = v(1, 2) = v(2, 0) = v(2, 1) = -4.0;
        const double d_asym = 1.00000005e-10;
        v(1, 3) = -0.5 * d_asym;
        v(3, 1) = 0.0;

        bool rejected_boundary = false;
        try
        {
            (void)librpa_int::qsgw::project_vxc_nao_to_fixed_basis(v, hb_ref, 0, 0);
        }
        catch (const std::invalid_argument&)
        {
            rejected_boundary = true;
        }
        assert(rejected_boundary);
    }

    // Sylvester Hadamard control (64 AOs): all entries exceed the contraction-bound threshold
    // and exercise the cached O(N^3) double-double VP-column path while recovering -I exactly.
    {
        constexpr int n = 64;
        MeanField had_ref(1, 1, n, n, 1);
        for (int b = 0; b < n; ++b)
        {
            had_ref.get_eigenvals()[0](0, b) = -1.0 + 0.05 * b;
            had_ref.get_weight()[0](0, b) = b < n / 2 ? 2.0 : 0.0;
        }
        ComplexMatrix wfc(n, n);
        const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(n));
        for (int b = 0; b < n; ++b)
            for (int a = 0; a < n; ++a)
            {
                const int parity = __builtin_popcount(static_cast<unsigned>(a & b)) & 1;
                wfc(b, a) = (parity ? -inv_sqrt_n : inv_sqrt_n);
            }
        had_ref.get_eigenvectors()[0][0][0] = wfc;

        Matz v(n, n, librpa_int::MAJOR::ROW);
        for (int i = 0; i < n; ++i) v(i, i) = -1.0;
        const Matz proj = librpa_int::qsgw::project_vxc_nao_to_fixed_basis(v, had_ref, 0, 0);
        for (int r = 0; r < n; ++r)
            for (int c = 0; c < n; ++c)
                assert_close(proj(r, c), r == c ? -1.0 : 0.0, 1.0e-14);
    }
}

void test_checkpoint_accepts_legacy_ao_projection_order_and_rejects_perturbation()
{
    // 4-AO fixture where the legacy nested-loop sum rounds V(0,0) to -1.0 Ha while
    // BLAS products cancel large terms first and produce -1.0 - 2^-39 Ha (~1.819e-12 Ha apart).
    MeanField reference(1, 1, 2, 4, 1);
    reference.get_eigenvals()[0](0, 0) = -0.5;
    reference.get_eigenvals()[0](0, 1) = 0.5;
    reference.get_weight()[0](0, 0) = 2.0;
    reference.get_weight()[0](0, 1) = 0.0;
    reference.get_efermi() = 0.0;
    ComplexMatrix wfc(2, 4);
    const double p[4] = {256.0, 0.5, -256.0, 0.0};
    const double q[4] = {0.0, 0.0, 0.0, 1.0};
    for (int a = 0; a < 4; ++a)
    {
        wfc(0, a) = p[a];
        wfc(1, a) = q[a];
    }
    reference.get_eigenvectors()[0][0][0] = wfc;

    Matz v_ao(4, 4, librpa_int::MAJOR::ROW);
    for (int i = 0; i < 4; ++i) v_ao(i, i) = -1.0;
    const double s13 = 1.0 - 3.0 * std::ldexp(1.0, -19);
    v_ao(0, 2) = v_ao(2, 0) = -s13;
    v_ao(1, 1) = -1.0 - std::ldexp(1.0, -37);

    Matz legacy_vxc(2, 2, librpa_int::MAJOR::ROW);
    for (int bra = 0; bra < 2; ++bra)
        for (int ket = 0; ket < 2; ++ket)
            legacy_vxc(bra, ket) =
                librpa_int::qsgw::project_vxc_nao_entry_legacy_order(v_ao, reference, 0, 0, bra, ket);
    const Matz blas_vxc = librpa_int::qsgw::project_vxc_nao_to_fixed_basis(v_ao, reference, 0, 0);
    assert(legacy_vxc(0, 0) == cplxdb(-1.0, 0.0));
    assert(blas_vxc(0, 0) == cplxdb(-1.0 - std::ldexp(1.0, -39), 0.0));
    assert(std::abs(blas_vxc(0, 0) - legacy_vxc(0, 0)) > 1.0e-12);

    const std::vector<librpa_int::Vector3_Order<double>> kpoints{{0.0, 0.0, 0.0}};
    const std::vector<librpa_int::Vector3_Order<double>> band_kpoints;
    const std::vector<double> k_weights{1.0};
    SpinKMatrixMap legacy_map, blas_map, ao_map, empty_map, hamiltonian, empty_band_h;
    legacy_map[0][0] = legacy_vxc;
    blas_map[0][0] = blas_vxc;
    ao_map[0][0] = v_ao;
    Matz h(2, 2, librpa_int::MAJOR::ROW);
    h(0, 0) = -0.5;
    h(1, 1) = 0.5;
    hamiltonian[0][0] = h;

    librpa_int::qsgw::IterationSummary summary;
    summary.iteration = 1;
    summary.beta = 1.0;

    const auto base = std::filesystem::temp_directory_path();
    std::filesystem::path dir;
    for (std::size_t i = 0;; ++i)
    {
        dir = base / ("librpa_test_qsgw_legacy_ao_vxc_" + std::to_string(i));
        if (std::filesystem::create_directory(dir)) break;
    }
    struct FileGuard
    {
        std::filesystem::path p;
        ~FileGuard()
        {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    } guard{dir};
    const auto ckpt_path = dir / "checkpoint.bin";
    const auto legacy_ckpt_path = dir / "legacy_checkpoint.bin";

    const librpa_int::qsgw::CheckpointContext writer_ctx{
        reference, nullptr, kpoints, band_kpoints, k_weights, legacy_map, empty_map,
        0, 0, 0.0, 1.0, 6, 0};
    librpa_int::qsgw::write_qsgw_checkpoint(ckpt_path.string(), writer_ctx, summary, reference,
                                            nullptr, hamiltonian, empty_band_h);
    std::filesystem::copy_file(ckpt_path, legacy_ckpt_path);
    librpa_int::qsgw::test_helpers::strip_vxc_projection_tag(legacy_ckpt_path);

    // 1. With raw AO Vxc attached, an unflagged pre-BLAS legacy checkpoint is accepted.
    librpa_int::qsgw::CheckpointContext reader_ctx{
        reference, nullptr, kpoints, band_kpoints, k_weights, blas_map, empty_map,
        0, 0, 0.0, 1.0, 6, 0};
    reader_ctx.dft_vxc_nao = &ao_map;
    MeanField restored_live = reference;
    SpinKMatrixMap restored_h;
    const auto restored_summary = librpa_int::qsgw::read_qsgw_checkpoint(
        legacy_ckpt_path.string(), reader_ctx, restored_live, nullptr, restored_h, empty_band_h);
    assert(restored_summary.iteration == 1);
    assert_close(restored_h.at(0).at(0)(0, 0), -0.5);

    const auto expect_context_mismatch = [&](const std::filesystem::path& path,
                                             const librpa_int::qsgw::CheckpointContext& ctx)
    {
        bool rejected = false;
        try
        {
            (void)librpa_int::qsgw::read_qsgw_checkpoint(
                path.string(), ctx, restored_live, nullptr, restored_h, empty_band_h);
        }
        catch (const std::runtime_error& error)
        {
            rejected = std::string(error.what())
                           .find("checkpoint reference or update settings differ") !=
                       std::string::npos;
        }
        assert(rejected);
    };

    // 1b. A newly written (+1000) checkpoint never falls back to legacy loop order.
    expect_context_mismatch(ckpt_path, reader_ctx);

    // 2. Without raw AO Vxc (e.g. state-basis input), unrelated mismatches remain strict.
    librpa_int::qsgw::CheckpointContext strict_ctx{
        reference, nullptr, kpoints, band_kpoints, k_weights, blas_map, empty_map,
        0, 0, 0.0, 1.0, 6, 0};
    expect_context_mismatch(legacy_ckpt_path, strict_ctx);

    // 3. A genuine Vxc perturbation must still be rejected even with raw AO fallback enabled.
    Matz perturbed_ao = v_ao.copy();
    perturbed_ao(1, 1) += 1.0e-8;
    SpinKMatrixMap perturbed_ao_map, perturbed_blas_map;
    perturbed_ao_map[0][0] = perturbed_ao;
    perturbed_blas_map[0][0] =
        librpa_int::qsgw::project_vxc_nao_to_fixed_basis(perturbed_ao, reference, 0, 0);
    librpa_int::qsgw::CheckpointContext perturbed_ctx{
        reference, nullptr, kpoints, band_kpoints, k_weights, perturbed_blas_map, empty_map,
        0, 0, 0.0, 1.0, 6, 0};
    perturbed_ctx.dft_vxc_nao = &perturbed_ao_map;
    expect_context_mismatch(legacy_ckpt_path, perturbed_ctx);

    // 4. Mixed-order rejection control (8 AOs): saved Vxc matches entry (0,0) only in legacy
    //    order and entry (1,1) only in BLAS order, so neither complete order matches.
    {
        const auto fx = librpa_int::qsgw::test_helpers::build_mixed_order_ao_fixture();
        SpinKMatrixMap old_vxc_map, new_blas_map, new_ao_map;
        old_vxc_map[0][0] =
            librpa_int::qsgw::project_vxc_nao_to_fixed_basis(fx.v_old, fx.reference, 0, 0);
        new_blas_map[0][0] =
            librpa_int::qsgw::project_vxc_nao_to_fixed_basis(fx.v_new, fx.reference, 0, 0);
        new_ao_map[0][0] = fx.v_new;

        const auto mix_ckpt = dir / "mixed_checkpoint.bin";
        const auto mix_legacy_ckpt = dir / "mixed_legacy_checkpoint.bin";
        const librpa_int::qsgw::CheckpointContext old_writer_ctx{
            fx.reference, nullptr, kpoints, band_kpoints, k_weights, old_vxc_map, empty_map,
            0, 0, 0.0, 1.0, 6, 0};
        librpa_int::qsgw::write_qsgw_checkpoint(mix_ckpt.string(), old_writer_ctx, summary,
                                                fx.reference, nullptr, hamiltonian, empty_band_h);
        std::filesystem::copy_file(mix_ckpt, mix_legacy_ckpt);
        librpa_int::qsgw::test_helpers::strip_vxc_projection_tag(mix_legacy_ckpt);

        librpa_int::qsgw::CheckpointContext mixed_reader_ctx{
            fx.reference, nullptr, kpoints, band_kpoints, k_weights, new_blas_map, empty_map,
            0, 0, 0.0, 1.0, 6, 0};
        mixed_reader_ctx.dft_vxc_nao = &new_ao_map;
        expect_context_mismatch(mix_ckpt, mixed_reader_ctx);
        expect_context_mismatch(mix_legacy_ckpt, mixed_reader_ctx);
    }

    // 5. Complete-legacy-match changed-input control (5 AOs, A=4096): V_old and V_new differ
    //    by 2^-31 Ha in the accurate projection yet agree everywhere in legacy loop order.
    //    Newly written (+1000) checkpoints must reject V_new; unflagged legacy files match.
    {
        MeanField ref5(1, 1, 2, 5, 1);
        ref5.get_eigenvals()[0](0, 0) = -0.5;
        ref5.get_eigenvals()[0](0, 1) = 0.5;
        ref5.get_weight()[0](0, 0) = 2.0;
        ref5.get_weight()[0](0, 1) = 0.0;
        ref5.get_efermi() = 0.0;
        const double p5[5] = {4096.0, 0.5, -4096.0, 0.5, 0.0};
        const double q5[5] = {0.0, 0.0, 0.0, 0.0, 1.0};
        ComplexMatrix wfc5(2, 5);
        for (int i = 0; i < 5; ++i)
        {
            wfc5(0, i) = p5[i];
            wfc5(1, i) = q5[i];
        }
        ref5.get_eigenvectors()[0][0][0] = wfc5;

        Matz s5(5, 5, librpa_int::MAJOR::ROW);
        for (int i = 0; i < 5; ++i) s5(i, i) = -1.0;
        const double s13_5 = 1.0 - std::ldexp(1.0, -26);
        s5(0, 2) = s5(2, 0) = -s13_5;
        Matz v5_new = s5.copy();
        v5_new(1, 1) -= std::ldexp(1.0, -29);
        Matz v5_old = v5_new.copy();
        v5_old(3, 3) += std::ldexp(1.0, -29);

        SpinKMatrixMap old5_map, new5_map, new5_ao_map;
        old5_map[0][0] = librpa_int::qsgw::project_vxc_nao_to_fixed_basis(v5_old, ref5, 0, 0);
        new5_map[0][0] = librpa_int::qsgw::project_vxc_nao_to_fixed_basis(v5_new, ref5, 0, 0);
        new5_ao_map[0][0] = v5_new;
        assert(std::abs(old5_map[0][0](0, 0) - new5_map[0][0](0, 0)) > 4.0e-10);

        const auto ckpt5_new = dir / "complete_legacy_match_new.bin";
        const auto ckpt5_legacy = dir / "complete_legacy_match_legacy.bin";
        const librpa_int::qsgw::CheckpointContext writer5_ctx{
            ref5, nullptr, kpoints, band_kpoints, k_weights, old5_map, empty_map,
            0, 0, 0.0, 1.0, 6, 0};
        librpa_int::qsgw::write_qsgw_checkpoint(ckpt5_new.string(), writer5_ctx, summary, ref5,
                                                nullptr, hamiltonian, empty_band_h);
        std::filesystem::copy_file(ckpt5_new, ckpt5_legacy);
        librpa_int::qsgw::test_helpers::strip_vxc_projection_tag(ckpt5_legacy);

        librpa_int::qsgw::CheckpointContext reader5_ctx{
            ref5, nullptr, kpoints, band_kpoints, k_weights, new5_map, empty_map,
            0, 0, 0.0, 1.0, 6, 0};
        reader5_ctx.dft_vxc_nao = &new5_ao_map;
        // New (+1000) checkpoint rejects the changed AO Vxc.
        expect_context_mismatch(ckpt5_new, reader5_ctx);
        // Unflagged legacy checkpoint retains compatibility when legacy projections agree.
        const auto restored5 = librpa_int::qsgw::read_qsgw_checkpoint(
            ckpt5_legacy.string(), reader5_ctx, restored_live, nullptr, restored_h, empty_band_h);
        assert(restored5.iteration == 1);
    }
}

}  // namespace

int main()
{
    test_scoped_reference_eigenvectors_restores_live_state();
    test_fixed_reference_updates_live_wfc_from_mf0_each_iteration();
    test_complex_nao_projection_in_fixed_basis();
    test_rectangular_reference_frame_preserves_saved_rotation();
    test_cancellation_sensitive_nao_projection_preserves_hermiticity();
    test_checkpoint_accepts_legacy_ao_projection_order_and_rejects_perturbation();
    test_velocity_basis_unitary_is_aligned_to_fixed_reference();
    std::cout << "test_qsgw_fixed_basis: all tests passed\n";
    return 0;
}
