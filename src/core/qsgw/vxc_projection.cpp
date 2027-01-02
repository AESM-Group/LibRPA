#include "vxc_projection.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace librpa_int
{
namespace qsgw
{
namespace
{
constexpr double HERMITIAN_TOLERANCE = 1.0e-10;
// Trigger double-double re-evaluation whenever the worst-case binary64 BLAS contraction
// roundoff bound (2 * dim * eps * (|P|^T |V| |P|)) exceeds 2.5e-13 Ha, keeping any two
// BLAS reduction orders strictly within 5e-13 Ha (< 1e-12 Ha checkpoint tolerance) and
// preventing symmetric cancellation loss on both diagonal and off-diagonal entries.
constexpr double CONTRACTION_ERROR_TOLERANCE = 2.5e-13;
bool finite_complex(const cplxdb value)
{
    return std::isfinite(value.real()) && std::isfinite(value.imag());
}

// 106-bit double-double real accumulator for rare cancellation-sensitive suspect entries,
// portable across platforms where long double is 64-bit (e.g. ARM64 macOS).
struct DoubleDouble
{
    double hi = 0.0;
    double lo = 0.0;

    static void two_sum(const double a, const double b, double& s, double& e)
    {
        s = a + b;
        const double bb = s - a;
        e = (a - (s - bb)) + (b - bb);
    }

    static void two_prod(const double a, const double b, double& p, double& e)
    {
        p = a * b;
        e = std::fma(a, b, -p);
    }

    void add(const double x)
    {
        double s = 0.0, e = 0.0;
        two_sum(hi, x, s, e);
        double nh = 0.0, nl = 0.0;
        two_sum(s, lo + e, nh, nl);
        hi = nh;
        lo = nl;
    }

    void add(const DoubleDouble& other)
    {
        add(other.hi);
        add(other.lo);
    }

    void add_prod(const double a, const double b)
    {
        double p = 0.0, e = 0.0;
        two_prod(a, b, p, e);
        add(p);
        add(e);
    }

    double value() const { return hi + lo; }
};

struct ComplexDoubleDouble
{
    DoubleDouble re;
    DoubleDouble im;

    void add_prod(const cplxdb a, const cplxdb b)
    {
        re.add_prod(a.real(), b.real());
        re.add_prod(-a.imag(), b.imag());
        im.add_prod(a.real(), b.imag());
        im.add_prod(a.imag(), b.real());
    }

    cplxdb value() const { return {re.value(), im.value()}; }
};

// Compute one column (V P)[:, ket] in 106-bit double-double precision so multiple
// suspect bras sharing the same ket reuse it, keeping worst-case fallback cost O(N^3).
std::vector<ComplexDoubleDouble> compute_vp_column_high_precision(const Matz& vxc_nao,
                                                                  const Matz& P, const int ket)
{
    const int dim = P.nr();
    std::vector<ComplexDoubleDouble> vp_col(static_cast<std::size_t>(dim));
    for (int a = 0; a < dim; ++a)
    {
        ComplexDoubleDouble row_sum;
        for (int b = 0; b < dim; ++b) row_sum.add_prod(vxc_nao(a, b), P(b, ket));
        vp_col[static_cast<std::size_t>(a)] = row_sum;
    }
    return vp_col;
}

// Evaluate one entry of P^H (V P) from a cached double-double VP column, then round to binary64.
// The residuals require round-to-nearest arithmetic without reassociation.
cplxdb project_entry_from_vp_column(const Matz& P, const int bra,
                                    const std::vector<ComplexDoubleDouble>& vp_col)
{
    const int dim = P.nr();
    ComplexDoubleDouble total;
    for (int a = 0; a < dim; ++a)
    {
        const auto& row_sum = vp_col[static_cast<std::size_t>(a)];
        const cplxdb p_conj = std::conj(P(a, bra));
        total.add_prod(p_conj, {row_sum.re.hi, row_sum.im.hi});
        total.add_prod(p_conj, {row_sum.re.lo, row_sum.im.lo});
    }
    return total.value();
}

void validate_hermitian_matrix(const Matz& matrix,
                               const int expected_dimension,
                               const std::string& label)
{
    if (matrix.nr() != expected_dimension ||
        matrix.nc() != expected_dimension)
    {
        throw std::invalid_argument(label + " has an invalid shape");
    }
    for (int row = 0; row < matrix.nr(); ++row)
    {
        for (int column = 0; column < matrix.nc(); ++column)
        {
            if (!finite_complex(matrix(row, column)))
            {
                throw std::invalid_argument(label + " contains non-finite data");
            }
            if (std::abs(matrix(row, column) - std::conj(matrix(column, row))) >
                HERMITIAN_TOLERANCE)
            {
                throw std::invalid_argument(label + " is not Hermitian");
            }
        }
    }
}

void validate_reference_wfc(const MeanField& reference,
                            const int spin,
                            const int kpoint)
{
    if (!reference.initialized() || spin < 0 ||
        spin >= reference.get_n_spins() || kpoint < 0 ||
        kpoint >= reference.get_n_kpoints())
    {
        throw std::invalid_argument(
            "QSGW Vxc projection received an invalid mean-field index");
    }
    for (int spinor = 0; spinor < reference.get_n_spinor(); ++spinor)
    {
        const ComplexMatrix* wfc = reference.find_wfc(spin, spinor, kpoint);
        if (wfc == nullptr || wfc->nr != reference.get_n_bands() ||
            wfc->nc != reference.get_n_aos())
        {
            throw std::invalid_argument(
                "QSGW Vxc projection reference wavefunction is incomplete");
        }
        for (int index = 0; index < wfc->size; ++index)
        {
            if (!finite_complex(wfc->c[index]))
            {
                throw std::invalid_argument(
                    "QSGW Vxc projection wavefunction contains non-finite data");
            }
        }
    }
}

}
Matz project_vxc_nao_to_fixed_basis(const Matz& vxc_nao,
                                    const MeanField& reference,
                                    const int spin,
                                    const int kpoint)
{
    validate_reference_wfc(reference, spin, kpoint);
    const int spinor_count = reference.get_n_spinor();
    validate_hermitian_matrix(vxc_nao, reference.get_n_aos() * spinor_count, "QSGW NAO Vxc matrix");
    Matz result(reference.get_n_bands(), reference.get_n_bands(),
                MAJOR::ROW);
    // P[(a,s),b] = C_s[b,a]. Keep the native AO-major spin ordering.
    // Compute P^H (V P) with the project's BLAS wrappers. All spin blocks enter.
    const int nb = reference.get_n_bands();
    const int dim = reference.get_n_aos() * spinor_count;
    Matz P(dim, nb, MAJOR::ROW), adjP(nb, dim, MAJOR::ROW);
    for (int s = 0; s < spinor_count; ++s)
    {
        const auto& c = reference.get_eigenvectors().at(spin).at(s).at(kpoint);
        for (int a = 0; a < reference.get_n_aos(); ++a)
            for (int b = 0; b < nb; ++b)
            {
                const int i = a * spinor_count + s;
                P(i, b) = c(b, a);
                adjP(b, i) = std::conj(P(i, b));
            }
    }
    Matz work(dim, nb, MAJOR::ROW);
    if (vxc_nao.is_row_major())
        matmul(vxc_nao, P, work);
    else
    {
        Matz copy(dim, dim, vxc_nao.ptr(), MAJOR::COL, MAJOR::ROW);
        matmul(copy, P, work);
    }
    matmul(adjP, work, result);
    // Compute the entry-wise absolute contraction scale (|P|^T |V| |P|) so severe
    // cancellation on real diagonals or symmetric off-diagonals cannot silently lose
    // accuracy or drift across BLAS reduction orders.
    Matd absV(dim, dim, MAJOR::ROW), absP(dim, nb, MAJOR::ROW), absAdjP(nb, dim, MAJOR::ROW);
    for (int a = 0; a < dim; ++a)
        for (int b = 0; b < dim; ++b) absV(a, b) = std::abs(vxc_nao(a, b));
    for (int a = 0; a < dim; ++a)
        for (int b = 0; b < nb; ++b)
        {
            const double mag = std::abs(P(a, b));
            absP(a, b) = mag;
            absAdjP(b, a) = mag;
        }
    Matd absWork(dim, nb, MAJOR::ROW), scale(nb, nb, MAJOR::ROW);
    matmul(absV, absP, absWork);
    matmul(absAdjP, absWork, scale);

    // Validate finiteness, contraction accuracy, and Hermiticity. Re-evaluate any entry pair
    // whose BLAS Hermiticity uncertainty reaches HERMITIAN_TOLERANCE or whose binary64
    // contraction roundoff bound exceeds CONTRACTION_ERROR_TOLERANCE in 106-bit double-double
    // precision, reusing cached VP columns so even full-matrix fallback stays O(N^3).
    std::vector<std::vector<ComplexDoubleDouble>> cached_vp_cols(static_cast<std::size_t>(nb));
    const auto get_vp_col = [&](const int ket) -> const std::vector<ComplexDoubleDouble>&
    {
        auto& col_buf = cached_vp_cols[static_cast<std::size_t>(ket)];
        if (col_buf.empty()) col_buf = compute_vp_column_high_precision(vxc_nao, P, ket);
        return col_buf;
    };
    const double error_prefactor =
        2.0 * static_cast<double>(dim) * std::numeric_limits<double>::epsilon();
    for (int row = 0; row < nb; ++row)
    {
        for (int col = row; col < nb; ++col)
        {
            if (!finite_complex(result(row, col)) || !finite_complex(result(col, row)))
                throw std::invalid_argument("QSGW projected Vxc matrix contains non-finite data");
            const double contraction_bound =
                error_prefactor * std::max(scale(row, col), scale(col, row));
            const bool suspect_hermiticity =
                !std::isfinite(contraction_bound) ||
                std::abs(result(row, col) - std::conj(result(col, row))) +
                        2.0 * contraction_bound >=
                    HERMITIAN_TOLERANCE;
            const bool suspect_cancellation =
                !std::isfinite(contraction_bound) ||
                contraction_bound > CONTRACTION_ERROR_TOLERANCE;
            if (!suspect_hermiticity && !suspect_cancellation) continue;
            const cplxdb hi_ij = project_entry_from_vp_column(P, row, get_vp_col(col));
            const cplxdb hi_ji =
                row == col ? hi_ij : project_entry_from_vp_column(P, col, get_vp_col(row));
            if (!finite_complex(hi_ij) || !finite_complex(hi_ji))
                throw std::invalid_argument("QSGW projected Vxc matrix contains non-finite data");
            // Keep the strict 1e-10 Ha Hermiticity gate on the high-precision evaluation:
            // binary64 BLAS cancellation is resolved by 106-bit arithmetic, while genuine
            // non-Hermitian projected matrices are still rejected.
            if (std::abs(hi_ij - std::conj(hi_ji)) > HERMITIAN_TOLERANCE)
                throw std::invalid_argument("QSGW projected Vxc matrix is not Hermitian");
            // Preserve the independently validated entries on both branches so crossing
            // the contraction-bound threshold across BLAS kernels never shifts values.
            result(row, col) = hi_ij;
            if (row != col) result(col, row) = hi_ji;
        }
    }
    return result;
}

cplxdb project_vxc_nao_entry_legacy_order(const Matz& vxc_nao,
                                          const MeanField& reference,
                                          const int spin,
                                          const int kpoint,
                                          const int bra,
                                          const int ket)
{
    validate_reference_wfc(reference, spin, kpoint);
    const int spinor_count = reference.get_n_spinor();
    const int n_aos = reference.get_n_aos();
    const int nb = reference.get_n_bands();
    if (vxc_nao.nr() != n_aos * spinor_count || vxc_nao.nc() != n_aos * spinor_count ||
        bra < 0 || bra >= nb || ket < 0 || ket >= nb)
        throw std::invalid_argument("QSGW legacy Vxc entry indices are out of range");
    cplxdb value{0.0, 0.0};
    for (int bra_spinor = 0; bra_spinor < spinor_count; ++bra_spinor)
    {
        const ComplexMatrix& bra_wfc =
            reference.get_eigenvectors().at(spin).at(bra_spinor).at(kpoint);
        for (int ket_spinor = 0; ket_spinor < spinor_count; ++ket_spinor)
        {
            const ComplexMatrix& ket_wfc =
                reference.get_eigenvectors().at(spin).at(ket_spinor).at(kpoint);
            for (int row = 0; row < n_aos; ++row)
            {
                for (int column = 0; column < n_aos; ++column)
                {
                    value += std::conj(bra_wfc(bra, row)) *
                             vxc_nao(row * spinor_count + bra_spinor,
                                     column * spinor_count + ket_spinor) *
                             ket_wfc(ket, column);
                }
            }
        }
    }
    return value;
}

Matz prepare_vxc_in_fixed_state_basis(const Matz& input,
                                      const VxcBasis basis,
                                      const MeanField& reference,
                                      const int spin,
                                      const int kpoint)
{
    validate_reference_wfc(reference, spin, kpoint);
    if (basis == VxcBasis::Nao)
    {
        return project_vxc_nao_to_fixed_basis(
            input, reference, spin, kpoint);
    }
    if (basis == VxcBasis::State)
    {
        validate_hermitian_matrix(input, reference.get_n_bands(),
                                  "QSGW state-basis Vxc matrix");
        return input.copy();
    }
    throw std::invalid_argument("QSGW Vxc basis is invalid");
}

} // namespace qsgw
} // namespace librpa_int
