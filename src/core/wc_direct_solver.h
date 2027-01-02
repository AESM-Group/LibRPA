#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <string>

#include "../math/la_connector.h"
#include "../math/scalapack_connector.h"
#include "../math/matrix_m.h"
#include "../mpi/base_blacs.h"

namespace librpa_int
{

// One collective check per Coulomb matrix, before uploading or deflating it.
// The Hermitian rank-one deflation preserves this property. Use the idle
// distributed eigenvector tile as scratch, never an assembled matrix.
inline bool gamma_wc_hermitian(const std::complex<double>* v, std::complex<double>* scratch,
                               const ArrayDesc& desc)
{
    using Z = std::complex<double>;
    ScalapackConnector::pgeadd_f('C', desc.m(), desc.n(), Z(1), v, 1, 1, desc.desc,
                                  Z(0), scratch, 1, 1, desc.desc);
    int ok = 1;
    for (int j = 0; j < desc.n_loc(); ++j)
        for (int i = 0; i < desc.m_loc(); ++i)
        {
            const auto k = std::size_t(j) * desc.lld() + i;
            const double tol = 32 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(v[k]));
            if (!(std::abs(v[k] - scratch[k]) <= tol) || !std::isfinite(tol)) ok = 0;
        }
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, desc.comm());
    return ok != 0;
}

// M = I - V chi, B = M^{-1} V chi V. Then V+B = M^{-1} V.
// For Hermitian V, (V+B)^H = V M^{-H}, even for nonsymmetric chi.
// Start with xr = V w. Apply B and its adjoint separately: neither M
// nor the solved body B is assumed Hermitian. Keep the full complex wings.
inline bool gamma_wc_symmetric(const double* v, double* scratch, const ArrayDesc& desc)
{
    ScalapackConnector::pgeadd_f('T', desc.m(), desc.n(), 1.0, v, 1, 1, desc.desc,
                                 0.0, scratch, 1, 1, desc.desc);
    int ok = 1;
    for (int j = 0; j < desc.n_loc(); ++j)
        for (int i = 0; i < desc.m_loc(); ++i)
        {
            const auto k = std::size_t(j) * desc.lld() + i;
            const double tol = 32 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(v[k]));
            if (!(std::abs(v[k] - scratch[k]) <= tol) || !std::isfinite(tol)) ok = 0;
        }
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, desc.comm());
    return ok != 0;
}

inline void gamma_wc_body_wings(const std::complex<double>* body, const ArrayDesc& desc,
                                const std::complex<double>* w, const ArrayDesc& wing,
                                std::complex<double>* xr, std::complex<double>* xl)
{
    const int n = desc.m();
    const std::complex<double> one(1);
    const std::size_t count =
        wing.m_loc() == 0 ? 0 : std::size_t(wing.lld()) * wing.n_loc();
    if (count > 0) LaConnector::copy_local(xl, xr, count, wing);
    LaConnector::pgemm('N', 'N', n, 3, n, one, body, 1, 1, desc, w, 1, 1, wing, one, xr, 1, 1, wing);
    LaConnector::pgemm('C', 'N', n, 3, n, one, body, 1, 1, desc, w, 1, 1, wing, one, xl, 1, 1, wing);
}

inline void gamma_wc_body_wings_real6(const double* body, const ArrayDesc& desc,
                                      const double* w6, const ArrayDesc& wing6,
                                      double* xr6, double* xl6)
{
    const int n = desc.m();
    const std::size_t count =
        wing6.m_loc() == 0 ? 0 : std::size_t(wing6.lld()) * wing6.n_loc();
    if (count > 0) LaConnector::copy_local(xl6, xr6, count, wing6);
    LaConnector::pgemm('N', 'N', n, 6, n, 1.0, body, 1, 1, desc, w6, 1, 1, wing6, 1.0, xr6, 1, 1, wing6);
    LaConnector::pgemm('T', 'N', n, 6, n, 1.0, body, 1, 1, desc, w6, 1, 1, wing6, 1.0, xl6, 1, 1, wing6);
}

/// Compute largest eigenpair (lambda0, u0) of Hermitian A via restarted Lanczos.
/// Falls back to full eigensolver if Krylov fails to reach tol.
template <typename T, typename Real = typename to_real<T>::type>
void find_largest_eigenpair_lanczos(
    const T* A, const ArrayDesc& desc_A, int n,
    Real& lambda0, T* u0, const ArrayDesc& desc_u0,
    Real tol = Real(1e-12));

#ifdef LIBRPA_USE_DDLA
// scratch has the same distribution as A and must not alias it.
template <typename T>
int find_largest_eigenpair_krylov(const T* A, T* scratch, const ArrayDesc& desc_A,
                                  double& lambda0, T* u0, const ArrayDesc& desc_u0,
                                  double& relative_residual);
#endif

/// Construct Householder vector w (||w||=1) and phase sigma (|sigma|=1) such that
/// H = I - 2 w w^H satisfies H u0 = sigma e0 and H e0 = conj(sigma) u0.
template <typename T>
void build_householder_vector(
    const T* u0, const ArrayDesc& desc_u0, int n,
    T* w, T& sigma);

/// Apply symmetric/Hermitian Householder similarity transform: A <- H A H (H = I - 2 w w^H).
template <typename T>
void apply_householder_similarity(
    int n, T* A, const ArrayDesc& desc_A,
    const T* w, const ArrayDesc& desc_u0);

/// Apply Householder reflection to left side of n x ncols distributed matrix: cols <- H cols.
template <typename T>
void apply_householder_left(
    int n, int ncols, T* cols, const ArrayDesc& desc_cols,
    const T* w, const ArrayDesc& desc_u0);

/// Solve linear system A * X = B in place (A holds LU factors, B holds X)
/// using selected solver: "bpiv", "nopiv", or "lu".
/// Allocates backend pivots matching A's descriptor and records them in ipiv_out if non-null.
template <typename T>
void solve_nonhermitian_direct(
    int n, int nrhs, T* A, const ArrayDesc& desc_A,
    T* B, const ArrayDesc& desc_B, const std::string& solver,
    int* ipiv_work = nullptr);

/// Factor A in place using selected LU solver ("bpiv", "nopiv", or "lu").
template <typename T>
void factor_nonhermitian_direct(
    int n, T* A, const ArrayDesc& desc_A,
    const std::string& solver, int* ipiv_work);

/// Reuse LU factors of A to solve op(A) * X = B in place (trans = 'N', 'T', 'C').
template <typename T>
void solve_factored_nonhermitian_direct(
    char trans, int n, int nrhs, T* A_lu, const ArrayDesc& desc_A,
    T* B, const ArrayDesc& desc_B, const std::string& solver,
    int* ipiv_work);

}  // namespace librpa_int
