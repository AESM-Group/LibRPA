#include "wc_direct_solver.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#ifdef LIBRPA_USE_DDLA
#include <ddla/ddla_vector.h>
#endif

#include "../math/lapack_connector.h"
#include "../utils/error.h"

namespace librpa_int
{
namespace
{

template <typename T>
class BackendBuffer
{
public:
    BackendBuffer(const ArrayDesc& desc, std::size_t min_count)
        : count_(std::max<std::size_t>(1, min_count))
#ifdef LIBRPA_USE_DDLA
          , handle_(desc.ddla_handle())
#endif
    {
#ifdef LIBRPA_USE_DDLA
        if (handle_ != nullptr)
        {
            ddla_buf_ = std::make_unique<ddla::vector<T>>(handle_, count_);
            return;
        }
#endif
        (void)desc;
        host_buf_.assign(count_, T{});
    }

    T* data()
    {
#ifdef LIBRPA_USE_DDLA
        if (handle_ != nullptr) return ddla_buf_->data();
#endif
        return host_buf_.data();
    }

    std::size_t size() const noexcept { return count_; }

private:
    std::size_t count_;
#ifdef LIBRPA_USE_DDLA
    ddla::DdlaHandle_t handle_ = nullptr;
    std::unique_ptr<ddla::vector<T>> ddla_buf_;
#endif
    std::vector<T> host_buf_;
};

template <typename T>
T conj_val(const T& x)
{
    if constexpr (is_complex_t<T>::value)
        return std::conj(x);
    else
        return x;
}

template <typename T>
void local_axpy(int n_loc, const T& alpha, const T* x, int incx, T* y, int incy, const ArrayDesc& desc)
{
    if (n_loc <= 0) return;
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
    if (desc.ddla_handle() != nullptr &&
        ddla::ddlaGetBackend(desc.ddla_handle()) == ddla::DdlaBackend::GPU)
    {
        ddla::axpy(desc.ddla_handle(), n_loc, alpha, x, incx, y, incy);
        return;
    }
#endif
    (void)desc;
    LapackConnector::axpy(n_loc, alpha, x, incx, y, incy);
}

ArrayDesc make_matched_desc(const ArrayDesc& ref, int m, int n)
{
    ArrayDesc d(ref.ictxt());
    d.init(m, n, ref.mb(), ref.nb(), ref.irsrc(), ref.icsrc());
    d.set_linear_algorithm(ref.use_ddla_linear() ? "ddla" : "scalapack");
#ifdef LIBRPA_USE_DDLA
    d.set_ddla_handle(ref.ddla_handle());
#endif
    return d;
}

std::size_t storage_size(const ArrayDesc& d)
{
    return std::max<std::size_t>(1, static_cast<std::size_t>(d.lld()) * d.n_loc());
}

template <typename T>
T gather_scalar_1x1(const T* buf, const ArrayDesc& desc_1x1)
{
    T val{};
    if (desc_1x1.indx_g2l_r(0) >= 0 && desc_1x1.indx_g2l_c(0) >= 0)
    {
        LaConnector::copy_local(&val, buf, 1, desc_1x1);
        LaConnector::synchronize(desc_1x1);
    }
    T out{};
    if constexpr (is_complex_t<T>::value)
        MPI_Allreduce(&val, &out, 1, MPI_DOUBLE_COMPLEX, MPI_SUM, desc_1x1.comm());
    else
        MPI_Allreduce(&val, &out, 1, MPI_DOUBLE, MPI_SUM, desc_1x1.comm());
    return out;
}

template <typename T>
std::vector<T> gather_small_vec(const T* buf, const ArrayDesc& desc_v, int len)
{
    std::vector<T> local_host(storage_size(desc_v), T{});
    if (desc_v.m_loc() > 0 && desc_v.n_loc() > 0)
    {
        LaConnector::copy_local(local_host.data(), buf, local_host.size(), desc_v);
        LaConnector::synchronize(desc_v);
    }
    std::vector<T> part(len, T{});
    const int jc = desc_v.indx_g2l_c(0);
    if (jc >= 0)
    {
        for (int i = 0; i < len; ++i)
        {
            const int ir = desc_v.indx_g2l_r(i);
            if (ir >= 0) part[i] = local_host[ir + static_cast<std::size_t>(desc_v.lld()) * jc];
        }
    }
    std::vector<T> global(len, T{});
    if constexpr (is_complex_t<T>::value)
        MPI_Allreduce(part.data(), global.data(), len, MPI_DOUBLE_COMPLEX, MPI_SUM, desc_v.comm());
    else
        MPI_Allreduce(part.data(), global.data(), len, MPI_DOUBLE, MPI_SUM, desc_v.comm());
    return global;
}

template <typename T>
void scatter_small_vec(const std::vector<T>& src, int len, T* dst, const ArrayDesc& desc_v)
{
    std::vector<T> local_host(storage_size(desc_v), T{});
    const int jc = desc_v.indx_g2l_c(0);
    if (jc >= 0)
    {
        for (int i = 0; i < len; ++i)
        {
            const int ir = desc_v.indx_g2l_r(i);
            if (ir >= 0) local_host[ir + static_cast<std::size_t>(desc_v.lld()) * jc] = src[i];
        }
    }
    if (desc_v.m_loc() > 0 && desc_v.n_loc() > 0)
    {
        LaConnector::copy_local(dst, local_host.data(), local_host.size(), desc_v);
        LaConnector::synchronize(desc_v);
    }
}

template <typename T>
T dist_dot(int n, const T* x, const T* y, const ArrayDesc& desc_u0, T* s_buf, const ArrayDesc& desc_1x1)
{
    LaConnector::pgemm('C', 'N', 1, 1, n, T(1), x, 1, 1, desc_u0, y, 1, 1, desc_u0,
                       T(0), s_buf, 1, 1, desc_1x1);
    return gather_scalar_1x1(s_buf, desc_1x1);
}

template <typename T, typename Real = typename to_real<T>::type>
Real dist_norm(int n, const T* x, const ArrayDesc& desc_u0, T* s_buf, const ArrayDesc& desc_1x1)
{
    return std::sqrt(std::max(Real(0), std::real(dist_dot(n, x, x, desc_u0, s_buf, desc_1x1))));
}

template <typename T>
void fill_probe_vec(int n, int seed, T* dst, const ArrayDesc& desc_u0)
{
    std::vector<T> host(storage_size(desc_u0), T{});
    const int jc = desc_u0.indx_g2l_c(0);
    if (jc >= 0)
    {
        for (int il = 0; il < desc_u0.m_loc(); ++il)
        {
            const int g = desc_u0.indx_l2g_r(il);
            const double re = 1.0 + 0.13 * std::sin(0.37 * (g + 1) + 0.11 * (seed + 1)) +
                              0.05 * std::cos(0.71 * (g + 1) * (seed + 2));
            if constexpr (is_complex_t<T>::value)
            {
                const double im = 0.03 * std::sin(0.53 * (g + 1) + 0.19 * (seed + 1));
                host[il + static_cast<std::size_t>(desc_u0.lld()) * jc] = T(re, im);
            }
            else
            {
                host[il + static_cast<std::size_t>(desc_u0.lld()) * jc] = T(re);
            }
        }
    }
    if (desc_u0.m_loc() > 0 && desc_u0.n_loc() > 0)
    {
        LaConnector::copy_local(dst, host.data(), host.size(), desc_u0);
        LaConnector::synchronize(desc_u0);
    }
}

template <typename T>
void canonicalize_vector_phase(int n, T* vec, const ArrayDesc& desc_u0)
{
    std::vector<T> local_host(storage_size(desc_u0), T{});
    if (desc_u0.m_loc() > 0 && desc_u0.n_loc() > 0)
    {
        LaConnector::copy_local(local_host.data(), vec, local_host.size(), desc_u0);
        LaConnector::synchronize(desc_u0);
    }
    struct { double val; int idx; } local_max{-1.0, n}, global_max{-1.0, n};
    T local_entry{};
    const int jc = desc_u0.indx_g2l_c(0);
    if (jc >= 0)
    {
        for (int il = 0; il < desc_u0.m_loc(); ++il)
        {
            const int g = desc_u0.indx_l2g_r(il);
            const T v = local_host[il + static_cast<std::size_t>(desc_u0.lld()) * jc];
            const double mag = std::abs(v);
            if (mag > local_max.val || (mag == local_max.val && g < local_max.idx))
            {
                local_max.val = mag;
                local_max.idx = g;
                local_entry = v;
            }
        }
    }
    MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE_INT, MPI_MAXLOC, desc_u0.comm());
    if (!(global_max.val > 0.0) || global_max.idx >= n) return;
    T pivot_val{};
    if (jc >= 0)
    {
        const int gr = desc_u0.indx_g2l_r(global_max.idx);
        if (gr >= 0) pivot_val = local_host[gr + static_cast<std::size_t>(desc_u0.lld()) * jc];
    }
    T shared_pivot{};
    if constexpr (is_complex_t<T>::value)
        MPI_Allreduce(&pivot_val, &shared_pivot, 1, MPI_DOUBLE_COMPLEX, MPI_SUM, desc_u0.comm());
    else
        MPI_Allreduce(&pivot_val, &shared_pivot, 1, MPI_DOUBLE, MPI_SUM, desc_u0.comm());
    if (std::abs(shared_pivot) == 0.0) return;
    const T phase = conj_val(shared_pivot) / T(std::abs(shared_pivot));
    if (desc_u0.m_loc() > 0 && desc_u0.n_loc() > 0)
    {
        LaConnector::scal(desc_u0.m_loc(), phase, vec, 1, desc_u0);
    }
}

template <typename T, typename Real = typename to_real<T>::type>
void solve_small_host_hermitian(int k, std::vector<T>& H, std::vector<Real>& evals)
{
    evals.assign(k, Real(0));
    if (k <= 0) return;
    for (int j = 0; j < k; ++j)
    {
        for (int i = 0; i < j; ++i)
        {
            const T avg = Real(0.5) * (H[i + k * j] + conj_val(H[j + k * i]));
            H[i + k * j] = avg;
            H[j + k * i] = conj_val(avg);
        }
        H[j + k * j] = std::real(H[j + k * j]);
    }
    int info = 0;
    T work_q{};
    if constexpr (is_complex_t<T>::value)
    {
        std::vector<Real> rwork(std::max(1, 3 * k - 2));
        LapackConnector::heev_f('V', 'U', k, H.data(), k, evals.data(), &work_q, -1, rwork.data(), info);
        if (info != 0) throw LIBRPA_RUNTIME_ERROR("heev workspace query failed in Lanczos");
        std::vector<T> work(std::max(1, static_cast<int>(std::real(work_q))));
        LapackConnector::heev_f('V', 'U', k, H.data(), k, evals.data(), work.data(),
                                static_cast<int>(work.size()), rwork.data(), info);
    }
    else
    {
        LapackConnector::syev_f('V', 'U', k, H.data(), k, evals.data(), &work_q, -1, info);
        if (info != 0) throw LIBRPA_RUNTIME_ERROR("syev workspace query failed in Lanczos");
        std::vector<T> work(std::max(1, static_cast<int>(work_q)));
        LapackConnector::syev_f('V', 'U', k, H.data(), k, evals.data(), work.data(),
                                static_cast<int>(work.size()), info);
    }
    if (info != 0) throw LIBRPA_RUNTIME_ERROR("small Hermitian eigensolver failed in Lanczos");
}

bool use_ddla_dispatch(const ArrayDesc& desc)
{
#ifdef LIBRPA_USE_DDLA
    if (desc.use_ddla_linear()) return true;
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
    if (desc.ddla_handle() != nullptr &&
        ddla::ddlaGetBackend(desc.ddla_handle()) == ddla::DdlaBackend::GPU)
        return true;
#endif
#endif
    (void)desc;
    return false;
}

void check_lu_info(const ArrayDesc& desc, int info, const char* stage)
{
    int lo = 0, hi = 0;
    MPI_Allreduce(&info, &lo, 1, MPI_INT, MPI_MIN, desc.comm());
    MPI_Allreduce(&info, &hi, 1, MPI_INT, MPI_MAX, desc.comm());
    const int merged = lo < 0 ? lo : hi;
    if (merged != 0)
    {
        throw LIBRPA_RUNTIME_ERROR(std::string(stage) + " failed with info=" + std::to_string(merged));
    }
}

}  // namespace

template <typename T, typename Real>
void find_largest_eigenpair_lanczos(
    const T* A, const ArrayDesc& desc_A, int n,
    Real& lambda0, T* u0, const ArrayDesc& desc_u0,
    Real tol)
{
    if (n <= 0) throw std::invalid_argument("find_largest_eigenpair_lanczos: n must be positive");
    const auto desc_1x1 = make_matched_desc(desc_A, 1, 1);
    BackendBuffer<T> s_buf(desc_1x1, storage_size(desc_1x1));
    if (n == 1)
    {
        const T a00 = gather_scalar_1x1(A, desc_A);
        lambda0 = std::real(a00);
        const std::vector<T> one{T(1)};
        scatter_small_vec(one, 1, u0, desc_u0);
        return;
    }

    const int k_max = std::min(n, 32);
    const auto desc_Q = make_matched_desc(desc_A, n, k_max);
    const auto desc_h = make_matched_desc(desc_A, k_max, 1);
    BackendBuffer<T> Q(desc_Q, storage_size(desc_Q));
    BackendBuffer<T> v_cur(desc_u0, storage_size(desc_u0));
    BackendBuffer<T> w(desc_u0, storage_size(desc_u0));
    BackendBuffer<T> h_buf(desc_h, storage_size(desc_h));
    BackendBuffer<T> c_buf(desc_h, storage_size(desc_h));

    fill_probe_vec(n, 0, v_cur.data(), desc_u0);
    Real nrm0 = dist_norm(n, v_cur.data(), desc_u0, s_buf.data(), desc_1x1);
    if (!(nrm0 > Real(0))) throw LIBRPA_RUNTIME_ERROR("Lanczos initial vector has zero norm");
    if (desc_u0.m_loc() > 0 && desc_u0.n_loc() > 0)
        LaConnector::scal(static_cast<int>(storage_size(desc_u0)), T(1.0 / nrm0), v_cur.data(), 1, desc_u0);

    bool converged = false;
    int probe_seed = 1;
    const int max_restarts = 8;

    for (int restart = 0; restart < max_restarts && !converged; ++restart)
    {
        LaConnector::zero_local(Q.data(), storage_size(desc_Q), desc_Q);
        std::vector<T> H(k_max * k_max, T{});
        int k_used = 0;

        for (int j = 0; j < k_max; ++j)
        {
            // Store v_cur into column j of Q via rank-1 outer product Q += v_cur * e_j^T (unit offsets).
            std::vector<T> ej(k_max, T{});
            ej[j] = T(1);
            scatter_small_vec(ej, k_max, h_buf.data(), desc_h);
            LaConnector::pgemm('N', 'T', n, k_max, 1, T(1), v_cur.data(), 1, 1, desc_u0,
                               h_buf.data(), 1, 1, desc_h, T(1), Q.data(), 1, 1, desc_Q);
            k_used = j + 1;

            // w = A * v_cur
            LaConnector::pgemm('N', 'N', n, 1, n, T(1), A, 1, 1, desc_A,
                               v_cur.data(), 1, 1, desc_u0, T(0), w.data(), 1, 1, desc_u0);
            const Real nrm_before = dist_norm(n, w.data(), desc_u0, s_buf.data(), desc_1x1);

            // Two-pass DGKS reorthogonalization against Q(:, 0..j).
            std::vector<T> h_col(k_used, T{});
            for (int pass = 0; pass < 2; ++pass)
            {
                LaConnector::pgemm('C', 'N', k_used, 1, n, T(1), Q.data(), 1, 1, desc_Q,
                                   w.data(), 1, 1, desc_u0, T(0), h_buf.data(), 1, 1, desc_h);
                LaConnector::pgemm('N', 'N', n, 1, k_used, T(-1), Q.data(), 1, 1, desc_Q,
                                   h_buf.data(), 1, 1, desc_h, T(1), w.data(), 1, 1, desc_u0);
                const auto d = gather_small_vec(h_buf.data(), desc_h, k_used);
                for (int i = 0; i < k_used; ++i) h_col[i] += d[i];
            }
            for (int i = 0; i < k_used; ++i) H[i + k_max * j] = h_col[i];

            if (j + 1 >= k_max) break;

            Real beta = dist_norm(n, w.data(), desc_u0, s_buf.data(), desc_1x1);
            if (beta > Real(1e-13) * std::max(Real(1), nrm_before))
            {
                H[(j + 1) + k_max * j] = T(beta);
                H[j + k_max * (j + 1)] = T(beta);
                if (desc_u0.m_loc() > 0 && desc_u0.n_loc() > 0)
                {
                    LaConnector::copy_local(v_cur.data(), w.data(), storage_size(desc_u0), desc_u0);
                    LaConnector::scal(static_cast<int>(storage_size(desc_u0)), T(1.0 / beta), v_cur.data(), 1, desc_u0);
                }
            }
            else
            {
                // Invariant subspace reached: inject deterministic orthogonalized probe if needed.
                bool found_orth = false;
                for (int attempt = 0; attempt < 4 && !found_orth; ++attempt)
                {
                    fill_probe_vec(n, probe_seed++, w.data(), desc_u0);
                    for (int pass = 0; pass < 2; ++pass)
                    {
                        LaConnector::pgemm('C', 'N', k_used, 1, n, T(1), Q.data(), 1, 1, desc_Q,
                                           w.data(), 1, 1, desc_u0, T(0), h_buf.data(), 1, 1, desc_h);
                        LaConnector::pgemm('N', 'N', n, 1, k_used, T(-1), Q.data(), 1, 1, desc_Q,
                                           h_buf.data(), 1, 1, desc_h, T(1), w.data(), 1, 1, desc_u0);
                    }
                    beta = dist_norm(n, w.data(), desc_u0, s_buf.data(), desc_1x1);
                    if (beta > Real(1e-12))
                    {
                        found_orth = true;
                        if (desc_u0.m_loc() > 0 && desc_u0.n_loc() > 0)
                        {
                            LaConnector::copy_local(v_cur.data(), w.data(), storage_size(desc_u0), desc_u0);
                            LaConnector::scal(static_cast<int>(storage_size(desc_u0)), T(1.0 / beta), v_cur.data(), 1, desc_u0);
                        }
                    }
                }
                if (!found_orth) break;
            }
        }

        std::vector<T> H_sub(k_used * k_used, T{});
        for (int j = 0; j < k_used; ++j)
            for (int i = 0; i < k_used; ++i)
                H_sub[i + k_used * j] = H[i + k_max * j];
        std::vector<Real> evals;
        solve_small_host_hermitian(k_used, H_sub, evals);

        std::vector<T> y0(k_used, T{});
        for (int i = 0; i < k_used; ++i) y0[i] = H_sub[i + k_used * (k_used - 1)];
        scatter_small_vec(y0, k_used, c_buf.data(), desc_h);
        LaConnector::pgemm('N', 'N', n, 1, k_used, T(1), Q.data(), 1, 1, desc_Q,
                           c_buf.data(), 1, 1, desc_h, T(0), u0, 1, 1, desc_u0);

        const Real u_nrm = dist_norm(n, u0, desc_u0, s_buf.data(), desc_1x1);
        if (u_nrm > Real(0) && desc_u0.m_loc() > 0 && desc_u0.n_loc() > 0)
            LaConnector::scal(static_cast<int>(storage_size(desc_u0)), T(1.0 / u_nrm), u0, 1, desc_u0);

        LaConnector::pgemm('N', 'N', n, 1, n, T(1), A, 1, 1, desc_A,
                           u0, 1, 1, desc_u0, T(0), w.data(), 1, 1, desc_u0);
        lambda0 = std::real(dist_dot(n, u0, w.data(), desc_u0, s_buf.data(), desc_1x1));
        if (desc_u0.m_loc() > 0 && desc_u0.n_loc() > 0)
            local_axpy(static_cast<int>(storage_size(desc_u0)), T(-lambda0), u0, 1, w.data(), 1, desc_u0);
        const Real res_nrm = dist_norm(n, w.data(), desc_u0, s_buf.data(), desc_1x1);
        const Real rel_res = res_nrm / std::max(Real(1), std::abs(lambda0));
        if (rel_res <= tol)
        {
            converged = true;
            break;
        }
        if (desc_u0.m_loc() > 0 && desc_u0.n_loc() > 0)
            LaConnector::copy_local(v_cur.data(), u0, storage_size(desc_u0), desc_u0);
    }

    if (!converged)
    {
        // Guaranteed fallback on extreme adversarial/degenerate spectra.
        BackendBuffer<T> A_copy(desc_A, storage_size(desc_A));
        BackendBuffer<T> Z(desc_A, storage_size(desc_A));
        LaConnector::copy_local(A_copy.data(), A, storage_size(desc_A), desc_A);
        std::vector<Real> evals(n, Real(0));
        int info = 0;
        const std::string eigen_method = desc_A.use_ddla_linear() ? "ddla" : "scalapack";
        LaConnector::pheev('V', 'U', n, A_copy.data(), 1, 1, desc_A, evals.data(),
                           Z.data(), 1, 1, desc_A, info, eigen_method);
        if (info != 0) throw LIBRPA_RUNTIME_ERROR("Lanczos fallback pheev failed");
        lambda0 = evals[n - 1];
        std::vector<T> en(k_max, T{});
        // Extract column n-1 using unit-offset vector e_{n-1} on matching descriptor:
        const auto desc_full = make_matched_desc(desc_A, n, 1);
        BackendBuffer<T> e_last(desc_full, storage_size(desc_full));
        std::vector<T> host_e(storage_size(desc_full), T{});
        if (desc_full.indx_g2l_c(0) >= 0 && desc_full.indx_g2l_r(n - 1) >= 0)
        {
            host_e[desc_full.indx_g2l_r(n - 1) + static_cast<std::size_t>(desc_full.lld()) * desc_full.indx_g2l_c(0)] = T(1);
        }
        if (desc_full.m_loc() > 0 && desc_full.n_loc() > 0)
            LaConnector::copy_local(e_last.data(), host_e.data(), host_e.size(), desc_full);
        LaConnector::pgemm('N', 'N', n, 1, n, T(1), Z.data(), 1, 1, desc_A,
                           e_last.data(), 1, 1, desc_full, T(0), u0, 1, 1, desc_u0);
    }
    canonicalize_vector_phase(n, u0, desc_u0);
}

#ifdef LIBRPA_USE_DDLA
template <typename T>
int find_largest_eigenpair_krylov(const T* A, T* scratch, const ArrayDesc& desc_A,
                                  double& lambda0, T* u0, const ArrayDesc& desc_u0,
                                  double& relative_residual)
{
    const int n = desc_A.m();
    // The LU product tile is idle until the frequency loop. DDLA scales A in place.
    if (desc_A.m_loc() && desc_A.n_loc())
        LaConnector::copy_local(scratch, A, storage_size(desc_A), desc_A);
    const int cycles = LaConnector::largest_hermitian_krylov(
        scratch, desc_A, lambda0, u0, desc_u0, 1e-13);
    canonicalize_vector_phase(n, u0, desc_u0);

    // Test the original, unscaled operator with the same criterion as Lanczos.
    const auto scalar = make_matched_desc(desc_A, 1, 1);
    BackendBuffer<T> s(scalar, storage_size(scalar));
    BackendBuffer<T> r(desc_u0, storage_size(desc_u0));
    LaConnector::pgemm('N', 'N', n, 1, n, T(1), A, 1, 1, desc_A,
                       u0, 1, 1, desc_u0, T(0), r.data(), 1, 1, desc_u0);
    if (desc_u0.m_loc() && desc_u0.n_loc())
        local_axpy(desc_u0.m_loc(), T(-lambda0), u0, 1, r.data(), 1, desc_u0);
    const double norm2 = std::real(dist_dot(n, u0, u0, desc_u0, s.data(), scalar));
    const double res2 = std::real(dist_dot(n, r.data(), r.data(), desc_u0, s.data(), scalar));
    relative_residual = std::sqrt(res2) / std::max(1.0, std::abs(lambda0));
    if (!std::isfinite(norm2) || std::abs(norm2 - 1.0) > 1e-12 ||
        !std::isfinite(lambda0) || !std::isfinite(relative_residual) || relative_residual > 1e-12)
        throw LIBRPA_RUNTIME_ERROR("DDLA Krylov Gamma eigenpair failed the original Coulomb residual check");
    return cycles;
}

template int find_largest_eigenpair_krylov<double>(
    const double*, double*, const ArrayDesc&, double&, double*, const ArrayDesc&, double&);
template int find_largest_eigenpair_krylov<std::complex<double>>(
    const std::complex<double>*, std::complex<double>*, const ArrayDesc&, double&,
    std::complex<double>*, const ArrayDesc&, double&);
#endif

template <typename T>
void build_householder_vector(
    const T* u0, const ArrayDesc& desc_u0, int n,
    T* w, T& sigma)
{
    (void)n;
    const std::size_t vec_sz = storage_size(desc_u0);
    std::vector<T> host_w(vec_sz, T{});
    if (desc_u0.m_loc() > 0 && desc_u0.n_loc() > 0)
    {
        LaConnector::copy_local(host_w.data(), u0, vec_sz, desc_u0);
        LaConnector::synchronize(desc_u0);
    }
    T local_u00{};
    const int r0 = desc_u0.indx_g2l_r(0), c0 = desc_u0.indx_g2l_c(0);
    if (r0 >= 0 && c0 >= 0) local_u00 = host_w[r0 + static_cast<std::size_t>(desc_u0.lld()) * c0];
    T u00{};
    if constexpr (is_complex_t<T>::value)
        MPI_Allreduce(&local_u00, &u00, 1, MPI_DOUBLE_COMPLEX, MPI_SUM, desc_u0.comm());
    else
        MPI_Allreduce(&local_u00, &u00, 1, MPI_DOUBLE, MPI_SUM, desc_u0.comm());

    const double mag0 = std::abs(u00);
    sigma = (mag0 == 0.0) ? T(1.0) : T(-u00 / mag0);
    if (r0 >= 0 && c0 >= 0) host_w[r0 + static_cast<std::size_t>(desc_u0.lld()) * c0] -= sigma;

    if (desc_u0.m_loc() > 0 && desc_u0.n_loc() > 0)
    {
        LaConnector::copy_local(w, host_w.data(), vec_sz, desc_u0);
        LaConnector::synchronize(desc_u0);
    }
    const auto desc_1x1 = make_matched_desc(desc_u0, 1, 1);
    BackendBuffer<T> s_buf(desc_1x1, storage_size(desc_1x1));
    const double nrm = dist_norm(n, w, desc_u0, s_buf.data(), desc_1x1);
    if (!(nrm > 0.0)) throw LIBRPA_RUNTIME_ERROR("build_householder_vector produced zero vector");
    if (desc_u0.m_loc() > 0 && desc_u0.n_loc() > 0)
        LaConnector::scal(static_cast<int>(vec_sz), T(1.0 / nrm), w, 1, desc_u0);
}

template <typename T>
void apply_householder_similarity(
    int n, T* A, const ArrayDesc& desc_A,
    const T* w, const ArrayDesc& desc_u0)
{
    if (n <= 0) return;
    const std::size_t vec_sz = storage_size(desc_u0);
    BackendBuffer<T> p(desc_u0, vec_sz);
    BackendBuffer<T> q(desc_u0, vec_sz);
    const auto desc_1x1 = make_matched_desc(desc_A, 1, 1);
    BackendBuffer<T> s_buf(desc_1x1, storage_size(desc_1x1));

    // p = A * w, q = A^H * w
    LaConnector::pgemm('N', 'N', n, 1, n, T(1), A, 1, 1, desc_A, w, 1, 1, desc_u0, T(0), p.data(), 1, 1, desc_u0);
    LaConnector::pgemm('C', 'N', n, 1, n, T(1), A, 1, 1, desc_A, w, 1, 1, desc_u0, T(0), q.data(), 1, 1, desc_u0);
    const T alpha = dist_dot(n, w, p.data(), desc_u0, s_buf.data(), desc_1x1);

    // z = p - alpha * w (in p), y = q - conj(alpha) * w (in q)
    if (desc_u0.m_loc() > 0 && desc_u0.n_loc() > 0)
    {
        local_axpy(static_cast<int>(vec_sz), -alpha, w, 1, p.data(), 1, desc_u0);
        local_axpy(static_cast<int>(vec_sz), -conj_val(alpha), w, 1, q.data(), 1, desc_u0);
    }
    // H A H = A - 2 w y^H - 2 z w^H
    LaConnector::pgemm('N', 'C', n, n, 1, T(-2), w, 1, 1, desc_u0, q.data(), 1, 1, desc_u0, T(1), A, 1, 1, desc_A);
    LaConnector::pgemm('N', 'C', n, n, 1, T(-2), p.data(), 1, 1, desc_u0, w, 1, 1, desc_u0, T(1), A, 1, 1, desc_A);
}

template <typename T>
void apply_householder_left(
    int n, int ncols, T* cols, const ArrayDesc& desc_cols,
    const T* w, const ArrayDesc& desc_u0)
{
    if (n <= 0 || ncols <= 0) return;
    const auto desc_row = make_matched_desc(desc_u0, 1, ncols);
    BackendBuffer<T> wh_c(desc_row, storage_size(desc_row));
    LaConnector::pgemm('C', 'N', 1, ncols, n, T(1), w, 1, 1, desc_u0, cols, 1, 1, desc_cols,
                       T(0), wh_c.data(), 1, 1, desc_row);
    LaConnector::pgemm('N', 'N', n, ncols, 1, T(-2), w, 1, 1, desc_u0, wh_c.data(), 1, 1, desc_row,
                       T(1), cols, 1, 1, desc_cols);
}

template <typename T>
void factor_nonhermitian_direct(
    int n, T* A, const ArrayDesc& desc_A,
    const std::string& solver, int* ipiv_work)
{
    if (n <= 0) return;
    int info = 0;
    if (solver == "nopiv")
    {
        LaConnector::pgetrf_nopiv(n, n, A, 1, 1, desc_A, info);
        check_lu_info(desc_A, info, "pgetrf_nopiv");
    }
    else if (solver == "lu" || solver == "scalapack")
    {
        if (ipiv_work == nullptr)
            throw std::invalid_argument("factor_nonhermitian_direct: lu solver requires pivot storage");
        LaConnector::pgetrf(n, n, A, 1, 1, desc_A, ipiv_work, info);
        check_lu_info(desc_A, info, "pgetrf");
    }
    else
    {
        if (use_ddla_dispatch(desc_A) && desc_A.mb() == desc_A.nb())
        {
            if (ipiv_work == nullptr)
                throw std::invalid_argument("factor_nonhermitian_direct: bpiv solver requires pivot storage");
            LaConnector::pgetrf_bpiv(n, n, A, 1, 1, desc_A, ipiv_work, info);
            check_lu_info(desc_A, info, "pgetrf_bpiv");
        }
        else
        {
            if (ipiv_work == nullptr)
                throw std::invalid_argument("factor_nonhermitian_direct: fallback lu solver requires pivot storage");
            LaConnector::pgetrf(n, n, A, 1, 1, desc_A, ipiv_work, info);
            check_lu_info(desc_A, info, "pgetrf");
        }
    }
}

template <typename T>
void solve_factored_nonhermitian_direct(
    char trans, int n, int nrhs, T* A_lu, const ArrayDesc& desc_A,
    T* B, const ArrayDesc& desc_B, const std::string& solver,
    int* ipiv_work)
{
    if (n <= 0 || nrhs <= 0) return;
    int info = 0;
    if (solver == "nopiv")
    {
        LaConnector::pgetrs_nopiv(trans, n, nrhs, A_lu, 1, 1, desc_A, B, 1, 1, desc_B, info);
        check_lu_info(desc_A, info, "pgetrs_nopiv");
    }
    else if (solver == "lu" || solver == "scalapack")
    {
        if (ipiv_work == nullptr)
            throw std::invalid_argument("solve_factored_nonhermitian_direct: lu solver requires pivot storage");
        LaConnector::pgetrs(trans, n, nrhs, A_lu, 1, 1, desc_A, ipiv_work, B, 1, 1, desc_B, info);
        check_lu_info(desc_A, info, "pgetrs");
    }
    else
    {
        if (use_ddla_dispatch(desc_A) && desc_A.mb() == desc_A.nb())
        {
            if (ipiv_work == nullptr)
                throw std::invalid_argument("solve_factored_nonhermitian_direct: bpiv solver requires pivot storage");
            LaConnector::pgetrs_bpiv(trans, n, nrhs, A_lu, 1, 1, desc_A, ipiv_work, B, 1, 1, desc_B, info);
            check_lu_info(desc_A, info, "pgetrs_bpiv");
        }
        else
        {
            if (ipiv_work == nullptr)
                throw std::invalid_argument("solve_factored_nonhermitian_direct: fallback lu solver requires pivot storage");
            LaConnector::pgetrs(trans, n, nrhs, A_lu, 1, 1, desc_A, ipiv_work, B, 1, 1, desc_B, info);
            check_lu_info(desc_A, info, "pgetrs");
        }
    }
}

template <typename T>
void solve_nonhermitian_direct(
    int n, int nrhs, T* A, const ArrayDesc& desc_A,
    T* B, const ArrayDesc& desc_B, const std::string& solver,
    int* ipiv_work)
{
    if (n <= 0 || nrhs <= 0) return;
    BackendBuffer<int> local_piv(desc_A, desc_A.m_loc() + desc_A.mb());
    int* piv = ipiv_work != nullptr ? ipiv_work : (solver == "nopiv" ? nullptr : local_piv.data());
    factor_nonhermitian_direct(n, A, desc_A, solver, piv);
    solve_factored_nonhermitian_direct('N', n, nrhs, A, desc_A, B, desc_B, solver, piv);
}

template void find_largest_eigenpair_lanczos<double, double>(
    const double*, const ArrayDesc&, int, double&, double*, const ArrayDesc&, double);
template void find_largest_eigenpair_lanczos<std::complex<double>, double>(
    const std::complex<double>*, const ArrayDesc&, int, double&, std::complex<double>*, const ArrayDesc&, double);
template void build_householder_vector<double>(const double*, const ArrayDesc&, int, double*, double&);
template void build_householder_vector<std::complex<double>>(
    const std::complex<double>*, const ArrayDesc&, int, std::complex<double>*, std::complex<double>&);
template void apply_householder_similarity<double>(int, double*, const ArrayDesc&, const double*, const ArrayDesc&);
template void apply_householder_similarity<std::complex<double>>(
    int, std::complex<double>*, const ArrayDesc&, const std::complex<double>*, const ArrayDesc&);
template void apply_householder_left<double>(int, int, double*, const ArrayDesc&, const double*, const ArrayDesc&);
template void apply_householder_left<std::complex<double>>(
    int, int, std::complex<double>*, const ArrayDesc&, const std::complex<double>*, const ArrayDesc&);
template void factor_nonhermitian_direct<double>(int, double*, const ArrayDesc&, const std::string&, int*);
template void factor_nonhermitian_direct<std::complex<double>>(
    int, std::complex<double>*, const ArrayDesc&, const std::string&, int*);
template void solve_factored_nonhermitian_direct<double>(
    char, int, int, double*, const ArrayDesc&, double*, const ArrayDesc&, const std::string&, int*);
template void solve_factored_nonhermitian_direct<std::complex<double>>(
    char, int, int, std::complex<double>*, const ArrayDesc&, std::complex<double>*, const ArrayDesc&,
    const std::string&, int*);
template void solve_nonhermitian_direct<double>(
    int, int, double*, const ArrayDesc&, double*, const ArrayDesc&, const std::string&, int*);
template void solve_nonhermitian_direct<std::complex<double>>(
    int, int, std::complex<double>*, const ArrayDesc&, std::complex<double>*, const ArrayDesc&,
    const std::string&, int*);

}  // namespace librpa_int
