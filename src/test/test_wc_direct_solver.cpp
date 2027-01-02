#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef LIBRPA_USE_DDLA
#include <ddla/ddla_vector.h>
#endif

#include "../core/wc_direct_solver.h"
#include "../math/la_connector.h"
#include "../math/lapack_connector.h"
#include "../math/utils_matrix_m_mpi.h"

using namespace librpa_int;

namespace
{

template <typename T>
T conj_val(const T& x)
{
    if constexpr (is_complex_t<T>::value)
        return std::conj(x);
    else
        return x;
}

void require(bool cond, const char* msg, MPI_Comm comm)
{
    int bad = cond ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, comm);
    if (bad) throw std::runtime_error(msg);
}

template <typename T>
std::vector<T> gather_matrix(const T* loc, const ArrayDesc& desc)
{
    const int m = desc.m(), n = desc.n();
    std::vector<T> host_loc(std::max<std::size_t>(1, std::size_t(desc.lld()) * desc.n_loc()), T{});
    if (desc.m_loc() > 0 && desc.n_loc() > 0)
    {
        LaConnector::copy_local(host_loc.data(), loc, host_loc.size(), desc);
        LaConnector::synchronize(desc);
    }
    std::vector<T> part(std::size_t(m) * n, T{}), full(std::size_t(m) * n, T{});
    for (int jc = 0; jc < desc.n_loc(); ++jc)
        for (int ir = 0; ir < desc.m_loc(); ++ir)
            part[desc.indx_l2g_r(ir) + std::size_t(m) * desc.indx_l2g_c(jc)] =
                host_loc[ir + std::size_t(desc.lld()) * jc];
    if constexpr (is_complex_t<T>::value)
        MPI_Allreduce(part.data(), full.data(), m * n, MPI_DOUBLE_COMPLEX, MPI_SUM, desc.comm());
    else
        MPI_Allreduce(part.data(), full.data(), m * n, MPI_DOUBLE, MPI_SUM, desc.comm());
    return full;
}

template <typename T>
void scatter_matrix(const std::vector<T>& src, T* dst, const ArrayDesc& desc)
{
    const int m = desc.m();
    std::vector<T> host_loc(std::max<std::size_t>(1, std::size_t(desc.lld()) * desc.n_loc()), T{});
    for (int jc = 0; jc < desc.n_loc(); ++jc)
        for (int ir = 0; ir < desc.m_loc(); ++ir)
            host_loc[ir + std::size_t(desc.lld()) * jc] =
                src[desc.indx_l2g_r(ir) + std::size_t(m) * desc.indx_l2g_c(jc)];
    if (desc.m_loc() > 0 && desc.n_loc() > 0)
    {
        LaConnector::copy_local(dst, host_loc.data(), host_loc.size(), desc);
        LaConnector::synchronize(desc);
    }
}

template <typename T>
void run_lanczos_and_householder_case(BlacsCtxtHandler& grid, int n, int nb, bool ddla, bool gpu)
{
    ArrayDesc desc(grid), desc_u(grid);
    desc.init(n, n, nb, nb, 0, 0);
    desc_u.init(n, 1, nb, nb, 0, 0);
    if (ddla || gpu)
    {
#ifdef LIBRPA_USE_DDLA
        const auto h = gpu ? grid.ddla_handle : grid.ddla_cpu_handle;
        for (auto* d : {&desc, &desc_u})
        {
            d->set_linear_algorithm("ddla");
            d->set_ddla_handle(h);
        }
#endif
    }

    // Build PSD matrix with zero modes (rank n-1 if n>=3) and strong dominant mode.
    std::vector<T> q_mat(std::size_t(n) * n, T{}), A_mat(std::size_t(n) * n, T{});
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
        {
            const double angle = 0.27 * (i + 1) * (j + 1);
            if constexpr (is_complex_t<T>::value)
                q_mat[i + std::size_t(n) * j] = T(std::cos(angle) + 0.1 * (i == j ? n : 0),
                                                  0.2 * std::sin(0.31 * (i - j)));
            else
                q_mat[i + std::size_t(n) * j] = T(std::cos(angle) + 0.1 * (i == j ? n : 0));
        }
    }
    for (int j = 0; j < n - (n >= 3 ? 1 : 0); ++j)
    {
        const double w = (j == 0) ? 150.0 : (1.0 / (1.0 + j * j));
        for (int c = 0; c < n; ++c)
            for (int r = 0; r < n; ++r)
                A_mat[r + std::size_t(n) * c] += T(w) * q_mat[r + std::size_t(n) * j] *
                                                 conj_val(q_mat[c + std::size_t(n) * j]);
    }

    // Serial reference largest eigenvalue
    std::vector<T> A_ref = A_mat;
    std::vector<double> evals(n, 0.0);
    int info = 0;
    T wq{};
    if constexpr (is_complex_t<T>::value)
    {
        std::vector<double> rw(std::max(1, 3 * n - 2));
        LapackConnector::heev_f('V', 'U', n, A_ref.data(), n, evals.data(), &wq, -1, rw.data(), info);
        std::vector<T> wk(std::max(1, int(std::real(wq))));
        LapackConnector::heev_f('V', 'U', n, A_ref.data(), n, evals.data(), wk.data(), wk.size(), rw.data(), info);
    }
    else
    {
        LapackConnector::syev_f('V', 'U', n, A_ref.data(), n, evals.data(), &wq, -1, info);
        std::vector<T> wk(std::max(1, int(wq)));
        LapackConnector::syev_f('V', 'U', n, A_ref.data(), n, evals.data(), wk.data(), wk.size(), info);
    }
    require(info == 0, "serial reference eigensolver failed", grid.comm());
    const double ref_lambda0 = evals[n - 1];

    std::size_t mat_sz = std::max<std::size_t>(1, std::size_t(desc.lld()) * desc.n_loc());
    std::size_t vec_sz = std::max<std::size_t>(1, std::size_t(desc_u.lld()) * desc_u.n_loc());

#ifdef LIBRPA_USE_DDLA
    auto* h = desc.ddla_handle();
    if (h != nullptr)
    {
        ddla::vector<T> dA(h, mat_sz), du(h, vec_sz), dw(h, vec_sz);
        scatter_matrix(A_mat, dA.data(), desc);
        double lam0 = 0.0;
        find_largest_eigenpair_lanczos(dA.data(), desc, n, lam0, du.data(), desc_u);
        require(std::abs(lam0 - ref_lambda0) <= 1e-10 * std::max(1.0, ref_lambda0),
                "Lanczos eigenvalue mismatch (DDLA)", grid.comm());
        ddla::vector<T> scratch(h, mat_sz);
        double residual = 0.0;
        const int cycles = find_largest_eigenpair_krylov(
            dA.data(), scratch.data(), desc, lam0, du.data(), desc_u, residual);
        require(cycles > 0 && residual <= 1e-12, "Krylov residual mismatch", grid.comm());
        require(gather_matrix(dA.data(), desc) == A_mat, "Krylov changed V", grid.comm());
        require(std::abs(lam0 - ref_lambda0) <= 1e-10 * std::max(1.0, ref_lambda0),
                "Krylov eigenvalue mismatch", grid.comm());
        const auto mode = gather_matrix(du.data(), desc_u);
        double projector_error = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                projector_error = std::max(projector_error, std::abs(mode[i] * conj_val(mode[j]) -
                    A_ref[i + n * (n - 1)] * conj_val(A_ref[j + n * (n - 1)])));
        require(projector_error < 1e-10, "Krylov head projector mismatch", grid.comm());
        T sigma{};
        build_householder_vector(du.data(), desc_u, n, dw.data(), sigma);
        apply_householder_similarity(n, dA.data(), desc, dw.data(), desc_u);
        const auto A_hat = gather_matrix(dA.data(), desc);
        require(std::abs(A_hat[0] - T(ref_lambda0)) <= 1e-10 * std::max(1.0, ref_lambda0),
                "Householder (0,0) eigenvalue mismatch", grid.comm());
        for (int i = 1; i < n; ++i)
        {
            require(std::abs(A_hat[i]) <= 1e-9 * std::max(1.0, ref_lambda0),
                    "Householder decoupling col 0 failed", grid.comm());
            require(std::abs(A_hat[std::size_t(n) * i]) <= 1e-9 * std::max(1.0, ref_lambda0),
                    "Householder decoupling row 0 failed", grid.comm());
        }
        return;
    }
#endif
    std::vector<T> hA(mat_sz, T{}), hu(vec_sz, T{}), hw(vec_sz, T{});
    scatter_matrix(A_mat, hA.data(), desc);
    double lam0 = 0.0;
    find_largest_eigenpair_lanczos(hA.data(), desc, n, lam0, hu.data(), desc_u);
    require(std::abs(lam0 - ref_lambda0) <= 1e-10 * std::max(1.0, ref_lambda0),
            "Lanczos eigenvalue mismatch (host)", grid.comm());
    T sigma{};
    build_householder_vector(hu.data(), desc_u, n, hw.data(), sigma);
    apply_householder_similarity(n, hA.data(), desc, hw.data(), desc_u);
    const auto A_hat = gather_matrix(hA.data(), desc);
    require(std::abs(A_hat[0] - T(ref_lambda0)) <= 1e-10 * std::max(1.0, ref_lambda0),
            "Householder (0,0) eigenvalue mismatch (host)", grid.comm());
    for (int i = 1; i < n; ++i)
    {
        require(std::abs(A_hat[i]) <= 1e-9 * std::max(1.0, ref_lambda0),
                "Householder decoupling col 0 failed (host)", grid.comm());
        require(std::abs(A_hat[std::size_t(n) * i]) <= 1e-9 * std::max(1.0, ref_lambda0),
                "Householder decoupling row 0 failed (host)", grid.comm());
    }
}

template <typename T>
void run_linear_solver_case(BlacsCtxtHandler& grid, int n, int nrhs, int nb,
                            const std::string& solver, bool ddla, bool gpu)
{
    ArrayDesc descA(grid), descB(grid);
    descA.init(n, n, nb, nb, 0, 0);
    descB.init(n, nrhs, nb, nrhs == 3 ? 1 : nb, 0, 0);
    if (ddla || gpu)
    {
#ifdef LIBRPA_USE_DDLA
        const auto h = gpu ? grid.ddla_handle : grid.ddla_cpu_handle;
        for (auto* d : {&descA, &descB})
        {
            d->set_linear_algorithm("ddla");
            d->set_ddla_handle(h);
        }
#endif
    }
    // Non-Hermitian strictly diagonally dominant matrix mimicking I - V chi0.
    std::vector<T> A(std::size_t(n) * n, T{}), X(std::size_t(n) * nrhs, T{}), B(std::size_t(n) * nrhs, T{});
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
        {
            if (i == j) A[i + std::size_t(n) * j] = T(2.5 + 0.1 * i);
            else
            {
                const double re = 0.05 / (1 + std::abs(i - j)) * ((i < j) ? 1.0 : -0.6);
                if constexpr (is_complex_t<T>::value)
                    A[i + std::size_t(n) * j] = T(re, 0.02 * ((i < j) ? 1.0 : -0.5));
                else
                    A[i + std::size_t(n) * j] = T(re);
            }
        }
    for (int c = 0; c < nrhs; ++c)
        for (int r = 0; r < n; ++r)
        {
            if constexpr (is_complex_t<T>::value)
                X[r + std::size_t(n) * c] = T(0.1 * (r + 1) - 0.07 * c, 0.03 * (r - c));
            else
                X[r + std::size_t(n) * c] = T(0.1 * (r + 1) - 0.07 * c);
        }
    for (int c = 0; c < nrhs; ++c)
        for (int r = 0; r < n; ++r)
            for (int k = 0; k < n; ++k)
                B[r + std::size_t(n) * c] += A[r + std::size_t(n) * k] * X[k + std::size_t(n) * c];

    // Also test trans='C' right-hand solve A^H * Y = B2.
    std::vector<T> B_conj(std::size_t(n) * nrhs, T{});
    for (int c = 0; c < nrhs; ++c)
        for (int r = 0; r < n; ++r)
            for (int k = 0; k < n; ++k)
                B_conj[r + std::size_t(n) * c] += conj_val(A[k + std::size_t(n) * r]) * X[k + std::size_t(n) * c];

    std::size_t a_sz = std::max<std::size_t>(1, std::size_t(descA.lld()) * descA.n_loc());
    std::size_t b_sz = std::max<std::size_t>(1, std::size_t(descB.lld()) * descB.n_loc());
#ifdef LIBRPA_USE_DDLA
    if (descA.ddla_handle() != nullptr)
    {
        auto* h = descA.ddla_handle();
        ddla::vector<T> dA(h, a_sz), dB(h, b_sz), dBc(h, b_sz);
        ddla::vector<int> piv(h, std::max<std::size_t>(1, descA.m_loc() + descA.mb()));
        scatter_matrix(A, dA.data(), descA);
        scatter_matrix(B, dB.data(), descB);
        scatter_matrix(B_conj, dBc.data(), descB);
        factor_nonhermitian_direct(n, dA.data(), descA, solver, piv.data());
        solve_factored_nonhermitian_direct('N', n, nrhs, dA.data(), descA, dB.data(), descB, solver, piv.data());
        solve_factored_nonhermitian_direct('C', n, nrhs, dA.data(), descA, dBc.data(), descB, solver, piv.data());
        const auto gotN = gather_matrix(dB.data(), descB);
        const auto gotC = gather_matrix(dBc.data(), descB);
        for (std::size_t idx = 0; idx < X.size(); ++idx)
        {
            require(std::abs(gotN[idx] - X[idx]) < 1e-11, "LU solve trans=N mismatch", grid.comm());
            require(std::abs(gotC[idx] - X[idx]) < 1e-11, "LU solve trans=C mismatch", grid.comm());
        }
        return;
    }
#endif
    std::vector<T> hA(a_sz, T{}), hB(b_sz, T{}), hBc(b_sz, T{});
    std::vector<int> hpiv(std::max<std::size_t>(1, descA.m_loc() + descA.mb()), 0);
    scatter_matrix(A, hA.data(), descA);
    scatter_matrix(B, hB.data(), descB);
    scatter_matrix(B_conj, hBc.data(), descB);
    factor_nonhermitian_direct(n, hA.data(), descA, solver, hpiv.data());
    solve_factored_nonhermitian_direct('N', n, nrhs, hA.data(), descA, hB.data(), descB, solver, hpiv.data());
    solve_factored_nonhermitian_direct('C', n, nrhs, hA.data(), descA, hBc.data(), descB, solver, hpiv.data());
    const auto gotN = gather_matrix(hB.data(), descB);
    const auto gotC = gather_matrix(hBc.data(), descB);
    for (std::size_t idx = 0; idx < X.size(); ++idx)
    {
        require(std::abs(gotN[idx] - X[idx]) < 1e-11, "LU solve trans=N host mismatch", grid.comm());
        require(std::abs(gotC[idx] - X[idx]) < 1e-11, "LU solve trans=C host mismatch", grid.comm());
    }
}

#ifdef LIBRPA_USE_DDLA
void check_body_wings(BlacsCtxtHandler& grid, bool gpu)
{
    using Z = std::complex<double>;
    constexpr int n = 9, nb = 4;
    ArrayDesc d(grid), w(grid);
    d.init(n, n, nb, nb, 0, 0);
    w.init(n, 3, nb, nb, 0, 0);
    // Singular Hermitian V and nonsymmetric complex chi. The left and
    // right wings differ, so reusing the right wing for both must fail.
    std::vector<Z> v(n*n), chi(n*n), m(n*n), body(n*n), wing(3*n), rhs(3*n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
        {
            if (i && j) v[i+n*j] = i == j ? Z(1 + .1*i) : Z(.02, .01*(i-j));
            chi[i+n*j] = Z(.002*(i-2*j), .004*(i+j));
            if (j < 3) wing[i+n*j] = Z(.12*i, .15*(j+1));
        }
    const auto square = std::size_t(d.lld()) * d.n_loc();
    const auto panel = std::size_t(w.lld()) * std::max(1, w.n_loc());
    std::vector<Z> host(square), scratch(square);
    scatter_matrix(v, host.data(), d);
    require(gamma_wc_hermitian(host.data(), scratch.data(), d), "Hermitian V rejected", grid.comm());
    if (d.indx_g2l_r(1) >= 0 && d.indx_g2l_c(6) >= 0)
        host[d.indx_g2l_r(1) + d.lld()*d.indx_g2l_c(6)] += .1;
    require(!gamma_wc_hermitian(host.data(), scratch.data(), d), "asymmetric V accepted", grid.comm());

    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
        {
            m[i+n*j] = i == j ? 1. : 0.;
            for (int k = 0; k < n; ++k)
            {
                m[i+n*j] -= v[i+n*k] * chi[k+n*j];
                if (j < 3) rhs[i+n*j] += v[i+n*k] * wing[k+n*j];
            }
        }
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < n; ++k)
                body[i+n*j] += ((i == k ? 1. : 0.) - m[i+n*k]) * v[k+n*j];

    auto h = gpu ? grid.ddla_handle : grid.ddla_cpu_handle;
    for (auto* desc : {&d, &w})
    {
        desc->set_linear_algorithm("ddla");
        desc->set_ddla_handle(h);
    }
    ddla::vector<Z> a(h, square), b(h, square), src(h, panel), right(h, panel), left(h, panel),
        ref(h, panel), adj(h, panel);
    scatter_matrix(m, a.data(), d);
    scatter_matrix(body, b.data(), d);
    scatter_matrix(wing, src.data(), w);
    scatter_matrix(wing, adj.data(), w);
    scatter_matrix(rhs, right.data(), w);
    scatter_matrix(rhs, ref.data(), w);
    factor_nonhermitian_direct(n, a.data(), d, "nopiv", nullptr);
    solve_factored_nonhermitian_direct('N', n, n, a.data(), d, b.data(), d, "nopiv", nullptr);
    solve_factored_nonhermitian_direct('N', n, 3, a.data(), d, ref.data(), w, "nopiv", nullptr);
    solve_factored_nonhermitian_direct('C', n, 3, a.data(), d, adj.data(), w, "nopiv", nullptr);
    gamma_wc_body_wings(b.data(), d, src.data(), w, right.data(), left.data());
    const auto xr = gather_matrix(right.data(), w), xl = gather_matrix(left.data(), w);
    const auto ref_r = gather_matrix(ref.data(), w), z = gather_matrix(adj.data(), w);
    double error = 0;
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < n; ++i)
        {
            Z ref_l{};
            for (int k = 0; k < n; ++k) ref_l += v[i+n*k] * z[k+n*j];
            const auto er = std::abs(xr[i+n*j]-ref_r[i+n*j]), el = std::abs(xl[i+n*j]-ref_l);
            if (!std::isfinite(er) || !std::isfinite(el)) throw std::runtime_error("non-finite Gamma wing");
            error = std::max({error, er, el});
        }
    require(error < 1e-11, "reused Gamma wings mismatch", grid.comm());
    if (grid.myid == 0) std::cout << "Gamma body wing max error " << error << std::endl;
}
#endif

}  // namespace

int main(int argc, char** argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, LIBRPA_MPI_THREAD_LEVEL, &provided);
    bool ok = true;
    try
    {
        bool gpu = false;
        for (int i = 1; i < argc; ++i) gpu |= std::string(argv[i]) == "--gpu";
        BlacsCtxtHandler grid(MPI_COMM_WORLD);
        grid.init();
        grid.set_square_grid();
#ifdef LIBRPA_USE_DDLA
        grid.init_ddla_handle(ddla::DdlaBackend::CPU);
        if (gpu) grid.init_ddla_handle(ddla::DdlaBackend::GPU);
        check_body_wings(grid, gpu);
#endif
        for (int n : {1, 2, 5, 19})
        {
            for (int nb : {1, 2, 4})
            {
                run_lanczos_and_householder_case<double>(grid, n, nb, false, false);
                run_lanczos_and_householder_case<std::complex<double>>(grid, n, nb, false, false);
#ifdef LIBRPA_USE_DDLA
                run_lanczos_and_householder_case<double>(grid, n, nb, true, false);
                run_lanczos_and_householder_case<std::complex<double>>(grid, n, nb, true, false);
                if (gpu)
                {
                    run_lanczos_and_householder_case<double>(grid, n, nb, true, true);
                    run_lanczos_and_householder_case<std::complex<double>>(grid, n, nb, true, true);
                }
#endif
            }
        }
#ifdef LIBRPA_USE_DDLA
        // Exercise a partial subspace and nonuniform local blocks.
        run_lanczos_and_householder_case<double>(grid, 47, 8, true, gpu);
        run_lanczos_and_householder_case<std::complex<double>>(grid, 47, 8, true, gpu);
#endif
        for (int nb : {1, 3})
        {
            run_linear_solver_case<double>(grid, 9, 9, nb, "lu", false, false);
            run_linear_solver_case<std::complex<double>>(grid, 9, 3, nb, "lu", false, false);
#ifdef LIBRPA_USE_DDLA
            for (const char* s : {"bpiv", "nopiv", "lu"})
            {
                run_linear_solver_case<double>(grid, 9, 9, nb, s, true, false);
                run_linear_solver_case<std::complex<double>>(grid, 9, 3, nb, s, true, false);
                if (gpu)
                {
                    run_linear_solver_case<double>(grid, 9, 9, nb, s, true, true);
                    run_linear_solver_case<std::complex<double>>(grid, 9, 3, nb, s, true, true);
                }
            }
#endif
        }
        if (grid.myid == 0) std::cout << "WC_DIRECT_SOLVER_TEST_PASS\n";
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << std::endl;
        ok = false;
    }
    MPI_Finalize();
    return ok ? 0 : 1;
}
