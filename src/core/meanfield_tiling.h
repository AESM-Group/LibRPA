#pragma once

//! Bounded-workspace helpers for the symmetry-restored mean-field transforms.
//! Kept in a header so the tiling contract (in particular the number of source
//! builds per output tile) can be checked directly by a unit test.

#include <algorithm>
#include <atomic>
#include <complex>
#include <cstddef>
#include <exception>
#include <limits>
#include <vector>

#include "../math/lapack_connector.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace librpa_int {

//! OpenMP requires exceptions to be caught inside the structured block, even
//! when the `if` clause serializes the region. Record the first worker error
//! and propagate it after the region instead of terminating the process.
template <class Body>
void parallel_for_checked(const std::size_t count, Body&& body,
                          const std::size_t threshold = 1)
{
    std::exception_ptr worker_error;
    std::atomic<bool> failed{false};
    const auto count_signed = static_cast<std::ptrdiff_t>(count);
#pragma omp parallel for schedule(static) if (count >= threshold)
    for (std::ptrdiff_t i = 0; i < count_signed; ++i)
    {
        if (failed.load(std::memory_order_relaxed)) continue;
        try
        {
            body(static_cast<std::size_t>(i));
        }
        catch (...)
        {
#pragma omp critical (librpa_meanfield_omp_error)
            {
                if (!worker_error) worker_error = std::current_exception();
            }
            failed.store(true, std::memory_order_relaxed);
        }
    }
    if (worker_error) std::rethrow_exception(worker_error);
}

//! Accumulate a source chunk into the caller's result matrices through bounded
//! cell tiles. `add_tile(r0, rc, tile)` receives the contribution of one source
//! chunk for cells [r0, r0+rc) and must add it to the final storage.
//!
//! A source chunk stays live while its contribution is accumulated into the
//! final result matrices through bounded cell tiles: increasing the number of
//! output tiles must not multiply the number of source builds. The tile, phase
//! table and g_k each have their own budget; no full n_r*elem copy of the
//! result is ever live.
template <class BuildBlock, class GetPhase, class AddTile>
void batched_k_to_r_zgemm(
    const std::size_t n_r,
    const std::size_t n_k,
    const std::size_t elem,
    const std::complex<double> alpha,
    BuildBlock&& build_block,
    GetPhase&& get_phase,
    AddTile&& add_tile)
{
    if (n_r == 0 || n_k == 0 || elem == 0) return;

    constexpr std::size_t kMaxWorkspaceValues =
        (64ULL * 1024ULL * 1024ULL) / sizeof(std::complex<double>);
    const std::size_t half_budget = kMaxWorkspaceValues / 2;
    std::size_t k_chunk =
        std::max<std::size_t>(1, half_budget / std::max<std::size_t>(1, elem));
    k_chunk = std::min(k_chunk, n_k);
    const std::size_t phase_cap = std::max<std::size_t>(
        1, std::min(n_r, half_budget / std::max<std::size_t>(1, k_chunk)));
    const std::size_t output_cap = std::max<std::size_t>(
        1, std::min(n_r, kMaxWorkspaceValues / std::max<std::size_t>(1, elem)));
    const std::size_t r_chunk = std::min(phase_cap, output_cap);

    const bool blas_dims_ok =
        r_chunk <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
        elem <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
        k_chunk <= static_cast<std::size_t>(std::numeric_limits<int>::max());

    std::vector<std::complex<double>> g_k(k_chunk * elem);
    std::vector<std::complex<double>> phase_chunk(blas_dims_ok ? r_chunk * k_chunk : 0);
    std::vector<std::complex<double>> tile(r_chunk * elem);

    for (std::size_t k0 = 0; k0 < n_k; k0 += k_chunk)
    {
        const std::size_t kc = std::min(k_chunk, n_k - k0);
        parallel_for_checked(kc, [&](const std::size_t j)
        {
            build_block(k0 + j, g_k.data() + j * elem);
        });

        for (std::size_t r0 = 0; r0 < n_r; r0 += r_chunk)
        {
            const std::size_t rc = std::min(r_chunk, n_r - r0);
            if (blas_dims_ok)
            {
                parallel_for_checked(rc * kc, [&](const std::size_t idx)
                {
                    const std::size_t local_ir = idx / kc;
                    phase_chunk[idx] = get_phase(r0 + local_ir, k0 + idx % kc);
                }, 1024);
                LapackConnector::gemm(
                    'N', 'N',
                    static_cast<int>(rc), static_cast<int>(elem), static_cast<int>(kc),
                    alpha, phase_chunk.data(), static_cast<int>(kc),
                    g_k.data(), static_cast<int>(elem),
                    std::complex<double>{0.0, 0.0}, tile.data(), static_cast<int>(elem));
            }
            else
            {
                std::fill(tile.begin(), tile.begin() + rc * elem,
                          std::complex<double>{0.0, 0.0});
                parallel_for_checked(rc, [&](const std::size_t local_ir)
                {
                    const std::size_t ir = r0 + local_ir;
                    auto* dst = tile.data() + local_ir * elem;
                    for (std::size_t j = 0; j < kc; ++j)
                    {
                        const auto w = alpha * get_phase(ir, k0 + j);
                        const auto* src = g_k.data() + j * elem;
                        for (std::size_t e = 0; e < elem; ++e) dst[e] += w * src[e];
                    }
                });
            }
            add_tile(r0, rc, tile.data());
        }
    }
}

} // namespace librpa_int
