#pragma once

#include <algorithm>
#include <cstddef>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef LIBRPA_USE_LIBRI
#include <Comm/Comm_Tools.h>
#endif
#ifdef LIBRPA_MKL_LOCAL_THREADS
#include <mkl_service.h>
#include <cstdlib>
#endif

namespace librpa_int::gw_repro
{
// A public G0W0 call can enter without the executable's outer scope.
// Nested entry restores the previous selection on exit, including exceptions.
// An external LibComm without the extension retains the original path.
struct Scope
{
#if defined(LIBCOMM_HAS_SCOPED_COPY_MERGE_RANK_ORDER) && !defined(__GPU_RI)
    Comm::Comm_Tools::ScopedCopyMergeRankOrder ordered;
#endif
};

inline bool active() noexcept
{
#if defined(LIBCOMM_HAS_SCOPED_COPY_MERGE_RANK_ORDER) && !defined(__GPU_RI)
    return Comm::Comm_Tools::ScopedCopyMergeRankOrder::enabled();
#else
    return false;
#endif
}

// The k-star consistency check must sample the same physical cell
// even when the first local R changes with the decomposition.
template<class Cells, class Cell>
Cell sample_cell(const Cells &cells, const Cell &local)
{
    if (!active() || cells.empty()) return local;
    return *std::min_element(cells.begin(), cells.end());
}

// Bound a complex-double AO or band matrix to 4 MiB. A layout with
// many R cells still uses the original distributed storage.
constexpr std::size_t tile_elements = 4u * 1024u * 1024u / (2 * sizeof(double));
inline bool small_basis(std::size_t n) noexcept
{
    return n && n <= tile_elements / n;
}

inline bool own_pairs(std::size_t aos, std::size_t cells) noexcept
{
    return small_basis(aos) && cells <= 128 && cells <= 8388608u / aos / aos;
}

// Replicated eigenvectors keep all R blocks of a projection on the
// tile owner. Bound their dense payload to 128 MiB in complex double.
// Sigma retains all frequencies of one spinor channel, EXX all channels.
constexpr bool fits_projection_stack(std::size_t aos, std::size_t cells,
                                     std::size_t matrices_per_cell) noexcept
{
    constexpr std::size_t elements = 128u * 1024u * 1024u / (2 * sizeof(double));
    return aos && cells && matrices_per_cell &&
           matrices_per_cell <= elements / aos / aos / cells;
}

inline bool whole_tile(int aos, int bands, bool gpu, bool k_local,
                       std::size_t cells, std::size_t matrices_per_cell)
{
    return active() && !gpu && small_basis(aos) && small_basis(bands) &&
           (k_local || fits_projection_stack(aos, cells, matrices_per_cell));
}

// Bound the additional dense inputs for an independent q point. Each
// retained frequency stack occupies at most 32 MiB in complex double.
inline bool small_screening(int n, std::size_t frequencies)
{
    return active() && n > 0 && n <= 512 && frequencies <= 2097152u / n / n;
}

// A real Gamma solver distributes the frequencies. Bound even the full
// real stack to 64 MiB, independently of the requested process count.
inline bool small_gamma(int n, std::size_t frequencies)
{
    return active() && n > 0 && n <= 1024 && frequencies <= 8388608u / n / n;
}

// The local setting only affects calls initiated on this thread. In
// particular, restore a prior thread-specific setting, including zero.
class LocalBlas
{
  public:
    explicit LocalBlas(bool use_one_thread) noexcept
    {
#ifdef LIBRPA_MKL_LOCAL_THREADS
        if (use_one_thread)
        {
            if (outer_threads_ == 0)
            {
                outer_threads_ = mkl_get_max_threads();
                outer_ = true;
            }
            previous_ = mkl_set_num_threads_local(1);
        }
#else
        (void)use_one_thread;
#endif
    }
    ~LocalBlas()
    {
#ifdef LIBRPA_MKL_LOCAL_THREADS
        if (previous_ >= 0) mkl_set_num_threads_local(previous_);
        if (outer_) outer_threads_ = 0;
#endif
    }
    // An explicit MKL budget is available to independent matrix
    // products. It is never multiplied by the OpenMP team size.
    static int math_threads() noexcept
    {
#ifdef LIBRPA_MKL_LOCAL_THREADS
        if (std::getenv("MKL_NUM_THREADS"))
            return outer_threads_ > 0 ? outer_threads_ : mkl_get_max_threads();
#endif
        return 1;
    }
    static int product_threads() noexcept
    {
#ifdef _OPENMP
        if (!omp_in_parallel())
            return std::min(omp_get_thread_limit(), std::max(omp_get_max_threads(), math_threads()));
#endif
        return 1;
    }
    LocalBlas(const LocalBlas &) = delete;
    LocalBlas &operator=(const LocalBlas &) = delete;

  private:
#ifdef LIBRPA_MKL_LOCAL_THREADS
    inline static thread_local int outer_threads_ = 0;
    bool outer_ = false;
    int previous_ = -1;
#endif
};
} // namespace librpa_int::gw_repro
