#pragma once

#include "gw_reproducibility.h"
#include <RI/parallel/Parallel_LRI_Equally_Weighted.h>
#include <map>
#include <memory>

namespace librpa_int::gw_repro
{
// Request whole output keys only when the managed CPU kernel supports it.
// External versions can continue to use the one-argument constructor.
template<class Scalar>
auto atom_layout(const std::map<int, std::size_t> &weights, bool small, bool split_columns = false)
{
    using Layout = RI::Parallel_LRI_Equally_Weighted<int, int, 3, Scalar>;
#if defined(LIBRI_HAS_OUTPUT_ATOM_OWNERS) && LIBRI_HAS_OUTPUT_ATOM_OWNERS >= 2 && defined(LIBRPA_LIBRI_HAS_FINE_GRAINED_LOCK)
    auto layout = std::make_shared<Layout>(weights, active() && small, split_columns);
#if defined(LIBRI_HAS_CONTRACTION_THREADS) && defined(_OPENMP)
    if (active() && small && !omp_in_parallel())
    {
        // Parallelize independent products, avoiding a threaded inner sum.
        // Respect the thread limit and never grow the allocated rank budget.
        layout->contraction_threads = LocalBlas::product_threads();
    }
#endif
    return layout;
#else
    (void)split_columns;
#if defined(LIBRI_HAS_OUTPUT_ATOM_OWNERS) && defined(LIBRPA_LIBRI_HAS_FINE_GRAINED_LOCK)
    return std::make_shared<Layout>(weights, active() && small);
#else
    (void)small;
    return std::make_shared<Layout>(weights);
#endif
#endif
}

} // namespace librpa_int::gw_repro
