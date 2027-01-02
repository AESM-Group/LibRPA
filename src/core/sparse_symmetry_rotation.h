#pragma once

#include <algorithm>
#include <complex>
#include <cstddef>
#include <vector>

#include "../math/complexmatrix.h"
#include "../utils/error.h"

namespace librpa_int
{

// A shell rotation includes a possible permutation of atoms. Store only
// structural nonzeros, in the same contraction order as the dense matrix.
class SparseSymmetryRotation
{
    using Scalar = std::complex<double>;
    struct Entry
    {
        int column;
        Scalar value;
    };
    std::vector<std::size_t> offsets_{0};
    std::vector<Entry> entries_;

public:
    explicit SparseSymmetryRotation(const ComplexMatrix &matrix, bool transpose = false)
    {
        if (matrix.nr != matrix.nc)
            throw LIBRPA_INVALID_ARGUMENT("Expected a square symmetry rotation");
        for (int i = 0; i < matrix.nr; ++i)
        {
            for (int j = 0; j < matrix.nc; ++j)
            {
                const auto value = transpose ? matrix(j, i) : matrix(i, j);
                if (value != Scalar{})
                    entries_.push_back({j, value});
            }
            offsets_.push_back(entries_.size());
        }
    }

    // Compose target U with the representative's U^dagger once. Keep
    // exact structural zeros only. Complex phases may mix within a shell.
    SparseSymmetryRotation(const SparseSymmetryRotation &left, const SparseSymmetryRotation &right)
    {
        if (left.size() != right.size())
            throw LIBRPA_INVALID_ARGUMENT("Symmetry rotation dimensions differ");
        std::vector<Scalar> row(left.size());
        std::vector<int> touched;
        std::vector<int> seen(left.size(), -1);
        for (int i = 0; i < left.size(); ++i)
        {
            for (auto p = left.offsets_[i]; p < left.offsets_[i+1]; ++p)
            {
                const auto &a = left.entries_[p];
                for (auto q = right.offsets_[a.column]; q < right.offsets_[a.column+1]; ++q)
                {
                    const auto &b = right.entries_[q];
                    if (seen[b.column] != i)
                    {
                        touched.push_back(b.column);
                        seen[b.column] = i;
                    }
                    row[b.column] += a.value * b.value;
                }
            }
            std::sort(touched.begin(), touched.end());
            for (int j : touched)
            {
                if (row[j] != Scalar{}) entries_.push_back({j, row[j]});
                row[j] = {};
            }
            touched.clear();
            offsets_.push_back(entries_.size());
        }
    }

    void mark_inputs(int row, std::vector<char> &mask) const
    {
        for (auto i = offsets_[row]; i < offsets_[row+1]; ++i)
            mask[entries_[i].column] = 1;
    }

    int size() const { return static_cast<int>(offsets_.size() - 1); }

    // Form one row of L X R^dagger. The two sparse products need only
    // one row of scratch. X is row-major and may be rectangular.
    template <typename T>
    void multiply_row(int row, const T *x, int ncols, Scalar *scratch) const
    {
        std::fill_n(scratch, ncols, Scalar{});
        for (auto p = offsets_[row]; p < offsets_[row + 1]; ++p)
        {
            const auto &entry = entries_[p];
            const auto *src = x + static_cast<std::size_t>(entry.column) * ncols;
            for (int j = 0; j < ncols; ++j)
                scratch[j] += entry.value * src[j];
        }
    }

    Scalar multiply_adjoint_column(const Scalar *scratch, int column) const
    {
        Scalar result{};
        for (auto p = offsets_[column]; p < offsets_[column + 1]; ++p)
        {
            const auto &entry = entries_[p];
            result += scratch[entry.column] * std::conj(entry.value);
        }
        return result;
    }
};

} // namespace librpa_int
