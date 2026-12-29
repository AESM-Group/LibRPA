#include "hartree_scf.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "../../math/lapack_connector.h"
#include "vxc_projection.h"

namespace librpa_int::qsgw
{
namespace
{
double dot(const HartreeGrid& a, const HartreeGrid& b)
{
    double sum = 0.0;
    for (const auto& [k, x] : a)
    {
        const auto& y = b.at(k);
        for (std::size_t n = 0; n < x.size(); ++n)
            sum += std::real(std::conj(x.ptr()[n]) * y.ptr()[n]);
    }
    if (!std::isfinite(sum)) throw std::runtime_error("Nonfinite Hartree inner product");
    return sum;
}
}  // namespace

double hartree_error(const HartreeGrid& trial, const HartreeGrid& output)
{
    if (trial.empty() || trial.size() != output.size())
        throw std::invalid_argument("Inconsistent Hartree grids");
    double peak = 0.0;
    for (const auto& [k, x] : trial)
    {
        const auto& y = output.at(k);
        if (x.nr() != y.nr() || x.nc() != y.nc() || x.major() != y.major())
            throw std::invalid_argument("Inconsistent Hartree matrix layouts");
        for (std::size_t n = 0; n < x.size(); ++n)
        {
            const double d = std::abs(y.ptr()[n] - x.ptr()[n]);
            if (!std::isfinite(d)) throw std::runtime_error("Nonfinite Hartree residual");
            peak = std::max(peak, d);
        }
    }
    return peak;
}

std::vector<double> HartreeMixer::weights() const
{
    const int n = static_cast<int>(samples_.size());
    std::vector<double> fallback(n, 0.0);
    fallback.back() = 1.0;
    if (n == 1) return fallback;
    // Minimise the squared residual subject to sum(c)=1. Scale the ridge
    // with the largest squared residual so it also works near convergence.
    std::vector<double> g(n * n), c(n, 1.0);
    double scale = 1.e-30;
    for (int i = 0; i < n; ++i) scale = std::max(scale, gram_[i][i]);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) g[i + n * j] = gram_[i][j] / scale + (i == j ? 1.e-13 : 0.0);
    std::vector<int> pivots(n);
    int info = 0;
    LapackConnector::gesv_f(n, 1, g.data(), n, pivots.data(), c.data(), n, info);
    const double sum = std::accumulate(c.begin(), c.end(), 0.0);
    if (info || !std::isfinite(sum) || sum <= 0) return fallback;
    for (auto& x : c)
    {
        x /= sum;
        if (!std::isfinite(x) || std::abs(x) > 20.0) return fallback;
    }
    return c;
}

HartreeGrid HartreeMixer::advance(const HartreeGrid& trial, const HartreeGrid& output)
{
    constexpr double beta = 0.20;
    constexpr std::size_t depth = 6;
    hartree_error(trial, output);
    Sample next;
    for (const auto& [k, x] : trial)
    {
        const auto& y = output.at(k);
        auto& r = next.residual[k] = y.copy();
        auto& f = next.damped[k] = x.copy();
        for (std::size_t n = 0; n < x.size(); ++n)
        {
            r.ptr()[n] -= x.ptr()[n];
            f.ptr()[n] += beta * r.ptr()[n];
        }
    }
    const double norm2 = dot(next.residual, next.residual);
    if (!gram_.empty() && norm2 > 1.4 * 1.4 * gram_.back().back())
    {
        samples_.clear();
        gram_.clear();
    }
    if (samples_.size() == depth)
    {
        samples_.pop_front();
        gram_.pop_front();
        for (auto& row : gram_) row.pop_front();
    }
    std::deque<double> row;
    for (std::size_t i = 0; i < samples_.size(); ++i)
    {
        row.push_back(dot(next.residual, samples_[i].residual));
        gram_[i].push_back(row.back());
    }
    row.push_back(norm2);
    gram_.push_back(std::move(row));
    samples_.push_back(std::move(next));
    const auto c = weights();
    HartreeGrid result;
    for (const auto& [k, x] : trial)
    {
        Matz f(x.nr(), x.nc(), x.major());
        for (std::size_t i = 0; i < samples_.size(); ++i)
        {
            const auto& y = samples_[i].damped.at(k);
            for (std::size_t n = 0; n < x.size(); ++n) f.ptr()[n] += c[i] * y.ptr()[n];
        }
        result.emplace(k, std::move(f));
    }
    return result;
}

SpinKMatrixMap project_hartree(const HartreeGrid& ao, const MeanField& reference)
{
    SpinKMatrixMap result;
    const int nao = reference.get_n_aos(), ns = reference.get_n_spinor();
    for (int k = 0; k < reference.get_n_kpoints(); ++k)
    {
        const auto& spatial = ao.at(k);
        Matz lifted(nao * ns, nao * ns, MAJOR::ROW);
        for (int i = 0; i < nao; ++i)
            for (int j = 0; j < nao; ++j)
                for (int s = 0; s < ns; ++s) lifted(i * ns + s, j * ns + s) = spatial(i, j);
        for (int spin = 0; spin < reference.get_n_spins(); ++spin)
            result[spin][k] = project_vxc_nao_to_fixed_basis(lifted, reference, spin, k);
    }
    return result;
}

SpinKMatrixMap replace_hartree(const SpinKMatrixMap& initial, const SpinKMatrixMap& entering,
                               const SpinKMatrixMap& trial, const SpinKMatrixMap& reference,
                               const MeanField& frozen, const HamiltonianCutOptions& cut)
{
    // Add the projected Hartree increment relative to the reconstructed entering
    // field at unit weight (independent of outer mixing) and enforce the frozen
    // entering active window when a cut is enabled.
    SpinKMatrixMap result;
    for (const auto& [s, grid] : initial)
        for (const auto& [k, h] : grid)
        {
            const auto& a = entering.at(s).at(k);
            const auto& b = trial.at(s).at(k);
            auto block = h.copy();
            for (int i = 0; i < block.nr(); ++i)
                for (int j = 0; j < block.nc(); ++j) block(i, j) += b(i, j) - a(i, j);
            result[s][k] = std::move(block);
        }
    if (cut.mode == HamiltonianCutMode::Uncut) return result;
    return apply_hamiltonian_cut(result, reference, frozen, cut);
}
}  // namespace librpa_int::qsgw
