#include "rpa_qsum.h"

#include <cmath>

namespace driver
{

bool is_rpa_gamma_point(const std::array<double, 3> &q, const double threshold)
{
    return std::abs(q[0]) < threshold && std::abs(q[1]) < threshold && std::abs(q[2]) < threshold;
}

bool is_rpa_gamma_point(const std::array<double, 3> &q, const std::array<double, 9> &latvec_bohr,
                        const double threshold)
{
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    for (int i = 0; i < 3; ++i)
    {
        const double dot = latvec_bohr[3 * i + 0] * q[0] + latvec_bohr[3 * i + 1] * q[1] +
                           latvec_bohr[3 * i + 2] * q[2];
        const double frac = dot / kTwoPi;
        if (!std::isfinite(frac) || std::abs(frac - std::round(frac)) >= threshold) return false;
    }
    return true;
}

RpaQTotals sum_rpa_q_contributions(const std::vector<RpaQContribution> &contributions,
                                   const std::array<double, 9> *latvec_bohr)
{
    RpaQTotals totals;
    for (const auto &contribution : contributions)
    {
        totals.including_gamma += contribution.energy;
        const bool is_gamma = latvec_bohr ? is_rpa_gamma_point(contribution.q, *latvec_bohr)
                                          : is_rpa_gamma_point(contribution.q);
        if (is_gamma)
        {
            totals.gamma += contribution.energy;
            ++totals.gamma_count;
        }
        else
        {
            totals.excluding_gamma += contribution.energy;
        }
    }
    return totals;
}

std::complex<double> select_rpa_q_total(const RpaQTotals &totals, const bool use_rpa_gamma)
{
    return use_rpa_gamma ? totals.including_gamma : totals.excluding_gamma;
}

}  // namespace driver
