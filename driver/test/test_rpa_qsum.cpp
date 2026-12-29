#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <vector>

#include "../rpa_qsum.h"

namespace
{

void require_close(const std::complex<double> &actual, const std::complex<double> &expected)
{
    assert(std::abs(actual - expected) < 1.0e-14);
}

void test_separates_gamma_without_renormalizing_remaining_qpoints()
{
    const std::vector<driver::RpaQContribution> contributions = {
        {{0.0, 0.0, 0.0}, {-2.5, 0.0}},
        {{0.25, 0.0, 0.0}, {-0.1, 0.0}},
        {{0.5, 0.0, 0.0}, {-0.2, 0.0}},
    };

    const auto totals = driver::sum_rpa_q_contributions(contributions);

    assert(totals.gamma_count == 1);
    require_close(totals.including_gamma, {-2.8, 0.0});
    require_close(totals.gamma, {-2.5, 0.0});
    require_close(totals.excluding_gamma, {-0.3, 0.0});
}

void test_selects_requested_total()
{
    driver::RpaQTotals totals;
    totals.including_gamma = {-2.8, 0.0};
    totals.excluding_gamma = {-0.3, 0.0};

    require_close(driver::select_rpa_q_total(totals, true), {-2.8, 0.0});
    require_close(driver::select_rpa_q_total(totals, false), {-0.3, 0.0});
}

void test_recognizes_reciprocal_lattice_gamma_representative()
{
    constexpr double a = 5.0;
    constexpr double gx = 6.283185307179586476925286766559 / a;
    const std::array<double, 9> latvec{a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a};

    assert(driver::is_rpa_gamma_point({0.0, 0.0, 0.0}, latvec));
    assert(driver::is_rpa_gamma_point({gx, 0.0, 0.0}, latvec));
    assert(!driver::is_rpa_gamma_point({0.5 * gx, 0.0, 0.0}, latvec));

    const std::vector<driver::RpaQContribution> singleton_shifted = {
        {{gx, 0.0, 0.0}, {-1.25, 0.0}},
    };
    const auto totals = driver::sum_rpa_q_contributions(singleton_shifted, &latvec);
    assert(totals.gamma_count == 1);
    require_close(driver::select_rpa_q_total(totals, true), {-1.25, 0.0});
    require_close(driver::select_rpa_q_total(totals, false), {0.0, 0.0});
}

}  // namespace

int main()
{
    test_separates_gamma_without_renormalizing_remaining_qpoints();
    test_selects_requested_total();
    test_recognizes_reciprocal_lattice_gamma_representative();
    return 0;
}
