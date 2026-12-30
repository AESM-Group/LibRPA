#include "thermal_occupation.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace librpa_int
{
namespace
{
void require_positive_temperature(const double kbt_ha)
{
    if (!std::isfinite(kbt_ha) || kbt_ha <= 0.0)
        throw std::invalid_argument("kBT must be positive and finite");
}
} // namespace

double stable_log1pexp(const double value)
{
    if (value > 0.0) return value + std::log1p(std::exp(-value));
    return std::log1p(std::exp(value));
}

double fermi_dirac_occupation(const double energy_minus_mu, const double kbt_ha)
{
    require_positive_temperature(kbt_ha);
    if (!std::isfinite(energy_minus_mu))
        throw std::invalid_argument("energy relative to the chemical potential must be finite");
    return std::exp(-stable_log1pexp(energy_minus_mu / kbt_ha));
}

double fermi_dirac_derivative(const double energy_minus_mu, const double kbt_ha)
{
    require_positive_temperature(kbt_ha);
    if (!std::isfinite(energy_minus_mu))
        throw std::invalid_argument("energy relative to the chemical potential must be finite");
    const double scaled_energy = energy_minus_mu / kbt_ha;
    const double log_product =
        -stable_log1pexp(scaled_energy) - stable_log1pexp(-scaled_energy);
    return -std::exp(log_product) / kbt_ha;
}

double thermal_green_amplitude(const double energy_minus_mu,
                               const double tau,
                               const double kbt_ha)
{
    require_positive_temperature(kbt_ha);
    if (!std::isfinite(energy_minus_mu) || !std::isfinite(tau))
        throw std::invalid_argument("thermal Green-function arguments must be finite");
    if (tau == 0.0)
        throw std::invalid_argument("thermal Green function requires an explicit time branch");

    const double scaled_energy = energy_minus_mu / kbt_ha;
    const double log_occupation = tau > 0.0 ? -stable_log1pexp(-scaled_energy)
                                             : -stable_log1pexp(scaled_energy);
    return std::exp(-energy_minus_mu * tau + log_occupation);
}

FermiDiracReference make_fermi_dirac_reference(const double kbt_ha,
                                                const double chemical_potential_ha,
                                                const double max_occupation_per_band,
                                                const double occupation_tolerance)
{
    require_positive_temperature(kbt_ha);
    if (!std::isfinite(chemical_potential_ha))
        throw std::invalid_argument("Fermi-Dirac chemical potential must be finite");
    if (max_occupation_per_band != 1.0 && max_occupation_per_band != 2.0)
        throw std::invalid_argument("maximum occupation per band must be one or two");
    if (!std::isfinite(occupation_tolerance) || occupation_tolerance < 0.0)
        throw std::invalid_argument("occupation tolerance must be nonnegative and finite");

    FermiDiracReference reference;
    reference.enabled = true;
    reference.chemical_potential_ha = chemical_potential_ha;
    reference.kbt_ha = kbt_ha;
    reference.max_occupation_per_band = max_occupation_per_band;
    reference.occupation_tolerance = occupation_tolerance;
    return reference;
}

double normalized_fermi_dirac_band_weight(const double energy_ha,
                                          const FermiDiracReference &reference,
                                          const int normalized_kpoint_count)
{
    if (!reference.enabled)
        throw std::invalid_argument("normalized Fermi-Dirac band weight requires a reference");
    if (normalized_kpoint_count <= 0)
        throw std::invalid_argument("normalized Fermi-Dirac band weight requires k points");
    if (reference.max_occupation_per_band != 1.0
        && reference.max_occupation_per_band != 2.0)
        throw std::invalid_argument("maximum occupation per band must be one or two");

    return reference.max_occupation_per_band
           * fermi_dirac_occupation(energy_ha - reference.chemical_potential_ha,
                                    reference.kbt_ha)
           / static_cast<double>(normalized_kpoint_count);
}

void validate_fermi_dirac_chemical_potential(const FermiDiracReference &reference,
                                              const double meanfield_chemical_potential_ha)
{
    if (!reference.enabled) return;
    if (!std::isfinite(meanfield_chemical_potential_ha))
        throw std::invalid_argument("mean-field chemical potential must be finite");
    const double scale =
        std::max({1.0, std::abs(reference.chemical_potential_ha),
                  std::abs(meanfield_chemical_potential_ha)});
    const double tolerance = 64.0 * std::numeric_limits<double>::epsilon() * scale;
    if (std::abs(reference.chemical_potential_ha - meanfield_chemical_potential_ha)
        > tolerance)
        throw std::invalid_argument("Fermi-Dirac and mean-field chemical potentials differ");
}

double validate_thermal_occupations(const double kbt_ha,
                                    const double chemical_potential_ha,
                                    const double max_occupation_per_band,
                                    const double meanfield_chemical_potential_ha,
                                    const std::size_t expected_count,
                                    const std::vector<ThermalOccupationSample> &samples,
                                    const double occupation_tolerance)
{
    require_positive_temperature(kbt_ha);
    if (!std::isfinite(chemical_potential_ha) || !std::isfinite(max_occupation_per_band)
        || (max_occupation_per_band != 1.0 && max_occupation_per_band != 2.0))
        throw std::invalid_argument("invalid thermal reference parameters");
    if (!std::isfinite(meanfield_chemical_potential_ha))
        throw std::invalid_argument("mean-field chemical potential must be finite");
    if (!std::isfinite(occupation_tolerance) || occupation_tolerance < 0.0)
        throw std::invalid_argument("occupation tolerance must be nonnegative and finite");

    const double mu_scale =
        std::max({1.0, std::abs(chemical_potential_ha),
                  std::abs(meanfield_chemical_potential_ha)});
    // Producer headers can store mu at lower precision than the thermal metadata.
    const double mu_tolerance = std::max(
        64.0 * std::numeric_limits<double>::epsilon() * mu_scale, 1.0e-12 * mu_scale);
    if (std::abs(chemical_potential_ha - meanfield_chemical_potential_ha) > mu_tolerance)
        throw std::invalid_argument("thermal and mean-field chemical potentials differ");

    if (samples.size() != expected_count)
        throw std::invalid_argument("thermal occupation sample count does not match metadata");

    double maximum_error = 0.0;
    for (const auto &sample : samples)
    {
        if (!std::isfinite(sample.energy_ha) || !std::isfinite(sample.stored_weight)
            || sample.stored_weight < 0.0 || !std::isfinite(sample.kpoint_weight)
            || sample.kpoint_weight <= 0.0)
            throw std::invalid_argument("invalid thermal occupation sample");
        const double occupation = sample.stored_weight
                                  / (sample.kpoint_weight * max_occupation_per_band);
        const double expected = fermi_dirac_occupation(
            sample.energy_ha - chemical_potential_ha, kbt_ha);
        const double error = std::abs(occupation - expected);
        maximum_error = std::max(maximum_error, error);
        if (occupation < -occupation_tolerance || occupation > 1.0 + occupation_tolerance
            || error > occupation_tolerance)
            throw std::invalid_argument("band occupation is inconsistent with thermal metadata");
    }
    return maximum_error;
}

} // namespace librpa_int
