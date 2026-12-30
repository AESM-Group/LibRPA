#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace librpa_int
{

double stable_log1pexp(double value);
double fermi_dirac_occupation(double energy_minus_mu, double kbt_ha);
double fermi_dirac_derivative(double energy_minus_mu, double kbt_ha);

// Returns the positive spectral amplitude. Existing Green-function builders
// retain responsibility for their own branch sign and k/spin normalization.
double thermal_green_amplitude(double energy_minus_mu, double tau, double kbt_ha);

struct FermiDiracReference
{
    bool enabled = false;
    double chemical_potential_ha = 0.0;
    double kbt_ha = 0.0;
    double max_occupation_per_band = 0.0;
    double occupation_tolerance = 0.0;
};

FermiDiracReference make_fermi_dirac_reference(double kbt_ha,
                                                double chemical_potential_ha,
                                                double max_occupation_per_band,
                                                double occupation_tolerance);
double normalized_fermi_dirac_band_weight(double energy_ha,
                                          const FermiDiracReference &reference,
                                          int normalized_kpoint_count);
void validate_fermi_dirac_chemical_potential(const FermiDiracReference &reference,
                                              double meanfield_chemical_potential_ha);

// Host-independent normalized occupation sample. Producer metadata grammar,
// file reading and unit conversions belong to the driver reader, not the core.
struct ThermalOccupationSample
{
    double energy_ha = 0.0;
    double stored_weight = 0.0;
    double kpoint_weight = 0.0;
};

// Returns the maximum absolute error after removing k-point and spin
// normalization. Throws when the reference or an occupation is inconsistent.
// The caller translates its producer metadata into these explicit parameters.
double validate_thermal_occupations(double kbt_ha,
                                    double chemical_potential_ha,
                                    double max_occupation_per_band,
                                    double meanfield_chemical_potential_ha,
                                    std::size_t expected_count,
                                    const std::vector<ThermalOccupationSample> &samples,
                                    double occupation_tolerance);

} // namespace librpa_int
