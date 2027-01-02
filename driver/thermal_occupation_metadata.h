#ifndef LIBRPA_DRIVER_THERMAL_OCCUPATION_METADATA_H
#define LIBRPA_DRIVER_THERMAL_OCCUPATION_METADATA_H

#include <iosfwd>
#include <string>

namespace driver
{

//! Producer sidecar `thermal_occupation_v1.dat`.
//!
//! The grammar, file reading and unit conversions belong to the driver reader;
//! src/core/thermal_occupation.h deliberately exposes only host-independent
//! reference and validation helpers (see the finite-temperature foundations PR).
struct ThermalOccupationMetadata
{
    std::string occupation_model;
    std::string occupation_storage;
    double chemical_potential_ha = 0.0;
    double kbt_ha = 0.0;
    double smearing_sigma_ry = 0.0;
    double max_occupation_per_band = 0.0;
    int spin_channels = 0;
    int kpoints_per_spin = 0;
    int bands = 0;
};

ThermalOccupationMetadata parse_thermal_occupation_metadata(std::istream &input);
ThermalOccupationMetadata read_thermal_occupation_metadata(const std::string &path);

//! ABACUS band_out stores the per-state occupation multiplied by the number of
//! listed SCF k-points and that point's normalized BZ weight.
double recover_band_out_occupation(double stored_occupation,
                                   double normalized_kpoint_weight,
                                   int band_out_kpoint_count);

} // namespace driver

#endif
