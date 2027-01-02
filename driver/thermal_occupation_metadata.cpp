#include "thermal_occupation_metadata.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace driver
{
namespace
{
void require_positive_temperature(const double kbt_ha)
{
    if (!std::isfinite(kbt_ha) || kbt_ha <= 0.0)
        throw std::invalid_argument("kBT must be positive and finite");
}

double parse_double(const std::string &key, const std::string &value)
{
    std::size_t parsed = 0;
    double result = 0.0;
    try
    {
        result = std::stod(value, &parsed);
    }
    catch (const std::exception &)
    {
        throw std::invalid_argument("invalid floating-point value for " + key);
    }
    if (parsed != value.size() || !std::isfinite(result))
        throw std::invalid_argument("invalid floating-point value for " + key);
    return result;
}

int parse_integer(const std::string &key, const std::string &value)
{
    std::size_t parsed = 0;
    int result = 0;
    try
    {
        result = std::stoi(value, &parsed);
    }
    catch (const std::exception &)
    {
        throw std::invalid_argument("invalid integer value for " + key);
    }
    if (parsed != value.size()) throw std::invalid_argument("invalid integer value for " + key);
    return result;
}

void validate_metadata(const ThermalOccupationMetadata &metadata)
{
    if (metadata.occupation_model != "fermi_dirac")
        throw std::invalid_argument("thermal occupation model must be fermi_dirac");
    if (metadata.occupation_storage != "band_out_times_nk")
        throw std::invalid_argument("unsupported thermal occupation storage convention");
    if (!std::isfinite(metadata.chemical_potential_ha))
        throw std::invalid_argument("thermal chemical potential must be finite");
    require_positive_temperature(metadata.kbt_ha);
    if (!std::isfinite(metadata.smearing_sigma_ry) || metadata.smearing_sigma_ry <= 0.0)
        throw std::invalid_argument("thermal smearing sigma must be positive and finite");
    const double energy_scale =
        std::max({1.0, metadata.smearing_sigma_ry, 2.0 * metadata.kbt_ha});
    const double energy_tolerance =
        64.0 * std::numeric_limits<double>::epsilon() * energy_scale;
    if (std::abs(metadata.smearing_sigma_ry - 2.0 * metadata.kbt_ha) > energy_tolerance)
        throw std::invalid_argument("thermal Ha and Ry energies are inconsistent");
    if (metadata.max_occupation_per_band != 1.0
        && metadata.max_occupation_per_band != 2.0)
        throw std::invalid_argument("maximum occupation per band must be one or two");
    if (metadata.spin_channels <= 0 || metadata.kpoints_per_spin <= 0 || metadata.bands <= 0)
        throw std::invalid_argument("thermal metadata dimensions must be positive");
}
} // namespace

ThermalOccupationMetadata parse_thermal_occupation_metadata(std::istream &input)
{
    std::map<std::string, std::string> fields;
    std::string key;
    std::string value;
    while (input >> key)
    {
        if (!(input >> value)) throw std::invalid_argument("thermal metadata field has no value");
        if (!fields.emplace(key, value).second)
            throw std::invalid_argument("duplicate thermal metadata field: " + key);
    }
    if (!input.eof()) throw std::invalid_argument("failed while reading thermal metadata");

    const std::vector<std::string> required{
        "format",
        "occupation_model",
        "chemical_potential_ha",
        "kbt_ha",
        "smearing_sigma_ry",
        "occupation_storage",
        "max_occupation_per_band",
        "spin_channels",
        "kpoints_per_spin",
        "bands",
    };
    if (fields.size() != required.size())
        throw std::invalid_argument("thermal metadata contains missing or unknown fields");
    for (const auto &name : required)
        if (fields.count(name) == 0)
            throw std::invalid_argument("missing thermal metadata field: " + name);
    if (fields.at("format") != "thermal_occupation_v1")
        throw std::invalid_argument("unsupported thermal metadata format");

    ThermalOccupationMetadata metadata;
    metadata.occupation_model = fields.at("occupation_model");
    metadata.occupation_storage = fields.at("occupation_storage");
    metadata.chemical_potential_ha =
        parse_double("chemical_potential_ha", fields.at("chemical_potential_ha"));
    metadata.kbt_ha = parse_double("kbt_ha", fields.at("kbt_ha"));
    metadata.smearing_sigma_ry =
        parse_double("smearing_sigma_ry", fields.at("smearing_sigma_ry"));
    metadata.max_occupation_per_band =
        parse_double("max_occupation_per_band", fields.at("max_occupation_per_band"));
    metadata.spin_channels = parse_integer("spin_channels", fields.at("spin_channels"));
    metadata.kpoints_per_spin =
        parse_integer("kpoints_per_spin", fields.at("kpoints_per_spin"));
    metadata.bands = parse_integer("bands", fields.at("bands"));
    validate_metadata(metadata);
    return metadata;
}

ThermalOccupationMetadata read_thermal_occupation_metadata(const std::string &path)
{
    std::ifstream input(path);
    if (!input.good()) throw std::invalid_argument("failed to open thermal metadata: " + path);
    return parse_thermal_occupation_metadata(input);
}

double recover_band_out_occupation(const double stored_occupation,
                                   const double normalized_kpoint_weight,
                                   const int band_out_kpoint_count)
{
    if (!std::isfinite(stored_occupation) || stored_occupation < 0.0)
        throw std::invalid_argument(
            "stored band_out occupation must be finite and nonnegative");
    if (!std::isfinite(normalized_kpoint_weight) || normalized_kpoint_weight <= 0.0)
        throw std::invalid_argument("normalized k-point weight must be positive and finite");
    if (band_out_kpoint_count <= 0)
        throw std::invalid_argument("band_out k-point count must be positive");
    return stored_occupation /
           (static_cast<double>(band_out_kpoint_count) * normalized_kpoint_weight);
}

} // namespace driver
