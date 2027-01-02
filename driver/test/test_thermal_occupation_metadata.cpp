#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../src/core/thermal_occupation.h"
#include "../thermal_occupation_metadata.h"

namespace
{
// The producer sidecar used by the driver integration tests.
const std::string valid_metadata =
    "format thermal_occupation_v1\noccupation_model fermi_dirac\n"
    "chemical_potential_ha 0\nkbt_ha 0.125\nsmearing_sigma_ry 0.25\n"
    "occupation_storage band_out_times_nk\nmax_occupation_per_band 2\n"
    "spin_channels 1\nkpoints_per_spin 1\nbands 2\n";

void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

void rejects(const std::function<void()> &operation, const std::string &fragment)
{
    try
    {
        operation();
    }
    catch (const std::invalid_argument &error)
    {
        if (std::string(error.what()).find(fragment) != std::string::npos) return;
        throw;
    }
    throw std::runtime_error("expected invalid_argument containing " + fragment);
}

driver::ThermalOccupationMetadata parse(const std::string &text)
{
    std::istringstream input(text);
    return driver::parse_thermal_occupation_metadata(input);
}

void test_parse_valid()
{
    const auto metadata = parse(valid_metadata);
    require(metadata.occupation_model == "fermi_dirac", "lost occupation model");
    require(metadata.occupation_storage == "band_out_times_nk", "lost storage convention");
    require(metadata.chemical_potential_ha == 0.0 && metadata.kbt_ha == 0.125 &&
                metadata.smearing_sigma_ry == 0.25 &&
                metadata.max_occupation_per_band == 2.0,
            "lost thermal metadata values");
    require(metadata.spin_channels == 1 && metadata.kpoints_per_spin == 1 &&
                metadata.bands == 2,
            "lost metadata dimensions");
    // Whitespace and line breaks are irrelevant to the grammar.
    std::istringstream one_line(
        "format thermal_occupation_v1 occupation_model fermi_dirac "
        "chemical_potential_ha 0.125 kbt_ha 0.125 smearing_sigma_ry 0.25 "
        "occupation_storage band_out_times_nk max_occupation_per_band 1 "
        "spin_channels 2 kpoints_per_spin 3 bands 4");
    const auto alternate = driver::parse_thermal_occupation_metadata(one_line);
    require(alternate.chemical_potential_ha == 0.125 && alternate.spin_channels == 2 &&
                alternate.bands == 4,
            "metadata grammar depends on line breaks");
}

void test_rejects_invalid_metadata()
{
    auto edit = [](const std::string &from, const std::string &to)
    {
        const auto position = valid_metadata.find(from);
        require(position != std::string::npos, "invalid test edit");
        auto text = valid_metadata;
        text.replace(position, from.size(), to);
        return text;
    };
    auto reject = [&](const std::string &text, const std::string &fragment)
    { rejects([&]() { (void)parse(text); }, fragment); };

    reject(edit("thermal_occupation_v1", "thermal_occupation_v2"), "format");
    reject(edit("fermi_dirac", "gaussian"), "model");
    reject(edit("band_out_times_nk", "plain_occupation"), "storage");
    reject(edit("kbt_ha 0.125", "kbt_ha 0"), "kBT");
    reject(edit("kbt_ha 0.125", "kbt_ha -1"), "kBT");
    reject(edit("kbt_ha 0.125", "kbt_ha nan"), "floating-point");
    reject(edit("kbt_ha 0.125", "kbt_ha 1e309"), "floating-point");
    reject(edit("smearing_sigma_ry 0.25", "smearing_sigma_ry 0.5"), "inconsistent");
    reject(edit("max_occupation_per_band 2", "max_occupation_per_band 3"), "one or two");
    reject(edit("bands 2", "bands 0"), "dimensions");
    reject(edit("bands 2", "bands 2.5"), "integer");
    reject(edit("chemical_potential_ha 0", "chemical_potential_ha inf"), "floating-point");
    reject(valid_metadata + "unknown 1\n", "missing or unknown");
    reject(valid_metadata + "format duplicate\n", "duplicate");
    // Every truncation must be rejected, not silently defaulted.
    std::istringstream tokens(valid_metadata);
    std::string prefix, token;
    while (tokens >> token)
    {
        rejects([&]() { (void)parse(prefix); }, "");
        prefix += token + "\n";
    }
    // A missing file is a different error path from a truncated stream.
    const auto absent = std::filesystem::temp_directory_path() /
                        "librpa_absent_thermal_occupation_metadata.dat";
    rejects([&]() { (void)driver::read_thermal_occupation_metadata(absent.string()); }, "open");
    const auto path = std::filesystem::temp_directory_path() /
                      "librpa_thermal_occupation_metadata_test.dat";
    std::ofstream(path) << valid_metadata;
    const auto read = driver::read_thermal_occupation_metadata(path.string());
    require(read.kbt_ha == 0.125 && read.bands == 2, "file reader disagrees with parser");
    std::filesystem::remove(path);
}

void test_recover_band_out_occupation()
{
    require(driver::recover_band_out_occupation(0.5, 0.25, 4) == 0.5,
            "band_out normalization changed");
    require(std::abs(driver::recover_band_out_occupation(1.5, 0.5, 3) - 1.0) < 1e-15,
            "band_out normalization is not exact for a simple case");
    rejects([]() { (void)driver::recover_band_out_occupation(-1.0, 0.5, 3); }, "nonnegative");
    rejects([]() { (void)driver::recover_band_out_occupation(1.0, 0.0, 3); }, "weight");
    rejects([]() { (void)driver::recover_band_out_occupation(1.0, 0.5, 0); }, "count");
}

void test_core_validation_bridge()
{
    const auto metadata = parse(valid_metadata);
    // The core helper takes explicit host-independent parameters; the reader
    // translates the producer metadata into them (see read_data.cpp).
    std::vector<librpa_int::ThermalOccupationSample> samples;
    const double kbt = metadata.kbt_ha;
    const double mu = metadata.chemical_potential_ha;
    const double log_three = std::log(3.0);
    samples.push_back({mu - kbt * log_three, 2.0 * 0.75, 1.0});
    samples.push_back({mu + kbt * log_three, 2.0 * 0.25, 1.0});
    const double error = librpa_int::validate_thermal_occupations(
        kbt, mu, metadata.max_occupation_per_band, mu, samples.size(), samples, 1.0e-12);
    require(error < 1.0e-12, "core validation disagrees with parsed metadata");
    rejects(
        [&]()
        {
            (void)librpa_int::validate_thermal_occupations(
                kbt, mu, metadata.max_occupation_per_band, mu + 0.1, samples.size(), samples,
                1.0e-12);
        },
        "chemical potentials differ");
    const auto reference = librpa_int::make_fermi_dirac_reference(
        kbt, mu, metadata.max_occupation_per_band, 1.0e-12);
    require(reference.enabled && reference.kbt_ha == kbt, "Fermi-Dirac reference lost metadata");
    librpa_int::validate_fermi_dirac_chemical_potential(reference, mu);
}
} // namespace

int main()
{
    test_parse_valid();
    test_rejects_invalid_metadata();
    test_recover_band_out_occupation();
    test_core_validation_bridge();
    return 0;
}
