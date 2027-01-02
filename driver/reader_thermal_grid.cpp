#include "reader_thermal_grid.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

namespace driver
{
namespace
{

void check_transform_properties(const ExternalThermalGrid &grid)
{
    const std::size_t ntau = grid.times.size();
    const auto nfreq = static_cast<std::size_t>(grid.nfreq);
    if (ntau == 0 || nfreq == 0 || grid.transform_real.size() != ntau * nfreq ||
        grid.transform_imag.size() != ntau * nfreq)
        throw std::runtime_error("external thermal grid has inconsistent transform dimensions");
    const bool sparse = !grid.correlation_weights.empty();
    if ((sparse && (grid.frequency_indices.size() != nfreq ||
                    grid.correlation_weights.size() != nfreq)) ||
        (!sparse && !grid.frequency_indices.empty()))
        throw std::runtime_error("external thermal grid has inconsistent sparse mode dimensions");
    const double constant_tolerance = std::max(1.0e-10, 10.0 * grid.tolerance);
    const double two_pi = 2.0 * std::acos(-1.0);
    for (std::size_t row = 0; row < nfreq; ++row)
    {
        const int index = sparse ? grid.frequency_indices[row] : static_cast<int>(row);
        if (!std::isfinite(two_pi * static_cast<double>(index) / grid.beta_ha_inv))
            throw std::runtime_error("unrepresentable bosonic frequency in external thermal grid");
        if (sparse && !std::isfinite(two_pi * grid.correlation_weights[row]))
            throw std::runtime_error("unrepresentable sparse RPA weight in external thermal grid");
        const bool zero_mode = index == 0;
        double sum_real = 0.0, sum_imag = 0.0;
        for (std::size_t col = 0; col < ntau; ++col)
        {
            const auto offset = row * ntau + col;
            const double real = grid.transform_real[offset];
            const double imag = grid.transform_imag[offset];
            if (!std::isfinite(real) || !std::isfinite(imag))
                throw std::runtime_error("external thermal transform contains nonfinite values");
            if (zero_mode && std::abs(imag) > 1.0e-12 * std::max(1.0, std::abs(real)))
                throw std::runtime_error(
                    "external zero-frequency integration weights must be real");
            sum_real += real;
            sum_imag += imag;
        }
        if (!std::isfinite(sum_real) || !std::isfinite(sum_imag) ||
            !std::isfinite(sum_real / grid.beta_ha_inv) ||
            !std::isfinite(sum_imag / grid.beta_ha_inv))
            throw std::runtime_error("external thermal transform row sum is not representable");
        const double error = std::hypot(sum_real / grid.beta_ha_inv - (zero_mode ? 1.0 : 0.0),
                                        sum_imag / grid.beta_ha_inv);
        if (!std::isfinite(error) || error > constant_tolerance)
            throw std::runtime_error(
                "external thermal transform does not integrate the constant mode correctly");
    }
    if (sparse)
    {
        const double static_normalization =
            2.0 * (grid.beta_ha_inv * grid.correlation_weights.front());
        if (!std::isfinite(static_normalization) || std::abs(static_normalization - 1.0) > 1.0e-10)
            throw std::runtime_error("external sparse RPA static weight must equal 1/(2 beta)");
    }
}

}  // namespace

ExternalThermalGrid read_external_thermal_grid(const std::string &path)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    input.imbue(std::locale::classic());
    if (!input) throw std::runtime_error("cannot open external thermal grid: " + path);
    auto fail = [&](const std::string &reason)
    { throw std::runtime_error("external thermal grid " + path + ": " + reason); };
    const auto file_end = input.tellg();
    if (file_end < std::streampos(0)) fail("cannot determine file size");
    input.seekg(0);
    // Reject non-ASCII bytes and embedded NUL in provenance and trailing data.
    char buffer[4096];
    while (input.read(buffer, sizeof(buffer)) || input.gcount() > 0)
        for (std::streamsize i = 0; i < input.gcount(); ++i)
        {
            const auto byte = static_cast<unsigned char>(buffer[i]);
            if (!(byte >= 32 && byte <= 126) && !(byte >= 9 && byte <= 13))
                fail("requires printable ASCII and ASCII whitespace");
        }
    if (!input.eof() || input.bad()) fail("read failure during ASCII validation");
    input.clear();
    input.seekg(0);

    auto read_token = [&](const char *name)
    {
        std::string token;
        if (!(input >> token)) fail(std::string("invalid or truncated ") + name);
        return token;
    };
    // Complete-token decoding: a joined record such as "-3-1" must not become
    // two numbers, and a numeric suffix must not be silently discarded.
    auto read_number = [&](auto &value, const char *name)
    {
        std::istringstream token(read_token(name));
        token.imbue(std::locale::classic());
        if (!(token >> std::noskipws >> value) || token.peek() != std::char_traits<char>::eof())
            fail(std::string("invalid ") + name);
    };
    ExternalThermalGrid grid;
    const std::string magic = read_token("version");
    if (magic != "LIBRPA_THERMAL_TAU_V1" && magic != "LIBRPA_THERMAL_RPA_V1")
        fail("unsupported version");
    const bool sparse_rpa = magic == "LIBRPA_THERMAL_RPA_V1";
    grid.package = read_token("package provenance");
    grid.package_version = read_token("package version");
    if (read_token("statistics") != "B" || read_token("Fourier convention") != "exp_plus" ||
        read_token("normalization") != "integral")
        fail("unsupported statistics/Fourier convention");
    read_number(grid.beta_ha_inv, "thermal metadata");
    read_number(grid.wmax_ha, "thermal metadata");
    if (sparse_rpa) read_number(grid.rpa_wmax_ha, "thermal metadata");
    read_number(grid.tolerance, "thermal metadata");
    if (!std::isfinite(grid.beta_ha_inv) || grid.beta_ha_inv <= 0.0 ||
        !std::isfinite(grid.wmax_ha) || grid.wmax_ha <= 0.0 ||
        !std::isfinite(grid.tolerance) || grid.tolerance <= 0.0 || grid.tolerance >= 1.0 ||
        (sparse_rpa && (!std::isfinite(grid.rpa_wmax_ha) || grid.rpa_wmax_ha < grid.wmax_ha)))
        fail("invalid thermal metadata");
    int ntau = 0;
    read_number(ntau, "dimensions");
    read_number(grid.nfreq, "dimensions");
    const int max_dimension = std::numeric_limits<int>::max();
    if (ntau <= 0 || grid.nfreq <= 0 || grid.nfreq > max_dimension / ntau ||
        grid.nfreq > max_dimension / grid.nfreq)
        fail("invalid or overflowing dimensions");
    const auto entries = static_cast<std::uintmax_t>(ntau) * grid.nfreq;
    const auto payload_start = input.tellg();
    const auto minimum_bytes =
        2 * (static_cast<std::uintmax_t>(ntau) + static_cast<std::uintmax_t>(grid.nfreq)) +
        4 * entries - 1;
    if (payload_start < std::streampos(0) || payload_start > file_end ||
        static_cast<std::uintmax_t>(file_end - payload_start) < minimum_bytes)
        fail("file size is too small for declared dimensions");
    if (entries > grid.transform_real.max_size() ||
        static_cast<std::uintmax_t>(ntau) > grid.times.max_size() ||
        static_cast<std::uintmax_t>(grid.nfreq) > grid.frequency_indices.max_size())
        fail("dimensions exceed container storage");

    grid.times.resize(ntau);
    double previous_time = 0.0;
    for (auto &time : grid.times)
    {
        read_number(time, "time node");
        if (!std::isfinite(time) || time <= previous_time || time >= grid.beta_ha_inv)
            fail("invalid, unordered or truncated time nodes");
        previous_time = time;
    }
    grid.transform_real.resize(entries);
    grid.transform_imag.resize(entries);
    if (sparse_rpa)
    {
        grid.frequency_indices.resize(grid.nfreq);
        grid.correlation_weights.resize(grid.nfreq);
    }
    int previous_index = -1;
    for (int row = 0; row < grid.nfreq; ++row)
    {
        int index = -1;
        read_number(index, "bosonic frequency index");
        if (sparse_rpa)
        {
            if ((row == 0 && index != 0) || index <= previous_index)
                fail("bosonic frequency index must start at zero and increase strictly");
            previous_index = index;
            grid.frequency_indices[static_cast<std::size_t>(row)] = index;
            auto &weight = grid.correlation_weights[static_cast<std::size_t>(row)];
            read_number(weight, "correlation weight");
            if (!std::isfinite(weight)) fail("invalid or truncated correlation weight");
        }
        else if (index != row)
        {
            fail("nonconsecutive bosonic frequency index");
        }
        for (int col = 0; col < ntau; ++col)
        {
            const auto offset = static_cast<std::size_t>(row) * ntau + col;
            read_number(grid.transform_real[offset], "complex transform");
            read_number(grid.transform_imag[offset], "complex transform");
            if (!std::isfinite(grid.transform_real[offset]) ||
                !std::isfinite(grid.transform_imag[offset]))
                fail("invalid or truncated complex transform");
        }
    }
    std::string extra;
    if (input >> extra) fail("unexpected trailing data");
    if (!input.eof() || input.bad()) fail("read failure after transform");
    try
    {
        check_transform_properties(grid);
    }
    catch (const std::runtime_error &error)
    {
        fail(error.what());
    }
    return grid;
}

void validate_external_thermal_grid(const ExternalThermalGrid &grid,
                                    const librpa::Options &options)
{
    if (options.tfgrids_type != LIBRPA_TFGRID_FD_MATSUBARA)
        throw std::runtime_error("external thermal grid requires tfgrids_type=fd_matsubara");
    if (options.nfreq != grid.nfreq)
        throw std::runtime_error("external thermal grid dimensions differ from nfreq");
    // Re-check operational representability and normalization for grids supplied
    // through the reader-independent validation entry point.
    check_transform_properties(grid);
    // The parsed grid is intentionally not installed into the Handler here:
    // that public API and the Dataset storage belong to later stacked steps.
}
}  // namespace driver
