#include "reader_thermal_grid.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <stdexcept>

namespace driver
{
ExternalThermalGrid read_external_thermal_grid(const std::string &path)
{
    std::ifstream input(path);
    input.imbue(std::locale::classic());
    if (!input) throw std::runtime_error("cannot open external thermal grid: " + path);
    auto fail = [&](const std::string &reason)
    { throw std::runtime_error("external thermal grid " + path + ": " + reason); };
    std::string magic, statistics, sign, normalization;
    ExternalThermalGrid grid;
    if (!(input >> magic) || (magic != "LIBRPA_THERMAL_TAU_V1" && magic != "LIBRPA_THERMAL_RPA_V1"))
        fail("unsupported version");
    const bool sparse_rpa = magic == "LIBRPA_THERMAL_RPA_V1";
    if (!(input >> grid.package >> grid.package_version >> statistics >> sign >> normalization))
        fail("truncated provenance/convention header");
    if (statistics != "B" || sign != "exp_plus" || normalization != "integral")
        fail("unsupported statistics/Fourier convention");
    if (!(input >> grid.beta_ha_inv >> grid.wmax_ha)) fail("invalid thermal metadata");
    if (sparse_rpa && (!(input >> grid.rpa_wmax_ha) || !std::isfinite(grid.rpa_wmax_ha) ||
                       grid.rpa_wmax_ha < grid.wmax_ha))
        fail("invalid thermal RPA metadata: requires rpa_wmax >= wmax");
    if (!(input >> grid.tolerance) || !std::isfinite(grid.beta_ha_inv) || grid.beta_ha_inv <= 0.0 ||
        !std::isfinite(grid.wmax_ha) || grid.wmax_ha <= 0.0 || !std::isfinite(grid.tolerance) ||
        grid.tolerance <= 0.0 || grid.tolerance >= 1.0)
        fail("invalid thermal metadata");
    int ntau = 0;
    const int max_dimension = std::numeric_limits<int>::max();
    if (!(input >> ntau >> grid.nfreq) || ntau <= 0 || grid.nfreq <= 0 ||
        grid.nfreq > max_dimension / ntau || grid.nfreq > max_dimension / grid.nfreq)
        fail("invalid or overflowing dimensions");
    const auto entries = static_cast<std::uintmax_t>(ntau) * grid.nfreq;
    // Bound allocations using the minimum text size before trusting file dimensions.
    if (std::filesystem::file_size(path) < 4 * entries + 2 * static_cast<std::uintmax_t>(ntau))
        fail("file size is too small for declared dimensions");
    grid.times.resize(ntau);
    double previous_time = 0.0;
    for (auto &time : grid.times)
    {
        if (!(input >> time) || !std::isfinite(time) || time <= previous_time ||
            time >= grid.beta_ha_inv)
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
        if (!(input >> index)) fail("invalid or truncated bosonic frequency index");
        if (sparse_rpa)
        {
            if ((row == 0 && index != 0) || index <= previous_index)
                fail("bosonic frequency index must start at zero and increase strictly");
            previous_index = index;
            grid.frequency_indices[row] = index;
            auto &weight = grid.correlation_weights[row];
            if (!(input >> weight) || !std::isfinite(weight))
                fail("invalid or truncated correlation weight");
            const double static_weight = 0.5 / grid.beta_ha_inv;
            if (row == 0 && (!std::isfinite(static_weight) ||
                             std::abs(weight - static_weight) / static_weight > 1e-10))
                fail("static correlation weight must equal 1/(2*beta)");
        }
        else if (index != row)
            fail("nonconsecutive bosonic frequency index");
        for (int col = 0; col < ntau; ++col)
        {
            const int offset = row * ntau + col;
            auto &real = grid.transform_real[offset];
            auto &imag = grid.transform_imag[offset];
            if (!(input >> real >> imag) || !std::isfinite(real) || !std::isfinite(imag))
                fail("invalid or truncated complex transform");
        }
    }
    std::string extra;
    if (input >> extra) fail("unexpected trailing data");
    if (!input.eof()) fail("read failure after transform");
    return grid;
}

void validate_external_thermal_grid(const ExternalThermalGrid &grid,
                                    const librpa::Options &options)
{
    if (options.tfgrids_type != LIBRPA_TFGRID_FD_MATSUBARA)
        throw std::runtime_error("external thermal grid requires tfgrids_type=fd_matsubara");
    if (options.nfreq != grid.nfreq)
        throw std::runtime_error("external thermal grid dimensions differ from nfreq");
    if (grid.times.empty() || grid.transform_real.size() !=
                                  grid.times.size() * static_cast<std::size_t>(grid.nfreq))
        throw std::runtime_error("external thermal grid has inconsistent transform dimensions");
    // The parsed grid is intentionally not installed into the Handler here:
    // that public API and the Dataset storage belong to later stacked steps.
}
}  // namespace driver
