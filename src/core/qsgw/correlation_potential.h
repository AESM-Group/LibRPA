#pragma once

#include <map>
#include <vector>

#include "../../math/matrix_m.h"
#include "../meanfield.h"
#include "hamiltonian_cut.h"
#include "librpa_enums.h"

namespace librpa_int
{
namespace qsgw
{

enum class CorrelationPotentialMode
{
    ModeA,
    ModeB,
};

struct CorrelationPotentialSettings
{
    CorrelationPotentialMode mode = CorrelationPotentialMode::ModeB;
    LibrpaAnalyContMethod anacon_method = LIBRPA_ANACON_PADE;
    double anacon_aaa_tolerance = 1.0e-13;
    double anacon_ridge_lambda = 1.0e-12;
    double anacon_ridge_den_weight = 10.0;
    int n_params_anacon = -1;
    int n_params_anacon_resample = -1;
    std::vector<cplxdb> resample_imagfreqs;
};

Matz build_qsgw_correlation_potential(
    const MeanField& meanfield,
    const std::vector<double>& source_frequencies,
    const std::map<double, Matz>& sigma_imaginary_axis,
    int spin,
    int kpoint,
    const CorrelationPotentialSettings& settings = {});

// The caller immediately replaces the discarded rows/columns by the cut.
// Preserve the full shape and validate all inputs, including the discarded data.
Matz build_active_correlation_potential(
    const MeanField& meanfield, const std::vector<double>& source_frequencies,
    const std::map<double, Matz>& sigma_imaginary_axis, int spin, int kpoint,
    const CorrelationPotentialSettings& settings, int active);

// A requested matrix trace requires the complete pre-cut static potential.
const HamiltonianCutOptions* select_correlation_cut_window(
    bool apply_cut, bool write_iteration_matrices, const HamiltonianCutOptions& cut_options);

SpinKMatrixMap build_qsgw_correlation_map(
    const MeanField& live, const SpinKFrequencyMatrixMap& sigma,
    const std::vector<double>& frequencies, const CorrelationPotentialSettings& settings,
    const HamiltonianCutOptions* cut = nullptr);

} // namespace qsgw
} // namespace librpa_int
