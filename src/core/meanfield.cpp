#include "../math/spatial_fft.h"
#include "meanfield.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "symmetry_context.h"
#include "pbc.h"
#include "../utils/dev_options.h"
#include "../utils/constants.h"
#include "../utils/error.h"
#include "../utils/profiler.h"
#include "../math/lapack_connector.h"

namespace librpa_int {

namespace
{
using GridKey = std::array<int, 3>;

int wrap_tetra_index(const int index, const int period)
{
    const int remainder = index % period;
    return remainder < 0 ? remainder + period : remainder;
}

double reduce_fractional_coordinate(double value)
{
    value -= std::floor(value);
    if (value >= 1.0 - 1e-12) value = 0.0;
    if (value < 0.0 && value > -1e-12) value = 0.0;
    return value;
}

struct TetrahedronGrid
{
    std::array<int, 3> period{};
    std::array<std::vector<double>, 3> coordinates;
    std::map<GridKey, std::size_t> q_index;
};

using SmallMatrix5 = std::array<std::array<std::complex<double>, 5>, 5>;

SmallMatrix5 multiply_small_matrix(const SmallMatrix5& lhs, const SmallMatrix5& rhs)
{
    SmallMatrix5 product{};
    for (int row = 0; row != 5; ++row)
        for (int inner = 0; inner != 5; ++inner)
            for (int col = 0; col != 5; ++col)
                product[row][col] += lhs[row][inner] * rhs[inner][col];
    return product;
}

double small_matrix_max_abs(const SmallMatrix5& matrix)
{
    double maximum = 0.0;
    for (const auto& row : matrix)
        for (const auto value : row) maximum = std::max(maximum, std::abs(value));
    return maximum;
}

SmallMatrix5 exponential_small_matrix(SmallMatrix5 matrix)
{
    double row_norm = 0.0;
    for (const auto& row : matrix)
    {
        double sum = 0.0;
        for (const auto value : row) sum += std::abs(value);
        row_norm = std::max(row_norm, sum);
    }
    int squarings = 0;
    while (row_norm > 0.5)
    {
        row_norm *= 0.5;
        ++squarings;
    }
    const double scale = std::ldexp(1.0, -squarings);
    for (auto& row : matrix)
        for (auto& value : row) value *= scale;

    SmallMatrix5 result{};
    for (int index = 0; index != 5; ++index) result[index][index] = 1.0;
    SmallMatrix5 term = result;
    for (int order = 1; order != 65; ++order)
    {
        term = multiply_small_matrix(term, matrix);
        for (auto& row : term)
            for (auto& value : row) value /= static_cast<double>(order);
        for (int row = 0; row != 5; ++row)
            for (int col = 0; col != 5; ++col) result[row][col] += term[row][col];
        if (small_matrix_max_abs(term) < 1e-15 * std::max(1.0, small_matrix_max_abs(result))) break;
    }
    for (int iteration = 0; iteration != squarings; ++iteration)
        result = multiply_small_matrix(result, result);
    return result;
}

std::complex<double> simplex_fourier_linear_moment(
    const std::array<std::complex<double>, 4>& phases, const int vertex)
{
    SmallMatrix5 matrix{};
    for (int index = 0; index != 5; ++index)
    {
        const auto phase = index == 4 ? phases[vertex] : phases[index];
        matrix[index][index] = phase - phases[0];
        if (index + 1 != 5) matrix[index][index + 1] = 1.0;
    }
    return std::exp(phases[0]) * exponential_small_matrix(matrix)[0][4];
}

struct TetrahedronFourierWeightCache
{
    std::vector<Vector3_Order<double>> kfrac_list;
    std::map<Vector3_Order<int>, std::vector<std::complex<double>>> weights_by_R;
};

bool same_tetrahedron_kgrid(const std::vector<Vector3_Order<double>>& lhs,
                            const std::vector<Vector3_Order<double>>& rhs)
{
    if (lhs.size() != rhs.size()) return false;
    for (std::size_t index = 0; index != lhs.size(); ++index)
        if (std::abs(lhs[index].x - rhs[index].x) > 1e-14 ||
            std::abs(lhs[index].y - rhs[index].y) > 1e-14 ||
            std::abs(lhs[index].z - rhs[index].z) > 1e-14)
            return false;
    return true;
}

TetrahedronFourierWeightCache& tetrahedron_fourier_weight_cache()
{
    thread_local TetrahedronFourierWeightCache cache;
    return cache;
}

TetrahedronGrid infer_tetrahedron_grid(
    const std::vector<Vector3_Order<double>>& kfrac_list)
{
    if (kfrac_list.empty())
        throw std::invalid_argument("tetrahedron transform requires a nonempty k grid");

    TetrahedronGrid grid;
    for (int axis = 0; axis != 3; ++axis)
    {
        std::vector<double> values;
        values.reserve(kfrac_list.size());
        for (const auto& k : kfrac_list)
        {
            const double value = axis == 0 ? k.x : axis == 1 ? k.y : k.z;
            if (!std::isfinite(value))
                throw std::invalid_argument("tetrahedron transform found a nonfinite k point");
            values.push_back(reduce_fractional_coordinate(value));
        }
        std::sort(values.begin(), values.end());
        std::vector<double> unique;
        for (const double value : values)
            if (unique.empty() || std::abs(value - unique.back()) > 1e-10)
                unique.push_back(value);
        if (unique.empty())
            throw std::invalid_argument("tetrahedron transform found no k values");
        const auto period = static_cast<int>(unique.size());
        for (int i = 0; i != period; ++i)
        {
            const double next = i + 1 == period ? unique.front() + 1.0 : unique[i + 1];
            if (std::abs((next - unique[i]) - 1.0 / period) > 1e-8)
                throw std::invalid_argument("tetrahedron transform requires a uniform periodic grid");
        }
        grid.period[axis] = period;
        grid.coordinates[axis] = std::move(unique);
    }

    const std::size_t expected = static_cast<std::size_t>(grid.period[0]) * grid.period[1] *
                                 grid.period[2];
    if (expected != kfrac_list.size())
        throw std::invalid_argument("tetrahedron transform requires a complete 3D k grid");

    for (std::size_t ik = 0; ik != kfrac_list.size(); ++ik)
    {
        const auto& k = kfrac_list[ik];
        GridKey key{};
        for (int axis = 0; axis != 3; ++axis)
        {
            const double value = reduce_fractional_coordinate(
                axis == 0 ? k.x : axis == 1 ? k.y : k.z);
            const auto& coordinates = grid.coordinates[axis];
            const auto iter = std::lower_bound(coordinates.begin(), coordinates.end(), value);
            if (iter == coordinates.end() || std::abs(*iter - value) > 1e-10)
                throw std::invalid_argument("tetrahedron transform k point is off the inferred grid");
            key[axis] = static_cast<int>(iter - coordinates.begin());
        }
        if (!grid.q_index.emplace(key, ik).second)
            throw std::invalid_argument("tetrahedron transform found duplicate k points");
    }
    return grid;
}
}  // namespace

bool tetrahedron_full_gw_requested()
{
    return global::dev_opts.tetra_full_gw;
}

bool tetrahedron_source_g_requested()
{
    return tetrahedron_full_gw_requested() || global::dev_opts.tetra_source_g;
}

Vector3_Order<int> tetrahedron_unfolded_image_factors()
{
    // Validity is checked when the input file is parsed.
    const int factor = global::dev_opts.tetra_image_factor;
    return {factor, factor, factor};
}

std::vector<std::complex<double>> build_tetrahedron_fourier_weights(
    const std::vector<Vector3_Order<double>>& kfrac_list, const Vector3_Order<int>& R)
{
    const auto grid = infer_tetrahedron_grid(kfrac_list);
    const std::size_t n_k = kfrac_list.size();
    auto& cache = tetrahedron_fourier_weight_cache();
    if (!same_tetrahedron_kgrid(cache.kfrac_list, kfrac_list))
    {
        cache.kfrac_list = kfrac_list;
        cache.weights_by_R.clear();
    }
    const auto cached = cache.weights_by_R.find(R);
    if (cached != cache.weights_by_R.end()) return cached->second;

    std::vector<std::complex<double>> weights(n_k, {0.0, 0.0});

    static constexpr std::array<std::array<std::array<int, 3>, 4>, 6> tetra_vertices{
        {{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {1, 1, 1}}},
         {{{0, 0, 0}, {1, 1, 0}, {0, 1, 0}, {1, 1, 1}}},
         {{{0, 0, 0}, {0, 1, 0}, {0, 1, 1}, {1, 1, 1}}},
         {{{0, 0, 0}, {0, 1, 1}, {0, 0, 1}, {1, 1, 1}}},
         {{{0, 0, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}}},
         {{{0, 0, 0}, {1, 0, 1}, {1, 0, 0}, {1, 1, 1}}}}};
    const double tetra_volume = 1.0 / static_cast<double>(n_k);

    for (int ix = 0; ix != grid.period[0]; ++ix)
        for (int iy = 0; iy != grid.period[1]; ++iy)
            for (int iz = 0; iz != grid.period[2]; ++iz)
                for (const auto& tetra : tetra_vertices)
                {
                    std::array<std::size_t, 4> vertices{};
                    std::array<Vector3_Order<double>, 4> coordinates{};
                    for (int vertex = 0; vertex != 4; ++vertex)
                    {
                        const auto& offset = tetra[vertex];
                        const GridKey key{wrap_tetra_index(ix + offset[0], grid.period[0]),
                                          wrap_tetra_index(iy + offset[1], grid.period[1]),
                                          wrap_tetra_index(iz + offset[2], grid.period[2])};
                        vertices[vertex] = grid.q_index.at(key);
                        coordinates[vertex] = {
                            grid.coordinates[0][key[0]] + (key[0] < ix ? 1.0 : 0.0),
                            grid.coordinates[1][key[1]] + (key[1] < iy ? 1.0 : 0.0),
                            grid.coordinates[2][key[2]] + (key[2] < iz ? 1.0 : 0.0)};
                    }
                    std::array<std::complex<double>, 4> phases{};
                    for (int vertex = 0; vertex != 4; ++vertex)
                    {
                        const double phase_arg =
                            -TWO_PI * (coordinates[vertex].x * R.x + coordinates[vertex].y * R.y +
                                       coordinates[vertex].z * R.z);
                        phases[vertex] = {0.0, phase_arg};
                    }
                    for (int vertex = 0; vertex != 4; ++vertex)
                        weights[vertices[vertex]] +=
                            tetra_volume * simplex_fourier_linear_moment(phases, vertex);
                }
    cache.weights_by_R.emplace(R, weights);
    return weights;
}

std::vector<std::complex<double>> build_tetrahedron_unfolded_coefficients(
    const std::vector<Vector3_Order<double>>& kfrac_list,
    const std::vector<Vector3_Order<int>>& bvk_R, const Vector3_Order<int>& X)
{
    const auto tetra_weights = build_tetrahedron_fourier_weights(kfrac_list, X);
    std::vector<std::complex<double>> coefficients(bvk_R.size(), {0.0, 0.0});
    for (std::size_t ir = 0; ir != bvk_R.size(); ++ir)
    {
        for (std::size_t ik = 0; ik != kfrac_list.size(); ++ik)
        {
            const double phase_arg =
                TWO_PI * (kfrac_list[ik] * bvk_R[ir]);
            coefficients[ir] +=
                tetra_weights[ik] *
                std::complex<double>{std::cos(phase_arg), std::sin(phase_arg)};
        }
    }
    return coefficients;
}

TetrahedronUnfoldedGrid build_tetrahedron_unfolded_grid(
    const Vector3_Order<int>& bvk_period, const Vector3_Order<int>& image_factors)
{
    const auto expanded_period_axis = [](const int period, const int factor) {
        if (period <= 0)
            throw std::invalid_argument("tetrahedron unfolded grid requires positive BvK periods");
        if (factor <= 0 || factor % 2 == 0)
            throw std::invalid_argument(
                "tetrahedron unfolded grid requires positive odd image factors");
        if (period > std::numeric_limits<int>::max() / factor)
            throw std::invalid_argument("tetrahedron unfolded grid period overflows int");
        return period * factor;
    };

    TetrahedronUnfoldedGrid grid;
    grid.period = {
        expanded_period_axis(bvk_period.x, image_factors.x),
        expanded_period_axis(bvk_period.y, image_factors.y),
        expanded_period_axis(bvk_period.z, image_factors.z)};
    grid.Rlist = construct_R_grid(grid.period);
    return grid;
}

Vector3_Order<int> fold_tetrahedron_unfolded_translation(
    const Vector3_Order<int>& translation, const Vector3_Order<int>& bvk_period)
{
    if (bvk_period.x <= 0 || bvk_period.y <= 0 || bvk_period.z <= 0)
        throw std::invalid_argument("tetrahedron folding requires positive BvK periods");
    return translation % bvk_period;
}

struct SymmetryKStarMeanFieldRestoreEntry
{
    const SymmetryKStar* star = nullptr;
    int ik_mf = -1;
    Vector3_Order<double> k_source{0.0, 0.0, 0.0};
    double star_factor = 1.0;
    double kpoint_weight = 0.0;
};

static void validate_symmetry_kstar_restore_metadata(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const MeanField& mf,
    const std::vector<Vector3_Order<double>>& kfrac_list,
    const std::map<atom_t, size_t>& atom_nw)
{
    if (!ctx.available || wfc_layouts.empty() || ctx.kstars.empty())
    {
        throw std::runtime_error("k-star restore requires AO shell layouts in the symmetry context");
    }
    if (mf.get_n_kpoints() != static_cast<int>(kfrac_list.size()))
    {
        throw std::runtime_error("k-star restore got inconsistent mean-field k-point counts");
    }
    if (ctx.count_kstar_members() == 0)
    {
        throw std::runtime_error("k-star restore found an empty full-k member list");
    }
    if (ctx.rspace_operations.empty())
    {
        throw std::runtime_error("k-star restore requires real-space symmetry operations");
    }
    for (const auto& atom_entry : atom_nw)
    {
        const auto atom = atom_entry.first;
        const auto type_iter = ctx.atom_to_type.find(atom);
        if (type_iter == ctx.atom_to_type.end())
        {
            throw std::runtime_error("k-star restore missing AO type metadata for an atom");
        }
        if (ctx.input_coord_frac.count(atom) == 0)
        {
            throw std::runtime_error("k-star restore missing fractional coordinates for an atom");
        }
        if (get_symmetry_species_layout(wfc_layouts, type_iter->second).n_ao
            != static_cast<int>(atom_entry.second))
        {
            throw std::runtime_error("k-star restore AO layout is inconsistent with atom_nw");
        }
    }
    for (const auto& type_entry : ctx.atom_to_type)
    {
        if (atom_nw.count(type_entry.first) == 0)
        {
            throw std::runtime_error("k-star restore atom_nw does not cover every atom");
        }
    }
}

static void validate_symmetry_kstar_meanfield_restore(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const MeanField& mf,
    const std::vector<Vector3_Order<double>>& kfrac_list,
    const std::map<atom_t, size_t>& atom_nw)
{
    validate_symmetry_kstar_restore_metadata(ctx, wfc_layouts, mf, kfrac_list, atom_nw);
    if (ctx.kstars.size() != kfrac_list.size())
    {
        throw std::runtime_error("k-star restore got inconsistent IBZ k-star counts");
    }
    for (const auto& kfrac : kfrac_list)
    {
        (void)librpa_int::find_symmetry_kstar_for_ibz_kpoint(ctx, kfrac);
    }
}

static void validate_symmetry_full_grid_kstar_meanfield_restore(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const MeanField& mf,
    const std::vector<Vector3_Order<double>>& kfrac_list,
    const std::map<atom_t, size_t>& atom_nw,
    const symmetry_kstar_representative_indices_t& representative_k_indices)
{
    validate_symmetry_kstar_restore_metadata(ctx, wfc_layouts, mf, kfrac_list, atom_nw);
    if (ctx.kstars.size() >= kfrac_list.size())
    {
        throw std::runtime_error("full-grid k-star restore does not reduce the mean-field k grid");
    }
    if (ctx.count_kstar_members() != kfrac_list.size())
    {
        throw std::runtime_error("full-grid k-star restore does not cover the loaded k grid");
    }
    if (representative_k_indices.size() != ctx.kstars.size())
    {
        throw std::runtime_error("full-grid k-star restore got inconsistent representative indices");
    }
    for (const auto ik_mf : representative_k_indices)
    {
        if (ik_mf < 0 || ik_mf >= mf.get_n_kpoints())
        {
            throw std::runtime_error("full-grid k-star restore representative index is out of range");
        }
    }
}

static void validate_symmetry_kstar_member_kfrac_targets(
    const std::vector<SymmetryKStarMeanFieldRestoreEntry>& restore_entries,
    const symmetry_kstar_member_kfrac_targets_t* member_kfrac_targets)
{
    if (member_kfrac_targets == nullptr || member_kfrac_targets->empty())
    {
        return;
    }
    if (member_kfrac_targets->size() != restore_entries.size())
    {
        throw std::runtime_error(
            "k-star restore target k-point list has inconsistent IBZ size");
    }
    for (std::size_t ientry = 0; ientry != restore_entries.size(); ++ientry)
    {
        const auto* star = restore_entries[ientry].star;
        if (star == nullptr || (*member_kfrac_targets)[ientry].size() != star->members.size())
        {
            throw std::runtime_error(
                "k-star restore target k-point list has inconsistent star-member size");
        }
    }
}

static const Vector3_Order<double>& get_symmetry_kstar_member_kfrac_target(
    const librpa_int::SymmetryKStarMember& member,
    const symmetry_kstar_member_kfrac_targets_t* member_kfrac_targets,
    const std::size_t ik_ibz,
    const std::size_t imember)
{
    if (member_kfrac_targets == nullptr || member_kfrac_targets->empty())
    {
        return member.k_bz;
    }
    return (*member_kfrac_targets)[ik_ibz][imember];
}

static double symmetry_kstar_geometric_weight(const SymmetryContext& ctx,
                                              const librpa_int::SymmetryKStar& star)
{
    const double full_count = static_cast<double>(ctx.count_kstar_members());
    if (full_count <= 0.0)
    {
        throw std::runtime_error("k-star restore found zero full-k members");
    }
    return static_cast<double>(star.members.size()) / full_count;
}

static std::vector<SymmetryKStarMeanFieldRestoreEntry> build_symmetry_kstar_restore_entries(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const MeanField& mf,
    const std::vector<Vector3_Order<double>>& kfrac_list,
    const std::map<atom_t, size_t>& atom_nw,
    const symmetry_kstar_representative_indices_t* representative_k_indices)
{
    std::vector<SymmetryKStarMeanFieldRestoreEntry> entries;
    const bool restore_from_full_grid =
        representative_k_indices != nullptr && !representative_k_indices->empty();

    if (restore_from_full_grid)
    {
        validate_symmetry_full_grid_kstar_meanfield_restore(
            ctx, wfc_layouts, mf, kfrac_list, atom_nw, *representative_k_indices);
        const double kpoint_weight = 1.0 / static_cast<double>(ctx.count_kstar_members());
        entries.reserve(ctx.kstars.size());
        for (std::size_t istar = 0; istar != ctx.kstars.size(); ++istar)
        {
            const auto& star = ctx.kstars[istar];
            if (star.members.empty())
            {
                throw std::runtime_error("k-star member list is empty");
            }
            const int ik_mf = (*representative_k_indices)[istar];
            entries.push_back({&star, ik_mf, kfrac_list[static_cast<std::size_t>(ik_mf)],
                               1.0, kpoint_weight});
        }
        return entries;
    }

    validate_symmetry_kstar_meanfield_restore(ctx, wfc_layouts, mf, kfrac_list, atom_nw);
    entries.reserve(kfrac_list.size());
    for (int ik_ibz = 0; ik_ibz != mf.get_n_kpoints(); ++ik_ibz)
    {
        const auto& k_ibz = kfrac_list[static_cast<std::size_t>(ik_ibz)];
        const auto& star = librpa_int::find_symmetry_kstar_for_ibz_kpoint(ctx, k_ibz);
        if (star.members.empty())
        {
            throw std::runtime_error("k-star member list is empty");
        }
        entries.push_back({&star,
                           ik_ibz,
                           k_ibz,
                           1.0 / static_cast<double>(star.members.size()),
                           symmetry_kstar_geometric_weight(ctx, star)});
    }
    return entries;
}

static ComplexMatrix build_gf_cplx_imagtime_with_kpoint_weight(
    const MeanField& mf,
    const int ispin,
    const int ispinor_bra,
    const int ispinor_ket,
    const int ikpt,
    const double tau,
    const double kpoint_weight,
    const std::vector<bool>& band_mask)
{
    if (!band_mask.empty() && band_mask.size() != static_cast<std::size_t>(mf.get_n_bands()))
        throw LIBRPA_RUNTIME_ERROR("Green's-function band mask has inconsistent size");

    const int n_aos = mf.get_n_aos();
    const int n_bands = mf.get_n_bands();
    const auto wfc_bra = mf.find_wfc(ispin, ispinor_bra, ikpt);
    const auto wfc_ket = mf.find_wfc(ispin, ispinor_ket, ikpt);
    if (wfc_bra == nullptr)
        throw LIBRPA_RUNTIME_ERROR("wfc of ispinor_bra not found");
    if (wfc_ket == nullptr)
        throw LIBRPA_RUNTIME_ERROR("wfc of ispinor_ket not found");

    auto scaled_wfc_conj = conj(*wfc_ket);
    for (int ib = 0; ib != n_bands; ++ib)
    {
        const double scale = !band_mask.empty() && !band_mask[ib]
            ? 0.0
            : mf.green_spectral_amplitude(ispin, ikpt, ib, tau, kpoint_weight);
        LapackConnector::scal(n_aos, scale, scaled_wfc_conj.c + n_aos * ib, 1);
    }
    return transpose(*wfc_bra, false) * scaled_wfc_conj;
}

static ComplexMatrix build_gf_cplx_imagtime_with_prefactor(
    const MeanField& mf,
    const int ispin,
    const int ispinor_bra,
    const int ispinor_ket,
    const int ikpt,
    const double tau,
    const std::vector<double>& prefactors,
    const std::vector<bool> &band_mask,
    const double kpoint_weight)
{
    if (!band_mask.empty() && band_mask.size() != static_cast<std::size_t>(mf.get_n_bands()))
        throw LIBRPA_RUNTIME_ERROR("Green's-function band mask has inconsistent size");

    const int n_aos = mf.get_n_aos();
    const int n_bands = mf.get_n_bands();
    const bool thermal = mf.get_fermi_dirac_reference().enabled;
    const auto wfc_bra = mf.find_wfc(ispin, ispinor_bra, ikpt);
    const auto wfc_ket = mf.find_wfc(ispin, ispinor_ket, ikpt);
    if (wfc_bra == nullptr)
        throw LIBRPA_RUNTIME_ERROR("wfc of ispinor_bra not found");
    if (wfc_ket == nullptr)
        throw LIBRPA_RUNTIME_ERROR("wfc of ispinor_ket not found");

    auto scaled_wfc_conj = conj(*wfc_ket);
    for (int ib = 0; ib != n_bands; ++ib)
    {
        const double energy_scale = -tau * (mf.get_eigenvals()[ispin](ikpt, ib) - mf.get_efermi());
        const double bounded_scale = energy_scale > 0.0 ? 0.0 : energy_scale;
        double scale = 0.0;
        if (band_mask.empty() || band_mask[ib])
        {
            // master_ghj: with a finite-temperature Fermi-Dirac reference the
            // signed thermal amplitude already contains its own exponential,
            // so the zero-temperature bounded_scale must not be applied twice.
            scale = thermal
                ? mf.green_spectral_amplitude(ispin, ikpt, ib, tau, kpoint_weight)
                : std::exp(bounded_scale) * prefactors[static_cast<std::size_t>(ib)];
        }
        LapackConnector::scal(n_aos, scale, scaled_wfc_conj.c + n_aos * ib, 1);
    }
    return transpose(*wfc_bra, false) * scaled_wfc_conj;
}

//! Zero-fill variant of build_gf_cplx_imagtime_with_prefactor: spinor source
//! blocks whose wfc channel is missing contribute a zero block.
static ComplexMatrix build_gf_cplx_imagtime_with_prefactor_zero_fill(
    const MeanField& mf,
    const int ispin,
    const int ispinor_bra,
    const int ispinor_ket,
    const int ikpt,
    const double tau,
    const std::vector<double>& prefactors,
    const std::vector<bool>& band_mask,
    const double kpoint_weight)
{
    if (mf.find_wfc(ispin, ispinor_bra, ikpt) == nullptr
        || mf.find_wfc(ispin, ispinor_ket, ikpt) == nullptr)
    {
        ComplexMatrix zero(mf.get_n_aos(), mf.get_n_aos());
        zero.zero_out();
        return zero;
    }
    return build_gf_cplx_imagtime_with_prefactor(
        mf, ispin, ispinor_bra, ispinor_ket, ikpt, tau, prefactors, band_mask, kpoint_weight);
}

void validate_kstar_band_cutoff_closure(
    const SymmetryContext& ctx,
    const MeanField& mf,
    const std::vector<bool>& band_mask,
    const double degen_tol)
{
    (void)ctx;
    if (band_mask.empty())
    {
        return;
    }
    if (band_mask.size() != static_cast<std::size_t>(mf.get_n_bands()))
    {
        throw LIBRPA_RUNTIME_ERROR(
            "Green's-function band mask size does not match the mean-field band count");
    }
    for (int ispin = 0; ispin != mf.get_n_spins(); ++ispin)
    {
        for (int ik = 0; ik != mf.get_n_kpoints(); ++ik)
        {
            for (int ib = 1; ib != mf.get_n_bands(); ++ib)
            {
                if (band_mask[static_cast<std::size_t>(ib - 1)]
                    == band_mask[static_cast<std::size_t>(ib)])
                {
                    continue;
                }
                const double gap = mf.get_eigenvals()[ispin](ik, ib)
                                 - mf.get_eigenvals()[ispin](ik, ib - 1);
                if (std::abs(gap) < degen_tol)
                {
                    throw LIBRPA_RUNTIME_ERROR(
                        "Green's-function band mask slices through a degenerate band "
                        "multiplet: ispin " + std::to_string(ispin)
                        + ", k-point " + std::to_string(ik)
                        + ", bands " + std::to_string(ib - 1) + "/"
                        + std::to_string(ib)
                        + " separated by " + std::to_string(gap)
                        + " Ha (< " + std::to_string(degen_tol)
                        + "). Symmetry restore is disabled for this truncation; "
                        "adjust the band mask or use the full band grid");
                }
            }
        }
    }
}

//! Multiply the four blocks by the plain unitary re-gauging phases
//! block(I, J) *= phase[I] * conj(phase[J]) (applied after the kernel, so
//! antiunitary members keep the scalar restore convention).
static void apply_spinor_member_gauge_phases(
    SpinorBlocks4<ComplexMatrix>& blocks,
    const std::map<atom_t, size_t>& atom_nw,
    const std::vector<std::complex<double>>& phases)
{
    std::vector<int> offsets;
    offsets.reserve(atom_nw.size() + 1);
    offsets.push_back(0);
    for (const auto& atom_entry : atom_nw)
    {
        offsets.push_back(offsets.back() + static_cast<int>(atom_entry.second));
    }
    const auto scale_block = [&offsets, &phases](ComplexMatrix& block) {
        for (std::size_t ai = 0; ai + 1 != offsets.size(); ++ai)
        {
            const std::complex<double> phase_i = phases[ai];
            for (int i = offsets[ai]; i != offsets[ai + 1]; ++i)
            {
                for (std::size_t aj = 0; aj + 1 != offsets.size(); ++aj)
                {
                    const auto factor = phase_i * std::conj(phases[aj]);
                    for (int j = offsets[aj]; j != offsets[aj + 1]; ++j)
                    {
                        block(i, j) *= factor;
                    }
                }
            }
        }
    };
    scale_block(blocks.b00);
    scale_block(blocks.b01);
    scale_block(blocks.b10);
    scale_block(blocks.b11);
}

bool can_restore_symmetry_kstar_meanfield(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const MeanField& mf,
    const std::vector<Vector3_Order<double>>& kfrac_list,
    const std::map<atom_t, size_t>& atom_nw)
{
    if (!ctx.available || wfc_layouts.empty() || ctx.kstars.empty())
    {
        return false;
    }
    if (mf.get_n_kpoints() != static_cast<int>(kfrac_list.size()))
    {
        return false;
    }
    if (ctx.kstars.size() != kfrac_list.size())
    {
        return false;
    }
    if (ctx.count_kstar_members() <= kfrac_list.size())
    {
        return false;
    }
    validate_symmetry_kstar_meanfield_restore(ctx, wfc_layouts, mf, kfrac_list, atom_nw);
    return true;
}

symmetry_kstar_member_kfrac_targets_t build_symmetry_kstar_member_kfrac_targets(
    const SymmetryContext& ctx,
    const PeriodicBoundaryData& pbc)
{
    if (!ctx.available || ctx.kstars.empty())
    {
        return {};
    }

    const auto& mapping = ctx.kstar_grid_mapping;
    symmetry_kstar_member_kfrac_targets_t targets(mapping.size());

    for (const auto& entry : mapping)
    {
        if (entry.iq_ibz < 0 || entry.iq_ibz >= static_cast<int>(targets.size()))
        {
            throw std::runtime_error("k-star restore mapping has an invalid IBZ index");
        }
        auto& star_targets = targets[static_cast<std::size_t>(entry.iq_ibz)];
        star_targets.reserve(entry.member_q_bz_keys.size());
        for (const auto& q_key : entry.member_q_bz_keys)
        {
            star_targets.emplace_back(pbc.latvec * q_key);
        }
    }

    return targets;
}

namespace
{

struct FlatSymmetryKStarMember
{
    std::size_t ientry = 0;
    std::size_t imember = 0;
    double star_factor = 0.0;
    Vector3_Order<double> k_bz_target{};
};

std::vector<Vector3_Order<int>> deduplicate_cells_preserving_order(
    const std::vector<Vector3_Order<int>>& Rs)
{
    std::vector<Vector3_Order<int>> unique_Rs;
    unique_Rs.reserve(Rs.size());
    std::map<Vector3_Order<int>, bool> seen;
    for (const auto& R : Rs)
    {
        if (seen.emplace(R, true).second) unique_Rs.push_back(R);
    }
    return unique_Rs;
}

//! OpenMP requires exceptions to be caught inside the structured block, even
//! when the `if` clause serializes the region. Record the first worker error
//! and propagate it after the region instead of terminating the process.
template <class Body>
void parallel_for_checked(const std::size_t count, Body&& body,
                          const std::size_t threshold = 1)
{
    std::exception_ptr worker_error;
    std::atomic<bool> failed{false};
    const auto count_signed = static_cast<std::ptrdiff_t>(count);
#pragma omp parallel for schedule(static) if (count >= threshold)
    for (std::ptrdiff_t i = 0; i < count_signed; ++i)
    {
        if (failed.load(std::memory_order_relaxed)) continue;
        try
        {
            body(static_cast<std::size_t>(i));
        }
        catch (...)
        {
#pragma omp critical (librpa_meanfield_omp_error)
            {
                if (!worker_error) worker_error = std::current_exception();
            }
            failed.store(true, std::memory_order_relaxed);
        }
    }
    if (worker_error) std::rethrow_exception(worker_error);
}

template <class BuildBlock, class GetPhase, class EmitTile>
void batched_k_to_r_zgemm(
    const std::size_t n_r,
    const std::size_t n_k,
    const std::size_t elem,
    const std::complex<double> alpha,
    BuildBlock&& build_block,
    GetPhase&& get_phase,
    EmitTile&& emit_tile)
{
    if (n_r == 0 || n_k == 0 || elem == 0) return;

    // Scratch buffers and the output tile each have their own budget. A tile of
    // cells is accumulated through all source chunks and handed to the caller
    // before the next tile starts, so the full n_r*elem result is never a
    // second live copy of the returned matrices. When the whole output fits in
    // the budget there is exactly one output tile and no repeated block builds.
    constexpr std::size_t kMaxWorkspaceValues =
        (64ULL * 1024ULL * 1024ULL) / sizeof(std::complex<double>);
    const std::size_t half_budget = kMaxWorkspaceValues / 2;
    std::size_t k_chunk =
        std::max<std::size_t>(1, half_budget / std::max<std::size_t>(1, elem));
    k_chunk = std::min(k_chunk, n_k);
    std::size_t r_chunk =
        std::max<std::size_t>(1, half_budget / std::max<std::size_t>(1, k_chunk));
    const std::size_t output_cap = std::max<std::size_t>(
        1, std::min(n_r, kMaxWorkspaceValues / std::max<std::size_t>(1, elem)));
    r_chunk = std::min(r_chunk, output_cap);

    const bool blas_dims_ok =
        r_chunk <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
        elem <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
        k_chunk <= static_cast<std::size_t>(std::numeric_limits<int>::max());

    std::vector<std::complex<double>> g_k(k_chunk * elem);
    std::vector<std::complex<double>> phase_chunk(blas_dims_ok ? r_chunk * k_chunk : 0);
    std::vector<std::complex<double>> tile(output_cap * elem);

    for (std::size_t r0 = 0; r0 < n_r; r0 += output_cap)
    {
        const std::size_t rc = std::min(output_cap, n_r - r0);
        std::fill(tile.begin(), tile.begin() + rc * elem, std::complex<double>{0.0, 0.0});
        for (std::size_t k0 = 0; k0 < n_k; k0 += k_chunk)
        {
            const std::size_t kc = std::min(k_chunk, n_k - k0);
            parallel_for_checked(kc, [&](const std::size_t j)
            {
                build_block(k0 + j, g_k.data() + j * elem);
            });

            for (std::size_t rr = 0; rr < rc; rr += r_chunk)
            {
                const std::size_t rrc = std::min(r_chunk, rc - rr);
                if (blas_dims_ok)
                {
                    parallel_for_checked(rrc * kc, [&](const std::size_t idx)
                    {
                        const std::size_t local_ir = idx / kc;
                        phase_chunk[idx] = get_phase(r0 + rr + local_ir, k0 + idx % kc);
                    }, 1024);
                    const std::complex<double> beta =
                        k0 == 0 ? std::complex<double>{0.0, 0.0} : std::complex<double>{1.0, 0.0};
                    LapackConnector::gemm(
                        'N', 'N',
                        static_cast<int>(rrc), static_cast<int>(elem), static_cast<int>(kc),
                        alpha, phase_chunk.data(), static_cast<int>(kc),
                        g_k.data(), static_cast<int>(elem),
                        beta, tile.data() + rr * elem, static_cast<int>(elem));
                }
                else
                {
                    parallel_for_checked(rrc, [&](const std::size_t local_ir)
                    {
                        const std::size_t ir = r0 + rr + local_ir;
                        auto* dst = tile.data() + (rr + local_ir) * elem;
                        for (std::size_t j = 0; j < kc; ++j)
                        {
                            const auto w = alpha * get_phase(ir, k0 + j);
                            const auto* src = g_k.data() + j * elem;
                            for (std::size_t e = 0; e < elem; ++e) dst[e] += w * src[e];
                        }
                    });
                }
            }
        }
        emit_tile(r0, rc, tile.data());
    }
}

}  // namespace

std::map<Vector3_Order<int>, ComplexMatrix> get_symmetry_restored_dmat_cplx_Rs(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const MeanField& mf,
    const int ispin,
    const int ispinor_bra,
    const int ispinor_ket,
    const std::vector<Vector3_Order<double>>& kfrac_list,
    const std::vector<Vector3_Order<int>>& Rs,
    const std::map<atom_t, size_t>& atom_nw,
    const symmetry_kstar_member_kfrac_targets_t* member_kfrac_targets,
    const symmetry_kstar_representative_indices_t* representative_k_indices)
{
    const auto restore_entries = build_symmetry_kstar_restore_entries(
        ctx, wfc_layouts, mf, kfrac_list, atom_nw, representative_k_indices);
    validate_symmetry_kstar_member_kfrac_targets(restore_entries, member_kfrac_targets);

    std::map<Vector3_Order<int>, ComplexMatrix> dmat_R;
    const auto unique_Rs = deduplicate_cells_preserving_order(Rs);
    if (unique_Rs.empty()) return dmat_R;

    const int n_aos = mf.get_n_aos();
    const std::size_t nao2 = static_cast<std::size_t>(n_aos) * static_cast<std::size_t>(n_aos);

    // Bound the number of representative AO matrices held simultaneously.
    // Beyond the workspace budget, build one representative on demand instead
    // of retaining every dense matrix for the whole restore.
    constexpr std::size_t kMaxRepresentativeBytes = 64ULL * 1024ULL * 1024ULL;
    const std::size_t ibz_bytes = nao2 * sizeof(std::complex<double>);
    const bool cache_ibz = ibz_bytes > 0 &&
        restore_entries.size() <= kMaxRepresentativeBytes / ibz_bytes;
    std::vector<ComplexMatrix> dmat_ibz_list(cache_ibz ? restore_entries.size() : 0);
    if (cache_ibz)
    {
        parallel_for_checked(restore_entries.size(), [&](const std::size_t ientry)
        {
            dmat_ibz_list[ientry] = mf.get_dmat_cplx(
                ispin, ispinor_bra, ispinor_ket, restore_entries[ientry].ik_mf);
        });
    }

    std::vector<FlatSymmetryKStarMember> flat_members;
    for (std::size_t ientry = 0; ientry != restore_entries.size(); ++ientry)
    {
        const auto& entry = restore_entries[ientry];
        const auto& star = *entry.star;
        for (std::size_t imember = 0; imember != star.members.size(); ++imember)
        {
            const auto& member = star.members[imember];
            flat_members.push_back({
                ientry, imember, entry.star_factor,
                get_symmetry_kstar_member_kfrac_target(member, member_kfrac_targets, ientry, imember)
            });
        }
    }

    batched_k_to_r_zgemm(
        unique_Rs.size(), flat_members.size(), nao2, std::complex<double>{1.0, 0.0},
        [&](const std::size_t im, std::complex<double>* dst)
        {
            const auto& fm = flat_members[im];
            const auto& entry = restore_entries[fm.ientry];
            const auto& member = entry.star->members[fm.imember];
            ComplexMatrix local_ibz;
            const ComplexMatrix* ibz = nullptr;
            if (cache_ibz) ibz = &dmat_ibz_list[fm.ientry];
            else
            {
                local_ibz = mf.get_dmat_cplx(ispin, ispinor_bra, ispinor_ket, entry.ik_mf);
                ibz = &local_ibz;
            }
            const auto dmat_member = librpa_int::rotate_symmetry_kspace_matrix(
                ctx, wfc_layouts, member, *ibz, atom_nw, entry.k_source,
                member.time_reversal, &fm.k_bz_target);
            std::copy_n(dmat_member.c, nao2, dst);
        },
        [&](const std::size_t ir, const std::size_t im)
        {
            const auto& fm = flat_members[im];
            const double angle = -(fm.k_bz_target * unique_Rs[ir]) * TWO_PI;
            return fm.star_factor * std::complex<double>(std::cos(angle), std::sin(angle));
        },
        [&](const std::size_t r0, const std::size_t rc, const std::complex<double>* tile)
        {
            for (std::size_t j = 0; j < rc; ++j)
            {
                ComplexMatrix mat(n_aos, n_aos, false);
                std::copy_n(tile + j * nao2, nao2, mat.c);
                dmat_R.emplace(unique_Rs[r0 + j], std::move(mat));
            }
        });
    return dmat_R;
}

ComplexMatrix get_symmetry_restored_dmat_cplx_R(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const MeanField& mf,
    const int ispin,
    const int ispinor_bra,
    const int ispinor_ket,
    const std::vector<Vector3_Order<double>>& kfrac_list,
    const Vector3_Order<int>& R,
    const std::map<atom_t, size_t>& atom_nw,
    const symmetry_kstar_member_kfrac_targets_t* member_kfrac_targets,
    const symmetry_kstar_representative_indices_t* representative_k_indices)
{
    auto res = get_symmetry_restored_dmat_cplx_Rs(
        ctx, wfc_layouts, mf, ispin, ispinor_bra, ispinor_ket, kfrac_list, {R}, atom_nw,
        member_kfrac_targets, representative_k_indices);
    return std::move(res.at(R));
}

std::map<Vector3_Order<int>, SpinorBlocks4<ComplexMatrix>> get_symmetry_restored_dmat_cplx_Rs_spinor(
    const SymmetryContext& ctx, const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const MeanField& mf, const int ispin, const std::vector<Vector3_Order<double>>& kfrac_list,
    const std::vector<Vector3_Order<int>>& Rs, const std::map<atom_t, size_t>& atom_nw,
    const symmetry_kstar_member_kfrac_targets_t* member_kfrac_targets,
    const symmetry_kstar_representative_indices_t* representative_k_indices)
{
    if (mf.get_n_spinor() != 2)
    {
        throw LIBRPA_RUNTIME_ERROR("spinor k-star density-matrix restore requires n_spinor == 2");
    }
    const auto restore_entries = build_symmetry_kstar_restore_entries(
        ctx, wfc_layouts, mf, kfrac_list, atom_nw, representative_k_indices);
    validate_symmetry_kstar_member_kfrac_targets(restore_entries, member_kfrac_targets);

    std::map<Vector3_Order<int>, SpinorBlocks4<ComplexMatrix>> dmat_R;
    const auto unique_Rs = deduplicate_cells_preserving_order(Rs);
    if (unique_Rs.empty()) return dmat_R;

    const int n_aos = mf.get_n_aos();
    const std::size_t nao2 = static_cast<std::size_t>(n_aos) * static_cast<std::size_t>(n_aos);
    const std::size_t elem4 = 4 * nao2;
    const bool apply_gauge = (member_kfrac_targets != nullptr && !member_kfrac_targets->empty());

    constexpr std::size_t kMaxRepresentativeBytes = 64ULL * 1024ULL * 1024ULL;
    const std::size_t ibz_bytes = elem4 * sizeof(std::complex<double>);
    const bool cache_ibz = ibz_bytes > 0 &&
        restore_entries.size() <= kMaxRepresentativeBytes / ibz_bytes;
    std::vector<SpinorBlocks4<ComplexMatrix>> dmat_ibz_list(
        cache_ibz ? restore_entries.size() : 0);
    const auto make_ibz = [&](const int ik_mf)
    {
        return SpinorBlocks4<ComplexMatrix>{
            mf.get_dmat_cplx(ispin, 0, 0, ik_mf),
            mf.get_dmat_cplx(ispin, 0, 1, ik_mf),
            mf.get_dmat_cplx(ispin, 1, 0, ik_mf),
            mf.get_dmat_cplx(ispin, 1, 1, ik_mf),
        };
    };
    if (cache_ibz)
    {
        parallel_for_checked(restore_entries.size(), [&](const std::size_t ientry)
        {
            dmat_ibz_list[ientry] = make_ibz(restore_entries[ientry].ik_mf);
        });
    }

    std::vector<FlatSymmetryKStarMember> flat_members;
    for (std::size_t ientry = 0; ientry != restore_entries.size(); ++ientry)
    {
        const auto& entry = restore_entries[ientry];
        const auto& star = *entry.star;
        for (std::size_t imember = 0; imember != star.members.size(); ++imember)
        {
            const auto& member = star.members[imember];
            flat_members.push_back({
                ientry, imember, entry.star_factor,
                get_symmetry_kstar_member_kfrac_target(member, member_kfrac_targets, ientry, imember)
            });
        }
    }

    batched_k_to_r_zgemm(
        unique_Rs.size(), flat_members.size(), elem4, std::complex<double>{1.0, 0.0},
        [&](const std::size_t im, std::complex<double>* dst)
        {
            const auto& fm = flat_members[im];
            const auto& entry = restore_entries[fm.ientry];
            const auto& member = entry.star->members[fm.imember];
            const auto& op = resolve_symmetry_kstar_member_spin_operation(ctx, member);
            const ComplexMatrix transform = build_symmetry_kspace_operator_transform_matrix(
                ctx, wfc_layouts, member, atom_nw, entry.k_source, false, nullptr);
            const ComplexMatrix transform_dag = transpose(transform, true);
            const auto orbit =
                [&transform, &transform_dag](std::size_t spatial_id, const ComplexMatrix& block)
            {
                (void)spatial_id;
                return transform * block * transform_dag;
            };
            SpinorBlocks4<ComplexMatrix> local_ibz;
            const SpinorBlocks4<ComplexMatrix>* ibz = nullptr;
            if (cache_ibz) ibz = &dmat_ibz_list[fm.ientry];
            else
            {
                local_ibz = make_ibz(entry.ik_mf);
                ibz = &local_ibz;
            }
            auto dmat_member = transform_spinor_bilinear(
                op, *ibz, orbit, BilinearConvention::SourceToTarget_DXDdag);
            if (apply_gauge)
            {
                const auto phases = build_symmetry_kstar_member_target_gauge_phases(
                    ctx, member, atom_nw.size(), &fm.k_bz_target);
                apply_spinor_member_gauge_phases(dmat_member, atom_nw, phases);
            }
            std::copy_n(dmat_member.b00.c, nao2, dst);
            std::copy_n(dmat_member.b01.c, nao2, dst + nao2);
            std::copy_n(dmat_member.b10.c, nao2, dst + 2 * nao2);
            std::copy_n(dmat_member.b11.c, nao2, dst + 3 * nao2);
        },
        [&](const std::size_t ir, const std::size_t im)
        {
            const auto& fm = flat_members[im];
            const double angle = -(fm.k_bz_target * unique_Rs[ir]) * TWO_PI;
            return fm.star_factor * std::complex<double>(std::cos(angle), std::sin(angle));
        },
        [&](const std::size_t r0, const std::size_t rc, const std::complex<double>* tile)
        {
            for (std::size_t j = 0; j < rc; ++j)
            {
                const auto* src = tile + j * elem4;
                SpinorBlocks4<ComplexMatrix> blk{
                    ComplexMatrix(n_aos, n_aos, false), ComplexMatrix(n_aos, n_aos, false),
                    ComplexMatrix(n_aos, n_aos, false), ComplexMatrix(n_aos, n_aos, false)};
                std::copy_n(src, nao2, blk.b00.c);
                std::copy_n(src + nao2, nao2, blk.b01.c);
                std::copy_n(src + 2 * nao2, nao2, blk.b10.c);
                std::copy_n(src + 3 * nao2, nao2, blk.b11.c);
                dmat_R.emplace(unique_Rs[r0 + j], std::move(blk));
            }
        });
    return dmat_R;
}

SpinorBlocks4<ComplexMatrix> get_symmetry_restored_dmat_cplx_R_spinor(
    const SymmetryContext& ctx, const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const MeanField& mf, const int ispin, const std::vector<Vector3_Order<double>>& kfrac_list,
    const Vector3_Order<int>& R, const std::map<atom_t, size_t>& atom_nw,
    const symmetry_kstar_member_kfrac_targets_t* member_kfrac_targets,
    const symmetry_kstar_representative_indices_t* representative_k_indices)
{
    auto res = get_symmetry_restored_dmat_cplx_Rs_spinor(
        ctx, wfc_layouts, mf, ispin, kfrac_list, {R}, atom_nw,
        member_kfrac_targets, representative_k_indices);
    return std::move(res.at(R));
}

std::map<double, std::map<Vector3_Order<int>, ComplexMatrix>>
get_symmetry_restored_gf_cplx_imagtimes_Rs(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const MeanField& mf,
    const int ispin,
    const int ispinor_bra,
    const int ispinor_ket,
    const std::vector<Vector3_Order<double>>& kfrac_list,
    const std::vector<double>& imagtimes,
    const std::vector<Vector3_Order<int>>& Rs,
    const std::map<atom_t, size_t>& atom_nw,
    const std::vector<bool> &band_mask,
    const symmetry_kstar_member_kfrac_targets_t* member_kfrac_targets,
    const symmetry_kstar_representative_indices_t* representative_k_indices)
{
    validate_kstar_band_cutoff_closure(ctx, mf, band_mask);
    const auto restore_entries = build_symmetry_kstar_restore_entries(
        ctx, wfc_layouts, mf, kfrac_list, atom_nw, representative_k_indices);
    validate_symmetry_kstar_member_kfrac_targets(restore_entries, member_kfrac_targets);

    std::map<double, std::map<Vector3_Order<int>, ComplexMatrix>> gf_tau_R;
    for (const auto tau : imagtimes)
    {
        gf_tau_R[tau] = {};
    }
    const auto unique_Rs = deduplicate_cells_preserving_order(Rs);
    if (unique_Rs.empty() || imagtimes.empty())
    {
        return gf_tau_R;
    }

    const int n_aos = mf.get_n_aos();
    const int n_bands = mf.get_n_bands();
    const double scale_spin = 0.5 * mf.get_n_spins() * mf.get_n_spinor();
    const std::size_t nao2 = static_cast<std::size_t>(n_aos) * static_cast<std::size_t>(n_aos);

    std::vector<FlatSymmetryKStarMember> flat_members;
    for (std::size_t ientry = 0; ientry != restore_entries.size(); ++ientry)
    {
        const auto& entry = restore_entries[ientry];
        const auto& star = *entry.star;
        for (std::size_t imember = 0; imember != star.members.size(); ++imember)
        {
            const auto& member = star.members[imember];
            flat_members.push_back({
                ientry, imember, entry.star_factor,
                get_symmetry_kstar_member_kfrac_target(member, member_kfrac_targets, ientry, imember)
            });
        }
    }

    const std::size_t n_r = unique_Rs.size();
    const std::size_t n_m = flat_members.size();
    // Phases are evaluated inside the tiled workspace of
    // batched_k_to_r_zgemm; an unbounded n_r*n_m table would dominate memory
    // on a complete mesh and would only be copied again into phase_chunk.

    constexpr std::size_t kMaxRepresentativeBytes = 64ULL * 1024ULL * 1024ULL;
    const std::size_t ibz_bytes = nao2 * sizeof(std::complex<double>);
    const bool cache_ibz = ibz_bytes > 0 &&
        restore_entries.size() <= kMaxRepresentativeBytes / ibz_bytes;
    std::vector<ComplexMatrix> gf_ibz_list(cache_ibz ? restore_entries.size() : 0);

    // Validate predictable failures before entering the parallel regions:
    // the builder throws when a representative lacks a wavefunction channel.
    for (const auto& entry : restore_entries)
    {
        if (mf.find_wfc(ispin, ispinor_bra, entry.ik_mf) == nullptr ||
            mf.find_wfc(ispin, ispinor_ket, entry.ik_mf) == nullptr)
            throw LIBRPA_RUNTIME_ERROR(
                "symmetry restore representative lacks a wavefunction channel");
    }
    const auto make_ibz = [&](const std::size_t ientry, const double tau)
    {
        const auto& entry = restore_entries[ientry];
        std::vector<double> prefactors(static_cast<std::size_t>(n_bands), 0.0);
        for (int ib = 0; ib != n_bands; ++ib)
        {
            const double occ_weight = mf.get_weight()[ispin](entry.ik_mf, ib) * scale_spin;
            prefactors[static_cast<std::size_t>(ib)] =
                gf_imagtime_weight(tau, occ_weight, entry.kpoint_weight);
        }
        return build_gf_cplx_imagtime_with_prefactor(
            mf, ispin, ispinor_bra, ispinor_ket, entry.ik_mf, tau, prefactors, band_mask,
            entry.kpoint_weight);
    };

    for (const auto tau : imagtimes)
    {
        if (cache_ibz)
        {
            parallel_for_checked(restore_entries.size(), [&](const std::size_t ientry)
            {
                gf_ibz_list[ientry] = make_ibz(ientry, tau);
            });
        }

        batched_k_to_r_zgemm(
            n_r, n_m, nao2, std::complex<double>{1.0, 0.0},
            [&](const std::size_t im, std::complex<double>* dst)
            {
                const auto& fm = flat_members[im];
                const auto& entry = restore_entries[fm.ientry];
                const auto& member = entry.star->members[fm.imember];
                ComplexMatrix local_ibz;
                const ComplexMatrix* ibz = nullptr;
                if (cache_ibz) ibz = &gf_ibz_list[fm.ientry];
                else
                {
                    local_ibz = make_ibz(fm.ientry, tau);
                    ibz = &local_ibz;
                }
                const auto gf_member = librpa_int::rotate_symmetry_kspace_matrix(
                    ctx, wfc_layouts, member, *ibz, atom_nw, entry.k_source,
                    member.time_reversal, &fm.k_bz_target);
                std::copy_n(gf_member.c, nao2, dst);
            },
            [&](const std::size_t ir, const std::size_t im)
            {
                const auto& fm = flat_members[im];
                const double angle = -(fm.k_bz_target * unique_Rs[ir]) * TWO_PI;
                return fm.star_factor * std::complex<double>(std::cos(angle), std::sin(angle));
            },
            [&](const std::size_t r0, const std::size_t rc, const std::complex<double>* tile)
            {
                auto& tau_map = gf_tau_R[tau];
                for (std::size_t j = 0; j < rc; ++j)
                {
                    ComplexMatrix mat(n_aos, n_aos, false);
                    std::copy_n(tile + j * nao2, nao2, mat.c);
                    tau_map.emplace(unique_Rs[r0 + j], std::move(mat));
                }
            });
    }

    return gf_tau_R;
}

std::map<double, std::map<Vector3_Order<int>, SpinorBlocks4<ComplexMatrix>>>
get_symmetry_restored_gf_cplx_imagtimes_Rs_spinor(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const MeanField& mf,
    const int ispin,
    const std::vector<Vector3_Order<double>>& kfrac_list,
    const std::vector<double>& imagtimes,
    const std::vector<Vector3_Order<int>>& Rs,
    const std::map<atom_t, size_t>& atom_nw,
    const std::vector<bool>& band_mask,
    const symmetry_kstar_member_kfrac_targets_t* member_kfrac_targets,
    const symmetry_kstar_representative_indices_t* representative_k_indices)
{
    if (mf.get_n_spinor() != 2)
    {
        throw LIBRPA_RUNTIME_ERROR(
            "spinor k-star Green's-function restore requires n_spinor == 2");
    }
    validate_kstar_band_cutoff_closure(ctx, mf, band_mask);
    const auto restore_entries = build_symmetry_kstar_restore_entries(
        ctx, wfc_layouts, mf, kfrac_list, atom_nw, representative_k_indices);
    validate_symmetry_kstar_member_kfrac_targets(restore_entries, member_kfrac_targets);

    std::map<double, std::map<Vector3_Order<int>, SpinorBlocks4<ComplexMatrix>>> gf_tau_R;
    for (const auto tau : imagtimes)
    {
        gf_tau_R[tau] = {};
    }
    const auto unique_Rs = deduplicate_cells_preserving_order(Rs);
    if (unique_Rs.empty() || imagtimes.empty())
    {
        return gf_tau_R;
    }

    const int n_aos = mf.get_n_aos();
    const int n_bands = mf.get_n_bands();
    const double scale_spin = 0.5 * mf.get_n_spins() * mf.get_n_spinor();
    const std::size_t nao2 = static_cast<std::size_t>(n_aos) * static_cast<std::size_t>(n_aos);
    const std::size_t elem4 = 4 * nao2;
    const bool apply_gauge = (member_kfrac_targets != nullptr && !member_kfrac_targets->empty());

    std::vector<FlatSymmetryKStarMember> flat_members;
    for (std::size_t ientry = 0; ientry != restore_entries.size(); ++ientry)
    {
        const auto& entry = restore_entries[ientry];
        const auto& star = *entry.star;
        for (std::size_t imember = 0; imember != star.members.size(); ++imember)
        {
            const auto& member = star.members[imember];
            flat_members.push_back({
                ientry, imember, entry.star_factor,
                get_symmetry_kstar_member_kfrac_target(member, member_kfrac_targets, ientry, imember)
            });
        }
    }

    const std::size_t n_r = unique_Rs.size();
    const std::size_t n_m = flat_members.size();
    // Phases are evaluated inside the tiled workspace of
    // batched_k_to_r_zgemm; an unbounded n_r*n_m table would dominate memory
    // on a complete mesh and would only be copied again into phase_chunk.

    // Precompute tau-independent orbital transforms and gauge phases once per star member
    // when multiple imaginary times are requested and total cache fits within 64 MiB.
    struct SpinorMemberCache
    {
        ComplexMatrix transform;
        ComplexMatrix transform_dag;
        std::vector<std::complex<double>> gauge_phases;
    };
    constexpr std::size_t kSpinorTransformCacheBytes = 64ULL * 1024ULL * 1024ULL;
    const bool cache_transforms =
        imagtimes.size() > 1 && nao2 > 0 &&
        n_m <= kSpinorTransformCacheBytes / (2 * nao2 * sizeof(std::complex<double>));
    std::vector<SpinorMemberCache> member_cache(cache_transforms ? n_m : 0);
    if (cache_transforms)
    {
        parallel_for_checked(n_m, [&](const std::size_t im)
        {
            const auto& fm = flat_members[im];
            const auto& entry = restore_entries[fm.ientry];
            const auto& member = entry.star->members[fm.imember];
            auto& slot = member_cache[im];
            slot.transform = build_symmetry_kspace_operator_transform_matrix(
                ctx, wfc_layouts, member, atom_nw, entry.k_source, false, nullptr);
            slot.transform_dag = transpose(slot.transform, true);
            if (apply_gauge)
            {
                slot.gauge_phases = build_symmetry_kstar_member_target_gauge_phases(
                    ctx, member, atom_nw.size(), &fm.k_bz_target);
            }
        });
    }

    constexpr std::size_t kMaxRepresentativeBytes = 64ULL * 1024ULL * 1024ULL;
    const std::size_t ibz_bytes = elem4 * sizeof(std::complex<double>);
    const bool cache_ibz = ibz_bytes > 0 &&
        restore_entries.size() <= kMaxRepresentativeBytes / ibz_bytes;
    std::vector<SpinorBlocks4<ComplexMatrix>> gf_ibz_list(
        cache_ibz ? restore_entries.size() : 0);

    // The zero-fill builder deliberately tolerates missing spinor channels,
    // so there is no predictable failure to validate before the parallel
    // regions here; worker exceptions are captured by parallel_for_checked.
    const auto make_ibz = [&](const std::size_t ientry, const double tau)
    {
        const auto& entry = restore_entries[ientry];
        std::vector<double> prefactors(static_cast<std::size_t>(n_bands), 0.0);
        for (int ib = 0; ib != n_bands; ++ib)
        {
            const double occ_weight = mf.get_weight()[ispin](entry.ik_mf, ib) * scale_spin;
            prefactors[static_cast<std::size_t>(ib)] =
                gf_imagtime_weight(tau, occ_weight, entry.kpoint_weight);
        }
        return SpinorBlocks4<ComplexMatrix>{
            build_gf_cplx_imagtime_with_prefactor_zero_fill(
                mf, ispin, 0, 0, entry.ik_mf, tau, prefactors, band_mask, entry.kpoint_weight),
            build_gf_cplx_imagtime_with_prefactor_zero_fill(
                mf, ispin, 0, 1, entry.ik_mf, tau, prefactors, band_mask, entry.kpoint_weight),
            build_gf_cplx_imagtime_with_prefactor_zero_fill(
                mf, ispin, 1, 0, entry.ik_mf, tau, prefactors, band_mask, entry.kpoint_weight),
            build_gf_cplx_imagtime_with_prefactor_zero_fill(
                mf, ispin, 1, 1, entry.ik_mf, tau, prefactors, band_mask, entry.kpoint_weight),
        };
    };

    for (const auto tau : imagtimes)
    {
        if (cache_ibz)
        {
            parallel_for_checked(restore_entries.size(), [&](const std::size_t ientry)
            {
                gf_ibz_list[ientry] = make_ibz(ientry, tau);
            });
        }

        batched_k_to_r_zgemm(
            n_r, n_m, elem4, std::complex<double>{1.0, 0.0},
            [&](const std::size_t im, std::complex<double>* dst)
            {
                const auto& fm = flat_members[im];
                const auto& entry = restore_entries[fm.ientry];
                const auto& member = entry.star->members[fm.imember];
                const auto& op = resolve_symmetry_kstar_member_spin_operation(ctx, member);
                ComplexMatrix local_transform;
                ComplexMatrix local_transform_dag;
                const ComplexMatrix* transform_ptr = nullptr;
                const ComplexMatrix* transform_dag_ptr = nullptr;
                if (cache_transforms)
                {
                    transform_ptr = &member_cache[im].transform;
                    transform_dag_ptr = &member_cache[im].transform_dag;
                }
                else
                {
                    local_transform = build_symmetry_kspace_operator_transform_matrix(
                        ctx, wfc_layouts, member, atom_nw, entry.k_source, false, nullptr);
                    local_transform_dag = transpose(local_transform, true);
                    transform_ptr = &local_transform;
                    transform_dag_ptr = &local_transform_dag;
                }
                const auto orbit = [transform_ptr, transform_dag_ptr](std::size_t spatial_id,
                                                                      const ComplexMatrix& block) {
                    (void)spatial_id;
                    return (*transform_ptr) * block * (*transform_dag_ptr);
                };
                SpinorBlocks4<ComplexMatrix> local_ibz;
                const SpinorBlocks4<ComplexMatrix>* ibz = nullptr;
                if (cache_ibz) ibz = &gf_ibz_list[fm.ientry];
                else
                {
                    local_ibz = make_ibz(fm.ientry, tau);
                    ibz = &local_ibz;
                }
                auto gf_member = transform_spinor_bilinear(
                    op, *ibz, orbit, BilinearConvention::SourceToTarget_DXDdag);
                if (apply_gauge)
                {
                    if (cache_transforms)
                    {
                        apply_spinor_member_gauge_phases(
                            gf_member, atom_nw, member_cache[im].gauge_phases);
                    }
                    else
                    {
                        const auto phases = build_symmetry_kstar_member_target_gauge_phases(
                            ctx, member, atom_nw.size(), &fm.k_bz_target);
                        apply_spinor_member_gauge_phases(gf_member, atom_nw, phases);
                    }
                }
                std::copy_n(gf_member.b00.c, nao2, dst);
                std::copy_n(gf_member.b01.c, nao2, dst + nao2);
                std::copy_n(gf_member.b10.c, nao2, dst + 2 * nao2);
                std::copy_n(gf_member.b11.c, nao2, dst + 3 * nao2);
            },
            [&](const std::size_t ir, const std::size_t im)
            {
                const auto& fm = flat_members[im];
                const double angle = -(fm.k_bz_target * unique_Rs[ir]) * TWO_PI;
                return fm.star_factor * std::complex<double>(std::cos(angle), std::sin(angle));
            },
            [&](const std::size_t r0, const std::size_t rc, const std::complex<double>* tile)
            {
                auto& tau_map = gf_tau_R[tau];
                for (std::size_t j = 0; j < rc; ++j)
                {
                    const auto* src = tile + j * elem4;
                    SpinorBlocks4<ComplexMatrix> blk{
                        ComplexMatrix(n_aos, n_aos, false), ComplexMatrix(n_aos, n_aos, false),
                        ComplexMatrix(n_aos, n_aos, false), ComplexMatrix(n_aos, n_aos, false)};
                    std::copy_n(src, nao2, blk.b00.c);
                    std::copy_n(src + nao2, nao2, blk.b01.c);
                    std::copy_n(src + 2 * nao2, nao2, blk.b10.c);
                    std::copy_n(src + 3 * nao2, nao2, blk.b11.c);
                    tau_map.emplace(unique_Rs[r0 + j], std::move(blk));
                }
            });
    }

    return gf_tau_R;
}

std::map<double, std::map<Vector3_Order<int>, ComplexMatrix>>
extract_spinor_gf_block(
    std::map<double, std::map<Vector3_Order<int>, SpinorBlocks4<ComplexMatrix>>>&& gf_spinor,
    const int ispinor_bra, const int ispinor_ket)
{
    if (ispinor_bra < 0 || ispinor_bra > 1 || ispinor_ket < 0 || ispinor_ket > 1)
    {
        throw LIBRPA_RUNTIME_ERROR("spinor Green's-function block index out of range");
    }
    std::map<double, std::map<Vector3_Order<int>, ComplexMatrix>> gf_block;
    for (auto& tau_entry : gf_spinor)
    {
        auto& gf_R = gf_block[tau_entry.first];
        for (auto& R_entry : tau_entry.second)
        {
            auto& blocks = R_entry.second;
            if (ispinor_bra == 0 && ispinor_ket == 0) gf_R[R_entry.first] = std::move(blocks.b00);
            else if (ispinor_bra == 0 && ispinor_ket == 1) gf_R[R_entry.first] = std::move(blocks.b01);
            else if (ispinor_bra == 1 && ispinor_ket == 0) gf_R[R_entry.first] = std::move(blocks.b10);
            else gf_R[R_entry.first] = std::move(blocks.b11);
        }
    }
    return gf_block;
}

void MeanField::resize(int ns, int nk, int nb, int nao, int nspinor, int st_ib, int nb_local, int st_iao, int nao_local)
{
    if (ns == 0 || nk == 0 || nb == 0 || nao == 0)
        throw LIBRPA_RUNTIME_ERROR("encounter zero dimension");
    if (n_spins != 0)
    {
        eskb.clear();
        wg.clear();
        wg_unweighted.clear();
        wfc.clear();
    }

    n_spins = ns;
    n_kpoints = nk;
    n_states = nb;
    n_aos = nao;
    i_ao_start = st_iao;
    n_aos_local = nao_local;
    i_state_start = st_ib;
    n_states_local = nb_local;
    n_spinor = nspinor;

    eskb.resize(n_spins);
    wg.resize(n_spins);
    wg_unweighted.resize(n_spins);
    wfc.clear();

    for (int is = 0; is < n_spins; is++)
    {
        eskb[is].create(n_kpoints, n_states);
        wg[is].create(n_kpoints, n_states);
        wg_unweighted[is].create(n_kpoints, n_states);
    }
}

std::vector<int> MeanField::get_iks_local() const
{
    std::vector<int> iks_local;
    auto it_spin = this->wfc.cbegin();  // assume same k-points in all spin channels
    if (it_spin != this->wfc.cend())
    {
        auto it_spinor = it_spin->second.cbegin();
        if (it_spinor != it_spin->second.cend())
        {
            for (const auto &[ik, _]: it_spinor->second)
            {
                iks_local.push_back(ik);
            }
        }
    }
    return iks_local;
}

MeanField::MeanField(int ns, int nk, int nb, int nao, int nspinor)
    : n_spins(ns),
      n_aos(nao),
      n_states(nb),
      n_kpoints(nk),
      n_spinor(nspinor),
      n_aos_local(nao),
      i_ao_start(0),
      n_states_local(nb),
      i_state_start(0),
      eskb(),
      wg(),
      wg_unweighted(),
      wfc(),
      efermi(0),
      fermi_dirac_reference()
{
    resize(ns, nk, nb, nao, nspinor, 0, nb, 0, nao);
}

MeanField::MeanField(int ns, int nk, int nb, int nao, int nspinor, int st_ib, int nb_local, int st_iao, int nao_local)
    : n_spins(ns),
      n_aos(nao),
      n_states(nb),
      n_kpoints(nk),
      n_spinor(nspinor),
      n_aos_local(nao_local),
      i_ao_start(st_iao),
      n_states_local(nb_local),
      i_state_start(st_ib),
      eskb(),
      wg(),
      wg_unweighted(),
      wfc(),
      efermi(0),
      fermi_dirac_reference()
{
    resize(ns, nk, nb, nao, nspinor, st_ib, nb_local, st_iao, nao_local);
}

void MeanField::set(int ns, int nk, int nb, int nao, int nspinor)
{
    if (n_spins != 0 || n_kpoints != 0 || n_states != 0 || n_aos != 0)
    {
        std::cout << n_spins << n_kpoints << n_states << n_aos << std::endl;
        throw LIBRPA_RUNTIME_ERROR("MeanField object already set");
    }
    resize(ns, nk, nb, nao, nspinor, 0, nb, 0, nao);
}

void MeanField::set(int ns, int nk, int nb, int nao, int nspinor, int st_ib, int nb_local, int st_iao, int nao_local)
{
    if (n_spins != 0 || n_kpoints != 0 || n_states != 0 || n_aos != 0)
    {
        std::cout << n_spins << n_kpoints << n_states << n_aos << std::endl;
        throw LIBRPA_RUNTIME_ERROR("MeanField object already set");
    }
    resize(ns, nk, nb, nao, nspinor, st_ib, nb_local, st_iao, nao_local);
}

void MeanField::set_fermi_dirac_reference(const FermiDiracReference& reference)
{
    if (!reference.enabled)
        throw std::invalid_argument("cannot set a disabled Fermi-Dirac reference");
    fermi_dirac_reference = reference;
}

void MeanField::clear_fermi_dirac_reference()
{
    fermi_dirac_reference = FermiDiracReference{};
}

void MeanField::apply_kpoint_weights(const std::vector<double>& kpoint_weights)
{
    if (kpoint_weights.size() != static_cast<std::size_t>(n_kpoints))
        throw std::invalid_argument("k-point weight count does not match mean-field occupations");
    for (int ik = 0; ik != n_kpoints; ++ik)
    {
        const double weight = kpoint_weights[static_cast<std::size_t>(ik)];
        if (!std::isfinite(weight) || weight < 0.0)
            throw std::invalid_argument("k-point weights must be finite and nonnegative");
        for (int ispin = 0; ispin != n_spins; ++ispin)
            for (int ib = 0; ib != n_states; ++ib)
                wg[ispin](ik, ib) = wg_unweighted[ispin](ik, ib) * weight;
    }
}

double MeanField::green_spectral_amplitude(const int ispin,
                                           const int ikpt,
                                           const int iband,
                                           const double tau,
                                           const double kpoint_weight) const
{
    if (ispin < 0 || ispin >= n_spins || ikpt < 0 || ikpt >= n_kpoints
        || iband < 0 || iband >= n_states)
        throw std::out_of_range("Green-function state index out of range");
    if (!std::isfinite(kpoint_weight) || kpoint_weight < 0.0)
        throw std::invalid_argument("Green-function k-point weight must be finite and nonnegative");

    const double energy = eskb[ispin](ikpt, iband);
    if (fermi_dirac_reference.enabled)
    {
        // master_ghj finite-temperature Fermi-Dirac reference. thermal_green_amplitude
        // returns the positive spectral amplitude (1-f) e^-xi*tau for tau > 0 and
        // f e^-xi*tau for tau < 0. Upstream #131 fixes the time-ordered convention
        // G^0(tau) = -<T_tau c(tau) c^dagger(0)>, i.e. a negative weight for
        // positive times and a positive weight for negative times, exactly the
        // branch sign of gf_imagtime_weight.
        const double branch_sign = tau > 0.0 ? -1.0 : 1.0;
        return branch_sign * kpoint_weight * thermal_green_amplitude(
            energy - fermi_dirac_reference.chemical_potential_ha,
            tau,
            fermi_dirac_reference.kbt_ha);
    }

    const double scale_spin = 0.5 * n_spins * n_spinor;
    const double occupied_weight = wg[ispin](ikpt, iband) * scale_spin;
    // std::min(0.0, NaN) returns zero and would hide a malformed eigenvalue.
    // Only clamp a genuinely positive exponent; nonfinite values propagate.
    const double raw_exponent = -tau * (energy - efermi);
    const double exponent = raw_exponent > 0.0 ? 0.0 : raw_exponent;
    return std::exp(exponent) * gf_imagtime_weight(tau, occupied_weight, kpoint_weight);
}

ComplexMatrix *MeanField::find_wfc(int ispin, int ispinor, int ikpt) noexcept
{
    auto it_sp = wfc.find(ispin);
    if (it_sp == wfc.cend()) return nullptr;
    auto it_spinor = it_sp->second.find(ispinor);
    if (it_spinor == it_sp->second.cend()) return nullptr;
    auto it_k = it_spinor->second.find(ikpt);
    if (it_k == it_spinor->second.cend()) return nullptr;
    return &it_k->second;
}

const ComplexMatrix *MeanField::find_wfc(int ispin, int ispinor, int ikpt) const noexcept
{
    auto it_sp = wfc.find(ispin);
    if (it_sp == wfc.cend()) return nullptr;
    auto it_spinor = it_sp->second.find(ispinor);
    if (it_spinor == it_sp->second.cend()) return nullptr;
    auto it_k = it_spinor->second.find(ikpt);
    if (it_k == it_spinor->second.cend()) return nullptr;
    return &it_k->second;
}

// MeanField::MeanField(const MeanField &mf)
// {
//     resize(mf.n_spins, mf.n_kpoints, mf.n_states, mf.n_aos,
//            mf.i_state_start, mf.n_states_local, mf.i_ao_start, mf.n_aos_local);
//     // FIXME: copy data, not tested
//     eskb = mf.eskb;
//     wg = mf.wg;
//     wfc = mf.wfc;
//     efermi = mf.efermi;
// }

double MeanField::get_E_min_max(double &emin, double &emax) const
{
    // double lb = eskb[0](0, 0);
    // double ub = eskb[0](0, n_states - 1);
    double lb = std::numeric_limits<double>::max();
    double ub = std::numeric_limits<double>::min();
    for (int is = 0; is != n_spins; is++)
        for (int ik = 0; ik != n_kpoints; ik++)
        {
            lb = (lb > eskb[is](ik, 0)) ? eskb[is](ik, 0) : lb;
            ub = (ub < eskb[is](ik, n_states-1)) ? eskb[is](ik, n_states-1) : ub;
        }
    double gap = get_band_gap();
    emax = ub - lb;
    emin = gap;
    return emin;
}

double MeanField::get_band_gap() const
{
    constexpr double occupation_tol = 1e-8;
    double homo = -1e6, lumo = 1e6;
    double gap = lumo - homo;
    for (int is = 0; is != n_spins; is++)
    {
        //print_matrix("mf.eskb: ",this->eskb[is]);
        for (int ik = 0; ik != n_kpoints; ik++)
        {
            int homo_level = -1;
            for (int n = 0; n != n_states; n++)
            {
                if (wg[is](ik, n) > occupation_tol)
                {
                    homo_level = n;
                }
            }
            //cout<<"|is ik: "<<is<<" "<<ik<<"  homo_level: "<<homo_level<<"   eskb0: "<<eskb[is](ik, homo_level)<<"  eskb1: "<<eskb[is](ik, homo_level + 1)<<endl;
            if(homo_level != -1)
                homo = eskb[is](ik, homo_level) > homo ? eskb[is](ik, homo_level) : homo;
            if (homo_level + 1 < n_states)
                lumo = eskb[is](ik, homo_level + 1) < lumo ?  eskb[is](ik, homo_level + 1) : lumo;
            
            //cout<<"   homo: "<<homo<<"  lumo: "<<lumo<<endl;
        }
    }
    gap = lumo - homo;
    return gap;
}

std::pair<int, int> MeanField::find_highest_occupied_state(const int ispin, const int ikpt,
                                                           const double occupation_tol) const
{
    if (ispin < 0 || ispin >= n_spins)
        throw LIBRPA_RUNTIME_ERROR("spin index out of range: " + std::to_string(ispin));
    if (ikpt >= n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point index out of range: " + std::to_string(ikpt));

    const int ik_begin = ikpt >= 0 ? ikpt : 0;
    const int ik_end = ikpt >= 0 ? ikpt + 1 : n_kpoints;
    const double weight_tol = occupation_tol / n_kpoints;
    int ik_occ = -1;
    int state_occ = -1;
    double e_occ = -std::numeric_limits<double>::infinity();

    for (int ik = ik_begin; ik != ik_end; ++ik)
    {
        for (int i_state = 0; i_state != n_states; ++i_state)
        {
            if (wg[ispin](ik, i_state) <= weight_tol) continue;
            const double e_state = eskb[ispin](ik, i_state);
            if (ik_occ < 0 || e_state > e_occ)
            {
                ik_occ = ik;
                state_occ = i_state;
                e_occ = e_state;
            }
        }
    }

    return {ik_occ, state_occ};
}

int MeanField::get_max_state_below_energy(double energy) const
{
    int i_state_bound = -1;
    for (int i_state = 0; i_state != n_states; ++i_state)
    {
        bool all_below = true;
        for (int is = 0; is != n_spins && all_below; ++is)
        {
            for (int ik = 0; ik != n_kpoints; ++ik)
            {
                if (eskb[is](ik, i_state) >= energy)
                {
                    all_below = false;
                    break;
                }
            }
        }
        if (!all_below) break;
        i_state_bound = i_state;
    }
    return i_state_bound;
}

int MeanField::get_min_state_above_energy(double energy) const
{
    int i_state_bound = n_states;
    for (int i_state = n_states - 1; i_state >= 0; --i_state)
    {
        bool all_above = true;
        for (int is = 0; is != n_spins && all_above; ++is)
        {
            for (int ik = 0; ik != n_kpoints; ++ik)
            {
                if (eskb[is](ik, i_state) <= energy)
                {
                    all_above = false;
                    break;
                }
            }
        }
        if (!all_above) break;
        i_state_bound = i_state;
    }
    return i_state_bound;
}

// get_dmat_cplx can be used for both serial and k-porallel version
ComplexMatrix MeanField::get_dmat_cplx(int ispin, int ispinor_bra, int ispinor_ket, int ikpt) const
{
    assert(ispin < this->n_spins);
    assert(ikpt < this->n_kpoints);

    ComplexMatrix dmat_cplx(n_aos, n_aos);
    dmat_cplx.zero_out();

    const auto wfc_bra = find_wfc(ispin, ispinor_bra, ikpt);
    const auto wfc_ket = find_wfc(ispin, ispinor_ket, ikpt);

    if (wfc_bra == nullptr || wfc_ket == nullptr) return dmat_cplx;

    auto scaled_wfc_conj = conj(*wfc_ket);
    const double occ_thres = 1e-4 / n_kpoints;
    int nocc;
    for (nocc = 0; nocc != this->n_states; nocc++)
    {
        // Renormalize to single spin channel. Need to adpat SOC case (n_spins = 1 but remove 0.5)
        const auto weight = this->wg[ispin](ikpt, nocc) * 0.5 * n_spins * n_spinor;
        if (weight < occ_thres) break;
        LapackConnector::scal(this->n_aos, weight, scaled_wfc_conj.c + n_aos * nocc, 1);
    }
    LapackConnector::gemm('T', 'N', n_aos, n_aos, nocc, 1.0,
                          wfc_bra->c, n_aos, scaled_wfc_conj.c, n_aos,
                          0.0, dmat_cplx.c, n_aos);
    // auto dmat_cplx = transpose(wfc_sk, false) * scaled_wfc_conj;
    return dmat_cplx;
}

ComplexMatrix MeanField::get_dmat_cplx_R(int ispin, int ispinor_bra, int ispinor_ket,
                                         const std::vector<Vector3_Order<double>> &kfrac_list,
                                         const Vector3_Order<int> &R) const
{
    ComplexMatrix dmat_cplx(this->n_aos, this->n_aos);
    for (int ik = 0; ik != this->n_kpoints; ik++)
    {
        auto ang = - (kfrac_list[ik] * R) * TWO_PI;
        complex<double> kphase = complex<double>(cos(ang), sin(ang));
        // global::ofs_myid << "R " << R << " ik " << ik << " kfrac " << kfrac_list[ik] << " phase " << kphase << std::endl;
        dmat_cplx += kphase * this->get_dmat_cplx(ispin, ispinor_bra, ispinor_ket, ik);
    }
    return dmat_cplx;
}

// Occupations already include the k weight. Reuse the output matrices as
// input storage only when every k block fits without aliasing another block.
template <class Build>
static std::map<Vector3_Order<int>, ComplexMatrix> transform_mean_field(
    int nk, const std::vector<Vector3_Order<double>> &ks,
    const std::vector<Vector3_Order<int>> &rs, Build build)
{
    std::map<Vector3_Order<int>, ComplexMatrix> result;
    if (rs.empty()) return result;
    for (const Vector3_Order<int> &r : rs) result.try_emplace(r);
    if (result.size() == ks.size() && ks.size() == static_cast<std::size_t>(nk) && nk > 1)
    {
        if (const std::optional<std::array<int, 3>> period = SpatialFFT::mesh_period(ks))
        {
            std::vector<Vector3_Order<int>> cells;
            std::vector<SpatialFFT::QSource> src;
            std::vector<cplxdb *> dst;
            int ik = 0;
            for (std::pair<const Vector3_Order<int>, ComplexMatrix> &entry : result)
            {
                const Vector3_Order<int> &r = entry.first;
                ComplexMatrix &block = entry.second;
                block = build(ik++);
                cells.push_back(r);
                src.push_back({block.c, false});
                dst.push_back(block.c);
            }
            global::profiler.start("meanfield_transform_fft");
            SpatialFFT fft(SpatialFFT::Kind::q_to_r, *period, Matrix3::IDENTITY, ks);
            fft.q_to_r(cells, src, dst, result.begin()->second.size, nk);
            global::profiler.stop("meanfield_transform_fft");
            return result;
        }
    }

    // Batched zgemm transform for local R subsets and nonuniform sampling.
    if (nk <= 0) return result;
    const std::size_t n_R = result.size();
    std::vector<ComplexMatrix *> out_ptrs;
    std::vector<Vector3_Order<int>> out_rs;
    out_ptrs.reserve(n_R);
    out_rs.reserve(n_R);
    for (auto &entry : result)
    {
        out_rs.push_back(entry.first);
        out_ptrs.push_back(&entry.second);
    }
    const ComplexMatrix first_block = build(0);
    const int nr = first_block.nr;
    const int nc = first_block.nc;
    const std::size_t n_elem = static_cast<std::size_t>(first_block.size);
    for (auto *p : out_ptrs) p->create(nr, nc);
    if (n_elem == 0) return result;

    constexpr std::size_t kMaxTileBytes = 32ULL << 20;
    const std::size_t k_tile_cap = std::max<std::size_t>(
        1, std::min<std::size_t>(static_cast<std::size_t>(nk),
                                 kMaxTileBytes / (n_elem * sizeof(cplxdb))));
    // The phase table must obey its own budget: k_tile_cap * n_R can otherwise
    // exceed the G_tile cap by orders of magnitude on a complete R mesh. The
    // output tile has a separate budget too: retaining every R in G_R would
    // keep a second full copy of the result matrices live. A completed R tile
    // is copied into the result before the next tile starts.
    const std::size_t phase_cap = std::max<std::size_t>(
        1, std::min<std::size_t>(n_R, kMaxTileBytes / (k_tile_cap * sizeof(cplxdb))));
    const std::size_t out_cap = std::max<std::size_t>(
        1, std::min<std::size_t>(n_R, (kMaxTileBytes / sizeof(cplxdb))
                                         / std::max<std::size_t>(1, n_elem)));
    const std::size_t r_tile_cap = std::min(phase_cap, out_cap);
    std::vector<cplxdb> G_tile(n_elem * k_tile_cap);
    std::vector<cplxdb> P_tile(k_tile_cap * r_tile_cap);
    std::vector<cplxdb> R_tile(n_elem * r_tile_cap);

    for (std::size_t r0 = 0; r0 < n_R; r0 += r_tile_cap)
    {
        const std::size_t rc = std::min(r_tile_cap, n_R - r0);
        std::fill(R_tile.begin(), R_tile.begin() + rc * n_elem, cplxdb(0.0, 0.0));
        for (int tile_k0 = 0; tile_k0 < nk; tile_k0 += static_cast<int>(k_tile_cap))
        {
            const std::size_t n_act =
                std::min(k_tile_cap, static_cast<std::size_t>(nk - tile_k0));
            if (tile_k0 == 0)
            {
                std::copy_n(first_block.c, n_elem, G_tile.data());
                for (std::size_t a = 1; a < n_act; ++a)
                {
                    const ComplexMatrix block = build(static_cast<int>(a));
                    std::copy_n(block.c, n_elem, G_tile.data() + a * n_elem);
                }
            }
            else
            {
                for (std::size_t a = 0; a < n_act; ++a)
                {
                    const ComplexMatrix block = build(tile_k0 + static_cast<int>(a));
                    std::copy_n(block.c, n_elem, G_tile.data() + a * n_elem);
                }
            }
            for (std::size_t j = 0; j < rc; ++j)
            {
                const auto &r = out_rs[r0 + j];
                auto *p_col = P_tile.data() + j * n_act;
                for (std::size_t a = 0; a != n_act; ++a)
                    p_col[a] = std::polar(
                        1.0, -TWO_PI * (ks[static_cast<std::size_t>(tile_k0) + a] * r));
            }
            LapackConnector::gemm_f('N', 'N', static_cast<int>(n_elem), static_cast<int>(rc),
                                    static_cast<int>(n_act), cplxdb(1.0, 0.0), G_tile.data(),
                                    static_cast<int>(n_elem), P_tile.data(),
                                    static_cast<int>(n_act), cplxdb(1.0, 0.0),
                                    R_tile.data(), static_cast<int>(n_elem));
        }
        for (std::size_t j = 0; j < rc; ++j)
            std::copy_n(R_tile.data() + j * n_elem, n_elem, out_ptrs[r0 + j]->c);
    }
    return result;
}

std::map<Vector3_Order<int>, ComplexMatrix> MeanField::get_dmat_cplx_Rs(
    int ispin, int ispinor_bra, int ispinor_ket,
    const std::vector<Vector3_Order<double>> &kfrac_list,
    const std::vector<Vector3_Order<int>> &Rs) const
{
    return transform_mean_field(n_kpoints, kfrac_list, Rs, [&](int ik) {
        return get_dmat_cplx(ispin, ispinor_bra, ispinor_ket, ik);
    });
}

ComplexMatrix MeanField::get_gf_cplx_imagtime(int ispin, int ispinor_bra, int ispinor_ket, int ikpt, double tau,
    const std::vector<bool> &band_mask) const
{
    if (!band_mask.empty() && band_mask.size() != static_cast<std::size_t>(n_states))
        throw LIBRPA_RUNTIME_ERROR("Green's-function band mask has inconsistent size");

    assert(ispin < this->n_spins);
    assert(ikpt < this->n_kpoints);

    // Upstream #131 puts the time-ordered branch sign in the band weight.
    // green_spectral_amplitude applies the same gf_imagtime_weight branch and
    // additionally supports the local finite-temperature Fermi-Dirac reference.
    const double kpoint_weight = 1.0 / n_kpoints;
    std::vector<double> scale(static_cast<std::size_t>(n_states));
    for (int ib = 0; ib < n_states; ib++)
    {
        scale[ib] = !band_mask.empty() && !band_mask[ib]
            ? 0.0
            : green_spectral_amplitude(ispin, ikpt, ib, tau, kpoint_weight);
    }
    const auto wfc_bra = find_wfc(ispin, ispinor_bra, ikpt);
    const auto wfc_ket = find_wfc(ispin, ispinor_ket, ikpt);

    if (wfc_bra == nullptr)
        throw LIBRPA_RUNTIME_ERROR("wfc of ispinor_bra not found");
    if (wfc_ket == nullptr)
        throw LIBRPA_RUNTIME_ERROR("wfc of ispinor_ket not found");

    auto scaled_wfc_conj = conj(*wfc_ket);
    for (int ib = 0; ib < n_states; ib++)
        LapackConnector::scal(n_aos, scale[ib], scaled_wfc_conj.c + n_aos * ib, 1);
    return transpose(*wfc_bra, false) * scaled_wfc_conj;
}

std::map<double, std::map<Vector3_Order<int>, ComplexMatrix>> MeanField::get_gf_cplx_imagtimes_Rs(
    int ispin, int ispinor_bra, int ispinor_ket, const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs, const std::vector<bool> &band_mask) const
{
    if (!band_mask.empty() && band_mask.size() != static_cast<std::size_t>(n_states))
        throw LIBRPA_RUNTIME_ERROR("Green's-function band mask has inconsistent size");

    std::map<double, std::map<Vector3_Order<int>, ComplexMatrix>> gf_tau_R;
    const bool use_tetra = tetrahedron_source_g_requested();
    if (!use_tetra)
    {
        for (const auto tau : imagtimes)
            gf_tau_R[tau] = transform_mean_field(n_kpoints, kfrac_list, Rs, [&](int ik) {
                return get_gf_cplx_imagtime(ispin, ispinor_bra, ispinor_ket, ik, tau, band_mask);
            });
        return gf_tau_R;
    }
    std::map<Vector3_Order<int>, std::vector<std::complex<double>>> tetra_weights;
    for (const auto& R : Rs)
        tetra_weights.emplace(R, build_tetrahedron_fourier_weights(kfrac_list, R));
    for (const auto &tau : imagtimes)
    {
        gf_tau_R[tau] = {};
        // cout << "tau " << tau << endl;
        // Empty local R, cycle after initialize the tau container
        if (Rs.size() == 0) continue;
        for (int ik = 0; ik != n_kpoints; ik++)
        {
            const auto wfc_ket = find_wfc(ispin, ispinor_ket, ik);
            if (wfc_ket == nullptr)
                throw LIBRPA_RUNTIME_ERROR("wfc of ispinor_ket not found");
            auto scaled_wfc_conj = conj(*wfc_ket);
            for (int ib = 0; ib != n_states; ib++)
            {
                const double scale_ib = !band_mask.empty() && !band_mask[ib]
                    ? 0.0
                    : green_spectral_amplitude(
                          ispin, ik, ib, tau, 1.0 / static_cast<double>(n_kpoints));
                LapackConnector::scal(n_aos, scale_ib, scaled_wfc_conj.c + n_aos * ib, 1);
            }
            const auto wfc_bra = find_wfc(ispin, ispinor_bra, ik);
            if (wfc_bra == nullptr)
                throw LIBRPA_RUNTIME_ERROR("wfc of ispinor_bra not found");
            const auto gf_k = transpose(*wfc_bra, false) * scaled_wfc_conj;
            for (const auto &R : Rs)
            {
                std::complex<double> phase;
                if (use_tetra)
                    phase = tetra_weights.at(R)[ik] * static_cast<double>(n_kpoints);
                else
                {
                    double ang = -kfrac_list[ik] * R * TWO_PI;
                    phase = std::complex<double>(cos(ang), sin(ang));
                }
                // The signed band weight already carries the tau branch sign.
                if (gf_tau_R.count(tau) == 0 || gf_tau_R.at(tau).count(R) == 0)
                {
                    gf_tau_R[tau][R].create(n_aos, n_aos);
                }
                gf_tau_R[tau][R] += gf_k * phase;
            }
        }
        // zmy debug, print
        // for (const auto &R: Rs)
        // {
        //     cout << "tau " << tau << " R " << R << endl;
        //     print_complex_matrix("", gf_tau_R[tau][R]);
        // }
    }
    return gf_tau_R;
}

std::map<double, std::map<Vector3_Order<int>, matrix>> MeanField::get_gf_real_imagtimes_Rs(
    int ispin, int ispinor_bra, int ispinor_ket,
    const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs, const std::vector<bool> &band_mask) const
{
    std::map<double, std::map<Vector3_Order<int>, matrix>> gf_tau_R;
    for (const auto &tau_gf_cplx_R :
         this->get_gf_cplx_imagtimes_Rs(ispin, ispinor_bra, ispinor_ket, kfrac_list, imagtimes, Rs, band_mask))
    {
        const auto &tau = tau_gf_cplx_R.first;
        gf_tau_R[tau] = {};
        for (const auto &R_gf_cplx: tau_gf_cplx_R.second)
        {
            const auto &R = R_gf_cplx.first;
            gf_tau_R[tau][R] = R_gf_cplx.second.real();
            // cout << "tau " << tau << " R " << R << endl;
            // print_matrix("", gf_tau_R[tau][R]);
        }
    }
    return gf_tau_R;
}

// void MeanField::allredue_wfc_isk()
// {
//     using librpa_int::global::mpi_comm_global_h;
// 
//     for(int is=0;is!=n_spins;is++)
//         for(int ik=0;ik!=n_kpoints;ik++)
//             {
//                 ComplexMatrix loc_wfc(n_states,n_aos);
//                 ComplexMatrix glo_wfc(n_states,n_aos);
//                 // if(mpi_comm_world_h.is_root())
//                 // {
//                 //     loc_wfc=wfc[is][ik];
//                 // }
//                 // mpi_comm_world_h.allreduce_ComplexMatrix(loc_wfc,glo_wfc);
//                 // if(!mpi_comm_world_h.is_root())
//                 // {
//                 //     wfc[is][ik]=glo_wfc;
//                 // }
//                 librpa_int::allreduce_ComplexMatrix(wfc[is][ik],glo_wfc,mpi_comm_global_h.comm);
//                 wfc[is][ik]=glo_wfc;
//             }
// }

}
