/*!
 * @file symmetry_context.cpp
 * @brief Utilities for generated symmetry data.
 */
#include "symmetry_context.h"
#include "symmetry_fft.h"
#include "../math/spatial_fft.h"

#include <algorithm>
#include <array>
#include <exception>
#include <omp.h>
#include <cmath>
#include <complex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "../io/stl_io_helper.h"
#include "../math/rsh.h"
#include "../utils/constants.h"
#include "../utils/error.h"
#include "qpoint_view.h"
#include "symmetry_spin_kernel.h"

namespace librpa_int
{

constexpr double kSymmetryCoordTol = 1e-5;
// Real-space atom mapping is reconstructed from fractional coordinates. The looser tolerance
// below remains as a fallback for text-derived coordinates and lattice-inversion noise.
constexpr double kSymmetryRSpaceAtomMapTol = 1e-4;

static std::vector<int> build_atom_offsets(const std::map<atom_t, size_t>& atom_nw)
{
    std::vector<int> offsets(atom_nw.size() + 1, 0);
    int running = 0;
    for (std::size_t atom = 0; atom < atom_nw.size(); ++atom)
    {
        const auto iter = atom_nw.find(atom);
        if (iter == atom_nw.end())
        {
            throw LIBRPA_RUNTIME_ERROR("Atomic orbital counts are not contiguous in atom_nw");
        }
        offsets[atom] = running;
        running += static_cast<int>(iter->second);
    }
    offsets.back() = running;
    return offsets;
}

static ComplexMatrix extract_atom_block(const ComplexMatrix& matrix,
                                        const atom_t atom_i,
                                        const atom_t atom_j,
                                        const std::map<atom_t, size_t>& atom_nw,
                                        const std::vector<int>& offsets)
{
    const int ni = static_cast<int>(atom_nw.at(atom_i));
    const int nj = static_cast<int>(atom_nw.at(atom_j));
    ComplexMatrix block(ni, nj);
    const int row0 = offsets[atom_i];
    const int col0 = offsets[atom_j];
    for (int i = 0; i < ni; ++i)
    {
        for (int j = 0; j < nj; ++j)
        {
            block(i, j) = matrix(row0 + i, col0 + j);
        }
    }
    return block;
}

static void set_atom_block(ComplexMatrix& matrix,
                           const atom_t atom_i,
                           const atom_t atom_j,
                           const ComplexMatrix& block,
                           const std::vector<int>& offsets)
{
    const int row0 = offsets[atom_i];
    const int col0 = offsets[atom_j];
    for (int i = 0; i < block.nr; ++i)
    {
        for (int j = 0; j < block.nc; ++j)
        {
            matrix(row0 + i, col0 + j) = block(i, j);
        }
    }
}

static std::vector<int> build_rspace_inverse_map(const SymmetryContext& ctx,
                                                 const bool require_affine_inverse)
{
    std::vector<int> inverse_map(ctx.rspace_operations.size(), -1);
    for (std::size_t isym = 0; isym < ctx.rspace_operations.size(); ++isym)
    {
        int inverse_rotation = -1;
        for (std::size_t jsym = 0; jsym < ctx.rspace_operations.size(); ++jsym)
        {
            const auto composed = compose_space_group_symmetry_operations(
                ctx.rspace_operations[isym], ctx.rspace_operations[jsym]);
            if (!composed.is_identity_rotation())
            {
                continue;
            }
            if (inverse_rotation < 0)
            {
                inverse_rotation = static_cast<int>(jsym);
            }
            if (nearly_integer_vector(composed.translation, kSymmetryCoordTol))
            {
                inverse_map[isym] = static_cast<int>(jsym);
                break;
            }
        }
        if (inverse_map[isym] < 0 && !require_affine_inverse)
        {
            inverse_map[isym] = inverse_rotation;
        }
        if (inverse_map[isym] < 0)
        {
            const char* error_message =
                "Failed to build inverse symmetry-operation map for symmetry";
            if (!require_affine_inverse)
            {
                error_message = "Failed to build inverse rotation map for symmetry";
            }
            throw LIBRPA_RUNTIME_ERROR(error_message);
        }
    }
    return inverse_map;
}

// Supercell coset operations do not necessarily close under composition, so the
// real-space operations may not form an affine group. Detect that case instead of
// assuming a full affine inverse exists for every operation.
static bool rspace_operations_form_affine_group(const SymmetryContext& ctx)
{
    if (ctx.rspace_operations.empty())
    {
        return false;
    }
    for (const auto& lhs : ctx.rspace_operations)
    {
        for (const auto& rhs : ctx.rspace_operations)
        {
            const auto composed = compose_space_group_symmetry_operations(lhs, rhs);
            const auto matching_operation = std::find_if(
                ctx.rspace_operations.begin(), ctx.rspace_operations.end(),
                [&composed](const SpaceGroupSymOp& candidate)
                {
                    return is_same_matrix(composed.rotation, candidate.rotation,
                                          kSymmetryCoordTol) &&
                           nearly_integer_vector(composed.translation - candidate.translation,
                                                 kSymmetryCoordTol);
                });
            if (matching_operation == ctx.rspace_operations.end())
            {
                return false;
            }
        }
    }
    return true;
}

static Vector3_Order<int> rotate_rspace_vector(
    const Vector3_Order<int>& R,
    const SpaceGroupAtomMapping<atom_t>& op_info,
    const SpaceGroupSymOp& op,
    const atom_t atom_from_i,
    const atom_t atom_from_j)
{
    const auto to_double = [](const Vector3_Order<int>& vec) {
        return Vector3_Order<double>(static_cast<double>(vec.x),
                                     static_cast<double>(vec.y),
                                     static_cast<double>(vec.z));
    };
    const Vector3_Order<double> R_double{static_cast<double>(R.x), static_cast<double>(R.y),
                                         static_cast<double>(R.z)};
    const Vector3_Order<double> rotated_cell = multiply_row_vector(R_double, op.rotation);
    const Vector3_Order<double> common_shift = to_double(op_info.return_lattice[atom_from_i]);
    const Vector3_Order<double> mapped_j_cell =
        to_double(op_info.return_lattice[atom_from_j]) + rotated_cell - common_shift;
    if (!nearly_integer_vector(mapped_j_cell, kSymmetryCoordTol))
    {
        throw LIBRPA_RUNTIME_ERROR("Real-space symmetry generated a non-integer lattice vector");
    }
    // Keep the raw rotated lattice vector returned by the ABACUS formula.
    // The caller is responsible for filtering against the explicit R list.
    return round_to_integer_vector(mapped_j_cell);
}

static Vector3_Order<int> canonicalize_bvk_rspace_vector(
    const Vector3_Order<int>& R,
    const Vector3_Order<int>& period)
{
    const auto centered_mod = [](const int value, const int cell_period) {
        if (cell_period <= 0)
        {
            return value;
        }
        const int upper = (cell_period - 1) / 2;
        int folded = value % cell_period;
        if (folded < 0)
        {
            folded += cell_period;
        }
        if (folded > upper)
        {
            folded -= cell_period;
        }
        return folded;
    };

    return {centered_mod(R.x, period.x),
            centered_mod(R.y, period.y),
            centered_mod(R.z, period.z)};
}

static symmetry_R_t to_symmetry_R(const Vector3_Order<int>& R)
{
    return {R.x, R.y, R.z};
}

static std::array<double, 3> coord_frac_array(const coord_t &coord)
{
    return {coord.x, coord.y, coord.z};
}

static Vector3_Order<double> coord_frac_vector(
    const std::map<atom_t, std::array<double, 3>> &coords,
    const atom_t atom)
{
    const auto iter = coords.find(atom);
    if (iter == coords.end())
    {
        throw LIBRPA_RUNTIME_ERROR("Symmetry is missing a fractional atom coordinate");
    }
    return {iter->second[0], iter->second[1], iter->second[2]};
}

static SpaceGroupSymOp normalize_rspace_operation(SpaceGroupSymOp operation,
                                                  const bool lattice_available,
                                                  const Matrix3& lattice_vectors)
{
    operation.to_row_convention();
    if (lattice_available
        && !preserves_lattice_metric(operation.rotation, lattice_vectors, 1e-6))
    {
        SpaceGroupSymOp converted = operation;
        converted.rotation =
            lattice_vectors * operation.rotation * lattice_vectors.Inverse();
        converted.translation = Vector3_Order<double>{
            operation.translation * lattice_vectors.Inverse()};
        if (preserves_lattice_metric(converted.rotation, lattice_vectors, 1e-6))
        {
            return converted;
        }
    }
    return operation;
}

struct KStarOperationInfo
{
    int spatial_isym = -1;
    bool time_reversal = false;
};

struct KStarOperations
{
    SpaceGroupSymOps operations;
    std::vector<KStarOperationInfo> info;
};

/*!
 * @brief Find or append the geometric action for a (spatial_isym, time_reversal) key.
 *
 * The canonical spin-operation id is the first index into
 * SymmetryContext::spin_operations whose (spatial_id, antiunitary) matches the
 * key; equivalent_operation_ids collects every spin operation sharing the key
 * (pure-spin duplicates included), so pure-spin operations never widen a star.
 * Actions are created in first-appearance order.
 */
static std::size_t find_or_register_kspace_action(SymmetryContext &ctx,
                                                  const int spatial_isym,
                                                  const bool time_reversal)
{
    std::vector<std::size_t> equivalent_ids;
    for (std::size_t iop = 0; iop != ctx.spin_operations.size(); ++iop)
    {
        const auto &spin_operation = ctx.spin_operations[iop];
        if (spin_operation.spatial_id == static_cast<std::size_t>(spatial_isym)
            && spin_operation.antiunitary == time_reversal)
        {
            equivalent_ids.push_back(iop);
        }
    }
    if (equivalent_ids.empty())
    {
        throw LIBRPA_RUNTIME_ERROR(
            "No spin operation matches the k-space action key (spatial_isym="
            + std::to_string(spatial_isym) + ", time_reversal="
            + (time_reversal ? std::string("true") : std::string("false")) + ")");
    }
    const std::size_t canonical_id = equivalent_ids.front();
    for (std::size_t action_id = 0; action_id != ctx.kspace_actions.size(); ++action_id)
    {
        if (ctx.kspace_actions[action_id].canonical_operation_id == canonical_id)
        {
            return action_id;
        }
    }
    SymmetryGeometricAction action;
    action.canonical_operation_id = canonical_id;
    action.equivalent_operation_ids = std::move(equivalent_ids);
    ctx.kspace_actions.push_back(std::move(action));
    return ctx.kspace_actions.size() - 1;
}

/*!
 * @brief Build the deduplicated k-star operation table from the spin operations.
 *
 * One geometric action per (spatial_id, antiunitary) key, in first-appearance
 * order of ctx.spin_operations: the unitary entries copy the spatial operation,
 * the antiunitary ones get the time-reversal rotation (rotation * -1) exactly as
 * the legacy blanket doubling did. Pure-spin duplicates (same key, different
 * spin_u) enter the star generation only once and therefore carry no extra
 * weight. For the default grey-group table this reproduces the legacy
 * [unitary block, antiunitary block] layout operation by operation.
 */
static KStarOperations build_kstar_operations_from_spin_operations(
    const SymmetryContext &ctx)
{
    KStarOperations kstar_operations;
    std::set<std::pair<std::size_t, bool>> seen_keys;
    for (const auto &spin_operation : ctx.spin_operations)
    {
        const auto key = std::make_pair(spin_operation.spatial_id,
                                        spin_operation.antiunitary);
        if (!seen_keys.insert(key).second)
        {
            continue;
        }
        const auto &spatial = ctx.rspace_operations.at(spin_operation.spatial_id);
        if (!spin_operation.antiunitary)
        {
            kstar_operations.operations.push_back(spatial);
        }
        else
        {
            SpaceGroupSymOp tr_op;
            tr_op.rotation = spatial.rotation * -1.0;
            tr_op.translation = spatial.translation;
            tr_op.use_row_convention = spatial.use_row_convention;
            kstar_operations.operations.push_back(tr_op);
        }
        kstar_operations.info.push_back(
            {static_cast<int>(spin_operation.spatial_id), spin_operation.antiunitary});
    }
    return kstar_operations;
}

static void build_symmetry_pbc_index_kstars(
    SymmetryContext &ctx,
    const std::vector<Vector3_Order<double>> &kpoints)
{
    const int identity_isym = find_identity_symmetry_operation(ctx.rspace_operations);

    ctx.kstars.clear();
    ctx.kstar_member_fold_G.clear();
    ctx.kspace_actions.clear();
    ctx.kstars.reserve(kpoints.size());
    for (std::size_t ik = 0; ik != kpoints.size(); ++ik)
    {
        SymmetryKStarMember member;
        member.spatial_isym = identity_isym;
        member.time_reversal = false;
        member.k_bz = kpoints[ik];
        if (identity_isym >= 0)
        {
            member.action_id = find_or_register_kspace_action(ctx, identity_isym, false);
        }

        SymmetryKStar star;
        star.star_index = static_cast<int>(ik);
        star.k_ibz = kpoints[ik];
        star.members.push_back(std::move(member));

        ctx.kstar_member_fold_G[{star.star_index, 0}] = {0, 0, 0};
        ctx.kstars.push_back(std::move(star));
    }
}

static std::vector<Vector3_Order<double>> full_kpoints_frac_from_pbc(
    const PeriodicBoundaryData &pbc)
{
    if (static_cast<int>(pbc.kfrac_list_full.size()) == pbc.get_n_cells_bvk())
    {
        return pbc.kfrac_list_full;
    }
    if (static_cast<int>(pbc.klist.size()) < pbc.get_n_cells_bvk())
    {
        return build_uniform_kmesh_frac(pbc.period);
    }
    return pbc.kfrac_list_full.empty() ? pbc.kfrac_list : pbc.kfrac_list_full;
}

static std::vector<Vector3_Order<double>> coul_kpoints_frac_from_pbc(
    const PeriodicBoundaryData &pbc)
{
    if (pbc.klist_coul.empty())
    {
        return pbc.kfrac_list;
    }

    std::vector<Vector3_Order<double>> kpoints;
    kpoints.reserve(pbc.klist_coul.size());
    for (const auto &k : pbc.klist_coul)
    {
        auto kfrac = pbc.latvec * k;
        kpoints.emplace_back(restrict_fractional_coordinate(Vector3_Order<double>{kfrac}));
    }
    return kpoints;
}

static atom_t find_symmetry_atom_target(const SymmetryContext &ctx,
                                        const atom_t atom_from,
                                        const int spatial_isym,
                                        Vector3_Order<int> &return_lattice)
{
    const auto &op = ctx.rspace_operations.at(static_cast<std::size_t>(spatial_isym));
    const auto atom_type = ctx.atom_to_type.at(atom_from);
    const auto coord_from = coord_frac_vector(ctx.input_coord_frac, atom_from);
    const auto transformed = apply_space_group_symmetry_operation(op, coord_from);

    atom_t matched_atom = static_cast<atom_t>(-1);
    for (const auto &[atom_to, type_to] : ctx.atom_to_type)
    {
        if (type_to != atom_type)
        {
            continue;
        }
        const auto coord_to = coord_frac_vector(ctx.input_coord_frac, atom_to);
        const auto diff = transformed - coord_to;
        if (!nearly_integer_vector(diff, kSymmetryRSpaceAtomMapTol))
        {
            continue;
        }
        if (matched_atom != static_cast<atom_t>(-1))
        {
            throw LIBRPA_RUNTIME_ERROR("Symmetry atom mapping is ambiguous");
        }
        matched_atom = atom_to;
        return_lattice = round_to_integer_vector(diff);
    }
    if (matched_atom == static_cast<atom_t>(-1))
    {
        throw LIBRPA_RUNTIME_ERROR("Symmetry failed to map an atom under a k-star operation");
    }
    return matched_atom;
}

static void store_generated_symmetry_kstars(
    SymmetryContext &ctx,
    const std::vector<KPointStar> &generated_stars,
    const std::vector<Vector3_Order<double>> &kpoints_ibz,
    const std::vector<KStarOperationInfo> &operation_info)
{
    if (kpoints_ibz.size() != generated_stars.size())
    {
        throw LIBRPA_RUNTIME_ERROR("Generated k-star representative count does not match k-star count");
    }

    ctx.kstars.clear();
    ctx.kstar_member_fold_G.clear();
    ctx.kspace_actions.clear();
    ctx.kstars.reserve(generated_stars.size());
    const auto inverse_map = build_rspace_inverse_map(ctx, false);

    for (std::size_t istar = 0; istar != generated_stars.size(); ++istar)
    {
        const auto &generated_star = generated_stars[istar];
        SymmetryKStar star;
        star.star_index = static_cast<int>(istar);
        star.k_ibz = kpoints_ibz[istar];
        star.members.reserve(generated_star.members.size());
        for (std::size_t imember = 0; imember != generated_star.members.size(); ++imember)
        {
            const int generated_isym = generated_star.sym_mappings.at(imember).isym;
            if (generated_isym < 0
                || generated_isym >= static_cast<int>(operation_info.size()))
            {
                throw LIBRPA_RUNTIME_ERROR("Generated k-star member has an invalid symmetry route");
            }
            const auto &route = operation_info[static_cast<std::size_t>(generated_isym)];
            SymmetryKStarMember member;
            member.spatial_isym =
                inverse_map.at(static_cast<std::size_t>(route.spatial_isym));
            member.time_reversal = route.time_reversal;
            member.k_bz = generated_star.members[imember].kpoint;
            member.action_id = find_or_register_kspace_action(
                ctx, member.spatial_isym, member.time_reversal);
            auto rotated_member =
                apply_space_group_rotation_to_kpoint(
                    ctx.rspace_operations.at(static_cast<std::size_t>(member.spatial_isym)),
                    member.k_bz);
            if (member.time_reversal)
            {
                rotated_member = rotated_member * -1.0;
            }
            FoldedKPoint folded;
            if (!try_fold_fractional_kpoint_to_target(
                    rotated_member, star.k_ibz, kSymmetryCoordTol, folded))
            {
                throw LIBRPA_RUNTIME_ERROR(
                    "Generated k-star inverse route does not map the member back to the IBZ representative");
            }
            ctx.kstar_member_fold_G[{star.star_index, static_cast<int>(imember)}] =
                folded.fold_G;
            star.members.push_back(std::move(member));
        }
        ctx.kstars.push_back(std::move(star));
    }
}

ComplexMatrix build_symmetry_shell_rotation_from_direct_rotation(
    const SpaceGroupSymOp& operation,
    const Matrix3& lattice_vectors,
    const int l,
    const BasisConvention& basis_convention,
    const double threshold)
{
    if (l < 0)
    {
        throw LIBRPA_INVALID_ARGUMENT("angular momentum l must be non-negative");
    }
    if (!is_basis_rsh_convention_set(basis_convention))
    {
        throw LIBRPA_INVALID_ARGUMENT("basis real-spherical-harmonic convention is unset");
    }
    if (l == 0)
    {
        return real_spherical_harmonic_rotation_matrix(Vector3<double>{0.0, 0.0, 0.0},
                                                       0,
                                                       basis_convention.order,
                                                       basis_convention.coeff_m_negative,
                                                       basis_convention.coeff_m_positive);
    }
    if (std::abs(lattice_vectors.Det()) < 1e-14)
    {
        throw LIBRPA_INVALID_ARGUMENT("lattice vectors must be non-singular");
    }

    const Matrix3 cartesian_rotation =
        preserves_lattice_metric(operation.rotation, lattice_vectors, 1e-6)
            ? fractional_rotation_to_cartesian(operation, lattice_vectors)
            : operation.rotation;
    return real_spherical_harmonic_rotation_matrix(cartesian_rotation,
                                                   l,
                                                   basis_convention.order,
                                                   basis_convention.coeff_m_negative,
                                                   basis_convention.coeff_m_positive,
                                                   threshold);
}

std::map<int, ComplexMatrix> build_symmetry_shell_rotations_from_direct_rotation(
    const SpaceGroupSymOp& operation,
    const Matrix3& lattice_vectors,
    const int lmax,
    const BasisConvention& basis_convention,
    const double threshold)
{
    std::map<int, ComplexMatrix> shell_rotations;
    if (lmax < 0)
    {
        return shell_rotations;
    }

    // Eq. (40) uses T_tilde(V), the direct-space rotation part of the
    // Bloch-sum transform. Atom/k-dependent Bloch phases are applied later.
    for (int l = 0; l <= lmax; ++l)
    {
        shell_rotations[l] =
            build_symmetry_shell_rotation_from_direct_rotation(
                operation, lattice_vectors, l, basis_convention, threshold);
    }
    return shell_rotations;
}

std::complex<double> build_symmetry_kspace_phase(
    const Vector3_Order<double>& k_source,
    const Vector3_Order<double>& k_target,
    const Vector3_Order<double>& atom_from_frac,
    const Vector3_Order<double>& atom_to_frac,
    const Vector3_Order<int>& return_lattice,
    const BasisConvention& basis_convention)
{
    if (!is_basis_bloch_convention_set(basis_convention))
    {
        throw LIBRPA_INVALID_ARGUMENT("basis Bloch-sum convention is unset");
    }

    const Vector3_Order<double> return_lattice_double{
        static_cast<double>(return_lattice.x),
        static_cast<double>(return_lattice.y),
        static_cast<double>(return_lattice.z)};
    // The stored operation maps the member to the IBZ. Its inverse restores
    // coefficients, with K.L + b (K.tau_to - k.tau_from) in fractional units.
    const double bracket =
        (k_target * return_lattice_double)
        - static_cast<double>(basis_convention.bloch_ratom)
              * ((k_source * atom_from_frac) - (k_target * atom_to_frac));
    const double phase_arg =
        TWO_PI * static_cast<double>(basis_convention.bloch_phase) * bracket;
    return {std::cos(phase_arg), std::sin(phase_arg)};
}

std::map<int, ComplexMatrix> build_symmetry_kspace_shell_rotations(
    const SpaceGroupSymOp& operation,
    const Matrix3& lattice_vectors,
    const int lmax,
    const BasisConvention& basis_convention,
    const Vector3_Order<double>& k_source,
    const Vector3_Order<double>& k_target,
    const Vector3_Order<double>& atom_from_frac,
    const Vector3_Order<double>& atom_to_frac,
    const Vector3_Order<int>& return_lattice,
    const double threshold)
{
    auto shell_rotations =
        build_symmetry_shell_rotations_from_direct_rotation(
            operation, lattice_vectors, lmax, basis_convention, threshold);
    for (auto& shell_rotation : shell_rotations)
    {
        shell_rotation.second = transpose(shell_rotation.second, false);
    }
    const auto phase = build_symmetry_kspace_phase(k_source,
                                                         k_target,
                                                         atom_from_frac,
                                                         atom_to_frac,
                                                         return_lattice,
                                                         basis_convention);
    for (auto& shell_rotation : shell_rotations)
    {
        shell_rotation.second *= phase;
    }
    return shell_rotations;
}

void SymmetryContext::clear()
{
    unset_available();
    lattice_available = false;
    basis_convention = {};
    irreducible_sector.clear();
    rspace_sector_stars.clear();
    rspace_operations.clear();
    operation_pool.clear();
    spin_operations.clear();
    has_explicit_spin_operations = false;
    kspace_actions.clear();
    rsh_rotations.clear();
    kstars.clear();
    kstar_grid_mapping.clear();
    full_kpoint_members.clear();
    atom_to_type.clear();
    input_coord_frac.clear();
    lattice_vectors.Reset();
    reciprocal_vectors.Reset();
    kspace_return_lattice.clear();
    kstar_member_fold_G.clear();
}

void SymmetryContext::set_available()
{
    available = true;
}

void SymmetryContext::unset_available()
{
    available = false;
}

void SymmetryContext::add_rspace_operation(SymmetryOperation operation)
{
    rspace_operations.push_back(
        normalize_rspace_operation(std::move(operation), lattice_available, lattice_vectors));
    rsh_rotations.clear();
}

void SymmetryContext::set_rspace_operations(std::vector<SymmetryOperation> operations)
{
    rspace_operations.clear();
    rsh_rotations.clear();
    // Drop the cached metadata so ensure_operation_metadata() rebuilds it from
    // the new operations even when their count matches the previous one. An
    // explicitly installed spin-operation table survives and is re-validated
    // against the rebuilt pool.
    operation_pool.clear();
    if (!has_explicit_spin_operations)
    {
        spin_operations.clear();
    }
    rspace_operations.reserve(operations.size());
    for (auto& operation : operations)
    {
        add_rspace_operation(std::move(operation));
    }
    ensure_operation_metadata();
}

void SymmetryContext::set_symmetry_spin_operations(
    std::vector<SymmetrySpinOperation> ops, const bool grey_group)
{
    if (rspace_operations.empty() || operation_pool.size() != rspace_operations.size())
    {
        throw LIBRPA_RUNTIME_ERROR(
            "set_symmetry_spin_operations requires set_rspace_operations first: "
            "spatial_id references the spatial operation pool");
    }
    std::vector<SymmetrySpinOperation> expanded;
    expanded.reserve(grey_group ? 2 * ops.size() : ops.size());
    for (auto& op : ops)
    {
        if (grey_group && op.antiunitary)
        {
            throw LIBRPA_INVALID_ARGUMENT(
                "grey-group expansion expects a unitary-only spin operation table");
        }
        if (op.spin_source == SymmetrySpinActionSource::DerivedFromSpatialSOC &&
            !op.spin_u_provided)
        {
            // U_s = U[det(Q) Q], reconstructed from the Cartesian axial part
            // of the spatial rotation (SOC magnetic group contract).
            if (!lattice_available)
            {
                throw LIBRPA_RUNTIME_ERROR(
                    "DerivedFromSpatialSOC spin action requires the lattice vectors "
                    "to build the Cartesian spin rotation");
            }
            const auto& spatial = operation_pool.at(op.spatial_id).spatial;
            const Matrix3 cartesian = fractional_rotation_to_cartesian(spatial, lattice_vectors);
            op.spin_u = so3_to_su2(axial_rotation_of(cartesian));
        }
        expanded.push_back(op);
    }
    if (grey_group)
    {
        // Grey-group expansion: unitary block first, one antiunitary copy per
        // input operation appended after it (ABACUS isym < nrotk / j + nrotk
        // convention, identical to the ensure_operation_metadata default).
        for (const auto& op : ops)
        {
            SymmetrySpinOperation antiunitary_copy = op;
            antiunitary_copy.antiunitary = true;
            expanded.push_back(std::move(antiunitary_copy));
        }
    }
    validate_symmetry_spin_operations(expanded, operation_pool.size());
    spin_operations = std::move(expanded);
    has_explicit_spin_operations = true;
}

void SymmetryContext::ensure_operation_metadata()
{
    const bool pool_stale = operation_pool.size() != rspace_operations.size();
    if (!pool_stale
        && (has_explicit_spin_operations
            || spin_operations.size() == 2 * rspace_operations.size()))
    {
        return;
    }
    if (pool_stale)
    {
        operation_pool.clear();
        operation_pool.reserve(rspace_operations.size());
        for (const auto& operation : rspace_operations)
        {
            SymmetrySpatialOperationRecord record;
            record.spatial = operation;
            // Dual rotation applied to fractional k/q points, matching
            // apply_space_group_rotation_to_kpoint.
            record.reciprocal_rotation = operation.rotation.Inverse().Transpose();
            operation_pool.push_back(std::move(record));
        }
    }
    if (has_explicit_spin_operations)
    {
        if (pool_stale)
        {
            // The explicit table indexes the pool by spatial_id; re-validate it
            // against the rebuilt pool before it is used for star generation.
            try
            {
                validate_symmetry_spin_operations(spin_operations, operation_pool.size());
            }
            catch (const std::invalid_argument& error)
            {
                throw LIBRPA_RUNTIME_ERROR(
                    std::string("Explicit spin operation table is inconsistent with "
                                "the rebuilt spatial operation pool: ")
                    + error.what());
            }
        }
        return;
    }
    spin_operations.clear();
    spin_operations.reserve(2 * rspace_operations.size());
    // Identity spin translation = grey-group expansion: unitary copies first,
    // antiunitary copies second (ABACUS isym < nrotk / j + nrotk convention).
    for (std::size_t isym = 0; isym != rspace_operations.size(); ++isym)
    {
        SymmetrySpinOperation spin_operation;
        spin_operation.spatial_id = isym;
        spin_operations.push_back(spin_operation);
    }
    for (std::size_t isym = 0; isym != rspace_operations.size(); ++isym)
    {
        SymmetrySpinOperation spin_operation;
        spin_operation.spatial_id = isym;
        spin_operation.antiunitary = true;
        spin_operations.push_back(spin_operation);
    }
}

bool symmetry_spin_u_equal(const std::array<std::complex<double>, 4>& u1,
                           const std::array<std::complex<double>, 4>& u2,
                           const double tol)
{
    bool same_sign = true;
    bool opposite_sign = true;
    for (std::size_t i = 0; i != 4; ++i)
    {
        same_sign = same_sign && std::abs(u1[i] - u2[i]) < tol;
        opposite_sign = opposite_sign && std::abs(u1[i] + u2[i]) < tol;
    }
    // The SU(2) double-cover sign applies to the whole matrix.
    return same_sign || opposite_sign;
}

void validate_symmetry_spin_operations(
    const std::vector<SymmetrySpinOperation>& spin_operations,
    const std::size_t spatial_operation_count)
{
    constexpr double unitary_tol = 1e-10;
    for (std::size_t iop = 0; iop != spin_operations.size(); ++iop)
    {
        const auto& spin_operation = spin_operations[iop];
        if (spin_operation.spatial_id >= spatial_operation_count)
        {
            throw LIBRPA_INVALID_ARGUMENT(
                "spin operation " + std::to_string(iop) + " has spatial_id "
                + std::to_string(spin_operation.spatial_id)
                + " outside the operation pool of size "
                + std::to_string(spatial_operation_count));
        }
        const auto& u = spin_operation.spin_u;
        // U is stored row-major as {u00, u01, u10, u11}.
        const std::array<std::complex<double>, 4> u_dagger_u{
            std::conj(u[0]) * u[0] + std::conj(u[2]) * u[2],
            std::conj(u[0]) * u[1] + std::conj(u[2]) * u[3],
            std::conj(u[1]) * u[0] + std::conj(u[3]) * u[2],
            std::conj(u[1]) * u[1] + std::conj(u[3]) * u[3]};
        const std::array<std::complex<double>, 4> identity{1.0, 0.0, 0.0, 1.0};
        for (std::size_t i = 0; i != 4; ++i)
        {
            if (std::abs(u_dagger_u[i] - identity[i]) >= unitary_tol)
            {
                throw LIBRPA_INVALID_ARGUMENT(
                    "spin operation " + std::to_string(iop)
                    + " has a non-unitary spin_u (|U^dagger U - I| exceeds 1e-10)");
            }
        }
    }
}

static const char* symmetry_spin_action_source_name(const SymmetrySpinActionSource source)
{
    switch (source)
    {
        case SymmetrySpinActionSource::Identity:
            return "Identity";
        case SymmetrySpinActionSource::ExplicitSpinSpace:
            return "ExplicitSpinSpace";
        case SymmetrySpinActionSource::DerivedFromSpatialSOC:
            return "DerivedFromSpatialSOC";
    }
    return "Unknown";
}

std::string format_symmetry_operations(
    const std::vector<SymmetrySpinOperation>& spin_operations)
{
    std::ostringstream out;
    out << "symmetry spin operations (" << spin_operations.size() << "):\n";
    for (std::size_t iop = 0; iop != spin_operations.size(); ++iop)
    {
        const auto& spin_operation = spin_operations[iop];
        out << "  op " << iop
            << ": spatial_id=" << spin_operation.spatial_id
            << " antiunitary=" << (spin_operation.antiunitary ? "true" : "false")
            << " source=" << symmetry_spin_action_source_name(spin_operation.spin_source)
            << "\n";
    }
    return out.str();
}

void SymmetryContext::set_crystal_structure(const Matrix3& latvec,
                                            const Matrix3& reciprocal,
                                            const std::map<atom_t, int>& atom_types,
                                            const std::map<atom_t, coord_t>& coords_frac)
{
    lattice_vectors = latvec;
    reciprocal_vectors = reciprocal;
    lattice_available = true;
    atom_to_type = atom_types;
    input_coord_frac.clear();
    for (const auto &[atom, coord] : coords_frac)
    {
        input_coord_frac[atom] = coord_frac_array(coord);
    }
    irreducible_sector.clear();
    rspace_sector_stars.clear();
    kstars.clear();
    kstar_grid_mapping.clear();
    full_kpoint_members.clear();
    rsh_rotations.clear();
    kspace_return_lattice.clear();
    kstar_member_fold_G.clear();
    kspace_actions.clear();
    if (has_explicit_spin_operations)
    {
        // The explicit table belongs to the previous structure/operation pool.
        has_explicit_spin_operations = false;
        spin_operations.clear();
    }
}

void SymmetryContext::build_periodic_mappings(const PeriodicBoundaryData& pbc,
                                              const std::vector<Vector3_Order<int>>& Rlist)
{
    irreducible_sector.clear();
    rspace_sector_stars.clear();
    kstars.clear();
    kstar_grid_mapping.clear();
    full_kpoint_members.clear();
    kspace_return_lattice.clear();
    kstar_member_fold_G.clear();
    kspace_actions.clear();

    generate_irreducible_sector(Rlist);
    generate_rspace_sector_stars(pbc.period, Rlist);
    generate_kstars(pbc);
    generate_kstar_grid_mapping(pbc);
    generate_full_kpoint_members(pbc.kfrac_list);
}

void SymmetryContext::generate_irreducible_sector(const std::vector<Vector3_Order<int>> &Rlist)
{
    if (!atom_to_type.empty() && !input_coord_frac.empty() && !Rlist.empty() &&
        rspace_operations_form_affine_group(*this))
    {
        irreducible_sector = build_symmetry_rspace_irreducible_sector(*this, Rlist);
    }
}

void SymmetryContext::generate_rspace_sector_stars(
    const Vector3_Order<int>& period,
    const std::vector<Vector3_Order<int>>& Rlist)
{
    rspace_sector_stars.clear();
    if (irreducible_sector.empty() || rspace_operations.empty() || Rlist.empty())
    {
        return;
    }
    // Restore members record the generating (g, U_s, eta) operation, so the
    // spin-operation table must be populated before stars are built.
    ensure_operation_metadata();
    build_symmetry_rspace_sector_stars(*this, period, Rlist, rspace_sector_stars, nullptr);
}

void SymmetryContext::generate_kstars(const PeriodicBoundaryData &pbc)
{
    ensure_operation_metadata();
    const auto full_kpoints = full_kpoints_frac_from_pbc(pbc);
    const auto coul_kpoints = coul_kpoints_frac_from_pbc(pbc);
    const bool scf_kpoints_cover_full_grid =
        static_cast<int>(pbc.kfrac_list.size()) == pbc.get_n_cells_bvk();
    const auto kstar_operations = build_kstar_operations_from_spin_operations(*this);
    const auto generated_stars = build_kpoint_stars(
        full_kpoints, kstar_operations.operations, coul_kpoints, 1e-5);
    if (generated_stars.size() != coul_kpoints.size())
    {
        if (scf_kpoints_cover_full_grid)
        {
            std::vector<Vector3_Order<double>> generated_representatives;
            generated_representatives.reserve(generated_stars.size());
            for (const auto &star : generated_stars)
            {
                generated_representatives.push_back(
                    star.members.at(static_cast<std::size_t>(star.representative_k_index)).kpoint);
            }
            store_generated_symmetry_kstars(
                *this, generated_stars, generated_representatives, kstar_operations.info);
            return;
        }
        if (coul_kpoints.size() == full_kpoints.size())
        {
            build_symmetry_pbc_index_kstars(*this, coul_kpoints);
            return;
        }
        throw LIBRPA_RUNTIME_ERROR("Generated symmetry k-star count does not match Coulomb k-points");
    }

    std::vector<Vector3_Order<double>> ordered_representatives;
    ordered_representatives.reserve(coul_kpoints.size());
    std::vector<bool> used(generated_stars.size(), false);
    std::vector<KPointStar> ordered_stars;
    ordered_stars.reserve(coul_kpoints.size());
    for (std::size_t ik_ibz = 0; ik_ibz != coul_kpoints.size(); ++ik_ibz)
    {
        int matched_star_index = -1;
        for (std::size_t istar = 0; istar != generated_stars.size(); ++istar)
        {
            if (used[istar])
            {
                continue;
            }
            const auto &star = generated_stars[istar];
            const auto &representative =
                star.members.at(static_cast<std::size_t>(star.representative_k_index)).kpoint;
            if (same_fractional_kpoint(representative, coul_kpoints[ik_ibz], 1e-5))
            {
                matched_star_index = static_cast<int>(istar);
                break;
            }
        }
        if (matched_star_index < 0)
        {
            if (scf_kpoints_cover_full_grid)
            {
                build_symmetry_pbc_index_kstars(*this, pbc.kfrac_list);
                return;
            }
            throw LIBRPA_RUNTIME_ERROR("Failed to order generated symmetry k-stars by IBZ k-points");
        }

        used[static_cast<std::size_t>(matched_star_index)] = true;
        ordered_stars.push_back(generated_stars[static_cast<std::size_t>(matched_star_index)]);
        ordered_representatives.push_back(coul_kpoints[ik_ibz]);
    }
    store_generated_symmetry_kstars(
        *this, ordered_stars, ordered_representatives, kstar_operations.info);
}

void SymmetryContext::build_rsh_rotations(const BasisConvention& basis_convention_in,
                                          const int lmax)
{
    if (lmax < 0)
    {
        return;
    }
    if (!lattice_available)
    {
        throw LIBRPA_RUNTIME_ERROR("Cannot generate symmetry shell rotations without lattice vectors");
    }
    if (!is_basis_convention_set(basis_convention_in))
    {
        throw LIBRPA_RUNTIME_ERROR("Cannot initialize symmetry context without basis convention");
    }

    basis_convention = basis_convention_in;
    rsh_rotations.resize(rspace_operations.size());
    for (std::size_t isym = 0; isym != rspace_operations.size(); ++isym)
    {
        const auto &op = rspace_operations[isym];
        const auto cartesian_rotation =
            (preserves_lattice_metric(op.rotation, lattice_vectors, 1e-6)
                 ? fractional_rotation_to_cartesian(op, lattice_vectors)
                 : op.rotation)
                .Inverse();
        auto &op_rsh_rotations = rsh_rotations[isym];
        for (int l = 0; l <= lmax; ++l)
        {
            if (op_rsh_rotations.find(l) == op_rsh_rotations.end())
            {
                op_rsh_rotations[l] =
                    real_spherical_harmonic_rotation_matrix(
                        cartesian_rotation,
                        l,
                        basis_convention.order,
                        basis_convention.coeff_m_negative,
                        basis_convention.coeff_m_positive);
            }
        }
    }
}

SymmetryKStarMember build_symmetry_kspace_operation_member(
    const SymmetryContext& ctx,
    const int spatial_isym,
    const bool time_reversal,
    const Vector3_Order<double>& k_bz,
    const Vector3_Order<double>& k_ibz,
    const int lmax)
{
    if (lmax < 0)
    {
        throw LIBRPA_INVALID_ARGUMENT("K-space operation member requires non-negative lmax");
    }
    if (spatial_isym < 0
        || spatial_isym >= static_cast<int>(ctx.rspace_operations.size()))
    {
        throw LIBRPA_INVALID_ARGUMENT("K-space operation member has an invalid symmetry index");
    }
    if (ctx.atom_to_type.empty() || ctx.input_coord_frac.empty())
    {
        throw LIBRPA_RUNTIME_ERROR("K-space operation member is missing atom metadata");
    }
    if (!is_basis_convention_set(ctx.basis_convention))
    {
        throw LIBRPA_RUNTIME_ERROR("K-space operation member is missing the basis convention");
    }

    SymmetryKStarMember member;
    member.spatial_isym = spatial_isym;
    member.time_reversal = time_reversal;
    member.k_bz = k_bz;
    member.rotation_k_ibz = k_ibz;
    member.atom_rotations.reserve(ctx.atom_to_type.size());
    const auto &operation =
        ctx.rspace_operations.at(static_cast<std::size_t>(spatial_isym));
    for (const auto &[atom_from, atom_type] : ctx.atom_to_type)
    {
        Vector3_Order<int> return_lattice{0, 0, 0};
        const atom_t atom_to =
            find_symmetry_atom_target(ctx, atom_from, spatial_isym, return_lattice);

        SymmetryKAtomRotation atom_rotation;
        atom_rotation.atom_from = static_cast<int>(atom_from);
        atom_rotation.atom_to = static_cast<int>(atom_to);
        atom_rotation.atom_type = atom_type;
        atom_rotation.lmax = lmax;
        auto k_source_spatial = k_bz;
        if (time_reversal)
        {
            k_source_spatial = k_source_spatial * -1.0;
        }
        atom_rotation.bloch_rsh_rotations =
            build_symmetry_kspace_shell_rotations(
                operation,
                ctx.lattice_vectors,
                lmax,
                ctx.basis_convention,
                k_source_spatial,
                k_ibz,
                coord_frac_vector(ctx.input_coord_frac, atom_from),
                coord_frac_vector(ctx.input_coord_frac, atom_to),
                return_lattice);
        member.atom_rotations.push_back(std::move(atom_rotation));
    }
    return member;
}

void SymmetryContext::build_kstar_member_rotations(const int lmax)
{
    if (lmax < 0 || atom_to_type.empty() || input_coord_frac.empty())
    {
        return;
    }
    for (std::size_t istar = 0; istar != kstars.size(); ++istar)
    {
        auto &star = kstars[istar];
        for (std::size_t imember = 0; imember != star.members.size(); ++imember)
        {
            auto &member = star.members[imember];
            if (!member.atom_rotations.empty())
            {
                continue;
            }

            const int n_spatial_operations = static_cast<int>(rspace_operations.size());
            const int spatial_isym = member.spatial_isym;
            if (spatial_isym < 0 || spatial_isym >= n_spatial_operations)
            {
                throw LIBRPA_RUNTIME_ERROR(
                    "Generated symmetry k-star member has an invalid symmetry index");
            }
            const auto &operation = rspace_operations.at(static_cast<std::size_t>(spatial_isym));

            member.rotation_k_ibz = star.k_ibz;
            member.atom_rotations.clear();
            member.atom_rotations.reserve(atom_to_type.size());
            for (const auto &[atom_from, atom_type] : atom_to_type)
            {
                Vector3_Order<int> return_lattice{0, 0, 0};
                const atom_t atom_to =
                    find_symmetry_atom_target(*this, atom_from, spatial_isym, return_lattice);
                const auto inserted = kspace_return_lattice.emplace(
                    std::make_pair(static_cast<int>(atom_from), spatial_isym), return_lattice);
                if (!inserted.second && inserted.first->second != return_lattice)
                {
                    throw LIBRPA_RUNTIME_ERROR(
                        "Symmetry generated inconsistent atom return lattices");
                }

                SymmetryKAtomRotation atom_rotation;
                atom_rotation.atom_from = static_cast<int>(atom_from);
                atom_rotation.atom_to = static_cast<int>(atom_to);
                atom_rotation.atom_type = atom_type;
                atom_rotation.lmax = lmax;
                auto k_source_spatial = member.k_bz;
                if (member.time_reversal)
                {
                    k_source_spatial = k_source_spatial * -1.0;
                }
                const auto k_target_spatial = star.k_ibz;
                atom_rotation.bloch_rsh_rotations =
                    build_symmetry_kspace_shell_rotations(
                        operation,
                        lattice_vectors,
                        lmax,
                        basis_convention,
                        k_source_spatial,
                        k_target_spatial,
                        coord_frac_vector(input_coord_frac, atom_from),
                        coord_frac_vector(input_coord_frac, atom_to),
                        return_lattice);
                member.atom_rotations.push_back(std::move(atom_rotation));
            }
        }
    }
}

bool SymmetryContext::empty() const
{
    return irreducible_sector.empty() && rspace_sector_stars.empty()
           && rspace_operations.empty() && kstars.empty() && atom_to_type.empty() && rsh_rotations.empty()
           && kspace_return_lattice.empty() && kstar_member_fold_G.empty();
}

void SymmetryContext::print_summary(std::ostream& log) const
{
    log << "Detected symmetry operations from structure\n";
    if (irreducible_sector.empty())
    {
        log << "| irreducible atom pairs : pending compute initialization\n"
            << "| irreducible {pair, R}  : pending compute initialization\n";
    }
    else
    {
        log << "| irreducible atom pairs : " << count_irreducible_pairs() << "\n"
            << "| irreducible {pair, R}  : " << count_irreducible_blocks() << "\n";
    }
    log << "| real-space operations  : " << rspace_operations.size() << "\n";
    if (kstars.empty())
    {
        log << "| IBZ k-stars            : pending compute initialization\n"
            << "| total star members     : pending compute initialization\n";
    }
    else
    {
        log << "| IBZ k-stars            : " << kstars.size() << "\n"
            << "| total star members     : " << count_kstar_members() << "\n";
    }
    log << "| k rotations            : generated from symmetry operations\n"
        << "| RSH rotation cache     : " << rsh_rotations.size() << " operations\n";
    log << "| legacy sidecars        : ignored (symrot_R/symrot_k/irreducible_sector)\n";
}

std::size_t SymmetryContext::count_irreducible_pairs() const
{
    return irreducible_sector.size();
}

std::size_t SymmetryContext::count_irreducible_blocks() const
{
    std::size_t count = 0;
    for (const auto& pair_Rs : irreducible_sector)
    {
        count += pair_Rs.second.size();
    }
    return count;
}

std::size_t SymmetryContext::count_kstar_members() const
{
    std::size_t count = 0;
    for (const auto& star : kstars)
    {
        count += star.members.size();
    }
    return count;
}

bool symmetry_species_layouts_match_atom_counts(
    const std::vector<SpeciesBasisLayout>& layouts,
    const std::map<atom_t, int>& atom_to_type,
    const std::map<atom_t, size_t>& atom_nb)
{
    try
    {
        for (const auto& atom_count : atom_nb)
        {
            const auto type_iter = atom_to_type.find(atom_count.first);
            if (type_iter == atom_to_type.end())
            {
                return false;
            }
            if (get_symmetry_species_layout(layouts, type_iter->second).n_ao
                != static_cast<int>(atom_count.second))
            {
                return false;
            }
        }
    }
    catch (const std::exception&)
    {
        return false;
    }
    return true;
}

ComplexMatrix build_symmetry_rotation_matrix(
    const SpeciesBasisLayout& layout,
    const std::map<int, ComplexMatrix>& rsh_rotations)
{
    ComplexMatrix rotation(layout.n_ao, layout.n_ao);
    const auto& shell_offsets = layout.shell_offsets;

    int filled_nao = 0;
    for (const auto& entry : layout.shell_indices)
    {
        const int l = entry.first;
        const auto rotation_iter = rsh_rotations.find(l);
        if (rotation_iter == rsh_rotations.end())
        {
            throw LIBRPA_RUNTIME_ERROR("Missing shell rotation block for l=" + std::to_string(l));
        }

        const ComplexMatrix& shell_rotation = rotation_iter->second;
        const int nm = 2 * l + 1;
        if (shell_rotation.nr != nm || shell_rotation.nc != nm)
        {
            throw LIBRPA_RUNTIME_ERROR("Shell rotation block has incompatible shape for l="
                                     + std::to_string(l));
        }

        for (const int ishell : entry.second)
        {
            if (ishell < 0 || ishell >= static_cast<int>(shell_offsets.size()))
            {
                throw LIBRPA_RUNTIME_ERROR("Species basis layout has invalid shell index");
            }
            const int offset = shell_offsets[static_cast<std::size_t>(ishell)];
            for (int row = 0; row < nm; ++row)
            {
                for (int col = 0; col < nm; ++col)
                {
                    rotation(offset + row, offset + col) = shell_rotation(row, col);
                }
            }
            filled_nao += nm;
        }
    }

    if (filled_nao != layout.n_ao)
    {
        throw LIBRPA_RUNTIME_ERROR("Failed to assemble the full AO rotation matrix");
    }
    return rotation;
}

ComplexMatrix SymmetryContext::get_rotation_matrix(
    const std::vector<SpeciesBasisLayout>& layouts,
    const int atom_type,
    const int isym) const
{
    if (isym < 0 || isym >= static_cast<int>(rspace_operations.size()))
    {
        throw std::out_of_range("Real-space symmetry index is out of range");
    }
    if (isym >= static_cast<int>(rsh_rotations.size()))
    {
        throw LIBRPA_RUNTIME_ERROR("Real-space RSH rotations are unavailable");
    }

    const auto& layout = get_symmetry_species_layout(layouts, atom_type);
    const auto& shell_rotations = rsh_rotations[static_cast<std::size_t>(isym)];
    return build_symmetry_rotation_matrix(layout, shell_rotations);
}

static int find_symmetry_kstar_index_for_kpoint(const std::vector<SymmetryKStar>& kstars,
                                                const Vector3_Order<double>& k_point,
                                                const std::string& label)
{
    int matched_index = -1;

    // Prefer the canonical IBZ representative when the incoming q-point already uses the same
    // gauge as the generated symmetry k-star.
    for (std::size_t istar = 0; istar < kstars.size(); ++istar)
    {
        if (!same_fractional_kpoint(kstars[istar].k_ibz, k_point, kSymmetryCoordTol))
        {
            continue;
        }
        if (matched_index >= 0)
        {
            throw LIBRPA_RUNTIME_ERROR(label + " matching is ambiguous for the current q-point");
        }
        matched_index = static_cast<int>(istar);
    }

    if (matched_index >= 0)
    {
        return matched_index;
    }

    // LibRPA may keep an equivalent full-star member, rather than the canonical representative, as
    // the active q-point label. Fall back to a unique member match in that case.
    for (std::size_t istar = 0; istar < kstars.size(); ++istar)
    {
        const auto& star = kstars[istar];
        const bool star_contains_kpoint =
            std::any_of(star.members.begin(), star.members.end(),
                        [&k_point](const SymmetryKStarMember& member) {
                            return same_fractional_kpoint(
                                member.k_bz, k_point, kSymmetryCoordTol);
                        });
        if (!star_contains_kpoint)
        {
            continue;
        }
        if (matched_index >= 0)
        {
            throw LIBRPA_RUNTIME_ERROR(label + " member matching is ambiguous for the current q-point");
        }
        matched_index = static_cast<int>(istar);
    }

    if (matched_index < 0)
    {
        throw LIBRPA_RUNTIME_ERROR("Failed to match the current q-point with " + label);
    }
    return matched_index;
}

const SymmetryKStar& find_symmetry_kstar_for_kpoint(const std::vector<SymmetryKStar>& kstars,
                                                const Vector3_Order<double>& k_point,
                                                const std::string& label)
{
    return kstars[static_cast<std::size_t>(
        find_symmetry_kstar_index_for_kpoint(kstars, k_point, label))];
}

const SymmetryKStar& find_symmetry_kstar_for_ibz_kpoint(const SymmetryContext& ctx,
                                                    const Vector3_Order<double>& k_ibz)
{
    return find_symmetry_kstar_for_kpoint(ctx.kstars, k_ibz);
}

KPointInputForm classify_kpoint_input_form(const SymmetryContext& ctx,
                                           const PeriodicBoundaryData& pbc)
{
    const auto n_kpoints = pbc.kfrac_list.size();
    const auto n_cells = static_cast<std::size_t>(pbc.get_n_cells_bvk());
    // Exact matching.  The full-grid test comes first: a coarse sampling can make
    // both counts equal, and such a list already holds every member q-point, so
    // reading it as reduced would demand symmetry that the data does not need.
    if (n_kpoints == n_cells)
    {
        return KPointInputForm::FullGrid;
    }
    if (ctx.kstars.empty())
    {
        // No symmetry context was built, which happens when the calculation runs
        // without symmetry.  The stars are then unavailable, so the reduced form
        // cannot be confirmed against them; a list shorter than the full grid is
        // still reported as reduced so that the caller can name the real problem,
        // namely that the missing q-points can only be recovered with symmetry.
        if (n_kpoints < n_cells)
        {
            return KPointInputForm::Reduced;
        }
        throw LIBRPA_RUNTIME_ERROR(
            "K-point input holds more k-points than the Born-von Karman cell");
    }
    if (n_kpoints == ctx.kstars.size())
    {
        return KPointInputForm::Reduced;
    }
    throw LIBRPA_RUNTIME_ERROR(
        "K-point input matches neither one k-point per k-star nor the full "
        "Born-von Karman cell; cannot decide whether symmetry must restore the grid");
}

void SymmetryContext::generate_kstar_grid_mapping(const PeriodicBoundaryData& pbc)
{
    const auto& klist_internal = pbc.klist;
    const auto& kfrac_list = pbc.kfrac_list;
    const auto& irk_to_full_kpoints = pbc.map_irk_ks;

    kstar_grid_mapping.clear();
    if (klist_internal.size() != kfrac_list.size())
    {
        throw LIBRPA_RUNTIME_ERROR(
            "LibRPA k-point metadata is inconsistent: `klist` and `kfrac_list` have different sizes");
    }
    if (kstars.empty())
    {
        return;
    }
    if (!lattice_available)
    {
        throw LIBRPA_RUNTIME_ERROR(
            "k-star grid mapping requires reciprocal lattice vectors from the structure input");
    }

    auto convert_fractional_to_internal = [this](const Vector3_Order<double>& kfrac) {
        // Keep the row-vector convention used for PeriodicBoundaryData k-point keys.
        const auto& G = reciprocal_vectors;
        return Vector3_Order<double>{kfrac.x * G.e11 + kfrac.y * G.e21 + kfrac.z * G.e31,
                                     kfrac.x * G.e12 + kfrac.y * G.e22 + kfrac.z * G.e32,
                                     kfrac.x * G.e13 + kfrac.y * G.e23 + kfrac.z * G.e33};
    };

    // `PeriodicBoundaryData::klist` and `map_irk_ks` store internal (Cartesian)
    // wave vectors, whereas `same_fractional_kpoint` compares fractional
    // coordinates modulo integer reciprocal translations. Convert the internal
    // vectors back through the direct lattice before comparing; comparing the
    // Cartesian components directly can make distinct q points appear equal or
    // fail to match equivalent boundary points.
    const auto same_internal_kpoint = [this](const Vector3_Order<double>& lhs,
                                             const Vector3_Order<double>& rhs) {
        return same_fractional_kpoint(Vector3_Order<double>{lattice_vectors * lhs},
                                      Vector3_Order<double>{lattice_vectors * rhs},
                                      kSymmetryCoordTol);
    };

    auto find_matching_ibz_full_list =
        [&irk_to_full_kpoints, &same_internal_kpoint](const Vector3_Order<double>& q_ibz_key)
        -> std::map<Vector3_Order<double>, std::vector<Vector3_Order<double>>>::const_iterator {
        const auto exact_iter = irk_to_full_kpoints.find(q_ibz_key);
        if (exact_iter != irk_to_full_kpoints.end())
        {
            return exact_iter;
        }

        return std::find_if(irk_to_full_kpoints.begin(), irk_to_full_kpoints.end(),
                            [&q_ibz_key, &same_internal_kpoint](const auto& entry) {
                                return same_internal_kpoint(entry.first, q_ibz_key);
                            });
    };

    std::vector<SymmetryKStarGridMappingEntry> mapping(kfrac_list.size());
    std::vector<bool> matched_stars(kstars.size(), false);

    for (std::size_t iq_ibz = 0; iq_ibz < kfrac_list.size(); ++iq_ibz)
    {
        const int matched_star_index = find_symmetry_kstar_index_for_kpoint(
            kstars, kfrac_list[iq_ibz], "symmetry k-stars");

        matched_stars[static_cast<std::size_t>(matched_star_index)] = true;
        auto& entry = mapping[iq_ibz];
        entry.iq_ibz = static_cast<int>(iq_ibz);
        entry.star_list_index = matched_star_index;

        const auto& star = kstars[static_cast<std::size_t>(matched_star_index)];
        const auto q_ibz_key = klist_internal[iq_ibz];
        const auto full_list_iter = find_matching_ibz_full_list(q_ibz_key);
        const std::vector<Vector3_Order<double>>* full_q_keys =
            (full_list_iter == irk_to_full_kpoints.end()) ? nullptr : &full_list_iter->second;
        std::vector<bool> matched_full_q(
            (full_q_keys == nullptr) ? 0 : full_q_keys->size(), false);
        entry.member_q_bz_keys.resize(star.members.size());

        for (std::size_t imember = 0; imember < star.members.size(); ++imember)
        {
            const auto member_q_internal =
                convert_fractional_to_internal(star.members[imember].k_bz);
            entry.member_q_bz_keys[imember] = member_q_internal;

            // The generated symmetry k-star is the authoritative description of the members,
            // including the exact representative chosen after symmetry and BZ folding.
            // LibRPA's `map_irk_ks` is only used here as an optional source of already
            // existing internal q keys. If a member cannot be matched back to that rebuilt
            // list, keep the symmetry-derived key instead of rejecting the star.
            if (full_q_keys == nullptr)
            {
                continue;
            }

            int matched_full_index = -1;
            for (std::size_t ifull = 0; ifull < full_q_keys->size(); ++ifull)
            {
                if (matched_full_q[ifull]
                    || !same_internal_kpoint((*full_q_keys)[ifull], member_q_internal))
                {
                    continue;
                }
                if (matched_full_index >= 0)
                {
                    throw LIBRPA_RUNTIME_ERROR(
                        "Star member to LibRPA full-q matching is ambiguous");
                }
                matched_full_index = static_cast<int>(ifull);
            }

            if (matched_full_index >= 0)
            {
                matched_full_q[static_cast<std::size_t>(matched_full_index)] = true;
                entry.member_q_bz_keys[imember] =
                    (*full_q_keys)[static_cast<std::size_t>(matched_full_index)];
            }
        }
    }

    for (std::size_t istar = 0; istar < matched_stars.size(); ++istar)
    {
        if (!matched_stars[istar])
        {
            throw LIBRPA_RUNTIME_ERROR(
                "Not every k-star could be matched to the loaded LibRPA IBZ grid");
        }
    }

    kstar_grid_mapping = std::move(mapping);
}

void SymmetryContext::generate_full_kpoint_members(
    const std::vector<Vector3_Order<double>>& kfrac_list)
{
    ensure_operation_metadata();
    full_kpoint_members.clear();
    std::vector<SymmetryFullKpointMemberEntry> members;
    if (kstars.empty())
    {
        return;
    }
    if (kstars.size() != kfrac_list.size())
    {
        return;
    }

    members.reserve(count_kstar_members());
    for (int ik_ibz = 0; ik_ibz != static_cast<int>(kfrac_list.size()); ++ik_ibz)
    {
        const int matched_star_index = find_symmetry_kstar_index_for_kpoint(
            kstars, kfrac_list[static_cast<std::size_t>(ik_ibz)], "symmetry k-stars");

        const auto& star = kstars[static_cast<std::size_t>(matched_star_index)];
        for (int imember = 0; imember != static_cast<int>(star.members.size()); ++imember)
        {
            const auto& member = star.members[static_cast<std::size_t>(imember)];
            members.push_back({ik_ibz, matched_star_index, imember,
                               member.spatial_isym, member.time_reversal, member.k_bz,
                               member.action_id});
        }
    }

    full_kpoint_members = std::move(members);
}

symmetry_kstar_representative_indices_t build_symmetry_full_grid_kstar_representative_indices(
    const SymmetryContext& ctx,
    const std::vector<Vector3_Order<double>>& kfrac_list)
{
    if (!ctx.available || ctx.kstars.empty())
    {
        return {};
    }
    if (ctx.kstars.size() >= kfrac_list.size()
        || ctx.count_kstar_members() != kfrac_list.size())
    {
        return {};
    }

    symmetry_kstar_representative_indices_t representative_indices;
    representative_indices.reserve(ctx.kstars.size());
    std::vector<bool> used_kpoints(kfrac_list.size(), false);
    for (const auto& star : ctx.kstars)
    {
        FoldedKPoint folded;
        try
        {
            folded = fold_fractional_kpoint_to_targets(
                star.k_ibz, kfrac_list, kSymmetryCoordTol);
        }
        catch (const std::runtime_error&)
        {
            return {};
        }
        if (folded.target_k_index < 0
            || folded.target_k_index >= static_cast<int>(kfrac_list.size()))
        {
            return {};
        }
        const auto ik_mf = static_cast<std::size_t>(folded.target_k_index);
        if (used_kpoints[ik_mf])
        {
            return {};
        }
        used_kpoints[ik_mf] = true;
        representative_indices.push_back(folded.target_k_index);
    }
    return representative_indices;
}

symmetry_kstar_member_kfrac_targets_t build_symmetry_full_grid_kstar_member_kfrac_targets(
    const SymmetryContext& ctx,
    const std::vector<Vector3_Order<double>>& kfrac_list)
{
    if (!ctx.available || ctx.kstars.empty())
    {
        return {};
    }
    if (ctx.kstars.size() >= kfrac_list.size()
        || ctx.count_kstar_members() != kfrac_list.size())
    {
        return {};
    }

    symmetry_kstar_member_kfrac_targets_t targets(ctx.kstars.size());
    std::vector<bool> used_kpoints(kfrac_list.size(), false);
    for (std::size_t istar = 0; istar != ctx.kstars.size(); ++istar)
    {
        const auto& star = ctx.kstars[istar];
        targets[istar].reserve(star.members.size());
        for (const auto& member : star.members)
        {
            FoldedKPoint folded;
            try
            {
                folded = fold_fractional_kpoint_to_targets(
                    member.k_bz, kfrac_list, kSymmetryCoordTol);
            }
            catch (const std::runtime_error&)
            {
                return {};
            }
            if (folded.target_k_index < 0
                || folded.target_k_index >= static_cast<int>(kfrac_list.size()))
            {
                return {};
            }
            const auto ik_mf = static_cast<std::size_t>(folded.target_k_index);
            if (used_kpoints[ik_mf])
            {
                return {};
            }
            used_kpoints[ik_mf] = true;
            targets[istar].push_back(folded.kpoint);
        }
    }
    return targets;
}

static Vector3_Order<int> build_symmetry_equivalent_kpoint_shift(
    const Vector3_Order<double>& k_bz_source,
    const Vector3_Order<double>& k_bz_target)
{
    const Vector3_Order<double> k_shift{
        k_bz_target.x - k_bz_source.x,
        k_bz_target.y - k_bz_source.y,
        k_bz_target.z - k_bz_source.z,
    };
    if (!nearly_integer_vector(k_shift, kSymmetryCoordTol))
    {
        throw LIBRPA_RUNTIME_ERROR(
            "Symmetry restore encountered non-equivalent full-k representatives");
    }
    return round_to_integer_vector(k_shift);
}

static std::pair<atom_t, atom_t> canonicalize_symmetry_upper_atom_pair(
    const atom_t atom_i,
    const atom_t atom_j)
{
    return (atom_i <= atom_j) ? std::make_pair(atom_i, atom_j)
                              : std::make_pair(atom_j, atom_i);
}

static std::vector<const SymmetryKAtomRotation*> build_symmetry_rotations_by_from(
    const SymmetryKStarMember& member)
{
    int max_atom_index = -1;
    for (const auto& atom_rotation : member.atom_rotations)
    {
        max_atom_index = std::max(max_atom_index, atom_rotation.atom_from);
        max_atom_index = std::max(max_atom_index, atom_rotation.atom_to);
    }
    std::vector<const SymmetryKAtomRotation*> rotations_by_from(
        static_cast<std::size_t>(max_atom_index + 1), nullptr);
    for (const auto& atom_rotation : member.atom_rotations)
    {
        rotations_by_from.at(static_cast<std::size_t>(atom_rotation.atom_from)) = &atom_rotation;
    }
    return rotations_by_from;
}

static void insert_symmetry_source_pairs(const SymmetryKStarMember& member,
    const std::set<atpair_t>& targets, std::set<atpair_t>& sources)
{
    const auto rotations = build_symmetry_rotations_by_from(member);
    for (const auto& [i, j] : targets)
    {
        if (i >= rotations.size() || j >= rotations.size() || !rotations[i] || !rotations[j])
            throw LIBRPA_RUNTIME_ERROR("Incomplete atom permutation in symmetry source pairs");
        sources.insert(canonicalize_symmetry_upper_atom_pair(rotations[i]->atom_to,
                                                             rotations[j]->atom_to));
    }
}

static bool contributes_to_ibz_average(const SymmetryKStarMember& member,
                                       const Vector3_Order<double>& k_ibz)
{
    return !member.time_reversal && same_fractional_kpoint(member.k_bz, k_ibz, kSymmetryCoordTol);
}

std::set<atpair_t> symmetry_ibz_source_pairs(const SymmetryKStar& star,
    const Vector3_Order<double>& k_ibz, const std::set<atpair_t>& targets)
{
    std::set<atpair_t> sources;
    for (const auto& member : star.members)
        if (contributes_to_ibz_average(member, k_ibz))
            insert_symmetry_source_pairs(member, targets, sources);
    // With no little-group contribution the symmetrizer passes its input through.
    return sources.empty() ? targets : sources;
}

std::set<std::pair<atom_t, atom_t>> build_symmetry_upper_atom_pair_closure(
    const SymmetryKStar& star,
    const std::set<std::pair<atom_t, atom_t>>& target_atom_pairs)
{
    std::set<std::pair<atom_t, atom_t>> closure_pairs;
    for (const auto& atom_pair : target_atom_pairs)
    {
        closure_pairs.insert(canonicalize_symmetry_upper_atom_pair(
            atom_pair.first, atom_pair.second));
    }

    bool changed = true;
    while (changed)
    {
        changed = false;
        const auto snapshot_pairs = closure_pairs;
        for (const auto& member : star.members)
        {
            const auto prior_size = closure_pairs.size();
            insert_symmetry_source_pairs(member, snapshot_pairs, closure_pairs);
            changed |= closure_pairs.size() != prior_size;
        }
    }
    return closure_pairs;
}

static std::complex<double> build_symmetry_reciprocal_gauge_phase(
    const Vector3_Order<int>& k_shift,
    const atom_t atom,
    const std::map<atom_t, std::array<double, 3>>& coord_frac_map,
    const BasisConvention& basis_convention)
{
    if (k_shift == Vector3_Order<int>{0, 0, 0})
    {
        return {1.0, 0.0};
    }
    if (!is_basis_bloch_convention_set(basis_convention))
    {
        throw LIBRPA_INVALID_ARGUMENT("basis Bloch-sum convention is unset");
    }
    const auto coord_iter = coord_frac_map.find(atom);
    if (coord_iter == coord_frac_map.end())
    {
        throw LIBRPA_RUNTIME_ERROR("Missing fractional coordinate for reciprocal-gauge phase");
    }

    const Vector3_Order<double> tau{coord_iter->second};
    const double phase_arg =
        -TWO_PI * static_cast<double>(basis_convention.bloch_phase)
        * static_cast<double>(basis_convention.bloch_ratom)
        * (static_cast<double>(k_shift.x) * tau.x
           + static_cast<double>(k_shift.y) * tau.y
           + static_cast<double>(k_shift.z) * tau.z);
    return std::complex<double>(std::cos(phase_arg), std::sin(phase_arg));
}

struct KSpaceRotationPlan
{
    bool apply_time_reversal = false;
    bool apply_target_gauge = false;
    Vector3_Order<int> source_shift{0, 0, 0};
    std::vector<const SymmetryKAtomRotation*> rotations_by_from;
    std::vector<ComplexMatrix> atom_M_blocks;
    std::vector<std::complex<double>> atom_target_phases;
};

static KSpaceRotationPlan build_kspace_rotation_plan_skeleton(
    const SymmetryContext& ctx,
    const SymmetryKStarMember& member,
    const std::map<atom_t, size_t>& atom_counts,
    const bool use_time_reversal,
    const Vector3_Order<double>* k_bz_target,
    const char* label)
{
    KSpaceRotationPlan plan;
    plan.apply_time_reversal = use_time_reversal || member.time_reversal;
    plan.rotations_by_from.assign(atom_counts.size(), nullptr);

    std::vector<bool> visited_to(atom_counts.size(), false);
    for (const auto& atom_rotation : member.atom_rotations)
    {
        if (atom_rotation.atom_from < 0
            || atom_rotation.atom_from >= static_cast<int>(atom_counts.size())
            || atom_rotation.atom_to < 0
            || atom_rotation.atom_to >= static_cast<int>(atom_counts.size()))
        {
            throw LIBRPA_RUNTIME_ERROR(std::string(label) + " atom mapping is out of range");
        }
        plan.rotations_by_from[static_cast<std::size_t>(atom_rotation.atom_from)] =
            &atom_rotation;
        visited_to[static_cast<std::size_t>(atom_rotation.atom_to)] = true;
    }

    for (std::size_t atom = 0; atom < atom_counts.size(); ++atom)
    {
        if (plan.rotations_by_from[atom] == nullptr)
        {
            throw LIBRPA_RUNTIME_ERROR(std::string(label)
                                      + " atom rotations do not cover every atom");
        }
        if (!visited_to[atom])
        {
            throw LIBRPA_RUNTIME_ERROR(std::string(label)
                                      + " atom mapping is not a full permutation");
        }
    }

    const int spatial_isym = member.spatial_isym;
    if (spatial_isym < 0 || spatial_isym >= static_cast<int>(ctx.rspace_operations.size()))
    {
        throw LIBRPA_RUNTIME_ERROR(std::string(label) + " uses an invalid symmetry index");
    }

    plan.apply_target_gauge = (k_bz_target != nullptr);
    plan.atom_target_phases.assign(atom_counts.size(), {1.0, 0.0});
    if (plan.apply_target_gauge)
    {
        const auto k_shift = build_symmetry_equivalent_kpoint_shift(member.k_bz, *k_bz_target);
        for (std::size_t atom = 0; atom < atom_counts.size(); ++atom)
        {
            plan.atom_target_phases[atom] = build_symmetry_reciprocal_gauge_phase(
                k_shift, static_cast<atom_t>(atom), ctx.input_coord_frac,
                ctx.basis_convention);
        }
    }

    return plan;
}

static KSpaceRotationPlan prepare_operator_rotation(
    const SymmetryContext& ctx,
    const SymmetryKStarMember& member,
    const std::map<atom_t, size_t>& atom_counts,
    const Vector3_Order<double>& k_ibz,
    const bool use_time_reversal,
    const Vector3_Order<double>* k_bz_target,
    const char* label)
{
    KSpaceRotationPlan plan = build_kspace_rotation_plan_skeleton(
        ctx, member, atom_counts, use_time_reversal, k_bz_target, label);

    // Convert input coefficients to the IBZ label used for the cached blocks
    // before the spatial rotation and any antiunitary conjugation.
    if (member.rotation_k_ibz && ctx.basis_convention.bloch_ratom != 0)
        plan.source_shift = build_symmetry_equivalent_kpoint_shift(k_ibz, *member.rotation_k_ibz);

    return plan;
}

static ComplexMatrix operator_atom_rotation(const SymmetryContext& ctx,
                                            const std::vector<SpeciesBasisLayout>& layouts,
                                            const KSpaceRotationPlan& plan, atom_t atom)
{
    const SymmetryKAtomRotation& rotation = *plan.rotations_by_from[atom];
    const SpeciesBasisLayout& layout = get_symmetry_species_layout(layouts, rotation.atom_type);
    ComplexMatrix matrix = build_symmetry_rotation_matrix(layout, rotation.bloch_rsh_rotations);
    if (plan.source_shift != Vector3_Order<int>{0, 0, 0})
        matrix *= build_symmetry_reciprocal_gauge_phase(
            plan.source_shift, rotation.atom_to, ctx.input_coord_frac, ctx.basis_convention);
    return matrix;
}

static KSpaceRotationPlan build_operator_block_kspace_rotation_plan(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& layouts,
    const SymmetryKStarMember& member,
    const std::map<atom_t, size_t>& atom_counts,
    const Vector3_Order<double>& k_ibz,
    const bool use_time_reversal,
    const Vector3_Order<double>* k_bz_target,
    const char* label)
{
    KSpaceRotationPlan plan = prepare_operator_rotation(ctx, member, atom_counts, k_ibz, use_time_reversal,
                                                        k_bz_target, label);
    plan.atom_M_blocks.reserve(atom_counts.size());
    for (atom_t atom = 0; atom < atom_counts.size(); ++atom)
        plan.atom_M_blocks.push_back(operator_atom_rotation(ctx, layouts, plan, atom));
    return plan;
}

// Borrow directly supplied blocks. Only a missing orientation needs scratch.
static const ComplexMatrix* get_block_or_hermitian(const symmetry_atom_block_matrix_map_t& blocks,
                                                    atom_t i, atom_t j, ComplexMatrix& scratch)
{
    const std::map<atom_t, std::map<atom_t, ComplexMatrix>>::const_iterator row = blocks.find(i);
    if (row != blocks.end())
    {
        const std::map<atom_t, ComplexMatrix>::const_iterator block = row->second.find(j);
        if (block != row->second.end()) return &block->second;
    }
    const std::map<atom_t, std::map<atom_t, ComplexMatrix>>::const_iterator reverse = blocks.find(j);
    if (reverse == blocks.end()) return nullptr;
    const std::map<atom_t, ComplexMatrix>::const_iterator block = reverse->second.find(i);
    if (block == reverse->second.end()) return nullptr;
    scratch = transpose(block->second, true);
    return &scratch;
}

static ComplexMatrix rotate_operator_pair(
    const KSpaceRotationPlan& plan, const SymmetryKStarMember& member,
    const symmetry_atom_block_matrix_map_t& blocks_ibz, const std::map<atom_t, size_t>& atom_nbasis,
    atom_t atom_i, atom_t atom_j, const ComplexMatrix& M_i, const ComplexMatrix& M_j)
{
    const SymmetryKAtomRotation* rot_i = plan.rotations_by_from[atom_i];
    const SymmetryKAtomRotation* rot_j = plan.rotations_by_from[atom_j];
    const atom_t source_i = static_cast<atom_t>(rot_i->atom_to);
    const atom_t source_j = static_cast<atom_t>(rot_j->atom_to);
    ComplexMatrix scratch;
    const ComplexMatrix* source = get_block_or_hermitian(blocks_ibz, source_i, source_j, scratch);
    if (!source)
    {
        std::ostringstream oss;
        oss << "Missing atom block while rotating the q-space operator: "
            << "target_pair=(" << atom_i << "," << atom_j << "), "
            << "source_pair=(" << source_i << "," << source_j << "), "
            << "spatial_isym=" << member.spatial_isym << ", "
            << "time_reversal=" << (plan.apply_time_reversal ? "true" : "false");
        throw LIBRPA_RUNTIME_ERROR(oss.str());
    }

    const ComplexMatrix& block_ibz = *source;
    if (block_ibz.nr != static_cast<int>(atom_nbasis.at(source_i))
        || block_ibz.nc != static_cast<int>(atom_nbasis.at(source_j)))
    {
        throw LIBRPA_RUNTIME_ERROR(
            "The atom block dimension is incompatible with the rotated source atom pair");
    }

    ComplexMatrix block_rotated;
    if (plan.apply_time_reversal)
    {
        // Use the same row-major convention as the AO-side k-space rotation:
        //   TRS: O_bz[I,J] = M_I^dagger · conj(O_ibz[S(I),S(J)]) · M_J
        block_rotated = transpose(M_i, true) * conj(block_ibz) * M_j;
    }
    else
    {
        // Row-major equivalent of the ABACUS col-major rotation:
        //   non-TRS: O_bz[I,J] = M_I^T · O_ibz[S(I),S(J)] · conj(M_J)
        block_rotated = transpose(M_i, false) * block_ibz * conj(M_j);
    }
    if (plan.apply_target_gauge)
    {
        const std::complex<double> left_phase = plan.atom_target_phases[atom_i];
        const std::complex<double> right_phase = plan.atom_target_phases[atom_j];
        block_rotated *= left_phase * std::conj(right_phase);
    }
    return block_rotated;
}

struct SymmetryFFT::Star
{
    const SymmetryKStar* star;
    std::size_t offset;
    symmetry_atom_block_matrix_map_t blocks;
    std::vector<KSpaceRotationPlan> plans;
    // Different members may map several targets to the same source, including
    // its Hermitian partner. Retain both orientations until the last read.
    std::map<atpair_t, std::size_t> remaining;

    static atpair_t source(const KSpaceRotationPlan& plan, atom_t i, atom_t j)
    {
        return canonicalize_symmetry_upper_atom_pair(plan.rotations_by_from.at(i)->atom_to,
                                                      plan.rotations_by_from.at(j)->atom_to);
    }
};

SymmetryFFT::SymmetryFFT(const SymmetryContext& ctx, const PeriodicBoundaryData& pbc,
                         const std::vector<SpeciesBasisLayout>& layouts,
                         const std::map<atom_t, std::size_t>& sizes, const std::set<atpair_t>& pairs)
    : ctx(ctx), pbc(pbc), layouts(layouts), sizes(sizes), pairs(pairs),
      targets(build_symmetry_full_grid_kstar_member_kfrac_targets(ctx, pbc.kfrac_list))
{
    stars.reserve(ctx.kstars.size());
}

SymmetryFFT::~SymmetryFFT() = default;

void SymmetryFFT::append(const SymmetryKStarGridMappingEntry& mapping,
                         symmetry_atom_block_matrix_map_t&& blocks)
{
    const SymmetryKStar& star = ctx.kstars.at(mapping.star_list_index);
    if (star.members.size() != mapping.member_q_bz_keys.size())
        throw std::runtime_error("Symmetry q-star mapping is inconsistent with the loaded full-q keys");

    stars.push_back({&star, qs.size(), std::move(blocks), {}, {}});
    SymmetryFFT::Star& entry = stars.back();
    entry.plans.reserve(star.members.size());
    for (std::size_t k = 0; k < star.members.size(); ++k)
    {
        const SymmetryKStarMember& member = star.members[k];
        const Vector3_Order<double> target = restrict_fractional_coordinate(
            targets.size() == ctx.kstars.size() ? targets.at(mapping.star_list_index).at(k)
                : Vector3_Order<double>{pbc.latvec * mapping.member_q_bz_keys[k]});
        qs.emplace_back(target * pbc.G);
        entry.plans.push_back(prepare_operator_rotation(
            ctx, member, sizes, star.k_ibz, member.time_reversal, &target, "K-space rotation"));
        for (const atpair_t& pair : pairs)
            ++entry.remaining[Star::source(entry.plans.back(), pair.first, pair.second)];
    }
    // The little-group average can need a larger closure than the local FFT.
    for (std::pair<const atom_t, std::map<atom_t, ComplexMatrix>>& row_entry : entry.blocks)
    {
        const atom_t i = row_entry.first;
        std::map<atom_t, ComplexMatrix>& row = row_entry.second;
        for (std::map<atom_t, ComplexMatrix>::iterator it = row.begin(); it != row.end();)
        {
            if (!entry.remaining.count(canonicalize_symmetry_upper_atom_pair(i, it->first)))
                it = row.erase(it);
            else
                ++it;
        }
    }
}

void SymmetryFFT::transform(const std::vector<Vector3_Order<int>>& cells,
                            const std::function<void(atom_t, atom_t, const Vector3_Order<int>&,
                                                     const ComplexMatrix&)>& store)
{
    if (pairs.empty()) return;
    SpatialFFT fft(SpatialFFT::Kind::q_to_r, pbc.period_array, pbc.latvec, qs);
    std::vector<ComplexMatrix> blocks(std::max(qs.size(), cells.size()));
    std::vector<SpatialFFT::QSource> src(qs.size());
    std::vector<std::complex<double>*> dst(cells.size());
    for (const atpair_t& pair : pairs)
    {
        const atom_t i = pair.first, j = pair.second;
        const int nr = sizes.at(i), nc = sizes.at(j);
        // Each star owns its representative and a disjoint range of q slots.
        // Only the calling thread runs collectives and the subsequent FFT.
        std::exception_ptr error;
        std::size_t failed_star = 0, failed_member = 0;
        #pragma omp parallel for schedule(static) if(stars.size() > 1 && !omp_in_parallel())
        for (std::size_t index = 0; index < stars.size(); ++index)
        {
            SymmetryFFT::Star& entry = stars[index];
            std::size_t k = 0;
            try
            {
                for (; k < entry.plans.size(); ++k)
                {
                    const KSpaceRotationPlan& plan = entry.plans[k];
                    // Keep dense shell rotations local to the active atom pair.
                    const ComplexMatrix left = operator_atom_rotation(ctx, layouts, plan, i);
                    const ComplexMatrix right = i == j ? ComplexMatrix{} :
                                                       operator_atom_rotation(ctx, layouts, plan, j);
                    const std::size_t q = entry.offset + k;
                    blocks[q] = rotate_operator_pair(plan, entry.star->members[k], entry.blocks,
                                                      sizes, i, j, left, i == j ? left : right);
                    if (blocks[q].nr != nr || blocks[q].nc != nc)
                        throw std::invalid_argument("Inconsistent q-star block dimensions");
                    src[q] = {blocks[q].c, false};
                    const atpair_t source = Star::source(plan, i, j);
                    if (--entry.remaining.at(source) == 0)
                    {
                        const atom_t a = source.first;
                        const atom_t b = source.second;
                        if (entry.blocks.count(a)) entry.blocks.at(a).erase(b);
                        if (a != b && entry.blocks.count(b)) entry.blocks.at(b).erase(a);
                    }
                }
            }
            catch (...)
            {
                #pragma omp critical(symmetry_fft_error)
                {
                    if (!error)
                    {
                        error = std::current_exception();
                        failed_star = index;
                        failed_member = k;
                    }
                }
            }
        }
        if (error)
        {
            try { std::rethrow_exception(error); }
            catch (const std::exception& ex)
            {
                const SymmetryKStar& star = *stars[failed_star].star;
                const SymmetryKStarMember& member = star.members[failed_member];
                std::ostringstream oss;
                oss << "Symmetry q->R rotation failed for star=" << star.star_index
                    << ", member=" << failed_member << ", spatial_isym=" << member.spatial_isym
                    << ", time_reversal=" << member.time_reversal << ": " << ex.what();
                throw std::runtime_error(oss.str());
            }
        }
        for (std::size_t k = 0; k < cells.size(); ++k)
        {
            if (k >= qs.size()) blocks[k].create(nr, nc);
            dst[k] = blocks[k].c;
        }
        fft.q_to_r(cells, src, dst, std::size_t(nr) * nc);
        for (std::size_t k = 0; k < cells.size(); ++k)
            store(i, j, cells[k], blocks[k]);
    }
}

static symmetry_atom_block_matrix_map_t rotate_symmetry_kspace_operator_blocks_impl(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& layouts,
    const SymmetryKStarMember& member,
    const symmetry_atom_block_matrix_map_t& blocks_ibz,
    const std::map<atom_t, size_t>& atom_nbasis,
    const Vector3_Order<double>& k_ibz,
    const bool use_time_reversal,
    const std::set<std::pair<atom_t, atom_t>>* target_atom_pairs,
    const Vector3_Order<double>* k_bz_target)
{
    const bool apply_time_reversal = use_time_reversal || member.time_reversal;

    // With atom phases, even an identity operation can change the source gauge.
    if (!apply_time_reversal && member.spatial_isym == 0 && k_bz_target == nullptr
        && ctx.basis_convention.bloch_ratom == 0
        && same_fractional_kpoint(member.k_bz, k_ibz, kSymmetryCoordTol))
    {
        symmetry_atom_block_matrix_map_t identity_blocks;
        for (std::size_t atom_i = 0; atom_i < atom_nbasis.size(); ++atom_i)
        {
            for (std::size_t atom_j = 0; atom_j < atom_nbasis.size(); ++atom_j)
            {
                if (target_atom_pairs != nullptr
                    && target_atom_pairs->count({static_cast<atom_t>(atom_i),
                                                 static_cast<atom_t>(atom_j)}) == 0)
                {
                    continue;
                }
                ComplexMatrix scratch;
                const ComplexMatrix* block = get_block_or_hermitian(blocks_ibz, atom_i, atom_j, scratch);
                if (!block)
                    throw LIBRPA_RUNTIME_ERROR("Missing atom block while rotating the q-space operator");
                identity_blocks[atom_i][atom_j] = *block;
            }
        }
        return identity_blocks;
    }

    const auto plan = build_operator_block_kspace_rotation_plan(ctx,
                                                                layouts,
                                                                member,
                                                                atom_nbasis,
                                                                k_ibz,
                                                                use_time_reversal,
                                                                k_bz_target,
                                                                "K-space rotation");

    symmetry_atom_block_matrix_map_t rotated_blocks;
    for (std::size_t atom_i = 0; atom_i < atom_nbasis.size(); ++atom_i)
    {
        const auto& M_i = plan.atom_M_blocks[atom_i];
        for (std::size_t atom_j = 0; atom_j < atom_nbasis.size(); ++atom_j)
        {
            if (target_atom_pairs != nullptr
                && target_atom_pairs->count({static_cast<atom_t>(atom_i),
                                             static_cast<atom_t>(atom_j)}) == 0)
            {
                continue;
            }
            const auto& M_j = plan.atom_M_blocks[atom_j];
            rotated_blocks[atom_i][atom_j] = rotate_operator_pair(
                plan, member, blocks_ibz, atom_nbasis, atom_i, atom_j, M_i, M_j);
        }
    }

    return rotated_blocks;
}

symmetry_atom_block_matrix_map_t rotate_symmetry_kspace_operator_blocks(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& layouts,
    const SymmetryKStarMember& member,
    const symmetry_atom_block_matrix_map_t& blocks_ibz,
    const std::map<atom_t, size_t>& atom_nbasis,
    const Vector3_Order<double>& k_ibz,
    const bool use_time_reversal,
    const std::set<std::pair<atom_t, atom_t>>* target_atom_pairs,
    const Vector3_Order<double>* k_bz_target)
{
    return rotate_symmetry_kspace_operator_blocks_impl(
        ctx, layouts, member, blocks_ibz, atom_nbasis, k_ibz, use_time_reversal,
        target_atom_pairs, k_bz_target);
}

static symmetry_atom_block_matrix_map_t symmetrize_symmetry_ibz_kspace_operator_blocks_impl(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& layouts,
    const Vector3_Order<double>& k_ibz,
    const symmetry_atom_block_matrix_map_t& blocks_ibz,
    const std::map<atom_t, size_t>& atom_nbasis,
    const std::set<std::pair<atom_t, atom_t>>* target_atom_pairs)
{
    std::set<std::pair<atom_t, atom_t>> inferred_target_pairs;
    if (target_atom_pairs == nullptr)
    {
        for (const auto& atom_i_pair : blocks_ibz)
        {
            for (const auto& atom_j_pair : atom_i_pair.second)
            {
                inferred_target_pairs.insert({atom_i_pair.first, atom_j_pair.first});
            }
        }
        target_atom_pairs = &inferred_target_pairs;
    }

    if (target_atom_pairs->empty())
    {
        return blocks_ibz;
    }

    const auto& star = find_symmetry_kstar_for_ibz_kpoint(ctx, k_ibz);
    symmetry_atom_block_matrix_map_t accumulated_blocks;
    int n_members_used = 0;
    for (const auto& member : star.members)
    {
        if (!contributes_to_ibz_average(member, k_ibz)) continue;

        // Little-group members can return an equivalent IBZ representative that differs from the
        // active LibRPA label by a reciprocal-lattice vector G. Re-apply the target gauge so the
        // averaged operator is accumulated in the same k_ibz representative used by LibRPA.
        const auto rotated_blocks = rotate_symmetry_kspace_operator_blocks_impl(
            ctx, layouts, member, blocks_ibz, atom_nbasis, k_ibz, false,
            target_atom_pairs, &k_ibz);

        for (const auto& atom_i_pair : rotated_blocks)
        {
            for (const auto& atom_j_pair : atom_i_pair.second)
            {
                auto& block = accumulated_blocks[atom_i_pair.first][atom_j_pair.first];
                if (block.nr == 0 && block.nc == 0)
                {
                    block = atom_j_pair.second;
                }
                else
                {
                    block += atom_j_pair.second;
                }
            }
        }
        ++n_members_used;
    }

    if (n_members_used == 0)
    {
        return blocks_ibz;
    }

    const std::complex<double> inv_count(1.0 / static_cast<double>(n_members_used), 0.0);
    for (auto& atom_i_pair : accumulated_blocks)
    {
        for (auto& atom_j_pair : atom_i_pair.second)
        {
            atom_j_pair.second *= inv_count;
        }
    }
    return accumulated_blocks;
}

symmetry_atom_block_matrix_map_t symmetrize_symmetry_ibz_kspace_operator_blocks(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& layouts,
    const Vector3_Order<double>& k_ibz,
    const symmetry_atom_block_matrix_map_t& blocks_ibz,
    const std::map<atom_t, size_t>& atom_nbasis,
    const std::set<std::pair<atom_t, atom_t>>* target_atom_pairs)
{
    return symmetrize_symmetry_ibz_kspace_operator_blocks_impl(
        ctx, layouts, k_ibz, blocks_ibz, atom_nbasis, target_atom_pairs);
}

static ComplexMatrix build_symmetry_kspace_rotation_matrix_impl(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& layouts,
    const SymmetryKStarMember& member,
    const std::map<atom_t, size_t>& atom_nw,
    const Vector3_Order<double>& k_ibz,
    const bool use_time_reversal,
    const Vector3_Order<double>* k_bz_target)
{
    const auto offsets = build_atom_offsets(atom_nw);
    const int nao_total = offsets.back();
    const auto plan = build_operator_block_kspace_rotation_plan(ctx,
                                                                layouts,
                                                                member,
                                                                atom_nw,
                                                                k_ibz,
                                                                use_time_reversal,
                                                                k_bz_target,
                                                                "K-space rotation matrix");

    ComplexMatrix rotation(nao_total, nao_total);
    for (std::size_t atom = 0; atom != atom_nw.size(); ++atom)
    {
        const auto* atom_rotation = plan.rotations_by_from.at(atom);
        if (atom_rotation == nullptr)
        {
            throw LIBRPA_RUNTIME_ERROR("K-space rotation matrix found an incomplete atom map");
        }
        ComplexMatrix block = plan.atom_M_blocks.at(atom);
        if (plan.apply_target_gauge)
        {
            const auto phase = plan.apply_time_reversal
                                   ? std::conj(plan.atom_target_phases.at(atom))
                                   : plan.atom_target_phases.at(atom);
            block *= phase;
        }

        // Row-major band coefficients multiply this matrix on the right, i.e.
        // C_bz = C_ibz * rotation. The block rows therefore index the IBZ atom
        // (atom_to) and the block columns the BZ atom (atom_from, the loop
        // index `atom`). The Bloch/target-gauge phase stays with atom_from.
        const int row_offset = offsets.at(static_cast<std::size_t>(atom_rotation->atom_to));
        const int col_offset = offsets.at(atom);
        const int nrows = offsets.at(static_cast<std::size_t>(atom_rotation->atom_to) + 1)
                          - row_offset;
        const int ncols = offsets.at(atom + 1) - col_offset;
        if (block.nr != nrows || block.nc != ncols)
        {
            throw LIBRPA_RUNTIME_ERROR("K-space rotation matrix block dimension mismatch");
        }
        for (int row = 0; row != nrows; ++row)
        {
            for (int col = 0; col != ncols; ++col)
            {
                rotation(row_offset + row, col_offset + col) = block(row, col);
            }
        }
    }
    return rotation;
}

ComplexMatrix build_symmetry_kspace_rotation_matrix(const SymmetryContext& ctx,
                                                    const std::vector<SpeciesBasisLayout>& layouts,
                                                    const SymmetryKStarMember& member,
                                                    const std::map<atom_t, size_t>& atom_nw,
                                                    const Vector3_Order<double>& k_ibz,
                                                    const bool use_time_reversal,
                                                    const Vector3_Order<double>* k_bz_target)
{
    return build_symmetry_kspace_rotation_matrix_impl(
        ctx, layouts, member, atom_nw, k_ibz, use_time_reversal, k_bz_target);
}

std::array<ComplexMatrix, 3> build_symmetry_kspace_rotation_matrix_derivatives(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& layouts,
    const SymmetryKStarMember& member,
    const std::map<atom_t, size_t>& atom_nw,
    const Vector3_Order<double>& k_ibz,
    const bool use_time_reversal,
    const Vector3_Order<double>* k_bz_target)
{
    if (!ctx.lattice_available || !is_basis_bloch_convention_set(ctx.basis_convention))
    {
        throw LIBRPA_RUNTIME_ERROR(
            "K-space rotation derivative requires lattice vectors and Bloch convention");
    }
    if (member.spatial_isym < 0
        || member.spatial_isym >= static_cast<int>(ctx.rspace_operations.size()))
    {
        throw LIBRPA_RUNTIME_ERROR("K-space rotation derivative uses an invalid symmetry index");
    }

    const auto rotation = build_symmetry_kspace_rotation_matrix_impl(
        ctx, layouts, member, atom_nw, k_ibz, use_time_reversal, k_bz_target);
    const auto offsets = build_atom_offsets(atom_nw);
    const auto& operation = ctx.rspace_operations.at(static_cast<std::size_t>(member.spatial_isym));
    const Matrix3 k_target_jacobian =
        (preserves_lattice_metric(operation.rotation, ctx.lattice_vectors, 1e-6)
             ? fractional_rotation_to_cartesian(operation, ctx.lattice_vectors)
             : operation.rotation)
            .Inverse();
    const std::array<std::array<double, 3>, 3> jacobian{{
        {k_target_jacobian.e11, k_target_jacobian.e12, k_target_jacobian.e13},
        {k_target_jacobian.e21, k_target_jacobian.e22, k_target_jacobian.e23},
        {k_target_jacobian.e31, k_target_jacobian.e32, k_target_jacobian.e33},
    }};
    const double time_reversal_sign = (use_time_reversal || member.time_reversal) ? -1.0 : 1.0;
    const int bloch_phase = ctx.basis_convention.bloch_phase;
    const int bloch_ratom = ctx.basis_convention.bloch_ratom;

    std::array<ComplexMatrix, 3> derivatives;
    for (auto& derivative : derivatives)
    {
        derivative.create(rotation.nr, rotation.nc);
        derivative.zero_out();
    }

    for (const auto& atom_rotation : member.atom_rotations)
    {
        const auto return_lattice_iter = ctx.kspace_return_lattice.find(
            {atom_rotation.atom_from, member.spatial_isym});
        const auto from_coord_iter = ctx.input_coord_frac.find(atom_rotation.atom_from);
        const auto to_coord_iter = ctx.input_coord_frac.find(atom_rotation.atom_to);
        if (return_lattice_iter == ctx.kspace_return_lattice.end()
            || from_coord_iter == ctx.input_coord_frac.end()
            || to_coord_iter == ctx.input_coord_frac.end())
        {
            throw LIBRPA_RUNTIME_ERROR(
                "K-space rotation derivative is missing atom phase metadata");
        }

        const auto lattice_shift_cart = multiply_row_vector(
            Vector3_Order<double>{static_cast<double>(return_lattice_iter->second.x),
                                  static_cast<double>(return_lattice_iter->second.y),
                                  static_cast<double>(return_lattice_iter->second.z)},
            ctx.lattice_vectors);
        const auto from_coord_cart = multiply_row_vector(
            Vector3_Order<double>{from_coord_iter->second}, ctx.lattice_vectors);
        const auto to_coord_cart = multiply_row_vector(
            Vector3_Order<double>{to_coord_iter->second}, ctx.lattice_vectors);
        const std::array<double, 3> target_displacement{{
            lattice_shift_cart.x + static_cast<double>(bloch_ratom) * to_coord_cart.x,
            lattice_shift_cart.y + static_cast<double>(bloch_ratom) * to_coord_cart.y,
            lattice_shift_cart.z + static_cast<double>(bloch_ratom) * to_coord_cart.z,
        }};
        const std::array<double, 3> from_position{{
            from_coord_cart.x, from_coord_cart.y, from_coord_cart.z,
        }};

        const int row_offset = offsets.at(static_cast<std::size_t>(atom_rotation.atom_to));
        const int col_offset = offsets.at(static_cast<std::size_t>(atom_rotation.atom_from));
        const int nrows = offsets.at(static_cast<std::size_t>(atom_rotation.atom_to) + 1)
                          - row_offset;
        const int ncols = offsets.at(static_cast<std::size_t>(atom_rotation.atom_from) + 1)
                          - col_offset;
        if (nrows != ncols)
        {
            throw LIBRPA_RUNTIME_ERROR(
                "K-space rotation derivative atom block has incompatible dimensions");
        }

        for (int alpha = 0; alpha != 3; ++alpha)
        {
            double target_term = 0.0;
            for (int beta = 0; beta != 3; ++beta)
            {
                target_term += jacobian.at(alpha).at(beta) * target_displacement.at(beta);
            }
            const double dphase = static_cast<double>(bloch_phase)
                * time_reversal_sign
                * (target_term - static_cast<double>(bloch_ratom) * from_position.at(alpha));
            const std::complex<double> derivative_factor{0.0, dphase};
            for (int row = 0; row != nrows; ++row)
            {
                for (int col = 0; col != ncols; ++col)
                {
                    derivatives[alpha](row_offset + row, col_offset + col) =
                        derivative_factor * rotation(row_offset + row, col_offset + col);
                }
            }
        }
    }
    return derivatives;
}

ComplexMatrix build_symmetry_kspace_operator_transform_matrix(
    const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& layouts,
    const SymmetryKStarMember& member,
    const std::map<atom_t, size_t>& atom_nbasis,
    const Vector3_Order<double>& k_ibz,
    const bool use_time_reversal,
    const Vector3_Order<double>* k_bz_target)
{
    const auto offsets = build_atom_offsets(atom_nbasis);
    const int nbasis_total = offsets.back();
    const auto plan = build_operator_block_kspace_rotation_plan(
        ctx, layouts, member, atom_nbasis, k_ibz, use_time_reversal, k_bz_target,
        "K-space operator transform matrix");

    // A has target-atom rows and source-atom columns. Its blocks are M_I^T, so
    // non-TR operators transform as O_bz = A O_ibz A^dagger even when symmetry
    // permutes atoms. For TR members, O_bz = A* O_ibz* A^T.
    ComplexMatrix transform(nbasis_total, nbasis_total);
    for (std::size_t atom = 0; atom != atom_nbasis.size(); ++atom)
    {
        const auto* atom_rotation = plan.rotations_by_from.at(atom);
        if (atom_rotation == nullptr)
        {
            throw LIBRPA_RUNTIME_ERROR(
                "K-space operator transform found an incomplete atom map");
        }
        ComplexMatrix block = transpose(plan.atom_M_blocks.at(atom), false);
        if (plan.apply_target_gauge)
        {
            const auto phase = plan.apply_time_reversal
                                   ? std::conj(plan.atom_target_phases.at(atom))
                                   : plan.atom_target_phases.at(atom);
            block *= phase;
        }

        const int row_offset = offsets.at(atom);
        const int col_offset = offsets.at(static_cast<std::size_t>(atom_rotation->atom_to));
        const int nrows = offsets.at(atom + 1) - row_offset;
        const int ncols = offsets.at(static_cast<std::size_t>(atom_rotation->atom_to) + 1)
                          - col_offset;
        if (block.nr != nrows || block.nc != ncols)
        {
            throw LIBRPA_RUNTIME_ERROR(
                "K-space operator transform block dimension mismatch");
        }
        for (int row = 0; row != nrows; ++row)
        {
            for (int col = 0; col != ncols; ++col)
            {
                transform(row_offset + row, col_offset + col) = block(row, col);
            }
        }
    }
    return transform;
}

std::vector<std::complex<double>> build_symmetry_kstar_member_target_gauge_phases(
    const SymmetryContext& ctx,
    const SymmetryKStarMember& member,
    const std::size_t atom_count,
    const Vector3_Order<double>* k_bz_target)
{
    std::vector<std::complex<double>> phases(atom_count, {1.0, 0.0});
    if (k_bz_target == nullptr)
    {
        return phases;
    }
    const auto k_shift = build_symmetry_equivalent_kpoint_shift(member.k_bz, *k_bz_target);
    for (std::size_t atom = 0; atom != atom_count; ++atom)
    {
        phases[atom] = build_symmetry_reciprocal_gauge_phase(
            k_shift, static_cast<atom_t>(atom), ctx.input_coord_frac,
            ctx.basis_convention);
    }
    return phases;
}

SymmetrySpinOperation resolve_symmetry_kstar_member_spin_operation(
    const SymmetryContext& ctx, const SymmetryKStarMember& member)
{
    if (member.action_id >= ctx.kspace_actions.size())
    {
        throw LIBRPA_RUNTIME_ERROR(
            "spinor k-star restore found a member action_id without a geometric action");
    }
    const auto& action = ctx.kspace_actions[member.action_id];
    if (action.canonical_operation_id >= ctx.spin_operations.size())
    {
        throw LIBRPA_RUNTIME_ERROR(
            "spinor k-star restore found a geometric action without a spin operation");
    }
    const auto& op = ctx.spin_operations[action.canonical_operation_id];
    if (op.antiunitary != member.time_reversal
        || static_cast<int>(op.spatial_id) != member.spatial_isym)
    {
        throw LIBRPA_RUNTIME_ERROR(
            "spinor k-star restore found an inconsistent member action link");
    }
    // K-star members, like real-space sector members, store the operation
    // taking the full member back to the representative. The AO transform
    // restores in the opposite direction. Match it with U_s^dagger before
    // the kernel's antiunitary Theta remap.
    SymmetrySpinOperation restore_op = op;
    const auto u = op.spin_u;
    restore_op.spin_u = {std::conj(u[0]), std::conj(u[2]), std::conj(u[1]), std::conj(u[3])};
    return restore_op;
}

std::map<Vector3_Order<double>, ComplexMatrix> restore_symmetry_rectangular_q_map(
    const std::map<Vector3_Order<double>, ComplexMatrix>& input, const PeriodicBoundaryData& pbc,
    const SymmetryQPointView& view, const SymmetryContext& context, const AtomicBasis& left,
    const AtomicBasis& right)
{
    const auto left_layouts = left.build_species_basis_layouts(context.atom_to_type);
    const auto right_layouts = right.build_species_basis_layouts(context.atom_to_type);
    const auto left_counts = left.get_atom_nb_map(), right_counts = right.get_atom_nb_map();
    const auto match = [&](const auto& matrices, const Vector3_Order<double>& fractional)
    {
        for (auto it = matrices.begin(); it != matrices.end(); ++it)
            if (same_fractional_kpoint(Vector3_Order<double>{pbc.latvec * it->first}, fractional,
                                       1e-8))
                return it;
        return matrices.end();
    };
    const auto transformations = [&](const auto& member, const auto& source, const auto& target)
    {
        return std::pair{
            build_symmetry_kspace_operator_transform_matrix(
                context, left_layouts, member, left_counts, source, member.time_reversal, &target),
            build_symmetry_kspace_operator_transform_matrix(context, right_layouts, member,
                                                            right_counts, source,
                                                            member.time_reversal, &target)};
    };
    std::map<Vector3_Order<double>, ComplexMatrix> result;
    for (const auto& q : view.representatives)
    {
        const Vector3_Order<double> fractional{pbc.latvec * q};
        const auto source = match(input, fractional);
        if (source == input.end() || source->second.nr != left.nb_total ||
            source->second.nc != right.nb_total)
            throw LIBRPA_RUNTIME_ERROR(
                "rectangular q restore is missing a representative or basis dimensions");
        const auto& star =
            find_symmetry_kstar_for_kpoint(context.kstars, fractional, "rectangular q restore");
        const SymmetryKStarMember* source_member = nullptr;
        for (const auto& member : star.members)
            if (same_fractional_kpoint(member.k_bz, fractional, 1e-8)) source_member = &member;
        if (!source_member)
            throw LIBRPA_RUNTIME_ERROR("rectangular q restore misses its source member");
        const Vector3_Order<double> source_fractional{pbc.latvec * source->first};
        const auto [a_source, b_source] =
            transformations(*source_member, star.k_ibz, source_fractional);
        const auto canonical =
            transpose(a_source, true) *
            (source_member->time_reversal ? conj(source->second) : source->second) * b_source;
        for (const auto& target : view.members.at(q))
        {
            const Vector3_Order<double> target_fractional{pbc.latvec * target};
            const SymmetryKStarMember* target_member = nullptr;
            for (const auto& member : star.members)
                if (same_fractional_kpoint(member.k_bz, target_fractional, 1e-8))
                    target_member = &member;
            if (!target_member)
                throw LIBRPA_RUNTIME_ERROR("rectangular q restore misses a target member");
            // Use the existing full-grid keys, including their reciprocal gauge.
            auto key = std::find_if(pbc.klist_full.begin(), pbc.klist_full.end(),
                                    [&](const auto& k)
                                    {
                                        return same_fractional_kpoint(
                                            Vector3_Order<double>{pbc.latvec * k},
                                            target_fractional, 1e-8);
                                    });
            if (key == pbc.klist_full.end())
                throw LIBRPA_RUNTIME_ERROR(
                    "rectangular q restore targets an unavailable full-grid point");
            const Vector3_Order<double> actual_target_fractional{pbc.latvec * *key};
            const auto [a, b] =
                transformations(*target_member, star.k_ibz, actual_target_fractional);
            auto restored = a * canonical * transpose(b, true);
            if (target_member->time_reversal) restored = conj(restored);
            const auto original = match(input, target_fractional);
            if (original != input.end())
            {
                double residual = 0, scale = 1;
                if (original->second.nr != restored.nr || original->second.nc != restored.nc)
                    throw LIBRPA_RUNTIME_ERROR(
                        "rectangular q restore has inconsistent input dimensions");
                for (int i = 0; i < restored.size; ++i)
                {
                    residual = std::max(residual, std::abs(restored.c[i] - original->second.c[i]));
                    scale = std::max(scale, std::abs(original->second.c[i]));
                }
                if (!std::isfinite(residual) || residual > 2e-7 * scale)
                    throw LIBRPA_RUNTIME_ERROR(
                        "auxiliary compression violates the supplied q-star symmetry");
                restored = original->second;
            }
            for (int i = 0; i < restored.size; ++i)
                if (!std::isfinite(restored.c[i].real()) || !std::isfinite(restored.c[i].imag()))
                    throw LIBRPA_RUNTIME_ERROR(
                        "rectangular q restore contains non-finite coefficients");
            if (!result.emplace(*key, std::move(restored)).second)
                throw LIBRPA_RUNTIME_ERROR("rectangular q restore has a duplicate target");
        }
    }
    if (result.size() != pbc.get_n_cells_bvk())
        throw LIBRPA_RUNTIME_ERROR("rectangular q restore does not cover the full grid");
    return result;
}

ComplexMatrix rotate_symmetry_kspace_matrix(const SymmetryContext& ctx,
                                            const std::vector<SpeciesBasisLayout>& layouts,
                                            const SymmetryKStarMember& member,
                                            const ComplexMatrix& matrix_ibz,
                                            const std::map<atom_t, size_t>& atom_nw,
                                            const Vector3_Order<double>& k_ibz,
                                            const bool use_time_reversal,
                                            const Vector3_Order<double>* k_bz_target)
{
    const auto offsets = build_atom_offsets(atom_nw);
    const int nao_total = offsets.back();
    if (matrix_ibz.nr != nao_total || matrix_ibz.nc != nao_total)
    {
        throw LIBRPA_RUNTIME_ERROR("The input matrix dimension is incompatible with the AO basis layout");
    }

    const auto plan = build_operator_block_kspace_rotation_plan(ctx,
                                                                layouts,
                                                                member,
                                                                atom_nw,
                                                                k_ibz,
                                                                use_time_reversal,
                                                                k_bz_target,
                                                                "AO k-space rotation");

    ComplexMatrix rotated_matrix(nao_total, nao_total);

    // For row coefficients C_bz = C_ibz M, the density is C^T f C*.
    // Block formulas (M_I denotes M[S(I), I]):
    //   non-TRS:  D_bz[I, J] = M_I^T  · D_ibz[S(I), S(J)]  · conj(M_J)
    //   TRS:      D_bz[I, J] = M_I†   · D_ibz[S(I), S(J)]* · M_J
    //
    // Source indices: S(I) = atom_to,  destination indices: I = atom_from.
    for (std::size_t atom_i = 0; atom_i < atom_nw.size(); ++atom_i)
    {
        const auto* rot_i = plan.rotations_by_from[atom_i];
        const auto& M_i = plan.atom_M_blocks[atom_i];
        for (std::size_t atom_j = 0; atom_j < atom_nw.size(); ++atom_j)
        {
            const auto* rot_j = plan.rotations_by_from[atom_j];
            const auto& M_j = plan.atom_M_blocks[atom_j];
            // Read from D_ibz at the MAPPED atom positions S(I), S(J)
            const ComplexMatrix block_ibz =
                extract_atom_block(matrix_ibz,
                                   static_cast<atom_t>(rot_i->atom_to),
                                   static_cast<atom_t>(rot_j->atom_to),
                                   atom_nw, offsets);
            ComplexMatrix block_rotated;
            if (plan.apply_time_reversal)
            {
                // TRS: D_bz[I,J] = M_I† · conj(D_ibz[S(I),S(J)]) · M_J
                block_rotated = transpose(M_i, true) * conj(block_ibz) * M_j;
            }
            else
            {
                // Space group: D_bz[I,J] = M_I^T · D_ibz[S(I),S(J)] · conj(M_J)
                block_rotated = transpose(M_i, false) * block_ibz * conj(M_j);
            }
            if (plan.apply_target_gauge)
            {
                const auto left_phase = plan.atom_target_phases[atom_i];
                const auto right_phase = plan.atom_target_phases[atom_j];
                block_rotated *= left_phase * std::conj(right_phase);
            }
            // Write to D_bz at the ORIGINAL atom positions I, J
            set_atom_block(rotated_matrix,
                           static_cast<atom_t>(atom_i),
                           static_cast<atom_t>(atom_j),
                           block_rotated,
                           offsets);
        }
    }

    return rotated_matrix;
}

symmetry_irreducible_sector_t build_symmetry_rspace_irreducible_sector(
    const SymmetryContext& ctx,
    const std::vector<Vector3_Order<int>>& Rlist)
{
    if (ctx.input_coord_frac.size() != ctx.atom_to_type.size())
    {
        throw LIBRPA_RUNTIME_ERROR("Fractional coordinates are unavailable for real-space symmetry");
    }

    std::map<int, Vector3_Order<double>> generic_coord_frac;
    for (const auto& [atom, coord] : ctx.input_coord_frac)
    {
        generic_coord_frac[static_cast<int>(atom)] = {coord[0], coord[1], coord[2]};
    }
    std::map<int, int> generic_atom_to_type;
    for (const auto& [atom, type] : ctx.atom_to_type)
    {
        generic_atom_to_type[static_cast<int>(atom)] = type;
    }

    // The pool can include spatial operations outside the selected magnetic
    // subgroup. Use the same active geometric actions as the restore table;
    // pure-spin duplicates must not change the irreducible sector.
    SpaceGroupSymOps active_spatial_operations;
    if (ctx.spin_operations.empty())
    {
        active_spatial_operations = ctx.rspace_operations;
    }
    else
    {
        std::set<std::size_t> used_spatial_ids;
        for (const auto& op : ctx.spin_operations)
            if (used_spatial_ids.insert(op.spatial_id).second)
                active_spatial_operations.push_back(ctx.rspace_operations.at(op.spatial_id));
    }
    const auto generic_sector = build_space_group_rspace_irreducible_sector(
        active_spatial_operations, generic_coord_frac, generic_atom_to_type, Rlist,
        ctx.lattice_available ? &ctx.lattice_vectors : nullptr, kSymmetryRSpaceAtomMapTol,
        kSymmetryCoordTol);

    symmetry_irreducible_sector_t irreducible_sector;
    for (const auto& [pair, Rs] : generic_sector)
    {
        auto& target_Rs =
            irreducible_sector[{static_cast<atom_t>(pair.first), static_cast<atom_t>(pair.second)}];
        for (const auto& R : Rs)
        {
            target_Rs.insert(to_symmetry_R(R));
        }
    }

    return irreducible_sector;
}

void build_symmetry_rspace_sector_stars(const SymmetryContext& ctx,
                                        const Vector3_Order<int>& period,
                                        const std::vector<Vector3_Order<int>>& Rlist,
                                        symmetry_rspace_sector_stars_t& sector_stars,
                                        std::ostream* log)
{
    if (ctx.irreducible_sector.empty() || ctx.rspace_operations.empty())
    {
        throw LIBRPA_RUNTIME_ERROR("Real-space symmetry metadata is incomplete");
    }
    if (ctx.atom_to_type.empty())
    {
        throw LIBRPA_RUNTIME_ERROR("Atom-to-type mapping is unavailable for real-space symmetry");
    }
    if (ctx.input_coord_frac.size() != ctx.atom_to_type.size())
    {
        throw LIBRPA_RUNTIME_ERROR("Fractional coordinates are unavailable for real-space symmetry");
    }

    std::vector<SpaceGroupAtomMapping<atom_t>> op_infos;
    op_infos.reserve(ctx.rspace_operations.size());
    for (const auto &op: ctx.rspace_operations)
    {
        op_infos.push_back(get_space_group_atom_mapping(
            op, ctx.input_coord_frac, ctx.atom_to_type, kSymmetryRSpaceAtomMapTol));
    }
    std::vector<bool> use_operation(ctx.rspace_operations.size(), true);
    if (ctx.lattice_available)
    {
        for (std::size_t isym = 0; isym < ctx.rspace_operations.size(); ++isym)
        {
            use_operation[isym] =
                preserves_lattice_metric(ctx.rspace_operations[isym].rotation, ctx.lattice_vectors);
        }
    }
    const auto inverse_map = build_rspace_inverse_map(ctx, true);

    sector_stars.clear();
    std::set<Vector3_Order<int>> Rset(Rlist.begin(), Rlist.end());
    using full_key_t = std::tuple<atom_t, atom_t, Vector3_Order<int>>;
    std::set<full_key_t> covered;

    for (const auto& pair_Rs : ctx.irreducible_sector)
    {
        const atpair_t& ir_pair = pair_Rs.first;
        for (const auto& ir_R_array : pair_Rs.second)
        {
            const Vector3_Order<int> ir_R{ir_R_array[0], ir_R_array[1], ir_R_array[2]};
            auto& star_members = sector_stars[ir_pair][ir_R];
            std::vector<std::string> candidate_debug;
            bool saw_duplicate_member = false;
            // Iterate the full (g, U_s, eta) operation table when available so
            // that antiunitary-only reachability (e.g. Theta{E|t} in an AFM
            // magnetic group) is retained. The spatial inverse g^-1 below maps
            // the irreducible source to the full target, while operation_id
            // records g as reverse-route metadata; the spin resolver therefore
            // uses U_s^dagger. The `covered` dedup keeps the first table entry
            // reaching each full sector, which is the unitary copy for the
            // grey-group expansion (unitary copies come first there).
            const std::size_t n_iteration = ctx.spin_operations.empty()
                ? ctx.rspace_operations.size() : ctx.spin_operations.size();
            for (std::size_t iop = 0; iop != n_iteration; ++iop)
            {
                const std::size_t isym = ctx.spin_operations.empty()
                    ? iop : ctx.spin_operations[iop].spatial_id;
                const std::size_t operation_id = ctx.spin_operations.empty()
                    ? SymmetryRSpaceRestoreMember::kOperationIdNone : iop;
                const int inv = inverse_map[isym];
                if (!use_operation[static_cast<std::size_t>(inv)])
                {
                    continue;
                }
                const auto& op_info = op_infos[static_cast<std::size_t>(inv)];
                const auto full_I = op_info.atom_map[ir_pair.first];
                const auto full_J = op_info.atom_map[ir_pair.second];
                const auto full_R = canonicalize_bvk_rspace_vector(
                    rotate_rspace_vector(ir_R,
                                         op_info,
                                         ctx.rspace_operations[static_cast<std::size_t>(inv)],
                                         ir_pair.first,
                                         ir_pair.second),
                    period);
                const bool in_rset = Rset.count(full_R) != 0;
                const full_key_t full_key{full_I, full_J, full_R};
                const bool is_duplicate = covered.count(full_key) != 0;

                std::ostringstream oss;
                oss << "isym=" << isym << " inv=" << inv << " -> (" << full_I << ", " << full_J
                    << "), R=(" << full_R.x << ", " << full_R.y << ", " << full_R.z
                    << "), in_Rset=" << (in_rset ? "true" : "false")
                    << ", duplicate=" << (is_duplicate ? "true" : "false");
                candidate_debug.push_back(oss.str());

                if (!in_rset)
                {
                    continue;
                }

                saw_duplicate_member = saw_duplicate_member || is_duplicate;
                if (covered.insert(full_key).second)
                {
                    star_members.push_back(
                        {static_cast<int>(isym), {full_I, full_J}, full_R, operation_id});
                }
            }

            if (star_members.empty())
            {
                if (saw_duplicate_member)
                {
                    continue;
                }
                std::ostringstream oss;
                oss << "Failed to build a real-space symmetry star from symmetry for "
                    << "irreducible pair (" << ir_pair.first << ", " << ir_pair.second << ")"
                    << " and R=(" << ir_R.x << ", " << ir_R.y << ", " << ir_R.z << ")";
                for (const auto& line : candidate_debug)
                {
                    oss << "\n  " << line;
                }
                throw LIBRPA_RUNTIME_ERROR(oss.str());
            }
        }
    }

    if (log != nullptr)
    {
        std::size_t total_members = 0;
        for (const auto& pair_star : sector_stars)
        {
            for (const auto& R_star : pair_star.second)
            {
                total_members += R_star.second.size();
            }
        }
        (*log) << "| real-space sector stars: " << total_members << " full members restored from "
               << ctx.count_irreducible_blocks() << " irreducible blocks (" << covered.size()
               << " unique full {atom pair, R} blocks)\n";
    }
}

ComplexMatrix rotate_symmetry_rspace_block(const SymmetryContext& ctx,
                                           const std::vector<SpeciesBasisLayout>& layouts_i,
                                           const std::vector<SpeciesBasisLayout>& layouts_j,
                                           const int isym,
                                           const atom_t atom_from_i,
                                           const atom_t atom_from_j,
                                           const ComplexMatrix& matrix_source)
{
    const int type_i = ctx.atom_to_type.at(atom_from_i);
    const int type_j = ctx.atom_to_type.at(atom_from_j);
    const ComplexMatrix T_i = ctx.get_rotation_matrix(layouts_i, type_i, isym);
    const ComplexMatrix T_j = ctx.get_rotation_matrix(layouts_j, type_j, isym);

    if (matrix_source.nr != T_i.nr || matrix_source.nc != T_j.nr)
    {
        throw LIBRPA_RUNTIME_ERROR("Real-space rotation has incompatible AO dimensions");
    }

    // Keep the same row-major convention as the AO/ABF k-space operator restore:
    //   H_bz[I,J] = T_I^T · H_ir[S(I),S(J)] · conj(T_J)
    // for ordinary spatial operations without time reversal.  The cached
    // shell rotations already use the inverse Cartesian rotation required by
    // the ABACUS real-spherical-harmonic convention.
    return transpose(T_i, false) * matrix_source * conj(T_j);
}

ComplexMatrix rotate_symmetry_rspace_block(const SymmetryContext& ctx,
                                           const std::vector<SpeciesBasisLayout>& layouts,
                                           const int isym,
                                           const atom_t atom_from_i,
                                           const atom_t atom_from_j,
                                           const ComplexMatrix& matrix_source)
{
    return rotate_symmetry_rspace_block(
        ctx, layouts, layouts, isym, atom_from_i, atom_from_j, matrix_source);
}

ComplexMatrix rotate_symmetry_rspace_operator_block(
    const SymmetryContext& ctx, const std::vector<SpeciesBasisLayout>& layouts_i,
    const std::vector<SpeciesBasisLayout>& layouts_j, const int isym, const atom_t atom_from_i,
    const atom_t atom_from_j, const ComplexMatrix& matrix_source)
{
    const int type_i = ctx.atom_to_type.at(atom_from_i);
    const int type_j = ctx.atom_to_type.at(atom_from_j);
    const ComplexMatrix T_i = ctx.get_rotation_matrix(layouts_i, type_i, isym);
    const ComplexMatrix T_j = ctx.get_rotation_matrix(layouts_j, type_j, isym);

    if (matrix_source.nr != T_i.nr || matrix_source.nc != T_j.nr)
    {
        throw LIBRPA_RUNTIME_ERROR("Real-space operator rotation has incompatible AO dimensions");
    }

    // Sigma/H is an AO operator: H_bz[I,J] = T_i^dagger H_ir T_j.
    return transpose(T_i, true) * matrix_source * T_j;
}

ComplexMatrix rotate_symmetry_rspace_operator_block(const SymmetryContext& ctx,
                                                    const std::vector<SpeciesBasisLayout>& layouts,
                                                    const int isym, const atom_t atom_from_i,
                                                    const atom_t atom_from_j,
                                                    const ComplexMatrix& matrix_source)
{
    return rotate_symmetry_rspace_operator_block(ctx, layouts, layouts, isym, atom_from_i,
                                                 atom_from_j, matrix_source);
}

bool symmetry_rspace_restore_member_is_antiunitary(
    const SymmetryContext& ctx,
    const SymmetryRSpaceRestoreMember& member)
{
    if (member.operation_id == SymmetryRSpaceRestoreMember::kOperationIdNone
        || member.operation_id >= ctx.spin_operations.size())
    {
        return false;
    }
    return ctx.spin_operations[member.operation_id].antiunitary;
}

SymmetrySpinOperation resolve_symmetry_rspace_restore_member_spin_operation(
    const SymmetryContext& ctx, const SymmetryRSpaceRestoreMember& member)
{
    if (member.operation_id == SymmetryRSpaceRestoreMember::kOperationIdNone)
    {
        // The caller supplies the orbital rotation per member, so the default
        // spatial_id is never consumed on the legacy identity fast path.
        return {};
    }
    if (member.operation_id >= ctx.spin_operations.size())
    {
        throw LIBRPA_RUNTIME_ERROR(
            "spinor real-space restore found a member operation_id without a spin operation");
    }
    SymmetrySpinOperation restore_op = ctx.spin_operations[member.operation_id];
    if (static_cast<int>(restore_op.spatial_id) != member.isym)
    {
        throw LIBRPA_RUNTIME_ERROR(
            "spinor real-space restore found an inconsistent member operation link");
    }
    const auto u = restore_op.spin_u;
    // Sector stars apply the inverse spatial route ir -> full. Use the same
    // inverse spin action, U_s^dagger, before any antiunitary Theta remap.
    restore_op.spin_u = {std::conj(u[0]), std::conj(u[2]), std::conj(u[1]), std::conj(u[3])};
    return restore_op;
}

std::array<symmetry_rspace_block_map_t, 4> restore_symmetry_spinor_rspace_blocks(
    const std::array<symmetry_rspace_block_map_t, 4>& channels_ir,
    const SymmetryContext& ctx,
    const symmetry_rspace_sector_stars_t& sector_stars,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const std::vector<int>& atom_nb)
{
    // Union of the irreducible keys over the four channels. Under a spin
    // mixing operation every channel contributes to every output channel, so
    // the union is the complete set of blocks that must be visited.
    std::set<std::pair<int, std::pair<int, std::array<int, 3>>>> ir_keys;
    for (const auto& channel : channels_ir)
    {
        for (const auto& i_entry : channel)
        {
            for (const auto& jr_entry : i_entry.second)
            {
                ir_keys.emplace(i_entry.first, jr_entry.first);
            }
        }
    }

    std::array<symmetry_rspace_block_map_t, 4> channels_full;
    for (const auto& key : ir_keys)
    {
        const auto ir_I = static_cast<atom_t>(key.first);
        const auto ir_J = static_cast<atom_t>(key.second.first);
        const Vector3_Order<int> ir_R{
            key.second.second[0], key.second.second[1], key.second.second[2]};
        const auto pair_iter = sector_stars.find({ir_I, ir_J});
        if (pair_iter == sector_stars.end() || pair_iter->second.count(ir_R) == 0)
        {
            std::ostringstream oss;
            oss << "Failed to match a symmetry-filtered spinor block with the"
                << " irreducible-sector restore map for I=" << ir_I
                << " J=" << ir_J << " R=(" << ir_R.x << "," << ir_R.y << ","
                << ir_R.z << ")";
            throw LIBRPA_RUNTIME_ERROR(oss.str());
        }

        const int nao_I = atom_nb.at(ir_I);
        const int nao_J = atom_nb.at(ir_J);

        const auto block_at = [&channels_ir, &key](std::size_t channel) -> const ComplexMatrix*
        {
            const auto i_iter = channels_ir[channel].find(key.first);
            if (i_iter == channels_ir[channel].end()) return nullptr;
            const auto jr_iter = i_iter->second.find(key.second);
            return jr_iter == i_iter->second.end() ? nullptr : &jr_iter->second;
        };

        for (const auto& restore_member : pair_iter->second.at(ir_R))
        {
            const auto& op =
                resolve_symmetry_rspace_restore_member_spin_operation(ctx, restore_member);
            const int full_I = static_cast<int>(restore_member.full_atom_pair.first);
            const int full_J = static_cast<int>(restore_member.full_atom_pair.second);
            const std::array<int, 3> full_R{
                restore_member.full_R.x, restore_member.full_R.y, restore_member.full_R.z};
            const auto scatter = [&channels_full, full_I, full_J, &full_R](
                                     std::size_t channel, ComplexMatrix&& block)
            {
                auto& target = channels_full[channel][full_I][{full_J, full_R}];
                if (target.nr != 0)
                {
                    throw LIBRPA_RUNTIME_ERROR(
                        "Duplicate full-sector spinor block appears during symmetry restore");
                }
                target = std::move(block);
            };

            const auto orbit = [&ctx, &wfc_layouts, &restore_member, ir_I, ir_J](
                                   std::size_t spatial_id, const ComplexMatrix& block)
            {
                (void)spatial_id;  // resolved per member, not per spatial_id
                return rotate_symmetry_rspace_block(
                    ctx, wfc_layouts, restore_member.isym, ir_I, ir_J, block);
            };

            if (op.spin_source == SymmetrySpinActionSource::Identity && !op.antiunitary &&
                op.spin_u == SymmetrySpinOperation{}.spin_u)
            {
                // Fast path: channels evolve independently and absent channels
                // stay absent, identical to the legacy per-channel restore.
                for (std::size_t channel = 0; channel != 4; ++channel)
                {
                    const ComplexMatrix* block = block_at(channel);
                    if (block == nullptr) continue;
                    scatter(channel, orbit(op.spatial_id, *block));
                }
                continue;
            }

            // Spin mixing or antiunitary: zero-fill absent channels, then the
            // four-block kernel (SU(2) mixing and, for eta = 1, the Theta
            // remap) populates all four output channels.
            SpinorBlocks4<ComplexMatrix> blocks_in;
            {
                ComplexMatrix* slots[4] = {&blocks_in.b00, &blocks_in.b01,
                                           &blocks_in.b10, &blocks_in.b11};
                for (std::size_t channel = 0; channel != 4; ++channel)
                {
                    const ComplexMatrix* block = block_at(channel);
                    if (block != nullptr)
                    {
                        *slots[channel] = *block;
                    }
                    else
                    {
                        slots[channel]->create(nao_I, nao_J);
                    }
                }
            }
            auto blocks_out = transform_spinor_bilinear(
                op, blocks_in, orbit, BilinearConvention::SourceToTarget_DXDdag);
            scatter(0, std::move(blocks_out.b00));
            scatter(1, std::move(blocks_out.b01));
            scatter(2, std::move(blocks_out.b10));
            scatter(3, std::move(blocks_out.b11));
        }
    }
    return channels_full;
}

void validate_spin_operations_for_storage(
    const SymmetryContext& ctx,
    const int n_spins,
    const int n_spinor,
    const double tol)
{
    if (ctx.spin_operations.empty() || n_spinor >= 2)
    {
        return;  // legacy ordinary/grey input, or spinor storage accepts all
    }
    for (std::size_t iop = 0; iop != ctx.spin_operations.size(); ++iop)
    {
        const auto& op = ctx.spin_operations[iop];
        if (n_spins == 2)
        {
            const auto action =
                classify_collinear_action_effective(op.spin_u, op.antiunitary, tol);
            if (action != CollinearChannelAction::Keep)
            {
                std::ostringstream oss;
                oss << "Spin symmetry operation " << iop
                    << (action == CollinearChannelAction::Swap
                            ? " exchanges the collinear spin channels"
                            : " is a genuine spinor rotation")
                    << " and cannot be represented on collinear two-channel storage;"
                    << " use spinor (n_spinor = 2) wave functions for this"
                    << " magnetic/spin-space group";
                throw LIBRPA_RUNTIME_ERROR(oss.str());
            }
        }
        else
        {
            // Scalar storage: only U_s = +-I (up to tolerance) is meaningful.
            const bool identity_spin =
                std::abs(std::norm(op.spin_u[0]) - 1.0) < tol
                && std::abs(op.spin_u[1]) < tol
                && std::abs(op.spin_u[2]) < tol
                && std::abs(std::norm(op.spin_u[3]) - 1.0) < tol
                && std::abs(op.spin_u[0] - op.spin_u[3]) < tol;
            if (!identity_spin)
            {
                std::ostringstream oss;
                oss << "Spin symmetry operation " << iop
                    << " carries a non-identity spin rotation and is meaningless on"
                    << " scalar (spinless) storage";
                throw LIBRPA_RUNTIME_ERROR(oss.str());
            }
        }
    }
}

}  // namespace librpa_int
