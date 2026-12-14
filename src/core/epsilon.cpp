#include "epsilon.h"
#include "gw_reproducibility.h"
#include <math.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <exception>
#include <iomanip>
#include <iterator>
#include <limits>
#include <numeric>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <valarray>

#include "../io/fs.h"
#include "../io/global_io.h"
#include "../io/stl_io_helper.h"
#include "../math/lapack_connector.h"
#include "../math/matrix_m.h"
#include "../math/scalapack_connector.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../math/utils_matrix_mpi.h"
#include "../math/vector3_order.h"
#include "../utils/base_utility.h"
#include "../utils/constants.h"
#include "../utils/libri_utils.h"
#include "../utils/profiler.h"
#include "../utils/utils_mem.h"
#include "symmetry_context.h"
#include "atom.h"
#include "atomic_basis.h"
#include "librpa_enums.h"
#include "pbc.h"
#include "utils_atomic_basis_blacs.h"

#include "../math/la_connector.h"
#ifdef LIBRPA_USE_DDLA
#include <ddla/ddla_vector.h>
#endif
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
#include <ddla/ddla.h>
#endif

#ifdef LIBRPA_USE_LIBRI
#include <RI/comm/mix/Communicate_Tensors_Map_Judge.h>
#include <RI/global/Tensor.h>

using RI::Tensor;
using RI::Communicate_Tensors_Map_Judge::comm_map2_first;
#endif

using std::map;
using std::vector;

namespace librpa_int {

bool strict_2d_complete_wc_requested(const bool replace_w_head, const int option_dielect_func,
                                     const bool use_2d_dielectric)
{
    return replace_w_head && option_dielect_func == 3 && use_2d_dielectric;
}

void validate_strict_2d_complete_wc_runtime(const bool strict_2d_requested,
                                            const bool headwing_data_available,
                                            const bool strict_2d_metadata_configured)
{
    if (!strict_2d_requested) return;
    if (!headwing_data_available)
        throw std::logic_error(
            "strict 2D complete-Wc was requested but analytic head/wing data are unavailable");
    if (!strict_2d_metadata_configured)
        throw std::logic_error(
            "strict 2D complete-Wc requires producer monopole metadata; "
            "use the standalone reader-v1 driver");
}

bool use_strict_2d_complete_wc_gamma_route(const bool replace_w_head,
                                           const int option_dielect_func,
                                           const bool use_2d_dielectric,
                                           const bool gamma_point,
                                           const bool headwing_data_available)
{
    return strict_2d_complete_wc_requested(replace_w_head, option_dielect_func,
                                           use_2d_dielectric)
           && gamma_point && headwing_data_available;
}

using abf_qspace_complex_block_map_t =
    atom_mapping<std::map<Vector3_Order<double>, matrix_m<std::complex<double>>>>::pair_t_old;
using abf_rspace_complex_block_map_t =
    atom_mapping<std::map<Vector3_Order<int>, matrix_m<std::complex<double>>>>::pair_t_old;
using abf_rspace_dense_block_map_t =
    std::map<atom_t, std::map<atom_t, std::map<Vector3_Order<int>, ComplexMatrix>>>;

template <class T>
static std::vector<double> compute_gamma_s_head_vector_impl(
    const AtomicBasis &basis, const matrix_m<T> &coulomb,
    const ArrayDesc *desc)
{
    if (!basis.has_l_shells())
        throw LIBRPA_RUNTIME_ERROR("Gamma s-head correction requires auxiliary l-shell metadata");
    const int n = as_int(basis.nb_total);
    if ((desc && (desc->m() != n || desc->n() != n
                  || coulomb.nr() != desc->m_loc() || coulomb.nc() != desc->n_loc()))
        || (!desc && (coulomb.nr() != n || coulomb.nc() != n)))
        throw LIBRPA_RUNTIME_ERROR("Gamma s-head Coulomb matrix and basis dimensions differ");

    std::vector<int> indices;
    for (int atom = 0; atom < as_int(basis.n_atoms); ++atom)
    {
        int offset = as_int(basis.get_global_index(atom, 0));
        for (const int l : basis.get_l_shells(atom))
        {
            if (l == 0) indices.push_back(offset);
            offset += 2 * l + 1;
        }
    }
    const int ns = as_int(indices.size());
    if (ns == 0)
        throw LIBRPA_RUNTIME_ERROR("Gamma s-head correction requires at least one s auxiliary");
    // ponytail: replicate only the small s block; use distributed diagonalization
    // if its O(ns^2) storage or O(ns^3) solve becomes significant.
    if (indices.size() > as_size(std::numeric_limits<int>::max()) / indices.size())
        throw LIBRPA_RUNTIME_ERROR("Gamma s-Coulomb block exceeds the LAPACK/MPI count limit");
    std::vector<double> block(indices.size() * indices.size(), 0.0);
    for (int j = 0; j < ns; ++j)
    {
        const int jc = desc ? desc->indx_g2l_c(indices[j]) : indices[j];
        if (jc < 0) continue;
        for (int i = 0; i <= j; ++i)
        {
            const int ir = desc ? desc->indx_g2l_r(indices[i]) : indices[i];
            if (ir >= 0) block[i + as_size(j) * ns] = get_real(coulomb(ir, jc));
        }
    }
    if (desc)
        MPI_Allreduce(MPI_IN_PLACE, block.data(), as_int(block.size()), MPI_DOUBLE,
                      MPI_SUM, desc->comm());
    for (const double value : block)
        if (!std::isfinite(value))
            throw LIBRPA_RUNTIME_ERROR("Non-finite Gamma s-Coulomb matrix");

    std::vector<double> eigenvalues(ns);
    double workspace_query = 0.0;
    int info = 0;
    LapackConnector::syev_f('V', 'U', ns, block.data(), ns, eigenvalues.data(),
                            &workspace_query, -1, info);
    if (info != 0)
        throw LIBRPA_RUNTIME_ERROR("Gamma s-Coulomb LAPACK workspace query failed");
    std::vector<double> workspace(as_size(static_cast<int>(workspace_query)));
    LapackConnector::syev_f('V', 'U', ns, block.data(), ns, eigenvalues.data(),
                            workspace.data(), as_int(workspace.size()), info);
    if (info != 0 || !std::isfinite(eigenvalues.back()) || eigenvalues.back() <= 0.0)
        throw LIBRPA_RUNTIME_ERROR("Gamma s-Coulomb diagonalization has no valid positive head mode");
    std::vector<double> head(n, 0.0);
    for (int i = 0; i < ns; ++i)
        head[indices[i]] = block[i + as_size(ns - 1) * ns];
    return head;
}

std::vector<double> compute_gamma_s_head_vector(
    const AtomicBasis &basis, const matrix_m<std::complex<double>> &coulomb,
    const ArrayDesc *desc)
{
    return compute_gamma_s_head_vector_impl(basis, coulomb, desc);
}

template <typename T>
static void dump_blacs_debug_matrix(const bool debug, const std::string &output_dir,
                                    const std::string &file_name, const matrix_m<T> &matrix_local,
                                    const ArrayDesc &matrix_desc, const std::string &comment = "",
                                    const double threshold = 1e-15)
{
    if (!debug) return;
    print_matrix_mm_file_parallel(path_as_directory(output_dir) + file_name, matrix_local,
                                  matrix_desc, comment, threshold, true, true);
}

static bool are_equivalent_symmetry_qpoints(const Vector3_Order<double>& lhs,
                                            const Vector3_Order<double>& rhs,
                                            const double tol = 1e-5)
{
    const auto same_component = [tol](const double lhs_component, const double rhs_component) {
        return std::abs((lhs_component - rhs_component) - std::round(lhs_component - rhs_component))
               < tol;
    };
    return same_component(lhs.x, rhs.x) && same_component(lhs.y, rhs.y)
           && same_component(lhs.z, rhs.z);
}

template <typename QMap>
static typename QMap::const_iterator find_matching_symmetry_qpoint(
    const QMap& q_map,
    const Vector3_Order<double>& q_target)
{
    const auto exact_iter = q_map.find(q_target);
    if (exact_iter != q_map.end())
    {
        return exact_iter;
    }

    return std::find_if(q_map.begin(), q_map.end(), [&q_target](const auto& entry) {
        return are_equivalent_symmetry_qpoints(entry.first, q_target);
    });
}

template <typename QMap>
static typename QMap::const_iterator find_matching_internal_qpoint(
    const QMap& q_map,
    const PeriodicBoundaryData& pbc,
    const Vector3_Order<double>& q_target)
{
    const auto exact_iter = q_map.find(q_target);
    if (exact_iter != q_map.end())
    {
        return exact_iter;
    }
    const Vector3_Order<double> q_target_frac{pbc.latvec * q_target};
    return std::find_if(q_map.begin(), q_map.end(), [&pbc, &q_target_frac](const auto& entry) {
        const Vector3_Order<double> q_current_frac{pbc.latvec * entry.first};
        return are_equivalent_symmetry_qpoints(q_current_frac, q_target_frac);
    });
}

template <typename QVector>
static typename QVector::const_iterator find_matching_symmetry_qpoint_in_sequence(
    const QVector& q_sequence,
    const Vector3_Order<double>& q_target)
{
    const auto exact_iter = std::find(q_sequence.begin(), q_sequence.end(), q_target);
    if (exact_iter != q_sequence.end())
    {
        return exact_iter;
    }

    return std::find_if(q_sequence.begin(), q_sequence.end(), [&q_target](const auto& q_current) {
        return are_equivalent_symmetry_qpoints(q_current, q_target);
    });
}

static std::map<atom_t, size_t> build_atom_nabf_map(const AtomicBasis& basis_abf)
{
    std::map<atom_t, size_t> atom_nabf;
    for (atom_t atom = 0; atom != static_cast<atom_t>(basis_abf.n_atoms); ++atom)
    {
        atom_nabf[atom] = basis_abf[static_cast<int>(atom)];
    }
    return atom_nabf;
}

static ComplexMatrix to_complex_matrix(const matrix_m<std::complex<double>>& mat)
{
    ComplexMatrix complex_mat(mat.nr(), mat.nc());
    for (int row = 0; row < mat.nr(); ++row)
    {
        for (int col = 0; col < mat.nc(); ++col)
        {
            complex_mat(row, col) = mat(row, col);
        }
    }
    return complex_mat;
}

static matrix_m<std::complex<double>> to_row_major_matrix_m(const ComplexMatrix& mat)
{
    return matrix_m<std::complex<double>>(mat.nr, mat.nc, mat.c, MAJOR::ROW);
}

static void add_scaled_complex_matrix(ComplexMatrix& matrix_dst,
                                      const ComplexMatrix& matrix_src,
                                      const std::complex<double>& scale)
{
    if (matrix_dst.nr != matrix_src.nr || matrix_dst.nc != matrix_src.nc)
    {
        throw std::runtime_error("Inconsistent W(R) symmetry block dimensions");
    }
    for (int i = 0; i < matrix_dst.size; ++i)
    {
        matrix_dst.c[i] += matrix_src.c[i] * scale;
    }
}

static librpa_int::symmetry_atom_block_matrix_map_t collect_symmetry_abf_ibz_blocks_for_q(
    const abf_qspace_complex_block_map_t& blocks_by_q,
    const Vector3_Order<double>& q_ibz_internal)
{
    librpa_int::symmetry_atom_block_matrix_map_t blocks_ibz;
    for (const auto& atom_i_pair : blocks_by_q)
    {
        const auto atom_i = atom_i_pair.first;
        for (const auto& atom_j_pair : atom_i_pair.second)
        {
            const auto atom_j = atom_j_pair.first;
            const auto q_iter = find_matching_symmetry_qpoint(atom_j_pair.second, q_ibz_internal);
            if (q_iter != atom_j_pair.second.end())
            {
                blocks_ibz[atom_i][atom_j] = to_complex_matrix(q_iter->second);
            }
        }
    }
    return blocks_ibz;
}

static librpa_int::symmetry_atom_block_matrix_map_t to_ordered_symmetry_blocks(
    const atom_mapping<ComplexMatrix>::pair_t_old& atom_blocks)
{
    librpa_int::symmetry_atom_block_matrix_map_t ordered_blocks;
    for (const auto& atom_i_pair : atom_blocks)
    {
        for (const auto& atom_j_pair : atom_i_pair.second)
        {
            ordered_blocks[atom_i_pair.first][atom_j_pair.first] = atom_j_pair.second;
        }
    }
    return ordered_blocks;
}

static atom_mapping<ComplexMatrix>::pair_t_old to_atom_mapping_blocks(
    librpa_int::symmetry_atom_block_matrix_map_t ordered)
{
    atom_mapping<ComplexMatrix>::pair_t_old result;
    for (auto& [i, rights] : ordered)
        for (auto& [j, block] : rights)
            result[i][j] = std::move(block);
    return result;
}

static std::set<std::pair<atom_t, atom_t>> collect_local_target_atom_pairs_from_qspace(
    const abf_qspace_complex_block_map_t& blocks_by_q)
{
    std::set<std::pair<atom_t, atom_t>> target_atom_pairs;
    for (const auto& atom_i_pair : blocks_by_q)
    {
        for (const auto& atom_j_pair : atom_i_pair.second)
        {
            if (!atom_j_pair.second.empty())
            {
                target_atom_pairs.insert({atom_i_pair.first, atom_j_pair.first});
            }
        }
    }
    return target_atom_pairs;
}

static std::vector<int> build_symmetry_atom_offsets(const std::map<atom_t, size_t>& atom_nabf)
{
    std::vector<int> offsets(atom_nabf.size() + 1, 0);
    for (std::size_t atom = 0; atom < atom_nabf.size(); ++atom)
    {
        offsets[atom + 1] = offsets[atom]
                            + static_cast<int>(atom_nabf.at(static_cast<atom_t>(atom)));
    }
    return offsets;
}

ComplexMatrix build_dense_symmetry_hermitian_matrix_from_local_blocks(
    const librpa_int::symmetry_atom_block_matrix_map_t &local_blocks,
    const std::map<atom_t, size_t> &atom_nabf, const bool hermitize_diagonal_atom_blocks)
{
    const auto offsets = build_symmetry_atom_offsets(atom_nabf);
    ComplexMatrix dense(offsets.back(), offsets.back());
    for (const auto& atom_i_pair : local_blocks)
    {
        const int row_offset = offsets.at(static_cast<std::size_t>(atom_i_pair.first));
        const int expected_nrows = static_cast<int>(atom_nabf.at(atom_i_pair.first));
        for (const auto& atom_j_pair : atom_i_pair.second)
        {
            const int col_offset = offsets.at(static_cast<std::size_t>(atom_j_pair.first));
            const int expected_ncols = static_cast<int>(atom_nabf.at(atom_j_pair.first));
            const auto& block = atom_j_pair.second;
            if (block.nr != expected_nrows || block.nc != expected_ncols)
            {
                std::ostringstream oss;
                oss << "Dense W(q) symmetry restore block dimension mismatch for atom pair ("
                    << atom_i_pair.first << "," << atom_j_pair.first << "): block=" << block.nr
                    << "x" << block.nc << ", expected=" << expected_nrows << "x"
                    << expected_ncols;
                throw std::runtime_error(oss.str());
            }
            for (int row = 0; row < block.nr; ++row)
            {
                for (int col = 0; col < block.nc; ++col)
                {
                    auto value = block(row, col);
                    if (hermitize_diagonal_atom_blocks && atom_i_pair.first == atom_j_pair.first)
                    {
                        // The ordinary chi0 collection path Hermitizes diagonal
                        // atom blocks before ScaLAPACK.  Apply that contract only
                        // for the symmetry chi0 path: generic W(q) star members
                        // may instead obey the q <-> -q conjugation relation.
                        value = (value + std::conj(block(col, row))) * 0.5;
                    }
                    dense(row_offset + row, col_offset + col) = value;
                    if (atom_i_pair.first != atom_j_pair.first)
                    {
                        dense(col_offset + col, row_offset + row) = std::conj(value);
                    }
                }
            }
        }
    }
    return dense;
}

static std::set<atpair_t> required_symmetry_source_pairs(
    const MpiCommHandler& comm, const SymmetryKStar& star, const Vector3_Order<double>& q_frac,
    std::set<atpair_t>& targets, bool expand_star)
{
    std::set<atpair_t> sources;
    std::string error;
    try
    {
        if (expand_star) targets = build_symmetry_upper_atom_pair_closure(star, targets);
        sources = symmetry_ibz_source_pairs(star, q_frac, targets);
    }
    catch (const std::exception& ex)
    {
        error = ex.what();
    }
    // Empty owners must see a bad permutation before peers enter the exchange.
    check_chi0_collective_error(comm, error);
    return sources;
}

// Collect additive contributions only for the upper atom pairs consumed by this rank.
template <class Blocks>
static symmetry_atom_block_matrix_map_t gather_symmetry_ibz_blocks_collective(
    const MpiCommHandler& comm, const Blocks& blocks, const std::map<atom_t, size_t>& sizes,
    const std::set<atpair_t>& required)
{
    symmetry_atom_block_matrix_map_t result;
    int invalid = 0;
    for (const auto& [i, n] : sizes)
        invalid |= n && n > as_size(std::numeric_limits<int>::max()) / n;
    for (const auto& [i, j] : required)
        invalid |= !sizes.count(i) || !sizes.count(j);
    for (const auto& [i, rights] : blocks)
        for (const auto& [j, block] : rights)
            invalid |= !sizes.count(i) || !sizes.count(j) ||
                       sizes.at(i) != as_size(block.nr) || sizes.at(j) != as_size(block.nc);
    MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, comm.comm);
    if (invalid) throw LIBRPA_RUNTIME_ERROR("Incompatible symmetry atom-block shape");

    // Match the original dense assembly if both orientations occur on one rank.
    const auto source = [&](atom_t i, atom_t j, bool& adjoint) -> const ComplexMatrix* {
        const auto lower = blocks.find(j);
        if (i != j && lower != blocks.end() && lower->second.count(i))
        {
            adjoint = true;
            return &lower->second.at(i);
        }
        adjoint = false;
        const auto upper = blocks.find(i);
        return upper != blocks.end() && upper->second.count(j) ? &upper->second.at(j) : nullptr;
    };
#ifdef LIBRPA_USE_LIBRI
    std::map<atpair_t, RI::Tensor<cplxdb>> send;
    for (const auto& [left, rights] : blocks)
        for (const auto& [right, block] : rights)
        {
            const atpair_t pair = std::minmax(left, right);
            if (send.count(pair)) continue;
            bool adjoint;
            const auto* input = source(pair.first, pair.second, adjoint);
            RI::Tensor<cplxdb> tensor({sizes.at(pair.first), sizes.at(pair.second)});
            if (adjoint)
                for (int row = 0; row < input->nr; ++row)
                    for (int col = 0; col < input->nc; ++col)
                        tensor(col, row) = std::conj((*input)(row, col));
            else
                std::copy_n(input->c, input->size, tensor.ptr());
            send.emplace(pair, std::move(tensor));
        }
    const auto received = RI::Communicate_Tensors_Map_Judge::comm_map(comm.comm, send, required);
    for (const auto& pair : required)
    {
        auto& block = result[pair.first][pair.second];
        block.create(as_int(sizes.at(pair.first)), as_int(sizes.at(pair.second)));
        const auto it = received.find(pair);
        if (it != received.end()) std::copy_n(it->second.ptr(), block.size, block.c);
    }
#else
    // The standalone Fourier interface is also built without LibRI.
    for (const auto& [i, ni] : sizes)
        for (const auto& [j, nj] : sizes)
        {
            if (i > j) continue;
            ComplexMatrix block(as_int(ni), as_int(nj));
            bool adjoint;
            if (const auto* input = source(i, j, adjoint))
                block = adjoint ? transpose(*input, true) : *input;
            MPI_Allreduce(MPI_IN_PLACE, block.c, block.size, MPI_DOUBLE_COMPLEX, MPI_SUM, comm.comm);
            if (required.count({i, j})) result[i][j] = std::move(block);
        }
#endif
    return result;
}

static abf_rspace_dense_block_map_t allocate_symmetry_full_wr_storage(
    const std::set<std::pair<atom_t, atom_t>>& target_atom_pairs,
    const std::vector<Vector3_Order<int>>& Rlist,
    const std::map<atom_t, size_t>& atom_nabf)
{
    abf_rspace_dense_block_map_t blocks_by_R_dense;
    for (const auto& atom_pair : target_atom_pairs)
    {
        const auto atom_i = atom_pair.first;
        const auto atom_j = atom_pair.second;
        const int n_i = static_cast<int>(atom_nabf.at(atom_i));
        const int n_j = static_cast<int>(atom_nabf.at(atom_j));
        for (const auto& R : Rlist)
        {
            blocks_by_R_dense[atom_i][atom_j][R] = ComplexMatrix(n_i, n_j);
        }
    }
    return blocks_by_R_dense;
}

static abf_rspace_complex_block_map_t convert_dense_rspace_blocks_to_row_major(
    const abf_rspace_dense_block_map_t& dense_blocks)
{
    abf_rspace_complex_block_map_t row_major_blocks;
    for (const auto& atom_i_pair : dense_blocks)
    {
        for (const auto& atom_j_pair : atom_i_pair.second)
        {
            for (const auto& R_block : atom_j_pair.second)
            {
                row_major_blocks[atom_i_pair.first][atom_j_pair.first][R_block.first] =
                    to_row_major_matrix_m(R_block.second);
            }
        }
    }
    return row_major_blocks;
}

static std::complex<double> build_ft_wq_phase(const PeriodicBoundaryData& pbc,
                                              const Vector3_Order<double>& q_internal,
                                              const Vector3_Order<int>& R)
{
    const auto q_frac = pbc.latvec * q_internal;
    const double ang = -(q_frac * R) * TWO_PI;
    return std::complex<double>(std::cos(ang), std::sin(ang))
           / static_cast<double>(pbc.get_n_cells_bvk());
}

static bool symmetry_qstar_wr_uses_full_grid_kpoints(
    const librpa_int::SymmetryContext& ctx,
    const PeriodicBoundaryData& pbc)
{
    // Decided by exact list lengths, so a reader that exports every SCF k-point
    // and a reader that exports the irreducible list take the same path here;
    // nothing depends on which program produced the input.
    return librpa_int::classify_kpoint_input_form(ctx, pbc)
           == librpa_int::KPointInputForm::FullGrid;
}

static bool can_use_symmetry_qstar_wr_restore(
    const librpa_int::SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& abf_layouts,
    const std::map<atom_t, size_t>& atom_nabf,
    const PeriodicBoundaryData& pbc)
{
    if (!librpa_int::symmetry_species_layouts_match_atom_counts(
            abf_layouts, ctx.atom_to_type, atom_nabf))
    {
        return false;
    }
    if (!ctx.available || ctx.kstars.empty() || ctx.rspace_operations.empty()
        || ctx.atom_to_type.size() != atom_nabf.size()
        || ctx.input_coord_frac.size() != atom_nabf.size()
        || ctx.count_kstar_members() != static_cast<std::size_t>(pbc.get_n_cells_bvk()))
    {
        return false;
    }
    // `generate_kstar_grid_mapping` sizes the mapping to this k list and throws
    // when a k-star is unmatched, so this single invariant states that the
    // mapping belongs to the k list the caller passed.
    return ctx.kstar_grid_mapping.size() == pbc.kfrac_list.size();
}

/// @brief Select the grid-mapping entry that carries each k-star's representative q-point.
///
/// Both k-point forms reduce to the same output: one entry per k-star.  A reduced
/// list already has that layout, so its mapping is used as it stands.  A full list
/// repeats each star once per member, so the recorded representative is selected
/// from the same builder that the chi0 and EXX restores use.
static std::vector<const librpa_int::SymmetryKStarGridMappingEntry*>
select_symmetry_qstar_wr_star_entries(
    const librpa_int::SymmetryContext& ctx,
    const PeriodicBoundaryData& pbc)
{
    std::vector<const librpa_int::SymmetryKStarGridMappingEntry*> star_entries;
    if (librpa_int::classify_kpoint_input_form(ctx, pbc)
        == librpa_int::KPointInputForm::Reduced)
    {
        star_entries.reserve(ctx.kstar_grid_mapping.size());
        for (const auto& entry : ctx.kstar_grid_mapping)
        {
            star_entries.push_back(&entry);
        }
        return star_entries;
    }

    const auto representative_indices =
        librpa_int::build_symmetry_full_grid_kstar_representative_indices(ctx, pbc.kfrac_list);
    if (representative_indices.size() != ctx.kstars.size())
    {
        throw LIBRPA_RUNTIME_ERROR(
            "Full-grid k-point input has no usable k-star representatives");
    }
    star_entries.reserve(ctx.kstars.size());
    for (std::size_t istar = 0; istar != ctx.kstars.size(); ++istar)
    {
        const int iq_rep = representative_indices[istar];
        const auto entry_iter = std::find_if(
            ctx.kstar_grid_mapping.cbegin(), ctx.kstar_grid_mapping.cend(),
            [istar, iq_rep](const librpa_int::SymmetryKStarGridMappingEntry& entry) {
                return entry.star_list_index == static_cast<int>(istar) && entry.iq_ibz == iq_rep;
            });
        if (entry_iter == ctx.kstar_grid_mapping.cend())
        {
            throw LIBRPA_RUNTIME_ERROR(
                "Full-grid k-point input is missing a representative in the k-star grid mapping");
        }
        star_entries.push_back(&(*entry_iter));
    }
    return star_entries;
}

static bool can_symmetrize_symmetry_chi0_ibz_blocks(
    const librpa_int::SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& abf_layouts,
    const std::map<atom_t, size_t>& atom_nabf,
    const PeriodicBoundaryData& pbc)
{
    if (!librpa_int::symmetry_species_layouts_match_atom_counts(
            abf_layouts, ctx.atom_to_type, atom_nabf))
    {
        return false;
    }
    return ctx.available
           && !ctx.kstars.empty()
           && ctx.kstars.size() == pbc.kfrac_list.size()
           && ctx.atom_to_type.size() == atom_nabf.size()
           && ctx.input_coord_frac.size() == atom_nabf.size();
}

static atom_mapping<ComplexMatrix>::pair_t_old symmetrize_symmetry_chi0_ibz_blocks_if_needed(
    const MpiCommHandler& comm_h, const SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& abf_layouts,
    const atom_mapping<ComplexMatrix>::pair_t_old& blocks_ibz,
    const Vector3_Order<double>& q, const PeriodicBoundaryData& pbc,
    const std::map<atom_t, size_t>& atom_nabf, std::set<atpair_t> local_pairs)
{
    const auto it = find_matching_symmetry_qpoint_in_sequence(pbc.klist, q);
    if (it == pbc.klist.end())
    {
        if (comm_h.nprocs == 1) return blocks_ibz;
        return to_atom_mapping_blocks(gather_symmetry_ibz_blocks_collective(
            comm_h, blocks_ibz, atom_nabf, local_pairs));
    }
    const auto& q_frac = pbc.kfrac_list.at(std::distance(pbc.klist.cbegin(), it));
    if (comm_h.nprocs == 1)
        return to_atom_mapping_blocks(symmetrize_symmetry_ibz_kspace_operator_blocks(
            ctx, abf_layouts, q_frac, to_ordered_symmetry_blocks(blocks_ibz), atom_nabf));

    const auto& star = find_symmetry_kstar_for_ibz_kpoint(ctx, q_frac);
    auto received = gather_symmetry_ibz_blocks_collective(comm_h, blocks_ibz, atom_nabf,
        required_symmetry_source_pairs(comm_h, star, q_frac, local_pairs, false));
    return to_atom_mapping_blocks(symmetrize_symmetry_ibz_kspace_operator_blocks(
        ctx, abf_layouts, q_frac, received, atom_nabf, &local_pairs));
}

static abf_rspace_complex_block_map_t accumulate_symmetry_full_wr_from_ibz_q(
    const MpiCommHandler& comm_h,
    const librpa_int::SymmetryContext& ctx,
    const std::vector<SpeciesBasisLayout>& abf_layouts,
    const abf_qspace_complex_block_map_t& Wc_q,
    const PeriodicBoundaryData& pbc,
    const std::vector<Vector3_Order<int>>& Rlist,
    const std::map<atom_t, size_t>& atom_nabf)
{
    const auto local_target_pairs = collect_local_target_atom_pairs_from_qspace(Wc_q);
    if (ctx.kstar_grid_mapping.empty())
    {
        return {};
    }
    auto blocks_by_R_full =
        allocate_symmetry_full_wr_storage(local_target_pairs, Rlist, atom_nabf);
    const auto full_grid_member_targets =
        build_symmetry_full_grid_kstar_member_kfrac_targets(ctx, pbc.kfrac_list);
    const bool use_full_grid_member_targets =
        full_grid_member_targets.size() == ctx.kstars.size();

    // One entry per k-star, whichever k-point form the reader supplied.
    std::vector<const SymmetryKStarGridMappingEntry*> star_entries =
        select_symmetry_qstar_wr_star_entries(ctx, pbc);
    if (star_entries.size() != ctx.kstars.size())
    {
        throw LIBRPA_RUNTIME_ERROR(
            "K-star grid mapping does not provide one representative per k-star");
    }

    std::size_t stars_without_blocks = 0;
    for (const auto* star_entry : star_entries)
    {
        const auto& star_mapping = *star_entry;
        const auto& star = ctx.kstars.at(static_cast<std::size_t>(star_mapping.star_list_index));

        const auto q_ibz_internal = pbc.klist.at(static_cast<std::size_t>(star_mapping.iq_ibz));
        const auto q_ibz_frac = pbc.kfrac_list.at(static_cast<std::size_t>(star_mapping.iq_ibz));
        const auto blocks_ibz_local =
            collect_symmetry_abf_ibz_blocks_for_q(Wc_q, q_ibz_internal);
        // A globally absent representative must not be mistaken for zero-filled pairs.
        const int has_local_blocks = blocks_ibz_local.empty() ? 0 : 1;
        int has_blocks = 0;
        comm_h.allreduce(&has_local_blocks, &has_blocks, 1, MPI_MAX);
        if (has_blocks == 0)
        {
            // No rank holds a block for this representative, so the star is
            // dropped from `W(R)` and nothing else reports it.
            ++stars_without_blocks;
            continue;
        }
        auto rotation_atom_pairs = local_target_pairs;
        const auto required = required_symmetry_source_pairs(comm_h, star, q_ibz_frac,
                                                              rotation_atom_pairs, true);
        auto blocks_ibz = comm_h.nprocs == 1 ? blocks_ibz_local :
            gather_symmetry_ibz_blocks_collective(comm_h, blocks_ibz_local, atom_nabf, required);
        if (local_target_pairs.empty()) continue;
        blocks_ibz = librpa_int::symmetrize_symmetry_ibz_kspace_operator_blocks(
            ctx, abf_layouts, q_ibz_frac, blocks_ibz, atom_nabf, &rotation_atom_pairs);
        if (star.members.size() != star_mapping.member_q_bz_keys.size())
        {
            throw std::runtime_error(
                "Symmetry q-star mapping is inconsistent with the loaded full-q keys");
        }

        for (std::size_t imember = 0; imember < star.members.size(); ++imember)
        {
            const auto& member = star.members[imember];
            const Vector3_Order<double> raw_q_bz_target_frac =
                use_full_grid_member_targets
                    ? full_grid_member_targets[static_cast<std::size_t>(
                          star_mapping.star_list_index)][imember]
                    : Vector3_Order<double>{pbc.latvec * star_mapping.member_q_bz_keys[imember]};
            const Vector3_Order<double> q_bz_target_frac =
                restrict_fractional_coordinate(raw_q_bz_target_frac);
            librpa_int::symmetry_atom_block_matrix_map_t rotated_blocks;
            try
            {
                rotated_blocks = librpa_int::rotate_symmetry_kspace_operator_blocks(
                    ctx, abf_layouts, member, blocks_ibz, atom_nabf, star.k_ibz,
                    member.time_reversal, &local_target_pairs, &q_bz_target_frac);
            }
            catch (const std::exception& ex)
            {
                std::ostringstream oss;
                oss << "Symmetry irreducible-sector W(q)->W(R) accumulation failed for star="
                    << star.star_index << ", member=" << imember
                    << ", spatial_isym=" << member.spatial_isym
                    << ", time_reversal=" << member.time_reversal
                    << ": " << ex.what();
                throw std::runtime_error(oss.str());
            }

            const Vector3_Order<double> q_internal{q_bz_target_frac * pbc.G};
            for (const auto& atom_i_pair : rotated_blocks)
            {
                for (const auto& atom_j_pair : atom_i_pair.second)
                {
                    for (const auto& R : Rlist)
                    {
                        const auto phase = build_ft_wq_phase(pbc, q_internal, R);
                        add_scaled_complex_matrix(
                            blocks_by_R_full.at(atom_i_pair.first).at(atom_j_pair.first).at(R),
                            atom_j_pair.second, phase);
                    }
                }
            }
        }
    }

    if (stars_without_blocks != 0)
    {
        librpa_int::global::lib_printf_root(
            "K-star restore skipped %zu of %zu k-stars because their representative q-point "
            "carries no Wc(q) block; `W(R)` lacks their screening\n",
            stars_without_blocks, ctx.kstars.size());
    }

    return convert_dense_rspace_blocks_to_row_major(blocks_by_R_full);
}
CorrEnergy compute_RPA_correlation_blacs_2d_gamma_only(Chi0 &chi0, atpair_k_cplx_mat_t &coulmat,
                                                       const std::vector<atpair_t> &local_atpair,
                                                       const BlacsCtxtHandler &blacs_h, bool use_gpu_replace_scalapack,
                                                       const std::string &linear_algorithm)
{
    using librpa_int::ArrayDesc;
    using librpa_int::global::ofs_myid;
    using librpa_int::global::lib_printf;

    CorrEnergy corr;
    if (blacs_h.myid == 0)
    {
        if (use_gpu_replace_scalapack)
            lib_printf("Calculating EcRPA with BLACS GPU 2D gamma_only\n");
        else
            lib_printf("Calculating EcRPA with BLACS/ScaLAPACK 2D gamma_only\n");
    }

    // lib_printf("Calculating EcRPA with BLACS, pid:  %d\n", comm_h.myid);
    const auto &mf = chi0.mf;
    const double CONE = 1.0;
    const int n_abf = chi0.atbasis_abf.nb_total;
    const auto part_range = chi0.atbasis_abf.get_part_range();
    auto nbs_ = chi0.atbasis_abf.get_atom_nbs();
    // std::cout << "n_abf " << n_abf << std::endl;
    // std::cout << "n_atoms " << chi0.atbasis_abf.n_atoms << std::endl;
    // std::cout << "part_range " << part_range[0] << " " << part_range[1] << std::endl;
    // std::cout << "nbs_ " << nbs_[0] << " " << nbs_[1] << std::endl;

    const auto &comm_h = blacs_h.comm_h();
    comm_h.barrier();

    ArrayDesc desc_nabf_nabf(blacs_h);
    // use a square blocksize instead max block, otherwise heev and inversion will complain about illegal parameter
    desc_nabf_nabf.init_square_blk(n_abf, n_abf, 0, 0);
    ArrayDesc desc_nabf_nabf_opt(blacs_h);
    const int nb_opt = std::min(128, desc_nabf_nabf.nb());
    desc_nabf_nabf_opt.init(n_abf, n_abf, nb_opt, nb_opt, 0, 0);
    const auto set_IJ_nabf_nabf = get_necessary_IJ_from_block_2D_sy('U', chi0.atbasis_abf, desc_nabf_nabf);
    const auto s0_s1 = get_s0_s1_for_comm_map2_first(set_IJ_nabf_nabf);
    auto temp_block = init_local_mat<double>(desc_nabf_nabf, MAJOR::COL);
    auto chi0_block = init_local_mat<double>(desc_nabf_nabf_opt, MAJOR::COL);
    auto coul_block = init_local_mat<double>(desc_nabf_nabf_opt, MAJOR::COL);
    auto coul_chi0_block = init_local_mat<double>(desc_nabf_nabf_opt, MAJOR::COL);
    std::vector<int> ipiv(desc_nabf_nabf_opt.m_loc() + desc_nabf_nabf_opt.mb());
    desc_nabf_nabf_opt.set_linear_algorithm(linear_algorithm);
#ifdef LIBRPA_USE_DDLA
    if (linear_algorithm == "ddla" && !use_gpu_replace_scalapack)
        desc_nabf_nabf_opt.set_ddla_handle(blacs_h.ddla_cpu_handle);
#endif

    double* chi0_block_ptr = chi0_block.ptr();
    double* coul_block_ptr = coul_block.ptr();
    double* coul_chi0_block_ptr = coul_chi0_block.ptr();
    int* ipiv_ptr = ipiv.data();
#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
    if(use_gpu_replace_scalapack)
    {
        desc_nabf_nabf_opt.set_ddla_handle(blacs_h.ddla_handle);
        ddla::DDLA_CHECK(ddla::ddlaSetDevice(blacs_h.ddla_handle));
        ddla::DDLA_CHECK(ddla::ddlaMalloc(blacs_h.ddla_handle, (void**)&chi0_block_ptr, chi0_block.size() * sizeof(double)));
        ddla::DDLA_CHECK(ddla::ddlaMalloc(blacs_h.ddla_handle, (void**)&coul_block_ptr, coul_block.size() * sizeof(double)));
        ddla::DDLA_CHECK(ddla::ddlaMalloc(blacs_h.ddla_handle, (void**)&coul_chi0_block_ptr, coul_chi0_block.size() * sizeof(double)));
        ddla::DDLA_CHECK(ddla::ddlaMalloc(blacs_h.ddla_handle, (void**)&ipiv_ptr, ipiv.size() * sizeof(int)));
    }
#endif
    const auto release_gpu_buffers = [&]()
    {
#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
        if (use_gpu_replace_scalapack)
        {
            ddla::DDLA_CHECK(ddla::ddlaFree(blacs_h.ddla_handle, chi0_block_ptr));
            ddla::DDLA_CHECK(ddla::ddlaFree(blacs_h.ddla_handle, coul_block_ptr));
            ddla::DDLA_CHECK(ddla::ddlaFree(blacs_h.ddla_handle, coul_chi0_block_ptr));
            ddla::DDLA_CHECK(ddla::ddlaFree(blacs_h.ddla_handle, ipiv_ptr));
        }
#endif
    };
    const auto &qpts = chi0.active_qpoints();
    complex<double> tot_RPA_energy(0.0, 0.0);
    map<Vector3_Order<double>, complex<double>> cRPA_q;
    if(comm_h.is_root())
        lib_printf("Finish init RPA blacs 2d\n");
#ifdef LIBRPA_USE_LIBRI
    for (const auto &q: qpts)
    {
        coul_block.zero_out();

        int iq = std::distance(qpts.begin(), std::find(qpts.begin(), qpts.end(), q));
        std::array<double, 3> qa = {q.x, q.y, q.z};
        // collect the block elements of coulomb matrices
        {
            double vq_begin = omp_get_wtime();
            // LibRI tensor for communication, release once done
            std::map<int, std::map<std::pair<int, std::array<double, 3>>, Tensor<double>>>
                coul_libri;

            for (const auto& Mu_coulmat: coulmat)
            {
                const auto Mu = Mu_coulmat.first;
                for(const auto& Nu_coulmat : Mu_coulmat.second){
                    const auto Nu = Nu_coulmat.first;
                    const auto &Vq = coulmat.at(Mu).at(Nu).at(q);
                    const auto n_mu = chi0.atbasis_abf.get_atom_nb(Mu);
                    const auto n_nu = chi0.atbasis_abf.get_atom_nb(Nu);
                    matrix tmp_vq_real=(*Vq).real();
                    std::valarray<double> Vq_va(tmp_vq_real.c, Vq->size);
                    auto pvq = std::make_shared<std::valarray<double>>();
                    *pvq = Vq_va;
                    coul_libri[Mu][{Nu, std::array<double, 3>{0,0,0}}] = Tensor<double>({n_mu, n_nu}, pvq);
                    // coulmat.at(Mu).at(Nu).at(q).reset();
                }
            }

            release_free_mem();

            // printf("Finish RPA blacs 2d  vq arr\n");
            double arr_end = omp_get_wtime();
            comm_h.barrier();
            double comm_begin = omp_get_wtime();
            //printf("Begin comm_map2_first  myid: %d\n",comm_h.myid);
            const auto IJq_coul = comm_map2_first(comm_h.comm, coul_libri, s0_s1.first, s0_s1.second);
            double comm_end = omp_get_wtime();
            comm_h.barrier();

            double block_begin = omp_get_wtime();

            collect_block_from_ALL_IJ_Tensor(temp_block, desc_nabf_nabf, chi0.atbasis_abf,
                        qa,true, CONE, IJq_coul, MAJOR::ROW);
            ScalapackConnector::pgemr2d_f(n_abf, n_abf, temp_block.ptr(), 1, 1, desc_nabf_nabf.desc,
                                          coul_block.ptr(), 1, 1, desc_nabf_nabf_opt.desc,
                                          blacs_h.ictxt);
            double block_end = omp_get_wtime();
            printf_comm_coll(comm_h, "Vq Time  myid: %d  arr_time: %f  comm_time: %f   block_time: %f   pair_size: %zu\n",comm_h.myid,arr_end-vq_begin, comm_end-comm_begin, block_end-block_begin,set_IJ_nabf_nabf.size());
            comm_h.barrier();
            double vq_end = omp_get_wtime();

            if(comm_h.myid == 0)
                lib_printf(" | Total vq time: %f  lri_coul: %f   comm_vq: %f   block_vq: %f\n",vq_end-vq_begin, comm_begin-vq_begin,block_begin-comm_begin,vq_end-block_begin);
        }

        double chi_arr_time = 0.0;
        double chi_comm_time = 0.0;
        double chi_2d_time = 0.0;
        for (const auto &freq : chi0.tfg.get_freq_nodes())
        {
            // const auto ifreq = chi0.tfg.get_freq_index(freq);
            const double freq_weight = chi0.tfg.find_freq_weight(freq);
            double pi_freq_begin = omp_get_wtime();
            chi0_block.zero_out();
            {
                double chi_begin_arr = omp_get_wtime();
                std::map<int, std::map<std::pair<int, std::array<double, 3>>, Tensor<double>>>
                    chi0_libri;
                atom_mapping<ComplexMatrix>::pair_t_old chi0_wq;
                if (!chi0.get_chi0_q().empty()) chi0_wq = chi0.get_chi0_q().at(freq).at(q);

                for (const auto &M_Nchi : chi0_wq)
                {
                    const auto &M = M_Nchi.first;
                    const auto n_mu = chi0.atbasis_abf.get_atom_nb(M);
                    for (const auto &N_chi: M_Nchi.second)
                    {
                        const auto &N = N_chi.first;
                        const auto n_nu = chi0.atbasis_abf.get_atom_nb(N);
                        const auto &chi = N_chi.second.real();
                        std::valarray<double> chi_va(chi.c, chi.size);
                        auto pchi = std::make_shared<std::valarray<double>>();
                        *pchi = chi_va;
                        chi0_libri[M][{N, std::array<double, 3>{0, 0, 0}}] =
                            Tensor<double>({n_mu, n_nu}, pchi);
                    }
                }

                // if(comm_h.is_root())
                // {
                //     lib_printf("Begin to clean chi0 !!! \n");
                //     system("free -m");
                //     lib_printf("chi0_freq_q size: %d\n",chi0_wq.size());
                // }
                if (!chi0.get_chi0_q().empty()) chi0.free_chi0_q(freq, q);

                release_free_mem();

                // if(comm_h.is_root())
                // {
                //     lib_printf("After clean chi0 !!! \n");
                //     system("free -m");
                //     lib_printf("chi0_freq_q size: %d\n",chi0_wq.size());
                // }

                comm_h.barrier();
                double chi_end_arr = omp_get_wtime();
                // ofs_myid << "chi0_libri" << endl << chi0_libri;

                const auto IJq_chi0 = comm_map2_first(comm_h.comm, chi0_libri, s0_s1.first, s0_s1.second);
                // ofs_myid << "IJq_chi0" << endl << IJq_chi0;
                double chi_end_comm = omp_get_wtime();

                collect_block_from_ALL_IJ_Tensor_sparse_zero_missing(temp_block, desc_nabf_nabf, chi0.atbasis_abf,
                        qa,true, CONE, IJq_chi0, MAJOR::ROW);
                ScalapackConnector::pgemr2d_f(n_abf, n_abf, temp_block.ptr(), 1, 1, desc_nabf_nabf.desc,
                                              chi0_block.ptr(), 1, 1, desc_nabf_nabf_opt.desc,
                                              blacs_h.ictxt);
                //printf("End collect block myid: %d ifreq: %d   TIME_USED: %f\n",comm_h.myid,ifreq,chi_end_comm-chi_end_arr);
                comm_h.barrier();
                double chi_end_2d = omp_get_wtime();

                chi_arr_time = (chi_end_arr - chi_begin_arr);
                chi_comm_time = (chi_end_comm - chi_end_arr);
                chi_2d_time = (chi_end_2d - chi_end_comm);
            }
#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
            if (use_gpu_replace_scalapack)
            {
                ddla::DDLA_CHECK(ddla::ddlaMemcpy(blacs_h.ddla_handle, chi0_block_ptr, chi0_block.ptr(), chi0_block.size() * sizeof(double)));
                ddla::DDLA_CHECK(ddla::ddlaMemcpy(blacs_h.ddla_handle, coul_block_ptr, coul_block.ptr(), coul_block.size() * sizeof(double)));
            }
#endif
            double pi_begin = omp_get_wtime();
            LaConnector::pgemm(
                'N', 'N', n_abf, n_abf, n_abf, -1.0, coul_block_ptr, 1, 1,
                desc_nabf_nabf_opt, chi0_block_ptr, 1, 1, desc_nabf_nabf_opt,
                0.0, coul_chi0_block_ptr, 1, 1, desc_nabf_nabf_opt);
            double pi_end = omp_get_wtime();
            double trace_pi = 0.0;
            double trace_pi_loc = 0.0;
#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
            if (use_gpu_replace_scalapack)
            {
                ddla::DDLA_CHECK(ddla::ddlaMemcpy(blacs_h.ddla_handle, coul_chi0_block.ptr(), coul_chi0_block_ptr, coul_chi0_block.size() * sizeof(double)));
                ddla::DDLA_CHECK(ddla::ddlaSynchronize(blacs_h.ddla_handle));
            }
#endif
            for (int i = 0; i != n_abf; i++)
            {
                const int ilo = desc_nabf_nabf_opt.indx_g2l_r(i);
                const int jlo = desc_nabf_nabf_opt.indx_g2l_c(i);
                if (ilo >= 0 && jlo >= 0) trace_pi_loc -= coul_chi0_block(ilo, jlo);
            }
            LaConnector::pdam(1.0, coul_chi0_block_ptr, desc_nabf_nabf_opt);
            int info = -1;
            double det_begin = omp_get_wtime();
            LaConnector::pgetrf_bpiv(n_abf, n_abf, coul_chi0_block_ptr, 1, 1, desc_nabf_nabf_opt, ipiv_ptr, info);
            // All ranks in the owning grid must reject incomplete factors,
            // including Release builds where assert checks are disabled.
            int lowest = 0, highest = 0;
            MPI_Allreduce(&info, &lowest, 1, MPI_INT, MPI_MIN, desc_nabf_nabf_opt.comm());
            MPI_Allreduce(&info, &highest, 1, MPI_INT, MPI_MAX, desc_nabf_nabf_opt.comm());
            info = lowest < 0 ? lowest : highest;
            if (info != 0)
            {
                release_gpu_buffers();
                throw std::runtime_error("RPA Gamma LU factorization failed with info=" +
                                         std::to_string(info) +
                                         "; no alternative LU method was attempted");
            }
#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
            if (use_gpu_replace_scalapack)
            {
                ddla::DDLA_CHECK(ddla::ddlaMemcpy(blacs_h.ddla_handle, coul_chi0_block.ptr(), coul_chi0_block_ptr, coul_chi0_block.size() * sizeof(double)));
                ddla::DDLA_CHECK(ddla::ddlaSynchronize(blacs_h.ddla_handle));
            }
#endif
            double trf_end = omp_get_wtime();

            double ln_det_loc = 0.0;
            double ln_det = 0.0;

            for (int ig = 0; ig != n_abf; ig++)
            {
                int locr = desc_nabf_nabf_opt.indx_g2l_r(ig);
                int locc = desc_nabf_nabf_opt.indx_g2l_c(ig);
                if (locr >= 0 && locc >= 0)
                {
                    double tmp_ln_det;
                    if (coul_chi0_block(locr, locc) > 0)
                    {
                        tmp_ln_det = std::log(coul_chi0_block(locr, locc));
                    }
                    else
                    {
                        tmp_ln_det = std::log(-coul_chi0_block(locr, locc));
                    }
                    ln_det_loc += tmp_ln_det;
                }
            }

            MPI_Allreduce(&ln_det_loc, &ln_det, 1, MPI_DOUBLE, MPI_SUM, desc_nabf_nabf_opt.comm());
            //printf("End det  myid: %d ifreq: %d \n",comm_h.myid,ifreq);
            double det_end = omp_get_wtime();
            comm_h.barrier();
            MPI_Allreduce(&trace_pi_loc, &trace_pi, 1, MPI_DOUBLE, MPI_SUM, comm_h.comm);
            double pi_freq_end = omp_get_wtime();

            if(comm_h.myid==0)
            {
                lib_printf("| TIME of DET-freq-q:  %f,  q: ( %f, %f, %f)  TOT: %f  CHI_arr: %f  CHI_comm: %f, CHI_2d: %f, Pi: %f, Det: %f\n",freq, q.x,q.y,q.z,pi_freq_end-pi_freq_begin, chi_arr_time,chi_comm_time,chi_2d_time,pi_end-pi_begin,det_end-pi_end);
                complex<double> rpa_for_omega_q = complex<double>(trace_pi + ln_det);
                const auto qweight = chi0.q_weight(q);
                cRPA_q[q] += rpa_for_omega_q * freq_weight * qweight / TWO_PI;//!check
                tot_RPA_energy += rpa_for_omega_q * freq_weight * qweight / TWO_PI;
            }
        }
    }
    release_gpu_buffers();
#else
    throw std::logic_error("need compilation with LibRI");
#endif
    if(comm_h.myid==0)
    {
        for (auto &q_crpa : cRPA_q)
        {
            corr.qcontrib[q_crpa.first] = q_crpa.second;
        }
    }
    comm_h.barrier();
    corr.value = tot_RPA_energy;

    corr.etype = CorrEnergy::type::RPA;
    return corr;
}

CorrEnergy compute_RPA_correlation_blacs_2d(Chi0 &chi0, atpair_k_cplx_mat_t &coulmat,
                                            const vector<atpair_t> &local_atpair,
                                            const BlacsCtxtHandler &blacs_h,
                                            const RpaHeadwingSettings &headwing_settings,
                                            diele_func *df_headwing)
{
    using librpa_int::global::ofs_myid;
    using librpa_int::global::lib_printf;
    using librpa_int::global::profiler;

    profiler.start("compute_RPA_correlation_blacs_2d");

    const auto &comm_h = blacs_h.comm_h();
    printf_comm_root(comm_h, "Begin to compute_RPA_correlation_blacs_2d\n");
    release_free_mem();
    CorrEnergy corr;
    if (comm_h.myid == 0)
        lib_printf("Calculating EcRPA with BLACS/ScaLAPACK 2D\n");
    // lib_printf("Calculating EcRPA with BLACS, pid:  %d\n", comm_h.myid);
    // const auto & mf = chi0.mf;
    const int n_abf = chi0.atbasis_abf.nb_total;
    const auto part_range = chi0.atbasis_abf.get_part_range();

    comm_h.barrier();

    ArrayDesc desc_nabf_nabf(blacs_h);
    // use a square blocksize instead max block, otherwise heev and inversion will complain about illegal parameter
    desc_nabf_nabf.init_square_blk(n_abf, n_abf, 0, 0);
    ArrayDesc desc_nabf_nabf_opt(blacs_h);
    const int nb_opt = std::min(128, desc_nabf_nabf.nb());
    desc_nabf_nabf_opt.init(n_abf, n_abf, nb_opt, nb_opt, 0, 0);
    const auto set_IJ_nabf_nabf = get_necessary_IJ_from_block_2D_sy('U', chi0.atbasis_abf, desc_nabf_nabf);
    const auto s0_s1 = get_s0_s1_for_comm_map2_first(set_IJ_nabf_nabf);
    auto temp_block = init_local_mat<complex<double>>(desc_nabf_nabf, MAJOR::COL);
    auto chi0_block = init_local_mat<complex<double>>(desc_nabf_nabf_opt, MAJOR::COL);
    auto coul_block = chi0_block.copy();
    auto coul_eigen_block = chi0_block.copy();
    auto coul_chi0_block = chi0_block.copy();
    desc_nabf_nabf_opt.set_linear_algorithm(headwing_settings.linear_algorithm);
    ArrayDesc desc_headwing_response(blacs_h);
#ifdef LIBRPA_USE_DDLA
    if (headwing_settings.eigensolver_method == "ddla" ||
        headwing_settings.linear_algorithm == "ddla" || headwing_settings.use_gpu_eigensolver)
    {
        auto handle = blacs_h.ddla_cpu_handle;
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
        if (headwing_settings.use_gpu_eigensolver) handle = blacs_h.ddla_handle;
#endif
        desc_nabf_nabf_opt.set_ddla_handle(handle);
    }
#endif
#ifdef LIBRPA_USE_ELPA
    if (headwing_settings.enabled && headwing_settings.eigensolver_method == "elpa")
        desc_nabf_nabf_opt.set_elpa_handle(headwing_settings.use_gpu_eigensolver);
#endif
    matrix_m<std::complex<double>> headwing_response_block;
    // ofs_myid << "Iset Jset " << s0_s1 << endl;
    // ofs_myid << "atpair_unordered_local of myid " << blacs_h.myid << " " << atpair_unordered_local << endl;

    // NOTE: this may change later when q-points are parallelized
    vector<Vector3_Order<double>> qpts(chi0.active_qpoints());
    // const auto &chi0q = chi0.get_chi0_q();
    // for (const auto &qMuNuchi: chi0q.at(chi0.tfg.get_freq_nodes()[0]))
    //     qpts.push_back(qMuNuchi.first);
    ofs_myid << "compute_RPA_correlation_blacs_2d handling qpts: " << qpts.size() << std::endl;
    // return corr;

    complex<double> tot_RPA_energy(0.0, 0.0);
    map<Vector3_Order<double>, complex<double>> cRPA_q;
    if(comm_h.is_root()) lib_printf("Finish init RPA blacs 2d\n");
    comm_h.barrier();
    // ofs_myid << "atpair_unordered_local of myid " << blacs_ctxt_global_h.myid << " " <<
    // atpair_unordered_local << endl;

#ifdef LIBRPA_USE_LIBRI

    for (const auto &q : qpts)
    {
        coul_block.zero_out();

        // int iq = chi0.pbc.get_k_index_full(q);
        std::array<double, 3> qa = {q.x, q.y, q.z};
        // collect the block elements of coulomb matrices
        {
            double vq_begin = omp_get_wtime();
            // LibRI tensor for communication, release once done
            std::map<int, std::map<std::pair<int, std::array<double, 3>>, Tensor<complex<double>>>>
                coul_libri;
            coul_libri.clear();
            ofs_myid << "Initializing coul_libri Tensors" << std::endl;
            for (const auto &Mu_Nu: local_atpair)
            {
                const auto Mu = Mu_Nu.first;
                const auto Nu = Mu_Nu.second;
                // ofs_myid << "myid " << blacs_h.myid << "Mu " << Mu << " Nu " << Nu << endl;
                #ifdef OPEN_TEST_FOR_LU_DECOMPOSITION
                // printf("success before if coulmat.count:%d\n", mpi_comm_global_h.myid);
                #endif
                if (coulmat.count(Mu) == 0 ||
                    coulmat.at(Mu).count(Nu) == 0 ||
                    coulmat.at(Mu).at(Nu).count(q) == 0) continue;
                #ifdef OPEN_TEST_FOR_LU_DECOMPOSITION
                // printf("success after if coulmat.count:%d\n", mpi_comm_global_h.myid);
                #endif
                const auto &Vq = coulmat.at(Mu).at(Nu).at(q);
                const auto n_mu = chi0.atbasis_abf.get_atom_nb(Mu);
                const auto n_nu = chi0.atbasis_abf.get_atom_nb(Nu);
                ofs_myid << "- coul_libri Tensor Mu " << Mu << " Nu " << Nu
                         << " address " << Vq->c << " " << Vq->size << " shape " << n_mu << " x " << n_nu << std::endl;
                std::valarray<complex<double>> Vq_va(Vq->c, Vq->size);
                auto pvq = std::make_shared<std::valarray<complex<double>>>();
                *pvq = Vq_va;
                coul_libri[Mu][{Nu, qa}] = Tensor<complex<double>>({n_mu, n_nu}, pvq);
            }
            ofs_myid << "Done initializing coul_libri Tensors" << std::endl;
            //printf("Finish RPA blacs 2d  vq arr\n");
            double arr_end = omp_get_wtime();
            comm_h.barrier();
            double comm_begin = omp_get_wtime();
            //printf("Begin comm_map2_first  myid: %d\n",comm_h.myid);
            const auto IJq_coul = comm_map2_first(comm_h.comm, coul_libri, s0_s1.first, s0_s1.second);
            double comm_end = omp_get_wtime();
            comm_h.barrier();
            //printf("End vq comm_map2_first  myid: %d   TIME_USED: %f\n",comm_h.myid,comm_end-comm_begin);
            // ofs_myid << "IJq_coul" << endl << IJq_coul;
            //printf("Finish RPA blacs 2d  vq 2d\n");
            double block_begin = omp_get_wtime();
            // for (const auto &IJ: set_IJ_nabf_nabf)
            // {
            //     const auto &I = IJ.first;
            //     const auto &J = IJ.second;
            //     // cout << IJq_coul.at(I).at({J, qa});
            //     collect_block_from_IJ_storage_syhe(
            //         coul_block, desc_nabf_nabf, chi0.atbasis_abf, IJ.first,
            //         IJ.second, true, CONE, IJq_coul.at(I).at({J, qa}).ptr(), MAJOR::ROW);
            //     // lib_printf("myid %d I %d J %d nr %d nc %d\n%s",
            //     //        blacs_h.myid, I, J,
            //     //        coul_block.nr(), coul_block.nc(),
            //     //        str(coul_block).c_str());
            // }

            if (IJq_coul.size() > 0)
            {
                collect_block_from_ALL_IJ_Tensor(temp_block, desc_nabf_nabf, chi0.atbasis_abf,
                                                qa, true, C_ONE, IJq_coul, MAJOR::ROW);
                ScalapackConnector::pgemr2d_f(n_abf, n_abf, temp_block.ptr(), 1, 1, desc_nabf_nabf.desc,
                                              coul_block.ptr(), 1, 1, desc_nabf_nabf_opt.desc,
                                              blacs_h.ictxt);
            }
            double block_end = omp_get_wtime();
            printf_comm_coll(comm_h, "Vq Time  myid: %d  arr_time: %f  comm_time: %f   block_time: %f   pair_size: %zu\n",comm_h.myid,arr_end-vq_begin, comm_end-comm_begin, block_end-block_begin,set_IJ_nabf_nabf.size());
            comm_h.barrier();
            double vq_end = omp_get_wtime();

            if(comm_h.myid == 0)
                lib_printf(" | Total vq time: %f  lri_coul: %f   comm_vq: %f   block_vq: %f\n",vq_end-vq_begin, comm_begin-vq_begin,block_begin-comm_begin,vq_end-block_begin);
        }


        //if(comm_h.is_root())
        //printf("Finish RPA blacs 2d  vq comm\n");
        // char fn[100];
        // sprintf(fn, "coul_iq_%d.mtx", iq);
        // print_matrix_mm_file_parallel(fn, coul_block, desc_nabf_nabf);
        // ofs_myid << str(coul_block);
        // lib_printf("coul_block\n%s", str(coul_block).c_str());
        const bool replace_gamma_headwing =
            headwing_settings.enabled && headwing_settings.option_dielect_func == 3 &&
            is_gamma_point(q);
        matrix_m<std::complex<double>> sqrtveig_blacs;
        int n_nonsingular_headwing = 0;
        if (replace_gamma_headwing)
        {
            if (df_headwing == nullptr)
                throw LIBRPA_RUNTIME_ERROR("RPA head/wing correction requested without headwing data");
            size_t n_singular = 0;
            vec<double> coul_eigenvalues(n_abf);
            const auto compute_sqrt = [&](double* d_A = nullptr, double* d_Z = nullptr,
                                          double* d_scaled = nullptr)
            {
                return LaConnector::power_hemat_la_real(
                    coul_block, desc_nabf_nabf_opt, coul_eigen_block, desc_nabf_nabf_opt,
                    n_singular, coul_eigenvalues.c, 0.5,
                    headwing_settings.sqrt_coulomb_threshold,
                    headwing_settings.use_gpu_eigensolver,
                    headwing_settings.eigensolver_method, d_A, d_Z, d_scaled);
            };
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
            if (headwing_settings.use_gpu_eigensolver)
            {
                const auto handle = desc_nabf_nabf_opt.ddla_handle();
                ddla::DDLA_CHECK(ddla::ddlaSetDevice(handle));
                const size_t count = std::max<size_t>(1, as_size(desc_nabf_nabf_opt.lld()) *
                                                           desc_nabf_nabf_opt.n_loc());
                ddla::vector<double> device_a(handle, count), device_z(handle, count),
                    device_scaled(handle, count);
                sqrtveig_blacs = compute_sqrt(device_a.data(), device_z.data(), device_scaled.data());
            }
            else
#endif
                sqrtveig_blacs = compute_sqrt();
            n_nonsingular_headwing = n_abf - as_int(n_singular);
            if (headwing_settings.rpa_headwing_mode == "qavg")
                df_headwing->wing_mu_to_lambda(sqrtveig_blacs, desc_nabf_nabf_opt,
                                               n_nonsingular_headwing);
            desc_headwing_response.init_square_blk(n_nonsingular_headwing, n_nonsingular_headwing, 0, 0);
            desc_headwing_response.set_linear_algorithm(headwing_settings.linear_algorithm);
#ifdef LIBRPA_USE_DDLA
            desc_headwing_response.set_ddla_handle(desc_nabf_nabf_opt.ddla_handle());
#endif
            headwing_response_block =
                init_local_mat<std::complex<double>>(desc_headwing_response, MAJOR::COL);
        }

        double chi_arr_time = 0.0;
        double chi_comm_time = 0.0;
        double chi_2d_time = 0.0;
        for (const auto &freq: chi0.tfg.get_freq_nodes())
        {
            const auto ifreq = chi0.tfg.get_freq_index(freq);
            const double freq_weight = chi0.tfg.find_freq_weight(freq);
            double pi_freq_begin = omp_get_wtime();
            chi0_block.zero_out();
            {
                double chi_begin_arr = omp_get_wtime();
                std::map<int, std::map<std::pair<int, std::array<double, 3>>, Tensor<complex<double>>>> chi0_libri;
                chi0_libri.clear();
                auto it_freq = chi0.get_chi0_q().find(freq);
                if (it_freq != chi0.get_chi0_q().cend())
                {
                    auto it_fq = it_freq->second.find(q);
                    if (it_fq != it_freq->second.cend())
                    {
                        const auto &chi0_wq = it_fq->second;
                        for (const auto &M_Nchi: chi0_wq)
                        {
                            const auto &M = M_Nchi.first;
                            const auto n_mu = chi0.atbasis_abf.get_atom_nb(M);
                            for (const auto &N_chi: M_Nchi.second)
                            {
                                const auto &N = N_chi.first;
                                const auto n_nu = chi0.atbasis_abf.get_atom_nb(N);
                                const auto &chi = N_chi.second;
                                std::valarray<complex<double>> chi_va(chi.c, chi.size);
                                auto pchi = std::make_shared<std::valarray<complex<double>>>();
                                *pchi = chi_va;
                                chi0_libri[M][{N,qa}] = Tensor<complex<double>>({n_mu, n_nu}, pchi);
                            }
                        }
                        if(comm_h.is_root())
                        {
                            lib_printf("Begin to clean chi0 !!! \n");
                            // display_free_mem();
                            lib_printf("chi0_freq_q size: %d,  freq: %f, q:( %f, %f, %f )\n",chi0_wq.size(),freq, q.x,q.y,q.z );
                        }
                        chi0.free_chi0_q(freq,q);
                    }
                }

                release_free_mem();
                // if(comm_h.is_root())
                // {
                //     lib_printf("After clean chi0 !!! \n");
                //     system("free -m");
                //     lib_printf("chi0_freq_q size: %d\n",chi0_wq.size());
                // }
                comm_h.barrier();
                double chi_end_arr = omp_get_wtime();
                // ofs_myid << "chi0_libri" << endl << chi0_libri;

                const auto IJq_chi0 =
                    comm_map2_first(comm_h.comm, chi0_libri, s0_s1.first, s0_s1.second);
                // ofs_myid << "IJq_chi0" << endl << IJq_chi0;
                double chi_end_comm = omp_get_wtime();
                if (IJq_chi0.size() > 0)
                {
                    collect_block_from_ALL_IJ_Tensor_sparse_zero_missing(temp_block, desc_nabf_nabf, chi0.atbasis_abf,
                                                    qa, true, C_ONE, IJq_chi0, MAJOR::ROW);
                    ScalapackConnector::pgemr2d_f(n_abf, n_abf, temp_block.ptr(), 1, 1, desc_nabf_nabf.desc,
                                                  chi0_block.ptr(), 1, 1, desc_nabf_nabf_opt.desc,
                                                  blacs_h.ictxt);
                }
                comm_h.barrier();
                double chi_end_2d = omp_get_wtime();

                chi_arr_time = (chi_end_arr - chi_begin_arr);
                chi_comm_time = (chi_end_comm - chi_end_arr);
                chi_2d_time = (chi_end_2d - chi_end_comm);
                // char fnc[100];
                // sprintf(fnc, "chi_ifreq_%d_iq_%d.mtx", ifreq, iq);
                // if( ifreq== 0)
                //     print_matrix_mm_file_parallel(fnc, chi0_block, desc_nabf_nabf);
            }

            double pi_begin = omp_get_wtime();
            const bool average_gamma_headwing =
                replace_gamma_headwing && headwing_settings.option_dielect_func == 3 &&
                headwing_settings.rpa_headwing_mode == "qavg";
            const bool head_only_gamma =
                replace_gamma_headwing && headwing_settings.rpa_headwing_mode == "head_only";
            complex<double> rpa_for_omega_q = 0.0;
            bool rpa_for_omega_q_done = false;
            double headwing_proj_left_time = 0.0;
            double headwing_proj_right_time = 0.0;
            double headwing_trace_log_time = 0.0;
            if (replace_gamma_headwing)
            {
                headwing_response_block.zero_out();
                const double proj_left_begin = omp_get_wtime();
                ScalapackConnector::pgemm_f(
                    'N', 'N', n_abf, n_nonsingular_headwing, n_abf, C_ONE, chi0_block.ptr(), 1, 1,
                    desc_nabf_nabf_opt.desc, sqrtveig_blacs.ptr(), 1, 1, desc_nabf_nabf_opt.desc, C_ZERO,
                    coul_chi0_block.ptr(), 1, 1, desc_nabf_nabf_opt.desc);
                const double proj_left_end = omp_get_wtime();
                ScalapackConnector::pgemm_f(
                    'C', 'N', n_nonsingular_headwing, n_nonsingular_headwing, n_abf, C_ONE,
                    sqrtveig_blacs.ptr(), 1, 1,
                    desc_nabf_nabf_opt.desc, coul_chi0_block.ptr(), 1, 1, desc_nabf_nabf_opt.desc,
                    C_ZERO, headwing_response_block.ptr(), 1, 1, desc_headwing_response.desc);
                const double proj_right_end = omp_get_wtime();
                headwing_proj_left_time = proj_left_end - proj_left_begin;
                headwing_proj_right_time = proj_right_end - proj_left_end;
                if (head_only_gamma)
                {
                    replace_rpa_response_head_only(headwing_response_block,
                                                   df_headwing->get_rpa_chi0v_head(ifreq),
                                                   desc_headwing_response);
                    const double trace_log_begin = omp_get_wtime();
                    rpa_for_omega_q = compute_rpa_response_trace_logdet_blacs_2d(
                        headwing_response_block, desc_headwing_response);
                    headwing_trace_log_time = omp_get_wtime() - trace_log_begin;
                    rpa_for_omega_q_done = true;
                }
                else if (!average_gamma_headwing)
                {
                    throw std::logic_error("Unsupported RPA headwing mode: "
                                           + headwing_settings.rpa_headwing_mode);
                }
            }
            else
            {
                ScalapackConnector::pgemm_f('N', 'N', n_abf, n_abf, n_abf, 1.0, coul_block.ptr(), 1, 1,
                                            desc_nabf_nabf_opt.desc, chi0_block.ptr(), 1, 1,
                                            desc_nabf_nabf_opt.desc, 0.0, coul_chi0_block.ptr(), 1, 1,
                                            desc_nabf_nabf_opt.desc);
            }
            // char fnp[100];
            // sprintf(fnp, "pi_ifreq_%d_iq_%d.mtx", ifreq, iq);
            double pi_end = omp_get_wtime();

            if (rpa_for_omega_q_done)
            {
                // Already evaluated in the reduced Coulomb-eigenvector subspace.
            }
            else if (average_gamma_headwing)
            {
                const double trace_log_begin = omp_get_wtime();
                rpa_for_omega_q = df_headwing->compute_rpa_trace_log_average(
                    headwing_response_block, ifreq, desc_headwing_response, headwing_settings);
                headwing_trace_log_time = omp_get_wtime() - trace_log_begin;
            }
            else
            {
                complex<double> trace_pi(0.0, 0.0);
                complex<double> trace_pi_loc(0.0, 0.0);
                for (int i = 0; i != n_abf; i++)
                {
                    const int ilo = desc_nabf_nabf_opt.indx_g2l_r(i);
                    const int jlo = desc_nabf_nabf_opt.indx_g2l_c(i);
                    if (ilo >= 0 && jlo >= 0) trace_pi_loc += coul_chi0_block(ilo, jlo);
                }

                coul_chi0_block *= -1.0;
                for (int i = 0; i != n_abf; i++)
                {
                    const int ilo = desc_nabf_nabf_opt.indx_g2l_r(i);
                    const int jlo = desc_nabf_nabf_opt.indx_g2l_c(i);
                    if (ilo >= 0 && jlo >= 0) coul_chi0_block(ilo, jlo) += C_ONE;
                }
                // if( ifreq== 0 && comm_h.is_root() )
                //     print_whole_matrix("pi-2D-loc", coul_chi0_block);

                std::vector<int> ipiv(std::max(1, desc_nabf_nabf_opt.m_loc() + desc_nabf_nabf_opt.mb()));
                int info;
                complex<double> ln_det =
                    compute_pi_det_blacs_2d(coul_chi0_block, desc_nabf_nabf_opt, ipiv.data(), info);
                MPI_Allreduce(&trace_pi_loc,&trace_pi,1,MPI_DOUBLE_COMPLEX,MPI_SUM,comm_h.comm);
                rpa_for_omega_q = trace_pi + ln_det;
            }
            double det_end = omp_get_wtime();
            comm_h.barrier();
            double pi_freq_end = omp_get_wtime();
            //double task_end = omp_get_wtime();
            // if(comm_h.is_root())
            //     lib_printf("| After det for freq:  %f,  q: ( %f, %f, %f)   TIME_LOCMAT: %f   TIME_DET: %f  TIME_CAL_Pi: %f, TIME_TRAN_LOC: %f\n",ifreq, q.x,q.y,q.z,task_mid-task_begin,task_end-task_mid,pi_time,loc_tran_time);
            //para_mpi.mpi_barrier();

            if(comm_h.myid==0)
            {
                lib_printf("| TIME of DET-freq-q:  %f,  q: ( %f, %f, %f)  TOT: %f  CHI_arr: %f  CHI_comm: %f, CHI_2d: %f, Pi: %f, Det: %f\n",freq, q.x,q.y,q.z,pi_freq_end-pi_freq_begin, chi_arr_time,chi_comm_time,chi_2d_time,pi_end-pi_begin,det_end-pi_end);
                if (replace_gamma_headwing)
                {
                    lib_printf("| TIME of HW-proj-freq-q: %f, q: ( %f, %f, %f)  left_chi0U: %f  right_Uchi0U: %f  trace_log_or_avg: %f\n",
                               freq, q.x, q.y, q.z, headwing_proj_left_time,
                               headwing_proj_right_time, headwing_trace_log_time);
                }
                //cout << " ifreq:" << freq << "      rpa_for_omega_k: " << rpa_for_omega_q << "      lnt_det: " << ln_det << "    trace_pi " << trace_pi << endl;
                const auto qweight = chi0.q_weight(q);
                cRPA_q[q] += rpa_for_omega_q * freq_weight * qweight / TWO_PI;//!check
                tot_RPA_energy += rpa_for_omega_q * freq_weight * qweight / TWO_PI;
            }
        }
    }
#else
    throw std::logic_error("need compilation with LibRI");
#endif
    if(comm_h.myid==0)
    {
        for (auto &q_crpa : cRPA_q)
        {
            corr.qcontrib[q_crpa.first] = q_crpa.second;
            // cout << q_crpa.first << q_crpa.second << endl;
        }
        // cout << "gx_num_" << chi0.tfg.size() << "  tot_RPA_energy:  " << setprecision(8)
        // <<tot_RPA_energy << endl;
    }
    comm_h.barrier();
    corr.value = tot_RPA_energy;

    corr.etype = CorrEnergy::type::RPA;
    profiler.stop("compute_RPA_correlation_blacs_2d");
    return corr;
}


complex<double> compute_pi_det_blacs_2d(Matz &loc_piT, const ArrayDesc &arrdesc_pi,
                                      int *ipiv, int &info, Matz* solve_rhs,
                                      const ArrayDesc* rhs_desc)
{
    const int n = arrdesc_pi.m();
    if (arrdesc_pi.n() != n || !loc_piT.is_col_major())
        throw std::invalid_argument("RPA logdet requires a square column-major distributed matrix");
    if ((solve_rhs == nullptr) != (rhs_desc == nullptr) ||
        (solve_rhs != nullptr && (rhs_desc->m() != n ||
         rhs_desc->ictxt() != arrdesc_pi.ictxt() || !solve_rhs->is_col_major())))
        throw std::invalid_argument("RPA thin RHS requires matching owning descriptors");

    const auto check_info = [&](const char* operation)
    {
        // Check on the owning grid before any pivot or diagonal is interpreted.
        int lowest = 0, highest = 0;
        MPI_Allreduce(&info, &lowest, 1, MPI_INT, MPI_MIN, arrdesc_pi.comm());
        MPI_Allreduce(&info, &highest, 1, MPI_INT, MPI_MAX, arrdesc_pi.comm());
        info = lowest < 0 ? lowest : highest;
        if (info != 0)
            throw std::runtime_error(std::string("RPA trace-log ") + operation + " failed with info=" +
                                     std::to_string(info) + "; no alternative LU method was attempted");
    };
    complex<double> ln_det_all(0.0, 0.0);
    int row_swaps_loc = 0;
    int row_swaps_all = 0;
#ifdef LIBRPA_USE_DDLA
    if (arrdesc_pi.use_ddla_linear())
    {
        const auto handle = arrdesc_pi.ddla_handle();
        if (handle == nullptr)
            throw std::invalid_argument("DDLA RPA logdet requires an owning handle");
        if (rhs_desc != nullptr && rhs_desc->ddla_handle() != handle)
            throw std::invalid_argument("RPA thin RHS must share the factorization handle");
        struct StageTimer
        {
            StageTimer() { global::profiler.start("rpa_ddla_logdet_and_solve", LIBRPA_VERBOSE_DEBUG); }
            ~StageTimer() { global::profiler.stop("rpa_ddla_logdet_and_solve"); }
        } stage_timer;
        global::profiler.start("rpa_ddla_lu_bpiv", LIBRPA_VERBOSE_DEBUG);
        // Only the backend copy is additional storage; no matrix is replicated.
        // Keep a bounded dummy on empty owners for the block-LU implementation.
        const size_t count = std::max<size_t>(1, size_t(arrdesc_pi.lld()) * arrdesc_pi.n_loc());
        const bool gpu = ddla::ddlaGetBackend(handle) == ddla::DdlaBackend::GPU;
        ddla::vector<cplxdb> factors(handle, gpu ? count : 0);
        cplxdb factor_dummy{}, rhs_dummy{};
        auto* factor_data = gpu ? factors.data() : (loc_piT.size() ? loc_piT.ptr() : &factor_dummy);
        ddla::vector<int> pivots(handle, std::max(1, arrdesc_pi.m_loc()));
        if (gpu && loc_piT.size() != 0)
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, factors.data(), loc_piT.ptr(),
                                             loc_piT.size() * sizeof(cplxdb)));
        LaConnector::pgetrf_bpiv(n, n, factor_data, 1, 1, arrdesc_pi, pivots.data(), info);
        global::profiler.stop("rpa_ddla_lu_bpiv");
        check_info("LU factorization");
        if (arrdesc_pi.m_loc() != 0)
        {
            // Pivots are backend-local, replicated along process columns. Copy
            // exactly the local rows, then count once at each diagonal owner.
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, ipiv, pivots.data(),
                                             size_t(arrdesc_pi.m_loc()) * sizeof(int)));
            ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle));
        }
        for (int ig = 0; ig < n; ++ig)
        {
            const int row = arrdesc_pi.indx_g2l_r(ig);
            const int col = arrdesc_pi.indx_g2l_c(ig);
            if (row >= 0 && col >= 0)
                row_swaps_loc += ipiv[row] != ig % arrdesc_pi.mb() + 1;
        }
        ddla::pdiag_logdet(handle, n, factor_data, arrdesc_pi.desc, ln_det_all);
        if (solve_rhs != nullptr)
        {
            const size_t rhs_count = std::max<size_t>(1, size_t(rhs_desc->lld()) * rhs_desc->n_loc());
            ddla::vector<cplxdb> device_rhs(handle, gpu ? rhs_count : 0);
            auto* rhs = gpu ? device_rhs.data() : (solve_rhs->size() ? solve_rhs->ptr() : &rhs_dummy);
            if (gpu && solve_rhs->size())
                ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, rhs, solve_rhs->ptr(),
                                                 solve_rhs->size() * sizeof(cplxdb)));
            ddla::pgetrs_bpiv(handle, 'L', 'N', n, rhs_desc->n(), factor_data, arrdesc_pi.desc,
                              pivots.data(), rhs, rhs_desc->desc);
            if (gpu && solve_rhs->size())
                ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, solve_rhs->ptr(), rhs,
                                                 solve_rhs->size() * sizeof(cplxdb)));
            ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle));
        }
        // Preserve the helper's in-place LU output contract on its host matrix.
        if (gpu && loc_piT.size() != 0)
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, loc_piT.ptr(), factors.data(),
                                             loc_piT.size() * sizeof(cplxdb)));
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle));
    }
    else
#endif
    {
        // Keep standard ScaLAPACK/LAPACK pivots on the conventional path.
        LaConnector::pgetrf(n, n, loc_piT.ptr(), 1, 1, arrdesc_pi, ipiv, info);
        check_info("LU factorization");
        if (solve_rhs != nullptr)
        {
            if (LaConnector::is_single_rank_grid(arrdesc_pi))
                LapackConnector::getrs_f('N', n, rhs_desc->n(), loc_piT.ptr(),
                    arrdesc_pi.lld(), ipiv, solve_rhs->ptr(), rhs_desc->lld(), info);
            else
                ScalapackConnector::pgetrs_f('N', n, rhs_desc->n(), loc_piT.ptr(), 1, 1,
                    arrdesc_pi.desc, ipiv, solve_rhs->ptr(), 1, 1, rhs_desc->desc, info);
            check_info("LU solve");
        }
        complex<double> ln_det_loc(0.0, 0.0);
        for (int ig = 0; ig < n; ++ig)
        {
            const int row = arrdesc_pi.indx_g2l_r(ig);
            const int col = arrdesc_pi.indx_g2l_c(ig);
            if (row >= 0 && col >= 0)
            {
                ln_det_loc += std::log(loc_piT(row, col));
                row_swaps_loc += ipiv[row] != ig + 1;
            }
        }
        MPI_Allreduce(&ln_det_loc, &ln_det_all, 1, MPI_DOUBLE_COMPLEX, MPI_SUM, arrdesc_pi.comm());
    }
    MPI_Allreduce(&row_swaps_loc, &row_swaps_all, 1, MPI_INT, MPI_SUM, arrdesc_pi.comm());
    double phase = std::remainder(ln_det_all.imag() + (row_swaps_all % 2) * (TWO_PI / 2.0), TWO_PI);
    if (phase <= -TWO_PI / 2.0) phase += TWO_PI;
    ln_det_all.imag(phase);
    return ln_det_all;
}

cplxdb compute_rpa_response_trace_logdet_blacs_2d(
    const Matz &response, const ArrayDesc &response_desc)
{
    cplxdb trace_loc(0.0, 0.0);
    cplxdb trace(0.0, 0.0);
    for (int i = 0; i != response_desc.m(); ++i)
    {
        const int ilo = response_desc.indx_g2l_r(i);
        const int jlo = response_desc.indx_g2l_c(i);
        if (ilo >= 0 && jlo >= 0) trace_loc += response(ilo, jlo);
    }
    MPI_Allreduce(&trace_loc, &trace, 1, MPI_DOUBLE_COMPLEX, MPI_SUM,
                  response_desc.comm());

    auto identity_minus_response = response.copy();
    identity_minus_response *= -1.0;
    for (int i = 0; i != response_desc.m(); ++i)
    {
        const int ilo = response_desc.indx_g2l_r(i);
        const int jlo = response_desc.indx_g2l_c(i);
        if (ilo >= 0 && jlo >= 0) identity_minus_response(ilo, jlo) += C_ONE;
    }

    int info = 0;
    std::vector<int> ipiv(std::max(1, response_desc.m_loc() + response_desc.mb()));
    const cplxdb ln_det = compute_pi_det_blacs_2d(
        identity_minus_response, response_desc, ipiv.data(), info);
    return trace + ln_det;
}




CorrEnergy compute_RPA_correlation(LibrpaParallelRouting routing, const Chi0 &chi0, const atpair_k_cplx_mat_t &coulmat)
{
    using global::ofs_myid;
    using global::lib_printf;

    CorrEnergy corr;
    const auto &comm_h = chi0.comm_h;
    if (comm_h.myid == 0)
        lib_printf("Calculating EcRPA without BLACS/ScaLAPACK\n");
    // lib_printf("Begin cal cRPA , pid:  %d\n", comm_h.myid);
    const auto & mf = chi0.mf;

    // freq, q
    map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> pi_freq_q_Mu_Nu;
    if (routing == LIBRPA_ROUTING_ATOMPAIR || routing == LIBRPA_ROUTING_LIBRI)
        pi_freq_q_Mu_Nu = compute_Pi_q_MPI(chi0, coulmat);
    else
        pi_freq_q_Mu_Nu = compute_Pi_q(chi0, coulmat);
    printf_comm_coll(comm_h, "Finish Pi freq on Proc %4d, size %zu\n", comm_h.myid, pi_freq_q_Mu_Nu.size());
    //comm_h.barrier();

    int range_all = chi0.atbasis_abf.nb_total;

#ifdef OPEN_TEST_FOR_LU_DECOMPOSITION
// printf("success before part_range processid:%d, atom_mu.size(): %zu\n",
//    mpi_comm_global_h.myid, atom_mu.size());
#endif
    const auto part_range = chi0.atbasis_abf.get_part_range();
#ifdef OPEN_TEST_FOR_LU_DECOMPOSITION
// printf("success after part_range processid:%d, atom_mu.size(): %zu\n",
//        mpi_comm_global_h.myid, atom_mu.size());
#endif

    // cout << "part_range:" << endl;
    // for (int I = 0; I != atom_mu.size(); I++)
    // {
    //     cout << part_range[I] << endl;
    // }
    // cout << "part_range over" << endl;

    // pi_freq_q contains all atoms
    map<double, map<Vector3_Order<double>, ComplexMatrix>> pi_freq_q;
#ifdef OPEN_TEST_FOR_LU_DECOMPOSITION
// printf("| process %d, qpts.size(): %zu,freq.size():%zu\n", mpi_comm_global_h.myid,
// chi0.klist.size(),chi0.tfg.get_freq_nodes().size());
#endif
    for (const auto &freq : chi0.tfg.get_freq_nodes())
    {
        // printf("| process %d, freq: %f\n", mpi_comm_global_h.myid, freq);
        map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old> freq_q_MuNupi;
        if (!chi0.get_chi0_q().empty()) freq_q_MuNupi = pi_freq_q_Mu_Nu.at(freq);
#ifdef OPEN_TEST_FOR_LU_DECOMPOSITION
// printf("success before freq_q_MuNupi processid:%d, freq_q_MuNupi.size(): %zu\n",
//        mpi_comm_global_h.myid, freq_q_MuNupi.size());
#endif
        for (const auto &q : chi0.active_qpoints())
        {
            atom_mapping<ComplexMatrix>::pair_t_old q_MuNupi;
            // The R-tau routing keeps each q on one rank. The other ranks add zero.
            const auto found_q = freq_q_MuNupi.find(q);
            if (found_q != freq_q_MuNupi.end()) q_MuNupi = found_q->second;
            const auto MuNupi = q_MuNupi;
            pi_freq_q[freq][q].create(range_all, range_all);

            ComplexMatrix pi_munu_tmp(range_all, range_all);
            pi_munu_tmp.zero_out();
            if (!chi0.get_chi0_q().empty())
            {
                for (const auto &Mu_Nupi : MuNupi)
                {
                    const auto Mu = Mu_Nupi.first;
                    const auto Nupi = Mu_Nupi.second;
                    const size_t n_mu = chi0.atbasis_abf[Mu];
                    for (const auto &Nu_pi : Nupi)
                    {
                        const auto Nu = Nu_pi.first;
                        const auto pimat = Nu_pi.second;
                        const size_t n_nu = chi0.atbasis_abf[Nu];

                        for (size_t mu = 0; mu != n_mu; ++mu)
                        {
                            for (size_t nu = 0; nu != n_nu; ++nu)
                            {
                                pi_munu_tmp(part_range[Mu] + mu, part_range[Nu] + nu) +=
                                    pimat(mu, nu);
                            }
                        }
                    }
                }
            }
            if (routing == LIBRPA_ROUTING_ATOMPAIR || routing == LIBRPA_ROUTING_LIBRI)
            {
                reduce_ComplexMatrix(pi_munu_tmp, pi_freq_q.at(freq).at(q), 0, comm_h.comm);
            }
            else
            {
                pi_freq_q.at(freq).at(q) = std::move(pi_munu_tmp);
            }
        }
    }
    // lib_printf("Finish Pi communicate %4d, size %zu\n", comm_h.myid, pi_freq_q_Mu_Nu.size());
    comm_h.barrier();
    // if (comm_h.myid == 0)
    {
        complex<double> tot_RPA_energy(0.0, 0.0);
        map<Vector3_Order<double>, complex<double>> cRPA_q;
#ifdef OPEN_TEST_FOR_LU_DECOMPOSITION
        int num_iteration = 0;
#endif
        for (const auto &freq_qpi : pi_freq_q)
        {
            const auto freq = freq_qpi.first;
            const double freq_weight = chi0.tfg.find_freq_weight(freq);
            for (const auto &q_pi : freq_qpi.second)
            {
                const auto q = q_pi.first;
                const auto pimat = q_pi.second;
                std::complex<double> rpa_for_omega_q(0.0, 0.0);
                ComplexMatrix identity(range_all, range_all);
                ComplexMatrix identity_minus_pi(range_all, range_all);
                identity.set_as_identity_matrix();
                identity_minus_pi = identity - pi_freq_q[freq][q];
#ifdef OPEN_TEST_FOR_LU_DECOMPOSITION
                // if(num_iteration==0)
                // if(mpi_comm_global_h.myid == 1)
                // {
                //     complex<double>* test_c= identity_minus_pi.c;
                //     for(int i=0;i<range_all;i++){
                //         for(int j=0;j<range_all;j++){
                //             printf("%f+%fi ",
                //                    test_c[i*range_all+j].real(), test_c[i*range_all+j].imag());
                //         }
                //         printf("\n");
                //     }
                // }
                num_iteration++;
#endif
                complex<double> det_for_rpa(1.0, 0.0);
                int info_LU = 0;
                int *ipiv = new int[range_all];
                LapackConnector::zgetrf(range_all, range_all, identity_minus_pi, range_all, ipiv,
                                        &info_LU);
                for (int ib = 0; ib != range_all; ib++)
                {
                    if (ipiv[ib] != (ib + 1))
                        det_for_rpa = -det_for_rpa * identity_minus_pi(ib, ib);
                    else
                        det_for_rpa = det_for_rpa * identity_minus_pi(ib, ib);
                }
                delete[] ipiv;

                complex<double> trace_pi;
                complex<double> ln_det;
                ln_det = std::log(det_for_rpa);
                trace_pi = trace(pi_freq_q.at(freq).at(q));
                // cout << "PI trace vector:" << endl;
                // cout << endl;
                rpa_for_omega_q = ln_det + trace_pi;
                const auto kweight = chi0.q_weight(q);
                // cout << " ifreq:" << freq << "      rpa_for_omega_k: " << rpa_for_omega_q << "      lnt_det: " << ln_det << "    trace_pi " << trace_pi << endl;
                cRPA_q[q] += rpa_for_omega_q * freq_weight * kweight / TWO_PI;
                tot_RPA_energy += rpa_for_omega_q * freq_weight * kweight / TWO_PI;
            }
        }
        // lib_printf("Finish EcRPA %4d, size %zu\n", comm_h.myid, pi_freq_q_Mu_Nu.size());
        comm_h.barrier();
        map<Vector3_Order<double>, complex<double>> global_cRPA_q;
        for (const auto &q : chi0.active_qpoints())
        {
            MPI_Reduce(&cRPA_q[q], &global_cRPA_q[q], 1,
                       MPI_DOUBLE_COMPLEX, MPI_SUM, 0, comm_h.comm);
        }

        for (auto &q_crpa : global_cRPA_q)
        {
            corr.qcontrib[q_crpa.first] = q_crpa.second;
        }
        complex<double> gather_tot_RPA_energy(0.0, 0.0);
        MPI_Reduce(&tot_RPA_energy,&gather_tot_RPA_energy,1,MPI_DOUBLE_COMPLEX,MPI_SUM,0,comm_h.comm);
        corr.value = gather_tot_RPA_energy;
    }
    corr.etype = CorrEnergy::type::RPA;
    return corr;
}


map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> compute_Pi_q(
    const Chi0 &chi0, const atpair_k_cplx_mat_t &coulmat)
{
    using librpa_int::global::ofs_myid;

    map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> pi;
    printf_comm_root(chi0.comm_h, "Begin compute_Pi_q\n");
    for (auto const & freq_qJQchi0: chi0.get_chi0_q())
    {
        const double freq = freq_qJQchi0.first;
        for (auto &q_JQchi0 : freq_qJQchi0.second)
        {
            Vector3_Order<double> q = q_JQchi0.first;
            for (auto &JQchi0 : q_JQchi0.second)
            {
                const size_t J = JQchi0.first;
                const size_t J_mu = chi0.atbasis_abf[J];
                for (auto &Qchi0 : JQchi0.second)
                {
                    const size_t Q = Qchi0.first;
                    const size_t Q_mu = chi0.atbasis_abf[Q];
                    // auto &chi0_mat = Qchi0.second;
                    for (atom_t I = 0; I != chi0.atbasis_abf.n_atoms; I++)
                    {
                        //const size_t I = I_p.first;
                        const size_t I_mu = chi0.atbasis_abf[I];
                        pi[freq][q][I][Q].create(I_mu, Q_mu);
                        if (J != Q) pi[freq][q][I][J].create(I_mu, J_mu);
                    }
                }
            }
            // if(freq==chi0.tfg.get_freq_nodes()[0])
            //     for(auto &Ip:pi[freq][q])
            //         for(auto &Jp:Ip.second)
            //             lib_printf("  |process  %d, pi atpair: %d, %d \n",comm_h.myid,Ip.first,Jp.first);
        }
    }

    // ofstream fp;
    // std::stringstream ss;
    // ss<<"out_pi_rank_"<<comm_h.myid<<".txt";
    // fp.open(ss.str());
    for (auto &freq_p : chi0.get_chi0_q())
    {
        const double freq = freq_p.first;
        const auto chi0_freq = freq_p.second;
        for (auto &k_pair : chi0_freq)
        {
            Vector3_Order<double> ik_vec = k_pair.first;
            auto chi0_freq_k = k_pair.second;
            for (auto &J_p : chi0_freq_k)
            {
                const size_t J = J_p.first;
                for (auto &Q_p : J_p.second)
                {
                    const size_t Q = Q_p.first;
                    auto &chi0_mat = Q_p.second;
                    for (atom_t I = 0; I != chi0.atbasis_abf.n_atoms; I++)
                    {
                        //const size_t I = I_p.first;
                        //printf("cal_pi  pid: %d , IJQ:  %d  %d  %d\n", comm_h.myid, I, J, Q);
                        //  cout<<"         pi_IQ: "<<pi_k.at(freq).at(ik_vec).at(I).at(Q)(0,0)<<"   pi_IJ: "<<pi_k.at(freq).at(ik_vec).at(I).at(J)(0,0);
                        if (I <= J)
                        {
                            // if (freq == chi0.tfg.get_freq_nodes()[0])
                            //     lib_printf("cal_pi  pid: %d , IJQ:  %d  %d  %d   type: %d \n", comm_h.myid, I, J, Q,1);
                            //      << "  Vq: " << (*Vq.at(I).at(J).at(ik_vec))(0, 0) << endl;
                            pi.at(freq).at(ik_vec).at(I).at(Q) += (*coulmat.at(I).at(J).at(ik_vec)) * chi0_mat;
                            // if (freq == chi0.tfg.get_freq_nodes()[0])
                            // {
                            //     std:stringstream sm;
                            //     complex<double> trace_pi;
                            //     trace_pi = trace(pi.at(freq).at(ik_vec).at(I).at(Q));
                            //     sm << " IJQ: " << I << " " << J << " " << Q << "  ik_vec: " <<
                            //     ik_vec << "  trace_pi:  " << trace_pi << endl;
                            //     print_complex_matrix_file(sm.str().c_str(),
                            //     (*Vq.at(I).at(J).at(ik_vec)),fp,false);
                            //     print_complex_matrix_file("chi0:", chi0_mat,fp,false);
                            //     print_complex_matrix_file("pi_mat:",
                            //     pi.at(freq).at(ik_vec).at(I).at(Q),fp,false);
                            // }
                        }
                        else
                        {
                            // if (freq == chi0.tfg.get_freq_nodes()[0])
                            //     lib_printf("cal_pi  pid: %d , IJQ:  %d  %d  %d   type: %d \n", comm_h.myid, I, J, Q,2);
                            //      << "  Vq: " << transpose(*Vq.at(J).at(I).at(ik_vec), 1)(0, 0) << endl;
                            pi.at(freq).at(ik_vec).at(I).at(Q) +=
                                transpose(*coulmat.at(J).at(I).at(ik_vec), 1) * chi0_mat;
                        }

                        if (J != Q)
                        {
                            ComplexMatrix chi0_QJ = transpose(chi0_mat, 1);
                            if (I <= Q)
                            {
                                // if (freq == chi0.tfg.get_freq_nodes()[0])
                                //     lib_printf("cal_pi  pid: %d , IJQ:  %d  %d  %d   type: %d \n", comm_h.myid, I, J, Q,3);
                                //      << "  Vq: " << (*Vq.at(I).at(Q).at(ik_vec))(0, 0) << endl;
                                pi.at(freq).at(ik_vec).at(I).at(J) +=
                                    (*coulmat.at(I).at(Q).at(ik_vec)) * chi0_QJ;
                            }
                            else
                            {
                                // if (freq == chi0.tfg.get_freq_nodes()[0])
                                //     lib_printf("cal_pi  pid: %d , IJQ:  %d  %d  %d   type: %d \n", comm_h.myid, I, J, Q,4);
                                //      << "  Vq: " << transpose(*Vq.at(J).at(I).at(ik_vec), 1)(0, 0) << endl;
                                pi.at(freq).at(ik_vec).at(I).at(J) +=
                                    transpose(*coulmat.at(Q).at(I).at(ik_vec), 1) * chi0_QJ;
                            }
                        }
                    }
                }
            }
        }
    }
    // fp.close();
    // print_complex_matrix("
    // first_pi_mat:",pi.at(chi0.tfg.get_freq_nodes()[0]).at({0,0,0}).at(0).at(0));
    /* print_complex_matrix("
     * last_pi_mat:",pi.at(chi0.tfg.get_freq_nodes()[0]).at({0,0,0}).at(natom-1).at(natom-1)); */
    return pi;
}

map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> compute_Pi_q_MPI(
    const Chi0 &chi0, const atpair_k_cplx_mat_t &coulmat)
{
    using librpa_int::global::ofs_myid;

    map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> pi;
    printf_comm_root(chi0.comm_h, "Begin compute_Pi_q_MPI\n");
    const auto &abf = chi0.atbasis_abf;
    for (auto const & freq_qJQchi0: chi0.get_chi0_q())
    {
        const double freq = freq_qJQchi0.first;
        for (auto &q_JQchi0 : freq_qJQchi0.second)
        {
            Vector3_Order<double> q = q_JQchi0.first;
            for (auto &JQchi0 : q_JQchi0.second)
            {
                const size_t J = JQchi0.first;
                const size_t J_mu = abf[J];
                for (auto &Qchi0 : JQchi0.second)
                {
                    const size_t Q = Qchi0.first;
                    const size_t Q_mu = abf[Q];
                    // auto &chi0_mat = Qchi0.second;
                    for (int I = 0; I != as_int(chi0.atbasis_abf.n_atoms); I++)
                    {
                        //const size_t I = I_p.first;
                        const size_t I_mu = abf[I];
                        pi[freq][q][I][Q].create(I_mu, Q_mu);
                        if (J != Q) pi[freq][q][I][J].create(I_mu, J_mu);
                    }
                }
            }
            // if(freq==chi0.tfg.get_freq_nodes()[0])
            //     for(auto &Ip:pi[freq][q])
            //         for(auto &Jp:Ip.second)
            //             lib_printf("  |process  %d, pi atpair: %d, %d \n",comm_h.myid,Ip.first,Jp.first);
        }
    }

    // ofstream fp;
    // std::stringstream ss;
    // ss<<"out_pi_rank_"<<comm_h.myid<<".txt";
    // fp.open(ss.str());
    const auto &comm_h = chi0.comm_h;
    #ifdef OPEN_TEST_FOR_LU_DECOMPOSITION
    // printf("success before irk_weight, pid: %d\n", mpi_comm_global_h.myid);
    #endif
    for (const auto &ik_vec : chi0.active_qpoints())
    {
        for (int I = 0; I != as_int(chi0.atbasis_abf.n_atoms); I++)
        {
            #ifdef OPEN_TEST_FOR_LU_DECOMPOSITION
            // printf("success before gather_vp_row_q irk_weight, pid: %d\n", mpi_comm_global_h.myid);
            #endif
            atom_mapping<ComplexMatrix>::pair_t_old Vq_row = gather_vq_row_q(chi0.atbasis_abf, comm_h, I, coulmat, ik_vec);
            #ifdef OPEN_TEST_FOR_LU_DECOMPOSITION
            // printf("success after gather_vp_row_q irk_weight, pid: %d\n", mpi_comm_global_h.myid);
            #endif

            for (auto &freq_p : chi0.get_chi0_q())
            {
                const double freq = freq_p.first;
                const auto chi0_freq = freq_p.second;

                auto chi0_freq_k = freq_p.second.at(ik_vec);

                for (auto &J_p : chi0_freq_k)
                {
                    const size_t J = J_p.first;
                    for (auto &Q_p : J_p.second)
                    {
                        const size_t Q = Q_p.first;
                        auto &chi0_mat = Q_p.second;

                        //const size_t I = I_p.first;
                        //printf("cal_pi  pid: %d , IJQ:  %d  %d  %d\n", comm_h.myid, I, J, Q);
                        //  cout<<"         pi_IQ: "<<pi_k.at(freq).at(ik_vec).at(I).at(Q)(0,0)<<"   pi_IJ: "<<pi_k.at(freq).at(ik_vec).at(I).at(J)(0,0);

                        // if (freq == chi0.tfg.get_freq_nodes()[0])
                        //     lib_printf("cal_pi  pid: %d , IJQ:  %d  %d  %d   type: %d \n", comm_h.myid, I, J, Q,1);
                        //      << "  Vq: " << (*Vq.at(I).at(J).at(ik_vec))(0, 0) << endl;
                        pi.at(freq).at(ik_vec).at(I).at(Q) += Vq_row.at(I).at(J) * chi0_mat;
                        // if (freq == chi0.tfg.get_freq_nodes()[0])
                        // {
                        //     std:stringstream sm;
                        //     complex<double> trace_pi;
                        //     trace_pi = trace(pi.at(freq).at(ik_vec).at(I).at(Q));
                        //     sm << " IJQ: " << I << " " << J << " " << Q << "  ik_vec: " << ik_vec
                        //     << "  trace_pi:  " << trace_pi << endl;
                        //     print_complex_matrix_file(sm.str().c_str(),
                        //     Vq_row.at(I).at(J),fp,false); print_complex_matrix_file("chi0:",
                        //     chi0_mat,fp,false); print_complex_matrix_file("pi_mat:",
                        //     pi.at(freq).at(ik_vec).at(I).at(Q),fp,false);
                        // }

                        if (J != Q)
                        {
                            ComplexMatrix chi0_QJ = transpose(chi0_mat, 1);
                            // if (freq == chi0.tfg.get_freq_nodes()[0])
                            //     lib_printf("cal_pi  pid: %d , IJQ:  %d  %d  %d   type: %d \n", comm_h.myid, I, J,Q,3);
                            //      << "  Vq: " << (*Vq.at(I).at(Q).at(ik_vec))(0, 0) << endl;
                            pi.at(freq).at(ik_vec).at(I).at(J) += Vq_row.at(I).at(Q) * chi0_QJ;
                        }
                    }
                }
            }
        }
    }
    //fp.close();
    // print_complex_matrix(" first_pi_mat:",pi.at(chi0.tfg.get_freq_nodes()[0]).at({0,0,0}).at(0).at(0));
    /* print_complex_matrix("  last_pi_mat:",pi.at(chi0.tfg.get_freq_nodes()[0]).at({0,0,0}).at(natom-1).at(natom-1)); */
    printf_comm_root(chi0.comm_h, "End compute_Pi_q_MPI\n");
    return pi;
}



atom_mapping<ComplexMatrix>::pair_t_old gather_vq_row_q(const AtomicBasis &atbasis_abf, const MpiCommHandler &comm_h, const int &I, const atpair_k_cplx_mat_t &coulmat, const Vector3_Order<double> &ik_vec)
{
    auto I_mu = atbasis_abf[I];
    const int natom = atbasis_abf.n_atoms;
    atom_mapping<ComplexMatrix>::pair_t_old Vq_row;
    for (int J_tmp = 0; J_tmp != natom; J_tmp++)
    {
        auto J_mu = atbasis_abf[J_tmp];
        ComplexMatrix loc_vq(atbasis_abf[I], atbasis_abf[J_tmp]);
        Vq_row[I][J_tmp].create(atbasis_abf[I], atbasis_abf[J_tmp]);
        // const auto length=sizeof(complex<double>)* I_mu *J_mu;
        // complex<double> *loc_vq_ptr=loc_vq.c;
        if (I <= J_tmp)
        {
            if (coulmat.count(I))
                if (coulmat.at(I).count(J_tmp)) loc_vq = *coulmat.at(I).at(J_tmp).at(ik_vec);
        }
        else
        {
            if (coulmat.count(J_tmp))
                if (coulmat.at(J_tmp).count(I)) loc_vq = transpose(*coulmat.at(J_tmp).at(I).at(ik_vec), 1);
        }
        librpa_int::allreduce_ComplexMatrix(loc_vq,Vq_row[I][J_tmp], comm_h.comm);
    }
    return Vq_row;
}

void project_to_retained_coulomb_basis(std::complex<double>* matrix,
    const std::complex<double>* eigenvectors, std::complex<double>* scratch,
    int retained, const ArrayDesc& desc)
{
    if (retained < 0 || retained > desc.m() || desc.m() != desc.n())
        throw std::invalid_argument("retained Coulomb projection requires 0<=retained<=N and a square descriptor");
    LaConnector::pgemm('N', 'N', desc.m(), retained, desc.m(), C_ONE,
        matrix, 1, 1, desc, eigenvectors, 1, 1, desc, C_ZERO, scratch, 1, 1, desc);
    LaConnector::pgemm('C', 'N', retained, retained, desc.m(), C_ONE,
        eigenvectors, 1, 1, desc, scratch, 1, 1, desc, C_ZERO, matrix, 1, 1, desc);
}

void project_from_retained_coulomb_basis(std::complex<double>* matrix,
    const std::complex<double>* eigenvectors, std::complex<double>* scratch,
    int retained, const ArrayDesc& desc)
{
    if (retained < 0 || retained > desc.m() || desc.m() != desc.n())
        throw std::invalid_argument("retained Coulomb projection requires 0<=retained<=N and a square descriptor");
    LaConnector::pgemm('N', 'N', desc.m(), retained, retained, C_ONE,
        eigenvectors, 1, 1, desc, matrix, 1, 1, desc, C_ZERO, scratch, 1, 1, desc);
    LaConnector::pgemm('N', 'C', desc.m(), desc.m(), retained, C_ONE,
        scratch, 1, 1, desc, eigenvectors, 1, 1, desc, C_ZERO, matrix, 1, 1, desc);
}

static void configure_wc_descriptor(ArrayDesc &desc, const BlacsCtxtHandler &blacs_h,
                                    bool use_gpu_replace_scalapack,
                                    const std::string &eigensolver_method,
                                    const std::string &linear_algorithm)
{
    desc.set_linear_algorithm(linear_algorithm);

#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
    if (use_gpu_replace_scalapack)
    {
        desc.set_ddla_handle(blacs_h.ddla_handle); // borrow the GPU handle
        ddla::DDLA_CHECK(ddla::ddlaSetDevice(blacs_h.ddla_handle));
    }
#endif
#ifdef LIBRPA_USE_DDLA
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
    if ((eigensolver_method == "ddla" || linear_algorithm == "ddla") && !use_gpu_replace_scalapack)
#else
    if (eigensolver_method == "ddla" || linear_algorithm == "ddla")
#endif
        desc.set_ddla_handle(blacs_h.ddla_cpu_handle);
#endif
#if defined(LIBRPA_USE_ELPA)
    if(eigensolver_method == "elpa")
        desc.set_elpa_handle(use_gpu_replace_scalapack);
#endif
}

namespace
{
using WcMatrices = std::map<double, std::map<Vector3_Order<double>, Matz>>;
struct WcCollectionRequest
{
    std::pair<std::set<int>, std::set<int>> atoms;
    std::set<atpair_t> symmetry_pairs;
};

WcCollectionRequest make_wc_collection_request(const AtomicBasis &basis, const ArrayDesc &desc)
{
    const auto pairs = get_necessary_IJ_from_block_2D_sy('U', basis, desc);
    return {get_s0_s1_for_comm_map2_first(pairs), {pairs.begin(), pairs.end()}};
}

struct WcPreparedInputs
{
    const WcCollectionRequest &request;
    Matz coulomb_eps, coulomb_wc;
    std::map<double, Matz> chi0;
    Matd gamma_eps, gamma_wc;
    std::map<double, Matd> gamma;
};

// The callback must be rank-local: all dataset ranks agree before any rank
// enters the next collection. Retain the exception without allocating an
// error string while a peer may still be preparing a matrix.
template <typename Prepare>
void prepare_wc_input_collectively(const MpiCommHandler &comm, const char *stage, Prepare &&prepare)
{
    std::exception_ptr error;
    try { prepare(); }
    catch (...) { error = std::current_exception(); }
    const int failed = error ? 1 : 0;
    int any_failed = 0;
    comm.allreduce(&failed, &any_failed, 1, MPI_MAX);
    if (!any_failed) return;
    if (error)
    {
        try { std::rethrow_exception(error); }
        catch (const std::exception &e)
        {
            throw LIBRPA_RUNTIME_ERROR(std::string("W ") + stage + " failed: " + e.what());
        }
        catch (...) { throw LIBRPA_RUNTIME_ERROR(std::string("W ") + stage + " failed"); }
    }
    throw LIBRPA_RUNTIME_ERROR(std::string("W ") + stage + ": another rank rejected input preparation");
}

#ifdef LIBRPA_USE_LIBRI
// Source ownership is on source_comm; only ranks in the selected q group
// request blocks. No full response-map replication is needed between groups.
template<class T = std::complex<double>>
matrix_m<T> collect_wc_coulomb(const Chi0 &chi0, const atpair_k_cplx_mat_t &coulomb,
    const Vector3_Order<double> &q, const MpiCommHandler &source_comm,
    const ArrayDesc &target_desc, bool target, const WcCollectionRequest &request,
    bool truncated = false)
{
    if (truncated) global::profiler.start("epsilon_prepare_coulwc_sqrt_1", "Setup libRI object");
    std::map<int, std::map<std::pair<int, std::array<double, 3>>,
                           RI::Tensor<T>>> tensors;
    const std::array<double, 3> qa{q.x, q.y, q.z};
    prepare_wc_input_collectively(source_comm, "Coulomb collection request", [&]
    {
        for (const auto &mu : coulomb)
            for (const auto &nu : mu.second)
            {
                const auto &v = nu.second.at(q);
                const auto nr = chi0.atbasis_abf.get_atom_nb(mu.first);
                const auto nc = chi0.atbasis_abf.get_atom_nb(nu.first);
                if (!v || v->nr != nr || v->nc != nc)
                {
                    std::ostringstream msg;
                    msg << "Coulomb block dimension mismatch while preparing "
                        << (truncated ? "truncated" : "bare") << " Coulomb at q=("
                        << q.x << ", " << q.y << ", " << q.z << "), atom pair ("
                        << mu.first << ", " << nu.first << "), expected " << nr << "x" << nc
                        << ". Check use_shrink_abfs/use_shrink_chi and Coulomb prefixes.";
                    throw LIBRPA_RUNTIME_ERROR(msg.str());
                }
                std::shared_ptr<std::valarray<T>> data;
                if constexpr (std::is_same_v<T, double>)
                {
                    data = std::make_shared<std::valarray<double>>(v->size);
                    for (std::size_t i = 0; i < v->size; ++i)
                        (*data)[i] = v->c[i].real();
                }
                else
                    data = std::make_shared<std::valarray<T>>(v->c, v->size);
                tensors[mu.first][{nu.first, qa}] = RI::Tensor<T>({nr, nc}, data);
            }
    });
    if (truncated) global::profiler.stop("epsilon_prepare_coulwc_sqrt_1");
    if (truncated) global::profiler.start("epsilon_prepare_coulwc_sqrt_2", "libRI Communicate");
    const auto blocks = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
        source_comm.comm, tensors, request.atoms.first, request.atoms.second);
    if (truncated) global::profiler.stop("epsilon_prepare_coulwc_sqrt_2");
    matrix_m<T> result;
    prepare_wc_input_collectively(source_comm,
        truncated ? "truncated Coulomb materialization" : "bare Coulomb materialization", [&]
    {
        if (!target) return;
        if (truncated) global::profiler.start("epsilon_prepare_coulwc_sqrt_3", "Collect 2D-block from IJ");
        result = init_local_mat<T>(target_desc, MAJOR::COL);
        collect_block_from_ALL_IJ_Tensor_sparse_zero_missing(result, target_desc,
            chi0.atbasis_abf, qa, true, T(1), blocks, MAJOR::ROW);
        if (truncated) global::profiler.stop("epsilon_prepare_coulwc_sqrt_3");
    });
    return result;
}

// The single-Gamma path already stores a real response. Keep this
// representation through redistribution, including the sparse-zero case.
Matd collect_gamma_chi0(Chi0 &chi0, double f, const Vector3_Order<double> &q,
    const MpiCommHandler &world, const ArrayDesc &desc, bool target,
    const WcCollectionRequest &request)
{
    using Tensor = RI::Tensor<double>;
    std::map<int, std::map<std::pair<int, std::array<double, 3>>, Tensor>> tensors;
    const std::array<double, 3> qa{q.x, q.y, q.z};
    prepare_wc_input_collectively(world, "Gamma response", [&]
    {
        const auto &real = chi0.get_real_gamma_chi0();
        const auto &complex_q = chi0.get_chi0_q();
        if (real.count(f))
        {
            for (const auto &[i, row] : real.at(f))
                for (const auto &[j, block] : row)
                    tensors[i][{j, qa}] = Tensor({chi0.atbasis_abf[i], chi0.atbasis_abf[j]}, block.sptr());
        }
        else if (complex_q.count(f) && complex_q.at(f).count(q))
        {
            for (const auto &[i, row] : complex_q.at(f).at(q))
                for (const auto &[j, block] : row)
                {
                    Tensor x({chi0.atbasis_abf[i], chi0.atbasis_abf[j]});
                    for (std::size_t k = 0; k < block.size; ++k) x.ptr()[k] = block.c[k].real();
                    tensors[i][{j, qa}] = std::move(x);
                }
        }
        else return;
        chi0.free_chi0_q(f, q);
    });
    const auto blocks = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
        world.comm, tensors, request.atoms.first, request.atoms.second);
    Matd result;
    prepare_wc_input_collectively(world, "Gamma materialization", [&]
    {
        if (!target) return;
        result = init_local_mat<double>(desc, MAJOR::COL);
        collect_block_from_ALL_IJ_Tensor_sparse_zero_missing(
            result, desc, chi0.atbasis_abf, qa, true, 1.0, blocks, MAJOR::ROW);
    });
    return result;
}

Matz collect_wc_chi0(Chi0 &chi0, double frequency, const Vector3_Order<double> &q,
    const MpiCommHandler &source_comm, const ArrayDesc &target_desc, bool target,
    const WcCollectionRequest &request, bool match_serial)
{
    std::map<atom_t, size_t> atom_nabf;
    std::vector<SpeciesBasisLayout> layouts;
    bool restore = false, distributed_symmetry = false;
    prepare_wc_input_collectively(source_comm, "chi0 symmetry layout", [&]
    {
        atom_nabf = build_atom_nabf_map(chi0.atbasis_abf);
        layouts = chi0.atbasis_abf.build_species_basis_layouts(chi0.symmetry_context.atom_to_type);
        // The restoration helper assumes this eligibility check. Ineligible
        // metadata must retain the ordinary atom-block collection fallback.
        restore = chi0.use_symmetry_context && !chi0.qstar_only_symmetry &&
            can_symmetrize_symmetry_chi0_ibz_blocks(
                chi0.symmetry_context, layouts, atom_nabf, chi0.pbc);
        distributed_symmetry = restore && source_comm.nprocs > 1;
    });
    const bool local = chi0.get_chi0_q().count(frequency) &&
                       chi0.get_chi0_q().at(frequency).count(q);
    const atom_mapping<ComplexMatrix>::pair_t_old empty;
    const auto &local_blocks = local ? chi0.get_chi0_q().at(frequency).at(q) : empty;
    const auto restored = restore ? symmetrize_symmetry_chi0_ibz_blocks_if_needed(
        source_comm, chi0.symmetry_context, layouts, local_blocks, q, chi0.pbc, atom_nabf,
        request.symmetry_pairs) : empty;
    const auto &response = restore ? restored : local_blocks;
    Matz result;
    if (distributed_symmetry)
    {
        prepare_wc_input_collectively(source_comm, "chi0 materialization", [&]
        {
            if (target)
            {
                result = init_local_mat<std::complex<double>>(target_desc, MAJOR::COL);
                for (int j = 0; j != target_desc.n_loc(); ++j)
                {
                    const auto [J, col] = chi0.atbasis_abf.get_local_index(target_desc.indx_l2g_c(j));
                    for (int i = 0; i != target_desc.m_loc(); ++i)
                    {
                        const auto [I, row] = chi0.atbasis_abf.get_local_index(target_desc.indx_l2g_r(i));
                        const auto &block = response.at(std::min(I, J)).at(std::max(I, J));
                        // Serial sparse assembly copies the entire diagonal atom block.
                        // Averaging it here alone changes its last bits.
                        if (I == J && !match_serial)
                            result(i, j) = 0.5 * (block(row, col) + std::conj(block(col, row)));
                        else
                            result(i, j) = I <= J ? block(row, col) : std::conj(block(col, row));
                    }
                }
            }
        });
    }
    else
    {
        std::map<int, std::map<std::pair<int, std::array<double, 3>>,
                               RI::Tensor<std::complex<double>>>> tensors;
        const std::array<double, 3> qa{q.x, q.y, q.z};
        prepare_wc_input_collectively(source_comm, "chi0 collection request", [&]
        {
            for (const auto &mu : response)
                for (const auto &nu : mu.second)
                {
                    const auto nr = chi0.atbasis_abf.get_atom_nb(mu.first);
                    const auto nc = chi0.atbasis_abf.get_atom_nb(nu.first);
                    auto data = std::make_shared<std::valarray<std::complex<double>>>(nu.second.c, nu.second.size);
                    tensors[mu.first][{nu.first, qa}] = RI::Tensor<std::complex<double>>({nr, nc}, data);
                }
        });
        global::profiler.start("epsilon_prepare_chi0_2d_comm_map2", LIBRPA_VERBOSE_DEBUG);
        const auto blocks = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
            source_comm.comm, tensors, request.atoms.first, request.atoms.second);
        global::profiler.stop("epsilon_prepare_chi0_2d_comm_map2");
        prepare_wc_input_collectively(source_comm, "chi0 materialization", [&]
        {
            if (!target) return;
            result = init_local_mat<std::complex<double>>(target_desc, MAJOR::COL);
            global::profiler.start("epsilon_prepare_chi0_2d_collect_block", LIBRPA_VERBOSE_DEBUG);
            collect_block_from_ALL_IJ_Tensor_sparse_zero_missing(result, target_desc,
                chi0.atbasis_abf, qa, true, C_ONE, blocks, MAJOR::ROW);
            global::profiler.stop("epsilon_prepare_chi0_2d_collect_block");
        });
    }
    if (local) chi0.free_chi0_q(frequency, q);
    return result;
}

// Ordinary real Gamma, no head update. Each worker has an entire
// independent dielectric matrix. Splitting rows or right-hand sides
// changes the BLAS kernels even if no dot product crosses a tile.
// Keep the exact same LP64 calls and shapes as the one-rank CPU solver.
// No MPI, logging, map insertion, or allocation in the parallel region.
void solve_gamma_frequencies(int n, int workers, const double *s, const double *sc,
                             double *scratch, std::map<double, Matd> &inputs)
{
    const std::size_t size = std::size_t(n) * n;
    std::vector<double *> matrices;
    for (auto &[freq, block] : inputs) matrices.push_back(block.ptr());
    std::vector<int> status(matrices.size(), 0);
    // The first worker borrows the unused Coulomb eigenvector workspace.
    std::vector<double> extra((workers - 1) * size);
#pragma omp parallel num_threads(workers)
    {
        const gw_repro::LocalBlas blas(true);
        int id = 0;
#ifdef _OPENMP
        id = omp_get_thread_num();
#endif
        auto *work = id == 0 ? scratch : extra.data() + (id - 1) * size;
#pragma omp for schedule(static)
        for (std::size_t i = 0; i < matrices.size(); ++i)
        {
            auto *a = matrices[i];
            auto &info = status[i];
            // epsilon = I - S * chi0 * S.
            LapackConnector::gemm_f('N', 'N', n, n, n, 1., s, n, a, n, 0., work, n);
            LapackConnector::gemm_f('N', 'N', n, n, n, -1., work, n, s, n, 0., a, n);
            for (int j = 0; j < n; ++j) a[j * (n + 1)] += 1.;
            // Wc = Sc * (solve(epsilon, Sc) - Sc).
            std::copy_n(sc, size, work);
            LapackConnector::potrf_f('L', n, a, n, info);
            if (info) continue;
            LapackConnector::potrs_f('L', n, n, a, n, work, n, info);
            if (info) continue;
            LapackConnector::axpy(static_cast<int>(size), -1., sc, 1, work, 1);
            LapackConnector::gemm_f('N', 'N', n, n, n, 1., sc, n, work, n, 0., a, n);
        }
    }
    for (int info : status)
        if (info) throw LIBRPA_RUNTIME_ERROR("Gamma dielectric Cholesky failed with info=" +
                                             std::to_string(info));
}
#endif

WcFreqQResult compute_Wc_freq_q_impl(
    Chi0 &chi0, const atpair_k_cplx_mat_t &coulmat_eps, const atpair_k_cplx_mat_t &coulmat_wc,
    const double sqrt_coulomb_threshold, const bool replace_w_head, int option_dielect_func,
    const vector<double> &epsmac_LF_imagfreq, diele_func *df_headwing,
    const BlacsCtxtHandler &blacs_h, const ArrayDesc &ad, const bool debug, const char *output_dir,
    bool use_gpu_replace_scalapack, const std::string &eigensolver_method,
    const std::string &linear_algorithm,
    const std::vector<Vector3_Order<double>> &qpts, WcPreparedInputs *prepared,
    std::size_t q_index_offset = 0)
{
    using std::cout;
    using std::endl;
    using std::set;
    using std::pair;

    using global::ofs_myid;
    using global::lib_printf;
    using global::profiler;

    WcFreqQResult Wc_freq_q;
    const int natom = chi0.atbasis_abf.n_atoms;
    const int n_abf = chi0.atbasis_abf.nb_total;
    const auto part_range = chi0.atbasis_abf.get_part_range();

    const auto &comm_h = blacs_h.comm_h();

    if (global::mpi_comm_global_h.is_root())
    {
        cout << "Calculating Wc using descriptor-based linear algebra" << endl;
    }
    comm_h.barrier();

    global::profiler.start("compute_Wc_freq_q_init");
    const auto &desc_nabf_nabf = ad;
    assert(desc_nabf_nabf.initialized() && desc_nabf_nabf.m() == n_abf && desc_nabf_nabf.n() == n_abf);
    // Use a square blocksize instead max block, otherwise heev and inversion will complain about illegal parameter
    // Maximal blocksize ensure that atom indices related to the rows/columns of a local matrix is minimized.
    // This, however, is not optimal for matrix operations, and may lead to segment fault during
    // MPI operations with parallel linear algebra subroutine. Thus we define an optimal blocksize
    ArrayDesc desc_nabf_nabf_opt(blacs_h);
    const int nb_opt = std::min(128, desc_nabf_nabf.nb());
    desc_nabf_nabf_opt.init(n_abf, n_abf, nb_opt, nb_opt, 0, 0);
    // Prepared inputs already carry the request for this descriptor.
    const auto owned_request = prepared ? WcCollectionRequest{} :
        make_wc_collection_request(chi0.atbasis_abf, desc_nabf_nabf);
    const auto &request = prepared ? prepared->request : owned_request;
    const auto &s0_s1 = request.atoms;
    const auto &local_symmetry_pairs = request.symmetry_pairs;
    const auto &klist = chi0.pbc.klist;
    const auto &kfrac_list = chi0.pbc.kfrac_list;
    const auto atom_nabf = build_atom_nabf_map(chi0.atbasis_abf);
    const auto abf_layouts =
        chi0.atbasis_abf.build_species_basis_layouts(chi0.symmetry_context.atom_to_type);
    const bool restore_chi0 = chi0.use_symmetry_context && !chi0.qstar_only_symmetry &&
        can_symmetrize_symmetry_chi0_ibz_blocks(chi0.symmetry_context, abf_layouts, atom_nabf,
                                                chi0.pbc);
    const bool distributed_symmetry_chi0 = restore_chi0 && comm_h.nprocs > 1;
    const bool has_head_data = !epsmac_LF_imagfreq.empty();
    const bool use_full_headwing = has_head_data &&
        (option_dielect_func == 3 || option_dielect_func == 53);
    const auto gamma_q = std::find_if(qpts.begin(), qpts.end(),
                                     [](const auto &q) { return is_gamma_point(q); });
    const bool gamma_only = qpts.size() == 1 && gamma_q != qpts.end() &&
        chi0.pbc.get_n_cells_bvk() == 1 && kfrac_list.size() == 1 && is_gamma_point(kfrac_list.front());
    bool use_real_gamma = false;
    bool shared_coulomb = &coulmat_eps == &coulmat_wc;
#ifdef LIBRPA_USE_LIBRI
    {
        // Scalar single-Gamma inputs use the real orbital/auxiliary-basis
        // contract. Select real arithmetic from the mesh, without scanning
        // the Coulomb or chi0 entries. Full head/wing and symmetry restoration
        // retain their existing complex implementations.
        // Imaginary-frequency scalar head targets are real by interface.
        int local_separate_coulomb = shared_coulomb ? 0 : 1;
        int global_separate_coulomb = 0;
        comm_h.allreduce(&local_separate_coulomb, &global_separate_coulomb, 1, MPI_MAX);
        shared_coulomb = global_separate_coulomb == 0;
        use_real_gamma = gamma_only && !use_full_headwing && !restore_chi0 &&
            chi0.mf.get_n_spinor() == 1;
    }
#endif
    global::lib_printf_root(use_real_gamma ? "Calculating Gamma-only Wc with real FP64 matrices\n"
                                           : "Calculating Wc with complex FP64 matrices\n");

    std::array<Matz, 6> complex_tiles;
    auto &temp_block = complex_tiles[0], &chi0_block = complex_tiles[1],
         &coul_block = complex_tiles[2], &coul_eigen_block = complex_tiles[3],
         &coul_chi0_block = complex_tiles[4];
    auto &coulwc_block = shared_coulomb ? coul_block : complex_tiles[5];
    std::array<Matd, 5> real_tiles;
    auto &real_transfer = real_tiles[0], &real_chi = real_tiles[1], &real_work = real_tiles[2],
         &real_s = real_tiles[3];
    auto &real_sc = shared_coulomb ? real_s : real_tiles[4];
    const auto &work_desc = desc_nabf_nabf_opt;
    configure_wc_descriptor(desc_nabf_nabf_opt, blacs_h, use_gpu_replace_scalapack,
                            eigensolver_method, linear_algorithm);
    const auto power_local_count = std::max<size_t>(1, as_size(work_desc.lld()) * work_desc.n_loc());
#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
    std::unique_ptr<ddla::vector<complex<double>>> device_complex_chi;
    std::array<std::unique_ptr<ddla::vector<double>>, 4> device_real_tiles;
#endif
    // A single-rank CPU pool already owns each prepared matrix in the
    // solver's column-major layout. Transfer ownership instead of copying
    // through a second BLACS tile. The rest of the solve is unchanged.
    const bool owned = gw_repro::active() && prepared && !use_gpu_replace_scalapack &&
                       linear_algorithm != "ddla" && eigensolver_method != "ddla" &&
                       ad.nprocs() == 1 && qpts.size() == 1;
    const auto prepare_workspace = [&](bool external_factor) {
        complex_tiles = {};
        real_tiles = {};
#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
        device_complex_chi.reset();
        device_real_tiles = {};
        const auto handle = work_desc.ddla_handle();
#endif
        if (owned && use_real_gamma)
        {
            real_work = init_local_mat<double>(work_desc, MAJOR::COL);
            real_s = std::move(prepared->gamma_eps);
            if (external_factor) real_sc = std::move(prepared->gamma_wc);
        }
        else if (owned)
        {
            coul_block = std::move(prepared->coulomb_eps);
            if (external_factor) coulwc_block = std::move(prepared->coulomb_wc);
            // chi0_block also serves as head/wing scratch before the first frequency.
            chi0_block = init_local_mat<cplxdb>(work_desc, MAJOR::COL);
            coul_eigen_block = init_local_mat<cplxdb>(work_desc, MAJOR::COL);
            coul_chi0_block = init_local_mat<cplxdb>(work_desc, MAJOR::COL);
        }
        else if (use_real_gamma)
        {
            real_transfer = init_local_mat<double>(desc_nabf_nabf, MAJOR::COL);
            const std::size_t count = external_factor ? real_tiles.size() : real_tiles.size() - 1;
            for (std::size_t i = 1; i < count; ++i)
                real_tiles[i] = init_local_mat<double>(work_desc, MAJOR::COL);
#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
            if (use_gpu_replace_scalapack)
                for (std::size_t i = 0; i < count - 1; ++i)
                    device_real_tiles[i] = std::make_unique<ddla::vector<double>>(handle, power_local_count);
#endif
        }
        else
        {
            temp_block = init_local_mat<complex<double>>(desc_nabf_nabf, MAJOR::COL);
            const std::size_t count = external_factor ? complex_tiles.size() : complex_tiles.size() - 1;
            for (std::size_t i = 1; i < count; ++i)
                complex_tiles[i] = init_local_mat<complex<double>>(work_desc, MAJOR::COL);
#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
            if (use_gpu_replace_scalapack)
                device_complex_chi = std::make_unique<ddla::vector<complex<double>>>(handle, power_local_count);
#endif
        }
        std::size_t host_bytes = 0;
        for (const auto &tile : real_tiles) host_bytes += tile.size() * sizeof(double);
        for (const auto &tile : complex_tiles) host_bytes += tile.size() * sizeof(complex<double>);
        ofs_myid << get_timestamp()
                 << " Initial host workspace for screened Coulomb [MB]: "
                 << host_bytes * 1e-6 << endl;
    };
    bool workspace_initialized = false, external_workspace = false;

    const auto atpair_local = librpa_int::dispatch_upper_triangular_tasks(
        natom, blacs_h.myid, blacs_h.nprows, blacs_h.npcols,
        blacs_h.myprow, blacs_h.mypcol);
#ifdef LIBRPA_DEBUG
    ofs_myid << get_timestamp() << " atpair_local " << atpair_local << endl;
    ofs_myid << get_timestamp() << " s0_s1 " << s0_s1 << endl;
#endif

    // IJ pair of Wc to be returned
    pair<set<int>, set<int>> Iset_Jset_Wc;
    for (const auto &ap : atpair_local)
    {
        Iset_Jset_Wc.first.insert(ap.first);
        Iset_Jset_Wc.second.insert(ap.second);
    }

    // Prepare local basis indices for 2D->IJ map
    int I, iI;
    map<int, vector<int>> map_lor_v;
    map<int, vector<int>> map_loc_v;
    for (int i_lo = 0; i_lo != desc_nabf_nabf.m_loc(); i_lo++)
    {
        int i_glo = desc_nabf_nabf.indx_l2g_r(i_lo);
        chi0.atbasis_abf.get_local_index(i_glo, I, iI);
        map_lor_v[I].push_back(iI);
    }
    for (int i_lo = 0; i_lo != desc_nabf_nabf.n_loc(); i_lo++)
    {
        int i_glo = desc_nabf_nabf.indx_l2g_c(i_lo);
        chi0.atbasis_abf.get_local_index(i_glo, I, iI);
        map_loc_v[I].push_back(iI);
    }

    vec<double> eigenvalues(n_abf);
    global::profiler.stop("compute_Wc_freq_q_init");
    librpa_int::global::lib_printf_root("Time for Wc initialization (seconds, Wall/CPU): %f %f\n",
            global::profiler.get_wall_time_last("compute_Wc_freq_q_init"),
            global::profiler.get_cpu_time_last("compute_Wc_freq_q_init"));

    global::profiler.start("compute_Wc_freq_q_work");
#ifdef LIBRPA_USE_LIBRI
    const auto validate_coulomb_block_shape = [&](const char *stage, const int mu,
                                                  const int nu,
                                                  const Vector3_Order<double> &q,
                                                  const auto &vq,
                                                  const int n_mu,
                                                  const int n_nu) {
        if (vq->nr == n_mu && vq->nc == n_nu) return;
        std::ostringstream errmsg;
        errmsg << "Coulomb block dimension mismatch while preparing " << stage
               << " for Wc at q=(" << q.x << ", " << q.y << ", " << q.z
               << "), atom pair (" << mu << ", " << nu << "): block shape is "
               << vq->nr << "x" << vq->nc << " but chi0 auxiliary basis expects "
               << n_mu << "x" << n_nu
               << ". Check use_shrink_abfs/use_shrink_chi and Coulomb prefixes; "
                  "legacy shrink Coulomb files cannot be used with full-chi Wc.";
        throw LIBRPA_RUNTIME_ERROR(errmsg.str());
    };
    for (const auto &q : qpts)
    {
        const bool gamma_point = is_gamma_point(q);
        const bool strict_2d_complete_wc_gamma = use_strict_2d_complete_wc_gamma_route(
            replace_w_head, option_dielect_func, df_headwing && df_headwing->use_2d_dielectric,
            gamma_point, has_head_data);
        const bool external_factor = !shared_coulomb && !strict_2d_complete_wc_gamma;
        if (!workspace_initialized || external_workspace != external_factor)
        {
            prepare_workspace(external_factor);
            workspace_initialized = true;
            external_workspace = external_factor;
        }
        auto *chi0_block_ptr = use_real_gamma ? nullptr : chi0_block.ptr();
        auto *coul_block_ptr = use_real_gamma ? nullptr : coul_block.ptr();
        auto *coul_chi0_block_ptr = use_real_gamma ? nullptr : coul_chi0_block.ptr();
        auto *coulwc_block_ptr = use_real_gamma || strict_2d_complete_wc_gamma ? nullptr : coulwc_block.ptr();
        auto *real_chi_ptr = use_real_gamma && !owned ? real_chi.ptr() : nullptr;
        auto *real_work_ptr = use_real_gamma ? real_work.ptr() : nullptr;
        auto *real_s_ptr = use_real_gamma ? real_s.ptr() : nullptr;
        auto *real_sc_ptr = use_real_gamma ? real_sc.ptr() : nullptr;
        const auto real_count = real_work.size();
#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
        if (device_complex_chi)
            chi0_block_ptr = device_complex_chi->data();
        if (use_gpu_replace_scalapack && use_real_gamma)
        {
            real_chi_ptr = device_real_tiles[0]->data();
            real_work_ptr = device_real_tiles[1]->data();
            real_s_ptr = device_real_tiles[2]->data();
            real_sc_ptr = shared_coulomb ? real_s_ptr : device_real_tiles[3]->data();
        }
#endif

        const int iq = std::distance(qpts.cbegin(), std::find(qpts.cbegin(), qpts.cend(), q));
        const auto global_iq = q_index_offset + static_cast<std::size_t>(iq) + 1;
        const auto q_in_k = std::find(klist.cbegin(), klist.cend(), q);
        // q-point in fractional coordinates
        Vector3_Order<double> qf;
        if (q_in_k != klist.cend())
        {
            const int iq_in_k = std::distance(klist.cbegin(), q_in_k);
            qf = kfrac_list[iq_in_k];
        }
        else
        {
            qf = Vector3_Order<double>{chi0.pbc.latvec * q};
        }
        if (!prepared)
            global::lib_printf_root("Computing Wc(q), %zu / %zu, q=(%f, %f, %f)\n",
                                    global_iq, qpts.size(), qf.x, qf.y, qf.z);
        const bool debug_output = global::should_output(LIBRPA_VERBOSE_DEBUG);
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
        std::unique_ptr<ddla::vector<cplxdb>> device_product, device_coulomb;
        if (use_gpu_replace_scalapack && !use_real_gamma)
        {
            device_product = std::make_unique<ddla::vector<cplxdb>>(blacs_h.ddla_handle, power_local_count);
            device_coulomb = std::make_unique<ddla::vector<cplxdb>>(blacs_h.ddla_handle, power_local_count);
            coul_chi0_block_ptr = device_product->data();
            coul_block_ptr = device_coulomb->data();
        }
#endif
        const bool gamma_full_headwing = gamma_point && use_full_headwing;
        const bool gamma_head_only = gamma_point && has_head_data && !use_full_headwing;
        // The head-only rank-one overwrite can lose positive definiteness.
        // Allocate retry storage once per q, only in the selected memory space.
        std::vector<std::complex<double>> dielectric_backup_host;
        std::complex<double>* dielectric_backup = nullptr;
#ifdef LIBRPA_USE_DDLA
        std::unique_ptr<ddla::vector<std::complex<double>>> dielectric_backup_backend;
#endif
        if (gamma_head_only && !use_real_gamma)
        {
            const auto count = chi0_block.size();
#ifdef LIBRPA_USE_DDLA
            const auto handle = desc_nabf_nabf_opt.ddla_handle();
            if (handle != nullptr && (desc_nabf_nabf_opt.use_ddla_linear() ||
                ddla::ddlaGetBackend(handle) == ddla::DdlaBackend::GPU))
            {
                dielectric_backup_backend = std::make_unique<ddla::vector<std::complex<double>>>(
                    handle, std::max<std::size_t>(1, count));
                dielectric_backup = dielectric_backup_backend->data();
            }
            else
#endif
            {
                dielectric_backup_host.resize(std::max<std::size_t>(1, count));
                dielectric_backup = dielectric_backup_host.data();
            }
        }
        if (!owned)
        {
            coul_block.zero_out();
            if (external_factor) coulwc_block.zero_out();
        }
        // lib_printf("coul_block\n%s", str(coul_block).c_str());

        // q-array for LibRI object
        std::array<double, 3> qa = {q.x, q.y, q.z};

        const auto set_tensor = [&](auto &tensors, auto value, int I, int J, const ComplexMatrix &block) {
            using T = decltype(value);
            std::shared_ptr<std::valarray<T>> data;
            if constexpr (std::is_same_v<T, double>)
            {
                data = std::make_shared<std::valarray<double>>(block.size);
                for (std::size_t i = 0; i < block.size; ++i)
                    (*data)[i] = block.c[i].real();
            }
            else
                data = std::make_shared<std::valarray<T>>(block.c, block.size);
            tensors[I][{J, qa}] = RI::Tensor<T>(
                {chi0.atbasis_abf.get_atom_nb(I), chi0.atbasis_abf.get_atom_nb(J)}, data);
        };
        const auto gather_tile = [&](const auto &tensors, auto value, auto &transfer, auto &block,
                                     const char *comm_timer, const char *collect_timer) {
            if (comm_timer) profiler.start(comm_timer, LIBRPA_VERBOSE_DEBUG);
            const auto received = comm_map2_first(comm_h.comm, tensors, s0_s1.first, s0_s1.second);
            if (comm_timer) profiler.stop(comm_timer);
            if (collect_timer) profiler.start(collect_timer, LIBRPA_VERBOSE_DEBUG);
            collect_block_from_ALL_IJ_Tensor_sparse_zero_missing(
                transfer, desc_nabf_nabf, chi0.atbasis_abf, qa, true, value, received, MAJOR::ROW);
            ScalapackConnector::pgemr2d_f(n_abf, n_abf, transfer.ptr(), 1, 1, desc_nabf_nabf.desc,
                                         block.ptr(), 1, 1, work_desc.desc, blacs_h.ictxt);
            if (collect_timer) profiler.stop(collect_timer);
        };
        const auto gather_coulomb = [&](const auto &coulomb, const char *stage, auto value,
                                        auto &transfer, auto &block, bool truncated) {
            using T = decltype(value);
            if (owned) return;
            if (prepared)
            {
                if constexpr (std::is_same_v<T, double>)
                    transfer = std::move(truncated ? prepared->gamma_wc : prepared->gamma_eps);
                else
                    transfer = std::move(truncated ? prepared->coulomb_wc : prepared->coulomb_eps);
                ScalapackConnector::pgemr2d_f(n_abf, n_abf, transfer.ptr(), 1, 1,
                    desc_nabf_nabf.desc, block.ptr(), 1, 1, work_desc.desc, blacs_h.ictxt);
                return;
            }
            std::map<int, std::map<std::pair<int, std::array<double, 3>>, RI::Tensor<T>>> tensors;
            if (truncated) profiler.start("epsilon_prepare_coulwc_sqrt_1", "Setup libRI object");
            for (const auto &[I, rights] : coulomb)
                for (const auto &[J, points] : rights)
                {
                    const auto &vq = points.at(q);
                    validate_coulomb_block_shape(stage, I, J, q, vq,
                        chi0.atbasis_abf.get_atom_nb(I), chi0.atbasis_abf.get_atom_nb(J));
                    set_tensor(tensors, value, I, J, *vq);
                }
            if (truncated) profiler.stop("epsilon_prepare_coulwc_sqrt_1");
            gather_tile(tensors, value, transfer, block,
                        truncated ? "epsilon_prepare_coulwc_sqrt_2" : nullptr,
                        truncated ? "epsilon_prepare_coulwc_sqrt_3" : nullptr);
        };
        const auto real_root = [&](Matd &block, double *pointer) {
#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
            const bool on_device = use_gpu_replace_scalapack;
#else
            const bool on_device = false;
#endif
            const auto filtered = LaConnector::sqrt_symmetric_la(
                block, real_work, work_desc, eigenvalues.c,
                sqrt_coulomb_threshold, on_device, eigensolver_method,
                on_device ? pointer : nullptr, on_device ? real_work_ptr : nullptr,
                on_device ? real_chi_ptr : nullptr);
#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
            if (on_device)
            {
                // The one-element matrix power updates the host factor.
                LaConnector::copy_local(pointer, block.ptr(), real_count, work_desc);
                ddla::DDLA_CHECK(ddla::ddlaSynchronize(work_desc.ddla_handle()));
                block.clear();
            }
#endif
            return filtered;
        };

        if (external_factor)
        {
            profiler.start("epsilon_prepare_coulwc_sqrt", "Prepare sqrt of truncated Coulomb");
            if (use_real_gamma)
            {
                gather_coulomb(coulmat_wc, "truncated Coulomb", 1.0, real_transfer, real_sc, true);
                real_root(real_sc, real_sc_ptr);
            }
            else
            {
                gather_coulomb(coulmat_wc, "truncated Coulomb", C_ONE, temp_block, coulwc_block, true);
                size_t n_singular_coulwc;
                profiler.start("epsilon_prepare_coulwc_sqrt_4", "Perform square root");
                LaConnector::power_hemat_la(
                    coulwc_block, desc_nabf_nabf_opt, coul_eigen_block, desc_nabf_nabf_opt,
                    n_singular_coulwc, eigenvalues.c, 0.5, sqrt_coulomb_threshold, use_gpu_replace_scalapack,
                    eigensolver_method, coul_block_ptr, chi0_block_ptr, coul_chi0_block_ptr);
                global::profiler.stop("epsilon_prepare_coulwc_sqrt_4");
            }
            global::profiler.stop("epsilon_prepare_coulwc_sqrt");
            librpa_int::global::lib_printf_root("Time to prepare sqrt root of Coulomb for Wc(q) (seconds, Wall/CPU): %f %f\n",
                    global::profiler.get_wall_time_last("epsilon_prepare_coulwc_sqrt"),
                    global::profiler.get_cpu_time_last("epsilon_prepare_coulwc_sqrt"));
        }

        size_t n_singular = 0;
        ArrayDesc desc_gamma_head(blacs_h);
        Matd real_head;
        Matz complex_head;
        if (gamma_head_only)
        {
            desc_gamma_head.init(n_abf, 1, work_desc.mb(), work_desc.nb(), 0, 0);
            desc_gamma_head.set_linear_algorithm(linear_algorithm);
#ifdef LIBRPA_USE_DDLA
            desc_gamma_head.set_ddla_handle(work_desc.ddla_handle());
#endif
        }
        global::profiler.start("epsilon_prepare_couleps_sqrt", "Prepare sqrt of bare Coulomb");
        if (use_real_gamma)
        {
            gather_coulomb(coulmat_eps, "bare Coulomb", 1.0, real_transfer, real_s, false);
            std::vector<double> s_head;
            if (gamma_head_only && option_dielect_func == 5)
                s_head = compute_gamma_s_head_vector_impl(chi0.atbasis_abf, real_s, &work_desc);
            n_singular = real_root(real_s, real_s_ptr);
            if (gamma_head_only)
            {
                real_head = init_local_mat<double>(desc_gamma_head, MAJOR::COL);
                if (desc_gamma_head.n_loc() == 1)
                    for (int row = 0; row < desc_gamma_head.m_loc(); ++row)
                        real_head(row, 0) = option_dielect_func == 5
                            ? s_head[desc_gamma_head.indx_l2g_r(row)] : real_work(row, 0);
            }
#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
            if (use_gpu_replace_scalapack) real_work.clear();
#endif
        }
        else
            gather_coulomb(coulmat_eps, "bare Coulomb", C_ONE, temp_block, coul_block, false);

        // Extract from V before power_hemat overwrites it with sqrt(V).
        std::vector<double> gamma_s_head;
        if ((!use_real_gamma && gamma_head_only && option_dielect_func == 5) ||
            (gamma_full_headwing && option_dielect_func == 53))
            gamma_s_head = compute_gamma_s_head_vector(
                chi0.atbasis_abf, coul_block, &desc_nabf_nabf_opt);
        if (debug_output) ofs_myid << get_timestamp() << " Start power hemat couleps\n";
        matrix_m<std::complex<double>> sqrtveig_blacs;
        if (!use_real_gamma)
        {
            sqrtveig_blacs = LaConnector::power_hemat_la(
                coul_block, desc_nabf_nabf_opt, coul_eigen_block, desc_nabf_nabf_opt,
                n_singular, eigenvalues.c, 0.5, sqrt_coulomb_threshold, use_gpu_replace_scalapack,
                eigensolver_method, coul_block_ptr, chi0_block_ptr, coul_chi0_block_ptr, gamma_point);
        }
        if (debug_output) ofs_myid << get_timestamp() << " Done power hemat couleps\n";
        const size_t n_nonsingular = n_abf - n_singular;
        if (gamma_full_headwing && !strict_2d_complete_wc_gamma && n_nonsingular == 0)
            throw LIBRPA_RUNTIME_ERROR("Gamma head/wing correction requires retained Coulomb modes");
        ArrayDesc desc_filtered_coulomb(blacs_h);
        std::vector<complex<double>> filtered_coulomb;
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
        if (use_gpu_replace_scalapack && gamma_full_headwing &&
            !strict_2d_complete_wc_gamma && n_singular > 0)
        {
            // Pack once per q, including unaligned filtered-column starts.
            desc_filtered_coulomb.init(n_abf, as_int(n_singular), nb_opt, nb_opt, 0, 0);
            desc_filtered_coulomb.set_linear_algorithm("ddla");
            desc_filtered_coulomb.set_ddla_handle(blacs_h.ddla_handle);
            filtered_coulomb.resize(std::max<size_t>(
                1, size_t(desc_filtered_coulomb.lld()) * desc_filtered_coulomb.n_loc()));
            ScalapackConnector::pgemr2d_f(n_abf, as_int(n_singular), coul_eigen_block.ptr(),
                1, as_int(n_nonsingular) + 1, desc_nabf_nabf_opt.desc,
                filtered_coulomb.data(), 1, 1, desc_filtered_coulomb.desc, blacs_h.ictxt);
        }
#endif
        if (gamma_full_headwing && n_singular != 0)
        {
            librpa_int::global::lib_printf_root(
                "Gamma option-%d ABF-space head/wing Wc: using retained Coulomb "
                "subspace n_nonsingular=%zu of n_abf=%zu (n_filtered=%zu, "
                "sqrt_coulomb_threshold=%g)\n",
                option_dielect_func, n_nonsingular, n_abf, n_singular, sqrt_coulomb_threshold);
        }
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
        std::unique_ptr<ddla::vector<cplxdb>> device_head, device_head_h;
        std::complex<double> *gamma_head_eigen_device = nullptr;
        std::complex<double> *gamma_head_h_device = nullptr;
        std::unique_ptr<ddla::vector<double>> real_head_device, real_head_h_device,
            real_dielectric_backup_device;
#endif
        ArrayDesc desc_1x1(blacs_h);
        std::vector<double> real_dielectric_backup_host;
        const double *real_head_ptr = nullptr;
        double *real_head_h_ptr = nullptr;
        double *real_dielectric_backup = nullptr;
        if (gamma_head_only)
        {
            if (n_nonsingular == 0)
                throw LIBRPA_RUNTIME_ERROR(
                    "Gamma head correction requires a non-singular Coulomb eigenvector");
            if (use_real_gamma)
            {
                global::lib_printf_root("Applying Gamma head-only correction with real FP64 matrices\n");
                real_head_ptr = real_head.ptr();
                const auto count = std::max<std::size_t>(1, real_count);
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
                if (use_gpu_replace_scalapack)
                {
                    const auto handle = work_desc.ddla_handle();
                    real_head_device = std::make_unique<ddla::vector<double>>(
                        handle, std::max<std::size_t>(1, real_head.size()));
                    real_head_h_device = std::make_unique<ddla::vector<double>>(handle, 1);
                    real_dielectric_backup_device = std::make_unique<ddla::vector<double>>(handle, count);
                    LaConnector::copy_local(real_head_device->data(), real_head.ptr(),
                                            real_head.size(), work_desc);
                    real_head_ptr = real_head_device->data();
                    real_head_h_ptr = real_head_h_device->data();
                    real_dielectric_backup = real_dielectric_backup_device->data();
                }
#endif
            }
            else
            {
                complex_head = init_local_mat<complex<double>>(desc_gamma_head, MAJOR::COL);
                if (option_dielect_func == 5)
                {
                    if (desc_gamma_head.n_loc() == 1)
                        for (int row = 0; row < desc_gamma_head.m_loc(); ++row)
                            complex_head(row, 0) = gamma_s_head[desc_gamma_head.indx_l2g_r(row)];
                }
                else
                {
                    // Gamma Coulomb modes are ordered from largest to smallest.
                    ScalapackConnector::pgemr2d_f(n_abf, 1, coul_eigen_block.ptr(), 1, 1,
                        work_desc.desc, complex_head.ptr(), 1, 1, desc_gamma_head.desc, blacs_h.ictxt);
                }
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
                if (use_gpu_replace_scalapack)
                {
                    const size_t eigen_local_size =
                        std::max<size_t>(1, complex_head.size());
                    device_head = std::make_unique<ddla::vector<cplxdb>>(blacs_h.ddla_handle, eigen_local_size);
                    gamma_head_eigen_device = device_head->data();
                    LaConnector::copy_local(gamma_head_eigen_device, complex_head.ptr(),
                                            complex_head.size(), work_desc);
                    device_head_h = std::make_unique<ddla::vector<cplxdb>>(blacs_h.ddla_handle, 1);
                    gamma_head_h_device = device_head_h->data();
                }
#endif
            }
            desc_1x1.init(1, 1, nb_opt, nb_opt, 0, 0);
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
            if (use_gpu_replace_scalapack)
                desc_1x1.set_ddla_handle(blacs_h.ddla_handle);
#endif
        }
        ArrayDesc desc_head_direction(blacs_h);
        matrix_m<std::complex<double>> head_direction;
        if (gamma_full_headwing && !strict_2d_complete_wc_gamma)
        {
            desc_head_direction.init(n_abf, 1, nb_opt, nb_opt, 0, 0);
            desc_head_direction.set_linear_algorithm(linear_algorithm);
#ifdef LIBRPA_USE_DDLA
            desc_head_direction.set_ddla_handle(desc_nabf_nabf_opt.ddla_handle());
#endif
            head_direction = init_local_mat<complex<double>>(desc_head_direction, MAJOR::COL);
            if (option_dielect_func == 53)
            {
                if (n_nonsingular == 0)
                    throw LIBRPA_RUNTIME_ERROR("Gamma s-head/wing correction requires retained Coulomb modes");
                head_direction.zero_out();
                const int head_col = desc_head_direction.indx_g2l_c(0);
                if (head_col >= 0)
                    for (int row = 0; row < desc_head_direction.m_loc(); ++row)
                        head_direction(row, head_col) =
                            gamma_s_head[desc_head_direction.indx_l2g_r(row)];

                double norm_sq[2] = {0.0, 0.0};
                if (n_singular > 0)
                {
                    auto coefficients = init_local_mat<complex<double>>(desc_head_direction, MAJOR::COL);
                    coefficients.zero_out();
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
                    if (use_gpu_replace_scalapack)
                    {
                        ArrayDesc desc_coefficients(blacs_h);
                        desc_coefficients.init(as_int(n_singular), 1, nb_opt, nb_opt, 0, 0);
                        desc_coefficients.set_linear_algorithm("ddla");
                        desc_coefficients.set_ddla_handle(blacs_h.ddla_handle);
                        const auto handle = blacs_h.ddla_handle;
                        LaConnector::copy_local(coul_block_ptr, filtered_coulomb.data(),
                            filtered_coulomb.size(), desc_filtered_coulomb);
                        if (head_direction.size())
                            ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, chi0_block_ptr,
                                head_direction.ptr(), head_direction.size() * sizeof(complex<double>)));
                        LaConnector::synchronize(desc_filtered_coulomb);
                        LaConnector::pgemm('C', 'N', as_int(n_singular), 1, n_abf, C_ONE,
                            coul_block_ptr, 1, 1, desc_filtered_coulomb, chi0_block_ptr, 1, 1,
                            desc_head_direction, C_ZERO, coul_chi0_block_ptr, 1, 1, desc_coefficients);
                        LaConnector::pgemm('N', 'N', n_abf, 1, as_int(n_singular), -C_ONE,
                            coul_block_ptr, 1, 1, desc_filtered_coulomb, coul_chi0_block_ptr, 1, 1,
                            desc_coefficients, C_ONE, chi0_block_ptr, 1, 1, desc_head_direction);
                        if (head_direction.size())
                            ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, head_direction.ptr(), chi0_block_ptr,
                                head_direction.size() * sizeof(complex<double>)));
                        const size_t coefficient_count = size_t(desc_coefficients.m_loc()) * desc_coefficients.n_loc();
                        if (coefficient_count)
                            ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, coefficients.ptr(), coul_chi0_block_ptr,
                                coefficient_count * sizeof(complex<double>)));
                        ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle));
                    }
                    else
#endif
                    {
                    // Keep coefficient rows aligned with the filtered columns of U.
                    const int first_filtered = as_int(n_nonsingular) + 1;
                    ScalapackConnector::pgemm_f(
                        'C', 'N', as_int(n_singular), 1, n_abf, C_ONE,
                        coul_eigen_block.ptr(), 1, first_filtered, desc_nabf_nabf_opt.desc,
                        head_direction.ptr(), 1, 1, desc_head_direction.desc, C_ZERO,
                        coefficients.ptr(), first_filtered, 1, desc_head_direction.desc);
                    ScalapackConnector::pgemm_f(
                        'N', 'N', n_abf, 1, as_int(n_singular), -C_ONE,
                        coul_eigen_block.ptr(), 1, first_filtered, desc_nabf_nabf_opt.desc,
                        coefficients.ptr(), first_filtered, 1, desc_head_direction.desc, C_ONE,
                        head_direction.ptr(), 1, 1, desc_head_direction.desc);
                    }
                    for (size_t i = 0; i < coefficients.size(); ++i)
                        norm_sq[1] += std::norm(coefficients.ptr()[i]);
                }
                for (size_t i = 0; i < head_direction.size(); ++i)
                    norm_sq[0] += std::norm(head_direction.ptr()[i]);
                MPI_Allreduce(MPI_IN_PLACE, norm_sq, 2, MPI_DOUBLE, MPI_SUM, desc_head_direction.comm());
                if (!std::isfinite(norm_sq[0]) || !std::isfinite(norm_sq[1]) ||
                    norm_sq[0] <= 100.0 * std::numeric_limits<double>::epsilon())
                    throw LIBRPA_RUNTIME_ERROR("Gamma s-head has negligible or invalid norm in the retained Coulomb space");
                const double retained_norm = std::sqrt(norm_sq[0]);
                for (size_t i = 0; i < head_direction.size(); ++i)
                    head_direction.ptr()[i] /= retained_norm;
                librpa_int::global::lib_printf_root(
                    "Gamma s-head projection: retained norm = %.12e, discarded norm = %.12e\n",
                    retained_norm, std::sqrt(norm_sq[1]));
            }
            else
                ScalapackConnector::pgemr2d_f(
                    n_abf, 1, coul_eigen_block.ptr(), 1, 1, desc_nabf_nabf_opt.desc,
                    head_direction.ptr(), 1, 1, desc_head_direction.desc, blacs_h.ictxt);
        }
        matrix_m<std::complex<double>> strict_2d_regular_coulomb_basis;
        if (strict_2d_complete_wc_gamma)
        {
            if (df_headwing == nullptr)
                throw LIBRPA_RUNTIME_ERROR("Strict 2D complete-Wc requires head/wing data");
            df_headwing->wing_mu_to_lambda(sqrtveig_blacs, desc_nabf_nabf_opt,
                                           as_size(n_nonsingular), &blacs_h);
            // The analytic Gamma-cell average is assembled in the fixed Coulomb
            // eigenbasis. Keep the bare-Ewald square-root eigenvalues in that
            // basis; the ABF-space Wc Coulomb square root above cannot be used
            // directly in this basis.
            strict_2d_regular_coulomb_basis =
                init_local_mat<complex<double>>(desc_nabf_nabf_opt, MAJOR::COL);
            strict_2d_regular_coulomb_basis.zero_out();
            for (int i = 0; i != as_int(n_nonsingular); ++i)
            {
                const int ilo = desc_nabf_nabf_opt.indx_g2l_r(i);
                const int jlo = desc_nabf_nabf_opt.indx_g2l_c(i);
                if (ilo >= 0 && jlo >= 0)
                    strict_2d_regular_coulomb_basis(ilo, jlo) =
                        std::sqrt(std::max(0.0, eigenvalues.c[i]));
            }
        }
        if (!use_real_gamma) sqrtveig_blacs.clear();
        global::profiler.stop("epsilon_prepare_couleps_sqrt");
        librpa_int::global::lib_printf_root("Time to prepare sqrt root of Coulomb for Epsilon(q) (seconds, Wall/CPU): %f %f\n",
                global::profiler.get_wall_time_last("epsilon_prepare_couleps_sqrt"),
                global::profiler.get_cpu_time_last("epsilon_prepare_couleps_sqrt"));
        if (debug_output) ofs_myid << get_timestamp() << " Done couleps sqrt\n";
        std::flush(ofs_myid);
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
        if (gamma_head_only && use_gpu_replace_scalapack)
            ddla::DDLA_CHECK(ddla::ddlaSynchronize(blacs_h.ddla_handle));
#endif    
        const auto update_head = [&](auto *epsilon, const auto *head, auto *scratch,
                                     const ArrayDesc &head_desc, auto target, auto *device_h) {
            using T = decltype(target);
            global::profiler.start("epsilon_gamma_head_projection", LIBRPA_VERBOSE_DEBUG);
            global::profiler.start("epsilon_gamma_head_projection_pgemm_y", LIBRPA_VERBOSE_DEBUG);
            LaConnector::pgemm('N', 'N', n_abf, 1, n_abf, T(1),
                epsilon, 1, 1, work_desc, head, 1, 1, head_desc,
                T(0), scratch, 1, 1, work_desc);
            global::profiler.stop("epsilon_gamma_head_projection_pgemm_y");

            T host_h{};
            global::profiler.start("epsilon_gamma_head_projection_pgemm_h", LIBRPA_VERBOSE_DEBUG);
            LaConnector::pgemm('C', 'N', 1, 1, n_abf, T(1),
                head, 1, 1, head_desc, scratch, 1, 1, work_desc,
                T(0), device_h ? device_h : &host_h, 1, 1, desc_1x1);
            if (device_h)
            {
                if (desc_1x1.is_src())
                    LaConnector::copy_local(&host_h, device_h, 1, work_desc);
                LaConnector::synchronize(work_desc);
            }
            MPI_Bcast(&host_h, 1, mpi_datatype<T>::value, blacs_h.get_pnum(0, 0), desc_1x1.comm());
            global::profiler.stop("epsilon_gamma_head_projection_pgemm_h");
            const T coefficient = target - host_h;
            global::profiler.stop("epsilon_gamma_head_projection");

            global::profiler.start("epsilon_gamma_head_rank1_update", LIBRPA_VERBOSE_DEBUG);
            global::profiler.start("epsilon_gamma_head_rank1_update_pgemm", LIBRPA_VERBOSE_DEBUG);
            LaConnector::pgemm('N', 'C', n_abf, n_abf, 1, coefficient,
                head, 1, 1, head_desc, head, 1, 1, head_desc,
                T(1), epsilon, 1, 1, work_desc);
            global::profiler.stop("epsilon_gamma_head_rank1_update_pgemm");
            global::profiler.stop("epsilon_gamma_head_rank1_update");
        };
        if (owned && use_real_gamma && !gamma_head_only && !debug && n_abf >= 256 &&
            work_desc.lld() == n_abf && prepared->gamma.size() > 1)
        {
            // At most 8 MiB of extra scratch irrespective of requested threads.
            const int cap = 1 + (8u * 1024u * 1024u / sizeof(double)) / n_abf / n_abf;
            const int workers = std::min({cap, gw_repro::LocalBlas::product_threads(),
                                          as_int(prepared->gamma.size())});
            if (workers > 1)
            {
                profiler.start("epsilon_wc_work_q_omega");
                try
                {
                    solve_gamma_frequencies(n_abf, workers, real_s_ptr, real_sc_ptr,
                                            real_work_ptr, prepared->gamma);
                }
                catch (...)
                {
                    profiler.stop("epsilon_wc_work_q_omega");
                    throw;
                }
                profiler.stop("epsilon_wc_work_q_omega");
                for (auto &[freq, block] : prepared->gamma)
                    Wc_freq_q.real_q[freq][q] = std::move(block);
                continue;
            }
        }
        for (const auto &freq : chi0.tfg.get_freq_nodes())
        {
            if (prepared && use_real_gamma && !prepared->gamma.count(freq)) continue;
            const auto ifreq = chi0.tfg.get_freq_index(freq);
            global::profiler.start("epsilon_wc_work_q_omega");
            global::profiler.start("epsilon_prepare_chi0_2d", "Prepare Chi0 2D block");
            // Complex consumers (including symmetry restoration) need only the active frequency.
            if (!prepared && !use_real_gamma) chi0.promote_real_gamma_chi0(freq);
            const auto real_input = chi0.get_real_gamma_chi0().find(freq);
            const bool has_local_chi0_q =
                chi0.get_chi0_q().count(freq) && chi0.get_chi0_q().at(freq).count(q);
            atom_mapping<ComplexMatrix>::pair_t_old restored_chi0;
            const auto &local_chi0 = has_local_chi0_q
                ? chi0.get_chi0_q().at(freq).at(q) : restored_chi0;
            if (!prepared && restore_chi0 && (has_local_chi0_q || distributed_symmetry_chi0))
                restored_chi0 = symmetrize_symmetry_chi0_ibz_blocks_if_needed(
                    comm_h, chi0.symmetry_context, abf_layouts, local_chi0, q, chi0.pbc, atom_nabf, local_symmetry_pairs);
            const auto &chi0_wq = restore_chi0 ? restored_chi0 : local_chi0;
            if (owned && use_real_gamma)
            {
                real_chi = std::move(prepared->gamma.at(freq));
                real_chi_ptr = real_chi.ptr();
            }
            else if (owned)
            {
                chi0_block = std::move(prepared->chi0.at(freq));
                chi0_block_ptr = chi0_block.ptr();
            }
            else if (prepared && use_real_gamma)
            {
                auto matrix = std::move(prepared->gamma.at(freq));
                ScalapackConnector::pgemr2d_f(n_abf, n_abf, matrix.ptr(), 1, 1,
                    desc_nabf_nabf.desc, real_chi.ptr(), 1, 1, work_desc.desc, blacs_h.ictxt);
            }
            else if (prepared)
            {
                temp_block = std::move(prepared->chi0.at(freq));
                ScalapackConnector::pgemr2d_f(n_abf, n_abf, temp_block.ptr(), 1, 1,
                    desc_nabf_nabf.desc, chi0_block.ptr(), 1, 1, work_desc.desc, blacs_h.ictxt);
            }
            else if (distributed_symmetry_chi0)
            {
                for (int j = 0; j < desc_nabf_nabf.n_loc(); ++j)
                {
                    const auto [J, col] = chi0.atbasis_abf.get_local_index(desc_nabf_nabf.indx_l2g_c(j));
                    for (int i = 0; i < desc_nabf_nabf.m_loc(); ++i)
                    {
                        const auto [I, row] = chi0.atbasis_abf.get_local_index(desc_nabf_nabf.indx_l2g_r(i));
                        const auto& block = chi0_wq.at(std::min(I, J)).at(std::max(I, J));
                        if (I == J)
                            temp_block(i, j) = 0.5 * (block(row, col) + std::conj(block(col, row)));
                        else
                            temp_block(i, j) = I < J ? block(row, col) : std::conj(block(col, row));
                    }
                }
                ScalapackConnector::pgemr2d_f(n_abf, n_abf, temp_block.ptr(), 1, 1, desc_nabf_nabf.desc,
                                             chi0_block.ptr(), 1, 1, work_desc.desc, blacs_h.ictxt);
                if (has_local_chi0_q) chi0.free_chi0_q(freq, q);
            }
            else
            {
                const auto gather_chi0 = [&](auto value, auto &transfer, auto &block) {
                    using T = decltype(value);
                    std::map<int, std::map<std::pair<int, std::array<double, 3>>, RI::Tensor<T>>> tensors;
                    for (const auto &[I, rights] : chi0_wq)
                        for (const auto &[J, chi] : rights)
                            set_tensor(tensors, value, I, J, chi);
                    if constexpr (std::is_same_v<T, double>)
                        if (real_input != chi0.get_real_gamma_chi0().end())
                            for (const auto &[I, rights] : real_input->second)
                                for (const auto &[J, chi] : rights)
                                    tensors[as_int(I)][{as_int(J), qa}] = RI::Tensor<double>(
                                        {chi0.atbasis_abf[I], chi0.atbasis_abf[J]}, chi.sptr());
                    if (has_local_chi0_q || real_input != chi0.get_real_gamma_chi0().end())
                    {
                        chi0.free_chi0_q(freq, q);
                        release_free_mem();
                    }
                    gather_tile(tensors, value, transfer, block,
                                "epsilon_prepare_chi0_2d_comm_map2",
                                "epsilon_prepare_chi0_2d_collect_block");
                };
                if (use_real_gamma)
                    gather_chi0(1.0, real_transfer, real_chi);
                else
                    gather_chi0(C_ONE, temp_block, chi0_block);
            }
            const auto dump_chi_tile = [&](const char *name, double threshold = 1e-15) {
                if (!debug) return;
                std::ostringstream file;
                file << std::fixed << std::setprecision(10) << name << "_qx_" << q.x
                     << "_qy_" << q.y << "_qz_" << q.z << "_freq_" << ifreq << ".mtx";
                if (use_real_gamma)
                    dump_blacs_debug_matrix(true, output_dir, file.str(), real_chi,
                                            work_desc, "", threshold);
                else
                    dump_blacs_debug_matrix(true, output_dir, file.str(), chi0_block,
                                            work_desc, "", threshold);
            };
            dump_chi_tile("chi0_block");
            global::profiler.stop("epsilon_prepare_chi0_2d");

#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
            if (use_gpu_replace_scalapack)
            {
                if (use_real_gamma)
                    LaConnector::copy_local(real_chi_ptr, real_chi.ptr(), real_count, work_desc);
                else
                {
                    LaConnector::copy_local(chi0_block_ptr, chi0_block.ptr(), chi0_block.size(), work_desc);
                    LaConnector::copy_local(coul_block_ptr, coul_block.ptr(), coul_block.size(), work_desc);
                }
            }
#endif
            profiler.start("epsilon_compute_eps", "Compute dielectric matrix");
            const auto multiply = [&](auto alpha, const auto *left, const auto *right, auto *out) {
                const auto zero = decltype(alpha){};
                LaConnector::pgemm('N', 'N', n_abf, n_abf, n_abf, alpha, left, 1, 1, work_desc,
                                   right, 1, 1, work_desc, zero, out, 1, 1, work_desc);
            };
            // epsilon = I - sqrt(V) chi0 sqrt(V).
            const auto build_dielectric = [&](const auto *factor, auto *chi, auto *scratch, auto one) {
                profiler.start("epsilon_compute_eps_pgemm_1", LIBRPA_VERBOSE_DEBUG);
                multiply(one, factor, chi, scratch);
                profiler.stop("epsilon_compute_eps_pgemm_1");
                profiler.start("epsilon_compute_eps_pgemm_2", LIBRPA_VERBOSE_DEBUG);
                multiply(-one, scratch, factor, chi);
                profiler.stop("epsilon_compute_eps_pgemm_2");
                LaConnector::pdam(1.0, chi, work_desc);
            };
            if (use_real_gamma)
                build_dielectric(real_s_ptr, real_chi_ptr, real_work_ptr, 1.0);
            else
                build_dielectric(coul_block_ptr, chi0_block_ptr, coul_chi0_block_ptr, C_ONE);

            if (gamma_full_headwing)
            {
                ofs_myid << get_timestamp() << "Perform the ABF-space head & wing overwrite"
                         << endl;
                if (df_headwing == nullptr)
                    throw LIBRPA_RUNTIME_ERROR("Head/wing dielectric function is not initialized");
                if (strict_2d_complete_wc_gamma)
                {
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
                    if (use_gpu_replace_scalapack)
                    {
                        if (chi0_block.size())
                            ddla::DDLA_CHECK(ddla::ddlaMemcpy(blacs_h.ddla_handle, chi0_block.ptr(),
                                chi0_block_ptr, chi0_block.size() * sizeof(complex<double>)));
                        ddla::DDLA_CHECK(ddla::ddlaSynchronize(blacs_h.ddla_handle));
                    }
#endif
                    const int n_coulomb = as_int(n_nonsingular);
                    // The complete Gamma Wc is assembled in the Coulomb eigenbasis.
                    ScalapackConnector::pgemm_f(
                        'N', 'N', n_abf, n_coulomb, n_abf, C_ONE, chi0_block.ptr(), 1, 1,
                        desc_nabf_nabf_opt.desc, coul_eigen_block.ptr(), 1, 1,
                        desc_nabf_nabf_opt.desc, C_ZERO, coul_chi0_block.ptr(), 1, 1,
                        desc_nabf_nabf_opt.desc);
                    ScalapackConnector::pgemm_f('C', 'N', n_coulomb, n_coulomb, n_abf, C_ONE,
                                                coul_eigen_block.ptr(), 1, 1,
                                                desc_nabf_nabf_opt.desc, coul_chi0_block.ptr(), 1,
                                                1, desc_nabf_nabf_opt.desc, C_ZERO,
                                                chi0_block.ptr(), 1, 1, desc_nabf_nabf_opt.desc);
                    df_headwing->rewrite_strict_2d_wc(chi0_block, ifreq, desc_nabf_nabf_opt,
                                                      strict_2d_regular_coulomb_basis, &blacs_h);
                    ScalapackConnector::pgemm_f(
                        'N', 'N', n_abf, n_coulomb, n_coulomb, C_ONE, coul_eigen_block.ptr(), 1, 1,
                        desc_nabf_nabf_opt.desc, chi0_block.ptr(), 1, 1, desc_nabf_nabf_opt.desc,
                        C_ZERO, coul_chi0_block.ptr(), 1, 1, desc_nabf_nabf_opt.desc);
                    ScalapackConnector::pgemm_f('N', 'C', n_abf, n_abf, n_coulomb, C_ONE,
                                                coul_chi0_block.ptr(), 1, 1,
                                                desc_nabf_nabf_opt.desc, coul_eigen_block.ptr(), 1,
                                                1, desc_nabf_nabf_opt.desc, C_ZERO,
                                                chi0_block.ptr(), 1, 1, desc_nabf_nabf_opt.desc);
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
                    if (use_gpu_replace_scalapack && chi0_block.size())
                        ddla::DDLA_CHECK(ddla::ddlaMemcpy(blacs_h.ddla_handle, chi0_block_ptr,
                            chi0_block.ptr(), chi0_block.size() * sizeof(complex<double>)));
#endif
                    // This is already complete Wc: no projector subtraction
                    // and no later multiplication by sqrt(Vc).
                }
                else
                {
                    // The caller chooses the execution domain and owns all storage.
                    ArrayDesc rewrite_desc(blacs_h);
                    rewrite_desc.init(n_abf, n_abf, nb_opt, nb_opt, 0, 0);
                    rewrite_desc.set_linear_algorithm(use_gpu_replace_scalapack ? "ddla" : linear_algorithm);
#ifdef LIBRPA_USE_DDLA
                    if (rewrite_desc.use_ddla_linear())
                    {
                        if (!use_gpu_replace_scalapack && blacs_h.ddla_cpu_handle == nullptr)
                            const_cast<BlacsCtxtHandler&>(blacs_h).init_ddla_handle(ddla::DdlaBackend::CPU);
                        rewrite_desc.set_ddla_handle(use_gpu_replace_scalapack
                            ? blacs_h.ddla_handle : blacs_h.ddla_cpu_handle);
                    }
#endif
                    ArrayDesc yd(blacs_h), wd(blacs_h), sd(blacs_h), cd(blacs_h);
                    const int m = 1 + n_abf - as_int(n_nonsingular);
                    yd.init(n_abf, m, nb_opt, nb_opt, 0, 0);
                    wd.init(n_abf, 3, nb_opt, nb_opt, 0, 0);
                    sd.init(m, m, nb_opt, nb_opt, 0, 0);
                    cd.init(3, 3, nb_opt, nb_opt, 0, 0);
                    for (auto* d : {&yd, &wd, &sd, &cd})
                    {
                        d->set_linear_algorithm(rewrite_desc.use_ddla_linear() ? "ddla" : "scalapack");
#ifdef LIBRPA_USE_DDLA
                        d->set_ddla_handle(rewrite_desc.ddla_handle());
#endif
                    }
                    const auto storage = [](const ArrayDesc& d) {
                        return std::max<size_t>(1, size_t(d.lld()) * d.n_loc());
                    };
                    const size_t full_count = storage(rewrite_desc);
                    const size_t work_count = std::max(full_count, storage(wd));
                    const size_t small_count = std::max(storage(sd), storage(cd));
                    std::vector<complex<double>> y_host(storage(yd)), wing_host(storage(wd));
                    ScalapackConnector::pgemr2d_f(n_abf, 1, head_direction.ptr(), 1, 1,
                        desc_head_direction.desc, y_host.data(), 1, 1, yd.desc, blacs_h.ictxt);
                    if (m > 1)
                    {
                        ScalapackConnector::pgemr2d_f(n_abf, m - 1,
                            use_gpu_replace_scalapack ? filtered_coulomb.data() : coul_eigen_block.ptr(), 1,
                            use_gpu_replace_scalapack ? 1 : as_int(n_nonsingular) + 1,
                            use_gpu_replace_scalapack ? desc_filtered_coulomb.desc : desc_nabf_nabf_opt.desc,
                            y_host.data(), 1, 2, yd.desc, blacs_h.ictxt);
                    }
                    const auto& wing = df_headwing->get_wing_auxiliary().at(ifreq);
                    for (int j = 0; j < wd.n_loc(); ++j)
                        for (int i = 0; i < wd.m_loc(); ++i)
                            wing_host[i + wd.lld() * j] = wing(wd.indx_l2g_r(i), wd.indx_l2g_c(j));
                    const auto apply_rewrite = [&](complex<double>* e, complex<double>* f,
                        complex<double>* t, complex<double>* s, const complex<double>* y,
                        complex<double>* z) {
                        // f contains sqrt(V), t contains distributed wing_mu.
                        LaConnector::pgemm('N', 'N', n_abf, 3, n_abf, C_ONE,
                            f, 1, 1, rewrite_desc, t, 1, 1, wd, C_ZERO, z, 1, 1, wd);
                        df_headwing->rewrite_eps_abf_space(e, f, t, s, y, z, ifreq,
                            rewrite_desc, yd, wd, sd, cd);
                    };
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
                    if (use_gpu_replace_scalapack)
                    {
                        const auto handle = rewrite_desc.ddla_handle();
                        // Thin wing layouts can exceed the full layout for n_abf<3.
                        const size_t extra_count = work_count > full_count ? work_count : 0;
                        ddla::vector<complex<double>> factor(handle, extra_count), scratch(handle, extra_count);
                        auto* factor_ptr = extra_count ? factor.data() : coul_block_ptr;
                        auto* scratch_ptr = extra_count ? scratch.data() : coul_chi0_block_ptr;
                        ddla::vector<complex<double>> y(handle, storage(yd)), z(handle, storage(wd)),
                            small(handle, small_count);
                        if (coul_block.size())
                            LaConnector::copy_local(factor_ptr, coul_block.ptr(), coul_block.size(), rewrite_desc);
                        LaConnector::copy_local(y.data(), y_host.data(), storage(yd), rewrite_desc);
                        LaConnector::copy_local(scratch_ptr, wing_host.data(), storage(wd), rewrite_desc);
                        LaConnector::synchronize(rewrite_desc);
                        apply_rewrite(chi0_block_ptr, factor_ptr, scratch_ptr,
                            small.data(), y.data(), z.data());
                    }
                    else
#endif
                    {
                        std::vector<complex<double>> factor(work_count), scratch(work_count),
                            small(small_count), z(storage(wd)), empty_e(chi0_block.size() ? 0 : full_count);
                        if (coul_block.size()) std::copy_n(coul_block.ptr(), coul_block.size(), factor.data());
                        std::copy(wing_host.begin(), wing_host.end(), scratch.begin());
                        apply_rewrite(chi0_block.size() ? chi0_block.ptr() : empty_e.data(),
                            factor.data(), scratch.data(), small.data(), y_host.data(), z.data());
                    }
                    const int filtered = n_abf - as_int(n_nonsingular);
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
                    if (use_gpu_replace_scalapack)
                    {
                        if (filtered > 0)
                        {
                            LaConnector::copy_local(coul_block_ptr, filtered_coulomb.data(),
                                storage(desc_filtered_coulomb), rewrite_desc);
                            LaConnector::synchronize(rewrite_desc);
                            LaConnector::pgemm('N', 'C', n_abf, n_abf, filtered, C_ONE,
                                coul_block_ptr, 1, 1, desc_filtered_coulomb,
                                coul_block_ptr, 1, 1, desc_filtered_coulomb,
                                C_ONE, chi0_block_ptr, 1, 1, desc_nabf_nabf_opt);
                        }
                        LaConnector::pdam(-1., chi0_block_ptr, desc_nabf_nabf_opt);
                    }
                    else
#endif
                    {
                        // The ordinary rewrite returns the retained inverse in
                        // ABF space, with zero filtered channels. Add their thin
                        // projector F, then subtract I: eps_inv + F - I =
                        // eps_inv - U_r * U_r^H. The strict 2D rewrite above already
                        // returns the complete Wc average and needs no subtraction.
                        const int n_filtered = n_abf - as_int(n_nonsingular);
                        if (n_filtered > 0)
                        {
                            const int first_filtered = as_int(n_nonsingular) + 1;
                            ScalapackConnector::pgemm_f(
                                'N', 'C', n_abf, n_abf, n_filtered, C_ONE, coul_eigen_block.ptr(), 1,
                                first_filtered, desc_nabf_nabf_opt.desc, coul_eigen_block.ptr(), 1,
                                first_filtered, desc_nabf_nabf_opt.desc, C_ONE, chi0_block.ptr(), 1, 1,
                                desc_nabf_nabf_opt.desc);
                        }
                        for (int i = 0; i != n_abf; ++i)
                        {
                            const int ilo = desc_nabf_nabf_opt.indx_g2l_r(i);
                            if (ilo < 0) continue;
                            const int jlo = desc_nabf_nabf_opt.indx_g2l_c(i);
                            if (jlo < 0) continue;
                            chi0_block(ilo, jlo) -= 1.0;
                        }
                    }
                }
            }
            else if (gamma_head_only)
            {
                ofs_myid << get_timestamp()
                         << " Entering dielectric matrix head overwrite" << endl;
                const auto target = epsmac_LF_imagfreq.at(as_size(ifreq));
                if (!std::isfinite(target))
                    throw std::invalid_argument("Imaginary-frequency dielectric head must be finite");
                if (use_real_gamma)
                    update_head(real_chi_ptr, real_head_ptr, real_work_ptr,
                                desc_gamma_head, target, real_head_h_ptr);
                else
                {
                    const auto *head = complex_head.ptr();
                    std::complex<double> *device_h = nullptr;
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
                    if (use_gpu_replace_scalapack)
                    {
                        head = gamma_head_eigen_device;
                        device_h = gamma_head_h_device;
                    }
#endif
                    update_head(chi0_block_ptr, head, coul_chi0_block_ptr,
                                desc_gamma_head, std::complex<double>{target, 0.0}, device_h);
                }
            }
            profiler.stop("epsilon_compute_eps");
            // debug for Coulomb, epsilon^{-1} - 1 = -0.75
            // for (int i = 0; i != n_abf; i++)
            // {
            //     for (int j = 0; j != n_abf; j++)
            //     {
            //         const int ilo = desc_nabf_nabf_opt.indx_g2l_r(i);
            //         if (ilo < 0) continue;
            //         const int jlo = desc_nabf_nabf_opt.indx_g2l_c(j);
            //         if (jlo < 0) continue;
            //         if (i == j)
            //             chi0_block(ilo, jlo) = -0.75;
            //         else
            //             chi0_block(ilo, jlo) = 0.0;
            //     }
            // }
            // debug for unfold shrink Wc
            // for (int i = 0; i != n_abf; i++)
            //{
            //     const int ilo = desc_nabf_nabf_opt.indx_g2l_r(i);
            //     if (ilo < 0) continue;
            //     for (int j = 0; j != n_abf; j++)
            //     {
            //         const int jlo = desc_nabf_nabf_opt.indx_g2l_c(j);
            //         if (jlo < 0) continue;
            //         if (i == j)
            //             chi0_block(ilo, jlo) = 1.0;
            //         else
            //             chi0_block(ilo, jlo) = 0.0;
            //     }
            // }
            // debug end
            // Ordinary full Gamma head/wing exports the projected
            // correlation-only inverse; strict 2D exports complete Wc.
            // Other branches export their dielectric matrix before solve.
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
            if (debug && use_gpu_replace_scalapack)
            {
                // Every GPU branch updates its device tile before this host export.
                if (use_real_gamma)
                    LaConnector::copy_local(real_chi.ptr(), real_chi_ptr, real_count, work_desc);
                else
                    LaConnector::copy_local(chi0_block.ptr(), chi0_block_ptr, chi0_block.size(), work_desc);
                ddla::DDLA_CHECK(ddla::ddlaSynchronize(blacs_h.ddla_handle));
            }
#endif
            dump_chi_tile("epsinv_minus_identity", use_real_gamma && !gamma_head_only ? 1e-15 : 1e-10);

            profiler.start("epsilon_to_wc");
            if (strict_2d_complete_wc_gamma)
            {
                if (ifreq == 0 && comm_h.is_root())
                    std::cout << "Skipping factorized q=0 Coulomb multiplication because the "
                                 "strict 2D branch already contains the complete Gamma-cell Wc "
                                 "average."
                              << std::endl;
            }
            else if (gamma_full_headwing)
            {
                // The retained projector was subtracted in ABF space; multiply
                // the correlation-only inverse by sqrt(coulwc) on both sides.
#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
                if(use_gpu_replace_scalapack)
                {
                    coulwc_block_ptr = coul_block_ptr;
                    ddla::DDLA_CHECK(ddla::ddlaMemcpy(blacs_h.ddla_handle, coulwc_block_ptr, coulwc_block.ptr(), coulwc_block.size() * sizeof(complex<double>)));
                }
#endif
                global::profiler.start("epsilon_multiply_coulwc_1", "Multiply truncated Coulomb",
                                      LIBRPA_VERBOSE_DEBUG);
                LaConnector::pgemm('N', 'N', n_abf, n_abf, n_abf, {1.0, 0.0},
                        coulwc_block_ptr, 1, 1, desc_nabf_nabf_opt,
                        chi0_block_ptr, 1, 1, desc_nabf_nabf_opt, {0.0, 0.0},
                        coul_chi0_block_ptr, 1, 1, desc_nabf_nabf_opt);
                LaConnector::pgemm('N', 'N', n_abf, n_abf, n_abf, {1.0, 0.0},
                        coul_chi0_block_ptr, 1, 1, desc_nabf_nabf_opt,
                        coulwc_block_ptr, 1, 1, desc_nabf_nabf_opt, {0.0, 0.0},
                        chi0_block_ptr, 1, 1, desc_nabf_nabf_opt);
                global::profiler.stop("epsilon_multiply_coulwc_1");
            }
            else
            {
                // Solve epsilon * X = sqrt(Vc), then form sqrt(Vc) * (X - sqrt(Vc)).
                global::profiler.start("epsilon_solver_coulwc_1", "epsilon_solver_coulwc",
                                       LIBRPA_VERBOSE_DEBUG);
                if (use_real_gamma)
                {
                    LaConnector::copy_local(real_work_ptr, real_sc_ptr, real_count, work_desc);
                    // The gather can replace the host transfer allocation at every frequency.
                    // Borrow its current storage only for the duration of this solve.
                    double *backup = real_dielectric_backup;
                    if (gamma_head_only && !backup && real_count)
                    {
                        if (real_transfer.size() >= real_count)
                            backup = real_transfer.ptr();
                        else
                        {
                            real_dielectric_backup_host.resize(real_count);
                            backup = real_dielectric_backup_host.data();
                        }
                    }
                    try
                    {
                        solve_dielectric_system(real_chi_ptr, real_work_ptr, work_desc,
                                                gamma_head_only, backup);
                    }
                    catch (...)
                    {
                        global::profiler.stop("epsilon_solver_coulwc_1");
                        throw;
                    }
                    for (std::size_t offset = 0; offset < real_count;)
                    {
                        const auto chunk = std::min(real_count - offset,
                            as_size(std::numeric_limits<int>::max()));
                        LaConnector::axpy(as_int(chunk), -1.0, real_sc_ptr + offset, 1,
                                          real_work_ptr + offset, 1, blacs_h);
                        offset += chunk;
                    }
                }
                else
                {
#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
                    if (use_gpu_replace_scalapack)
                    {
                        coulwc_block_ptr = coul_block_ptr;
                        ddla::DDLA_CHECK(ddla::ddlaMemcpy(blacs_h.ddla_handle, coulwc_block_ptr, coulwc_block.ptr(), coulwc_block.size() * sizeof(std::complex<double>)));
                        ddla::DDLA_CHECK(ddla::ddlaMemcpy(blacs_h.ddla_handle, coul_chi0_block_ptr, coulwc_block_ptr, coulwc_block.size() * sizeof(std::complex<double>)));
                    }
                    else
#endif
                    if (coulwc_block.size() > 0)
                        memcpy(coul_chi0_block_ptr, coulwc_block_ptr, coulwc_block.size() * sizeof(std::complex<double>));
                    try
                    {
                        solve_dielectric_system(chi0_block_ptr, coul_chi0_block_ptr, work_desc,
                            work_desc, gamma_head_only, dielectric_backup);
                    }
                    catch (...)
                    {
                        global::profiler.stop("epsilon_solver_coulwc_1");
                        throw;
                    }
                    LaConnector::axpy(coulwc_block.size(), {-1.0, 0.0}, coulwc_block_ptr, 1, coul_chi0_block_ptr, 1, blacs_h);
                }
                global::profiler.stop("epsilon_solver_coulwc_1");

                global::profiler.start("epsilon_multiply_coulwc_2",
                                       "Multiply truncated Coulomb", LIBRPA_VERBOSE_DEBUG);
                if (use_real_gamma)
                    multiply(1.0, real_sc_ptr, real_work_ptr, real_chi_ptr);
                else
                    multiply(C_ONE, coulwc_block_ptr, coul_chi0_block_ptr, chi0_block_ptr);
                global::profiler.stop("epsilon_multiply_coulwc_2");
            }
            profiler.stop("epsilon_to_wc");
            const auto save_tile = [&](auto &block, const auto *pointer, auto &output) {
#if defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA)
                if (use_gpu_replace_scalapack)
                {
                    LaConnector::copy_local(block.ptr(), pointer, block.size(), work_desc);
                    ddla::DDLA_CHECK(ddla::ddlaSynchronize(blacs_h.ddla_handle));
                }
#endif
                ScalapackConnector::pgemr2d_f(n_abf, n_abf, block.ptr(), 1, 1, work_desc.desc,
                                             output.ptr(), 1, 1, ad.desc, blacs_h.ictxt);
            };
            if (use_real_gamma)
            {
                auto &output = Wc_freq_q.real_q[freq][q];
                if (owned) output = std::move(real_chi);
                else
                {
                    output = init_local_mat<double>(ad, MAJOR::COL);
                    save_tile(real_chi, real_chi_ptr, output);
                }
            }
            else
            {
                auto &output = Wc_freq_q.complex_q[freq][q];
                if (owned) output = std::move(chi0_block);
                else
                {
                    output = init_local_mat<std::complex<double>>(ad, MAJOR::COL);
                    save_tile(chi0_block, chi0_block_ptr, output);
                }
            }
            profiler.stop("epsilon_wc_work_q_omega");

            librpa_int::global::lib_printf_root("Time for Wc(i_q=%zu, i_omega=%d) (seconds, Wall/CPU): %f %f\n",
                    global_iq, ifreq + 1,
                    global::profiler.get_wall_time_last("epsilon_wc_work_q_omega"),
                    global::profiler.get_cpu_time_last("epsilon_wc_work_q_omega"));
        }
    }
#else
    throw std::logic_error("need compilation with LibRI");
#endif
    global::profiler.stop("compute_Wc_freq_q_work");
    librpa_int::global::lib_printf_root("Time for Wc computation (seconds, Wall/CPU): %f %f\n",
            global::profiler.get_wall_time_last("compute_Wc_freq_q_work"),
            global::profiler.get_cpu_time_last("compute_Wc_freq_q_work"));

    return Wc_freq_q;
}

} // namespace

void validate_wc_local_matrix_size(const ArrayDesc &desc, const MpiCommHandler &dataset_comm)
{
    const int nr = desc.m_loc(), nc = desc.n_loc();
    const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
    // Avoid matrix_m's signed dimension product, including on 32-bit size_t.
    const int invalid = nr < 0 || nc < 0 ||
        (nc != 0 && static_cast<std::size_t>(nr) > limit / static_cast<std::size_t>(nc));
    int any_invalid = 0;
    dataset_comm.allreduce(&invalid, &any_invalid, 1, MPI_MAX);
    if (any_invalid)
        throw LIBRPA_RUNTIME_ERROR(
            "W q-parallel local matrix exceeds matrix_m's INT_MAX element limit; "
            "reduce the SCF k-point group count or disable use_kpara_scf_eigvec");
}

WcFreqQResult compute_Wc_freq_q(
    Chi0 &chi0, const atpair_k_cplx_mat_t &coulmat_eps, const atpair_k_cplx_mat_t &coulmat_wc,
    double sqrt_coulomb_threshold, bool replace_w_head, int option_dielect_func,
    const std::vector<double> &epsmac_LF_imagfreq, diele_func *df_headwing,
    const BlacsCtxtHandler &blacs_h, const ArrayDesc &ad, bool debug, const char *output_dir,
    bool use_gpu_replace_scalapack, const std::string &eigensolver_method,
    const std::string &linear_algorithm)
{
    const auto &world = blacs_h.comm_h();
    const auto &scf = chi0.kblacs_ctxt;
    const int enabled = chi0.is_mf_eigvec_k_distributed();
    const bool cpu = !use_gpu_replace_scalapack && linear_algorithm != "ddla" &&
                     eigensolver_method != "ddla";
    const bool scalar_gamma = cpu && gw_repro::small_gamma(ad.m(), chi0.tfg.size()) &&
        chi0.active_qpoints().size() == 1 && is_gamma_point(chi0.active_qpoints().front()) &&
        chi0.pbc.get_n_cells_bvk() == 1 && chi0.pbc.kfrac_list.size() == 1 &&
        is_gamma_point(chi0.pbc.kfrac_list.front()) && !chi0.use_symmetry_context &&
        chi0.mf.get_n_spinor() == 1 && (epsmac_LF_imagfreq.empty() ||
        (option_dielect_func != 3 && option_dielect_func != 53));
    const bool small = gw_repro::small_screening(ad.m(), chi0.tfg.size());
    const gw_repro::LocalBlas blas(cpu && (small || scalar_gamma));
    const bool by_frequency = scalar_gamma && (world.nprocs > 1 ||
        (ad.m() >= 256 && !debug && epsmac_LF_imagfreq.empty() &&
         gw_repro::LocalBlas::product_threads() > 1));
    const bool per_q = by_frequency || (world.nprocs > 1 && cpu && small &&
                                         !chi0.active_qpoints().empty());
    const int n_q_groups = per_q ? world.nprocs : (enabled ? scf.process_shape().nprocs_kpoint : 1);
    const int settings[2] = {enabled, n_q_groups};
    int minimum[2], maximum[2];
    world.allreduce(settings, minimum, 2, MPI_MIN);
    world.allreduce(settings, maximum, 2, MPI_MAX);
    if (minimum[0] != maximum[0] || minimum[1] != maximum[1] ||
        minimum[1] < 1 || world.nprocs % minimum[1] != 0)
        throw LIBRPA_RUNTIME_ERROR(
            "W requires consistent use_kpara_scf_eigvec and SCF process groups across ranks");
    if (enabled)
    {
        int relation = MPI_UNEQUAL;
        MPI_Comm_compare(world.comm, scf.comm_global_h.comm, &relation);
        if (relation != MPI_IDENT && relation != MPI_CONGRUENT)
            throw LIBRPA_RUNTIME_ERROR("W SCF k context must match the dataset rank order");
    }
    const std::vector<Vector3_Order<double>> qpoints(chi0.active_qpoints().begin(),
                                                    chi0.active_qpoints().end());
    const bool gamma_only = qpoints.size() == 1 && is_gamma_point(qpoints.front()) &&
        chi0.pbc.get_n_cells_bvk() == 1 && chi0.pbc.kfrac_list.size() == 1 &&
        is_gamma_point(chi0.pbc.kfrac_list.front());
    const bool small_complex_gamma = per_q && gamma_only && chi0.use_symmetry_context &&
        !chi0.qstar_only_symmetry && can_symmetrize_symmetry_chi0_ibz_blocks(
            chi0.symmetry_context, chi0.atbasis_abf.build_species_basis_layouts(chi0.symmetry_context.atom_to_type),
            build_atom_nabf_map(chi0.atbasis_abf), chi0.pbc);
    if (!by_frequency && (n_q_groups == 1 || qpoints.empty() || (gamma_only && !small_complex_gamma)))
        return compute_Wc_freq_q_impl(chi0, coulmat_eps, coulmat_wc, sqrt_coulomb_threshold,
            replace_w_head, option_dielect_func, epsmac_LF_imagfreq, df_headwing,
            blacs_h, ad, debug, output_dir, use_gpu_replace_scalapack,
            eigensolver_method, linear_algorithm, qpoints, nullptr);
#ifndef LIBRPA_USE_LIBRI
    throw LIBRPA_RUNTIME_ERROR("W q parallelism requires LibRI");
#else
    // Use the existing SCF group decomposition, including its rank order.
    // Separate W handles keep numerical resource ownership local to this call.
    KPointBlacsParallelContext pool(
        per_q ? KPointBlacsProcessShape(world.nprocs, 1) : scf.process_shape(), world.comm,
        std::max<int>(n_q_groups, qpoints.size()), per_q ? CTXT_LAYOUT::R : scf.blacs_h.layout,
        per_q ? KPointBlacsRankLayout::CONTIGUOUS_BLACS : scf.rank_layout());
    auto &grid = pool.blacs_h;
    if (!per_q && (grid.nprows != scf.blacs_h.nprows || grid.npcols != scf.blacs_h.npcols))
        grid.set_grid(scf.blacs_h.nprows, scf.blacs_h.npcols, scf.blacs_h.layout);
#ifdef LIBRPA_USE_DDLA
    if (use_gpu_replace_scalapack) grid.init_ddla_handle(ddla::DdlaBackend::GPU);
    else if (linear_algorithm == "ddla" || eigensolver_method == "ddla")
        grid.init_ddla_handle(ddla::DdlaBackend::CPU);
#endif
    ArrayDesc local_desc(grid);
    const int n = ad.m();
    const int nb = per_q ? n : get_capped_blacs_block_size(n, std::min(128, ad.nb()), grid);
    local_desc.init(n, n, nb, nb, 0, 0);
    validate_wc_local_matrix_size(local_desc, world);
    WcCollectionRequest collection_request;
    std::vector<double> frequencies;
    prepare_wc_input_collectively(world, "collection request", [&]
    {
        frequencies = chi0.tfg.get_freq_nodes();
        collection_request = make_wc_collection_request(chi0.atbasis_abf, local_desc);
    });
    const WcCollectionRequest empty_request;
    // A missing source tile or a failed allocation must reach every rank
    // before any of them enters the cross-context redistribution.
    const auto redistribute = [&](auto &local, auto &output, const auto &q, double freq,
                                  bool source, auto dummy) {
        using Scalar = decltype(dummy);
        std::array<int, 9> desc;
        std::copy_n(local_desc.desc, 9, desc.begin());
        if (!source) desc[1] = -1;
        auto *from = &dummy;
        auto *to = &dummy;
        prepare_wc_input_collectively(world, "output redistribution", [&] {
            if (source) from = local.at(freq).at(q).ptr();
            auto &blocks = output[freq];
            const auto inserted = blocks.emplace(q, init_local_mat<Scalar>(ad, MAJOR::COL));
            if (!inserted.second) throw LIBRPA_RUNTIME_ERROR("Duplicate W output tile");
            to = inserted.first->second.ptr();
        });
        ScalapackConnector::pgemr2d_f(n, n, from, 1, 1, desc.data(), to, 1, 1, ad.desc, blacs_h.ictxt);
    };
    // Real Gamma has one q. Distribute whole frequencies instead, reusing
    // the scalar solver on one-rank BLACS groups. Store only local inputs.
    if (by_frequency)
    {
        const auto &q = qpoints.front();
        const auto owner = [&](double f) { return chi0.tfg.get_freq_index(f) % world.nprocs; };
        const auto mine = [&](double f) { return owner(f) == pool.kpoint_group_id(); };
        WcPreparedInputs input{collection_request};
        const bool works = pool.kpoint_group_id() < chi0.tfg.get_n_grids();
        const auto &request = works ? collection_request : empty_request;
        input.gamma_eps = collect_wc_coulomb<double>(
            chi0, coulmat_eps, q, world, local_desc, works, request);
        int separate = &coulmat_eps != &coulmat_wc, any_separate = 0;
        world.allreduce(&separate, &any_separate, 1, MPI_MAX);
        if (any_separate)
            input.gamma_wc = collect_wc_coulomb<double>(
                chi0, coulmat_wc, q, world, local_desc, works, request, true);
        for (const auto f : frequencies)
        {
            auto block = collect_gamma_chi0(chi0, f, q, world, local_desc, mine(f),
                                            mine(f) ? request : empty_request);
            prepare_wc_input_collectively(world, "Gamma retention", [&]
            {
                if (mine(f)) input.gamma.emplace(f, std::move(block));
            });
        }
        WcFreqQResult local, output;
        std::string error;
        try
        {
            if (!input.gamma.empty())
                local = compute_Wc_freq_q_impl(chi0, coulmat_eps, coulmat_wc, sqrt_coulomb_threshold,
                    replace_w_head, option_dielect_func, epsmac_LF_imagfreq, df_headwing,
                    grid, local_desc, debug, output_dir, use_gpu_replace_scalapack,
                    eigensolver_method, linear_algorithm, qpoints, &input);
        }
        catch (const std::exception &e) { error = e.what(); }
        check_chi0_collective_error(world, error);
        if (world.nprocs == 1) return local;
        for (const auto f : frequencies)
        {
            redistribute(local.real_q, output.real_q, q, f, mine(f), double{});
            if (mine(f)) local.real_q.erase(f);
        }
        return output;
    }

    global::lib_printf_root("W q parallelism: %d groups, %d MPI ranks per group, %d x %d BLACS grid\n",
        n_q_groups, world.nprocs / n_q_groups, grid.nprows, grid.npcols);
    WcMatrices result;
    for (std::size_t wave = 0; wave < qpoints.size(); wave += n_q_groups)
    {
        WcPreparedInputs input{collection_request};
        const auto end = std::min(qpoints.size(), wave + n_q_groups);
        printf_comm_root(world, "Computing Wc(q) batch, %zu-%zu / %zu\n",
                         wave + 1, end, qpoints.size());
        global::profiler.start("epsilon_q_pool_collect");
        for (std::size_t iq = wave; iq < end; ++iq)
        {
            const bool target = pool.kpoint_group_id() == static_cast<int>(iq - wave);
            // The descriptor and basis do not change between q points or frequencies.
            const auto &request = target ? collection_request : empty_request;
            auto veps = collect_wc_coulomb(chi0, coulmat_eps, qpoints[iq], world, local_desc, target, request);
            auto vwc = collect_wc_coulomb(chi0, coulmat_wc, qpoints[iq], world, local_desc, target, request, true);
            if (target) { input.coulomb_eps = std::move(veps); input.coulomb_wc = std::move(vwc); }
            for (double freq : frequencies)
            {
                if (small_complex_gamma)
                    prepare_wc_input_collectively(world, "real Gamma input", [&]
                    {
                        chi0.promote_real_gamma_chi0(freq);
                    });
                auto response = collect_wc_chi0(chi0, freq, qpoints[iq], world, local_desc, target, request, per_q);
                prepare_wc_input_collectively(world, "chi0 retention", [&]
                {
                    if (target) input.chi0.emplace(freq, std::move(response));
                });
            }
        }
        global::profiler.stop("epsilon_q_pool_collect");
        WcMatrices local;
        std::string error;
        const std::size_t iq = wave + pool.kpoint_group_id();
        try
        {
            if (iq < end)
            {
                global::ofs_myid << "W q task: group=" << pool.kpoint_group_id()
                    << " q_index=" << iq << " pool_rank=" << grid.myid << '\n';
                auto screened = compute_Wc_freq_q_impl(chi0, coulmat_eps, coulmat_wc,
                    sqrt_coulomb_threshold, replace_w_head, option_dielect_func,
                    epsmac_LF_imagfreq, df_headwing, grid, local_desc, debug, output_dir,
                    use_gpu_replace_scalapack, eigensolver_method, linear_algorithm,
                    {qpoints[iq]}, &input, iq);
                if (!screened.real_q.empty())
                    throw LIBRPA_RUNTIME_ERROR("W q groups require complex multi-k screening");
                local = std::move(screened.complex_q);
            }
        }
        catch (const std::exception &e) { error = e.what(); }
        // A collective numerical failure in one pool must reach every dataset
        // rank before any rank starts the cross-context output redistribution.
        check_chi0_collective_error(world, error);
        global::profiler.start("epsilon_q_pool_redistribute");
        for (std::size_t item = wave; item < end; ++item)
        {
            const bool source = pool.kpoint_group_id() == static_cast<int>(item - wave);
            for (double freq : frequencies)
            {
                redistribute(local, result, qpoints[item], freq, source, std::complex<double>{});
                if (source) local.at(freq).erase(qpoints[item]);
            }
        }
        global::profiler.stop("epsilon_q_pool_redistribute");
    }
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
    pool.finalize();
    // Pool destruction selects its own handle's device; restore caller handle.
    if (use_gpu_replace_scalapack) ddla::DDLA_CHECK(ddla::ddlaSetDevice(blacs_h.ddla_handle));
#endif
    WcFreqQResult output;
    output.complex_q = std::move(result);
    return output;
#endif
}

void unfold_Wc_freq_q_blacs(
    std::map<double, std::map<Vector3_Order<double>, Matz>> &Wc_freq_q,
    std::map<Vector3_Order<double>, ComplexMatrix> &sinvS,
    const vector<Vector3_Order<double>> &qlist,
    const BlacsCtxtHandler &blacs_h,
    const ArrayDesc &desc_small,
    const ArrayDesc &desc_full)
{
    using global::profiler;

    const int n_small = desc_small.m();
    const int n_full = desc_full.m();
    if (desc_small.n() != n_small || desc_full.n() != n_full)
        throw LIBRPA_RUNTIME_ERROR("Cannot unfold Wc with non-square descriptors");

    ArrayDesc desc_sl(blacs_h);
    desc_sl.init(n_small, n_full, desc_small.mb(), desc_full.nb(), 0, 0);
    auto u_block = init_local_mat<complex<double>>(desc_sl, MAJOR::COL);
    auto Wc_u = init_local_mat<complex<double>>(desc_sl, MAJOR::COL);
    auto Wc_full_block = init_local_mat<complex<double>>(desc_full, MAJOR::COL);

    for (auto &[freq, q_Wc] : Wc_freq_q)
    {
        for (const auto &q : qlist)
        {
            const auto q_iter = q_Wc.find(q);
            if (q_iter == q_Wc.end()) continue;
            const auto sinvS_iter = sinvS.find(q);
            if (sinvS_iter == sinvS.end())
                throw LIBRPA_RUNTIME_ERROR("Cannot unfold Wc: missing shrink_sinvS q-point");
            const auto &U = sinvS_iter->second;
            if (U.nr != n_small || U.nc != n_full)
                throw LIBRPA_RUNTIME_ERROR("Cannot unfold Wc: shrink_sinvS dimensions do not match descriptors");

            u_block.zero_out();
            Wc_u.zero_out();
            Wc_full_block.zero_out();
            for (int ir = 0; ir != U.nr; ++ir)
            {
                const int ilo = desc_sl.indx_g2l_r(ir);
                if (ilo < 0) continue;
                for (int ic = 0; ic != U.nc; ++ic)
                {
                    const int jlo = desc_sl.indx_g2l_c(ic);
                    if (jlo < 0) continue;
                    u_block(ilo, jlo) = U(ir, ic);
                }
            }

            profiler.start("unfold_Wc_q_1");
            ScalapackConnector::pgemm_f('N', 'N', n_small, n_full, n_small,
                                        1.0, q_iter->second.ptr(), 1, 1,
                                        desc_small.desc, u_block.ptr(), 1, 1,
                                        desc_sl.desc, 0.0, Wc_u.ptr(), 1, 1,
                                        desc_sl.desc);
            profiler.stop("unfold_Wc_q_1");
            profiler.start("unfold_Wc_q_2");
            ScalapackConnector::pgemm_f('C', 'N', n_full, n_full, n_small,
                                        1.0, u_block.ptr(), 1, 1,
                                        desc_sl.desc, Wc_u.ptr(), 1, 1,
                                        desc_sl.desc, 0.0,
                                        Wc_full_block.ptr(), 1, 1,
                                        desc_full.desc);
            profiler.stop("unfold_Wc_q_2");
            q_iter->second = Wc_full_block.copy();
        }
    }
}

static void fill_blacs_local_from_dense(Matz& local_matrix,
                                        const ArrayDesc& desc,
                                        const ComplexMatrix& dense_matrix)
{
    if (dense_matrix.nr != desc.m() || dense_matrix.nc != desc.n())
    {
        throw LIBRPA_RUNTIME_ERROR("Dense symmetry rotation matrix dimension mismatch");
    }
    local_matrix.zero_out();
    for (int i_lo = 0; i_lo != desc.m_loc(); ++i_lo)
    {
        const int i_glo = desc.indx_l2g_r(i_lo);
        for (int j_lo = 0; j_lo != desc.n_loc(); ++j_lo)
        {
            const int j_glo = desc.indx_l2g_c(j_lo);
            local_matrix(i_lo, j_lo) = dense_matrix(i_glo, j_glo);
        }
    }
}

static Matz rotate_symmetry_blacs_wq(const Matz& Wq_rep,
                                     const ArrayDesc& desc,
                                     const ComplexMatrix& transform_dense,
                                     const bool use_time_reversal)
{
    if (desc.m() != desc.n())
    {
        throw LIBRPA_RUNTIME_ERROR("Dense Wc symmetry restore requires a square descriptor");
    }
    const int n = desc.m();
    auto transform = init_local_mat<cplxdb>(desc, MAJOR::COL);
    auto tmp = init_local_mat<cplxdb>(desc, MAJOR::COL);
    auto Wq_member = init_local_mat<cplxdb>(desc, MAJOR::COL);
    fill_blacs_local_from_dense(transform, desc, transform_dense);

    if (use_time_reversal)
    {
        auto transform_conj = transform.copy();
        transform_conj.conj();
        auto Wq_conj = Wq_rep.copy();
        Wq_conj.conj();
        ScalapackConnector::pgemm_f('N', 'N', n, n, n, 1.0,
                                    transform_conj.ptr(), 1, 1, desc.desc,
                                    Wq_conj.ptr(), 1, 1, desc.desc,
                                    0.0, tmp.ptr(), 1, 1, desc.desc);
        ScalapackConnector::pgemm_f('N', 'T', n, n, n, 1.0,
                                    tmp.ptr(), 1, 1, desc.desc,
                                    transform.ptr(), 1, 1, desc.desc,
                                    0.0, Wq_member.ptr(), 1, 1, desc.desc);
    }
    else
    {
        ScalapackConnector::pgemm_f('N', 'N', n, n, n, 1.0,
                                    transform.ptr(), 1, 1, desc.desc,
                                    Wq_rep.ptr(), 1, 1, desc.desc,
                                    0.0, tmp.ptr(), 1, 1, desc.desc);
        ScalapackConnector::pgemm_f('N', 'C', n, n, n, 1.0,
                                    tmp.ptr(), 1, 1, desc.desc,
                                    transform.ptr(), 1, 1, desc.desc,
                                    0.0, Wq_member.ptr(), 1, 1, desc.desc);
    }
    return Wq_member;
}

static Matz restore_symmetry_blacs_wq_to_star_source(const Matz& Wq_source,
                                                     const ArrayDesc& desc,
                                                     const ComplexMatrix& source_transform_dense,
                                                     const bool source_uses_time_reversal)
{
    if (desc.m() != desc.n())
    {
        throw LIBRPA_RUNTIME_ERROR("Dense Wc symmetry source restore requires a square descriptor");
    }
    const int n = desc.m();
    auto source_transform = init_local_mat<cplxdb>(desc, MAJOR::COL);
    auto tmp = init_local_mat<cplxdb>(desc, MAJOR::COL);
    auto Wq_star = init_local_mat<cplxdb>(desc, MAJOR::COL);
    fill_blacs_local_from_dense(source_transform, desc, source_transform_dense);

    auto Wq_effective = Wq_source.copy();
    if (source_uses_time_reversal)
    {
        Wq_effective.conj();
    }

    ScalapackConnector::pgemm_f('C', 'N', n, n, n, 1.0,
                                source_transform.ptr(), 1, 1, desc.desc,
                                Wq_effective.ptr(), 1, 1, desc.desc,
                                0.0, tmp.ptr(), 1, 1, desc.desc);
    ScalapackConnector::pgemm_f('N', 'N', n, n, n, 1.0,
                                tmp.ptr(), 1, 1, desc.desc,
                                source_transform.ptr(), 1, 1, desc.desc,
                                0.0, Wq_star.ptr(), 1, 1, desc.desc);
    return Wq_star;
}

std::map<Vector3_Order<double>, Matz> restore_symmetry_dense_wq_map(
    const std::map<Vector3_Order<double>, Matz> &Wq_rep_map, const PeriodicBoundaryData &pbc,
    const SymmetryQPointView &qpoint_view, const SymmetryContext &symmetry_context,
    const AtomicBasis &atbasis_Wc, const ArrayDesc &ad_Wc)
{
    const auto atom_nabf = build_atom_nabf_map(atbasis_Wc);
    const auto abf_layouts =
        atbasis_Wc.build_species_basis_layouts(symmetry_context.atom_to_type);
    if (!symmetry_species_layouts_match_atom_counts(
            abf_layouts, symmetry_context.atom_to_type, atom_nabf))
    {
        throw LIBRPA_RUNTIME_ERROR("Dense Wc symmetry restore ABF layout mismatch");
    }

    // A BLACS partition through a spherical shell changes the association
    // of both products U^H W U and U W U^H. Redistribute only the current
    // representative and its current image, leaving the storage distributed.
    const int n = ad_Wc.m();
    const bool one_block = gw_repro::active() && ad_Wc.nprocs() > 1 && n <= 256;
    ArrayDesc full;
    if (one_block)
    {
        full = ArrayDesc(ad_Wc.ictxt());
        full.init(n, n, n, n, 0, 0);
    }
    const auto &rotation_desc = one_block ? full : ad_Wc;
    const auto redistribute = [&](const Matz &in, const ArrayDesc &src, const ArrayDesc &dest) {
        auto out = init_local_mat<cplxdb>(dest, MAJOR::COL);
        ScalapackConnector::pgemr2d_f(n, n, in.ptr(), 1, 1, src.desc,
                                      out.ptr(), 1, 1, dest.desc, ad_Wc.ictxt());
        return out;
    };
    // For independent stars, assign complete rotations to different
    // ranks. Keep at most 8 MiB of queued dense inputs and images per rank.
    // Larger batches retain the streaming one-image path above.
    using Point = Vector3_Order<double>;
    const auto &reps = qpoint_view.representatives;
    std::map<Point, ArrayDesc> owners;
    std::map<Point, Matz> inputs;
    std::map<Point, std::pair<Point, Matz>> images;
    std::unique_ptr<BlacsCtxtHandler> single;
    ArrayDesc local;
    if (one_block && reps.size() > 1)
    {
        std::vector<std::size_t> load(ad_Wc.nprocs(), 0), order(reps.size());
        std::iota(order.begin(), order.end(), 0);
        const auto count = [&](std::size_t iq) { return qpoint_view.members.at(reps[iq]).size(); };
        std::stable_sort(order.begin(), order.end(),
                         [&](auto a, auto b) { return count(a) > count(b); });
        for (auto iq : order)
        {
            auto lightest = std::min_element(load.begin(), load.end());
            const int p = static_cast<int>(lightest - load.begin());
            *lightest += count(iq);
            auto &dest = owners.emplace(reps[iq], ArrayDesc(ad_Wc.ictxt())).first->second;
            dest.init(n, n, n, n, p / ad_Wc.npcols(), p % ad_Wc.npcols());
        }
        if (n > 0 && *std::max_element(load.begin(), load.end()) <= 524288u / n / n)
        {
            single = std::make_unique<BlacsCtxtHandler>(MPI_COMM_SELF);
            single->init();
            single->set_grid(1, 1);
            local.reset_handler(*single);
            local.init(n, n, n, n, 0, 0);
            for (const auto &q : reps)
            {
                auto it = find_matching_symmetry_qpoint(Wq_rep_map, q);
                if (it == Wq_rep_map.end())
                    throw LIBRPA_RUNTIME_ERROR("Dense Wc symmetry restore is missing a representative q");
                inputs[q] = redistribute(it->second, ad_Wc, owners.at(q));
            }
        }
    }
    std::map<Vector3_Order<double>, Matz> Wq_full_map;
    for (const auto& q_rep : reps)
    {
        const auto Wq_iter = find_matching_symmetry_qpoint(Wq_rep_map, q_rep);
        if (Wq_iter == Wq_rep_map.end())
        {
            throw LIBRPA_RUNTIME_ERROR("Dense Wc symmetry restore is missing a representative q");
        }
        const Vector3_Order<double> q_rep_frac{pbc.latvec * Wq_iter->first};
        const auto& star =
            find_symmetry_kstar_for_kpoint(symmetry_context.kstars, q_rep_frac,
                                           "dense Wc q-star restore");
        const auto& members = qpoint_view.members.at(q_rep);
        auto find_star_member_index = [](const SymmetryKStar& star,
                                         const Vector3_Order<double>& q_frac)
        {
            for (std::size_t imember = 0; imember != star.members.size(); ++imember)
            {
                if (same_fractional_kpoint(star.members[imember].k_bz, q_frac, 1e-5))
                {
                    return imember;
                }
            }
            return star.members.size();
        };
        const auto source_member_index = find_star_member_index(star, q_rep_frac);
        if (source_member_index == star.members.size())
        {
            throw LIBRPA_RUNTIME_ERROR("Dense Wc symmetry restore could not find the representative in its q-star");
        }
        const auto& source_member = star.members[source_member_index];
        const auto source_transform = build_symmetry_kspace_operator_transform_matrix(
            symmetry_context, abf_layouts, source_member, atom_nabf, star.k_ibz,
            source_member.time_reversal, &q_rep_frac);
        const bool owned = !single || owners.at(q_rep).is_src();
        Matz Wq_star_source;
        if (owned)
        {
            Matz representative;
            if (single) representative = std::move(inputs.at(q_rep));
            else if (one_block) representative = redistribute(Wq_iter->second, ad_Wc, full);
            Wq_star_source = restore_symmetry_blacs_wq_to_star_source(
                one_block ? representative : Wq_iter->second, single ? local : rotation_desc,
                source_transform, source_member.time_reversal);
        }

        for (std::size_t imember = 0; imember != members.size(); ++imember)
        {
            const auto& q_member = members[imember];
            const auto full_key =
                std::find_if(pbc.klist_full.begin(), pbc.klist_full.end(),
                             [&](const auto &key)
                             {
                                 return same_fractional_kpoint(
                                     Vector3_Order<double>{pbc.latvec * key},
                                     Vector3_Order<double>{pbc.latvec * q_member}, 1e-8);
                             });
            if (full_key == pbc.klist_full.end())
                throw LIBRPA_RUNTIME_ERROR("Dense Wc restore has no matching full-grid key");
            const Vector3_Order<double> q_member_internal = *full_key;
            const Vector3_Order<double> q_member_frac{pbc.latvec * q_member_internal};
            const auto star_member_index = find_star_member_index(star, q_member_frac);
            if (star_member_index == star.members.size())
            {
                throw LIBRPA_RUNTIME_ERROR("Dense Wc symmetry restore could not match a q-star member");
            }
            const auto& member = star.members[star_member_index];
            if (star_member_index == source_member_index)
            {
                Wq_full_map[q_member_internal] = Wq_iter->second.copy();
                continue;
            }

            const auto transform = build_symmetry_kspace_operator_transform_matrix(
                symmetry_context, abf_layouts, member, atom_nabf, star.k_ibz,
                member.time_reversal, &q_member_frac);
            if (single)
            {
                auto image = owned ? rotate_symmetry_blacs_wq(Wq_star_source, local, transform,
                                                               member.time_reversal)
                                   : init_local_mat<cplxdb>(owners.at(q_rep), MAJOR::COL);
                images.emplace(q_member_internal, std::make_pair(q_rep, std::move(image)));
            }
            else
            {
                auto image = rotate_symmetry_blacs_wq(Wq_star_source, rotation_desc, transform,
                                                       member.time_reversal);
                Wq_full_map[q_member_internal] = one_block ? redistribute(image, full, ad_Wc)
                                                         : std::move(image);
            }
        }
    }
    for (const auto &[q, item] : images)
        Wq_full_map[q] = redistribute(item.second, owners.at(item.first), ad_Wc);
    return Wq_full_map;
}

using dense_wc_freq_r_complex_t = std::map<double, std::map<Vector3_Order<int>, Matz>>;
using dense_wc_freq_r_real_t = std::map<double, std::map<Vector3_Order<int>, Matd>>;

struct DenseWcRealResidual
{
    double max_abs_real = 0.0;
    double max_abs_imag = 0.0;
    double worst_freq = 0.0;
    Vector3_Order<int> worst_R{0, 0, 0};
    std::size_t worst_local_index = 0;
    bool has_nonfinite = false;
};

static void validate_dense_wc_real_residual(const MpiCommHandler &comm_h,
                                            const DenseWcRealResidual &local)
{
    constexpr double abs_tol = 1e-12;
    constexpr double rel_tol = 1e-10;

    const double local_maxima[2] = {local.max_abs_real, local.max_abs_imag};
    double global_maxima[2] = {0.0, 0.0};
    MPI_Allreduce(local_maxima, global_maxima, 2, MPI_DOUBLE, MPI_MAX, comm_h.comm);

    int nonfinite_local = local.has_nonfinite ? 1 : 0;
    int nonfinite_global = 0;
    MPI_Allreduce(&nonfinite_local, &nonfinite_global, 1, MPI_INT, MPI_MAX, comm_h.comm);

    struct
    {
        double value;
        int rank;
    } local_maxloc{local.max_abs_imag, comm_h.myid}, global_maxloc{0.0, 0};
    MPI_Allreduce(&local_maxloc, &global_maxloc, 1, MPI_DOUBLE_INT, MPI_MAXLOC, comm_h.comm);

    double worst_freq = local.worst_freq;
    int worst_R[3] = {local.worst_R.x, local.worst_R.y, local.worst_R.z};
    unsigned long long worst_local_index = local.worst_local_index;
    MPI_Bcast(&worst_freq, 1, MPI_DOUBLE, global_maxloc.rank, comm_h.comm);
    MPI_Bcast(worst_R, 3, MPI_INT, global_maxloc.rank, comm_h.comm);
    MPI_Bcast(&worst_local_index, 1, MPI_UNSIGNED_LONG_LONG, global_maxloc.rank, comm_h.comm);

    const double allowed = abs_tol + rel_tol * global_maxima[0];
    global::lib_printf_root(
        "Dense Wc real projection residual: max|Re|=%15.8e max|Im|=%15.8e "
        "allowed=%15.8e worst_rank=%d freq=%15.8e R=(%d,%d,%d) local_index=%llu\n",
        global_maxima[0], global_maxima[1], allowed, global_maxloc.rank, worst_freq,
        worst_R[0], worst_R[1], worst_R[2], worst_local_index);

    if (nonfinite_global != 0)
        throw LIBRPA_RUNTIME_ERROR("Dense Wc real projection found a non-finite value");
    if (global_maxima[1] > allowed)
        global::lib_printf_root(LIBRPA_VERBOSE_WARN,
            "Warning: Dense Wc real projection discarding max|Im|=%15.8e, "
            "which exceeds the development tolerance %15.8e\n",
            global_maxima[1], allowed);
}

static void FT_Wc_freq_q_into(
    const MpiCommHandler &comm_h,
    map<double, std::map<Vector3_Order<double>, Matz>> &Wc_freq_q,
    const PeriodicBoundaryData &pbc, bool remove_freq_q,
    const SymmetryQPointView *qpoint_view,
    const SymmetryContext *symmetry_context,
    const AtomicBasis *atbasis_Wc,
    const ArrayDesc *ad_Wc,
    dense_wc_freq_r_complex_t *Wc_freq_R_complex,
    dense_wc_freq_r_real_t *Wc_freq_R_real,
    DenseWcRealResidual *real_residual)
{
    using librpa_int::global::ofs_myid;
    using librpa_int::global::lib_printf;

    // Match the aligned-row range below. Splitting this complex GEMM
    // in MKL can change even a row with the same input and leading dimension.
    const bool stable_rows = ad_Wc && gw_repro::active() && ad_Wc->m() <= 512;
    const gw_repro::LocalBlas blas(stable_rows);
    const bool use_real_output = Wc_freq_R_real != nullptr;
    if ((Wc_freq_R_complex == nullptr) == (Wc_freq_R_real == nullptr))
        throw LIBRPA_RUNTIME_ERROR("Dense Wc Fourier transform needs exactly one destination");
    if (use_real_output && real_residual == nullptr)
        throw LIBRPA_RUNTIME_ERROR("Dense real Wc Fourier transform needs residual storage");

    if (comm_h.is_root())
        lib_printf("Converting Wc q,w -> R,t\n");
    comm_h.barrier();
    const auto n_k_points = pbc.get_n_cells_bvk();
    const auto &Rlist = pbc.Rlist;

    // Empty ranks must still match the final barrier of the multi-k transform.
    if (Wc_freq_q.empty())
    {
        if (n_k_points != 1) comm_h.barrier();
        return;
    }
    // For single k-point (Gamma only), there is no need to transform: just remap and return
    if (n_k_points == 1)
    {
        ofs_myid << "Single k-point, remapping instead of explicit transform" << std::endl;
        for (auto it_freq = Wc_freq_q.begin(); it_freq != Wc_freq_q.end(); it_freq++)
        {
            const auto &freq = it_freq->first;
            auto &map_q_mat = it_freq->second;
            assert(map_q_mat.size() < 2);
            for (auto it_q = map_q_mat.begin(); it_q != map_q_mat.end(); )
            {
                const Vector3_Order<int> center{0, 0, 0};
                if (use_real_output)
                {
                    const auto &source = it_q->second;
                    Matd target(source.nr(), source.nc(), source.major());
                    for (std::size_t i = 0; i != source.size(); ++i)
                    {
                        const auto value = source.ptr()[i];
                        if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
                            real_residual->has_nonfinite = true;
                        else
                        {
                            real_residual->max_abs_real =
                                std::max(real_residual->max_abs_real, std::abs(value.real()));
                            const double abs_imag = std::abs(value.imag());
                            if (abs_imag > real_residual->max_abs_imag)
                            {
                                real_residual->max_abs_imag = abs_imag;
                                real_residual->worst_freq = freq;
                                real_residual->worst_R = center;
                                real_residual->worst_local_index = i;
                            }
                        }
                        target.ptr()[i] = value.real();
                    }
                    (*Wc_freq_R_real)[freq][center] = std::move(target);
                }
                else
                {
                    (*Wc_freq_R_complex)[freq][center] = it_q->second;
                }
                if (remove_freq_q)
                {
                    it_q = map_q_mat.erase(it_q);
                }
                else
                {
                    it_q++;
                }
            }
        }
        if (remove_freq_q) Wc_freq_q.clear();
        return;
    }

    // check major and size of the matrix to transform
    MAJOR major_orig = MAJOR::AUTO;
    int nr = 0, nc = 0;
    size_t size = 0;
    for (const auto &[freq, map_q_mat] : Wc_freq_q)
    {
        if (map_q_mat.cbegin() != map_q_mat.cend())
        {
            const auto &mat = map_q_mat.begin()->second;
            nr = mat.nr();
            nc = mat.nc();
            major_orig = mat.major();
            size = mat.size();
            break;
        }
    }
    if (major_orig == MAJOR::AUTO)
        throw LIBRPA_RUNTIME_ERROR("Dense Wc Fourier transform input has no matrices");

    const auto &latvec = pbc.latvec;
    const auto &klist_full = pbc.klist_full;
    if (static_cast<int>(klist_full.size()) != n_k_points)
    {
        throw LIBRPA_RUNTIME_ERROR(
            "full-BZ k-point list size is inconsistent with the BvK grid");
    }
    const bool use_full_crystal_restore =
        qpoint_view != nullptr
        && qpoint_view->restore_mode == SymmetryQPointRestoreMode::FULL_CRYSTAL;
    if (use_full_crystal_restore
        && (symmetry_context == nullptr || atbasis_Wc == nullptr || ad_Wc == nullptr))
    {
        throw LIBRPA_RUNTIME_ERROR("Dense Wc symmetry restore is missing symmetry inputs");
    }
    // initialize conversion matrix.
    // major does not have to conform the original one
    Matz coeff_k2r(n_k_points, n_k_points, MAJOR::COL);
    for (int ik = 0; ik < n_k_points; ik++)
    {
        for (int ir = 0; ir < n_k_points; ir++)
        {
            const auto &R = Rlist[ir];
            const auto ang = - klist_full[ik] * (R * latvec) * TWO_PI;
            coeff_k2r(ik, ir) = complex<double>(cos(ang), sin(ang));
        }
    }
    coeff_k2r *= 1.0 / n_k_points;
    // if (librpa_int::global::myid_global == 0) cout << coeff_k2r << endl;

    // Each workspace receives half of the combined one-GiB budget.
    const auto max_elements = gbytes / (2 * sizeof(cplxdb));
    if (as_size(n_k_points) > max_elements)
        throw LIBRPA_RUNTIME_ERROR("Wc Fourier grid exceeds the packing budget");
    const auto limit = max_elements / n_k_points;
    const auto unpadded = std::max<std::size_t>(1, std::min(limit, size));
    // Use whole complex GEMM panels on every BLACS tile. A multiple of
    // 32 alone can leave a two-row remainder in a six-row kernel (e.g.
    // 4256 rows in the three-rank spinor case). The padding is discarded.
    constexpr std::size_t alignment = 96;
    const bool align_rows = stable_rows && limit >= alignment && size > 0;
    const auto size_batch_max = align_rows
        ? std::min(ceil_div(unpadded, alignment), limit / alignment) * alignment
        : unpadded;
    const auto n_data_batches = ceil_div(size, size_batch_max);
    const auto n_r_batch_max = std::min(max_elements / size_batch_max, as_size(n_k_points));
    const auto n_r_batches = ceil_div(as_size(n_k_points), n_r_batch_max);

    std::vector<cplxdb> kmat(size ? size_batch_max * n_k_points : 0);
    std::vector<cplxdb> rmat(size ? size_batch_max * n_r_batch_max : 0);

    for (auto it_freq = Wc_freq_q.begin(); it_freq != Wc_freq_q.end();)
    {
        const auto freq = it_freq->first;
        const bool use_full_crystal_restore_this_freq = use_full_crystal_restore &&
            it_freq->second.size() == qpoint_view->representatives.size();
        std::map<Vector3_Order<double>, Matz> restored_map_q_mat;
        if (use_full_crystal_restore_this_freq)
        {
            restored_map_q_mat = restore_symmetry_dense_wq_map(
                it_freq->second, pbc, *qpoint_view, *symmetry_context, *atbasis_Wc, *ad_Wc);
            for (const auto& q_full : klist_full)
            {
                if (find_matching_internal_qpoint(restored_map_q_mat, pbc, q_full)
                    == restored_map_q_mat.end())
                {
                    throw LIBRPA_RUNTIME_ERROR("Dense Wc symmetry restore did not cover the full q grid");
                }
            }
        }
        const auto& map_q_mat =
            use_full_crystal_restore_this_freq ? restored_map_q_mat : it_freq->second;
        // initialize
        for (const auto &R: Rlist)
        {
            if (use_real_output)
                (*Wc_freq_R_real)[freq][R] = Matd(nr, nc, major_orig);
            else
                (*Wc_freq_R_complex)[freq][R] = Matz(nr, nc, major_orig);
        }
        for (size_t i_data_batch = 0; i_data_batch < n_data_batches; i_data_batch++)
        {
            const size_t displ_data = i_data_batch * size_batch_max;
            const size_t size_this_batch = std::min(size_batch_max, size - displ_data);
            for (size_t i_r_batch = 0; i_r_batch < n_r_batches; i_r_batch++)
            {
                const size_t displ_r = i_r_batch * n_r_batch_max;
                const size_t n_r_this_batch = std::min(n_r_batch_max, n_k_points - displ_r);
                // Copy raw data
                // for (const auto &[q, mat] : map_q_mat)
                // for (auto it = map_q_mat.begin(); it != map_q_mat.end(); it++)
                std::fill(kmat.begin(), kmat.end(), cplxdb{0.0, 0.0});
                if (use_full_crystal_restore_this_freq)
                {
                    #pragma omp parallel for schedule(dynamic)
                    for (int iq = 0; iq < n_k_points; iq++)
                    {
                        const auto& q = klist_full[static_cast<std::size_t>(iq)];
                        const auto it = find_matching_internal_qpoint(map_q_mat, pbc, q);
                        if (it == map_q_mat.end())
                        {
                            continue;
                        }
                        const auto& mat = it->second;
                        memcpy(kmat.data() + static_cast<std::size_t>(iq) * size_batch_max,
                               mat.ptr() + displ_data, size_this_batch * sizeof(cplxdb));
                    }
                }
                else
                {
                    #pragma omp parallel for schedule(dynamic)
                    for (size_t iq = 0; iq < pbc.klist_coul.size(); iq++)
                    {
                        const auto &q = pbc.klist_coul[iq];
                        auto it = map_q_mat.find(q);
                        if (it == map_q_mat.end()) continue;
                        const auto &mat = it->second;
                        for (const auto &q_fbz: pbc.map_irk_ks.at(q))
                        {
                            const auto iq = pbc.get_k_index_full(q_fbz);
                            if (q_fbz == q)
                            {
                                memcpy(kmat.data() + iq * size_batch_max,
                                       mat.ptr() + displ_data, size_this_batch * sizeof(cplxdb));
                            }
                            else // assume q_fbz = -q: mat(-q) = conjgate(mat(q))
                            {
                                const auto *source = mat.ptr() + displ_data;
                                std::transform(source, source + size_this_batch,
                                               kmat.data() + iq * size_batch_max,
                                               [](cplxdb value) { return std::conj(value); });
                            }
                        }
                    }
                }
                // Transform
                const auto gemm_rows = align_rows ? size_batch_max : size_this_batch;
                LapackConnector::gemm_f('N', 'N', gemm_rows, n_r_this_batch, n_k_points,
                                        1.0, kmat.data(), size_batch_max, coeff_k2r.ptr() + n_k_points * displ_r, n_k_points,
                                        0.0, rmat.data(), size_batch_max);
                // Add to the mapping
                if (use_real_output)
                {
                    std::vector<double *> dest_ptrs(n_r_this_batch);
                    std::vector<double> batch_max_real(n_r_this_batch, 0.0);
                    std::vector<double> batch_max_imag(n_r_this_batch, 0.0);
                    std::vector<std::size_t> batch_worst_index(n_r_this_batch, 0);
                    std::vector<int> batch_has_nonfinite(n_r_this_batch, 0);
                    for (std::size_t ir_this = 0; ir_this != n_r_this_batch; ++ir_this)
                    {
                        const auto ir = displ_r + ir_this;
                        dest_ptrs[ir_this] =
                            Wc_freq_R_real->at(freq).at(Rlist[ir]).ptr() + displ_data;
                    }

                    #pragma omp parallel for schedule(static)
                    for (size_t ir_this = 0; ir_this < n_r_this_batch; ir_this++)
                    {
                        const auto *source = rmat.data() + size_batch_max * ir_this;
                        auto *target = dest_ptrs[ir_this];
                        for (std::size_t i = 0; i != size_this_batch; ++i)
                        {
                            const auto value = source[i];
                            target[i] = value.real();
                            if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
                            {
                                batch_has_nonfinite[ir_this] = 1;
                                continue;
                            }
                            batch_max_real[ir_this] =
                                std::max(batch_max_real[ir_this], std::abs(value.real()));
                            const double abs_imag = std::abs(value.imag());
                            if (abs_imag > batch_max_imag[ir_this])
                            {
                                batch_max_imag[ir_this] = abs_imag;
                                batch_worst_index[ir_this] = i;
                            }
                        }
                    }

                    for (std::size_t ir_this = 0; ir_this != n_r_this_batch; ++ir_this)
                    {
                        real_residual->max_abs_real =
                            std::max(real_residual->max_abs_real, batch_max_real[ir_this]);
                        real_residual->has_nonfinite =
                            real_residual->has_nonfinite || batch_has_nonfinite[ir_this] != 0;
                        if (batch_max_imag[ir_this] > real_residual->max_abs_imag)
                        {
                            const auto ir = displ_r + ir_this;
                            real_residual->max_abs_imag = batch_max_imag[ir_this];
                            real_residual->worst_freq = freq;
                            real_residual->worst_R = Rlist[ir];
                            real_residual->worst_local_index =
                                displ_data + batch_worst_index[ir_this];
                        }
                    }
                }
                else
                {
                    #pragma omp parallel for schedule(dynamic)
                    for (size_t ir_this = 0; ir_this < n_r_this_batch; ir_this++)
                    {
                        auto ir = displ_r + ir_this;
                        memcpy((*Wc_freq_R_complex)[freq][Rlist[ir]].ptr() + displ_data,
                               rmat.data() + size_batch_max * ir_this,
                               sizeof(cplxdb) * size_this_batch);
                    }
                }
            }
        }
        if (remove_freq_q)
        {
            it_freq = Wc_freq_q.erase(it_freq);
        }
        else
        {
            it_freq++;
        }
    }

    if (comm_h.is_root())
    {
        lib_printf("Done converting Wc(q,w) -> Wc(R,w)\n");
    }
    comm_h.barrier();
}

std::map<double, std::map<Vector3_Order<int>, Matz>> FT_Wc_freq_q(
    const MpiCommHandler &comm_h, map<double, std::map<Vector3_Order<double>, Matz>> &Wc_freq_q,
    const PeriodicBoundaryData &pbc, bool remove_freq_q,
    const SymmetryQPointView *qpoint_view,
    const SymmetryContext *symmetry_context,
    const AtomicBasis *atbasis_Wc,
    const ArrayDesc *ad_Wc)
{
    dense_wc_freq_r_complex_t Wc_freq_R;
    FT_Wc_freq_q_into(comm_h, Wc_freq_q, pbc, remove_freq_q, qpoint_view,
                      symmetry_context, atbasis_Wc, ad_Wc, &Wc_freq_R, nullptr, nullptr);
    return Wc_freq_R;
}

static dense_wc_freq_r_real_t FT_Wc_freq_q_real(
    const MpiCommHandler &comm_h,
    map<double, std::map<Vector3_Order<double>, Matz>> &Wc_freq_q,
    const PeriodicBoundaryData &pbc,
    const SymmetryQPointView *qpoint_view,
    const SymmetryContext *symmetry_context,
    const AtomicBasis *atbasis_Wc,
    const ArrayDesc *ad_Wc)
{
    dense_wc_freq_r_real_t Wc_freq_R;
    DenseWcRealResidual residual;
    FT_Wc_freq_q_into(comm_h, Wc_freq_q, pbc, true, qpoint_view, symmetry_context,
                      atbasis_Wc, ad_Wc, nullptr, &Wc_freq_R, &residual);
    validate_dense_wc_real_residual(comm_h, residual);
    return Wc_freq_R;
}

// Read a private frequency slice before overwriting uniquely owned input
// tiles. A missing atom-pair block contributes zero at that frequency.
template <class T>
static void cosine_transform_wc_tiles(const std::vector<matrix_m<T> *> &inputs,
                                      const std::vector<matrix_m<T> *> &outputs,
                                      const TFGrids &tfg, int rows, int cols, MAJOR major)
{
    const auto &weights = tfg.get_costrans_f2t();
    const auto size = as_size(rows) * as_size(cols);
    // sptr() adds a temporary owner. Preserve dimensioned dummy storage for empty outputs.
    const bool reuse = size != 0 && inputs.size() == outputs.size() &&
        std::all_of(inputs.begin(), inputs.end(), [&](const auto *tile) {
            return tile && tile->nr() == rows && tile->nc() == cols && tile->major() == major &&
                   tile->sptr().use_count() == 2;
        });
    std::vector<const T *> sources(inputs.size(), nullptr);
    for (std::size_t k = 0; k < inputs.size(); ++k)
        if (size && inputs[k]) sources[k] = inputs[k]->ptr();
    for (std::size_t k = 0; k < outputs.size(); ++k)
    {
        if (reuse)
            *outputs[k] = std::move(*inputs[k]);
        else
            *outputs[k] = matrix_m<T>(rows, cols, major);
    }
    if (!size) return;

    const auto tile_elements = std::min<std::size_t>(size, reuse ? 256 : 4096);
    const auto slices = ceil_div(size, tile_elements);
    #pragma omp parallel if(slices > 1 && !omp_in_parallel())
    {
        std::vector<T> scratch(reuse ? inputs.size() * tile_elements : 0);
        #pragma omp for schedule(static)
        for (std::size_t slice = 0; slice < slices; ++slice)
        {
            const auto begin = slice * tile_elements;
            const auto length = std::min(tile_elements, size - begin);
            if (reuse)
                for (std::size_t k = 0; k < sources.size(); ++k)
                    std::copy_n(sources[k] + begin, length, scratch.data() + k * tile_elements);
            for (std::size_t itau = 0; itau < outputs.size(); ++itau)
            {
                auto *target = outputs[itau]->ptr() + begin;
                std::fill_n(target, length, T{});
                for (std::size_t k = 0; k < sources.size(); ++k)
                {
                    if (!sources[k]) continue;
                    const auto *source = reuse ? scratch.data() + k * tile_elements : sources[k] + begin;
                    const auto weight = weights(itau, k);
                    for (std::size_t i = 0; i < length; ++i)
                        target[i] += weight * source[i];
                }
            }
        }
    }
}

template <class T>
static void CT_Wc_freq_R_into(
    std::map<double, std::map<Vector3_Order<int>, matrix_m<T>>> &Wc_freq_R,
    std::map<double, std::map<Vector3_Order<int>, matrix_m<T>>> &Wc_tau_R,
    const PeriodicBoundaryData &pbc, const TFGrids &tfg)
{
    for (const auto &R : pbc.Rlist)
    {
        std::vector<matrix_m<T> *> inputs, outputs;
        for (const auto freq : tfg.get_freq_nodes())
            inputs.push_back(&Wc_freq_R.at(freq).at(R));
        for (const auto tau : tfg.get_time_nodes())
            outputs.push_back(&Wc_tau_R[tau][R]);
        const auto &first = *inputs.front();
        cosine_transform_wc_tiles(inputs, outputs, tfg, first.nr(), first.nc(), first.major());
        for (const auto freq : tfg.get_freq_nodes())
            Wc_freq_R.at(freq).erase(R);
    }
}

template <class T>
static void export_dense_Wc_freq_R(
    const std::map<double, std::map<Vector3_Order<int>, matrix_m<T>>> &Wc_freq_R,
    const PeriodicBoundaryData &pbc, const TFGrids &tfg, MAJOR major_orig,
    int ifreq_output_wc_start, int ifreq_output_wc_end, bool output_wc_rf_atom_pair,
    const std::string &output_dir, const ArrayDesc &ad_Wc, const AtomicBasis *atbasis_Wc)
{
    const auto n_freq = tfg.get_n_grids();
    if (output_wc_rf_atom_pair && atbasis_Wc == nullptr)
        throw LIBRPA_RUNTIME_ERROR("output_wc_rf_atom_pair needs a Wc atomic basis");
    if (ifreq_output_wc_start < 0)
        throw LIBRPA_RUNTIME_ERROR("ifreq_output_wc_start must be non-negative");
    if (ifreq_output_wc_end >= 0 &&
        ifreq_output_wc_end <= ifreq_output_wc_start)
        throw LIBRPA_RUNTIME_ERROR("ifreq_output_wc_end must be negative or greater than ifreq_output_wc_start");
    if (ifreq_output_wc_start >= as_int(n_freq))
        throw LIBRPA_RUNTIME_ERROR("ifreq_output_wc_start is outside the Wc frequency grid");

    const int ifreq_end = ifreq_output_wc_end < 0 ? n_freq : ifreq_output_wc_end;
    if (ifreq_end > as_int(n_freq))
        throw LIBRPA_RUNTIME_ERROR("ifreq_output_wc_end is outside the Wc frequency grid");

    IndexScheduler sched;
    if (output_wc_rf_atom_pair)
    {
        const auto map_atpairs_balanced =
            get_balanced_ap_distribution_for_consec_descriptor(*atbasis_Wc, *atbasis_Wc, ad_Wc);
        sched.init(map_atpairs_balanced, *atbasis_Wc, *atbasis_Wc, ad_Wc,
                   major_orig == MAJOR::ROW);
    }

    global::profiler.start("write_Wc_freq_R", "Export Wc(R,w) to file");
    for (int ifreq = ifreq_output_wc_start; ifreq != ifreq_end; ++ifreq)
    {
        const auto freq = tfg.get_freq_nodes()[ifreq];
        auto freq_iter = Wc_freq_R.find(freq);
        if (freq_iter == Wc_freq_R.end()) continue;
        for (const auto &[R, Wc] : freq_iter->second)
        {
            const auto iR = pbc.get_R_index(R);
            if (output_wc_rf_atom_pair)
            {
                const auto pair_mat = get_ap_map_from_blacs_dist_scheduler(
                    Wc, sched, *atbasis_Wc, *atbasis_Wc, ad_Wc);
                for (const auto &[IJ, Wc_block] : pair_mat)
                {
                    std::ostringstream ss;
                    std::string info = "Wc at iR " + std::to_string(iR) + " ( " + std::to_string(R.x) +
                                       " " + std::to_string(R.y) + " " + std::to_string(R.z) +
                                       " ) and ifreq " + std::to_string(ifreq) + " ( " +
                                       std::to_string(freq) + " a.u. )";
                    ss << path_as_directory(output_dir)
                       << "Wc_Mu_" << IJ.first << "_Nu_" << IJ.second
                       << "_iR_" << iR << "_ifreq_" << ifreq << ".mtx";
                    print_matrix_mm_file(Wc_block, ss.str(), info, 1e-10, true, true);
                }
                continue;
            }

            std::stringstream ss;
            std::string info = "Wc at iR " + std::to_string(iR) + " ( " + std::to_string(R.x) +
                               " " + std::to_string(R.y) + " " + std::to_string(R.z) +
                               " ) and ifreq " + std::to_string(ifreq) + " ( " +
                               std::to_string(freq) + " a.u. )";
            ss << path_as_directory(output_dir)
               << "Wc_iR_" << iR << "_ifreq_" << ifreq << ".mtx";
            print_matrix_mm_file_parallel(ss.str(), Wc, ad_Wc, info, 1e-10, true, true);
        }
    }
    global::profiler.stop("write_Wc_freq_R");
}

std::map<double, std::map<Vector3_Order<int>, Matz>> CT_FT_Wc_freq_q(
    const MpiCommHandler &comm_h,
    std::map<double, std::map<Vector3_Order<double>, Matz>> &Wc_freq_q,
    const PeriodicBoundaryData &pbc, const TFGrids &tfg, bool remove_freq_q,
    bool output_wc_rf, int ifreq_output_wc_start, int ifreq_output_wc_end,
    bool output_wc_rf_atom_pair, const std::string &output_dir,
    const ArrayDesc *ad_Wc, const AtomicBasis *atbasis_Wc,
    const SymmetryQPointView *qpoint_view,
    const SymmetryContext *symmetry_context)
{
    std::map<double, std::map<Vector3_Order<int>, Matz>> Wc_tau_R;
    // quick return if empty
    if (Wc_freq_q.size() == 0) return Wc_tau_R;

    if (!tfg.has_time_grids())
        throw LIBRPA_RUNTIME_ERROR("TFGrids object does not have time grids");

    // Check the matrix storage order for optional atom-pair export.
    MAJOR major_orig = MAJOR::AUTO;
    for (const auto &[freq, map_q_mat] : Wc_freq_q)
    {
        const auto &it = map_q_mat.cbegin();
        if (it != map_q_mat.cend())
        {
            major_orig = it->second.major();
            break;
        }
    }
    assert(major_orig != MAJOR::AUTO);

    librpa_int::global::lib_printf_root("Converting Wc(q,w) -> W(R,t)\n");
    global::ofs_myid << "Converting Wc(q,w) -> W(R,t)" << std::endl;
    global::ofs_myid << "major_orig_row ? " << std::boolalpha << (major_orig == MAJOR::ROW) << std::endl;
    comm_h.barrier();

    // Perform Fourier transform first, then inverse cosine transform
    auto Wc_freq_R = FT_Wc_freq_q(comm_h, Wc_freq_q, pbc, remove_freq_q,
                                  qpoint_view, symmetry_context, atbasis_Wc, ad_Wc);
    if (output_wc_rf)
    {
        if (ad_Wc == nullptr)
            throw LIBRPA_RUNTIME_ERROR("output_wc_rf needs a Wc matrix descriptor");
        export_dense_Wc_freq_R(Wc_freq_R, pbc, tfg, major_orig,
            ifreq_output_wc_start, ifreq_output_wc_end, output_wc_rf_atom_pair,
            output_dir, *ad_Wc, atbasis_Wc);
    }
    CT_Wc_freq_R_into(Wc_freq_R, Wc_tau_R, pbc, tfg);
    librpa_int::global::lib_printf_root("Done converting Wc q,w -> R,t\n");
    comm_h.barrier();
    return Wc_tau_R;
}

std::map<double, std::map<Vector3_Order<int>, Matd>> CT_Wc_gamma_real(
    std::map<double, std::map<Vector3_Order<int>, Matd>> &Wc_freq_R,
    const PeriodicBoundaryData &pbc, const TFGrids &tfg, bool output_wc_rf,
    int ifreq_output_wc_start, int ifreq_output_wc_end, bool output_wc_rf_atom_pair,
    const std::string &output_dir, const ArrayDesc &ad_Wc, const AtomicBasis &atbasis_Wc)
{
    if (!tfg.has_time_grids())
        throw LIBRPA_RUNTIME_ERROR("TFGrids object does not have time grids");
    global::lib_printf_root("Converting Wc(q,w) -> W(R,t) with real FP64 matrices\n");
    if (output_wc_rf)
    {
        MAJOR major_orig = MAJOR::COL;
        for (const auto &[freq, blocks] : Wc_freq_R)
            if (!blocks.empty())
            {
                major_orig = blocks.begin()->second.major();
                break;
            }
        export_dense_Wc_freq_R(Wc_freq_R, pbc, tfg, major_orig,
            ifreq_output_wc_start, ifreq_output_wc_end, output_wc_rf_atom_pair,
            output_dir, ad_Wc, &atbasis_Wc);
    }
    std::map<double, std::map<Vector3_Order<int>, Matd>> Wc_tau_R;
    CT_Wc_freq_R_into(Wc_freq_R, Wc_tau_R, pbc, tfg);
    Wc_freq_R.clear();
    return Wc_tau_R;
}

std::map<double, std::map<Vector3_Order<int>, Matd>> CT_FT_Wc_freq_q_real(
    const MpiCommHandler &comm_h,
    std::map<double, std::map<Vector3_Order<double>, Matz>> &Wc_freq_q,
    const PeriodicBoundaryData &pbc, const TFGrids &tfg,
    const ArrayDesc *ad_Wc, const AtomicBasis *atbasis_Wc,
    const SymmetryQPointView *qpoint_view,
    const SymmetryContext *symmetry_context)
{
    std::map<double, std::map<Vector3_Order<int>, Matd>> Wc_tau_R;
    if (Wc_freq_q.empty()) return Wc_tau_R;
    if (!tfg.has_time_grids())
        throw LIBRPA_RUNTIME_ERROR("TFGrids object does not have time grids");

    global::lib_printf_root("Converting Wc(q,w) -> real W(R,t)\n");
    comm_h.barrier();
    auto Wc_freq_R = FT_Wc_freq_q_real(comm_h, Wc_freq_q, pbc, qpoint_view,
                                       symmetry_context, atbasis_Wc, ad_Wc);

    CT_Wc_freq_R_into(Wc_freq_R, Wc_tau_R, pbc, tfg);

    global::lib_printf_root("Done converting Wc q,w -> real R,t\n");
    comm_h.barrier();
    return Wc_tau_R;
}


map<double, atom_mapping<std::map<Vector3_Order<int>, matrix_m<complex<double>>>>::pair_t_old>
CT_FT_Wc_q2R_freq2time(
    const MpiCommHandler &comm_h,
    const AtomicBasis &atbasis_abf,
    map<double, atom_mapping<std::map<Vector3_Order<double>, matrix_m<complex<double>>>>::pair_t_old>
        &Wc_freq_q,
    const TFGrids &tfg, const PeriodicBoundaryData &pbc, const vector<Vector3_Order<int>> &Rlist,
    const std::string &output_dir)
{
    using std::pair;
    using global::profiler;
    using global::lib_printf_coll;
    using global::lib_printf_root;
    using global::lib_printf;

    // major of Wc_freq_q input and Wc_tau_R output
    const MAJOR major_Wc = MAJOR::ROW;
    const int n_k_points = pbc.get_n_cells_bvk();

    map<double, atom_mapping<std::map<Vector3_Order<int>, matrix_m<complex<double>>>>::pair_t_old>
        Wc_tau_R, Wc_freq_R;
    if (!tfg.has_time_grids()) throw LIBRPA_RUNTIME_ERROR("TFGrids object does not have time grids");
    const int ngrids = tfg.get_n_grids();
    std::set<std::pair<atom_t, atom_t>> atpairs_unique;

    global::lib_printf_root("Converting Wc(q,w) -> Wc(R,w) -> W(R,t)\n");

    profiler.start("construct_Wc_lower_half", "Construct Lower Half of Wc(q,w)");
    // NOTE: only upper half of Wc is built now
    //       here we recover the other half before transform to R space using the Hermitian property
    //       and Hermitize the diagonal blocks (due to numerical noise)
    for (int ifreq = 0; ifreq < ngrids; ifreq++)
    {
        const auto freq = tfg.get_freq_nodes()[ifreq];
        auto &Wc = Wc_freq_q.at(freq);
        vector<atom_t> iatoms_row;
        for (const auto &Mu_NuqWc : Wc) iatoms_row.push_back(Mu_NuqWc.first);
        for (auto iatom_row: iatoms_row)
        {
            vector<atom_t> iatoms_col;
            for (const auto &Nu_qWc : Wc.at(iatom_row))
            {
                iatoms_col.push_back(Nu_qWc.first);
            }
            for (auto iatom_col : iatoms_col)
            {
                atpairs_unique.insert({iatom_row, iatom_col});
                atpairs_unique.insert({iatom_col, iatom_row});
                for (const auto &q_Wc : Wc.at(iatom_row).at(iatom_col))
                {
                    assert(q_Wc.second.major() == major_Wc);
                    if(iatom_row != iatom_col)
                        Wc[iatom_col][iatom_row][q_Wc.first] = q_Wc.second.get_transpose(true);
                    else // Hermitize the diagonal blocks
                    {                        
                        auto Wc_mat = q_Wc.second;
                        Wc_mat = (Wc_mat + Wc_mat.get_transpose(true)) * 0.5;
                        Wc[iatom_row][iatom_row][q_Wc.first] = Wc_mat;
                    }
                }
            }
        }
    }
    comm_h.barrier();
    profiler.stop("construct_Wc_lower_half");

    profiler.start("Wc(q,w) -> Wc(R,w)", "Convert Wc(q,w) -> Wc(R,w)");
    vector<pair<pair<int, Vector3_Order<int>>, pair<atom_t, atom_t>>> ifreqtau_R_atpair_all;
    // allocate Wc(R,w) before hand
    for (auto R : Rlist)
    {
        for (int ifreq = 0; ifreq != ngrids; ifreq++)
        {
            auto tau = tfg.get_time_nodes()[ifreq];
            auto freq = tfg.get_freq_nodes()[ifreq];
            for (auto atpair_unique : atpairs_unique)
            {
                const auto Mu = atpair_unique.first;
                const int n_mu = atbasis_abf[Mu];
                const auto Nu = atpair_unique.second;
                const int n_nu = atbasis_abf[Nu];
                Wc_freq_R[freq][Mu][Nu][R] = matrix_m<complex<double>>(n_mu, n_nu, major_Wc);
                ifreqtau_R_atpair_all.push_back({{ifreq, R}, atpair_unique});// ifreq is same as itauR
            }
        }
    }

    lib_printf_coll("Task %4d: distributing %d {I, J, R, freq} on %d threads\n",
                    comm_h.myid, ifreqtau_R_atpair_all.size(),
                    omp_get_max_threads());

#pragma omp parallel for schedule(dynamic)
    for (auto ifreqR_atpair : ifreqtau_R_atpair_all)
    {
        const auto ifreq = ifreqR_atpair.first.first;
        const auto freq = tfg.get_freq_nodes()[ifreq];
        const auto R = ifreqR_atpair.first.second;
        const auto Mu = ifreqR_atpair.second.first;
        const auto Nu = ifreqR_atpair.second.second;
        const int n_mu = atbasis_abf[Mu];
        const int n_nu = atbasis_abf[Nu];

        // thread local temporary matrix
        matrix_m<complex<double>> WfR_temp(n_mu, n_nu, major_Wc);

        if (Wc_freq_q.count(freq) == 0) continue;
        if (Wc_freq_q.at(freq).count(Mu) == 0) continue;
        if (Wc_freq_q.at(freq).at(Mu).count(Nu) == 0) continue;

        for (auto &Wc_q : Wc_freq_q.at(freq).at(Mu).at(Nu))
        {
            const auto q = Wc_q.first;
            const auto &Wc = Wc_q.second;
            for (auto q_bz : pbc.map_irk_ks.at(q))
            {
                const double ang = -q_bz * (R * pbc.latvec) * TWO_PI;
                const complex<double> weight =
                    complex<double>(cos(ang), sin(ang)) / double(n_k_points);
                if (q == q_bz)
                    WfR_temp += Wc * weight;
                else
                    WfR_temp += conj(Wc) * weight;
            }
        }
        // omp_set_lock(&lock_Wc);
        Wc_freq_R[freq][Mu][Nu][R] += WfR_temp;
        // omp_unset_lock(&lock_Wc);
    }
    comm_h.barrier();
    // HACK: Free up Wc_freq_q to save memory, especially for large Coulomb matrix case and many
    // minimax grids
    Wc_freq_q.clear();
    lib_printf_root("Done converting Wc(q,w) -> Wc(R,w)\n");

    profiler.stop("Wc(q,w) -> Wc(R,w)");

    profiler.start("Wc(R,w) -> Wc(R,t)", "Convert Wc(R,w) -> Wc(R,t)");
    if (comm_h.is_root())
    {
        lib_printf("Start converting Wc(R,w) -> Wc(R,t)\n");
    }
    // allocate Wc(R,t) before hand
    for (auto R : Rlist)
    {
        for (int itau = 0; itau != ngrids; itau++)
        {
            auto tau = tfg.get_time_nodes()[itau];
            auto freq = tfg.get_freq_nodes()[itau];
            for (auto atpair_unique : atpairs_unique)
            {
                const auto Mu = atpair_unique.first;
                const int n_mu = atbasis_abf[Mu];
                const auto Nu = atpair_unique.second;
                const int n_nu = atbasis_abf[Nu];
                Wc_tau_R[tau][Mu][Nu][R] = matrix_m<complex<double>>(n_mu, n_nu, major_Wc);
            }
        }
    }

    lib_printf_coll("Task %4d: distributing %d {I, J, R, tau} on %d threads\n",
        comm_h.myid, ifreqtau_R_atpair_all.size(),
        omp_get_max_threads());

#pragma omp parallel for schedule(dynamic)
    for (auto itauR_atpair : ifreqtau_R_atpair_all)
    {
        const auto itau = itauR_atpair.first.first;
        const auto tau = tfg.get_time_nodes()[itau];
        const auto R = itauR_atpair.first.second;
        const auto Mu = itauR_atpair.second.first;
        const auto Nu = itauR_atpair.second.second;
        const int n_mu = atbasis_abf[Mu];
        const int n_nu = atbasis_abf[Nu];

        // thread local temporary matrix
        matrix_m<complex<double>> WtR_temp(n_mu, n_nu, major_Wc);

        for (int ifreq = 0; ifreq < ngrids; ifreq++)
        {
            const auto freq = tfg.get_freq_nodes()[ifreq];
            const auto f2t = tfg.get_costrans_f2t()(itau, ifreq);
            // ofs_myid << "f2t cos eff for freq " << freq << " -> tau " << tau  << ": " << f2t <<
            // "\n";
            if (Wc_freq_R.count(freq) == 0) continue;
            if (Wc_freq_R.at(freq).count(Mu) == 0) continue;
            if (Wc_freq_R.at(freq).at(Mu).count(Nu) == 0) continue;
            if (Wc_freq_R.at(freq).at(Mu).at(Nu).count(R) == 0) continue;
            // cout << "freq: " << freq << "\n";

            const auto &Wc = Wc_freq_R.at(freq).at(Mu).at(Nu).at(R);
            WtR_temp += Wc * f2t;
        }
        // omp_set_lock(&lock_Wc);
        Wc_tau_R[tau][Mu][Nu][R] += WtR_temp;
        // omp_unset_lock(&lock_Wc);
    }
    // NOTE: Wc(R,w) will not be used any more, clean to free up memory
    Wc_freq_R.clear();
    release_free_mem();
    comm_h.barrier();
    lib_printf_root("Done converting Wc(R,w) -> Wc(R,t)\n");
    profiler.stop("Wc(R,w) -> Wc(R,t)");

    return Wc_tau_R;
}

map<double, atom_mapping<std::map<Vector3_Order<double>, matrix_m<complex<double>>>>::pair_t_old>
CT_Wc_freq2time_q(
    const MpiCommHandler &comm_h,
    const AtomicBasis &atbasis_abf,
    map<double,
              atom_mapping<std::map<Vector3_Order<double>, matrix_m<complex<double>>>>::pair_t_old>
        Wc_freq_q,
    const TFGrids &tfg, const int &n_k_points, const vector<Vector3_Order<int>> &Rlist,
    const vector<Vector3_Order<double>> &qlist)
{
    using global::lib_printf_root;
    // major of Wc_freq_q input and Wc_tau_R output
    const MAJOR major_Wc = MAJOR::ROW;

    map<double,
        atom_mapping<std::map<Vector3_Order<double>, matrix_m<complex<double>>>>::pair_t_old>
        Wc_tau_q;
    if (!tfg.has_time_grids()) throw LIBRPA_RUNTIME_ERROR("TFGrids object does not have time grids");
    const int ngrids = tfg.get_n_grids();

    lib_printf_root("Converting Wc(q,w) -> W(q,t)\n");
    comm_h.barrier();

    int bad_local = 0, bad = 0;
    for (const auto &[frequency, atoms] : Wc_freq_q)
        for (const auto &[left, rights] : atoms)
            for (const auto &[right, qs] : rights)
                for (const auto &[q, block] : qs)
                    if (std::find(qlist.begin(), qlist.end(), q) == qlist.end() ||
                        block.nr() != atbasis_abf[left] || block.nc() != atbasis_abf[right] ||
                        block.major() != major_Wc)
                        bad_local = 1;
    comm_h.allreduce(&bad_local, &bad, 1, MPI_MAX);
    if (bad)
        throw LIBRPA_RUNTIME_ERROR(
            "Wc frequency-to-time transform has incompatible q/basis coverage");

    // Set up the distinct pair-owned maps before entering OpenMP. A worker
    // can then erase each input q block immediately after transforming it.
    using QTiles = std::map<Vector3_Order<double>, Matz>;
    struct PairTiles
    {
        int rows, cols;
        std::vector<QTiles *> frequency;
        std::vector<QTiles *> time;
    };
    std::map<atpair_t, PairTiles> pairs;
    const auto &nodes = tfg.get_freq_nodes();
    for (auto &[freq, atoms] : Wc_freq_q)
    {
        const auto node = std::find(nodes.begin(), nodes.end(), freq);
        for (auto &[left, rights] : atoms)
            for (auto &[right, qs] : rights)
            {
                auto &pair = pairs[{left, right}];
                if (pair.frequency.empty())
                {
                    pair.rows = as_int(atbasis_abf[left]);
                    pair.cols = as_int(atbasis_abf[right]);
                    pair.frequency.resize(ngrids, nullptr);
                    for (const double tau : tfg.get_time_nodes())
                        pair.time.push_back(&Wc_tau_q[tau][left][right]);
                }
                if (node != nodes.end()) pair.frequency[node - nodes.begin()] = &qs;
            }
    }
    std::vector<PairTiles *> tasks;
    for (auto &[key, pair] : pairs) tasks.push_back(&pair);

    #pragma omp parallel for schedule(dynamic) if(tasks.size() > 1)
    for (std::size_t i = 0; i < tasks.size(); ++i)
    {
        auto &pair = *tasks[i];
        std::vector<Matz *> inputs(ngrids), outputs(ngrids);
        for (const auto &q : qlist)
        {
            for (int k = 0; k < ngrids; ++k)
            {
                auto *qs = pair.frequency[k];
                inputs[k] = qs && qs->count(q) ? &qs->at(q) : nullptr;
                outputs[k] = &(*pair.time[k])[q];
            }
            cosine_transform_wc_tiles(inputs, outputs, tfg, pair.rows, pair.cols, major_Wc);
            for (auto *qs : pair.frequency)
                if (qs) qs->erase(q);
        }
    }
    Wc_freq_q.clear();
    lib_printf_root("Done converting Wc q,w -> q,t\n");
    comm_h.barrier();

    return Wc_tau_q;
}

/// @brief Wc(q,w) -> Wc(R,w) or Wc(q,t) -> W(R,t)
atom_mapping<std::map<Vector3_Order<int>, matrix_m<complex<double>>>>::pair_t_old FT_Wc_q2R(
    const MpiCommHandler &comm_h,
    const AtomicBasis &atbasis_abf,
    const SymmetryContext &symmetry_context,
    const atom_mapping<std::map<Vector3_Order<double>, matrix_m<cplxdb>>>::pair_t_old
        &Wc_q,
    const TFGrids &, const PeriodicBoundaryData &pbc, const vector<Vector3_Order<int>> &Rlist, const bool,
    const std::string &,
    const bool use_symmetry_context)
{
    using global::lib_printf_root;
    using global::lib_printf_coll;
    using std::set;
    using std::pair;

    // major of Wc_freq_q input and Wc_tau_R output
    const MAJOR major_Wc = MAJOR::ROW;
    const auto n_k_points = pbc.get_n_cells_bvk();

    atom_mapping<std::map<Vector3_Order<int>, matrix_m<complex<double>>>>::pair_t_old Wc_R;

    lib_printf_root("Converting Wc(q) -> W(R)\n");
    comm_h.barrier();

    int coverage[2] = {0, 0}, global_coverage[2] = {0, 0};
    for (const auto &[left, rights] : Wc_q)
        for (const auto &[right, qs] : rights)
        {
            if (qs.size() == pbc.get_n_cells_bvk())
                coverage[0] = 1;
            else if (!qs.empty())
                coverage[1] = 1;
        }
    comm_h.allreduce(coverage, global_coverage, 2, MPI_MAX);
    if (global_coverage[0] && global_coverage[1])
        throw LIBRPA_RUNTIME_ERROR("Wc q-to-R transform has inconsistent q-grid coverage");
    const bool has_full_q = global_coverage[0] != 0;

    const auto atom_nabf = build_atom_nabf_map(atbasis_abf);
    const auto abf_layouts =
        atbasis_abf.build_species_basis_layouts(symmetry_context.atom_to_type);
    if (!has_full_q && use_symmetry_context &&
        can_use_symmetry_qstar_wr_restore(symmetry_context, abf_layouts, atom_nabf, pbc))
    {
        if (symmetry_qstar_wr_uses_full_grid_kpoints(symmetry_context, pbc))
            lib_printf_root(
                "GW symmetry accumulates full `W(R)` from full-BZ k input via IBZ q-stars\n");
        else
            lib_printf_root(
                "GW symmetry accumulates full `W(R)` directly from IBZ q-stars\n");
        const gw_repro::LocalBlas blas(gw_repro::active() && atbasis_abf.nb_total <= 512);
        Wc_R = accumulate_symmetry_full_wr_from_ibz_q(comm_h, symmetry_context, abf_layouts, Wc_q,
                                                      pbc, Rlist, atom_nabf);
        comm_h.barrier();
        lib_printf_root("Done converting Wc q -> R\n");
        return Wc_R;
    }

    set<pair<atom_t, atom_t>> atpairs_unique;
    for (const auto &MuNuqWc : Wc_q)
    {
        const auto Mu = MuNuqWc.first;
        for (const auto &Nu_qWc : MuNuqWc.second)
        {
            const auto Nu = Nu_qWc.first;
            atpairs_unique.insert({Mu, Nu});
            for (const auto &q_Wc : Nu_qWc.second)
            {
                assert(q_Wc.second.major() == major_Wc);
            }
        }
    }

    vector<pair<Vector3_Order<int>, pair<atom_t, atom_t>>> iR_atpair_all;
    // allocate space before hand
    for (auto R : Rlist)
    {
        for (auto atpair_unique : atpairs_unique)
        {
            const auto Mu = atpair_unique.first;
            const int n_mu = atbasis_abf[Mu];
            const auto Nu = atpair_unique.second;
            const int n_nu = atbasis_abf[Nu];
            Wc_R[Mu][Nu][R] = matrix_m<complex<double>>(n_mu, n_nu, major_Wc);
            iR_atpair_all.push_back({R, atpair_unique});
        }
    }

    lib_printf_coll("Task %4d: distributing %d {I, J, R} on %d threads\n",
                    comm_h.myid, iR_atpair_all.size(),
                    omp_get_max_threads());

#pragma omp parallel for schedule(dynamic)
    for (auto iR_atpair : iR_atpair_all)
    {
        const auto R = iR_atpair.first;
        const auto Mu = iR_atpair.second.first;
        const auto Nu = iR_atpair.second.second;
        const int n_mu = atbasis_abf[Mu];
        const int n_nu = atbasis_abf[Nu];

        // thread local temporary matrix
        matrix_m<complex<double>> WR_temp(n_mu, n_nu, major_Wc);

        if (Wc_q.count(Mu) == 0) continue;
        if (Wc_q.at(Mu).count(Nu) == 0) continue;

        const auto &Wc_q_all = Wc_q.at(Mu).at(Nu);
        for (auto &Wc_q : Wc_q_all)
        {
            const auto q = Wc_q.first;
            const auto &Wc = Wc_q.second;
            if (has_full_q)
            {
                const double angle = -q * (R * pbc.latvec) * TWO_PI;
                WR_temp +=
                    Wc * (complex<double>(std::cos(angle), std::sin(angle)) / double(n_k_points));
                continue;
            }
            for (auto q_bz : pbc.map_irk_ks.at(q))
            {
                const double ang = -q_bz * (R * pbc.latvec) * TWO_PI;
                const complex<double> weight =
                    complex<double>(cos(ang), sin(ang)) / double(n_k_points);
                if (q == q_bz)
                    WR_temp += Wc * weight;
                else
                    WR_temp += conj(Wc) * weight;
            }
        }
        // omp_set_lock(&lock_Wc);
        Wc_R[Mu][Nu][R] += WR_temp;
        // omp_unset_lock(&lock_Wc);
    }
    comm_h.barrier();
    lib_printf_root("Done converting Wc q -> R\n");

    return Wc_R;
}

}  // namespace librpa_int
