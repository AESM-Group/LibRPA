#include <algorithm>
#include <cmath>
#include <complex>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include "../utils/constants.h"
#include "../io/global_io.h"
#include "../math/utils_matrix_mpi.h"
#include "../mpi/collective_stage.h"
#include "symmetry_context.h"
#include "symmetry_fft.h"
#include "coulmat.h"
#include "../math/spatial_fft.h"

namespace librpa_int {

static bool are_equivalent_symmetry_qpoints(const Matrix3& latvec,
                                            const Vector3_Order<double>& lhs,
                                            const Vector3_Order<double>& rhs,
                                            const double tol = 1e-5)
{
    const auto lhs_frac = latvec * lhs;
    const auto rhs_frac = latvec * rhs;
    const auto same_component = [tol](const double lhs_component, const double rhs_component) {
        return std::abs((lhs_component - rhs_component) - std::round(lhs_component - rhs_component))
               < tol;
    };
    return same_component(lhs_frac.x, rhs_frac.x) && same_component(lhs_frac.y, rhs_frac.y)
           && same_component(lhs_frac.z, rhs_frac.z);
}

template <typename QMap>
static typename QMap::const_iterator find_matching_symmetry_qpoint(
    const QMap& q_map,
    const Matrix3& latvec,
    const Vector3_Order<double>& q_target)
{
    const auto exact_iter = q_map.find(q_target);
    if (exact_iter != q_map.end())
    {
        return exact_iter;
    }

    return std::find_if(q_map.begin(), q_map.end(), [&latvec, &q_target](const auto& entry) {
        return are_equivalent_symmetry_qpoints(latvec, entry.first, q_target);
    });
}

static std::vector<const SymmetryKStarGridMappingEntry*>
select_symmetry_qstar_vq_star_entries(const SymmetryContext& ctx, const PeriodicBoundaryData& pbc)
{
    std::vector<const SymmetryKStarGridMappingEntry*> star_entries;
    if (!ctx.available || ctx.kstars.empty() ||
        ctx.kstar_grid_mapping.size() != pbc.kfrac_list.size())
    {
        return star_entries;
    }
    if (ctx.kstars.size() == pbc.kfrac_list.size())
    {
        star_entries.reserve(ctx.kstar_grid_mapping.size());
        for (const auto& entry : ctx.kstar_grid_mapping)
        {
            star_entries.push_back(&entry);
        }
        return star_entries;
    }

    const auto representative_indices =
        build_symmetry_full_grid_kstar_representative_indices(ctx, pbc.kfrac_list);
    if (representative_indices.size() != ctx.kstars.size())
    {
        return {};
    }
    star_entries.reserve(ctx.kstars.size());
    for (std::size_t istar = 0; istar != ctx.kstars.size(); ++istar)
    {
        const int iq_rep = representative_indices[istar];
        const auto entry_iter = std::find_if(
            ctx.kstar_grid_mapping.cbegin(), ctx.kstar_grid_mapping.cend(),
            [istar, iq_rep](const SymmetryKStarGridMappingEntry& entry) {
                return entry.star_list_index == static_cast<int>(istar) && entry.iq_ibz == iq_rep;
            });
        if (entry_iter == ctx.kstar_grid_mapping.cend())
        {
            return {};
        }
        star_entries.push_back(&(*entry_iter));
    }
    return star_entries;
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

static bool has_complete_symmetry_abf_ibz_coverage(
    const atpair_k_cplx_mat_t& blocks_by_q_ibz,
    const std::map<atom_t, size_t>& atom_nabf,
    const PeriodicBoundaryData& pbc,
    const std::vector<const SymmetryKStarGridMappingEntry*>& star_entries)
{
    for (std::size_t atom_i = 0; atom_i < atom_nabf.size(); ++atom_i)
    {
        for (std::size_t atom_j = atom_i; atom_j < atom_nabf.size(); ++atom_j)
        {
            const auto upper_iter = blocks_by_q_ibz.find(static_cast<atom_t>(atom_i));
            const bool has_upper =
                upper_iter != blocks_by_q_ibz.end()
                && upper_iter->second.count(static_cast<atom_t>(atom_j)) != 0;

            const auto lower_iter = blocks_by_q_ibz.find(static_cast<atom_t>(atom_j));
            const bool has_lower =
                lower_iter != blocks_by_q_ibz.end()
                && lower_iter->second.count(static_cast<atom_t>(atom_i)) != 0;

            if (!has_upper && !has_lower)
            {
                return false;
            }

            const auto& q_blocks =
                has_upper ? upper_iter->second.at(static_cast<atom_t>(atom_j))
                          : lower_iter->second.at(static_cast<atom_t>(atom_i));
            for (const auto* entry : star_entries)
            {
                const auto& q_ibz = pbc.klist.at(static_cast<std::size_t>(entry->iq_ibz));
                if (find_matching_symmetry_qpoint(q_blocks, pbc.latvec, q_ibz) == q_blocks.end())
                {
                    return false;
                }
            }
        }
    }
    return true;
}

static librpa_int::symmetry_atom_block_matrix_map_t collect_symmetry_abf_ibz_blocks_for_q(
    const atpair_k_cplx_mat_t& blocks_by_q,
    const Matrix3& latvec,
    const Vector3_Order<double>& q_ibz_internal)
{
    librpa_int::symmetry_atom_block_matrix_map_t blocks_ibz;
    for (const auto& atom_i_pair : blocks_by_q)
    {
        const auto atom_i = atom_i_pair.first;
        for (const auto& atom_j_pair : atom_i_pair.second)
        {
            const auto atom_j = atom_j_pair.first;
            const auto q_iter =
                find_matching_symmetry_qpoint(atom_j_pair.second, latvec, q_ibz_internal);
            if (q_iter != atom_j_pair.second.end())
            {
                if (!q_iter->second) throw std::runtime_error("Null symmetry V(q) block");
                blocks_ibz[atom_i][atom_j] = *q_iter->second;
            }
        }
    }
    return blocks_ibz;
}

static std::vector<int> build_symmetry_atom_offsets(const std::map<atom_t, size_t>& atom_nabf)
{
    constexpr std::size_t max_int = static_cast<std::size_t>(std::numeric_limits<int>::max());
    std::vector<int> offsets(atom_nabf.size() + 1, 0);
    std::size_t total = 0;
    for (std::size_t atom = 0; atom < atom_nabf.size(); ++atom)
    {
        const std::size_t nb = atom_nabf.at(static_cast<atom_t>(atom));
        if (nb > max_int - total)
            throw LIBRPA_RUNTIME_ERROR(
                "Dense EXX symmetry Coulomb auxiliary dimension exceeds int limits");
        total += nb;
        offsets[atom + 1] = static_cast<int>(total);
    }
    if (total > 0 && total > max_int / total)
        throw LIBRPA_RUNTIME_ERROR(
            "Dense EXX symmetry Coulomb matrix element count exceeds int/MPI limits");
    return offsets;
}

static ComplexMatrix build_dense_symmetry_hermitian_matrix_from_local_blocks(
    const librpa_int::symmetry_atom_block_matrix_map_t& local_blocks,
    const std::map<atom_t, size_t>& atom_nabf)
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
                oss << "Dense V(q) symmetry restore block dimension mismatch for atom pair ("
                    << atom_i_pair.first << "," << atom_j_pair.first << "): block=" << block.nr
                    << "x" << block.nc << ", expected=" << expected_nrows << "x"
                    << expected_ncols;
                throw std::runtime_error(oss.str());
            }
            for (int row = 0; row < block.nr; ++row)
            {
                for (int col = 0; col < block.nc; ++col)
                {
                    const auto value = block(row, col);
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

static librpa_int::symmetry_atom_block_matrix_map_t build_symmetry_blocks_from_dense_matrix(
    const ComplexMatrix& dense_matrix,
    const std::map<atom_t, size_t>& atom_nabf)
{
    const auto offsets = build_symmetry_atom_offsets(atom_nabf);
    librpa_int::symmetry_atom_block_matrix_map_t atom_blocks;
    for (std::size_t atom_i = 0; atom_i < atom_nabf.size(); ++atom_i)
    {
        const int row_offset = offsets.at(atom_i);
        const int nrows = static_cast<int>(atom_nabf.at(static_cast<atom_t>(atom_i)));
        for (std::size_t atom_j = atom_i; atom_j < atom_nabf.size(); ++atom_j)
        {
            const int col_offset = offsets.at(atom_j);
            const int ncols = static_cast<int>(atom_nabf.at(static_cast<atom_t>(atom_j)));
            ComplexMatrix block(nrows, ncols);
            for (int row = 0; row < nrows; ++row)
            {
                for (int col = 0; col < ncols; ++col)
                {
                    block(row, col) = dense_matrix(row_offset + row, col_offset + col);
                }
            }
            atom_blocks[static_cast<atom_t>(atom_i)][static_cast<atom_t>(atom_j)] =
                std::move(block);
        }
    }
    return atom_blocks;
}

static librpa_int::symmetry_atom_block_matrix_map_t gather_symmetry_ibz_blocks_collective(
    const MpiCommHandler& comm_h,
    const atpair_k_cplx_mat_t& blocks_by_q_ibz,
    const Matrix3& latvec,
    const Vector3_Order<double>& q_ibz_internal,
    const std::map<atom_t, size_t>& atom_nabf)
{
    if (comm_h.nprocs <= 1)
    {
        return collect_symmetry_abf_ibz_blocks_for_q(blocks_by_q_ibz, latvec, q_ibz_internal);
    }

    // No rank may enter the matrix sum until all owners have packed their blocks.
    ComplexMatrix dense_local, dense_global;
    collective_all_stage(comm_h, "EXX symmetry Coulomb packing", [&]() {
        const auto local =
            collect_symmetry_abf_ibz_blocks_for_q(blocks_by_q_ibz, latvec, q_ibz_internal);
        dense_local = build_dense_symmetry_hermitian_matrix_from_local_blocks(local, atom_nabf);
        dense_global.create(dense_local.nr, dense_local.nc);
    });
    allreduce_ComplexMatrix(dense_local, dense_global, comm_h.comm);
    return build_symmetry_blocks_from_dense_matrix(dense_global, atom_nabf);
}

static std::set<std::pair<atom_t, atom_t>> build_symmetry_full_target_atom_pairs(
    const std::map<atom_t, size_t>& atom_nabf, const bool return_ordered_atom_pair)
{
    std::set<std::pair<atom_t, atom_t>> target_atom_pairs;
    for (std::size_t atom_i = 0; atom_i != atom_nabf.size(); ++atom_i)
    {
        const std::size_t atom_j_begin = return_ordered_atom_pair ? 0 : atom_i;
        for (std::size_t atom_j = atom_j_begin; atom_j != atom_nabf.size(); ++atom_j)
        {
            target_atom_pairs.insert({static_cast<atom_t>(atom_i), static_cast<atom_t>(atom_j)});
        }
    }
    return target_atom_pairs;
}

static atpair_R_mat_t accumulate_symmetry_abf_full_sector_vr(
    const MpiCommHandler& comm_h,
    const SymmetryContext& ctx,
    const AtomicBasis& basis_abf,
    const atpair_k_cplx_mat_t& blocks_by_q_ibz,
    const PeriodicBoundaryData& pbc,
    const bool return_ordered_atom_pair)
{
    atpair_R_mat_t blocks_by_R_real;
    const auto atom_nabf = build_atom_nabf_map(basis_abf);
    const auto abf_layouts = basis_abf.build_species_basis_layouts(ctx.atom_to_type);
    if (!symmetry_species_layouts_match_atom_counts(abf_layouts, ctx.atom_to_type, atom_nabf))
    {
        throw std::runtime_error("Auxiliary basis shell layout is inconsistent with atom_nabf");
    }

    const auto target_atom_pairs =
        build_symmetry_full_target_atom_pairs(atom_nabf, return_ordered_atom_pair);
    SymmetryFFT restored(ctx, pbc, abf_layouts, atom_nabf, target_atom_pairs);
    const auto star_entries = select_symmetry_qstar_vq_star_entries(ctx, pbc);
    if (star_entries.size() != ctx.kstars.size())
        throw std::runtime_error("Full-grid k-point input has no usable Coulomb k-star representatives");

    for (const auto* star_entry : star_entries)
    {
        const auto& star_mapping = *star_entry;
        const auto q_ibz_internal = pbc.klist.at(static_cast<std::size_t>(star_mapping.iq_ibz));
        const auto q_ibz_frac = pbc.kfrac_list.at(static_cast<std::size_t>(star_mapping.iq_ibz));
        auto blocks_ibz = gather_symmetry_ibz_blocks_collective(
            comm_h, blocks_by_q_ibz, pbc.latvec, q_ibz_internal, atom_nabf);
        if (blocks_ibz.empty())
        {
            continue;
        }
        blocks_ibz = librpa_int::symmetrize_symmetry_ibz_kspace_operator_blocks(
            ctx, abf_layouts, q_ibz_frac, blocks_ibz, atom_nabf, &target_atom_pairs);
        restored.append(star_mapping, std::move(blocks_ibz));
    }
    restored.transform(pbc.Rlist,
        [&](atom_t i, atom_t j, const Vector3_Order<int> &r, const ComplexMatrix &block) {
            blocks_by_R_real[i][j][r] = std::make_shared<matrix>(block.real());
        });
    global::ofs_myid << "FFT Coulomb q->R blocks: " << target_atom_pairs.size() << '\n';
    return blocks_by_R_real;
}

static bool can_use_symmetry_qstar_ft_vq(const SymmetryContext& ctx,
                                         const AtomicBasis& basis_abf,
                                         const atpair_k_cplx_mat_t& coulmat_k,
                                         const PeriodicBoundaryData& pbc,
                                         const MpiCommHandler& comm_h)
{
    const auto atom_nabf = build_atom_nabf_map(basis_abf);
    const auto abf_layouts = basis_abf.build_species_basis_layouts(ctx.atom_to_type);
    if (!symmetry_species_layouts_match_atom_counts(abf_layouts, ctx.atom_to_type, atom_nabf))
    {
        return false;
    }
    const auto star_entries = select_symmetry_qstar_vq_star_entries(ctx, pbc);
    if (star_entries.size() != ctx.kstars.size())
    {
        return false;
    }
    const auto& coul_reps = pbc.klist_coul.empty() ? pbc.klist : pbc.klist_coul;
    const bool reps_in_coul = std::all_of(
        star_entries.begin(), star_entries.end(), [&](const auto* entry) {
            const auto& q = pbc.klist.at(static_cast<std::size_t>(entry->iq_ibz));
            return std::any_of(coul_reps.begin(), coul_reps.end(), [&](const auto& qc) {
                return are_equivalent_symmetry_qpoints(pbc.latvec, qc, q);
            });
        });
    const bool has_complete_or_distributed_coverage =
        comm_h.nprocs > 1
        || has_complete_symmetry_abf_ibz_coverage(coulmat_k, atom_nabf, pbc, star_entries);
    return ctx.available
           && !ctx.kstars.empty()
           && ctx.kstar_grid_mapping.size() == pbc.kfrac_list.size()
           && ctx.count_kstar_members() == static_cast<std::size_t>(pbc.get_n_cells_bvk())
           && atom_nabf.size() == ctx.atom_to_type.size()
           && ctx.input_coord_frac.size() == atom_nabf.size()
           && coul_reps.size() < static_cast<std::size_t>(pbc.get_n_cells_bvk())
           && ctx.kstars.size() < static_cast<std::size_t>(pbc.get_n_cells_bvk())
           && reps_in_coul
           && has_complete_or_distributed_coverage
           && !ctx.rspace_operations.empty();
}

static std::size_t fft_coulomb_blocks(const AtomicBasis &basis, const atpair_k_cplx_mat_t &vq,
                                      const PeriodicBoundaryData &pbc, bool ordered,
                                      atpair_R_mat_t &vr)
{
    if (vq.empty()) return 0;
    std::vector<Vector3_Order<double>> qs;
    for (const std::pair<const Vector3_Order<double>, std::vector<Vector3_Order<double>>> &q_entry : pbc.map_irk_ks)
        qs.insert(qs.end(), q_entry.second.begin(), q_entry.second.end());
    SpatialFFT fft(SpatialFFT::Kind::q_to_r, pbc.period_array, pbc.latvec, qs);
    // Gather both R and -R from the same transform. On a shifted mesh
    // the phase at -R can differ from that at its periodic image.
    std::vector<Vector3_Order<int>> both = pbc.Rlist;
    for (const Vector3_Order<int> &r : pbc.Rlist) both.push_back(-r);
    std::size_t transformed = 0;
    std::vector<SpatialFFT::QSource> src;
    std::vector<double *> dst;
    for (const std::pair<const atom_t, std::unordered_map<atom_t, std::map<Vector3_Order<double>, std::shared_ptr<ComplexMatrix>>>> &i_entry : vq)
        for (const std::pair<const atom_t, std::map<Vector3_Order<double>, std::shared_ptr<ComplexMatrix>>> &j_entry : i_entry.second)
        {
            const atom_t i = i_entry.first;
            const atom_t j = j_entry.first;
            const std::map<Vector3_Order<double>, std::shared_ptr<ComplexMatrix>> &blocks = j_entry.second;
            const int ni = basis[i], nj = basis[j];
            for (const std::pair<const Vector3_Order<double>, std::shared_ptr<ComplexMatrix>> &q_entry : blocks)
            {
                const Vector3_Order<double> &q = q_entry.first;
                const std::shared_ptr<ComplexMatrix> &v = q_entry.second;
                if (!pbc.map_irk_ks.count(q) || !v || v->nr != ni || v->nc != nj)
                    throw std::invalid_argument("Invalid EXX Coulomb q block");
            }
            src.clear();
            for (const std::pair<const Vector3_Order<double>, std::vector<Vector3_Order<double>>> &q_entry : pbc.map_irk_ks)
            {
                const Vector3_Order<double> &q = q_entry.first;
                const std::vector<Vector3_Order<double>> &members = q_entry.second;
                const std::map<Vector3_Order<double>, std::shared_ptr<ComplexMatrix>>::const_iterator it = blocks.find(q);
                const std::complex<double> *vdata = it == blocks.end() ? nullptr : it->second->c;
                for (const Vector3_Order<double> &member : members)
                    src.push_back({vdata, !(member == q)});
            }
            std::map<Vector3_Order<int>, std::shared_ptr<matrix>> &forward = vr[i][j];
            dst.clear();
            for (const Vector3_Order<int> &r : pbc.Rlist)
            {
                std::shared_ptr<matrix> &block = forward[r];
                block = std::make_shared<matrix>(ni, nj, false);
                dst.push_back(block->c);
            }
            const bool mirror = ordered && i != j && (!vq.count(j) || !vq.at(j).count(i));
            if (mirror)
                for (const Vector3_Order<int> &r : pbc.Rlist)
                {
                    std::shared_ptr<matrix> &block = vr[j][i][r];
                    block = std::make_shared<matrix>(ni, nj, false);
                    dst.push_back(block->c);
                }
            const std::size_t elements = std::size_t(ni) * nj;
            fft.q_to_r_real(mirror ? both : pbc.Rlist, src, dst, elements);
            // Re FT[V(q)^H](R) = Re FT[V(q)](-R)^T.
            if (mirror)
                for (std::pair<const Vector3_Order<int>, std::shared_ptr<matrix>> &entry : vr[j][i])
                    *entry.second = transpose(*entry.second);
            if (elements) ++transformed;
        }
    return transformed;
}

atpair_R_mat_t FT_Vq(const MpiCommHandler &comm_h,
                     const AtomicBasis &basis_abf,
                     const SymmetryContext &symmetry_context,
                     const atpair_k_cplx_mat_t &coulmat_k,
                     const PeriodicBoundaryData &pbc,
                     bool return_ordered_atom_pair,
                     const bool use_symmetry_context,
                     bool* result_is_replicated)
{
    atpair_R_mat_t coulmat_R;
    if (result_is_replicated) *result_is_replicated = false;

    if (use_symmetry_context
        && can_use_symmetry_qstar_ft_vq(
            symmetry_context, basis_abf, coulmat_k, pbc, comm_h))
    {
        printf_comm_root(
            comm_h, "EXX symmetry restores IBZ q-stars before the V(q) to V(R) FFT\n");
        if (result_is_replicated) *result_is_replicated = true;
        return accumulate_symmetry_abf_full_sector_vr(
            comm_h, symmetry_context, basis_abf, coulmat_k, pbc,
            return_ordered_atom_pair);
    }

    const std::size_t transformed =
        fft_coulomb_blocks(basis_abf, coulmat_k, pbc, return_ordered_atom_pair, coulmat_R);
    if (transformed)
        global::ofs_myid << "FFT Coulomb q->R blocks: " << transformed << '\n';
    return coulmat_R;
}

}
