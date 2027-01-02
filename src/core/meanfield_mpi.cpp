#include "meanfield_mpi.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>

#include "../io/global_io.h"
#include "../io/stl_io_helper.h"
#include "../math/lapack_connector.h"
#include "../math/matrix_m.h"
#include "../math/spatial_fft.h"
#include "../math/scalapack_connector.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../utils/constants.h"
#include "../utils/profiler.h"
#include "atomic_basis.h"
#include "dielecmodel.h"
#include "librpa_enums.h"
#include "meanfield_tiling.h"
#include "symmetry_context.h"
#include "sparse_symmetry_rotation.h"
#include "utils_atomic_basis_blacs.h"
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
#include "../interface/ddla/device_connector.h"
#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#endif

namespace librpa_int
{

SymmetryExpandedMeanField expand_symmetry_meanfield(const MeanField &source,
                                                    const AtomicBasis &basis,
                                                    const PeriodicBoundaryData &pbc,
                                                    const SymmetryContext &context)
{
    const int nk = pbc.get_n_cells_bvk(), loaded = source.get_n_kpoints();
    const int bands = source.get_n_bands(), naos = source.get_n_aos();
    const int spins = source.get_n_spins(), components = source.get_n_spinor();
    const auto layouts = basis.build_species_basis_layouts(context.atom_to_type);
    const auto atom_nw = basis.get_atom_nb_map();
    if (bands <= 0 || bands > naos * components || loaded != pbc.kfrac_list.size() ||
        nk != pbc.kfrac_list_full.size() || pbc.weight_k.size() != loaded ||
        !can_restore_symmetry_kstar_meanfield(context, layouts, source, pbc.kfrac_list, atom_nw))
        throw LIBRPA_RUNTIME_ERROR(
            "IBZ meanfield expansion requires complete source coefficients and k stars");
    validate_spin_operations_for_storage(context, spins, components);
    SymmetryExpandedMeanField result{MeanField(spins, nk, bands, naos, components),
                                     std::vector<int>(nk, -1), std::vector<bool>(nk)};
    result.meanfield.get_efermi() = source.get_efermi();
    if (source.get_fermi_dirac_reference().enabled)
        result.meanfield.set_fermi_dirac_reference(source.get_fermi_dirac_reference());
    for (int ik = 0; ik < loaded; ++ik)
    {
        const auto &star = find_symmetry_kstar_for_ibz_kpoint(context, pbc.kfrac_list[ik]);
        const double weight = pbc.weight_k[ik];
        if (!std::isfinite(weight) || weight <= 0 ||
            std::abs(weight * nk - star.members.size()) > 1e-8)
            throw LIBRPA_RUNTIME_ERROR(
                "IBZ expansion requires normalized star-multiplicity k weights");
        for (const auto &member : star.members)
        {
            const int target =
                fold_fractional_kpoint_to_targets(member.k_bz, pbc.kfrac_list_full, 1e-8)
                    .target_k_index;
            if (target < 0 || result.source_k[target] >= 0)
                throw LIBRPA_RUNTIME_ERROR(
                    "IBZ expansion has a missing or duplicate k-star member");
            result.source_k[target] = ik;
            result.antiunitary[target] = member.time_reversal;
            for (int spin = 0; spin < spins; ++spin)
            {
                for (int component = 0; component < components; ++component)
                {
                    const auto *c = source.find_wfc(spin, component, ik);
                    if (!c || c->nr != bands || c->nc != naos)
                        throw LIBRPA_RUNTIME_ERROR("IBZ expansion requires complete KS coefficients");
                }
                if (components == 2)
                {
                    const std::array<ComplexMatrix, 2> input{*source.find_wfc(spin, 0, ik),
                                                             *source.find_wfc(spin, 1, ik)};
                    auto rotated = rotate_headwing_spinor_wfc_to_kstar_member(
                        context, member, layouts, atom_nw, pbc.kfrac_list[ik], input,
                        &pbc.kfrac_list_full[target]);
                    for (int component = 0; component < 2; ++component)
                        result.meanfield.get_eigenvectors()[spin][component][target] =
                            std::move(rotated[component]);
                }
                else
                    result.meanfield.get_eigenvectors()[spin][0][target] =
                        rotate_headwing_wfc_to_kstar_member(
                            context, member, layouts, atom_nw, pbc.kfrac_list[ik],
                            *source.find_wfc(spin, 0, ik), &pbc.kfrac_list_full[target]);
                for (int band = 0; band < bands; ++band)
                {
                    result.meanfield.get_eigenvals()[spin](target, band) =
                        source.get_eigenvals()[spin](ik, band);
                    // Loaded body occupations contain the star weight. Expand
                    // to physical f/N_full exactly once, retaining source f.
                    result.meanfield.get_weight()[spin](target, band) =
                        source.get_weight()[spin](ik, band) / (weight * nk);
                }
            }
        }
    }
    if (std::find(result.source_k.begin(), result.source_k.end(), -1) != result.source_k.end())
        throw LIBRPA_RUNTIME_ERROR("IBZ expansion does not cover the complete full mesh");
    return result;
}

void validate_symmetry_band_weights(const MeanField &mf, const AtomicBasis &basis,
                                    const PeriodicBoundaryData &pbc,
                                    const SymmetryContext &symmetry,
                                    const std::vector<std::vector<std::vector<double>>> &weights)
{
    const int bands = mf.get_n_bands(), naos = mf.get_n_aos();
    const int components = mf.get_n_spinor();
    if (weights.empty() && mf.get_n_kpoints() < pbc.get_n_cells_bvk())
    {
        // Validate all operation routes and little-group constraints without
        // changing the live IBZ state, fixed reference, or public output grid.
        const auto expanded = expand_symmetry_meanfield(mf, basis, pbc, symmetry);
        auto full_pbc = pbc;
        full_pbc.klist = pbc.klist_full;
        full_pbc.kfrac_list = pbc.kfrac_list_full;
        full_pbc.weight_k.assign(pbc.get_n_cells_bvk(), 1.0 / pbc.get_n_cells_bvk());
        validate_symmetry_band_weights(expanded.meanfield, basis, full_pbc, symmetry);
        return;
    }
    const int dimension = naos * components;
    if (bands <= 0 || bands > dimension || mf.get_n_kpoints() != pbc.get_n_cells_bvk() ||
        !basis.has_l_shells() || !symmetry.available)
        throw LIBRPA_RUNTIME_ERROR(
            "magnetic endpoint weights require replicated full-grid KS coefficients");
    for (int spin = 0; spin < mf.get_n_spins(); ++spin)
        for (int k = 0; k < mf.get_n_kpoints(); ++k)
        {
            for (int component = 0; component < components; ++component)
            {
                const auto *c = mf.find_wfc(spin, component, k);
                if (!c || c->nr != bands || c->nc != naos)
                    throw LIBRPA_RUNTIME_ERROR(
                        "magnetic covariance requires complete KS coefficients");
                for (int i = 0; i < c->size; ++i)
                    if (!std::isfinite(c->c[i].real()) || !std::isfinite(c->c[i].imag()))
                        throw LIBRPA_RUNTIME_ERROR(
                            "magnetic covariance found non-finite KS coefficients");
            }
            for (int band = 0; band < bands; ++band)
                if (!std::isfinite(mf.get_eigenvals()[spin](k, band)) ||
                    !std::isfinite(mf.get_weight()[spin](k, band)))
                    throw LIBRPA_RUNTIME_ERROR("magnetic covariance found non-finite E/f");
        }
    validate_spin_operations_for_storage(symmetry, mf.get_n_spins(), components);
    const auto layouts = basis.build_species_basis_layouts(symmetry.atom_to_type);
    const auto atom_nw = basis.get_atom_nb_map();
    int lmax = 0;
    for (const auto &layout : layouts) lmax = std::max(lmax, layout.max_l);

    // Include little-group operations too: checking only the chosen k-star
    // routes would miss a target that breaks a stabilizer of a representative.
    auto context = symmetry;
    context.kspace_actions.clear();
    for (std::size_t operation = 0; operation < context.spin_operations.size(); ++operation)
        context.kspace_actions.push_back({operation, {operation}});

    constexpr double tolerance = 2e-7;
    const auto packed = [&](int spin, int k)
    {
        ComplexMatrix result(dimension, bands);
        for (int component = 0; component < components; ++component)
        {
            const auto *c = mf.find_wfc(spin, component, k);
            if (!c || c->nr != bands || c->nc != naos)
                throw LIBRPA_RUNTIME_ERROR(
                    "magnetic endpoint weights found an incomplete KS frame");
            for (int band = 0; band < bands; ++band)
                for (int ao = 0; ao < naos; ++ao)
                    result(component * naos + ao, band) = (*c)(band, ao);
        }
        return result;
    };
    for (int target = 0; target < mf.get_n_kpoints(); ++target)
    {
        std::vector<ComplexMatrix> inverse;
        for (int spin = 0; spin < mf.get_n_spins(); ++spin)
        {
            auto c = packed(spin, target);
            const auto adjoint = transpose(c, true);
            const bool rectangular = bands != dimension;
            if (rectangular) c = adjoint * c;
            const auto gram = c;
            std::vector<int> pivot(bands);
            std::vector<std::complex<double>> work(bands);
            int info = 0;
            LapackConnector::getrf(bands, bands, c.c, bands, pivot.data(), info);
            if (!info)
                LapackConnector::getri(bands, c.c, bands, pivot.data(), work.data(), bands, info);
            if (info)
                throw LIBRPA_RUNTIME_ERROR("magnetic endpoint weights found a singular KS frame");
            if (rectangular)
            {
                const auto infinity_norm = [](const ComplexMatrix &matrix)
                {
                    double result = 0;
                    for (int row = 0; row < matrix.nr; ++row)
                    {
                        double sum = 0;
                        for (int col = 0; col < matrix.nc; ++col)
                            sum += std::abs(matrix(row, col));
                        if (!std::isfinite(sum))
                            return std::numeric_limits<double>::infinity();
                        result = std::max(result, sum);
                    }
                    return result;
                };
                const double condition = infinity_norm(gram) * infinity_norm(c);
                if (!std::isfinite(condition) ||
                    condition * std::numeric_limits<double>::epsilon() > tolerance)
                    throw LIBRPA_RUNTIME_ERROR("magnetic covariance found an ill-conditioned KS frame");
                // A left inverse recovers the sewing only inside the retained
                // span. The reconstruction check below must also pass.
                c = c * adjoint;
            }
            inverse.push_back(std::move(c));
        }
        for (std::size_t operation = 0; operation < context.spin_operations.size(); ++operation)
        {
            const auto &op = context.spin_operations[operation];
            auto source_k = apply_space_group_rotation_to_kpoint(
                context.rspace_operations.at(op.spatial_id), pbc.kfrac_list[target]);
            if (op.antiunitary) source_k = source_k * -1.0;
            const int source =
                fold_fractional_kpoint_to_targets(source_k, pbc.kfrac_list, 1e-8).target_k_index;
            if (source < 0)
                throw LIBRPA_RUNTIME_ERROR(
                    "magnetic endpoint weights require a symmetry-closed k grid");
            auto member = build_symmetry_kspace_operation_member(
                context, static_cast<int>(op.spatial_id), op.antiunitary, pbc.kfrac_list[target],
                pbc.kfrac_list[source], lmax);
            member.action_id = operation;
            for (int spin = 0; spin < mf.get_n_spins(); ++spin)
            {
                ComplexMatrix generated(dimension, bands);
                if (components == 2)
                {
                    const std::array<ComplexMatrix, 2> source_c{*mf.find_wfc(spin, 0, source),
                                                                *mf.find_wfc(spin, 1, source)};
                    const auto rotated = rotate_headwing_spinor_wfc_to_kstar_member(
                        context, member, layouts, atom_nw, pbc.kfrac_list[source], source_c,
                        &pbc.kfrac_list[target]);
                    for (int component = 0; component < 2; ++component)
                        for (int ao = 0; ao < naos; ++ao)
                            for (int band = 0; band < bands; ++band)
                                generated(component * naos + ao, band) =
                                    rotated[component](band, ao);
                }
                else
                    generated =
                        transpose(rotate_headwing_wfc_to_kstar_member(
                                      context, member, layouts, atom_nw, pbc.kfrac_list[source],
                                      *mf.find_wfc(spin, 0, source), &pbc.kfrac_list[target]),
                                  false);
                const auto sewing = inverse[spin] * generated;
                const auto metric = transpose(sewing, true) * sewing;
                double residual = 0;
                if (bands != dimension)
                {
                    const auto reconstructed = packed(spin, target) * sewing;
                    double error = 0, scale = 0;
                    for (int i = 0; i < generated.size; ++i)
                    {
                        const double difference = std::abs(reconstructed.c[i] - generated.c[i]);
                        if (!std::isfinite(difference))
                            throw LIBRPA_RUNTIME_ERROR("magnetic covariance found non-finite sewing");
                        error = std::max(error, difference);
                        scale = std::max(scale, std::abs(generated.c[i]));
                    }
                    residual = scale > 0 ? error / scale
                                         : std::numeric_limits<double>::infinity();
                }
                for (int row = 0; row < bands; ++row)
                    for (int col = 0; col < bands; ++col)
                    {
                        residual = std::max(
                            residual,
                            std::abs(metric(row, col) - (row == col ? std::complex<double>(1.0)
                                                                    : std::complex<double>{})));
                        const double e_target = mf.get_eigenvals()[spin](target, row);
                        const double e_source = mf.get_eigenvals()[spin](source, col);
                        residual = std::max(
                            residual, std::abs(sewing(row, col)) * std::abs(e_target - e_source) /
                                          std::max({1.0, std::abs(e_target), std::abs(e_source)}));
                        residual =
                            std::max(residual, std::abs(sewing(row, col)) * mf.get_n_kpoints() *
                                                   std::abs(mf.get_weight()[spin](target, row) -
                                                            mf.get_weight()[spin](source, col)));
                        if (!weights.empty())
                            residual = std::max(residual, std::abs(sewing(row, col)) *
                                                              std::abs(weights[spin][target][row] -
                                                                       weights[spin][source][col]));
                    }
                if (!std::isfinite(residual) || residual > tolerance)
                {
                    std::ostringstream message;
                    message << "magnetic KS/endpoint-weight covariance failed: k=" << target
                            << ", source=" << source << ", spin=" << spin
                            << ", operation=" << operation << ", residual=" << residual
                            << "; use the full grid or a symmetry-compatible target/gauge";
                    throw LIBRPA_RUNTIME_ERROR(message.str());
                }
            }
        }
    }
}

void redistribute_meanfield_eigvecs_kblacs(
    MeanField &mf, const KPointBlacsParallelContext &kblacs_ctxt,
    const ArrayDesc &desc_wfc_src, const ArrayDesc &desc_wfc_dst,
    const std::string &label)
{
    global::profiler.start("redistribute_meanfield_eigvecs_kblacs_opt");
    if (!kblacs_ctxt.is_initialized())
        throw LIBRPA_RUNTIME_ERROR(label + " k-point BLACS context is not initialized");
    if (!desc_wfc_src.is_initialized() || !desc_wfc_dst.is_initialized())
        throw LIBRPA_RUNTIME_ERROR(label + " wave-function descriptors are not initialized");
    if (desc_wfc_src.ictxt() != kblacs_ctxt.blacs_h.ictxt ||
        desc_wfc_dst.ictxt() != kblacs_ctxt.blacs_h.ictxt)
        throw LIBRPA_RUNTIME_ERROR(label + " wave-function descriptors use the wrong BLACS context");

    const int n_spins = mf.get_n_spins();
    const int n_spinor = mf.get_n_spinor();
    const int n_kpoints = mf.get_n_kpoints();
    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    if (n_spins <= 0 || n_spinor <= 0 || n_kpoints <= 0 || n_aos <= 0 ||
        n_states <= 0)
        throw LIBRPA_RUNTIME_ERROR(label + " mean-field dimensions are not initialized");
    if (kblacs_ctxt.n_kpoints() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR(label + " k-point BLACS context has inconsistent dimensions");
    if (desc_wfc_src.m() != n_aos || desc_wfc_src.n() != n_states ||
        desc_wfc_dst.m() != n_aos || desc_wfc_dst.n() != n_states)
        throw LIBRPA_RUNTIME_ERROR(label + " wave-function descriptors have inconsistent dimensions");

    using WfcMap = std::map<int, std::map<int, std::map<int, ComplexMatrix>>>;
    WfcMap wfc_dst;
    std::vector<cplxdb> dummy(1, C_ZERO);
    const std::size_t src_size = static_cast<std::size_t>(desc_wfc_src.m_loc()) *
                                 desc_wfc_src.n_loc();

    for (int ispin = 0; ispin != n_spins; ++ispin)
    {
        for (int ispinor = 0; ispinor != n_spinor; ++ispinor)
        {
            for (const int ik : kblacs_ctxt.kpoints_local())
            {
                const auto *src = mf.find_wfc(ispin, ispinor, ik);
                const int bad_local =
                    (src_size > 0 && src == nullptr) ||
                    (src != nullptr &&
                     (src->nr != desc_wfc_src.n_loc() ||
                      src->nc != desc_wfc_src.m_loc() ||
                      static_cast<std::size_t>(src->size) != src_size));
                int bad = 0;
                MPI_Allreduce(&bad_local, &bad, 1, MPI_INT, MPI_MAX,
                              kblacs_ctxt.comm_blacs_h.comm);
                if (bad)
                    throw LIBRPA_RUNTIME_ERROR(
                        label + " source wave-function block is missing or inconsistent for k-point " +
                        std::to_string(ik));

                ComplexMatrix dst(desc_wfc_dst.n_loc(), desc_wfc_dst.m_loc(), false);
                ScalapackConnector::pgemr2d_f(
                    n_aos, n_states, src == nullptr ? dummy.data() : src->c, 1, 1,
                    desc_wfc_src.desc, dst.c == nullptr ? dummy.data() : dst.c, 1, 1,
                    desc_wfc_dst.desc, kblacs_ctxt.blacs_h.ictxt);
                wfc_dst[ispin][ispinor][ik] = std::move(dst);
            }
        }
    }

    mf.get_eigenvectors().swap(wfc_dst);
    global::ofs_myid << "Redistributed " << label
                     << " eigenvectors into permanent k-BLACS blocks "
                     << "(mb, nb) = (" << desc_wfc_dst.mb() << ", "
                     << desc_wfc_dst.nb() << ")" << std::endl;
    global::profiler.stop("redistribute_meanfield_eigvecs_kblacs_opt");
}

static void collect_Rs(const std::vector<Vector3_Order<int>> &Rs, std::vector<int> &n_Rs_all,
                       std::vector<int> &Rs_all, int &nR_max, const MpiCommHandler &comm_h)
{
    n_Rs_all.resize(comm_h.nprocs);
    for (int pid = 0; pid < comm_h.nprocs; pid++) n_Rs_all[pid] = 0;
    const int n_Rs_this = Rs.size();
    n_Rs_all[comm_h.myid] = n_Rs_this;
    // global::ofs_myid << global::myid_global << " " << global::size_global << std::endl;
    // comm_h.barrier();
    MPI_Allreduce(MPI_IN_PLACE, n_Rs_all.data(), comm_h.nprocs, mpi_datatype<int>::value, MPI_SUM, comm_h.comm);
    nR_max = *std::max_element(n_Rs_all.cbegin(), n_Rs_all.cend());
    Rs_all.resize(3 * nR_max * comm_h.nprocs);
    for (int iR = 0; iR < n_Rs_this; iR++)
    {
        Rs_all[comm_h.myid * nR_max * 3 + iR * 3] = Rs[iR].x;
        Rs_all[comm_h.myid * nR_max * 3 + iR * 3 + 1] = Rs[iR].y;
        Rs_all[comm_h.myid * nR_max * 3 + iR * 3 + 2] = Rs[iR].z;
    }
    MPI_Allreduce(MPI_IN_PLACE, Rs_all.data(), comm_h.nprocs * nR_max * 3, mpi_datatype<int>::value, MPI_SUM, comm_h.comm);
}

static void check_same_imagtimes(const std::vector<double> &imagtimes,
                                 const MpiCommHandler &comm_h)
{
    const int n_tau = imagtimes.size();
    int n_tau_min = 0, n_tau_max = 0;
    MPI_Allreduce(&n_tau, &n_tau_min, 1, mpi_datatype<int>::value, MPI_MIN, comm_h.comm);
    MPI_Allreduce(&n_tau, &n_tau_max, 1, mpi_datatype<int>::value, MPI_MAX, comm_h.comm);
    if (n_tau_min != n_tau_max)
        throw LIBRPA_RUNTIME_ERROR("imaginary-time lists differ in k-point BLACS context");
    if (n_tau == 0) return;

    std::vector<double> imagtimes_all(n_tau * comm_h.nprocs);
    MPI_Allgather(imagtimes.data(), n_tau, mpi_datatype<double>::value,
                  imagtimes_all.data(), n_tau, mpi_datatype<double>::value, comm_h.comm);
    for (int pid = 0; pid != comm_h.nprocs; ++pid)
    {
        for (int it = 0; it != n_tau; ++it)
        {
            if (imagtimes_all[pid * n_tau + it] != imagtimes[it])
                throw LIBRPA_RUNTIME_ERROR("imaginary-time lists differ in k-point BLACS context");
        }
    }
}

//! The finite-temperature branch of green_spectral_amplitude throws on tau == 0
//! (and on nonfinite times). check_same_imagtimes already guarantees identical
//! lists, but reject them collectively before the scaling loops: an exception
//! from a worker inside OpenMP must not terminate one rank while its peers
//! enter the BLACS/Fourier collectives.
static void check_thermal_imagtimes(const std::vector<double> &imagtimes,
                                     const MeanField &mf,
                                     const MpiCommHandler &comm_h)
{
    int valid = 1;
    if (mf.get_fermi_dirac_reference().enabled)
    {
        for (const double tau : imagtimes)
        {
            if (!std::isfinite(tau) || tau == 0.0)
            {
                valid = 0;
                break;
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, comm_h.comm);
    if (!valid)
        throw LIBRPA_RUNTIME_ERROR(
            "finite-temperature Green's-function times must be finite and nonzero on every rank");
}

//! Besides the time argument, the thermal branch of green_spectral_amplitude
//! rejects nonfinite energy relative to the chemical potential, a nonpositive
//! temperature and a nonfinite k-point weight. Every rank checks its replicated
//! thermal reference and unmasked spectrum; only the assigned group evaluates
//! each k-point amplitude. Rejecting inside that group's local k loop would let
//! the other groups enter the later comm_kpoint_h reductions and hang. Check
//! the active inputs once, outside the unequal-length local k loops, on every
//! rank.
static void check_thermal_amplitude_inputs(const MeanField &mf,
                                            const std::vector<bool> &band_mask,
                                            const MpiCommHandler &comm_h)
{
    int valid = 1;
    const auto &reference = mf.get_fermi_dirac_reference();
    if (reference.enabled)
    {
        if (!std::isfinite(reference.kbt_ha) || !(reference.kbt_ha > 0.0)
            || !std::isfinite(reference.chemical_potential_ha))
            valid = 0;
        const auto &eigenvals = mf.get_eigenvals();
        for (std::size_t ispin = 0; valid && ispin != eigenvals.size(); ++ispin)
        {
            const auto &e = eigenvals[ispin];
            for (int ik = 0; valid && ik != e.nr; ++ik)
            {
                for (int ib = 0; ib != e.nc; ++ib)
                {
                    if (static_cast<std::size_t>(ib) < band_mask.size() && !band_mask[ib])
                        continue;
                    if (!std::isfinite(e(ik, ib) - reference.chemical_potential_ha))
                    {
                        valid = 0;
                        break;
                    }
                }
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, comm_h.comm);
    if (!valid)
        throw LIBRPA_RUNTIME_ERROR(
            "finite-temperature Green's-function inputs must be finite on every rank");
}

//! Group-local agreement for a worker exception captured by
//! parallel_for_checked. The ranks of one k-point BLACS group must reach the
//! following pgemm collective together, so do not throw here: other k-point
//! groups still have to reach the common global stage before any cross-group
//! reduction. Returns the agreed status so the whole group can skip the work.
static int agree_gf_scaling_status(int ok, const MpiCommHandler &comm_h)
{
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm_h.comm);
    return ok;
}

//! Common stage reached by every rank with the same number of calls: the cell
//! and k-point counts have already been reduced, so this agreement precedes
//! the corresponding Fourier-result reduction on comm_kpoint_h. A failure
//! confined to one k-point group is now visible globally, so every rank leaves
//! together.
static void finish_gf_scaling_status(int ok, const std::string &message,
                                     const MpiCommHandler &comm_h)
{
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm_h.comm);
    if (!ok)
        throw LIBRPA_RUNTIME_ERROR(
            "finite-temperature Green's-function amplitude scaling failed collectively" +
            (message.empty() ? std::string() : ": " + message));
}

static std::vector<const SymmetryKAtomRotation*> build_rotations_by_from(
    const SymmetryKStarMember &member, const std::size_t n_atoms)
{
    std::vector<const SymmetryKAtomRotation*> rotations(n_atoms, nullptr);
    for (const auto &rotation : member.atom_rotations)
    {
        if (rotation.atom_from < 0 || rotation.atom_from >= static_cast<int>(n_atoms))
        {
            throw LIBRPA_RUNTIME_ERROR("k-star atom rotation source is out of range");
        }
        rotations[static_cast<std::size_t>(rotation.atom_from)] = &rotation;
    }
    for (const auto *rotation : rotations)
    {
        if (rotation == nullptr)
        {
            throw LIBRPA_RUNTIME_ERROR("k-star atom rotations do not cover every atom");
        }
    }
    return rotations;
}

static std::unordered_map<int, std::vector<atpair_t>> build_source_pair_requests(
    const std::unordered_map<int, std::set<atpair_t>> &target_pairs,
    const SymmetryKStarMember &member,
    const std::size_t n_atoms)
{
    const auto rotations = build_rotations_by_from(member, n_atoms);
    std::unordered_map<int, std::vector<atpair_t>> requests;
    for (const auto &[pid, pairs] : target_pairs)
    {
        std::set<atpair_t> source_pairs;
        for (const auto &pair : pairs)
        {
            const auto *rot_i = rotations.at(static_cast<std::size_t>(pair.first));
            const auto *rot_j = rotations.at(static_cast<std::size_t>(pair.second));
            source_pairs.insert({static_cast<atom_t>(rot_i->atom_to),
                                 static_cast<atom_t>(rot_j->atom_to)});
        }
        requests[pid] = std::vector<atpair_t>(source_pairs.cbegin(), source_pairs.cend());
    }
    return requests;
}

static ComplexMatrix matz_to_complex_matrix(const Matz &mat)
{
    ComplexMatrix block(mat.nr(), mat.nc());
    for (int i = 0; i != mat.nr(); ++i)
    {
        for (int j = 0; j != mat.nc(); ++j)
        {
            block(i, j) = mat(i, j);
        }
    }
    return block;
}

// For C_bz = C_ibz M, the product C^T f C* transforms as M^T D M*.
// An antiunitary operation conjugates this entire product.
static symmetry_atom_block_matrix_map_t rotate_wfc_product_blocks(
    const SymmetryContext &ctx,
    const std::vector<SpeciesBasisLayout> &layouts,
    const SymmetryKStarMember &member,
    const symmetry_atom_block_matrix_map_t &source_blocks,
    const std::map<atom_t, size_t> &atom_nbasis,
    const Vector3_Order<double> &k_ibz,
    const std::set<atpair_t> *target_pairs,
    const Vector3_Order<double> *k_bz_target)
{
    const auto rotation = build_symmetry_kspace_rotation_matrix(
        ctx, layouts, member, atom_nbasis, k_ibz, member.time_reversal, k_bz_target);
    std::vector<int> offsets(atom_nbasis.size() + 1, 0);
    for (std::size_t atom = 0; atom != atom_nbasis.size(); ++atom)
        offsets[atom + 1] = offsets[atom] + static_cast<int>(atom_nbasis.at(static_cast<atom_t>(atom)));

    std::vector<const SymmetryKAtomRotation *> by_from(atom_nbasis.size(), nullptr);
    for (const auto &atom_rotation : member.atom_rotations)
    {
        if (atom_rotation.atom_from < 0
            || atom_rotation.atom_from >= static_cast<int>(atom_nbasis.size()))
            throw LIBRPA_RUNTIME_ERROR("k-star density restore has an invalid atom map");
        by_from[static_cast<std::size_t>(atom_rotation.atom_from)] = &atom_rotation;
    }

    const auto get_source_block = [&source_blocks](const atom_t atom_i, const atom_t atom_j) {
        const auto row_iter = source_blocks.find(atom_i);
        if (row_iter != source_blocks.end())
        {
            const auto col_iter = row_iter->second.find(atom_j);
            if (col_iter != row_iter->second.end()) return col_iter->second;
        }
        const auto col_iter = source_blocks.find(atom_j);
        if (col_iter != source_blocks.end())
        {
            const auto row_iter = col_iter->second.find(atom_i);
            if (row_iter != col_iter->second.end()) return transpose(row_iter->second, true);
        }
        throw LIBRPA_RUNTIME_ERROR("missing atom block while restoring a wavefunction product");
    };

    symmetry_atom_block_matrix_map_t rotated;
    for (std::size_t atom_i = 0; atom_i != atom_nbasis.size(); ++atom_i)
    {
        const auto *rotation_i = by_from[atom_i];
        if (rotation_i == nullptr) throw LIBRPA_RUNTIME_ERROR("incomplete k-star atom map");
        const auto source_i = static_cast<atom_t>(rotation_i->atom_to);
        const int row_i = offsets.at(static_cast<std::size_t>(source_i));
        const int col_i = offsets.at(atom_i);
        const int n_i = static_cast<int>(atom_nbasis.at(static_cast<atom_t>(atom_i)));
        const int n_source_i = static_cast<int>(atom_nbasis.at(source_i));
        ComplexMatrix M_i(n_source_i, n_i);
        for (int i = 0; i != n_source_i; ++i)
            for (int j = 0; j != n_i; ++j)
                M_i(i, j) = rotation(row_i + i, col_i + j);

        for (std::size_t atom_j = 0; atom_j != atom_nbasis.size(); ++atom_j)
        {
            const atpair_t pair{static_cast<atom_t>(atom_i), static_cast<atom_t>(atom_j)};
            if (target_pairs != nullptr && target_pairs->count(pair) == 0) continue;
            const auto *rotation_j = by_from[atom_j];
            if (rotation_j == nullptr) throw LIBRPA_RUNTIME_ERROR("incomplete k-star atom map");
            const auto source_j = static_cast<atom_t>(rotation_j->atom_to);
            const int row_j = offsets.at(static_cast<std::size_t>(source_j));
            const int col_j = offsets.at(atom_j);
            const int n_j = static_cast<int>(atom_nbasis.at(static_cast<atom_t>(atom_j)));
            const int n_source_j = static_cast<int>(atom_nbasis.at(source_j));
            ComplexMatrix M_j(n_source_j, n_j);
            for (int i = 0; i != n_source_j; ++i)
                for (int j = 0; j != n_j; ++j)
                    M_j(i, j) = rotation(row_j + i, col_j + j);

            const auto source = get_source_block(source_i, source_j);
            ComplexMatrix transformed;
            if (member.time_reversal)
                transformed = transpose(M_i, true) * conj(source) * M_j;
            else
                transformed = transpose(M_i, false) * source * conj(M_j);
            rotated[static_cast<atom_t>(atom_i)][static_cast<atom_t>(atom_j)] =
                std::move(transformed);
        }
    }
    return rotated;
}

static Matz complex_matrix_to_colmajor_matz(const ComplexMatrix &block)
{
    Matz mat(block.nr, block.nc, MAJOR::COL);
    for (int i = 0; i != block.nr; ++i)
    {
        for (int j = 0; j != block.nc; ++j)
        {
            mat(i, j) = block(i, j);
        }
    }
    return mat;
}

struct WfcGemmWorkspace
{
    ArrayDesc desc_wfc_compute;
    ArrayDesc desc_out_opt;
    Matz out_opt;
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
    std::optional<ddla::vector<cplxdb>> bra, ket, product;
    std::optional<std::array<int, 3>> bra_key;
#endif

    // End the GEMM stage before host Fourier/rotation workspaces are created.
    // Keeping device matrices through those stages would raise combined peak storage.
    void release_device_buffers()
    {
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
        if (bra) ddla::DDLA_CHECK(ddla::ddlaSetDevice(bra->handle()));
        if (bra) bra->reset();
        if (ket) ket->reset();
        if (product) product->reset();
        bra.reset();
        ket.reset();
        product.reset();
        bra_key.reset();
#endif
    }
};

static void check_wfc_gemm_context(const ArrayDesc &desc_wfc, const ArrayDesc &desc_out,
                                   const BlacsCtxtHandler &blacs_h)
{
    if (!blacs_h.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("active BLACS context is not initialized");
    if (!desc_wfc.is_initialized() || !desc_out.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("WFC pgemm descriptors are not initialized");
    if (desc_wfc.ictxt() != blacs_h.ictxt || desc_out.ictxt() != blacs_h.ictxt)
        throw LIBRPA_RUNTIME_ERROR("WFC pgemm descriptors must use the active k-point BLACS context");
}

static WfcGemmWorkspace create_wfc_gemm_workspace(const ArrayDesc &desc_wfc,
                                                  const ArrayDesc &desc_out,
                                                  const BlacsCtxtHandler &blacs_h)
{
    check_wfc_gemm_context(desc_wfc, desc_out, blacs_h);

    WfcGemmWorkspace workspace;
    // Keep an equivalent mutable descriptor for DDLA metadata. The matrix data
    // itself stays in MeanField and is consumed directly.
    workspace.desc_wfc_compute = ArrayDesc(blacs_h);
    workspace.desc_wfc_compute.init(
        desc_wfc.m(), desc_wfc.n(), desc_wfc.mb(), desc_wfc.nb(),
        desc_wfc.irsrc(), desc_wfc.icsrc());
    workspace.desc_out_opt = ArrayDesc(blacs_h);
    workspace.desc_out_opt.init(desc_out.m(), desc_out.n(),
                                desc_wfc.mb(), desc_wfc.mb(),
                                desc_out.irsrc(), desc_out.icsrc());
    workspace.out_opt.resize(workspace.desc_out_opt.m_loc(),
                             workspace.desc_out_opt.n_loc(), MAJOR::COL);
    return workspace;
}

static void pgemm_wfc_scaled_wfc_h(const int n_aos, const int n_cols,
                                   const cplxdb *wfc_bra_ptr,
                                   const cplxdb *scaled_wfc_ket_ptr,
                                   const std::array<int, 3> &immutable_bra_key,
                                   const ArrayDesc &desc_wfc,
                                   WfcGemmWorkspace &workspace,
                                   Matz &out, const ArrayDesc &desc_out,
                                   const BlacsCtxtHandler &blacs_h)
{
    global::profiler.start(__FUNCTION__, LIBRPA_VERBOSE_DEBUG);
    check_wfc_gemm_context(desc_wfc, desc_out, blacs_h);
    if (n_aos != desc_wfc.m() || n_aos != desc_out.m() || n_aos != desc_out.n())
        throw LIBRPA_RUNTIME_ERROR("WFC pgemm matrix dimensions are inconsistent");
    if (n_cols < 0 || n_cols > desc_wfc.n())
        throw LIBRPA_RUNTIME_ERROR("WFC pgemm column count is inconsistent with descriptor");
    if (!workspace.desc_wfc_compute.is_initialized() || !workspace.desc_out_opt.is_initialized() ||
        workspace.desc_wfc_compute.ictxt() != blacs_h.ictxt ||
        workspace.desc_out_opt.ictxt() != blacs_h.ictxt)
        throw LIBRPA_RUNTIME_ERROR("WFC pgemm workspace is not initialized on the active k-point BLACS context");
    if (workspace.desc_wfc_compute.m() != desc_wfc.m() ||
        workspace.desc_wfc_compute.n() != desc_wfc.n() ||
        workspace.desc_out_opt.m() != desc_out.m() ||
        workspace.desc_out_opt.n() != desc_out.n() ||
        workspace.desc_wfc_compute.mb() != desc_wfc.mb() ||
        workspace.desc_wfc_compute.nb() != desc_wfc.nb() ||
        workspace.desc_wfc_compute.irsrc() != desc_wfc.irsrc() ||
        workspace.desc_wfc_compute.icsrc() != desc_wfc.icsrc())
        throw LIBRPA_RUNTIME_ERROR("WFC pgemm workspace layout differs from stored eigenvectors");

    std::vector<cplxdb> dummy(1, C_ZERO);
    const cplxdb *wfc_bra = wfc_bra_ptr == nullptr ? dummy.data() : wfc_bra_ptr;
    const cplxdb *scaled_wfc_ket =
        scaled_wfc_ket_ptr == nullptr ? dummy.data() : scaled_wfc_ket_ptr;
    cplxdb *out_opt = workspace.out_opt.ptr() == nullptr
                          ? dummy.data()
                          : workspace.out_opt.ptr();

#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
    auto &blacs_h_nc = const_cast<BlacsCtxtHandler &>(blacs_h);
    if (blacs_h_nc.ddla_handle == nullptr)
        blacs_h_nc.init_ddla_handle();
    workspace.desc_wfc_compute.set_ddla_handle(blacs_h_nc.ddla_handle);
    workspace.desc_out_opt.set_ddla_handle(blacs_h_nc.ddla_handle);

    auto handle = blacs_h_nc.ddla_handle;
    // LibRI GPU contractions can change the calling thread's current device.
    // Re-select the device owning this BLACS handle before using its stream.
    ddla::DDLA_CHECK(ddla::ddlaSetDevice(handle));
    const size_t size_ab = static_cast<size_t>(workspace.desc_wfc_compute.m_loc()) *
                           workspace.desc_wfc_compute.n_loc();
    const size_t size_c  = static_cast<size_t>(workspace.desc_out_opt.m_loc()) *
                           workspace.desc_out_opt.n_loc();
    const size_t alloc_size_ab = std::max<size_t>(size_ab, 1);
    const size_t alloc_size_c = std::max<size_t>(size_c, 1);
    if (workspace.bra && workspace.bra->handle() != handle)
        throw LIBRPA_RUNTIME_ERROR("WFC workspace belongs to a different DDLA handle");
    if (!workspace.bra)
    {
        workspace.bra.emplace(handle, alloc_size_ab);
        workspace.ket.emplace(handle, alloc_size_ab);
        workspace.product.emplace(handle, alloc_size_c);
    }
    auto *d_A = workspace.bra->data();
    auto *d_B = workspace.ket->data();
    auto *d_C = workspace.product->data();
    if (size_ab > 0)
    {
        // The owning operation reads a const MeanField throughout this stage.
        // The key is (spin, bra component, k), including immutable zero stand-ins;
        // a reusable raw pointer to a mutable scaled buffer is never a cache key.
        if (workspace.bra_key != immutable_bra_key)
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, d_A, wfc_bra, size_ab * sizeof(cplxdb)));
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, d_B, scaled_wfc_ket, size_ab * sizeof(cplxdb)));
    }
    workspace.bra_key = immutable_bra_key;
    ddla::pgemm(handle, 'N', 'C', n_aos, n_aos, n_cols, C_ONE,
                d_A, workspace.desc_wfc_compute.desc,
                d_B, workspace.desc_wfc_compute.desc,
                C_ZERO, d_C, workspace.desc_out_opt.desc);
    if (size_c > 0)
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, out_opt, d_C, size_c * sizeof(cplxdb)));
    ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle));
#else
    (void)immutable_bra_key;
    global::profiler.start("pgemm_entry_wait", LIBRPA_VERBOSE_DEBUG);
    blacs_h.barrier();
    global::profiler.stop("pgemm_entry_wait");
    global::profiler.start("pgemm", LIBRPA_VERBOSE_DEBUG);
    ScalapackConnector::pgemm_f('N', 'C', n_aos, n_aos, n_cols, C_ONE,
                                wfc_bra, 1, 1,
                                workspace.desc_wfc_compute.desc,
                                scaled_wfc_ket, 1, 1,
                                workspace.desc_wfc_compute.desc,
                                C_ZERO, out_opt, 1, 1,
                                workspace.desc_out_opt.desc);
    global::profiler.stop("pgemm");
    global::profiler.start("pgemm_exit_wait", LIBRPA_VERBOSE_DEBUG);
    blacs_h.barrier();
    global::profiler.stop("pgemm_exit_wait");
#endif
    global::profiler.start("pgemr2d", LIBRPA_VERBOSE_DEBUG);
    ScalapackConnector::pgemr2d_f(n_aos, n_aos,
                                  out_opt, 1, 1,
                                  workspace.desc_out_opt.desc,
                                  out.ptr() == nullptr ? dummy.data() : out.ptr(),
                                  1, 1, desc_out.desc,
                                  blacs_h.ictxt);
    global::profiler.stop("pgemr2d");
    global::profiler.start("pgemr2d_exit_wait", LIBRPA_VERBOSE_DEBUG);
    blacs_h.barrier();
    global::profiler.stop("pgemr2d_exit_wait");
    global::profiler.stop(__FUNCTION__);
}

// A k-point communicator of size one can still own only a BLACS slice
// of each matrix. Transform that slice without gathering full AO matrices.
static std::optional<std::array<int, 3>> local_mesh(
    const MpiCommHandler &comm, const std::vector<Vector3_Order<double>> &ks,
    const std::vector<Vector3_Order<int>> &rs, int nk)
{
    if (comm.nprocs != 1 || nk <= 1 || ks.size() != rs.size() ||
        ks.size() != static_cast<std::size_t>(nk) ||
        std::set<Vector3_Order<int>>(rs.begin(), rs.end()).size() != rs.size())
        return std::nullopt;
    return SpatialFFT::mesh_period(ks);
}

// The rank-local contribution to one owner's R blocks is a rectangular
// sum. Zero filling costs a full FFT for each owner. On 8^3 the 128x128
// sum beat GEMM at 1, 4 and 7 threads, whereas 64x64 did not consistently.
static void project_k_slice(const std::vector<Vector3_Order<double>> &ks,
                            const std::vector<int> &iks, const int *coordinates, int nr,
                            const Matz &kmat, Matz &rmat, double sign, MAJOR layout,
                            const std::vector<Vector3_Order<double>> *members = nullptr)
{
    const int nk = static_cast<int>(members ? members->size() : iks.size());
    const auto coordinate = [&](int i) -> const Vector3_Order<double>& {
        return members ? (*members)[i] : ks[iks[i]];
    };
    const bool interleaved = layout == MAJOR::ROW;
    const int elements = interleaved ? kmat.nc() : kmat.nr();
    if (!elements || !nk)
    {
        rmat = C_ZERO;
        return;
    }
    const std::size_t pairs = static_cast<std::size_t>(nk) * nr;
    if (pairs >= 32 * ks.size())
    {
        if (const std::optional<std::array<int, 3>> period = SpatialFFT::mesh_period(ks))
        {
            std::vector<Vector3_Order<double>> local;
            std::vector<Vector3_Order<int>> cells;
            for (int ik = 0; ik < nk; ++ik) local.push_back(coordinate(ik));
            for (int i = 0; i < nr; ++i)
                cells.emplace_back(coordinates[3*i], coordinates[3*i+1], coordinates[3*i+2]);
            SpatialFFT fft(SpatialFFT::Kind::q_to_r, *period, Matrix3::IDENTITY, local);
            const double scale = sign * ks.size();
            const std::string fft_timer = interleaved
                ? "project_k_slice_fft_interleaved"
                : "project_k_slice_fft_contiguous";
            global::profiler.start(fft_timer);
            if (interleaved)
                fft.q_to_r_interleaved(cells, kmat.ptr(), rmat.ptr(), elements, scale);
            else
            {
                std::vector<SpatialFFT::QSource> src;
                std::vector<cplxdb *> dst;
                for (std::size_t i = 0; i < local.size(); ++i)
                    src.push_back({kmat.ptr() + i * elements, false});
                for (std::size_t i = 0; i < cells.size(); ++i)
                    dst.push_back(rmat.ptr() + i * elements);
                fft.q_to_r(cells, src, dst, elements, scale);
            }
            global::profiler.stop(fft_timer);
            return;
        }
    }

    Matz phases(nk, nr, layout);
#pragma omp parallel for schedule(static) if (pairs > 4096)
    for (int ir = 0; ir < nr; ++ir)
    {
        const auto *r = coordinates + 3 * ir;
        for (int ik = 0; ik < nk; ++ik)
        {
            const auto &k = coordinate(ik);
            // Remove whole turns before multiplying by 2 pi. Large R
            // otherwise loses cancellation on fine uniform meshes.
            const auto turns = k.x * r[0] + k.y * r[1] + k.z * r[2];
            const auto angle = -(turns - std::round(turns)) * TWO_PI;
            phases(ik, ir) = sign * cplxdb{std::cos(angle), std::sin(angle)};
        }
    }
    if (interleaved)
        LapackConnector::gemm_f('N', 'N', nr, elements, nk, C_ONE, phases.ptr(), nr,
                                kmat.ptr(), nk, C_ZERO, rmat.ptr(), nr);
    else
        LapackConnector::gemm_f('N', 'N', elements, nr, nk, C_ONE, kmat.ptr(), elements,
                                phases.ptr(), nk, C_ZERO, rmat.ptr(), elements);
}

std::map<Vector3_Order<int>, ComplexMatrix> get_dmat_cplx_Rs_kpara(
    int ispin, int ispinor_bra, int ispinor_ket, const MeanField &mf, const std::vector<Vector3_Order<double>>& kfrac_list,
    const std::vector<Vector3_Order<int>>& Rs, const MpiCommHandler &comm_h)
{
    global::profiler.start(__FUNCTION__);
    std::map<Vector3_Order<int>, ComplexMatrix> dmat_local;

    // Collect Rs requested by each process
    std::vector<int> n_Rs_all, Rs_all;
    int nR_max;
    collect_Rs(Rs, n_Rs_all, Rs_all, nR_max, comm_h);
    // global::ofs_myid << "get_dmat_cplx_Rs_kpara nRs_all " << n_Rs_all << std::endl;

    const int n_aos = mf.get_n_aos();
    const size_t size = n_aos * n_aos;

    const auto iks_local = mf.get_iks_local();
    // global::ofs_myid << "iks_local " << iks_local << std::endl;
    const int nk_local = iks_local.size();
    // Check if there is duplicate k-point data
    int nk_local_sum;
    MPI_Allreduce(&nk_local, &nk_local_sum, 1, MPI_INT, MPI_SUM, comm_h.comm);
    if (nk_local_sum > mf.get_n_kpoints())
        throw LIBRPA_RUNTIME_ERROR("found duplicated k-point eigenvectors data");
    else if (nk_local_sum < mf.get_n_kpoints())
        throw LIBRPA_RUNTIME_ERROR("missing k-point eigenvectors data");

    if (local_mesh(comm_h, kfrac_list, Rs, nk_local))
    {
        std::map<Vector3_Order<int>, ComplexMatrix> result =
            mf.get_dmat_cplx_Rs(ispin, ispinor_bra, ispinor_ket, kfrac_list, Rs);
        global::profiler.stop(__FUNCTION__);
        return result;
    }

    Matz kmat(size, nk_local, MAJOR::COL);
    Matz rmat(size, nR_max, MAJOR::COL);

    // NOTE: Support dimension (number of basis) up to 46300 (Gamma-only) or 1930 (k 8x8x8) due to range of int of axpy.
    //       Need division into batches for larger system, particularly for memory consideration
    for (int ik_local = 0; ik_local < nk_local; ik_local++)
    {
        const auto dmat_k = mf.get_dmat_cplx(ispin, ispinor_bra, ispinor_ket, iks_local[ik_local]);
        memcpy(kmat.ptr() + size * ik_local, dmat_k.c, size * sizeof(Matz::type));
    }

    for (int pid = 0; pid < comm_h.nprocs; pid++)
    {
        const auto nR_this = n_Rs_all[pid];
        // NOTE: MPI_Reduce requires all processes use the same sendcount, but rmat is simply zero where nk_local == 0.
        const size_t count = size * nR_this;
        // global::ofs_myid << "get_dmat_cplx_Rs_kpara pid " << pid << " nR_this " << nR_this << " count " << count << " matsize " << rmat.size() << std::endl;

        if (nR_this < 1) continue;
        project_k_slice(kfrac_list, iks_local, Rs_all.data() + pid * nR_max * 3,
                        nR_this, kmat, rmat, 1., MAJOR::COL);
        if (comm_h.myid == pid)
        {
            MPI_Reduce(MPI_IN_PLACE, rmat.ptr(), count, mpi_datatype<Matz::type>::value, MPI_SUM, pid, comm_h.comm);
            for (int iR = 0; iR < nR_this; iR++)
            {
                const int index = pid * nR_max * 3 + iR * 3;
                ComplexMatrix m(n_aos, n_aos);
                memcpy(m.c, rmat.ptr() + size * iR, size * sizeof(Matz::type));
                Vector3_Order<int> R{Rs_all[index], Rs_all[index+1], Rs_all[index+2]};
                // global::ofs_myid << "iR " << iR << " R " << R << std::endl;
                dmat_local.emplace(R, std::move(m));
            }
        }
        else
        {
            MPI_Reduce(rmat.ptr(), rmat.ptr(), count, mpi_datatype<cplxdb>::value, MPI_SUM, pid, comm_h.comm);
        }
        comm_h.barrier(); // May try out non-blocking later
    }

    global::profiler.stop(__FUNCTION__);
    return dmat_local;
}

std::map<Vector3_Order<int>, ComplexMatrix> get_dmat_cplx_Rs_kpara(
    int ispin, const MeanField &mf, const std::vector<Vector3_Order<double>>& kfrac_list,
    const std::vector<Vector3_Order<int>>& Rs, const MpiCommHandler &comm_h)
{
    return get_dmat_cplx_Rs_kpara(ispin, 0, 0, mf, kfrac_list, Rs, comm_h);
}

std::map<double, std::map<Vector3_Order<int>, ComplexMatrix>> get_gf_cplx_imagtimes_Rs_kpara(
    int ispin, int ispinor_bra, int ispinor_ket, const MeanField &mf, const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs, const MpiCommHandler &comm_h, const std::vector<bool> &band_mask)
{
    std::map<double, std::map<Vector3_Order<int>, ComplexMatrix>> gf;

    // Collect Rs requested by each process
    std::vector<int> n_Rs_all, Rs_all;
    int nR_max;
    collect_Rs(Rs, n_Rs_all, Rs_all, nR_max, comm_h);
    // global::ofs_myid << "get_gf_cplx_imagtimes_Rs_kpara nRs_all " << n_Rs_all << std::endl;

    const int n_aos = mf.get_n_aos();
    const size_t size = n_aos * n_aos;
    const bool use_tetrahedron_transform = tetrahedron_source_g_requested();
    std::map<Vector3_Order<int>, std::vector<std::complex<double>>> tetra_weights;
    if (use_tetrahedron_transform)
        for (const auto& R : Rs)
            tetra_weights.emplace(R, build_tetrahedron_fourier_weights(kfrac_list, R));

    const auto iks_local = mf.get_iks_local();
    // global::ofs_myid << "iks_local " << iks_local << std::endl;
    // Check if there is duplicate k-point data
    const int nk_local = iks_local.size();
    int nk_local_sum;
    MPI_Allreduce(&nk_local, &nk_local_sum, 1, MPI_INT, MPI_SUM, comm_h.comm);
    if (nk_local_sum > mf.get_n_kpoints())
        throw LIBRPA_RUNTIME_ERROR("found duplicated k-point eigenvectors data");
    else if (nk_local_sum < mf.get_n_kpoints())
        throw LIBRPA_RUNTIME_ERROR("missing k-point eigenvectors data");

    if (!use_tetrahedron_transform && local_mesh(comm_h, kfrac_list, Rs, nk_local))
        return mf.get_gf_cplx_imagtimes_Rs(ispin, ispinor_bra, ispinor_ket, kfrac_list,
                                           imagtimes, Rs, band_mask);

    Matz kmat(size, nk_local, MAJOR::COL);
    Matz rmat(size, nR_max, MAJOR::COL);

    for (auto tau: imagtimes)
    {
        std::map<Vector3_Order<int>, ComplexMatrix> gf_tau;
        // TODO: this part is the same as denstiy matrix calculation, so it may be extracted to a common function
        for (int ik_local = 0; ik_local < nk_local; ik_local++)
        {
            const auto dmat_k = mf.get_gf_cplx_imagtime(ispin, ispinor_bra, ispinor_ket, iks_local[ik_local], tau, band_mask);
            memcpy(kmat.ptr() + size * ik_local, dmat_k.c, size * sizeof(Matz::type));
        }

        for (int pid = 0; pid < comm_h.nprocs; pid++)
        {
            const auto nR_this = n_Rs_all[pid];
            // NOTE: MPI_Reduce requires all processes use the same sendcount, but rmat is simply zero where nk_local == 0.
            const size_t count = size * nR_this;
            // global::ofs_myid << "get_dmat_cplx_Rs_kpara pid " << pid << " nR_this " << nR_this << " count " << count << " matsize " << rmat.size() << std::endl;

            if (nR_this < 1) continue;
            if (!use_tetrahedron_transform)
            {
                project_k_slice(kfrac_list, iks_local, Rs_all.data() + pid * nR_max * 3,
                                nR_this, kmat, rmat, 1., MAJOR::COL);
            }
            else
            {
                Matz transmat(nk_local, nR_this, MAJOR::COL);
                #pragma omp parallel for collapse(2) schedule(dynamic)
                for (int iR = 0; iR < nR_this; iR++)
                {
                    for (int ik = 0; ik < nk_local; ik++)
                    {
                        const auto R_this = Rs_all.data() + pid * nR_max * 3 + iR * 3;
                        const Vector3_Order<int> R{R_this[0], R_this[1], R_this[2]};
                        transmat(ik, iR) =
                            tetra_weights.at(R).at(iks_local[ik]) *
                            static_cast<double>(mf.get_n_kpoints());
                    }
                }
                rmat = 0.0;
                if (nk_local > 0)
                {
                    LapackConnector::gemm_f('N', 'N', size, nR_this, nk_local, 1.0,
                                            kmat.ptr(), size, transmat.ptr(), nk_local, 0.0, rmat.ptr(), size);
                }
            }
            // global::ofs_myid << rmat << std::endl;
            if (comm_h.myid == pid)
            {
                MPI_Reduce(MPI_IN_PLACE, rmat.ptr(), count, mpi_datatype<cplxdb>::value, MPI_SUM, pid, comm_h.comm);
                for (int iR = 0; iR < nR_this; iR++)
                {
                    const auto R_this = Rs_all.data() + pid * nR_max * 3 + iR * 3;
                    ComplexMatrix m(n_aos, n_aos);
                    memcpy(m.c, rmat.ptr() + size * iR, size * sizeof(cplxdb));
                    Vector3_Order<int> R{R_this[0], R_this[1], R_this[2]};
                    gf_tau.emplace(R, std::move(m));
                }
            }
            else
            {
                MPI_Reduce(rmat.ptr(), rmat.ptr(), count, mpi_datatype<cplxdb>::value, MPI_SUM, pid, comm_h.comm);
            }
            comm_h.barrier(); // May try out non-blocking later
        }
        gf.emplace(tau, std::move(gf_tau));
    }

    return gf;
}

std::map<double, std::map<Vector3_Order<int>, ComplexMatrix>> get_gf_cplx_imagtimes_Rs_kpara(
    int ispin, const MeanField &mf, const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs, const MpiCommHandler &comm_h, const std::vector<bool> &band_mask)
{
    return get_gf_cplx_imagtimes_Rs_kpara(ispin, 0, 0, mf, kfrac_list, imagtimes, Rs, comm_h, band_mask);
}

static void transform_blacs_slice(SpatialFFT &fft, const std::vector<int> &iks,
                                  const std::vector<Vector3_Order<int>> &rs,
                                  std::map<Vector3_Order<int>, Matz> &blocks,
                                  std::size_t elements, double sign)
{
    if (!elements) return;
    std::vector<SpatialFFT::QSource> src(iks.size());
    std::vector<cplxdb *> dst;
    for (std::size_t i = 0; i < rs.size(); ++i)
    {
        cplxdb *data = blocks.at(rs[i]).ptr();
        src.at(iks[i]) = {data, false};
        dst.push_back(data);
    }
    // Occupation weights already include 1/Nk.
    fft.q_to_r(rs, src, dst, elements, sign * iks.size());
}

std::map<Vector3_Order<int>, Matz> get_dmat_cplx_Rs_kblacs_para(
    int ispin, int ispinor_bra, int ispinor_ket, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm)
{
    global::profiler.start(__FUNCTION__);

    if (!kblacs_ctxt.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("KPointBlacsParallelContext is not initialized");

    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    const int n_kpoints = mf.get_n_kpoints();
    if (static_cast<int>(kfrac_list.size()) != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point fractional coordinate list has inconsistent size");
    if (kblacs_ctxt.n_kpoints() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent number of k-points");
    if (!desc_wfc.is_initialized() || !desc_dm.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("BLACS array descriptors are not initialized");
    if (desc_wfc.m() != n_aos || desc_wfc.n() != n_states)
        throw LIBRPA_RUNTIME_ERROR("wave-function descriptor must be n_aos x n_states");
    if (desc_dm.m() != n_aos || desc_dm.n() != n_aos)
        throw LIBRPA_RUNTIME_ERROR("density-matrix descriptor must be n_aos x n_aos");
    if (desc_wfc.ictxt() != desc_dm.ictxt())
        throw LIBRPA_RUNTIME_ERROR("wave-function and density-matrix descriptors must use the same BLACS context");

    std::vector<int> n_Rs_all, Rs_all;
    int nR_max;
    collect_Rs(Rs, n_Rs_all, Rs_all, nR_max, kblacs_ctxt.comm_kpoint_h);

    std::map<Vector3_Order<int>, Matz> dmat_Rs;
    for (const auto &R: Rs)
    {
        dmat_Rs.emplace(R, Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL));
    }
    if (nR_max == 0)
    {
        global::profiler.stop(__FUNCTION__);
        return dmat_Rs;
    }

    const size_t wfc_size_loc = static_cast<size_t>(desc_wfc.m_loc()) * desc_wfc.n_loc();
    const size_t dm_size_loc = static_cast<size_t>(desc_dm.m_loc()) * desc_dm.n_loc();
    if (dm_size_loc > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw LIBRPA_RUNTIME_ERROR("local density-matrix block is too large for MPI collectives");
    const int n_elem = static_cast<int>(dm_size_loc);

    std::vector<cplxdb> dummy(1, C_ZERO);
    Matz scaled_wfc_ket(desc_wfc.m_loc(), desc_wfc.n_loc(), MAJOR::COL);
    Matz dmat_k(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
    auto wfc_gemm_workspace = create_wfc_gemm_workspace(desc_wfc, desc_dm,
                                                        kblacs_ctxt.blacs_h);
    const auto &iks_local = kblacs_ctxt.kpoints_local();
    const int nk_local = iks_local.size();
    int nk_sum = 0;
    MPI_Allreduce(&nk_local, &nk_sum, 1, mpi_datatype<int>::value, MPI_SUM,
                  kblacs_ctxt.comm_kpoint_h.comm);
    if (nk_sum != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent k-point distribution");
    const std::optional<std::array<int, 3>> period =
        local_mesh(kblacs_ctxt.comm_kpoint_h, kfrac_list, Rs, nk_local);
    std::optional<SpatialFFT> fft;
    if (period) fft.emplace(SpatialFFT::Kind::q_to_r, *period, Matrix3::IDENTITY, kfrac_list);
    Matz kmat;
    if (!fft) kmat.resize(nk_local, n_elem, MAJOR::COL);

    const double occ_thres = 1e-4 / n_kpoints;
    const double scale_spin = 0.5 * mf.get_n_spins() * mf.get_n_spinor();
    for (int ik_local = 0; ik_local != nk_local; ++ik_local)
    {
        const int ik = iks_local[ik_local];
        const auto *wfc_bra = mf.find_wfc(ispin, ispinor_bra, ik);
        const auto *wfc_ket = mf.find_wfc(ispin, ispinor_ket, ik);
        if ((wfc_bra == nullptr || wfc_ket == nullptr) && wfc_size_loc > 0)
            throw LIBRPA_RUNTIME_ERROR("missing local wave-function block for k-point " +
                                      std::to_string(ik));
        if (wfc_size_loc > 0 && wfc_bra != nullptr &&
            static_cast<size_t>(wfc_bra->size) != wfc_size_loc)
            throw LIBRPA_RUNTIME_ERROR("wave-function bra block size is inconsistent with descriptor");
        if (wfc_size_loc > 0 && wfc_ket != nullptr &&
            static_cast<size_t>(wfc_ket->size) != wfc_size_loc)
            throw LIBRPA_RUNTIME_ERROR("wave-function ket block size is inconsistent with descriptor");

        int nocc = 0;
        std::vector<double> weights;
        weights.reserve(n_states);
        for (; nocc != n_states; ++nocc)
        {
            const double weight = mf.get_weight()[ispin](ik, nocc) * scale_spin;
            if (weight < occ_thres) break;
            weights.push_back(weight);
        }

        scaled_wfc_ket = C_ZERO;
        if (wfc_ket != nullptr && wfc_size_loc > 0)
            std::memcpy(scaled_wfc_ket.ptr(), wfc_ket->c, wfc_size_loc * sizeof(cplxdb));
        const int wfc_m_loc = desc_wfc.m_loc();
        std::vector<char> scale_wfc_col(desc_wfc.n_loc(), false);
        std::vector<double> wfc_col_scale(desc_wfc.n_loc(), 1.0);
        for (int jloc = 0; jloc != desc_wfc.n_loc(); ++jloc)
        {
            const int jglob = desc_wfc.indx_l2g_c(jloc);
            if (jglob < 0 || jglob >= nocc) continue;
            scale_wfc_col[jloc] = true;
            wfc_col_scale[jloc] = weights[jglob];
        }
#pragma omp parallel for schedule(static) if (wfc_size_loc > 4096)
        for (size_t i = 0; i < wfc_size_loc; ++i)
        {
            const int jloc = static_cast<int>(i / wfc_m_loc);
            if (scale_wfc_col[jloc])
                scaled_wfc_ket.ptr()[i] *= wfc_col_scale[jloc];
        }

        dmat_k = C_ZERO;
        if (nocc > 0)
        {
            const cplxdb *wfc_bra_ptr = wfc_bra == nullptr ? dummy.data() : wfc_bra->c;
            pgemm_wfc_scaled_wfc_h(n_aos, nocc, wfc_bra_ptr, scaled_wfc_ket.ptr(),
                                   {ispin, ispinor_bra, ik}, desc_wfc, wfc_gemm_workspace,
                                   dmat_k, desc_dm,
                                   kblacs_ctxt.blacs_h);
        }
        if (fft)
        {
            if (n_elem) std::copy_n(dmat_k.ptr(), n_elem, dmat_Rs.at(Rs[ik_local]).ptr());
        }
        else
        {
#pragma omp parallel for schedule(static) if (n_elem > 4096)
            for (int i = 0; i != n_elem; ++i)
                kmat.ptr()[ik_local + static_cast<size_t>(i) * nk_local] = dmat_k.ptr()[i];
        }
    }

    wfc_gemm_workspace.release_device_buffers();
    if (fft)
    {
        transform_blacs_slice(*fft, iks_local, Rs, dmat_Rs, n_elem, 1.);
        global::profiler.stop(__FUNCTION__);
        return dmat_Rs;
    }
    for (int pid = 0; pid != kblacs_ctxt.comm_kpoint_h.nprocs; ++pid)
    {
        const int nR_this = n_Rs_all[pid];
        if (nR_this < 1) continue;

        Matz rmat(nR_this, n_elem, MAJOR::COL);
        project_k_slice(kfrac_list, iks_local, Rs_all.data() + pid * nR_max * 3,
                        nR_this, kmat, rmat, 1., MAJOR::ROW);
        const size_t count = static_cast<size_t>(nR_this) * n_elem;
        if (count > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw LIBRPA_RUNTIME_ERROR("local density-matrix Fourier block is too large for MPI collectives");
        const int count_int = static_cast<int>(count);
        if (kblacs_ctxt.comm_kpoint_h.myid == pid)
        {
            kblacs_ctxt.comm_kpoint_h.reduce(MPI_IN_PLACE, rmat.ptr(), count_int, pid, MPI_SUM);
            for (int iR = 0; iR != nR_this; ++iR)
            {
                const int index = pid * nR_max * 3 + iR * 3;
                Vector3_Order<int> R{Rs_all[index], Rs_all[index + 1], Rs_all[index + 2]};
                auto &m = dmat_Rs[R];
                m.resize(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
                const auto *rmat_iR = rmat.ptr() + iR;
#pragma omp parallel for schedule(static) if (n_elem > 4096)
                for (int i = 0; i != n_elem; ++i)
                {
                    m.ptr()[i] = rmat_iR[static_cast<size_t>(i) * nR_this];
                }
            }
        }
        else
        {
            kblacs_ctxt.comm_kpoint_h.reduce(MPI_IN_PLACE, rmat.ptr(), count_int, pid, MPI_SUM);
        }
    }

    global::profiler.stop(__FUNCTION__);
    return dmat_Rs;
}

std::map<Vector3_Order<int>, Matz> get_dmat_cplx_Rs_kblacs_para(
    int ispin, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm)
{
    return get_dmat_cplx_Rs_kblacs_para(ispin, 0, 0, mf, kfrac_list, Rs, kblacs_ctxt, desc_wfc, desc_dm);
}

// A k group owns representative wavefunctions. Compute their images once
// for all R owners, then reduce the same ordered atom-pair buffers as the
// direct path. No rank ever gathers another group's wavefunctions.
class StarFourierBatch
{
    using R = Vector3_Order<int>;
    using K = Vector3_Order<double>;
    std::optional<std::array<int, 3>> mesh_;
    std::vector<K> local_k_;
    std::vector<R> cells_;
    std::vector<std::size_t> slots_;
    std::vector<cplxdb> data_;
    std::size_t elements_;
    bool ready_ = false;
    bool prepared_ = true;
    bool fft_failed_ = false;

public:
    StarFourierBatch(const SymmetryContext &ctx, const std::vector<int> &counts,
                     const std::vector<int> &rs, int stride, int nao, std::size_t elements)
        : elements_(elements)
    {
        // A rank-local allocation failure here must not become a rank-local
        // throw: the caller agrees on the status across comm_global_h and
        // selects one common path before anybody enters its local k loop.
        try
        {
            prepare(ctx, counts, rs, stride, nao);
        }
        catch (...)
        {
            prepared_ = false;
            disable();
        }
    }

    //! False only when preparation threw (normally bad_alloc on this rank).
    bool prepared() const { return prepared_; }
    //! Set when the local transform threw; agreed at a common stage before reduce.
    bool fft_failed() const { return fft_failed_; }
    bool enabled() const { return mesh_.has_value(); }
    bool ready() const { return ready_; }
    //! Common fallback: drop the FFT workspace and use direct phase sums.
    void disable()
    {
        mesh_.reset();
        std::vector<K>().swap(local_k_);
        std::vector<R>().swap(cells_);
        std::vector<std::size_t>().swap(slots_);
        std::vector<cplxdb>().swap(data_);
        ready_ = false;
        fft_failed_ = false;
    }
    void append(const K &k, const symmetry_atom_block_matrix_map_t &blocks,
                const std::map<atpair_t, std::size_t> &offsets, double scale)
    {
        const auto base = local_k_.size() * elements_;
        if (base + elements_ > data_.size())
            throw LIBRPA_RUNTIME_ERROR("Too many local k-star images for the Fourier mesh");
        local_k_.push_back(k);
        for (const auto &[i, row] : blocks)
            for (const auto &[j, block] : row)
            {
                const auto it = offsets.find({i, j});
                if (it == offsets.end()) continue;
                for (int a = 0; a < block.size; ++a)
                    data_[base + it->second + a] = scale * block.c[a];
            }
    }

    void copy_to(std::size_t start, int count, std::vector<cplxdb> &dest)
    {
        // The transform runs on the first call, after every rank appended its
        // local k-star images. Its scratch allocation is rank-local, so a
        // failure must not escape here: the caller agrees on it at a common
        // stage before the Fourier-result reduction and, if needed, all ranks
        // recompute the same buffers with the direct phase sum.
        if (!ready_ && elements_ && !local_k_.empty() && !fft_failed_)
        {
            try
            {
                SpatialFFT fft(SpatialFFT::Kind::q_to_r, *mesh_, Matrix3::IDENTITY, local_k_);
                std::vector<SpatialFFT::QSource> src;
                std::vector<cplxdb *> dst;
                src.reserve(local_k_.size());
                dst.reserve(cells_.size());
                for (std::size_t i = 0; i < local_k_.size(); ++i)
                    src.push_back({data_.data() + i * elements_, false});
                for (std::size_t i = 0; i < cells_.size(); ++i)
                    dst.push_back(data_.data() + i * elements_);
                // The occupations include the k weight and append divided it
                // among the images. Cancel the inverse FFT normalization once.
                fft.q_to_r(cells_, src, dst, elements_,
                           static_cast<double>((*mesh_)[0]) * (*mesh_)[1] * (*mesh_)[2]);
                global::lib_printf_root(
                    "Mean-field k-star FFT: local_members=%zu cells=%zu elements=%zu\n",
                    local_k_.size(), cells_.size(), elements_);
            }
            catch (...)
            {
                fft_failed_ = true;
            }
        }
        ready_ = true;
        if (!elements_ || fft_failed_) return;
        for (int i = 0; i < count; ++i)
            std::copy_n(data_.data() + slots_[start + i] * elements_, elements_,
                        dest.data() + i * elements_);
    }

private:
    void prepare(const SymmetryContext &ctx, const std::vector<int> &counts,
                 const std::vector<int> &rs, int stride, int nao)
    {
        // Use global dimensions so empty BLACS owners make the same choice.
        constexpr std::size_t limit = (192u << 20) / sizeof(cplxdb);
        const auto n = ctx.count_kstar_members();
        if (nao <= 0 || n <= 1 || n > limit / nao / nao) return;
        std::vector<K> full;
        for (const auto &star : ctx.kstars)
            for (const auto &member : star.members) full.push_back(member.k_bz);
        auto mesh = SpatialFFT::mesh_period(full);
        if (!mesh) return;

        std::map<R, std::size_t> index;
        slots_.resize(rs.size() / 3);
        for (std::size_t p = 0; p < counts.size(); ++p)
            for (int i = 0; i < counts[p]; ++i)
            {
                const auto j = p * stride + i;
                const R r{rs[3*j], rs[3*j+1], rs[3*j+2]};
                auto slot = index.emplace(r, cells_.size());
                if (slot.second) cells_.push_back(r);
                slots_[j] = slot.first->second;
            }
        if (cells_.size() > n || cells_.size() <= 1) return;
        mesh_ = mesh;
        data_.resize(n * elements_);
        // Reserve during protected preparation: append() runs inside the
        // unequal-length local k loops and must never allocate on a subset of
        // ranks after the common agreement has selected a path.
        local_k_.reserve(n);
    }
};

//! Collective participation for the reduced-star Fourier workspace. Agree on
//! preparation and on local transform failures over comm_global_h before any
//! rank enters its local k loop or a Fourier-result reduction; if any rank
//! failed, all ranks take the direct phase-sum fallback so no k-point group
//! can be left waiting in a reduction. Returns true when a common fallback
//! was selected (the caller may then need to recompute its ordered buffers).
static bool agree_star_fourier_batch(StarFourierBatch &batch,
                                     const MpiCommHandler &comm_global_h)
{
    // Keep preparation and transform statuses separate: the latter is only
    // known after all ranks left their local k loops, and it is the failure
    // that must be propagated before the Fourier-result reduction.
    int status[2] = {batch.prepared() ? 1 : 0, batch.fft_failed() ? 0 : 1};
    MPI_Allreduce(MPI_IN_PLACE, status, 2, MPI_INT, MPI_MIN, comm_global_h.comm);
    if (status[0] && !status[1])
        global::lib_printf_root(
            "Mean-field k-star FFT transform failed after preparation; selecting a common direct fallback\n");
    if (!status[0] || !status[1])
    {
        batch.disable();
        return true;
    }
    return false;
}

std::map<Vector3_Order<int>, Matz> get_symmetry_restored_dmat_cplx_Rs_kblacs_para(
    int ispin, int ispinor_bra, int ispinor_ket, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm,
    const SymmetryContext &symmetry_context, const PeriodicBoundaryData &pbc,
    const AtomicBasis &atbasis_wfc)
{
    if (!kblacs_ctxt.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("KPointBlacsParallelContext is not initialized");

    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    const int n_kpoints = mf.get_n_kpoints();
    if (static_cast<int>(kfrac_list.size()) != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point fractional coordinate list has inconsistent size");
    if (kblacs_ctxt.n_kpoints() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent number of k-points");
    if (!desc_wfc.is_initialized() || !desc_dm.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("BLACS array descriptors are not initialized");
    if (desc_wfc.m() != n_aos || desc_wfc.n() != n_states)
        throw LIBRPA_RUNTIME_ERROR("wave-function descriptor must be n_aos x n_states");
    if (desc_dm.m() != n_aos || desc_dm.n() != n_aos)
        throw LIBRPA_RUNTIME_ERROR("density-matrix descriptor must be n_aos x n_aos");
    if (desc_wfc.ictxt() != desc_dm.ictxt())
        throw LIBRPA_RUNTIME_ERROR("wave-function and density-matrix descriptors must use the same BLACS context");

    const auto atom_nw = atbasis_wfc.get_atom_nb_map();
    const auto wfc_layouts = atbasis_wfc.has_l_shells()
        ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
        : std::vector<SpeciesBasisLayout>{};
    if (!can_restore_symmetry_kstar_meanfield(
            symmetry_context, wfc_layouts, mf, kfrac_list, atom_nw))
    {
        auto direct = get_dmat_cplx_Rs_kblacs_para(
            ispin, ispinor_bra, ispinor_ket, mf, kfrac_list, Rs,
            kblacs_ctxt, desc_wfc, desc_dm);
        return direct;
    }

    std::vector<int> n_Rs_all, Rs_all;
    int nR_max;
    collect_Rs(Rs, n_Rs_all, Rs_all, nR_max, kblacs_ctxt.comm_kpoint_h);

    std::map<Vector3_Order<int>, Matz> dmat_Rs;
    for (const auto &R : Rs)
    {
        dmat_Rs.emplace(R, Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL));
    }
    if (nR_max == 0)
    {
        return dmat_Rs;
    }

    const auto target_pair_distribution =
        get_balanced_ap_distribution_for_consec_descriptor(
            atbasis_wfc, atbasis_wfc, desc_dm, true);
    IndexScheduler target_sched;
    target_sched.init(target_pair_distribution, atbasis_wfc, atbasis_wfc, desc_dm, false);

    std::set<atpair_t> target_pairs_local_set(target_sched.atpairs.cbegin(),
                                              target_sched.atpairs.cend());
    std::map<atpair_t, std::size_t> target_pair_offsets;
    std::size_t block_size_total = 0;
    for (const auto &pair : target_sched.atpairs)
    {
        target_pair_offsets[pair] = block_size_total;
        block_size_total += atbasis_wfc.get_atom_nb(pair.first)
                          * atbasis_wfc.get_atom_nb(pair.second);
    }

    const size_t wfc_size_loc = static_cast<size_t>(desc_wfc.m_loc()) * desc_wfc.n_loc();
    const size_t dm_size_loc = static_cast<size_t>(desc_dm.m_loc()) * desc_dm.n_loc();
    if (dm_size_loc > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw LIBRPA_RUNTIME_ERROR("local density-matrix block is too large for MPI collectives");

    std::vector<cplxdb> dummy(1, C_ZERO);
    Matz scaled_wfc_ket(desc_wfc.m_loc(), desc_wfc.n_loc(), MAJOR::COL);
    Matz dmat_k(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
    auto wfc_gemm_workspace = create_wfc_gemm_workspace(desc_wfc, desc_dm,
                                                        kblacs_ctxt.blacs_h);
    const auto &iks_local = kblacs_ctxt.kpoints_local();
    const int nk_local = iks_local.size();
    int nk_sum = 0;
    MPI_Allreduce(&nk_local, &nk_sum, 1, mpi_datatype<int>::value, MPI_SUM,
                  kblacs_ctxt.comm_kpoint_h.comm);
    if (nk_sum != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent k-point distribution");

    const double occ_thres = 1e-4 / n_kpoints;
    const double scale_spin = 0.5 * mf.get_n_spins() * mf.get_n_spinor();
    const auto member_kfrac_targets =
        build_symmetry_kstar_member_kfrac_targets(symmetry_context, pbc);

    StarFourierBatch batch(symmetry_context, n_Rs_all, Rs_all, nR_max, n_aos, block_size_total);
    agree_star_fourier_batch(batch, kblacs_ctxt.comm_global_h);
    for (int pid = 0; pid != kblacs_ctxt.comm_kpoint_h.nprocs; ++pid)
    {
        const int nR_this = n_Rs_all[pid];
        if (nR_this < 1) continue;

        const std::size_t count =
            static_cast<std::size_t>(nR_this) * block_size_total;
        if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            throw LIBRPA_RUNTIME_ERROR(
                "local symmetry-restored density-matrix block is too large for MPI collectives");
        }
        std::vector<cplxdb> buffer(count, C_ZERO);

        // The same local traversal either fills the Fourier batch or, after an
        // agreed common fallback, recomputes the direct phase sums. Keeping it
        // callable twice avoids any rank-local recovery inside the k loops.
        const auto accumulate = [&]()
        {
        for (int ik_local = 0; !batch.ready() && ik_local != nk_local; ++ik_local)
        {
            const int ik = iks_local[ik_local];
            const auto *wfc_bra = mf.find_wfc(ispin, ispinor_bra, ik);
            const auto *wfc_ket = mf.find_wfc(ispin, ispinor_ket, ik);
            if ((wfc_bra == nullptr || wfc_ket == nullptr) && wfc_size_loc > 0)
                throw LIBRPA_RUNTIME_ERROR("missing local wave-function block for k-point " +
                                          std::to_string(ik));
            if (wfc_size_loc > 0 && wfc_bra != nullptr &&
                static_cast<size_t>(wfc_bra->size) != wfc_size_loc)
                throw LIBRPA_RUNTIME_ERROR("wave-function bra block size is inconsistent with descriptor");
            if (wfc_size_loc > 0 && wfc_ket != nullptr &&
                static_cast<size_t>(wfc_ket->size) != wfc_size_loc)
                throw LIBRPA_RUNTIME_ERROR("wave-function ket block size is inconsistent with descriptor");

            int nocc = 0;
            std::vector<double> weights;
            weights.reserve(n_states);
            for (; nocc != n_states; ++nocc)
            {
                const double weight = mf.get_weight()[ispin](ik, nocc) * scale_spin;
                if (weight < occ_thres) break;
                weights.push_back(weight);
            }

            scaled_wfc_ket = C_ZERO;
            if (wfc_ket != nullptr && wfc_size_loc > 0)
                std::memcpy(scaled_wfc_ket.ptr(), wfc_ket->c,
                            wfc_size_loc * sizeof(cplxdb));
            const int wfc_m_loc = desc_wfc.m_loc();
            std::vector<char> scale_wfc_col(desc_wfc.n_loc(), false);
            std::vector<double> wfc_col_scale(desc_wfc.n_loc(), 1.0);
            for (int jloc = 0; jloc != desc_wfc.n_loc(); ++jloc)
            {
                const int jglob = desc_wfc.indx_l2g_c(jloc);
                if (jglob < 0 || jglob >= nocc) continue;
                scale_wfc_col[jloc] = true;
                wfc_col_scale[jloc] = weights[jglob];
            }
#pragma omp parallel for schedule(static) if (wfc_size_loc > 4096)
            for (size_t i = 0; i < wfc_size_loc; ++i)
            {
                const int jloc = static_cast<int>(i / wfc_m_loc);
                if (scale_wfc_col[jloc])
                    scaled_wfc_ket.ptr()[i] *= wfc_col_scale[jloc];
            }

            dmat_k = C_ZERO;
            if (nocc > 0)
            {
                const cplxdb *wfc_bra_ptr = wfc_bra == nullptr ? dummy.data() : wfc_bra->c;
                pgemm_wfc_scaled_wfc_h(n_aos, nocc, wfc_bra_ptr, scaled_wfc_ket.ptr(),
                                       {ispin, ispinor_bra, ik}, desc_wfc, wfc_gemm_workspace,
                                       dmat_k, desc_dm,
                                       kblacs_ctxt.blacs_h);
            }

            wfc_gemm_workspace.release_device_buffers();
            const auto &k_ibz = kfrac_list[static_cast<std::size_t>(ik)];
            const auto &star = find_symmetry_kstar_for_ibz_kpoint(symmetry_context, k_ibz);
            const auto star_factor =
                1.0 / static_cast<double>(star.members.size());

            for (std::size_t imember = 0; imember != star.members.size(); ++imember)
            {
                const auto &member = star.members[imember];
                const Vector3_Order<double> *k_bz_target = nullptr;
                if (!member_kfrac_targets.empty()
                    && static_cast<std::size_t>(ik) < member_kfrac_targets.size()
                    && imember < member_kfrac_targets[static_cast<std::size_t>(ik)].size())
                {
                    k_bz_target = &member_kfrac_targets[static_cast<std::size_t>(ik)][imember];
                }
                const auto &k_for_phase = k_bz_target == nullptr ? member.k_bz : *k_bz_target;
                const auto source_pair_requests = build_source_pair_requests(
                    target_pair_distribution, member, atbasis_wfc.n_atoms);
                const auto source_pair_mats = get_ap_map_from_blacs_dist(
                    dmat_k, source_pair_requests, atbasis_wfc, atbasis_wfc, desc_dm);

                symmetry_atom_block_matrix_map_t source_blocks;
                for (const auto &[pair, mat] : source_pair_mats)
                {
                    source_blocks[pair.first][pair.second] = matz_to_complex_matrix(mat);
                }

                auto rotated_blocks = rotate_wfc_product_blocks(
                    symmetry_context, wfc_layouts, member, source_blocks, atom_nw,
                    k_ibz, &target_pairs_local_set, k_bz_target);

                if (batch.enabled())
                {
                    batch.append(k_for_phase, rotated_blocks, target_pair_offsets, star_factor);
                    continue;
                }
                for (int iR = 0; iR != nR_this; ++iR)
                {
                    const int index = pid * nR_max * 3 + iR * 3;
                    const Vector3_Order<int> R{Rs_all[index],
                                               Rs_all[index + 1],
                                               Rs_all[index + 2]};
                    const std::size_t R_offset =
                        static_cast<std::size_t>(iR) * block_size_total;
                    for (const auto &atom_i_blocks : rotated_blocks)
                    {
                        const auto atom_i = atom_i_blocks.first;
                        for (const auto &atom_j_block : atom_i_blocks.second)
                        {
                            const atpair_t pair{atom_i, atom_j_block.first};
                            const auto offset_iter = target_pair_offsets.find(pair);
                            if (offset_iter == target_pair_offsets.end()) continue;
                            const auto angle = -(k_for_phase * R) * TWO_PI;
                            const cplxdb phase{std::cos(angle), std::sin(angle)};
                            const cplxdb factor = star_factor * phase;
                            const auto &block = atom_j_block.second;
                            const auto n_J = atbasis_wfc.get_atom_nb(pair.second);
                            const std::size_t block_offset = R_offset + offset_iter->second;
                            for (int i = 0; i != block.nr; ++i)
                            {
                                for (int j = 0; j != block.nc; ++j)
                                {
                                    buffer[block_offset + static_cast<std::size_t>(i) * n_J + j] +=
                                        factor * block(i, j);
                                }
                            }
                        }
                    }
                }
            }
        }
        };
        accumulate();

        const bool had_batch = batch.enabled();
        if (had_batch) batch.copy_to(static_cast<std::size_t>(pid) * nR_max, nR_this, buffer);
        // Common stage outside the unequal-length local k loops and before the
        // Fourier-result reduction: a transform allocation that failed on one
        // rank is now visible everywhere, so all ranks recompute together.
        const bool fell_back = agree_star_fourier_batch(batch, kblacs_ctxt.comm_global_h);
        if (had_batch && fell_back)
        {
            // Ranks whose transform succeeded already received copy_to()
            // output; clear it so every rank accumulates the same direct sum.
            std::fill(buffer.begin(), buffer.end(), C_ZERO);
            accumulate();
        }
        if (kblacs_ctxt.comm_kpoint_h.myid == pid)
        {
            kblacs_ctxt.comm_kpoint_h.reduce(
                MPI_IN_PLACE, buffer.data(), static_cast<int>(count), pid, MPI_SUM);
            for (int iR = 0; iR != nR_this; ++iR)
            {
                const int index = pid * nR_max * 3 + iR * 3;
                const Vector3_Order<int> R{Rs_all[index],
                                           Rs_all[index + 1],
                                           Rs_all[index + 2]};
                ap_p_map<Matz> dmat_ap;
                const std::size_t R_offset =
                    static_cast<std::size_t>(iR) * block_size_total;
                for (const auto &pair : target_sched.atpairs)
                {
                    const auto n_I = atbasis_wfc.get_atom_nb(pair.first);
                    const auto n_J = atbasis_wfc.get_atom_nb(pair.second);
                    Matz block(n_I, n_J, MAJOR::COL);
                    const std::size_t block_offset =
                        R_offset + target_pair_offsets.at(pair);
                    for (std::size_t i = 0; i != n_I; ++i)
                    {
                        for (std::size_t j = 0; j != n_J; ++j)
                        {
                            block(i, j) = buffer[block_offset + i * n_J + j];
                        }
                    }
                    dmat_ap[pair] = std::move(block);
                }
                auto &mat = dmat_Rs.at(R);
                mat = C_ZERO;
                fill_local_mat_from_ap_dist_scheduler(
                    mat, dmat_ap, target_sched, atbasis_wfc, atbasis_wfc, desc_dm);
            }
        }
        else
        {
            kblacs_ctxt.comm_kpoint_h.reduce(
                buffer.data(), buffer.data(), static_cast<int>(count), pid, MPI_SUM);
        }
    }

    return dmat_Rs;
}

// A wavefunction transforms as C M, so its AO product transforms as
// M^T G conj(M), followed by conjugation for antiunitary operations.
struct GFStarColumn
{
    Vector3_Order<double> k;
    SparseSymmetryRotation rotation;
    bool conjugate;
};

struct GFStarPlan
{
    std::vector<int> sources;
    std::vector<std::size_t> offsets{0};
    std::vector<GFStarColumn> columns;
    std::vector<std::optional<GFStarColumn>> inverse;
    std::size_t total_sources = 0;

    void pack(std::size_t source, const Matz &gf_k, Matz &kmat) const
    {
        auto matrix = matz_to_complex_matrix(gf_k);
        const int n = matrix.nr;
        const auto first = offsets[source], last = offsets[source + 1];
        const auto stride = columns.size();
        std::vector<cplxdb> scratch(n);
        // A split star can start at a different member. Undo its
        // antiunitary operation first, then return to the common IBZ gauge.
        if (inverse[source])
        {
            const auto &op = *inverse[source];
            if (op.conjugate)
                for (int i = 0; i < n * n; ++i) matrix.c[i] = std::conj(matrix.c[i]);
            ComplexMatrix ibz(n, n);
            for (int i = 0; i < n; ++i)
            {
                op.rotation.multiply_row(i, matrix.c, n, scratch.data());
                for (int j = 0; j < n; ++j)
                    ibz(i, j) = op.rotation.multiply_adjoint_column(scratch.data(), j);
            }
            matrix = std::move(ibz);
        }
        for (auto col = first; col < last; ++col)
        {
            const auto &op = columns[col];
            for (int i = 0; i < n; ++i)
            {
                op.rotation.multiply_row(i, matrix.c, n, scratch.data());
                for (int j = 0; j < n; ++j)
                {
                    const auto value = op.rotation.multiply_adjoint_column(scratch.data(), j);
                    kmat.ptr()[col + stride * (i + n * j)] = op.conjugate ? std::conj(value) : value;
                }
            }
        }
    }
};

// Full-grid input has per-member occupations (no star multiplicity).
// Only the rank holding a representative rotates its product. R owners
// still receive contributions from every member via the usual reduction.
static constexpr double kStarEnergyTolerance = 1e-11;

bool symmetry_allows_gf_reuse(const MeanField &mf, const SymmetryContext &ctx,
                              const std::vector<Vector3_Order<double>> &kfrac)
{
    if (mf.get_n_spins() != 1 || mf.get_n_spinor() != 1 || ctx.kstars.size() >= kfrac.size())
        return true;
    if (!ctx.available || kfrac.size() != static_cast<std::size_t>(mf.get_n_kpoints()))
        return false;
    const auto targets = build_symmetry_full_grid_kstar_member_kfrac_targets(ctx, kfrac);
    if (targets.empty()) return false;

    // A broken occupied star also invalidates rotating C-G products across
    // its real-space images, even if the Fourier sum uses more k sources.
    // Unoccupied splittings alone can still use the sign-specific subgroups.
    const auto &weight = mf.get_weight()[0];
    const auto &energy = mf.get_eigenvals()[0];
    std::map<Vector3_Order<double>, int> indices;
    for (int i = 0; i < mf.get_n_kpoints(); ++i) indices.emplace(kfrac[i], i);
    for (const auto &members : targets)
    {
        if (members.empty()) return false;
        const int first = indices.at(members.front());
        for (const auto &k : members)
        {
            const int other = indices.at(k);
            for (int band = 0; band < mf.get_n_states(); ++band)
            {
                const double occ = weight(first, band);
                if (occ != weight(other, band) ||
                    (occ > 0 && !(std::abs(energy(first, band) - energy(other, band)) <= kStarEnergyTolerance)))
                    return false;
            }
        }
    }
    return true;
}

std::vector<bool> gw_x_symmetry_operations(const MeanField &mf, const SymmetryContext &ctx,
                                            const std::vector<Vector3_Order<double>> &kfrac)
{
    if (ctx.kstars.size() >= kfrac.size()) return {}; // IBZ or no reduction
    const auto targets = build_symmetry_full_grid_kstar_member_kfrac_targets(ctx, kfrac);
    std::vector<bool> allowed(ctx.rspace_operations.size(), !targets.empty());
    const auto &energy = mf.get_eigenvals()[0];
    std::map<Vector3_Order<double>, int> indices;
    for (int i = 0; i < mf.get_n_kpoints(); ++i) indices.emplace(kfrac.at(i), i);

    // Unlike G(k), a C-G product in real space cannot split individual
    // k stars. Reject an operation if even one virtual band breaks it.
    for (const auto &members : targets)
        for (std::size_t op = 0; op < allowed.size(); ++op)
        {
            if (!allowed[op]) continue;
            for (const auto &k : members)
            {
                const auto rotated = apply_space_group_rotation_to_kpoint(ctx.rspace_operations[op], k);
                const auto it = std::find_if(members.begin(), members.end(), [&](const auto &candidate) {
                    return same_fractional_kpoint(rotated, candidate);
                });
                if (it == members.end())
                {
                    allowed[op] = false;
                    break;
                }
                const int i = indices.at(k), j = indices.at(*it);
                for (int b = 0; b < mf.get_n_states(); ++b)
                {
                    const double a = energy(i, b), z = energy(j, b);
                    const double scale = std::max({1.0, std::abs(a), std::abs(z)});
                    if (!(std::abs(a - z) <= kStarEnergyTolerance * scale))
                    {
                        allowed[op] = false;
                        break;
                    }
                }
                if (!allowed[op]) break;
            }
        }
    return allowed;
}

static GFStarPlan build_full_grid_gf_plan(
    const SymmetryContext &ctx, const std::vector<SpeciesBasisLayout> &layouts,
    const std::map<atom_t, size_t> &atom_nw, const std::vector<Vector3_Order<double>> &kfrac,
    const KPointBlacsParallelContext &ctxt,
    const symmetry_kstar_representative_indices_t &reps,
    const symmetry_kstar_member_kfrac_targets_t &targets, const MeanField &mf,
    const std::vector<double> &imagtimes)
{
    GFStarPlan plan;
    const auto &local = ctxt.kpoints_local();
    const int nao = mf.get_n_aos();
    const bool positive = std::any_of(imagtimes.begin(), imagtimes.end(), [](double t) { return t > 0; });
    const bool negative = std::any_of(imagtimes.begin(), imagtimes.end(), [](double t) { return t <= 0; });
    const auto &weight = mf.get_weight()[0];
    const auto &energy = mf.get_eigenvals()[0];
    // Full-grid eigensolvers can preserve a subgroup more accurately than
    // the nominal crystal group. Split a star when any contributing band
    // differs. This is a prefilter, not a bound on the AO product error.
    const auto compatible = [&](int a, int b) {
        if (a == b) return true;
        for (int ib = 0; ib < mf.get_n_states(); ++ib)
        {
            if (weight(a, ib) != weight(b, ib)) return false;
            const double occ = 0.5 * weight(a, ib);
            if ((positive && occ < 1.0 / mf.get_n_kpoints()) || (negative && occ > 0))
                if (!(std::abs(energy(a, ib) - energy(b, ib)) <= kStarEnergyTolerance)) return false;
        }
        return true;
    };
    std::map<Vector3_Order<double>, int> indices;
    for (int i = 0; i < mf.get_n_kpoints(); ++i) indices.emplace(kfrac[i], i);
    for (std::size_t s = 0; s < reps.size(); ++s)
    {
        const auto &star = ctx.kstars[s];
        const auto rotation = [&](std::size_t j, bool inverse) {
            const auto &member = star.members[j];
            const auto &k = targets[s][j];
            const auto m = build_symmetry_kspace_rotation_matrix(
                ctx, layouts, member, atom_nw, kfrac[reps[s]], member.time_reversal, &k);
            if (m.nr != nao || m.nc != nao)
                throw LIBRPA_RUNTIME_ERROR("Inconsistent AO dimension for k-star Green's function");
            // Forward is M^T, its inverse is conj(M).
            return GFStarColumn{k, inverse ? SparseSymmetryRotation(conj(m))
                                           : SparseSymmetryRotation(m, true), member.time_reversal};
        };
        std::vector<std::pair<int, std::vector<std::size_t>>> groups{{reps[s], {}}};
        for (std::size_t j = 0; j < star.members.size(); ++j)
        {
            const int ik = indices.at(targets[s][j]);
            auto it = std::find_if(groups.begin(), groups.end(),
                [&](const auto &g) { return compatible(g.first, ik); });
            if (it == groups.end()) groups.push_back({ik, {j}});
            else it->second.push_back(j);
        }
        plan.total_sources += groups.size();
        for (const auto &[ik, members] : groups)
        {
            if (std::find(local.begin(), local.end(), ik) == local.end()) continue;
            plan.sources.push_back(ik);
            plan.inverse.emplace_back();
            if (ik != reps[s]) plan.inverse.back() = rotation(members.front(), true);
            for (const auto j : members) plan.columns.push_back(rotation(j, false));
            plan.offsets.push_back(plan.columns.size());
        }
    }
    return plan;
}

static std::map<double, std::map<Vector3_Order<int>, Matz>> gf_kblacs_impl(
    int ispin, int ispinor_bra, int ispinor_ket, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm,
    const std::vector<bool> &band_mask, const GFStarPlan *plan)
{
    if (!band_mask.empty() && band_mask.size() != static_cast<std::size_t>(mf.get_n_bands()))
        throw LIBRPA_RUNTIME_ERROR("Green's-function band mask has inconsistent size");

    global::profiler.start("get_gf_cplx_imagtimes_Rs_kblacs_para", LIBRPA_VERBOSE_DEBUG);

    if (!kblacs_ctxt.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("KPointBlacsParallelContext is not initialized");

    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    const int n_kpoints = mf.get_n_kpoints();
    if (static_cast<int>(kfrac_list.size()) != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point fractional coordinate list has inconsistent size");
    if (kblacs_ctxt.n_kpoints() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent number of k-points");
    if (!desc_wfc.is_initialized() || !desc_dm.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("BLACS array descriptors are not initialized");
    if (desc_wfc.m() != n_aos || desc_wfc.n() != n_states)
        throw LIBRPA_RUNTIME_ERROR("wave-function descriptor must be n_aos x n_states");
    if (desc_dm.m() != n_aos || desc_dm.n() != n_aos)
        throw LIBRPA_RUNTIME_ERROR("Green's-function descriptor must be n_aos x n_aos");
    if (desc_wfc.ictxt() != desc_dm.ictxt())
        throw LIBRPA_RUNTIME_ERROR("wave-function and Green's-function descriptors must use the same BLACS context");

    global::profiler.start("gf_check_same_imagtimes", LIBRPA_VERBOSE_DEBUG);
    check_same_imagtimes(imagtimes, kblacs_ctxt.comm_global_h);
    check_thermal_imagtimes(imagtimes, mf, kblacs_ctxt.comm_global_h);
    check_thermal_amplitude_inputs(mf, band_mask, kblacs_ctxt.comm_global_h);
    global::profiler.stop("gf_check_same_imagtimes");

    std::vector<int> n_Rs_all, Rs_all;
    int nR_max;
    global::profiler.start("gf_collect_Rs", LIBRPA_VERBOSE_DEBUG);
    collect_Rs(Rs, n_Rs_all, Rs_all, nR_max, kblacs_ctxt.comm_kpoint_h);
    global::profiler.stop("gf_collect_Rs");

    std::map<double, std::map<Vector3_Order<int>, Matz>> gf;
    if (imagtimes.empty())
    {
        global::profiler.stop("get_gf_cplx_imagtimes_Rs_kblacs_para");
        return gf;
    }
    if (nR_max == 0)
    {
        for (const auto tau: imagtimes) gf.emplace(tau, std::map<Vector3_Order<int>, Matz>{});
        global::profiler.stop("get_gf_cplx_imagtimes_Rs_kblacs_para");
        return gf;
    }

    const size_t wfc_size_loc = static_cast<size_t>(desc_wfc.m_loc()) * desc_wfc.n_loc();
    const size_t gf_size_loc = static_cast<size_t>(desc_dm.m_loc()) * desc_dm.n_loc();
    if (gf_size_loc > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw LIBRPA_RUNTIME_ERROR("local Green's-function block is too large for MPI collectives");
    const int n_elem = static_cast<int>(gf_size_loc);

    const auto &iks_local = plan ? plan->sources : kblacs_ctxt.kpoints_local();
    const int n_sources = static_cast<int>(iks_local.size());
    const int nk_local = plan ? static_cast<int>(plan->columns.size()) : n_sources;
    int nk_sum = 0;
    global::profiler.start("gf_check_kpoint_distribution", LIBRPA_VERBOSE_DEBUG);
    MPI_Allreduce(&nk_local, &nk_sum, 1, mpi_datatype<int>::value, MPI_SUM,
                  kblacs_ctxt.comm_kpoint_h.comm);
    global::profiler.stop("gf_check_kpoint_distribution");
    if (nk_sum != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent k-point distribution");

    global::profiler.start("gf_workspace_init", LIBRPA_VERBOSE_DEBUG);
    std::vector<cplxdb> dummy(1, C_ZERO);
    Matz scaled_wfc_ket(desc_wfc.m_loc(), desc_wfc.n_loc(), MAJOR::COL);
    Matz gf_k(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
    auto wfc_gemm_workspace = create_wfc_gemm_workspace(desc_wfc, desc_dm,
                                                        kblacs_ctxt.blacs_h);
    // With a star plan the columns are symmetry images, not the local
    // wavefunctions. Use their actual target coordinates in both routes.
    std::vector<Vector3_Order<double>> member_ks;
    if (plan)
        for (const auto &column : plan->columns) member_ks.push_back(column.k);
    const std::optional<std::array<int, 3>> period =
        plan ? std::nullopt : local_mesh(kblacs_ctxt.comm_kpoint_h, kfrac_list, Rs, nk_local);
    std::optional<SpatialFFT> fft;
    if (period) fft.emplace(SpatialFFT::Kind::q_to_r, *period, Matrix3::IDENTITY, kfrac_list);
    Matz kmat;
    if (!fft) kmat.resize(nk_local, n_elem, MAJOR::COL);
    global::profiler.stop("gf_workspace_init");

    for (const auto tau: imagtimes)
    {
        int global_scaling_ok = 1;
        std::string global_scaling_error;
        std::map<Vector3_Order<int>, Matz> gf_tau;
        for (const auto &R: Rs)
        {
            gf_tau.emplace(R, Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL));
        }

        for (int ik_local = 0; ik_local != n_sources; ++ik_local)
        {
            const int ik = iks_local[ik_local];
            const auto *wfc_bra = mf.find_wfc(ispin, ispinor_bra, ik);
            const auto *wfc_ket = mf.find_wfc(ispin, ispinor_ket, ik);
            if ((wfc_bra == nullptr || wfc_ket == nullptr) && wfc_size_loc > 0)
                throw LIBRPA_RUNTIME_ERROR("missing local wave-function block for k-point " +
                                          std::to_string(ik));
            if (wfc_size_loc > 0 && wfc_bra != nullptr &&
                static_cast<size_t>(wfc_bra->size) != wfc_size_loc)
                throw LIBRPA_RUNTIME_ERROR("wave-function bra block size is inconsistent with descriptor");
            if (wfc_size_loc > 0 && wfc_ket != nullptr &&
                static_cast<size_t>(wfc_ket->size) != wfc_size_loc)
                throw LIBRPA_RUNTIME_ERROR("wave-function ket block size is inconsistent with descriptor");

            global::profiler.start("gf_scale_wfc", LIBRPA_VERBOSE_DEBUG);
            std::vector<double> scales(n_states);
            int scaling_ok = 1;
            std::string scaling_error;
            try
            {
                parallel_for_checked(static_cast<std::size_t>(n_states),
                    [&](const std::size_t ib_idx)
                    {
                        const int ib = static_cast<int>(ib_idx);
                        // green_spectral_amplitude carries the upstream time-ordered
                        // branch sign and covers the finite-temperature reference too.
                        scales[ib] = !band_mask.empty() && !band_mask[ib]
                            ? 0.0
                            : mf.green_spectral_amplitude(
                                  ispin, ik, ib, tau, 1.0 / static_cast<double>(n_kpoints));
                    }, 65);
            }
            catch (const std::exception &e)
            {
                scaling_ok = 0;
                scaling_error = e.what();
            }
            if (!agree_gf_scaling_status(scaling_ok, kblacs_ctxt.comm_blacs_h))
            {
                global_scaling_ok = 0;
                if (global_scaling_error.empty()) global_scaling_error = scaling_error;
                // The whole k-point BLACS group skips this source together.
                continue;
            }

            scaled_wfc_ket = C_ZERO;
            if (wfc_ket != nullptr && wfc_size_loc > 0)
                std::memcpy(scaled_wfc_ket.ptr(), wfc_ket->c, wfc_size_loc * sizeof(cplxdb));
            const int wfc_m_loc = desc_wfc.m_loc();
            std::vector<double> wfc_col_scale(desc_wfc.n_loc(), 0.0);
            for (int jloc = 0; jloc != desc_wfc.n_loc(); ++jloc)
            {
                const int jglob = desc_wfc.indx_l2g_c(jloc);
                if (jglob < 0 || jglob >= n_states) continue;
                wfc_col_scale[jloc] = scales[jglob];
            }
#pragma omp parallel for schedule(static) if (wfc_size_loc > 4096)
            for (size_t i = 0; i < wfc_size_loc; ++i)
            {
                const int jloc = static_cast<int>(i / wfc_m_loc);
                scaled_wfc_ket.ptr()[i] *= wfc_col_scale[jloc];
            }

            gf_k = C_ZERO;
            global::profiler.stop("gf_scale_wfc");
            const cplxdb *wfc_bra_ptr = wfc_bra == nullptr ? dummy.data() : wfc_bra->c;
            pgemm_wfc_scaled_wfc_h(n_aos, n_states, wfc_bra_ptr, scaled_wfc_ket.ptr(),
                                   {ispin, ispinor_bra, ik}, desc_wfc, wfc_gemm_workspace,
                                   gf_k, desc_dm,
                                   kblacs_ctxt.blacs_h);
            global::profiler.start("gf_pack_kmat", LIBRPA_VERBOSE_DEBUG);
            if (plan)
                plan->pack(ik_local, gf_k, kmat);
            else if (fft)
            {
                if (n_elem) std::copy_n(gf_k.ptr(), n_elem, gf_tau.at(Rs[ik_local]).ptr());
            }
            else
            {
#pragma omp parallel for schedule(static) if (n_elem > 4096)
                for (int i = 0; i != n_elem; ++i)
                    kmat.ptr()[ik_local + static_cast<size_t>(i) * nk_local] = gf_k.ptr()[i];
            }
            global::profiler.stop("gf_pack_kmat");
        }

        // Cell and k-point counts have already been reduced; agree on scaling
        // failures before the following Fourier-result reduction on
        // comm_kpoint_h, which every rank reaches with the same call count.
        finish_gf_scaling_status(global_scaling_ok, global_scaling_error,
                                 kblacs_ctxt.comm_global_h);
        wfc_gemm_workspace.release_device_buffers();
        if (fft)
        {
            global::profiler.start("gf_k_to_R_local", LIBRPA_VERBOSE_DEBUG);
            transform_blacs_slice(*fft, iks_local, Rs, gf_tau, n_elem, 1.);
            global::profiler.stop("gf_k_to_R_local");
            gf.emplace(tau, std::move(gf_tau));
            continue;
        }
        for (int pid = 0; pid != kblacs_ctxt.comm_kpoint_h.nprocs; ++pid)
        {
            const int nR_this = n_Rs_all[pid];
            if (nR_this < 1) continue;

            global::profiler.start("gf_k_to_R_local", LIBRPA_VERBOSE_DEBUG);
            Matz rmat(nR_this, n_elem, MAJOR::COL);
            project_k_slice(kfrac_list, iks_local, Rs_all.data() + pid * nR_max * 3,
                            nR_this, kmat, rmat, 1., MAJOR::ROW, plan ? &member_ks : nullptr);
            global::profiler.stop("gf_k_to_R_local");

            const size_t count = static_cast<size_t>(nR_this) * n_elem;
            if (count > static_cast<size_t>(std::numeric_limits<int>::max()))
                throw LIBRPA_RUNTIME_ERROR("local Green's-function Fourier block is too large for MPI collectives");
            const int count_int = static_cast<int>(count);
            global::profiler.start("gf_k_to_R_reduce", LIBRPA_VERBOSE_DEBUG);
            if (kblacs_ctxt.comm_kpoint_h.myid == pid)
            {
                kblacs_ctxt.comm_kpoint_h.reduce(MPI_IN_PLACE, rmat.ptr(), count_int, pid, MPI_SUM);
            }
            else
            {
                kblacs_ctxt.comm_kpoint_h.reduce(MPI_IN_PLACE, rmat.ptr(), count_int, pid, MPI_SUM);
            }
            global::profiler.stop("gf_k_to_R_reduce");
            if (kblacs_ctxt.comm_kpoint_h.myid == pid)
            {
                global::profiler.start("gf_store_R", LIBRPA_VERBOSE_DEBUG);
                for (int iR = 0; iR != nR_this; ++iR)
                {
                    const int index = pid * nR_max * 3 + iR * 3;
                    Vector3_Order<int> R{Rs_all[index], Rs_all[index + 1], Rs_all[index + 2]};
                    auto &m = gf_tau[R];
                    m.resize(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
                    const auto *rmat_iR = rmat.ptr() + iR;
#pragma omp parallel for schedule(static) if (n_elem > 4096)
                    for (int i = 0; i != n_elem; ++i)
                    {
                        m.ptr()[i] = rmat_iR[static_cast<size_t>(i) * nR_this];
                    }
                }
                global::profiler.stop("gf_store_R");
            }
        }
        gf.emplace(tau, std::move(gf_tau));
    }

    global::profiler.stop("get_gf_cplx_imagtimes_Rs_kblacs_para");
    return gf;
}

std::map<double, std::map<Vector3_Order<int>, Matz>> get_gf_cplx_imagtimes_Rs_kblacs_para(
    int ispin, int ispinor_bra, int ispinor_ket, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm,
    const std::vector<bool> &band_mask)
{
    return gf_kblacs_impl(ispin, ispinor_bra, ispinor_ket, mf, kfrac_list, std::move(imagtimes),
                          Rs, kblacs_ctxt, desc_wfc, desc_dm, band_mask, nullptr);
}

std::map<double, std::map<Vector3_Order<int>, Matz>>
get_symmetry_restored_gf_cplx_imagtimes_Rs_kblacs_para(
    int ispin, int ispinor_bra, int ispinor_ket, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm,
    const SymmetryContext &symmetry_context, const PeriodicBoundaryData &pbc,
    const AtomicBasis &atbasis_wfc, const std::vector<bool> &band_mask)
{
    if (!band_mask.empty() && band_mask.size() != static_cast<std::size_t>(mf.get_n_bands()))
        throw LIBRPA_RUNTIME_ERROR("Green's-function band mask has inconsistent size");

    if (!kblacs_ctxt.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("KPointBlacsParallelContext is not initialized");

    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    const int n_kpoints = mf.get_n_kpoints();
    if (static_cast<int>(kfrac_list.size()) != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point fractional coordinate list has inconsistent size");
    if (kblacs_ctxt.n_kpoints() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent number of k-points");
    if (!desc_wfc.is_initialized() || !desc_dm.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("BLACS array descriptors are not initialized");
    if (desc_wfc.m() != n_aos || desc_wfc.n() != n_states)
        throw LIBRPA_RUNTIME_ERROR("wave-function descriptor must be n_aos x n_states");
    if (desc_dm.m() != n_aos || desc_dm.n() != n_aos)
        throw LIBRPA_RUNTIME_ERROR("Green's-function descriptor must be n_aos x n_aos");
    if (desc_wfc.ictxt() != desc_dm.ictxt())
        throw LIBRPA_RUNTIME_ERROR("wave-function and Green's-function descriptors must use the same BLACS context");

    const auto atom_nw = atbasis_wfc.get_atom_nb_map();
    const auto wfc_layouts = atbasis_wfc.has_l_shells()
        ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
        : std::vector<SpeciesBasisLayout>{};
    // Full-grid restoration assumes the supplied orbitals respect the
    // requested crystal symmetry. Split stars with incompatible spectra.
    if (desc_dm.nprocs() == 1 && mf.get_n_spinor() == 1 && mf.get_n_spins() == 1 &&
        mf.get_n_bands() == n_aos && band_mask.empty() && !wfc_layouts.empty() &&
        symmetry_context.available && symmetry_context.kstars.size() < kfrac_list.size())
    {
        const auto reps = build_symmetry_full_grid_kstar_representative_indices(
            symmetry_context, kfrac_list);
        const auto targets = build_symmetry_full_grid_kstar_member_kfrac_targets(
            symmetry_context, kfrac_list);
        if (!reps.empty() && !targets.empty())
        {
            // Rotation metadata is consumed on the owner only. Agree on
            // failures before peers enter the Fourier collectives.
            GFStarPlan plan;
            int ready = 1;
            try
            {
                plan = build_full_grid_gf_plan(
                    symmetry_context, wfc_layouts, atom_nw, kfrac_list, kblacs_ctxt,
                    reps, targets, mf, imagtimes);
            }
            catch (const std::exception &e)
            {
                global::ofs_myid << "GF full-grid k-star plan unavailable: " << e.what() << std::endl;
                ready = 0;
            }
            MPI_Allreduce(MPI_IN_PLACE, &ready, 1, MPI_INT, MPI_MIN, kblacs_ctxt.comm_global_h.comm);
            if (!ready)
                return get_gf_cplx_imagtimes_Rs_kblacs_para(ispin, ispinor_bra, ispinor_ket,
                    mf, kfrac_list, imagtimes, Rs, kblacs_ctxt, desc_wfc, desc_dm, band_mask);
            auto reduced = gf_kblacs_impl(ispin, ispinor_bra, ispinor_ket, mf, kfrac_list,
                imagtimes, Rs, kblacs_ctxt, desc_wfc, desc_dm, band_mask, &plan);
            global::ofs_myid << "GF full-grid k-stars: representatives=" << plan.total_sources
                             << " crystal_stars=" << reps.size()
                             << " members=" << n_kpoints << " local_sources=" << plan.sources.size()
                             << " local_members=" << plan.columns.size() << std::endl;
            return reduced;
        }
    }
    if (!can_restore_symmetry_kstar_meanfield(
            symmetry_context, wfc_layouts, mf, kfrac_list, atom_nw))
    {
        return get_gf_cplx_imagtimes_Rs_kblacs_para(
            ispin, ispinor_bra, ispinor_ket, mf, kfrac_list, imagtimes, Rs,
            kblacs_ctxt, desc_wfc, desc_dm, band_mask);
    }

    check_same_imagtimes(imagtimes, kblacs_ctxt.comm_global_h);
    check_thermal_imagtimes(imagtimes, mf, kblacs_ctxt.comm_global_h);
    check_thermal_amplitude_inputs(mf, band_mask, kblacs_ctxt.comm_global_h);
    std::vector<int> n_Rs_all, Rs_all;
    int nR_max;
    collect_Rs(Rs, n_Rs_all, Rs_all, nR_max, kblacs_ctxt.comm_kpoint_h);

    std::map<double, std::map<Vector3_Order<int>, Matz>> gf;
    for (const auto tau : imagtimes)
    {
        auto &gf_tau = gf[tau];
        for (const auto &R : Rs)
        {
            gf_tau.emplace(R, Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL));
        }
    }
    if (imagtimes.empty() || nR_max == 0)
    {
        return gf;
    }

    const auto target_pair_distribution =
        get_balanced_ap_distribution_for_consec_descriptor(
            atbasis_wfc, atbasis_wfc, desc_dm, true);
    IndexScheduler target_sched;
    target_sched.init(target_pair_distribution, atbasis_wfc, atbasis_wfc, desc_dm, false);

    std::set<atpair_t> target_pairs_local_set(target_sched.atpairs.cbegin(),
                                              target_sched.atpairs.cend());
    std::map<atpair_t, std::size_t> target_pair_offsets;
    std::size_t block_size_total = 0;
    for (const auto &pair : target_sched.atpairs)
    {
        target_pair_offsets[pair] = block_size_total;
        block_size_total += atbasis_wfc.get_atom_nb(pair.first)
                          * atbasis_wfc.get_atom_nb(pair.second);
    }

    const size_t wfc_size_loc = static_cast<size_t>(desc_wfc.m_loc()) * desc_wfc.n_loc();
    if (block_size_total > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw LIBRPA_RUNTIME_ERROR("local Green's-function atom-pair block is too large for MPI collectives");

    std::vector<cplxdb> dummy(1, C_ZERO);
    Matz scaled_wfc_ket(desc_wfc.m_loc(), desc_wfc.n_loc(), MAJOR::COL);
    Matz gf_k(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
    auto wfc_gemm_workspace = create_wfc_gemm_workspace(desc_wfc, desc_dm,
                                                        kblacs_ctxt.blacs_h);
    const auto &iks_local = kblacs_ctxt.kpoints_local();
    const int nk_local = iks_local.size();
    int nk_sum = 0;
    MPI_Allreduce(&nk_local, &nk_sum, 1, mpi_datatype<int>::value, MPI_SUM,
                  kblacs_ctxt.comm_kpoint_h.comm);
    if (nk_sum != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent k-point distribution");

    const double full_k_count =
        static_cast<double>(symmetry_context.count_kstar_members());
    if (full_k_count <= 0.0)
        throw LIBRPA_RUNTIME_ERROR("k-star restore found zero full-k members");
    const auto member_kfrac_targets =
        build_symmetry_kstar_member_kfrac_targets(symmetry_context, pbc);

    for (const auto tau : imagtimes)
    {
        // The Green's-function amplitude already carries the tau branch sign.
        const double tau_sign = 1.0;
        StarFourierBatch batch(symmetry_context, n_Rs_all, Rs_all, nR_max, n_aos, block_size_total);
        agree_star_fourier_batch(batch, kblacs_ctxt.comm_global_h);
        for (int pid = 0; pid != kblacs_ctxt.comm_kpoint_h.nprocs; ++pid)
        {
            const int nR_this = n_Rs_all[pid];
            if (nR_this < 1) continue;

            int global_scaling_ok = 1;
            std::string global_scaling_error;
            const std::size_t count =
                static_cast<std::size_t>(nR_this) * block_size_total;
            if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            {
                throw LIBRPA_RUNTIME_ERROR(
                    "local symmetry-restored Green's-function block is too large for MPI collectives");
            }
            std::vector<cplxdb> buffer(count, C_ZERO);

            // As in the density builder, the local traversal can be repeated
            // after an agreed fallback without any rank-local recovery.
            const auto accumulate = [&]()
            {
            for (int ik_local = 0; !batch.ready() && ik_local != nk_local; ++ik_local)
            {
                const int ik = iks_local[ik_local];
                const auto *wfc_bra = mf.find_wfc(ispin, ispinor_bra, ik);
                const auto *wfc_ket = mf.find_wfc(ispin, ispinor_ket, ik);
                if ((wfc_bra == nullptr || wfc_ket == nullptr) && wfc_size_loc > 0)
                    throw LIBRPA_RUNTIME_ERROR("missing local wave-function block for k-point " +
                                              std::to_string(ik));
                if (wfc_size_loc > 0 && wfc_bra != nullptr &&
                    static_cast<size_t>(wfc_bra->size) != wfc_size_loc)
                    throw LIBRPA_RUNTIME_ERROR("wave-function bra block size is inconsistent with descriptor");
                if (wfc_size_loc > 0 && wfc_ket != nullptr &&
                    static_cast<size_t>(wfc_ket->size) != wfc_size_loc)
                    throw LIBRPA_RUNTIME_ERROR("wave-function ket block size is inconsistent with descriptor");

                const auto &k_ibz = kfrac_list[static_cast<std::size_t>(ik)];
                const auto &star = find_symmetry_kstar_for_ibz_kpoint(symmetry_context, k_ibz);
                const auto star_factor =
                    1.0 / static_cast<double>(star.members.size());
                const auto kpoint_weight =
                    static_cast<double>(star.members.size()) / full_k_count;

                std::vector<double> scales(n_states);
                int scaling_ok = 1;
                std::string scaling_error;
                try
                {
                    parallel_for_checked(static_cast<std::size_t>(n_states),
                        [&](const std::size_t ib_idx)
                        {
                            const int ib = static_cast<int>(ib_idx);
                            // green_spectral_amplitude carries the upstream time-ordered
                            // branch sign and covers the finite-temperature reference too.
                            scales[ib] = !band_mask.empty() && !band_mask[ib]
                                ? 0.0
                                : mf.green_spectral_amplitude(ispin, ik, ib, tau, kpoint_weight);
                        }, 65);
                }
                catch (const std::exception &e)
                {
                    scaling_ok = 0;
                    scaling_error = e.what();
                }
                if (!agree_gf_scaling_status(scaling_ok, kblacs_ctxt.comm_blacs_h))
                {
                    global_scaling_ok = 0;
                    if (global_scaling_error.empty()) global_scaling_error = scaling_error;
                    // The whole k-point BLACS group skips this source together.
                    continue;
                }

                scaled_wfc_ket = C_ZERO;
                if (wfc_ket != nullptr && wfc_size_loc > 0)
                    std::memcpy(scaled_wfc_ket.ptr(), wfc_ket->c,
                                wfc_size_loc * sizeof(cplxdb));
                const int wfc_m_loc = desc_wfc.m_loc();
                std::vector<double> wfc_col_scale(desc_wfc.n_loc(), 0.0);
                for (int jloc = 0; jloc != desc_wfc.n_loc(); ++jloc)
                {
                    const int jglob = desc_wfc.indx_l2g_c(jloc);
                    if (jglob < 0 || jglob >= n_states) continue;
                    wfc_col_scale[jloc] = scales[jglob];
                }
#pragma omp parallel for schedule(static) if (wfc_size_loc > 4096)
                for (size_t i = 0; i < wfc_size_loc; ++i)
                {
                    const int jloc = static_cast<int>(i / wfc_m_loc);
                    scaled_wfc_ket.ptr()[i] *= wfc_col_scale[jloc];
                }

                gf_k = C_ZERO;
                const cplxdb *wfc_bra_ptr = wfc_bra == nullptr ? dummy.data() : wfc_bra->c;
                pgemm_wfc_scaled_wfc_h(n_aos, n_states, wfc_bra_ptr, scaled_wfc_ket.ptr(),
                                       {ispin, ispinor_bra, ik}, desc_wfc, wfc_gemm_workspace,
                                       gf_k, desc_dm,
                                       kblacs_ctxt.blacs_h);

                wfc_gemm_workspace.release_device_buffers();
                for (std::size_t imember = 0; imember != star.members.size(); ++imember)
                {
                    const auto &member = star.members[imember];
                    const Vector3_Order<double> *k_bz_target = nullptr;
                    if (!member_kfrac_targets.empty()
                        && static_cast<std::size_t>(ik) < member_kfrac_targets.size()
                        && imember < member_kfrac_targets[static_cast<std::size_t>(ik)].size())
                    {
                        k_bz_target = &member_kfrac_targets[static_cast<std::size_t>(ik)][imember];
                    }
                    const auto &k_for_phase = k_bz_target == nullptr ? member.k_bz : *k_bz_target;
                    const auto source_pair_requests = build_source_pair_requests(
                        target_pair_distribution, member, atbasis_wfc.n_atoms);
                    const auto source_pair_mats = get_ap_map_from_blacs_dist(
                        gf_k, source_pair_requests, atbasis_wfc, atbasis_wfc, desc_dm);

                    symmetry_atom_block_matrix_map_t source_blocks;
                    for (const auto &[pair, mat] : source_pair_mats)
                    {
                        source_blocks[pair.first][pair.second] = matz_to_complex_matrix(mat);
                    }

                    auto rotated_blocks = rotate_wfc_product_blocks(
                        symmetry_context, wfc_layouts, member, source_blocks, atom_nw,
                        k_ibz, &target_pairs_local_set, k_bz_target);

                    if (batch.enabled())
                    {
                        batch.append(k_for_phase, rotated_blocks, target_pair_offsets, star_factor * tau_sign);
                        continue;
                    }
                    for (int iR = 0; iR != nR_this; ++iR)
                    {
                        const int index = pid * nR_max * 3 + iR * 3;
                        const Vector3_Order<int> R{Rs_all[index],
                                                   Rs_all[index + 1],
                                                   Rs_all[index + 2]};
                        const auto angle = -(k_for_phase * R) * TWO_PI;
                        const cplxdb phase{std::cos(angle), std::sin(angle)};
                        const cplxdb factor = star_factor * phase;
                        const std::size_t R_offset =
                            static_cast<std::size_t>(iR) * block_size_total;
                        for (const auto &atom_i_blocks : rotated_blocks)
                        {
                            const auto atom_i = atom_i_blocks.first;
                            for (const auto &atom_j_block : atom_i_blocks.second)
                            {
                                const atpair_t pair{atom_i, atom_j_block.first};
                                const auto offset_iter = target_pair_offsets.find(pair);
                                if (offset_iter == target_pair_offsets.end()) continue;
                                const auto &block = atom_j_block.second;
                                const auto n_J = atbasis_wfc.get_atom_nb(pair.second);
                                const std::size_t block_offset = R_offset + offset_iter->second;
                                for (int i = 0; i != block.nr; ++i)
                                {
                                    for (int j = 0; j != block.nc; ++j)
                                    {
                                        buffer[block_offset + static_cast<std::size_t>(i) * n_J + j] +=
                                            factor * block(i, j);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            };
            accumulate();

            // Cell and k-point counts have already been reduced; agree on
            // scaling failures before the Fourier-result reduction below.
            finish_gf_scaling_status(global_scaling_ok, global_scaling_error,
                                     kblacs_ctxt.comm_global_h);
            const bool had_batch = batch.enabled();
            if (had_batch) batch.copy_to(static_cast<std::size_t>(pid) * nR_max, nR_this, buffer);
            // Common stage outside the unequal-length local k loops and before
            // the Fourier-result reduction: propagate a local transform
            // failure globally, then recompute the direct sums on every rank.
            const bool fell_back = agree_star_fourier_batch(batch, kblacs_ctxt.comm_global_h);
            if (had_batch && fell_back)
            {
                global_scaling_ok = 1;
                global_scaling_error.clear();
                // The successful ranks already received copy_to() output.
                std::fill(buffer.begin(), buffer.end(), C_ZERO);
                accumulate();
                finish_gf_scaling_status(global_scaling_ok, global_scaling_error,
                                         kblacs_ctxt.comm_global_h);
            }
            if (kblacs_ctxt.comm_kpoint_h.myid == pid)
            {
                kblacs_ctxt.comm_kpoint_h.reduce(
                    MPI_IN_PLACE, buffer.data(), static_cast<int>(count), pid, MPI_SUM);
                for (int iR = 0; iR != nR_this; ++iR)
                {
                    const int index = pid * nR_max * 3 + iR * 3;
                    const Vector3_Order<int> R{Rs_all[index],
                                               Rs_all[index + 1],
                                               Rs_all[index + 2]};
                    ap_p_map<Matz> gf_ap;
                    const std::size_t R_offset =
                        static_cast<std::size_t>(iR) * block_size_total;
                    for (const auto &pair : target_sched.atpairs)
                    {
                        const auto n_I = atbasis_wfc.get_atom_nb(pair.first);
                        const auto n_J = atbasis_wfc.get_atom_nb(pair.second);
                        Matz block(n_I, n_J, MAJOR::COL);
                        const std::size_t block_offset =
                            R_offset + target_pair_offsets.at(pair);
                        for (std::size_t i = 0; i != n_I; ++i)
                        {
                            for (std::size_t j = 0; j != n_J; ++j)
                            {
                                block(i, j) = buffer[block_offset + i * n_J + j];
                            }
                        }
                        gf_ap[pair] = std::move(block);
                    }
                    auto &mat = gf.at(tau).at(R);
                    mat = C_ZERO;
                    fill_local_mat_from_ap_dist_scheduler(
                        mat, gf_ap, target_sched, atbasis_wfc, atbasis_wfc, desc_dm);
                }
            }
            else
            {
                kblacs_ctxt.comm_kpoint_h.reduce(
                    buffer.data(), buffer.data(), static_cast<int>(count), pid, MPI_SUM);
            }
        }
    }

    return gf;
}

std::map<double, std::map<Vector3_Order<int>, Matz>> get_gf_cplx_imagtimes_Rs_kblacs_para(
    int ispin, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm,
    const std::vector<bool> &band_mask)
{
    return get_gf_cplx_imagtimes_Rs_kblacs_para(ispin, 0, 0, mf, kfrac_list, imagtimes, Rs, kblacs_ctxt, desc_wfc, desc_dm, band_mask);
}

//! Fetch one atom-pair block from a block map, zero-filled when absent.
static ComplexMatrix get_block_or_zero(const symmetry_atom_block_matrix_map_t &blocks,
                                       const atom_t atom_i, const atom_t atom_j,
                                       const int n_i, const int n_j)
{
    const auto it_i = blocks.find(atom_i);
    if (it_i != blocks.end())
    {
        const auto it_j = it_i->second.find(atom_j);
        if (it_j != it_i->second.end())
        {
            return it_j->second;
        }
    }
    ComplexMatrix zero(n_i, n_j);
    zero.zero_out();
    return zero;
}

std::map<double, std::map<Vector3_Order<int>, SpinorBlocks4<Matz>>>
get_symmetry_restored_gf_cplx_imagtimes_Rs_kblacs_para_spinor(
    int ispin, const MeanField &mf,
    const std::vector<Vector3_Order<double>> &kfrac_list, std::vector<double> imagtimes,
    const std::vector<Vector3_Order<int>> &Rs,
    const KPointBlacsParallelContext &kblacs_ctxt, const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm,
    const SymmetryContext &symmetry_context, const PeriodicBoundaryData &pbc,
    const AtomicBasis &atbasis_wfc)
{
    if (!kblacs_ctxt.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("KPointBlacsParallelContext is not initialized");

    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    const int n_kpoints = mf.get_n_kpoints();
    if (mf.get_n_spinor() != 2)
        throw LIBRPA_RUNTIME_ERROR("spinor k-BLACS Green's-function restore requires n_spinor == 2");
    if (static_cast<int>(kfrac_list.size()) != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point fractional coordinate list has inconsistent size");
    if (kblacs_ctxt.n_kpoints() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent number of k-points");
    if (!desc_wfc.is_initialized() || !desc_dm.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("BLACS array descriptors are not initialized");
    if (desc_wfc.m() != n_aos || desc_wfc.n() != n_states)
        throw LIBRPA_RUNTIME_ERROR("wave-function descriptor must be n_aos x n_states");
    if (desc_dm.m() != n_aos || desc_dm.n() != n_aos)
        throw LIBRPA_RUNTIME_ERROR("Green's-function descriptor must be n_aos x n_aos");
    if (desc_wfc.ictxt() != desc_dm.ictxt())
        throw LIBRPA_RUNTIME_ERROR("wave-function and Green's-function descriptors must use the same BLACS context");

    check_same_imagtimes(imagtimes, kblacs_ctxt.comm_global_h);
    check_thermal_imagtimes(imagtimes, mf, kblacs_ctxt.comm_global_h);
    check_thermal_amplitude_inputs(mf, {}, kblacs_ctxt.comm_global_h);

    const auto atom_nw = atbasis_wfc.get_atom_nb_map();
    const auto wfc_layouts = atbasis_wfc.has_l_shells()
        ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
        : std::vector<SpeciesBasisLayout>{};
    if (!can_restore_symmetry_kstar_meanfield(
            symmetry_context, wfc_layouts, mf, kfrac_list, atom_nw))
    {
        throw LIBRPA_RUNTIME_ERROR(
            "spinor k-BLACS Green's-function restore requires a restorable k-star context");
    }

    std::vector<int> n_Rs_all, Rs_all;
    int nR_max;
    collect_Rs(Rs, n_Rs_all, Rs_all, nR_max, kblacs_ctxt.comm_kpoint_h);

    std::map<double, std::map<Vector3_Order<int>, SpinorBlocks4<Matz>>> gf;
    for (const auto tau : imagtimes)
    {
        auto &gf_tau = gf[tau];
        for (const auto &R : Rs)
        {
            SpinorBlocks4<Matz> blocks;
            blocks.b00 = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
            blocks.b01 = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
            blocks.b10 = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
            blocks.b11 = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
            gf_tau.emplace(R, std::move(blocks));
        }
    }
    if (imagtimes.empty() || nR_max == 0)
    {
        return gf;
    }

    const auto target_pair_distribution =
        get_balanced_ap_distribution_for_consec_descriptor(
            atbasis_wfc, atbasis_wfc, desc_dm, true);
    IndexScheduler target_sched;
    target_sched.init(target_pair_distribution, atbasis_wfc, atbasis_wfc, desc_dm, false);

    std::set<atpair_t> target_pairs_local_set(target_sched.atpairs.cbegin(),
                                              target_sched.atpairs.cend());
    std::map<atpair_t, std::size_t> target_pair_offsets;
    std::size_t block_size_total = 0;
    for (const auto &pair : target_sched.atpairs)
    {
        target_pair_offsets[pair] = block_size_total;
        block_size_total += atbasis_wfc.get_atom_nb(pair.first)
                          * atbasis_wfc.get_atom_nb(pair.second);
    }

    const size_t wfc_size_loc = static_cast<size_t>(desc_wfc.m_loc()) * desc_wfc.n_loc();
    if (block_size_total > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 4)
        throw LIBRPA_RUNTIME_ERROR("local Green's-function atom-pair block is too large for MPI collectives");

    std::vector<cplxdb> dummy(1, C_ZERO);
    Matz scaled_wfc_ket(desc_wfc.m_loc(), desc_wfc.n_loc(), MAJOR::COL);
    // Zero stand-in for a missing (bra, ket) wfc channel: keeps the pgemm
    // collective intact while contributing a zero source block.
    Matz zero_wfc_stand_in(desc_wfc.m_loc(), desc_wfc.n_loc(), MAJOR::COL);
    zero_wfc_stand_in = C_ZERO;
    auto wfc_gemm_workspace = create_wfc_gemm_workspace(desc_wfc, desc_dm,
                                                        kblacs_ctxt.blacs_h);
    const auto &iks_local = kblacs_ctxt.kpoints_local();
    const int nk_local = iks_local.size();
    int nk_sum = 0;
    MPI_Allreduce(&nk_local, &nk_sum, 1, mpi_datatype<int>::value, MPI_SUM,
                  kblacs_ctxt.comm_kpoint_h.comm);
    if (nk_sum != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent k-point distribution");

    const double scale_spin = 0.5 * mf.get_n_spins() * mf.get_n_spinor();
    const double full_k_count =
        static_cast<double>(symmetry_context.count_kstar_members());
    if (full_k_count <= 0.0)
        throw LIBRPA_RUNTIME_ERROR("k-star restore found zero full-k members");
    const auto member_kfrac_targets =
        build_symmetry_kstar_member_kfrac_targets(symmetry_context, pbc);

    // Identity orbital action for the per-atom-pair kernel call: the spatial
    // rotation is applied per channel beforehand, so the kernel only performs
    // the SU(2) mixing and the Theta remap.
    const auto identity_orbit = [](std::size_t spatial_id, const ComplexMatrix &block) {
        (void)spatial_id;
        return block;
    };

    for (const auto tau : imagtimes)
    {
        for (int pid = 0; pid != kblacs_ctxt.comm_kpoint_h.nprocs; ++pid)
        {
            const int nR_this = n_Rs_all[pid];
            if (nR_this < 1) continue;

            int global_scaling_ok = 1;
            std::string global_scaling_error;
            const std::size_t count =
                static_cast<std::size_t>(nR_this) * block_size_total;
            if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 4)
            {
                throw LIBRPA_RUNTIME_ERROR(
                    "local symmetry-restored Green's-function block is too large for MPI collectives");
            }
            // Four channels packed channel-major into one buffer: the reduce
            // rounds are unchanged from the scalar path.
            std::vector<cplxdb> buffer(4 * count, C_ZERO);

            for (int ik_local = 0; ik_local != nk_local; ++ik_local)
            {
                const int ik = iks_local[ik_local];
                const auto &k_ibz = kfrac_list[static_cast<std::size_t>(ik)];
                const auto &star = find_symmetry_kstar_for_ibz_kpoint(symmetry_context, k_ibz);
                const auto star_factor =
                    1.0 / static_cast<double>(star.members.size());
                const auto kpoint_weight =
                    static_cast<double>(star.members.size()) / full_k_count;

                const bool thermal = mf.get_fermi_dirac_reference().enabled;
                std::vector<double> scales(n_states);
                int scaling_ok = 1;
                std::string scaling_error;
                try
                {
                    parallel_for_checked(static_cast<std::size_t>(n_states),
                        [&](const std::size_t ib_idx)
                        {
                            const int ib = static_cast<int>(ib_idx);
                            // master_ghj: the finite-temperature Fermi-Dirac amplitude
                            // carries its own exponential and branch sign.
                            if (thermal)
                            {
                                scales[ib] = mf.green_spectral_amplitude(
                                    ispin, ik, ib, tau, kpoint_weight);
                                return;
                            }
                            const double wg_occ = mf.get_weight()[ispin](ik, ib) * scale_spin;
                            const double prefac = gf_imagtime_weight(tau, wg_occ, kpoint_weight);
                            double scale = -tau * (mf.get_eigenvals()[ispin](ik, ib) - mf.get_efermi());
                            if (scale > 0.0) scale = 0.0;
                            scales[ib] = std::exp(scale) * prefac;
                        }, 65);
                }
                catch (const std::exception &e)
                {
                    scaling_ok = 0;
                    scaling_error = e.what();
                }
                if (!agree_gf_scaling_status(scaling_ok, kblacs_ctxt.comm_blacs_h))
                {
                    global_scaling_ok = 0;
                    if (global_scaling_error.empty()) global_scaling_error = scaling_error;
                    // The whole k-point BLACS group skips this source together.
                    continue;
                }

                // Four source blocks G^{ab}(k_ibz, tau), zero-filled when a
                // (bra, ket) wfc channel is missing. pgemm is collective over
                // the k-group BLACS grid, so it is called unconditionally with
                // a zero stand-in block (the scalar path skips the collective
                // only because it can throw on missing wfc; spinor zero-fill
                // must not break the collective).
                Matz gf_k[4];
                for (int s = 0; s != 4; ++s)
                {
                    gf_k[s] = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
                    gf_k[s] = C_ZERO;
                    const int ispinor_bra = s / 2;
                    const int ispinor_ket = s % 2;
                    const auto *wfc_bra = mf.find_wfc(ispin, ispinor_bra, ik);
                    const auto *wfc_ket = mf.find_wfc(ispin, ispinor_ket, ik);
                    if (wfc_size_loc > 0 && wfc_bra != nullptr &&
                        static_cast<size_t>(wfc_bra->size) != wfc_size_loc)
                        throw LIBRPA_RUNTIME_ERROR("wave-function bra block size is inconsistent with descriptor");
                    if (wfc_size_loc > 0 && wfc_ket != nullptr &&
                        static_cast<size_t>(wfc_ket->size) != wfc_size_loc)
                        throw LIBRPA_RUNTIME_ERROR("wave-function ket block size is inconsistent with descriptor");

                    scaled_wfc_ket = C_ZERO;
                    if (wfc_ket != nullptr && wfc_size_loc > 0)
                        std::memcpy(scaled_wfc_ket.ptr(), wfc_ket->c,
                                    wfc_size_loc * sizeof(cplxdb));
                    const int wfc_m_loc = desc_wfc.m_loc();
                    std::vector<double> wfc_col_scale(desc_wfc.n_loc(), 0.0);
                    for (int jloc = 0; jloc != desc_wfc.n_loc(); ++jloc)
                    {
                        const int jglob = desc_wfc.indx_l2g_c(jloc);
                        if (jglob < 0 || jglob >= n_states) continue;
                        wfc_col_scale[jloc] = scales[jglob];
                    }
#pragma omp parallel for schedule(static) if (wfc_size_loc > 4096)
                    for (size_t i = 0; i < wfc_size_loc; ++i)
                    {
                        const int jloc = static_cast<int>(i / wfc_m_loc);
                        scaled_wfc_ket.ptr()[i] *= wfc_col_scale[jloc];
                    }

                    const cplxdb *wfc_bra_ptr =
                        wfc_bra == nullptr ? zero_wfc_stand_in.ptr() : wfc_bra->c;
                    pgemm_wfc_scaled_wfc_h(n_aos, n_states, wfc_bra_ptr, scaled_wfc_ket.ptr(),
                                           {ispin, ispinor_bra, ik}, desc_wfc, wfc_gemm_workspace,
                                           gf_k[s], desc_dm,
                                           kblacs_ctxt.blacs_h);
                }

                wfc_gemm_workspace.release_device_buffers();
                for (std::size_t imember = 0; imember != star.members.size(); ++imember)
                {
                    const auto &member = star.members[imember];
                    const auto &op = resolve_symmetry_kstar_member_spin_operation(
                        symmetry_context, member);
                    const Vector3_Order<double> *k_bz_target = nullptr;
                    if (!member_kfrac_targets.empty()
                        && static_cast<std::size_t>(ik) < member_kfrac_targets.size()
                        && imember < member_kfrac_targets[static_cast<std::size_t>(ik)].size())
                    {
                        k_bz_target = &member_kfrac_targets[static_cast<std::size_t>(ik)][imember];
                    }
                    const auto &k_for_phase = k_bz_target == nullptr ? member.k_bz : *k_bz_target;

                    // Spatial part only: time reversal is suppressed here and
                    // applied by the kernel remap; gauge phases are excluded
                    // and applied after the kernel as plain unitary factors.
                    SymmetryKStarMember spatial_member = member;
                    spatial_member.time_reversal = false;
                    const auto source_pair_requests = build_source_pair_requests(
                        target_pair_distribution, member, atbasis_wfc.n_atoms);
                    const auto gauge_phases = build_symmetry_kstar_member_target_gauge_phases(
                        symmetry_context, member, atom_nw.size(), k_bz_target);

                    symmetry_atom_block_matrix_map_t rotated[4];
                    for (int s = 0; s != 4; ++s)
                    {
                        const auto source_pair_mats = get_ap_map_from_blacs_dist(
                            gf_k[s], source_pair_requests, atbasis_wfc, atbasis_wfc, desc_dm);
                        symmetry_atom_block_matrix_map_t source_blocks;
                        for (const auto &[pair, mat] : source_pair_mats)
                        {
                            source_blocks[pair.first][pair.second] = matz_to_complex_matrix(mat);
                        }
                        rotated[s] = rotate_symmetry_kspace_operator_blocks(
                            symmetry_context, wfc_layouts, spatial_member, source_blocks,
                            atom_nw, k_ibz, false, &target_pairs_local_set, nullptr);
                    }

                    for (const auto &atom_i_blocks : rotated[0])
                    {
                        const auto atom_i = atom_i_blocks.first;
                        const auto n_I = atbasis_wfc.get_atom_nb(atom_i);
                        for (const auto &atom_j_block : atom_i_blocks.second)
                        {
                            const auto atom_j = atom_j_block.first;
                            const auto n_J = atbasis_wfc.get_atom_nb(atom_j);
                            const SpinorBlocks4<ComplexMatrix> pair_in{
                                get_block_or_zero(rotated[0], atom_i, atom_j, n_I, n_J),
                                get_block_or_zero(rotated[1], atom_i, atom_j, n_I, n_J),
                                get_block_or_zero(rotated[2], atom_i, atom_j, n_I, n_J),
                                get_block_or_zero(rotated[3], atom_i, atom_j, n_I, n_J),
                            };
                            auto pair_out = transform_spinor_bilinear(
                                op, pair_in, identity_orbit,
                                BilinearConvention::SourceToTarget_DXDdag);
                            const auto gauge_factor =
                                gauge_phases[atom_i] * std::conj(gauge_phases[atom_j]);
                            pair_out.b00 *= gauge_factor;
                            pair_out.b01 *= gauge_factor;
                            pair_out.b10 *= gauge_factor;
                            pair_out.b11 *= gauge_factor;

                            const atpair_t pair{atom_i, atom_j};
                            const auto offset_iter = target_pair_offsets.find(pair);
                            if (offset_iter == target_pair_offsets.end()) continue;
                            for (int iR = 0; iR != nR_this; ++iR)
                            {
                                const int index = pid * nR_max * 3 + iR * 3;
                                const Vector3_Order<int> R{Rs_all[index],
                                                           Rs_all[index + 1],
                                                           Rs_all[index + 2]};
                                const auto angle = -(k_for_phase * R) * TWO_PI;
                                const cplxdb phase{std::cos(angle), std::sin(angle)};
                                const cplxdb factor = star_factor * phase;
                                const ComplexMatrix *channel_blocks[4] = {
                                    &pair_out.b00, &pair_out.b01, &pair_out.b10, &pair_out.b11};
                                for (int s = 0; s != 4; ++s)
                                {
                                    const std::size_t block_offset =
                                        (static_cast<std::size_t>(s) * nR_this + iR)
                                            * block_size_total
                                        + offset_iter->second;
                                    const auto &block = *channel_blocks[s];
                                    for (int i = 0; i != block.nr; ++i)
                                    {
                                        for (int j = 0; j != block.nc; ++j)
                                        {
                                            buffer[block_offset + static_cast<std::size_t>(i) * n_J + j] +=
                                                factor * block(i, j);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Cell and k-point counts have already been reduced; agree on
            // scaling failures before the Fourier-result reduction below.
            finish_gf_scaling_status(global_scaling_ok, global_scaling_error,
                                     kblacs_ctxt.comm_global_h);
            const int packed_count = static_cast<int>(4 * count);
            if (kblacs_ctxt.comm_kpoint_h.myid == pid)
            {
                kblacs_ctxt.comm_kpoint_h.reduce(
                    MPI_IN_PLACE, buffer.data(), packed_count, pid, MPI_SUM);
                for (int iR = 0; iR != nR_this; ++iR)
                {
                    const int index = pid * nR_max * 3 + iR * 3;
                    const Vector3_Order<int> R{Rs_all[index],
                                               Rs_all[index + 1],
                                               Rs_all[index + 2]};
                    auto &blocks = gf.at(tau).at(R);
                    Matz *channel_mats[4] = {&blocks.b00, &blocks.b01, &blocks.b10, &blocks.b11};
                    for (int s = 0; s != 4; ++s)
                    {
                        ap_p_map<Matz> gf_ap;
                        const std::size_t R_offset =
                            (static_cast<std::size_t>(s) * nR_this + iR) * block_size_total;
                        for (const auto &pair : target_sched.atpairs)
                        {
                            const auto n_I = atbasis_wfc.get_atom_nb(pair.first);
                            const auto n_J = atbasis_wfc.get_atom_nb(pair.second);
                            Matz block(n_I, n_J, MAJOR::COL);
                            const std::size_t block_offset =
                                R_offset + target_pair_offsets.at(pair);
                            for (std::size_t i = 0; i != n_I; ++i)
                            {
                                for (std::size_t j = 0; j != n_J; ++j)
                                {
                                    block(i, j) = buffer[block_offset + i * n_J + j];
                                }
                            }
                            gf_ap[pair] = std::move(block);
                        }
                        auto &mat = *channel_mats[s];
                        mat = C_ZERO;
                        fill_local_mat_from_ap_dist_scheduler(
                            mat, gf_ap, target_sched, atbasis_wfc, atbasis_wfc, desc_dm);
                    }
                }
            }
            else
            {
                kblacs_ctxt.comm_kpoint_h.reduce(
                    buffer.data(), buffer.data(), packed_count, pid, MPI_SUM);
            }
        }
    }

    return gf;
}

std::map<double, std::map<Vector3_Order<int>, Matz>>
extract_spinor_gf_block_kblacs(
    std::map<double, std::map<Vector3_Order<int>, SpinorBlocks4<Matz>>>&& gf_spinor,
    const int ispinor_bra, const int ispinor_ket)
{
    if (ispinor_bra < 0 || ispinor_bra > 1 || ispinor_ket < 0 || ispinor_ket > 1)
    {
        throw LIBRPA_RUNTIME_ERROR("spinor Green's-function block index out of range");
    }
    std::map<double, std::map<Vector3_Order<int>, Matz>> gf_block;
    for (auto &tau_entry : gf_spinor)
    {
        auto &gf_R = gf_block[tau_entry.first];
        for (auto &R_entry : tau_entry.second)
        {
            auto &blocks = R_entry.second;
            if (ispinor_bra == 0 && ispinor_ket == 0) gf_R[R_entry.first] = std::move(blocks.b00);
            else if (ispinor_bra == 0 && ispinor_ket == 1) gf_R[R_entry.first] = std::move(blocks.b01);
            else if (ispinor_bra == 1 && ispinor_ket == 0) gf_R[R_entry.first] = std::move(blocks.b10);
            else gf_R[R_entry.first] = std::move(blocks.b11);
        }
    }
    return gf_block;
}

std::map<Vector3_Order<int>, SpinorBlocks4<Matz>>
get_symmetry_restored_dmat_cplx_Rs_kblacs_para_spinor(
    int ispin, const MeanField &mf, const std::vector<Vector3_Order<double>> &kfrac_list,
    const std::vector<Vector3_Order<int>> &Rs, const KPointBlacsParallelContext &kblacs_ctxt,
    const ArrayDesc &desc_wfc, const ArrayDesc &desc_dm, const SymmetryContext &symmetry_context,
    const PeriodicBoundaryData &pbc, const AtomicBasis &atbasis_wfc)
{
    global::profiler.start(__FUNCTION__);

    if (!kblacs_ctxt.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("KPointBlacsParallelContext is not initialized");

    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    const int n_kpoints = mf.get_n_kpoints();
    if (mf.get_n_spinor() != 2)
        throw LIBRPA_RUNTIME_ERROR("spinor k-BLACS density-matrix restore requires n_spinor == 2");
    if (static_cast<int>(kfrac_list.size()) != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point fractional coordinate list has inconsistent size");
    if (kblacs_ctxt.n_kpoints() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent number of k-points");
    if (!desc_wfc.is_initialized() || !desc_dm.is_initialized())
        throw LIBRPA_RUNTIME_ERROR("BLACS array descriptors are not initialized");
    if (desc_wfc.m() != n_aos || desc_wfc.n() != n_states)
        throw LIBRPA_RUNTIME_ERROR("wave-function descriptor must be n_aos x n_states");
    if (desc_dm.m() != n_aos || desc_dm.n() != n_aos)
        throw LIBRPA_RUNTIME_ERROR("density-matrix descriptor must be n_aos x n_aos");
    if (desc_wfc.ictxt() != desc_dm.ictxt())
        throw LIBRPA_RUNTIME_ERROR(
            "wave-function and density-matrix descriptors must use the same BLACS context");

    const auto atom_nw = atbasis_wfc.get_atom_nb_map();
    const auto wfc_layouts =
        atbasis_wfc.has_l_shells()
            ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
            : std::vector<SpeciesBasisLayout>{};
    if (!can_restore_symmetry_kstar_meanfield(symmetry_context, wfc_layouts, mf, kfrac_list,
                                              atom_nw))
    {
        throw LIBRPA_RUNTIME_ERROR(
            "spinor k-BLACS density-matrix restore requires a restorable k-star context");
    }

    std::vector<int> n_Rs_all, Rs_all;
    int nR_max;
    collect_Rs(Rs, n_Rs_all, Rs_all, nR_max, kblacs_ctxt.comm_kpoint_h);

    std::map<Vector3_Order<int>, SpinorBlocks4<Matz>> dmat_Rs;
    for (const auto &R : Rs)
    {
        SpinorBlocks4<Matz> blocks;
        blocks.b00 = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
        blocks.b01 = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
        blocks.b10 = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
        blocks.b11 = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
        dmat_Rs.emplace(R, std::move(blocks));
    }
    if (nR_max == 0)
    {
        global::profiler.stop(__FUNCTION__);
        return dmat_Rs;
    }

    const auto target_pair_distribution =
        get_balanced_ap_distribution_for_consec_descriptor(atbasis_wfc, atbasis_wfc, desc_dm, true);
    IndexScheduler target_sched;
    target_sched.init(target_pair_distribution, atbasis_wfc, atbasis_wfc, desc_dm, false);

    std::set<atpair_t> target_pairs_local_set(target_sched.atpairs.cbegin(),
                                              target_sched.atpairs.cend());
    std::map<atpair_t, std::size_t> target_pair_offsets;
    std::size_t block_size_total = 0;
    for (const auto &pair : target_sched.atpairs)
    {
        target_pair_offsets[pair] = block_size_total;
        block_size_total +=
            atbasis_wfc.get_atom_nb(pair.first) * atbasis_wfc.get_atom_nb(pair.second);
    }

    const size_t wfc_size_loc = static_cast<size_t>(desc_wfc.m_loc()) * desc_wfc.n_loc();
    if (block_size_total > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 4)
        throw LIBRPA_RUNTIME_ERROR(
            "local symmetry-restored density-matrix block is too large for MPI collectives");

    Matz scaled_wfc_ket(desc_wfc.m_loc(), desc_wfc.n_loc(), MAJOR::COL);
    // Zero stand-in for a missing (bra, ket) wfc channel: keeps the pgemm
    // collective intact while contributing a zero source block.
    Matz zero_wfc_stand_in(desc_wfc.m_loc(), desc_wfc.n_loc(), MAJOR::COL);
    zero_wfc_stand_in = C_ZERO;
    auto wfc_gemm_workspace = create_wfc_gemm_workspace(desc_wfc, desc_dm, kblacs_ctxt.blacs_h);
    const auto &iks_local = kblacs_ctxt.kpoints_local();
    const int nk_local = iks_local.size();
    int nk_sum = 0;
    MPI_Allreduce(&nk_local, &nk_sum, 1, mpi_datatype<int>::value, MPI_SUM,
                  kblacs_ctxt.comm_kpoint_h.comm);
    if (nk_sum != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent k-point distribution");

    const double occ_thres = 1e-4 / n_kpoints;
    const double scale_spin = 0.5 * mf.get_n_spins() * mf.get_n_spinor();
    const auto member_kfrac_targets =
        build_symmetry_kstar_member_kfrac_targets(symmetry_context, pbc);

    // Identity orbital action for the per-atom-pair kernel call: the spatial
    // rotation is applied per channel beforehand, so the kernel only performs
    // the SU(2) mixing and the Theta remap.
    const auto identity_orbit = [](std::size_t spatial_id, const ComplexMatrix &block)
    {
        (void)spatial_id;
        return block;
    };

    for (int pid = 0; pid != kblacs_ctxt.comm_kpoint_h.nprocs; ++pid)
    {
        const int nR_this = n_Rs_all[pid];
        if (nR_this < 1) continue;

        const std::size_t count = static_cast<std::size_t>(nR_this) * block_size_total;
        if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 4)
        {
            throw LIBRPA_RUNTIME_ERROR(
                "local symmetry-restored density-matrix block is too large for MPI collectives");
        }
        // Four channels packed channel-major into one buffer: the reduce
        // rounds are unchanged from the scalar path.
        std::vector<cplxdb> buffer(4 * count, C_ZERO);

        for (int ik_local = 0; ik_local != nk_local; ++ik_local)
        {
            const int ik = iks_local[ik_local];
            const auto &k_ibz = kfrac_list[static_cast<std::size_t>(ik)];
            const auto &star = find_symmetry_kstar_for_ibz_kpoint(symmetry_context, k_ibz);
            const auto star_factor = 1.0 / static_cast<double>(star.members.size());

            int nocc = 0;
            std::vector<double> weights;
            weights.reserve(n_states);
            for (; nocc != n_states; ++nocc)
            {
                const double weight = mf.get_weight()[ispin](ik, nocc) * scale_spin;
                if (weight < occ_thres) break;
                weights.push_back(weight);
            }

            // Four source blocks D^{ab}(k_ibz), zero-filled when a (bra, ket)
            // wfc channel is missing. pgemm is collective over the k-group
            // BLACS grid, so it is called unconditionally with a zero
            // stand-in block; spinor zero-fill must not break the collective.
            Matz dmat_k[4];
            for (int s = 0; s != 4; ++s)
            {
                dmat_k[s] = Matz(desc_dm.m_loc(), desc_dm.n_loc(), MAJOR::COL);
                dmat_k[s] = C_ZERO;
                const int ispinor_bra = s / 2;
                const int ispinor_ket = s % 2;
                const auto *wfc_bra = mf.find_wfc(ispin, ispinor_bra, ik);
                const auto *wfc_ket = mf.find_wfc(ispin, ispinor_ket, ik);
                if (wfc_bra != nullptr && static_cast<size_t>(wfc_bra->size) != wfc_size_loc)
                    throw LIBRPA_RUNTIME_ERROR(
                        "wave-function bra block size is inconsistent with descriptor");
                if (wfc_ket != nullptr && static_cast<size_t>(wfc_ket->size) != wfc_size_loc)
                    throw LIBRPA_RUNTIME_ERROR(
                        "wave-function ket block size is inconsistent with descriptor");

                scaled_wfc_ket = C_ZERO;
                if (wfc_ket != nullptr && wfc_size_loc > 0)
                    std::memcpy(scaled_wfc_ket.ptr(), wfc_ket->c, wfc_size_loc * sizeof(cplxdb));
                const int wfc_m_loc = desc_wfc.m_loc();
                std::vector<char> scale_wfc_col(desc_wfc.n_loc(), false);
                std::vector<double> wfc_col_scale(desc_wfc.n_loc(), 1.0);
                for (int jloc = 0; jloc != desc_wfc.n_loc(); ++jloc)
                {
                    const int jglob = desc_wfc.indx_l2g_c(jloc);
                    if (jglob < 0 || jglob >= nocc) continue;
                    scale_wfc_col[jloc] = true;
                    wfc_col_scale[jloc] = weights[jglob];
                }
#pragma omp parallel for schedule(static) if (wfc_size_loc > 4096)
                for (size_t i = 0; i < wfc_size_loc; ++i)
                {
                    const int jloc = static_cast<int>(i / wfc_m_loc);
                    if (scale_wfc_col[jloc]) scaled_wfc_ket.ptr()[i] *= wfc_col_scale[jloc];
                }

                if (nocc > 0)
                {
                    const cplxdb *wfc_bra_ptr =
                        wfc_bra == nullptr ? zero_wfc_stand_in.ptr() : wfc_bra->c;
                    pgemm_wfc_scaled_wfc_h(n_aos, nocc, wfc_bra_ptr, scaled_wfc_ket.ptr(),
                                           {ispin, ispinor_bra, ik}, desc_wfc,
                                           wfc_gemm_workspace, dmat_k[s], desc_dm,
                                           kblacs_ctxt.blacs_h);
                }
            }

            wfc_gemm_workspace.release_device_buffers();
            for (std::size_t imember = 0; imember != star.members.size(); ++imember)
            {
                const auto &member = star.members[imember];
                const auto &op =
                    resolve_symmetry_kstar_member_spin_operation(symmetry_context, member);
                const Vector3_Order<double> *k_bz_target = nullptr;
                if (!member_kfrac_targets.empty() &&
                    static_cast<std::size_t>(ik) < member_kfrac_targets.size() &&
                    imember < member_kfrac_targets[static_cast<std::size_t>(ik)].size())
                {
                    k_bz_target = &member_kfrac_targets[static_cast<std::size_t>(ik)][imember];
                }
                const auto &k_for_phase = k_bz_target == nullptr ? member.k_bz : *k_bz_target;

                // Spatial part only: time reversal is suppressed here and
                // applied by the kernel remap; gauge phases are excluded and
                // applied after the kernel as plain unitary factors.
                SymmetryKStarMember spatial_member = member;
                spatial_member.time_reversal = false;
                const auto source_pair_requests = build_source_pair_requests(
                    target_pair_distribution, member, atbasis_wfc.n_atoms);
                const auto gauge_phases = build_symmetry_kstar_member_target_gauge_phases(
                    symmetry_context, member, atom_nw.size(), k_bz_target);

                symmetry_atom_block_matrix_map_t rotated[4];
                for (int s = 0; s != 4; ++s)
                {
                    const auto source_pair_mats = get_ap_map_from_blacs_dist(
                        dmat_k[s], source_pair_requests, atbasis_wfc, atbasis_wfc, desc_dm);
                    symmetry_atom_block_matrix_map_t source_blocks;
                    for (const auto &[pair, mat] : source_pair_mats)
                    {
                        source_blocks[pair.first][pair.second] = matz_to_complex_matrix(mat);
                    }
                    rotated[s] = rotate_symmetry_kspace_operator_blocks(
                        symmetry_context, wfc_layouts, spatial_member, source_blocks, atom_nw,
                        k_ibz, false, &target_pairs_local_set, nullptr);
                }

                for (const auto &atom_i_blocks : rotated[0])
                {
                    const auto atom_i = atom_i_blocks.first;
                    const auto n_I = atbasis_wfc.get_atom_nb(atom_i);
                    for (const auto &atom_j_block : atom_i_blocks.second)
                    {
                        const auto atom_j = atom_j_block.first;
                        const auto n_J = atbasis_wfc.get_atom_nb(atom_j);
                        // Union of the four channel block key sets, zero-filled
                        // per channel: a pair present in only some channels must
                        // not drop out of the joint kernel.
                        const SpinorBlocks4<ComplexMatrix> pair_in{
                            get_block_or_zero(rotated[0], atom_i, atom_j, n_I, n_J),
                            get_block_or_zero(rotated[1], atom_i, atom_j, n_I, n_J),
                            get_block_or_zero(rotated[2], atom_i, atom_j, n_I, n_J),
                            get_block_or_zero(rotated[3], atom_i, atom_j, n_I, n_J),
                        };
                        auto pair_out = transform_spinor_bilinear(
                            op, pair_in, identity_orbit, BilinearConvention::SourceToTarget_DXDdag);
                        const auto gauge_factor =
                            gauge_phases[atom_i] * std::conj(gauge_phases[atom_j]);
                        pair_out.b00 *= gauge_factor;
                        pair_out.b01 *= gauge_factor;
                        pair_out.b10 *= gauge_factor;
                        pair_out.b11 *= gauge_factor;

                        const atpair_t pair{atom_i, atom_j};
                        const auto offset_iter = target_pair_offsets.find(pair);
                        if (offset_iter == target_pair_offsets.end()) continue;
                        for (int iR = 0; iR != nR_this; ++iR)
                        {
                            const int index = pid * nR_max * 3 + iR * 3;
                            const Vector3_Order<int> R{Rs_all[index], Rs_all[index + 1],
                                                       Rs_all[index + 2]};
                            const auto angle = -(k_for_phase * R) * TWO_PI;
                            const cplxdb phase{std::cos(angle), std::sin(angle)};
                            const cplxdb factor = star_factor * phase;
                            const ComplexMatrix *channel_blocks[4] = {&pair_out.b00, &pair_out.b01,
                                                                      &pair_out.b10, &pair_out.b11};
                            for (int s = 0; s != 4; ++s)
                            {
                                const std::size_t block_offset =
                                    (static_cast<std::size_t>(s) * nR_this + iR) *
                                        block_size_total +
                                    offset_iter->second;
                                const auto &block = *channel_blocks[s];
                                for (int i = 0; i != block.nr; ++i)
                                {
                                    for (int j = 0; j != block.nc; ++j)
                                    {
                                        buffer[block_offset + static_cast<std::size_t>(i) * n_J +
                                               j] += factor * block(i, j);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        const int packed_count = static_cast<int>(4 * count);
        if (kblacs_ctxt.comm_kpoint_h.myid == pid)
        {
            kblacs_ctxt.comm_kpoint_h.reduce(MPI_IN_PLACE, buffer.data(), packed_count, pid,
                                             MPI_SUM);
            for (int iR = 0; iR != nR_this; ++iR)
            {
                const int index = pid * nR_max * 3 + iR * 3;
                const Vector3_Order<int> R{Rs_all[index], Rs_all[index + 1], Rs_all[index + 2]};
                auto &blocks = dmat_Rs.at(R);
                Matz *channel_mats[4] = {&blocks.b00, &blocks.b01, &blocks.b10, &blocks.b11};
                for (int s = 0; s != 4; ++s)
                {
                    ap_p_map<Matz> dmat_ap;
                    const std::size_t R_offset =
                        (static_cast<std::size_t>(s) * nR_this + iR) * block_size_total;
                    for (const auto &pair : target_sched.atpairs)
                    {
                        const auto n_I = atbasis_wfc.get_atom_nb(pair.first);
                        const auto n_J = atbasis_wfc.get_atom_nb(pair.second);
                        Matz block(n_I, n_J, MAJOR::COL);
                        const std::size_t block_offset = R_offset + target_pair_offsets.at(pair);
                        for (std::size_t i = 0; i != n_I; ++i)
                        {
                            for (std::size_t j = 0; j != n_J; ++j)
                            {
                                block(i, j) = buffer[block_offset + i * n_J + j];
                            }
                        }
                        dmat_ap[pair] = std::move(block);
                    }
                    auto &mat = *channel_mats[s];
                    mat = C_ZERO;
                    fill_local_mat_from_ap_dist_scheduler(mat, dmat_ap, target_sched, atbasis_wfc,
                                                          atbasis_wfc, desc_dm);
                }
            }
        }
        else
        {
            kblacs_ctxt.comm_kpoint_h.reduce(buffer.data(), buffer.data(), packed_count, pid,
                                             MPI_SUM);
        }
    }

    global::profiler.stop(__FUNCTION__);
    return dmat_Rs;
}

namespace
{
bool collective_tetrahedron_flag(const MpiCommHandler &comm_h, bool (*query)(), const char *name)
{
    comm_h.check_initialized();
    int val = 0;
    int err = 0;
    std::string msg;
    try
    {
        val = query() ? 1 : 0;
    }
    catch (const std::exception &caught)
    {
        err = 1;
        msg = caught.what();
    }
    int state[3]{err, val, -val};
    MPI_Allreduce(MPI_IN_PLACE, state, 3, MPI_INT, MPI_MAX, comm_h.comm);
    if (state[0] != 0)
        throw std::invalid_argument(msg.empty()
                                        ? (std::string(name) + " failed on another MPI rank")
                                        : msg);
    const int val_max = state[1];
    const int val_min = -state[2];
    if (val_min != val_max)
        throw std::invalid_argument(std::string(name) + " setting differs between MPI ranks");
    return val_max != 0;
}
}  // namespace

bool collective_tetrahedron_full_gw_requested(const MpiCommHandler &comm_h)
{
    return collective_tetrahedron_flag(comm_h, &tetrahedron_full_gw_requested,
                                       "tetra_full_gw");
}

bool collective_tetrahedron_source_g_requested(const MpiCommHandler &comm_h)
{
    return collective_tetrahedron_flag(comm_h, &tetrahedron_source_g_requested,
                                       "tetra_source_g");
}

bool thermal_gf_all_times_are_real(
    const MpiCommHandler &comm_h,
    const MeanField &mf,
    const PeriodicBoundaryData &pbc,
    const SymmetryContext &symmetry_context,
    const bool use_symmetry_context,
    const AtomicBasis &atbasis_wfc,
    const std::vector<Vector3_Order<double>> &kfrac_list,
    const std::vector<double> &all_taus,
    const std::vector<bool> &band_mask)
{
    const bool tetra_source_g = collective_tetrahedron_source_g_requested(comm_h);
    const auto &fd = mf.get_fermi_dirac_reference();
    if (mf.get_n_spinor() != 1 || mf.get_n_spins() <= 0 || mf.get_n_bands() <= 0 ||
        mf.get_n_aos() <= 0 || !fd.enabled || !std::isfinite(fd.kbt_ha) || fd.kbt_ha <= 0.0 ||
        all_taus.empty() || tetra_source_g ||
        kfrac_list.size() != static_cast<std::size_t>(mf.get_n_kpoints()) ||
        (!band_mask.empty() && band_mask.size() != static_cast<std::size_t>(mf.get_n_bands())))
    {
        return false;
    }
    // Reject tau == 0.0 (where green_spectral_amplitude switches to wg) and nonfinite taus.
    for (const double tau : all_taus)
    {
        if (!std::isfinite(tau) || tau == 0.0) return false;
    }

    double r_max = 1.0;
    for (const auto &R : pbc.Rlist)
    {
        const double l1 = static_cast<double>(std::abs(R.x) + std::abs(R.y) + std::abs(R.z));
        if (l1 > r_max) r_max = l1;
    }
    const double k_tol = 1.0e-12 / (TWO_PI * r_max);
    const auto frac_zero = [](double x, double tol) -> bool {
        return std::abs(x - std::round(x)) <= tol;
    };

    const auto check_full_k_projectors =
        [&](const MeanField &check_mf,
            const std::vector<Vector3_Order<double>> &check_kfracs) -> bool
    {
        const std::size_t nk = check_kfracs.size();
        const int ns = check_mf.get_n_spins();
        const int nb = check_mf.get_n_bands();
        const int nao = check_mf.get_n_aos();
        const std::size_t n_taus = all_taus.size();
        if (nk == 0 || static_cast<std::size_t>(check_mf.get_n_kpoints()) != nk) return false;
        constexpr std::size_t kIntMax =
            static_cast<std::size_t>(std::numeric_limits<int>::max());
        if (static_cast<std::size_t>(ns) > kIntMax / n_taus ||
            static_cast<std::size_t>(ns) * n_taus > kIntMax / static_cast<std::size_t>(nao))
        {
            return false;
        }

        // Require finite k-coordinates and bijective k <-> -k (mod Z^3) pairing with no duplicates.
        for (std::size_t i = 0; i < nk; ++i)
        {
            if (!std::isfinite(check_kfracs[i].x) || !std::isfinite(check_kfracs[i].y) ||
                !std::isfinite(check_kfracs[i].z))
            {
                return false;
            }
            for (std::size_t j = i + 1; j < nk; ++j)
            {
                if (frac_zero(check_kfracs[i].x - check_kfracs[j].x, 1.0e-9) &&
                    frac_zero(check_kfracs[i].y - check_kfracs[j].y, 1.0e-9) &&
                    frac_zero(check_kfracs[i].z - check_kfracs[j].z, 1.0e-9))
                {
                    return false;
                }
            }
        }
        std::vector<int> partner(nk, -1);
        for (std::size_t i = 0; i < nk; ++i)
        {
            int found = -1;
            for (std::size_t j = 0; j < nk; ++j)
            {
                if (frac_zero(check_kfracs[i].x + check_kfracs[j].x, k_tol) &&
                    frac_zero(check_kfracs[i].y + check_kfracs[j].y, k_tol) &&
                    frac_zero(check_kfracs[i].z + check_kfracs[j].z, k_tol))
                {
                    if (found >= 0) return false;
                    found = static_cast<int>(j);
                }
            }
            if (found < 0) return false;
            partner[i] = found;
        }
        std::vector<std::pair<int, int>> pairs;
        pairs.reserve(nk);
        for (std::size_t i = 0; i < nk; ++i)
        {
            const int j = partner[i];
            if (partner[static_cast<std::size_t>(j)] != static_cast<int>(i)) return false;
            if (static_cast<int>(i) <= j) pairs.emplace_back(static_cast<int>(i), j);
        }

        const std::size_t n_pairs = pairs.size();
        const std::size_t total_tasks = static_cast<std::size_t>(ns) * n_pairs;
        const double inv_nk = 1.0 / static_cast<double>(nk);
        const std::size_t st_count = static_cast<std::size_t>(ns) * n_taus;
        const std::size_t nao_sz = static_cast<std::size_t>(nao);
        const std::size_t nb_sz = static_cast<std::size_t>(nb);
        std::vector<double> im_bound(st_count, 0.0);
        std::vector<double> amp_max_sum(st_count, 0.0);
        std::vector<double> basis_cond_sum(static_cast<std::size_t>(ns), 0.0);
        std::vector<double> diag_sum(st_count * nao_sz, 0.0);
        int local_ok = 1;

        const auto &eskb = check_mf.get_eigenvals();
        const cplxdb c_one{1.0, 0.0};
        const cplxdb c_zero{0.0, 0.0};
        std::vector<std::size_t> my_tasks;
        for (std::size_t task = static_cast<std::size_t>(comm_h.myid); task < total_tasks;
             task += static_cast<std::size_t>(comm_h.nprocs))
        {
            my_tasks.push_back(task);
        }

#pragma omp parallel if (my_tasks.size() > 1)
        {
            std::vector<double> thr_im_bound(st_count, 0.0);
            std::vector<double> thr_amp_max(st_count, 0.0);
            std::vector<double> thr_basis_cond(static_cast<std::size_t>(ns), 0.0);
            std::vector<double> thr_diag_sum(st_count * nao_sz, 0.0);
            std::vector<double> amps_k(n_taus * nb_sz, 0.0);
            std::vector<double> amps_bar(n_taus * nb_sz, 0.0);
            std::vector<double> amax_k(n_taus, 0.0);
            std::vector<double> amax_bar(n_taus, 0.0);
            std::vector<double> col_sq(nao_sz, 0.0);
            std::vector<cplxdb> scaled_cm(nao_sz * nb_sz);
            std::vector<cplxdb> g_k(nao_sz * nao_sz);
            std::vector<cplxdb> g_bar(nao_sz * nao_sz);
            int thr_ok = 1;

#pragma omp for schedule(dynamic)
            for (std::size_t idx_t = 0; idx_t < my_tasks.size(); ++idx_t)
            {
                if (!thr_ok) continue;
                const std::size_t task = my_tasks[idx_t];
                const int ispin = static_cast<int>(task / n_pairs);
                const auto [ik, ik_bar] = pairs[task % n_pairs];
                const ComplexMatrix *wfc_k = check_mf.find_wfc(ispin, 0, ik);
                const ComplexMatrix *wfc_bar = check_mf.find_wfc(ispin, 0, ik_bar);
                if (!wfc_k || !wfc_bar || wfc_k->nr != nb || wfc_k->nc != nao || !wfc_k->c ||
                    wfc_bar->nr != nb || wfc_bar->nc != nao || !wfc_bar->c)
                {
                    thr_ok = 0;
                    continue;
                }

                const auto dx = check_kfracs[static_cast<std::size_t>(ik)].x +
                                check_kfracs[static_cast<std::size_t>(ik_bar)].x;
                const auto dy = check_kfracs[static_cast<std::size_t>(ik)].y +
                                check_kfracs[static_cast<std::size_t>(ik_bar)].y;
                const auto dz = check_kfracs[static_cast<std::size_t>(ik)].z +
                                check_kfracs[static_cast<std::size_t>(ik_bar)].z;
                const double delta_k =
                    std::max(std::abs(dx - std::round(dx)),
                             std::max(std::abs(dy - std::round(dy)), std::abs(dz - std::round(dz))));

                double max_col_sq_k = 0.0;
                double max_col_sq_bar = 0.0;
                const int n_sides = (ik == ik_bar) ? 1 : 2;
                for (int side = 0; side < n_sides && thr_ok; ++side)
                {
                    const int side_k = (side == 0) ? ik : ik_bar;
                    const ComplexMatrix &wfc = (side == 0) ? *wfc_k : *wfc_bar;
                    auto &amps_side = (side == 0) ? amps_k : amps_bar;
                    auto &amax_side = (side == 0) ? amax_k : amax_bar;
                    std::fill(amps_side.begin(), amps_side.end(), 0.0);
                    std::fill(amax_side.begin(), amax_side.end(), 0.0);
                    std::fill(col_sq.begin(), col_sq.end(), 0.0);

                    for (int ib = 0; ib < nb; ++ib)
                    {
                        if (!std::isfinite(eskb[ispin](side_k, ib)))
                        {
                            thr_ok = 0;
                            break;
                        }
                        const cplxdb *row = wfc.c + static_cast<std::size_t>(ib) * nao_sz;
                        const bool active =
                            band_mask.empty() || band_mask[static_cast<std::size_t>(ib)];
                        for (std::size_t a = 0; a < nao_sz; ++a)
                        {
                            if (!std::isfinite(row[a].real()) || !std::isfinite(row[a].imag()))
                            {
                                thr_ok = 0;
                                break;
                            }
                            if (active) col_sq[a] += std::norm(row[a]);
                        }
                        if (!thr_ok || !active) continue;

                        for (std::size_t it = 0; it < n_taus; ++it)
                        {
                            const double amp = check_mf.green_spectral_amplitude(
                                ispin, side_k, ib, all_taus[it], 1.0);
                            if (!std::isfinite(amp))
                            {
                                thr_ok = 0;
                                break;
                            }
                            amps_side[it * nb_sz + static_cast<std::size_t>(ib)] = amp;
                            const double abs_amp = std::abs(amp);
                            if (abs_amp > amax_side[it]) amax_side[it] = abs_amp;
                            const double weighted_amp = abs_amp * inv_nk;
                            double *diag_row =
                                thr_diag_sum.data() +
                                (static_cast<std::size_t>(ispin) * n_taus + it) * nao_sz;
                            for (std::size_t a = 0; a < nao_sz; ++a)
                                diag_row[a] += weighted_amp * std::norm(row[a]);
                        }
                        if (!thr_ok) break;
                    }
                    if (!thr_ok) break;
                    double side_col_max = 0.0;
                    for (std::size_t a = 0; a < nao_sz; ++a)
                    {
                        if (!std::isfinite(col_sq[a]))
                        {
                            thr_ok = 0;
                            break;
                        }
                        if (col_sq[a] > side_col_max) side_col_max = col_sq[a];
                    }
                    if (side == 0)
                        max_col_sq_k = side_col_max;
                    else
                        max_col_sq_bar = side_col_max;
                }
                if (!thr_ok) continue;

                thr_basis_cond[static_cast<std::size_t>(ispin)] +=
                    inv_nk * (max_col_sq_k + (ik != ik_bar ? max_col_sq_bar : 0.0));
                for (std::size_t it = 0; it < n_taus; ++it)
                {
                    const std::size_t st = static_cast<std::size_t>(ispin) * n_taus + it;
                    thr_amp_max[st] +=
                        inv_nk * (amax_k[it] + (ik != ik_bar ? amax_bar[it] : 0.0));

                    if (amax_k[it] == 0.0)
                    {
                        std::fill(g_k.begin(), g_k.end(), c_zero);
                    }
                    else
                    {
                        const double *ak = amps_k.data() + it * nb_sz;
                        for (std::size_t ib = 0; ib < nb_sz; ++ib)
                        {
                            const double sc = ak[ib];
                            const cplxdb *src_col = wfc_k->c + ib * nao_sz;
                            cplxdb *dst_col = scaled_cm.data() + ib * nao_sz;
                            if (sc == 0.0)
                                std::fill_n(dst_col, nao_sz, c_zero);
                            else
                                for (std::size_t a = 0; a < nao_sz; ++a) dst_col[a] = sc * src_col[a];
                        }
                        LapackConnector::gemm_f('N', 'C', nao, nao, nb, c_one, scaled_cm.data(),
                                                nao, wfc_k->c, nao, c_zero, g_k.data(), nao);
                    }

                    double pair_err = 0.0;
                    if (ik == ik_bar)
                    {
                        double g_abs_max = 0.0;
                        for (std::size_t idx = 0; idx < nao_sz * nao_sz; ++idx)
                        {
                            pair_err = std::max(pair_err, std::abs(g_k[idx].imag()));
                            g_abs_max = std::max(g_abs_max, std::abs(g_k[idx]));
                        }
                        pair_err += PI * r_max * delta_k * g_abs_max;
                    }
                    else
                    {
                        if (amax_bar[it] == 0.0)
                        {
                            std::fill(g_bar.begin(), g_bar.end(), c_zero);
                        }
                        else
                        {
                            const double *ab = amps_bar.data() + it * nb_sz;
                            for (std::size_t ib = 0; ib < nb_sz; ++ib)
                            {
                                const double sc = ab[ib];
                                const cplxdb *src_col = wfc_bar->c + ib * nao_sz;
                                cplxdb *dst_col = scaled_cm.data() + ib * nao_sz;
                                if (sc == 0.0)
                                    std::fill_n(dst_col, nao_sz, c_zero);
                                else
                                    for (std::size_t a = 0; a < nao_sz; ++a)
                                        dst_col[a] = sc * src_col[a];
                            }
                            LapackConnector::gemm_f('N', 'C', nao, nao, nb, c_one,
                                                    scaled_cm.data(), nao, wfc_bar->c, nao, c_zero,
                                                    g_bar.data(), nao);
                        }
                        double g_bar_max = 0.0;
                        for (std::size_t idx = 0; idx < nao_sz * nao_sz; ++idx)
                        {
                            pair_err =
                                std::max(pair_err, std::abs(g_k[idx] - std::conj(g_bar[idx])));
                            g_bar_max = std::max(g_bar_max, std::abs(g_bar[idx]));
                        }
                        pair_err += TWO_PI * r_max * delta_k * g_bar_max;
                    }
                    if (!std::isfinite(pair_err))
                    {
                        thr_ok = 0;
                        break;
                    }
                    thr_im_bound[st] += inv_nk * pair_err;
                }
            }

#pragma omp critical
            {
                if (!thr_ok) local_ok = 0;
                for (std::size_t i = 0; i < st_count; ++i)
                {
                    im_bound[i] += thr_im_bound[i];
                    amp_max_sum[i] += thr_amp_max[i];
                }
                for (std::size_t i = 0; i < static_cast<std::size_t>(ns); ++i)
                    basis_cond_sum[i] += thr_basis_cond[i];
                for (std::size_t i = 0; i < thr_diag_sum.size(); ++i)
                    diag_sum[i] += thr_diag_sum[i];
            }
        }

        MPI_Allreduce(MPI_IN_PLACE, &local_ok, 1, MPI_INT, MPI_MIN, comm_h.comm);
        if (!local_ok) return false;
        MPI_Allreduce(MPI_IN_PLACE, im_bound.data(), static_cast<int>(im_bound.size()),
                      MPI_DOUBLE, MPI_SUM, comm_h.comm);
        MPI_Allreduce(MPI_IN_PLACE, amp_max_sum.data(), static_cast<int>(amp_max_sum.size()),
                      MPI_DOUBLE, MPI_SUM, comm_h.comm);
        MPI_Allreduce(MPI_IN_PLACE, basis_cond_sum.data(), static_cast<int>(basis_cond_sum.size()),
                      MPI_DOUBLE, MPI_SUM, comm_h.comm);
        MPI_Allreduce(MPI_IN_PLACE, diag_sum.data(), static_cast<int>(diag_sum.size()),
                      MPI_DOUBLE, MPI_SUM, comm_h.comm);

        for (int ispin = 0; ispin < ns; ++ispin)
        {
            std::vector<double> diag_scale(n_taus, 0.0);
            double global_diag_max = 0.0;
            for (std::size_t it = 0; it < n_taus; ++it)
            {
                const double *diag_row =
                    diag_sum.data() +
                    (static_cast<std::size_t>(ispin) * n_taus + it) * nao_sz;
                double row_max = 0.0;
                for (std::size_t a = 0; a < nao_sz; ++a) row_max = std::max(row_max, diag_row[a]);
                diag_scale[it] = row_max;
                global_diag_max = std::max(global_diag_max, row_max);
            }
            const double basis_cond = basis_cond_sum[static_cast<std::size_t>(ispin)];
            for (std::size_t it = 0; it < n_taus; ++it)
            {
                const std::size_t st = static_cast<std::size_t>(ispin) * n_taus + it;
                const double cond_scale = amp_max_sum[st] * basis_cond;
                const double scale =
                    std::max(std::max(diag_scale[it], cond_scale), 1.0e-15 * global_diag_max);
                if (!std::isfinite(im_bound[st]) || !std::isfinite(scale) ||
                    im_bound[st] > 1.0e-12 * scale)
                    return false;
            }
        }
        return true;
    };

    const auto atom_nw = atbasis_wfc.get_atom_nb_map();
    const auto wfc_layouts =
        atbasis_wfc.has_l_shells()
            ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
            : std::vector<SpeciesBasisLayout>{};
    const bool can_try_symmetry_kstar_restore = use_symmetry_context && !wfc_layouts.empty();
    const auto full_grid_kstar_representatives =
        can_try_symmetry_kstar_restore
            ? build_symmetry_full_grid_kstar_representative_indices(symmetry_context, kfrac_list)
            : symmetry_kstar_representative_indices_t{};
    const bool restore_symmetry_kstars_from_full_grid = !full_grid_kstar_representatives.empty();
    const bool restore_symmetry_kstars =
        can_try_symmetry_kstar_restore && !restore_symmetry_kstars_from_full_grid &&
        can_restore_symmetry_kstar_meanfield(symmetry_context, wfc_layouts, mf, kfrac_list, atom_nw);

    if (restore_symmetry_kstars)
    {
        // Certify on the exact member k-fraction targets and rotated wavefunctions used by
        // get_symmetry_restored_gf_cplx_imagtimes_Rs (not canonical pbc.kfrac_list_full),
        // so any rounded reciprocal-lattice distortion in latvec * member_q_bz_keys is caught.
        int expand_ok = 1;
        MeanField restored_mf;
        std::vector<Vector3_Order<double>> restored_kfracs;
        try
        {
            const std::size_t nk_full = symmetry_context.count_kstar_members();
            const int ns = mf.get_n_spins();
            const int nb = mf.get_n_bands();
            const int nao = mf.get_n_aos();
            if (nk_full == 0 ||
                nk_full > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            {
                expand_ok = 0;
            }
            else
            {
                const auto member_targets =
                    build_symmetry_kstar_member_kfrac_targets(symmetry_context, pbc);
                if (!member_targets.empty() && member_targets.size() != kfrac_list.size())
                    expand_ok = 0;
                restored_mf.set(ns, static_cast<int>(nk_full), nb, nao, 1);
                restored_mf.get_efermi() = mf.get_efermi();
                restored_mf.set_fermi_dirac_reference(fd);
                restored_kfracs.reserve(nk_full);
                int dst_k = 0;
                for (int ik_ibz = 0; ik_ibz < mf.get_n_kpoints() && expand_ok; ++ik_ibz)
                {
                    const auto &k_ibz = kfrac_list[static_cast<std::size_t>(ik_ibz)];
                    const auto &star = find_symmetry_kstar_for_ibz_kpoint(symmetry_context, k_ibz);
                    if (!member_targets.empty() &&
                        member_targets[static_cast<std::size_t>(ik_ibz)].size() !=
                            star.members.size())
                    {
                        expand_ok = 0;
                        break;
                    }
                    for (std::size_t im = 0; im < star.members.size() && expand_ok; ++im)
                    {
                        const auto &member = star.members[im];
                        const auto &k_target =
                            member_targets.empty()
                                ? member.k_bz
                                : member_targets[static_cast<std::size_t>(ik_ibz)][im];
                        restored_kfracs.push_back(k_target);
                        for (int spin = 0; spin < ns; ++spin)
                        {
                            const auto *w = mf.find_wfc(spin, 0, ik_ibz);
                            if (!w || w->nr != nb || w->nc != nao || !w->c)
                            {
                                expand_ok = 0;
                                break;
                            }
                            restored_mf.get_eigenvectors()[spin][0][dst_k] =
                                rotate_headwing_wfc_to_kstar_member(
                                    symmetry_context, member, wfc_layouts, atom_nw, k_ibz, *w,
                                    &k_target);
                            for (int ib = 0; ib < nb; ++ib)
                                restored_mf.get_eigenvals()[spin](dst_k, ib) =
                                    mf.get_eigenvals()[spin](ik_ibz, ib);
                        }
                        ++dst_k;
                    }
                }
                if (expand_ok && static_cast<std::size_t>(dst_k) != nk_full) expand_ok = 0;
            }
        }
        catch (...)
        {
            expand_ok = 0;
        }
        MPI_Allreduce(MPI_IN_PLACE, &expand_ok, 1, MPI_INT, MPI_MIN, comm_h.comm);
        if (!expand_ok) return false;
        return check_full_k_projectors(restored_mf, restored_kfracs);
    }

    if (!check_full_k_projectors(mf, kfrac_list)) return false;

    if (restore_symmetry_kstars_from_full_grid)
    {
        // Full-grid k-star restore can substitute rotated representative wavefunctions when
        // they agree within 1e-6. Certify the rotated full-grid meanfield on the exact member
        // target coordinates as well so real tensors are never selected if symmetry restoration
        // introduces a complex gauge or distorted k-target phase.
        int rep_ok = 1;
        MeanField rep_mf;
        std::vector<Vector3_Order<double>> rep_kfracs;
        try
        {
            const int nk_full = static_cast<int>(kfrac_list.size());
            const int ns = mf.get_n_spins();
            const int nb = mf.get_n_bands();
            const int nao = mf.get_n_aos();
            rep_mf.set(ns, nk_full, nb, nao, 1);
            rep_mf.get_efermi() = mf.get_efermi();
            rep_mf.set_fermi_dirac_reference(fd);
            rep_kfracs.resize(static_cast<std::size_t>(nk_full));
            const auto member_targets =
                build_symmetry_full_grid_kstar_member_kfrac_targets(symmetry_context, kfrac_list);
            std::vector<char> filled(static_cast<std::size_t>(nk_full), 0);
            for (std::size_t ist = 0; ist < symmetry_context.kstars.size(); ++ist)
            {
                const int ik_rep = full_grid_kstar_representatives[ist];
                const auto &star = symmetry_context.kstars[ist];
                for (std::size_t im = 0; im < star.members.size(); ++im)
                {
                    const auto &member = star.members[im];
                    const auto &k_target = member_targets[ist][im];
                    const int target =
                        fold_fractional_kpoint_to_targets(k_target, kfrac_list, 1.0e-8)
                            .target_k_index;
                    if (target < 0 || filled[static_cast<std::size_t>(target)])
                    {
                        rep_ok = 0;
                        break;
                    }
                    filled[static_cast<std::size_t>(target)] = 1;
                    rep_kfracs[static_cast<std::size_t>(target)] = k_target;
                    for (int spin = 0; spin < ns; ++spin)
                    {
                        const auto *w = mf.find_wfc(spin, 0, ik_rep);
                        if (!w || w->nr != nb || w->nc != nao || !w->c)
                        {
                            rep_ok = 0;
                            break;
                        }
                        rep_mf.get_eigenvectors()[spin][0][target] =
                            rotate_headwing_wfc_to_kstar_member(
                                symmetry_context, member, wfc_layouts, atom_nw, kfrac_list[ik_rep],
                                *w, &k_target);
                        for (int ib = 0; ib < nb; ++ib)
                            rep_mf.get_eigenvals()[spin](target, ib) =
                                mf.get_eigenvals()[spin](ik_rep, ib);
                    }
                    if (!rep_ok) break;
                }
                if (!rep_ok) break;
            }
            if (rep_ok && std::find(filled.begin(), filled.end(), 0) != filled.end()) rep_ok = 0;
        }
        catch (...)
        {
            rep_ok = 0;
        }
        MPI_Allreduce(MPI_IN_PLACE, &rep_ok, 1, MPI_INT, MPI_MIN, comm_h.comm);
        if (!rep_ok) return false;
        return check_full_k_projectors(rep_mf, rep_kfracs);
    }

    return true;
}
}
