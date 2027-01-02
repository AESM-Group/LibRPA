#include "../math/spatial_fft.h"
#include "dielecmodel.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <utility>
#include <valarray>

#include "../math/fitting.h"
#include "../math/interpolate.h"
#include "../math/lebedev_laikov.h"
#include "../math/matrix_m.h"
#include "../math/utils_matrix_mpi.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../math/vec.h"
#include "../mpi/base_blacs.h"
#include "../utils/constants.h"
#include "../utils/error.h"
#include "../utils/libri_utils.h"
#include "../utils/profiler.h"
#include "../utils/utils_mem.h"
#ifdef LIBRPA_USE_DDLA
#include <ddla/ddla_vector.h>
#endif
#include "atomic_basis.h"
#include "meanfield_mpi.h"
#include "wc_direct_solver.h"
#include "pbc.h"
#include "ri.h"
#ifdef LIBRPA_USE_LIBRI
#include <RI/comm/mix/Communicate_Tensors_Map_Judge.h>
#include <RI/global/Tensor.h>
#else
#include "../utils/libri_stub.h"
#endif

namespace librpa_int
{

using RI::Tensor;
using RI::Communicate_Tensors_Map_Judge::comm_map2;
using RI::Communicate_Tensors_Map_Judge::comm_map2_first;

enum class DielectricSolve { Cholesky, CholeskyWithLURetry, LU };

template <typename T>
static bool solve_dielectric_system_impl(T* epsilon, T* rhs,
    const ArrayDesc& desc, const ArrayDesc& rhs_desc, DielectricSolve method, T* backup)
{
    const int n = desc.m(), nrhs = rhs_desc.n();
    const std::size_t count = desc.m_loc() == 0 ? 0 : std::size_t(desc.lld()) * desc.n_loc();
    const auto collective_info = [&](int info) {
        int local[2] = {info < 0 ? -info : 0, info > 0 ? info : 0}, status[2]{};
        MPI_Allreduce(local, status, 2, MPI_INT, MPI_MAX, desc.comm());
        return status[0] ? -status[0] : status[1];
    };
    const auto require_success = [&](int info, const char* operation) {
        if (info != 0)
            throw LIBRPA_RUNTIME_ERROR(std::string("Dielectric ") + operation +
                                      " failed with info=" + std::to_string(info));
    };
    int info = 0;
    if (method != DielectricSolve::LU)
    {
        if (method == DielectricSolve::CholeskyWithLURetry && count)
            LaConnector::copy_local(backup, epsilon, count, desc);
        LaConnector::ppotrf('L', n, epsilon, 1, 1, desc, info);
        info = collective_info(info);
        if (info == 0)
        {
            LaConnector::ppotrs('L', n, nrhs, epsilon, 1, 1, desc,
                                rhs, 1, 1, rhs_desc, info);
            require_success(collective_info(info), "Cholesky solve");
            return true;
        }
        if (info < 0 || method != DielectricSolve::CholeskyWithLURetry)
            require_success(info, "Cholesky factorization");
        if (count) LaConnector::copy_local(epsilon, backup, count, desc);
    }

    // Standard LU is for the W solve; RPA correlation keeps its separate bpiv policy.
    std::vector<int> host_pivots;
    int* pivots = nullptr;
#ifdef LIBRPA_USE_DDLA
    std::unique_ptr<ddla::vector<int>> backend_pivots;
    const auto handle = desc.ddla_handle();
    if (handle != nullptr && (desc.use_ddla_linear() ||
        ddla::ddlaGetBackend(handle) == ddla::DdlaBackend::GPU))
    {
        backend_pivots = std::make_unique<ddla::vector<int>>(handle, std::max(1, desc.m_loc()));
        pivots = backend_pivots->data();
    }
    else
#endif
    {
        host_pivots.resize(std::max(1, desc.m_loc() + desc.mb()));
        pivots = host_pivots.data();
    }
    info = 0;
    LaConnector::pgetrf(n, n, epsilon, 1, 1, desc, pivots, info);
    require_success(collective_info(info), "LU factorization");
    LaConnector::pgetrs('N', n, nrhs, epsilon, 1, 1, desc, pivots,
                        rhs, 1, 1, rhs_desc, info);
    require_success(collective_info(info), "LU solve");
    return false;
}

bool solve_dielectric_system(std::complex<double>* epsilon, std::complex<double>* rhs,
    const ArrayDesc& desc, const ArrayDesc& rhs_desc,
    bool allow_lu_fallback, std::complex<double>* backup)
{
    return solve_dielectric_system_impl(epsilon, rhs, desc, rhs_desc,
        allow_lu_fallback ? DielectricSolve::CholeskyWithLURetry : DielectricSolve::Cholesky, backup);
}

void solve_general_dielectric_system(std::complex<double>* epsilon, std::complex<double>* rhs,
                                     const ArrayDesc& desc)
{
    solve_dielectric_system_impl<std::complex<double>>(
        epsilon, rhs, desc, desc, DielectricSolve::LU, nullptr);
}

bool solve_dielectric_system(double* epsilon, double* rhs, const ArrayDesc& desc,
    bool allow_lu_fallback, double* backup)
{
    return solve_dielectric_system_impl(epsilon, rhs, desc, desc,
        allow_lu_fallback ? DielectricSolve::CholeskyWithLURetry : DielectricSolve::Cholesky, backup);
}

std::complex<double> compute_pi_det_blacs_2d(Matz &loc_piT, const ArrayDesc &arrdesc_pi, int *ipiv,
                                             int &info, Matz* solve_rhs = nullptr,
                                             const ArrayDesc* rhs_desc = nullptr);

std::vector<HeadwingFourierTarget> build_headwing_full_bz_fourier_targets(
    const std::vector<Vector3_Order<double>> &kfrac_list)
{
    std::vector<HeadwingFourierTarget> targets;
    targets.reserve(kfrac_list.size());
    for (int ik = 0; ik != static_cast<int>(kfrac_list.size()); ++ik)
        targets.push_back({ik, ik, kfrac_list[ik]});
    return targets;
}

HeadwingSymmetryFourierTargets build_headwing_symmetry_fourier_targets(
    const SymmetryContext &ctx, const PeriodicBoundaryData &pbc,
    const std::vector<Vector3_Order<double>> &kfrac_ibz)
{
    HeadwingSymmetryFourierTargets result;
    result.target_ids_by_ibz_member.resize(kfrac_ibz.size());
    const auto member_targets = build_symmetry_kstar_member_kfrac_targets(ctx, pbc);
    if (!member_targets.empty() && member_targets.size() != kfrac_ibz.size())
        throw LIBRPA_RUNTIME_ERROR(
            "head/wing symmetry Fourier targets have inconsistent IBZ dimensions");

    for (int ik_ibz = 0; ik_ibz != static_cast<int>(kfrac_ibz.size()); ++ik_ibz)
    {
        const auto &star = find_symmetry_kstar_for_ibz_kpoint(ctx, kfrac_ibz[ik_ibz]);
        if (star.members.empty())
            throw LIBRPA_RUNTIME_ERROR("head/wing symmetry Fourier target has an empty k-star");
        if (!member_targets.empty() && member_targets[ik_ibz].size() != star.members.size())
            throw LIBRPA_RUNTIME_ERROR(
                "head/wing symmetry Fourier targets have inconsistent member dimensions");

        auto &target_ids = result.target_ids_by_ibz_member[ik_ibz];
        target_ids.reserve(star.members.size());
        for (std::size_t imember = 0; imember != star.members.size(); ++imember)
        {
            const int target_id = static_cast<int>(result.targets.size());
            const auto &k_bz = member_targets.empty() ? star.members[imember].k_bz
                                                       : member_targets[ik_ibz][imember];
            result.targets.push_back({target_id, ik_ibz, k_bz});
            target_ids.push_back(target_id);
        }
    }
    return result;
}

HeadwingCsIJKMap fourier_headwing_cs_to_ijk(
    const Cs_LRI &Cs_data, const AtomicBasis &atomic_basis_wfc,
    const AtomicBasis &atomic_basis_abf,
    const std::vector<HeadwingFourierTarget> &targets)
{
    struct CsRBlock
    {
        Vector3_Order<int> R;
        const RI::Tensor<double> *tensor;
    };
    struct CsPairBlocks
    {
        int I;
        int J;
        int n_mu;
        int n_I;
        int n_J;
        std::vector<CsRBlock> R_blocks;
    };
    struct FourierCsTask
    {
        std::size_t pair_index;
        std::size_t target_index;
    };

    std::vector<CsPairBlocks> pair_blocks;
    std::map<std::pair<int, int>, std::size_t> pair_index;
    for (const auto &[I, JR_Cs] : Cs_data.data_libri)
    {
        for (const auto &[JR, Cs] : JR_Cs)
        {
            const int J = JR.first;
            const auto &Ra = JR.second;
            const auto key = std::make_pair(I, J);
            auto [it, inserted] = pair_index.emplace(key, pair_blocks.size());
            if (inserted)
            {
                pair_blocks.push_back(
                    {I, J, static_cast<int>(atomic_basis_abf.get_atom_nb(I)),
                     static_cast<int>(atomic_basis_wfc.get_atom_nb(I)),
                     static_cast<int>(atomic_basis_wfc.get_atom_nb(J)), {}});
            }
            pair_blocks[it->second].R_blocks.push_back(
                {Vector3_Order<int>{Ra[0], Ra[1], Ra[2]}, &Cs});
        }
    }

    std::vector<Vector3_Order<double>> ks;
    for (const HeadwingFourierTarget &target : targets) ks.push_back(target.kfrac);
    const std::optional<std::array<int, 3>> period = SpatialFFT::mesh_period(ks);
    std::optional<SpatialFFT> fft;
    HeadwingCsIJKMap Cs_I_Jtarget;
    std::vector<FourierCsTask> fourier_tasks;
    for (std::size_t ipair = 0; ipair != pair_blocks.size(); ++ipair)
    {
        const CsPairBlocks &pair = pair_blocks[ipair];
        if (!period || targets.size() == 1 || pair.R_blocks.size() == 1)
        {
            for (std::size_t itarget = 0; itarget != targets.size(); ++itarget)
                fourier_tasks.push_back({ipair, itarget});
            continue;
        }
        if (!fft) fft.emplace(SpatialFFT::Kind::real_r_to_q, *period, Matrix3::IDENTITY, ks);
        std::vector<Vector3_Order<int>> cells;
        std::vector<const double *> src;
        std::vector<cplxdb *> dst;
        const std::size_t mu = pair.n_mu, ni = pair.n_I, nj = pair.n_J;
        for (const CsRBlock &block : pair.R_blocks)
        {
            cells.push_back(block.R);
            if (!block.tensor->data || block.tensor->data->size() != mu * ni * nj)
                throw LIBRPA_RUNTIME_ERROR("Head/wing Cs size differs from the AO and ABF bases");
            src.push_back(std::begin(*block.tensor->data));
        }
        for (const HeadwingFourierTarget &target : targets)
        {
            std::map<HeadwingIJKKey, RI::Tensor<cplxdb>> &target_blocks = Cs_I_Jtarget[pair.I];
            std::pair<std::map<HeadwingIJKKey, RI::Tensor<cplxdb>>::iterator, bool> inserted_result =
                target_blocks.try_emplace(
                    HeadwingIJKKey{static_cast<HeadwingIJKAtomKey>(pair.J), target.target_id},
                    RI::Tensor<cplxdb>({mu, ni, nj}));
            if (!inserted_result.second)
                throw LIBRPA_RUNTIME_ERROR("Duplicate head/wing Fourier target");
            RI::Tensor<cplxdb> &tensor = inserted_result.first->second;
            dst.push_back(std::begin(*tensor.data));
        }
        global::profiler.start("headwing_fourier_fft");
        fft->r_to_q(cells, src, dst, mu * ni * nj, 1.);
        global::profiler.stop("headwing_fourier_fft");
    }

    std::vector<std::shared_ptr<std::valarray<complex<double>>>> fourier_results(
        fourier_tasks.size());
    const auto n_tasks = static_cast<std::ptrdiff_t>(fourier_tasks.size());
#pragma omp parallel for schedule(dynamic) if (n_tasks > 1)
    for (std::ptrdiff_t itask = 0; itask < n_tasks; ++itask)
    {
        const auto &task = fourier_tasks[static_cast<std::size_t>(itask)];
        const auto &blocks = pair_blocks[task.pair_index];
        const auto &target = targets[task.target_index];
        const std::size_t size = static_cast<std::size_t>(blocks.n_mu) *
                                 static_cast<std::size_t>(blocks.n_I) *
                                 static_cast<std::size_t>(blocks.n_J);
        auto data = std::make_shared<std::valarray<complex<double>>>(complex<double>{0.0, 0.0},
                                                                     size);
        for (const auto &R_block : blocks.R_blocks)
        {
            const auto ang = (target.kfrac * R_block.R) * TWO_PI;
            const complex<double> phase{std::cos(ang), std::sin(ang)};
            const auto &Cs = *R_block.tensor;
            for (int imu = 0; imu != blocks.n_mu; ++imu)
            {
                for (int i = 0; i != blocks.n_I; ++i)
                {
                    for (int j = 0; j != blocks.n_J; ++j)
                    {
                        const std::size_t idx =
                            (static_cast<std::size_t>(imu) * blocks.n_I + i) * blocks.n_J + j;
                        (*data)[idx] += phase * Cs(imu, i, j);
                    }
                }
            }
        }
        fourier_results[static_cast<std::size_t>(itask)] = std::move(data);
    }

    for (std::size_t itask = 0; itask != fourier_tasks.size(); ++itask)
    {
        const auto &task = fourier_tasks[itask];
        const auto &blocks = pair_blocks[task.pair_index];
        const auto &target = targets[task.target_index];
        Cs_I_Jtarget[static_cast<HeadwingIJKAtomKey>(blocks.I)]
                    [{static_cast<HeadwingIJKAtomKey>(blocks.J), target.target_id}] =
            RI::Tensor<complex<double>>(
                {static_cast<std::size_t>(blocks.n_mu),
                 static_cast<std::size_t>(blocks.n_I),
                 static_cast<std::size_t>(blocks.n_J)},
                fourier_results[itask]);
    }
    return Cs_I_Jtarget;
}

namespace
{

void collect_headwing_Cs_mu_from_ijk(
    Matz &C_nao_nao, const ArrayDesc &desc_nao_nao,
    const AtomicBasis &atomic_basis_wfc, const int Mu, const int mu_local,
    const int target_id, const HeadwingCsIJKMap &Cs_I_Jtarget)
{
    Matz tmp_loc(C_nao_nao.nr(), C_nao_nao.nc(), MAJOR::ROW);
    tmp_loc.zero_out();

#pragma omp parallel for schedule(static)
    for (int ilo = 0; ilo != desc_nao_nao.m_loc(); ++ilo)
    {
        int I_loc = -1, J_loc = -1, i_ab = -1, j_ab = -1;
        const int i_gl = desc_nao_nao.indx_l2g_r(ilo);
        atomic_basis_wfc.get_local_index(i_gl, I_loc, i_ab);
        if (I_loc != Mu) continue;
        const auto it_I = Cs_I_Jtarget.find(static_cast<HeadwingIJKAtomKey>(I_loc));
        if (it_I == Cs_I_Jtarget.end()) continue;
        for (int jlo = 0; jlo != desc_nao_nao.n_loc(); ++jlo)
        {
            const int j_gl = desc_nao_nao.indx_l2g_c(jlo);
            atomic_basis_wfc.get_local_index(j_gl, J_loc, j_ab);
            const auto it_Jtarget =
                it_I->second.find({static_cast<HeadwingIJKAtomKey>(J_loc), target_id});
            if (it_Jtarget == it_I->second.end()) continue;
            tmp_loc(ilo, jlo) = it_Jtarget->second(mu_local, i_ab, j_ab);
        }
    }

    if (C_nao_nao.is_col_major()) tmp_loc.swap_to_col_major();
    C_nao_nao = std::move(tmp_loc);
}

} // namespace

HeadwingCsIJKRequests build_headwing_cs_ijk_requests(
    const AtomicBasis &atomic_basis_wfc,
    const std::vector<HeadwingFourierTarget> &targets,
    const std::vector<int> &owner_iks_local, const ArrayDesc &desc_nao_nao)
{
    const auto necessary_IJ = get_necessary_IJ_from_block_2D(
        atomic_basis_wfc, atomic_basis_wfc, desc_nao_nao);
    const std::set<int> owners_local(owner_iks_local.begin(), owner_iks_local.end());
    HeadwingCsIJKRequests requests;
    auto &[request_I, request_Jtarget] = requests;
    for (const auto &IJ : necessary_IJ)
    {
        request_I.insert(static_cast<HeadwingIJKAtomKey>(IJ.first));
        for (const auto &target : targets)
        {
            if (owners_local.count(target.owner_ik) != 0)
                request_Jtarget.insert(
                    {static_cast<HeadwingIJKAtomKey>(IJ.second), target.target_id});
        }
    }
    return requests;
}

HeadwingCsIJKMap redistribute_headwing_cs_ijk(
    const Cs_LRI &Cs_data, const AtomicBasis &atomic_basis_wfc,
    const AtomicBasis &atomic_basis_abf,
    const std::vector<HeadwingFourierTarget> &targets,
    const std::vector<int> &owner_iks_local, const ArrayDesc &desc_nao_nao,
    const MpiCommHandler &comm_h)
{
    const auto requests = build_headwing_cs_ijk_requests(
        atomic_basis_wfc, targets, owner_iks_local, desc_nao_nao);

    global::profiler.start("headwing_Cs_fourier_world");
    auto Cs_I_Jtarget_tensor = fourier_headwing_cs_to_ijk(
        Cs_data, atomic_basis_wfc, atomic_basis_abf, targets);
    global::profiler.stop("headwing_Cs_fourier_world");

    global::profiler.start("headwing_Cs_ijk_redist");
    auto Cs_I_Jtarget = comm_map2(
        comm_h.comm, Cs_I_Jtarget_tensor, requests.first, requests.second);
    Cs_I_Jtarget_tensor.clear();
    global::profiler.stop("headwing_Cs_ijk_redist");
    return Cs_I_Jtarget;
}

const int DoubleHavriliakNegami::d_npar = 8;

const std::function<double(double, const std::vector<double> &)>
    DoubleHavriliakNegami::func_imfreq = [](double u, const std::vector<double> &pars)
{
    return 1.0 + (pars[0] - 1.0) / std::pow(1.0 + std::pow(u * pars[3], pars[1]), pars[2]) +
           (pars[4] - 1.0) / std::pow(1.0 + pow(u * pars[7], pars[5]), pars[6]);
};

const std::function<void(std::vector<double> &, double, const std::vector<double> &)>
    DoubleHavriliakNegami::grad_imfreq =
        [](std::vector<double> &grads, double u, const std::vector<double> &pars)
{
    using std::pow;
    using std::log;
    grads[0] = 1.0 / pow(1.0 + pow(u * pars[3], pars[1]), pars[2]);
    grads[1] = (pars[0] - 1.0) * (-pars[2]) / pow(1.0 + pow(u * pars[3], pars[1]), pars[2] + 1) *
               log(u * pars[3]) * pow(u * pars[3], pars[1]);
    grads[2] = (1.0 - pars[0]) * log(1.0 + pow(u * pars[3], pars[1])) /
               pow(1.0 + pow(u * pars[3], pars[1]), pars[2]);
    grads[3] = (pars[0] - 1.0) * (-pars[2]) / pow(1.0 + pow(u * pars[3], pars[1]), pars[2] + 1) *
               pars[1] / pars[3] * pow(u * pars[3], pars[1]);
    grads[4] = 1.0 / pow(1.0 + pow(u * pars[7], pars[5]), pars[6]);
    grads[5] = (pars[4] - 1.0) * (-pars[6]) / pow(1.0 + pow(u * pars[7], pars[5]), pars[6] + 1) *
               log(u * pars[7]) * pow(u * pars[7], pars[5]);
    grads[6] = (1.0 - pars[4]) * log(1.0 + pow(u * pars[7], pars[5])) /
               pow(1.0 + pow(u * pars[7], pars[5]), pars[6]);
    grads[7] = (pars[4] - 1.0) * (-pars[6]) / pow(1.0 + pow(u * pars[7], pars[5]), pars[6] + 1) *
               pars[5] / pars[7] * pow(u * pars[7], pars[5]);
};

double headwing_transition_weight(const double occupied_weight, const double unoccupied_weight,
                                  const int n_spin, const bool spin_orbit_coupled)
{
    const double occupation_difference = occupied_weight - unoccupied_weight;
    if (spin_orbit_coupled) return occupation_difference;
    return occupation_difference * static_cast<double>(n_spin) / 2.0;
}

double headwing_spin_prefactor(const int n_spin, const bool spin_orbit_coupled)
{
    if (spin_orbit_coupled) return 1.0;
    return 2.0 / static_cast<double>(n_spin);
}

std::array<std::array<std::complex<double>, 3>, 3> compute_wing_cartesian_gram(
    const ComplexMatrix &wing)
{
    if (wing.nc != 3)
        throw std::invalid_argument("wing Cartesian Gram requires exactly three columns");

    std::array<std::array<std::complex<double>, 3>, 3> gram{};
    for (int lambda = 0; lambda != wing.nr; ++lambda)
    {
        for (int alpha = 0; alpha != 3; ++alpha)
        {
            for (int beta = 0; beta != 3; ++beta)
            {
                gram.at(alpha).at(beta) +=
                    std::conj(wing(lambda, alpha)) * wing(lambda, beta);
            }
        }
    }
    return gram;
}

void accumulate_wing_mu_for_pair(const std::vector<double> &omega,
                                 const std::array<std::complex<double>, 3> &velocity_unocc_occ,
                                 const std::complex<double> &c_mn, const double egap,
                                 const double factor1, const double factor2,
                                 std::complex<double> *wing_mu_for_mu,
                                 std::complex<double> *wing_mu_iomega0_for_mu)
{
    if (factor1 <= 1.e-8 && factor2 <= 1.e-8)
    {
        return;
    }

    for (std::size_t iomega = 0; iomega != omega.size(); ++iomega)
    {
        const double omega_ev = omega[iomega];
        const double denom = omega_ev * omega_ev + egap * egap;
        for (int alpha = 0; alpha != 3; ++alpha)
        {
            auto &wing = wing_mu_for_mu[iomega * 3 + as_size(alpha)];
            if (factor1 > 1.e-8)
            {
                wing += factor1 * std::conj(c_mn * velocity_unocc_occ[alpha]) / denom;
            }
            if (factor2 > 1.e-8)
            {
                wing += factor2 * c_mn * velocity_unocc_occ[alpha] / denom;
            }
            if (iomega == 0 && wing_mu_iomega0_for_mu != nullptr)
            {
                auto &wing_iomega0 = wing_mu_iomega0_for_mu[alpha];
                if (factor1 > 1.e-8)
                {
                    wing_iomega0 += factor1 * std::conj(c_mn * velocity_unocc_occ[alpha]) / denom;
                }
                if (factor2 > 1.e-8)
                {
                    wing_iomega0 += factor2 * c_mn * velocity_unocc_occ[alpha] / denom;
                }
            }
        }
    }
}

static void print_wing_mu_k_contribution_gram(
    const char *route, const int ik, const Vector3_Order<double> &kfrac,
    const std::vector<std::complex<double>> &wing_mu_iomega0, const int n_abf,
    const SymmetryKStarMember *member = nullptr)
{
    if (static_cast<int>(wing_mu_iomega0.size()) != n_abf * 3)
        throw std::invalid_argument("Wing_mu k contribution has an invalid size");
    ComplexMatrix wing_mu_k(n_abf, 3);
    for (int mu = 0; mu != n_abf; ++mu)
        for (int alpha = 0; alpha != 3; ++alpha)
            wing_mu_k(mu, alpha) = wing_mu_iomega0[as_size(mu * 3 + alpha)];
    const auto gram = compute_wing_cartesian_gram(wing_mu_k);
    if (member == nullptr)
    {
        global::lib_printf(
            "Wing_mu k Gram (iomega=0): route=%s ik=%d k=(% .12f,% .12f,% .12f)\n",
            route, ik, kfrac.x, kfrac.y, kfrac.z);
    }
    else
    {
        global::lib_printf(
            "Wing_mu k Gram (iomega=0): route=%s ik=%d k=(% .12f,% .12f,% .12f) "
            "spatial_isym=%d time_reversal=%d\n",
            route, ik, kfrac.x, kfrac.y, kfrac.z, member->spatial_isym,
            member->time_reversal ? 1 : 0);
    }
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        global::lib_printf("(%15.8e,%15.8e) (%15.8e,%15.8e) (%15.8e,%15.8e)\n",
                           gram.at(alpha).at(0).real(), gram.at(alpha).at(0).imag(),
                           gram.at(alpha).at(1).real(), gram.at(alpha).at(1).imag(),
                           gram.at(alpha).at(2).real(), gram.at(alpha).at(2).imag());
    }
}

static void print_head_k_contribution(const char *route, const int ik,
                                      const Vector3_Order<double> &kfrac,
                                      const std::array<std::complex<double>, 9> &head_k)
{
    global::lib_printf("Head k matrix (iomega=0): route=%s ik=%d k=(% .12f,% .12f,% .12f)\n",
                       route, ik, kfrac.x, kfrac.y, kfrac.z);
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        global::lib_printf("(%15.8e,%15.8e) (%15.8e,%15.8e) (%15.8e,%15.8e)\n",
                           head_k.at(as_size(alpha * 3)).real(),
                           head_k.at(as_size(alpha * 3)).imag(),
                           head_k.at(as_size(alpha * 3 + 1)).real(),
                           head_k.at(as_size(alpha * 3 + 1)).imag(),
                           head_k.at(as_size(alpha * 3 + 2)).real(),
                           head_k.at(as_size(alpha * 3 + 2)).imag());
    }
}

static bool is_wing_wfc_probe_kpoint(const Vector3_Order<double> &kfrac)
{
    // Probe the Gamma point. A hard-coded 0.625 never occurs on the meshes this
    // diagnostic is used with, so the probe stayed silent on every 2x2x2 and
    // 4x4x4 case even though it was enabled.
    return std::abs(kfrac.x) < 1.0e-10 && std::abs(kfrac.y) < 1.0e-10 &&
           std::abs(kfrac.z) < 1.0e-10;
}

static void print_wing_wfc_probe(const int ik_ibz, const Vector3_Order<double> &k_ibz,
                                 const SymmetryKStarMember &member,
                                 const Vector3_Order<double> &k_bz,
                                 const ComplexMatrix &wfc_bz)
{
    global::lib_printf(
        "Wing WFC probe: ik_ibz=%d k_ibz=(% .12f,% .12f,% .12f) "
        "member_k=(% .12f,% .12f,% .12f) k_bz=(% .12f,% .12f,% .12f) "
        "spatial_isym=%d time_reversal=%d rows=band columns=AO\n",
        ik_ibz, k_ibz.x, k_ibz.y, k_ibz.z, member.k_bz.x, member.k_bz.y, member.k_bz.z,
        k_bz.x, k_bz.y, k_bz.z, member.spatial_isym, member.time_reversal ? 1 : 0);
    for (int iband = 0; iband != wfc_bz.nr; ++iband)
    {
        global::lib_printf("band=%d", iband);
        for (int iao = 0; iao != wfc_bz.nc; ++iao)
            global::lib_printf(" (% .15e,% .15e)", wfc_bz(iband, iao).real(),
                               wfc_bz(iband, iao).imag());
        global::lib_printf("\n");
    }
}

static void print_wing_cmnk_probe(const char *route, const int mu,
                                  const Vector3_Order<double> &kfrac,
                                  const ArrayDesc &desc_nband_nband,
                                  const matrix_m<std::complex<double>> &C_mnk,
                                  const bool debug)
{
    // A BLACS source process holds only its local block, so these numbers depend
    // on the process grid. Keep them out of the default output.
    if (!debug || !is_wing_wfc_probe_kpoint(kfrac) || !desc_nband_nband.is_src()) return;
    // Dump the full matrix once, then one norm line per remaining auxiliary
    // index. Comparing only mu=0 hides whether a difference is in the Cs
    // projection or in the per-mu accumulation.
    if (mu == 0)
    {
        global::lib_printf(
            "Wing C_mnk probe: route=%s mu=%d k=(% .12f,% .12f,% .12f) rows=m columns=n\n",
            route, mu, kfrac.x, kfrac.y, kfrac.z);
        for (int m = 0; m != C_mnk.nr(); ++m)
        {
            global::lib_printf("m=%d", m);
            for (int n = 0; n != C_mnk.nc(); ++n)
                global::lib_printf(" (% .15e,% .15e)", C_mnk(m, n).real(), C_mnk(m, n).imag());
            global::lib_printf("\n");
        }
        return;
    }
    double norm2 = 0.0;
    int nonzero = 0;
    for (int m = 0; m != C_mnk.nr(); ++m)
        for (int n = 0; n != C_mnk.nc(); ++n)
        {
            norm2 += std::norm(C_mnk(m, n));
            if (std::abs(C_mnk(m, n)) > 1.0e-14) ++nonzero;
        }
    global::lib_printf(
        "Wing C_mnk norm: route=%s mu=%d k=(% .12f,% .12f,% .12f) norm=%.15e nonzero=%d\n",
        route, mu, kfrac.x, kfrac.y, kfrac.z, std::sqrt(norm2), nonzero);
}

static void print_wing_cnao_probe(const char *route, const int mu,
                                  const Vector3_Order<double> &kfrac,
                                  const ArrayDesc &desc_nao_nao,
                                  const matrix_m<std::complex<double>> &C_nao_nao,
                                  const bool debug)
{
    if (!debug || mu != 0 || !is_wing_wfc_probe_kpoint(kfrac) || !desc_nao_nao.is_src()) return;
    global::lib_printf(
        "Wing C_nao probe: route=%s mu=%d k=(% .12f,% .12f,% .12f) rows=AO columns=AO\n",
        route, mu, kfrac.x, kfrac.y, kfrac.z);
    for (int row = 0; row != C_nao_nao.nr(); ++row)
    {
        global::lib_printf("ao=%d", row);
        for (int col = 0; col != C_nao_nao.nc(); ++col)
            global::lib_printf(" (% .15e,% .15e)", C_nao_nao(row, col).real(),
                               C_nao_nao(row, col).imag());
        global::lib_printf("\n");
    }
}

std::vector<int> headwing_local_kpoints(const int n_kpoints,
                                        const KPointBlacsParallelContext *kblacs_ctxt)
{
    if (kblacs_ctxt && kblacs_ctxt->is_initialized() && kblacs_ctxt->n_kpoints() == n_kpoints)
    {
        return kblacs_ctxt->kpoints_local();
    }

    std::vector<int> kpoints;
    kpoints.reserve(n_kpoints);
    for (int ik = 0; ik != n_kpoints; ++ik) kpoints.push_back(ik);
    return kpoints;
}

std::vector<int> headwing_local_kpoint_roots(const int n_kpoints,
                                             const KPointBlacsParallelContext *kblacs_ctxt)
{
    if (kblacs_ctxt && kblacs_ctxt->is_initialized() && kblacs_ctxt->n_kpoints() == n_kpoints)
    {
        if (kblacs_ctxt->comm_blacs_h.myid != 0) return {};
        return kblacs_ctxt->kpoints_local();
    }

    std::vector<int> kpoints;
    kpoints.reserve(n_kpoints);
    for (int ik = 0; ik != n_kpoints; ++ik) kpoints.push_back(ik);
    return kpoints;
}

static bool use_matching_kpoint_blacs(const int n_kpoints,
                                      const KPointBlacsParallelContext *kblacs_ctxt)
{
    return kblacs_ctxt && kblacs_ctxt->is_initialized() && kblacs_ctxt->n_kpoints() == n_kpoints;
}

ComplexMatrix rotate_headwing_wfc_to_kstar_member(
    const SymmetryContext &ctx,
    const SymmetryKStarMember &member,
    const std::vector<SpeciesBasisLayout> &wfc_layouts,
    const std::map<atom_t, size_t> &atom_nw,
    const Vector3_Order<double> &k_ibz,
    const ComplexMatrix &wfc_ibz,
    const Vector3_Order<double> *k_bz_target)
{
    const auto rotation = build_symmetry_kspace_rotation_matrix(
        ctx, wfc_layouts, member, atom_nw, k_ibz, member.time_reversal, k_bz_target);
    if (wfc_ibz.nc != rotation.nr || rotation.nr != rotation.nc)
    {
        throw std::runtime_error("headwing WFC rotation dimension mismatch");
    }

    // Time reversal conjugates the spatial phase as well as the coefficients.
    auto wfc_bz = wfc_ibz * rotation;
    if (member.time_reversal) wfc_bz = conj(wfc_bz);
    return wfc_bz;
}

std::array<ComplexMatrix, 2> rotate_headwing_spinor_wfc_to_kstar_member(
    const SymmetryContext &ctx, const SymmetryKStarMember &member,
    const std::vector<SpeciesBasisLayout> &wfc_layouts, const std::map<atom_t, size_t> &atom_nw,
    const Vector3_Order<double> &k_ibz, const std::array<ComplexMatrix, 2> &wfc_ibz,
    const Vector3_Order<double> *k_bz_target)
{
    // Factor the same ket action used by transform_spinor_bilinear. The
    // member records full -> representative, so its resolved spin action
    // already has the inverse direction required here. Keep reciprocal
    // re-gauging outside Theta, as in the four-block Green-function restore.
    const auto op = resolve_symmetry_kstar_member_spin_operation(ctx, member);
    const auto orbital = build_symmetry_kspace_operator_transform_matrix(
        ctx, wfc_layouts, member, atom_nw, k_ibz, false, nullptr);
    const int n_bands = wfc_ibz[0].nr;
    if (n_bands <= 0 || wfc_ibz[0].nc != orbital.nr || orbital.nr != orbital.nc ||
        wfc_ibz[1].nr != n_bands || wfc_ibz[1].nc != orbital.nr)
        throw LIBRPA_RUNTIME_ERROR("head/wing SOC WFC rotation dimension mismatch");

    const auto orbital_transpose = transpose(orbital, false);
    const std::array<ComplexMatrix, 2> spatial{wfc_ibz[0] * orbital_transpose,
                                               wfc_ibz[1] * orbital_transpose};
    const auto &u = op.spin_u;
    std::array<ComplexMatrix, 2> mixed{u[0] * spatial[0] + u[1] * spatial[1],
                                       u[2] * spatial[0] + u[3] * spatial[1]};
    std::array<ComplexMatrix, 2> result;
    if (op.antiunitary)
    {
        result[0] = conj(mixed[1]);
        result[1] = std::complex<double>{-1.0, 0.0} * conj(mixed[0]);
    }
    else
        result = std::move(mixed);

    const auto phases =
        build_symmetry_kstar_member_target_gauge_phases(ctx, member, atom_nw.size(), k_bz_target);
    int offset = 0;
    for (const auto &[atom, n_ao] : atom_nw)
    {
        for (int band = 0; band != n_bands; ++band)
            for (std::size_t ao = 0; ao != n_ao; ++ao)
                for (auto &component : result)
                    component(band, offset + static_cast<int>(ao)) *= phases.at(atom);
        offset += static_cast<int>(n_ao);
    }
    return result;
}

static bool can_use_headwing_single_member_stars(
    const SymmetryContext &ctx, const std::vector<SpeciesBasisLayout> &wfc_layouts,
    const std::vector<Vector3_Order<double>> &kfrac_list,
    const std::map<atom_t, size_t> &atom_nw)
{
    if (!ctx.available || wfc_layouts.empty() || ctx.kstars.size() != kfrac_list.size() ||
        ctx.count_kstar_members() != kfrac_list.size() ||
        !symmetry_species_layouts_match_atom_counts(wfc_layouts, ctx.atom_to_type, atom_nw))
        return false;

    for (const auto &kfrac : kfrac_list)
    {
        const auto &star = find_symmetry_kstar_for_ibz_kpoint(ctx, kfrac);
        if (star.members.size() != 1) return false;
        std::set<atom_t> atoms_covered;
        for (const auto &rotation : star.members.front().atom_rotations)
            atoms_covered.insert(rotation.atom_from);
        for (const auto &[atom, nw] : atom_nw)
        {
            (void)nw;
            if (atoms_covered.count(atom) == 0) return false;
        }
    }
    return true;
}

static void allreduce_head_matrices(std::vector<matrix_m<std::complex<double>>> &head,
                                    const MPI_Comm comm)
{
    for (auto &mat : head)
    {
        if (mat.size() == 0) continue;
        if (mat.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw LIBRPA_RUNTIME_ERROR("head matrix is too large for MPI_Allreduce");
        MPI_Allreduce(MPI_IN_PLACE, mat.ptr(), static_cast<int>(mat.size()), MPI_CXX_DOUBLE_COMPLEX,
                      MPI_SUM, comm);
    }
}

static void allreduce_head_check(
    std::vector<std::array<std::array<std::complex<double>, 3>, 3>> &head_check,
    const MPI_Comm comm)
{
    if (head_check.empty()) return;
    const auto n_elem = head_check.size() * 9;
    if (n_elem > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw LIBRPA_RUNTIME_ERROR("head self-check buffer is too large for MPI_Allreduce");
    MPI_Allreduce(MPI_IN_PLACE, head_check.data(), static_cast<int>(n_elem), MPI_CXX_DOUBLE_COMPLEX,
                  MPI_SUM, comm);
}

std::array<ComplexMatrix, 3> rotate_headwing_velocity_to_kstar_member(
    const SymmetryContext &ctx, const SymmetryKStarMember &member,
    const std::array<ComplexMatrix, 3> &v_band_ibz, const int n_bands,
    const bool use_time_reversal)
{
    for (int alpha = 0; alpha < 3; ++alpha)
    {
        if (v_band_ibz[alpha].nr != n_bands || v_band_ibz[alpha].nc != n_bands)
            throw std::runtime_error(
                "rotate_headwing_velocity: band velocity shape mismatch with eigenvectors");
    }

    std::array<ComplexMatrix, 3> v_band_rot;
    for (int alpha = 0; alpha < 3; ++alpha)
    {
        v_band_rot[alpha] = v_band_ibz[alpha];
        if (use_time_reversal)
        {
            for (int i = 0; i < n_bands; ++i)
                for (int j = 0; j < n_bands; ++j)
                    v_band_rot[alpha](i, j) = std::conj(v_band_ibz[alpha](i, j));
        }
    }

    const int spatial_isym = member.spatial_isym;
    if (spatial_isym < 0 || spatial_isym >= static_cast<int>(ctx.rspace_operations.size()))
        throw std::runtime_error("rotate_headwing_velocity: invalid symmetry index");
    const auto &operation = ctx.rspace_operations.at(spatial_isym);
    const Matrix3 cartesian_rotation =
        (preserves_lattice_metric(operation.rotation, ctx.lattice_vectors, 1e-6)
             ? fractional_rotation_to_cartesian(operation, ctx.lattice_vectors)
             : operation.rotation)
            .Inverse();
    const std::array<std::array<double, 3>, 3> cartesian_rotation_values{{
        {cartesian_rotation.e11, cartesian_rotation.e12, cartesian_rotation.e13},
        {cartesian_rotation.e21, cartesian_rotation.e22, cartesian_rotation.e23},
        {cartesian_rotation.e31, cartesian_rotation.e32, cartesian_rotation.e33},
    }};
    const double trs_sign = use_time_reversal ? -1.0 : 1.0;

    std::array<ComplexMatrix, 3> v_band_bz;
    for (int alpha = 0; alpha < 3; ++alpha) v_band_bz[alpha].create(n_bands, n_bands);
    for (int alpha_out = 0; alpha_out < 3; ++alpha_out)
    {
        for (int alpha_in = 0; alpha_in < 3; ++alpha_in)
        {
            const std::complex<double> coeff =
                trs_sign * cartesian_rotation_values.at(alpha_out).at(alpha_in);
            if (std::abs(coeff) < 1.e-15) continue;
            v_band_bz[alpha_out] += coeff * v_band_rot[alpha_in];
        }
    }
    return v_band_bz;
}

std::array<ComplexMatrix, 3> direct_full_bz_velocity_for_kstar_member(
    const velocity_matrix_t &velocity_full, const std::vector<std::vector<int>> &member_source_ik,
    const int ispin, const int ik_ibz, const std::size_t imember)
{
    if (ispin < 0 || ispin >= static_cast<int>(velocity_full.size()) || ik_ibz < 0 ||
        ik_ibz >= static_cast<int>(member_source_ik.size()) ||
        imember >= member_source_ik[ik_ibz].size())
    {
        throw std::runtime_error("direct_full_bz_velocity: invalid spin or k-star member index");
    }
    const int ik_source = member_source_ik[ik_ibz][imember];
    if (ik_source < 0 || ik_source >= static_cast<int>(velocity_full[ispin].size()) ||
        velocity_full[ispin][ik_source].size() != 3)
    {
        throw std::runtime_error("direct_full_bz_velocity: invalid PyATB full-BZ velocity entry");
    }
    return {velocity_full[ispin][ik_source][0], velocity_full[ispin][ik_source][1],
            velocity_full[ispin][ik_source][2]};
}

const ComplexMatrix &direct_full_bz_wfc_for_kstar_member(
    const MeanField &wfc_full, const std::vector<std::vector<int>> &member_source_ik,
    const int ispin, const int ispinor, const int ik_ibz, const std::size_t imember)
{
    if (ik_ibz < 0 || ik_ibz >= static_cast<int>(member_source_ik.size()) ||
        imember >= member_source_ik[ik_ibz].size())
    {
        throw std::runtime_error("direct_full_bz_wfc: invalid k-star member index");
    }
    const int ik_source = member_source_ik[ik_ibz][imember];
    const auto *wfc = wfc_full.find_wfc(ispin, ispinor, ik_source);
    if (wfc == nullptr || wfc->nr != wfc_full.get_n_states() ||
        wfc->nc != wfc_full.get_n_aos())
    {
        throw std::runtime_error("direct_full_bz_wfc: invalid PyATB full-BZ eigenvector entry");
    }
    return *wfc;
}

ComplexMatrix localize_direct_full_bz_wfc(const ComplexMatrix &wfc_full,
                                          const ArrayDesc &desc_wfc)
{
    if (!desc_wfc.is_initialized() || wfc_full.nr != desc_wfc.n() ||
        wfc_full.nc != desc_wfc.m())
    {
        throw std::runtime_error("direct full-BZ WFC descriptor is inconsistent");
    }

    ComplexMatrix wfc_local(desc_wfc.n_loc(), desc_wfc.m_loc(), false);
    for (int jloc = 0; jloc != desc_wfc.n_loc(); ++jloc)
    {
        const int iband = desc_wfc.indx_l2g_c(jloc);
        for (int iloc = 0; iloc != desc_wfc.m_loc(); ++iloc)
        {
            const int iao = desc_wfc.indx_l2g_r(iloc);
            wfc_local(jloc, iloc) = wfc_full(iband, iao);
        }
    }
    return wfc_local;
}

static std::vector<int> build_headwing_atom_offsets(const std::map<atom_t, size_t>& atom_nw)
{
    std::vector<int> offsets(atom_nw.size() + 1, 0);
    int running = 0;
    for (std::size_t atom = 0; atom < atom_nw.size(); ++atom)
    {
        const auto iter = atom_nw.find(static_cast<atom_t>(atom));
        if (iter == atom_nw.end())
            throw std::runtime_error("headwing AO rotation atom_nw is not contiguous");
        offsets[atom] = running;
        running += static_cast<int>(iter->second);
    }
    offsets.back() = running;
    return offsets;
}

static Vector3_Order<int> headwing_equivalent_kpoint_shift(
    const Vector3_Order<double>& k_source, const Vector3_Order<double>& k_target)
{
    const Vector3_Order<double> k_shift{k_target.x - k_source.x,
                                        k_target.y - k_source.y,
                                        k_target.z - k_source.z};
    if (!nearly_integer_vector(k_shift, 1.e-5))
        throw std::runtime_error("headwing AO rotation got non-equivalent full-k targets");
    return round_to_integer_vector(k_shift);
}

static std::complex<double> headwing_reciprocal_gauge_phase(
    const SymmetryContext& ctx,
    const Vector3_Order<int>& k_shift,
    const atom_t atom)
{
    const auto coord_iter = ctx.input_coord_frac.find(atom);
    if (coord_iter == ctx.input_coord_frac.end())
        throw std::runtime_error("headwing AO rotation missing target-gauge coordinate");
    const Vector3_Order<double> tau{coord_iter->second};
    const double phase_arg =
        TWO_PI * (static_cast<double>(k_shift.x) * tau.x
                  + static_cast<double>(k_shift.y) * tau.y
                  + static_cast<double>(k_shift.z) * tau.z);
    return {std::cos(phase_arg), std::sin(phase_arg)};
}

struct HeadwingAoRotationBlocks
{
    std::vector<int> offsets;
    std::vector<ComplexMatrix> blocks;
};

static HeadwingAoRotationBlocks build_symmetry_ao_bloch_rotation_blocks(
    const SymmetryContext& ctx, const SymmetryKStarMember& member,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const std::map<atom_t, size_t>& atom_nw, const Vector3_Order<double>& k_ibz,
    const Vector3_Order<double>* k_bz_target)
{
    HeadwingAoRotationBlocks result;
    result.offsets = build_headwing_atom_offsets(atom_nw);

    std::vector<const SymmetryKAtomRotation*> rotations_by_from(atom_nw.size(), nullptr);
    std::vector<bool> visited_to(atom_nw.size(), false);
    for (const auto& atom_rotation : member.atom_rotations)
    {
        if (atom_rotation.atom_from < 0 || atom_rotation.atom_from >= static_cast<int>(atom_nw.size())
            || atom_rotation.atom_to < 0 || atom_rotation.atom_to >= static_cast<int>(atom_nw.size()))
            throw std::runtime_error("headwing AO rotation atom mapping is out of range");
        rotations_by_from[static_cast<std::size_t>(atom_rotation.atom_from)] = &atom_rotation;
        visited_to[static_cast<std::size_t>(atom_rotation.atom_to)] = true;
    }
    for (std::size_t atom = 0; atom < atom_nw.size(); ++atom)
    {
        if (rotations_by_from[atom] == nullptr)
            throw std::runtime_error("headwing AO rotations do not cover every atom");
        if (!visited_to[atom])
            throw std::runtime_error("headwing AO atom mapping is not a full permutation");
    }

    if (member.spatial_isym < 0
        || member.spatial_isym >= static_cast<int>(ctx.rspace_operations.size()))
        throw std::runtime_error("headwing AO rotation uses an invalid symmetry index");

    result.blocks.resize(atom_nw.size());
    for (std::size_t atom = 0; atom < atom_nw.size(); ++atom)
    {
        const auto* atom_rotation = rotations_by_from[atom];
        const auto& layout =
            get_symmetry_species_layout(wfc_layouts, atom_rotation->atom_type);
        result.blocks[atom] =
            build_symmetry_rotation_matrix(layout, atom_rotation->bloch_rsh_rotations);
    }

    const bool apply_target_gauge = (k_bz_target != nullptr);
    std::vector<std::complex<double>> atom_target_phases(atom_nw.size(), {1.0, 0.0});
    if (apply_target_gauge)
    {
        const auto k_shift = headwing_equivalent_kpoint_shift(member.k_bz, *k_bz_target);
        for (std::size_t atom = 0; atom < atom_nw.size(); ++atom)
            atom_target_phases[atom] =
                headwing_reciprocal_gauge_phase(ctx, k_shift, static_cast<atom_t>(atom));
    }

    for (std::size_t atom = 0; atom < atom_nw.size(); ++atom)
    {
        if (apply_target_gauge) result.blocks[atom] *= atom_target_phases[atom];
    }
    (void)k_ibz;
    return result;
}

static ComplexMatrix build_symmetry_ao_bloch_rotation_matrix_full(
    const SymmetryContext& ctx, const SymmetryKStarMember& member,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const std::map<atom_t, size_t>& atom_nw, const Vector3_Order<double>& k_ibz,
    const Vector3_Order<double>* k_bz_target)
{
    const auto rotation = build_symmetry_ao_bloch_rotation_blocks(
        ctx, member, wfc_layouts, atom_nw, k_ibz, k_bz_target);
    const int nao_total = rotation.offsets.back();
    ComplexMatrix M_full(nao_total, nao_total);
    for (std::size_t atom = 0; atom < atom_nw.size(); ++atom)
    {
        const auto off = rotation.offsets[atom];
        const auto n_ao = static_cast<int>(atom_nw.at(static_cast<atom_t>(atom)));
        const auto &block = rotation.blocks[atom];
        for (int row = 0; row < n_ao; ++row)
            for (int col = 0; col < n_ao; ++col)
                M_full(off + row, off + col) = block(row, col);
    }
    return M_full;
}

static void fill_symmetry_ao_bloch_rotation_matrix_local(
    matrix_m<std::complex<double>> &M_local, const ArrayDesc &desc_M,
    const SymmetryContext& ctx, const SymmetryKStarMember& member,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const std::map<atom_t, size_t>& atom_nw, const Vector3_Order<double>& k_ibz,
    const Vector3_Order<double>* k_bz_target)
{
    const auto rotation = build_symmetry_ao_bloch_rotation_blocks(
        ctx, member, wfc_layouts, atom_nw, k_ibz, k_bz_target);
    if (desc_M.m() != rotation.offsets.back() || desc_M.n() != rotation.offsets.back())
        throw std::runtime_error("headwing AO rotation descriptor has inconsistent dimensions");
    M_local.zero_out();
    for (std::size_t atom = 0; atom < atom_nw.size(); ++atom)
    {
        const int off = rotation.offsets[atom];
        const int n_ao = static_cast<int>(atom_nw.at(static_cast<atom_t>(atom)));
        const auto &block = rotation.blocks[atom];
        for (int row = 0; row != n_ao; ++row)
        {
            const int iloc = desc_M.indx_g2l_r(off + row);
            if (iloc < 0) continue;
            for (int col = 0; col != n_ao; ++col)
            {
                const int jloc = desc_M.indx_g2l_c(off + col);
                if (jloc >= 0) M_local(iloc, jloc) = block(row, col);
            }
        }
    }
}

static std::vector<std::vector<ComplexMatrix>> rotate_headwing_wfc_symmetry_kblacs(
    const MeanField &mf, const int source_ik, const ArrayDesc &desc_wfc_src,
    const BlacsCtxtHandler &blacs_h, const SymmetryContext& ctx,
    const SymmetryKStarMember& member,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const std::map<atom_t, size_t>& atom_nw, const Vector3_Order<double>& k_ibz,
    const Vector3_Order<double>* k_bz_target)
{
    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    if (!desc_wfc_src.is_initialized() || desc_wfc_src.m() != n_aos ||
        desc_wfc_src.n() != n_states || desc_wfc_src.ictxt() != blacs_h.ictxt)
        throw std::runtime_error("symmetric headwing source wave-function descriptor is invalid");

    const int expected_block_ao =
        get_capped_blacs_block_size(n_aos, wfc_gemm_block_size_opt, blacs_h);
    const int expected_block_band =
        get_capped_blacs_block_size(n_states, wfc_gemm_block_size_opt, blacs_h);
    if (desc_wfc_src.mb() != expected_block_ao ||
        desc_wfc_src.nb() != expected_block_band)
        throw std::runtime_error(
            "symmetric headwing wave functions do not use the permanent capped layout");
    const int block_ao = desc_wfc_src.mb();
    ArrayDesc desc_M_opt(blacs_h);
    desc_M_opt.init(n_aos, n_aos, block_ao, block_ao, 0, 0);
    auto M_opt = init_local_mat<std::complex<double>>(desc_M_opt, MAJOR::COL);
    fill_symmetry_ao_bloch_rotation_matrix_local(
        M_opt, desc_M_opt, ctx, member, wfc_layouts, atom_nw, k_ibz, k_bz_target);

    std::vector<std::vector<ComplexMatrix>> result(mf.get_n_spins());
    std::vector<std::complex<double>> dummy(1, {0.0, 0.0});
    const std::size_t source_size =
        static_cast<std::size_t>(desc_wfc_src.m_loc()) * desc_wfc_src.n_loc();
    for (int ispin = 0; ispin != mf.get_n_spins(); ++ispin)
    {
        result[ispin].resize(mf.get_n_spinor());
        for (int ispinor = 0; ispinor != mf.get_n_spinor(); ++ispinor)
        {
            const auto *wfc_ibz = mf.find_wfc(ispin, ispinor, source_ik);
            const int bad_local =
                (source_size > 0 && wfc_ibz == nullptr) ||
                (wfc_ibz != nullptr &&
                 static_cast<std::size_t>(wfc_ibz->size) != source_size);
            int bad = 0;
            MPI_Allreduce(&bad_local, &bad, 1, MPI_INT, MPI_MAX, blacs_h.comm());
            if (bad)
                throw std::runtime_error(
                    "symmetric headwing local wave-function block is inconsistent");

            const auto *wfc_ibz_ptr =
                wfc_ibz == nullptr ? dummy.data() : wfc_ibz->c;
            auto &wfc_bz = result[ispin][ispinor];
            wfc_bz.create(desc_wfc_src.n_loc(), desc_wfc_src.m_loc(), false);
            ScalapackConnector::pgemm_f(
                'C', 'N', n_aos, n_states, n_aos, 1.0, M_opt.ptr(), 1, 1,
                desc_M_opt.desc, wfc_ibz_ptr, 1, 1, desc_wfc_src.desc, 0.0,
                wfc_bz.c == nullptr ? dummy.data() : wfc_bz.c, 1, 1,
                desc_wfc_src.desc);
        }
    }
    return result;
}

void initialize_velocity_matrix(velocity_matrix_t &velocity, const int n_spins,
                                const int n_kpoints, const int n_states)
{
    velocity.clear();
    velocity.resize(n_spins);
    for (int ispin = 0; ispin != n_spins; ++ispin)
    {
        velocity[ispin].resize(n_kpoints);
        for (int ik = 0; ik != n_kpoints; ++ik)
        {
            velocity[ispin][ik].resize(3);
            for (int alpha = 0; alpha != 3; ++alpha)
            {
                velocity[ispin][ik][alpha].create(n_states, n_states);
            }
        }
    }
}

std::vector<int> map_kpoints_by_coordinates(
    const std::vector<Vector3_Order<double>> &target_kpoints,
    const std::vector<Vector3_Order<double>> &source_kpoints, const double tolerance)
{
    const auto periodic_abs_delta = [](const double lhs, const double rhs) {
        const double diff = lhs - rhs;
        return std::abs(diff - std::round(diff));
    };

    std::vector<int> target_to_source;
    target_to_source.reserve(target_kpoints.size());

    std::vector<char> used(source_kpoints.size(), 0);
    for (std::size_t itarget = 0; itarget != target_kpoints.size(); ++itarget)
    {
        int matched_source = -1;
        for (std::size_t isource = 0; isource != source_kpoints.size(); ++isource)
        {
            if (used[isource]) continue;
            const auto &lhs = target_kpoints[itarget];
            const auto &rhs = source_kpoints[isource];
            if (periodic_abs_delta(lhs.x, rhs.x) <= tolerance &&
                periodic_abs_delta(lhs.y, rhs.y) <= tolerance &&
                periodic_abs_delta(lhs.z, rhs.z) <= tolerance)
            {
                matched_source = static_cast<int>(isource);
                break;
            }
        }
        if (matched_source < 0)
        {
            std::ostringstream oss;
            oss << "Failed to map target k-point " << itarget + 1
                << " to the source k-point list";
            throw std::runtime_error(oss.str());
        }
        used[matched_source] = 1;
        target_to_source.emplace_back(matched_source);
    }

    return target_to_source;
}

std::vector<std::vector<int>> map_symmetry_kstar_members_to_source_kpoints(
    const SymmetryContext &ctx, const std::vector<Vector3_Order<double>> &ibz_kpoints,
    const std::vector<Vector3_Order<double>> &source_kpoints, const double tolerance)
{
    std::vector<std::size_t> member_offsets;
    member_offsets.reserve(ibz_kpoints.size() + 1);
    member_offsets.emplace_back(0);
    std::vector<Vector3_Order<double>> member_kpoints;
    for (const auto &k_ibz : ibz_kpoints)
    {
        const auto &star = find_symmetry_kstar_for_ibz_kpoint(ctx, k_ibz);
        if (star.members.empty())
            throw std::runtime_error("symmetry k-star has no members for full-BZ velocity");
        for (const auto &member : star.members) member_kpoints.emplace_back(member.k_bz);
        member_offsets.emplace_back(member_kpoints.size());
    }

    const auto member_source_indices =
        map_kpoints_by_coordinates(member_kpoints, source_kpoints, tolerance);
    std::vector<std::vector<int>> source_indices(ibz_kpoints.size());
    for (std::size_t ik = 0; ik != ibz_kpoints.size(); ++ik)
    {
        const auto begin = member_offsets[ik];
        const auto end = member_offsets[ik + 1];
        source_indices[ik].assign(member_source_indices.begin() + begin,
                                  member_source_indices.begin() + end);
    }
    return source_indices;
}

std::vector<double> interpolate_dielec_func(int option, const std::vector<double> &frequencies_in,
                                            const std::vector<double> &df_in,
                                            const std::vector<double> &frequencies_target)
{
    using librpa_int::DoubleHavriliakNegami;
    std::vector<double> df_target;

    switch (option)
    {
        case 5: /* Direct input data, with an s-subspace head in Wc. */
        case 0: /* No extrapolation, copy the input data to target */
        {
            assert(frequencies_in.size() == frequencies_target.size());
            df_target = df_in;
            break;
        }
        case 1: /* Use spline interpolation */
        {
            df_target = librpa_int::interp_cubic_spline(frequencies_in, df_in, frequencies_target);
            break;
        }
        case 2: /* Use dielectric model for fitting */
        {
            librpa_int::LevMarqFitting levmarq;
            // use double-dispersion Havriliak-Negami model
            // initialize the parameters as 1.0
            std::vector<double> pars(DoubleHavriliakNegami::d_npar, 1);
            pars[0] = pars[4] = df_in[0];
            df_target =
                levmarq.fit_eval(pars, frequencies_in, df_in, DoubleHavriliakNegami::func_imfreq,
                                 DoubleHavriliakNegami::grad_imfreq, frequencies_target);
            break;
        }
        default:
            throw LIBRPA_RUNTIME_ERROR("Unsupported value for option");
    }

    return df_target;
}

double strict_2d_head_prefactor(const double inplane_cell_area)
{
    if (!(inplane_cell_area > 0.0) || !std::isfinite(inplane_cell_area))
        throw std::logic_error("strict 2D head/wing requires a positive finite in-plane area");
    return TWO_PI / inplane_cell_area;
}

double strict_2d_wing_prefactor(const double inplane_cell_area)
{
    return 2.0 * std::sqrt(strict_2d_head_prefactor(inplane_cell_area));
}

double strict_2d_physical_q(const double internal_q) { return TWO_PI * internal_q; }

double strict_2d_physical_gamma_cell_area(const double internal_gamma_cell_area)
{
    return TWO_PI * TWO_PI * internal_gamma_cell_area;
}

namespace
{

std::complex<double> strict_2d_radial_series(const std::complex<double> &a, const double qmax,
                                             const int initial_power)
{
    std::complex<double> term = std::pow(qmax, initial_power) / static_cast<double>(initial_power);
    std::complex<double> sum = term;
    for (int n = 0; n != 12; ++n)
    {
        term *= -a * qmax * static_cast<double>(initial_power + n) /
                static_cast<double>(initial_power + n + 1);
        sum += term;
    }
    return sum;
}

void validate_strict_2d_radial_inputs(const std::complex<double> &a, const double qmax)
{
    if (!(qmax >= 0.0) || !std::isfinite(qmax) || !std::isfinite(a.real()) ||
        !std::isfinite(a.imag()))
        throw std::logic_error("strict 2D radial average requires finite a and non-negative qmax");
}

}  // namespace

std::complex<double> strict_2d_radial_i0(const std::complex<double> &a, const double qmax)
{
    validate_strict_2d_radial_inputs(a, qmax);
    const auto x = a * qmax;
    if (std::abs(x) < 1.0e-3) return strict_2d_radial_series(a, qmax, 2);
    return (x - std::log(1.0 + x)) / (a * a);
}

std::complex<double> strict_2d_radial_i1(const std::complex<double> &a, const double qmax)
{
    validate_strict_2d_radial_inputs(a, qmax);
    const auto x = a * qmax;
    if (std::abs(x) < 1.0e-3) return strict_2d_radial_series(a, qmax, 3);
    return (0.5 * x * x - x + std::log(1.0 + x)) / (a * a * a);
}

std::complex<double> strict_2d_radial_log_integral(const std::complex<double> &a,
                                                   const double qmax)
{
    validate_strict_2d_radial_inputs(a, qmax);
    validate_strict_2d_screening_denominator(a, qmax);
    const auto x = a * qmax;
    if (std::abs(x) < 1.0e-3)
    {
        auto term = a * std::pow(qmax, 3) / 3.0;
        auto sum = term;
        for (int n = 1; n != 13; ++n)
        {
            term *= -x * static_cast<double>(n * (n + 2)) /
                    static_cast<double>((n + 1) * (n + 3));
            sum += term;
        }
        return sum;
    }
    return 0.5 * qmax * qmax * std::log(1.0 + x) -
           0.5 * a * strict_2d_radial_i1(a, qmax);
}

std::complex<double> strict_2d_schur_coefficient(const matrix_m<std::complex<double>> &lind,
                                                 const double qx, const double qy)
{
    if (lind.nr() != 3 || lind.nc() != 3)
        throw std::logic_error("strict 2D Schur coefficient expects a 3x3 matrix");
    const auto directional_lind =
        qx * (qx * lind(0, 0) + qy * lind(0, 1)) + qy * (qx * lind(1, 0) + qy * lind(1, 1));
    return directional_lind - (qx * qx + qy * qy);
}

void validate_strict_2d_screening_denominator(const std::complex<double> &a, const double qmax)
{
    validate_strict_2d_radial_inputs(a, qmax);
    const auto boundary_denominator = 1.0 + a * qmax;
    if (!(boundary_denominator.real() > 0.0))
    {
        std::ostringstream oss;
        oss << "strict 2D screening denominator leaves the physical branch: 1+a*qmax="
            << boundary_denominator;
        throw std::logic_error(oss.str());
    }
}

void validate_strict_2d_gw_coulomb_choices(const bool strict_2d_headwing_active,
                                           const bool use_fullcoul_eps, const bool use_fullcoul_wc)
{
    if (!strict_2d_headwing_active) return;
    if (!use_fullcoul_eps)
        throw std::logic_error(
            "strict 2D head/wing requires full Coulomb for the dielectric basis");
    if (!use_fullcoul_wc)
        throw std::logic_error(
            "strict 2D head/wing requires full Coulomb external legs at finite q");
}

namespace
{

void validate_strict_2d_wc_shapes(const matrix_m<std::complex<double>> &body_inv,
                                  const matrix_m<std::complex<double>> &bw_direction,
                                  const matrix_m<std::complex<double>> &wb_direction,
                                  const matrix_m<std::complex<double>> &regular_body_sqrt)
{
    const int nbody = body_inv.nr();
    if (nbody < 1 || body_inv.nc() != nbody || bw_direction.nr() != nbody ||
        bw_direction.nc() != 1 || wb_direction.nr() != 1 || wb_direction.nc() != nbody ||
        regular_body_sqrt.nr() != nbody || regular_body_sqrt.nc() != nbody)
        throw std::logic_error("strict 2D Wc block dimensions are inconsistent");
}

matrix_m<std::complex<double>> apply_strict_2d_regular_body_legs(
    const matrix_m<std::complex<double>> &regular_body_sqrt,
    const matrix_m<std::complex<double>> &body_response)
{
    return regular_body_sqrt * body_response * regular_body_sqrt;
}

}  // namespace

matrix_m<std::complex<double>> strict_2d_wc_blocks_at_q(
    const matrix_m<std::complex<double>> &body_inv,
    const matrix_m<std::complex<double>> &bw_direction,
    const matrix_m<std::complex<double>> &wb_direction, const std::complex<double> &schur_a,
    const matrix_m<std::complex<double>> &regular_body_sqrt, const double q)
{
    validate_strict_2d_wc_shapes(body_inv, bw_direction, wb_direction, regular_body_sqrt);
    if (!(q > 0.0) || !std::isfinite(q))
        throw std::logic_error("strict 2D finite-q Wc requires a positive finite q");
    validate_strict_2d_screening_denominator(schur_a, q);

    const int nbody = body_inv.nr();
    const auto denominator = 1.0 + schur_a * q;
    matrix_m<std::complex<double>> result(nbody + 1, nbody + 1, MAJOR::COL);
    result(0, 0) = -TWO_PI * schur_a / denominator;

    matrix_m<std::complex<double>> body_response = body_inv.copy();
    for (int i = 0; i != nbody; ++i)
    {
        body_response(i, i) -= 1.0;
        for (int j = 0; j != nbody; ++j)
            body_response(i, j) += q * bw_direction(i, 0) * wb_direction(0, j) / denominator;
    }
    const auto wc_body = apply_strict_2d_regular_body_legs(regular_body_sqrt, body_response);

    const auto wing_prefactor = -std::sqrt(TWO_PI) / denominator;
    for (int i = 0; i != nbody; ++i)
    {
        std::complex<double> body_head = 0.0;
        std::complex<double> head_body = 0.0;
        for (int k = 0; k != nbody; ++k)
        {
            body_head += regular_body_sqrt(i, k) * bw_direction(k, 0);
            head_body += wb_direction(0, k) * regular_body_sqrt(k, i);
        }
        result(i + 1, 0) = wing_prefactor * body_head;
        result(0, i + 1) = wing_prefactor * head_body;
        for (int j = 0; j != nbody; ++j) result(i + 1, j + 1) = wc_body(i, j);
    }
    return result;
}

matrix_m<std::complex<double>> strict_2d_average_wc_coulomb_basis(
    const matrix_m<std::complex<double>> &body_inv, const matrix_m<std::complex<double>> &bw_cart,
    const matrix_m<std::complex<double>> &wb_cart, const matrix_m<std::complex<double>> &lind,
    const matrix_m<std::complex<double>> &regular_body_sqrt, const std::vector<double> &qx,
    const std::vector<double> &qy, const std::vector<double> &weights,
    const std::vector<double> &qmax, const double gamma_area)
{
    const int nbody = body_inv.nr();
    matrix_m<std::complex<double>> bw_direction(nbody, 1, MAJOR::COL);
    matrix_m<std::complex<double>> wb_direction(1, nbody, MAJOR::COL);
    validate_strict_2d_wc_shapes(body_inv, bw_direction, wb_direction, regular_body_sqrt);
    if (bw_cart.nr() != nbody || bw_cart.nc() != 3 || wb_cart.nr() != 3 || wb_cart.nc() != nbody ||
        lind.nr() != 3 || lind.nc() != 3 || qx.size() != qy.size() || qx.size() != weights.size() ||
        qx.size() != qmax.size() || qx.empty())
        throw std::logic_error("strict 2D Wc average dimensions are inconsistent");
    if (!(gamma_area > 0.0) || !std::isfinite(gamma_area))
        throw std::logic_error("strict 2D Wc average requires a positive finite Gamma-cell area");

    matrix_m<std::complex<double>> average(nbody + 1, nbody + 1, MAJOR::COL);
    matrix_m<std::complex<double>> body_average(nbody, nbody, MAJOR::COL);
    for (std::size_t idir = 0; idir != qx.size(); ++idir)
    {
        const auto a = strict_2d_schur_coefficient(lind, qx[idir], qy[idir]);
        validate_strict_2d_screening_denominator(a, qmax[idir]);
        const auto i0 = strict_2d_radial_i0(a, qmax[idir]);
        const auto i1 = strict_2d_radial_i1(a, qmax[idir]);
        const double area_weight = weights[idir] / gamma_area;
        average(0, 0) += area_weight * (-TWO_PI * a * i0);

        for (int i = 0; i != nbody; ++i)
        {
            bw_direction(i, 0) = bw_cart(i, 0) * qx[idir] + bw_cart(i, 1) * qy[idir];
            wb_direction(0, i) = wb_cart(0, i) * qx[idir] + wb_cart(1, i) * qy[idir];
        }
        for (int i = 0; i != nbody; ++i)
        {
            std::complex<double> body_head = 0.0;
            std::complex<double> head_body = 0.0;
            for (int k = 0; k != nbody; ++k)
            {
                body_head += regular_body_sqrt(i, k) * bw_direction(k, 0);
                head_body += wb_direction(0, k) * regular_body_sqrt(k, i);
            }
            average(i + 1, 0) += area_weight * (-std::sqrt(TWO_PI) * body_head * i0);
            average(0, i + 1) += area_weight * (-std::sqrt(TWO_PI) * head_body * i0);
            for (int j = 0; j != nbody; ++j)
            {
                const auto constant = body_inv(i, j) - (i == j ? 1.0 : 0.0);
                body_average(i, j) += area_weight * (constant * qmax[idir] * qmax[idir] / 2.0 +
                                                     bw_direction(i, 0) * wb_direction(0, j) * i1);
            }
        }
    }

    const auto wc_body = apply_strict_2d_regular_body_legs(regular_body_sqrt, body_average);
    for (int i = 0; i != nbody; ++i)
        for (int j = 0; j != nbody; ++j) average(i + 1, j + 1) = wc_body(i, j);
    return average;
}

double strict_2d_inplane_cell_area(const PeriodicBoundaryData &pbc)
{
    const auto &a = pbc.latvec;
    const double cx = a.e12 * a.e23 - a.e13 * a.e22;
    const double cy = a.e13 * a.e21 - a.e11 * a.e23;
    const double cz = a.e11 * a.e22 - a.e12 * a.e21;
    const double area = std::sqrt(cx * cx + cy * cy + cz * cz);
    if (!(area > 0.0) || !std::isfinite(area))
        throw std::logic_error("strict 2D head/wing requires a finite in-plane cell area");
    return area;
}

Strict2dCoulombHeadNormalization strict_2d_coulomb_head_normalization(
    const PeriodicBoundaryData &pbc, const double auxiliary_monopole_norm_squared)
{
    if (!(auxiliary_monopole_norm_squared > 0.0) ||
        !std::isfinite(auxiliary_monopole_norm_squared))
        throw std::logic_error(
            "strict 2D auxiliary-basis monopole norm must be positive and finite");

    const double area = strict_2d_inplane_cell_area(pbc);
    const double coefficient =
        2.0 * TWO_PI * TWO_PI * auxiliary_monopole_norm_squared / area;
    return {area, auxiliary_monopole_norm_squared, coefficient,
            std::sqrt(coefficient / TWO_PI)};
}

matrix_m<std::complex<double>> strict_2d_transform_pw_wc_to_auxiliary_basis(
    const matrix_m<std::complex<double>> &pw_wc, const double pw_to_auxiliary_scale)
{
    if (pw_wc.nr() < 1 || pw_wc.nr() != pw_wc.nc() ||
        !(pw_to_auxiliary_scale > 0.0) || !std::isfinite(pw_to_auxiliary_scale))
        throw std::logic_error("strict 2D PW-to-auxiliary Wc transform is invalid");

    auto auxiliary_wc = pw_wc.copy();
    auxiliary_wc(0, 0) *= pw_to_auxiliary_scale * pw_to_auxiliary_scale;
    for (int i = 1; i != auxiliary_wc.nr(); ++i)
    {
        auxiliary_wc(0, i) *= pw_to_auxiliary_scale;
        auxiliary_wc(i, 0) *= pw_to_auxiliary_scale;
    }
    return auxiliary_wc;
}

void diele_func::configure_strict_2d_coulomb_head(const bool enabled,
                                                  const double auxiliary_monopole_norm_squared)
{
    configure_strict_2d_coulomb_head(enabled);
    if (enabled)
        strict_2d_pw_to_auxiliary_scale_ = strict_2d_coulomb_head_normalization(
            pbc_, auxiliary_monopole_norm_squared).pw_to_auxiliary_scale;
}

void diele_func::configure_strict_2d_coulomb_head(const bool enabled)
{
    use_2d_dielectric = enabled;
    strict_2d_pw_to_auxiliary_scale_ = 0.0;
}

bool diele_func::strict_2d_coulomb_head_configured() const noexcept
{
    return strict_2d_pw_to_auxiliary_scale_ > 0.0 &&
           std::isfinite(strict_2d_pw_to_auxiliary_scale_);
}

double diele_func::get_strict_2d_pw_to_auxiliary_scale() const
{
    if (!strict_2d_coulomb_head_configured())
        throw std::logic_error(
            "strict 2D auxiliary-basis monopole metadata was not configured");
    return strict_2d_pw_to_auxiliary_scale_;
}

void diele_func::normalize_ibz_star_weighted_occupations()
{
    const auto n_ibz = meanfield_df.get_n_kpoints();
    if (!use_soc || n_ibz == pbc_.get_n_cells_bvk()) return;
    if (!use_symmetry || symmetry_context_ == nullptr || n_ibz <= 0 ||
        symmetry_context_->count_kstar_members() !=
            static_cast<std::size_t>(pbc_.get_n_cells_bvk()))
        throw LIBRPA_RUNTIME_ERROR(
            "IBZ head/wing occupation conversion requires complete magnetic k-stars");
    for (int ik = 0; ik != n_ibz; ++ik)
    {
        const auto &star =
            find_symmetry_kstar_for_ibz_kpoint(*symmetry_context_, kfrac_band.at(ik));
        if (star.members.empty())
            throw LIBRPA_RUNTIME_ERROR("IBZ head/wing occupation conversion found an empty star");
        const double scale = static_cast<double>(pbc_.get_n_cells_bvk()) /
                             (static_cast<double>(n_ibz) * star.members.size());
        for (auto &weights : meanfield_df.get_weight())
            for (int band = 0; band != meanfield_df.get_n_states(); ++band)
            {
                const double occupation = weights(ik, band) * scale * n_ibz;
                if (!std::isfinite(occupation) || occupation < -1e-8 || occupation > 1.0 + 1e-8)
                    throw LIBRPA_RUNTIME_ERROR(
                        "IBZ SOC main occupations must carry geometric k-star weights "
                        "before head/wing normalization");
                weights(ik, band) *= scale;
            }
    }
}

void diele_func::init(double coulomb_eigen_threshold, const librpa_int::atpair_k_cplx_mat_t &Vq)
{
    this->n_abf = atomic_basis_abf_.nb_total;
    this->nk = this->kfrac_band.size();
    if (use_soc && nk < pbc_.get_n_cells_bvk())
    {
        if (!use_symmetry || symmetry_context_ == nullptr || !symmetry_context_->available ||
            symmetry_context_->spin_operations.empty() ||
            symmetry_context_->count_kstar_members() !=
                static_cast<std::size_t>(pbc_.get_n_cells_bvk()) ||
            !atomic_basis_wfc_.has_l_shells())
            throw LIBRPA_RUNTIME_ERROR(
                "IBZ SOC head/wing requires complete magnetic k-stars and AO shell metadata");
        const auto layouts =
            atomic_basis_wfc_.build_species_basis_layouts(symmetry_context_->atom_to_type);
        if (!can_restore_symmetry_kstar_meanfield(*symmetry_context_, layouts, meanfield_df,
                                                  kfrac_band, atom_nw))
            throw LIBRPA_RUNTIME_ERROR("IBZ SOC head/wing cannot restore the supplied eigenframe");
        if (!has_direct_full_bz_headwing_inputs() && use_kpara_eigvec_)
            throw LIBRPA_RUNTIME_ERROR(
                "IBZ-only SOC head/wing requires undistributed AO/band wave-function blocks; "
                "disable use_kpara_scf_eigvec or supply paired full-BZ inputs");
    }
    if (static_cast<int>(velocity_.size()) != n_spin)
        throw LIBRPA_RUNTIME_ERROR(
            "head/wing velocity spin dimension is inconsistent with meanfield");
    for (int ispin = 0; ispin != n_spin; ++ispin)
    {
        if (static_cast<int>(velocity_[ispin].size()) != nk)
            throw LIBRPA_RUNTIME_ERROR(
                "head/wing velocity k-point dimension is inconsistent with k path");
        for (int ik = 0; ik != nk; ++ik)
        {
            if (velocity_[ispin][ik].size() != 3)
                throw LIBRPA_RUNTIME_ERROR(
                    "head/wing velocity must contain three Cartesian components");
            for (int alpha = 0; alpha != 3; ++alpha)
            {
                const auto &vmat = velocity_[ispin][ik][alpha];
                if (vmat.nr != n_states || vmat.nc != n_states)
                    throw LIBRPA_RUNTIME_ERROR(
                        "head/wing velocity matrix size is inconsistent with bands");
            }
        }
    }
    if (has_direct_full_bz_headwing_inputs())
    {
        if (symmetry_context_ == nullptr ||
            static_cast<int>(direct_full_bz_velocity_.size()) != n_spin ||
            direct_full_bz_wfc_.get_n_spins() != n_spin ||
            direct_full_bz_wfc_.get_n_spinor() != meanfield_df.get_n_spinor() ||
            direct_full_bz_wfc_.get_n_states() != n_states ||
            direct_full_bz_wfc_.get_n_aos() != n_basis ||
            static_cast<int>(direct_full_bz_velocity_member_source_ik_.size()) != nk)
        {
            throw LIBRPA_RUNTIME_ERROR(
                "direct full-BZ head/wing inputs are inconsistent with symmetric meanfield");
        }
        for (int ik_ibz = 0; ik_ibz != nk; ++ik_ibz)
        {
            const auto &star = librpa_int::find_symmetry_kstar_for_ibz_kpoint(
                *symmetry_context_, kfrac_band[ik_ibz]);
            if (direct_full_bz_velocity_member_source_ik_[ik_ibz].size() != star.members.size())
            {
                throw LIBRPA_RUNTIME_ERROR(
                    "direct full-BZ velocity k-star mapping has an inconsistent member count");
            }
            for (const int ik_source : direct_full_bz_velocity_member_source_ik_[ik_ibz])
            {
                for (int ispin = 0; ispin != n_spin; ++ispin)
                {
                    if (ik_source < 0 ||
                        ik_source >= static_cast<int>(direct_full_bz_velocity_[ispin].size()) ||
                        direct_full_bz_velocity_[ispin][ik_source].size() != 3)
                    {
                        throw LIBRPA_RUNTIME_ERROR(
                            "direct full-BZ head/wing velocity has an invalid PyATB k point");
                    }
                    for (int alpha = 0; alpha != 3; ++alpha)
                    {
                        const auto &vmat = direct_full_bz_velocity_[ispin][ik_source][alpha];
                        if (vmat.nr != n_states || vmat.nc != n_states)
                        {
                            throw LIBRPA_RUNTIME_ERROR(
                                "direct full-BZ head/wing velocity matrix size is inconsistent "
                                "with bands");
                        }
                    }
                    for (int ispinor = 0; ispinor != meanfield_df.get_n_spinor(); ++ispinor)
                    {
                        const auto *wfc = direct_full_bz_wfc_.find_wfc(ispin, ispinor, ik_source);
                        if (wfc == nullptr || wfc->nr != n_states || wfc->nc != n_basis)
                        {
                            throw LIBRPA_RUNTIME_ERROR(
                                "direct full-BZ head/wing WFC has an invalid PyATB k point");
                        }
                    }
                }
            }
        }
    }
    int n_omega = this->omega.size();

    this->head.clear();
    this->head.resize(n_omega);
    for (int iomega = 0; iomega != n_omega; iomega++)
    {
        head[iomega].resize(3, 3, MAJOR::COL);
    }
};

void diele_func::init_wing(double coulomb_eigen_threshold, const atpair_k_cplx_mat_t &Vq)
{
    int n_omega = this->omega.size();
    this->n_abf = atomic_basis_abf_.nb_total;
    this->wing_mu.clear();
    this->wing_mu.resize(n_omega);
    this->wing.clear();
    this->n_nonsingular = n_abf;
    this->Lind.resize(3, 3, MAJOR::COL);
    for (int iomega = 0; iomega != n_omega; iomega++)
    {
        wing_mu[iomega].resize(n_abf, 3, MAJOR::COL);
    }
    get_Leb_points();
    if (use_2d_dielectric)
    {
        get_g_enclosing_gamma_2d();
        calculate_q_gamma_2d();
    }
    else
    {
        get_g_enclosing_gamma();
        calculate_q_gamma();
    }
    this->vol_gamma = rpa_headwing_gamma_cell_volume(pbc_, use_2d_dielectric);
    if (!(vol_gamma > 0.0) || !std::isfinite(vol_gamma))
        throw std::logic_error("head/wing Gamma-cell measure is invalid");

    if (comm_h.is_root())
        std::cout << "* Success: initalize and calculate lebdev points and q_gamma." << std::endl;
}

void diele_func::set_excluded_band_pairs(const HeadwingBandSelection &selection)
{
    if (!head.empty() || !wing_mu.empty() || use_kpara_eigvec_ || use_symmetry)
        throw LIBRPA_INVALID_ARGUMENT(
            "constrained optical selection must precede initialization and requires replicated "
            "full BZ");
    if (selection.size() != static_cast<std::size_t>(n_spin))
        throw LIBRPA_INVALID_ARGUMENT("constrained optical spin count differs from meanfield");
    for (const auto &spin : selection)
    {
        if (spin.size() != kfrac_band.size())
            throw LIBRPA_INVALID_ARGUMENT("constrained optical k count differs from meanfield");
        for (const auto &mask : spin)
            if (mask.size() != static_cast<std::size_t>(n_states) ||
                std::any_of(mask.begin(), mask.end(),
                            [](double p) { return !std::isfinite(p) || p < 0 || p > 1; }))
                throw LIBRPA_INVALID_ARGUMENT("invalid constrained optical endpoint mask");
    }
    excluded_band_pairs_ = selection;
}

double diele_func::retained_band_pair_weight(int spin, int k, int n, int m) const
{
    return excluded_band_pairs_.empty()
               ? 1.0
               : 1.0 - excluded_band_pairs_[spin][k][n] * excluded_band_pairs_[spin][k][m];
}

// intraband term is not considered
void diele_func::cal_head()
{
    using global::profiler;

    if (!excluded_band_pairs_.empty() && (use_symmetry || use_2d_dielectric))
        throw LIBRPA_INVALID_ARGUMENT(
            "constrained optical head requires full BZ and 3D dielectric");
    profiler.start("cal_head");

    const bool can_try_sym =
        use_symmetry && symmetry_context_ != nullptr && atomic_basis_wfc_.has_l_shells();
    const auto wfc_layouts =
        can_try_sym ? atomic_basis_wfc_.build_species_basis_layouts(symmetry_context_->atom_to_type)
                    : std::vector<SpeciesBasisLayout>{};
    const bool can_sym =
        can_try_sym &&
        (librpa_int::can_restore_symmetry_kstar_meanfield(
             *symmetry_context_, wfc_layouts, meanfield_df, kfrac_band, atom_nw) ||
         can_use_headwing_single_member_stars(
             *symmetry_context_, wfc_layouts, kfrac_band, atom_nw));

    if (debug && use_symmetry && comm_h.is_root())
    {
        std::string reason;
        if (symmetry_context_ == nullptr)
            reason = "symmetry context is not set";
        else if (!atomic_basis_wfc_.has_l_shells())
            reason = "wave-function basis has no l-shell metadata";
        else if (wfc_layouts.empty())
            reason = "wave-function species layouts are empty";
        else if (!symmetry_context_->available)
            reason = "symmetry context is not available";
        else if (symmetry_context_->kstars.empty())
            reason = "k-star table is empty";
        else if (meanfield_df.get_n_kpoints() != static_cast<int>(kfrac_band.size()))
            reason = "meanfield and active k-list sizes differ";
        else if (symmetry_context_->kstars.size() != kfrac_band.size())
            reason = "k-star count does not match active k-list";
        else if (symmetry_context_->count_kstar_members() <= kfrac_band.size())
            reason = "active k-list is already full BZ";
        else
            reason = "all symmetry restore checks passed";
        std::cout << "Head symmetry restore for analytic head: "
                  << (can_sym ? "active" : "fallback") << " (" << reason << ")."
                  << std::endl;
    }

    if (can_sym)
        cal_head_symmetric();
    else
        cal_head_full_bz();

    // Common post-processing: apply dielectric unit and spin prefactor, add the
    // 1 contribution on the diagonal. Identical for both paths.
    const double dielectric_unit = cal_factor("head");
    for (int alpha = 0; alpha != 3; alpha++)
    {
        for (int beta = 0; beta != 3; beta++)
        {
            for (size_t iomega = 0; iomega != this->omega.size(); iomega++)
            {
                this->head.at(iomega)(alpha, beta) *=
                    dielectric_unit * headwing_spin_prefactor(n_spin, use_soc);
                if (alpha == beta)
                {
                    this->head.at(iomega)(alpha, beta) += std::complex<double>(1.0, 0.0);
                }
            }
        }
    }
    global::ofs_myid << "* Success: calculate head term." << std::endl;
    profiler.stop("cal_head");
};

void diele_func::cal_head_full_bz()
{
    // Historical full-BZ summation. The k-grid must already cover the full BZ.
    // wg is indexed as wg(ik, ib) so that k-dependent occupations are honored.
    std::complex<double> tmp;
    const bool use_kblacs = use_matching_kpoint_blacs(nk, kblacs_ctxt_);
    const auto kpoints = headwing_local_kpoint_roots(nk, kblacs_ctxt_);
    std::vector<std::array<std::complex<double>, 9>> head_k_iomega0(as_size(nk));
    for (auto &head_k : head_k_iomega0) head_k.fill({0.0, 0.0});

    for (int ispin = 0; ispin != n_spin; ispin++)
    {
        auto &wg = this->meanfield_df.get_weight()[ispin];
        auto &eigenvalues = this->meanfield_df.get_eigenvals()[ispin];
        const auto &velocity = this->velocity_[ispin];
        for (const int ik : kpoints)
        {
            for (int iocc = 0; iocc != n_states; iocc++)
            {
                for (int iunocc = 0; iunocc != n_states; iunocc++)
                {
                    if (iocc < iunocc)
                    {
                        const double retained = retained_band_pair_weight(ispin, ik, iocc, iunocc);
                        if (retained == 0.0) continue;
                        double egap =
                            (eigenvalues(ik, iocc) - eigenvalues(ik, iunocc));  // * HA2EV;
                        // NOTE: wg is matrix(n_kpoints, n_states); index with (ik, ib) not flat
                        // buffer, otherwise the k-dependence of the occupation is silently
                        // dropped. For an insulator all rows are equal so this is a numerical
                        // no-op, but it is required for correctness on metals / IBZ input.
                        const double factor = headwing_transition_weight(
                            wg(ik, iocc), wg(ik, iunocc), n_spin, use_soc);
                        if (factor > 1.e-8)
                        {
                            for (int alpha = 0; alpha != 3; alpha++)
                            {
                                for (int beta = 0; beta != 3; beta++)
                                {
                                    for (size_t iomega = 0; iomega != this->omega.size(); iomega++)
                                    {
                                        double omega_ev = this->omega[iomega];  // * HA2EV;
                                        tmp = 2.0 * factor * retained *
                                              velocity[ik][alpha](iunocc, iocc) *
                                              velocity[ik][beta](iocc, iunocc) /
                                              (egap * egap + omega_ev * omega_ev) / egap;
                                        this->head.at(iomega)(alpha, beta) -= tmp;
                                        if (iomega == 0)
                                            head_k_iomega0.at(as_size(ik)).at(
                                                as_size(alpha * 3 + beta)) -= tmp;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (use_kblacs) allreduce_head_matrices(this->head, comm_h.comm);
    if (comm_h.is_root())
    {
        for (int ik = 0; ik != nk; ++ik)
            print_head_k_contribution("full_bz", ik, kfrac_band[ik],
                                      head_k_iomega0.at(as_size(ik)));
    }
}

void diele_func::cal_head_symmetric()
{
    // Symmetry-aware head: sum over the full BZ by looping IBZ k-points and, for
    // each, every member of the k-star. Full-BZ PyATB velocity is selected at
    // the member k point when available; otherwise the historical IBZ rotation
    // fallback is used. The eigenvalues are symmetry-invariant, so the IBZ gap
    // is reused directly.
    if (symmetry_context_ == nullptr)
        throw std::runtime_error("cal_head_symmetric: symmetry context is not set");
    const auto& ctx = *symmetry_context_;

    // Build the per-member BZ k-point targets so the rotated quantities land on
    // the same grid keys that the rest of the code expects (mirrors the
    // get_symmetry_restored_gf_cplx_imagtimes_Rs convention).
    const auto member_targets =
        librpa_int::build_symmetry_kstar_member_kfrac_targets(ctx, pbc_);

    // Two storage conventions share this loop. Native ABACUS band_out carries the
    // k-star multiplicity in the IBZ occupation (2*|star|/N_k per point), so every
    // star member may take only 1/|star| of its representative's weight. Uniform
    // inputs (PyATB bundle, FHI-aims) store the plain occupation, so the active-grid
    // rescaling nk/n_kpoints_bz already gives each member the physical BZ weight.
    // The SOC route normalizes its occupations to f/N_IBZ beforehand and keeps the
    // active-grid rescaling in both conventions.
    const std::size_t n_kpoints_bz = ctx.count_kstar_members();
    const double bz_weight_scale = static_cast<double>(nk) / static_cast<double>(n_kpoints_bz);
    const bool use_kblacs = use_matching_kpoint_blacs(nk, kblacs_ctxt_);

    // Debug self-verification accumulator: independently accumulate the head
    // using the same per-BZ-k weight on the rotated velocities, then compare.
    std::vector<std::array<std::array<std::complex<double>, 3>, 3>> head_check(this->omega.size());
    if (debug)
        for (auto &h : head_check)
            for (auto &row : h) row.fill({0.0, 0.0});

    for (int ispin = 0; ispin != n_spin; ispin++)
    {
        auto &wg = this->meanfield_df.get_weight()[ispin];
        auto &eigenvalues = this->meanfield_df.get_eigenvals()[ispin];
        const auto &velocity = this->velocity_[ispin];

        for (int ik_ibz = 0; ik_ibz != nk; ik_ibz++)
        {
            const auto& k_ibz = kfrac_band[ik_ibz];
            const auto& star = librpa_int::find_symmetry_kstar_for_ibz_kpoint(ctx, k_ibz);
            if (star.members.empty())
                throw std::runtime_error("cal_head_symmetric: empty k-star");

            if (use_kblacs)
            {
                if (!kblacs_ctxt_->owns_kpoint(ik_ibz) || kblacs_ctxt_->comm_blacs_h.myid != 0)
                    continue;
            }
            else
            {
                const auto *C_ibz_ptr = meanfield_df.find_wfc(ispin, 0, ik_ibz);
                const int owner_rank = find_mpi_owner_rank(C_ibz_ptr != nullptr, comm_h.comm);
                if (owner_rank < 0)
                    throw std::runtime_error(
                        "cal_head_symmetric: no rank owns the IBZ eigenvectors");
                if (comm_h.myid != owner_rank) continue;
            }

            for (std::size_t imember = 0; imember != star.members.size(); ++imember)
            {
                const auto &member = star.members[imember];
                const auto &k_bz =
                    member_targets.empty() ? member.k_bz : member_targets[ik_ibz][imember];
                std::array<std::complex<double>, 9> head_k_iomega0{};

                (void)k_bz;
                const auto v_band_bz = has_direct_full_bz_headwing_inputs()
                                          ? direct_full_bz_velocity_for_kstar_member(
                                                direct_full_bz_velocity_,
                                                direct_full_bz_velocity_member_source_ik_, ispin,
                                                ik_ibz, imember)
                                          : rotate_headwing_velocity_to_kstar_member(
                                                ctx, member,
                                                {velocity[ik_ibz][0], velocity[ik_ibz][1],
                                                 velocity[ik_ibz][2]},
                                                n_states, member.time_reversal);

                // Sum over band pairs. Eigenvalues are symmetry-invariant, so the
                // IBZ gap Delta_cv applies to every star member unchanged.
                for (int iocc = 0; iocc != n_states; iocc++)
                {
                    for (int iunocc = 0; iunocc != n_states; iunocc++)
                    {
                        if (iocc >= iunocc) continue;
                        const double member_scale =
                            (use_soc || !ibz_occupations_star_weighted)
                                ? bz_weight_scale
                                : 1.0 / static_cast<double>(star.members.size());
                        const double factor =
                            member_scale * headwing_transition_weight(wg(ik_ibz, iocc),
                                                                      wg(ik_ibz, iunocc), n_spin,
                                                                      use_soc);
                        if (factor <= 1.e-8) continue;

                        const double egap =
                            (eigenvalues(ik_ibz, iocc) - eigenvalues(ik_ibz, iunocc));

                        for (int alpha = 0; alpha != 3; ++alpha)
                        {
                            for (int beta = 0; beta != 3; ++beta)
                            {
                                for (size_t iomega = 0; iomega != this->omega.size(); iomega++)
                                {
                                    const double omega_ev = this->omega[iomega];
                                    const std::complex<double> tmp =
                                        2.0 * factor * v_band_bz[alpha](iunocc, iocc) *
                                        v_band_bz[beta](iocc, iunocc) /
                                        (egap * egap + omega_ev * omega_ev) / egap;
                                    this->head.at(iomega)(alpha, beta) -= tmp;
                                    if (iomega == 0)
                                        head_k_iomega0.at(as_size(alpha * 3 + beta)) -= tmp;
                                    if (debug) head_check[iomega][alpha][beta] -= tmp;
                                }
                            }
                        }
                    }
                }
                if (comm_h.is_root())
                    print_head_k_contribution("sym_restored", ik_ibz, k_bz, head_k_iomega0);
            }
        }
    }

    allreduce_head_matrices(this->head, comm_h.comm);
    if (debug) allreduce_head_check(head_check, comm_h.comm);

    // Self-verification: compare the symmetric-path head (this->head) against the
    // independent full-BZ-convention accumulation (head_check). The symmetric path
    // uses wg(ibz) and sums |star| members; the check uses wg(bz)=wg(ibz)/|star|.
    // Both traverse the identical {BZ k, v(k), Delta, wg(k)} set, so they must
    // agree to machine precision (the only difference is the order of summation).
    // NOTE: this->head has NOT yet been scaled by dielectric_unit/spin_prefactor
    // (that happens in the cal_head dispatcher after this function returns), and
    // head_check was accumulated with the same unscaled formula, so the raw sums
    // are directly comparable.
    if (debug && global::mpi_comm_global_h.is_root())
    {
        double max_abs_diff = 0.0;
        double max_abs_val = 0.0;
        for (size_t iw = 0; iw < this->omega.size(); ++iw)
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                {
                    const auto dv = this->head.at(iw)(a, b) - head_check[iw][a][b];
                    max_abs_diff = std::max(max_abs_diff, std::abs(dv));
                    max_abs_val = std::max(max_abs_val, std::abs(this->head.at(iw)(a, b)));
                }
        const double rel_diff = (max_abs_val > 0) ? max_abs_diff / max_abs_val : 0.0;
        std::cout << "[cal_head_symmetric self-check] head_sym vs head_fullbz_convention: "
                  << "max_abs_diff=" << max_abs_diff << ", max_abs_val=" << max_abs_val
                  << ", rel_diff=" << rel_diff << std::endl;
        if (rel_diff > 1e-10 && max_abs_val > 1e-12)
        {
            std::cerr << "WARNING: cal_head_symmetric self-check rel_diff=" << rel_diff
                      << " exceeds 1e-10! Symmetric and full-BZ-convention heads disagree."
                      << std::endl;
        }
        else
        {
            std::cout << "[cal_head_symmetric self-check] PASSED: symmetric head == full-BZ head "
                      << "(rel_diff < 1e-10)." << std::endl;
        }
    }
}

double diele_func::cal_factor(std::string name)
{
    const auto &latvec = pbc_.latvec;
    if (use_2d_dielectric)
    {
        const double inplane_cell_area = strict_2d_inplane_cell_area(pbc_);
        if (name == "head") return strict_2d_head_prefactor(inplane_cell_area);
        if (name == "wing") return strict_2d_wing_prefactor(inplane_cell_area);
        throw std::logic_error("Unsupported value for head/wing factor");
    }

    const double primitive_cell_volume = std::abs(latvec.Det());
    if (name == "head")
    {
        return 2 * TWO_PI / primitive_cell_volume;
    }
    if (name == "wing")
    {
        return 2 * std::sqrt(2 * TWO_PI / primitive_cell_volume);
    }
    throw std::logic_error("Unsupported value for head/wing factor");
};

void diele_func::set_0_wing()
{
    int n_lambda = this->n_nonsingular - 1;
    for (int alpha = 0; alpha != 3; alpha++)
    {
        for (std::size_t iomega = 0; iomega != this->omega.size(); iomega++)
        {
            for (int mu = 0; mu != n_abf; mu++)
            {
                this->wing_mu.at(iomega)(mu, alpha) = 0.0;
            }
        }
    }
};

matrix_m<std::complex<double>> diele_func::get_rpa_chi0v_head(const int ifreq) const
{
    if (ifreq < 0 || static_cast<std::size_t>(ifreq) >= head.size())
    {
        throw std::runtime_error("RPA chi0*v head requested before dielectric head is available");
    }

    auto chi0v_head = head.at(ifreq).copy();
    chi0v_head *= -1.0;
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        chi0v_head(alpha, alpha) += 1.0;
    }
    return chi0v_head;
}

matrix_m<std::complex<double>> diele_func::get_rpa_chi0v_wing(const int ifreq) const
{
    if (ifreq < 0 || static_cast<std::size_t>(ifreq) >= wing.size())
    {
        throw std::runtime_error("RPA chi0*v wing requested before dielectric wing is available");
    }

    auto chi0v_wing = wing.at(ifreq).copy();
    chi0v_wing *= -1.0;
    return chi0v_wing;
}

SternheimerRpaHeadwingInput diele_func::get_sternheimer_rpa_headwing_input(
    const int ifreq, const RpaHeadwingSettings &settings) const
{
    if (settings.rpa_headwing_mode != "qavg" && settings.rpa_headwing_mode != "head_only")
    {
        throw std::logic_error("ST-RPA head/wing mode must be qavg or head_only");
    }

    const auto chi0v_head = get_rpa_chi0v_head(ifreq);
    SternheimerRpaHeadwingInput result;
    result.mode = settings.rpa_headwing_mode;
    result.body_start = rpa_headwing_regular_body_start_channel(settings);
    result.head = ComplexMatrix(3, 3);
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        for (int beta = 0; beta != 3; ++beta)
        {
            result.head(alpha, beta) = chi0v_head(alpha, beta);
        }
    }

    if (result.mode == "head_only")
    {
        return result;
    }
    if (ifreq < 0 || static_cast<std::size_t>(ifreq) >= wing_mu.size())
    {
        throw std::runtime_error("ST-RPA qavg requested before analytic wing is available");
    }
    if (qx_leb.size() != qy_leb.size() || qx_leb.size() != qz_leb.size() ||
        qx_leb.size() != qw_leb.size() || qx_leb.size() != q_gamma.size())
    {
        throw std::logic_error("ST-RPA head/wing angular quadrature data are inconsistent");
    }

    // cal_wing stores the dielectric-function convention. Negating here gives
    // the chi0*v convention returned by get_rpa_chi0v_wing after the usual
    // sqrt(V) auxiliary-to-Coulomb transformation.
    result.wing_mu = ComplexMatrix(n_abf, 3);
    for (int mu = 0; mu != n_abf; ++mu)
    {
        for (int alpha = 0; alpha != 3; ++alpha)
        {
            result.wing_mu(mu, alpha) = -wing_mu.at(ifreq)(mu, alpha);
        }
    }

    const double volume = rpa_headwing_gamma_cell_volume(pbc_, settings.use_2d_dielectric);
    result.strict_2d_radial = use_strict_2d_rpa_trace_log_average(settings);
    if (result.strict_2d_radial)
    {
        result.gamma_area = strict_2d_physical_gamma_cell_area(volume);
    }
    result.directions.reserve(qw_leb.size());
    for (std::size_t ileb = 0; ileb != qw_leb.size(); ++ileb)
    {
        if (result.strict_2d_radial)
        {
            result.directions.push_back({{{qx_leb[ileb], qy_leb[ileb], qz_leb[ileb]}},
                                         qw_leb[ileb], strict_2d_physical_q(q_gamma[ileb])});
        }
        else
        {
            const double radial_weight =
                settings.use_2d_dielectric
                    ? std::pow(q_gamma[ileb], 2) / (2.0 * volume)
                    : std::pow(q_gamma[ileb], 3) / (3.0 * volume);
            result.directions.push_back(
                {{{qx_leb[ileb], qy_leb[ileb], qz_leb[ileb]}},
                 qw_leb[ileb] * radial_weight, 0.0});
        }
    }
    return result;
}

void diele_func::cal_wing(const Cs_LRI &Cs_data, double coulomb_eigen_threshold,
                          const atpair_k_cplx_mat_t &Vq)
{
#ifndef LIBRPA_USE_LIBRI
    throw LIBRPA_RUNTIME_ERROR(
        "Analytic optical wing requires LibRI tensor communication; build with "
        "LIBRPA_USE_LIBRI=ON");
#endif
    if (!excluded_band_pairs_.empty() && (use_symmetry || use_2d_dielectric))
        throw LIBRPA_INVALID_ARGUMENT(
            "constrained optical wing requires full BZ and 3D dielectric");
    const bool can_try_sym =
        use_symmetry && symmetry_context_ != nullptr && atomic_basis_wfc_.has_l_shells();
    const auto wfc_layouts =
        can_try_sym ? atomic_basis_wfc_.build_species_basis_layouts(symmetry_context_->atom_to_type)
                    : std::vector<SpeciesBasisLayout>{};
    // Single-member stars already cover the complete BZ. Keep their native
    // k-BLACS WFC blocks on the full-BZ route; only reduced stars need WFC
    // reconstruction, whose source-only input must remain undistributed.
    const bool can_sym =
        can_try_sym && librpa_int::can_restore_symmetry_kstar_meanfield(
                           *symmetry_context_, wfc_layouts, meanfield_df, kfrac_band, atom_nw);

    if (debug && use_symmetry && comm_h.is_root())
    {
        std::string reason;
        if (symmetry_context_ == nullptr)
            reason = "symmetry context is not set";
        else if (!atomic_basis_wfc_.has_l_shells())
            reason = "wave-function basis has no l-shell metadata";
        else if (wfc_layouts.empty())
            reason = "wave-function species layouts are empty";
        else if (!symmetry_context_->available)
            reason = "symmetry context is not available";
        else if (symmetry_context_->kstars.empty())
            reason = "k-star table is empty";
        else if (meanfield_df.get_n_kpoints() != static_cast<int>(kfrac_band.size()))
            reason = "meanfield and active k-list sizes differ";
        else if (symmetry_context_->kstars.size() != kfrac_band.size())
            reason = "k-star count does not match active k-list";
        else if (symmetry_context_->count_kstar_members() <= kfrac_band.size())
            reason = "active k-list is already full BZ";
        else
            reason = "all symmetry restore checks passed";
        std::cout << "Wing symmetry restore for analytic wing: "
                  << (can_sym ? "active" : "fallback") << " (" << reason << ")."
                  << std::endl;
    }

    if (can_sym)
        cal_wing_symmetric(Cs_data, coulomb_eigen_threshold, Vq);
    else
        cal_wing_full_bz(Cs_data, coulomb_eigen_threshold, Vq);
}

void diele_func::cal_wing_full_bz(const Cs_LRI &Cs_data, double coulomb_eigen_threshold,
                                  const atpair_k_cplx_mat_t &Vq)
{
    using global::profiler;

    profiler.start("cal_wing_mu");
    init_wing(coulomb_eigen_threshold, Vq);
    std::vector<std::complex<double>> local_wing_mu;
    local_wing_mu.resize(this->omega.size() * 3 * n_abf, 0.0);
    std::vector<std::complex<double>> local_wing_mu_k_iomega0(
        as_size(nk) * as_size(n_abf) * 3, 0.0);
    const bool use_kblacs = use_kpara_eigvec_;
    if (use_kblacs &&
        (!use_matching_kpoint_blacs(nk, kblacs_ctxt_) || desc_wfc_kblacs_ == nullptr ||
         !desc_wfc_kblacs_->is_initialized()))
    {
        throw LIBRPA_RUNTIME_ERROR(
            "k-local head/wing requires an initialized SCF k-BLACS context and "
            "wave-function descriptor");
    }
    const BlacsCtxtHandler &wing_blacs_h = use_kblacs ? kblacs_ctxt_->blacs_h : blacs_h;
    const auto kpoints_local = headwing_local_kpoints(nk, use_kblacs ? kblacs_ctxt_ : nullptr);

    ArrayDesc desc_nao_nao(wing_blacs_h);
    desc_nao_nao.init_1b1p(n_basis, n_basis, 0, 0);
    std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<double>>> Cs_IJ;
    HeadwingCsIJKMap Cs_IJ_k;
    if (use_kblacs)
    {
        profiler.start("headwing_transform_Cs2mnk_kblacs_para");
        const auto targets = build_headwing_full_bz_fourier_targets(kfrac_band);
        Cs_IJ_k = redistribute_headwing_cs_ijk(
            Cs_data, atomic_basis_wfc_, atomic_basis_abf_, targets, kpoints_local,
            desc_nao_nao, comm_h);
    }
    else
    {
        const auto set_IJ_nao_nao = get_necessary_IJ_from_block_2D(
            atomic_basis_wfc_, atomic_basis_wfc_, desc_nao_nao);
        const auto s0_s1 = get_s0_s1_for_comm_map2_first(set_IJ_nao_nao);
        Cs_IJ = comm_map2_first(comm_h.comm, Cs_data.data_libri, s0_s1.first, s0_s1.second);
    }

    // #pragma omp parallel for schedule(dynamic) collapse(2)
    for (int mu = 0; mu < n_abf; ++mu)
    {
        for (const int ik : kpoints_local)
        {
            for (int isp = 0; isp != n_spin; isp++)
            {
                auto desc_C_mnk =
                    use_kblacs
                        ? transform_Cs2mnk_kblacs(ik, ik, mu, Cs_IJ_k, wing_blacs_h, nullptr,
                                                  isp)
                        : transform_Cs2mnk(ik, mu, Cs_IJ, isp);
                auto &desc_nband_nband = desc_C_mnk.first;
                auto &C_mnk = desc_C_mnk.second;
                print_wing_cmnk_probe("full_bz", mu, kfrac_band[ik], desc_nband_nband, C_mnk,
                                      debug);
                const bool use_soc_wing = meanfield_df.get_n_spinor() > 1;
                const auto &eigenvalues = this->meanfield_df.get_eigenvals();
                const auto &wg = this->meanfield_df.get_weight()[isp];
                const auto &velocity = this->velocity_[isp][ik];
                auto *wing_mu_for_mu = local_wing_mu.data() + as_size(mu) * this->omega.size() * 3;
                auto *wing_mu_k_iomega0_for_mu =
                    local_wing_mu_k_iomega0.data() + as_size(ik * n_abf + mu) * 3;

                for (int iocc = 0; iocc != n_states; iocc++)
                {
                    const int loc_m = desc_nband_nband.indx_g2l_r(iocc);
                    if (loc_m < 0) continue;

                    for (int iunocc = iocc + 1; iunocc != n_states; iunocc++)
                    {
                        const double retained = retained_band_pair_weight(isp, ik, iocc, iunocc);
                        if (retained == 0.0) continue;
                        const int loc_n = desc_nband_nband.indx_g2l_c(iunocc);
                        if (loc_n < 0) continue;

                        const double egap =
                            eigenvalues[isp](ik, iunocc) - eigenvalues[isp](ik, iocc);
                        double factor1 = 0.0;
                        double factor2 = 0.0;
                        if (use_soc_wing)
                        {
                            factor1 = wg(ik, iocc) * (1.0 - wg(ik, iunocc) * nk);
                            factor2 = wg(ik, iunocc) * (1.0 - wg(ik, iocc) * nk);
                        }
                        else
                        {
                            factor1 = wg(ik, iocc) / 2 * n_spin *
                                      (1.0 - wg(ik, iunocc) / 2 * n_spin * nk);
                            factor2 = wg(ik, iunocc) / 2 * n_spin *
                                      (1.0 - wg(ik, iocc) / 2 * n_spin * nk);
                        }
                        if (factor1 <= 1.e-8 && factor2 <= 1.e-8) continue;
                        factor1 *= retained;
                        factor2 *= retained;

                        const auto c_mn = C_mnk(loc_m, loc_n);
                        const std::array<std::complex<double>, 3> velocity_unocc_occ{
                            velocity[0](iunocc, iocc), velocity[1](iunocc, iocc),
                            velocity[2](iunocc, iocc)};
                        accumulate_wing_mu_for_pair(this->omega, velocity_unocc_occ, c_mn, egap,
                                                    factor1, factor2, wing_mu_for_mu,
                                                    wing_mu_k_iomega0_for_mu);
                    }
                }
            }
            // profiler.stop("compute_wing");
        }
    }

    if (comm_h.is_root())
    {
        for (int ik = 0; ik != nk; ++ik)
        {
            const auto begin = local_wing_mu_k_iomega0.begin() + as_size(ik * n_abf) * 3;
            const auto end = begin + as_size(n_abf) * 3;
            print_wing_mu_k_contribution_gram("full_bz", ik, kfrac_band[ik],
                                              {begin, end}, n_abf);
        }
    }
    if (use_kblacs)
    {
        Cs_IJ_k.clear();
        profiler.stop("headwing_transform_Cs2mnk_kblacs_para");
    }

    profiler.start("Comm_wing");
    MPI_Allreduce(MPI_IN_PLACE, local_wing_mu.data(), static_cast<int>(local_wing_mu.size()),
                  MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);
    profiler.stop("Comm_wing");
    double dielectric_unit = cal_factor("wing");

    for (int alpha = 0; alpha != 3; alpha++)
    {
        for (int mu = 0; mu != n_abf; mu++)
        {
            for (std::size_t iomega = 0; iomega != this->omega.size(); iomega++)
            {
                const std::size_t index =
                    as_size(mu) * this->omega.size() * 3 + iomega * 3 + as_size(alpha);
                this->wing_mu.at(iomega)(mu, alpha) = local_wing_mu[index];
                this->wing_mu.at(iomega)(mu, alpha) *=
                    -dielectric_unit * headwing_spin_prefactor(n_spin, use_soc);
            }
        }
    }
    // transform_mu_to_lambda();
    if (comm_h.is_root()) std::cout << "* Success: calculate wing term." << std::endl;

    // this->wing_mu.clear();
    release_free_mem();
    profiler.stop("cal_wing_mu");
};

void diele_func::cal_wing_symmetric(const Cs_LRI &Cs_data, double coulomb_eigen_threshold,
                                    const atpair_k_cplx_mat_t &Vq)
{
    using global::profiler;
    profiler.start("cal_wing_mu");

    init_wing(coulomb_eigen_threshold, Vq);
    std::vector<std::complex<double>> local_wing_mu;
    local_wing_mu.resize(this->omega.size() * 3 * n_abf, 0.0);

    const bool use_kblacs = use_kpara_eigvec_;
    if (use_kblacs &&
        (!use_matching_kpoint_blacs(nk, kblacs_ctxt_) || desc_wfc_kblacs_ == nullptr ||
         !desc_wfc_kblacs_->is_initialized()))
    {
        throw LIBRPA_RUNTIME_ERROR(
            "k-local symmetric head/wing requires an initialized SCF k-BLACS context and "
            "wave-function descriptor");
    }
    const BlacsCtxtHandler &wing_blacs_h = use_kblacs ? kblacs_ctxt_->blacs_h : blacs_h;
    const auto kpoints_local = headwing_local_kpoints(nk, use_kblacs ? kblacs_ctxt_ : nullptr);

    if (symmetry_context_ == nullptr)
        throw std::runtime_error("cal_wing_symmetric: symmetry context is not set");
    const auto &ctx = *symmetry_context_;
    const auto member_targets =
        librpa_int::build_symmetry_kstar_member_kfrac_targets(ctx, pbc_);
    const auto fourier_targets = build_headwing_symmetry_fourier_targets(ctx, pbc_, kfrac_band);

    ArrayDesc desc_nao_nao(wing_blacs_h);
    desc_nao_nao.init_1b1p(n_basis, n_basis, 0, 0);
    std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<double>>> Cs_IJ;
    HeadwingCsIJKMap Cs_IJ_k;
    if (use_kblacs)
    {
        profiler.start("headwing_transform_Cs2mnk_kblacs_para");
        profiler.start("headwing_transform_Cs2mnk_sym_kblacs_para");
        Cs_IJ_k = redistribute_headwing_cs_ijk(
            Cs_data, atomic_basis_wfc_, atomic_basis_abf_, fourier_targets.targets,
            kpoints_local, desc_nao_nao, comm_h);
    }
    else
    {
        const auto set_IJ_nao_nao = get_necessary_IJ_from_block_2D(
            atomic_basis_wfc_, atomic_basis_wfc_, desc_nao_nao);
        const auto s0_s1 = get_s0_s1_for_comm_map2_first(set_IJ_nao_nao);
        Cs_IJ = comm_map2_first(comm_h.comm, Cs_data.data_libri, s0_s1.first, s0_s1.second);
    }

    const int n_kpoints_ibz = nk;
    const int n_spinor = meanfield_df.get_n_spinor();
    const int n_kpoints_bz = static_cast<int>(ctx.count_kstar_members());
    const double bz_weight_scale_wing =
        static_cast<double>(n_kpoints_ibz) / static_cast<double>(n_kpoints_bz);
    const bool source_rank = wing_blacs_h.myprow == 0 && wing_blacs_h.mypcol == 0;
    const bool use_direct_inputs = has_direct_full_bz_headwing_inputs();
    if (!use_direct_inputs && use_kblacs)
        throw LIBRPA_RUNTIME_ERROR(
            "IBZ-only head/wing reconstruction requires undistributed AO/band WFC blocks");
    const auto wfc_layouts = atomic_basis_wfc_.build_species_basis_layouts(ctx.atom_to_type);

    for (const int ik_ibz : kpoints_local)
    {
        const auto &k_ibz = kfrac_band[ik_ibz];
        const auto &star = librpa_int::find_symmetry_kstar_for_ibz_kpoint(ctx, k_ibz);
        if (star.members.empty()) throw std::runtime_error("cal_wing_symmetric: empty k-star");

        // Replicate only the current representative's paired components. The
        // caller may own whole WFC blocks on different MPI ranks; no full-BZ
        // coefficient cache is constructed by this route.
        std::vector<std::vector<ComplexMatrix>> source_wfc(n_spin);
        if (!use_direct_inputs)
            for (int ispin = 0; ispin != n_spin; ++ispin)
            {
                source_wfc[ispin].resize(n_spinor);
                for (int component = 0; component != n_spinor; ++component)
                {
                    const auto *local = meanfield_df.find_wfc(ispin, component, ik_ibz);
                    const bool complete =
                        local != nullptr && local->nr == n_states && local->nc == n_basis;
                    const int owner = find_mpi_owner_rank(complete, comm_h.comm);
                    if (owner < 0)
                        throw LIBRPA_RUNTIME_ERROR(
                            "IBZ head/wing is missing a complete source WFC component");
                    auto &source = source_wfc[ispin][component];
                    if (comm_h.myid == owner) source = *local;
                    broadcast_ComplexMatrix(source, owner, comm_h.comm);
                }
            }

        for (std::size_t imember = 0; imember != star.members.size(); ++imember)
        {
            const auto &member = star.members[imember];
            const auto &k_bz =
                member_targets.empty() ? member.k_bz : member_targets[ik_ibz][imember];
            std::vector<std::complex<double>> member_wing_mu_iomega0(as_size(n_abf) * 3, 0.0);
            const int target_id =
                fourier_targets.target_ids_by_ibz_member.at(ik_ibz).at(imember);

            std::vector<std::array<ComplexMatrix, 3>> velocity_bz(n_spin);
            for (int ispin = 0; ispin != n_spin; ++ispin)
            {
                velocity_bz[ispin] =
                    use_direct_inputs
                        ? direct_full_bz_velocity_for_kstar_member(
                              direct_full_bz_velocity_, direct_full_bz_velocity_member_source_ik_,
                              ispin, ik_ibz, imember)
                        : rotate_headwing_velocity_to_kstar_member(
                              ctx, member,
                              {velocity_[ispin][ik_ibz][0], velocity_[ispin][ik_ibz][1],
                               velocity_[ispin][ik_ibz][2]},
                              n_states, member.time_reversal);
            }

            std::vector<std::vector<ComplexMatrix>> wfc_bz_storage(n_spin);
            std::vector<std::vector<const ComplexMatrix *>> wfc_bz_ptrs(n_spin);
            for (int ispin = 0; ispin != n_spin; ++ispin)
            {
                wfc_bz_storage[ispin].resize(n_spinor);
                wfc_bz_ptrs[ispin].resize(n_spinor, nullptr);
                if (!use_direct_inputs)
                {
                    std::exception_ptr restore_error;
                    try
                    {
                        if (source_rank)
                        {
                            if (n_spinor == 2)
                            {
                                const auto restored = rotate_headwing_spinor_wfc_to_kstar_member(
                                    ctx, member, wfc_layouts, atom_nw, k_ibz,
                                    {source_wfc[ispin][0], source_wfc[ispin][1]}, &k_bz);
                                for (int component = 0; component != 2; ++component)
                                    wfc_bz_storage[ispin][component] = restored[component];
                            }
                            else
                                wfc_bz_storage[ispin][0] = rotate_headwing_wfc_to_kstar_member(
                                    ctx, member, wfc_layouts, atom_nw, k_ibz, source_wfc[ispin][0],
                                    &k_bz);
                            for (int component = 0; component != n_spinor; ++component)
                                wfc_bz_ptrs[ispin][component] = &wfc_bz_storage[ispin][component];
                        }
                    }
                    catch (...)
                    {
                        restore_error = std::current_exception();
                    }
                    // All ranks must reject a failed root reconstruction before
                    // entering the distributed RI charge-vertex transform.
                    const int failed = restore_error ? 1 : 0;
                    int any_failed = 0;
                    comm_h.allreduce(&failed, &any_failed, 1, MPI_MAX);
                    if (any_failed)
                    {
                        if (restore_error) std::rethrow_exception(restore_error);
                        throw LIBRPA_RUNTIME_ERROR(
                            "IBZ head/wing WFC reconstruction failed on another MPI rank");
                    }
                }
                for (int ispinor = 0; ispinor != n_spinor; ++ispinor)
                {
                    if (!use_direct_inputs || (!use_kblacs && !source_rank)) continue;
                    const auto &wfc_full = direct_full_bz_wfc_for_kstar_member(
                        direct_full_bz_wfc_, direct_full_bz_velocity_member_source_ik_,
                        ispin, ispinor, ik_ibz, imember);
                    if (use_kblacs)
                    {
                        wfc_bz_storage[ispin][ispinor] =
                            localize_direct_full_bz_wfc(wfc_full, *desc_wfc_kblacs_);
                        wfc_bz_ptrs[ispin][ispinor] = &wfc_bz_storage[ispin][ispinor];
                    }
                    else
                    {
                        wfc_bz_ptrs[ispin][ispinor] = &wfc_full;
                    }
                }
            }

            for (int mu = 0; mu != n_abf; ++mu)
            {
                auto *wing_mu_for_mu = local_wing_mu.data() + as_size(mu) * this->omega.size() * 3;
                auto *member_wing_mu_iomega0_for_mu =
                    member_wing_mu_iomega0.data() + as_size(mu) * 3;

                for (int isp = 0; isp != n_spin; ++isp)
                {
                    auto desc_C_mnk =
                        use_kblacs
                            ? transform_Cs2mnk_kblacs(ik_ibz, target_id, mu, Cs_IJ_k,
                                                      wing_blacs_h, &wfc_bz_ptrs, isp)
                            : transform_Cs2mnk_kblacs(ik_ibz, mu, Cs_IJ, wing_blacs_h,
                                                      k_bz, &wfc_bz_ptrs, isp);
                    auto &desc_nband_nband = desc_C_mnk.first;
                    auto &C_mnk = desc_C_mnk.second;
                    print_wing_cmnk_probe("sym_restored", mu, k_bz, desc_nband_nband, C_mnk,
                                          debug);
                    const bool use_soc_wing = meanfield_df.get_n_spinor() > 1;
                    const auto &eigenvalues = this->meanfield_df.get_eigenvals();
                    const auto &wg = this->meanfield_df.get_weight()[isp];
                    const auto &velocity = velocity_bz[isp];

                    for (int iocc = 0; iocc != n_states; iocc++)
                    {
                        const int loc_m = desc_nband_nband.indx_g2l_r(iocc);
                        if (loc_m < 0) continue;

                        for (int iunocc = iocc + 1; iunocc != n_states; iunocc++)
                        {
                            const int loc_n = desc_nband_nband.indx_g2l_c(iunocc);
                            if (loc_n < 0) continue;

                            const double egap =
                                eigenvalues[isp](ik_ibz, iunocc) - eigenvalues[isp](ik_ibz, iocc);
                            const double wg_member_scale =
                                (use_soc_wing || !ibz_occupations_star_weighted)
                                    ? bz_weight_scale_wing
                                    : 1.0 / static_cast<double>(star.members.size());
                            const double wg_occ = wg(ik_ibz, iocc) * wg_member_scale;
                            const double wg_unocc = wg(ik_ibz, iunocc) * wg_member_scale;
                            double factor1 = 0.0;
                            double factor2 = 0.0;
                            if (use_soc_wing)
                            {
                                factor1 = wg_occ * (1.0 - wg_unocc * n_kpoints_bz);
                                factor2 = wg_unocc * (1.0 - wg_occ * n_kpoints_bz);
                            }
                            else
                            {
                                factor1 = wg_occ / 2 * n_spin *
                                          (1.0 - wg_unocc / 2 * n_spin * n_kpoints_bz);
                                factor2 = wg_unocc / 2 * n_spin *
                                          (1.0 - wg_occ / 2 * n_spin * n_kpoints_bz);
                            }
                            if (factor1 <= 1.e-8 && factor2 <= 1.e-8) continue;

                            const auto c_mn = C_mnk(loc_m, loc_n);
                            const std::array<std::complex<double>, 3> velocity_unocc_occ{
                                velocity[0](iunocc, iocc), velocity[1](iunocc, iocc),
                                velocity[2](iunocc, iocc)};
                            accumulate_wing_mu_for_pair(this->omega, velocity_unocc_occ, c_mn, egap,
                                                        factor1, factor2, wing_mu_for_mu,
                                                        member_wing_mu_iomega0_for_mu);
                        }
                    }
                }
            }
            if (comm_h.is_root())
                print_wing_mu_k_contribution_gram("sym_restored", ik_ibz, k_bz,
                                                  member_wing_mu_iomega0, n_abf, &member);
        }
    }

    if (use_kblacs)
    {
        Cs_IJ_k.clear();
        profiler.stop("headwing_transform_Cs2mnk_sym_kblacs_para");
        profiler.stop("headwing_transform_Cs2mnk_kblacs_para");
    }

    profiler.start("Comm_wing");
    MPI_Allreduce(MPI_IN_PLACE, local_wing_mu.data(), static_cast<int>(local_wing_mu.size()),
                  MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);
    profiler.stop("Comm_wing");
    double dielectric_unit = cal_factor("wing");

    for (int alpha = 0; alpha != 3; alpha++)
    {
        for (int mu = 0; mu != n_abf; mu++)
        {
            for (std::size_t iomega = 0; iomega != this->omega.size(); iomega++)
            {
                const std::size_t index =
                    as_size(mu) * this->omega.size() * 3 + iomega * 3 + as_size(alpha);
                this->wing_mu.at(iomega)(mu, alpha) = local_wing_mu[index];
                this->wing_mu.at(iomega)(mu, alpha) *=
                    -dielectric_unit * headwing_spin_prefactor(n_spin, use_soc);
            }
        }
    }
    if (comm_h.is_root()) std::cout << "* Success: calculate wing term." << std::endl;
    release_free_mem();
    profiler.stop("cal_wing_mu");
}

std::pair<ArrayDesc, matrix_m<complex<double>>> diele_func::transform_Cs2mnk(
    const int ik, const int mu,
    std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<double>>> &Cs_IJ,
    const int spin_filter)
{
    using global::profiler;
    if (spin_filter < -1 || spin_filter >= n_spin)
        throw std::logic_error("transform_Cs2mnk: invalid spin_filter");

    const int n_soc = meanfield_df.get_n_spinor();
    const int Mu = atomic_basis_abf_.get_i_atom(mu);
    const int mu_local = atomic_basis_abf_.get_local_index(mu, Mu);
    const int n_ao_Mu = atomic_basis_wfc_.get_atom_nb(Mu);

    ArrayDesc desc_nband_nao(blacs_h);
    desc_nband_nao.init_1b1p(n_states, n_basis, 0, 0);
    ArrayDesc desc_nband_Mu(blacs_h);
    desc_nband_Mu.init_1b1p(n_states, n_ao_Mu, 0, 0);
    ArrayDesc desc_Mu_nband(blacs_h);
    desc_Mu_nband.init_1b1p(n_ao_Mu, n_states, 0, 0);
    ArrayDesc desc_nao_nao(blacs_h);
    desc_nao_nao.init_1b1p(n_basis, n_basis, 0, 0);
    ArrayDesc desc_nband_nband(blacs_h);
    desc_nband_nband.init_1b1p(n_states, n_states, 0, 0);

    auto C_nao_nao = init_local_mat<complex<double>>(desc_nao_nao, MAJOR::COL);
    auto C_Mu_nband = init_local_mat<complex<double>>(desc_Mu_nband, MAJOR::COL);
    auto C_nband_nband = init_local_mat<complex<double>>(desc_nband_nband, MAJOR::COL);

    const auto kfrac = kfrac_band[ik];
    const std::function<complex<double>(const int &, const std::pair<int, std::array<int, 3>> &)>
        fourier = [kfrac](const int &I, const std::pair<int, std::array<int, 3>> &J_Ra)
    {
        const auto &Ra = J_Ra.second;
        Vector3<double> R_IJ(Ra[0], Ra[1], Ra[2]);
        const auto ang = (kfrac * R_IJ) * TWO_PI;
        return complex<double>{std::cos(ang), std::sin(ang)};
    };

    C_nao_nao.zero_out();
    C_Mu_nband.zero_out();
    C_nband_nband.zero_out();
    collect_block_from_IJ_storage_tensor_transform_triple(C_nao_nao, desc_nao_nao,
                                                          atomic_basis_wfc_, atomic_basis_wfc_,
                                                          fourier, Cs_IJ, Mu, mu_local);
    print_wing_cnao_probe("full_bz", mu, kfrac, desc_nao_nao, C_nao_nao, debug);
    // if (ik == 1 && mu == 4)
    // {
    //     for (const auto IJRc : Cs_IJ)
    //     {
    //         const auto I = IJRc.first;
    //         for (const auto J_R : IJRc.second)
    //         {
    //             const auto J = J_R.first.first;
    //             const auto R = J_R.first.second;
    //             const auto &tensor = J_R.second;
    //             ofs_myid << "Cs_IJ(" << I << "," << J << "," << R[0] << R[1] << R[2]
    //                      << "):" << tensor(mu_local, 1, 2) << std::endl;
    //         }
    //     }
    //     for (int i = 0; i < n_ao_Mu; i++)
    //     {
    //         const auto i_loc = desc_nao_nao.indx_g2l_r(i);
    //         const auto j_loc = desc_nao_nao.indx_g2l_c(10);
    //         if (i_loc >= 0 && j_loc >= 0)
    //             ofs_myid << "C_nao_nao(" << i << ",10): " << C_nao_nao(i_loc, j_loc) <<
    //             std::endl;
    //     }
    // }
    //  prepare wave function BLACS
    const int spin_begin = spin_filter < 0 ? 0 : spin_filter;
    const int spin_end = spin_filter < 0 ? n_spin : spin_filter + 1;
    for (int ispin = spin_begin; ispin != spin_end; ispin++)
    {
        for (int is1 = 0; is1 != n_soc; is1++)
        {
            for (int is2 = 0; is2 != n_soc; is2++)
            {
                // The RI charge operator is diagonal in spinor space.
                if (is1 != is2) continue;
                const auto *wfc_isp1_k = meanfield_df.find_wfc(ispin, is1, ik);
                const auto *wfc_isp2_k = meanfield_df.find_wfc(ispin, is2, ik);
                const int bad_wfc_local =
                    wfc_isp1_k == nullptr || wfc_isp2_k == nullptr ||
                    wfc_isp1_k->nr != n_states || wfc_isp1_k->nc != n_basis ||
                    wfc_isp2_k->nr != n_states || wfc_isp2_k->nc != n_basis;
                int bad_wfc = 0;
                MPI_Allreduce(&bad_wfc_local, &bad_wfc, 1, MPI_INT, MPI_MAX, comm_h.comm);
                if (bad_wfc)
                    throw LIBRPA_RUNTIME_ERROR(
                        "world-BLACS head/wing rotation requires every rank to own every "
                        "wave function");

                ComplexMatrix wfc_Mu = ComplexMatrix(n_states, n_ao_Mu);
                // #pragma omp parallel for schedule collapse(2)
                for (int n = 0; n < n_states; n++)
                {
                    for (int i = 0; i < n_ao_Mu; i++)
                    {
                        const auto i_Mu = atomic_basis_wfc_.get_global_index(Mu, i);
                        wfc_Mu(n, i) = (*wfc_isp1_k)(n, i_Mu);
                    }
                }
                // blacs_ctxt_global_h.barrier();
                auto wfc1_block = get_local_mat(wfc_Mu.c, MAJOR::ROW, desc_nband_Mu, MAJOR::COL);
                auto wfc2_block =
                    get_local_mat(wfc_isp2_k->c, MAJOR::ROW, desc_nband_nao, MAJOR::COL);
                ScalapackConnector::pgemm_f(
                    'N', 'T', n_ao_Mu, n_states, n_basis, 1.0, C_nao_nao.ptr(),
                    1 + atomic_basis_wfc_.get_part_range()[Mu], 1, desc_nao_nao.desc,
                    wfc2_block.ptr(), 1, 1, desc_nband_nao.desc, 0.0, C_Mu_nband.ptr(), 1, 1,
                    desc_Mu_nband.desc);
                ScalapackConnector::pgemm_f('N', 'N', n_states, n_states, n_ao_Mu, 1.0,
                                            conj(wfc1_block).ptr(), 1, 1, desc_nband_Mu.desc,
                                            C_Mu_nband.ptr(), 1, 1, desc_Mu_nband.desc, 1.0,
                                            C_nband_nband.ptr(), 1, 1, desc_nband_nband.desc);
                ScalapackConnector::pgemm_f('C', 'T', n_states, n_states, n_ao_Mu, 1.0,
                                            C_Mu_nband.ptr(), 1, 1, desc_Mu_nband.desc,
                                            wfc1_block.ptr(), 1, 1, desc_nband_Mu.desc, 1.0,
                                            C_nband_nband.ptr(), 1, 1, desc_nband_nband.desc);
            }
        }
    }
    // profiler.stop("scalapack_multiply");
    return std::make_pair(desc_nband_nband, C_nband_nband);
};

std::pair<ArrayDesc, matrix_m<complex<double>>> diele_func::transform_Cs2mnk_kblacs(
    const int ik, const int mu,
    std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<double>>> &Cs_IJ,
    const BlacsCtxtHandler &wing_blacs_h, const Vector3_Order<double> &kfrac,
    const std::vector<std::vector<const ComplexMatrix *>> *wfc_override, const int spin_filter)
{
    if (spin_filter < -1 || spin_filter >= n_spin)
        throw std::logic_error("transform_Cs2mnk_kblacs: invalid spin_filter");

    const int Mu = atomic_basis_abf_.get_i_atom(mu);
    const int mu_local = atomic_basis_abf_.get_local_index(mu, Mu);
    ArrayDesc desc_wfc_src(wing_blacs_h);
    desc_wfc_src.init(n_basis, n_states, n_basis, n_states, 0, 0);
    ArrayDesc desc_nao_nao(wing_blacs_h);
    desc_nao_nao.init_1b1p(n_basis, n_basis, 0, 0);

    auto C_nao_nao = init_local_mat<complex<double>>(desc_nao_nao, MAJOR::COL);
    const std::function<complex<double>(const int &, const std::pair<int, std::array<int, 3>> &)>
        fourier = [kfrac](const int &I, const std::pair<int, std::array<int, 3>> &J_Ra)
    {
        const auto &Ra = J_Ra.second;
        Vector3<double> R_IJ(Ra[0], Ra[1], Ra[2]);
        const auto ang = (kfrac * R_IJ) * TWO_PI;
        return complex<double>{std::cos(ang), std::sin(ang)};
    };

    C_nao_nao.zero_out();
    collect_block_from_IJ_storage_tensor_transform_triple(C_nao_nao, desc_nao_nao,
                                                          atomic_basis_wfc_, atomic_basis_wfc_,
                                                          fourier, Cs_IJ, Mu, mu_local);
    print_wing_cnao_probe(wfc_override == nullptr ? "full_bz" : "sym_restored", mu, kfrac,
                          desc_nao_nao, C_nao_nao, debug);
    return rotate_Cs_nao2mnk_kblacs(ik, mu, C_nao_nao, desc_nao_nao, wing_blacs_h,
                                    desc_wfc_src, wfc_override, spin_filter);
}

std::pair<ArrayDesc, matrix_m<complex<double>>> diele_func::transform_Cs2mnk_kblacs(
    const int source_ik, const int target_id, const int mu,
    const HeadwingCsIJKMap &Cs_IJ_k, const BlacsCtxtHandler &wing_blacs_h,
    const std::vector<std::vector<const ComplexMatrix *>> *wfc_override,
    const int spin_filter)
{
    if (spin_filter < -1 || spin_filter >= n_spin)
        throw std::logic_error("transform_Cs2mnk_kblacs: invalid spin_filter");
    if (desc_wfc_kblacs_ == nullptr || !desc_wfc_kblacs_->is_initialized())
        throw LIBRPA_RUNTIME_ERROR("missing k-BLACS wave-function descriptor for head/wing");
    if (source_ik < 0 || source_ik >= static_cast<int>(kfrac_band.size()))
        throw LIBRPA_RUNTIME_ERROR("head/wing source k-point index is out of range");
    if (desc_wfc_kblacs_->ictxt() != wing_blacs_h.ictxt)
        throw LIBRPA_RUNTIME_ERROR("head/wing source descriptor uses the wrong BLACS context");

    const int Mu = atomic_basis_abf_.get_i_atom(mu);
    const int mu_local = atomic_basis_abf_.get_local_index(mu, Mu);
    ArrayDesc desc_nao_nao(wing_blacs_h);
    desc_nao_nao.init_1b1p(n_basis, n_basis, 0, 0);
    auto C_nao_nao = init_local_mat<complex<double>>(desc_nao_nao, MAJOR::COL);
    collect_headwing_Cs_mu_from_ijk(C_nao_nao, desc_nao_nao, atomic_basis_wfc_, Mu,
                                    mu_local, target_id, Cs_IJ_k);
    return rotate_Cs_nao2mnk_kblacs(source_ik, mu, C_nao_nao, desc_nao_nao,
                                    wing_blacs_h, *desc_wfc_kblacs_, wfc_override,
                                    spin_filter);
}

std::pair<ArrayDesc, matrix_m<complex<double>>> diele_func::rotate_Cs_nao2mnk_kblacs(
    const int source_ik, const int mu, matrix_m<complex<double>> &C_nao_nao,
    const ArrayDesc &desc_nao_nao, const BlacsCtxtHandler &wing_blacs_h,
    const ArrayDesc &desc_wfc_src,
    const std::vector<std::vector<const ComplexMatrix *>> *wfc_override,
    const int spin_filter)
{
    if (spin_filter < -1 || spin_filter >= n_spin)
        throw std::logic_error("rotate_Cs_nao2mnk_kblacs: invalid spin_filter");
    if (desc_wfc_src.m() != n_basis || desc_wfc_src.n() != n_states ||
        desc_wfc_src.ictxt() != wing_blacs_h.ictxt ||
        desc_nao_nao.ictxt() != wing_blacs_h.ictxt)
        throw LIBRPA_RUNTIME_ERROR("head/wing rotation descriptors are inconsistent");

    const int n_soc = meanfield_df.get_n_spinor();
    const int Mu = atomic_basis_abf_.get_i_atom(mu);
    const int n_ao_Mu = atomic_basis_wfc_.get_atom_nb(Mu);
    const int expected_block_nao =
        get_capped_blacs_block_size(n_basis, wfc_gemm_block_size_opt, wing_blacs_h);
    const int block_Mu =
        get_capped_blacs_block_size(n_ao_Mu, wfc_gemm_block_size_opt, wing_blacs_h);
    const int expected_block_nband =
        get_capped_blacs_block_size(n_states, wfc_gemm_block_size_opt, wing_blacs_h);
    const bool wfc_is_permanent_opt =
        desc_wfc_src.mb() == expected_block_nao &&
        desc_wfc_src.nb() == expected_block_nband;
    const int block_nao =
        wfc_is_permanent_opt ? desc_wfc_src.mb() : expected_block_nao;
    const int block_nband =
        wfc_is_permanent_opt ? desc_wfc_src.nb() : expected_block_nband;

    ArrayDesc desc_Mu_nao_opt(wing_blacs_h);
    desc_Mu_nao_opt.init(n_ao_Mu, n_basis, block_Mu, block_nao, 0, 0);
    ArrayDesc desc_nao_nband_opt(wing_blacs_h);
    desc_nao_nband_opt.init(n_basis, n_states, block_nao, block_nband, 0, 0);
    ArrayDesc desc_Mu_nband_opt(wing_blacs_h);
    desc_Mu_nband_opt.init(n_ao_Mu, n_states, block_Mu, block_nband, 0, 0);
    ArrayDesc desc_nband_nband_opt(wing_blacs_h);
    desc_nband_nband_opt.init(n_states, n_states, block_nband, block_nband, 0, 0);

    auto C_Mu_nao_opt = init_local_mat<complex<double>>(desc_Mu_nao_opt, MAJOR::COL);
    auto C_Mu_nband_opt = init_local_mat<complex<double>>(desc_Mu_nband_opt, MAJOR::COL);
    auto C_nband_nband_opt = init_local_mat<complex<double>>(desc_nband_nband_opt, MAJOR::COL);
    auto wfc_nao_nband_opt = init_local_mat<complex<double>>(desc_nao_nband_opt, MAJOR::COL);
    auto wfc_Mu_nband_opt = init_local_mat<complex<double>>(desc_Mu_nband_opt, MAJOR::COL);
    C_Mu_nband_opt.zero_out();
    C_nband_nband_opt.zero_out();

    ScalapackConnector::pgemr2d_f(
        n_ao_Mu, n_basis, C_nao_nao.ptr(),
        1 + atomic_basis_wfc_.get_part_range()[Mu], 1, desc_nao_nao.desc,
        C_Mu_nao_opt.ptr(), 1, 1, desc_Mu_nao_opt.desc, wing_blacs_h.ictxt);

    const auto get_wfc = [&](const int ispin, const int ispinor) -> const ComplexMatrix *
    {
        if (wfc_override)
        {
            return (*wfc_override).at(ispin).at(ispinor);
        }
        return meanfield_df.find_wfc(ispin, ispinor, source_ik);
    };

    std::vector<complex<double>> dummy_wfc(1, {0.0, 0.0});
    const std::size_t wfc_size_local =
        static_cast<std::size_t>(desc_wfc_src.m_loc()) * desc_wfc_src.n_loc();
    const int spin_begin = spin_filter < 0 ? 0 : spin_filter;
    const int spin_end = spin_filter < 0 ? n_spin : spin_filter + 1;
    for (int ispin = spin_begin; ispin != spin_end; ispin++)
    {
        for (int is1 = 0; is1 != n_soc; is1++)
        {
            for (int is2 = 0; is2 != n_soc; is2++)
            {
                // The RI charge operator is diagonal in spinor space.
                if (is1 != is2) continue;
                const ComplexMatrix *wfc_isp1_k = get_wfc(ispin, is1);
                const ComplexMatrix *wfc_isp2_k = get_wfc(ispin, is2);

                const int bad_source_local =
                    wfc_size_local > 0 &&
                    (wfc_isp1_k == nullptr || wfc_isp2_k == nullptr ||
                     static_cast<std::size_t>(wfc_isp1_k->size) != wfc_size_local ||
                     static_cast<std::size_t>(wfc_isp2_k->size) != wfc_size_local);
                int bad_source = 0;
                MPI_Allreduce(&bad_source_local, &bad_source, 1, MPI_INT, MPI_MAX,
                              wing_blacs_h.comm());
                if (bad_source)
                    throw LIBRPA_RUNTIME_ERROR(
                        "transform_Cs2mnk_kblacs: missing or inconsistent source eigenvector");

                const complex<double> *wfc2_src =
                    wfc_isp2_k == nullptr || wfc_isp2_k->c == nullptr
                        ? dummy_wfc.data()
                        : wfc_isp2_k->c;
                const complex<double> *wfc2_compute = wfc2_src;
                const int *desc_wfc_compute = desc_wfc_src.desc;
                if (!wfc_is_permanent_opt)
                {
                    wfc_nao_nband_opt.zero_out();
                    ScalapackConnector::pgemr2d_f(
                        n_basis, n_states, wfc2_src, 1, 1, desc_wfc_src.desc,
                        wfc_nao_nband_opt.ptr(), 1, 1, desc_nao_nband_opt.desc,
                        wing_blacs_h.ictxt);
                    wfc2_compute = wfc_nao_nband_opt.ptr();
                    desc_wfc_compute = desc_nao_nband_opt.desc;
                }

                C_Mu_nband_opt.zero_out();
                ScalapackConnector::pgemm_f(
                    'N', 'N', n_ao_Mu, n_states, n_basis, 1.0, C_Mu_nao_opt.ptr(), 1, 1,
                    desc_Mu_nao_opt.desc, wfc2_compute, 1, 1,
                    desc_wfc_compute, 0.0, C_Mu_nband_opt.ptr(), 1, 1,
                    desc_Mu_nband_opt.desc);

                const complex<double> *wfc1_src =
                    wfc_isp1_k == nullptr || wfc_isp1_k->c == nullptr
                        ? dummy_wfc.data()
                        : wfc_isp1_k->c;
                wfc_Mu_nband_opt.zero_out();
                ScalapackConnector::pgemr2d_f(n_ao_Mu, n_states, wfc1_src,
                                              1 + atomic_basis_wfc_.get_part_range()[Mu], 1,
                                              desc_wfc_src.desc, wfc_Mu_nband_opt.ptr(), 1, 1,
                                              desc_Mu_nband_opt.desc, wing_blacs_h.ictxt);

                ScalapackConnector::pgemm_f('C', 'N', n_states, n_states, n_ao_Mu, 1.0,
                                            wfc_Mu_nband_opt.ptr(), 1, 1,
                                            desc_Mu_nband_opt.desc, C_Mu_nband_opt.ptr(), 1, 1,
                                            desc_Mu_nband_opt.desc, 1.0,
                                            C_nband_nband_opt.ptr(), 1, 1,
                                            desc_nband_nband_opt.desc);
                ScalapackConnector::pgemm_f('C', 'N', n_states, n_states, n_ao_Mu, 1.0,
                                            C_Mu_nband_opt.ptr(), 1, 1,
                                            desc_Mu_nband_opt.desc, wfc_Mu_nband_opt.ptr(), 1, 1,
                                            desc_Mu_nband_opt.desc, 1.0,
                                            C_nband_nband_opt.ptr(), 1, 1,
                                            desc_nband_nband_opt.desc);
            }
        }
    }

    return std::make_pair(desc_nband_nband_opt, C_nband_nband_opt);
}

std::complex<double> diele_func::compute_wing(const int alpha, const int iomega, const int mu,
                                              const int ik, const int ispin,
                                              const ArrayDesc &desc_nband_nband,
                                              const matrix_m<complex<double>> &C_nband_nband)
{
    const auto &velocity = this->velocity_;
    auto &eigenvalues = this->meanfield_df.get_eigenvals();

    double omega_ev = this->omega[iomega];  // * HA2EV;
    std::complex<double> wing_term = 0.0;

    bool use_soc = meanfield_df.get_n_spinor() > 1;

    auto &wg = this->meanfield_df.get_weight()[ispin];
    for (int iocc = 0; iocc != n_states; iocc++)
    {
        for (int iunocc = 0; iunocc != n_states; iunocc++)
        {
            double egap =
                (eigenvalues[ispin](ik, iunocc) - eigenvalues[ispin](ik, iocc));  // * HA2EV;
            if (iocc < iunocc)
            {
                double factor1;
                double factor2;
                if (use_soc)
                {
                    // NOTE: wg is matrix(n_kpoints, n_states); use wg(ik, ib) so the
                    // k-dependence of the occupation is honored. The factor `* nk` recovers
                    // the occupation count (wg was divided by n_kpoints at read time).
                    factor1 = wg(ik, iocc) * (1.0 - wg(ik, iunocc) * nk);
                    factor2 = wg(ik, iunocc) * (1.0 - wg(ik, iocc) * nk);
                }
                else
                {
                    factor1 = wg(ik, iocc) / 2 * n_spin * (1.0 - wg(ik, iunocc) / 2 * n_spin * nk);
                    factor2 = wg(ik, iunocc) / 2 * n_spin * (1.0 - wg(ik, iocc) / 2 * n_spin * nk);
                }
                if (factor1 > 1.e-8)
                {
                    auto loc_m = desc_nband_nband.indx_g2l_r(iocc);
                    auto loc_n = desc_nband_nband.indx_g2l_c(iunocc);
                    if (loc_m < 0 || loc_n < 0) continue;
                    auto tmp = C_nband_nband(loc_m, loc_n);
                    wing_term += factor1 * conj(tmp * velocity[ispin][ik][alpha](iunocc, iocc)) /
                                 (omega_ev * omega_ev + egap * egap);
                }
                if (factor2 > 1.e-8)
                {
                    auto loc_m = desc_nband_nband.indx_g2l_r(iocc);
                    auto loc_n = desc_nband_nband.indx_g2l_c(iunocc);
                    if (loc_m < 0 || loc_n < 0) continue;
                    auto tmp = C_nband_nband(loc_m, loc_n);
                    // for metal
                    wing_term += factor2 * tmp * velocity[ispin][ik][alpha](iunocc, iocc) /
                                 (omega_ev * omega_ev + egap * egap);
                }

                /*if (Params::debug)
                {
                    if (alpha == 0 && iomega == 0 && mu == 0)
                    {
                        std::complex<double> test =
                conj(Ctri_mn[mu][iocc][iunocc][kfrac_band[ik]] *
                                                         velocity[ispin][ik][alpha](iunocc,
                iocc)) / (omega_ev * omega_ev + egap * egap); if (iocc == 0 && iunocc == 10)
                        {
                            std::cout << "C,p: " << Ctri_mn[mu][iocc][iunocc][kfrac_band[ik]] <<
                ","
                                      << velocity[ispin][ik][alpha](iunocc, iocc) << std::endl;
                        }
                        test_tot += test;
                    }
                }*/
            }
        }
    }

    return wing_term;
};

bool rpa_headwing_matrix_matches_descriptor(
    const matrix_m<std::complex<double>> &matrix, const ArrayDesc &descriptor,
    const ArrayDesc &expected_descriptor)
{
    return matrix.is_col_major() && matrix.nr() == descriptor.m_loc() &&
           matrix.nc() == descriptor.n_loc() &&
           std::equal(descriptor.desc, descriptor.desc + 9, expected_descriptor.desc) &&
           descriptor.l2g_r() == expected_descriptor.l2g_r() &&
           descriptor.l2g_c() == expected_descriptor.l2g_c();
}

void diele_func::wing_mu_to_lambda(matrix_m<std::complex<double>> &sqrtveig_blacs,
                                   const ArrayDesc &desc_nabf_nabf_opt,
                                   const std::size_t n_nonsingular_in, const BlacsCtxtHandler *execution_grid)
{
    const auto &blacs_h = execution_grid ? *execution_grid : this->blacs_h;
    const auto &comm_h = blacs_h.comm_h();

    // GW and RPA can produce different valid blocks on rectangular process grids.
    // Check the supplied layout in our context, not an inferred RPA-only layout.
    int local_contract_ok = 0;
    if (desc_nabf_nabf_opt.is_initialized() && desc_nabf_nabf_opt.mb() > 0 &&
        desc_nabf_nabf_opt.nb() > 0 && desc_nabf_nabf_opt.irsrc() >= 0 &&
        desc_nabf_nabf_opt.irsrc() < blacs_h.nprows && desc_nabf_nabf_opt.icsrc() >= 0 &&
        desc_nabf_nabf_opt.icsrc() < blacs_h.npcols)
    {
        ArrayDesc desc_expected_opt(blacs_h);
        desc_expected_opt.init(n_abf, n_abf, desc_nabf_nabf_opt.mb(), desc_nabf_nabf_opt.nb(),
                               desc_nabf_nabf_opt.irsrc(), desc_nabf_nabf_opt.icsrc());
        local_contract_ok = rpa_headwing_matrix_matches_descriptor(
                                sqrtveig_blacs, desc_nabf_nabf_opt, desc_expected_opt)
                                ? 1
                                : 0;
    }
    int global_contract_ok = 0;
    MPI_Allreduce(&local_contract_ok, &global_contract_ok, 1, MPI_INT, MPI_MIN, comm_h.comm);
    if (global_contract_ok == 0)
        throw std::logic_error("Head/wing Coulomb matrix does not match its ScaLAPACK descriptor");

    using global::profiler;

    profiler.start("cal_wing");
    this->n_nonsingular = n_nonsingular_in;
    if (this->n_nonsingular < 2)
        throw std::logic_error("Head/wing Coulomb subspace has no regular channels");
    int n_lambda = this->n_nonsingular - 1;
    // Keep the contracted n_abf dimension aligned with sqrt(V)'s column
    // distribution.  A unit block is sufficient for the three Cartesian
    // columns and keeps all subsequent thin PGEMMs mutually aligned.
    ArrayDesc desc_wing_mu(blacs_h);
    desc_wing_mu.init(n_abf, 3, desc_nabf_nabf_opt.nb(), 1, 0, 0);
    ArrayDesc desc_body(blacs_h);
    desc_body.init_square_blk(n_nonsingular - 1, n_nonsingular - 1, 0, 0);
    // opt descriptor for wing
    ArrayDesc desc_wing_opt(blacs_h);
    desc_wing_opt.init(n_nonsingular - 1, 3, desc_body.mb(), 1, 0, 0);
    const int n_omegas = this->omega.size();
    this->wing.clear();
    this->wing.resize(n_omegas);

    for (int iomega = 0; iomega != n_omegas; iomega++)
    {
        auto &wing_tmp = this->wing.at(iomega);
        wing_tmp = init_local_mat<complex<double>>(desc_wing_opt, MAJOR::COL);
        // TODO: reconstruct wing_mu
        auto wing_mu_tmp = init_local_mat<complex<double>>(desc_wing_mu, MAJOR::COL);
        for (int alpha = 0; alpha != 3; alpha++)
        {
            auto loc_alpha = desc_wing_mu.indx_g2l_c(alpha);
            if (loc_alpha < 0) continue;
            for (int mu = 0; mu != n_abf; mu++)
            {
                auto loc_mu = desc_wing_mu.indx_g2l_r(mu);
                if (loc_mu < 0) continue;
                wing_mu_tmp(loc_mu, loc_alpha) = this->wing_mu.at(iomega)(mu, alpha);
            }
        }
        // this->wing.at(iomega)(lambda, alpha) +=
        // conj(sqrtveig_blacs(mu, lambda)) * this->wing_mu.at(iomega)(mu, alpha);
        // drop the first column of sqrtveig_blacs, the largest eigenvalue
        ScalapackConnector::pgemm_f('C', 'N', n_lambda, 3, n_abf, 1.0, sqrtveig_blacs.ptr(), 1, 2,
                                    desc_nabf_nabf_opt.desc, wing_mu_tmp.ptr(), 1, 1,
                                    desc_wing_mu.desc, 0.0, wing_tmp.ptr(), 1, 1,
                                    desc_wing_opt.desc);
    }

    if (!this->wing.empty())
    {
        const auto &wing0 = this->wing.at(0);
        ComplexMatrix wing0_global(n_lambda, 3);
        for (int ilambda = 0; ilambda != wing0.nr(); ++ilambda)
        {
            const int lambda = desc_wing_opt.indx_l2g_r(ilambda);
            if (lambda < 0) continue;
            for (int ialpha = 0; ialpha != wing0.nc(); ++ialpha)
            {
                const int alpha = desc_wing_opt.indx_l2g_c(ialpha);
                if (alpha >= 0 && alpha < 3) wing0_global(lambda, alpha) = wing0(ilambda, ialpha);
            }
        }
        if (wing0_global.size > std::numeric_limits<int>::max())
            throw LIBRPA_RUNTIME_ERROR("wing Cartesian Gram buffer is too large for MPI_Allreduce");
        MPI_Allreduce(MPI_IN_PLACE, wing0_global.c, wing0_global.size, MPI_CXX_DOUBLE_COMPLEX,
                      MPI_SUM, comm_h.comm);
        const auto wing0_gram = compute_wing_cartesian_gram(wing0_global);

        double max_abs_real_local = 0.0;
        double max_abs_imag_local = 0.0;
        double max_abs_value_local = 0.0;
        for (int i = 0; i != wing0.nr(); ++i)
        {
            for (int j = 0; j != wing0.nc(); ++j)
            {
                const auto value = wing0(i, j);
                max_abs_real_local = std::max(max_abs_real_local, std::abs(value.real()));
                max_abs_imag_local = std::max(max_abs_imag_local, std::abs(value.imag()));
                max_abs_value_local = std::max(max_abs_value_local, std::abs(value));
            }
        }
        double max_abs_real = 0.0;
        double max_abs_imag = 0.0;
        double max_abs_value = 0.0;
        MPI_Allreduce(&max_abs_real_local, &max_abs_real, 1, MPI_DOUBLE, MPI_MAX, comm_h.comm);
        MPI_Allreduce(&max_abs_imag_local, &max_abs_imag, 1, MPI_DOUBLE, MPI_MAX, comm_h.comm);
        MPI_Allreduce(&max_abs_value_local, &max_abs_value, 1, MPI_DOUBLE, MPI_MAX, comm_h.comm);
        const double real_over_abs = max_abs_value > 0.0 ? max_abs_real / max_abs_value : 0.0;
        if (comm_h.is_root())
        {
            global::lib_printf(
                "Wing_lambda diagnostics (iomega=0): max_abs_real=%15.8e "
                "max_abs_imag=%15.8e max_abs_value=%15.8e real_over_abs=%15.8e\n",
                max_abs_real, max_abs_imag, max_abs_value, real_over_abs);
            global::lib_printf("Wing_lambda Gram (iomega=0, rows alpha, columns beta):\n");
            for (int alpha = 0; alpha != 3; ++alpha)
            {
                global::lib_printf("(%15.8e,%15.8e) (%15.8e,%15.8e) (%15.8e,%15.8e)\n",
                                   wing0_gram.at(alpha).at(0).real(),
                                   wing0_gram.at(alpha).at(0).imag(),
                                   wing0_gram.at(alpha).at(1).real(),
                                   wing0_gram.at(alpha).at(1).imag(),
                                   wing0_gram.at(alpha).at(2).real(),
                                   wing0_gram.at(alpha).at(2).imag());
            }
        }
        if (debug)
        {
            if (comm_h.is_root())
            {
                std::cout << "First wing_lambda rows at iomega=0 (lambda, x_re, x_im, y_re, "
                             "y_im, z_re, z_im):"
                          << std::endl;
            }
            const int n_sample = std::min(n_lambda, 8);
            for (int ilambda = 0; ilambda != n_sample; ++ilambda)
            {
                std::array<std::complex<double>, 3> row{};
                for (int alpha = 0; alpha != 3; ++alpha)
                {
                    const int loc_lambda = desc_wing_opt.indx_g2l_r(ilambda);
                    const int loc_alpha = desc_wing_opt.indx_g2l_c(alpha);
                    std::complex<double> value = 0.0;
                    if (loc_lambda >= 0 && loc_alpha >= 0)
                        value = wing0(loc_lambda, loc_alpha);
                    MPI_Allreduce(&value, &row[alpha], 1, MPI_CXX_DOUBLE_COMPLEX, MPI_SUM,
                                  comm_h.comm);
                }
                if (comm_h.is_root())
                {
                    global::lib_printf(
                        "%4d %15.8e %15.8e %15.8e %15.8e %15.8e %15.8e\n",
                        ilambda, row[0].real(), row[0].imag(), row[1].real(), row[1].imag(),
                        row[2].real(), row[2].imag());
                }
            }
        }
    }

    this->wing_mu.clear();
    profiler.stop("cal_wing");
};

// // real double diagonalization
// // Note complex diagonalization conserves symmetry much better
// void diele_func::get_Xv_real(double vq_threshold, const librpa_int::atpair_k_cplx_mat_t &Vq)
// {
//     using namespace librpa_int;
//     using RI::Tensor;
//     using RI::Communicate_Tensors_Map_Judge::comm_map2_first;
//     using librpa_int::global::mpi_comm_global_h;
//
//     this->Coul_vector.clear();
//     this->Coul_value.clear();
//     const double CONE = 1.0;
//     std::array<double, 3> qa = {0.0, 0.0, 0.0};
//     Vector3_Order<double> q = {0.0, 0.0, 0.0};
//     size_t n_singular;
//     vec<double> eigenvalues(n_abf);
//
//     const auto &comm_h = mpi_comm_global_h;
//
//     comm_h.barrier();
//     BlacsCtxtHandler blacs_h(comm_h.comm);
//
//     ArrayDesc desc_nabf_nabf(blacs_h);
//     desc_nabf_nabf.init_square_blk(n_abf, n_abf, 0, 0);
//     const auto set_IJ_nabf_nabf =
//         get_necessary_IJ_from_block_2D_sy('U', atomic_basis_abf_, desc_nabf_nabf);
//     const auto s0_s1 = get_s0_s1_for_comm_map2_first(set_IJ_nabf_nabf);
//     auto coul_eigen_block = init_local_mat<double>(desc_nabf_nabf, MAJOR::COL);
//     auto coulwc_block = init_local_mat<double>(desc_nabf_nabf, MAJOR::COL);
//     coulwc_block.zero_out();
//     std::map<int, std::map<std::pair<int, std::array<double, 3>>, RI::Tensor<double>>>
//         couleps_libri;
//     const int natom = atomic_basis_abf_.n_atoms;
//     const auto atpair_local = dispatch_upper_triangular_tasks(
//         natom, blacs_h.myid, blacs_h.nprows, blacs_h.npcols,
//         blacs_h.myprow, blacs_h.mypcol);
//     for (const auto &Mu_Nu : atpair_local)
//     {
//         const auto Mu = Mu_Nu.first;
//         const auto Nu = Mu_Nu.second;
//         // ofs_myid << "Mu " << Mu << " Nu " << Nu << endl;
//         if (Vq.count(Mu) == 0 || Vq.at(Mu).count(Nu) == 0 ||
//             Vq.at(Mu).at(Nu).count(q) == 0)
//             continue;
//         auto Vq_cpl = *(Vq.at(Mu).at(Nu).at(q));
//         // if (Vq.count(Mu) == 0 || Vq.at(Mu).count(Nu) == 0 || Vq.at(Mu).at(Nu).count(q) == 0)
//         //     continue;
//         // auto Vq_cpl = *(Vq.at(Mu).at(Nu).at(q));
//         const auto &Vq0 = std::make_shared<matrix>(Vq_cpl.real());
//         // const auto &Vq0 = Vq.at(Mu).at(Nu).at(q);
//         const auto n_mu = atomic_basis_abf_.get_atom_nb(Mu);
//         const auto n_nu = atomic_basis_abf_.get_atom_nb(Nu);
//         std::valarray<double> Vq_va(Vq0->c, Vq0->size);
//         auto pvq = std::make_shared<std::valarray<double>>();
//         *pvq = Vq_va;
//         couleps_libri[Mu][{Nu, qa}] = RI::Tensor<double>({n_mu, n_nu}, pvq);
//     }
//     const auto IJq_coul = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
//         mpi_comm_global_h.comm, couleps_libri, s0_s1.first, s0_s1.second);
//     collect_block_from_ALL_IJ_Tensor(coulwc_block, desc_nabf_nabf, atomic_basis_abf_, qa,
//                                      true, CONE, IJq_coul, MAJOR::ROW);
//     LaConnector::power_hemat_la_real(coulwc_block, desc_nabf_nabf, coul_eigen_block, desc_nabf_nabf,
//                            n_singular, eigenvalues.c, 1.0, vq_threshold);
//     this->n_nonsingular = n_abf - n_singular;
//     for (int iv = 1; iv != n_nonsingular; iv++)
//     {
//         // Here eigen solved by Scalapack is ascending order,
//         // however, what we want is descending order.
//         this->Coul_value.push_back(eigenvalues.c[iv] + 0.0);  // throw away the largest one
//         std::vector<std::complex<double>> newRow;
//
//         for (int jabf = 0; jabf != n_abf; jabf++)
//         {
//             newRow.push_back(coul_eigen_block(jabf, iv));
//         }
//         this->Coul_vector.push_back(newRow);
//     }
//
//     if (mpi_comm_global_h.is_root())
//     {
//         std::cout << "The largest/smallest eigenvalue of Coulomb matrix(non-singular): "
//                   << this->Coul_value.front() << ", " << this->Coul_value.back() << std::endl;
//         std::cout << "The 1st/2nd/3rd/-1th eigenvalue of Coulomb matrix(Full): " <<
//         eigenvalues.c[0]
//                   << ", " << eigenvalues.c[1] << ", " << eigenvalues.c[2] << ", "
//                   << eigenvalues.c[n_abf - 1] << std::endl;
//         std::cout << "Dim of eigenvectors: " << coul_eigen_block.nr() << ", "
//                   << coul_eigen_block.nc() << std::endl;
//     }
//     /*std::cout << "Coulomb vector: lambda=-1" << std::endl;
//     for (int j = 0; j != n_abf; j++)
//     {
//         std::cout << j << "," << coul_eigen_block(j, 0) << std::endl;
//     }
//     std::cout << "Coulomb vector: lambda=0" << std::endl;
//     for (int j = 0; j != n_abf; j++)
//     {
//         std::cout << j << "," << Coul_vector[0][j] << std::endl;
//     }
//     std::cout << "Coulomb vector: lambda=1" << std::endl;
//     for (int j = 0; j != n_abf; j++)
//     {
//         std::cout << j << "," << Coul_vector[1][j] << std::endl;
//     }*/
//     if (mpi_comm_global_h.is_root())
//         std::cout << "* Success: diagonalize Coulomb matrix in the ABFs repre." << std::endl;
// };

void diele_func::get_Xv_cpl(double coulomb_eigen_threshold,
                            const librpa_int::atpair_k_cplx_mat_t &Vq)
{
    using global::profiler;

    profiler.start("get_eigenvector_of_Coulomb_matrix");
    const complex<double> CONE{1.0, 0.0};
    std::array<double, 3> qa = {0.0, 0.0, 0.0};
    Vector3_Order<double> q = {0.0, 0.0, 0.0};
    size_t n_singular;
    librpa_int::vec<double> eigenvalues(n_abf);

    comm_h.barrier();

    ArrayDesc desc_nabf_nabf(blacs_h);
    desc_nabf_nabf.init_square_blk(n_abf, n_abf, 0, 0);
    const auto set_IJ_nabf_nabf =
        get_necessary_IJ_from_block_2D_sy('U', atomic_basis_abf_, desc_nabf_nabf);
    const auto s0_s1 = get_s0_s1_for_comm_map2_first(set_IJ_nabf_nabf);
    auto coul_eigen_block = init_local_mat<complex<double>>(desc_nabf_nabf, MAJOR::COL);
    auto coulwc_block = init_local_mat<complex<double>>(desc_nabf_nabf, MAJOR::COL);
    coulwc_block.zero_out();
    std::map<int, std::map<std::pair<int, std::array<double, 3>>, RI::Tensor<complex<double>>>>
        couleps_libri;
    const int natom = atomic_basis_abf_.n_atoms;
    const auto atpair_local = dispatch_upper_triangular_tasks(
        natom, blacs_h.myid, blacs_h.nprows, blacs_h.npcols, blacs_h.myprow, blacs_h.mypcol);
    for (const auto &Mu_Nu : atpair_local)
    {
        const auto Mu = Mu_Nu.first;
        const auto Nu = Mu_Nu.second;
        // ofs_myid << "Mu " << Mu << " Nu " << Nu << endl;
        if (Vq.count(Mu) == 0 || Vq.at(Mu).count(Nu) == 0 || Vq.at(Mu).at(Nu).count(q) == 0)
            continue;
        const auto &Vq0 = Vq.at(Mu).at(Nu).at(q);
        const auto n_mu = atomic_basis_abf_.get_atom_nb(Mu);
        const auto n_nu = atomic_basis_abf_.get_atom_nb(Nu);
        std::valarray<complex<double>> Vq_va(Vq0->c, Vq0->size);
        auto pvq = std::make_shared<std::valarray<complex<double>>>();
        *pvq = Vq_va;
        couleps_libri[Mu][{Nu, qa}] = RI::Tensor<complex<double>>({n_mu, n_nu}, pvq);
    }
    const auto IJq_coul = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
        comm_h.comm, couleps_libri, s0_s1.first, s0_s1.second);
    collect_block_from_ALL_IJ_Tensor(coulwc_block, desc_nabf_nabf, atomic_basis_abf_, qa,
                                     true, CONE, IJq_coul, MAJOR::ROW);
    // Gamma Coulomb is real; keep this on the same eigensolver path used by epsilon.
    LaConnector::power_hemat_la_real(coulwc_block, desc_nabf_nabf, coul_eigen_block, desc_nabf_nabf,
                           n_singular, eigenvalues.c, 0.5, coulomb_eigen_threshold);
    this->n_nonsingular = n_abf - n_singular;

    // for (int iv = 1; iv != n_nonsingular; iv++)
    //{
    //  Here eigen solved by Scalapack is ascending order,
    //  however, what we want is descending order.
    //  this->Coul_value.push_back(eigenvalues.c[iv]);  // throw away the largest one
    //    std::vector<std::complex<double>> newRow;

    //    for (int jabf = 0; jabf != n_abf; jabf++)
    //   {
    //     newRow.push_back(coul_eigen_block(jabf, iv));
    //}
    // newRow.clear();
    //}
    if (comm_h.is_root())
    {
        std::cout << "n_singular: " << n_singular << std::endl;
        std::cout << "The largest/smallest eigenvalue of Coulomb matrix(non-singular): "
                  << eigenvalues.c[1] << ", " << eigenvalues.c[n_nonsingular - 1] << std::endl;
        std::cout << "The 1st/2nd/3rd/-1th eigenvalue of Coulomb matrix(Full): " << eigenvalues.c[0]
                  << ", " << eigenvalues.c[1] << ", " << eigenvalues.c[2] << ", "
                  << eigenvalues.c[n_abf - 1] << std::endl;
        // std::cout << "Dim of eigenvectors: " << coul_eigen_block.dataobj.nr() << ", "
        //           << coul_eigen_block.dataobj.nc() << std::endl;

        std::cout << "* Success: diagonalize Coulomb matrix in the ABFs repre.\n";
    }
    profiler.stop("get_eigenvector_of_Coulomb_matrix");
};

std::vector<double> diele_func::get_head_vec()
{
    const int n_omegas = this->omega.size();
    std::vector<double> head_vec(n_omegas, 0.0);
    for (int iomega = 0; iomega != n_omegas; iomega++)
    {
        std::complex<double> df = 0;
        for (int alpha = 0; alpha != 3; alpha++)
        {
            df += this->head.at(iomega)(alpha, alpha);
        }
        head_vec[iomega] = df.real() / 3.0;
    }
    return head_vec;
};

void diele_func::test_head()
{
    using global::lib_printf;

    const int n_omegas = this->omega.size();
    if (comm_h.is_root())
    {
        std::cout << "Freqency node & Head of dielectric function(Re, Im): " << std::endl;
        for (int iomega = 0; iomega != n_omegas; iomega++)
        {
            std::complex<double> df = 0;
            for (int alpha = 0; alpha != 3; alpha++)
            {
                df += this->head.at(iomega)(alpha, alpha);
            }
            lib_printf("%2d %15.8f %15.8f %15.8f\n", iomega, this->omega[iomega], df.real() / 3.0,
                       df.imag() / 3.0);
        }
        std::cout << "The first freqency head tensor: " << std::endl;
        for (int alpha = 0; alpha != 3; alpha++)
        {
            const auto &c0 = this->head.at(0)(alpha, 0);
            const auto &c1 = this->head.at(0)(alpha, 1);
            const auto &c2 = this->head.at(0)(alpha, 2);

            lib_printf("(%8.4f, %8.4f)  (%8.4f, %8.4f)  (%8.4f, %8.4f)\n", c0.real(), c0.imag(),
                       c1.real(), c1.imag(), c2.real(), c2.imag());
        }
        std::complex<double> trace = 0.0;
        for (int alpha = 0; alpha != 3; alpha++)
        {
            trace += this->head.at(0)(alpha, alpha);
        }
        const auto trace_over_3 = trace / 3.0;
        double max_abs_offdiag = 0.0;
        double max_abs_diag_delta = 0.0;
        double max_abs_imag = 0.0;
        for (int alpha = 0; alpha != 3; alpha++)
        {
            for (int beta = 0; beta != 3; beta++)
            {
                const auto value = this->head.at(0)(alpha, beta);
                max_abs_imag = std::max(max_abs_imag, std::abs(value.imag()));
                if (alpha == beta)
                    max_abs_diag_delta = std::max(max_abs_diag_delta, std::abs(value - trace_over_3));
                else
                    max_abs_offdiag = std::max(max_abs_offdiag, std::abs(value));
            }
        }
        lib_printf(
            "Head tensor diagnostics (iomega=0): trace_over_3=(%15.8f,%15.8f) "
            "max_abs_diag_delta=%15.8e max_abs_offdiag=%15.8e max_abs_imag=%15.8e\n",
            trace_over_3.real(), trace_over_3.imag(), max_abs_diag_delta, max_abs_offdiag,
            max_abs_imag);
    }
    // std::exit(0);
};

void diele_func::test_wing()
{
    using global::lib_printf;
    if (comm_h.is_root())
    {
        if (this->wing_mu.empty())
        {
            if (debug) std::cout << "Wing_mu diagnostics unavailable: wing_mu is empty." << std::endl;
            return;
        }
        double max_abs_real = 0.0;
        double max_abs_imag = 0.0;
        double max_abs_value = 0.0;
        for (int mu = 0; mu != n_abf; mu++)
        {
            for (int alpha = 0; alpha != 3; alpha++)
            {
                const auto value = this->wing_mu.at(0)(mu, alpha);
                max_abs_real = std::max(max_abs_real, std::abs(value.real()));
                max_abs_imag = std::max(max_abs_imag, std::abs(value.imag()));
                max_abs_value = std::max(max_abs_value, std::abs(value));
            }
        }
        const double real_over_abs = max_abs_value > 0.0 ? max_abs_real / max_abs_value : 0.0;
        lib_printf(
            "Wing_mu diagnostics (iomega=0): max_abs_real=%15.8e max_abs_imag=%15.8e "
            "max_abs_value=%15.8e real_over_abs=%15.8e\n",
            max_abs_real, max_abs_imag, max_abs_value, real_over_abs);
        ComplexMatrix wing_mu0(n_abf, 3);
        for (int mu = 0; mu != n_abf; ++mu)
            for (int alpha = 0; alpha != 3; ++alpha)
                wing_mu0(mu, alpha) = this->wing_mu.at(0)(mu, alpha);
        const auto wing_mu0_gram = compute_wing_cartesian_gram(wing_mu0);
        lib_printf("Wing_mu Gram (iomega=0, rows alpha, columns beta):\n");
        for (int alpha = 0; alpha != 3; ++alpha)
        {
            lib_printf("(%15.8e,%15.8e) (%15.8e,%15.8e) (%15.8e,%15.8e)\n",
                       wing_mu0_gram.at(alpha).at(0).real(),
                       wing_mu0_gram.at(alpha).at(0).imag(),
                       wing_mu0_gram.at(alpha).at(1).real(),
                       wing_mu0_gram.at(alpha).at(1).imag(),
                       wing_mu0_gram.at(alpha).at(2).real(),
                       wing_mu0_gram.at(alpha).at(2).imag());
        }
        if (debug)
        {
            std::cout << "Index of abfs & wing(iomega=0, z) of dielectric function(Re, Im): "
                      << std::endl;
            for (int mu = 0; mu != n_abf; mu++)
            {
                const auto df = this->wing_mu.at(0)(mu, 2);
                lib_printf("%2d %15.8f %15.8f\n", mu, df.real(), df.imag());
            }
        }
    }
    // if (mpi_comm_global_h.myid == 1)
    // {
    //     std::cout << "id=1 Index of abfs & wing(iomega=0, z) of dielectric function(Re, Im): "
    //               << std::endl;
    //     for (int mu = 0; mu != n_abf; mu++)
    //     {
    //         std::complex<double> df = 0;
    //         // z direction
    //         df = this->wing_mu.at(0)(mu, 2);

    //         lib_printf("%2d %15.8f %15.8f\n", mu, df.real(), df.imag());
    //     }
    // }
    // std::exit(0);
};

void invert_headwing_body_with_identity_solve(
    matrix_m<std::complex<double>> &body, ArrayDesc &layout,
    const BlacsCtxtHandler &grid, const bool use_device)
{
    using Z = std::complex<double>;
    if (!layout.is_initialized() || layout.m() != layout.n() ||
        body.nr() != layout.m_loc() || body.nc() != layout.n_loc() || layout.ictxt() != grid.ictxt)
        throw LIBRPA_RUNTIME_ERROR("Head/wing body inverse requires a matching square descriptor");
    ArrayDesc desc(grid);
    desc.init(layout.m(), layout.n(), layout.mb(), layout.nb(), layout.irsrc(), layout.icsrc());
#ifdef LIBRPA_USE_DDLA
    if (use_device || (layout.use_ddla_linear() && grid.ddla_cpu_handle != nullptr))
    {
        desc.set_linear_algorithm("ddla");
        desc.set_ddla_handle(use_device ? grid.ddla_handle : grid.ddla_cpu_handle);
    }
#endif
    auto factor = body.copy();
    body.zero_out();
    // Prepare the host identity through a host descriptor, before any upload.
    ArrayDesc host_desc(grid);
    host_desc.init(layout.m(), layout.n(), layout.mb(), layout.nb(), layout.irsrc(), layout.icsrc());
    LaConnector::pdam(1., body.ptr(), host_desc);
    const std::size_t count = body.size();
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
    if (use_device)
    {
        if (grid.ddla_handle == nullptr)
            throw LIBRPA_RUNTIME_ERROR("Head/wing body inverse requires a caller-owned GPU handle");
        const auto handle = grid.ddla_handle;
        const auto capacity = std::max<std::size_t>(1, count);
        ddla::vector<Z> a(handle, capacity), b(handle, capacity),
            backup(handle, capacity);
        LaConnector::copy_local(a.data(), factor.ptr(), count, desc);
        LaConnector::copy_local(b.data(), body.ptr(), count, desc);
        LaConnector::synchronize(desc);
        solve_dielectric_system(a.data(), b.data(), desc, desc, true, backup.data());
        LaConnector::copy_local(body.ptr(), b.data(), count, desc);
        LaConnector::synchronize(desc);
        return;
    }
#else
    if (use_device) throw LIBRPA_RUNTIME_ERROR("GPU body inverse requires a GPU build");
#endif
    std::vector<Z> backup(std::max<std::size_t>(1, count));
    solve_dielectric_system(factor.ptr(), body.ptr(), desc, desc, true, backup.data());
}

void diele_func::get_Leb_points()
{
    if (use_2d_dielectric)
    {
        const int n = 5000;
        qx_leb.clear();
        qy_leb.clear();
        qz_leb.clear();
        qw_leb.clear();

        qx_leb.resize(n);
        qy_leb.resize(n);
        qz_leb.resize(n);
        qw_leb.resize(n);
        for (int ileb = 0; ileb != n; ileb++)
        {
            double ang = TWO_PI * ileb / n;
            qx_leb[ileb] = std::cos(ang);
            qy_leb[ileb] = std::sin(ang);
            qz_leb[ileb] = 0.0;
            qw_leb[ileb] = TWO_PI / n;
        }
    }
    else
    {
        // TODO: check convergence issue and change 5810 to argument
        auto quad_points = lebedev_laikov::grid(5810);
        qx_leb = std::move(quad_points.x);
        qy_leb = std::move(quad_points.y);
        qz_leb = std::move(quad_points.z);
        qw_leb = std::move(quad_points.weights);
        const int n = qw_leb.size();
        for (int ileb = 0; ileb != n; ileb++)
        {
            qw_leb[ileb] *= 2 * TWO_PI;
        }
    }
};

void diele_func::get_g_enclosing_gamma()
{
    g_enclosing_gamma.clear();
    g_enclosing_gamma.resize(26);
    const auto &kv_nmp = pbc_.period_array;
    const auto &G = pbc_.G;
    int ik = 0;
    for (int a = -1; a != 2; a++)
    {
        for (int b = -1; b != 2; b++)
        {
            for (int c = -1; c != 2; c++)
            {
                if (a == 0 && b == 0 && c == 0) continue;
                g_enclosing_gamma.at(ik) = {
                    G.e11 * a / kv_nmp[0] + G.e12 * b / kv_nmp[1] + G.e13 * c / kv_nmp[2],
                    G.e21 * a / kv_nmp[0] + G.e22 * b / kv_nmp[1] + G.e23 * c / kv_nmp[2],
                    G.e31 * a / kv_nmp[0] + G.e32 * b / kv_nmp[1] + G.e33 * c / kv_nmp[2]};

                ik++;
            }
        }
    }
};

ArrayDesc diele_func::get_body_inv(matrix_m<std::complex<double>> &chi0_block,
                                   ArrayDesc &desc_nabf_nabf_opt, const BlacsCtxtHandler *execution_grid)
{
    const auto &blacs_h = execution_grid ? *execution_grid : this->blacs_h;
    const auto &comm_h = blacs_h.comm_h();

    using global::profiler;

    comm_h.barrier();
    ArrayDesc desc_body(blacs_h);
    desc_body.init_square_blk(n_nonsingular - 1, n_nonsingular - 1, 0, 0);
    this->body_inv = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    profiler.start("get_inverse_body_of_chi0");
    comm_h.barrier();

    ScalapackConnector::pgemr2d_f(n_nonsingular - 1, n_nonsingular - 1, chi0_block.ptr(), 2, 2,
                                  desc_nabf_nabf_opt.desc, this->body_inv.ptr(), 1, 1,
                                  desc_body.desc, blacs_h.ictxt);
    // This is the Gamma strict-2D body. Keep its original matrix for an LU
    // retry, and solve against identity without changing the radial treatment.
    invert_headwing_body_with_identity_solve(this->body_inv, desc_body, blacs_h, false);

    if (debug)
    {
        const int ilo = desc_body.indx_g2l_r(0);
        const int jlo = desc_body.indx_g2l_c(0);
        if (ilo >= 0 && jlo >= 0) std::cout << "inv_body(0,0)=" << body_inv(ilo, jlo) << std::endl;
    }

    profiler.stop("get_inverse_body_of_chi0");
    return desc_body;
}

void diele_func::construct_L(const int ifreq, ArrayDesc &desc_body, const BlacsCtxtHandler *execution_grid)
{
    const auto &blacs_h = execution_grid ? *execution_grid : this->blacs_h;
    const auto &comm_h = blacs_h.comm_h();

    using global::profiler;

    const int n_lambda = as_int(n_nonsingular) - 1;
    profiler.start("cal_L");
    this->Lind.resize(3, 3, MAJOR::COL);
    this->bw.resize(n_lambda, 3, MAJOR::COL);
    this->wb.resize(3, n_lambda, MAJOR::COL);

    ArrayDesc desc_wing_opt(blacs_h);
    desc_wing_opt.init(n_lambda, 3, desc_body.mb(), 1, 0, 0);
    ArrayDesc desc_lam_3(blacs_h);
    desc_lam_3.init_square_blk(n_lambda, 3, 0, 0);
    ArrayDesc desc_3_lam(blacs_h);
    desc_3_lam.init_square_blk(3, n_lambda, 0, 0);
    ArrayDesc desc_3_3(blacs_h);
    desc_3_3.init_square_blk(3, 3, 0, 0);

    auto lam_3 = init_local_mat<complex<double>>(desc_lam_3, MAJOR::COL);
    auto _3_lam = init_local_mat<complex<double>>(desc_3_lam, MAJOR::COL);
    auto Lind_loc = init_local_mat<complex<double>>(desc_3_3, MAJOR::COL);
    ScalapackConnector::pgemm_f('N', 'N', n_lambda, 3, n_lambda, 1.0,
                                body_inv.ptr(), 1, 1, desc_body.desc, wing.at(ifreq).ptr(), 1, 1,
                                desc_wing_opt.desc, 0.0, lam_3.ptr(), 1, 1, desc_lam_3.desc);
    ScalapackConnector::pgemm_f('C', 'N', 3, 3, n_lambda, 1.0,
                                wing.at(ifreq).ptr(), 1, 1, desc_wing_opt.desc, lam_3.ptr(), 1, 1,
                                desc_lam_3.desc, 0.0, Lind_loc.ptr(), 1, 1, desc_3_3.desc);
    ScalapackConnector::pgemm_f('C', 'N', 3, n_lambda, n_lambda, 1.0,
                                wing.at(ifreq).ptr(), 1, 1, desc_wing_opt.desc,
                                body_inv.ptr(), 1, 1, desc_body.desc, 0.0, _3_lam.ptr(), 1, 1,
                                desc_3_lam.desc);

    for (int i = 0; i != 3; ++i)
    {
        const int loc_i = desc_3_3.indx_g2l_r(i);
        for (int ilambda = 0; ilambda != n_lambda; ++ilambda)
        {
            const int loc_ilambda = desc_lam_3.indx_g2l_r(ilambda);
            const int loc_ibw = desc_lam_3.indx_g2l_c(i);
            if (loc_ibw >= 0 && loc_ilambda >= 0) bw(ilambda, i) = lam_3(loc_ilambda, loc_ibw);

            const int loc_3_lam = desc_3_lam.indx_g2l_c(ilambda);
            const int loc_iwb = desc_3_lam.indx_g2l_r(i);
            if (loc_iwb >= 0 && loc_3_lam >= 0) wb(i, ilambda) = _3_lam(loc_iwb, loc_3_lam);

            MPI_Allreduce(MPI_IN_PLACE, &bw(ilambda, i), 1, MPI_DOUBLE_COMPLEX, MPI_SUM,
                          comm_h.comm);
            MPI_Allreduce(MPI_IN_PLACE, &wb(i, ilambda), 1, MPI_DOUBLE_COMPLEX, MPI_SUM,
                          comm_h.comm);
        }

        for (int j = 0; j != 3; ++j)
        {
            const int loc_j = desc_3_3.indx_g2l_c(j);
            if (loc_j >= 0 && loc_i >= 0) Lind(i, j) = head.at(ifreq)(i, j) - Lind_loc(loc_i, loc_j);
            MPI_Allreduce(MPI_IN_PLACE, &Lind(i, j), 1, MPI_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);
        }
    }
    profiler.stop("cal_L");
}

void diele_func::get_g_enclosing_gamma_2d()
{
    g_enclosing_gamma.clear();
    g_enclosing_gamma.resize(8);
    int ik = 0;
    const auto G = pbc_.G;
    for (int a = -1; a <= 1; a++)
    {
        for (int b = -1; b <= 1; b++)
        {
            if (a == 0 && b == 0) continue;
            g_enclosing_gamma.at(ik) = {G.e11 * a / pbc_.period.x + G.e12 * b / pbc_.period.y,
                                        G.e21 * a / pbc_.period.x + G.e22 * b / pbc_.period.y, 0.0};
            ik++;
        }
    }
};

void diele_func::calculate_q_gamma()
{
    q_gamma.clear();
    q_gamma.resize(qw_leb.size());
    const int n = qw_leb.size();
#pragma omp parallel for schedule(dynamic)
    for (int ileb = 0; ileb != n; ileb++)
    {
        double qmax = 1.0e10;
        Vector3_Order<double> q_quta = {qx_leb[ileb], qy_leb[ileb], qz_leb[ileb]};
        for (int ik = 0; ik != 26; ik++)
        {
            double denominator = q_quta * g_enclosing_gamma[ik];
            if (denominator > 1.0e-10)
            {
                double numerator = 0.5 * g_enclosing_gamma[ik] * g_enclosing_gamma[ik];
                double temp = numerator / denominator;
                qmax = std::min(qmax, temp);
            }
        }

        q_gamma[ileb] = qmax;
    }
};

void diele_func::calculate_q_gamma_2d()
{
    q_gamma.clear();
    q_gamma.resize(qw_leb.size());
    const int n = qw_leb.size();
#pragma omp parallel for schedule(dynamic)
    for (int ileb = 0; ileb != n; ileb++)
    {
        double qmax = 1.0e10;
        Vector3_Order<double> q_quta = {qx_leb[ileb], qy_leb[ileb], qz_leb[ileb]};
        if (use_2d_dielectric)
        {
            for (int ik = 0; ik != 8; ik++)
            {
                double denominator =
                    q_quta.x * g_enclosing_gamma[ik].x + q_quta.y * g_enclosing_gamma[ik].y;
                if (denominator > 1.0e-10)
                {
                    double numerator = 0.5 * g_enclosing_gamma[ik] * g_enclosing_gamma[ik];
                    double temp = numerator / denominator;
                    qmax = std::min(qmax, temp);
                }
            }
        }
        q_gamma[ileb] = qmax;
    }
};

namespace
{

struct Strict2dWcQuadrature
{
    double numeric_area = 0.0;
    std::complex<double> head_pw = 0.0;
    std::array<std::complex<double>, 9> body_k{};  // column-major 3x3
    std::array<std::complex<double>, 3> wing_c{};  // -sqrt(2*pi) * sum_p i0_w[p] * q_p
};

Strict2dWcQuadrature compute_strict_2d_wc_quadrature(
    const matrix_m<std::complex<double>> &lind,
    const std::vector<double> &qx_leb,
    const std::vector<double> &qy_leb,
    const std::vector<double> &qw_leb,
    const std::vector<double> &q_gamma,
    const double gamma_area,
    const int ifreq,
    const bool log_summary)
{
    const int nleb = as_int(qw_leb.size());
    if (nleb == 0 || as_int(qx_leb.size()) != nleb || as_int(qy_leb.size()) != nleb ||
        as_int(q_gamma.size()) != nleb)
        throw std::logic_error("strict 2D Gamma-cell angular quadrature data are inconsistent");
    Strict2dWcQuadrature out;
    for (int ileb = 0; ileb != nleb; ++ileb)
    {
        const double qx = qx_leb[ileb];
        const double qy = qy_leb[ileb];
        const double physical_qmax = strict_2d_physical_q(q_gamma[ileb]);
        const auto a = strict_2d_schur_coefficient(lind, qx, qy);
        validate_strict_2d_screening_denominator(a, physical_qmax);
        const auto i0_w = qw_leb[ileb] * strict_2d_radial_i0(a, physical_qmax) / gamma_area;
        const auto i1_w = qw_leb[ileb] * strict_2d_radial_i1(a, physical_qmax) / gamma_area;
        out.numeric_area += qw_leb[ileb] * physical_qmax * physical_qmax / (2.0 * gamma_area);
        out.head_pw += -TWO_PI * a * i0_w;
        const auto sqrt_2pi_i0 = -std::sqrt(TWO_PI) * i0_w;
        out.wing_c[0] += sqrt_2pi_i0 * qx;
        out.wing_c[1] += sqrt_2pi_i0 * qy;
        out.body_k[0 + 3 * 0] += i1_w * qx * qx;
        out.body_k[0 + 3 * 1] += i1_w * qx * qy;
        out.body_k[1 + 3 * 0] += i1_w * qy * qx;
        out.body_k[1 + 3 * 1] += i1_w * qy * qy;
    }
    if (log_summary && ifreq == 0 && global::mpi_comm_global_h.is_root())
    {
        std::cout << "Using strict 2D analytic average of the complete Wc matrix." << std::endl;
        std::cout << "Number of angular grids for complete Wc average: " << nleb << std::endl;
        std::cout << "Angular quadrature accuracy for physical Gamma-cell area: " << out.numeric_area
                  << " (should be close to 1)" << std::endl;
    }
    return out;
}

std::vector<double> compute_gamma_headwing_rho(
    const PeriodicBoundaryData &pbc,
    const bool use_2d_dielectric,
    const bool normalize_gamma_cell_weights,
    const std::vector<double> &qw_leb,
    const std::vector<double> &q_gamma,
    double &vol_gamma_out)
{
    vol_gamma_out = rpa_headwing_gamma_cell_volume(pbc, use_2d_dielectric);
    const int nleb = static_cast<int>(qw_leb.size());
    if (nleb == 0 || static_cast<int>(q_gamma.size()) != nleb)
        throw LIBRPA_RUNTIME_ERROR("optical Gamma-cell quadrature data are missing");
    std::vector<double> rho(nleb);
    for (int ileb = 0; ileb < nleb; ++ileb)
    {
        rho[ileb] = use_2d_dielectric
                        ? qw_leb[ileb] * std::pow(q_gamma[ileb], 2) / (2.0 * vol_gamma_out)
                        : qw_leb[ileb] * std::pow(q_gamma[ileb], 3) / (3.0 * vol_gamma_out);
    }
    if (normalize_gamma_cell_weights)
    {
        const double weight = std::accumulate(rho.begin(), rho.end(), 0.0);
        if (!std::isfinite(weight) || weight <= 0.0)
            throw LIBRPA_RUNTIME_ERROR("invalid optical Gamma-cell quadrature weight");
        for (auto &value : rho) value /= weight;
    }
    return rho;
}

void accumulate_3d_headwing_angular_average(
    const std::complex<double> *l_colmajor_3x3,
    const std::vector<double> &qx,
    const std::vector<double> &qy,
    const std::vector<double> &qz,
    const std::vector<double> &rho,
    std::complex<double> &a0_out,
    std::array<std::complex<double>, 9> &k_out)
{
    a0_out = std::complex<double>{};
    k_out.fill(std::complex<double>{});
    for (std::size_t p = 0; p != qx.size(); ++p)
    {
        const double x = qx[p], y = qy[p], z = qz[p];
        const auto qlq =
            x * (x * l_colmajor_3x3[0] + y * l_colmajor_3x3[3] + z * l_colmajor_3x3[6]) +
            y * (x * l_colmajor_3x3[1] + y * l_colmajor_3x3[4] + z * l_colmajor_3x3[7]) +
            z * (x * l_colmajor_3x3[2] + y * l_colmajor_3x3[5] + z * l_colmajor_3x3[8]);
        const auto weight = rho[p] / qlq;
        a0_out += weight;
        const std::array<double, 3> q{{x, y, z}};
        for (int j = 0; j != 3; ++j)
            for (int i = 0; i != 3; ++i) k_out[i + 3 * j] += weight * q[i] * q[j];
    }
}

ArrayDesc make_matched_gamma_desc(const ArrayDesc &ref, int m, int n)
{
    ArrayDesc d(ref.ictxt());
    d.init(m, n, ref.mb(), ref.nb(), ref.irsrc(), ref.icsrc());
    d.set_linear_algorithm(ref.use_ddla_linear() ? "ddla" : "scalapack");
#ifdef LIBRPA_USE_DDLA
    d.set_ddla_handle(ref.ddla_handle());
#endif
    return d;
}

template <typename T>
class DirectGammaScratch
{
public:
    explicit DirectGammaScratch(const ArrayDesc &desc)
        : count_(std::max<std::size_t>(1, static_cast<std::size_t>(desc.lld()) * desc.n_loc()))
#ifdef LIBRPA_USE_DDLA
          , handle_(desc.ddla_handle())
#endif
    {
#ifdef LIBRPA_USE_DDLA
        if (handle_ != nullptr)
        {
            ddla_buf_ = std::make_unique<ddla::vector<T>>(handle_, count_);
            return;
        }
#endif
        host_buf_.assign(count_, T{});
    }

    T *data()
    {
#ifdef LIBRPA_USE_DDLA
        if (handle_ != nullptr) return ddla_buf_->data();
#endif
        return host_buf_.data();
    }

    std::size_t count() const noexcept { return count_; }

private:
    std::size_t count_;
#ifdef LIBRPA_USE_DDLA
    ddla::DdlaHandle_t handle_ = nullptr;
    std::unique_ptr<ddla::vector<T>> ddla_buf_;
#endif
    std::vector<T> host_buf_;
};

template <typename T>
void scale_gamma_local_chunked(T alpha, T *ptr, std::size_t count, const ArrayDesc &desc)
{
    for (std::size_t offset = 0; offset < count;)
    {
        const auto chunk = std::min(count - offset, as_size(std::numeric_limits<int>::max()));
        LaConnector::scal(as_int(chunk), alpha, ptr + offset, 1, desc);
        offset += chunk;
    }
}

}  // namespace

void diele_func::cal_strict_2d_wc(const int ifreq, ArrayDesc &desc_nabf_nabf_opt,
                                  ArrayDesc &desc_body,
                                  const matrix_m<std::complex<double>> &regular_coulomb_basis, const BlacsCtxtHandler *execution_grid)
{
    const auto &blacs_h = execution_grid ? *execution_grid : this->blacs_h;
    const auto &comm_h = blacs_h.comm_h();

    using global::mpi_comm_global_h;
    using global::profiler;

    if (!use_2d_dielectric)
        throw std::logic_error("direct strict 2D Wc average requires use_2d_dielectric");
    const double pw_to_auxiliary_scale = get_strict_2d_pw_to_auxiliary_scale();

    profiler.start("cal_strict_2d_wc");
    const int nbody = as_int(n_nonsingular) - 1;
    if (nbody < 1 || desc_body.m() != nbody || desc_body.n() != nbody)
        throw std::logic_error("strict 2D Wc requires a non-empty regular Coulomb body");
    if (regular_coulomb_basis.nr() != desc_nabf_nabf_opt.m_loc() ||
        regular_coulomb_basis.nc() != desc_nabf_nabf_opt.n_loc())
        throw std::logic_error(
            "strict 2D regular full-Ewald basis block has an invalid local shape");

    this->chi0 = init_local_mat<complex<double>>(desc_nabf_nabf_opt, MAJOR::COL);
    this->vol_gamma = rpa_headwing_gamma_cell_volume(pbc_, true);
    const double gamma_area = strict_2d_physical_gamma_cell_area(vol_gamma);
    construct_L(ifreq, desc_body, &blacs_h);

    const auto quad = compute_strict_2d_wc_quadrature(
        Lind, qx_leb, qy_leb, qw_leb, q_gamma, gamma_area, ifreq, true);
    const double numeric_area = quad.numeric_area;
    const std::complex<double> wc_head = quad.head_pw;
    if (ifreq == 0 && mpi_comm_global_h.is_root())
        std::cout << "Strict 2D PW-to-auxiliary Coulomb scale: "
                  << pw_to_auxiliary_scale << std::endl;

    auto body_average = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    const auto k00 = quad.body_k[0 + 3 * 0];
    const auto k01 = quad.body_k[0 + 3 * 1];
    const auto k10 = quad.body_k[1 + 3 * 0];
    const auto k11 = quad.body_k[1 + 3 * 1];
#pragma omp parallel for schedule(dynamic, 4) collapse(2)
    for (int ilo = 0; ilo != desc_body.m_loc(); ++ilo)
    {
        for (int jlo = 0; jlo != desc_body.n_loc(); ++jlo)
        {
            const int i = desc_body.indx_l2g_r(ilo);
            const int j = desc_body.indx_l2g_c(jlo);
            std::complex<double> value = numeric_area * (body_inv(ilo, jlo) - (i == j ? 1.0 : 0.0));
            const auto bw_i0 = bw(i, 0), bw_i1 = bw(i, 1);
            const auto wb_j0 = wb(0, j), wb_j1 = wb(1, j);
            value += bw_i0 * (k00 * wb_j0 + k01 * wb_j1) +
                     bw_i1 * (k10 * wb_j0 + k11 * wb_j1);
            body_average(ilo, jlo) = value;
        }
    }

    auto regular_body_sqrt = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    // The input is diagonal in the fixed Coulomb eigenbasis.  The body starts
    // at channel 1; use the same offset as get_body_inv()/assign_chi0.
    ScalapackConnector::pgemr2d_f(nbody, nbody, regular_coulomb_basis.ptr(), 2, 2,
                                  desc_nabf_nabf_opt.desc, regular_body_sqrt.ptr(), 1, 1,
                                  desc_body.desc, blacs_h.ictxt);
    auto body_tmp = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    auto wc_body = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    ScalapackConnector::pgemm_f('N', 'N', nbody, nbody, nbody, C_ONE, regular_body_sqrt.ptr(), 1, 1,
                                desc_body.desc, body_average.ptr(), 1, 1, desc_body.desc, C_ZERO,
                                body_tmp.ptr(), 1, 1, desc_body.desc);
    ScalapackConnector::pgemm_f('N', 'N', nbody, nbody, nbody, C_ONE, body_tmp.ptr(), 1, 1,
                                desc_body.desc, regular_body_sqrt.ptr(), 1, 1, desc_body.desc,
                                C_ZERO, wc_body.ptr(), 1, 1, desc_body.desc);
    ScalapackConnector::pgemr2d_f(nbody, nbody, wc_body.ptr(), 1, 1, desc_body.desc, chi0.ptr(), 2,
                                  2, desc_nabf_nabf_opt.desc, blacs_h.ictxt);

    ArrayDesc desc_body_head(blacs_h);
    desc_body_head.init(nbody, 1, desc_body.mb(), 1, 0, 0);
    ArrayDesc desc_head_body(blacs_h);
    desc_head_body.init(1, nbody, 1, desc_body.nb(), 0, 0);
    auto body_head = init_local_mat<complex<double>>(desc_body_head, MAJOR::COL);
    auto head_body = init_local_mat<complex<double>>(desc_head_body, MAJOR::COL);
    for (int i = 0; i != nbody; ++i)
    {
        const std::complex<double> body_head_value =
            bw(i, 0) * quad.wing_c[0] + bw(i, 1) * quad.wing_c[1];
        const std::complex<double> head_body_value =
            quad.wing_c[0] * wb(0, i) + quad.wing_c[1] * wb(1, i);
        const int ilo = desc_body_head.indx_g2l_r(i);
        const int jlo = desc_body_head.indx_g2l_c(0);
        if (ilo >= 0 && jlo >= 0) body_head(ilo, jlo) = body_head_value;
        const int irow = desc_head_body.indx_g2l_r(0);
        const int jcol = desc_head_body.indx_g2l_c(i);
        if (irow >= 0 && jcol >= 0) head_body(irow, jcol) = head_body_value;
    }

    auto wc_body_head = init_local_mat<complex<double>>(desc_body_head, MAJOR::COL);
    auto wc_head_body = init_local_mat<complex<double>>(desc_head_body, MAJOR::COL);
    ScalapackConnector::pgemm_f('N', 'N', nbody, 1, nbody, C_ONE, regular_body_sqrt.ptr(), 1, 1,
                                desc_body.desc, body_head.ptr(), 1, 1, desc_body_head.desc, C_ZERO,
                                wc_body_head.ptr(), 1, 1, desc_body_head.desc);
    ScalapackConnector::pgemm_f('N', 'N', 1, nbody, nbody, C_ONE, head_body.ptr(), 1, 1,
                                desc_head_body.desc, regular_body_sqrt.ptr(), 1, 1, desc_body.desc,
                                C_ZERO, wc_head_body.ptr(), 1, 1, desc_head_body.desc);
    for (std::size_t i = 0; i != wc_body_head.size(); ++i)
        wc_body_head.ptr()[i] *= pw_to_auxiliary_scale;
    for (std::size_t i = 0; i != wc_head_body.size(); ++i)
        wc_head_body.ptr()[i] *= pw_to_auxiliary_scale;
    ScalapackConnector::pgemr2d_f(nbody, 1, wc_body_head.ptr(), 1, 1, desc_body_head.desc,
                                  chi0.ptr(), 2, 1, desc_nabf_nabf_opt.desc, blacs_h.ictxt);
    ScalapackConnector::pgemr2d_f(1, nbody, wc_head_body.ptr(), 1, 1, desc_head_body.desc,
                                  chi0.ptr(), 1, 2, desc_nabf_nabf_opt.desc, blacs_h.ictxt);

    const int ilo_head = desc_nabf_nabf_opt.indx_g2l_r(0);
    const int jlo_head = desc_nabf_nabf_opt.indx_g2l_c(0);
    if (ilo_head >= 0 && jlo_head >= 0)
        chi0(ilo_head, jlo_head) =
            pw_to_auxiliary_scale * pw_to_auxiliary_scale * wc_head;

    if (mpi_comm_global_h.is_root())
        std::cout << "* Success: calculate strict 2D complete Wc average no." << ifreq + 1 << "."
                  << std::endl;
    profiler.stop("cal_strict_2d_wc");
}

void diele_func::assign_chi0(matrix_m<std::complex<double>> &chi0_block,
                             ArrayDesc &desc_nabf_nabf_opt, const BlacsCtxtHandler *execution_grid)
{
    const auto &blacs_h = execution_grid ? *execution_grid : this->blacs_h;
    const auto &comm_h = blacs_h.comm_h();

    using global::profiler;
    profiler.start("assign_chi0");
    comm_h.barrier();

    ScalapackConnector::pgemr2d_f(n_abf, n_abf, this->chi0.ptr(), 1, 1, desc_nabf_nabf_opt.desc,
                                  chi0_block.ptr(), 1, 1, desc_nabf_nabf_opt.desc, blacs_h.ictxt);

    profiler.stop("assign_chi0");
}

int rpa_headwing_regular_body_start_channel(const RpaHeadwingSettings &settings)
{
    if (settings.rpa_headwing_body_start < -1)
    {
        throw std::logic_error("rpa_headwing_body_start must be at least -1");
    }
    if (settings.rpa_headwing_body_start == -1)
    {
        return 0;
    }
    if (settings.rpa_headwing_body_start > 0)
    {
        return settings.rpa_headwing_body_start;
    }
    return 1;
}

bool use_strict_2d_rpa_trace_log_average(const RpaHeadwingSettings &settings)
{
    return settings.use_2d_dielectric && settings.rpa_headwing_mode == "qavg";
}

double rpa_headwing_reciprocal_cell_volume(const PeriodicBoundaryData &pbc,
                                           const bool use_2d_dielectric)
{
    if (use_2d_dielectric)
    {
        return std::abs(pbc.G.e11 * pbc.G.e22 - pbc.G.e12 * pbc.G.e21);
    }
    return std::abs(pbc.G.Det());
}

double rpa_headwing_gamma_cell_volume(const PeriodicBoundaryData &pbc,
                                      const bool use_2d_dielectric)
{
    const int n_full_bz = std::max(1, pbc.get_n_cells_bvk());
    return rpa_headwing_reciprocal_cell_volume(pbc, use_2d_dielectric)
           / static_cast<double>(n_full_bz);
}

ArrayDesc make_rpa_chi0v_wing_desc(const ArrayDesc &desc_body, const int wing_row_offset,
                                   const int wing_rows_loc, const int wing_cols_loc)
{
    const int n_body = desc_body.m();
    const int wing_rows = wing_row_offset + n_body;
    if (n_body <= 0 || wing_row_offset < 0)
    {
        std::ostringstream oss;
        oss << "RPA chi0*v Schur wing/body mismatch: n_body=" << n_body
            << ", wing_row_offset=" << wing_row_offset;
        throw std::logic_error(oss.str());
    }

    ArrayDesc desc_wing(desc_body.ictxt());
    // The producer stores the three Cartesian wing columns with a unit
    // column block.  Keep this descriptor identical to that storage layout;
    // inferring a different block from the global 3-column shape remaps the
    // local wing entries during the Schur products.
    desc_wing.init(wing_rows, 3, desc_body.mb(), 1, 0, 0);
    if (wing_rows_loc != desc_wing.m_loc() || wing_cols_loc != desc_wing.n_loc())
    {
        std::ostringstream oss;
        oss << "RPA chi0*v Schur wing local descriptor mismatch: global_wing_rows=" << wing_rows
            << ", local_wing=" << wing_rows_loc << "x" << wing_cols_loc
            << ", expected_local_wing=" << desc_wing.m_loc() << "x" << desc_wing.n_loc();
        throw std::logic_error(oss.str());
    }
    return desc_wing;
}

std::complex<double> compute_rpa_chi0v_headwing_trace_log_average(
    const matrix_m<std::complex<double>> &head, const matrix_m<std::complex<double>> &schur_l,
    const std::complex<double> &trace_body, const std::complex<double> &logdet_body,
    const std::vector<double> &qx, const std::vector<double> &qy, const std::vector<double> &qz,
    const std::vector<double> &weights, double *weight_sum_out,
    std::complex<double> *averaged_body_out, std::complex<double> *averaged_head_out,
    std::complex<double> *averaged_schur_log_out)
{
    if (head.nr() != 3 || head.nc() != 3 || schur_l.nr() != 3 || schur_l.nc() != 3)
    {
        throw std::logic_error(
            "RPA chi0*v head/wing trace-log average expects 3x3 head and Schur matrices");
    }
    if (qx.size() != qy.size() || qx.size() != qz.size() || qx.size() != weights.size())
    {
        throw std::logic_error("RPA head/wing trace-log average direction grids are inconsistent");
    }

    double weight_sum = 0.0;
    std::complex<double> averaged_head = 0.0;
    std::complex<double> averaged_schur_log = 0.0;
    for (std::size_t i = 0; i != weights.size(); ++i)
    {
        weight_sum += weights[i];
        const double nx = qx[i];
        const double ny = qy[i];
        const double nz = qz[i];
        const auto directional_head = nx * (nx * head(0, 0) + ny * head(0, 1) + nz * head(0, 2)) +
                                      ny * (nx * head(1, 0) + ny * head(1, 1) + nz * head(1, 2)) +
                                      nz * (nx * head(2, 0) + ny * head(2, 1) + nz * head(2, 2));
        const auto directional_schur =
            nx * (nx * schur_l(0, 0) + ny * schur_l(0, 1) + nz * schur_l(0, 2)) +
            ny * (nx * schur_l(1, 0) + ny * schur_l(1, 1) + nz * schur_l(1, 2)) +
            nz * (nx * schur_l(2, 0) + ny * schur_l(2, 1) + nz * schur_l(2, 2));
        averaged_head += weights[i] * directional_head;
        averaged_schur_log += weights[i] * std::log(directional_schur);
    }

    const auto averaged_body = weight_sum * (trace_body + logdet_body);
    if (weight_sum_out != nullptr) *weight_sum_out = weight_sum;
    if (averaged_body_out != nullptr) *averaged_body_out = averaged_body;
    if (averaged_head_out != nullptr) *averaged_head_out = averaged_head;
    if (averaged_schur_log_out != nullptr) *averaged_schur_log_out = averaged_schur_log;
    return averaged_body + averaged_head + averaged_schur_log;
}

std::complex<double> compute_strict_2d_rpa_chi0v_trace_log_average(
    const matrix_m<std::complex<double>> &head, const matrix_m<std::complex<double>> &schur_l,
    const std::complex<double> &trace_body, const std::complex<double> &logdet_body,
    const std::vector<double> &qx, const std::vector<double> &qy,
    const std::vector<double> &angular_weights, const std::vector<double> &qmax_physical,
    const double gamma_area_physical, double *weight_sum_out,
    std::complex<double> *averaged_body_out, std::complex<double> *averaged_head_out,
    std::complex<double> *averaged_schur_log_out)
{
    if (head.nr() != 3 || head.nc() != 3 || schur_l.nr() != 3 || schur_l.nc() != 3)
    {
        throw std::logic_error(
            "strict 2D RPA trace-log average expects 3x3 head and Schur matrices");
    }
    if (qx.empty() || qx.size() != qy.size() || qx.size() != angular_weights.size() ||
        qx.size() != qmax_physical.size())
    {
        throw std::logic_error("strict 2D RPA trace-log direction grids are inconsistent");
    }
    if (!(gamma_area_physical > 0.0) || !std::isfinite(gamma_area_physical))
    {
        throw std::logic_error("strict 2D RPA trace-log average requires a positive finite area");
    }

    double weight_sum = 0.0;
    std::complex<double> averaged_head = 0.0;
    std::complex<double> averaged_schur_log = 0.0;
    for (std::size_t i = 0; i != qx.size(); ++i)
    {
        const double nx = qx[i];
        const double ny = qy[i];
        const double angular_weight = angular_weights[i];
        const double qmax = qmax_physical[i];
        if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(angular_weight) ||
            !std::isfinite(qmax) || angular_weight < 0.0 || qmax < 0.0 ||
            std::abs(nx * nx + ny * ny - 1.0) > 1.0e-10)
        {
            throw std::logic_error("strict 2D RPA trace-log average received invalid geometry");
        }

        const auto directional_head =
            nx * (nx * head(0, 0) + ny * head(0, 1)) +
            ny * (nx * head(1, 0) + ny * head(1, 1));
        const auto schur_a = strict_2d_schur_coefficient(schur_l, nx, ny);
        validate_strict_2d_screening_denominator(schur_a, qmax);
        weight_sum += angular_weight * qmax * qmax / (2.0 * gamma_area_physical);
        averaged_head +=
            angular_weight * directional_head * std::pow(qmax, 3) /
            (3.0 * gamma_area_physical);
        averaged_schur_log +=
            angular_weight * strict_2d_radial_log_integral(schur_a, qmax) /
            gamma_area_physical;
    }
    if (!std::isfinite(weight_sum) || std::abs(weight_sum - 1.0) > 1.0e-6)
    {
        std::ostringstream oss;
        oss << "strict 2D RPA Gamma-cell weights are not normalized: " << weight_sum;
        throw std::logic_error(oss.str());
    }

    const auto averaged_body = weight_sum * (trace_body + logdet_body);
    if (weight_sum_out != nullptr) *weight_sum_out = weight_sum;
    if (averaged_body_out != nullptr) *averaged_body_out = averaged_body;
    if (averaged_head_out != nullptr) *averaged_head_out = averaged_head;
    if (averaged_schur_log_out != nullptr) *averaged_schur_log_out = averaged_schur_log;
    return averaged_body + averaged_head + averaged_schur_log;
}

void replace_rpa_response_headwing(matrix_m<std::complex<double>> &response_block,
                                   const matrix_m<std::complex<double>> &head,
                                   const matrix_m<std::complex<double>> &wing,
                                   const ArrayDesc &desc_response)
{
    if (head.nr() != 3 || head.nc() != 3)
    {
        throw std::logic_error("RPA head/wing replacement expects a 3x3 chi0*v head");
    }
    if (wing.nc() != 3)
    {
        throw std::logic_error("RPA head/wing replacement expects wing columns for x/y/z");
    }
    if (desc_response.m() < 1 || desc_response.n() < 1)
    {
        throw std::logic_error("RPA head/wing replacement expects a non-empty response matrix");
    }
    if (wing.nr() > desc_response.m() - 1)
    {
        throw std::logic_error(
            "RPA head/wing replacement wing size does not match the Coulomb body dimension");
    }

    std::complex<double> head_average = 0.0;
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        head_average += head(alpha, alpha);
    }
    head_average /= 3.0;

    const int ilo_head = desc_response.indx_g2l_r(0);
    const int jlo_head = desc_response.indx_g2l_c(0);
    if (ilo_head >= 0 && jlo_head >= 0)
    {
        response_block(ilo_head, jlo_head) = head_average;
    }

    for (int ilambda = 0; ilambda != wing.nr(); ++ilambda)
    {
        std::complex<double> wing_average = 0.0;
        for (int alpha = 0; alpha != 3; ++alpha)
        {
            wing_average += wing(ilambda, alpha);
        }
        wing_average /= 3.0;

        const int global_body = ilambda + 1;
        const int ilo_body = desc_response.indx_g2l_r(global_body);
        const int jlo_body = desc_response.indx_g2l_c(global_body);
        if (ilo_body >= 0 && jlo_head >= 0)
        {
            response_block(ilo_body, jlo_head) = wing_average;
        }
        if (ilo_head >= 0 && jlo_body >= 0)
        {
            response_block(ilo_head, jlo_body) = std::conj(wing_average);
        }
    }
}

void replace_rpa_response_head_only(matrix_m<std::complex<double>> &response_block,
                                    const matrix_m<std::complex<double>> &head,
                                    const ArrayDesc &desc_response)
{
    if (head.nr() != 3 || head.nc() != 3)
    {
        throw std::logic_error("RPA head-only replacement expects a 3x3 chi0*v head");
    }
    if (desc_response.m() < 1 || desc_response.n() < 1)
    {
        throw std::logic_error("RPA head-only replacement expects a non-empty response matrix");
    }

    std::complex<double> head_average = 0.0;
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        head_average += head(alpha, alpha);
    }
    head_average /= 3.0;

    const int ilo_head = desc_response.indx_g2l_r(0);
    const int jlo_head = desc_response.indx_g2l_c(0);
    if (ilo_head >= 0 && jlo_head >= 0)
    {
        response_block(ilo_head, jlo_head) = head_average;
    }
}

void rewrite_eps_abf_space(
    std::complex<double> *epsilon, std::complex<double> *factor,
    std::complex<double> *scratch, std::complex<double> *small,
    const std::complex<double> *complement,
    const std::complex<double> *weighted_wing,
    const std::complex<double> *head,
    const ArrayDesc &desc, const ArrayDesc &desc_y,
    const ArrayDesc &desc_wing, const ArrayDesc &desc_small,
    const ArrayDesc &desc_cart,
    const std::vector<double> &qx, const std::vector<double> &qy,
    const std::vector<double> &qz, const std::vector<double> &rho)
{
    using Z = std::complex<double>;
    using global::profiler;
    const int n = desc.m(), m = desc_y.n();

    // Y=[u|X_filtered], G=E*Y and S=Y^H*G+I. All numerical storage
    // and descriptors belong to the caller, in its selected memory space.
    profiler.start("epsilon_headwing_abf_build_M");
    LaConnector::pgemm('N', 'N', n, m, n, C_ONE, epsilon, 1, 1, desc,
        complement, 1, 1, desc_y, C_ZERO, scratch, 1, 1, desc_y);
    LaConnector::pgemm('C', 'N', m, m, n, C_ONE, complement, 1, 1, desc_y,
        scratch, 1, 1, desc_y, C_ZERO, small, 1, 1, desc_small);
    LaConnector::pdam(1., small, desc_small);
    LaConnector::pgemm('N', 'C', n, n, m, -C_ONE, scratch, 1, 1, desc_y,
        complement, 1, 1, desc_y, C_ONE, epsilon, 1, 1, desc);
    LaConnector::pgemm('N', 'C', n, n, m, -C_ONE, complement, 1, 1, desc_y,
        scratch, 1, 1, desc_y, C_ONE, epsilon, 1, 1, desc);
    LaConnector::pgemm('N', 'N', n, m, m, C_ONE, complement, 1, 1, desc_y,
        small, 1, 1, desc_small, C_ZERO, factor, 1, 1, desc_y);
    LaConnector::pgemm('N', 'C', n, n, m, C_ONE, factor, 1, 1, desc_y,
        complement, 1, 1, desc_y, C_ONE, epsilon, 1, 1, desc);
    profiler.stop("epsilon_headwing_abf_build_M");

    // Solve M*X=I, then D=X-Y*Y^H. The factor buffer becomes D.
    profiler.start("epsilon_headwing_abf_inverse");
    LaConnector::zero_local(factor, std::size_t(desc.lld()) * desc.n_loc(), desc);
    LaConnector::pdam(1., factor, desc);
    // G is dead after building M. Reuse its caller-owned storage for retry.
    solve_dielectric_system(epsilon, factor, desc, desc, true, scratch);
    LaConnector::pgemm('N', 'C', n, n, m, -C_ONE, complement, 1, 1, desc_y,
        complement, 1, 1, desc_y, C_ONE, factor, 1, 1, desc);
    profiler.stop("epsilon_headwing_abf_inverse");

    // The caller supplies Z=sqrt(V)*wing_mu. Form A=D*Z.
    profiler.start("epsilon_headwing_abf_wing");
    LaConnector::pgemm('N', 'N', n, 3, n, C_ONE, factor, 1, 1, desc,
        weighted_wing, 1, 1, desc_wing, C_ZERO, scratch, 1, 1, desc_wing);
    profiler.stop("epsilon_headwing_abf_wing");

    profiler.start("epsilon_headwing_abf_angular");
    LaConnector::pgemm('C', 'N', 3, 3, n, C_ONE, weighted_wing, 1, 1, desc_wing,
        scratch, 1, 1, desc_wing, C_ZERO, small, 1, 1, desc_cart);
    // Only the distributed 3x3 contraction is needed by host quadrature.
    std::array<Z, 9> local{}, zha{};
    const auto cart_count = std::size_t(desc_cart.lld()) * desc_cart.n_loc();
    LaConnector::copy_local(local.data(), small, cart_count, desc_cart);
    LaConnector::synchronize(desc_cart);
    for (int j = 0; j != 3; ++j)
        for (int i = 0; i != 3; ++i)
        {
            const int r = desc_cart.indx_g2l_r(i), c = desc_cart.indx_g2l_c(j);
            if (r >= 0 && c >= 0) zha[i + 3 * j] = local[r + desc_cart.lld() * c];
        }
    MPI_Allreduce(MPI_IN_PLACE, zha.data(), 9, MPI_DOUBLE_COMPLEX, MPI_SUM, desc.comm());
    std::array<Z, 9> l{}, k{};
    for (int i = 0; i != 9; ++i) l[i] = head[i] - zha[i];
    Z a0{};
    accumulate_3d_headwing_angular_average(l.data(), qx, qy, qz, rho, a0, k);
    local.fill(Z{});
    for (int j = 0; j != 3; ++j)
        for (int i = 0; i != 3; ++i)
        {
            const int r = desc_cart.indx_g2l_r(i), c = desc_cart.indx_g2l_c(j);
            if (r >= 0 && c >= 0) local[r + desc_cart.lld() * c] = k[i + 3 * j];
        }
    LaConnector::copy_local(small, local.data(), cart_count, desc_cart);
    profiler.stop("epsilon_headwing_abf_angular");

    profiler.start("epsilon_headwing_abf_assemble");
    LaConnector::copy_local(epsilon, factor, std::size_t(desc.lld()) * desc.n_loc(), desc);
    LaConnector::pgemm('N', 'C', n, n, 1, a0, complement, 1, 1, desc_y,
        complement, 1, 1, desc_y, C_ONE, epsilon, 1, 1, desc);
    LaConnector::pgemm('N', 'N', n, 3, 3, C_ONE, scratch, 1, 1, desc_wing,
        small, 1, 1, desc_cart, C_ZERO, factor, 1, 1, desc_wing);
    LaConnector::pgemm('N', 'C', n, n, 3, C_ONE, factor, 1, 1, desc_wing,
        scratch, 1, 1, desc_wing, C_ONE, epsilon, 1, 1, desc);
    // The host quadrature array can go out of scope after its upload retires.
    LaConnector::synchronize(desc);
    profiler.stop("epsilon_headwing_abf_assemble");
}

void diele_func::rewrite_eps_abf_space(
    std::complex<double> *epsilon, std::complex<double> *factor,
    std::complex<double> *scratch, std::complex<double> *small,
    const std::complex<double> *complement,
    const std::complex<double> *weighted_wing, const int ifreq,
    const ArrayDesc &desc, const ArrayDesc &desc_y,
    const ArrayDesc &desc_wing, const ArrayDesc &desc_small,
    const ArrayDesc &desc_cart)
{
    const auto rho = compute_gamma_headwing_rho(
        pbc_, use_2d_dielectric, normalize_gamma_cell_weights, qw_leb, q_gamma, this->vol_gamma);
    std::array<std::complex<double>, 9> host_head{};
    for (int j = 0; j != 3; ++j)
        for (int i = 0; i != 3; ++i) host_head[i + 3 * j] = head.at(ifreq)(i, j);
    librpa_int::rewrite_eps_abf_space(epsilon, factor, scratch, small, complement,
        weighted_wing, host_head.data(), desc, desc_y, desc_wing, desc_small,
        desc_cart, qx_leb, qy_leb, qz_leb, rho);
}

void diele_func::rewrite_strict_2d_wc(matrix_m<std::complex<double>> &chi0_block, const int ifreq,
                                      ArrayDesc &desc_nabf_nabf_opt,
                                      const matrix_m<std::complex<double>> &regular_coulomb_basis, const BlacsCtxtHandler *execution_grid)
{
    const auto &blacs_h = execution_grid ? *execution_grid : this->blacs_h;
    const auto &comm_h = blacs_h.comm_h();

    auto desc_body = get_body_inv(chi0_block, desc_nabf_nabf_opt, &blacs_h);
    cal_strict_2d_wc(ifreq, desc_nabf_nabf_opt, desc_body, regular_coulomb_basis, &blacs_h);
    assign_chi0(chi0_block, desc_nabf_nabf_opt, &blacs_h);
    this->chi0.clear();
    this->Lind.clear();
    this->body_inv.clear();
}

void diele_func::compute_gamma_headwing_wc_direct(
    const int ifreq, const double lambda0,
    const std::complex<double> *u0_ptr, const ArrayDesc &desc_u0,
    const std::complex<double> *v_perp_ptr,
    std::complex<double> *chi0_wc_ptr, std::complex<double> *m_lu_ptr,
    const ArrayDesc &desc, const std::string &direct_solver,
    int *ipiv_work, const bool strict_2d_mode, const bool reuse_body)
{
    using Z = std::complex<double>;
    using global::profiler;
    const int n = desc.m();
    if (!desc.is_initialized() || desc.n() != n || n < 1)
        throw LIBRPA_RUNTIME_ERROR("direct Gamma head/wing Wc requires a non-empty square descriptor");
    if (!desc_u0.is_initialized() || desc_u0.m() != n || desc_u0.n() != 1 ||
        desc_u0.mb() != desc.mb() || desc_u0.nb() != desc.nb() ||
        desc_u0.irsrc() != desc.irsrc() || desc_u0.icsrc() != desc.icsrc())
        throw LIBRPA_RUNTIME_ERROR("direct Gamma head/wing Wc u0 descriptor mismatch");
    if (ifreq < 0 || as_size(ifreq) >= head.size() || as_size(ifreq) >= wing_mu.size())
        throw LIBRPA_RUNTIME_ERROR("Gamma head/wing data missing for direct Wc");
    if (strict_2d_mode)
    {
        if (!use_2d_dielectric || n < 2)
            throw std::logic_error("strict 2D Wc requires a non-empty regular Coulomb body");
    }
    const double pw_to_auxiliary_scale = strict_2d_mode ? get_strict_2d_pw_to_auxiliary_scale() : 1.0;

    profiler.start("epsilon_headwing_direct_wc");
    const auto desc_w = make_matched_gamma_desc(desc, n, 3);
    const auto desc_1x3 = make_matched_gamma_desc(desc, 1, 3);
    const auto desc_3x1 = make_matched_gamma_desc(desc, 3, 1);
    const auto desc_cart = make_matched_gamma_desc(desc, 3, 3);
    const auto desc_1x1 = make_matched_gamma_desc(desc, 1, 1);

    DirectGammaScratch<Z> w_perp(desc_w), xr(desc_w), xl(desc_w);
    DirectGammaScratch<Z> p_vec(desc_u0), q_vec(desc_u0);
    DirectGammaScratch<Z> buf_1x3(desc_1x3), buf_3x1(desc_3x1), buf_3x3(desc_cart), buf_1x1(desc_1x1);

    // 1. Upload wing_mu and project out dominant mode: w_perp = (I - u0 u0^H) * wing_mu.
    {
        std::vector<Z> w_host(w_perp.count(), Z{});
        const auto &w_mu = wing_mu.at(ifreq);
        for (int j = 0; j < desc_w.n_loc(); ++j)
        {
            const int gj = desc_w.indx_l2g_c(j);
            for (int i = 0; i < desc_w.m_loc(); ++i)
                w_host[i + desc_w.lld() * j] = w_mu(desc_w.indx_l2g_r(i), gj);
        }
        const std::size_t w_raw = static_cast<std::size_t>(desc_w.lld()) * desc_w.n_loc();
        if (w_raw > 0 && desc_w.m_loc() > 0)
            LaConnector::copy_local(w_perp.data(), w_host.data(), w_raw, desc_w);
        LaConnector::synchronize(desc_w);
    }
    LaConnector::pgemm('C', 'N', 1, 3, n, C_ONE, u0_ptr, 1, 1, desc_u0,
                       w_perp.data(), 1, 1, desc_w, C_ZERO, buf_1x3.data(), 1, 1, desc_1x3);
    LaConnector::pgemm('N', 'N', n, 3, 1, -C_ONE, u0_ptr, 1, 1, desc_u0,
                       buf_1x3.data(), 1, 1, desc_1x3, C_ONE, w_perp.data(), 1, 1, desc_w);

    // 2. Right-hand wing source in ABF space: xr = V_perp * w_perp.
    LaConnector::pgemm('N', 'N', n, 3, n, C_ONE, v_perp_ptr, 1, 1, desc,
                       w_perp.data(), 1, 1, desc_w, C_ZERO, xr.data(), 1, 1, desc_w);

    // 3. Project chi0 in-place: chi0 <- (I - u0 u0^H) chi0 (I - u0 u0^H).
    LaConnector::pgemm('N', 'N', n, 1, n, C_ONE, chi0_wc_ptr, 1, 1, desc,
                       u0_ptr, 1, 1, desc_u0, C_ZERO, p_vec.data(), 1, 1, desc_u0);
    LaConnector::pgemm('C', 'N', n, 1, n, C_ONE, chi0_wc_ptr, 1, 1, desc,
                       u0_ptr, 1, 1, desc_u0, C_ZERO, q_vec.data(), 1, 1, desc_u0);
    LaConnector::pgemm('C', 'N', 1, 1, n, C_ONE, u0_ptr, 1, 1, desc_u0,
                       q_vec.data(), 1, 1, desc_u0, C_ZERO, buf_1x1.data(), 1, 1, desc_1x1);
    LaConnector::pgemm('N', 'N', n, 1, 1, -C_ONE, u0_ptr, 1, 1, desc_u0,
                       buf_1x1.data(), 1, 1, desc_1x1, C_ONE, q_vec.data(), 1, 1, desc_u0);
    LaConnector::pgemm('N', 'C', n, n, 1, -C_ONE, p_vec.data(), 1, 1, desc_u0,
                       u0_ptr, 1, 1, desc_u0, C_ONE, chi0_wc_ptr, 1, 1, desc);
    LaConnector::pgemm('N', 'C', n, n, 1, -C_ONE, u0_ptr, 1, 1, desc_u0,
                       q_vec.data(), 1, 1, desc_u0, C_ONE, chi0_wc_ptr, 1, 1, desc);

    // 4. Form P = V_perp * chi0_proj (in m_lu_ptr), B_perp = P * V_perp (in chi0_wc_ptr),
    //    and M_perp = I - P (in m_lu_ptr).
    LaConnector::pgemm('N', 'N', n, n, n, C_ONE, v_perp_ptr, 1, 1, desc,
                       chi0_wc_ptr, 1, 1, desc, C_ZERO, m_lu_ptr, 1, 1, desc);
    LaConnector::pgemm('N', 'N', n, n, n, C_ONE, m_lu_ptr, 1, 1, desc,
                       v_perp_ptr, 1, 1, desc, C_ZERO, chi0_wc_ptr, 1, 1, desc);
    // lld() is 1 without local rows, but the local part is then empty.
    const std::size_t mat_raw =
        desc.m_loc() == 0 ? 0 : static_cast<std::size_t>(desc.lld()) * desc.n_loc();
    if (mat_raw > 0) scale_gamma_local_chunked(Z(-1.0, 0.0), m_lu_ptr, mat_raw, desc);
    LaConnector::pdam(1.0, m_lu_ptr, desc);

    // 5. Factor M_perp ONCE, then solve body W_body, right wing X_R, and adjoint wing Z_L -> X_L.
    const std::string lu_solver = (direct_solver == "cholesky_v") ? "bpiv" : direct_solver;
    std::unique_ptr<DirectGammaScratch<int>> local_piv_fallback;
    int *piv = ipiv_work;
    if (piv == nullptr && lu_solver != "nopiv")
    {
        const std::size_t need_piv = static_cast<std::size_t>(desc.m_loc()) + desc.mb();
        local_piv_fallback = std::make_unique<DirectGammaScratch<int>>(desc);
        if (local_piv_fallback->count() >= need_piv)
            piv = local_piv_fallback->data();
        else
            throw LIBRPA_RUNTIME_ERROR("compute_gamma_headwing_wc_direct requires caller pivot storage");
    }
    factor_nonhermitian_direct(n, m_lu_ptr, desc, lu_solver, piv);
    solve_factored_nonhermitian_direct('N', n, n, m_lu_ptr, desc, chi0_wc_ptr, desc, lu_solver, piv);
    if (reuse_body)
        gamma_wc_body_wings(chi0_wc_ptr, desc, w_perp.data(), desc_w, xr.data(), xl.data());
    else
        solve_factored_nonhermitian_direct('N', n, 3, m_lu_ptr, desc, xr.data(), desc_w, lu_solver, piv);
    // Compute w_perp^H * X_R BEFORE overwriting w_perp with adjoint solution Z_L.
    LaConnector::pgemm('C', 'N', 3, 3, n, C_ONE, w_perp.data(), 1, 1, desc_w,
                       xr.data(), 1, 1, desc_w, C_ZERO, buf_3x3.data(), 1, 1, desc_cart);
    if (!reuse_body)
    {
        solve_factored_nonhermitian_direct('C', n, 3, m_lu_ptr, desc, w_perp.data(), desc_w, lu_solver, piv);
        LaConnector::pgemm('N', 'N', n, 3, n, C_ONE, v_perp_ptr, 1, 1, desc,
                           w_perp.data(), 1, 1, desc_w, C_ZERO, xl.data(), 1, 1, desc_w);
    }

    // 6. Gather 3x3 w_perp^H * X_R to form Lind = head[ifreq] - w_perp^H * X_R.
    std::array<Z, 9> zha{};
    {
        std::vector<Z> cart_local(buf_3x3.count(), Z{});
        const std::size_t cart_raw = static_cast<std::size_t>(desc_cart.lld()) * desc_cart.n_loc();
        if (cart_raw > 0 && desc_cart.m_loc() > 0)
            LaConnector::copy_local(cart_local.data(), buf_3x3.data(), cart_raw, desc_cart);
        LaConnector::synchronize(desc_cart);
        for (int j = 0; j != 3; ++j)
            for (int i = 0; i != 3; ++i)
            {
                const int r = desc_cart.indx_g2l_r(i), c = desc_cart.indx_g2l_c(j);
                if (r >= 0 && c >= 0) zha[i + 3 * j] = cart_local[r + desc_cart.lld() * c];
            }
        MPI_Allreduce(MPI_IN_PLACE, zha.data(), 9, MPI_DOUBLE_COMPLEX, MPI_SUM, desc.comm());
    }

    const auto &head_mat = head.at(ifreq);
    std::array<Z, 9> l_col{};
    for (int j = 0; j != 3; ++j)
        for (int i = 0; i != 3; ++i) l_col[i + 3 * j] = head_mat(i, j) - zha[i + 3 * j];

    const auto upload_cart = [&](const std::array<Z, 9> &mat) {
        std::vector<Z> cart_local(buf_3x3.count(), Z{});
        const std::size_t cart_raw = static_cast<std::size_t>(desc_cart.lld()) * desc_cart.n_loc();
        for (int j = 0; j != 3; ++j)
            for (int i = 0; i != 3; ++i)
            {
                const int r = desc_cart.indx_g2l_r(i), c = desc_cart.indx_g2l_c(j);
                if (r >= 0 && c >= 0) cart_local[r + desc_cart.lld() * c] = mat[i + 3 * j];
            }
        if (cart_raw > 0 && desc_cart.m_loc() > 0)
            LaConnector::copy_local(buf_3x3.data(), cart_local.data(), cart_raw, desc_cart);
        LaConnector::synchronize(desc_cart);
    };
    const auto upload_3x1 = [&](const std::array<Z, 3> &vec) {
        std::vector<Z> v_local(buf_3x1.count(), Z{});
        const std::size_t v_raw = static_cast<std::size_t>(desc_3x1.lld()) * desc_3x1.n_loc();
        const int c = desc_3x1.indx_g2l_c(0);
        if (c >= 0)
        {
            for (int i = 0; i != 3; ++i)
            {
                const int r = desc_3x1.indx_g2l_r(i);
                if (r >= 0) v_local[r + desc_3x1.lld() * c] = vec[i];
            }
        }
        if (v_raw > 0 && desc_3x1.m_loc() > 0)
            LaConnector::copy_local(buf_3x1.data(), v_local.data(), v_raw, desc_3x1);
        LaConnector::synchronize(desc_3x1);
    };

    // 7. Angular Gamma-cell quadrature and direct ABF-space Wc assembly.
    if (!strict_2d_mode)
    {
        const auto rho = compute_gamma_headwing_rho(
            pbc_, use_2d_dielectric, normalize_gamma_cell_weights, qw_leb, q_gamma, this->vol_gamma);
        Z a0{};
        std::array<Z, 9> k_mat{};
        accumulate_3d_headwing_angular_average(l_col.data(), qx_leb, qy_leb, qz_leb, rho, a0, k_mat);
        upload_cart(k_mat);
        LaConnector::pgemm('N', 'N', n, 3, 3, C_ONE, xr.data(), 1, 1, desc_w,
                           buf_3x3.data(), 1, 1, desc_cart, C_ZERO, w_perp.data(), 1, 1, desc_w);
        LaConnector::pgemm('N', 'C', n, n, 3, C_ONE, w_perp.data(), 1, 1, desc_w,
                           xl.data(), 1, 1, desc_w, C_ONE, chi0_wc_ptr, 1, 1, desc);
        const Z head_coeff = Z(lambda0, 0.0) * (a0 - Z(1.0, 0.0));
        LaConnector::pgemm('N', 'C', n, n, 1, head_coeff, u0_ptr, 1, 1, desc_u0,
                           u0_ptr, 1, 1, desc_u0, C_ONE, chi0_wc_ptr, 1, 1, desc);
    }
    else
    {
        matrix_m<Z> lind_mat(3, 3, MAJOR::COL);
        for (int j = 0; j != 3; ++j)
            for (int i = 0; i != 3; ++i) lind_mat(i, j) = l_col[i + 3 * j];
        this->vol_gamma = rpa_headwing_gamma_cell_volume(pbc_, true);
        const double gamma_area = strict_2d_physical_gamma_cell_area(this->vol_gamma);
        const auto quad = compute_strict_2d_wc_quadrature(
            lind_mat, qx_leb, qy_leb, qw_leb, q_gamma, gamma_area, ifreq, true);
        if (ifreq == 0 && global::mpi_comm_global_h.is_root())
            std::cout << "Strict 2D PW-to-auxiliary Coulomb scale: "
                      << pw_to_auxiliary_scale << std::endl;

        if (mat_raw > 0)
            scale_gamma_local_chunked(Z(quad.numeric_area, 0.0), chi0_wc_ptr, mat_raw, desc);
        upload_cart(quad.body_k);
        LaConnector::pgemm('N', 'N', n, 3, 3, C_ONE, xr.data(), 1, 1, desc_w,
                           buf_3x3.data(), 1, 1, desc_cart, C_ZERO, w_perp.data(), 1, 1, desc_w);
        LaConnector::pgemm('N', 'C', n, n, 3, C_ONE, w_perp.data(), 1, 1, desc_w,
                           xl.data(), 1, 1, desc_w, C_ONE, chi0_wc_ptr, 1, 1, desc);

        upload_3x1(quad.wing_c);
        LaConnector::pgemm('N', 'N', n, 1, 3, C_ONE, xr.data(), 1, 1, desc_w,
                           buf_3x1.data(), 1, 1, desc_3x1, C_ZERO, p_vec.data(), 1, 1, desc_u0);
        const Z s2d(pw_to_auxiliary_scale, 0.0);
        LaConnector::pgemm('N', 'C', n, n, 1, s2d, p_vec.data(), 1, 1, desc_u0,
                           u0_ptr, 1, 1, desc_u0, C_ONE, chi0_wc_ptr, 1, 1, desc);

        std::array<Z, 3> wing_c_conj{{
            std::conj(quad.wing_c[0]), std::conj(quad.wing_c[1]), std::conj(quad.wing_c[2])}};
        upload_3x1(wing_c_conj);
        LaConnector::pgemm('N', 'N', n, 1, 3, C_ONE, xl.data(), 1, 1, desc_w,
                           buf_3x1.data(), 1, 1, desc_3x1, C_ZERO, q_vec.data(), 1, 1, desc_u0);
        LaConnector::pgemm('N', 'C', n, n, 1, s2d, u0_ptr, 1, 1, desc_u0,
                           q_vec.data(), 1, 1, desc_u0, C_ONE, chi0_wc_ptr, 1, 1, desc);

        const Z head_coeff = (pw_to_auxiliary_scale * pw_to_auxiliary_scale) * quad.head_pw;
        LaConnector::pgemm('N', 'C', n, n, 1, head_coeff, u0_ptr, 1, 1, desc_u0,
                           u0_ptr, 1, 1, desc_u0, C_ONE, chi0_wc_ptr, 1, 1, desc);
    }
    LaConnector::synchronize(desc);
    profiler.stop("epsilon_headwing_direct_wc");
}

void diele_func::compute_gamma_headwing_wc_direct_real(
    const int ifreq, const double lambda0,
    const double *u0_ptr, const ArrayDesc &desc_u0,
    const double *v_perp_ptr,
    double *chi0_wc_ptr, double *m_lu_ptr,
    const ArrayDesc &desc, const std::string &direct_solver,
    int *ipiv_work, const bool strict_2d_mode, const bool reuse_body)
{
    using Z = std::complex<double>;
    const int n = desc.m();
    if (!desc.is_initialized() || desc.n() != n || n < 1)
        throw LIBRPA_RUNTIME_ERROR("compute_gamma_headwing_wc_direct_real requires a non-empty square descriptor");
    if (!desc_u0.is_initialized() || desc_u0.m() != n || desc_u0.n() != 1 ||
        desc_u0.mb() != desc.mb() || desc_u0.nb() != desc.nb() ||
        desc_u0.irsrc() != desc.irsrc() || desc_u0.icsrc() != desc.icsrc())
        throw LIBRPA_RUNTIME_ERROR("direct Gamma head/wing Wc u0 descriptor mismatch");
    if (ifreq < 0 || as_size(ifreq) >= head.size() || as_size(ifreq) >= wing_mu.size())
        throw LIBRPA_RUNTIME_ERROR("Gamma head/wing data missing for direct Wc");
    if (strict_2d_mode)
    {
        if (!use_2d_dielectric || n < 2)
            throw std::logic_error("strict 2D Wc requires a non-empty regular Coulomb body");
    }
    const double pw_to_auxiliary_scale = strict_2d_mode ? get_strict_2d_pw_to_auxiliary_scale() : 1.0;

    global::profiler.start("epsilon_headwing_direct_wc");
    const auto desc_w6 = make_matched_gamma_desc(desc, n, 6);
    const auto desc_1x6 = make_matched_gamma_desc(desc, 1, 6);
    const auto desc_6x1 = make_matched_gamma_desc(desc, 6, 1);
    const auto desc_6x6 = make_matched_gamma_desc(desc, 6, 6);
    const auto desc_1x1 = make_matched_gamma_desc(desc, 1, 1);

    DirectGammaScratch<double> w6(desc_w6), xr6(desc_w6), xl6(desc_w6);
    DirectGammaScratch<double> p_vec(desc_u0), q_vec(desc_u0);
    DirectGammaScratch<double> buf_1x6(desc_1x6), buf_6x1(desc_6x1), buf_6x6(desc_6x6), buf_1x1(desc_1x1);

    // 1. Upload wing_mu as n x 6 real [Re(w), Im(w)] and project out dominant mode: w6 <- (I - u0 u0^T) w6.
    {
        std::vector<double> w_host(w6.count(), 0.0);
        const auto &w_mu = wing_mu.at(ifreq);
        for (int j = 0; j < desc_w6.n_loc(); ++j)
        {
            const int gj = desc_w6.indx_l2g_c(j);
            const int col3 = gj < 3 ? gj : gj - 3;
            const bool is_im = gj >= 3;
            for (int i = 0; i < desc_w6.m_loc(); ++i)
            {
                const Z val = w_mu(desc_w6.indx_l2g_r(i), col3);
                w_host[i + desc_w6.lld() * j] = is_im ? val.imag() : val.real();
            }
        }
        const std::size_t w_raw = static_cast<std::size_t>(desc_w6.lld()) * desc_w6.n_loc();
        if (w_raw > 0 && desc_w6.m_loc() > 0)
            LaConnector::copy_local(w6.data(), w_host.data(), w_raw, desc_w6);
        LaConnector::synchronize(desc_w6);
    }
    LaConnector::pgemm('T', 'N', 1, 6, n, 1.0, u0_ptr, 1, 1, desc_u0,
                       w6.data(), 1, 1, desc_w6, 0.0, buf_1x6.data(), 1, 1, desc_1x6);
    LaConnector::pgemm('N', 'N', n, 6, 1, -1.0, u0_ptr, 1, 1, desc_u0,
                       buf_1x6.data(), 1, 1, desc_1x6, 1.0, w6.data(), 1, 1, desc_w6);

    // 2. Right-hand wing source in ABF space: xr6 = V_perp * w6.
    LaConnector::pgemm('N', 'N', n, 6, n, 1.0, v_perp_ptr, 1, 1, desc,
                       w6.data(), 1, 1, desc_w6, 0.0, xr6.data(), 1, 1, desc_w6);

    // 3. Project chi0 in-place: chi0 <- (I - u0 u0^T) chi0 (I - u0 u0^T).
    LaConnector::pgemm('N', 'N', n, 1, n, 1.0, chi0_wc_ptr, 1, 1, desc,
                       u0_ptr, 1, 1, desc_u0, 0.0, p_vec.data(), 1, 1, desc_u0);
    LaConnector::pgemm('T', 'N', n, 1, n, 1.0, chi0_wc_ptr, 1, 1, desc,
                       u0_ptr, 1, 1, desc_u0, 0.0, q_vec.data(), 1, 1, desc_u0);
    LaConnector::pgemm('T', 'N', 1, 1, n, 1.0, u0_ptr, 1, 1, desc_u0,
                       q_vec.data(), 1, 1, desc_u0, 0.0, buf_1x1.data(), 1, 1, desc_1x1);
    LaConnector::pgemm('N', 'N', n, 1, 1, -1.0, u0_ptr, 1, 1, desc_u0,
                       buf_1x1.data(), 1, 1, desc_1x1, 1.0, q_vec.data(), 1, 1, desc_u0);
    LaConnector::pgemm('N', 'T', n, n, 1, -1.0, p_vec.data(), 1, 1, desc_u0,
                       u0_ptr, 1, 1, desc_u0, 1.0, chi0_wc_ptr, 1, 1, desc);
    LaConnector::pgemm('N', 'T', n, n, 1, -1.0, u0_ptr, 1, 1, desc_u0,
                       q_vec.data(), 1, 1, desc_u0, 1.0, chi0_wc_ptr, 1, 1, desc);

    // 4. Form P = V_perp * chi0_proj (in m_lu_ptr), B_perp = P * V_perp (in chi0_wc_ptr),
    //    and M_perp = I - P (in m_lu_ptr) in real FP64.
    LaConnector::pgemm('N', 'N', n, n, n, 1.0, v_perp_ptr, 1, 1, desc,
                       chi0_wc_ptr, 1, 1, desc, 0.0, m_lu_ptr, 1, 1, desc);
    LaConnector::pgemm('N', 'N', n, n, n, 1.0, m_lu_ptr, 1, 1, desc,
                       v_perp_ptr, 1, 1, desc, 0.0, chi0_wc_ptr, 1, 1, desc);
    const std::size_t mat_raw =
        desc.m_loc() == 0 ? 0 : static_cast<std::size_t>(desc.lld()) * desc.n_loc();
    if (mat_raw > 0) scale_gamma_local_chunked(-1.0, m_lu_ptr, mat_raw, desc);
    LaConnector::pdam(1.0, m_lu_ptr, desc);

    // 5. Factor real M_perp ONCE, then solve real body W_body and wings XR6, XL6.
    const std::string lu_solver = (direct_solver == "cholesky_v") ? "bpiv" : direct_solver;
    std::unique_ptr<DirectGammaScratch<int>> local_piv_fallback;
    int *piv = ipiv_work;
    if (piv == nullptr && lu_solver != "nopiv")
    {
        const std::size_t need_piv = static_cast<std::size_t>(desc.m_loc()) + desc.mb();
        local_piv_fallback = std::make_unique<DirectGammaScratch<int>>(desc);
        if (local_piv_fallback->count() >= need_piv)
            piv = local_piv_fallback->data();
        else
            throw LIBRPA_RUNTIME_ERROR("compute_gamma_headwing_wc_direct_real requires caller pivot storage");
    }
    factor_nonhermitian_direct(n, m_lu_ptr, desc, lu_solver, piv);
    solve_factored_nonhermitian_direct('N', n, n, m_lu_ptr, desc, chi0_wc_ptr, desc, lu_solver, piv);
    if (reuse_body)
        gamma_wc_body_wings_real6(chi0_wc_ptr, desc, w6.data(), desc_w6, xr6.data(), xl6.data());
    else
        solve_factored_nonhermitian_direct('N', n, 6, m_lu_ptr, desc, xr6.data(), desc_w6, lu_solver, piv);
    LaConnector::pgemm('T', 'N', 6, 6, n, 1.0, w6.data(), 1, 1, desc_w6,
                       xr6.data(), 1, 1, desc_w6, 0.0, buf_6x6.data(), 1, 1, desc_6x6);
    if (!reuse_body)
    {
        solve_factored_nonhermitian_direct('T', n, 6, m_lu_ptr, desc, w6.data(), desc_w6, lu_solver, piv);
        LaConnector::pgemm('N', 'N', n, 6, n, 1.0, v_perp_ptr, 1, 1, desc,
                           w6.data(), 1, 1, desc_w6, 0.0, xl6.data(), 1, 1, desc_w6);
    }

    // 6. Gather 6x6 W6^T * XR6 to reconstruct exact complex 3x3 w_perp^H * X_R.
    std::array<double, 36> g6{};
    {
        std::vector<double> local6(buf_6x6.count(), 0.0);
        const std::size_t raw6 = static_cast<std::size_t>(desc_6x6.lld()) * desc_6x6.n_loc();
        if (raw6 > 0 && desc_6x6.m_loc() > 0)
            LaConnector::copy_local(local6.data(), buf_6x6.data(), raw6, desc_6x6);
        LaConnector::synchronize(desc_6x6);
        for (int j = 0; j != 6; ++j)
            for (int i = 0; i != 6; ++i)
            {
                const int r = desc_6x6.indx_g2l_r(i), c = desc_6x6.indx_g2l_c(j);
                if (r >= 0 && c >= 0) g6[i + 6 * j] = local6[r + desc_6x6.lld() * c];
            }
        MPI_Allreduce(MPI_IN_PLACE, g6.data(), 36, MPI_DOUBLE, MPI_SUM, desc.comm());
    }
    std::array<Z, 9> zha{};
    for (int j = 0; j != 3; ++j)
        for (int i = 0; i != 3; ++i)
            zha[i + 3 * j] = Z(g6[i + 6 * j] + g6[(i + 3) + 6 * (j + 3)],
                               g6[i + 6 * (j + 3)] - g6[(i + 3) + 6 * j]);

    const auto &head_mat = head.at(ifreq);
    std::array<Z, 9> l_col{};
    for (int j = 0; j != 3; ++j)
        for (int i = 0; i != 3; ++i) l_col[i + 3 * j] = head_mat(i, j) - zha[i + 3 * j];

    const auto upload_k6 = [&](const std::array<Z, 9> &k3) {
        std::array<double, 36> k6{};
        for (int j = 0; j != 3; ++j)
            for (int i = 0; i != 3; ++i)
            {
                const double kr = k3[i + 3 * j].real();
                const double ki = k3[i + 3 * j].imag();
                k6[i + 6 * j] = kr;
                k6[i + 6 * (j + 3)] = ki;
                k6[(i + 3) + 6 * j] = -ki;
                k6[(i + 3) + 6 * (j + 3)] = kr;
            }
        std::vector<double> local6(buf_6x6.count(), 0.0);
        const std::size_t raw6 = static_cast<std::size_t>(desc_6x6.lld()) * desc_6x6.n_loc();
        for (int j = 0; j != 6; ++j)
            for (int i = 0; i != 6; ++i)
            {
                const int r = desc_6x6.indx_g2l_r(i), c = desc_6x6.indx_g2l_c(j);
                if (r >= 0 && c >= 0) local6[r + desc_6x6.lld() * c] = k6[i + 6 * j];
            }
        if (raw6 > 0 && desc_6x6.m_loc() > 0)
            LaConnector::copy_local(buf_6x6.data(), local6.data(), raw6, desc_6x6);
        LaConnector::synchronize(desc_6x6);
    };
    const auto upload_6x1 = [&](const std::array<double, 6> &v6) {
        std::vector<double> v_local(buf_6x1.count(), 0.0);
        const std::size_t v_raw = static_cast<std::size_t>(desc_6x1.lld()) * desc_6x1.n_loc();
        const int c = desc_6x1.indx_g2l_c(0);
        if (c >= 0)
        {
            for (int i = 0; i != 6; ++i)
            {
                const int r = desc_6x1.indx_g2l_r(i);
                if (r >= 0) v_local[r + desc_6x1.lld() * c] = v6[i];
            }
        }
        if (v_raw > 0 && desc_6x1.m_loc() > 0)
            LaConnector::copy_local(buf_6x1.data(), v_local.data(), v_raw, desc_6x1);
        LaConnector::synchronize(desc_6x1);
    };

    // 7. Angular Gamma-cell quadrature and direct real ABF-space Wc assembly.
    if (!strict_2d_mode)
    {
        const auto rho = compute_gamma_headwing_rho(
            pbc_, use_2d_dielectric, normalize_gamma_cell_weights, qw_leb, q_gamma, this->vol_gamma);
        Z a0{};
        std::array<Z, 9> k_mat{};
        accumulate_3d_headwing_angular_average(l_col.data(), qx_leb, qy_leb, qz_leb, rho, a0, k_mat);
        upload_k6(k_mat);
        LaConnector::pgemm('N', 'N', n, 6, 6, 1.0, xr6.data(), 1, 1, desc_w6,
                           buf_6x6.data(), 1, 1, desc_6x6, 0.0, w6.data(), 1, 1, desc_w6);
        LaConnector::pgemm('N', 'T', n, n, 6, 1.0, w6.data(), 1, 1, desc_w6,
                           xl6.data(), 1, 1, desc_w6, 1.0, chi0_wc_ptr, 1, 1, desc);
        const double head_coeff = lambda0 * (a0.real() - 1.0);
        LaConnector::pgemm('N', 'T', n, n, 1, head_coeff, u0_ptr, 1, 1, desc_u0,
                           u0_ptr, 1, 1, desc_u0, 1.0, chi0_wc_ptr, 1, 1, desc);
    }
    else
    {
        matrix_m<Z> lind_mat(3, 3, MAJOR::COL);
        for (int j = 0; j != 3; ++j)
            for (int i = 0; i != 3; ++i) lind_mat(i, j) = l_col[i + 3 * j];
        this->vol_gamma = rpa_headwing_gamma_cell_volume(pbc_, true);
        const double gamma_area = strict_2d_physical_gamma_cell_area(this->vol_gamma);
        const auto quad = compute_strict_2d_wc_quadrature(
            lind_mat, qx_leb, qy_leb, qw_leb, q_gamma, gamma_area, ifreq, true);
        if (ifreq == 0 && global::mpi_comm_global_h.is_root())
            std::cout << "Strict 2D PW-to-auxiliary Coulomb scale: "
                      << pw_to_auxiliary_scale << std::endl;

        if (mat_raw > 0)
            scale_gamma_local_chunked(quad.numeric_area, chi0_wc_ptr, mat_raw, desc);
        upload_k6(quad.body_k);
        LaConnector::pgemm('N', 'N', n, 6, 6, 1.0, xr6.data(), 1, 1, desc_w6,
                           buf_6x6.data(), 1, 1, desc_6x6, 0.0, w6.data(), 1, 1, desc_w6);
        LaConnector::pgemm('N', 'T', n, n, 6, 1.0, w6.data(), 1, 1, desc_w6,
                           xl6.data(), 1, 1, desc_w6, 1.0, chi0_wc_ptr, 1, 1, desc);

        const std::array<double, 6> c_r6{{
            quad.wing_c[0].real(), quad.wing_c[1].real(), quad.wing_c[2].real(),
            -quad.wing_c[0].imag(), -quad.wing_c[1].imag(), -quad.wing_c[2].imag()}};
        upload_6x1(c_r6);
        LaConnector::pgemm('N', 'N', n, 1, 6, 1.0, xr6.data(), 1, 1, desc_w6,
                           buf_6x1.data(), 1, 1, desc_6x1, 0.0, p_vec.data(), 1, 1, desc_u0);
        LaConnector::pgemm('N', 'T', n, n, 1, pw_to_auxiliary_scale, p_vec.data(), 1, 1, desc_u0,
                           u0_ptr, 1, 1, desc_u0, 1.0, chi0_wc_ptr, 1, 1, desc);

        const std::array<double, 6> c_l6{{
            quad.wing_c[0].real(), quad.wing_c[1].real(), quad.wing_c[2].real(),
            quad.wing_c[0].imag(), quad.wing_c[1].imag(), quad.wing_c[2].imag()}};
        upload_6x1(c_l6);
        LaConnector::pgemm('N', 'N', n, 1, 6, 1.0, xl6.data(), 1, 1, desc_w6,
                           buf_6x1.data(), 1, 1, desc_6x1, 0.0, q_vec.data(), 1, 1, desc_u0);
        LaConnector::pgemm('N', 'T', n, n, 1, pw_to_auxiliary_scale, u0_ptr, 1, 1, desc_u0,
                           q_vec.data(), 1, 1, desc_u0, 1.0, chi0_wc_ptr, 1, 1, desc);

        const double head_coeff = (pw_to_auxiliary_scale * pw_to_auxiliary_scale) * quad.head_pw.real();
        LaConnector::pgemm('N', 'T', n, n, 1, head_coeff, u0_ptr, 1, 1, desc_u0,
                           u0_ptr, 1, 1, desc_u0, 1.0, chi0_wc_ptr, 1, 1, desc);
    }
    LaConnector::synchronize(desc);
    global::profiler.stop("epsilon_headwing_direct_wc");
}

std::complex<double> compute_rpa_body_schur(
    Matz& identity_minus_body, const ArrayDesc& body_desc,
    const Matz& wing, const ArrayDesc& wing_desc, const Matz& head, Matz& schur)
{
    struct StageTimer
    {
        StageTimer() { global::profiler.start("rpa_body_schur", LIBRPA_VERBOSE_DEBUG); }
        ~StageTimer() { global::profiler.stop("rpa_body_schur"); }
    } stage_timer;
    if (wing_desc.ictxt() != body_desc.ictxt() ||
        wing_desc.m() != body_desc.m() || wing_desc.n() != 3 || head.nr() != 3 || head.nc() != 3)
        throw std::invalid_argument("RPA Schur requires matching body/three-column wing descriptors and 3x3 head");
    if (body_desc.m() == 0)
    {
        schur = head.copy();
        schur *= -1.;
        for (int i = 0; i < 3; ++i) schur(i, i) += 1.;
        return {0., 0.};
    }
    auto solved_wing = wing.copy();
    std::vector<int> pivots(std::max(1, body_desc.m_loc() + body_desc.mb()));
    int info = 0;
    const auto logdet = compute_pi_det_blacs_2d(
        identity_minus_body, body_desc, pivots.data(), info, &solved_wing, &wing_desc);
    ArrayDesc correction_desc(body_desc.ictxt());
    correction_desc.init(3, 3, wing_desc.nb(), wing_desc.nb(), 0, 0);
    auto correction = init_local_mat<std::complex<double>>(correction_desc, MAJOR::COL);
    // Only W^H A^-1 W is needed. A may be complex and nonsymmetric.
    ScalapackConnector::pgemm_f('C', 'N', 3, 3, body_desc.m(), 1., wing.ptr(), 1, 1,
                                wing_desc.desc, solved_wing.ptr(), 1, 1, wing_desc.desc,
                                0., correction.ptr(), 1, 1, correction_desc.desc);
    schur.resize(3, 3, MAJOR::COL);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            const int row = correction_desc.indx_g2l_r(i), col = correction_desc.indx_g2l_c(j);
            std::complex<double> value = row >= 0 && col >= 0 ? correction(row, col) : 0.;
            MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE_COMPLEX, MPI_SUM, body_desc.comm());
            schur(i, j) = (i == j ? 1. : 0.) - head(i, j) - value;
        }
    return logdet;
}

std::complex<double> diele_func::compute_rpa_trace_log_average(
    matrix_m<std::complex<double>> &response_block, const int ifreq, ArrayDesc &desc_response,
    const RpaHeadwingSettings &settings)
{
    if (ifreq < 0 || static_cast<std::size_t>(ifreq) >= head.size() ||
        static_cast<std::size_t>(ifreq) >= wing.size())
    {
        std::ostringstream oss;
        oss << "RPA chi0*v head/wing data unavailable for trace-log average for ifreq=" << ifreq
            << " (head_size=" << head.size() << ", wing_size=" << wing.size() << ")";
        throw std::runtime_error(oss.str());
    }
    if (desc_response.m() < 2 || desc_response.n() < 2)
    {
        throw std::logic_error("RPA head/wing trace-log average needs at least one body channel");
    }
    if (static_cast<std::size_t>(desc_response.m()) != n_nonsingular ||
        static_cast<std::size_t>(desc_response.n()) != n_nonsingular)
    {
        std::ostringstream oss;
        oss << "RPA head/wing trace-log subspace mismatch: response=" << desc_response.m() << "x"
            << desc_response.n() << ", headwing n_nonsingular=" << n_nonsingular;
        throw std::logic_error(oss.str());
    }

    const int body_start = rpa_headwing_regular_body_start_channel(settings);
    if (body_start == 0)
    {
        throw std::logic_error(
            "rpa_headwing_body_start=-1 is supported only by the Sternheimer RPA path");
    }
    const int wing_row_offset = body_start - 1;
    if (desc_response.m() <= body_start || wing_row_offset >= wing.at(ifreq).nr())
    {
        std::ostringstream oss;
        oss << "RPA head/wing regular-body split is inconsistent: response_size="
            << desc_response.m() << ", body_start=" << body_start
            << ", wing_rows=" << wing.at(ifreq).nr();
        throw std::logic_error(oss.str());
    }

    ArrayDesc desc_body(blacs_h.ictxt);
    desc_body.init_square_blk(desc_response.m() - body_start, desc_response.n() - body_start, 0, 0);
    desc_body.set_linear_algorithm(desc_response.use_ddla_linear() ? "ddla" : "scalapack");
#ifdef LIBRPA_USE_DDLA
    desc_body.set_ddla_handle(desc_response.ddla_handle());
#endif
    auto body = init_local_mat<std::complex<double>>(desc_body, MAJOR::COL);
    ScalapackConnector::pgemr2d_f(desc_response.m() - body_start, desc_response.n() - body_start,
                                  response_block.ptr(), body_start + 1, body_start + 1,
                                  desc_response.desc, body.ptr(), 1, 1, desc_body.desc,
                                  blacs_h.ictxt);

    std::complex<double> trace_body_loc = 0.0;
    for (int i = 0; i != desc_body.m(); ++i)
    {
        const int ilo = desc_body.indx_g2l_r(i);
        const int jlo = desc_body.indx_g2l_c(i);
        if (ilo >= 0 && jlo >= 0) trace_body_loc += body(ilo, jlo);
    }
    std::complex<double> trace_body = 0.0;
    MPI_Allreduce(&trace_body_loc, &trace_body, 1, MPI_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);

    const int n_body = desc_body.m();
    body *= -1.0;
    for (int i = 0; i < n_body; ++i)
    {
        const int row = desc_body.indx_g2l_r(i), col = desc_body.indx_g2l_c(i);
        if (row >= 0 && col >= 0) body(row, col) += 1.;
    }
    const auto source_wing = get_rpa_chi0v_wing(ifreq);
    const auto source_desc = make_rpa_chi0v_wing_desc(
        desc_body, wing_row_offset, source_wing.nr(), source_wing.nc());
    ArrayDesc rhs_desc(blacs_h.ictxt);
    rhs_desc.init(n_body, 3, desc_body.mb(), 1, 0, 0);
    rhs_desc.set_linear_algorithm(desc_body.use_ddla_linear() ? "ddla" : "scalapack");
#ifdef LIBRPA_USE_DDLA
    rhs_desc.set_ddla_handle(desc_body.ddla_handle());
#endif
    auto original_wing = init_local_mat<std::complex<double>>(rhs_desc, MAJOR::COL);
    ScalapackConnector::pgemr2d_f(n_body, 3, source_wing.ptr(), wing_row_offset + 1, 1,
                                  source_desc.desc, original_wing.ptr(), 1, 1,
                                  rhs_desc.desc, blacs_h.ictxt);
    const auto chi0v_head = get_rpa_chi0v_head(ifreq);
    const auto logdet_body = compute_rpa_body_schur(body, desc_body, original_wing, rhs_desc,
                                                  chi0v_head, this->Lind);

    this->vol_gamma = rpa_headwing_gamma_cell_volume(pbc_, settings.use_2d_dielectric);

    const bool strict_2d_average = use_strict_2d_rpa_trace_log_average(settings);
    std::vector<double> weights;
    if (!strict_2d_average)
    {
        weights.resize(qw_leb.size());
        for (std::size_t ileb = 0; ileb != qw_leb.size(); ++ileb)
        {
            weights[ileb] = qw_leb[ileb] * std::pow(q_gamma[ileb], 3) / (3.0 * vol_gamma);
        }
    }

    double weight_sum = 0.0;
    std::complex<double> averaged_body = 0.0;
    std::complex<double> averaged_head = 0.0;
    std::complex<double> averaged_schur_log = 0.0;
    std::complex<double> result;
    if (strict_2d_average)
    {
        std::vector<double> qmax_physical(q_gamma.size());
        std::transform(q_gamma.begin(), q_gamma.end(), qmax_physical.begin(),
                       strict_2d_physical_q);
        result = compute_strict_2d_rpa_chi0v_trace_log_average(
            get_rpa_chi0v_head(ifreq), Lind, trace_body, logdet_body, qx_leb, qy_leb, qw_leb,
            qmax_physical, strict_2d_physical_gamma_cell_area(vol_gamma), &weight_sum,
            &averaged_body, &averaged_head, &averaged_schur_log);
    }
    else
    {
        result = compute_rpa_chi0v_headwing_trace_log_average(
            get_rpa_chi0v_head(ifreq), Lind, trace_body, logdet_body, qx_leb, qy_leb, qz_leb,
            weights, &weight_sum, &averaged_body, &averaged_head, &averaged_schur_log);
    }

    if (debug && comm_h.is_root())
    {
        global::lib_printf(
            "RPA HW avg dimension=%s ifreq=%d trace_body=(%.12e,%.12e) "
            "logdet_body=(%.12e,%.12e) "
            "weight_sum=%.12e averaged_body=(%.12e,%.12e) "
            "averaged_head=(%.12e,%.12e) averaged_schur_log=(%.12e,%.12e) "
            "total=(%.12e,%.12e)\n",
            strict_2d_average ? "strict2d" : "3d", ifreq, trace_body.real(), trace_body.imag(),
            logdet_body.real(), logdet_body.imag(), weight_sum, averaged_body.real(),
            averaged_body.imag(), averaged_head.real(), averaged_head.imag(),
            averaged_schur_log.real(), averaged_schur_log.imag(), result.real(), result.imag());
    }

    this->Lind.clear();
    this->body_inv.clear();
    return result;
}

void diele_func::rewrite_rpa_response(matrix_m<std::complex<double>> &eps_minus_identity_block,
                                      const int ifreq, ArrayDesc &desc_nabf_nabf_opt)
{
    if (ifreq < 0 || static_cast<std::size_t>(ifreq) >= head.size() ||
        static_cast<std::size_t>(ifreq) >= wing.size())
    {
        std::ostringstream oss;
        oss << "RPA chi0*v head/wing data unavailable for response replacement for ifreq=" << ifreq
            << " (head_size=" << head.size() << ", wing_size=" << wing.size() << ")";
        throw std::runtime_error(oss.str());
    }

    replace_rpa_response_headwing(eps_minus_identity_block, get_rpa_chi0v_head(ifreq),
                                  get_rpa_chi0v_wing(ifreq), desc_nabf_nabf_opt);
}

}  // namespace librpa_int
