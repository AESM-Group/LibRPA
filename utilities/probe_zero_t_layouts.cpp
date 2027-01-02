// Standalone numerical probe for paired base/head and cross-layout evidence.
// Uses only APIs present in both bc686bbe (base) and the PR head, so the same
// source can be linked against either revision's librpa.a. It is deliberately
// not part of the CMake targets: it verifies the zero-temperature density and
// Green-function values across MPI layouts without adding a test fixture that
// would depend on two revisions of the library.
//
// Reproduce (from the repository root, with GCC 15 + Open MPI + OpenMP;
// <WT> is a worktree of the revision and <BD> its configured build tree):
//   /opt/homebrew/bin/g++-15 -std=gnu++17 -fopenmp -O3 \
//     -DLIBRPA_LIBRI_HAS_FINE_GRAINED_LOCK -DLIBRPA_LIBRI_HAS_HARTREE \
//     -DLIBRPA_MPI_THREAD_LEVEL=MPI_THREAD_FUNNELED -DLIBRPA_USE_LIBRI \
//     -DLIBRPA_USE_MPI -DLIBRPA_VERBOSE -I<WT> -I<WT>/include \
//     -I/opt/homebrew/Cellar/open-mpi/5.0.9/include \
//     -I<WT>/thirdparty/src/cereal-30f13370b11d/include \
//     -I<WT>/thirdparty/src/LibComm-7974339ca1c8/include \
//     -I<WT>/thirdparty/src/LibRI-a92734eb01f9/include \
//     utilities/probe_zero_t_layouts.cpp -o /tmp/probe_<TAG> \
//     <BD>/src/librpa.a <BD>/thirdparty/greenx-build/lib/libLibGXMiniMax.a \
//     <BD>/thirdparty/greenx-build/lib/libGXCommon.a \
//     -framework Accelerate -lm -ldl /opt/homebrew/lib/libscalapack.dylib \
//     /opt/homebrew/Cellar/gcc/15.2.0/lib/gcc/current/libgomp.dylib \
//     /opt/homebrew/Cellar/open-mpi/5.0.9/lib/libmpi.dylib -lgfortran -lquadmath
//   OMP_NUM_THREADS=1 /opt/homebrew/bin/mpirun -np 1 /tmp/probe_<TAG> 1
//   OMP_NUM_THREADS=1 /opt/homebrew/bin/mpirun -np 4 /tmp/probe_<TAG> 1
//   OMP_NUM_THREADS=1 /opt/homebrew/bin/mpirun -np 4 /tmp/probe_<TAG> 2
#include <mpi.h>

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

#include "src/core/meanfield_mpi.h"
#include "src/io/global_io.h"
#include "src/mpi/global_mpi.h"
#include "src/utils/constants.h"

using namespace std;
using namespace librpa_int;
using namespace librpa_int::global;

static SymmetryContext three_point_tr_context()
{
    SymmetryContext ctx;
    ctx.set_available();
    ctx.atom_to_type = {{0, 0}, {1, 0}};
    ctx.input_coord_frac = {{0, {0.0, 0.0, 0.0}}, {1, {0.5, 0.0, 0.0}}};
    SymmetryOperation op;
    op.rotation.Identity();
    op.translation = {0.0, 0.0, 0.0};
    ctx.rspace_operations.push_back(op);
    ctx.rsh_rotations.emplace_back();
    ctx.rsh_rotations.back()[0] = ComplexMatrix(1, 1);
    ctx.rsh_rotations.back()[0](0, 0) = {1.0, 0.0};
    const auto rotation = [](const atom_t atom) {
        SymmetryKAtomRotation r;
        r.atom_from = atom;
        r.atom_to = atom;
        r.atom_type = 0;
        r.lmax = 0;
        r.bloch_rsh_rotations[0] = ComplexMatrix(1, 1);
        r.bloch_rsh_rotations[0](0, 0) = {1.0, 0.0};
        return r;
    };
    const auto member = [&](const Vector3_Order<double> &k, const bool tr) {
        SymmetryKStarMember m;
        m.spatial_isym = 0;
        m.k_bz = k;
        m.time_reversal = tr;
        m.atom_rotations = {rotation(0), rotation(1)};
        return m;
    };
    SymmetryKStar gamma;
    gamma.star_index = 0;
    gamma.k_ibz = {0.0, 0.0, 0.0};
    gamma.members.push_back(member({0.0, 0.0, 0.0}, false));
    SymmetryKStar pair;
    pair.star_index = 1;
    pair.k_ibz = {1.0 / 3.0, 0.0, 0.0};
    pair.members.push_back(member({1.0 / 3.0, 0.0, 0.0}, false));
    pair.members.push_back(member({2.0 / 3.0, 0.0, 0.0}, true));
    ctx.kstars = {gamma, pair};
    return ctx;
}

static MeanField full_bz_meanfield()
{
    MeanField mf(1, 3, 1, 2);
    mf.get_efermi() = 0.0;
    const double s = 1.0 / std::sqrt(2.0);
    for (int ik = 0; ik != 3; ++ik)
    {
        mf.get_eigenvals()[0](ik, 0) = -1.0;
        mf.get_weight()[0](ik, 0) = 2.0 / 3.0;
        auto &wfc = mf.get_eigenvectors()[0][0][ik];
        wfc.create(1, 2);
        wfc(0, 0) = ik == 0 ? cplxdb{1.0, 0.0} : cplxdb{s, 0.0};
        wfc(0, 1) = ik == 1 ? cplxdb{0.0, s}
                  : ik == 2 ? cplxdb{0.0, -s}
                            : cplxdb{0.0, 0.0};
    }
    return mf;
}

static MeanField reduced_meanfield(const KPointBlacsParallelContext &context)
{
    MeanField mf(1, 2, 1, 2);
    mf.get_efermi() = 0.0;
    const double s = 1.0 / std::sqrt(2.0);
    for (int ik = 0; ik != 2; ++ik)
    {
        mf.get_eigenvals()[0](ik, 0) = -1.0;
        mf.get_weight()[0](ik, 0) = ik == 0 ? 2.0 / 3.0 : 4.0 / 3.0;
        if (context.kpoint_blacs_root_global_rank(ik) != myid_global) continue;
        auto &wfc = mf.get_eigenvectors()[0][0][ik];
        wfc.create(1, 2);
        wfc(0, 0) = ik == 0 ? cplxdb{1.0, 0.0} : cplxdb{s, 0.0};
        wfc(0, 1) = ik == 0 ? cplxdb{0.0, 0.0} : cplxdb{0.0, s};
    }
    return mf;
}

int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    init_global_mpi(MPI_COMM_WORLD);
    init_global_io();
    {
    const int n_groups = argc > 1 ? std::atoi(argv[1]) : 1;

    const auto ctx = three_point_tr_context();
    const std::vector<Vector3_Order<double>> kfrac_full{
        {0.0, 0.0, 0.0}, {1.0 / 3.0, 0.0, 0.0}, {2.0 / 3.0, 0.0, 0.0}};
    const std::vector<Vector3_Order<double>> kfrac_ibz{
        {0.0, 0.0, 0.0}, {1.0 / 3.0, 0.0, 0.0}};
    const std::vector<Vector3_Order<int>> Rs_all{{-1, 0, 0}, {0, 0, 0}, {1, 0, 0}};
    const std::vector<double> taus{-0.25};
    AtomicBasis basis(std::vector<size_t>{1, 1});
    basis.set_l_shells({{0}, {0}});
    PeriodicBoundaryData pbc;

    KPointBlacsProcessShape shape(n_groups, size_global / n_groups, false);
    KPointBlacsParallelContext context(shape, mpi_comm_global_h.comm, 2);
    const std::vector<Vector3_Order<int>> Rs =
        n_groups > 1
            ? (context.comm_kpoint_h.myid == 0
                   ? std::vector<Vector3_Order<int>>{{-1, 0, 0}, {0, 0, 0}}
                   : std::vector<Vector3_Order<int>>{{1, 0, 0}})
            : Rs_all;
    const auto desc_wfc = context.create_array_desc(2, 1, 2, 1);
    // Automatic blocking keeps the consecutive-column assertion satisfied
    // even when librpa.a itself was built with assertions enabled.
    const auto desc_dm = context.create_array_desc(2, 2);
    const auto mf = reduced_meanfield(context);
    const auto mf_full = full_bz_meanfield();

    const auto reference = [&](const Vector3_Order<int> &R, const bool green) {
        ComplexMatrix sum(2, 2);
        for (int ik = 0; ik != 3; ++ik)
        {
            const double angle = -(kfrac_full[static_cast<std::size_t>(ik)] * R) * TWO_PI;
            const cplxdb phase{std::cos(angle), std::sin(angle)};
            const auto block = green
                ? mf_full.get_gf_cplx_imagtime(0, 0, 0, ik, taus.front())
                : mf_full.get_dmat_cplx(0, 0, 0, ik);
            for (int i = 0; i != 2; ++i)
                for (int j = 0; j != 2; ++j)
                    sum(i, j) += phase * block(i, j);
        }
        return sum;
    };

    const auto actual_dmat = get_symmetry_restored_dmat_cplx_Rs_kblacs_para(
        0, 0, 0, mf, kfrac_ibz, Rs, context, desc_wfc, desc_dm, ctx, pbc, basis);
    const auto actual_gf = get_symmetry_restored_gf_cplx_imagtimes_Rs_kblacs_para(
        0, 0, 0, mf, kfrac_ibz, taus, Rs, context, desc_wfc, desc_dm, ctx, pbc, basis);

    double max_diff = 0.0;
    for (const auto &R : Rs)
    {
        const auto &dmat = actual_dmat.at(R);
        const auto &gf = actual_gf.at(taus.front()).at(R);
        const auto expected_dmat = reference(R, false);
        const auto expected_gf = reference(R, true);
        for (int jloc = 0; jloc != desc_dm.n_loc(); ++jloc)
        {
            const int jglob = desc_dm.indx_l2g_c(jloc);
            for (int iloc = 0; iloc != desc_dm.m_loc(); ++iloc)
            {
                const int iglob = desc_dm.indx_l2g_r(iloc);
                max_diff = std::max(max_diff, static_cast<double>(std::abs(
                    dmat(iloc, jloc) - expected_dmat(iglob, jglob))));
                max_diff = std::max(max_diff, static_cast<double>(std::abs(
                    gf(iloc, jloc) - expected_gf(iglob, jglob))));
            }
        }
    }
    double global_max = 0.0;
    MPI_Allreduce(&max_diff, &global_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const auto d_ref = reference(Rs_all.back(), false);
    const auto g_ref = reference(Rs_all.back(), true);
    lib_printf_root("PROBE n_groups=%d size=%d max|head - independent Fourier|=%.17g"
                    " D01(+1)=%.17g G01(+1,-0.25)=%.17g\n",
                    n_groups, size_global, global_max,
                    d_ref(0, 1).real(), g_ref(0, 1).real());
    }
    finalize_global_io();
    finalize_global_mpi();
    MPI_Finalize();
    return 0;
}
