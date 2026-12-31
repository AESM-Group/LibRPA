#include <array>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "../core/chi0.h"
#include "../core/gw.h"
#include "../io/global_io.h"
#include "../io/output_matrix.h"
#include "../mpi/collective_stage.h"
#include "../utils/constants.h"
#include "fft_test_log.h"
#include "mpi_test_config.h"

using namespace librpa_int;
namespace fs = std::filesystem;

namespace
{
#ifdef LIBRPA_VERBOSE
void check_order(const std::string &trace, int n_tau)
{
    // Exports may unfold Wc before the cosine transform. Only count events after it.
    const auto start = trace.find("Timer stop:  g0w0_build_spacetime_wt_ft_wc.");
    assert(start != std::string::npos);
    std::istringstream lines(trace.substr(start));
    std::string line;
    std::vector<std::string> events, expected;
    while (std::getline(lines, line))
    {
        if (line.find("Timer start: unfold_Wc_abfs.") != std::string::npos)
            events.emplace_back("unfold");
        if (line.find("Timer start: g0w0_build_spacetime_3.") != std::string::npos)
            events.emplace_back("setup");
        if (line.find("Timer start: g0w0_build_spacetime_5.") != std::string::npos)
            events.emplace_back("contract");
        if (line.find("Timer start: g0w0_build_spacetime_free_Ws.") != std::string::npos)
            events.emplace_back("release");
        if (line.find("LibRI Wc active") == 0) events.push_back(line);
    }
    for (int it = 0; it < n_tau; ++it)
    {
        expected.emplace_back("unfold");
        expected.emplace_back("setup");
        expected.emplace_back("LibRI Wc active (real, complex): 0 1");
        expected.insert(expected.end(), 2 * 4, "contract"); // +/-tau for all four spinor channels
        expected.emplace_back("release");
        expected.emplace_back("LibRI Wc active (real, complex): 0 0");
    }
    assert(events == expected);
}
#endif

// Check the contraction downstream of set_Ws. Each on-site C is 1/2. The four
// LibRI terms then give Sigma_ij(+/-tau) = -G_ij(+/-tau) W_ij(tau).
void check_sigma(const std::string &dir, const PeriodicBoundaryData &pbc, const MeanField &mf,
                 const TFGrids &grids, const MpiCommHandler &comm)
{
    const Vector3_Order<int> r{-1, 0, 0};
    for (int it = 0; it < grids.get_n_grids(); ++it)
    {
        const double tau = grids.get_time_nodes()[it];
        const auto gf = mf.get_gf_cplx_imagtimes_Rs(0, 0, 0, pbc.kfrac_list, {tau, -tau}, {r});
        std::ostringstream name;
        name << dir << "/SigcRT_ispin_00000_spinor_0_0_itau_" << std::setfill('0')
             << std::setw(5) << it << "_myid_" << std::setw(5) << comm.myid << ".dat";
        std::ifstream file(name.str(), std::ios::binary);
        std::size_t count = 0;
        file.read(reinterpret_cast<char *>(&count), sizeof(count));
        cplxdb sigma[4] = {};
        for (std::size_t n = 0; n < count; ++n)
        {
            std::size_t dims[5];
            cplxdb even, odd;
            file.read(reinterpret_cast<char *>(dims), sizeof(dims));
            file.read(reinterpret_cast<char *>(&even), sizeof(even));
            file.read(reinterpret_cast<char *>(&odd), sizeof(odd));
            assert(file && dims[3] == 1 && dims[4] == 1);
            const auto i = dims[1], j = dims[2];
            if (i == j || !(pbc.Rlist.at(dims[0]) == r)) continue;
            assert(i < 2 && j < 2);
            sigma[2 * i] += even + odd;
            sigma[2 * i + 1] += even - odd;
        }
        assert(file);
        // Each rank can contribute only part of a given (i,j,r) contraction.
        MPI_Allreduce(MPI_IN_PLACE, sigma, 4, MPI_DOUBLE_COMPLEX, MPI_SUM, comm.comm);
        for (int i = 0; i < 2; ++i)
        {
            // q = (1/4, 3/4) gives phases (i,-i). W01 = -1 and W10 = +1
            // on the first slice. Wrapping +1 onto -1 loses the phase.
            const double w = (i == 0 ? -1. : 1.) * (it + 1);
            const auto plus = gf.at(tau).at(r)(i, 1 - i);
            const auto minus = gf.at(-tau).at(r)(i, 1 - i);
            assert(std::abs(plus) > 1e-6 && std::abs(minus) > 1e-6);
            assert(std::abs(sigma[2 * i] + plus * w) < 1e-12);
            assert(std::abs(sigma[2 * i + 1] + minus * w) < 1e-12);
        }
    }
}

void test_shrink(bool reduced)
{
    const auto &comm = global::mpi_comm_global_h;
    BlacsCtxtHandler blacs(comm.comm);
    blacs.init();
    blacs.set_square_grid();
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1, 0, 0, 0, 1, 0, 0, 0, 1});
    // Synthetic packing check: we supply Wc directly at q = 1/4 and 3/4.
    // Physical transfers k-k' for these two SCF points would be 0 and 1/2.
    pbc.set_irreducible_kgrids_kvec(2, 1, 1, {PI / 2, 0, 0, 3 * PI / 2, 0, 0},
                                    {{{0.25, 0, 0}}, {{0.75, 0, 0}}});
    if (reduced) pbc.set_kq_mapping({0, 0}); // restore the conjugate partner by time reversal
    AtomicBasis basis(std::vector<std::size_t>{1, 1});
    AtomicBasis expanded(std::vector<std::size_t>{2, 2});
    MeanField mf(1, 2, 2, 2, 2);
    mf.get_efermi() = 0.;
    for (int k = 0; k < 2; ++k)
    {
        mf.get_eigenvals()[0](k, 0) = -0.5;
        mf.get_eigenvals()[0](k, 1) = 0.7;
        mf.get_weight()[0](k, 0) = 0.5;
        mf.get_weight()[0](k, 1) = 0.;
        for (int s = 0; s < 2; ++s)
        {
            auto &c = mf.get_eigenvectors()[0][s][k];
            c.create(2, 2);
            c(0, 0) = c(1, 0) = 0.5;
            c(0, 1) = k == 0 ? 0.5 : -0.5;
            c(1, 1) = -c(0, 1);
        }
    }
    Cs_LRI cs;
    cs.use_libri = true;
    if (comm.is_root())
        for (int i = 0; i < 2; ++i)
        {
            RI::Tensor<double> c({2, 1, 1});
            c(0, 0, 0) = 0.5;
            c(1, 0, 0) = 0.;
            cs.data_libri[i][{i, {0, 0, 0}}] = c;
        }

    TFGrids grids(2);
    grids.generate_evenspaced_tf(0.5, 0.5, 0.5, 0.5);
    std::map<double, ap_n_map<std::map<Vector3_Order<double>, Matz>>> pairs;
    std::map<Vector3_Order<double>, ComplexMatrix> unfold;
    const auto local = dispatch_upper_triangular_tasks(2, blacs.myid, blacs.nprows, blacs.npcols,
                                                       blacs.myprow, blacs.mypcol);
    bool owns_off_diagonal = false;
    for (const auto &q : pbc.klist_coul)
    {
        auto &u = unfold[q];
        u.create(2, 4);
        u.zero_out();
        u(0, 0) = u(1, 2) = 1.;
        for (const auto &[i, j] : local)
            for (int f = 0; f < 2; ++f)
            {
                auto &tile = pairs[grids.get_freq_nodes()[f]][i][j][q] = Matz(1, 1, MAJOR::ROW);
                // The two-point test cosine transform is twice the identity.
                if (i != j)
                {
                    owns_off_diagonal = true;
                    tile(0, 0) = cplxdb(0., (q.x < 0.5 ? 0.5 : -0.5) * (f + 1));
                }
            }
    }
    int empty = pairs.empty();
    MPI_Allreduce(MPI_IN_PLACE, &empty, 1, MPI_INT, MPI_SUM, comm.comm);
    assert(empty > 0);

    KPointBlacsParallelContext ctx(KPointBlacsProcessShape{1, comm.nprocs}, comm.comm, 2);
    auto desc = ctx.create_array_desc(2, 2, 1, 1);
    SymmetryContext symmetry;
    G0W0 gw(mf, basis, pbc, symmetry, grids, ctx, ctx, desc, desc, false, false);
    gw.output_sigc_mat_rt = true;
    gw.output_dir = "test_gw_shrink_" + std::to_string(make_rspace_run_id(comm.comm));
    collective_all_stage(comm, "Create shrink test directory", [&] {
        if (comm.is_root() && !fs::create_directory(gw.output_dir))
            throw std::runtime_error("Cannot reserve shrink test directory");
    });
    std::map<double, std::map<Vector3_Order<double>, Matz>> dense;
    FFTTestLog log;
    global::set_output_level(LIBRPA_VERBOSE_DEBUG);
    gw.build_spacetime(LIBRPA_ROUTING_LIBRI, expanded, cs, dense, desc, &pairs, &unfold,
                       &basis, &expanded, &blacs, &desc);
#ifdef LIBRPA_VERBOSE
    check_order(log.str(), grids.get_n_grids());
#endif
    collective_all_stage(comm, "Check shrink Wc storage", [&] {
        if (!owns_off_diagonal) return;
        log.require(reduced ? "Wc R block alive before unfold: 1" : "Wc R block alive before unfold: 0");
        log.require(reduced ? "Wc R block reused: 1" : "Wc R block reused: 0");
    });
    check_sigma(gw.output_dir, pbc, mf, grids, comm);
    comm.barrier();
    collective_all_stage(comm, "Remove shrink test directory", [&] {
        if (comm.is_root()) fs::remove_all(gw.output_dir);
    });
}

void test_shrink_sheared_mesh_unfold()
{
    const auto &comm = global::mpi_comm_global_h;
    BlacsCtxtHandler blacs(comm.comm);
    blacs.init();
    blacs.set_square_grid();

    // Sheared 5x1x1 mesh where Cartesian x keys 0, 1, 2 differ by integers.
    PeriodicBoundaryData pbc;
    pbc.set_latvec({0.4, 5.0, 0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 5.0});
    const double k = TWO_PI / 5.0 / 0.4;
    pbc.set_kgrids_kvec(
        5, 1, 1,
        {0.0, 0.0, 0.0, k, 0.0, 0.0, 2.0 * k, 0.0, 0.0, 3.0 * k, 0.0, 0.0, 4.0 * k, 0.0, 0.0},
        {0.2, 0.2, 0.2, 0.2, 0.2});
    pbc.set_kq_mapping({0, 1, 2, 3, 4}, {});

    AtomicBasis basis(std::vector<std::size_t>{1});
    AtomicBasis expanded(std::vector<std::size_t>{2});
    MeanField mf(1, 5, 1, 1, 1);
    TFGrids grids(1);
    grids.generate_evenspaced_tf(0.5, 0.5, 0.5, 0.5);
    KPointBlacsParallelContext ctx(KPointBlacsProcessShape{1, comm.nprocs}, comm.comm, 5);
    auto desc = ctx.create_array_desc(1, 1, 1, 1);
    SymmetryContext symmetry;
    Chi0 chi0(mf, basis, basis, pbc, symmetry, grids, ctx, desc, false, false);

    std::map<Vector3_Order<double>, ComplexMatrix> sinvS;
    atom_mapping<std::map<Vector3_Order<double>, Matz>>::pair_t_old Wc_q;
    // q = 2/5 and 3/5 (Cartesian x = 1.0 and 1.5) represent transfers screened to zero.
    const std::array<double, 5> wc_vals = {1.8, 1.25, 0.0, 0.0, 0.75};
    const auto local = dispatch_upper_triangular_tasks(1, blacs.myid, blacs.nprows, blacs.npcols,
                                                       blacs.myprow, blacs.mypcol);
    for (std::size_t iq = 0; iq < pbc.klist_coul.size(); ++iq)
    {
        const auto &q = pbc.klist_coul[iq];
        auto &u = sinvS[q];
        u.create(1, 2);
        u(0, 0) = 1.0;
        u(0, 1) = 0.25 * static_cast<double>(iq + 1);
        if (!local.empty())
        {
            auto &tile = Wc_q[0][0][q] = Matz(1, 1, MAJOR::ROW);
            tile(0, 0) = cplxdb(wc_vals[iq], 0.0);
        }
    }

    chi0.unfold_abfs_Wc_q(sinvS, Wc_q, pbc.klist_coul, expanded, blacs);
    if (!local.empty())
    {
        for (std::size_t iq = 0; iq < pbc.klist_coul.size(); ++iq)
        {
            const auto &q = pbc.klist_coul[iq];
            const auto &tile = Wc_q.at(0).at(0).at(q);
            assert(tile.nr() == 2 && tile.nc() == 2);
            const auto &u = sinvS.at(q);
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 2; ++c)
                {
                    const cplxdb expected = std::conj(u(0, r)) * wc_vals[iq] * u(0, c);
                    assert(std::abs(tile(r, c) - expected) < 1e-12);
                }
        }
    }

    // Wrong compressed dimensions must fail collectively rather than writing out of bounds.
    atom_mapping<std::map<Vector3_Order<double>, Matz>>::pair_t_old bad_Wc_q;
    if (!local.empty()) bad_Wc_q[0][0][pbc.klist_coul[0]] = Matz(2, 2, MAJOR::ROW);
    int threw = 0;
    try
    {
        chi0.unfold_abfs_Wc_q(sinvS, bad_Wc_q, pbc.klist_coul, expanded, blacs);
    }
    catch (const std::runtime_error &)
    {
        threw = 1;
    }
    int threw_all = 0;
    comm.allreduce(&threw, &threw_all, 1, MPI_SUM);
    assert(threw_all == comm.nprocs);
}
}

int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, LIBRPA_MPI_THREAD_LEVEL, &provided);
    global::init_global_mpi(MPI_COMM_WORLD);
    global::init_global_io(false, "stdout", false);
    test_shrink(false);
    test_shrink(true);
    test_shrink_sheared_mesh_unfold();
    global::finalize_global_io();
    global::finalize_global_mpi();
    MPI_Finalize();
}
