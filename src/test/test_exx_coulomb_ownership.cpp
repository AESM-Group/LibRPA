#include <algorithm>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>

#include "../core/coulmat.h"
#include "../core/exx.h"
#include "../io/global_io.h"
#include "../io/output_matrix.h"
#include "../mpi/global_mpi.h"
#include "../utils/constants.h"
#include "fft_projection_test.h"

using namespace librpa_int;

// The (isp = 0, bra, ket) channel of an EXX block container, or nullptr on a rank without it.
template <typename Map>
static const typename Map::mapped_type::mapped_type::mapped_type* find_channel(
    const Map& blocks, const int bra, const int ket)
{
    const auto isp = blocks.find(0);
    if (isp == blocks.end()) return nullptr;
    const auto b = isp->second.find(bra);
    if (b == isp->second.end()) return nullptr;
    const auto k = b->second.find(ket);
    return k == b->second.end() ? nullptr : &k->second;
}

static double exchange(const bool qstar, const bool clear_sector, const bool inversion = false,
                       const int n_spinor = 1)
{
    const auto& comm = global::mpi_comm_global_h;
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1, 0, 0, 0, 1, 0, 0, 0, 1});
    pbc.set_irreducible_kgrids_kvec(3, 1, 1, {0, 0, 0, TWO_PI / 3, 0, 0},
                                    {{{0, 0, 0}}, {{1.0 / 3, 0, 0}, {-1.0 / 3, 0, 0}}});
    AtomicBasis basis(std::vector<std::size_t>{1});
    basis.set_l_shells({{0}});
    SymmetryContext ctx;
    ctx.set_crystal_structure(pbc.latvec, pbc.G, {{0, 0}}, {{0, {0, 0, 0}}});
    ctx.set_rspace_operations({SpaceGroupSymOp::IDENTITY});
    if (inversion)
    {
        SymmetryOperation inv;
        inv.rotation = Matrix3(-1, 0, 0, 0, -1, 0, 0, 0, -1);
        ctx.set_rspace_operations({SpaceGroupSymOp::IDENTITY, inv});
    }
    ctx.build_periodic_mappings(pbc, pbc.Rlist);
    ctx.build_rsh_rotations(
        {-1, 0, LIBRPA_ANGULAR_ORDER_ABS_PM, LIBRPA_RSH_COEFF_M_1, LIBRPA_RSH_COEFF_1_M}, 0);
    ctx.build_kstar_member_rotations(0);
    ctx.set_available();
    if (!inversion && ctx.count_irreducible_blocks() != pbc.Rlist.size())
        throw std::runtime_error("Identity fixture must not reduce real-space sectors");
    if (inversion && ctx.count_irreducible_blocks() >= pbc.Rlist.size())
        throw std::runtime_error("Inversion fixture must reduce real-space sectors");
    if (clear_sector)
    {
        ctx.irreducible_sector.clear();
        ctx.rspace_sector_stars.clear();
    }

    MeanField mf(1, 2, 1, 1, n_spinor);
    for (int ik = 0; ik < 2; ++ik)
    {
        mf.get_weight()[0](ik, 0) = 2.0 / 3.0;
        mf.get_eigenvals()[0](ik, 0) = -1.0;
        // One occupied state. For two components the weights 0.36 and 0.64 and the relative
        // phase i make all four (bra, ket) channels nonzero and the off-diagonal ones complex.
        for (int c = 0; c != n_spinor; ++c)
        {
            mf.get_eigenvectors()[0][c][ik].create(1, 1);
            mf.get_eigenvectors()[0][c][ik](0, 0) =
                n_spinor == 1 ? cplxdb{1.0, 0.0} : (c == 0 ? cplxdb{0.6, 0.0} : cplxdb{0.0, 0.8});
        }
    }
    Cs_LRI cs;
    atpair_k_cplx_mat_t vq;
    if (comm.myid == 0)
    {
        RI::Tensor<double> c({1, 1, 1});
        c(0, 0, 0) = 0.5;
        cs.data_libri[0][{0, {0, 0, 0}}] = c;
        for (const auto& q : pbc.klist)
        {
            auto v = std::make_shared<ComplexMatrix>(1, 1);
            (*v)(0, 0) = 2.0;
            vq[0][0][q] = v;
        }
    }
    bool replicated = false;
    const auto vr = FT_Vq(comm, basis, ctx, vq, pbc, true, qstar, &replicated);
    if (replicated != qstar)
        throw std::runtime_error("Unexpected Fourier output ownership receipt");
    // Use square BLACS groups: two ranks form two 1x1 groups, while four
    // ranks exercise the production 2x2 BLACS layout.
    const KPointBlacsProcessShape shape =
        comm.nprocs == 2 ? KPointBlacsProcessShape{2, 1} : KPointBlacsProcessShape{1, comm.nprocs};
    KPointBlacsParallelContext kctx(shape, comm.comm, 2);
    auto desc = kctx.create_array_desc(1, 1, 1, 1);
    auto local_wfc = mf.get_eigenvectors();
    if (qstar && comm.nprocs == 4)
    {
        for (int spin = 0; spin != mf.get_n_spins(); ++spin)
            for (int spinor = 0; spinor != n_spinor; ++spinor)
                for (int ik = 0; ik != mf.get_n_kpoints(); ++ik)
                {
                    const ComplexMatrix &full =
                        mf.get_eigenvectors().at(spin).at(spinor).at(ik);
                    ComplexMatrix local(desc.n_loc(), desc.m_loc(), false);
                    for (int jloc = 0; jloc != desc.n_loc(); ++jloc)
                        for (int iloc = 0; iloc != desc.m_loc(); ++iloc)
                            local(jloc, iloc) =
                                full(desc.indx_l2g_c(jloc), desc.indx_l2g_r(iloc));
                    local_wfc[spin][spinor][ik] = std::move(local);
                }
        mf.get_eigenvectors() = local_wfc;
    }
    // SCF and band projections share the k-point context and wave-function descriptor.
    Exx exx(mf, basis, pbc, ctx, kctx, kctx, desc, desc, qstar, true);
    exx.output_dir = "test_exx_output_" + std::to_string(comm.nprocs) + "_" +
                     std::to_string(qstar) + std::to_string(clear_sector) +
                     std::to_string(inversion);
    if (comm.is_root()) std::filesystem::create_directories(exx.output_dir);
    comm.barrier();
    exx.output_exx_mat_r = true;
    exx.build(LIBRPA_ROUTING_LIBRI, basis, cs, vr, replicated);

    // Decode the file of one (bra, ket) channel, compare it with the in-memory blocks, and
    // return the sum over ranks of the R = 0 element, with the sign of the file.
    auto check_channel = [&](const auto& channel, auto scalar, const int bra, const int ket)
    {
        using T = decltype(scalar);
        constexpr int dtype = std::is_same_v<T, double> ? 0 : 1;
        const auto fn = rspace_matrix_filename(exx.output_dir, "ExxR", 0, bra, ket, comm.myid);
        std::ifstream input(fn, std::ios::binary);
        auto read = [&](auto& value)
        {
            if (!input.read(reinterpret_cast<char*>(&value), sizeof(value)))
                throw std::runtime_error("truncated EXX matrix output");
        };
        const auto header = read_rspace_header(input, fn);
        if (header.kind != RspaceKind::ExxR || header.nprocs != comm.nprocs ||
            header.myid != comm.myid)
            throw std::runtime_error("EXX output header does not describe its writer");
        if (header.dtype != dtype) throw std::runtime_error("EXX output has the wrong type");
        // All ranks of one output share the run identifier.
        auto run_min = header.run_id, run_max = header.run_id;
        MPI_Allreduce(MPI_IN_PLACE, &run_min, 1, MPI_UINT64_T, MPI_MIN, comm.comm);
        MPI_Allreduce(MPI_IN_PLACE, &run_max, 1, MPI_UINT64_T, MPI_MAX, comm.comm);
        if (run_min != run_max) throw std::runtime_error("EXX output files have different run ids");
        const auto n_blocks = static_cast<std::size_t>(header.n_blocks);
        std::vector<T> actual(pbc.Rlist.size(), T{}), expected(pbc.Rlist.size(), T{});
        std::vector<int> owners(pbc.Rlist.size(), 0);
        std::size_t expected_offset =
            rspace_header_bytes(header.kind) + n_blocks * (7 * sizeof(int) + sizeof(std::size_t));
        for (std::size_t b = 0; b != n_blocks; ++b)
        {
            int dims[7];
            std::size_t offset;
            read(dims);
            read(offset);
            if (dims[3] != 0 || dims[4] != 0 || dims[5] != 1 || dims[6] != 1 ||
                offset != expected_offset)
                throw std::runtime_error("invalid EXX block index");
            const auto next_record = input.tellg();
            const auto iR = pbc.get_R_index({dims[0], dims[1], dims[2]});
            input.seekg(offset);
            read(actual.at(iR));
            ++owners.at(iR);
            input.seekg(next_record);
            expected_offset += sizeof(T);
        }
        if (std::filesystem::file_size(fn) != expected_offset)
            throw std::runtime_error("invalid EXX file size");
        T local{};
        if (channel != nullptr)
            for (const auto& I : *channel)
                for (const auto& J : I.second)
                    for (const auto& [R, block] : J.second)
                    {
                        expected.at(pbc.get_R_index(R)) -= block(0, 0);
                        if (R == Vector3_Order<int>{0, 0, 0}) local += block(0, 0);
                    }
        // Real and imaginary parts are reduced separately, which is valid for both types.
        auto sum = [&](std::vector<T>& v)
        {
            MPI_Allreduce(MPI_IN_PLACE, v.data(), static_cast<int>(v.size() * sizeof(T) / sizeof(double)),
                          MPI_DOUBLE, MPI_SUM, comm.comm);
        };
        sum(actual);
        sum(expected);
        MPI_Allreduce(MPI_IN_PLACE, owners.data(), owners.size(), MPI_INT, MPI_SUM, comm.comm);
        double magnitude = 0.0;
        for (std::size_t r = 0; r != actual.size(); ++r)
        {
            // A NaN can pass the tolerance check. The returned total is -expected at R = 0.
            if (!std::isfinite(std::abs(actual[r])) || !std::isfinite(std::abs(expected[r])))
                throw std::runtime_error("Nonfinite EXX output block");
            if (owners[r] > 1 || std::abs(actual[r] - expected[r]) > 1e-12)
                throw std::runtime_error("EXX output block ownership or value mismatch");
            magnitude = std::max(magnitude, std::abs(actual[r]));
        }
        // A channel of zeros would hide a wrong payload stride.
        if (n_spinor > 1 && magnitude < 1e-8)
            throw std::runtime_error("EXX spinor channel is empty");
        // The off-diagonal channels of this fixture are purely imaginary.
        if constexpr (!std::is_same_v<T, double>)
            if (bra != ket)
            {
                double im = 0.0;
                for (const auto& v : actual) im = std::max(im, std::abs(v.imag()));
                if (im < 1e-8) throw std::runtime_error("EXX off-diagonal channel is not complex");
            }
        T total{};
        MPI_Allreduce(&local, &total, static_cast<int>(sizeof(T) / sizeof(double)), MPI_DOUBLE,
                      MPI_SUM, comm.comm);
        return total;
    };

    double result = 0.0;
    for (int bra = 0; bra != n_spinor; ++bra)
        for (int ket = 0; ket != n_spinor; ++ket)
        {
            if (n_spinor > 1)
            {
                const auto total = check_channel(find_channel(exx.exx_IJR_cplx, bra, ket),
                                                 cplxdb{}, bra, ket);
                if (bra == 0 && ket == 0) result = total.real();
            }
            else
                result = check_channel(find_channel(exx.exx_IJR, bra, ket), double{}, bra, ket);
        }
    if (qstar && !clear_sector && !inversion && (n_spinor == 1 || n_spinor == 2) &&
        comm.nprocs == 4)
    {
        const std::vector<Vector3_Order<int>> boundary_rs{{0, 0, 0}, {1, 0, 0}, {2, 0, 0}};
        const std::map<atom_t, Vector3_Order<double>> positions{{0, {0, 0, 0}}};
        const AtomPairBvKRemap<atom_t> boundary_remap(
            positions, boundary_rs, {4, 1, 1}, Matrix3::IDENTITY);
        assert(boundary_remap.at({0, 0}).at(boundary_rs.back()).size() == 2);

        // The projection entry point takes the global communicator. Its
        // k-local rotation uses the split communicator in kctx internally.
        BlacsCtxtHandler blacs(comm.comm);
        blacs.init();
        blacs.set_square_grid();

        auto check_boundary_projection = [&](auto &all_channels)
        {
            // Rebuild the local real-space blocks as a boundary-image fixture
            // after the on-disk ownership check. R=2 has both +2 and -2 BvK
            // images; the remap must average them before the k-local projection.
            for (auto &spin : all_channels)
                for (auto &bra : spin.second)
                    for (auto &ket : bra.second)
                        for (auto &I : ket.second)
                            for (auto &J : I.second)
                            {
                                auto &Rmap = J.second;
                                if (Rmap.empty()) continue;
                                using Matrix = typename std::decay_t<decltype(Rmap)>::mapped_type;
                                using Value = typename Matrix::type;
                                const Matrix base = Rmap.begin()->second;
                                Rmap.clear();
                                for (const auto &r : boundary_rs)
                                {
                                    Matrix block = base.copy();
                                    if constexpr (std::is_same_v<Value, double>)
                                        block(0, 0) = 1.0 + 0.5 * r.x;
                                    else
                                        block(0, 0) = cplxdb(1.0 + 0.5 * r.x, 0.25 * r.x);
                                    Rmap.emplace(r, std::move(block));
                                }
                            }

            auto compare = [&](const Matz &fft, const Matz &direct)
            {
                assert(fft.nr() == direct.nr() && fft.nc() == direct.nc());
                double local_error = 0.0, local_magnitude = 0.0;
                for (int i = 0; i != fft.nr(); ++i)
                    for (int j = 0; j != fft.nc(); ++j)
                    {
                        const double diff = std::abs(fft(i, j) - direct(i, j));
                        // Report nonfinite values collectively, even on empty peers.
                        local_error = std::isfinite(diff) ? std::max(local_error, diff)
                                                         : std::numeric_limits<double>::infinity();
                        local_magnitude = std::max(local_magnitude, std::abs(fft(i, j)));
                    }
                double global_error = 0.0, global_magnitude = 0.0;
                MPI_Allreduce(&local_error, &global_error, 1, MPI_DOUBLE, MPI_MAX, comm.comm);
                MPI_Allreduce(&local_magnitude, &global_magnitude, 1, MPI_DOUBLE, MPI_MAX,
                              comm.comm);
                assert(global_magnitude > 1e-12 && global_error < 1e-12);
            };
            check_shifted_projections("exx_projection_fft", exx.exx_KS,
                [&](const auto &ks) {
                    exx.build_KS_band_blacs(local_wfc, ks, boundary_remap, blacs);
                }, compare);

            mf.get_eigenvectors() = local_wfc;
            const auto original_kfrac = pbc.kfrac_list;
            check_shifted_projections("exx_projection_fft", exx.exx_KS,
                [&](const auto &ks) {
                    pbc.kfrac_list = ks;
                    exx.build_KS_kgrid_blacs(blacs);
                }, compare);
            pbc.kfrac_list = original_kfrac;
        };
        if (n_spinor == 1)
            check_boundary_projection(exx.exx_IJR);
        else
            check_boundary_projection(exx.exx_IJR_cplx);
    }
    return result;
}

// Unreduced nk x 1 x 1 mesh with a mirror y -> -y that exchanges sites 0 and 1, fixes sites 2 and 3
// and leaves every R unchanged. FT_Vq keeps V(R) distributed here, and all local blocks of a rank
// can be irreducible-sector representatives. Each block must still enter the additive LibRI
// communication exactly once.
static std::vector<double> exchange_mirror(const int nk, const bool use_symmetry)
{
    constexpr int n_atoms = 4;
    const auto& comm = global::mpi_comm_global_h;
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1, 0, 0, 0, 1, 0, 0, 0, 1});
    std::vector<double> kvecs(3 * nk, 0.0);
    for (int ik = 0; ik != nk; ++ik) kvecs[3 * ik] = TWO_PI * ik / nk;
    pbc.set_kgrids_kvec(nk, 1, 1, kvecs);
    AtomicBasis basis(std::vector<std::size_t>(n_atoms, 1));
    basis.set_l_shells(std::vector<std::vector<int>>(n_atoms, {0}));
    SymmetryContext ctx;
    ctx.set_crystal_structure(pbc.latvec, pbc.G, {{0, 0}, {1, 0}, {2, 0}, {3, 0}},
                              {{0, {0, 0.25, 0}}, {1, {0, 0.75, 0}},
                               {2, {0, 0, 0.3}}, {3, {0, 0, 0.6}}});
    SymmetryOperation mirror;
    mirror.rotation = Matrix3(1, 0, 0, 0, -1, 0, 0, 0, 1);
    ctx.set_rspace_operations({SpaceGroupSymOp::IDENTITY, mirror});
    ctx.build_periodic_mappings(pbc, pbc.Rlist);
    ctx.build_rsh_rotations(
        {-1, 0, LIBRPA_ANGULAR_ORDER_ABS_PM, LIBRPA_RSH_COEFF_M_1, LIBRPA_RSH_COEFF_1_M}, 0);
    ctx.build_kstar_member_rotations(0);
    ctx.set_available();
    if (ctx.irreducible_sector.empty() || ctx.rspace_sector_stars.empty() ||
        ctx.count_irreducible_blocks() >= n_atoms * n_atoms * pbc.Rlist.size())
        throw std::runtime_error("Mirror fixture must reduce the real-space sector");

    // One doubly occupied state that is even under the mirror, so every D_IJ is nonzero.
    const double coeff[n_atoms] = {0.5, 0.5, 0.6, 0.4};
    const double coulomb[n_atoms][n_atoms] = {
        {2.0, 0.7, 0.5, 0.3}, {0.7, 2.0, 0.5, 0.3}, {0.5, 0.5, 1.6, 0.4}, {0.3, 0.3, 0.4, 1.2}};
    MeanField mf(1, nk, 1, n_atoms);
    for (int ik = 0; ik != nk; ++ik)
    {
        mf.get_weight()[0](ik, 0) = 2.0 / nk;
        mf.get_eigenvals()[0](ik, 0) = -1.0;
        mf.get_eigenvectors()[0][0][ik].create(1, n_atoms);
        for (int i = 0; i != n_atoms; ++i) mf.get_eigenvectors()[0][0][ik](0, i) = coeff[i];
    }

    BlacsCtxtHandler blacs(comm.comm);
    blacs.init();
    blacs.set_square_grid();
    atpair_k_cplx_mat_t vq;
    for (const auto& [i, j] : dispatch_upper_triangular_tasks(
             n_atoms, blacs.myid, blacs.nprows, blacs.npcols, blacs.myprow, blacs.mypcol))
    {
        auto v = std::make_shared<ComplexMatrix>(1, 1);
        (*v)(0, 0) = coulomb[i][j];
        for (const auto& q : pbc.klist) vq[i][j][q] = v;
    }
    Cs_LRI cs;
    if (comm.myid == 0)
        for (int i = 0; i != n_atoms; ++i)
        {
            RI::Tensor<double> c({1, 1, 1});
            c(0, 0, 0) = 0.5;
            cs.data_libri[i][{i, {0, 0, 0}}] = c;
        }

    bool replicated = false;
    const auto vr = FT_Vq(comm, basis, ctx, vq, pbc, true, use_symmetry, &replicated);
    if (replicated)
        throw std::runtime_error("Coulomb blocks of an unreduced mesh must stay distributed");
    KPointBlacsParallelContext kctx({1, comm.nprocs}, comm.comm, nk);
    const auto desc = kctx.create_array_desc(1, n_atoms, 1, 1);
    Exx exx(mf, basis, pbc, ctx, kctx, kctx, desc, desc, false, use_symmetry);
    exx.build(LIBRPA_ROUTING_LIBRI, basis, cs, vr, replicated);

    std::vector<double> h(n_atoms * n_atoms, 0.0);
    if (const auto* channel = find_channel(exx.exx_IJR, 0, 0))
        for (const auto& I : *channel)
            for (const auto& J : I.second)
                for (const auto& [R, block] : J.second)
                    h[I.first * n_atoms + J.first] += block(0, 0);
    MPI_Allreduce(MPI_IN_PLACE, h.data(), static_cast<int>(h.size()), MPI_DOUBLE, MPI_SUM,
                  comm.comm);
    for (const double x : h)
        if (!std::isfinite(x)) throw std::runtime_error("Nonfinite exchange of the mirror fixture");
    // The four on-site RI terms give 4 * 0.5 * 0.5 = 1. The internal matrix stores -Sigma_x.
    if (!use_symmetry)
        for (int i = 0; i != n_atoms; ++i)
            for (int j = 0; j != n_atoms; ++j)
            {
                const double expected = coeff[i] * coeff[j] * coulomb[i][j];
                if (std::abs(h[i * n_atoms + j] - expected) > 1e-12)
                    throw std::runtime_error("Unexpected reference exchange of the mirror fixture");
            }
    return h;
}

int main(int argc, char** argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, LIBRPA_MPI_THREAD_LEVEL, &provided);
    if (provided < LIBRPA_MPI_THREAD_LEVEL)
        throw std::runtime_error("Insufficient MPI thread support");
    global::init_global_mpi(MPI_COMM_WORLD);
    global::init_global_io(false, "stdout", false);
    int failure = 0;
    {
        const double direct = exchange(false, false);
        const double identity = exchange(true, false);
        const double full_sector = exchange(true, true);
        const double reduced = exchange(true, false, true);
        if (global::mpi_comm_global_h.is_root())
            std::cout << "OWNERSHIP_RESULT ranks=" << global::mpi_comm_global_h.nprocs
                      << " direct=" << direct << " identity=" << identity
                      << " full_sector=" << full_sector << " reduced=" << reduced << std::endl;
        // Two-component mean field: the complex writer runs, checked channel by channel.
        const double spinor = exchange(false, false, false, 2);
        const double spinor_klocal = exchange(true, false, false, 2);
        double mirror_error = 0.0;
        for (const int nk : {1, 3})
        {
            const auto plain = exchange_mirror(nk, false);
            const auto symmetric = exchange_mirror(nk, true);
            double error = 0.0;
            for (std::size_t i = 0; i != plain.size(); ++i)
                error = std::max(error, std::abs(symmetric[i] - plain[i]));
            if (global::mpi_comm_global_h.is_root())
                std::cout << "MIRROR_RESULT ranks=" << global::mpi_comm_global_h.nprocs
                          << " nk=" << nk << " max_error=" << error << std::endl;
            mirror_error = std::max(mirror_error, error);
        }
        failure = mirror_error > 1e-11 || std::abs(spinor) < 1e-8 ||
                  std::abs(spinor_klocal) < 1e-8 ||
                  std::abs(direct) < 1e-8 || std::abs(identity - direct) > 1e-11 ||
                  std::abs(full_sector - direct) > 1e-11 || std::abs(reduced - direct) > 1e-11;
    }
    global::finalize_global_io();
    global::finalize_global_mpi();
    MPI_Finalize();
    return failure;
}
