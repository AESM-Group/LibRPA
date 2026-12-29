// Regression test for the auxiliary-basis shrink dataset convention.
//
// When the compressed (shrink) auxiliary basis is enabled, the Coulomb
// matrices in the reader-v1 dataset are expanded in the COMPRESSED basis, not
// in the large basis that supplies the RI coefficients.  This mirrors the
// ABACUS convention and is what FHI-aims writes for
// `output librpa ... shrink_LU_inv_thr`.  The reader must therefore validate
// the on-disk Coulomb blocks against `basis_aux_shrink` whenever
// `use_shrink_abfs` is on, and against `basis_aux` otherwise.
//
// The test pins that contract by reading the same dataset with both switches:
//   * compressed-basis file: accepted with shrink, rejected without it
//   * large-basis file:      accepted without shrink, rejected with it
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../src/api/instance_manager.h"
#include "../../src/io/global_io.h"
#include "../../src/mpi/global_mpi.h"
#include "../../src/utils/constants.h"
#include "../driver.h"
#include "../read_data.h"
#include "../reader/reader_context.h"
#include "../reader/reader_coulomb.h"
#include "../reader/reader_lri.h"

namespace
{
constexpr int COULOMB_V1_MARKER = -20129433;

// Write a minimal reader-v1 Coulomb file holding one atom-pair block (0, 1).
// Layout: 6 int header, per-atom Naux, block table, then the real block.
void write_coulomb_v1(const std::filesystem::path &path,
                      const std::vector<int> &atom_naux,
                      const std::vector<double> &block)
{
    const int natoms = static_cast<int>(atom_naux.size());
    const int naux = std::accumulate(atom_naux.begin(), atom_naux.end(), 0);
    // marker, iq, Naux, real-valued flag, natoms, nblocks
    const int header[6] = {COULOMB_V1_MARKER, 1, naux, 0, natoms, 1};
    const std::int64_t offset = static_cast<std::int64_t>(sizeof(header)) +
                                static_cast<std::int64_t>(natoms) * sizeof(int) +
                                static_cast<std::int64_t>(sizeof(int) + sizeof(std::int64_t));
    const int ipair = 1;  // packed upper triangle: (0, 0), (0, 1), (1, 1)
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(header), sizeof(header));
    out.write(reinterpret_cast<const char *>(atom_naux.data()), natoms * sizeof(int));
    out.write(reinterpret_cast<const char *>(&ipair), sizeof(ipair));
    out.write(reinterpret_cast<const char *>(&offset), sizeof(offset));
    out.write(reinterpret_cast<const char *>(block.data()),
              static_cast<std::streamsize>(block.size() * sizeof(double)));
    out.close();
    assert(out.good());
    assert(static_cast<std::int64_t>(std::filesystem::file_size(path)) ==
           offset + static_cast<std::int64_t>(block.size() * sizeof(double)));
}

// Large basis: 2 + 1 functions; compressed basis: 1 + 1 functions.
void set_up_handler(librpa::Handler &h)
{
    const double lattice[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double reciprocal[9] = {librpa_int::TWO_PI, 0, 0, 0, librpa_int::TWO_PI, 0, 0, 0,
                                  librpa_int::TWO_PI};
    h.set_latvec_and_G(lattice, reciprocal);
    h.set_scf_dimension(1, 1, 1, 1, 1);
    h.set_atoms({0, 0}, {0.0, 0.0, 0.0, 0.5, 0.5, 0.5});
    h.set_kgrids_kvec(1, 1, 1, std::vector<double>{0.0, 0.0, 0.0});
    h.set_ao_basis_aux({2, 1}, {{0, 0}, {0}});
    h.set_ao_basis_aux_shrink({1, 1}, {{0}, {0}});
}

void read_coulomb(const std::filesystem::path &dir, const std::string &prefix,
                  const bool is_cut, const bool use_shrink_basis)
{
    librpa::Handler h(MPI_COMM_SELF);
    set_up_handler(h);
    librpa::reader::ReaderState state;
    state.n_kpoints = 1;
    librpa::reader::ReaderContext ctx{h, state, {}, {},
                                      librpa_int::MpiCommHandler(MPI_COMM_SELF, true)};
    librpa::reader::read_Vq_full(ctx, dir.string(), prefix, is_cut,
                                 /*reader_version=*/1, use_shrink_basis);
}

void expect_read(const std::filesystem::path &dir, const std::string &prefix,
                 const bool is_cut, const bool use_shrink_basis,
                 const bool should_succeed, const std::string &label)
{
    bool succeeded = false;
    std::string error;
    try
    {
        read_coulomb(dir, prefix, is_cut, use_shrink_basis);
        succeeded = true;
    }
    catch (const std::exception &e)
    {
        error = e.what();
    }
    if (succeeded != should_succeed)
    {
        std::string message = label + ": expected the Coulomb read to " +
                              (should_succeed ? "succeed" : "be rejected");
        if (!error.empty()) message += " (error: " + error + ")";
        throw std::logic_error(message);
    }
}

void check_shrink_coulomb_basis_selection(const std::filesystem::path &root)
{
    const auto small_dir = root / "compressed";
    const auto large_dir = root / "large";
    std::filesystem::create_directory(small_dir);
    std::filesystem::create_directory(large_dir);

    write_coulomb_v1(small_dir / "coulomb_mat_1", {1, 1}, {0.25});
    write_coulomb_v1(small_dir / "coulomb_cut_1", {1, 1}, {0.125});
    write_coulomb_v1(large_dir / "coulomb_mat_1", {2, 1}, {0.25, -0.5});
    write_coulomb_v1(large_dir / "coulomb_cut_1", {2, 1}, {0.125, -0.25});

    // The compressed dataset is what a shrink run must consume.
    for (const bool is_cut: {false, true})
    {
        const std::string prefix = is_cut ? "coulomb_cut" : "coulomb_mat";
        expect_read(small_dir, prefix, is_cut, /*use_shrink_basis=*/true, true,
                    "compressed-basis " + prefix + " with shrink enabled");
        expect_read(small_dir, prefix, is_cut, /*use_shrink_basis=*/false, false,
                    "compressed-basis " + prefix + " without shrink");
        expect_read(large_dir, prefix, is_cut, /*use_shrink_basis=*/false, true,
                    "large-basis " + prefix + " without shrink");
        expect_read(large_dir, prefix, is_cut, /*use_shrink_basis=*/true, false,
                    "large-basis " + prefix + " with shrink enabled");
    }
}

void write_minimal_cs_v1(const std::filesystem::path &path)
{
    constexpr std::int32_t CS_V1_MARKER = -10267453;
    const std::int32_t ints_head[3] = {CS_V1_MARKER, 1, 1};
    const std::int64_t counts[2] = {1, 1};
    const std::int32_t block_ints[5] = {1, 1, 0, 0, 0};
    const double max_abs = 0.25;
    const std::int64_t offset =
        static_cast<std::int64_t>(sizeof(ints_head) + sizeof(counts) + sizeof(block_ints) +
                                  sizeof(max_abs) + sizeof(std::int64_t));
    const double payload = 0.25;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(ints_head), sizeof(ints_head));
    out.write(reinterpret_cast<const char *>(counts), sizeof(counts));
    out.write(reinterpret_cast<const char *>(block_ints), sizeof(block_ints));
    out.write(reinterpret_cast<const char *>(&max_abs), sizeof(max_abs));
    out.write(reinterpret_cast<const char *>(&offset), sizeof(offset));
    out.write(reinterpret_cast<const char *>(&payload), sizeof(payload));
    out.close();
    assert(out.good());
}

void check_hartree_dense_dimension_boundary(const std::filesystem::path &root)
{
    const auto empty_dir = root / "hartree_dim_bound";
    std::filesystem::create_directory(empty_dir);

    auto run_with_naux = [&](const std::vector<std::size_t> &nbs) -> std::string
    {
        librpa::Handler h(MPI_COMM_SELF);
        const double lattice[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        const double reciprocal[9] = {librpa_int::TWO_PI, 0, 0, 0, librpa_int::TWO_PI, 0, 0, 0,
                                      librpa_int::TWO_PI};
        h.set_latvec_and_G(lattice, reciprocal);
        h.set_scf_dimension(1, 1, 1, 1, 1);
        std::vector<int> types(nbs.size(), 0);
        std::vector<double> coords(nbs.size() * 3, 0.0);
        h.set_atoms(types, coords);
        h.set_kgrids_kvec(1, 1, 1, std::vector<double>{0.0, 0.0, 0.0});
        h.set_ao_basis_aux(nbs);
        librpa::reader::ReaderState state;
        state.n_kpoints = 1;
        librpa::reader::ReaderContext ctx{h, state, {}, {},
                                          librpa_int::MpiCommHandler(MPI_COMM_SELF, true)};
        try
        {
            (void)librpa::reader::read_hartree_coulomb_q0(
                ctx, empty_dir.string(), "v1_coulomb_hartree_iq_", 1, false);
        }
        catch (const std::exception &e)
        {
            return e.what();
        }
        return "";
    };

    // Check the first overflowing square and a multi-atom total without allocating
    // the roughly 32 GiB needed for a 46340-by-46340 complex metric.
    const std::string err_boundary = run_with_naux({46341});
    assert(err_boundary.find("exceeds dense MPI limits") != std::string::npos);

    const std::string err_512x96 = run_with_naux(std::vector<std::size_t>(512, 96));
    assert(err_512x96.find("exceeds dense MPI limits") != std::string::npos);
}

void check_malformed_coulomb_lri_and_sinvs_readers(const std::filesystem::path &root,
                                                   MPI_Comm world)
{
    int rank = 0;
    MPI_Comm_rank(world, &rank);
    const double lattice[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double reciprocal[9] = {librpa_int::TWO_PI, 0, 0, 0, librpa_int::TWO_PI, 0, 0, 0,
                                  librpa_int::TWO_PI};

    auto make_1pt_handler = [&](librpa::Handler &h, const std::vector<std::size_t> &wfc,
                                const std::vector<std::size_t> &aux)
    {
        h.set_latvec_and_G(lattice, reciprocal);
        h.set_scf_dimension(1, 1, 1, static_cast<int>(wfc[0]), 1);
        h.set_atoms(std::vector<int>(aux.size(), 0), std::vector<double>(aux.size() * 3, 0.0));
        h.set_kgrids_kvec(1, 1, 1, std::vector<double>{0.0, 0.0, 0.0});
        h.set_ao_basis_wfc(wfc);
        h.set_ao_basis_aux(aux);
    };

    // Thread 1: Oversized retained Cs v1 block (1024 x 1024 x 2048 = 2,147,483,648 > INT_MAX)
    // rejected in make_Cs_binary_v1_read_tasks before reading/allocating 16 GiB, and in
    // librpa_set_lri_coeff before allocating.
    {
        const auto cs_dir = root / "oversized_cs_v1";
        std::filesystem::create_directory(cs_dir);
        write_minimal_cs_v1(cs_dir / "v1_Cs_hartree_data_0");
        librpa::Handler h(MPI_COMM_SELF);
        make_1pt_handler(h, {1024}, {2048});
        librpa::reader::ReaderState state;
        state.n_kpoints = 1;
        state.nbs_wfc = {1024};
        state.nbs_aux = {2048};
        librpa::reader::ReaderContext ctx{h, state, {}, {},
                                          librpa_int::MpiCommHandler(MPI_COMM_SELF, true)};
        bool reader_rejected = false;
        try
        {
            (void)librpa::reader::read_hartree_lri_blocks(ctx, cs_dir.string(),
                                                          "v1_Cs_hartree_data_", false);
        }
        catch (const std::exception &e)
        {
            reader_rejected =
                std::string(e.what()).find("exceeds dense MPI limits") != std::string::npos;
        }
        assert(reader_rejected);

        bool setter_rejected = false;
        try
        {
            const int origin[3] = {0, 0, 0};
            const double dummy_val = 0.0;
            h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, 0, 0, 1024, 1024, 2048, origin, &dummy_val);
        }
        catch (const std::exception &e)
        {
            setter_rejected =
                std::string(e.what()).find("exceeds dense MPI limits") != std::string::npos;
        }
        assert(setter_rejected);
    }

    // Thread 4: Small-tile (1x1) shrink transformation sinvS claiming oversized total
    // 32768 x 65536 = 2^31 must fail BEFORE allocating the full matrix (both v1 and legacy).
    if (rank == 0)
    {
        const auto sinvs_dir = root / "oversized_sinvs";
        std::filesystem::create_directory(sinvs_dir);
        driver::h.free();
        driver::h.init(MPI_COMM_SELF);
        driver::h.set_latvec_and_G(lattice, reciprocal);
        driver::h.set_scf_dimension(1, 1, 1, 1, 1);
        driver::h.set_atoms({0}, {0.0, 0.0, 0.0});
        driver::h.set_kgrids_kvec(1, 1, 1, std::vector<double>{0.0, 0.0, 0.0});
        driver::h.set_ao_basis_aux({65536});
        driver::h.set_ao_basis_aux_shrink({32768});

        // v1 sinvS file with marker -20129434, 1 record, total 32768 x 65536, 1x1 tile
        {
            constexpr std::int32_t SINVS_V1_MARKER = -20129434;
            const auto v1_path = sinvs_dir / "v1_sinvS_0";
            std::ofstream out(v1_path, std::ios::binary | std::ios::trunc);
            const std::int32_t hdr[2] = {SINVS_V1_MARKER, 1};
            const std::int32_t rec_ints[7] = {1, 32768, 65536, 1, 1, 1, 1};
            const double weight = 1.0;
            const std::int64_t offset =
                static_cast<std::int64_t>(sizeof(hdr) + sizeof(rec_ints) + sizeof(weight) +
                                          sizeof(std::int64_t));
            const double payload[2] = {1.0, 0.0};
            out.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
            out.write(reinterpret_cast<const char *>(rec_ints), sizeof(rec_ints));
            out.write(reinterpret_cast<const char *>(&weight), sizeof(weight));
            out.write(reinterpret_cast<const char *>(&offset), sizeof(offset));
            out.write(reinterpret_cast<const char *>(payload), sizeof(payload));
            out.close();
            std::map<librpa_int::Vector3_Order<double>, librpa_int::ComplexMatrix> sinvS;
            bool rejected = false;
            try
            {
                (void)read_shrink_sinvS(sinvs_dir.string(), "v1_sinvS_", sinvS);
            }
            catch (const std::exception &)
            {
                rejected = true;
            }
            assert(rejected && sinvS.empty());
        }
        // Legacy binary sinvS file claiming 32768 x 65536 with a 1x1 tile
        {
            const auto leg_path = sinvs_dir / "leg_sinvS_0.txt";
            std::ofstream out(leg_path, std::ios::binary | std::ios::trunc);
            const int hdr[2] = {1, 1};
            const int rec_ints[7] = {32768, 65536, 1, 1, 1, 1, 1};
            const double weight = 1.0;
            const double payload[2] = {1.0, 0.0};
            out.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
            out.write(reinterpret_cast<const char *>(rec_ints), sizeof(rec_ints));
            out.write(reinterpret_cast<const char *>(&weight), sizeof(weight));
            out.write(reinterpret_cast<const char *>(payload), sizeof(payload));
            out.close();
            std::map<librpa_int::Vector3_Order<double>, librpa_int::ComplexMatrix> sinvS;
            bool rejected = false;
            try
            {
                (void)read_shrink_sinvS(sinvs_dir.string(), "leg_sinvS_", sinvS);
            }
            catch (const std::exception &)
            {
                rejected = true;
            }
            assert(rejected && sinvS.empty());
        }
        driver::h.free();
    }

    // Thread 5 & Thread 6: Malformed legacy headers (46341 on 1-aux basis), v1 per-atom
    // signed-overflow header ({INT_MAX, 1}), and truncated legacy binary & text tiles rejected
    // in both read_hartree_coulomb_q0 and read_Vq_full.
    {
        const auto mal_dir = root / "malformed_coul";
        std::filesystem::create_directory(mal_dir);
        librpa::Handler h(MPI_COMM_SELF);
        make_1pt_handler(h, {1}, {1});
        librpa::reader::ReaderState state;
        state.n_kpoints = 1;
        librpa::reader::ReaderContext ctx{h, state, {}, {},
                                          librpa_int::MpiCommHandler(MPI_COMM_SELF, true)};

        // 5a: Legacy binary file claiming 46341 functions with a 1x1 tile
        {
            const auto d = mal_dir / "leg_big";
            std::filesystem::create_directory(d);
            std::ofstream out(d / "coul_0.txt", std::ios::binary | std::ios::trunc);
            const int ints[9] = {1, 1, 46341, 1, 1, 1, 1, 1, 0};
            const double weight = 1.0, payload[2] = {1.0, 0.0};
            out.write(reinterpret_cast<const char *>(ints), 8 * sizeof(int));
            out.write(reinterpret_cast<const char *>(&weight), sizeof(weight));
            out.write(reinterpret_cast<const char *>(payload), sizeof(payload));
            out.close();
            bool r1 = false, r2 = false;
            try { (void)librpa::reader::read_hartree_coulomb_q0(ctx, d.string(), "coul_", 0, false); }
            catch (const std::exception &) { r1 = true; }
            try { (void)librpa::reader::read_Vq_full(ctx, d.string() + "/", "coul_", false, 0, false); }
            catch (const std::exception &) { r2 = true; }
            assert(r1 && r2);
        }
        // 5b: v1 file with natoms=2, naux=1, atom_naux={INT_MAX, 1} (would wrap in signed int)
        {
            const auto d = mal_dir / "v1_wrap";
            std::filesystem::create_directory(d);
            std::ofstream out(d / "coul_v1_1", std::ios::binary | std::ios::trunc);
            const int hdr[6] = {COULOMB_V1_MARKER, 1, 1, 0, 2, 0};
            const int atom_naux[2] = {std::numeric_limits<int>::max(), 1};
            out.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
            out.write(reinterpret_cast<const char *>(atom_naux), sizeof(atom_naux));
            out.close();
            bool r1 = false;
            try { (void)librpa::reader::read_hartree_coulomb_q0(ctx, d.string(), "coul_v1_", 1, false); }
            catch (const std::exception &) { r1 = true; }
            assert(r1);
        }
        // 6a: Truncated legacy binary tile (8 ints=1 + weight=1.0, NO complex payload)
        {
            const auto d = mal_dir / "trunc_bin";
            std::filesystem::create_directory(d);
            std::ofstream out(d / "coul_0.txt", std::ios::binary | std::ios::trunc);
            const int ints[8] = {1, 1, 1, 1, 1, 1, 1, 1};
            const double weight = 1.0;
            out.write(reinterpret_cast<const char *>(ints), sizeof(ints));
            out.write(reinterpret_cast<const char *>(&weight), sizeof(weight));
            out.close();
            bool r1 = false, r2 = false;
            try { (void)librpa::reader::read_hartree_coulomb_q0(ctx, d.string(), "coul_", 0, false); }
            catch (const std::exception &) { r1 = true; }
            try { (void)librpa::reader::read_Vq_full(ctx, d.string() + "/", "coul_", false, 0, false); }
            catch (const std::exception &) { r2 = true; }
            assert(r1 && r2);
        }
        // 6b: Truncated legacy text tile (header + weight, NO complex payload)
        {
            const auto d = mal_dir / "trunc_txt";
            std::filesystem::create_directory(d);
            std::ofstream out(d / "coul_0.txt", std::ios::trunc);
            out << "1\n1 1 1 1 1\n1 1.0\n";
            out.close();
            bool r1 = false, r2 = false;
            try { (void)librpa::reader::read_hartree_coulomb_q0(ctx, d.string(), "coul_", 0, false); }
            catch (const std::exception &) { r1 = true; }
            try { (void)librpa::reader::read_Vq_full(ctx, d.string() + "/", "coul_", false, 0, false); }
            catch (const std::exception &) { r2 = true; }
            assert(r1 && r2);
        }
    }

    // Thread 7: Collective rejection of v1 Coulomb file with iq=2 on a 1-point Gamma grid
    // (plus direct bounds check in public Coulomb setter).
    {
        std::string shared_str;
        if (rank == 0)
        {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            const auto shared_dir = std::filesystem::temp_directory_path() /
                                    ("librpa_coul_iq2_" + std::to_string(stamp));
            std::filesystem::create_directory(shared_dir);
            const auto p = shared_dir / "coulomb_mat_2";
            const int hdr[6] = {COULOMB_V1_MARKER, 2, 1, 0, 1, 1};
            const int atom_naux[1] = {1};
            const int ipair = 0;
            const std::int64_t offset =
                static_cast<std::int64_t>(sizeof(hdr) + sizeof(atom_naux) + sizeof(ipair) +
                                          sizeof(std::int64_t));
            const double val = 1.0;
            std::ofstream out(p, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
            out.write(reinterpret_cast<const char *>(atom_naux), sizeof(atom_naux));
            out.write(reinterpret_cast<const char *>(&ipair), sizeof(ipair));
            out.write(reinterpret_cast<const char *>(&offset), sizeof(offset));
            out.write(reinterpret_cast<const char *>(&val), sizeof(val));
            out.close();
            shared_str = shared_dir.string();
        }
        int len = static_cast<int>(shared_str.size());
        MPI_Bcast(&len, 1, MPI_INT, 0, world);
        shared_str.resize(static_cast<std::size_t>(len));
        MPI_Bcast(shared_str.data(), len, MPI_CHAR, 0, world);
        MPI_Barrier(world);

        librpa::Handler h(world);
        make_1pt_handler(h, {1}, {1});
        bool setter_oob = false;
        try
        {
            const std::complex<double> v = 1.0;
            h.set_aux_bare_coulomb_k_atom_pair_packed(1, 0, 0, 1, 1, &v, 0.0);
        }
        catch (const std::exception &)
        {
            setter_oob = true;
        }
        assert(setter_oob);

        librpa::reader::ReaderState state;
        state.n_kpoints = 1;
        librpa_int::MpiCommHandler comm(world, true);
        librpa::reader::ReaderContext ctx{h, state, {}, {}, comm};
        int local_rejected = 0;
        try
        {
            (void)librpa::reader::read_Vq_full(ctx, shared_str, "coulomb_mat_", false, 1, false);
        }
        catch (const std::exception &)
        {
            local_rejected = 1;
        }
        int all_rejected = 0;
        MPI_Allreduce(&local_rejected, &all_rejected, 1, MPI_INT, MPI_MIN, world);
        assert(all_rejected == 1);

        MPI_Barrier(world);
        if (rank == 0) std::filesystem::remove_all(shared_str);
    }
}

void check_collective_v1_basis_fallback(MPI_Comm world)
{
    int rank = 0;
    MPI_Comm_rank(world, &rank);
    std::string shared_str;
    if (rank == 0)
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto shared_dir = std::filesystem::temp_directory_path() /
                                ("librpa_v1_basis_fallback_" + std::to_string(stamp));
        std::filesystem::create_directory(shared_dir);
        write_minimal_cs_v1(shared_dir / "Cs_shrinked_data_0.txt");
        write_minimal_cs_v1(shared_dir / "Cs_data_0.txt");
        // Thread 8: Malformed legacy text Cs block with negative dimension (-1) and EOF
        {
            std::ofstream out(shared_dir / "bad_text_Cs_0.txt", std::ios::trunc);
            out << "1 1\n1 1 0 0 0 -1 1 1\n";
            out.close();
        }
        shared_str = shared_dir.string();
    }
    int len = static_cast<int>(shared_str.size());
    MPI_Bcast(&len, 1, MPI_INT, 0, world);
    shared_str.resize(static_cast<std::size_t>(len));
    MPI_Bcast(shared_str.data(), len, MPI_CHAR, 0, world);
    MPI_Barrier(world);

    librpa::Handler h(world);
    librpa::reader::ReaderState state;
    librpa::reader::ReaderParameters params;
    librpa_int::MpiCommHandler comm(world, true);
    librpa::reader::ReaderContext ctx{h, state, params, {}, comm};

    auto expect_collective_rejection = [&](auto &&fn, const char *root_substr)
    {
        bool rejected = false;
        std::string message;
        try
        {
            fn();
        }
        catch (const std::exception &e)
        {
            rejected = true;
            message = e.what();
        }
        const int ok =
            rejected &&
            message.find(rank == 0 ? root_substr : "failed on another rank") != std::string::npos;
        int all_ok = 0;
        MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, world);
        assert(all_ok == 1);
    };

    expect_collective_rejection(
        [&] { (void)librpa::reader::read_aux_basis_from_Cs(ctx, shared_str, "Cs_shrinked_data"); },
        "Cannot infer basis dimensions from Cs reader v1 file");
    expect_collective_rejection([&] { librpa::reader::read_basis_from_Cs(ctx, shared_str); },
                                "Cannot infer basis dimensions from Cs reader v1 file");
    expect_collective_rejection(
        [&] { (void)librpa::reader::read_aux_basis_from_Cs(ctx, shared_str, "bad_text_Cs"); },
        "Invalid legacy text Cs block indices/dimensions");

    MPI_Barrier(world);
    if (rank == 0) std::filesystem::remove_all(shared_str);
}
}  // namespace

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    librpa_int::global::init_global_mpi(MPI_COMM_WORLD);
    librpa_int::global::init_global_io();
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto directory = std::filesystem::temp_directory_path() /
                           ("librpa_shrink_coulomb_" + std::to_string(stamp) + "_" +
                            std::to_string(rank));
    assert(std::filesystem::create_directory(directory));

    check_shrink_coulomb_basis_selection(directory);
    check_hartree_dense_dimension_boundary(directory);
    check_malformed_coulomb_lri_and_sinvs_readers(directory, MPI_COMM_WORLD);
    check_collective_v1_basis_fallback(MPI_COMM_WORLD);

    std::filesystem::remove_all(directory);
    if (rank == 0) std::printf("shrink Coulomb basis selection: passed\n");
    MPI_Finalize();
    return 0;
}
