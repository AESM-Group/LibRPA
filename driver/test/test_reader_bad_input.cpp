// Truncated or inconsistent input must fail on every process. The Coulomb cases also check
// that no process stores a matrix. Each case also reads a correct file, so that a reader that
// rejects everything fails.
#include <array>
#include <cassert>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "../../src/api/instance_manager.h"
#include "../../src/mpi/global_mpi.h"
#include "../../src/utils/constants.h"
#include "../driver.h"
#include "../read_data.h"

namespace fs = std::filesystem;
using Complex = std::complex<double>;

// The test replaces this MPI function, so that it can fail on one process only.
static bool fail_file_size = false;
extern "C" int MPI_File_get_size(MPI_File file, MPI_Offset *size)
{
    return fail_file_size ? MPI_ERR_IO : PMPI_File_get_size(file, size);
}

namespace
{

fs::path root;

template <typename T>
void put(std::ofstream &out, const T &value)
{
    out.write(reinterpret_cast<const char *>(&value), sizeof(value));
}

// The root writes the files of one case. The returned path ends with a separator.
std::string make_dir(const std::string &name, const std::function<void(const fs::path &)> &write)
{
    const auto dir = root / name;
    if (librpa_int::global::mpi_comm_global_h.is_root())
    {
        fs::create_directories(dir);
        write(dir);
    }
    librpa_int::global::mpi_comm_global_h.barrier();
    return dir.string() + "/";
}

// An empty reason means that the input is correct. Otherwise all processes must fail,
// and at least one of them must give the reason.
void check(const std::string &name, const std::function<void()> &read, const std::string &reason)
{
    int counts[2]{0, 0};
    std::string message;
    try
    {
        read();
    }
    catch (const std::exception &error)
    {
        message = error.what();
        counts[0] = 1;
        counts[1] = !reason.empty() && message.find(reason) != std::string::npos;
    }
    MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    const int expected = reason.empty() ? 0 : librpa_int::global::mpi_comm_global_h.nprocs;
    if (counts[0] != expected || (counts[1] > 0) != !reason.empty())
    {
        std::cerr << name << ": " << counts[0] << " processes failed, expected " << expected
                  << ". " << message << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

const std::vector<Complex> wfc{{1.0, 0.1}, {2.0, 0.2}, {3.0, 0.3}, {4.0, 0.4}};

// Binary v1 file with a complete index. In a bad file, the last of the two blocks is short
// or its offset is too large to add the block size.
void check_scf_eigenvectors(const bool valid)
{
    const auto read = [&](const std::string &name, const int n_values, const std::int64_t last) {
        const auto dir = make_dir(name, [&](const fs::path &path) {
            std::ofstream out(path / "KS_eigenvector_1.dat", std::ios::binary);
            // marker, kind, k-points, spins, states, basis functions
            put(out, std::array<std::int32_t, 6>{-12345679, 28, 2, 1, 2, 2});
            for (int ik = 0; ik != 2; ++ik)
            {
                put(out, std::int32_t{ik + 1});
                put(out, ik == 0 ? std::int64_t{48} : last);
            }
            for (int i = 0; i != n_values; ++i) put(out, wfc[i % 4]);
        });
        check(name, [&] {
            if (read_eigenvector(dir) != 0) throw std::runtime_error("nonzero return code");
        }, valid ? "" : "nonzero return code");
    };
    if (valid) return read("scf-good", 8, 112);
    read("scf-short", 7, 112);
    read("scf-offset", 8, std::numeric_limits<std::int64_t>::max());
    const auto &comm = librpa_int::global::mpi_comm_global_h;
    fail_file_size = comm.myid == comm.nprocs - 1;
    read("scf-size-query", 8, 112);
    fail_file_size = false;
}

// One raw file for each band k-point. The second file can be short.
void check_band_eigenvectors(const bool valid)
{
    const auto dir = make_dir(valid ? "band-good" : "band-short", [&](const fs::path &path) {
        for (int ik = 0; ik != 2; ++ik)
        {
            const std::string suffix = "_k_0000" + std::to_string(ik + 1) + ".txt";
            std::ofstream(path / ("band_KS_eigenvalue" + suffix))
                << "1 1 2.0 -0.5 -13.6\n1 2 0.0 0.5 13.6\n";
            std::ofstream out(path / ("band_KS_eigenvector" + suffix), std::ios::binary);
            for (int i = 0; i != (valid || ik == 0 ? 4 : 3); ++i) put(out, wfc[i]);
        }
    });
    check("band eigenvectors", [&] { read_band_meanfield_data(dir); },
          valid ? "" : "shorter than expected");
}

using Writer = std::function<void(std::ofstream &)>;

// Only process 0 needs the matrix. The other processes can read another directory.
void check_coulomb(const std::string &name, const Writer &write, const std::string &reason,
                   const std::string &other_dir = "")
{
    const auto &comm = librpa_int::global::mpi_comm_global_h;
    auto dir = make_dir(name, [&](const fs::path &path) {
        std::ofstream out(path / "coulomb_mat_0.txt", std::ios::binary);
        write(out);
    });
    std::vector<librpa_int::atpair_t> pairs;
    if (comm.is_root())
        pairs.push_back({0, 0});
    else if (!other_dir.empty())
        dir = other_dir;
    auto &vq = librpa_int::api::get_dataset_instance(driver::h)->vq;
    vq.clear();
    check(name, [&] { read_Vq_row(dir, "coulomb_mat_", 0.0, pairs, false, -1); }, reason);
    if (reason.empty() && comm.is_root())
        assert(vq.at(0).at(0).size() == 1 &&
               (*vq.at(0).at(0).begin()->second)(0, 0) == Complex(0.75, 0.0));
    else
        assert(vq.empty());
}

void check_coulomb(const bool valid)
{
    const auto text = [](const int ik, const std::string &values) -> Writer {
        return [=](std::ofstream &out) {
            out << "2\n1 1 1 1 1\n" << ik << " 0.5\n" << values;
        };
    };
    const auto binary = [](const int ik, const bool complete) -> Writer {
        return [=](std::ofstream &out) {
            // k-points in total and in this file; basis size, row and column ranges, k-point
            put(out, std::array<std::int32_t, 8>{2, 1, 1, 1, 1, 1, 1, ik});
            put(out, 0.5);
            put(out, 0.75);
            if (complete) put(out, 0.0);
        };
    };
    const auto binary_v1 = [](const int ik) -> Writer {
        return [=](std::ofstream &out) {
            // marker, k-point, basis size, real values, atoms, blocks; basis size of the atom
            put(out, std::array<std::int32_t, 7>{-20129433, ik, 1, 0, 1, 1, 1});
            put(out, std::int32_t{0});
            put(out, std::int64_t{40});
            put(out, 0.75);
        };
    };
    if (valid)
    {
        // No newline after the last value
        check_coulomb("coulomb-text", text(1, "0.75 0.0"), "");
        check_coulomb("coulomb-exponent", text(1, "7.5D-1 0.0d+0\n"), "");
        check_coulomb("coulomb-binary", binary(1, true), "");
        check_coulomb("coulomb-v1", binary_v1(1), "");
        return;
    }
    const std::string reason = "Failed to read Coulomb matrix file";
    check_coulomb("coulomb-text-short", text(1, "0.75\n"), reason);
    check_coulomb("coulomb-text-number", text(1, "0.75 1e-"), reason);
    check_coulomb("coulomb-text-index", text(3, "0.75 0.0\n"), reason);
    check_coulomb("coulomb-binary-short", binary(1, false), reason);
    check_coulomb("coulomb-binary-index", binary(3, true), reason);
    check_coulomb("coulomb-v1-index", binary_v1(3), "k-point index out of range");
    // The process that needs the matrix has a correct file
    if (librpa_int::global::mpi_comm_global_h.nprocs > 1)
        check_coulomb("coulomb-other-process", text(1, "0.75 0.0\n"), reason,
                      (root / "coulomb-text-short").string() + "/");
}

// A bad record can declare two auxiliary functions, while the basis has one, or can end early.
void check_lri_coefficients(const bool valid)
{
    const auto read = [](const std::string &name, const Writer &write, const std::string &reason) {
        const auto dir = make_dir(name, [&](const fs::path &path) {
            std::ofstream out(path / "Cs_data_0.txt", std::ios::binary);
            write(out);
        });
        const auto &comm = librpa_int::global::mpi_comm_global_h;
        check(name, [&] { read_Cs_evenly_distribute(dir, 0.0, comm.myid, comm.nprocs); }, reason);
        check(name, [&] { read_Cs(dir, 0.0, {{0, 0}}); }, reason);
    };
    const auto text = [](const std::string &record) -> Writer {
        return [=](std::ofstream &out) { out << "1 1\n" << record; };
    };
    const auto binary = [](const int n_values) -> Writer {
        return [=](std::ofstream &out) {
            // atoms, cells, records; atoms, cell, and basis sizes of the record
            put(out, std::array<std::int32_t, 11>{1, 1, 1, 1, 1, 0, 0, 0, 2, 2, 1});
            for (int i = 0; i != n_values; ++i) put(out, 1.0 + i);
        };
    };
    if (valid)
    {
        read("lri-text", text("1 1 0 0 0 2 2 1\n1 2 3 4\n"), "");
        read("lri-binary", binary(4), "");
        return;
    }
    read("lri-size", text("1 1 0 0 0 2 2 2\n1 2 3 4 5 6 7 8\n"),
         "auxiliary dimension is inconsistent");
    const std::string reason = "Incomplete LRI coefficient record";
    read("lri-text-short", text("1 1 0 0 0 2 2 1\n1 2 3\n"), reason);
    read("lri-text-header", text("1 1 0 0 0 2 2 1\n1 2 3 4\n1 1\n"), reason);
    read("lri-binary-short", binary(3), reason);
}

}  // namespace

int main(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, LIBRPA_MPI_THREAD_LEVEL, &provided);
    librpa::init_global();
    {
        const auto &comm = librpa_int::global::mpi_comm_global_h;
        root = fs::current_path() / ("reader-bad-input-" + std::to_string(comm.nprocs));

        using namespace driver;
        n_atoms = 1;
        n_spins = n_spinor = 1;
        n_kpoints = n_kpoints_band = 2;
        n_states = n_basis_ao = n_basis_wfc = 2;
        nbs_wfc = {2};
        nbs_aux = {1};
        opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_ON;
        opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
        const double lattice[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
        const double g = librpa_int::TWO_PI;
        const double reciprocal[9]{g, 0, 0, 0, g, 0, 0, 0, g};
        for (const bool valid : {true, false})
        {
            h.init(MPI_COMM_WORLD);
            h.set_latvec_and_G(lattice, reciprocal);
            h.set_scf_dimension(1, 2, 2, 2, 1);
            h.set_atoms({0}, {0, 0, 0});
            h.set_kgrids_kvec(2, 1, 1, std::vector<double>{0, 0, 0, g / 2, 0, 0});
            h.set_ao_basis_wfc(nbs_wfc);
            h.set_ao_basis_aux(nbs_aux);
            h.set_band_kvec(2, std::vector<double>{0, 0, 0, 0.5, 0, 0}.data());
            check_scf_eigenvectors(valid);
            check_band_eigenvectors(valid);
            check_coulomb(valid);
            check_lri_coefficients(valid);
            h.free();
        }
    }
    librpa::finalize_global();
    MPI_Finalize();
}
