// Truncated or inconsistent input must fail on every process and leave no partial data.
// Each case also reads a correct file, so that a reader that rejects everything fails.
#include <array>
#include <cassert>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "../../src/api/instance_manager.h"
#include "../../src/mpi/global_mpi.h"
#include "../../src/utils/constants.h"
#include "../driver.h"
#include "../read_data.h"

namespace fs = std::filesystem;
using Complex = std::complex<double>;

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

// Binary v1 file with a complete index. The last of the two k-point blocks can be short.
void check_scf_eigenvectors(const bool valid)
{
    const auto dir = make_dir(valid ? "scf-good" : "scf-short", [&](const fs::path &path) {
        std::ofstream out(path / "KS_eigenvector_1.dat", std::ios::binary);
        // marker, kind, k-points, spins, states, basis functions
        put(out, std::array<std::int32_t, 6>{-12345679, 28, 2, 1, 2, 2});
        const std::int64_t start = 6 * 4 + 2 * (4 + 8), bytes = 4 * sizeof(Complex);
        for (int ik = 0; ik != 2; ++ik)
        {
            put(out, std::int32_t{ik + 1});
            put(out, std::int64_t{start + ik * bytes});
        }
        for (int i = 0; i != (valid ? 8 : 7); ++i) put(out, wfc[i % 4]);
    });
    check("SCF eigenvectors", [&] {
        if (read_eigenvector(dir) != 0) throw std::runtime_error("nonzero return code");
    }, valid ? "" : "nonzero return code");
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

void check_coulomb(const bool binary, const bool valid)
{
    const std::string name = std::string(binary ? "coulomb-binary" : "coulomb-text") +
                             (valid ? "-good" : "-short");
    const auto dir = make_dir(name, [&](const fs::path &path) {
        std::ofstream out(path / "coulomb_mat_0.txt", std::ios::binary);
        if (binary)
        {
            // k-points in total and in this file; basis size, row and column ranges, k-point
            put(out, std::array<std::int32_t, 8>{2, 1, 1, 1, 1, 1, 1, 1});
            put(out, 0.5);
            put(out, 0.75);
            if (valid) put(out, 0.0);
        }
        else
            // No newline after the last value
            out << "2\n1 1 1 1 1\n1 0.5\n" << (valid ? "0.75 0.0" : "\n");
    });
    auto &vq = librpa_int::api::get_dataset_instance(driver::h)->vq;
    vq.clear();
    check(name, [&] { read_Vq_row(dir, "coulomb_mat_", 0.0, {{0, 0}}, false); },
          valid ? "" : "Failed to read Coulomb matrix file");
    if (valid)
        assert(vq.at(0).at(0).size() == 1 &&
               (*vq.at(0).at(0).begin()->second)(0, 0) == Complex(0.75, 0.0));
    else
        assert(vq.empty());
}

// The record can declare two auxiliary functions, while the basis has one.
void check_lri_coefficients(const bool valid)
{
    const auto dir = make_dir(valid ? "lri-good" : "lri-size", [&](const fs::path &path) {
        std::ofstream(path / "Cs_data_0.txt")
            << "1 1\n1 1 0 0 0 2 2 " << (valid ? "1\n1 2 3 4\n" : "2\n1 2 3 4 5 6 7 8\n");
    });
    const auto &comm = librpa_int::global::mpi_comm_global_h;
    check("LRI coefficients",
          [&] { read_Cs_evenly_distribute(dir, 0.0, comm.myid, comm.nprocs); },
          valid ? "" : "auxiliary dimension is inconsistent");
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
            check_coulomb(false, valid);
            check_coulomb(true, valid);
            check_lri_coefficients(valid);
            h.free();
        }
    }
    librpa::finalize_global();
    MPI_Finalize();
}
