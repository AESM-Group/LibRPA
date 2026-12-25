#include "../read_data.h"
#include "../driver.h"
#include "../reader/read_data.h"

#include "../../src/io/global_io.h"
#include "../../src/mpi/global_mpi.h"
#include "../../src/utils/constants.h"

#include <cassert>
#include <cmath>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
void write_aims_mommat(const std::filesystem::path &path, const std::vector<std::int32_t> &header,
                       const std::vector<std::complex<double>> &payload,
                       std::size_t header_bytes = 24,
                       std::size_t trim_payload_bytes = 0)
{
    std::ofstream out(path, std::ios::binary);
    assert(out.is_open());
    out.write(reinterpret_cast<const char *>(header.data()),
              static_cast<std::streamsize>(header_bytes));
    const std::size_t total_payload = payload.size() * sizeof(std::complex<double>);
    assert(trim_payload_bytes <= total_payload);
    out.write(reinterpret_cast<const char *>(payload.data()),
              static_cast<std::streamsize>(total_payload - trim_payload_bytes));
}

template <typename Fn>
void expect_runtime_failure(Fn &&fn, const std::string &needle)
{
    bool failed = false;
    try
    {
        fn();
    }
    catch (const std::exception &e)
    {
        failed = std::string(e.what()).find(needle) != std::string::npos;
    }
    assert(failed);
}
}  // namespace

int main(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    librpa_int::global::init_global_mpi(MPI_COMM_WORLD);
    librpa_int::global::init_global_io(false, "stdout", false);

    const auto &comm = librpa_int::global::mpi_comm_global_h;
    const auto base_dir = std::filesystem::temp_directory_path() /
                          ("librpa_test_velocity_reader_r" + std::to_string(comm.myid));
    std::filesystem::remove_all(base_dir);
    std::filesystem::create_directories(base_dir);

    // 1) Existing ABACUS velocity & Vxc reader checks
    {
        const auto test_dir = base_dir / "abacus";
        std::filesystem::create_directories(test_dir);
        const auto velocity_file = test_dir / "velocity_matrix.txt";
        std::ofstream out(velocity_file);
        out << "1\n1\n1\n1\n";
        out << "1 1 1\n2.0 3.0\n";
        out << "2 1 1\n4.0 5.0\n";
        out << "3 1 1\n6.0 7.0\n";
        out.close();

        // A second prefix match must not shadow the canonical ABACUS text file.
        std::ofstream(test_dir / "velocity_matrix_h.txt") << "not a LibRPA velocity file\n";

        MeanField mf(1, 1, 1, 1);
        velocity_matrix_t velocity;
        librpa::Handler h_self(MPI_COMM_SELF);
        librpa::reader::ReaderState st_self;
        librpa::reader::ReaderContext local_ctx{
            h_self, st_self, {}, {}, librpa_int::MpiCommHandler(MPI_COMM_SELF, true)};
        librpa::reader::read_velocity_abacus(local_ctx, mf, test_dir.string(), "velocity_matrix",
                                             velocity);

        const double scale = librpa_int::ANG2BOHR / librpa_int::HA2EV;
        const auto expected = scale * std::complex<double>(2.0, 3.0);
        assert(std::abs(velocity.at(0).at(0).at(0)(0, 0) - expected) < 1e-12);

        driver::DriverParams params;
        params.input_preset = "abacus";
        params.apply_input_preset();
        std::ofstream(test_dir / "vxc.txt") << "1\n1\n1\n-0.5 -13.6057\n";
        std::vector<matrix> vxc;
        assert(read_vxc((test_dir / params.fn_vxc_scf).string(), vxc) == 0);
        assert(vxc.size() == 1 && std::abs(vxc[0](0, 0) + 0.5) < 1e-12);
    }

    // 2) FHI-aims mommat_ks_kpt_*.dat valid 2-spin, 2-kpoint, 2-band Hermitian unpacking
    //    and single-rank format/bounds validation
    {
        constexpr int nspin = 2, nk = 2, nb = 2, ld = 3, npol = 3;
        MeanField mf(nspin, nk, nb, nb);
        librpa::Handler h_self(MPI_COMM_SELF);
        librpa::reader::ReaderState st_self;
        librpa::reader::ReaderContext self_ctx{
            h_self, st_self, {}, {}, librpa_int::MpiCommHandler(MPI_COMM_SELF, true)};
        const auto valid_dir = base_dir / "aims_valid";
        std::filesystem::create_directories(valid_dir);

        auto make_payload = [](int ik)
        {
            std::vector<std::complex<double>> data;
            for (int ipol = 0; ipol < npol; ++ipol)
                for (int is = 0; is < nspin; ++is)
                    for (int im = 0; im < nb; ++im)
                        for (int in = im; in < nb; ++in)
                            data.emplace_back(0.1 * (ik + 1) + 0.3 * ipol + 0.5 * is + im + 2 * in,
                                              im == in ? 0.0 : -0.25 * (ipol + 1) * (is + 1));
            return data;
        };

        for (int ik = 0; ik < nk; ++ik)
        {
            const std::string name =
                std::string("mommat_ks_kpt_00000") + std::to_string(ik + 1) + ".dat";
            write_aims_mommat(valid_dir / name, {ik + 1, 1, nb, ld, nspin, npol},
                              make_payload(ik));
        }

        // Verify both with and without trailing directory separator
        for (const std::string dir_arg : {valid_dir.string(), valid_dir.string() + "/"})
        {
            velocity_matrix_t vel;
            librpa::reader::read_velocity_aims(self_ctx, mf, dir_arg, "mommat_ks_kpt_", vel);
            for (int ik = 0; ik < nk; ++ik)
            {
                const auto ref = make_payload(ik);
                std::size_t idx = 0;
                for (int ipol = 0; ipol < npol; ++ipol)
                    for (int is = 0; is < nspin; ++is)
                        for (int im = 0; im < nb; ++im)
                            for (int in = im; in < nb; ++in)
                            {
                                const auto val = ref[idx++];
                                assert(std::abs(vel.at(is).at(ik).at(ipol)(in, im) - val) < 1e-14);
                                assert(std::abs(vel.at(is).at(ik).at(ipol)(im, in) -
                                                std::conj(val)) < 1e-14);
                            }
            }
        }

        // Missing k-point file
        {
            const auto d = base_dir / "aims_missing";
            std::filesystem::create_directories(d);
            write_aims_mommat(d / "mommat_ks_kpt_000001.dat", {1, 1, nb, ld, nspin, npol},
                              make_payload(0));
            velocity_matrix_t vel;
            expect_runtime_failure(
                [&] {
                    librpa::reader::read_velocity_aims(self_ctx, mf, d.string(), "mommat_ks_kpt_",
                                                       vel);
                },
                "mommat_ks_kpt_000002.dat");
        }

        // Short 12-byte header
        {
            const auto d = base_dir / "aims_short_hdr";
            std::filesystem::create_directories(d);
            write_aims_mommat(d / "mommat_ks_kpt_000001.dat", {1, 1, nb, ld, nspin, npol}, {}, 12);
            velocity_matrix_t vel;
            expect_runtime_failure(
                [&] {
                    librpa::reader::read_velocity_aims(self_ctx, mf, d.string(), "mommat_ks_kpt_",
                                                       vel);
                },
                "Truncated 24-byte header");
        }

        // Header field mismatches: ik, n_state_min, n_state_max, ld, n_spin_in, n_pol_dir
        for (const auto &bad_hdr : std::vector<std::vector<std::int32_t>>{
                 {9, 1, nb, ld, nspin, npol},
                 {1, 2, nb, ld, nspin, npol},
                 {1, 1, nb + 1, ld, nspin, npol},
                 {1, 1, nb, ld + 1, nspin, npol},
                 {1, 1, nb, ld, nspin + 1, npol},
                 {1, 1, nb, ld, nspin, 2}})
        {
            const auto d = base_dir / "aims_bad_hdr";
            std::filesystem::remove_all(d);
            std::filesystem::create_directories(d);
            write_aims_mommat(d / "mommat_ks_kpt_000001.dat", bad_hdr, make_payload(0));
            write_aims_mommat(d / "mommat_ks_kpt_000002.dat", {2, 1, nb, ld, nspin, npol},
                              make_payload(1));
            velocity_matrix_t vel;
            expect_runtime_failure(
                [&] {
                    librpa::reader::read_velocity_aims(self_ctx, mf, d.string(), "mommat_ks_kpt_",
                                                       vel);
                },
                "Inconsistent FHI-aims velocity header");
        }

        // Truncated payload
        {
            const auto d = base_dir / "aims_trunc_payload";
            std::filesystem::create_directories(d);
            write_aims_mommat(d / "mommat_ks_kpt_000001.dat", {1, 1, nb, ld, nspin, npol},
                              make_payload(0), 24, 4);
            write_aims_mommat(d / "mommat_ks_kpt_000002.dat", {2, 1, nb, ld, nspin, npol},
                              make_payload(1));
            velocity_matrix_t vel;
            expect_runtime_failure(
                [&] {
                    librpa::reader::read_velocity_aims(self_ctx, mf, d.string(), "mommat_ks_kpt_",
                                                       vel);
                },
                "Truncated FHI-aims velocity payload");
        }

        // Non-finite payload
        {
            const auto d = base_dir / "aims_nan_payload";
            std::filesystem::create_directories(d);
            auto nan_data = make_payload(0);
            nan_data.back() = {1.0, std::numeric_limits<double>::quiet_NaN()};
            write_aims_mommat(d / "mommat_ks_kpt_000001.dat", {1, 1, nb, ld, nspin, npol},
                              nan_data);
            write_aims_mommat(d / "mommat_ks_kpt_000002.dat", {2, 1, nb, ld, nspin, npol},
                              make_payload(1));
            velocity_matrix_t vel;
            expect_runtime_failure(
                [&] {
                    librpa::reader::read_velocity_aims(self_ctx, mf, d.string(), "mommat_ks_kpt_",
                                                       vel);
                },
                "Non-finite entry in FHI-aims velocity file");
        }

        // 3) Multi-rank collective error propagation when only rank 1 sees a corrupt file
        if (comm.nprocs >= 2)
        {
            librpa::Handler h_world(MPI_COMM_WORLD);
            librpa::reader::ReaderState st_world;
            librpa::reader::ReaderContext world_ctx{
                h_world, st_world, {}, {}, librpa_int::MpiCommHandler(MPI_COMM_WORLD, true)};
            const auto rank_dir =
                comm.myid == 1 ? (base_dir / "aims_trunc_payload") : valid_dir;
            velocity_matrix_t vel;
            expect_runtime_failure(
                [&] {
                    librpa::reader::read_velocity_aims(world_ctx, mf, rank_dir.string(),
                                                       "mommat_ks_kpt_", vel);
                },
                comm.myid == 1 ? "Truncated FHI-aims velocity payload"
                               : "read_velocity_aims failed on another MPI rank");
        }
    }

    std::filesystem::remove_all(base_dir);
    librpa_int::global::finalize_global_io();
    librpa_int::global::finalize_global_mpi();
    MPI_Finalize();
    return 0;
}
