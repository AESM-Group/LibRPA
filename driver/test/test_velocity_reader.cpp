#include "../read_data.h"
#include "../driver.h"
#include "../reader/read_data.h"

#include "../../include/librpa_global.h"
#include "../../src/api/dataset.h"
#include "../../src/api/dataset_helper.h"
#include "../../src/api/instance_manager.h"
#include "../../src/io/global_io.h"
#include "../../src/mpi/collective_stage.h"
#include "../../src/mpi/global_mpi.h"
#include "../../src/utils/constants.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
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
    librpa_init_global(LIBRPA_SWITCH_OFF, "stdout", LIBRPA_SWITCH_OFF);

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

    // 4) Production bundle-reader path (read_headwing_input) with interband_velocity=0
    //    and a paired sign-flipped PyATB bundle must arm has_reference_wfc and
    //    align option-3 QSGW velocity and wing traces to the canonical frame.
#ifdef LIBRPA_USE_LIBRI
    {
        constexpr int nb = 3;
        const double lat[9] = {6.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 6.0};
        const double gx = librpa_int::TWO_PI / 6.0;
        const double rec[9] = {gx, 0.0, 0.0, 0.0, gx, 0.0, 0.0, 0.0, gx};
        const double scale = librpa_int::HA2EV / librpa_int::ANG2BOHR;

        auto write_bundle = [&](const std::filesystem::path &root, bool flip_sign)
        {
            const auto bdir = root / "pyatb_librpa_df";
            std::filesystem::create_directories(bdir);
            {
                std::ofstream f(bdir / "k_path_info");
                f << nb << " " << nb << " 1 1\n0.0 0.0 0.0\n";
            }
            {
                std::ofstream f(bdir / "band_out");
                f << "1\n1\n" << nb << "\n" << nb << "\n0.0\n";
                f << "1 1\n";
                f << "1 2.0 -0.6 " << (-0.6 * librpa_int::HA2EV) << "\n";
                f << "2 0.0 0.4 " << (0.4 * librpa_int::HA2EV) << "\n";
                f << "3 0.0 2.4 " << (2.4 * librpa_int::HA2EV) << "\n";
            }
            {
                std::ofstream f(bdir / "KS_eigenvector_0.txt");
                f << "1\n" << std::setprecision(17);
                for (int iw = 0; iw < nb; ++iw)
                    for (int ib = 0; ib < nb; ++ib)
                    {
                        double val = (iw == ib) ? 1.0 : 0.0;
                        if (flip_sign && iw == 1 && ib == 1) val = -1.0;
                        f << val << " 0.0\n";
                    }
            }
            {
                std::ofstream f(bdir / "velocity_matrix");
                f << "1\n1\n" << nb << "\n" << nb << "\n" << std::setprecision(17);
                const double sgn = flip_sign ? -1.0 : 1.0;
                for (int alpha = 1; alpha <= 3; ++alpha)
                {
                    f << alpha << " 1 1\n";
                    for (int i = 0; i < nb; ++i)
                        for (int j = 0; j < nb; ++j)
                        {
                            std::complex<double> v{0.0, 0.0};
                            if (i == 0 && j == 0) v = 0.11 * alpha;
                            else if (i == 1 && j == 1) v = -0.07 * alpha;
                            else if (i == 2 && j == 2) v = 0.05 * alpha;
                            else if (i == 0 && j == 1) v = {0.0, -0.04 * alpha * sgn};
                            else if (i == 1 && j == 0) v = {0.0, +0.04 * alpha * sgn};
                            v *= scale;
                            f << v.real() << " " << v.imag() << "\n";
                        }
                }
            }
        };

        const auto bundle_base = base_dir / "bundle_canonical";
        const auto bundle_flip = base_dir / "bundle_flipped";
        if (comm.is_root())
        {
            write_bundle(bundle_base, false);
            write_bundle(bundle_flip, true);
        }
        comm.barrier();
        // Broadcast canonical root directory so all ranks read the same bundle.
        int bbase_len = comm.is_root() ? static_cast<int>(bundle_base.string().size()) : 0;
        int bflip_len = comm.is_root() ? static_cast<int>(bundle_flip.string().size()) : 0;
        MPI_Bcast(&bbase_len, 1, MPI_INT, 0, comm.comm);
        MPI_Bcast(&bflip_len, 1, MPI_INT, 0, comm.comm);
        std::string bbase_str(static_cast<std::size_t>(bbase_len), '\0');
        std::string bflip_str(static_cast<std::size_t>(bflip_len), '\0');
        if (comm.is_root())
        {
            bbase_str = bundle_base.string();
            bflip_str = bundle_flip.string();
        }
        MPI_Bcast(bbase_str.data(), bbase_len, MPI_CHAR, 0, comm.comm);
        MPI_Bcast(bflip_str.data(), bflip_len, MPI_CHAR, 0, comm.comm);

        auto run_bundle_qsgw = [&](const std::string &dir_str)
        {
            driver::h.free();
            driver::h.init(MPI_COMM_WORLD);
            driver::driver_params = driver::DriverParams();
            driver::driver_params.input_preset = "abacus";
            driver::driver_params.use_spinor_wfc = false;
            driver::opts = librpa::Options();
            driver::opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
            driver::opts.tfgrids_type = LIBRPA_TFGRID_MINIMAX;
            driver::opts.nfreq = 6;
            driver::opts.replace_w_head = LIBRPA_SWITCH_ON;
            driver::opts.option_dielect_func = 3;
            driver::opts.use_shrink_abfs = LIBRPA_SWITCH_OFF;
            driver::opts.use_shrink_chi = LIBRPA_SWITCH_OFF;

            driver::h.set_scf_dimension(1, 1, nb, nb, 1);
            driver::h.set_ao_basis_wfc({nb}, {{0, 0, 0}});
            driver::h.set_ao_basis_aux({2}, {{0, 0}});
            driver::h.set_latvec_and_G(lat, rec);
            driver::h.set_atoms({0}, {0.0, 0.0, 0.0});
            driver::h.set_kgrids_kvec(1, 1, 1, {0.0, 0.0, 0.0});
            const double wg[nb] = {2.0, 0.0, 0.0}, ekb[nb] = {-0.6, 0.4, 2.4};
            const std::complex<double> wfc[nb * nb] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
            driver::h.set_wg_ekb_efermi(1, 1, nb, wg, ekb, 0.0);
            driver::h.set_wfc_packed(0, 0, nb, nb, wfc);

            auto ds = librpa_int::api::get_dataset_instance(driver::h.get_c_handler());
            librpa_int::initialize_ds_atpairs_local(*ds, LIBRPA_ROUTING_LIBRI);
            if (comm.is_root())
            {
                std::vector<double> cs(nb * nb * 2, 0.0);
                for (int i = 0; i != nb; ++i)
                    for (int j = 0; j != nb; ++j)
                    {
                        cs[(i * nb + j) * 2 + 0] = i == j ? 0.05 : 0.04;
                        cs[(i * nb + j) * 2 + 1] = i == j ? 0.02 : -0.025;
                    }
                const int origin[3] = {0, 0, 0};
                driver::h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, 0, 0, nb, nb, 2, origin, cs.data());
            }
            if (std::find(ds->atpairs_local.begin(), ds->atpairs_local.end(),
                          librpa_int::atpair_t{0, 0}) != ds->atpairs_local.end())
            {
                const std::complex<double> vq[4] = {1.6, 0.2, 0.2, 1.1};
                driver::h.set_aux_bare_coulomb_k_atom_pair_packed(0, 0, 0, 2, 2, vq, 0.0);
                driver::h.set_aux_cut_coulomb_k_atom_pair_packed(0, 0, 0, 2, 2, vq, 0.0);
            }

            LibrpaQsgwControls controls;
            librpa_init_qsgw_controls(&controls);
            controls.min_iterations = 1;
            controls.max_iterations = 1;
            controls.cut_mode = 0;
            controls.update_hartree = 0;
            controls.export_hamiltonian = 0;
            controls.output_qp = 0;
            controls.output_matrices = 1;
            controls.interband_velocity = 0;
            controls.velocity_mode = "rotate_reference";
            controls.checkpoint_file = "none";

            auto task = driver::h.create_qsgw_task(driver::opts, controls);
            librpa_prepare_qsgw_task(task.get());

            // Production bundle-reader installation step: sets has_reference_wfc = true.
            read_headwing_input(dir_str, true);
            assert(ds->p_headwing && ds->p_headwing->has_reference_wfc);

            std::vector<double> vxc_ri(nb * nb * 2, 0.0);
            for (int i = 0; i != nb; ++i)
                for (int j = 0; j != nb; ++j)
                    vxc_ri[2 * (i * nb + j)] = i == j ? -0.20 + 0.05 * i : 0.03;
            const LibrpaQsgwMatrix vxc_view{0, 0, nb, 1, vxc_ri.data()};
            LibrpaQsgwInput input{};
            input.n_vxc = 1;
            input.vxc = &vxc_view;
            librpa_set_qsgw_input(task.get(), comm.is_root() ? &input : nullptr);

            std::string trace;
            librpa_set_qsgw_output_sink(
                task.get(),
                [](const LibrpaQsgwOutput *event, void *ctx) -> int
                {
                    if (event && event->kind == LIBRPA_QSGW_MATRICES && event->text)
                        static_cast<std::string *>(ctx)->append(event->text, event->text_size);
                    return 0;
                },
                &trace);
            librpa_run_qsgw_task(task.get());
            driver::h.free();
            return trace;
        };

        const std::string canonical_trace = run_bundle_qsgw(bbase_str);
        const std::string flipped_trace = run_bundle_qsgw(bflip_str);
        librpa_int::collective_all_stage(
            comm, "Production bundle reader sign-flip check",
            [&]
            {
                if (!comm.is_root()) return;
                auto extract = [](const std::string &txt, const std::string &comp)
                {
                    std::map<std::tuple<int, int, int>, std::complex<double>> vals;
                    std::istringstream in(txt);
                    std::string line;
                    while (std::getline(in, line))
                    {
                        if (line.empty() || line[0] == '#') continue;
                        std::istringstream ls(line);
                        int iter = 0, ch = 0, sp = 0, kp = 0, fi = 0, r = 0, c = 0;
                        std::string name;
                        double freq = 0.0, re = 0.0, im = 0.0;
                        if (!(ls >> iter >> ch >> name >> sp >> kp >> fi >> freq >> r >> c >> re >> im))
                            throw std::runtime_error("Malformed QSGW trace row");
                        if (!std::isfinite(re) || !std::isfinite(im))
                            throw std::runtime_error("Non-finite QSGW trace entry");
                        if (iter == 1 && name == comp) vals[{fi, r, c}] = {re, im};
                    }
                    return vals;
                };
                const auto v_ref = extract(canonical_trace, "head_velocity_0");
                const auto v_flp = extract(flipped_trace, "head_velocity_0");
                const auto w_ref = extract(canonical_trace, "wing_auxiliary");
                const auto w_flp = extract(flipped_trace, "wing_auxiliary");
                assert(v_ref.size() == 9 && v_flp.size() == 9 && !w_ref.empty() &&
                       w_ref.size() == w_flp.size());
                assert(std::abs(v_flp.at({-1, 0, 0}) - 0.11) < 1e-12);
                assert(std::abs(v_flp.at({-1, 1, 1}) - (-0.07)) < 1e-12);
                assert(std::abs(v_flp.at({-1, 2, 2}) - 0.05) < 1e-12);
                assert(std::abs(v_flp.at({-1, 0, 1}) - std::complex<double>(0.0, -0.04)) < 1e-12);
                for (const auto &[key, val] : v_ref)
                    assert(std::abs(val - v_flp.at(key)) < 1e-12);
                for (const auto &[key, val] : w_ref)
                    assert(std::abs(val - w_flp.at(key)) < 1e-12);
            });
    }
#endif

    comm.barrier();
    std::filesystem::remove_all(base_dir);
    librpa_finalize_global();
    MPI_Finalize();
    return 0;
}
