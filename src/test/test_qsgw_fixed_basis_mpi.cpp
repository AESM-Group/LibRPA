#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cassert>
#include <cmath>
#include <complex>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../core/qsgw/checkpoint.h"
#include "../core/qsgw/fixed_basis.h"
#include "../core/qsgw/vxc_projection.h"
#include "../io/global_io.h"
#include "../mpi/collective_stage.h"
#include "../mpi/global_mpi.h"
#include "librpa_compute.h"
#include "librpa_global.h"
#include "librpa_handler.h"
#include "librpa_input.h"
#include "librpa_options.h"
#include "test_qsgw_fixed_basis_helpers.h"

using librpa_int::ComplexMatrix;
using librpa_int::cplxdb;
using librpa_int::MeanField;
using librpa_int::global::finalize_global_io;
using librpa_int::global::finalize_global_mpi;
using librpa_int::global::init_global_io;
using librpa_int::global::init_global_mpi;
using librpa_int::global::mpi_comm_global_h;
using librpa_int::global::myid_global;
using librpa_int::global::size_global;
using librpa_int::qsgw::align_distributed_velocity_to_reference_wfc;
using librpa_int::qsgw::VelocityMatrix;

namespace
{

void initialize_velocity(VelocityMatrix& velocity, const int kpoints, const int states)
{
    velocity.assign(1, {});
    velocity[0].assign(kpoints, {});
    for (int kpoint = 0; kpoint < kpoints; ++kpoint)
    {
        velocity[0][kpoint].assign(3, ComplexMatrix(states, states));
    }
}

void assert_close(const cplxdb actual, const cplxdb expected, const double tolerance = 1.0e-12)
{
    assert(std::abs(actual - expected) < tolerance);
}

void assert_velocity_equal(const VelocityMatrix& actual, const VelocityMatrix& expected)
{
    assert(actual.size() == expected.size());
    for (std::size_t spin = 0; spin < actual.size(); ++spin)
    {
        assert(actual[spin].size() == expected[spin].size());
        for (std::size_t kpoint = 0; kpoint < actual[spin].size(); ++kpoint)
        {
            assert(actual[spin][kpoint].size() == expected[spin][kpoint].size());
            for (std::size_t direction = 0; direction < actual[spin][kpoint].size(); ++direction)
            {
                const auto& lhs = actual[spin][kpoint][direction];
                const auto& rhs = expected[spin][kpoint][direction];
                assert(lhs.nr == rhs.nr);
                assert(lhs.nc == rhs.nc);
                for (int row = 0; row < lhs.nr; ++row)
                {
                    for (int column = 0; column < lhs.nc; ++column)
                    {
                        assert_close(lhs(row, column), rhs(row, column));
                    }
                }
            }
        }
    }
}

void test_distributed_velocity_basis_alignment()
{
    assert(size_global == 4);
    constexpr int states = 2;
    const int kpoints = size_global;
    MeanField reference(1, kpoints, states, states, 1);
    MeanField distributed_basis(1, kpoints, states, states, 1);
    VelocityMatrix expected_velocity;
    VelocityMatrix source_velocity;
    initialize_velocity(expected_velocity, kpoints, states);

    for (int kpoint = 0; kpoint < kpoints; ++kpoint)
    {
        ComplexMatrix identity(states, states);
        identity.set_as_identity_matrix();
        reference.get_eigenvectors()[0][0][kpoint] = identity;

        const std::vector<cplxdb> phases{std::polar(1.0, 0.2 * (kpoint + 1)),
                                         std::polar(1.0, -0.3 * (kpoint + 1))};
        if (kpoint % size_global == myid_global)
        {
            ComplexMatrix phased = identity;
            for (int band = 0; band < states; ++band)
            {
                for (int ao = 0; ao < states; ++ao)
                {
                    phased(band, ao) *= phases[static_cast<std::size_t>(band)];
                }
            }
            distributed_basis.get_eigenvectors()[0][0][kpoint] = std::move(phased);
        }

        for (int direction = 0; direction < 3; ++direction)
        {
            auto& matrix = expected_velocity[0][kpoint][direction];
            matrix(0, 0) = 0.5 + kpoint + direction;
            matrix(1, 1) = -0.25 - 0.1 * kpoint;
            matrix(0, 1) = cplxdb(0.2 + 0.01 * kpoint, 0.3 + 0.02 * direction);
            matrix(1, 0) = std::conj(matrix(0, 1));
        }
    }

    source_velocity = expected_velocity;
    for (int kpoint = 0; kpoint < kpoints; ++kpoint)
    {
        const std::vector<cplxdb> phases{std::polar(1.0, 0.2 * (kpoint + 1)),
                                         std::polar(1.0, -0.3 * (kpoint + 1))};
        for (int direction = 0; direction < 3; ++direction)
        {
            for (int row = 0; row < states; ++row)
            {
                for (int column = 0; column < states; ++column)
                {
                    source_velocity[0][kpoint][direction](row, column) =
                        std::conj(phases[static_cast<std::size_t>(row)]) *
                        expected_velocity[0][kpoint][direction](row, column) *
                        phases[static_cast<std::size_t>(column)];
                }
            }
        }
    }

    const auto alignment = align_distributed_velocity_to_reference_wfc(
        distributed_basis, reference, source_velocity, mpi_comm_global_h);
    assert(alignment.maximum_relative_wfc_residual < 1.0e-14);
    assert(alignment.maximum_unitarity_residual < 1.0e-14);
    assert(alignment.maximum_transform_deviation_from_identity > 0.1);
    assert_velocity_equal(source_velocity, expected_velocity);

    MeanField missing_basis = distributed_basis;
    if (myid_global == 0)
    {
        missing_basis.get_eigenvectors()[0][0].erase(0);
    }
    VelocityMatrix untouched = expected_velocity;
    bool threw = false;
    try
    {
        (void)align_distributed_velocity_to_reference_wfc(missing_basis, reference, untouched,
                                                          mpi_comm_global_h);
    }
    catch (const std::invalid_argument&)
    {
        threw = true;
    }
    assert(threw);
    assert_velocity_equal(untouched, expected_velocity);
}

void test_task_run_ao_vxc_checkpoint_context_wiring()
{
    const auto& comm = mpi_comm_global_h;
    const auto run_restart = [&](const int n_aos, const std::vector<double>& wfc_ri,
                                 const librpa_int::Matz& v_saved_proj,
                                 const librpa_int::Matz& v_input_ao,
                                 const bool simulate_pre_blas_legacy_file,
                                 const std::string& expected_message_substring)
    {
        std::filesystem::path dir;
        librpa_int::collective_all_stage(
            comm, "Create QSGW fixed-basis checkpoint test directory",
            [&]
            {
                if (!comm.is_root()) return;
                const auto base = std::filesystem::temp_directory_path();
                for (std::size_t i = 0;; ++i)
                {
                    const auto candidate =
                        base / ("librpa_test_qsgw_task_ao_ckpt_" + std::to_string(i));
                    if (std::filesystem::create_directory(candidate))
                    {
                        dir = candidate;
                        return;
                    }
                }
            });
        int path_len = comm.is_root() ? static_cast<int>(dir.string().size()) : 0;
        comm.bcast(&path_len, 1, 0);
        std::string dir_str(static_cast<std::size_t>(path_len), '\0');
        if (comm.is_root()) dir_str = dir.string();
        MPI_Bcast(dir_str.data(), path_len, MPI_CHAR, 0, comm.comm);
        dir = dir_str;
        const auto ckpt_path = dir / "checkpoint.bin";

        // Keep collective synchronization out of exception-driven cleanup.
        struct DirGuard
        {
            bool is_root;
            std::filesystem::path p;
            ~DirGuard()
            {
                if (is_root && !p.empty())
                {
                    std::error_code ec;
                    std::filesystem::remove_all(p, ec);
                }
            }
        } guard{comm.is_root(), dir};

        std::unique_ptr<LibrpaHandler, decltype(&librpa_destroy_handler)> h(
            librpa_create_handler(comm.comm), librpa_destroy_handler);
        librpa_set_scf_dimension(h.get(), 1, 1, 2, n_aos, 1);
        const double wg[2] = {2.0, 0.0};
        const double ekb[2] = {-0.5, 0.5};
        librpa_set_wg_ekb_efermi(h.get(), 1, 1, 2, wg, ekb, 0.0);
        librpa_set_wfc_packed(h.get(), 0, 0, 2, n_aos, wfc_ri.data());
        const std::size_t nbs[1] = {static_cast<std::size_t>(n_aos)};
        librpa_set_ao_basis_wfc(h.get(), 1, nbs);
        librpa_set_ao_basis_aux(h.get(), 1, nbs);
        const double L = 4.0, G = 6.283185307179586476925286766559 / L;
        const double lat[9] = {L, 0, 0, 0, L, 0, 0, 0, L};
        const double rec[9] = {G, 0, 0, 0, G, 0, 0, 0, G};
        librpa_set_latvec_and_G(h.get(), lat, rec);
        const int types[1] = {0};
        const double pos[3] = {0.0, 0.0, 0.0};
        librpa_set_atoms(h.get(), 1, types, pos);
        const double kvec[3] = {0.0, 0.0, 0.0};
        const double kweight[1] = {1.0};
        librpa_set_kgrids_kvec(h.get(), 1, 1, 1, 1, kvec, kweight);

        librpa_int::collective_all_stage(
            comm, "Write QSGW fixed-basis checkpoint fixture",
            [&]
            {
                if (!comm.is_root()) return;
                MeanField ref(1, 1, 2, n_aos, 1);
                ref.get_eigenvals()[0](0, 0) = -0.5;
                ref.get_eigenvals()[0](0, 1) = 0.5;
                ref.get_weight()[0](0, 0) = 2.0;
                ref.get_weight()[0](0, 1) = 0.0;
                ref.get_efermi() = 0.0;
                ComplexMatrix wfc(2, n_aos);
                for (int b = 0; b < 2; ++b)
                    for (int a = 0; a < n_aos; ++a)
                        wfc(b, a) =
                            cplxdb(wfc_ri[2 * (b * n_aos + a)], wfc_ri[2 * (b * n_aos + a) + 1]);
                ref.get_eigenvectors()[0][0][0] = wfc;

                const std::vector<librpa_int::Vector3_Order<double>> kpts{{0.0, 0.0, 0.0}};
                const std::vector<librpa_int::Vector3_Order<double>> band_kpts;
                const std::vector<double> kw{1.0};
                librpa_int::qsgw::SpinKMatrixMap vxc_map, empty_map, ham_map;
                vxc_map[0][0] = v_saved_proj;
                librpa_int::Matz ham(2, 2, librpa_int::MAJOR::ROW);
                ham(0, 0) = -0.5;
                ham(1, 1) = 0.5;
                ham_map[0][0] = ham;
                librpa_int::qsgw::IterationSummary summary;
                summary.iteration = 1;
                summary.beta = 1.0;
                const librpa_int::qsgw::CheckpointContext wctx{
                    ref, nullptr, kpts, band_kpts, kw, vxc_map, empty_map, 0, 10,
                    2.0 / 27.211386245988, 1.0, 6, 0};
                librpa_int::qsgw::write_qsgw_checkpoint(ckpt_path.string(), wctx, summary, ref,
                                                        nullptr, ham_map, empty_map);
                if (simulate_pre_blas_legacy_file)
                    librpa_int::qsgw::test_helpers::strip_vxc_projection_tag(ckpt_path);
            });
        comm.barrier();

        LibrpaOptions opts;
        librpa_init_options(&opts);
        opts.parallel_routing = LIBRPA_ROUTING_AUTO;
        opts.nfreq = 6;
        opts.replace_w_head = LIBRPA_SWITCH_OFF;

        LibrpaQsgwControls controls;
        librpa_init_qsgw_controls(&controls);
        controls.min_iterations = 1;
        controls.max_iterations = 1;
        controls.update_hartree = 0;
        controls.export_hamiltonian = 0;
        controls.output_qp = 0;
        controls.checkpoint_file = "none";
        const std::string restart_str = ckpt_path.string();
        controls.restart_file = restart_str.c_str();

        std::vector<double> v_ao_ri(static_cast<std::size_t>(2 * n_aos * n_aos), 0.0);
        for (int r = 0; r < n_aos; ++r)
            for (int c = 0; c < n_aos; ++c)
            {
                const auto z = v_input_ao(r, c);
                v_ao_ri[2 * (r * n_aos + c)] = z.real();
                v_ao_ri[2 * (r * n_aos + c) + 1] = z.imag();
            }
        LibrpaQsgwMatrix vxc_view{0, 0, n_aos, 1, v_ao_ri.data()};
        LibrpaQsgwInput input{};
        input.n_vxc = 1;
        input.vxc = &vxc_view;
        input.vxc_in_ao_basis = 1;

        std::unique_ptr<LibrpaQsgwTask, decltype(&librpa_delete_qsgw_task)> task(
            librpa_create_qsgw_task(h.get(), &opts, &controls), librpa_delete_qsgw_task);
        librpa_prepare_qsgw_task(task.get());
        librpa_set_qsgw_input(task.get(), comm.is_root() ? &input : nullptr);

        std::string message;
        try
        {
            librpa_run_qsgw_task(task.get());
        }
        catch (const std::exception& error)
        {
            message = error.what();
        }
        int matched = 0;
        if (comm.is_root())
            matched = message.find(expected_message_substring) != std::string::npos ? 1 : 0;
        else
            matched = message.find("QSGW checkpoint restore failed on root") != std::string::npos
                          ? 1
                          : 0;
        int all_matched = 0;
        comm.allreduce(&matched, &all_matched, 1, MPI_MIN);
        assert(all_matched == 1);
        comm.barrier();
    };

    // 1. Genuine pre-BLAS legacy-order AO checkpoint passes read_qsgw_checkpoint via Task::run()
    //    wiring and reaches the post-restore qsgw_max_iter check.
    {
        const double p[4] = {256.0, 0.5, -256.0, 0.0};
        const double q[4] = {0.0, 0.0, 0.0, 1.0};
        std::vector<double> wfc_ri(16, 0.0);
        for (int a = 0; a < 4; ++a)
        {
            wfc_ri[2 * a] = p[a];
            wfc_ri[2 * (4 + a)] = q[a];
        }
        librpa_int::Matz v_ao(4, 4, librpa_int::MAJOR::ROW);
        for (int i = 0; i < 4; ++i) v_ao(i, i) = -1.0;
        const double s13 = 1.0 - 3.0 * std::ldexp(1.0, -19);
        v_ao(0, 2) = v_ao(2, 0) = -s13;
        v_ao(1, 1) = -1.0 - std::ldexp(1.0, -37);

        MeanField ref(1, 1, 2, 4, 1);
        ComplexMatrix cm(2, 4);
        for (int a = 0; a < 4; ++a)
        {
            cm(0, a) = p[a];
            cm(1, a) = q[a];
        }
        ref.get_eigenvectors()[0][0][0] = cm;
        librpa_int::Matz legacy_vxc(2, 2, librpa_int::MAJOR::ROW);
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 2; ++c)
                legacy_vxc(r, c) =
                    librpa_int::qsgw::project_vxc_nao_entry_legacy_order(v_ao, ref, 0, 0, r, c);
        run_restart(4, wfc_ri, legacy_vxc, v_ao, true,
                    "qsgw_max_iter must exceed the checkpoint's completed iteration");
        // Newly written (+1000) checkpoints must not fall back to legacy loop order.
        run_restart(4, wfc_ri, legacy_vxc, v_ao, false,
                    "checkpoint reference or update settings differ");
    }

    // 2. Mixed-order AO checkpoint is rejected by Task::run() before post-restore logic.
    {
        const auto fx = librpa_int::qsgw::test_helpers::build_mixed_order_ao_fixture();
        const librpa_int::Matz old_proj =
            librpa_int::qsgw::project_vxc_nao_to_fixed_basis(fx.v_old, fx.reference, 0, 0);
        run_restart(8, fx.wfc_ri, old_proj, fx.v_new, true,
                    "checkpoint reference or update settings differ");
        run_restart(8, fx.wfc_ri, old_proj, fx.v_new, false,
                    "checkpoint reference or update settings differ");
    }
}

}  // namespace

int main(int argc, char* argv[])
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    librpa_init_global(LIBRPA_SWITCH_OFF, "stdout", LIBRPA_SWITCH_OFF);

    test_distributed_velocity_basis_alignment();
    test_task_run_ao_vxc_checkpoint_context_wiring();

    librpa_finalize_global();
    MPI_Finalize();
    return 0;
}
