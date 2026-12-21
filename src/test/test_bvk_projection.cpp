#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <map>
#include <memory>
#include <type_traits>
#include <vector>

#include "../math/matrix_m.h"
#include "../math/spatial_fft.h"
#include "../utils/constants.h"
#ifdef LIBRPA_USE_LIBRI
#include "librpa_compute.h"
#include "../api/instance_manager.h"
#include "../io/global_io.h"
#include "../mpi/global_mpi.h"
#include "mpi_test_config.h"
#include "testutils.h"
#endif

using namespace librpa_int;

namespace
{
using Z = std::complex<double>;
using Q = Vector3_Order<double>;
using R = Vector3_Order<int>;

const std::vector<std::vector<Q>> meshes{
    // Cancellation of the boundary term, then a nonzero average.
    {{.375,0,0}, {-.375,0,0}, {.125,0,0}, {-.125,0,0}},
    {{1./16,0,0}, {5./16,0,0}, {-7./16,0,0}, {-3./16,0,0}}};

// The local FFT must combine the two half-weight images even without LibRI.
template <class T>
void check_boundary_images(T amplitude)
{
    const T half = amplitude * .5;
    for (const auto &ks : meshes)
    {
        constexpr auto kind = std::is_same_v<T, double> ? SpatialFFT::Kind::real_r_to_q
                                                       : SpatialFFT::Kind::complex_r_to_q;
        SpatialFFT fft(kind, {4,1,1}, Matrix3::IDENTITY, ks);
        std::array<Z, 4> modes;
        fft.r_to_q({{-2,0,0}, {2,0,0}}, std::vector<const T *>{&half, &half},
                   {&modes[0], &modes[1], &modes[2], &modes[3]}, 1, 1.);
        for (std::size_t ik = 0; ik < ks.size(); ++ik)
            assert(std::abs(modes[ik] - amplitude * std::cos(2 * TWO_PI * ks[ik].x)) < 1.e-12);
    }
}

#ifdef LIBRPA_USE_LIBRI
// Identity band wave functions expose the signed AO block in the KS matrix.
void prepare_exx(LibrpaHandler *handler, LibrpaOptions &opts, int spinors)
{
    const auto ds = api::get_dataset_instance(handler);
    ds->pbc.set_latvec({1,0,0, 0,1,0, 0,0,1});
    ds->pbc.set_kgrids_kvec(4, 1, 1, {0,0,0, PI/2,0,0, PI,0,0, -PI/2,0,0});
    ds->atoms.set({0,1}, {{0,0,0}, {0,.25,0}}, ds->pbc.latvec);
    ds->basis_wfc.set(std::vector<std::size_t>{3, 13});
    ds->basis_aux.set(std::vector<std::size_t>{1, 1});
    ds->mf.set(1, 4, 16, 16, spinors);
    for (int ik = 0; ik < 4; ++ik)
    {
        for (int i = 0; i < 16; ++i)
        {
            ds->mf.get_eigenvals()[0](ik, i) = i - .5;
            ds->mf.get_weight()[0](ik, i) = i == 0 ? .5 : 0.;
        }
        for (int s = 0; s < spinors; ++s)
        {
            auto &wfc = ds->mf.get_eigenvectors()[0][s][ik];
            wfc.create(16, 16);
            wfc.zero_out();
            if (s == 0)
                for (int i = 0; i < 16; ++i) wfc(i, i) = 1.;
        }
    }
    ds->scfk_blacs_ctxt.init({1, 1}, ds->comm_h.comm, 4);
    ds->desc_wfc_kb_full = ds->scfk_blacs_ctxt.create_array_desc(16, 16, 16, 16);
    ds->desc_wfc_kb = ds->desc_wfc_kb_full;
    ds->mf_band = ds->mf;
    ds->is_band_data_set = true;
    librpa_init_options(&opts);
    opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
    opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_ON;
    opts.option_bvk_remap = 1;
    librpa_build_exx(handler, &opts);
}

template <class Matrix>
void check_bvk_projection()
{
    const R origin{0,0,0}, next{1,0,0}, edge{-2,0,0};
    std::map<R, Matrix> blocks;
    for (const R &r : {origin, next, edge})
    {
        Matrix &block = blocks[r];
        block = Matrix(3, 13, r.x ? MAJOR::COL : MAJOR::ROW);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 13; ++j)
            {
                block(i,j) = i + j * .2 + r.x;
                if constexpr (std::is_same_v<Matrix, Matz>) block(i,j) += Z(0., i - r.x);
            }
    }
    const Matrix boundary = blocks.at(edge).copy();
    // Build a valid EXX object, then isolate the projection by supplying
    // a known rectangular (0,1) block in just the first spinor channel.
    std::unique_ptr<LibrpaHandler, decltype(&librpa_destroy_handler)> handler(
        librpa_create_handler(MPI_COMM_WORLD), librpa_destroy_handler);
    LibrpaOptions opts;
    prepare_exx(handler.get(), opts, std::is_same_v<Matrix, Matd> ? 1 : 2);
    const auto ds = api::get_dataset_instance(handler.get());
    auto &exx = *ds->p_exx;
    exx.exx_IJR.clear();
    exx.exx_IJR_cplx.clear();
    if constexpr (std::is_same_v<Matrix, Matd>)
        exx.exx_IJR[0][0][0][0][1] = blocks;
    else
        exx.exx_IJR_cplx[0][0][0][0][1] = blocks;

    for (const auto &ks : meshes)
    {
        ds->kfrac_band_list = ks;
        ds->is_band_calc_done = false;
        const int indices[] = {0, 1, 2, 3};
        double diag[4 * 16];
        require_fft_path("exx_projection_fft", [&] {
            librpa_get_exx_pot_band_k(handler.get(), &opts, 1, 4, indices, 0, 16, diag);
        });
        for (int ik = 0; ik < 4; ++ik)
        {
            const double angle = TWO_PI * ks[ik].x;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 13; ++j)
                {
                    assert(blocks.at(edge)(i,j) == boundary(i,j));
                    const Z average = std::cos(2 * angle) * boundary(i,j);
                    const Z ref = blocks.at(origin)(i,j) + std::polar(1., angle) * blocks.at(next)(i,j)
                                + average;
                    assert(std::abs(exx.exx_KS.at(0).at(ik)(i, 3 + j) + ref) < 1.e-12);
                }
        }
    }
}
#endif
}  // namespace

int main(int argc, char **argv)
{
    check_boundary_images(1.5);
    check_boundary_images(Z(1., -.5));
#ifdef LIBRPA_USE_LIBRI
    int provided;
    MPI_Init_thread(&argc, &argv, LIBRPA_MPI_THREAD_LEVEL, &provided);
    global::init_global_mpi(MPI_COMM_WORLD);
    global::init_global_io(false, "stdout", false);
    check_bvk_projection<Matd>();
    check_bvk_projection<Matz>();
    global::finalize_global_io();
    global::finalize_global_mpi();
    MPI_Finalize();
#endif
    std::cout << "BvK boundary-image projection passed\n";
}
