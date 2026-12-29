#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "librpa.hpp"
#include "librpa_compute.h"
#include "librpa_handler.h"
#include "librpa_input.h"
#include "librpa_options.h"
#include "../api/dataset_helper.h"
#include "../api/hartree_input.h"
#include "../api/instance_manager.h"
#include "../api/qsgw_helper.h"
#include "../core/hartree.h"
#include "../io/global_io.h"
#include "../mpi/global_mpi.h"

using namespace librpa_int;

namespace
{
constexpr double two_pi = 6.283185307179586476925286766559;
constexpr int nk = 3, nao = 3, naux = 3;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

double matrix_error(const Matz& a, const Matz& b)
{
    double error = 0.0;
    for (int i = 0; i != a.nr(); ++i)
        for (int j = 0; j != a.nc(); ++j) error = std::max(error, std::abs(a(i, j) - b(i, j)));
    return error;
}

struct Fixture
{
    AtomicBasis ao{std::vector<std::size_t>{2, 1}};
    AtomicBasis aux{std::vector<std::size_t>{1, 2}};
    PeriodicBoundaryData pbc;
    Cs_LRI all_cs;
    Matz metric{naux, naux, MAJOR::COL};
    std::vector<Matz> density;

    explicit Fixture(double shift)
    {
        pbc.set_latvec({1, 0, 0, 0, 1, 0, 0, 0, 1});
        std::vector<double> kvecs;
        for (int k = 0; k != nk; ++k)
        {
            kvecs.push_back(two_pi * static_cast<double>(k) / nk);
            kvecs.push_back(0.0);
            kvecs.push_back(0.0);
        }
        pbc.set_kgrids_kvec(nk, 1, 1, kvecs);
        // The general PBC setter currently accepts only an unshifted mesh.
        // Supply the shifted fractional coordinates directly to exercise the
        // core adapter's twist handling without changing that public setter.
        for (auto& k : pbc.kfrac_list) k.x += shift;
        // Nonseparable, unequal atom dimensions and raw R outside the BvK box
        // distinguish endpoint transposes, phase signs and periodic image sums.
        for (int i = 0; i != 2; ++i)
            for (int j = 0; j != 2; ++j)
                for (int r = -4; r <= 4; ++r)
                {
                    RI::Tensor<double> block(
                        {aux.get_atom_nb(i), ao.get_atom_nb(i), ao.get_atom_nb(j)});
                    for (std::size_t p = 0; p != block.shape[0]; ++p)
                        for (std::size_t a = 0; a != block.shape[1]; ++a)
                            for (std::size_t b = 0; b != block.shape[2]; ++b)
                                block(p, a, b) = 0.12 *
                                                 std::sin(0.41 + 0.73 * i + 0.31 * j + 0.57 * p +
                                                          0.23 * a + 0.87 * b + 0.46 * r) /
                                                 (1.0 + r * r);
                    all_cs.data_libri[i][{j, {r, 0, 0}}] = std::move(block);
                }
        for (int p = 0; p != naux; ++p)
            for (int q = 0; q != naux; ++q)
                metric(p, q) = (p == q ? 1.3 + 0.4 * p : 0.11 * (1 + p + q));
        const double weights[nk] = {0.2, 0.3, 0.5};
        for (int k = 0; k != nk; ++k)
        {
            Matz d(nao, nao, MAJOR::COL);
            // Trace-zero signed density differences with nonzero complex
            // offdiagonal entries at every k; no time-reversal assumption.
            for (int a = 0; a != nao; ++a)
                for (int b = 0; b != nao; ++b)
                {
                    const cplxdb u = std::polar(1.0 / std::sqrt(3.0), 0.39 * (k + 1) * (a - b));
                    const cplxdb v = std::polar(1.0 / std::sqrt(3.0), 0.71 * (k + 2) * (a - b));
                    d(a, b) = weights[k] * (u - v);
                }
            density.push_back(std::move(d));
        }
    }

    Cs_LRI distributed_cs(const MpiCommHandler& comm) const
    {
        Cs_LRI cs;
        int block = 0;
        for (const auto& i : all_cs.data_libri)
            for (const auto& jr : i.second)
            {
                if (block % comm.nprocs == comm.myid) cs.data_libri[i.first][jr.first] = jr.second;
                ++block;
            }
        return cs;
    }
};

// Independent finite-supercell AO oracle.  Explicitly builds an AO-pair
// product tensor, a dense four-AO ERI, contracts the real-space density, then
// Bloch-transforms the resulting operator.  No LibRI Fourier/contraction helper
// is used.  The prescribed RI C/V model is the input: this checks exact RI
// algebra and normalization, not the physical accuracy of a fitted RI basis.
std::vector<Matz> finite_supercell_reference(const Fixture& f)
{
    constexpr int n = nao * nk, m = naux * nk;
    const auto pair_index = [](int p, int a, int b) { return (p * n + a) * n + b; };
    std::vector<cplxdb> product(m * n * n, 0.0);
    const double shift = f.pbc.kfrac_list[0].x;
    for (const auto& i : f.all_cs.data_libri)
        for (const auto& jr : i.second)
        {
            const int j = jr.first.first, r = jr.first.second[0];
            const auto& c = jr.second;
            for (int cell = 0; cell != nk; ++cell)
            {
                const int other = ((cell + r) % nk + nk) % nk;
                // Finite twisted boundary condition for a shifted mesh.
                const cplxdb winding = std::polar(1.0, two_pi * shift * (r - other + cell));
                for (std::size_t p = 0; p != c.shape[0]; ++p)
                    for (std::size_t a = 0; a != c.shape[1]; ++a)
                        for (std::size_t b = 0; b != c.shape[2]; ++b)
                        {
                            const int pp = cell * naux + f.aux.get_global_index(i.first, p);
                            const int aa = cell * nao + f.ao.get_global_index(i.first, a);
                            const int bb = other * nao + f.ao.get_global_index(j, b);
                            product[pair_index(pp, aa, bb)] += winding * c(p, a, b);
                            product[pair_index(pp, bb, aa)] += std::conj(winding) * c(p, a, b);
                        }
            }
        }
    const auto eri_index = [](int a, int b, int c, int d) { return ((a * n + b) * n + c) * n + d; };
    std::vector<cplxdb> eri(n * n * n * n, 0.0);
    for (int a = 0; a != n; ++a)
        for (int b = 0; b != n; ++b)
            for (int c = 0; c != n; ++c)
                for (int d = 0; d != n; ++d)
                    for (int p = 0; p != m; ++p)
                        for (int q = 0; q != m; ++q)
                            eri[eri_index(a, b, c, d)] +=
                                product[pair_index(p, a, b)] *
                                (f.metric(p % naux, q % naux) / static_cast<double>(nk)) *
                                product[pair_index(q, c, d)];
    Matz real_density(n, n, MAJOR::ROW), h(n, n, MAJOR::ROW);
    for (int a = 0; a != n; ++a)
        for (int b = 0; b != n; ++b)
            for (int k = 0; k != nk; ++k)
                real_density(a, b) +=
                    f.density[k](a % nao, b % nao) *
                    std::polar(1.0, two_pi * f.pbc.kfrac_list[k].x * (a / nao - b / nao));
    for (int a = 0; a != n; ++a)
        for (int b = 0; b != n; ++b)
            for (int c = 0; c != n; ++c)
                for (int d = 0; d != n; ++d)
                    h(a, b) += eri[eri_index(a, b, c, d)] * real_density(d, c);
    std::vector<Matz> result;
    for (int k = 0; k != nk; ++k)
    {
        Matz hk(nao, nao, MAJOR::COL);
        for (int a = 0; a != n; ++a)
            for (int b = 0; b != n; ++b)
                hk(a % nao, b % nao) +=
                    h(a, b) *
                    std::polar(1.0 / nk, two_pi * f.pbc.kfrac_list[k].x * (b / nao - a / nao));
        result.push_back(std::move(hk));
    }
    return result;
}

// Explicit four-AO integrals between an arbitrary bra Bloch pair and each
// integration-mesh ket pair. This does not use the kernel's auxiliary charge
// or its backprojection. Physical unwrapped translations enter before forming
// the four-index integral, so folding R incorrectly changes the off-mesh oracle.
std::vector<Matz> arbitrary_k_eri_reference(const Fixture& f,
                                            const std::vector<Vector3_Order<double>>& targets)
{
    const auto pair_at = [&](const Vector3_Order<double>& k)
    {
        std::vector<cplxdb> q(naux * nao * nao, 0.0);
        for (const auto& i : f.all_cs.data_libri)
            for (const auto& jr : i.second)
            {
                const auto& c = jr.second;
                const auto& r = jr.first.second;
                const cplxdb phase =
                    std::polar(1.0, two_pi * (k.x * r[0] + k.y * r[1] + k.z * r[2]));
                for (std::size_t mu = 0; mu != c.shape[0]; ++mu)
                    for (std::size_t a = 0; a != c.shape[1]; ++a)
                        for (std::size_t b = 0; b != c.shape[2]; ++b)
                        {
                            const int p = f.aux.get_global_index(i.first, mu);
                            const int ia = f.ao.get_global_index(i.first, a);
                            const int jb = f.ao.get_global_index(jr.first.first, b);
                            q[(p * nao + ia) * nao + jb] += phase * c(mu, a, b);
                            q[(p * nao + jb) * nao + ia] += std::conj(phase) * c(mu, a, b);
                        }
            }
        return q;
    };
    std::vector<Matz> result;
    for (const auto& target : targets)
    {
        Matz h(nao, nao, MAJOR::COL);
        const auto bra = pair_at(target);
        for (int k = 0; k != nk; ++k)
        {
            const auto ket = pair_at(f.pbc.kfrac_list[k]);
            std::vector<cplxdb> eri(nao * nao * nao * nao, 0.0);
            for (int a = 0; a != nao; ++a)
                for (int b = 0; b != nao; ++b)
                    for (int c = 0; c != nao; ++c)
                        for (int d = 0; d != nao; ++d)
                            for (int p = 0; p != naux; ++p)
                                for (int q = 0; q != naux; ++q)
                                    eri[((a * nao + b) * nao + c) * nao + d] +=
                                        bra[(p * nao + a) * nao + b] * f.metric(p, q) *
                                        ket[(q * nao + c) * nao + d];
            for (int a = 0; a != nao; ++a)
                for (int b = 0; b != nao; ++b)
                    for (int c = 0; c != nao; ++c)
                        for (int d = 0; d != nao; ++d)
                            h(a, b) +=
                                eri[((a * nao + b) * nao + c) * nao + d] * f.density[k](d, c);
        }
        result.push_back(std::move(h));
    }
    return result;
}

void check_density(int nspin, int nspinor, bool replicated, bool kblacs)
{
    const auto& comm = global::mpi_comm_global_h;
    Dataset ds(comm.comm);
    ds.basis_wfc.set(std::vector<std::size_t>{2, 1});
    ds.mf.set(nspin, nk, 3, nao, nspinor);
    if (kblacs)
    {
        ds.scfk_blacs_ctxt.init({1, comm.nprocs}, comm.comm, nk);
        ds.desc_wfc_kb = ds.scfk_blacs_ctxt.create_array_desc(nao, 3, 1, 1);
        ds.mark_eigvecs_kpara_2d_ready();
    }
    std::vector<Matz> expected;
    for (int k = 0; k != nk; ++k)
    {
        Matz d(nao, nao, MAJOR::COL);
        for (int spin = 0; spin != nspin; ++spin)
        {
            // Empty first state and tiny later occupation expose the old EXX
            // break/cutoff; scalar capacity 2 is already in these occupations.
            const double capacity = 2.0 / (nspin * nspinor * nk);
            for (int band = 0; band != 3; ++band)
                ds.mf.get_weight()[spin](k, band) = capacity * (band == 0   ? 0.0
                                                                : band == 1 ? 0.7
                                                                            : 1e-7);
            for (int spinor = 0; spinor != nspinor; ++spinor)
            {
                ComplexMatrix full(3, nao);
                for (int band = 0; band != 3; ++band)
                    for (int a = 0; a != nao; ++a)
                        full(band, a) = std::polar(
                            1.0 / std::sqrt(3.0 * nspinor),
                            0.43 * a * (band + 1) + 0.27 * k + 0.19 * spin + 0.31 * spinor * a);
                for (int a = 0; a != nao; ++a)
                    for (int b = 0; b != nao; ++b)
                        for (int band = 0; band != 3; ++band)
                            d(a, b) += ds.mf.get_weight()[spin](k, band) * full(band, a) *
                                       std::conj(full(band, b));
                if (kblacs)
                {
                    ComplexMatrix block(ds.desc_wfc_kb.n_loc(), ds.desc_wfc_kb.m_loc());
                    for (int b = 0; b != block.nr; ++b)
                        for (int a = 0; a != block.nc; ++a)
                            block(b, a) =
                                full(ds.desc_wfc_kb.indx_l2g_c(b), ds.desc_wfc_kb.indx_l2g_r(a));
                    ds.mf.get_eigenvectors()[spin][spinor][k] = std::move(block);
                }
                else if (replicated || k % comm.nprocs == comm.myid)
                    ds.mf.get_eigenvectors()[spin][spinor][k] = std::move(full);
            }
        }
        expected.push_back(std::move(d));
    }
    const auto actual = build_hartree_density_k(ds);
    for (int k = 0; k != nk; ++k)
        require(matrix_error(actual[k], expected[k]) < 2e-14,
                "Physical Hartree density spin/occupation/ownership mismatch");
    // A frozen DFT density remains immutable when the same Dataset advances.
    for (auto& spin : ds.mf.get_eigenvectors())
        for (auto& spinor : spin.second)
            for (auto& k : spinor.second)
                for (int a = 0; a != k.second.nc; ++a)
                    for (int band = 0; band != k.second.nr; ++band)
                        k.second(band, a) *= std::polar(1.0, 0.29 * a);
    const auto live = build_hartree_density_k(ds);
    double changed = 0.0;
    for (int k = 0; k != nk; ++k)
    {
        require(matrix_error(actual[k], expected[k]) < 2e-14, "Frozen DFT Hartree density mutated");
        changed = std::max(changed, matrix_error(live[k], actual[k]));
    }
    // A distributed BLACS row may carry global AO phases differently; the
    // immutable-density check applies to all layouts, nonzero control to dense.
    if (!kblacs) require(changed > 1e-4, "Live Hartree density did not change");
}
// An even-mesh boundary needs opposite BvK images. The closed-form Hartree
// values are H(0)=1.026, H(1/2)=0.2052 and H(1/4)=their mean.
void check_even_mesh(const MpiCommHandler& comm)
{
    AtomicBasis basis{std::vector<std::size_t>{1}};
    PeriodicBoundaryData pbc;
    pbc.set_latvec({1, 0, 0, 0, 1, 0, 0, 0, 1});
    pbc.set_kgrids_kvec(2, 1, 1, {0, 0, 0, two_pi / 2, 0, 0});
    Cs_LRI cs;
    if (comm.is_root())
        for (int r = 0; r != 2; ++r)
        {
            RI::Tensor<double> c({1, 1, 1});
            c(0, 0, 0) = r == 0 ? 0.3 : 0.2;
            cs.data_libri[0][{0, {r, 0, 0}}] = std::move(c);
        }
    Matz metric(1, 1, MAJOR::COL);
    metric(0, 0) = 2.7;
    std::vector<Matz> density;
    for (double d : {0.3, 0.4})
    {
        Matz block(1, 1, MAJOR::COL);
        block(0, 0) = d;
        density.push_back(std::move(block));
    }
    const std::vector<Vector3_Order<double>> points{{0, 0, 0}, {0.5, 0, 0}, {0.25, 0, 0}};
    const std::map<atom_t, Vector3_Order<double>> positions{{0, {0, 0, 0}}};
    for (int convention : {0, 1})
    {
        const AtomPairBvKRemap<atom_t> remap(positions, pbc.Rlist, pbc.period, pbc.latvec,
                                             convention);
        const auto result =
            compute_hartree_ao_k(basis, basis, cs, metric, pbc, density, comm, &points, remap);
        for (int k = 0; k != 3; ++k)
            require(std::abs(result.at(k)(0, 0) - (k == 0   ? 1.026
                                                   : k == 1 ? 0.2052
                                                            : 0.6156)) < 2e-12,
                    "Even-mesh Hartree BvK boundary differs from closed form");
    }
}

void check_qsgw_dense_hartree_dimension_limit(const MpiCommHandler& comm)
{
    // 1. Oversized QSGW Hartree metric (46341^2 > INT_MAX) rejected collectively.
    {
        LibrpaHandler* handler = librpa_create_handler(comm.comm);
        try
        {
            auto ds = api::get_dataset_instance(handler);
            ds->basis_wfc = AtomicBasis(std::vector<std::size_t>{1});
            ds->basis_aux = AtomicBasis(std::vector<std::size_t>{46341});
            ds->pbc.set_latvec({1, 0, 0, 0, 1, 0, 0, 0, 1});
            ds->pbc.set_kgrids_kvec(1, 1, 1, {0, 0, 0});
            ds->basis_convention.bloch_ratom = 0;
            ds->atoms.set(std::vector<int>{0}, std::vector<coord_t>{{0.0, 0.0, 0.0}});
            ds->mf.set(1, 1, 1, 1, 1);
            ds->mf.get_efermi() = 0.0;
            ds->mf.get_eigenvals()[0](0, 0) = -0.5;
            ds->mf.get_weight()[0](0, 0) = 2.0;
            ComplexMatrix wfc(1, 1);
            wfc(0, 0) = 1.0;
            ds->mf.get_eigenvectors()[0][0][0] = std::move(wfc);
            ds->cs_data.use_libri = true;

            LibrpaOptions opts;
            librpa_init_options(&opts);
            opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
            opts.replace_w_head = LIBRPA_SWITCH_OFF;
            LibrpaQsgwControls controls;
            librpa_init_qsgw_controls(&controls);
            controls.update_hartree = 1;
            controls.export_hamiltonian = 0;
            LibrpaQsgwTask* task = librpa_create_qsgw_task(handler, &opts, &controls);
            bool rejected = false;
            std::string message;
            try
            {
                librpa_prepare_qsgw_task(task);
                const double vxc_ri[2] = {-0.1, 0.0};
                const LibrpaQsgwMatrix vxc_view{0, 0, 1, 1, vxc_ri};
                const double dummy_metric_ri[2] = {1.0, 0.0};
                LibrpaQsgwInput input{};
                input.n_vxc = 1;
                input.vxc = &vxc_view;
                input.hartree_n_aux = 46341;
                input.hartree_coulomb_q0_ri = dummy_metric_ri;
                librpa_set_qsgw_input(task, comm.is_root() ? &input : nullptr);
            }
            catch (const std::exception& e)
            {
                rejected = true;
                message = e.what();
            }
            librpa_delete_qsgw_task(task);
            const char* expected = comm.is_root() ? "QSGW matrix dimensions/storage are invalid"
                                                  : "failed on another rank";
            const int ok = rejected && message.find(expected) != std::string::npos;
            int all_ok = 0;
            comm.allreduce(&ok, &all_ok, 1, MPI_MIN);
            require(all_ok, "Expected collective rejection of the oversized QSGW Hartree metric");
        }
        catch (...)
        {
            librpa_destroy_handler(handler);
            throw;
        }
        librpa_destroy_handler(handler);
    }

    // 2. Oversized QSGW Hartree LRI product (4096 * 4096 * 128 = 2,147,483,648 > INT_MAX)
    //    with an admissible 128x128 metric must fail in decode_hartree_lri before payload access.
    {
        LibrpaHandler* handler = librpa_create_handler(comm.comm);
        try
        {
            auto ds = api::get_dataset_instance(handler);
            ds->basis_wfc = AtomicBasis(std::vector<std::size_t>{4096});
            ds->basis_aux = AtomicBasis(std::vector<std::size_t>{128});
            ds->pbc.set_latvec({1, 0, 0, 0, 1, 0, 0, 0, 1});
            ds->pbc.set_kgrids_kvec(1, 1, 1, {0, 0, 0});
            ds->basis_convention.bloch_ratom = 0;
            ds->atoms.set(std::vector<int>{0}, std::vector<coord_t>{{0.0, 0.0, 0.0}});
            ds->mf.set(1, 1, 1, 4096, 1);
            ds->mf.get_efermi() = 0.0;
            ds->mf.get_eigenvals()[0](0, 0) = -0.5;
            ds->mf.get_weight()[0](0, 0) = 2.0;
            ComplexMatrix wfc(1, 4096);
            wfc(0, 0) = 1.0;
            ds->mf.get_eigenvectors()[0][0][0] = std::move(wfc);
            ds->cs_data.use_libri = true;

            LibrpaOptions opts;
            librpa_init_options(&opts);
            opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
            opts.replace_w_head = LIBRPA_SWITCH_OFF;
            LibrpaQsgwControls controls;
            librpa_init_qsgw_controls(&controls);
            controls.update_hartree = 1;
            controls.export_hamiltonian = 0;
            LibrpaQsgwTask* task = librpa_create_qsgw_task(handler, &opts, &controls);
            bool rejected = false;
            std::string message;
            try
            {
                librpa_prepare_qsgw_task(task);
                const double vxc_ri[2] = {-0.1, 0.0};
                const LibrpaQsgwMatrix vxc_view{0, 0, 1, 1, vxc_ri};
                std::vector<double> metric_ri(2 * 128 * 128, 0.0);
                for (int i = 0; i < 128; ++i) metric_ri[2 * (i * 128 + i)] = 1.0;
                const double dummy_lri_val = 0.0;
                LibrpaQsgwLriBlock lri_blk{};
                lri_blk.atom_i = 0;
                lri_blk.atom_j = 0;
                lri_blk.n_aos_i = 4096;
                lri_blk.n_aos_j = 4096;
                lri_blk.n_aux_i = 128;
                lri_blk.values = &dummy_lri_val;
                LibrpaQsgwInput input{};
                input.n_vxc = 1;
                input.vxc = &vxc_view;
                input.hartree_n_aux = 128;
                input.hartree_coulomb_q0_ri = metric_ri.data();
                input.n_hartree_lri_blocks = 1;
                input.hartree_lri_blocks = &lri_blk;
                librpa_set_qsgw_input(task, comm.is_root() ? &input : nullptr);
            }
            catch (const std::exception& e)
            {
                rejected = true;
                message = e.what();
            }
            librpa_delete_qsgw_task(task);
            const char* expected = comm.is_root() ? "LRI" : "failed on another rank";
            const int ok = rejected && message.find(expected) != std::string::npos;
            int all_ok = 0;
            comm.allreduce(&ok, &all_ok, 1, MPI_MIN);
            require(all_ok,
                    "Expected collective rejection of oversized QSGW Hartree LRI block product");
        }
        catch (...)
        {
            librpa_destroy_handler(handler);
            throw;
        }
        librpa_destroy_handler(handler);
    }

    // 3. Spatial AO square overflow (512 atoms x 96 AOs = 49152, 49152^2 > INT_MAX) rejected
    //    collectively without allocation in both build_hartree_density_k and QSGW Task::set_input.
    {
        LibrpaHandler* handler = librpa_create_handler(comm.comm);
        try
        {
            auto ds = api::get_dataset_instance(handler);
            const std::vector<std::size_t> nbs_ao(512, 96);
            const std::vector<std::size_t> nbs_aux(512, 1);
            ds->basis_wfc = AtomicBasis(nbs_ao);
            ds->basis_aux = AtomicBasis(nbs_aux);
            ds->pbc.set_latvec({1, 0, 0, 0, 1, 0, 0, 0, 1});
            ds->pbc.set_kgrids_kvec(1, 1, 1, {0, 0, 0});
            ds->basis_convention.bloch_ratom = 0;
            ds->atoms.set(std::vector<int>(512, 0), std::vector<coord_t>(512, {0.0, 0.0, 0.0}));
            ds->mf.set(1, 1, 1, 49152, 1);
            ds->mf.get_efermi() = 0.0;
            ds->mf.get_eigenvals()[0](0, 0) = -0.5;
            ds->mf.get_weight()[0](0, 0) = 2.0;
            ds->cs_data.use_libri = true;

            bool density_rejected = false;
            try
            {
                (void)build_hartree_density_k(*ds);
            }
            catch (const std::exception& e)
            {
                density_rejected =
                    std::string(e.what()).find("exceed dense MPI limits") != std::string::npos ||
                    std::string(e.what()).find("failed on another rank") != std::string::npos;
            }
            int ok_density = density_rejected ? 1 : 0, all_ok_density = 0;
            comm.allreduce(&ok_density, &all_ok_density, 1, MPI_MIN);
            require(all_ok_density,
                    "Expected collective rejection of oversized spatial AO square in Hartree density");

            LibrpaOptions opts;
            librpa_init_options(&opts);
            opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
            opts.replace_w_head = LIBRPA_SWITCH_OFF;
            LibrpaQsgwControls controls;
            librpa_init_qsgw_controls(&controls);
            controls.update_hartree = 1;
            controls.export_hamiltonian = 0;
            LibrpaQsgwTask* task = librpa_create_qsgw_task(handler, &opts, &controls);
            bool task_rejected = false;
            std::string task_msg;
            try
            {
                librpa_prepare_qsgw_task(task);
                const double vxc_ri[2] = {-0.1, 0.0};
                const LibrpaQsgwMatrix vxc_view{0, 0, 1, 1, vxc_ri};
                std::vector<double> metric_ri(2 * 512 * 512, 0.0);
                for (int i = 0; i < 512; ++i) metric_ri[2 * (i * 512 + i)] = 1.0;
                std::vector<double> tiny_lri(96 * 96, 0.0);
                LibrpaQsgwLriBlock lri_blk{};
                lri_blk.atom_i = 0;
                lri_blk.atom_j = 0;
                lri_blk.n_aos_i = 96;
                lri_blk.n_aos_j = 96;
                lri_blk.n_aux_i = 1;
                lri_blk.values = tiny_lri.data();
                LibrpaQsgwInput input{};
                input.n_vxc = 1;
                input.vxc = &vxc_view;
                input.hartree_n_aux = 512;
                input.hartree_coulomb_q0_ri = metric_ri.data();
                input.n_hartree_lri_blocks = 1;
                input.hartree_lri_blocks = &lri_blk;
                librpa_set_qsgw_input(task, comm.is_root() ? &input : nullptr);
            }
            catch (const std::exception& e)
            {
                task_rejected = true;
                task_msg = e.what();
            }
            librpa_delete_qsgw_task(task);
            const char* exp_ao =
                comm.is_root() ? "AO density dimensions exceed dense MPI limits"
                               : "failed on root";
            const int ok_task = task_rejected && task_msg.find(exp_ao) != std::string::npos;
            int all_ok_task = 0;
            comm.allreduce(&ok_task, &all_ok_task, 1, MPI_MIN);
            require(all_ok_task,
                    "Expected collective rejection of oversized spatial AO square in QSGW Task");
        }
        catch (...)
        {
            librpa_destroy_handler(handler);
            throw;
        }
        librpa_destroy_handler(handler);
    }

    // 4. Lifted spinor projection dimension overflow (nao=25000, nspinor=2 -> lifted=50000,
    //    nao^2 fits in int while lifted^2 = 2.5e9 > INT_MAX) rejected without allocation.
    {
        LibrpaHandler* handler = librpa_create_handler(comm.comm);
        try
        {
            auto ds = api::get_dataset_instance(handler);
            ds->basis_wfc = AtomicBasis(std::vector<std::size_t>{24999, 1});
            ds->basis_aux = AtomicBasis(std::vector<std::size_t>{1, 1});
            ds->pbc.set_latvec({1, 0, 0, 0, 1, 0, 0, 0, 1});
            ds->pbc.set_kgrids_kvec(1, 1, 1, {0, 0, 0});
            ds->basis_convention.bloch_ratom = 0;
            ds->atoms.set(std::vector<int>{0, 0},
                          std::vector<coord_t>{{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}});
            ds->mf.set(1, 1, 1, 25000, 2);
            ds->mf.get_efermi() = 0.0;
            ds->mf.get_eigenvals()[0](0, 0) = -0.5;
            ds->mf.get_weight()[0](0, 0) = 1.0;
            ds->cs_data.use_libri = true;

            LibrpaOptions opts;
            librpa_init_options(&opts);
            opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
            opts.replace_w_head = LIBRPA_SWITCH_OFF;
            LibrpaQsgwControls controls;
            librpa_init_qsgw_controls(&controls);
            controls.update_hartree = 1;
            controls.export_hamiltonian = 0;
            LibrpaQsgwTask* task = librpa_create_qsgw_task(handler, &opts, &controls);
            bool spinor_rejected = false;
            std::string spinor_msg;
            try
            {
                librpa_prepare_qsgw_task(task);
                const double vxc_ri[2] = {-0.1, 0.0};
                const LibrpaQsgwMatrix vxc_view{0, 0, 1, 1, vxc_ri};
                const double metric_ri[8] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0};
                const double one_lri_val = 0.25;
                LibrpaQsgwLriBlock lri_blk{};
                lri_blk.atom_i = 1;
                lri_blk.atom_j = 1;
                lri_blk.n_aos_i = 1;
                lri_blk.n_aos_j = 1;
                lri_blk.n_aux_i = 1;
                lri_blk.values = &one_lri_val;
                LibrpaQsgwInput input{};
                input.n_vxc = 1;
                input.vxc = &vxc_view;
                input.hartree_n_aux = 2;
                input.hartree_coulomb_q0_ri = metric_ri;
                input.n_hartree_lri_blocks = 1;
                input.hartree_lri_blocks = &lri_blk;
                librpa_set_qsgw_input(task, comm.is_root() ? &input : nullptr);
            }
            catch (const std::exception& e)
            {
                spinor_rejected = true;
                spinor_msg = e.what();
            }
            librpa_delete_qsgw_task(task);
            const char* exp_spinor =
                comm.is_root() ? "lifted spinor projection dimension exceeds dense MPI limits"
                               : "failed on root";
            const int ok_spinor =
                spinor_rejected && spinor_msg.find(exp_spinor) != std::string::npos;
            int all_ok_spinor = 0;
            comm.allreduce(&ok_spinor, &all_ok_spinor, 1, MPI_MIN);
            require(all_ok_spinor,
                    "Expected collective rejection of oversized lifted spinor projection dimension");
        }
        catch (...)
        {
            librpa_destroy_handler(handler);
            throw;
        }
        librpa_destroy_handler(handler);
    }
}

void check_qsgw_default_two_ev_hamiltonian_cut(const MpiCommHandler& comm)
{
    constexpr int nbands = 12;  // 1 occupied + 11 empty -> band 11 is excluded by default keep=10
    constexpr double expected_shift_ha = 2.0 / 27.211386245988;
    librpa::Handler handler(comm.comm);
    const double lattice[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    const double reciprocal[9] = {two_pi / 10, 0, 0, 0, two_pi / 10, 0, 0, 0, two_pi / 10};
    handler.set_scf_dimension(1, 1, nbands, nbands, 1);
    handler.set_ao_basis_wfc({static_cast<std::size_t>(nbands)});
    handler.set_ao_basis_aux({2});
    handler.set_latvec_and_G(lattice, reciprocal);
    handler.set_atoms({0}, {0.0, 0.0, 0.0});
    handler.set_kgrids_kvec(1, 1, 1, {0.0, 0.0, 0.0});

    std::vector<double> energies(nbands), weights(nbands, 0.0);
    std::vector<cplxdb> wfc(static_cast<std::size_t>(nbands) * nbands, 0.0);
    for (int b = 0; b != nbands; ++b)
    {
        energies[b] = b == 0 ? -0.5 : 0.3 + 0.08 * b;
        weights[b] = b == 0 ? 2.0 : 0.0;
        wfc[static_cast<std::size_t>(b) * nbands + b] = 1.0;
    }
    handler.set_wg_ekb_efermi(1, 1, nbands, weights.data(), energies.data(), 0.0);
    handler.set_wfc_packed(0, 0, nbands, nbands, wfc.data());

    const auto ds = api::get_dataset_instance(handler);
    initialize_ds_atpairs_local(*ds, LIBRPA_ROUTING_LIBRI);
    if (comm.is_root())
    {
        // Cs_in layout for set_lri_coeff: (nbasis_i, nbasis_j, naux_mu) row-major
        std::vector<double> cs_vals(static_cast<std::size_t>(nbands) * nbands * 2);
        for (int i = 0; i != nbands; ++i)
            for (int j = 0; j != nbands; ++j)
                for (int mu = 0; mu != 2; ++mu)
                    cs_vals[(i * nbands + j) * 2 + mu] =
                        0.06 * (mu + 1) / (1.0 + 0.2 * std::abs(i - j));
        const int origin[3] = {0, 0, 0};
        handler.set_lri_coeff(LIBRPA_ROUTING_LIBRI, 0, 0, nbands, nbands, 2, origin,
                              cs_vals.data());
    }
    if (std::find(ds->atpairs_local.begin(), ds->atpairs_local.end(), atpair_t{0, 0}) !=
        ds->atpairs_local.end())
    {
        const cplxdb vq[4] = {1.4, 0.2, 0.2, 0.9};
        handler.set_aux_bare_coulomb_k_atom_pair_packed(0, 0, 0, 2, 2, vq, 0.0);
        handler.set_aux_cut_coulomb_k_atom_pair_packed(0, 0, 0, 2, 2, vq, 0.0);
    }

    librpa::Options opts;
    opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
    opts.tfgrids_type = LIBRPA_TFGRID_MINIMAX;
    opts.nfreq = 6;
    opts.use_shrink_abfs = LIBRPA_SWITCH_OFF;
    opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
    opts.replace_w_head = LIBRPA_SWITCH_OFF;

    // Leave cut_mode, unoccupied_keep, and cut_shift_ha untouched at their initialized defaults.
    LibrpaQsgwControls controls;
    librpa_init_qsgw_controls(&controls);
    controls.min_iterations = 1;
    controls.max_iterations = 1;
    controls.update_hartree = 0;
    controls.export_hamiltonian = 0;
    controls.output_qp = 0;
    controls.output_matrices = 1;
    controls.checkpoint_file = "none";

    auto task = handler.create_qsgw_task(opts, controls);
    std::string matrix_trace;
    librpa_prepare_qsgw_task(task.get());
    std::vector<double> vxc_ri(static_cast<std::size_t>(nbands) * nbands * 2, 0.0);
    for (int i = 0; i != nbands; ++i)
        for (int j = 0; j != nbands; ++j)
            vxc_ri[2 * (i * nbands + j)] =
                i == j ? -0.15 + 0.01 * i : 0.02 / (1.0 + std::abs(i - j));
    const LibrpaQsgwMatrix vxc_view{0, 0, nbands, 1, vxc_ri.data()};
    LibrpaQsgwInput input{};
    input.n_vxc = 1;
    input.vxc = &vxc_view;
    librpa_set_qsgw_input(task.get(), comm.is_root() ? &input : nullptr);
    librpa_set_qsgw_output_sink(
        task.get(),
        [](const LibrpaQsgwOutput* event, void* ctx) -> int
        {
            if (event && event->kind == LIBRPA_QSGW_MATRICES && event->text)
                static_cast<std::string*>(ctx)->append(event->text, event->text_size);
            return 0;
        },
        &matrix_trace);
    librpa_run_qsgw_task(task.get());

    int check_ok = 1;
    std::string diag;
    if (comm.is_root())
    {
        Matz h0(nbands, nbands, MAJOR::ROW), exx(nbands, nbands, MAJOR::ROW),
            mixed_h(nbands, nbands, MAJOR::ROW);
        bool saw_h0 = false, saw_exx = false, saw_mixed = false;
        std::istringstream in(matrix_trace);
        std::string line;
        while (std::getline(in, line))
        {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream row_in(line);
            int iter = 0, ch = 0, sp = 0, kp = 0, fi = 0, r = 0, c = 0;
            std::string comp;
            double freq = 0.0, re = 0.0, im = 0.0;
            if (!(row_in >> iter >> ch >> comp >> sp >> kp >> fi >> freq >> r >> c >> re >> im))
                continue;
            if (ch != 0 || sp != 0 || kp != 0) continue;
            if (iter == 0 && comp == "h0")
            {
                h0(r, c) = {re, im};
                saw_h0 = true;
            }
            else if (iter == 1 && comp == "exx")
            {
                exx(r, c) = {re, im};
                saw_exx = true;
            }
            else if (iter == 1 && comp == "mixed_h")
            {
                mixed_h(r, c) = {re, im};
                saw_mixed = true;
            }
        }
        if (!saw_h0 || !saw_exx || !saw_mixed)
        {
            check_ok = 0;
            diag = "Missing h0/exx/mixed_h rows in QSGW matrix trace";
        }
        else if (!(std::abs(exx(0, 11)) > 1.0e-4))
        {
            check_ok = 0;
            diag = "Pre-cut EXX coupling to excluded state 11 is unexpectedly zero";
        }
        else if (!(std::abs(mixed_h(0, 10)) > 1.0e-4))
        {
            check_ok = 0;
            diag = "Retained 10th empty state lost its off-diagonal coupling";
        }
        else if (std::abs(mixed_h(11, 11) - (h0(11, 11) + expected_shift_ha)) > 1.0e-13)
        {
            check_ok = 0;
            diag = "Excluded state 11 diagonal does not equal h0 + 2 eV";
        }
        else
        {
            for (int j = 0; j != nbands - 1; ++j)
            {
                if (std::abs(mixed_h(11, j)) > 1.0e-15 || std::abs(mixed_h(j, 11)) > 1.0e-15)
                {
                    check_ok = 0;
                    diag = "Excluded state 11 retains non-zero off-diagonal coupling";
                    break;
                }
            }
        }
    }
    int all_ok = 0;
    comm.allreduce(&check_ok, &all_ok, 1, MPI_MIN);
    if (!all_ok)
        throw std::runtime_error(comm.is_root() ? diag
                                                : "Default 2 eV QSGW cut check failed on root");
}

void check_qsgw_hartree_inner_api_contracts(const MpiCommHandler& comm)
{
    auto make_handler = [&]()
    {
        std::unique_ptr<LibrpaHandler, decltype(&librpa_destroy_handler)> h(
            librpa_create_handler(comm.comm), librpa_destroy_handler);
        librpa_set_scf_dimension(h.get(), 1, 2, 2, 2, 1);
        const double wg[4] = {1.0, 0.0, 1.0, 0.0};
        const double ekb[4] = {-0.6, 0.4, -0.5, 0.5};
        librpa_set_wg_ekb_efermi(h.get(), 1, 2, 2, wg, ekb, 0.0);
        for (int k = 0; k < 2; ++k)
        {
            const double theta = 0.25 + 0.13 * k;
            const double c = std::cos(theta), s = std::sin(theta);
            const double wfc_ri[8] = {c, 0.0, s, 0.0, -s, 0.0, c, 0.0};
            librpa_set_wfc_packed(h.get(), 0, k, 2, 2, wfc_ri);
        }
        const std::size_t nbs[1] = {2};
        librpa_set_ao_basis_wfc(h.get(), 1, nbs);
        librpa_set_ao_basis_aux(h.get(), 1, nbs);
        librpa_set_basis_convention(h.get(), -1, 0, LIBRPA_ANGULAR_ORDER_NATURAL,
                                    LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M);
        const double L = 4.0;
        const double G = two_pi / L;
        const double lat[9] = {L, 0, 0, 0, L, 0, 0, 0, L};
        const double rec[9] = {G, 0, 0, 0, G, 0, 0, 0, G};
        librpa_set_latvec_and_G(h.get(), lat, rec);
        const int types[1] = {0};
        const double pos[3] = {0.0, 0.0, 0.0};
        librpa_set_atoms(h.get(), 1, types, pos);
        const double kvecs[6] = {0.0, 0.0, 0.0, 0.5 * G, 0.0, 0.0};
        const double kweights[2] = {0.5, 0.5};
        librpa_set_kgrids_kvec(h.get(), 2, 1, 1, 2, kvecs, kweights);
        if (comm.is_root())
        {
            const int r0[3] = {0, 0, 0};
            const double cs[8] = {0.8, 0.15, 0.2, 0.5, 0.2, 0.5, 0.3, 0.7};
            librpa_set_lri_coeff(h.get(), LIBRPA_ROUTING_LIBRI, 0, 0, 2, 2, 2, r0, cs, 0);
            const double v_re[4] = {2.5, 0.3, 0.3, 1.8};
            const double v_im[4] = {0.0, 0.0, 0.0, 0.0};
            for (int ik = 0; ik < 2; ++ik)
            {
                librpa_set_aux_bare_coulomb_k_atom_pair(h.get(), ik, 0, 0, 2, 2, v_re, v_im, 0.0);
                librpa_set_aux_cut_coulomb_k_atom_pair(h.get(), ik, 0, 0, 2, 2, v_re, v_im, 0.0);
            }
        }
        return h;
    };

    LibrpaOptions opts;
    librpa_init_options(&opts);
    std::strcpy(opts.output_dir, ".");
    opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
    opts.nfreq = 6;
    opts.tfgrids_type = LIBRPA_TFGRID_MINIMAX;
    opts.replace_w_head = LIBRPA_SWITCH_OFF;

    // 1. Mismatched Hartree/cut controls across MPI ranks must be rejected collectively.
    if (comm.nprocs >= 2)
    {
        for (const int cut_mode : {0, 1})
        {
            auto h = make_handler();
            LibrpaQsgwControls controls;
            librpa_init_qsgw_controls(&controls);
            controls.min_iterations = 1;
            controls.max_iterations = 1;
            controls.export_hamiltonian = 0;
            controls.output_qp = 0;
            controls.checkpoint_file = "none";
            controls.cut_mode = cut_mode;
            controls.update_hartree = 1;
            controls.hartree_inner = comm.is_root() ? 1 : 0;
            int local_rejected = 0;
            try
            {
                std::unique_ptr<LibrpaQsgwTask, decltype(&librpa_delete_qsgw_task)> task(
                    librpa_create_qsgw_task(h.get(), &opts, &controls), librpa_delete_qsgw_task);
            }
            catch (const std::exception&)
            {
                local_rejected = 1;
            }
            int all_rejected = 0;
            MPI_Allreduce(&local_rejected, &all_rejected, 1, MPI_INT, MPI_MIN, comm.comm);
            require(all_rejected == 1,
                    "Mismatched hartree_inner across MPI ranks was not rejected collectively");
        }
        {
            auto h = make_handler();
            LibrpaQsgwControls controls;
            librpa_init_qsgw_controls(&controls);
            controls.min_iterations = 1;
            controls.max_iterations = 1;
            controls.export_hamiltonian = 0;
            controls.output_qp = 0;
            controls.checkpoint_file = "none";
            controls.update_hartree = comm.is_root() ? 1 : 0;
            int local_rejected = 0;
            try
            {
                std::unique_ptr<LibrpaQsgwTask, decltype(&librpa_delete_qsgw_task)> task(
                    librpa_create_qsgw_task(h.get(), &opts, &controls), librpa_delete_qsgw_task);
            }
            catch (const std::exception&)
            {
                local_rejected = 1;
            }
            int all_rejected = 0;
            MPI_Allreduce(&local_rejected, &all_rejected, 1, MPI_INT, MPI_MIN, comm.comm);
            require(all_rejected == 1,
                    "Mismatched update_hartree across MPI ranks was not rejected collectively");
        }
    }

    // 2. An unsuccessful inner solve (reaching hartree_max_iter) must leave the handler's
    //    entering MeanField intact so a fresh task on the same handler reproduces a clean run.
    const std::array<std::array<double, 8>, 2> vxc_data{{
        {-0.30, 0.0, 0.35, 0.08, 0.35, -0.08, -0.10, 0.0},
        {-0.28, 0.0, 0.30, -0.06, 0.30, 0.06, -0.12, 0.0},
    }};
    const double metric_ri[8] = {2.5, 0.0, 0.3, 0.0, 0.3, 0.0, 1.8, 0.0};
    const double cs[8] = {0.8, 0.15, 0.2, 0.5, 0.2, 0.5, 0.3, 0.7};
    LibrpaQsgwMatrix vxc_views[2];
    for (int k = 0; k < 2; ++k) vxc_views[k] = {0, k, 2, 1, vxc_data[k].data()};
    LibrpaQsgwLriBlock lri_block{0, 0, {0, 0, 0}, 2, 2, 2, cs};
    LibrpaQsgwInput input{};
    input.n_vxc = 2;
    input.vxc = vxc_views;
    input.vxc_in_ao_basis = 0;
    input.hartree_n_aux = 2;
    input.hartree_coulomb_q0_ri = metric_ri;
    input.n_hartree_lri_blocks = 1;
    input.hartree_lri_blocks = &lri_block;

    struct CapturedOutputs
    {
        std::string eigenvalues;
        std::string hartree;
    };
    auto run_task = [&](LibrpaHandler* handler, int hartree_max_iter, CapturedOutputs& captured)
    {
        LibrpaQsgwControls controls;
        librpa_init_qsgw_controls(&controls);
        controls.min_iterations = 1;
        controls.max_iterations = 1;
        controls.export_hamiltonian = 0;
        controls.output_qp = 0;
        controls.checkpoint_file = "none";
        controls.update_hartree = 1;
        controls.hartree_inner = 1;
        controls.hartree_max_iter = hartree_max_iter;
        controls.hartree_tol_ev = 1.0e-10;
        std::unique_ptr<LibrpaQsgwTask, decltype(&librpa_delete_qsgw_task)> task(
            librpa_create_qsgw_task(handler, &opts, &controls), librpa_delete_qsgw_task);
        librpa_prepare_qsgw_task(task.get());
        librpa_set_qsgw_input(task.get(), comm.is_root() ? &input : nullptr);
        librpa_set_qsgw_output_sink(
            task.get(),
            [](const LibrpaQsgwOutput* ev, void* ctx) -> int
            {
                auto& out = *static_cast<CapturedOutputs*>(ctx);
                if (ev->kind == LIBRPA_QSGW_EIGENVALUES)
                {
                    if (!ev->append) out.eigenvalues.clear();
                    out.eigenvalues.append(ev->text, ev->text_size);
                }
                else if (ev->kind == LIBRPA_QSGW_HARTREE)
                {
                    if (!ev->append) out.hartree.clear();
                    out.hartree.append(ev->text, ev->text_size);
                }
                return 0;
            },
            &captured);
        librpa_run_qsgw_task(task.get());
    };

    // Baseline on an untouched handler.
    CapturedOutputs reference_out;
    {
        auto h_ref = make_handler();
        run_task(h_ref.get(), 80, reference_out);
    }

    // Shared handler: first fail at hartree_max_iter = 1, then retry with hartree_max_iter = 80.
    auto h_shared = make_handler();
    CapturedOutputs failed_out;
    int local_failed = 0;
    try
    {
        run_task(h_shared.get(), 1, failed_out);
    }
    catch (const std::exception&)
    {
        local_failed = 1;
    }
    int all_failed = 0;
    MPI_Allreduce(&local_failed, &all_failed, 1, MPI_INT, MPI_MIN, comm.comm);
    require(all_failed == 1,
            "One-evaluation Hartree inner solve should hit the iteration limit on all ranks");

    CapturedOutputs retry_out;
    run_task(h_shared.get(), 80, retry_out);
    if (comm.is_root())
    {
        require(!reference_out.eigenvalues.empty() && !reference_out.hartree.empty(),
                "Reference inner Hartree outputs should not be empty");
        auto parse_eigs = [](const std::string& text)
        {
            std::vector<double> vals;
            std::istringstream ss(text);
            std::string line;
            while (std::getline(ss, line))
            {
                if (line.empty() || line[0] == '#') continue;
                std::istringstream ls(line);
                double tok = 0.0;
                double last = 0.0;
                while (ls >> tok) last = tok;
                vals.push_back(last);
            }
            return vals;
        };
        const auto ref_eigs = parse_eigs(reference_out.eigenvalues);
        const auto ret_eigs = parse_eigs(retry_out.eigenvalues);
        require(ref_eigs.size() == ret_eigs.size() && !ref_eigs.empty(),
                "Retried task eigenvalue trace size mismatch");
        for (std::size_t i = 0; i < ref_eigs.size(); ++i)
            require(std::abs(ref_eigs[i] - ret_eigs[i]) < 1.0e-12,
                    "Rejected inner Hartree trial leaked into handler MeanField");
        auto parse_hartree_re = [](const std::string& text)
        {
            std::vector<double> vals;
            std::istringstream ss(text);
            std::string line;
            while (std::getline(ss, line))
            {
                if (line.empty() || line.rfind("state_index,", 0) == 0) continue;
                std::istringstream ls(line);
                std::string cell;
                int col = 0;
                while (std::getline(ls, cell, ','))
                {
                    if (col == 8 || col == 9) vals.push_back(std::stod(cell));
                    ++col;
                }
            }
            return vals;
        };
        const auto ref_h = parse_hartree_re(reference_out.hartree);
        const auto ret_h = parse_hartree_re(retry_out.hartree);
        require(ref_h.size() == ret_h.size() && !ref_h.empty(),
                "Retried task Hartree CSV size mismatch");
        double max_h_signal = 0.0;
        for (std::size_t i = 0; i < ref_h.size(); ++i)
        {
            max_h_signal = std::max(max_h_signal, std::abs(ref_h[i]));
            require(std::abs(ref_h[i] - ret_h[i]) < 1.0e-12,
                    "Retried task Hartree output differed from clean handler");
        }
        require(max_h_signal > 1.0e-4, "Inner Hartree API contract control had zero Hartree shift");
    }

    // 3. Post-QSGW lazy EXX/G0W0 getters (both band-k and k-grid) must rebuild from the
    //    updated live MeanField/mf_band instead of reusing entering-state projections onto
    //    the initial DFT eigenvectors, including after checkpoint restoration.
    auto make_band_handler = [&]()
    {
        auto h = make_handler();
        const double wg_closed[4] = {2.0, 0.0, 2.0, 0.0};
        const double ekb_closed[4] = {-0.6, 0.4, -0.5, 0.5};
        librpa_set_wg_ekb_efermi(h.get(), 1, 2, 2, wg_closed, ekb_closed, 0.0);
        const double kfrac_band[3] = {0.23, 0.0, 0.0};
        librpa_set_band_kvec(h.get(), 1, kfrac_band);
        const double band_occ[2] = {2.0, 0.0};
        const double band_eig[2] = {-0.55, 0.45};
        librpa_set_band_occ_eigval(h.get(), 1, 1, 2, band_occ, band_eig);
        const double phi = 0.41;
        const double cb = std::cos(phi), sb = std::sin(phi);
        const double band_wfc_ri[8] = {cb, 0.0, sb, 0.0, -sb, 0.0, cb, 0.0};
        librpa_set_wfc_band_packed(h.get(), 0, 0, 2, 2, band_wfc_ri);
        return h;
    };
    const std::array<double, 8> vxc_band_data{{-0.26, 0.0, 0.33, -0.07, 0.33, 0.07, -0.11, 0.0}};
    LibrpaQsgwMatrix vxc_band_view{0, 0, 2, 1, vxc_band_data.data()};
    LibrpaQsgwInput band_input = input;
    band_input.n_vxc_band = 1;
    band_input.vxc_band = &vxc_band_view;

    struct PostRunProjections
    {
        std::array<double, 2> vexx_band{};
        std::array<double, 2> sigc_band_re{};
        std::array<double, 2> sigc_band_im{};
        std::array<double, 4> vexx_grid{};
        std::array<double, 4> sigc_grid_re{};
        std::array<double, 4> sigc_grid_im{};
    };
    const auto evaluate_projections_band_first = [&](LibrpaHandler* handler)
    {
        PostRunProjections out;
        const int ik_band[1] = {0};
        const double zero_vxc_band[2] = {0.0, 0.0};
        // Query band-k getters BEFORE kgrid getters so stale is_band_calc_done = true
        // cannot be masked by librpa_get_exx_pot_kgrid / librpa_get_g0w0_sigc_kgrid.
        librpa_get_exx_pot_band_k(handler, &opts, 1, 1, ik_band, 0, 2, out.vexx_band.data());
        librpa_get_g0w0_sigc_band_k(handler, &opts, 1, 1, ik_band, 0, 2, zero_vxc_band,
                                    out.vexx_band.data(), out.sigc_band_re.data(),
                                    out.sigc_band_im.data());
        const int ik_grid[2] = {0, 1};
        const double zero_vxc_grid[4] = {0.0, 0.0, 0.0, 0.0};
        librpa_get_exx_pot_kgrid(handler, &opts, 1, 2, ik_grid, 0, 2, out.vexx_grid.data());
        librpa_get_g0w0_sigc_kgrid(handler, &opts, 1, 2, ik_grid, 0, 2, zero_vxc_grid,
                                   out.vexx_grid.data(), out.sigc_grid_re.data(),
                                   out.sigc_grid_im.data());
        return out;
    };
    const auto clone_live_state_to_fresh_handler = [&](LibrpaHandler* source_handler)
    {
        const auto src = api::get_dataset_instance(source_handler);
        auto fresh = make_band_handler();
        double wg_fresh[4]{}, ekb_fresh[4]{};
        for (int k = 0; k < 2; ++k)
            for (int b = 0; b < 2; ++b)
            {
                wg_fresh[k * 2 + b] = src->mf.get_weight()[0](k, b) * 2.0;
                ekb_fresh[k * 2 + b] = src->mf.get_eigenvals()[0](k, b);
            }
        librpa_set_wg_ekb_efermi(fresh.get(), 1, 2, 2, wg_fresh, ekb_fresh, src->mf.get_efermi());
        for (int k = 0; k < 2; ++k)
        {
            const auto& wfc = src->mf.get_eigenvectors().at(0).at(0).at(k);
            double wfc_ri[8]{};
            for (int i = 0; i < 4; ++i)
            {
                wfc_ri[2 * i] = wfc.c[i].real();
                wfc_ri[2 * i + 1] = wfc.c[i].imag();
            }
            librpa_set_wfc_packed(fresh.get(), 0, k, 2, 2, wfc_ri);
        }
        const double kfrac_band[3] = {0.23, 0.0, 0.0};
        librpa_reset_band_data(fresh.get());
        librpa_set_band_kvec(fresh.get(), 1, kfrac_band);
        double band_occ_fresh[2]{}, band_eig_fresh[2]{};
        for (int b = 0; b < 2; ++b)
        {
            band_occ_fresh[b] = src->mf_band.get_weight()[0](0, b);
            band_eig_fresh[b] = src->mf_band.get_eigenvals()[0](0, b);
        }
        librpa_set_band_occ_eigval(fresh.get(), 1, 1, 2, band_occ_fresh, band_eig_fresh);
        {
            const auto& bwfc = src->mf_band.get_eigenvectors().at(0).at(0).at(0);
            double bwfc_ri[8]{};
            for (int i = 0; i < 4; ++i)
            {
                bwfc_ri[2 * i] = bwfc.c[i].real();
                bwfc_ri[2 * i + 1] = bwfc.c[i].imag();
            }
            librpa_set_wfc_band_packed(fresh.get(), 0, 0, 2, 2, bwfc_ri);
        }
        return fresh;
    };
    const auto assert_projections_match_oracle =
        [&](const PostRunProjections& actual, const PostRunProjections& oracle,
            const PostRunProjections& entering_dft)
    {
        double max_oracle_err = 0.0;
        double min_channel_shift = 1.0e9;
        auto check_vec = [&](const auto& a, const auto& b, const auto& dft, bool require_shift)
        {
            double shift = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i)
            {
                require(std::isfinite(a[i]) && std::isfinite(b[i]),
                        "Post-QSGW lazy EXX/G0W0 projection produced nonfinite value");
                max_oracle_err = std::max(max_oracle_err, std::abs(a[i] - b[i]));
                shift = std::max(shift, std::abs(a[i] - dft[i]));
            }
            if (require_shift) min_channel_shift = std::min(min_channel_shift, shift);
        };
        check_vec(actual.vexx_band, oracle.vexx_band, entering_dft.vexx_band, true);
        check_vec(actual.sigc_band_re, oracle.sigc_band_re, entering_dft.sigc_band_re, true);
        check_vec(actual.sigc_band_im, oracle.sigc_band_im, entering_dft.sigc_band_im, false);
        check_vec(actual.vexx_grid, oracle.vexx_grid, entering_dft.vexx_grid, true);
        check_vec(actual.sigc_grid_re, oracle.sigc_grid_re, entering_dft.sigc_grid_re, true);
        check_vec(actual.sigc_grid_im, oracle.sigc_grid_im, entering_dft.sigc_grid_im, false);
        require(max_oracle_err < 1.0e-12,
                "Post-QSGW lazy EXX/G0W0 getter reused stale cached projections");
        require(min_channel_shift > 1.0e-4,
                "Post-QSGW projection control did not move away from entering DFT state");
    };

    const std::string ckpt_path =
        "test_hartree_post_run_ckpt_np" + std::to_string(comm.nprocs) + ".bin";
    if (comm.is_root()) std::remove(ckpt_path.c_str());
    comm.barrier();

    PostRunProjections entering_dft_proj;
    {
        auto h_dft = make_band_handler();
        entering_dft_proj = evaluate_projections_band_first(h_dft.get());
    }
    {
        auto h_step1 = make_band_handler();
        // Pre-populate entering-state band projections before QSGW starts.
        (void)evaluate_projections_band_first(h_step1.get());
        LibrpaQsgwControls controls;
        librpa_init_qsgw_controls(&controls);
        controls.min_iterations = 1;
        controls.max_iterations = 1;
        controls.export_hamiltonian = 0;
        controls.output_qp = 0;
        controls.checkpoint_file = ckpt_path.c_str();
        controls.update_hartree = 1;
        controls.hartree_inner = 1;
        std::unique_ptr<LibrpaQsgwTask, decltype(&librpa_delete_qsgw_task)> task(
            librpa_create_qsgw_task(h_step1.get(), &opts, &controls), librpa_delete_qsgw_task);
        librpa_prepare_qsgw_task(task.get());
        librpa_set_qsgw_input(task.get(), comm.is_root() ? &band_input : nullptr);
        librpa_run_qsgw_task(task.get());

        const auto ds1 = api::get_dataset_instance(h_step1.get());
        require(!ds1->p_exx && !ds1->p_g0w0 && !ds1->p_chi0 && !ds1->is_band_calc_done,
                "Completed QSGW task left stale compute objects or is_band_calc_done armed");
        auto h_oracle1 = clone_live_state_to_fresh_handler(h_step1.get());
        assert_projections_match_oracle(evaluate_projections_band_first(h_step1.get()),
                                        evaluate_projections_band_first(h_oracle1.get()),
                                        entering_dft_proj);
    }
    {
        // Checkpoint restore onto a handler carrying pre-populated band caches must also
        // invalidate stale compute objects and produce clean post-run projections.
        auto h_resumed = make_band_handler();
        (void)evaluate_projections_band_first(h_resumed.get());
        {
            const auto ds_pre = api::get_dataset_instance(h_resumed.get());
            require(ds_pre->p_exx && ds_pre->p_g0w0,
                    "Pre-restore handler expected populated compute objects");
        }
        LibrpaQsgwControls controls;
        librpa_init_qsgw_controls(&controls);
        controls.min_iterations = 1;
        controls.max_iterations = 2;
        controls.export_hamiltonian = 0;
        controls.output_qp = 0;
        controls.restart_file = ckpt_path.c_str();
        controls.checkpoint_file = "none";
        controls.update_hartree = 1;
        controls.hartree_inner = 1;
        std::unique_ptr<LibrpaQsgwTask, decltype(&librpa_delete_qsgw_task)> task(
            librpa_create_qsgw_task(h_resumed.get(), &opts, &controls), librpa_delete_qsgw_task);
        librpa_prepare_qsgw_task(task.get());
        librpa_set_qsgw_input(task.get(), comm.is_root() ? &band_input : nullptr);
        librpa_run_qsgw_task(task.get());

        const auto ds2 = api::get_dataset_instance(h_resumed.get());
        require(!ds2->p_exx && !ds2->p_g0w0 && !ds2->p_chi0 && !ds2->is_band_calc_done,
                "Resumed QSGW task left stale compute objects or is_band_calc_done armed");
        auto h_oracle2 = clone_live_state_to_fresh_handler(h_resumed.get());
        assert_projections_match_oracle(evaluate_projections_band_first(h_resumed.get()),
                                        evaluate_projections_band_first(h_oracle2.get()),
                                        entering_dft_proj);
    }
    comm.barrier();
    if (comm.is_root()) std::remove(ckpt_path.c_str());

    // 4. A rank-local band-diagonalization failure (whether on root or on a non-root rank)
    //    must propagate collectively across all MPI ranks without hanging, roll back both
    //    grid and band live MeanFields, and leave compute caches invalidated.
    if (comm.nprocs >= 2)
    {
        class InjectBandDiagFailure final : public qsgw::TaskExtension
        {
        public:
            explicit InjectBandDiagFailure(int target_rank) : target_rank_(target_rank) {}
            void initialize(qsgw::TaskContext& ctx, const LibrpaOptions&, int) override
            {
                if (ctx.comm_h.myid == target_rank_)
                    ctx.mf_band.get_eigenvectors()[0][0].erase(0);
            }
            bool wants_response(int) const override { return false; }
            void evaluate_response(qsgw::TaskContext&, const LibrpaOptions&, const Chi0QMap&, int,
                                   int) override
            {
            }
            void state_updated(qsgw::TaskContext&, int) override {}
            void read_checkpoint(qsgw::TaskContext&, const std::string&, int) override {}
            void write_checkpoint(const qsgw::TaskContext&, const std::string&, int) const override
            {
            }
            void evaluate_final(qsgw::TaskContext&, const LibrpaOptions&, int) override {}

        private:
            int target_rank_;
        };

        for (const int failing_rank : {0, comm.nprocs - 1})
        {
            auto h_fail = make_band_handler();
            const auto ds_fail = api::get_dataset_instance(h_fail.get());
            const double e0_before = ds_fail->mf.get_eigenvals()[0](0, 0);
            const double eb_before = ds_fail->mf_band.get_eigenvals()[0](0, 0);
            std::array<cplxdb, 4> wfc_before{}, bwfc_before{};
            for (int i = 0; i < 4; ++i)
            {
                wfc_before[i] = ds_fail->mf.get_eigenvectors().at(0).at(0).at(0).c[i];
                bwfc_before[i] = ds_fail->mf_band.get_eigenvectors().at(0).at(0).at(0).c[i];
            }

            LibrpaQsgwControls controls;
            librpa_init_qsgw_controls(&controls);
            controls.min_iterations = 1;
            controls.max_iterations = 1;
            controls.export_hamiltonian = 0;
            controls.output_qp = 0;
            controls.checkpoint_file = "none";
            controls.update_hartree = 1;
            controls.hartree_inner = 1;
            std::unique_ptr<LibrpaQsgwTask, decltype(&librpa_delete_qsgw_task)> task(
                librpa_create_qsgw_task(h_fail.get(), &opts, &controls), librpa_delete_qsgw_task);
            librpa_prepare_qsgw_task(task.get());
            librpa_set_qsgw_input(task.get(), comm.is_root() ? &band_input : nullptr);
            api::qsgw_task_instance(task.get())
                .set_extension(std::make_shared<InjectBandDiagFailure>(failing_rank));

            int local_threw = 0;
            try
            {
                librpa_run_qsgw_task(task.get());
            }
            catch (const std::exception&)
            {
                local_threw = 1;
            }
            int all_threw = 0;
            MPI_Allreduce(&local_threw, &all_threw, 1, MPI_INT, MPI_MIN, comm.comm);
            require(all_threw == 1,
                    "Rank-local QSGW band diagonalization failure did not propagate collectively");
            require(!ds_fail->p_exx && !ds_fail->p_g0w0 && !ds_fail->p_chi0 &&
                        !ds_fail->is_band_calc_done,
                    "Failed QSGW band diagonalization left stale compute objects armed");
            require(std::abs(ds_fail->mf.get_eigenvals()[0](0, 0) - e0_before) == 0.0 &&
                        std::abs(ds_fail->mf_band.get_eigenvals()[0](0, 0) - eb_before) == 0.0,
                    "Failed QSGW band diagonalization did not roll back grid/band eigenvalues");
            const auto& wfc_after = ds_fail->mf.get_eigenvectors().at(0).at(0).at(0);
            for (int i = 0; i < 4; ++i)
                require(std::abs(wfc_after.c[i] - wfc_before[i]) == 0.0,
                        "Failed QSGW band diagonalization did not roll back grid eigenvectors");
            if (comm.myid != failing_rank)
            {
                const auto& bwfc_after = ds_fail->mf_band.get_eigenvectors().at(0).at(0).at(0);
                for (int i = 0; i < 4; ++i)
                    require(std::abs(bwfc_after.c[i] - bwfc_before[i]) == 0.0,
                            "Failed QSGW band diagonalization mutated band eigenvectors");
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    global::init_global_mpi(MPI_COMM_WORLD);
    global::init_global_io(false, "stdout", false);
    int failure = 0;
    try
    {
        const auto& comm = global::mpi_comm_global_h;
        check_even_mesh(comm);
        check_qsgw_hartree_inner_api_contracts(comm);
        double error = 0.0;
        for (double shift : {0.0, 1.0 / 6.0})
        {
            Fixture fixture(shift);
            const auto reference = finite_supercell_reference(fixture);
            const auto cs = fixture.distributed_cs(comm);
            const auto actual = compute_hartree_ao_k(fixture.ao, fixture.aux, cs, fixture.metric,
                                                     fixture.pbc, fixture.density, comm);
            double norm = 0.0;
            for (int k = 0; k != nk; ++k)
            {
                error = std::max(error, matrix_error(actual.at(k), reference[k]));
                for (std::size_t n = 0; n != reference[k].size(); ++n)
                    norm = std::max(norm, std::abs(reference[k].ptr()[n]));
            }
            require(norm > 1e-4, "Hartree oracle fixture is accidentally zero");
            require(error < 2e-12, "LibRI Hartree differs from finite-supercell AO ERI oracle");
            std::vector<Vector3_Order<double>> targets = fixture.pbc.kfrac_list;
            targets.push_back({0.173, 0.0, 0.0});
            targets.push_back({-0.219, 0.0, 0.0});
            const std::map<atom_t, Vector3_Order<double>> positions{{0, {0.0, 0.0, 0.0}},
                                                                    {1, {0.25, 0.0, 0.0}}};
            double direct_difference = 0.0;
            const auto direct = arbitrary_k_eri_reference(fixture, targets);
            for (int convention : {0, 1})
            {
                const AtomPairBvKRemap<atom_t> remap(positions, fixture.pbc.Rlist,
                                                     fixture.pbc.period, fixture.pbc.latvec,
                                                     convention);
                const auto path =
                    compute_hartree_ao_k(fixture.ao, fixture.aux, cs, fixture.metric, fixture.pbc,
                                         fixture.density, comm, &targets, remap);
                for (std::size_t k = 0; k != targets.size(); ++k)
                {
                    // Independent three-point cardinal trigonometric interpolant
                    // of the explicit four-AO mesh oracle (not kernel output).
                    Matz expected(nao, nao, MAJOR::COL);
                    for (int mesh = 0; mesh != nk; ++mesh)
                    {
                        const double weight =
                            (1.0 + 2.0 * std::cos(two_pi * (targets[k].x -
                                                            fixture.pbc.kfrac_list[mesh].x))) /
                            nk;
                        for (int a = 0; a != nao; ++a)
                            for (int b = 0; b != nao; ++b)
                                expected(a, b) += weight * reference[mesh](a, b);
                    }
                    require(matrix_error(path.at(static_cast<int>(k)), expected) < 2e-12,
                            "Hartree path differs from finite-mesh trigonometric oracle");
                    if (k < nk)
                        require(matrix_error(path.at(static_cast<int>(k)), actual.at(k)) < 2e-12,
                                "Hartree BvK interpolation failed mesh roundtrip");
                    direct_difference = std::max(
                        direct_difference, matrix_error(path.at(static_cast<int>(k)), direct[k]));
                }
            }
            require(
                direct_difference > 1e-4,
                "Hartree control does not distinguish mesh interpolation from raw-R projection");

            std::vector<Matz> zero;
            for (int k = 0; k != nk; ++k) zero.emplace_back(nao, nao, MAJOR::COL);
            const auto zero_result = compute_hartree_ao_k(fixture.ao, fixture.aux, cs,
                                                          fixture.metric, fixture.pbc, zero, comm);
            for (int k = 0; k != nk; ++k)
                require(matrix_error(zero_result.at(k), zero[k]) < 1e-15,
                        "Zero Hartree feedback changed the reference");
        }
        for (const auto& spins : std::initializer_list<std::pair<int, int>>{{1, 1}, {2, 1}, {1, 2}})
        {
            check_density(spins.first, spins.second, true, false);
            check_density(spins.first, spins.second, false, false);
            check_density(spins.first, spins.second, false, true);
        }
        check_qsgw_dense_hartree_dimension_limit(comm);
        check_qsgw_default_two_ev_hamiltonian_cut(comm);
        if (comm.is_root())
            std::cout << "HARTREE_RESULT ranks=" << comm.nprocs << " max_ao_eri_error=" << error
                      << '\n';
    }
    catch (const std::exception& e)
    {
        std::cerr << "Hartree control failed: " << e.what() << '\n';
        failure = 1;
    }
    int any_failure = 0;
    MPI_Allreduce(&failure, &any_failure, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    global::finalize_global_io();
    global::finalize_global_mpi();
    MPI_Finalize();
    return any_failure;
}
