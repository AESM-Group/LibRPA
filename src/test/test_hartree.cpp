#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "../api/dataset_helper.h"
#include "../api/hartree_input.h"
#include "../api/instance_manager.h"
#include "../api/qsgw_helper.h"
#include "../core/hartree.h"
#include "../io/global_io.h"
#include "../mpi/collective_stage.h"
#include "../mpi/global_mpi.h"
#include "librpa.hpp"
#include "librpa_compute.h"
#include "librpa_handler.h"
#include "librpa_input.h"
#include "librpa_options.h"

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
        for (int j = 0; j != a.nc(); ++j)
        {
            const double diff = std::abs(a(i, j) - b(i, j));
            error = std::isfinite(diff) ? std::max(error, diff)
                                        : std::numeric_limits<double>::infinity();
        }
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

void check_strict_2d_hartree_api(const MpiCommHandler& comm)
{
    Fixture fixture(0.0);
    std::vector<double> ref_re, ref_im;
    for (bool use_shrink : {false, true})
    {
        std::vector<double> mode_ref_re, mode_ref_im;
        for (bool use_2d_block : {false, true})
        {
            librpa::Handler handler(comm.comm);
            const double lattice[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
            const double reciprocal[9] = {two_pi, 0, 0, 0, two_pi, 0, 0, 0, two_pi};
            handler.set_scf_dimension(1, nk, nao, nao, 1);
            handler.set_ao_basis_wfc({2, 1});
            if (use_shrink)
            {
                // Unequal full ({2, 2} -> 4) vs shrunk ({1, 2} -> 3) auxiliary dimensions.
                handler.set_ao_basis_aux({2, 2});
                handler.set_ao_basis_aux_shrink({1, 2});
            }
            else
            {
                handler.set_ao_basis_aux({1, 2});
            }
            librpa_set_basis_convention(const_cast<LibrpaHandler*>(handler.get_c_handler()), 1, 0,
                                        LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                                        LIBRPA_RSH_COEFF_1_M);
            handler.set_latvec_and_G(lattice, reciprocal);
            handler.set_atoms({0, 1}, {0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
            std::vector<double> kvecs;
            for (int k = 0; k != nk; ++k)
            {
                kvecs.push_back(two_pi * static_cast<double>(k) / nk);
                kvecs.push_back(0.0);
                kvecs.push_back(0.0);
            }
            handler.set_kgrids_kvec(nk, 1, 1, kvecs);

            std::vector<double> wg(nk * nao, 0.0), ekb(nk * nao, 0.0);
            for (int k = 0; k != nk; ++k)
            {
                for (int b = 0; b != nao; ++b)
                {
                    ekb[k * nao + b] = b == 0 ? -0.5 : 0.5 + 0.1 * b;
                    wg[k * nao + b] = b == 0 ? 2.0 : 0.0;
                }
                std::vector<cplxdb> wfc(nao * nao);
                for (int b = 0; b != nao; ++b)
                    for (int a = 0; a != nao; ++a)
                        wfc[b * nao + a] = std::polar(1.0 / std::sqrt(double(nao)),
                                                      0.37 * (a + 1) * (b + 1) + 0.21 * k);
                handler.set_wfc_packed(0, k, nao, nao, wfc.data());
            }
            handler.set_wg_ekb_efermi(1, nk, nao, wg.data(), ekb.data(), 0.0);

            const auto local_cs = fixture.distributed_cs(comm);
            for (const auto& [atom_i, jr_map] : local_cs.data_libri)
            {
                for (const auto& [jr, tensor] : jr_map)
                {
                    const int atom_j = jr.first;
                    const int r_arr[3] = {jr.second[0], jr.second[1], jr.second[2]};
                    const int nmu = static_cast<int>(tensor.shape[0]);
                    const int ni = static_cast<int>(tensor.shape[1]);
                    const int nj = static_cast<int>(tensor.shape[2]);
                    std::vector<double> packed(static_cast<std::size_t>(nmu) * ni * nj);
                    for (int ia = 0; ia != ni; ++ia)
                        for (int jb = 0; jb != nj; ++jb)
                            for (int mu = 0; mu != nmu; ++mu)
                                packed[(ia * nj + jb) * nmu + mu] = tensor(mu, ia, jb);
                    handler.set_lri_coeff(LIBRPA_ROUTING_LIBRI, atom_i, atom_j, ni, nj, nmu, r_arr,
                                          packed.data(), use_shrink ? 1 : 0);
                }
            }

            // Supply Gamma-only (ik=0) bare Coulomb on a 3x1x1 mesh. For the 2D-block
            // variant, only root registers the block on a fresh handler without any prior
            // librpa_build_* call, exercising non-root MPI_COMM_NULL handling,
            // auto-initialized pair ownership, shrunk-basis descriptors, and require_all_q=false.
            if (!use_2d_block)
            {
                if (comm.is_root())
                {
                    for (int i = 0; i != 2; ++i)
                        for (int j = i; j != 2; ++j)
                        {
                            const int ni = static_cast<int>(fixture.aux.get_atom_nb(i));
                            const int nj = static_cast<int>(fixture.aux.get_atom_nb(j));
                            std::vector<cplxdb> block(ni * nj);
                            for (int r = 0; r != ni; ++r)
                                for (int c = 0; c != nj; ++c)
                                    block[r * nj + c] =
                                        fixture.metric(fixture.aux.get_global_index(i, r),
                                                       fixture.aux.get_global_index(j, c));
                            handler.set_aux_bare_coulomb_k_atom_pair_packed(0, i, j, ni, nj,
                                                                            block.data(), 0.0);
                        }
                }
            }
            else if (comm.is_root())
            {
                std::vector<double> full_ri(2 * naux * naux, 0.0);
                for (int r = 0; r != naux; ++r)
                    for (int c = 0; c != naux; ++c)
                    {
                        full_ri[2 * (r * naux + c)] = fixture.metric(r, c).real();
                        full_ri[2 * (r * naux + c) + 1] = fixture.metric(r, c).imag();
                    }
                librpa_set_aux_bare_coulomb_k_2d_block_packed(
                    const_cast<LibrpaHandler*>(handler.get_c_handler()), 0, 0, naux, 0, naux,
                    full_ri.data());
            }

            LibrpaOptions opts;
            librpa_init_options(&opts);
            opts.parallel_routing = LIBRPA_ROUTING_AUTO;
            opts.use_shrink_abfs = use_shrink ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
            opts.use_2d_dielectric = LIBRPA_SWITCH_OFF;
            const std::vector<int> kpts = {0, 1, 2};
            std::vector<double> re_3d(nk * nao * nao, 0.0), im_3d(nk * nao * nao, 0.0);
            std::vector<double> re_2d(nk * nao * nao, 0.0), im_2d(nk * nao * nao, 0.0);
            librpa_compute_hartree_ao(const_cast<LibrpaHandler*>(handler.get_c_handler()), &opts,
                                      nk, kpts.data(), nao, re_3d.data(), im_3d.data());
            opts.use_2d_dielectric = LIBRPA_SWITCH_ON;
            librpa_compute_hartree_ao(const_cast<LibrpaHandler*>(handler.get_c_handler()), &opts,
                                      nk, kpts.data(), nao, re_2d.data(), im_2d.data());
            double diff = 0.0, norm = 0.0;
            for (std::size_t idx = 0; idx != re_3d.size(); ++idx)
            {
                const cplxdb v3(re_3d[idx], im_3d[idx]), v2(re_2d[idx], im_2d[idx]);
                diff = std::max(diff, std::abs(v2 - v3));
                norm = std::max(norm, std::abs(v3));
            }
            require(norm > 1e-6, "2D Hartree API control produced an accidentally zero operator");
            require(diff < 1e-14, "2D Hartree API differed from 3D bare supercell Hartree");
            if (!use_2d_block)
            {
                mode_ref_re = re_2d;
                mode_ref_im = im_2d;
                if (!use_shrink)
                {
                    ref_re = re_2d;
                    ref_im = im_2d;
                }
            }
            else
            {
                double layout_diff = 0.0;
                for (std::size_t idx = 0; idx != re_2d.size(); ++idx)
                    layout_diff = std::max(layout_diff,
                                           std::abs(cplxdb(re_2d[idx], im_2d[idx]) -
                                                    cplxdb(mode_ref_re[idx], mode_ref_im[idx])));
                require(layout_diff < 1e-14,
                        "Gamma-only root 2D-block Hartree API differed from atom-pair Hartree API");
            }
            if (use_shrink)
            {
                double shrink_diff = 0.0;
                for (std::size_t idx = 0; idx != re_2d.size(); ++idx)
                    shrink_diff = std::max(shrink_diff,
                                           std::abs(cplxdb(re_2d[idx], im_2d[idx]) -
                                                    cplxdb(ref_re[idx], ref_im[idx])));
                require(shrink_diff < 1e-14,
                        "Shrunk-basis Hartree API differed from full-basis reference");
            }

            // Cut EXX with complete cut 2D blocks and a Gamma-only bare metric must succeed
            // even after the cached Gamma-only Hartree redistribution on the same handler.
            if (!use_shrink && use_2d_block)
            {
                if (comm.is_root())
                {
                    std::vector<double> cut_ri(2 * naux * naux, 0.0);
                    for (int r = 0; r != naux; ++r)
                        for (int c = 0; c != naux; ++c)
                        {
                            cut_ri[2 * (r * naux + c)] = 0.5 * fixture.metric(r, c).real();
                            cut_ri[2 * (r * naux + c) + 1] = 0.5 * fixture.metric(r, c).imag();
                        }
                    for (int iq = 0; iq != nk; ++iq)
                        librpa_set_aux_cut_coulomb_k_2d_block_packed(
                            const_cast<LibrpaHandler*>(handler.get_c_handler()), iq, 0, naux, 0,
                            naux, cut_ri.data());
                }
                LibrpaOptions exx_opts;
                librpa_init_options(&exx_opts);
                exx_opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
                exx_opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
                exx_opts.use_shrink_abfs = LIBRPA_SWITCH_OFF;
                librpa_build_exx(const_cast<LibrpaHandler*>(handler.get_c_handler()), &exx_opts);
                // Cached cut-only EXX call must also succeed without requiring full bare coverage.
                librpa_build_exx(const_cast<LibrpaHandler*>(handler.get_c_handler()), &exx_opts);
            }

            if (!use_shrink)
            {
                LibrpaQsgwControls controls;
                librpa_init_qsgw_controls(&controls);
                controls.update_hartree = 1;
                opts.replace_w_head = LIBRPA_SWITCH_OFF;
                LibrpaQsgwTask* task = librpa_create_qsgw_task(
                    const_cast<LibrpaHandler*>(handler.get_c_handler()), &opts, &controls);
                try
                {
                    librpa_prepare_qsgw_task(task);
                }
                catch (...)
                {
                    librpa_delete_qsgw_task(task);
                    throw;
                }
                librpa_delete_qsgw_task(task);
            }
        }
    }
}

void check_qsgw_dense_hartree_dimension_limit(const MpiCommHandler& comm)
{
    librpa::Handler handler(comm.comm);
    const double lattice[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    const double reciprocal[9] = {two_pi / 10, 0, 0, 0, two_pi / 10, 0, 0, 0, two_pi / 10};
    handler.set_scf_dimension(1, 1, 2, 2, 1);
    handler.set_ao_basis_wfc({2});
    handler.set_ao_basis_aux({1});
    librpa_set_basis_convention(const_cast<LibrpaHandler*>(handler.get_c_handler()), 1, 0,
                                LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                                LIBRPA_RSH_COEFF_1_M);
    handler.set_latvec_and_G(lattice, reciprocal);
    handler.set_atoms({0}, {0.0, 0.0, 0.0});
    handler.set_kgrids_kvec(1, 1, 1, {0.0, 0.0, 0.0});
    const double wg[2] = {2.0, 0.0};
    const double ekb[2] = {-0.5, 0.5};
    const cplxdb wfc[4] = {1.0, 0.0, 0.0, 1.0};
    handler.set_wg_ekb_efermi(1, 1, 2, wg, ekb, 0.0);
    handler.set_wfc_packed(0, 0, 2, 2, wfc);

    librpa::Options opts;
    opts.parallel_routing = LIBRPA_ROUTING_AUTO;
    opts.replace_w_head = LIBRPA_SWITCH_OFF;
    LibrpaQsgwControls controls;
    librpa_init_qsgw_controls(&controls);
    controls.update_hartree = 1;
    controls.export_hamiltonian = 0;

    auto task = handler.create_qsgw_task(opts, controls);
    librpa_prepare_qsgw_task(task.get());

    const double vxc_ri[8] = {-0.2, 0.0, 0.0, 0.0, 0.0, 0.0, -0.1, 0.0};
    const LibrpaQsgwMatrix vxc_view{0, 0, 2, 1, vxc_ri};
    const double dummy_q0[2] = {1.0, 0.0};
    LibrpaQsgwInput input{};
    input.n_vxc = 1;
    input.vxc = &vxc_view;
    input.hartree_n_aux = 46341;  // 2 * 46341^2 > INT_MAX
    input.hartree_coulomb_q0_ri = dummy_q0;

    bool threw = false;
    std::string message;
    try
    {
        librpa_set_qsgw_input(task.get(), comm.is_root() ? &input : nullptr);
    }
    catch (const std::exception& e)
    {
        threw = true;
        message = e.what();
    }
    require(threw, "Oversized QSGW Hartree metric did not fail");
    if (comm.is_root())
        require(message.find("QSGW matrix dimensions/storage are invalid") != std::string::npos ||
                    message.find("exceeds dense MPI limits") != std::string::npos,
                "Unexpected root diagnostic for oversized QSGW Hartree metric");
    else
        require(message.find("failed on another rank") != std::string::npos,
                "Unexpected non-root diagnostic for oversized QSGW Hartree metric");

    // Standalone librpa_compute_hartree_ao rejects basis_aux > sqrt(INT_MAX) before density build.
    handler.set_ao_basis_aux({46341});
    const int kpt0 = 0;
    double re_out[4]{}, im_out[4]{};
    threw = false;
    message.clear();
    try
    {
        librpa_compute_hartree_ao(const_cast<LibrpaHandler*>(handler.get_c_handler()), &opts, 1,
                                  &kpt0, 2, re_out, im_out);
    }
    catch (const std::exception& e)
    {
        threw = true;
        message = e.what();
    }
    require(threw, "Oversized standalone Hartree auxiliary basis did not fail");
    require(message.find("exceeds dense MPI limits") != std::string::npos ||
                message.find("failed on another rank") != std::string::npos,
            "Unexpected diagnostic for oversized standalone Hartree auxiliary basis");

    // Allocation-free standalone AO dimension overflow check (46341 AOs, 1 band, 1 aux).
    {
        librpa::Handler ao_handler(comm.comm);
        ao_handler.set_scf_dimension(1, 1, 1, 46341, 1);
        ao_handler.set_ao_basis_wfc({46341});
        ao_handler.set_ao_basis_aux({1});
        librpa_set_basis_convention(const_cast<LibrpaHandler*>(ao_handler.get_c_handler()), 1, 0,
                                    LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                                    LIBRPA_RSH_COEFF_1_M);
        ao_handler.set_latvec_and_G(lattice, reciprocal);
        ao_handler.set_atoms({0}, {0.0, 0.0, 0.0});
        ao_handler.set_kgrids_kvec(1, 1, 1, {0.0, 0.0, 0.0});
        threw = false;
        message.clear();
        try
        {
            librpa_compute_hartree_ao(const_cast<LibrpaHandler*>(ao_handler.get_c_handler()), &opts,
                                      0, nullptr, 46341, nullptr, nullptr);
        }
        catch (const std::exception& e)
        {
            threw = true;
            message = e.what();
        }
        require(threw, "Oversized standalone Hartree AO basis did not fail");
        require(message.find("exceed dense MPI limits") != std::string::npos ||
                    message.find("failed on another rank") != std::string::npos,
                "Unexpected diagnostic for oversized standalone Hartree AO basis");
    }

    // Allocation-free padded atom-pair ownership buffer overflow check (46340 atoms on 2x2 grid:
    // max local triangular pairs = 268436035, 4 * 268436035 * 2 = 2147488280 > INT_MAX).
    if (comm.nprocs == 4)
    {
        Dataset ds_owner(comm.comm);
        const std::vector<std::size_t> nbs_46340(46340, 1);
        ds_owner.basis_wfc.set(nbs_46340);
        ds_owner.basis_aux.set(nbs_46340);
        threw = false;
        message.clear();
        try
        {
            initialize_ds_atpairs_local(ds_owner, LIBRPA_ROUTING_LIBRI);
        }
        catch (const std::exception& e)
        {
            threw = true;
            message = e.what();
        }
        require(threw, "Oversized padded atom-pair ownership count did not fail before allocation");
        require(message.find("exceeds dense MPI integer limits") != std::string::npos,
                "Unexpected diagnostic for padded atom-pair ownership overflow");
        ds_owner.free();
    }
}

using TracedMap = std::map<std::tuple<int, std::string, int>, Matz>;

TracedMap parse_qsgw_matrix_trace(const std::string& text, int default_dim)
{
    TracedMap out;
    std::istringstream in(text);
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
        if (ch != 0 || sp != 0 || fi != -1) continue;
        const auto key = std::make_tuple(iter, comp, kp);
        auto it = out.find(key);
        if (it == out.end())
        {
            const int nr = comp == "occupation" ? 1 : default_dim;
            it = out.emplace(key, Matz(nr, default_dim, MAJOR::ROW)).first;
        }
        it->second(r, c) = {re, im};
    }
    return out;
}

void check_qsgw_ibz_coulomb_rotation_and_indexing(const MpiCommHandler& comm)
{
    // Subtest A: 2x2x1 C4 crystal-star real auxiliary p-shell rotation after
    // QSGW Task::prepare() expands pbc.klist to the 4-point full mesh while pbc.klist_coul
    // remains on the 3 IBZ points {Gamma, X, M}.
    {
        constexpr int nb = 4;  // {s, p_y, p_z, p_x}
        const double lat[9] = {4, 0, 0, 0, 4, 0, 0, 0, 12};
        const double gx = two_pi / 4.0, gy = two_pi / 4.0, gz = two_pi / 12.0;
        const double rec[9] = {gx, 0, 0, 0, gy, 0, 0, 0, gz};
        const std::size_t nbs_wfc[1] = {4};
        const int nsh_wfc[1] = {2}, lsh_wfc[2] = {0, 1};
        const std::size_t nbs_aux[1] = {3};
        const int nsh_aux[1] = {1}, lsh_aux[1] = {1};

        auto run_c4_case = [&](bool use_ibz) -> TracedMap
        {
            librpa::Handler handler(comm.comm);
            const int n_scf = use_ibz ? 3 : 4;
            handler.set_scf_dimension(1, n_scf, nb, nb, 1);
            librpa_set_ao_basis_wfc(const_cast<LibrpaHandler*>(handler.get_c_handler()), 1, nbs_wfc, nsh_wfc, lsh_wfc);
            librpa_set_ao_basis_aux(const_cast<LibrpaHandler*>(handler.get_c_handler()), 1, nbs_aux, nsh_aux, lsh_aux);
            librpa_set_basis_convention(const_cast<LibrpaHandler*>(handler.get_c_handler()), 1, 0, LIBRPA_ANGULAR_ORDER_NATURAL,
                                        LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M);
            handler.set_latvec_and_G(lat, rec);
            handler.set_atoms({0}, {0.0, 0.0, 0.0});

            const double kvecs_full[12] = {0.0,      0.0,      0.0, 0.5 * gx, 0.0,      0.0,
                                           0.0,      0.5 * gy, 0.0, 0.5 * gx, 0.5 * gy, 0.0};
            const double kvecs_ibz[9] = {0.0,      0.0, 0.0,      0.5 * gx, 0.0,
                                         0.0,      0.5 * gx, 0.5 * gy, 0.0};
            const int full_to_scf[4] = {0, 1, 1, 2};
            if (use_ibz)
            {
                librpa_set_irreducible_kgrids_kvec(const_cast<LibrpaHandler*>(handler.get_c_handler()), 2, 2, 1, 3, kvecs_ibz, 4,
                                                   kvecs_full, full_to_scf);
                const int rotmats[36] = {
                    1, 0, 0, 0, 1, 0, 0, 0, 1,   // E
                    0, -1, 0, 1, 0, 0, 0, 0, 1,  // C4z
                    -1, 0, 0, 0, -1, 0, 0, 0, 1, // C2z
                    0, 1, 0, -1, 0, 0, 0, 0, 1   // C4z^-1
                };
                const double trans[12] = {};
                librpa_set_symmetry_operations(const_cast<LibrpaHandler*>(handler.get_c_handler()), 4, 1, rotmats, trans);
            }
            else
            {
                librpa_set_kgrids_kvec(const_cast<LibrpaHandler*>(handler.get_c_handler()), 2, 2, 1, 4, kvecs_full, nullptr);
            }

            // C4-covariant eigenpairs: band 0 is pure s (occupied), bands 1,2 are
            // the degenerate {p_y, p_x} E doublet, band 3 is p_z.
            const double e_gamma[4] = {-0.60, 0.45, 0.45, 0.85};
            const double e_xy[4] = {-0.55, 0.50, 0.50, 0.90};
            const double e_m[4] = {-0.50, 0.55, 0.55, 0.95};
            std::vector<double> wg(n_scf * nb, 0.0), ekb(n_scf * nb, 0.0);
            for (int ik = 0; ik != n_scf; ++ik)
            {
                const double* src_e =
                    use_ibz ? (ik == 0 ? e_gamma : (ik == 1 ? e_xy : e_m))
                            : (ik == 0 ? e_gamma : (ik == 3 ? e_m : e_xy));
                for (int b = 0; b != nb; ++b) ekb[ik * nb + b] = src_e[b];
                if (use_ibz)
                    wg[ik * nb + 0] = ik == 1 ? 3.0 : 1.5;  // N_IBZ * (m_i / 4) * 2
                else
                    wg[ik * nb + 0] = 2.0;

                // Map bands {0, 1, 2, 3} -> AOs {s(0), p_y(1), p_x(3), p_z(2)}
                std::vector<cplxdb> wfc(nb * nb, 0.0);
                wfc[0 * nb + 0] = 1.0;
                wfc[1 * nb + 1] = 1.0;
                wfc[2 * nb + 3] = 1.0;
                wfc[3 * nb + 2] = 1.0;
                handler.set_wfc_packed(0, ik, nb, nb, wfc.data());
            }
            handler.set_wg_ekb_efermi(1, n_scf, nb, wg.data(), ekb.data(), 0.0);

            const auto ds = api::get_dataset_instance(handler);
            initialize_ds_atpairs_local(*ds, LIBRPA_ROUTING_LIBRI);
            if (comm.is_root())
            {
                // Synthetic C4-covariant coupling (invariant under C4z rotations in the xy plane)
                std::vector<double> cs(nb * nb * 3, 0.0);
                for (int m = 0; m != 3; ++m)
                {
                    cs[(0 * nb + (1 + m)) * 3 + m] = 0.35;
                    cs[((1 + m) * nb + 0) * 3 + m] = 0.35;
                }
                for (int a = 0; a != nb; ++a) cs[(a * nb + a) * 3 + 1] += 0.20;
                const int origin[3] = {0, 0, 0};
                handler.set_lri_coeff(LIBRPA_ROUTING_LIBRI, 0, 0, nb, nb, 3, origin, cs.data());
            }
            if (std::find(ds->atpairs_local.begin(), ds->atpairs_local.end(), atpair_t{0, 0}) !=
                ds->atpairs_local.end())
            {
                auto set_diag3 = [&](int ik, double d0, double d1, double d2)
                {
                    const cplxdb v[9] = {d0, 0.0, 0.0, 0.0, d1, 0.0, 0.0, 0.0, d2};
                    handler.set_aux_bare_coulomb_k_atom_pair_packed(ik, 0, 0, 3, 3, v, 0.0);
                    handler.set_aux_cut_coulomb_k_atom_pair_packed(ik, 0, 0, 3, 3, v, 0.0);
                };
                if (use_ibz)
                {
                    set_diag3(0, 1.5, 1.2, 1.5);  // Gamma
                    set_diag3(1, 0.6, 1.1, 1.8);  // X: unequal in-plane (P_y=0.6, P_x=1.8)
                    set_diag3(2, 0.9, 0.7, 0.9);  // M
                }
                else
                {
                    set_diag3(0, 1.5, 1.2, 1.5);  // Gamma
                    set_diag3(1, 0.6, 1.1, 1.8);  // X
                    set_diag3(2, 1.8, 1.1, 0.6);  // Y: C4-rotated (P_y=1.8, P_x=0.6)
                    set_diag3(3, 0.9, 0.7, 0.9);  // M
                }
            }

            librpa::Options opts;
            opts.parallel_routing = LIBRPA_ROUTING_AUTO;
            opts.tfgrids_type = LIBRPA_TFGRID_MINIMAX;
            opts.nfreq = 6;
            opts.use_shrink_abfs = LIBRPA_SWITCH_OFF;
            opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
            opts.replace_w_head = LIBRPA_SWITCH_OFF;
            opts.use_fullcoul_exx = LIBRPA_SWITCH_ON;
            const LibrpaSwitch sym = use_ibz ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
            opts.use_symmetry_exx = sym;
            opts.use_symmetry_rpa = sym;
            opts.use_symmetry_gw = sym;

            LibrpaQsgwControls controls;
            librpa_init_qsgw_controls(&controls);
            controls.min_iterations = 1;
            controls.max_iterations = 1;
            controls.cut_mode = 0;
            controls.update_hartree = 0;
            controls.export_hamiltonian = 0;
            controls.output_qp = 0;
            controls.output_matrices = 1;
            controls.expand_ibz = use_ibz ? 1 : 0;
            controls.checkpoint_file = "none";

            auto task = handler.create_qsgw_task(opts, controls);
            librpa_prepare_qsgw_task(task.get());

            std::vector<double> vxc_buf(static_cast<std::size_t>(n_scf) * nb * nb * 2, 0.0);
            std::vector<LibrpaQsgwMatrix> vxc_views;
            for (int ik = 0; ik != n_scf; ++ik)
            {
                double* ptr = vxc_buf.data() + static_cast<std::size_t>(ik) * nb * nb * 2;
                const double vdiag[4] = {-0.25, -0.15, -0.15, -0.10};
                for (int b = 0; b != nb; ++b) ptr[2 * (b * nb + b)] = vdiag[b];
                vxc_views.push_back({0, ik, nb, 1, ptr});
            }
            LibrpaQsgwInput input{};
            input.n_vxc = n_scf;
            input.vxc = vxc_views.data();
            librpa_set_qsgw_input(task.get(), comm.is_root() ? &input : nullptr);

            std::string trace;
            librpa_set_qsgw_output_sink(
                task.get(),
                [](const LibrpaQsgwOutput* event, void* ctx) -> int
                {
                    if (event && event->kind == LIBRPA_QSGW_MATRICES && event->text)
                        static_cast<std::string*>(ctx)->append(event->text, event->text_size);
                    return 0;
                },
                &trace);
            librpa_run_qsgw_task(task.get());
            TracedMap parsed;
            collective_all_stage(
                comm, "C4 QSGW trace parse",
                [&]()
                {
                    if (comm.is_root()) parsed = parse_qsgw_matrix_trace(trace, nb);
                });
            return parsed;
        };

        const auto ibz_trace = run_c4_case(true);
        const auto full_trace = run_c4_case(false);
        collective_all_stage(
            comm, "C4 QSGW trace comparison",
            [&]()
            {
                if (!comm.is_root()) return;
                // At Gamma (kp=0) and M (kp=3), bands 1 (p_y) and 2 (p_x) must stay
                // C4-degenerate and match the explicit rotated full-BZ run to < 1e-12.
                for (int kp : {0, 3})
                {
                    for (const char* comp : {"exx", "vc", "raw_h", "mixed_h"})
                    {
                        const auto& m_ibz = ibz_trace.at({1, comp, kp});
                        const auto& m_full = full_trace.at({1, comp, kp});
                        if (matrix_error(m_ibz, m_full) > 1.0e-12)
                            throw std::runtime_error(
                                std::string("IBZ-expanded C4 p-shell QSGW mismatch for ") + comp);
                        if (std::abs(m_ibz(1, 1) - m_ibz(2, 2)) > 1.0e-12)
                            throw std::runtime_error(
                                std::string("C4 p_x/p_y degeneracy broken in ") + comp);
                    }
                }
            });
    }

    // Subtest B: 4x1x1 producer full order [0, 1/4, 3/4, 1/2] with IBZ representatives
    // [0, 1/4, 1/2] and assignments [0, 1, 1, 2], where producer index 2 (1/2) differs from
    // expanded full-grid index 2 (3/4). Exercise actual librpa_prepare_qsgw_task with post-prepare
    // cut Coulomb input via both atom-pair and 2D-block setters, verify index 3 is rejected, and
    // confirm EXX/Vc/mixed_h match explicit full-BZ.
    {
        constexpr int nb = 2;
        const double lat[9] = {4, 0, 0, 0, 10, 0, 0, 0, 10};
        const double gx = two_pi / 4.0, gy = two_pi / 10.0, gz = two_pi / 10.0;
        const double rec[9] = {gx, 0, 0, 0, gy, 0, 0, 0, gz};
        const std::size_t nbs_wfc[1] = {2}, nbs_aux[1] = {1};
        const int nsh_wfc[1] = {2}, lsh_wfc[2] = {0, 0};
        const int nsh_aux[1] = {1}, lsh_aux[1] = {0};

        auto run_4x1_case = [&](bool use_ibz, bool use_2d_block) -> TracedMap
        {
            librpa::Handler handler(comm.comm);
            const int n_scf = use_ibz ? 3 : 4;
            handler.set_scf_dimension(1, n_scf, nb, nb, 1);
            librpa_set_ao_basis_wfc(const_cast<LibrpaHandler*>(handler.get_c_handler()), 1, nbs_wfc, nsh_wfc, lsh_wfc);
            librpa_set_ao_basis_aux(const_cast<LibrpaHandler*>(handler.get_c_handler()), 1, nbs_aux, nsh_aux, lsh_aux);
            librpa_set_basis_convention(const_cast<LibrpaHandler*>(handler.get_c_handler()), 1, 0, LIBRPA_ANGULAR_ORDER_NATURAL,
                                        LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M);
            handler.set_latvec_and_G(lat, rec);
            handler.set_atoms({0}, {0.0, 0.0, 0.0});

            // Producer full order [0, 1/4, 3/4, 1/2] with IBZ [0, 1/4, 1/2] and full_to_scf [0, 1, 1, 2].
            const double kvecs_full[12] = {0.0,       0.0, 0.0, 0.25 * gx, 0.0, 0.0,
                                           0.75 * gx, 0.0, 0.0, 0.50 * gx, 0.0, 0.0};
            const double kvecs_ibz[9] = {0.0, 0.0, 0.0, 0.25 * gx, 0.0, 0.0, 0.50 * gx, 0.0, 0.0};
            const int full_to_scf[4] = {0, 1, 1, 2};
            if (use_ibz)
            {
                librpa_set_irreducible_kgrids_kvec(const_cast<LibrpaHandler*>(handler.get_c_handler()), 4, 1, 1, 3, kvecs_ibz, 4,
                                                   kvecs_full, full_to_scf);
                const int rotmats[18] = {1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0, 0, -1, 0, 0, 0, -1};
                const double trans[6] = {};
                librpa_set_symmetry_operations(const_cast<LibrpaHandler*>(handler.get_c_handler()), 2, 1, rotmats, trans);
            }
            else
            {
                librpa_set_kgrids_kvec(const_cast<LibrpaHandler*>(handler.get_c_handler()), 4, 1, 1, 4, kvecs_full, nullptr);
            }

            // Energies keyed by [0, 1/4, 3/4, 1/2] (full) vs [0, 1/4, 1/2] (IBZ).
            const double e_by_full[4][2] = {
                {-0.60, 0.45}, {-0.52, 0.53}, {-0.52, 0.53}, {-0.44, 0.61}};
            const double e_by_ibz[3][2] = {{-0.60, 0.45}, {-0.52, 0.53}, {-0.44, 0.61}};
            std::vector<double> wg(n_scf * nb, 0.0), ekb(n_scf * nb, 0.0);
            for (int ik = 0; ik != n_scf; ++ik)
            {
                for (int b = 0; b != nb; ++b)
                    ekb[ik * nb + b] = use_ibz ? e_by_ibz[ik][b] : e_by_full[ik][b];
                wg[ik * nb + 0] = use_ibz ? (ik == 1 ? 3.0 : 1.5) : 2.0;
                const cplxdb wfc[4] = {std::cos(0.2), std::sin(0.2), -std::sin(0.2), std::cos(0.2)};
                handler.set_wfc_packed(0, ik, nb, nb, wfc);
            }
            handler.set_wg_ekb_efermi(1, n_scf, nb, wg.data(), ekb.data(), 0.0);

            const auto ds = api::get_dataset_instance(handler);
            initialize_ds_atpairs_local(*ds, LIBRPA_ROUTING_LIBRI);
            if (comm.is_root())
            {
                const double cs[4] = {0.32, 0.14, 0.14, 0.28};
                const int origin[3] = {0, 0, 0};
                handler.set_lri_coeff(LIBRPA_ROUTING_LIBRI, 0, 0, nb, nb, 1, origin, cs);
            }
            const bool owns_00 =
                std::find(ds->atpairs_local.begin(), ds->atpairs_local.end(), atpair_t{0, 0}) !=
                ds->atpairs_local.end();
            const double bare_ibz[3] = {1.8, 1.1, 0.5};
            const double bare_full[4] = {1.8, 1.1, 1.1, 0.5};
            for (int ik = 0; ik != n_scf; ++ik)
            {
                const cplxdb v = use_ibz ? bare_ibz[ik] : bare_full[ik];
                if (use_2d_block)
                {
                    if (comm.is_root())
                    {
                        const double v_ri[2] = {v.real(), v.imag()};
                        librpa_set_aux_bare_coulomb_k_2d_block_packed(
                            const_cast<LibrpaHandler*>(handler.get_c_handler()), ik, 0, 1, 0, 1,
                            v_ri);
                    }
                }
                else if (owns_00)
                {
                    handler.set_aux_bare_coulomb_k_atom_pair_packed(ik, 0, 0, 1, 1, &v, 0.0);
                }
            }

            librpa::Options opts;
            opts.parallel_routing = LIBRPA_ROUTING_AUTO;
            opts.tfgrids_type = LIBRPA_TFGRID_MINIMAX;
            opts.nfreq = 6;
            opts.use_shrink_abfs = LIBRPA_SWITCH_OFF;
            opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
            opts.replace_w_head = LIBRPA_SWITCH_OFF;
            opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
            const LibrpaSwitch sym = use_ibz ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
            opts.use_symmetry_exx = sym;
            opts.use_symmetry_rpa = sym;
            opts.use_symmetry_gw = sym;

            LibrpaQsgwControls controls;
            librpa_init_qsgw_controls(&controls);
            controls.min_iterations = 1;
            controls.max_iterations = 1;
            controls.cut_mode = 0;
            controls.update_hartree = 0;
            controls.export_hamiltonian = 0;
            controls.output_qp = 0;
            controls.output_matrices = 1;
            controls.expand_ibz = use_ibz ? 1 : 0;
            controls.checkpoint_file = "none";

            auto task = handler.create_qsgw_task(opts, controls);
            librpa_prepare_qsgw_task(task.get());

            // After librpa_prepare_qsgw_task, the IBZ handler has expanded pbc.klist to
            // [0, 1/4, 3/4, 1/2], while producer Coulomb indexing remains [0, 1/4, 1/2].
            // Verify index 3 is rejected on the IBZ handler and index 2 selects 1/2.
            if (use_ibz)
            {
                collective_all_stage(
                    comm, "Post-prepare out-of-range Coulomb index rejection",
                    [&]()
                    {
                        bool rejected_idx3 = false;
                        try
                        {
                            const cplxdb v_bad = 0.25;
                            if (use_2d_block)
                            {
                                const double v_ri[2] = {0.25, 0.0};
                                librpa_set_aux_cut_coulomb_k_2d_block_packed(
                                    const_cast<LibrpaHandler*>(handler.get_c_handler()), 3, 0, 1, 0,
                                    1, v_ri);
                            }
                            else
                            {
                                handler.set_aux_cut_coulomb_k_atom_pair_packed(3, 0, 0, 1, 1,
                                                                               &v_bad, 0.0);
                            }
                        }
                        catch (const std::exception&)
                        {
                            rejected_idx3 = true;
                        }
                        require(rejected_idx3,
                                "Post-prepare Coulomb setter accepted expanded index 3");
                    });
            }

            const double cut_ibz[3] = {1.6, 0.9, 0.3};
            const double cut_full[4] = {1.6, 0.9, 0.9, 0.3};
            for (int ik = 0; ik != n_scf; ++ik)
            {
                const cplxdb v = use_ibz ? cut_ibz[ik] : cut_full[ik];
                if (use_2d_block)
                {
                    if (comm.is_root())
                    {
                        const double v_ri[2] = {v.real(), v.imag()};
                        librpa_set_aux_cut_coulomb_k_2d_block_packed(
                            const_cast<LibrpaHandler*>(handler.get_c_handler()), ik, 0, 1, 0, 1,
                            v_ri);
                    }
                }
                else if (owns_00)
                {
                    handler.set_aux_cut_coulomb_k_atom_pair_packed(ik, 0, 0, 1, 1, &v, 0.0);
                }
            }
            if (use_ibz && !use_2d_block && owns_00)
            {
                // Confirm producer index 2 mapped directly to representative 1/2 (not 3/4).
                const auto& qhalf = ds->pbc.klist_coul.at(2);
                require(std::abs((*ds->vq_cut.at(0).at(0).at(qhalf))(0, 0) - 0.3) < 1.0e-14,
                        "Producer index 2 did not map to 1/2 representative");
            }

            std::vector<double> vxc_buf(static_cast<std::size_t>(n_scf) * nb * nb * 2, 0.0);
            std::vector<LibrpaQsgwMatrix> vxc_views;
            for (int ik = 0; ik != n_scf; ++ik)
            {
                double* ptr = vxc_buf.data() + static_cast<std::size_t>(ik) * nb * nb * 2;
                ptr[0] = -0.22;
                ptr[6] = -0.11;
                vxc_views.push_back({0, ik, nb, 1, ptr});
            }
            LibrpaQsgwInput input{};
            input.n_vxc = n_scf;
            input.vxc = vxc_views.data();
            librpa_set_qsgw_input(task.get(), comm.is_root() ? &input : nullptr);

            std::string trace;
            librpa_set_qsgw_output_sink(
                task.get(),
                [](const LibrpaQsgwOutput* event, void* ctx) -> int
                {
                    if (event && event->kind == LIBRPA_QSGW_MATRICES && event->text)
                        static_cast<std::string*>(ctx)->append(event->text, event->text_size);
                    return 0;
                },
                &trace);
            librpa_run_qsgw_task(task.get());
            TracedMap parsed;
            collective_all_stage(
                comm, "Post-prepare IBZ trace parse",
                [&]()
                {
                    if (comm.is_root()) parsed = parse_qsgw_matrix_trace(trace, nb);
                });
            return parsed;
        };

        for (const bool use_2d_block : {false, true})
        {
            const auto ibz_trace = run_4x1_case(true, use_2d_block);
            const auto full_trace = run_4x1_case(false, use_2d_block);
            collective_all_stage(
                comm, "Post-prepare IBZ indexing comparison",
                [&]()
                {
                    if (!comm.is_root()) return;
                    for (int kp = 0; kp != 4; ++kp)
                    {
                        for (const char* comp : {"exx", "vc", "mixed_h"})
                        {
                            if (matrix_error(ibz_trace.at({1, comp, kp}),
                                             full_trace.at({1, comp, kp})) > 1.0e-12)
                                throw std::runtime_error(
                                    std::string("Post-prepare IBZ cut-Coulomb indexing mismatch "
                                                "at k=") +
                                    std::to_string(kp) + " comp=" + comp);
                        }
                    }
                });
        }
    }
}

void check_strict_2d_qsgw_hartree_feedback(const MpiCommHandler& comm)
{
    Fixture fixture(0.0);
    const double lat[9] = {2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 10.0};
    const double gx = two_pi / 2.0, gy = two_pi / 3.0, gz = two_pi / 10.0;
    const double rec[9] = {gx, 0.0, 0.0, 0.0, gy, 0.0, 0.0, 0.0, gz};
    constexpr double area_bohr2 = 6.0;
    constexpr double monopole_norm2 = 1.25;

    PeriodicBoundaryData pbc_2d;
    pbc_2d.set_latvec({2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 10.0});
    pbc_2d.set_kgrids_kvec(nk, 1, 1, {0.0, 0.0, 0.0, gx / 3.0, 0.0, 0.0, 2.0 * gx / 3.0, 0.0, 0.0});

    // Build orthonormal wavefunctions at each k and exact Fourier-matched H(R), S(R), r(R)
    // so current_hr velocity has zero metric and Hamiltonian frame residuals.
    std::vector<Matz> wfc_by_k(nk, Matz(nao, nao, MAJOR::ROW));
    std::vector<std::array<double, nao>> eps_by_k(nk);
    for (int k = 0; k != nk; ++k)
    {
        eps_by_k[k] = {-0.65 + 0.04 * k, 0.35 + 0.06 * k, 0.85 + 0.05 * k};
        // Unitary 3x3 from two Givens rotations with k-dependent complex phase
        const double t1 = 0.28 + 0.11 * k, t2 = 0.34 - 0.07 * k;
        const cplxdb ph = std::polar(1.0, 0.19 * (k + 1));
        Matz u(nao, nao, MAJOR::ROW);
        u(0, 0) = std::cos(t1);
        u(0, 1) = std::sin(t1) * ph;
        u(1, 0) = -std::sin(t1) * std::conj(ph) * std::cos(t2);
        u(1, 1) = std::cos(t1) * std::cos(t2);
        u(1, 2) = std::sin(t2);
        u(2, 0) = std::sin(t1) * std::conj(ph) * std::sin(t2);
        u(2, 1) = -std::cos(t1) * std::sin(t2);
        u(2, 2) = std::cos(t2);
        // u rows are bands, columns are AOs: u * u^dagger = I
        wfc_by_k[k] = std::move(u);
    }

    // H(k)(a, b) = sum_band eps(k, band) * wfc(band, a) * conj(wfc(band, b))
    std::vector<Matz> hk;
    for (int k = 0; k != nk; ++k) hk.emplace_back(nao, nao, MAJOR::ROW);
    for (int k = 0; k != nk; ++k)
        for (int a = 0; a != nao; ++a)
            for (int b = 0; b != nao; ++b)
                for (int band = 0; band != nao; ++band)
                    hk[k](a, b) +=
                        eps_by_k[k][band] * wfc_by_k[k](band, a) * std::conj(wfc_by_k[k](band, b));

    // H(R) for Rx in {-1, 0, 1}: H(R) = (1/3) sum_k exp(-i 2*pi k_frac * Rx) H(k)
    std::vector<std::vector<double>> hr_storage(3, std::vector<double>(2 * nao * nao, 0.0));
    std::vector<LibrpaLocalizedBlock> hr_blocks(3);
    for (int ir = 0; ir != 3; ++ir)
    {
        const int rx = ir - 1;
        hr_blocks[ir].translation[0] = rx;
        hr_blocks[ir].translation[1] = 0;
        hr_blocks[ir].translation[2] = 0;
        hr_blocks[ir].row_major = 1;
        for (int a = 0; a != nao; ++a)
            for (int b = 0; b != nao; ++b)
            {
                cplxdb val = 0.0;
                for (int k = 0; k != nk; ++k)
                    val += (1.0 / nk) * std::polar(1.0, -two_pi * (static_cast<double>(k) / nk) * rx) *
                           hk[k](a, b);
                hr_storage[ir][2 * (a * nao + b)] = val.real();
                hr_storage[ir][2 * (a * nao + b) + 1] = val.imag();
            }
        hr_blocks[ir].values_ri = hr_storage[ir].data();
    }
    const LibrpaLocalizedOperator h_op{nao, 3, hr_blocks.data()};

    std::vector<double> sr_storage(2 * nao * nao, 0.0);
    for (int a = 0; a != nao; ++a) sr_storage[2 * (a * nao + a)] = 1.0;
    const LibrpaLocalizedBlock sr_block{{0, 0, 0}, sr_storage.data(), 1};
    const LibrpaLocalizedOperator s_op{nao, 1, &sr_block};

    std::vector<std::vector<double>> rr_storage(3, std::vector<double>(2 * nao * nao, 0.0));
    std::array<LibrpaLocalizedBlock, 3> rr_blocks{};
    std::array<LibrpaLocalizedOperator, 3> r_ops{};
    for (int dir = 0; dir != 3; ++dir)
    {
        for (int a = 0; a != nao; ++a)
            for (int b = 0; b != nao; ++b)
            {
                const double val = a == b ? 0.25 * (a + 1) * (dir + 1)
                                          : 0.09 * (dir + 1) / (1.0 + std::abs(a - b));
                rr_storage[dir][2 * (a * nao + b)] = val;
            }
        rr_blocks[dir] = {{0, 0, 0}, rr_storage[dir].data(), 1};
        r_ops[dir] = {nao, 1, &rr_blocks[dir]};
    }

    // Prepare unwrapped Hartree Cs blocks and dedicated 3D q=0 metric from Fixture(0.0)
    std::vector<double> q0_ri(2 * naux * naux, 0.0);
    for (int r = 0; r != naux; ++r)
        for (int c = 0; c != naux; ++c)
        {
            q0_ri[2 * (r * naux + c)] = fixture.metric(r, c).real();
            q0_ri[2 * (r * naux + c) + 1] = fixture.metric(r, c).imag();
        }
    std::vector<std::vector<double>> raw_cs_buffers;
    std::vector<LibrpaQsgwLriBlock> raw_cs_blocks;
    for (const auto& [atom_i, jr_map] : fixture.all_cs.data_libri)
    {
        for (const auto& [jr, tensor] : jr_map)
        {
            const int atom_j = jr.first;
            const int nmu = static_cast<int>(tensor.shape[0]);
            const int ni = static_cast<int>(tensor.shape[1]);
            const int nj = static_cast<int>(tensor.shape[2]);
            std::vector<double> buf(static_cast<std::size_t>(nmu) * ni * nj);
            for (int ia = 0; ia != ni; ++ia)
                for (int jb = 0; jb != nj; ++jb)
                    for (int mu = 0; mu != nmu; ++mu)
                        buf[(ia * nj + jb) * nmu + mu] = tensor(mu, ia, jb);
            raw_cs_buffers.push_back(std::move(buf));
            LibrpaQsgwLriBlock blk{};
            blk.atom_i = atom_i;
            blk.atom_j = atom_j;
            blk.translation[0] = jr.second[0];
            blk.translation[1] = jr.second[1];
            blk.translation[2] = jr.second[2];
            blk.n_aos_i = ni;
            blk.n_aos_j = nj;
            blk.n_aux_i = nmu;
            raw_cs_blocks.push_back(blk);
        }
    }
    for (std::size_t idx = 0; idx != raw_cs_blocks.size(); ++idx)
        raw_cs_blocks[idx].values = raw_cs_buffers[idx].data();

    auto configure_strict_2d_handler = [&](librpa::Handler& handler)
    {
        const std::size_t nbs_wfc[2] = {2, 1}, nbs_aux[2] = {1, 2};
        const int nsh_wfc[2] = {2, 1}, lsh_wfc[3] = {0, 0, 0};
        const int nsh_aux[2] = {1, 2}, lsh_aux[3] = {0, 0, 0};
        handler.set_scf_dimension(1, nk, nao, nao, 1);
        librpa_set_ao_basis_wfc(const_cast<LibrpaHandler*>(handler.get_c_handler()), 2, nbs_wfc, nsh_wfc, lsh_wfc);
        librpa_set_ao_basis_aux(const_cast<LibrpaHandler*>(handler.get_c_handler()), 2, nbs_aux, nsh_aux, lsh_aux);
        librpa_set_basis_convention(const_cast<LibrpaHandler*>(handler.get_c_handler()), 1, 0, LIBRPA_ANGULAR_ORDER_NATURAL,
                                    LIBRPA_RSH_COEFF_1_M, LIBRPA_RSH_COEFF_1_M);
        handler.set_latvec_and_G(lat, rec);
        handler.set_atoms({0, 1}, {0.0, 0.0, 0.0, 0.5, 0.0, 0.0});
        handler.set_kgrids_kvec(nk, 1, 1,
                                {0.0, 0.0, 0.0, gx / 3.0, 0.0, 0.0, 2.0 * gx / 3.0, 0.0, 0.0});

        std::vector<double> wg(nk * nao, 0.0), ekb(nk * nao, 0.0);
        for (int k = 0; k != nk; ++k)
        {
            for (int b = 0; b != nao; ++b) ekb[k * nao + b] = eps_by_k[k][b];
            wg[k * nao + 0] = 2.0;
            std::vector<cplxdb> wfc_flat(nao * nao);
            for (int b = 0; b != nao; ++b)
                for (int a = 0; a != nao; ++a) wfc_flat[b * nao + a] = wfc_by_k[k](b, a);
            handler.set_wfc_packed(0, k, nao, nao, wfc_flat.data());
        }
        handler.set_wg_ekb_efermi(1, nk, nao, wg.data(), ekb.data(), 0.0);

        const auto ds = api::get_dataset_instance(handler);
        initialize_ds_atpairs_local(*ds, LIBRPA_ROUTING_LIBRI);

        // Fold unwrapped Cs onto the 3x1x1 BvK mesh Rx in {-1, 0, 1} for GW/EXX
        if (comm.is_root())
        {
            for (int i = 0; i != 2; ++i)
                for (int j = 0; j != 2; ++j)
                {
                    const int nmu = static_cast<int>(fixture.aux.get_atom_nb(i));
                    const int ni = static_cast<int>(fixture.ao.get_atom_nb(i));
                    const int nj = static_cast<int>(fixture.ao.get_atom_nb(j));
                    for (int rx_bvk = -1; rx_bvk <= 1; ++rx_bvk)
                    {
                        std::vector<double> folded(static_cast<std::size_t>(nmu) * ni * nj, 0.0);
                        for (int r = -4; r <= 4; ++r)
                        {
                            int mod = ((r % nk) + nk) % nk;
                            if (mod == 2) mod = -1;
                            if (mod != rx_bvk) continue;
                            const auto& tensor = fixture.all_cs.data_libri.at(i).at({j, {r, 0, 0}});
                            for (int ia = 0; ia != ni; ++ia)
                                for (int jb = 0; jb != nj; ++jb)
                                    for (int mu = 0; mu != nmu; ++mu)
                                        folded[(ia * nj + jb) * nmu + mu] += tensor(mu, ia, jb);
                        }
                        const int r_arr[3] = {rx_bvk, 0, 0};
                        handler.set_lri_coeff(LIBRPA_ROUTING_LIBRI, i, j, ni, nj, nmu, r_arr,
                                              folded.data());
                    }
                }
        }

        // Positive-definite 2D screening Coulomb matrices: use a distinct Hermitian Gamma metric
        // (so substituting it for the dedicated Hartree metric fixture.metric would fail), and
        // make the 1/3 (iq=1) and 2/3 (iq=2) blocks exact complex-conjugate partners.
        Matz screen_q0(naux, naux, MAJOR::COL);
        Matz screen_q1(naux, naux, MAJOR::COL);
        for (int r = 0; r != naux; ++r)
            for (int c = 0; c != naux; ++c)
            {
                screen_q0(r, c) =
                    2.35 * fixture.metric(r, c) + (r == c ? cplxdb(1.4 + 0.5 * r, 0.0) : cplxdb(0.0));
                const cplxdb q1_extra =
                    r == c ? cplxdb(0.45 + 0.1 * r, 0.0)
                           : cplxdb(0.0, (r < c ? 0.14 : -0.14) / (1.0 + std::abs(r - c)));
                screen_q1(r, c) = 1.15 * fixture.metric(r, c) + q1_extra;
            }
        for (int iq = 0; iq != nk; ++iq)
        {
            for (int i = 0; i != 2; ++i)
                for (int j = i; j != 2; ++j)
                {
                    if (std::find(ds->atpairs_local.begin(), ds->atpairs_local.end(),
                                  atpair_t{static_cast<atom_t>(i), static_cast<atom_t>(j)}) ==
                        ds->atpairs_local.end())
                        continue;
                    const int ni = static_cast<int>(fixture.aux.get_atom_nb(i));
                    const int nj = static_cast<int>(fixture.aux.get_atom_nb(j));
                    std::vector<cplxdb> block(ni * nj);
                    for (int r = 0; r != ni; ++r)
                        for (int c = 0; c != nj; ++c)
                        {
                            const int gr = static_cast<int>(fixture.aux.get_global_index(i, r));
                            const int gc = static_cast<int>(fixture.aux.get_global_index(j, c));
                            block[r * nj + c] = iq == 0   ? screen_q0(gr, gc)
                                                : iq == 1 ? screen_q1(gr, gc)
                                                          : std::conj(screen_q1(gr, gc));
                        }
                    handler.set_aux_bare_coulomb_k_atom_pair_packed(iq, i, j, ni, nj, block.data(),
                                                                    0.0);
                    handler.set_aux_cut_coulomb_k_atom_pair_packed(iq, i, j, ni, nj, block.data(),
                                                                   0.0);
                }
        }
    };

    std::vector<double> vxc_buf(nk * nao * nao * 2, 0.0);
    std::vector<LibrpaQsgwMatrix> vxc_views;
    for (int k = 0; k != nk; ++k)
    {
        double* ptr = vxc_buf.data() + k * nao * nao * 2;
        for (int r = 0; r != nao; ++r)
            for (int c = 0; c != nao; ++c)
            {
                // Strong off-diagonal Hermitian Vxc guarantees state-1 density rotation
                const cplxdb val =
                    r == c ? cplxdb(-0.30 + 0.07 * r, 0.0)
                           : std::polar(0.18 / (1.0 + std::abs(r - c)), 0.25 * (r - c) * (k + 1));
                ptr[2 * (r * nao + c)] = val.real();
                ptr[2 * (r * nao + c) + 1] = val.imag();
            }
        vxc_views.push_back({0, k, nao, 1, ptr});
    }

    LibrpaNativeVelocityInput native_vel{};
    native_vel.n_spins = 1;
    native_vel.hamiltonian = &h_op;
    native_vel.overlap = s_op;
    native_vel.position[0] = r_ops[0];
    native_vel.position[1] = r_ops[1];
    native_vel.position[2] = r_ops[2];
    native_vel.inplane_area_bohr2 = area_bohr2;
    native_vel.auxiliary_monopole_norm_squared = monopole_norm2;

    librpa::Options opts;
    opts.parallel_routing = LIBRPA_ROUTING_AUTO;  // QSGW resolves AUTO -> LIBRI
    opts.tfgrids_type = LIBRPA_TFGRID_MINIMAX;
    opts.nfreq = 6;
    opts.use_shrink_abfs = LIBRPA_SWITCH_OFF;
    opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
    opts.use_2d_dielectric = LIBRPA_SWITCH_ON;
    opts.replace_w_head = LIBRPA_SWITCH_ON;
    opts.option_dielect_func = 3;
    opts.use_fullcoul_exx = LIBRPA_SWITCH_ON;
    opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
    opts.use_fullcoul_wc = LIBRPA_SWITCH_ON;
    opts.sqrt_coulomb_threshold = 0.0;

    LibrpaQsgwControls controls;
    librpa_init_qsgw_controls(&controls);
    controls.min_iterations = 2;
    controls.max_iterations = 2;
    controls.cut_mode = 0;
    controls.update_hartree = 1;
    controls.hartree_inner = 0;
    controls.velocity_mode = "current_hr";
    controls.export_hamiltonian = 0;
    controls.output_qp = 0;
    controls.output_matrices = 1;
    controls.checkpoint_file = "none";

    // Non-finite (+inf) strict-2D inplane_area_bohr2 must fail closed collectively.
    {
        librpa::Handler bad_handler(comm.comm);
        configure_strict_2d_handler(bad_handler);
        auto bad_task = bad_handler.create_qsgw_task(opts, controls);
        librpa_prepare_qsgw_task(bad_task.get());
        LibrpaQsgwInput bad_input{};
        bad_input.n_vxc = nk;
        bad_input.vxc = vxc_views.data();
        bad_input.native_operators = &native_vel;
        bad_input.inplane_area_bohr2 = std::numeric_limits<double>::infinity();
        bad_input.auxiliary_monopole_norm_squared = monopole_norm2;
        bad_input.hartree_n_aux = naux;
        bad_input.hartree_coulomb_q0_ri = q0_ri.data();
        bad_input.n_hartree_lri_blocks = static_cast<int>(raw_cs_blocks.size());
        bad_input.hartree_lri_blocks = raw_cs_blocks.data();
        librpa_set_qsgw_input(bad_task.get(), comm.is_root() ? &bad_input : nullptr);

        bool threw = false;
        std::string msg;
        try
        {
            librpa_run_qsgw_task(bad_task.get());
        }
        catch (const std::exception& e)
        {
            threw = true;
            msg = e.what();
        }
        require(threw, "Nonfinite strict-2D area did not fail closed");
        require(msg.find("inconsistent with the input lattice") != std::string::npos ||
                    msg.find("failed on another rank") != std::string::npos,
                "Unexpected diagnostic for nonfinite strict-2D area");
    }

    // 2-update strict-2D QSGW + current_hr + update_hartree=1 (lagged) + ROUTING_AUTO.
    struct SinkBuffers
    {
        std::string matrices;
        std::string hartree_csv;
    } buffers;

    {
        librpa::Handler handler(comm.comm);
        configure_strict_2d_handler(handler);
        auto task = handler.create_qsgw_task(opts, controls);
        librpa_prepare_qsgw_task(task.get());
        LibrpaQsgwInput input{};
        input.n_vxc = nk;
        input.vxc = vxc_views.data();
        input.native_operators = &native_vel;
        input.inplane_area_bohr2 = area_bohr2;
        input.auxiliary_monopole_norm_squared = monopole_norm2;
        input.hartree_n_aux = naux;
        input.hartree_coulomb_q0_ri = q0_ri.data();
        input.n_hartree_lri_blocks = static_cast<int>(raw_cs_blocks.size());
        input.hartree_lri_blocks = raw_cs_blocks.data();
        librpa_set_qsgw_input(task.get(), comm.is_root() ? &input : nullptr);
        librpa_set_qsgw_output_sink(
            task.get(),
            [](const LibrpaQsgwOutput* event, void* ctx) -> int
            {
                if (!event || !event->text) return 0;
                auto* out = static_cast<SinkBuffers*>(ctx);
                if (event->kind == LIBRPA_QSGW_MATRICES)
                    out->matrices.append(event->text, event->text_size);
                else if (event->kind == LIBRPA_QSGW_HARTREE)
                    out->hartree_csv.append(event->text, event->text_size);
                return 0;
            },
            &buffers);
        librpa_run_qsgw_task(task.get());
    }

    TracedMap traced;
    std::vector<Matz> delta_density;
    for (int k = 0; k != nk; ++k) delta_density.emplace_back(nao, nao, MAJOR::COL);
    collective_all_stage(
        comm, "Strict-2D QSGW trace extraction",
        [&]()
        {
            if (!comm.is_root()) return;
            traced = parse_qsgw_matrix_trace(buffers.matrices, nao);
            for (int k = 0; k != nk; ++k)
            {
                const auto& c0 = traced.at({0, "wfc_spinor0", k});
                const auto& c1 = traced.at({1, "wfc_spinor0", k});
                const auto& occ0 = traced.at({0, "occupation", k});
                const auto& occ1 = traced.at({1, "occupation", k});
                for (int a = 0; a != nao; ++a)
                    for (int b = 0; b != nao; ++b)
                        for (int band = 0; band != nao; ++band)
                            delta_density[k](a, b) +=
                                occ1(0, band).real() * c1(band, a) * std::conj(c1(band, b)) -
                                occ0(0, band).real() * c0(band, a) * std::conj(c0(band, b));
            }
        });
    for (int k = 0; k != nk; ++k) comm.bcast(delta_density[k].ptr(), delta_density[k].size(), 0);

    const std::map<atom_t, Vector3_Order<double>> positions{{0, {0.0, 0.0, 0.0}},
                                                            {1, {0.5, 0.0, 0.0}}};
    const AtomPairBvKRemap<atom_t> remap(positions, pbc_2d.Rlist, pbc_2d.period, pbc_2d.latvec, 0);
    const auto cs_dist = fixture.distributed_cs(comm);
    const auto expected_ao_vh =
        compute_hartree_ao_k(fixture.ao, fixture.aux, cs_dist, fixture.metric, pbc_2d,
                             delta_density, comm, &pbc_2d.kfrac_list, remap);

    collective_all_stage(
        comm, "Strict-2D QSGW Hartree trace comparison",
        [&]()
        {
            if (!comm.is_root()) return;
            // Parse LIBRPA_QSGW_HARTREE CSV for (state, phase, kpoint, kind) matrices.
            std::map<std::tuple<int, std::string, int, std::string>, Matz> csv_mats;
            {
                std::istringstream csv_in(buffers.hartree_csv);
                std::string line;
                while (std::getline(csv_in, line))
                {
                    if (line.empty() || line.rfind("state_index", 0) == 0) continue;
                    std::vector<std::string> cols;
                    std::istringstream ls(line);
                    std::string tok;
                    while (std::getline(ls, tok, ',')) cols.push_back(tok);
                    if (cols.size() < 11 || cols[2] != "grid") continue;
                    const std::string& kind = cols[5];
                    if (kind != "ao" && kind != "ks") continue;
                    const int st = std::stoi(cols[0]);
                    const std::string& phase = cols[1];
                    const int kp = std::stoi(cols[4]) - 1;
                    const int r = std::stoi(cols[6]) - 1;
                    const int c = std::stoi(cols[7]) - 1;
                    const double re = std::stod(cols[8]), im = std::stod(cols[9]);
                    const auto key = std::make_tuple(st, phase, kp, kind);
                    auto it = csv_mats.find(key);
                    if (it == csv_mats.end())
                        it = csv_mats.emplace(key, Matz(nao, nao, MAJOR::ROW)).first;
                    it->second(r, c) = {re, im};
                }
            }

            const Matz zero_mat(nao, nao, MAJOR::ROW);
            double max_vh1 = 0.0;
            for (int k = 0; k != nk; ++k)
            {
                // 1) Initial state-0 entering Hartree must vanish
                if (matrix_error(traced.at({0, "delta_vh_entering", k}), zero_mat) > 1.0e-14 ||
                    matrix_error(csv_mats.at({0, "entering", k, "ks"}), zero_mat) > 1.0e-14)
                    throw std::runtime_error("Initial strict-2D QSGW delta_vh_entering is nonzero");
                // 2) State-1 updated Hartree equals state-1 entering Hartree and matches CSV AO/KS
                const auto& dvh1_upd = traced.at({1, "delta_vh_updated", k});
                const auto& dvh1_ent = traced.at({1, "delta_vh_entering", k});
                if (matrix_error(dvh1_upd, dvh1_ent) > 1.0e-14 ||
                    matrix_error(csv_mats.at({1, "updated", k, "ao"}), expected_ao_vh.at(k)) >
                        1.0e-12)
                    throw std::runtime_error(
                        "State-1 AO Hartree matrix differs from independent compute_hartree_ao_k");
                // Project independent AO Hartree into fixed state-0 basis: C0^dagger * Vh_ao * C0
                const auto& c0 = traced.at({0, "wfc_spinor0", k});
                Matz expected_ks_vh(nao, nao, MAJOR::ROW);
                for (int r = 0; r != nao; ++r)
                    for (int c = 0; c != nao; ++c)
                        for (int a = 0; a != nao; ++a)
                            for (int b = 0; b != nao; ++b)
                                expected_ks_vh(r, c) += std::conj(c0(r, a)) *
                                                        expected_ao_vh.at(k)(a, b) * c0(c, b);
                if (matrix_error(dvh1_ent, expected_ks_vh) > 1.0e-12 ||
                    matrix_error(csv_mats.at({1, "entering", k, "ks"}), expected_ks_vh) > 1.0e-12)
                    throw std::runtime_error(
                        "State-1 KS Hartree matrix differs from projected independent AO Hartree");
                for (int r = 0; r != nao; ++r)
                    for (int c = 0; c != nao; ++c)
                        max_vh1 = std::max(max_vh1, std::abs(dvh1_ent(r, c)));

                // 3) Iteration-2 raw_h must feed back delta_vh_entering^(1):
                //    raw_h^(2) == h0^(0) - vxc_dft^(0) + exx^(2) + vc^(2) + delta_vh_entering^(1)
                const auto& h0 = traced.at({0, "h0", k});
                const auto& vxc0 = traced.at({0, "vxc_dft", k});
                const auto& exx2 = traced.at({2, "exx", k});
                const auto& vc2 = traced.at({2, "vc", k});
                const auto& raw2 = traced.at({2, "raw_h", k});
                Matz expected_raw2(nao, nao, MAJOR::ROW);
                for (int r = 0; r != nao; ++r)
                    for (int c = 0; c != nao; ++c)
                        expected_raw2(r, c) =
                            h0(r, c) - vxc0(r, c) + exx2(r, c) + vc2(r, c) + dvh1_ent(r, c);
                for (int r = 0; r != nao; ++r)
                {
                    expected_raw2(r, r) = cplxdb(expected_raw2(r, r).real(), 0.0);
                    for (int c = r + 1; c != nao; ++c)
                        expected_raw2(c, r) = std::conj(expected_raw2(r, c));
                }
                if (matrix_error(raw2, expected_raw2) > 1.0e-12)
                    throw std::runtime_error(
                        "Iteration-2 strict-2D QSGW raw_h does not include delta_vh_entering^(1)");
            }
            if (!(max_vh1 > 1.0e-6))
                throw std::runtime_error("State-1 strict-2D QSGW Hartree feedback was zero");
        });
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
        check_strict_2d_hartree_api(comm);
        check_qsgw_dense_hartree_dimension_limit(comm);
        check_qsgw_ibz_coulomb_rotation_and_indexing(comm);
        check_strict_2d_qsgw_hartree_feedback(comm);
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
