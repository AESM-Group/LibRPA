#include "timefreq.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>

#include "../io/global_io.h"
// #include "../io/stl_io_helper.h"
#include "../math/mathtools.h"
#include "../utils/base_utility.h"
#include "../utils/error.h"
#include "librpa_enums.h"
#include "minimax.h"

namespace librpa_int {

const string TFGrids::GRID_TYPES_NOTES[LIBRPA_TFGRID_COUNT] =
    {
        "Gauss-Legendre grids",
        "Gauss-Chebyshev grids of the first kind",
        "Gauss-Chebyshev grids of the second kind",
        "Minimax time-frequency grids",
        "Even-spaced frequency grids",
        "Even-spaced time-frequency grids (debug use)",
        "Split Gauss-Legendre grids",
        "Finite-beta Fermi-Dirac/Matsubara grids",
    };

const bool TFGrids::SUPPORT_TIME_GRIDS[LIBRPA_TFGRID_COUNT] =
    { false, false, false, true, false, true, false, true };

void TFGrids::set_freq()
{
    freq_nodes.resize(n_grids);
    freq_weights.resize(n_grids);
}

void TFGrids::set_time()
{
    set_time(n_grids, false);
}

void TFGrids::set_time(const size_t n_time, const bool finite_beta)
{
    // Both matrix constructors multiply their dimensions as signed int
    // (matrix.cpp:41-42, complexmatrix.cpp). Reject any shape whose element
    // count could overflow before allocating, for legacy and finite-beta grids.
    const size_t int_limit = static_cast<size_t>(std::numeric_limits<int>::max());
    if (n_time == 0 || n_time > int_limit || n_grids > int_limit / n_time)
        throw LIBRPA_RUNTIME_ERROR("time-frequency transform matrix exceeds the int size limit");

    // Strong exception guarantee: prepare every replacement object before
    // touching the live grid. The commit phase only performs pointer/metadata
    // moves and scalar assignments, which neither allocate nor throw, so a
    // failed allocation leaves the previous grid fully consistent and safe to
    // inspect through has_time_grids()/show().
    std::vector<double> new_time_nodes(n_time, 0.0);
    std::vector<double> new_time_weights(n_time, 0.0);
    ComplexMatrix new_fourier;
    matrix new_cos_t2f, new_sin_t2f, new_cos_f2t, new_sin_f2t;
    if (finite_beta)
    {
        new_fourier = ComplexMatrix(as_int(n_grids), as_int(n_time));
    }
    else
    {
        const int n = as_int(n_grids);
        new_cos_t2f = matrix(n, n);
        new_sin_t2f = matrix(n, n);
        new_cos_f2t = matrix(n, n);
        new_sin_f2t = matrix(n, n);
    }

    n_time_grids = n_time;
    time_nodes = std::move(new_time_nodes);
    time_weights = std::move(new_time_weights);
    fourier_t2f = std::move(new_fourier);
    costrans_t2f = std::move(new_cos_t2f);
    sintrans_t2f = std::move(new_sin_t2f);
    costrans_f2t = std::move(new_cos_f2t);
    sintrans_f2t = std::move(new_sin_f2t);
}

void TFGrids::clear_time_state()
{
    n_time_grids = 0;
    time_nodes.clear();
    time_weights.clear();
    finite_beta_ha_inv = 0.0;
    sparse_finite_beta_rpa_sum = false;
    costrans_t2f = matrix();
    sintrans_t2f = matrix();
    costrans_f2t = matrix();
    sintrans_f2t = matrix();
    fourier_t2f = ComplexMatrix();
}

void TFGrids::show() const
{
    using std::endl;
    using std::cout;
    using librpa_int::global::lib_printf;
    using librpa_int::global::should_output;

    if (!should_output()) return;

    // A caught allocation failure can leave a destination unset (see
    // generate_static_export). Never index the notes table with that value.
    cout << "Grid type: ";
    const int type_index = static_cast<int>(grid_type);
    if (type_index >= 0 && type_index < LIBRPA_TFGRID_COUNT)
        cout << TFGrids::GRID_TYPES_NOTES[grid_type] << endl;
    else
        cout << "unset or invalid (" << type_index << ")" << endl;
    cout << "Grid size: " << n_grids << endl;
    if (freq_nodes.size() < n_grids || freq_weights.size() < n_grids)
    {
        cout << "Frequency node & weight arrays are not initialized" << endl;
        return;
    }
    cout << "Frequency node & weight: " << endl;
    for ( size_t i = 0; i != n_grids; i++ )
        lib_printf("%2d %23.16f %23.16f\n", i, freq_nodes[i], freq_weights[i]);
    if (has_time_grids())
    {
        cout << "Time node & weight: " << endl;
        for (size_t i = 0; i != n_time_grids; i++)
            lib_printf("%2d %23.16f %23.16f\n", i, time_nodes[i], time_weights[i]);
        cout << "t->f transform: " << endl;
        if (grid_type == LIBRPA_TFGRID_FD_MATSUBARA)
        {
            cout << "Complex Fourier transform matrix (row: freq, col: time): "
                 << fourier_t2f.nr << " x " << fourier_t2f.nc << endl;
            for (int row = 0; row < fourier_t2f.nr; ++row)
                for (int col = 0; col < fourier_t2f.nc; ++col)
                    lib_printf("%4d %4d %23.16f %23.16f\n", row, col,
                               fourier_t2f(row, col).real(), fourier_t2f(row, col).imag());
        }
        else
        {
            if (costrans_t2f.size)
            {
                print_matrix("Cosine transform matrix (row: freq, col: time)", costrans_t2f);
            }
            if (sintrans_t2f.size)
            {
                print_matrix("Sine transform matrix (row: freq, col: time)", sintrans_t2f);
            }
            cout << "f->t transform: " << endl;
            if (costrans_f2t.size)
            {
                print_matrix("Cosine transform matrix (row: time, col: freq)", costrans_f2t);
            }
        }
    }
    lib_printf("\n");
}

void TFGrids::unset()
{
    grid_type = LIBRPA_TFGRID_UNSET;
    n_grids = 0;
    n_time_grids = 0;
    finite_beta_ha_inv = 0.0;
    sparse_finite_beta_rpa_sum = false;
    freq_nodes.clear();
    freq_weights.clear();
    time_nodes.clear();
    time_weights.clear();
    costrans_t2f.create(0, 0);
    sintrans_t2f.create(0, 0);
    costrans_f2t.create(0, 0);
    sintrans_f2t.create(0, 0);
    fourier_t2f.create(0, 0);
}

TFGrids::TFGrids(const unsigned &N) : grid_type(LIBRPA_TFGRID_UNSET), n_grids(N), n_time_grids(0)
{
    set_freq();
}

void TFGrids::reset(const unsigned &N)
{
    unset();
    n_grids = N;
    set_freq();
}

std::complex<double> TFGrids::get_time_to_frequency_factor(
    const size_t ifreq, const size_t itime) const
{
    const bool finite_beta = grid_type == LIBRPA_TFGRID_FD_MATSUBARA;
    // Generation methods are independently callable: after a switch to a
    // frequency-only grid no time transform is available.
    if (!finite_beta && grid_type != LIBRPA_TFGRID_MINIMAX &&
        grid_type != LIBRPA_TFGRID_EVEN_SPACED_TF)
        throw LIBRPA_RUNTIME_ERROR("time-to-frequency transform unavailable for this grid type");
    if (ifreq >= n_grids || itime >= n_time_grids)
        throw std::out_of_range("time-to-frequency transform index out of range");
    if (finite_beta)
    {
        if (fourier_t2f.nr != as_int(n_grids) || fourier_t2f.nc != as_int(n_time_grids))
            throw LIBRPA_RUNTIME_ERROR("finite-beta Fourier matrix has inactive dimensions");
        return fourier_t2f(static_cast<int>(ifreq), static_cast<int>(itime));
    }
    if (costrans_t2f.nr != as_int(n_grids) || costrans_t2f.nc != as_int(n_time_grids))
        throw LIBRPA_RUNTIME_ERROR("cosine time-to-frequency matrix has inactive dimensions");
    return costrans_t2f(static_cast<int>(ifreq), static_cast<int>(itime));
}

TFGrids::~TFGrids()
{
    /* unset(); */
}

double TFGrids::generate(LibrpaTimeFreqGrid gtype, double emin, double eintveral, double emax,
                         double tmin, double tinterval, double regulation)
{
    double retval = -1;
    switch (gtype)
    {
        case (LIBRPA_TFGRID_GAUSS_LEGENDRE):
        {
            this->generate_GaussLegendre();
            break;
        }
        case (LIBRPA_TFGRID_GAUSS_CHEBYSHEV_I):
        {
            this->generate_GaussChebyshevI();
            break;
        }
        case (LIBRPA_TFGRID_GAUSS_CHEBYSHEV_II):
        {
            this->generate_GaussChebyshevII();
            break;
        }
        case (LIBRPA_TFGRID_MINIMAX):
        {
            retval = this->generate_minimax(emin, emax, regulation);
            break;
        }
        case (LIBRPA_TFGRID_EVEN_SPACED):
        {
            this->generate_evenspaced(emin, eintveral);
            break;
        }
        case (LIBRPA_TFGRID_EVEN_SPACED_TF):
        {
            this->generate_evenspaced_tf(emin, eintveral, tmin, tinterval);
            break;
        }
        case (LIBRPA_TFGRID_SPLIT_GAUSS_LEGENDRE):
        {
            this->generate_SplitGaussLegendre(emax);
            break;
        }
        default:
            throw LIBRPA_RUNTIME_ERROR("requested time-frequency grid is not implemented");
    }
    return retval;
}

void TFGrids::generate_static_export(const TFGrids &source)
{
    if (source.grid_type != LIBRPA_TFGRID_MINIMAX || !source.has_time_grids())
        throw LIBRPA_RUNTIME_ERROR("static chi0 export requires minimax time quadrature");
    // Strong exception guarantee: stage the whole export on a private grid.
    // Calling reset() directly would unset this destination before the first
    // allocating step, so a caught failure would leave an invalid grid type
    // that show() cannot look up (and a half-initialized destination).
    TFGrids staged;
    staged.reset(source.n_grids);
    staged.set_time();
    staged.grid_type = source.grid_type;
    staged.time_nodes = source.time_nodes; staged.time_weights = source.time_weights;
    // GreenX scales its tabulated 1/x quadrature by 2*E_min for products
    // of responses. A single static response spans [E_min,E_max], so undo
    // that factor two here: integral exp(-E*tau) d tau must equal 1/E.
    for (auto &tau : staged.time_nodes) tau *= 2.0;
    for (auto &weight : staged.time_weights) weight *= 2.0;
    staged.freq_nodes = source.freq_nodes; staged.freq_weights = source.freq_weights;
    staged.costrans_t2f.zero_out();
    staged.freq_nodes[0] = 0.0;
    // GreenX time weights approximate integral_0^infty exp(-E*tau) d tau.
    // The even imaginary-time response requires both positive and negative tau.
    for (std::size_t it=0; it<staged.n_grids; ++it)
        staged.costrans_t2f(0,it)=2.0*staged.time_weights[it];

    // Commit by moves and scalar assignments: no allocation in this phase.
    grid_type = staged.grid_type;
    n_grids = staged.n_grids;
    n_time_grids = staged.n_time_grids;
    finite_beta_ha_inv = staged.finite_beta_ha_inv;
    sparse_finite_beta_rpa_sum = staged.sparse_finite_beta_rpa_sum;
    freq_nodes = std::move(staged.freq_nodes);
    freq_weights = std::move(staged.freq_weights);
    time_nodes = std::move(staged.time_nodes);
    time_weights = std::move(staged.time_weights);
    costrans_t2f = std::move(staged.costrans_t2f);
    costrans_f2t = std::move(staged.costrans_f2t);
    sintrans_t2f = std::move(staged.sintrans_t2f);
    sintrans_f2t = std::move(staged.sintrans_f2t);
    fourier_t2f = std::move(staged.fourier_t2f);
}

void TFGrids::generate_evenspaced(double emin, double interval)
{
    clear_time_state();
    if ( emin <= 0 )
        throw LIBRPA_RUNTIME_ERROR("emin must be positive");
    if ( interval < 0 )
        throw LIBRPA_RUNTIME_ERROR("emin must be non-negative");
    double weight = 1.0 / n_grids;
    for (size_t i = 0; i != n_grids; i++)
    {
        freq_nodes[i] = emin + interval * i;
        freq_weights[i] = weight;
    }
    grid_type = LIBRPA_TFGRID_EVEN_SPACED;
}

void TFGrids::generate_evenspaced_tf(double emin, double eintv, double tmin, double tintv)
{
    generate_evenspaced(emin, eintv);
    set_time();
    if ( tmin <= 0 )
        throw LIBRPA_RUNTIME_ERROR("tmin must be positive");
    if ( tintv < 0 )
        throw LIBRPA_RUNTIME_ERROR("tintv must be non-negative");
    double weight = 1.0 / n_grids;
    for (size_t i = 0; i != n_grids; i++)
    {
        time_nodes[i] = tmin + tintv * i;
        time_weights[i] = weight;
        // WARN: fake transform matrices
        costrans_t2f(i, i) = weight;
        sintrans_t2f(i, i) = weight;
        costrans_f2t(i, i) = 1/weight;
        sintrans_f2t(i, i) = 1/weight;
    }
    grid_type = LIBRPA_TFGRID_EVEN_SPACED_TF;
}

void TFGrids::generate_finite_beta_matsubara(const size_t n_time,
                                              const double beta_ha_inv)
{
    if (n_grids == 0)
        throw LIBRPA_RUNTIME_ERROR("finite-beta grid requires at least one frequency");
    if (n_time == 0)
        throw LIBRPA_RUNTIME_ERROR("finite-beta grid requires at least one time point");
    if (n_grids > n_time / 2 + 1)
        throw LIBRPA_RUNTIME_ERROR(
            "finite-beta grid requests Matsubara modes above the midpoint-grid Nyquist limit");
    if (!std::isfinite(beta_ha_inv) || beta_ha_inv <= 0.0)
        throw LIBRPA_RUNTIME_ERROR("finite-beta grid requires positive finite beta");
    // ComplexMatrix::create multiplies its int dimensions as int. Reject an
    // overflowing element count before changing any grid state.
    const size_t int_limit = static_cast<size_t>(std::numeric_limits<int>::max());
    if (n_time > int_limit || n_grids > int_limit / n_time)
        throw LIBRPA_RUNTIME_ERROR("finite-beta Fourier matrix exceeds the int size limit");

    // set_time is the only allocating step; commit thermal metadata after it
    // so a failed allocation leaves beta, the transform and the time vectors
    // consistent with each other.
    set_time(n_time, true);
    finite_beta_ha_inv = beta_ha_inv;
    sparse_finite_beta_rpa_sum = false;
    const double time_weight = beta_ha_inv / n_time_grids;
    for (size_t itime = 0; itime != n_time_grids; ++itime)
    {
        time_nodes[itime] = (itime + 0.5) * time_weight;
        time_weights[itime] = time_weight;
    }

    const std::complex<double> imag_unit(0.0, 1.0);
    for (size_t ifreq = 0; ifreq != n_grids; ++ifreq)
    {
        freq_nodes[ifreq] = 2.0 * std::acos(-1.0) * ifreq / beta_ha_inv;
        // Existing RPA paths multiply these weights by 1/(2*pi). These
        // equivalent integration weights therefore produce
        // (1/(2*beta)) [F(0) + 2 sum_{l>0} F(nu_l)].
        freq_weights[ifreq] =
            (ifreq == 0 ? std::acos(-1.0) : 2.0 * std::acos(-1.0)) / beta_ha_inv;
        for (size_t itime = 0; itime != n_time_grids; ++itime)
        {
            fourier_t2f(ifreq, itime) =
                time_weight
                * std::exp(imag_unit * freq_nodes[ifreq] * time_nodes[itime]);
        }
    }
    grid_type = LIBRPA_TFGRID_FD_MATSUBARA;
}

void TFGrids::set_finite_beta_time_grid(const std::vector<double> &times, double beta_ha_inv,
                                        const ComplexMatrix &transform)
{
    if (!std::isfinite(beta_ha_inv) || beta_ha_inv <= 0.0)
        throw LIBRPA_RUNTIME_ERROR("external finite-beta grid requires positive finite beta");
    if (n_grids == 0 || times.empty() ||
        n_grids > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        times.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        n_grids > static_cast<std::size_t>(std::numeric_limits<int>::max()) / times.size())
        throw LIBRPA_RUNTIME_ERROR("external finite-beta grid has invalid dimensions");
    if (transform.nr != static_cast<int>(n_grids) || transform.nc != static_cast<int>(times.size()))
        throw LIBRPA_RUNTIME_ERROR("external thermal transform shape must be nfreq by ntau");
    double previous = 0.0;
    for (const auto time : times)
    {
        if (!std::isfinite(time) || time <= previous || time >= beta_ha_inv)
            throw LIBRPA_RUNTIME_ERROR(
                "external thermal times must increase strictly inside (0,beta)");
        previous = time;
    }
    for (int row = 0; row < transform.nr; ++row)
        for (int col = 0; col < transform.nc; ++col)
        {
            const auto value = transform(row, col);
            if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
                throw LIBRPA_RUNTIME_ERROR("external thermal transform contains nonfinite values");
            if (row == 0 && std::abs(value.imag()) > 1e-12 * std::max(1.0, std::abs(value.real())))
                throw LIBRPA_RUNTIME_ERROR(
                    "external zero-frequency integration weights must be real");
        }

    // Validate and copy before changing state, including when the input aliases this grid.
    const auto times_copy = times;
    const ComplexMatrix transform_copy = transform;
    set_time(times_copy.size(), true);
    finite_beta_ha_inv = beta_ha_inv;
    sparse_finite_beta_rpa_sum = false;
    time_nodes = times_copy;
    // set_time already sized the matrix; copy in place so no allocation can
    // leave a dangling buffer if it fails.
    std::copy_n(transform_copy.c, static_cast<std::size_t>(fourier_t2f.size), fourier_t2f.c);
    for (std::size_t j = 0; j < times_copy.size(); ++j)
        time_weights[j] = transform_copy(0, j).real();
    const double two_pi = 2.0 * std::acos(-1.0);
    for (std::size_t l = 0; l < n_grids; ++l)
    {
        freq_nodes[l] = two_pi * l / beta_ha_inv;
        freq_weights[l] = (l == 0 ? 0.5 : 1.0) * two_pi / beta_ha_inv;
    }
    grid_type = LIBRPA_TFGRID_FD_MATSUBARA;
}

void TFGrids::set_finite_beta_rpa_grid(const std::vector<double> &times, double beta_ha_inv,
                                       const std::vector<int> &indices,
                                       const std::vector<double> &correlation_weights,
                                       const ComplexMatrix &transform)
{
    if (!std::isfinite(beta_ha_inv) || beta_ha_inv <= 0.0 || indices.size() != n_grids ||
        correlation_weights.size() != n_grids || indices.empty() || indices.front() != 0)
        throw LIBRPA_RUNTIME_ERROR("invalid external sparse RPA grid dimensions or beta");
    const double two_pi = 2.0 * std::acos(-1.0);
    for (std::size_t row = 0; row < n_grids; ++row)
    {
        if (indices[row] < 0 || (row > 0 && indices[row] <= indices[row - 1]) ||
            !std::isfinite(two_pi * indices[row] / beta_ha_inv) ||
            !std::isfinite(two_pi * correlation_weights[row]))
            throw LIBRPA_RUNTIME_ERROR("sparse RPA requires increasing modes and finite weights");
    }
    const double static_normalization = 2.0 * (beta_ha_inv * correlation_weights.front());
    if (!std::isfinite(static_normalization) || std::abs(static_normalization - 1.0) > 1e-10)
        throw LIBRPA_RUNTIME_ERROR("sparse RPA static weight must equal 1/(2 beta)");
    set_finite_beta_time_grid(times, beta_ha_inv, transform);
    for (std::size_t row = 0; row < n_grids; ++row)
    {
        freq_nodes[row] = two_pi * indices[row] / beta_ha_inv;
        freq_weights[row] = two_pi * correlation_weights[row];
    }
    sparse_finite_beta_rpa_sum = true;
}

double TFGrids::generate_minimax(double emin, double emax, double regulation)
{
    // set_time() is the allocating step and has a strong exception guarantee.
    // Commit the minimax type only after it succeeds: assigning the type first
    // would label a retained finite-beta grid as minimax after a caught
    // allocation failure, so static export could index n_grids time weights
    // that are no longer there.
    set_time();
    grid_type = LIBRPA_TFGRID_MINIMAX;

    double max_errors[3];
    double cosft_duality_error = 1e8;
    int ierr = -1;

    // global::ofs_myid << "Before generate_minimax" << std::endl;
    auto n = as_int(n_grids);
    get_minimax_grid(n, emin, emax, time_nodes.data(), time_weights.data(), freq_nodes.data(),
                     freq_weights.data(), costrans_t2f.c, costrans_f2t.c, sintrans_t2f.c,
                     max_errors, cosft_duality_error, ierr, false, regulation);
    // global::ofs_myid << "After generate_minimax" << std::endl;
    // global::ofs_myid << freq_nodes << std::endl;

    switch (ierr) {
        case 0: /* success */
            break;
        case -1:
            throw LIBRPA_RUNTIME_ERROR("get_minimax_grid not properly called");
        case 1: /* GreenX internal code */
            throw LIBRPA_RUNTIME_ERROR(string("unsupported minimax grids size: ") + std::to_string(n_grids));
        default:
            throw LIBRPA_RUNTIME_ERROR(string("minimax grids failed, return code: ") + std::to_string(ierr));
    }

    // GreenX can return success after an underflow in its transform fit.
    // Reject unusable grids here, before their coefficients enter Chi0 or GW.
    const auto require_finite = [&](const double *values, std::size_t size, const char *quantity)
    {
        for (std::size_t i = 0; i < size; ++i)
            if (!std::isfinite(values[i]))
                throw LIBRPA_RUNTIME_ERROR("minimax grid generation produced non-finite " +
                                           string(quantity) + " (n=" + std::to_string(n_grids) +
                                           ", emin=" + std::to_string(emin) +
                                           ", emax=" + std::to_string(emax) + ")");
    };
    require_finite(time_nodes.data(), time_nodes.size(), "time nodes");
    require_finite(time_weights.data(), time_weights.size(), "time weights");
    require_finite(freq_nodes.data(), freq_nodes.size(), "frequency nodes");
    require_finite(freq_weights.data(), freq_weights.size(), "frequency weights");
    require_finite(costrans_t2f.c, costrans_t2f.size, "cosine time-to-frequency transform");
    require_finite(costrans_f2t.c, costrans_f2t.size, "cosine frequency-to-time transform");
    require_finite(sintrans_t2f.c, sintrans_t2f.size, "sine time-to-frequency transform");
    require_finite(max_errors, 3, "transform fit errors");
    require_finite(&cosft_duality_error, 1, "cosine duality error");

    return cosft_duality_error;

    // zmy debug
    // cout << "Cos transform time -> freq (freq each row)" << endl;
    // cout << costrans_t2f << endl;
    // cout << "Cos transform freq -> time (time each row)" << endl;
    // cout << costrans_f2t << endl;
    // cout << "Cos transform Delta" << endl;
    // cout << costrans_t2f * costrans_f2t << endl;
    // cout << "Sin transform time -> freq (freq each row)" << endl;
    // cout << sintrans_t2f << endl;
    // cout << "Sin transform freq -> time (time each row)" << endl;
    // cout << sintrans_f2t << endl;
    // cout << "Sin transform Delta" << endl;
    // cout << sintrans_t2f * sintrans_f2t << endl;
}

void TFGrids::generate_GaussChebyshevI()
{
    clear_time_state();
    grid_type = LIBRPA_TFGRID_GAUSS_CHEBYSHEV_I;
    std::vector<double> nodes(n_grids), weights(n_grids);
    GaussChebyshevI_unit(n_grids, nodes.data(), weights.data());
    // transform from [-1,1] to [0, infinity]
    transform_GaussQuad_unit2x0inf(0.0, n_grids, nodes.data(), weights.data());
    for (size_t i = 0; i != n_grids; i++ )
    {
        freq_nodes[i] = nodes[i];
        freq_weights[i] = weights[i];
    }
}

void TFGrids::generate_GaussChebyshevII()
{
    clear_time_state();
    grid_type = LIBRPA_TFGRID_GAUSS_CHEBYSHEV_II;
    std::vector<double> nodes(n_grids), weights(n_grids);
    GaussChebyshevII_unit(n_grids, nodes.data(), weights.data());
    // transform from [-1,1] to [0, infinity]
    transform_GaussQuad_unit2x0inf(0.0, n_grids, nodes.data(), weights.data());
    for (size_t i = 0; i != n_grids; i++ )
    {
        freq_nodes[i] = nodes[i];
        freq_weights[i] = weights[i];
    }
}

void TFGrids::generate_GaussLegendre()
{
    clear_time_state();
    grid_type = LIBRPA_TFGRID_GAUSS_LEGENDRE;
    std::vector<double> nodes(n_grids), weights(n_grids);
    GaussLegendre_unit(n_grids, nodes.data(), weights.data());
    // transform from [-1,1] to [0, infinity]
    transform_GaussQuad_unit2x0inf(0.0, n_grids, nodes.data(), weights.data());
    for (size_t i = 0; i != n_grids; i++ )
    {
        freq_nodes[i] = nodes[i];
        freq_weights[i] = weights[i];
    }
}

void TFGrids::generate_SplitGaussLegendre(double emax)
{
    clear_time_state();
    if (n_grids < 2)
        throw LIBRPA_RUNTIME_ERROR("grid size must be at least 2 for split-GL grids");
    if (n_grids % 2 != 0)
        throw LIBRPA_RUNTIME_ERROR("grid size must be even for split-GL grids");
    if (emax <= 0)
        throw LIBRPA_RUNTIME_ERROR("emax must be positive for split-GL grids");

    const size_t n_finite = n_grids / 2;
    const size_t n_tail_output = n_grids - n_finite + 1;

    std::vector<double> finite_nodes(n_finite), finite_weights(n_finite);
    GaussLegendre_unit(n_finite, finite_nodes.data(), finite_weights.data());
    transform_GaussQuad_unit2x0x1(0.0, emax, n_finite, finite_nodes.data(), finite_weights.data());
    for (size_t i = 0; i + 1 < n_finite; i++ )
    {
        freq_nodes[i] = finite_nodes[i];
        freq_weights[i] = finite_weights[i];
    }

    // Match FHI-aims tf_ini: gauleg1 writes omega(ntau:nomega), replacing the last finite GL point.
    std::vector<double> tail_nodes(n_tail_output), tail_weights(n_tail_output);
    GaussLegendre_unit(n_tail_output, tail_nodes.data(), tail_weights.data());
    for (size_t i = 0; i != n_tail_output; i++ )
    {
        const double denom = 1.0 - tail_nodes[i];
        const size_t out = n_finite - 1 + i;
        freq_nodes[out] = 2.0 * emax / denom;
        freq_weights[out] = tail_weights[i] * 2.0 * emax / (denom * denom);
    }
    grid_type = LIBRPA_TFGRID_SPLIT_GAUSS_LEGENDRE;
}

int TFGrids::get_time_index(const double &time) const
{
    if (!has_time_grids())
        throw LIBRPA_RUNTIME_ERROR("time grids not available");
    auto itr = std::find(time_nodes.cbegin(), time_nodes.cend(), time);
    if ( itr == time_nodes.cend() )
        throw LIBRPA_RUNTIME_ERROR("time not found");
    int i = std::distance(time_nodes.cbegin(), itr);
    return i;
}

int TFGrids::get_freq_index(const double &freq) const
{
    auto itr = std::find(freq_nodes.cbegin(), freq_nodes.cend(), freq);
    if ( itr == freq_nodes.cend() )
        throw LIBRPA_RUNTIME_ERROR("frequency not found");
    int i = std::distance(freq_nodes.cbegin(), itr);
    return i;
}

const std::pair<int, int> TFGrids::get_tf_index(const std::pair<double, double> &tf) const
{
    auto itime = get_time_index(tf.first);
    auto ifreq = get_freq_index(tf.second);
    return std::pair<int, int>{itime, ifreq};
}

double TFGrids::find_freq_weight(const double & freq) const
{
    return freq_weights[get_freq_index(freq)];
}

double TFGrids::find_correlation_frequency_weight(const double freq) const
{
    return find_freq_weight(freq) / (2.0 * std::acos(-1.0));
}

double TFGrids::finite_beta_power4_tail_weight(const size_t first_omitted) const
{
    if (has_sparse_finite_beta_rpa_sum())
        throw LIBRPA_RUNTIME_ERROR("sparse RPA sum already includes the infinite-frequency tail");
    if (grid_type != LIBRPA_TFGRID_FD_MATSUBARA || !(finite_beta_ha_inv > 0.0))
        throw LIBRPA_RUNTIME_ERROR("power-four Matsubara tail requires a finite-beta grid");
    if (first_omitted == 0)
        throw LIBRPA_RUNTIME_ERROR("power-four Matsubara tail must start above zero frequency");

    // Sum a short explicit prefix, then use Euler--Maclaurin for the smooth
    // positive-index remainder.  This avoids cancellation against zeta(4).
    constexpr size_t explicit_terms = 64;
    long double inverse_fourth_sum = 0.0L;
    for (size_t index = first_omitted; index != first_omitted + explicit_terms; ++index)
    {
        const long double value = static_cast<long double>(index);
        inverse_fourth_sum += 1.0L / (value * value * value * value);
    }
    const long double boundary = static_cast<long double>(first_omitted + explicit_terms);
    const long double inverse = 1.0L / boundary;
    const long double inverse2 = inverse * inverse;
    const long double inverse3 = inverse2 * inverse;
    const long double inverse4 = inverse2 * inverse2;
    const long double inverse5 = inverse4 * inverse;
    const long double inverse7 = inverse5 * inverse2;
    const long double inverse9 = inverse7 * inverse2;
    const long double inverse11 = inverse9 * inverse2;
    inverse_fourth_sum += inverse3 / 3.0L + inverse4 / 2.0L + inverse5 / 3.0L - inverse7 / 6.0L +
                          2.0L * inverse9 / 9.0L - inverse11 / 2.0L;

    const long double two_pi = 2.0L * std::acos(-1.0L);
    const long double beta = static_cast<long double>(finite_beta_ha_inv);
    return static_cast<double>(beta * beta * beta * inverse_fourth_sum /
                               (two_pi * two_pi * two_pi * two_pi));
}

void TFGrids::write_cos_sin_trans_matrices(const std::string &filename) const
{
    if (grid_type == LIBRPA_TFGRID_FD_MATSUBARA)
        throw LIBRPA_RUNTIME_ERROR(
            "finite-beta grids use a complex Fourier matrix, not cosine/sine matrices");
    std::ofstream ofs;
    const int n_grids_int = as_int(n_grids);
    std::vector<int> is_authentic(4, 0);
    const size_t gg_bytes_double = n_grids * n_grids * sizeof(double);

    std::vector<double> dummy(n_grids * n_grids, 0.0);

    if (n_grids > 0 && has_time_grids())
        std::fill(is_authentic.begin(), is_authentic.end(), 1);
    // ST freq->time matrix is not extracted now, so use dummy
    is_authentic[3] = 0;

    auto write_if_authentic = [&](const int authentic, const matrix &mat)
    {
        double *p = (authentic && n_grids > 0) ? mat.c : dummy.data();
        ofs.write((char *) p, gg_bytes_double);
    };

    ofs.open(filename, std::ios::out | std::ios::binary);
    ofs.write((char *) &n_grids_int, sizeof(int));
    ofs.write((char *) &is_authentic, 4 * sizeof(int));
    write_if_authentic(is_authentic[0], costrans_t2f);
    write_if_authentic(is_authentic[1], sintrans_t2f);
    write_if_authentic(is_authentic[2], costrans_f2t);
    write_if_authentic(is_authentic[3], sintrans_f2t);
    ofs.close();
}

}
