#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/timefreq.h"
#include "../interface/greenx/gx_minimax_wrp.h"
#include "../io/global_io.h"
#include "../io/stl_io_helper.h"
#include "../mpi/global_mpi.h"
#include "../utils/constants.h"
#include "mpi_test_config.h"
#include "testutils.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace std;
using namespace librpa_int;

namespace
{
void require_near(const double actual, const double expected, const double tolerance)
{
    // Negating the positive comparison also rejects NaN, which would otherwise
    // make abs(actual - expected) > tolerance false and silently pass.
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        !(std::abs(actual - expected) <= tolerance))
        throw std::runtime_error("values differ beyond tolerance or are nonfinite");
}

void require_near_complex(const std::complex<double> actual,
                          const std::complex<double> expected, const double tolerance)
{
    require_near(actual.real(), expected.real(), tolerance);
    require_near(actual.imag(), expected.imag(), tolerance);
}
}

// Test-only allocation hook: inject a single controlled bad_alloc on the next
// global allocation, without depending on host overcommit behaviour or
// actually requesting gigabytes.
namespace
{
bool fail_next_allocation = false;

class FailNextAllocation
{
public:
    FailNextAllocation() { fail_next_allocation = true; }
    ~FailNextAllocation() { fail_next_allocation = false; }
};
}

void* operator new(std::size_t size)
{
    if (fail_next_allocation)
    {
        fail_next_allocation = false;
        throw std::bad_alloc();
    }
    if (size == 0) size = 1;
    if (void* p = std::malloc(size)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t size, const std::nothrow_t&) noexcept
{
    try { return ::operator new(size); }
    catch (...) { return nullptr; }
}
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept
{
    try { return ::operator new[](size); }
    catch (...) { return nullptr; }
}
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

void check_initialize()
{
    cout << "Available time-frequency grids: " << LIBRPA_TFGRID_COUNT << endl;
    // cout << source_dir << endl;
    // cout << minimax_grid_path << endl;
    TFGrids tfg(6);
}

void check_gauss_grids()
{
    TFGrids gl(4);
    gl.generate(LIBRPA_TFGRID_GAUSS_LEGENDRE);
    assert(gl.get_grid_type() == LIBRPA_TFGRID_GAUSS_LEGENDRE);
    assert(!gl.has_time_grids());

    const auto gl_freq = gl.get_freq_nodes();
    const auto gl_weight = gl.get_freq_weights();
    const vector<double> gl_ref_freq = {
        0.037306157410633582,
        0.24627921401387612,
        1.0151079984602933,
        6.7013066301151962,
    };
    const vector<double> gl_ref_weight = {
        0.10042496565842267,
        0.36320093923997282,
        1.4970332756138096,
        18.039340819487776,
    };
    const double tol = 1e-13;
    for (size_t i = 0; i != gl.size(); ++i)
    {
        assert(std::isfinite(gl_freq[i]) && gl_freq[i] > 0.0);
        assert(std::isfinite(gl_weight[i]) && gl_weight[i] > 0.0);
        assert(std::fabs(gl_freq[i] - gl_ref_freq[i]) < tol);
        assert(std::fabs(gl_weight[i] - gl_ref_weight[i]) < tol);
        require_near(gl.find_correlation_frequency_weight(gl_freq[i]), gl_ref_weight[i] / TWO_PI,
                     tol);
        if (i > 0) assert(gl_freq[i - 1] < gl_freq[i]);
    }

    TFGrids split_gl(4);
    split_gl.generate(LIBRPA_TFGRID_SPLIT_GAUSS_LEGENDRE, -1, -1, 2.0);
    assert(split_gl.get_grid_type() == LIBRPA_TFGRID_SPLIT_GAUSS_LEGENDRE);
    assert(!split_gl.has_time_grids());

    const auto split_freq = split_gl.get_freq_nodes();
    const auto split_weight = split_gl.get_freq_weights();
    const vector<double> split_ref_freq = {
        0.42264973081037427,
        2.2540333075851664,
        4.0,
        17.745966692414836,
    };
    const vector<double> split_ref_weight = {
        1.0,
        0.70564807662546158,
        3.5555555555555558,
        43.738796367818985,
    };
    for (size_t i = 0; i != split_gl.size(); ++i)
    {
        assert(std::isfinite(split_freq[i]) && split_freq[i] > 0.0);
        assert(std::isfinite(split_weight[i]) && split_weight[i] > 0.0);
        assert(std::fabs(split_freq[i] - split_ref_freq[i]) < tol);
        assert(std::fabs(split_weight[i] - split_ref_weight[i]) < tol);
        if (i > 0) assert(split_freq[i - 1] < split_freq[i]);
    }
}

void check_minimax_rejection()
{
    // The bundled GreenX tables have no five-point grid. Exercise both
    // wrappers and reuse their module storage after a rejected request.
    int unsupported = 5, supported = 16;
    double emin = 0.0125, emax = 10.75;
    for (bool reverse_sine : {false, true})
    {
        bool rejected = false;
        try
        {
            TFGrids grid(unsupported);
            grid.generate_minimax(emin, emax);
        }
        catch (const std::runtime_error& error)
        {
            const std::string why(error.what());
            rejected = why.find("unsupported minimax grids size: 5") != std::string::npos;
        }
        if (!rejected)
            throw std::runtime_error("unsupported minimax size should be rejected");

        const std::vector<double> grid_marker(unsupported, -41.0);
        const std::vector<double> transform_marker(unsupported * unsupported, -42.0);
        const std::array<double, 3> error_marker{{-1, -2, -3}};
        auto tau = grid_marker, tau_weights = grid_marker;
        auto points = grid_marker, weights = grid_marker;
        auto cos_wt = transform_marker, cos_tw = transform_marker;
        auto sin_wt = transform_marker, sin_tw = transform_marker;
        auto max_errors = error_marker;
        int ierr = -1, bare = 0;
        double regularization = 0.0, cos_error, sin_error, max_sin_error;
        gx_minimax_grid_wrp(&unsupported, &emin, &emax, tau.data(), tau_weights.data(),
                            points.data(), weights.data(), cos_wt.data(), cos_tw.data(),
                            sin_wt.data(), max_errors.data(), &cos_error, &ierr, &bare,
                            &regularization, reverse_sine ? sin_tw.data() : nullptr,
                            &sin_error, &max_sin_error);
        // The scalar Fortran intent(out) estimates are undefined on failure.
        if (ierr != 1 || tau != grid_marker || tau_weights != grid_marker ||
            points != grid_marker || weights != grid_marker || max_errors != error_marker ||
            cos_wt != transform_marker || cos_tw != transform_marker ||
            sin_wt != transform_marker || sin_tw != transform_marker)
            throw std::runtime_error("failed minimax grid must leave caller buffers untouched");

        ierr = -1;
        gx_minimax_grid_frequency_wrp(&unsupported, &emin, &emax, points.data(), weights.data(), &ierr);
        if (ierr != 1 || points != grid_marker || weights != grid_marker)
            throw std::runtime_error("failed frequency grid must leave caller buffers untouched");

        TFGrids valid(supported);
        valid.generate_minimax(emin, emax);
        std::vector<double> omega(valid.size()), weight(valid.size());
        ierr = -1;
        gx_minimax_grid_frequency_wrp(&supported, &emin, &emax, omega.data(), weight.data(), &ierr);
        if (ierr != 0)
            throw std::runtime_error("valid frequency grid rejected after failed request");
        if (omega != valid.get_freq_nodes() || weight != valid.get_freq_weights())
            throw std::runtime_error("minimax wrappers disagree after failed request");
    }
}

void check_minimax_narrow_transition_interval()
{
    // Actual H2 HF/DZP occupied-to-empty transitions distinguish a usable
    // transform from GreenX success with non-finite fitting coefficients.
    const std::array<double, 9> transitions{
        0.857382174146879, 1.234410186662679, 1.256077372121357,
        1.256077372121389, 2.107728306226503, 2.536985168746743,
        2.593259340292944, 2.593259340293027, 2.877441176675997};
    const auto check_transform = [&](const TFGrids& grid)
    {
        const auto times = grid.get_time_nodes();
        const auto frequencies = grid.get_freq_nodes();
        const auto& transform = grid.get_costrans_t2f();
        for (std::size_t i = 0; i < grid.size(); ++i)
            for (const double delta : transitions)
            {
                double actual = 0.0;
                for (std::size_t j = 0; j < grid.size(); ++j)
                    actual += transform(i, j) * std::exp(-delta * times[j]);
                const double expected =
                    2.0 * delta / (delta * delta + frequencies[i] * frequencies[i]);
                if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-7)
                    throw std::runtime_error("native minimax transition transform is inaccurate");
            }
    };
    TFGrids narrow(24);
    bool rejected = false;
    try
    {
        narrow.generate_minimax(0.4286910870734395, 3.021313235509797);
    }
    catch (const std::exception& error)
    {
        rejected = true;
        cout << "Rejected unusable narrow minimax grid: " << error.what() << endl;
    }
    // An improved GreenX may eventually support this interval without rejecting
    // it; either an accurate transform or rejection before numerical use is valid.
    if (!rejected) check_transform(narrow);
    TFGrids common(24);
    common.generate_minimax(0.3619945912373965, 4.874507376794855);
    check_transform(common);
    narrow.generate_minimax(0.4286910870734395, 3.021313235509797, 1e-12);
    check_transform(narrow);
}

void check_finite_beta_matsubara_grid()
{
    constexpr std::size_t nfreq = 3;
    constexpr std::size_t ntau = 4;
    constexpr double beta = 8.0;
    constexpr double tol = 1.0e-13;

    TFGrids tfg(nfreq);
    tfg.generate_finite_beta_matsubara(ntau, beta);
    assert(tfg.get_grid_type() == LIBRPA_TFGRID_FD_MATSUBARA);
    assert(tfg.get_n_grids() == nfreq);
    assert(tfg.get_n_time_grids() == ntau);

    const auto frequencies = tfg.get_freq_nodes();
    const auto frequency_weights = tfg.get_freq_weights();
    const auto times = tfg.get_time_nodes();
    const auto time_weights = tfg.get_time_weights();
    for (std::size_t itau = 0; itau != ntau; ++itau)
    {
        require_near(times[itau], (itau + 0.5) * beta / ntau, tol);
        require_near(time_weights[itau], beta / ntau, tol);
    }
    for (std::size_t ifreq = 0; ifreq != nfreq; ++ifreq)
    {
        require_near(frequencies[ifreq], TWO_PI * ifreq / beta, tol);
        require_near(frequency_weights[ifreq],
                     (ifreq == 0 ? 0.5 * TWO_PI : TWO_PI) / beta, tol);
        require_near(tfg.find_correlation_frequency_weight(frequencies[ifreq]),
                     (ifreq == 0 ? 0.5 : 1.0) / beta, tol);
    }

    const auto &fourier = tfg.get_fourier_t2f();
    assert(fourier.nr == static_cast<int>(nfreq));
    assert(fourier.nc == static_cast<int>(ntau));
    for (std::size_t ifreq = 0; ifreq != nfreq; ++ifreq)
    {
        std::complex<double> transformed_constant = 0.0;
        for (std::size_t itau = 0; itau != ntau; ++itau)
        {
            const auto expected = (beta / ntau)
                                  * std::exp(std::complex<double>(0.0, 1.0)
                                             * frequencies[ifreq] * times[itau]);
            require_near(std::abs(fourier(ifreq, itau) - expected), 0.0, tol);
            require_near(
                std::abs(tfg.get_time_to_frequency_factor(ifreq, itau) - expected), 0.0, tol);
            transformed_constant += fourier(ifreq, itau);
        }
        require_near(std::abs(transformed_constant - (ifreq == 0 ? beta : 0.0)), 0.0, tol);
    }

    bool rejected = false;
    try
    {
        tfg.generate_finite_beta_matsubara(0, beta);
    }
    catch (const std::runtime_error &)
    {
        rejected = true;
    }
    assert(rejected);

    rejected = false;
    try
    {
        TFGrids aliased(4);
        aliased.generate_finite_beta_matsubara(4, beta);
    }
    catch (const std::runtime_error &)
    {
        rejected = true;
    }
    assert(rejected);
}

void check_finite_beta_external_grid_contract()
{
    constexpr double beta = 8.0;
    constexpr double tol = 1.0e-12;
    constexpr int nfreq = 3;
    constexpr int ntau = 4;
    const std::vector<double> times{(0.5) * beta / ntau, (1.5) * beta / ntau,
                                    (2.5) * beta / ntau, (3.5) * beta / ntau};
    ComplexMatrix transform(nfreq, ntau);
    for (int row = 0; row != nfreq; ++row)
        for (int col = 0; col != ntau; ++col)
            transform(row, col) = (beta / ntau)
                * std::exp(std::complex<double>(0.0, TWO_PI * row * (col + 0.5) / ntau));

    // External rectangular time grid: exact factors, constant mode and the
    // consecutive-mode contract of the next reader step.
    TFGrids external(nfreq);
    external.set_finite_beta_time_grid(times, beta, transform);
    assert(external.get_grid_type() == LIBRPA_TFGRID_FD_MATSUBARA);
    assert(external.get_n_time_grids() == ntau);
    assert(external.get_fourier_t2f().nr == nfreq && external.get_fourier_t2f().nc == ntau);
    assert(external.get_costrans_t2f().size == 0 && external.get_sintrans_t2f().size == 0);
    const auto &stored = external.get_fourier_t2f();
    for (int row = 0; row != nfreq; ++row)
    {
        std::complex<double> constant_mode = 0.0;
        require_near(external.get_freq_nodes()[row], TWO_PI * row / beta, tol);
        require_near(external.get_freq_weights()[row], (row == 0 ? 0.5 : 1.0) * TWO_PI / beta, tol);
        require_near(external.find_correlation_frequency_weight(external.get_freq_nodes()[row]),
                     (row == 0 ? 0.5 : 1.0) / beta, tol);
        for (int col = 0; col != ntau; ++col)
        {
            require_near_complex(stored(row, col), transform(row, col), tol);
            require_near_complex(external.get_time_to_frequency_factor(row, col),
                                 transform(row, col), tol);
            require_near(external.get_time_weights()[col], transform(0, col).real(), tol);
            constant_mode += stored(row, col);
        }
        require_near_complex(constant_mode, std::complex<double>(row == 0 ? beta : 0.0, 0.0), tol);
    }

    // External sparse RPA grid: nonconsecutive labels and independently
    // specified complete weights, with no additional tail correction.
    const std::vector<int> indices{0, 2, 5};
    const std::vector<double> weights{1.0 / (2.0 * beta), 0.3, 0.7};
    TFGrids sparse(nfreq);
    sparse.set_finite_beta_rpa_grid(times, beta, indices, weights, transform);
    assert(sparse.has_sparse_finite_beta_rpa_sum());
    for (int row = 0; row != nfreq; ++row)
    {
        require_near(sparse.get_freq_nodes()[row], TWO_PI * indices[row] / beta, tol);
        require_near(sparse.get_freq_weights()[row], TWO_PI * weights[row], tol);
        require_near(sparse.find_correlation_frequency_weight(sparse.get_freq_nodes()[row]),
                     weights[row], tol);
    }
    bool rejected = false;
    try
    {
        sparse.finite_beta_power4_tail_weight(1);
    }
    catch (const std::runtime_error &)
    {
        rejected = true;
    }
    assert(rejected);

    auto bad_weights = weights;
    bad_weights.front() = 0.2;
    rejected = false;
    try
    {
        TFGrids bad(nfreq);
        bad.set_finite_beta_rpa_grid(times, beta, indices, bad_weights, transform);
    }
    catch (const std::runtime_error &)
    {
        rejected = true;
    }
    assert(rejected);
    rejected = false;
    try
    {
        TFGrids bad(nfreq);
        bad.set_finite_beta_rpa_grid(times, beta, std::vector<int>{0, 5, 2}, weights, transform);
    }
    catch (const std::runtime_error &)
    {
        rejected = true;
    }
    assert(rejected);
}

void check_time_grid_reuse_and_bounds()
{
    constexpr double beta = 8.0;
    // Only one transform family is live at a time.
    TFGrids grid(2);
    grid.generate_finite_beta_matsubara(4, beta);
    assert(grid.has_time_grids());
    assert(grid.get_fourier_t2f().size == 8 && grid.get_costrans_t2f().size == 0);

    // Independently callable generators must drop inactive time-grid state.
    grid.generate_GaussLegendre();
    assert(!grid.has_time_grids());
    assert(grid.get_fourier_t2f().size == 0);
    bool rejected = false;
    try
    {
        grid.get_time_to_frequency_factor(1, 3);
    }
    catch (const std::exception &)
    {
        rejected = true;
    }
    assert(rejected);

    // Switching back allocates the legacy family and drops the complex one.
    grid.generate_evenspaced_tf(1.0, 1.0, 1.0, 1.0);
    assert(grid.get_costrans_t2f().size > 0 && grid.get_fourier_t2f().size == 0);
    grid.generate_finite_beta_matsubara(4, beta);
    assert(grid.get_fourier_t2f().size == 8 && grid.get_costrans_t2f().size == 0);

    // Repeated generation with a different time count must replace the Fourier
    // matrix without leaving a freed buffer behind, and same-shape reuse must
    // clear the previous coefficients.
    TFGrids resized(2);
    resized.generate_finite_beta_matsubara(6, beta);
    assert(resized.get_n_time_grids() == 6);
    assert(resized.get_fourier_t2f().nr == 2 && resized.get_fourier_t2f().nc == 6);
    require_close(resized.get_time_to_frequency_factor(0, 0),
                  std::complex<double>(beta / 6.0, 0.0), 1.0e-14);
    resized.generate_finite_beta_matsubara(10, beta);
    assert(resized.get_fourier_t2f().nr == 2 && resized.get_fourier_t2f().nc == 10);
    assert(resized.get_fourier_t2f().size == 20);
    const std::complex<double> expected_factor =
        (beta / 10.0)
        * std::exp(std::complex<double>(0.0, 1.0) * resized.get_freq_nodes()[1]
                   * resized.get_time_nodes()[9]);
    require_close(resized.get_time_to_frequency_factor(1, 9), expected_factor, 1.0e-14);
    require_close(resized.get_time_to_frequency_factor(0, 0),
                  std::complex<double>(beta / 10.0, 0.0), 1.0e-14);
    resized.generate_finite_beta_matsubara(10, beta);
    require_close(resized.get_time_to_frequency_factor(0, 0),
                  std::complex<double>(beta / 10.0, 0.0), 1.0e-14);
    resized.generate_finite_beta_matsubara(4, beta);
    assert(resized.get_fourier_t2f().size == 8);
    require_close(resized.get_time_to_frequency_factor(0, 0),
                  std::complex<double>(beta / 4.0, 0.0), 1.0e-14);

    // 1024 x 4194304 would overflow the int element count of ComplexMatrix.
    rejected = false;
    try
    {
        TFGrids large(1024);
        large.generate_finite_beta_matsubara(4194304, beta);
    }
    catch (const std::runtime_error &)
    {
        rejected = true;
    }
    assert(rejected);

    // 46341^2 exceeds INT_MAX: the legacy square matrices must be rejected
    // before matrix::matrix evaluates the signed int product.
    rejected = false;
    try
    {
        TFGrids legacy(46341);
        legacy.generate_evenspaced_tf(1.0, 1.0, 1.0, 1.0);
    }
    catch (const std::runtime_error &)
    {
        rejected = true;
    }
    assert(rejected);
}

void check_time_grid_allocation_failure_keeps_state()
{
    TFGrids grid(2);
    grid.generate_finite_beta_matsubara(4, 8.0);
    const auto nodes = grid.get_time_nodes();
    const auto weights = grid.get_time_weights();
    const std::complex<double> factor = grid.get_time_to_frequency_factor(1, 3);

    // Both shapes satisfy the size and Nyquist checks, so the failure happens
    // while preparing the replacement time vectors / transform storage.
    bool failed = false;
    {
        FailNextAllocation guard;
        try
        {
            grid.generate_finite_beta_matsubara(67108864, 16.0);
        }
        catch (const std::bad_alloc &)
        {
            failed = true;
        }
    }
    assert(failed);
    assert(grid.has_time_grids());
    assert(grid.get_n_time_grids() == 4);
    assert(grid.get_time_nodes() == nodes);
    assert(grid.get_time_weights() == weights);
    require_close(grid.get_finite_beta_ha_inv(), 8.0, 0.0);
    assert(grid.get_fourier_t2f().nr == 2 && grid.get_fourier_t2f().nc == 4);
    require_close(grid.get_time_to_frequency_factor(1, 3), factor, 0.0);
    grid.show(); // must not read past time_nodes after the failed regeneration

    // A caught failure while switching a retained thermal grid to minimax
    // must not relabel it as minimax. Otherwise generate_static_export would
    // accept it and index n_grids time weights of a four-point thermal grid.
    TFGrids thermal(16);
    const std::vector<double> times{1.0, 3.0, 5.0, 7.0};
    constexpr double beta = 8.0;
    const double two_pi = 2.0 * std::acos(-1.0);
    ComplexMatrix transform(16, 4);
    for (int row = 0; row != 16; ++row)
    {
        const double w = two_pi * row / beta;
        for (int col = 0; col != 4; ++col)
        {
            const double lo = 2.0 * col;
            const double hi = lo + 2.0;
            transform(row, col) = row == 0
                ? std::complex<double>{2.0, 0.0}
                : (std::exp(std::complex<double>{0.0, w * hi}) -
                   std::exp(std::complex<double>{0.0, w * lo})) /
                      std::complex<double>{0.0, w};
        }
    }
    thermal.set_finite_beta_time_grid(times, beta, transform);
    const auto thermal_weights = thermal.get_time_weights();
    const std::complex<double> thermal_factor = thermal.get_time_to_frequency_factor(5, 3);
    bool switch_failed = false;
    {
        FailNextAllocation guard;
        try
        {
            thermal.generate_minimax(0.0125, 10.75);
        }
        catch (const std::bad_alloc &)
        {
            switch_failed = true;
        }
    }
    assert(switch_failed);
    assert(thermal.get_grid_type() == LIBRPA_TFGRID_FD_MATSUBARA);
    assert(thermal.get_n_time_grids() == 4);
    assert(thermal.get_time_nodes() == times);
    assert(thermal.get_time_weights() == thermal_weights);
    require_close(thermal.get_finite_beta_ha_inv(), beta, 0.0);
    require_close(thermal.get_time_to_frequency_factor(5, 3), thermal_factor, 0.0);
    thermal.show();
    bool export_rejected = false;
    try
    {
        TFGrids export_grid(16);
        export_grid.generate_static_export(thermal);
    }
    catch (const std::runtime_error &)
    {
        export_rejected = true;
    }
    assert(export_rejected);
    cout << "caught minimax switch failure kept the thermal grid and rejected static export" << endl;
}

// A valid minimax source and a separate even-spaced destination cover the
// remaining static-export failure case: after a caught allocation failure the
// destination must keep its previous grid and stay safe to display.
void check_static_export_failure_keeps_destination()
{
    TFGrids source(16);
    source.generate_minimax(0.173388, 23.7738);
    assert(source.get_grid_type() == LIBRPA_TFGRID_MINIMAX);
    assert(source.has_time_grids());
    const auto source_freq = source.get_freq_nodes();
    const auto source_times = source.get_time_nodes();

    TFGrids dst(16);
    dst.generate_evenspaced(1.0, 0.5);
    const auto dst_freq = dst.get_freq_nodes();
    assert(dst.get_grid_type() == LIBRPA_TFGRID_EVEN_SPACED);

    bool failed = false;
    {
        FailNextAllocation guard;
        try
        {
            dst.generate_static_export(source);
        }
        catch (const std::bad_alloc &)
        {
            failed = true;
        }
    }
    assert(failed);
    assert(dst.get_grid_type() == LIBRPA_TFGRID_EVEN_SPACED);
    assert(dst.get_freq_nodes() == dst_freq);
    assert(!dst.has_time_grids());
    // init_global_io() enables output, so show() really performs the
    // GRID_TYPES_NOTES lookup; it must not index [-101] or shorter arrays.
    dst.show();
    TFGrids pristine; // default-constructed grids are unset as well
    pristine.show();
    assert(source.get_freq_nodes() == source_freq);
    assert(source.get_time_nodes() == source_times);

    // A successful export must still produce the documented static transform.
    dst.generate_static_export(source);
    assert(dst.get_grid_type() == LIBRPA_TFGRID_MINIMAX);
    assert(dst.has_time_grids());
    require_close(dst.get_time_to_frequency_factor(0, 0).real(),
                  2.0 * dst.get_time_weights()[0], 0.0);
    require_close(dst.get_freq_nodes()[0], 0.0, 0.0);
    cout << "caught static-export allocation failure kept the destination inspectable" << endl;
}

double finite_beta_rpa_model_sum(const std::size_t nfreq, const double beta, const double pole,
                                 const bool add_power4_tail)
{
    TFGrids tfg(nfreq);
    const std::size_t ntime = std::max<std::size_t>(8, 2 * (nfreq - 1));
    tfg.generate_finite_beta_matsubara(ntime, beta);
    double sum = 0.0;
    for (const double frequency : tfg.get_freq_nodes())
    {
        const double denominator = frequency * frequency + pole * pole;
        const double integrand = std::pow(pole, 4) / (denominator * denominator);
        sum += tfg.find_correlation_frequency_weight(frequency) * integrand;
    }
    if (add_power4_tail) sum += std::pow(pole, 4) * tfg.finite_beta_power4_tail_weight(nfreq);
    return sum;
}

void check_finite_beta_rpa_sum_and_tail()
{
    constexpr double beta = 8.0;
    constexpr double pole = 0.7;
    const double x = 0.5 * beta * pole;
    const double exact =
        pole / (8.0 * std::tanh(x)) + beta * pole * pole / (16.0 * std::pow(std::sinh(x), 2));

    const double raw_16_error = std::abs(finite_beta_rpa_model_sum(16, beta, pole, false) - exact);
    const double raw_32_error = std::abs(finite_beta_rpa_model_sum(32, beta, pole, false) - exact);
    const double corrected_32_error =
        std::abs(finite_beta_rpa_model_sum(32, beta, pole, true) - exact);

    if (!(raw_16_error > 5.0 * raw_32_error && raw_16_error < 12.0 * raw_32_error))
        throw std::runtime_error(
            "finite-beta RPA model tail does not show the expected N^-3 decay");
    if (!(corrected_32_error < 0.02 * raw_32_error))
        throw std::runtime_error("leading power-four Matsubara tail did not improve the model sum");
}

void check_minimax_ng16_diamond_k222()
{
    TFGrids tfg(16);
    // Check minimax grids
    // emin and emax (in Hartree) from diamond PBE k2c
    double emin = 0.173388;
    double emax = 23.7738;
    double residual = tfg.generate_minimax(emin, emax);
    cout << tfg.get_freq_nodes() << endl;
    // TODO(minye): CI failed after this part. I am completely ignorant of why it should.
    cout << tfg.get_freq_weights() << endl;
    cout << tfg.get_time_nodes() << endl;
    cout << tfg.get_time_weights() << endl;
    cout << "Residual: " << residual << endl;
    /* if (tfg.get_grid_type() != LIBRPA_TFGRID_MINIMAX) */
    /*     throw logic_error("internal type should be minimax grid"); */
    /* print_matrix("cos: t2f * f2t, ideally close to identity", tfg.get_costrans_t2f() * tfg.get_costrans_f2t() ); */
    /* print_matrix("sin: t2f * f2t, ideally close to identity", tfg.get_sintrans_t2f() * tfg.get_sintrans_f2t() ); */
    // tfg.write_cos_sin_trans_matrices("test.dat");
}

void check_minimax_ng6_HF_123()
{
    // TODO(minyez): the correct data vary due to the version of GreenX data.
    // The following is correct for the local grid data, but not for the latest GreenX library
    // Need to adapt later.
    TFGrids tfg(6);
    double emin = 0.657768, emax = 30.1366;
    tfg.generate_minimax(emin, emax);
    assert ( tfg.size() == 6 );
    /* printf("%20.15f, %20.15f\n", tfg.get_freq_nodes()[0], tfg.get_freq_weights()[0]); */
    vector<double> freq_node = {0.233556, 0.844872, 2.029850, 4.815547, 12.239097, 36.979336};
    vector<double> freq_weight = {0.489089, 0.798829, 1.724256, 4.282121, 12.092283, 48.530744};
    vector<double> time_node = {0.021614, 0.129568, 0.408121, 1.072294, 2.593619, 6.074920};
    vector<double> time_weight = {0.057049, 0.171324, 0.419863, 0.982601, 2.222569, 5.258784};
    /* cout << tfg.find_freq_weight(tfg.get_freq_nodes()[0]) << endl; */
    assert( 1 == tfg.get_freq_index(tfg.get_freq_nodes()[1]));
    assert( tfg.find_freq_weight(tfg.get_freq_nodes()[0]) == tfg.get_freq_weights()[0]);
    assert( 2 == tfg.get_time_index(tfg.get_time_nodes()[2]));
    auto i_tf = tfg.get_tf_index({tfg.get_time_nodes()[2], tfg.get_freq_nodes()[1]});
    assert(i_tf.first  == tfg.get_time_index(tfg.get_time_nodes()[2]));
    assert(i_tf.second  == tfg.get_time_index(tfg.get_time_nodes()[1]));
    for ( size_t i = 0; i != tfg.size(); i++ )
    {
        assert( fabs(freq_node[i] - tfg.get_freq_nodes()[i]) < 1e-5);
        assert( fabs(freq_weight[i] - tfg.get_freq_weights()[i]) < 1e-5);
        // assert( fabs(time_node[i] - tfg.get_time_nodes()[i]) < 1e-5);
        // assert( fabs(time_weight[i] - tfg.get_time_weights()[i]) < 1e-5);
    }
    // matrix costrans_t2f(6, 6);
    // costrans_t2f(0, 0) = 0.11418;
    // costrans_t2f(0, 1) = 0.34210;
    // costrans_t2f(0, 2) = 0.83715;
    // costrans_t2f(0, 3) = 1.90047;
    // costrans_t2f(0, 4) = 3.66221;
    // costrans_t2f(0, 5) = 1.66271;
    // costrans_t2f(1, 0) = 0.11384;
    // costrans_t2f(1, 1) = 0.34204;
    // costrans_t2f(1, 2) = 0.78564;
    // costrans_t2f(1, 3) = 1.21529;
    // costrans_t2f(1, 4) = -2.37093;
    // costrans_t2f(1, 5) = -2.80551;
    // costrans_t2f(2, 0) = 0.11532;
    // costrans_t2f(2, 1) = 0.32304;
    // costrans_t2f(2, 2) = 0.59313;
    // costrans_t2f(2, 3) = -1.09755;
    // costrans_t2f(2, 4) = -0.39995;
    // costrans_t2f(2, 5) = 2.31135;
    // costrans_t2f(3, 0) = 0.11016;
    // costrans_t2f(3, 1) = 0.29865;
    // costrans_t2f(3, 2) =-0.37431;
    // costrans_t2f(3, 3) =-0.21496;
    // costrans_t2f(3, 4) = 0.52021;
    // costrans_t2f(3, 5) =-1.71560;
    // costrans_t2f(4, 0) = 0.11853;
    // costrans_t2f(4, 1) =-0.05220;
    // costrans_t2f(4, 2) =-0.16181;
    // costrans_t2f(4, 3) = 0.21842;
    // costrans_t2f(4, 4) =-0.36024;
    // costrans_t2f(4, 5) = 1.24194;
    // costrans_t2f(5, 0) = 0.04570;
    // costrans_t2f(5, 1) =-0.08751;
    // costrans_t2f(5, 2) = 0.08781;
    // costrans_t2f(5, 3) =-0.10941;
    // costrans_t2f(5, 4) = 0.19074;
    // costrans_t2f(5, 5) =-0.67673;
    // assert ( is_mat_A_equal_B(6, 6, costrans_t2f.c, tfg.get_costrans_t2f().c, false, false, 1e-5) );
    /* print_matrix("cos: t2f * f2t, ideally close to identity", tfg.get_costrans_t2f() * tfg.get_costrans_f2t() ); */
    /* print_matrix("sin: t2f * f2t, ideally close to identity", tfg.get_sintrans_t2f() * tfg.get_sintrans_f2t() ); */

/* Sine transform matrix */
/*  */
/*   */
/*    0.00072   0.00950   0.08336   0.47439   2.58887   9.87802 */
/*    0.00074   0.04589   0.24892   1.68667   2.90489  -6.70134 */
/*    0.00845   0.06669   0.72122   1.11313  -1.91638   3.95426 */
/*    0.00614   0.24116   0.53245  -0.64767   0.70235  -2.01430 */
/*    0.03966   0.25076  -0.20340   0.15712  -0.22819   0.75918 */
/*    0.06496  -0.00675  -0.01183   0.01955  -0.03648   0.13263 */
}

void check_minimax_ng32_H2O()
{
    // For large minimax grids, high precision is required to reproduce the actual results
    const double emin = 0.302066195818780992e-2 + 0.260399583086844855e0;
    const double emax = 0.322960860707412234e1 + 0.187886173733204913e2;
    // cout << "emin/erange: " << emin << " " << emax/emin << endl;
    double residual;

    TFGrids tfg(32);
    residual = tfg.generate_minimax(emin, emax);
    cout << "Residual: " << residual << endl;
    // tfg.write_cos_sin_trans_matrices("test.dat");
    residual = tfg.generate_minimax(emin, emax, 1e-12);
    cout << "Residual (regulation): " << residual << endl;
    // tfg.write_cos_sin_trans_matrices("test_regulated.dat");
}

int main (int argc, char **argv)
{
    using namespace librpa_int::global;
    int provided;
    MPI_Init_thread(&argc, &argv, LIBRPA_MPI_THREAD_LEVEL, &provided);
    init_global_mpi(MPI_COMM_WORLD);
    init_global_io();

    check_initialize();
    check_gauss_grids();
    check_minimax_rejection();
    check_minimax_narrow_transition_interval();
    check_finite_beta_matsubara_grid();
    check_finite_beta_external_grid_contract();
    check_time_grid_reuse_and_bounds();
    check_time_grid_allocation_failure_keeps_state();
    check_static_export_failure_keeps_destination();
    check_finite_beta_rpa_sum_and_tail();
    check_minimax_ng16_diamond_k222();
    check_minimax_ng6_HF_123();
    check_minimax_ng32_H2O();

    finalize_global_io();
    finalize_global_mpi();
    MPI_Finalize();
    return 0;
}
