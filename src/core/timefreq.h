/*!
 @file: timefreq.h
 @brief Utilities related to quadrature on time/frequency domain
 */
#ifndef TIMEFREQ_H
#define TIMEFREQ_H

#include <complex>
#include <string>
#include <vector>

#include "../math/complexmatrix.h"
#include "../math/matrix.h"
#include "librpa_enums.h"

namespace librpa_int {

//! Object to handle time/frequency grids for quadrature
/*!
 * Not necessay have a time grids, unless the space-time minimax grid is used.
 * @note Only pure imaginary grid method is implemented.
 * @note The time grids are always generated when available, since they are cheap
 */
class TFGrids
{
    public:
        static const string GRID_TYPES_NOTES[LIBRPA_TFGRID_COUNT];
        static const bool SUPPORT_TIME_GRIDS[LIBRPA_TFGRID_COUNT];
    private:
        //! Internal storage of grid type
        LibrpaTimeFreqGrid grid_type;
        //! whether to use time grids, i.e. space-time method
        bool _has_time_grids;
        size_t n_grids;
        size_t n_time_grids;
        double finite_beta_ha_inv = 0.0;
        bool sparse_finite_beta_rpa_sum = false;
        std::vector<double> freq_nodes;
        std::vector<double> freq_weights;
        std::vector<double> time_nodes;
        std::vector<double> time_weights;
        /*! Cosine transformation matrix from (imaginary) time to frequency, i.e. gamma in Eq.4 of LiuP16
         The row-column convention also follows the equation, i.e.
         Each row corresponds to a certain frequency k index.
         */
        matrix costrans_t2f;
        /*! Inverse Cosine transform matrix.
         */
        matrix costrans_f2t;
        //! Sine transformation matrix from (imaginary) time to frequency, i.e. lambda in Eq.7 of LiuP16
        matrix sintrans_t2f;
        /*! Inverse Cosine transform matrix.
         */
        matrix sintrans_f2t;
        //! Complex finite-beta Fourier transformation matrix (frequency rows, time columns).
        ComplexMatrix fourier_t2f;
        // ComplexMatrix fourier_f2t;
        //! allocate the pointers of array, e.g. nodes and weights
        void set_freq();
        void set_time();
        //! Allocate only the transform family used by the requested grid.
        //! finite_beta selects the rectangular complex Fourier matrix; legacy
        //! space-time grids use the four square real cosine/sine matrices.
        void set_time(size_t n_time, bool finite_beta);
        //! Drop all time-grid state when switching to a frequency-only grid.
        void clear_time_state();
        //! delete the pointers
        void unset();
    public:
        LibrpaTimeFreqGrid get_grid_type() const { return grid_type; }
        TFGrids(): grid_type(LIBRPA_TFGRID_UNSET), n_grids(0), n_time_grids(0) {};
        TFGrids(const unsigned &N);
        // disable copy at present
        TFGrids(const TFGrids &tfg) {};
        void reset(const unsigned &N);
        void show() const;
        //! get the number of grid points
        size_t get_n_grids() const { return n_grids; }
        //! alias to get_n_grids
        size_t size() const { return n_grids; }
        size_t get_n_time_grids() const { return n_time_grids; }
        const std::vector<double> get_freq_nodes() const { return freq_nodes; }
        const std::vector<double> get_freq_weights() const { return freq_weights; }
        const std::vector<double> get_time_nodes() const { return time_nodes; }
        const std::vector<double> get_time_weights() const { return time_weights; }
        // NOTE: use reference for return matrix?
        const matrix &get_costrans_t2f() const { return costrans_t2f; }
        const matrix &get_sintrans_t2f() const { return sintrans_t2f; }
        const matrix &get_costrans_f2t() const { return costrans_f2t; }
        const matrix &get_sintrans_f2t() const { return sintrans_f2t; }
        const ComplexMatrix &get_fourier_t2f() const { return fourier_t2f; }
        double get_finite_beta_ha_inv() const { return finite_beta_ha_inv; }
        bool has_sparse_finite_beta_rpa_sum() const
        {
            return grid_type == LIBRPA_TFGRID_FD_MATSUBARA && sparse_finite_beta_rpa_sum;
        }
        //! Time-to-frequency factor for the active grid. Finite-beta grids use
        //! the complex bosonic Fourier matrix; legacy space-time grids use the
        //! real cosine transform.
        std::complex<double> get_time_to_frequency_factor(size_t ifreq,
                                                          size_t itime) const;
        int get_time_index(const double &time) const;
        int get_freq_index(const double &freq) const;
        const std::pair<int, int> get_tf_index(const std::pair<double, double> &tf) const;
        //! obtain the integral weight from the frequency value
        // NOTE:(ZMY) attempt to use a map<double, double> to store,
        //      but will lead to a segfault in chi0tauR calculation, not knowing why
        double find_freq_weight(const double &freq) const;
        //! Complete frequency prefactor used by the RPA trace-log sum.  For a
        //! finite-beta grid this is 1/(2*beta) at zero frequency and 1/beta
        //! for each positive Matsubara frequency, unless an external sparse RPA
        //! quadrature supplies the complete integration weights instead.
        double find_correlation_frequency_weight(double freq) const;
        //! Weight multiplying A for an omitted asymptotic tail F(i*nu)=A/nu^4.
        //! first_omitted is the first positive Matsubara index not in the sum.
        double finite_beta_power4_tail_weight(size_t first_omitted) const;
        void write_cos_sin_trans_matrices(const std::string &filename) const;

        //! A wrapper around all grids generators
        double generate(LibrpaTimeFreqGrid gtype,
                        double emin = -1, double eintveral = -1,
                        double emax = -1, double tmin = -1, double tinterval = -1,
                        double regulation = 0.0);

        //! Dedicated export grid for the static bare chi0 (output_chi0_static).
        //! The minimax time nodes and weights are doubled, and row 0 of the
        //! time-to-frequency transform is set by
        //!   chi(i*0) = 2 * integral_0^infty chi(tau) d tau.
        //! Only frequency node 0 (omega = 0) is meaningful: the other freq_nodes are
        //! copies of the source grid and their transform rows are zero, so a response
        //! built on this grid is zero there. Never use this grid for GW self-energy
        //! integration or inverse transforms.
        void generate_static_export(const TFGrids &source);
        //! Generate the even-spaced frequency grid
        void generate_evenspaced(double emin, double interval);
        //! Generate the even-spaced time-frequency grid. @note Currently only for debug use
        void generate_evenspaced_tf(double emin, double eintv, double tmin, double tintv);
        //! Generate midpoint imaginary-time and bosonic Matsubara grids at finite beta.
        void generate_finite_beta_matsubara(size_t n_time, double beta_ha_inv);
        //! Use external imaginary-time nodes and an integral-normalized complex
        //! transform. Rows are the existing n_grids consecutive bosonic modes
        //! starting at zero; columns are strictly increasing nodes in (0,beta).
        //! No uniform-grid Nyquist restriction applies. This does not compress
        //! the subsequent Matsubara sum or provide a GW inverse transform.
        void set_finite_beta_time_grid(const std::vector<double> &times,
                                      double beta_ha_inv, const ComplexMatrix &transform);
        //! Opt-in sparse bosonic modes and complete RPA trace-log sum weights.
        //! Weights already include 1/(2 beta) and the infinite-frequency tail;
        //! the zero-mode weight must be exactly 1/(2 beta). No GW inverse is supplied.
        void set_finite_beta_rpa_grid(const std::vector<double> &times, double beta_ha_inv,
                                     const std::vector<int> &indices,
                                     const std::vector<double> &correlation_weights,
                                     const ComplexMatrix &transform);
        //! Generate the minimax time-frequency grid
        double generate_minimax(double emin, double emax, double regulation = 0.0);
        //! Generate Gauss-Chebyshev quadrature of first kind on [0, infty)
        void generate_GaussChebyshevI();
        //! Generate Gauss-Chebyshev quadrature of second kind on [0, infty)
        void generate_GaussChebyshevII();
        void generate_GaussLegendre();
        void generate_SplitGaussLegendre(double emax);
        bool has_time_grids() const { return time_nodes.size() > 0; }
        ~TFGrids();
};

}
#endif
