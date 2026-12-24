# Analytic continuation methods

Use {ref}`anacon_method <runtime-parameter-anacon-method>` to select
`pade` (default), `aaa` or `ridge` for GW, QSGW and cRPA.
The [Theory chapter](../theory/analytic_continuation.md) explains how
the fits are constructed and why a small error on the imaginary axis
can still give a large error on the real axis.

## Fit parameters

By default, {ref}`n_params_anacon <runtime-parameter-n-params-anacon>`
is `-1`, which uses the number of source points as the parameter count.
The table shows how the three methods use an explicit count of eight
with 16 source points.

| Method | Effect of `n_params_anacon = 8` |
| --- | --- |
| `pade` | Interpolate at eight selected nodes. |
| `aaa` | Select at most eight support points. |
| `ridge` | Fit four numerator and four nonconstant denominator coefficients using all 16 samples. |

For AAA, check the rank-local log for `AAA source tolerance unmet`.
The first such warning on each process gives the maximum relative
and absolute residuals and the requested
{ref}`anacon_aaa_tolerance <runtime-parameter-anacon-aaa-tolerance>`.
For ridge regression, set the overall penalty with
{ref}`anacon_ridge_lambda <runtime-parameter-anacon-ridge-lambda>`
and the relative weight of the denominator penalty with
{ref}`anacon_ridge_den_weight <runtime-parameter-anacon-ridge-den-weight>`.

## GW and QSGW

For GW quasiparticle energies and spectral functions, you can request
a different imaginary-frequency grid with
{ref}`anacon_nfreq <runtime-parameter-anacon-nfreq>` or
{ref}`anacon_tfgrids_type <runtime-parameter-anacon-tfgrids-type>`.
LibRPA first fits the self-energy on the source grid and evaluates
the fit on the requested grid. It then fits the resampled values
using the same method. The first fit uses
{ref}`n_params_anacon_resample <runtime-parameter-n-params-anacon-resample>`,
which defaults to `n_params_anacon`. The second uses `n_params_anacon`.

If LibRPA cannot construct the fit for a state, its GW spectral function
remains `NaN` at all frequencies. If evaluation fails at one
frequency, LibRPA leaves that value as `NaN` and continues with
the remaining frequencies.

In a standalone QSGW calculation, resampling applies only to the
[quasiparticle energies of the states entering each iteration](qsgw.md#quasiparticle-roots-during-iteration).
For the [static Hamiltonian update](../theory/qsgw/staticization.md),
LibRPA fits the self-energy matrix elements directly on the source grid.
If continuation fails for a quasiparticle energy, see
[`nan` in GW output](../develop/known_issues.md#nan-in-gw-output).
A failure in the static update stops the calculation.

## cRPA

For [static and real-frequency interactions](crpa.md#native-model-output-and-continuation),
LibRPA fits $\Delta U=U-v$ on the original imaginary-frequency grid
without a Fermi energy or Hedin shift. The driver sets
`n_params_anacon = -1` for these fits, even if you specified a
different count for GW. To reproduce the driver result with
`librpa_continue_crpa_with_options`, set the count to `-1` and use
the same method and fit settings. The API also accepts an explicit
count. Check the status of each continued tensor entry before using it.
