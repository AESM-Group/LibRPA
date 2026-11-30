# Developer options

These internal options are read from the standalone driver's input and stored
in the C++ `DevOptions` structure (`src/utils/dev_options.h`). They are intended
for development and prototype comparisons rather than the public C/Fortran
options interface.

## Real FP64 Gamma screening

Ordinary scalar screening selects real FP64 automatically on a one-point
Gamma mesh when Coulomb and chi0 are real to within roundoff. Analytic head/wing
and symmetry-restored chi0 use the general route. The screening routine
returns real tiles for the real path. Dense GW keeps those tiles real
through the cosine transform, and debug and Wc exports write the same file
formats directly from the real data.

## `use_mixed_type_ddla`

- Default: `false`.
- Prerequisites: a `LIBRPA_USE_DDLA=ON` build and `linear_algorithm = ddla`.
- Enable with `use_mixed_type_ddla = true` in the driver input.

The option selects eligible products with real and complex operands. Both
retain FP64 precision: `double` and `complex<double>`, with complex results.
It does not select a lower-precision linear solve.

The affected products are:

- Complex Gamma Wc fallback: `S chi0`, `-(S chi0) S`, and `Sc (X-Sc)`, where
  `S=sqrt(V)`, `Sc=sqrt(Vc)` and the complex solve gives `epsilon X=Sc`.
- Eligible cRPA pair-density contractions: real coefficients are retained for
  the mixed CPU-handle path, with the conventional contraction used when those
  CPU resources are unavailable.

The DDLA handle and owning descriptors select the execution backend.
The mixed Wc route solves the dielectric system in complex FP64.
LibDDLA manages the mixed-GEMM scratch internally.

Compare OFF/ON using identical inputs, resources and numerical references.
Use inclusive Wc build and cRPA contraction timings to account for setup
and transfers. In the Wc build, `epsilon_compute_eps_pgemm_1/2` and
`epsilon_multiply_coulwc_2` identify the eligible products in profiler output.
