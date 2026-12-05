# Developer options

These internal options are read from the standalone driver's input and stored
in the C++ `DevOptions` structure (`src/utils/dev_options.h`). They are intended
for development and prototype comparisons rather than the public C/Fortran
options interface.

## Real FP64 Gamma screening

For scalar, non-SOC calculations on a single Gamma k point and q point
with one BvK cell, Wc screening uses real FP64 under the real orbital and
auxiliary-basis input convention. Selection uses this mesh and spinor metadata;
it does not scan matrix values or apply an imaginary-part tolerance. Arbitrary
complex auxiliary-basis representations are outside this real-path contract.

The caller must supply real-valued scalar orbitals and a real-valued auxiliary
basis in the representation actually used for screening. This condition must
remain true after any auxiliary-basis compression or transformation. Complex
storage of real-valued data is allowed, but an arbitrary complex rephasing or
basis transformation is not covered. A single Gamma point and the absence of
SOC alone do not establish this input condition. The implementation assumes
this contract; it neither verifies it by scanning matrix entries nor provides
an automatic complex fallback for inputs that violate it.

This includes no head correction and real head-only corrections (ordinary or
s-projected). Imaginary-frequency scalar dielectric heads use real storage
throughout the internal interface, matching the existing public input.
Dense GW keeps these tiles real through
the cosine transform. Full head/wing, spinor and symmetry-restored chi0
calculations use complex FP64. On a multi-k mesh every q uses complex FP64,
including Gamma, for the Coulomb powers, dielectric solve and Wc products.

## `use_mixed_type_ddla`

- Default: `false`.
- Prerequisites: a `LIBRPA_USE_DDLA=ON` build and `linear_algorithm = ddla`.
- Enable with `use_mixed_type_ddla = true` in the driver input.

The option selects mixed real/complex FP64 products in eligible cRPA
pair-density contractions. The CPU-handle path keeps the real coefficients
in native storage. Wc selects its scalar type independently.
