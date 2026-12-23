# Conventional k-space RPA

The conventional method computes the response by a direct sum over band
transitions at each frequency. It is available for `task = rpa`. Use it to check
the space-time method, or to calculate on a grid without time nodes. See the
[derivation of the response](../theory/chi0.md#conventional-reciprocal-space-approach)
and the [computational cost of the RPA calculation](../theory/rpa.md#computational-cost).

## Input

The option `chi0_method` selects the method of the response function:

| Value | Method |
|---|---|
| `auto` (default) | `space_time` for a grid with time nodes, `conventional` for a frequency-only grid |
| `space_time` | Space-time method. The grid must have time nodes. |
| `conventional` | Conventional method at the frequency nodes of the grid |

Only the `minimax` and `evenspaced_tf` grids have time nodes. The other grids,
such as `GL`, `GC-I` and `GL-II`, have frequency nodes only.

To use Gauss-Legendre quadrature on the positive imaginary-frequency axis:

```ini
task = rpa
tfgrids_type = GL
nfreq = 48
```

Increase `nfreq` until the correlation energy converges to the tolerance that
you need. For the H2O and Si test data, the change from 24 to 48 points is about
2.5e-7 Ha.

To compare the two methods with the same frequency quadrature, use a minimax
grid in two calculations, one with each method:

```ini
task = rpa
tfgrids_type = minimax
nfreq = 16
chi0_method = conventional
```

The difference between the two energies then comes only from the space-time
method, for example from the time grid and the time-to-frequency transform. For
the H2O and Si test data on a 16-point minimax grid, the two energies agree to
1e-9 Ha.

In the C and C++ APIs, set `chi0_method` to `LIBRPA_METHOD_CONVENTIONAL`, and
`tfgrids_type` to the grid, for example `LIBRPA_TFGRID_GAUSS_LEGENDRE`.

## Parallelization

The conventional method supports all `parallel_routing` values and
also works without LibRI. With `atompair` and `libri`, MPI ranks share
the atom pairs $(I,J)$ with $I\leq J$. Each rank processes all
$\mathbf q$ points for its pairs. For $N$ atoms, at most $N(N+1)/2$
ranks can therefore contribute to the response sum. With `rtau`,
each rank processes all atom pairs for its assigned $\mathbf q$ points,
so the number of active ranks is limited by the number of $\mathbf q$ points.

With LibRI enabled, `atompair` and `libri` select
the shared BLACS/ScaLAPACK energy path automatically, including on one rank
where connector operations use local BLAS/LAPACK. The existing conventional
assembly is selected automatically for `rtau` and builds without LibRI.
There is no separate ScaLAPACK enable/disable switch.

## Requirements

- Supply the eigenvectors of all k points of the full SCF mesh. The mesh must
  contain -k for each k. The order of the k points can be arbitrary.
- Use scalar or collinear-spin wave functions.
- Keep `use_kpara_scf_eigvec`, `use_symmetry_rpa` and `use_shrink_abfs` at their
  default value, `false`.
- Use grids with strictly positive frequencies.

LibRPA stores the Cartesian wave vectors in units of $2\pi$ and
restores this factor in the Fourier phases of Eq. {eq}`rpa-transition-density-lvl`.
In the band sum, Eq. {eq}`rpa-band-sum`, LibRPA uses Hartree for both
the band energies and $\omega$. The stored occupation weights already
include the spin multiplicity and $1/N_k$.

LibRPA accumulates the response using the real part of the
frequency-dependent factor in Eq. {eq}`rpa-band-sum`. By time-reversal
symmetry, contributions from its imaginary part cancel in pairs,
as shown in Eq. {eq}`rpa-pair`.
To check this cancellation, LibRPA sums these contributions separately
at the first frequency for each $\mathbf q$. LibRPA compares the
maximum absolute matrix elements of this sum and of the response at
the same $\mathbf q$ and frequency. It stops if the former exceeds
$10^{-9}$ times the latter.

`n_bands_chi0` and `n_bands_exclude_chi0` apply to both bands of a transition.
Do not set a cutoff inside a degenerate multiplet: the retained states then
depend on the eigenvector gauge, and LibRPA can stop with a non-Hermitian
response error. The same error occurs for time-reversal-broken input and for a
mesh without -k.

GW and cRPA use the space-time method only. They stop at the start of the
calculation on a frequency-only grid or with `chi0_method = conventional`.

Head and wing replacement (`replace_w_head`) has not been validated with this
method.
