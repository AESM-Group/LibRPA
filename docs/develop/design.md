# Code Design

LibRPA is designed to provide efficient and scalable implementations of various beyond-DFT methods, including but not limited to random-phase approximation (RPA) correlation energies. The library is developed in C++ and Python, utilizing a hybrid parallelism model with MPI and OpenMP to maximize performance on modern high-performance computing systems.

## Framework of RPA calculation

![Framework of RPA calculation](../assets/librpa_flowchart.png)

## RPA interface to FHI-aims

![RPA interface to FHI-aims](../assets/aims_interface.png)

## RPA interface to ABACUS

![RPA interface to ABACUS](../assets/abacus_interface.png)

## Spatial Fourier transforms

LibRPA evaluates [lattice Fourier transforms on uniform meshes](../theory/symmetry.md#lattice-fourier-transforms-on-uniform-meshes)
with its built-in double-precision CPU FFT in all builds.
Each rank transforms its local matrix blocks with OpenMP and uses no MPI
communication. Standalone EXX and one-shot GW collectively check for Coulomb
preparation errors, including packing errors before the symmetry matrix sum.
The minimax time and frequency transforms still use their original quadrature
weights and sine or cosine matrices.

- The space-time χ₀ calculation transforms real matrix elements
  independently from R to q and applies the spin factor once.
  It releases R blocks after their last use and stores the complex q
  output separately.
- In the inverse transform from q to R, dense Wc reuses its packed buffer.
  Atom-pair Wc reuses exclusively owned full-grid matrices. Shared inputs
  and expanded symmetry partners use separate output storage.
  The Coulomb transform preserves V(q) for screening.
- With k-distributed eigenvectors, the k-local EXX and GW self-energy
  projections use the FFT when the SCF or band targets form
  a complete Cartesian mesh with more than one point and the local atom
  pair has more than one R block. Otherwise they sum the phases directly.
- The local inverse transforms of the density matrix and Green's function
  reuse output storage. Distributed k sums retain their existing reductions.
  Each rank uses the FFT for large local sums and a phase matrix product
  for small subsets where zero-filling the full mesh can cost more.
  The serial LibRI builders only batch full AO matrices up to 64 MiB.
- Regular-mesh head/wing coefficients, NAO overlap, correlated orbitals,
  pair-density vertices and QSGW Hamiltonian reconstruction also use the
  CPU FFT. Single-point queries and independent validation sums remain direct.

Missing R or q inputs contribute zero on the full Born–von Karman grid.
Each rank reads out only its requested points. LibRPA performs a separate
FFT for each mesh shift. Crystal symmetry rotations and time reversal restore
q-star members before the inverse FFT. A length-one FFT kernel leaves its
input unchanged. The shift phase and the scale set by the caller still apply.

The FFT uses mixed radices and Bluestein’s algorithm for axes with prime
factors above 31. Floating-point summation order can change roundoff.

## QSGW task boundary

The new QSGW iteration, restart state, live optical updates and diagnostic results
are implemented in `src/core/qsgw/`. The public API separates runtime controls
in `librpa_options.h`, numerical input and its setter in `librpa_input.h`, and
task execution and output callbacks in `librpa_compute.h`. The driver reads
host files and writes the returned output events.

The existing `src/api/Dataset` ownership and G0W0 workflow remain in place.
QSGW borrows only the numerical objects it uses through its own `TaskContext`;
the API task retains the original dataset for the borrowed references' lifetime.
Initialization and the existing G0W0 Sigma build are supplied by API adapters.
The optional response observer runs at the resident full-response boundary so a
companion task can consume that response before screening releases it. Core QSGW
code includes no API or driver header. Its entering-state QP diagnostic and table
formatters belong to QSGW and preserve the existing continuation options and
output conventions.

## QSGW iteration state and checkpoints

Checkpoint state, serialization and input comparison live in
`src/core/qsgw/checkpoint`. For filenames, switches and continuation examples,
see the [QSGW user guide](../user_guide/qsgw.md#checkpoint-continuation).
See [the static correlation potential](../theory/qsgw/staticization.md) for the self-energy map.

### Reference state and saved payload

Keep the original DFT reference immutable throughout a run and its
continuations. Current Hamiltonians are represented in that initial KS
basis; current eigenvalues and wavefunctions describe the updated states.
Restoring the saved wavefunctions directly preserves their phases and
degenerate-subspace frame at the restart boundary.

| Payload | Contents and purpose |
| --- | --- |
| Input reference | Grid reference eigenpairs, occupation weights, Fermi energy and DFT Vxc; grid/path k coordinates and grid weights. These bind the saved state to the initial basis and input. |
| Live state | Current reference-basis Hamiltonian, eigenvalues, complex wavefunctions, occupation weights and Fermi energy. Dimensions include spin, spinor, k point, band and AO counts. |
| Iteration summary | Completed iteration number, maximum eigenvalue change, Hamiltonian residual norms, Fermi energy, gap, electron count, effective mixing fraction and convergence flag. |
| Update settings | Cut mode, retained unoccupied count, shift, effective mixing fraction, frequency count and head mode. |
| Optional band channel | Band reference and Vxc, current band Hamiltonian and live eigenpairs/occupations. Its presence and original path must agree on continuation. |
| Live head/wing context | With active `current_hr`, native DFT H(R), S(R), r(R), lattice and mesh; with active `rotate_reference`, the immutable reference velocity matrices. |

Immutable reference operators are stored for comparison with freshly loaded
inputs. They do not replace the original input dataset. RI coefficients,
Coulomb matrices, frequency-dependent self-energy and screened interaction
are not serialized here; exchange and screening are rebuilt for the next
update. This format has no adaptive-mixer history.

The reader checks the numerical context above, including localized R support,
and compares real/imaginary entries with an absolute `1e-12` tolerance. It
does not check every producer file or numerical option: for example, Padé
controls and arbitrary RI/Coulomb changes are not covered by
`CheckpointContext`. Retain those inputs and controls unchanged as well.

### Completed updates and MPI restoration

The publication points have different meanings:

1. Optional HR export writes the initial/restored snapshot at start and, for
   each subsequent update, exports the accepted mixed/post-cut Hamiltonian
   after grid diagonalization, occupation refill, inner Hartree acceptance
   (when enabled), and any band diagonalization succeed. Because the checkpoint
   is written afterward, an HR snapshot alone does not certify checkpoint
   completion.
2. After diagonalization and occupation updates succeed, root writes the
   completed state to `<checkpoint>.tmp`, flushes and closes it, then renames
   it to the selected checkpoint filename. A later interrupted update leaves
   the preceding completed checkpoint available.
3. Text iteration/eigenvalue traces and optional band tables are written
   after the checkpoint. They are not part of the checkpoint's atomic rename;
   an output failure can leave a valid checkpoint without all corresponding
   text records.

Checkpoint file operations are root-only. On restore, reference checks,
payload reads and trailing-data checks finish before the temporary restored
state replaces the live state. `collective_root_stage` communicates failure
before any dependent state broadcast. On success, the numerical task broadcasts the
completed iteration number, live mean field and Hamiltonian, including the
band channel when present.

No MPI process partition is serialized. Continuation can change rank count
within the supported route, which requires complete replicated wavefunctions
on every rank. The next update rebuilds its compute objects from the restored
state. Work inside an unfinished self-energy calculation is not resumed.

### Binary format and numerical validation

This is an experimental native-binary format. Its magic string, version,
byte-order marker and velocity tags describe the serialization convention;
they are not content hashes or a portable interchange schema. Incompatible
byte order is rejected.

The writer currently selects versions as follows:

| Active velocity convention | No cut | Shifted cut mode 1 |
| --- | --- | --- |
| No live-velocity context, including legacy `reference` | 3 | 8 |
| `rotate_reference` | 5 | 9 |
| Native-baseline `current_hr` | 10 | 11 |

With Hartree feedback enabled, the writer adds 300 for the fixed-XC inner solve
or 200 for lagged feedback to the version selected above (for example, 308 vs
208 for the shifted-cut reference-velocity map). The writer also adds 1000 to
identify checkpoints produced with the current BLAS / double-double AO $V_{\rm xc}$
projection convention (for example, 1003, 1008, or 1308). On restore, files
carrying the `+1000` tag require exact agreement with the current projection and
never fall back to the legacy nested-loop evaluation order. Unflagged legacy
checkpoints (`encoded_version < 1000`) retain compatibility when raw AO $V_{\rm xc}$
is supplied and every saved grid and band entry matches legacy order uniformly.
The additional context binds
the dedicated bare q=0 metric, unwrapped LRI coefficients, BvK convention,
actual atom-pair image mapping, feedback switch, and inner-loop mode. Restore
rejects any mismatch in this context, including mixing lagged (`+200`) and
inner (`+300`) modes; continuing an existing `+200` checkpoint requires
`qsgw_hartree_inner = false`. Earlier `+100` checkpoints used the direct-R
Hartree path and require a fresh start. The original DFT density is
reconstructed from the immutable input reference before restoring the live
state; it is never reset to the checkpoint density. See the
[Hartree guide](../user_guide/hartree.md).

Legacy versions 1--3 are readable only when their update context still agrees.
Version 4 belongs to another equation/mixer branch; versions 6/7 use the
historical cut convention and are rejected. Versions 5/9 that encode the old
whole-H current-HR map cannot be continued as native-baseline versions 10/11.
Do not reinterpret a prior payload or silently change its physical map when
extending the format. Update both reader and writer, select an explicit
compatible version or reject the old convention, and document the boundary.

Use `regression_tests/verification/verify_qsgw_restart.py` for continuous versus split-run
numerical comparisons. The restored boundary must agree exactly; subsequent
fixed-reference operators and eigenvalues use the existing numerical gates.
Later eigenvector phases or degenerate frames can differ between independent
runs. `regression_tests/verification/verify_qsgw_headwing.py` therefore aligns the entering
eigenframes before comparing velocity and also compares head/wing feedback
and frequency nodes. Both scripts require NumPy, the matching MPI runtime
and a Python version with `tarfile` extraction filters, such as Python 3.12+.

For changes to native reconstruction, retain the finite-metric, native-tail
and SOC numerical controls in `test_rpa_headwing`. These checks establish
implementation consistency; they do not establish material convergence.

## cRPA task boundary

The cRPA numerical workflow and its optional QSGW companion live in
`src/core/crpa_task` and `src/core/crpa_qsgw_extension`. They borrow the loaded
mean fields and screening data through `CrpaTaskContext`; the API retains the
original Dataset ownership and supplies its existing initialization operations.
The companion consumes the resident response and owns parent-frame transport
and checkpoint companions. Its result callback is for output only. The driver
reads host files and presents public result snapshots.
