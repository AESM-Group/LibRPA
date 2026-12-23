# Changelog

## [Unreleased]

### Breaking changes

- Replaced the `g0w0_headwing_velocity` selector with `option_velocity`, whose values are `pyatb` (default) and `native`, and removed the `option_dielect_func = 6` driver preset. Every analytic head/wing option (`3`, `4`, `53`) accepts either velocity source through the new selector, so the preset no longer served a distinct purpose. Inputs that still set `option_dielect_func = 6` must switch to `option_dielect_func = 3` with `option_velocity = native`; inputs that set `g0w0_headwing_velocity = file` must use `option_velocity = pyatb`. The `use_pyatb` switch is gone; it only guarded rejections. The external optical bundle directory is `pyatb_librpa_df/`.

- Removed `use_scalapack_ecrpa` and `use_scalapack_gw_wc` from inputs and the
  C/Fortran options structure. Recompile library clients and remove both
  keywords from input files. ScaLAPACK is selected automatically for supported
  RPA routes; Wc always uses the shared descriptor-based implementation.
  R-tau and builds without LibRI retain automatic conventional RPA assembly.
  Removed five unused epsilon helpers and the unused MP2 placeholder.

- Replaced `use_elpa_sqrt_coulomb` with `eigensolver_method = scalapack|ddla|elpa`
  for distributed Coulomb matrix powers. Recompile applications using the C or
  Fortran options structure. Old input keywords now produce a migration error.
  The default remains ELPA when compiled in, otherwise ScaLAPACK. A DDLA or ELPA
  selection falls back to ScaLAPACK when that solver is not compiled in.
  `use_gpu_replace_scalapack` selects DDLA's GPU or CPU backend in CUDA/HIP builds.

- Raised LibRPA's CMake minimum to 3.18 to match its own use of `FindCUDAToolkit` and `CMP0104`. The standalone download and source-preparation scripts remain compatible with 3.13.
- Stopped shipping third-party sources. Default configuration uses network access, cached archives or prepared sources. For offline builds, download archives with `cmake/LibRPADownloadThirdparty.cmake` on a connected machine and transfer them to the build machine.
- Resolve explicit include directories without searching system paths. Invalid paths stop configuration without a download fallback.
- Changed the real-space EXX and Sigma_c output to one indexed binary layout. EXX writes one `ExxR_ispin_SS_s_BK_myid_NNNNN.bin` file per MPI rank and spin/spinor channel instead of one file per (I,J,R) block, and keeps its real or complex storage. Sigma_c changes its extension from `.dat` to `.bin` and stores its frequency in the header. Every file starts with a header that holds a magic string, a byte-order marker, the layout version, the kind, the number of ranks, the rank, the scalar type, the block count, and a run identifier shared by all files of one output. A reader takes the file set from the file of rank 0 (its rank count and run identifier), uses ranks `0..nprocs-1` of that run, and ignores files of higher ranks, which an earlier run with more ranks leaves in the directory. The Sigma_c restart does this and stops on a missing file or a file of another run. External readers and filename patterns must be updated ([#65](https://github.com/AESM-Group/LibRPA/pull/65)).
- Removed automatic loading of `cmake.inc` and the `LIBRPA_USE_CMAKE_INC` build option. Use CMake `-C` initial cache files or `-D` arguments instead ([#85](https://github.com/AESM-Group/LibRPA/issues/85)).

### Added

- Added `gamma_cell_quad = lebedev_norm|lebedev_raw|voronoi` (`LibrpaGammaCellQuad`,
  default `lebedev_norm`) to select the 3D Gamma-point Wigner-Seitz cell quadrature
  method while retaining all three implementations, together with optional Voro++
  0.5.0 integration (`LIBRPA_USE_VORO=ON` by default, supporting managed archive
  preparation, `VORO_SOURCE_DIR`, `VORO_PATH`, and parent targets `VORO::voro++` /
  `voro::voro`) for exact Voronoi polyhedron face quadrature.
- Added `output_chi0_rf` and `output_chi0_static` (default off) to export the
  bare chi0 of `task = rpa` and single-shot `task = g0w0` in the full auxiliary
  basis, also with `use_shrink_abfs = t`: at the grid node of smallest |omega|,
  and at omega = 0 from a separate build on the doubled minimax time quadrature.
  Full-crystal symmetry writes representative q-points with Delta operators.
  The file formats are described under Output Control in the runtime parameters
  ([#104](https://github.com/AESM-Group/LibRPA/pull/104)).
- Added `linear_algorithm = scalapack|ddla` alongside `eigensolver_method` for
  independent dense-operation and Coulomb-eigensolver selection. The existing
  `use_gpu_replace_scalapack` flag promotes native operations to DDLA and native
  diagonalization to ELPA, or GPU DDLA when ELPA is unavailable.
- Added `LIBRPA_USE_DDLA` independently of CUDA/HIP, allowing CPU-only DDLA
  eigensolvers and managed builds without GPU toolkits. GPU builds enable DDLA
  by default; CPU-only builds keep it optional and disabled by default.
- Added `LIBRPA_THIRDPARTY_ARCHIVE_DIR` for archive storage, `LIBRPA_THIRDPARTY_DOWNLOAD`, and separate download and source-preparation scripts with archive SHA-256 verification. Prepared sources stay in each checkout's `thirdparty/src/`. Local source edits are preserved with an `unpinned` warning.
- Added `LIBDDLA_SOURCE_DIR`, `GREENX_SOURCE_DIR` and `ELPA_SOURCE_DIR` for local source builds, pristine LibComm/greenX/ELPA overlays, parent dependency targets, and dependency source summaries. Added `GREENX_PATH` for installations, with compatibility warnings for prebuilt greenX, ELPA and LibDDLA. Rejected ambiguous source/installation paths.
- Added opt-in AAA and ridge analytic continuation for GW/QSGW/cRPA, retaining
  the original Pade default. Set `anacon_method=aaa` or `anacon_method=ridge`;
  ridge uses coefficient penalty `1e-12` and denominator weight `10` unless
  overridden. Values and derivatives are shared by quasiparticle solvers,
  spectra, resampling and QSGW matrices. Rebuild host bindings for the extended
  options structure. Unmet AAA tolerance is reported; numerical continuation
  failures leave affected GW diagnostic states or spectral frequencies as NaN.
  The standalone cRPA fit retains all source nodes independently of GW counts.
- Added conventional k-space RPA energies, for all parallel routings and for
  builds without LibRI. Required replicated scalar or collinear eigenvectors on
  the full k mesh, `use_symmetry_rpa = false`, and `use_shrink_abfs = false`.
- Added the option `chi0_method` (`auto`, `space_time`, `conventional`) and the
  enum `LibrpaMethod`. `auto` selected the conventional method on frequency-only
  grids such as `tfgrids_type = GL`, and the space-time method otherwise.
  `conventional` also used the frequency nodes of grids with time nodes, such as
  `minimax`.
- Rejected frequency-only grids and `chi0_method = conventional` at the start
  of GW and cRPA calculations.
- Stopped RPA energy calculations at the start in builds without LibRI when
  `use_scalapack_ecrpa = true` with the `atompair` or `libri` routing. They
  previously stopped after the response was built.

### Changed

- Restricted real FP64 Wc screening to eligible Gamma-only meshes, including scalar head-only corrections. Every q on a multi-k mesh now uses complex FP64 throughout screening.

- Aligned backend adapters with the released LibDDLA public interfaces and
  upstream LibRI's staged GPU callbacks. Use native mixed GEMM without custom
  caller-workspace extensions. See [third-party maintenance](docs/develop/thirdparty.md)
  for exact dependency revisions and portability patches.
- Kept C++ linear-algebra connectors together under `src/math`, with raw
  external declarations under `src/interface`. Centralized one-rank host
  BLAS/LAPACK dispatch in `LaConnector`, retaining explicit DDLA/ELPA choices,
  and removed the separate replicated LAPACK Wc path.
- Unified distributed matrix powers in `power_hemat_la` and `power_hemat_la_real`.
  ScaLAPACK, DDLA and ELPA share diagonalization, filtering, scaling and
  reconstruction on the caller's distribution. Outer calculations supply
  handles and GPU A/Z/scaled buffers and select the device.
- Unified distributed eigensolver calls under `LaConnector::pheev`, with caller-owned
  host/device matrices and DDLA backend selection from the existing handle. Corrected
  the real ScaLAPACK SYEV Fortran argument list so workspace queries and `INFO`
  reporting use the native interface.
- GreenX selection now uses the supplied target, source path or installation prefix, with managed sources as the default. The legacy selection switch is deprecated and ignored.
- Renamed ELPA source-build settings to `LIBRPA_ELPA_KERNEL`, `LIBRPA_ELPA_OPENMP`, `LIBRPA_ELPA_CONFIGURE_ARGS` and `LIBRPA_ELPA_LIBS`. Source versions now come from the selected source tree; the manifest controls the downloaded release.
- Standardized installation prefix options as `LIBDDLA_PATH`, `ELPA_PATH` and `GREENX_PATH`.
- Unified ELPA selection under `LIBRPA_USE_ELPA`, which defaults to `OFF`. Setting it to `ON` builds managed sources when no dependency is supplied. A parent ELPA target, source path or installation prefix enables ELPA automatically.
- Updated cereal for LibRI tuple serialization and LibRI for its portable
  allocator and public DDLA adapter. LibRPA no longer patches LibRI.

### Deprecated

- Deprecated legacy `SigcRF_*.dat` checkpoints. Restart still reads them with a
  warning; new checkpoints use the indexed `.bin` format. Legacy reading will
  be removed in a future release ([#65](https://github.com/AESM-Group/LibRPA/pull/65)).
  The legacy files have no header, so the restart still takes their rank count from the
  largest rank in the file names; leftover files of an earlier run with more ranks must be
  removed by hand.

### Fixed

- Normalized the 3D optical Gamma-cell Lebedev quadrature weights by the
  numerical cell volume for both head and wing-induced body contributions
  (unifying 3D GW with normalized cRPA while retaining the raw volume ratio
  diagnostic). Builds through `1c8e8773` using unnormalized weights could
  produce nonzero correlation at zero response (up to 1.9746e-4 in a
  rectangular two-point option-3 test) and volume-ratio errors in isotropic
  screening. See the
  [normalized quadrature formula](docs/theory/gw/gamma_cell.md#normalizing-the-3d-angular-quadrature-weights).

- Corrected the 3D optical Gamma-cell radii. Builds through `1c8e8773`
  could transpose the reciprocal mesh or miss cell faces on skew meshes.
  In a rectangular control a joint 90-degree rotation of the lattice and
  dielectric tensor changed the normalized average from 0.314779 to
  0.152433. See [Gamma-cell geometry](docs/theory/gw/gamma_cell.md).

- Corrected the strict-2D optical Gamma-cell radii. Builds through
  `1c8e8773` could use transposed mesh vectors or miss faces outside
  the first index shell in rotated or skew cells. For a mesh with rows
  (1, 0) and (3, 0.2) at unit periods, the old radius along +x was
  4.42 instead of 0.5 in internal reciprocal units.
  See [planar geometry](docs/theory/gw/gamma_cell_2d.md).

- Fixed Wc cleanup in spinor GW. After both time signs and all spinor
  channels finish, LibRPA calls `free_Ws` on the complex LibRI object that
  received Wc.

- GW now rejects duplicate or nonfinite time and frequency nodes before
  building the response. This prevents invalid buffer reuse and lets a
  caller retry with corrected options on the same handler.

- Fixed Gamma screening of Hermitian complex Coulomb matrices and complex
  macroscopic head values in the internal Wc interface. Before this fix,
  the Gamma square roots dropped imaginary Coulomb entries, and Cholesky
  could incorrectly succeed on a non-Hermitian head-corrected dielectric.
  On two-by-two tests of revision `7e1a5cf`, maximum Wc entry errors were
  0.242 and 0.0298, respectively. The public GW scalar-head input is real.

- Fixed a crash when GreenX rejected a minimax grid size, for example five
  points. LibRPA now propagates the error before copying undefined grids or
  transposing unallocated matrices. The unchecked copies were present in
  v0.3.0 through v0.9.0. Successful grid generation is unchanged.

- Fixed mixed matrix layouts in the dense LAPACK screened-interaction path (`use_scalapack_gw_wc = false`), present in v0.5.0 through v0.9.0. The mismatch caused an assertion failure and could give incorrect complex screened interactions when assertions were disabled. The numerical error depends on the input ([#66](https://github.com/AESM-Group/LibRPA/issues/66)).
- Ignored Git metadata (`.git` file or directory) at the root of a user-supplied source path when computing third-party tree hashes. A submodule or clone at the pinned commit now has status `pinned` and not `unpinned`. Overlay copies leave out the root `.git`, so patching works for a submodule.
- Detected parent greenX targets automatically, avoiding duplicate targets.
- Synchronized dependency versions in the license list with the manifest.
- Made the managed LibDDLA CPU build portable to macOS: optional BLAS thread
  controls remain optional at link time, and unsupported per-thread resource
  counters use explicitly labeled process counters. Added a macOS CPU build check.
- Rejected failed Gamma RPA block LU factorizations before reading incomplete
  factors in Release builds, with collective status checks and GPU cleanup.
- Trimmed and validated backend input names so inline comments and trailing
  whitespace do not silently change the selected backend.
- Passed the OpenMP runtime to the ELPA source build with MKL, so that ELPA's `configure` can link `mkl_intel_thread`.
- Handled ranks with no local Wc elements in the complex cosine transform of Wc, which divided by zero when computing batch sizes ([#65](https://github.com/AESM-Group/LibRPA/pull/65)).

- Fixed the `map::at` failure of RPA energies with `parallel_routing = rtau` for
  more than one q point on more than one MPI rank.
- Restored the full-BZ `W(R)` reconstruction for the auxiliary-basis shrink
  path when the k list holds every Brillouin-zone member, which is how the
  FHI-aims reader exports its SCF k-points. Both k-point forms, the reduced
  (IBZ) list and the full-Brillouin-zone list, are now accepted and reach the
  same accumulation.
- Linked `mkl_gnu_thread` for GCC C++ and selected the MKL BLACS library from the MPI headers. Configuration rejects detected OpenMP runtime conflicts in ELPA source builds and prebuilt dependencies.
- Kept the native head/wing full-grid frame with the task that armed it. Both public velocity setters now drop it, and creating a QSGW task drops an inherited one, so a handler reused across tasks can no longer differentiate a stale mesh and velocity while producing plausible numbers.

## [0.9.0] - 2026-10-31

### Breaking changes

- Replaced `task = qsgw_band` with `task = qsgw` for grid and band-path
  calculations. Used band-path input metadata to select the optional band channel
  ([#67](https://github.com/AESM-Group/LibRPA/pull/67)).
- Renamed `qsgw_band0_*` controls to `qsgw_unoccupied_keep`, `qsgw_cut_mode`,
  and `qsgw_cut_shift_ha`. Assigned the shifted-reference cut to mode 1 and rejected the former mode 2.
  Changed the default cut shift to 2 eV. Kept explicit
  `qsgw_cut_shift_ha` values in Hartree
  ([#67](https://github.com/AESM-Group/LibRPA/pull/67)).
- Enabled complete native real-space QSGW Hamiltonian export by default. Required
  `qsgw_export_hamiltonian_for_pyatb = false` for inputs without matching
  native ABACUS H(R), S(R), and r(R) files
  ([#67](https://github.com/AESM-Group/LibRPA/pull/67)).
- Enabled QSGW Hartree density feedback by default. Required dedicated
  `prefix_coul_hartree` and `prefix_lri_coeff_hartree` inputs for this feature.
  Kept fixed-Hartree calculations available through
  `qsgw_update_hartree = false`
  ([#73](https://github.com/AESM-Group/LibRPA/pull/73)).
- Updated `input_preset = abacus` to current reader-v1 filenames and prefixes.
  Kept older exports accessible through `abacus-legacy` or explicit filename overrides
  ([#49](https://github.com/AESM-Group/LibRPA/pull/49)).
- Removed the separate bundled `thirdparty/LibRI_GPU` tree and unified CPU/GPU
  builds under `thirdparty/LibRI`. Used LibDDLA for CUDA and HIP tensor
  contractions. Required external GPU-enabled LibRI headers to support
  `__GPU_RI`, the DDLA backend, and `RI::LRI_Cal_Mode::GPU`.
  Required LibRI and one GPU backend for `LIBRPA_USE_LIBRI_GPU`.
  Kept CPU tensor contractions when this option is off
  ([#76](https://github.com/AESM-Group/LibRPA/pull/76)).
- Stopped installing the experimental `file_reader.hpp` and
  `librpa_file_reader.hpp` headers and the `librpa_file_reader` library. The
  headers include headers under `src/` and work only from a LibRPA source tree.
  Built `librpa_file_reader` as a static library with position-independent code,
  so the installed driver does not depend on it at run time
  ([#78](https://github.com/AESM-Group/LibRPA/pull/78)).

### Added

- Added experimental `task = crpa` for bare, partially screened, and fully
  screened onsite interaction tensors, with independent response and local-orbital
  spaces, band or orbital-projector response weights, and scalar/spinor support.
  Added orbital-character and PDOS analysis, G0W0/QSGW coupling, and local-frame
  tracking with QSGW checkpoint continuation. Extended
  `option_dielect_func = 6` to native optical calculations in cRPA
  ([#71](https://github.com/AESM-Group/LibRPA/pull/71)).
- Extended experimental fixed-basis QSGW with checkpoint restart, per-update
  quasiparticle solutions, and live same-grid analytic head/wing updates.
  Added `option_dielect_func = 6` for current-HR QSGW velocities and a public
  C/C++ task API available without the standalone driver. Added regression
  checks for iteration and restart workflows
  ([#67](https://github.com/AESM-Group/LibRPA/pull/67)).
- Added experimental standalone periodic Hartree AO matrices through LibRI.
  Limited standalone Hartree and QSGW Hartree feedback to a complete regular
  Gamma-containing 3D SCF grid with `bloch_ratom = 0`. Required a dedicated
  bare q=0 Coulomb metric with G=0 set to zero
  ([#73](https://github.com/AESM-Group/LibRPA/pull/73)).
- Added native optical velocities from H(R), S(R), and r(R), public velocity
  preparation APIs, and driver preset `option_dielect_func = 6` for G0W0
  analytic head/wing calculations. Added numerical checks for native velocities
  ([#70](https://github.com/AESM-Group/LibRPA/pull/70)).
- Added explicit `spin_symmetry` input and spatial/spin operation tables
  for SOC symmetry restoration
  ([#43](https://github.com/AESM-Group/LibRPA/pull/43)).
- Added unitary/antiunitary magnetic reconstruction for SOC exchange, optical
  head/wing calculations, and cRPA. Validated compatible states and
  correlated subspaces
  ([#72](https://github.com/AESM-Group/LibRPA/pull/72)).
- Added experimental strict-2D analytic head/wing screening and Gamma-cell
  RPA integration. Documented the reader-v1 `librpa_2d_coulomb_head.txt`
  contract for complete Wc calculations. Aligned Gamma body, wing, and
  Coulomb legs in the same eigenbasis and corrected Wc redistribution
  ([#44](https://github.com/AESM-Group/LibRPA/pull/44)).
- Added compact serial/MPI regressions for strict-2D complete Wc and
  Delta-Sternheimer head/wing calculations
  ([#49](https://github.com/AESM-Group/LibRPA/pull/49)).
- Added experimental `task = sternheimer_rpa` for Delta-Sternheimer RPA input
  and response reconstruction from aggregate or partial producer data, with
  symmetry routes and external frequency grids. Kept the consumer-side v1
  input format provisional
  ([#45](https://github.com/AESM-Group/LibRPA/pull/45)).
- Added s-subspace dielectric-head replacement (`option_dielect_func = 5`)
  and analytic head/wing correction (`53`). Limited option `53` to the
  ScaLAPACK Wc path for 3D G0W0 grid and band calculations
  ([#64](https://github.com/AESM-Group/LibRPA/pull/64)).
- Added `output_exx_mat_r` for binary real-space NAO EXX blocks, with
  MPI-independent filenames. Reused the Sigma_c real-space block
  writer and checkpoint layout for EXX
  ([#48](https://github.com/AESM-Group/LibRPA/pull/48)).
- Added `n_bands_exclude_chi0` and `n_bands_exclude_sigc` to independently
  exclude the lowest input bands from response and correlation self-energy
  Green functions. Set both defaults to zero and left EXX unchanged
  ([#41](https://github.com/AESM-Group/LibRPA/pull/41)).
- Added optional explicit full-grid k-point mappings to the BZ input format
  ([#53](https://github.com/AESM-Group/LibRPA/pull/53)).

### Changed

- Updated the design diagrams and added architecture views, with LaTeX and
  PlantUML sources and build targets to regenerate the figures
  ([#75](https://github.com/AESM-Group/LibRPA/pull/75)).
- Removed the obsolete `gw_old` and `meanfield_old` source and header files
  ([#77](https://github.com/AESM-Group/LibRPA/pull/77)).
- Updated bundled LibRI to `a0661cb`
  ([#74](https://github.com/AESM-Group/LibRPA/pull/74)).
- Enabled CPU fine-grained locking when supported by the selected LibRI
  headers
  ([#50](https://github.com/AESM-Group/LibRPA/pull/50)).
- Moved QSGW iteration state and checkpoint handling into the library core.
  Kept input parsing and output formatting in the driver
  ([#67](https://github.com/AESM-Group/LibRPA/pull/67)).
- Strengthened regression comparisons to reject nonfinite results and expanded
  symmetry, MPI, and input-contract checks
  ([#63](https://github.com/AESM-Group/LibRPA/pull/63)).

### Fixed

- Fixed allocator cleanup in bundled LibRI for macOS
  ([#76](https://github.com/AESM-Group/LibRPA/pull/76)).
- Fixed driver test linking with MPI and math libraries in shared-library builds
  ([#77](https://github.com/AESM-Group/LibRPA/pull/77)).
- Used external frequency nodes directly for Delta-Sternheimer head/wing
  calculations, avoiding redundant minimax-grid generation
  ([#55](https://github.com/AESM-Group/LibRPA/pull/55)).
- Corrected Gamma screening to subtract the retained Coulomb projector
  after channel filtering. Added numerical checks for filtered-Coulomb screening
  ([#70](https://github.com/AESM-Group/LibRPA/pull/70)).
- Corrected distributed head/wing layouts and RPA log-determinant handling
  ([#51](https://github.com/AESM-Group/LibRPA/pull/51)).
- Corrected strict-2D Gamma-cell RPA integration by integrating the
  trace-log radially
  ([#62](https://github.com/AESM-Group/LibRPA/pull/62)).
- Fixed Padé construction for zero or repeated samples using a checked
  barycentric fallback that preserves the selected samples and Padé degree
  class. Corrected scalar distributed matrix powers and rejected nonfinite
  minimax grids and transform coefficients before use. Added numerical
  checks for these paths
  ([#70](https://github.com/AESM-Group/LibRPA/pull/70)).
- Corrected SOC charge vertices and reversed Green-function buffers
  ([#69](https://github.com/AESM-Group/LibRPA/pull/69)).
- Corrected k-star wavefunction rotations and supercell symmetry handling
  ([#54](https://github.com/AESM-Group/LibRPA/pull/54)).
- Restored supercell q-star Coulomb reconstruction and ensured unique
  Coulomb ownership across MPI ranks
  ([#59](https://github.com/AESM-Group/LibRPA/pull/59)).
- Corrected the operator transformation of real-space self-energy
  ([#56](https://github.com/AESM-Group/LibRPA/pull/56)).
- Restored occupations using per-IBZ k-point weights
  ([#52](https://github.com/AESM-Group/LibRPA/pull/52)).
- Canonicalized BvK k-point coordinates
  ([#40](https://github.com/AESM-Group/LibRPA/pull/40)).
- Handled empty local wavefunction blocks in scalar and spinor k-point/BLACS
  calculations
  ([#60](https://github.com/AESM-Group/LibRPA/pull/60)).
- Rejected symmetry-reduced SCF k-grids when `use_symmetry_exx = false`
  instead of producing incomplete exchange results
  ([#68](https://github.com/AESM-Group/LibRPA/pull/68)).
- Applied `n_bands_chi0` and `n_bands_sigc` to response and correlation
  self-energy Green functions across serial and k-point/BLACS-parallel routes.
  Rejected band upper bounds exceeding the input size. Preserved
  k-parallel blocks, zero-response frequency entries,
  and one-sided or zero self-energies when bands are excluded
  ([#41](https://github.com/AESM-Group/LibRPA/pull/41)).
- Adapted scalar and spinor symmetry restoration helpers to band masks
  and cutoffs
  ([#43](https://github.com/AESM-Group/LibRPA/pull/43)).
- Fixed distributed Wc Hermitian completion and compressed auxiliary-basis
  unfolding
  ([#42](https://github.com/AESM-Group/LibRPA/pull/42)).
- Fixed distributed Wc export scheduling to keep MPI collectives aligned
  across ranks with different local frequency data
  ([#43](https://github.com/AESM-Group/LibRPA/pull/43)).
- Fixed out-of-bounds access in binary v1 LRI and Coulomb readers when input
  files contain zero data blocks
  ([#39](https://github.com/AESM-Group/LibRPA/pull/39)).
- Corrected the ABACUS preset Vxc filename
  ([#53](https://github.com/AESM-Group/LibRPA/pull/53)).

## [0.8.0] - 2026-09-23

### Breaking changes

- Changed `output_gw_sigc_mat_kf` NAO self-energy exports from Matrix Market
  `.mtx` to dense binary `.bin`. Update readers of `SigcKF_*` output to the
  format documented in `librpa_options.h`.
- Changed the default number of time/frequency points, `nfreq`, from 6 to 16.

### Added

- Added experimental fixed-basis `qsgw` and `qsgw_band` tasks with native
  FHI-aims/ABACUS Vxc input, Hamiltonian mixing and truncation, and iteration
  diagnostics. Same-grid analytic head correction is supported; Hartree,
  independent-grid head, and wing updates remain unsupported.
- Added `input_preset` for `fhi-aims` (alias `aims`), `abacus`, and
  `abacus-legacy`, plus configurable `prefix_velocity`. The legacy preset
  retains unsuffixed ABACUS filenames and the ABACUS velocity reader.
- Added `output_exx_mat_k` for dense binary NAO-basis EXX matrices on the
  k-grid and band path, including spinor blocks.
- Added binary regression-data extraction with selectable field groups.
- Added detailed profiling of Green-function construction, response
  collection, matrix operations, and MPI waits.

### Changed

- Changed CPU LibRI EXX, response, and GW work distribution to use weights
  based on the number of basis functions on each atom, and updated bundled LibRI.
- Changed driver file-reader organization through a major refactor, moving
  shared readers into `driver/reader` and the experimental
  `librpa_file_reader` library, independent of driver state and available with
  `LIBRPA_ENABLE_DRIVER=OFF`. The `file_reader.hpp` API lets external programs,
  such as LibBSE, reuse LibRPA dataset formats and file parsing, with configurable
  input filenames and prefixes.

### Fixed

- Fixed Gamma head/wing corrections for filtered Coulomb subspaces,
  including the case with only the head channel retained, and avoided forming
  the full body projector during matrix construction.
- Fixed missing ELSI CSC size and index validation and unaligned value reads.
- Fixed missing KS, EXX, and GW band-edge and gap analysis on the k-grid and band
  path, retaining the mean-field occupied/empty band partition and adding
  warnings for higher empty GW states below the mean-field Fermi level.
- Fixed suppressed RPA, EXX, and G0W0 result tables, timing summaries, and
  MPI/build information at `warning` and `critical` output levels.
- Fixed output-level filtering for structural and time/frequency-grid
  diagnostics and collective messages.
- Fixed missing propagation of library feature definitions to CMake
  consumers, keeping exposed C++ data types consistent with the library build.

## [0.7.0] - 2026-08-02

### Breaking changes

- API `librpa_set_kgrids_kvec` changed to accept the number of loaded SCF
  k-points explicitly and optional k-point weights. C++/Fortran bindings
  changed accordingly: `set_kgrids_kvec`.
- API `librpa_set_ibz_mapping` was renamed to `librpa_set_kq_mapping`.
  C++/Fortran bindings changed accordingly: `set_ibz_mapping` was renamed to
  `set_kq_mapping`.

### Added

- New public APIs:
  - Global output control: `librpa_set_output_level` and
    `librpa_get_output_level`.
  - Restart setup: `librpa_set_restart_from_dir`.
  - Auxiliary-basis and symmetry metadata: `librpa_set_ao_basis_aux_shrink`,
    `librpa_set_basis_convention`, and `librpa_set_symmetry_operations`.
  - Packed-complex Coulomb input:
    `librpa_set_aux_bare_coulomb_k_atom_pair_packed`,
    `librpa_set_aux_cut_coulomb_k_atom_pair_packed`,
    `librpa_set_aux_bare_coulomb_k_2d_block_packed`, and
    `librpa_set_aux_cut_coulomb_k_2d_block_packed`.
  - Velocity-matrix input: `librpa_set_velocity_matrix` and
    `librpa_set_velocity_matrix_packed`.
  - GW quasiparticle and spectral-function retrieval:
    `librpa_get_g0w0_qpe_kgrid`, `librpa_get_g0w0_qpe_band_k`,
    `librpa_get_g0w0_spectral_function_kgrid`, and
    `librpa_get_g0w0_spectral_function_band_k`.
- Added CUDA and HIP acceleration for EXX, RPA, GW, and head/wing calculations
  through LibDDLA, GPU-enabled LibRI, and optional ELPA routines.
- Added support for bundled or external ELPA and bundled or external LibDDLA
  installations.
- Added two-level k-point/BLACS parallelism for eigenvector redistribution,
  density and Green functions, EXX, response, and GW calculations.
- Added versioned binary readers for Coulomb matrices, LRI coefficients, KS
  eigenvectors, and velocity matrices, with automatic format detection and
  legacy-data conversion utilities.
- Added selectable iterative, quasi-Newton, and perturbative quasiparticle
  solvers, adaptive damping, fallback output, Hedin's shift, and independent
  analytic-continuation grids and resampling.
- Added symmetry-operation input APIs, basis-shell metadata, k-star
  reconstruction, and configurable Born-von Kármán remapping.
- Added analytic GW and RPA head/wing workflows, response-collection chunking,
  and sparse-block handling.
- Added restart loading from a separate directory and outputs for atom-pair
  screened interactions, k-frequency self-energies, ranged EXX/self-energy
  matrices, and binary spectral functions.

### Changed

- Changed driver input handling to auto-detect supported dataset formats and
  exposed input filenames and prefixes as runtime parameters.
- Changed the default Born-von Kármán remapping to consider multiple periodic
  images.
- Changed the iterative quasiparticle solver to residual mixing and tightened
  its default convergence threshold.
- Improved memory use and scaling in response Fourier transforms, screened
  interactions, self-energy rotation, and symmetry-enabled calculations.
- Made the driver fail cleanly on missing input files, unknown tasks, and
  initialization or task exceptions while finalizing LibRPA and MPI as applicable.
- Made the required MPI thread-support level configurable at build time and
  added startup reporting of the requested and provided levels.

### Deprecated

- Deprecated `task = g0w0_band`; use `task = g0w0`. The old value remains an
  accepted alias.
- Deprecated the monolithic `basis_out`, `symrot_k`, and
  `irreducible_sector.txt` inputs in favor of split basis data and parsed
  symmetry operations.
- Retained several renamed runtime parameters as compatibility aliases; the
  preferred names are listed in the runtime-parameter documentation.

### Fixed

- Fixed symmetry reconstruction and k-parallel execution for EXX, RPA, GW,
  spinor wavefunctions, and head/wing corrections, including an MPI hang.
- Fixed head/wing normalization, shrink-basis selection, GPU execution, and
  dielectric-solver error reporting.
- Fixed small-basis calculations with large MPI task counts, non-LibRI
  response routes, distributed wavefunction layouts, and multiple input/output
  regressions.

## [0.6.0] - 2026-05-25

### Added

- Extended spin-orbit coupling and spinor-wavefunction support across input
  readers, public APIs, response construction, EXX, GW, and band calculations.
- Added experimental head/wing corrections, including spin-polarized and
  two-dimensional dielectric workflows.
- Added experimental auxiliary-basis and response compression, followed by
  screened-interaction unfolding.
- Added QSGW backend and task infrastructure for future development. The QSGW
  task remained disabled in this release.
- Introduced a regression-test backend with new ABACUS and FHI-aims cases,
  result comparisons, labels, and MPI smoke coverage.
- Added new runtime controls, including minimax regulation and PyATB input
  selection.

### Changed

- Updated the C++, C, and Fortran interfaces and their documentation for the
  spinor workflows.
- Replaced the GPL Lebedev quadrature component with a local implementation
  under a compatible LGPL license.
- Cleaned up obsolete code paths and third-party components.

### Fixed

- Corrected spinor Green-function, response, EXX, self-energy, and
  quasiparticle calculations.
- Fixed several distributed-matrix, MPI, input-reading, and non-LibRI build
  failures.

## [0.5.0] - 2026-03-28

### Added

- Added C/C++ and Fortran APIs for packed wavefunctions, band-path data, EXX
  band potentials, G0W0 self-energies, and quasiparticle energies.
- Added atom-pair-to-BLACS and BLACS-to-atom-pair matrix redistribution with
  reusable index scheduling.
- Added k-parallel Green-function construction and self-energy rotation for
  G0W0 calculations.
- Added APIs for imaginary-frequency grids and dielectric-function input.
- Added per-process profiling output and embedded Git reference information.

### Changed

- Migrated the EXX and G0W0 driver tasks to the public API workflows.
- Bundled LibRI and LibComm instead of requiring them as Git submodules.
- Overhauled the installation, driver, API, tutorial, and reference
  documentation.
- Improved OpenMPI and ScaLAPACK discovery and documented `SCALAPACK_DIR`.

### Fixed

- Corrected quasiparticle energies with multiple MPI tasks and without
  k-distributed eigenvectors.
- Fixed failures when the MPI task count exceeded the number of atom pairs.
- Fixed non-square process-grid handling and several Fortran-binding issues.

## [0.4.0-gw-benchmark] - 2026-03-18

This tag is the benchmark snapshot used for the LibRPA GW paper.

### Added

- Added EXX and G0W0 band-structure workflows, including band-path input,
  k-grid quasiparticle energies, and KS/EXX/GW band output.
- Added spectral-function calculations based on analytic continuation, with an
  optional imaginary-frequency shift.
- Added automatic binary-format detection and readers for coefficient and
  Coulomb-matrix inputs.
- Added a configurable driver input directory and general ELSI CSC matrix
  readers and writers.
- Expanded regression coverage for atoms, molecules, and periodic solids.

### Changed

- Reduced memory use in Green-function, response, screened-interaction, and
  self-energy calculations and improved their MPI/OpenMP scalability.
- Optimized Fourier transforms, atom-pair redistribution, and coefficient and
  Coulomb-matrix input.
- Adapted LibRPA to the updated LibRI RPA/GW interface.

### Fixed

- Corrected EXX/GW basis rotations when the band and state counts differ.
- Fixed band interpolation, distributed indexing, and small-system behavior
  with large MPI task counts.
- Fixed multiple memory leaks and non-LibRI build regressions.

## [0.3.0] - 2024-11-22

### Added

- Added RPA correlation-energy, EXX, and initial G0W0 quasiparticle workflows,
  including analytic continuation and quasiparticle-equation solvers.
- Added public C/C++ APIs and a Fortran binding for initializing LibRPA,
  supplying mean-field data, and retrieving RPA and EXX results.
- Added ScaLAPACK two-dimensional block-matrix infrastructure and LibRI
  atom-pair routing with MPI/OpenMP parallelism.
- Added binary coefficient input, real-space screened-interaction output, and
  driver runtime controls.
- Added Sphinx and Doxygen documentation, GitHub Pages deployment, tutorials,
  and regression tests.

### Changed

- Reorganized LibRPA into a shared library, driver, bindings, and tests.
- Adopted CMake as the supported build system and added platform-specific build
  examples.
- Integrated LibRI, LibComm, cereal, and GreenX time-frequency grids.

### Fixed

- Corrected numerous response, RPA, EXX, GW, time-frequency transformation,
  and parallel-routing errors.
- Fixed macOS builds, non-LibRI builds, output redirection, and binary-input
  behavior.

## [0.01] - 2024-04-16

Initial tagged snapshot.

### Added

- Added the initial standalone space-time response and RPA correlation-energy
  workflow with an FHI-aims file interface.
- Added MPI/OpenMP execution, minimax time-frequency transformations, LibRI
  response construction, and ScaLAPACK-based RPA calculations.
- Added CMake and Make build paths, runtime parameter parsing, profiling,
  regression cases, and initial continuous integration.

### Fixed

- Corrected early Green-function, response, spin, and distributed RPA-energy
  calculations.

[Unreleased]: https://github.com/AESM-Group/LibRPA/compare/v0.9.0...HEAD
[0.9.0]: https://github.com/AESM-Group/LibRPA/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/AESM-Group/LibRPA/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/AESM-Group/LibRPA/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/AESM-Group/LibRPA/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/AESM-Group/LibRPA/compare/v0.4.0-gw-benchmark...v0.5.0
[0.4.0-gw-benchmark]: https://github.com/AESM-Group/LibRPA/compare/v0.3.0...v0.4.0-gw-benchmark
[0.3.0]: https://github.com/AESM-Group/LibRPA/compare/v0.01...v0.3.0
[0.01]: https://github.com/AESM-Group/LibRPA/releases/tag/v0.01
