# Changelog

## [Unreleased]

### Added

- Added `gamma_cell_quad = lebedev_norm|lebedev_raw|voronoi` (`LibrpaGammaCellQuad`,
  default `lebedev_norm`) to select the 3D Gamma-point Wigner-Seitz cell quadrature
  method while retaining all three implementations, together with optional Voro++
  0.5.0 integration (`LIBRPA_USE_VORO=ON` by default, supporting managed archive
  preparation, `VORO_SOURCE_DIR`, `VORO_PATH`, and parent targets `VORO::voro++` /
  `voro::voro`) for exact Voronoi polyhedron face quadrature.

### Fixed

- Normalized the 3D optical Gamma-cell Lebedev quadrature weights by the
  numerical cell volume for 3D GW (head and wing-induced body) and 3D RPA
  (ordinary and Sternheimer paths), and normalized the strict-2D planar
  angular measure in strict-2D RPA and strict-2D GW `Wc` while retaining
  raw volume/area ratios as diagnostics. Releases through v0.10.0 could
  produce nonzero correlation at zero response in 3D GW (up to 1.9746e-4
  in a rectangular two-point option-3 control), overstate constant 3D RPA
  Gamma contributions by the raw volume ratio (13.31% on an anisotropic
  1x10x1 mesh), bias the constant body term in strict-2D `Wc`, or reject
  valid anisotropic strict-2D RPA cells. See
  [normalized quadrature](docs/theory/gw/gamma_cell.md#normalizing-the-3d-angular-quadrature-weights).
- Corrected the 3D and strict-2D optical Gamma-cell radii. Releases
  through v0.10.0 could transpose the reciprocal mesh or miss cell faces
  outside the first index shell on rotated or skew meshes. In a 3D
  rectangular control a joint 90-degree rotation of the lattice and
  dielectric tensor changed the normalized average from 0.314779 to
  0.152433; in a 2D sheared control with rows (1, 0) and (3, 0.2) at unit
  periods, the old +x radius was 4.42 instead of 0.5 in internal reciprocal
  units. See [Gamma-cell geometry](docs/theory/gw/gamma_cell.md) and
  [planar geometry](docs/theory/gw/gamma_cell_2d.md).
- Fixed `Exx::build` dropping distributed `V(R)` Coulomb blocks on unreduced
  k-meshes (such as Γ-only) across multiple MPI ranks when symmetry reduction
  is active (`use_symmetry_exx`). The obsolete local irreducible-sector
  heuristic could match a rank's distributed blocks, restore them, and
  partition them as if every rank held the full map, silently producing wrong
  exchange matrices. Present in v0.7.0 through v0.10.0.
- Fixed Coulomb screening, missing-block handling, and compressed-GW unfolding
  errors. Most affect positive `vq_threshold` or sparse v1 inputs where the
  producer omits zero blocks; the compressed-GW unfolding fixes also affect
  complete inputs at `vq_threshold = 0` on sheared lattices.
  - Coulomb input by atom pair compared only the real part of a block with
    `vq_threshold`, so a block with a large imaginary part was lost, and
    overwriting a retained block with a screened block left the stale block
    active. Present in releases through v0.10.0.
  - On one MPI rank with `use_symmetry_exx = true` and a symmetry-reduced
    k-mesh, one screened or producer-omitted block turned off the q-star
    reconstruction, and EXX used an incorrect `V(R)`. Missing blocks now count
    as zero, as they do on several ranks. In a two-atom BN test with a
    threshold of 5 Ha, exchange energies differed from the four-rank result by
    up to 76 eV. Present in v0.7.0 through v0.10.0.
  - The q-star reconstruction could replace a screened or missing block with
    the block of another q-point when their Cartesian components differed by
    integers in units of 2π/Bohr. Present in v0.7.0 through v0.10.0.
  - RPA with the LibRI or atom-pair routing and GW stopped with an error when
    screening or sparse input omitted a block at some q-points only, or the
    block between two atoms. These blocks now count as zero. RPA with the R-tau
    routing still needs all blocks.
  - Compressed-basis GW unfolding (`use_shrink_abfs = true`) matched q-points
    by Cartesian components modulo integers, which could overwrite distinct
    `Wc` blocks (and write out of bounds when compressed and full basis sizes
    differed, v0.7.0–v0.10.0) or select another star's projection on reduced
    grids (v0.9.0–v0.10.0). Unfolding now uses exact `Wc` keys, validates
    compressed block shapes collectively, and resolves equivalent `sinvS`
    projections in fractional coordinates with reciprocal-lattice gauge phases.
- Fixed a signed-integer overflow in the QSGW shifted-reference cut (`qsgw_cut_mode = 1`)
  when `qsgw_unoccupied_keep > INT_MAX - occupied` (present from v0.9.0 through v0.10.0).
  Using `occupied + std::min(n_bands - occupied, qsgw_unoccupied_keep)` avoids overflow and
  preserves the full Hamiltonian when the requested window covers all bands; on wrapping
  32-bit `int` builds, overflow replaced the entire Hamiltonian with the shifted DFT
  reference (for example, zeroing the 2.01986815 Ha initial residual on the 24-band
  `qsgw_aims_mole_H2O_libri` reference at `qsgw_unoccupied_keep = 2147483647`).

## [0.10.0] - 2026-12-28

### Breaking changes

- QSGW now iterates the Hartree potential to self-consistency at fixed
  XC in each outer update, even for `qsgw_max_iter = 1`. The new
  default writes `+300` checkpoints. Set `qsgw_hartree_inner = false` to
  retain the previous lagged update or restart from a `+200` checkpoint.
  Runs with `qsgw_update_hartree = false` are unaffected
  ([#142](https://github.com/AESM-Group/LibRPA/pull/142)).
- Changed the FHI-aims and ABACUS presets for `(bloch_phase, bloch_ratom)`
  from `(-1, 0)` to `(+1, 0)`. API callers that copied these presets should
  change the sign in `set_basis_convention` and leave the coefficients
  unchanged. The cRPA window builder now requires `(+1, 0)`
  ([#117](https://github.com/AESM-Group/LibRPA/pull/117)).
- Renamed `g0w0_headwing_velocity` to `option_velocity` for G0W0 and cRPA.
  Change `file` to `pyatb` (the default) for external velocity matrices.
  G0W0 still reads the optical data from `pyatb_librpa_df/`. Keep
  `native` for velocities computed from H(R), S(R) and r(R). Remove
  `use_pyatb` from input files
  ([#106](https://github.com/AESM-Group/LibRPA/pull/106)).
- Removed the driver preset `option_dielect_func = 6`. Use
  `option_dielect_func = 3` with `option_velocity = native` for G0W0 and
  cRPA, or with `qsgw_headwing_velocity = current_hr` for QSGW
  ([#106](https://github.com/AESM-Group/LibRPA/pull/106)).
- Removed `use_scalapack_ecrpa`, `use_scalapack_gw_wc` and
  `use_cholesky_gw_wc` from the driver and library options. Delete these
  keywords from input files. Replace `use_elpa_sqrt_coulomb` with
  `eigensolver_method` (`scalapack`, `ddla` or `elpa`)
  ([#107](https://github.com/AESM-Group/LibRPA/pull/107)).
- Changed the layout of `LibrpaOptions` and the corresponding Fortran type.
  Recompile C, C++ and Fortran clients
  ([#81](https://github.com/AESM-Group/LibRPA/pull/81),
  [#95](https://github.com/AESM-Group/LibRPA/pull/95),
  [#104](https://github.com/AESM-Group/LibRPA/pull/104),
  [#107](https://github.com/AESM-Group/LibRPA/pull/107)).
  QSGW clients should initialize the extended `LibrpaQsgwControls`
  with `librpa_init_qsgw_controls`
  ([#142](https://github.com/AESM-Group/LibRPA/pull/142)).
- Changed the real-space EXX and Sigma_c matrix files to a common indexed
  binary format. EXX writes one `ExxR_ispin_SS_s_BK_myid_NNNNN.bin` file
  per MPI rank and spin/spinor channel, preserving real or complex storage.
  `SigcRF_*.bin` replaces `SigcRF_*.dat` and includes the frequency in the
  header. External readers must use the block index and select files
  by the rank count and run identifier in the rank-zero file
  ([#65](https://github.com/AESM-Group/LibRPA/pull/65)).
- Raised the minimum CMake version to 3.18 and stopped shipping third-party
  sources. By default CMake downloads and verifies missing dependencies.
  For [offline builds](docs/user_guide/install.md#offline-installation),
  run `cmake -P cmake/LibRPADownloadThirdparty.cmake` on a connected
  machine and transfer the archives. The download and source preparation
  scripts still work with CMake 3.13
  ([#92](https://github.com/AESM-Group/LibRPA/pull/92)).
- Removed automatic loading of `cmake.inc` and the `LIBRPA_USE_CMAKE_INC`
  option. Use an initial cache file with `cmake -C` or pass `-D` arguments
  ([#94](https://github.com/AESM-Group/LibRPA/pull/94),
  [#85](https://github.com/AESM-Group/LibRPA/issues/85)).

### Added

- Added [conventional k-space RPA](docs/user_guide/conventional_rpa.md)
  for all parallel routings, including builds without LibRI. The band
  sum requires replicated scalar or collinear eigenvectors on the full
  k mesh, `use_symmetry_rpa = false` and `use_shrink_abfs = false`
  ([#81](https://github.com/AESM-Group/LibRPA/pull/81)).
- Added `chi0_method` and the `LibrpaMethod` enum. The default `auto`
  selects `conventional` on frequency-only grids such as `GL` and
  `space_time` on grids with time nodes. Both methods can use the same
  minimax frequencies. GW and cRPA still require the space-time method
  ([#81](https://github.com/AESM-Group/LibRPA/pull/81)).
- Added two options to export bare chi0 for `task = rpa` and
  `task = g0w0` without cRPA. Both are off by default.
  `output_chi0_rf` selects the grid frequency closest to zero and
  writes chi0 to `chi0_lowest/`. `output_chi0_static` writes the zero-frequency
  result to `chi0_static/` after a separate calculation with each
  minimax time node and weight multiplied by two. Each requested
  directory must be absent or empty. Both exports use the full
  auxiliary basis even with `use_shrink_abfs = true`. With full crystal
  symmetry reduction the output contains representative q points and
  rotation operators
  ([#104](https://github.com/AESM-Group/LibRPA/pull/104)).
- Added two methods for
  [analytic continuation](docs/user_guide/analytic_continuation.md)
  in GW, QSGW and cRPA. Set `anacon_method` to `aaa` for adaptive
  barycentric approximation or `ridge` for a regularized rational fit.
  Padé remains the default. The new `librpa_continue_crpa_with_options`
  accepts the same fit settings. The defaults are
  `anacon_aaa_tolerance = 1e-13`, `anacon_ridge_lambda = 1e-12` and
  `anacon_ridge_den_weight = 10`
  ([#95](https://github.com/AESM-Group/LibRPA/pull/95)).
- Enabled native G0W0 velocities on symmetry-reduced meshes and with
  k-point-parallel SCF eigenvectors. LibRPA expands the SCF states to
  the full mesh for the head and wings. G0W0 accepts either velocity
  source for `option_dielect_func` values 3, 4 and 53. The cRPA optical
  correction still requires option 3 and replicated eigenvectors
  ([#106](https://github.com/AESM-Group/LibRPA/pull/106)).
- Added `qsgw_hartree_max_iter` and `qsgw_hartree_tol_ev` to control the
  inner Hartree iterations. The defaults are 80 iterations and a maximum
  absolute potential residual of `1e-9` eV
  ([#142](https://github.com/AESM-Group/LibRPA/pull/142)).
- Added CPU-only LibDDLA support with `LIBRPA_USE_DDLA=ON`. CUDA and HIP
  builds enable LibDDLA automatically. The runtime option `linear_algorithm`
  selects `scalapack` or `ddla` independently of the Coulomb eigensolver.
  With `linear_algorithm = ddla`, the experimental `use_mixed_type_ddla`
  option enables mixed real and complex products in cRPA pair-density
  contractions
  ([#107](https://github.com/AESM-Group/LibRPA/pull/107)).
- Added `LIBRPA_THIRDPARTY_ARCHIVE_DIR` for a shared archive cache and
  `LIBRPA_THIRDPARTY_DOWNLOAD` to control downloads. CMake prepares
  sources in `thirdparty/src/` and preserves local edits with an
  `unpinned` warning
  ([#92](https://github.com/AESM-Group/LibRPA/pull/92)).
- Published the Theory section of the manual. Added a
  [silicon G0W0 tutorial](docs/tutorial/g0w0/matrix_output/index.md)
  on reading and transforming EXX and self-energy matrices, and examples
  of hybrid MPI/OpenMP runs with BLAS thread control
  ([#133](https://github.com/AESM-Group/LibRPA/pull/133),
  [#123](https://github.com/AESM-Group/LibRPA/pull/123),
  [#124](https://github.com/AESM-Group/LibRPA/pull/124)).

### Changed

- LibRPA now uses a built-in OpenMP FFT for spatial Fourier transforms
  on regular meshes, including those of the density matrix, Green's
  function, chi0, Coulomb interaction, Wc and self-energy. The time and
  frequency transforms retain their original quadrature
  ([#126](https://github.com/AESM-Group/LibRPA/pull/126)).
- Distributed Wc calculations over the SCF k-point groups when
  `use_kpara_scf_eigvec = true`. Each group computes all frequencies for
  its assigned q point. Gamma-only calculations use the full process grid
  ([#113](https://github.com/AESM-Group/LibRPA/pull/113)).
- Reduced memory use in scalar Gamma-only calculations by storing chi0
  and screening Wc in real double precision. This requires real orbitals
  and a real auxiliary basis, including after compression. LibRPA does
  not check the matrix elements or fall back to complex arithmetic.
  Multi-k meshes, spinors, symmetry restoration of chi0 and full head
  and wing corrections retain complex screening
  ([#112](https://github.com/AESM-Group/LibRPA/pull/112)).
- Reused Wc frequency blocks in the cosine transform. With auxiliary-basis
  compression, GW now expands Wc for each time point just before the
  self-energy contraction and reuses the buffers across time points
  ([#111](https://github.com/AESM-Group/LibRPA/pull/111),
  [#135](https://github.com/AESM-Group/LibRPA/pull/135)).
- EXX and GW now skip redistribution of real-space Coulomb blocks
  already replicated on all ranks and release the source blocks as
  they are converted to LibRI tensors
  ([#153](https://github.com/AESM-Group/LibRPA/pull/153)).
- LibRPA now selects the BLACS RPA energy calculation for `atompair` and
  `libri` routing in builds with LibRI. The `rtau` route and builds
  without LibRI use the conventional assembly. The DDLA backend uses
  block-pivoted LU for the RPA trace-log and reuses the factors for the
  wing contributions
  ([#107](https://github.com/AESM-Group/LibRPA/pull/107)).
- Unified the CPU, CUDA and HIP implementations of distributed matrix
  powers and eigensolvers. The default Coulomb eigensolver is ELPA if
  available and ScaLAPACK otherwise. On the CPU, unavailable backends
  fall back to ScaLAPACK. With `use_gpu_replace_scalapack = true`, DDLA
  handles dense operations and replaces ScaLAPACK as the fallback
  eigensolver
  ([#107](https://github.com/AESM-Group/LibRPA/pull/107)).
- Wc now uses the same solver on one or more MPI ranks. The ScaLAPACK
  backend uses local BLAS/LAPACK on one-rank grids. The solver first
  tries Cholesky factorization. For Gamma head corrections it retries
  with LU if the dielectric matrix is not positive definite
  ([#107](https://github.com/AESM-Group/LibRPA/pull/107)).
- GW now reports analytic continuation failures in the rank-local log
  and leaves the affected quasiparticle or spectral values as `NaN`.
  The standalone cRPA driver still uses all source frequencies regardless
  of the value of `n_params_anacon` for GW
  ([#95](https://github.com/AESM-Group/LibRPA/pull/95)).
- CMake now accepts parent targets, source trees (`LIBDDLA_SOURCE_DIR`,
  `GREENX_SOURCE_DIR`, `ELPA_SOURCE_DIR`) or installation prefixes
  (`LIBDDLA_PATH`, `GREENX_PATH`, `ELPA_PATH`). Invalid explicit include
  paths stop configuration. Supplying ELPA enables it automatically.
  Otherwise, `LIBRPA_USE_ELPA=ON` builds the managed release
  ([#92](https://github.com/AESM-Group/LibRPA/pull/92)).
- Updated LibRI to `589f6f8`, cereal to `d81e2f7`, LibDDLA to 0.0.7 and
  ELPA to 2026.02.002. LibRI now provides the GPU callbacks and portable
  allocator directly. Documented the procedure for
  [third-party patches and updates](docs/develop/thirdparty.md)
  ([#92](https://github.com/AESM-Group/LibRPA/pull/92),
  [#107](https://github.com/AESM-Group/LibRPA/pull/107),
  [#108](https://github.com/AESM-Group/LibRPA/pull/108),
  [#115](https://github.com/AESM-Group/LibRPA/pull/115)).
- Expanded regression coverage for symmetry-reduced collinear GW with
  two spin channels, FHI-aims inputs with auxiliary-basis compression,
  and binary matrices distributed over MPI ranks. Used well-conditioned
  matrices in the ScaLAPACK inversion test to avoid intermittent failures
  ([#109](https://github.com/AESM-Group/LibRPA/pull/109),
  [#96](https://github.com/AESM-Group/LibRPA/pull/96),
  [#65](https://github.com/AESM-Group/LibRPA/pull/65),
  [#100](https://github.com/AESM-Group/LibRPA/pull/100)).
- CI now checks pull request risk tiers, the Fortran stub and the
  documentation build. The new CI scheduler runs checks and builds in
  dependency order and reports their combined status in the `CI result`
  job. Added CUDA and HIP build and installation checks and removed the
  macOS build and test jobs
  ([#80](https://github.com/AESM-Group/LibRPA/pull/80),
  [#92](https://github.com/AESM-Group/LibRPA/pull/92),
  [#107](https://github.com/AESM-Group/LibRPA/pull/107),
  [#147](https://github.com/AESM-Group/LibRPA/pull/147)).
- Added contribution and review guidelines. Expanded the development
  guide to cover internal headers, MPI data ownership, cache invalidation,
  tests and numerical evidence
  ([#80](https://github.com/AESM-Group/LibRPA/pull/80),
  [#130](https://github.com/AESM-Group/LibRPA/pull/130),
  [#134](https://github.com/AESM-Group/LibRPA/pull/134)).

### Deprecated

- Deprecated `SigcRF_*.dat` checkpoints. Restart still reads them with
  a warning and infers the rank count from the filenames. Remove leftover
  `SigcRF_*.dat` files from runs with more ranks before restarting from
  a legacy checkpoint
  ([#65](https://github.com/AESM-Group/LibRPA/pull/65)).
- Deprecated `LIBRPA_USE_EXTERNAL_ELPA` and `LIBRPA_USE_BUNDLED_ELPA` in
  favor of `LIBRPA_USE_ELPA`. For source builds, replace the
  `LIBRPA_BUNDLED_ELPA_` prefix with `LIBRPA_ELPA_` for `KERNEL`, `OPENMP`,
  `CONFIGURE_ARGS` and `LIBS`. The manifest or source tree now determines
  the version. CMake ignores `LIBRPA_BUNDLED_ELPA_VERSION`
  ([#92](https://github.com/AESM-Group/LibRPA/pull/92)).
- Deprecated `EXTERNAL_ELPA_DIR` and `EXTERNAL_GREENX_DIR` in favor of
  `ELPA_PATH` and `GREENX_PATH`. CMake ignores `LIBRPA_USE_EXTERNAL_GREENX`
  and detects parent greenX targets automatically
  ([#92](https://github.com/AESM-Group/LibRPA/pull/92)).

### Fixed

- Corrected Bloch phases in k-star reconstruction. In v0.7.0 through
  v0.9.0, scalar time reversal could omit conjugation of the spatial
  phase, and equivalent k-point labels could give different results
  for nonzero `bloch_ratom`. In v0.9.0, the k-point/BLACS calculation
  could also conjugate the wrong rotation block when restoring densities
  and Green's functions. In a two-orbital test the fix changed an
  off-diagonal density matrix element at zero translation from -0.25
  to +0.25, in agreement with the full-grid result
  ([#117](https://github.com/AESM-Group/LibRPA/pull/117)).
- Corrected k-star weights in the analytic dielectric head and wings.
  In v0.7.0 through v0.9.0, symmetry-reduced collinear calculations
  with `replace_w_head = true` gave too much weight to large stars and
  too little to small ones when occupations already included the star
  multiplicity, as in ABACUS `band_out`. For rocksalt MgO on an
  8 × 8 × 8 mesh with `option_dielect_func = 3` and velocities read
  from file, the dielectric head at the first imaginary frequency
  changed from 3.8620 to 3.2477. The G0W0 gap changed from 7.16955
  to 7.22624 eV, compared with 7.22711 eV on the full grid
  ([#118](https://github.com/AESM-Group/LibRPA/pull/118),
  [#119](https://github.com/AESM-Group/LibRPA/issues/119)).
- Restored all q-star members in the real-space transform of Wc with
  `use_shrink_abfs = true`. In v0.7.0 through v0.9.0, when the input
  contained the full k mesh but the transform received only irreducible
  q points, the sum omitted the other star members. In an FHI-aims
  MgO calculation on an 8 × 8 × 8 mesh, the direct gap at Gamma
  decreased from 11.7 to 7.5 eV
  ([#96](https://github.com/AESM-Group/LibRPA/pull/96)).
- Removed the separate dense LAPACK Wc solver after correcting its
  matrix layouts. In v0.5.0 through v0.9.0, `use_scalapack_gw_wc = false`
  could trigger an assertion or give incorrect complex Wc matrices
  when assertions were disabled
  ([#93](https://github.com/AESM-Group/LibRPA/pull/93),
  [#66](https://github.com/AESM-Group/LibRPA/issues/66),
  [#107](https://github.com/AESM-Group/LibRPA/pull/107)).
- Corrected the sign of the imaginary-time Green's function so that
  `G(0-) = D`, where `D` is the density matrix. The response calculation
  used the opposite sign from v0.01 through v0.9.0. The two factors of
  G in chi0 change sign together. In GW the minus sign in
  `Sigma_c = -G Wc` compensates for the change in G. EXX uses the
  density matrix directly. This correction leaves EXX, RPA and GW
  results unchanged
  ([#131](https://github.com/AESM-Group/LibRPA/pull/131)).
- Fixed the GPU symmetry filters in LibRI EXX and GW contractions.
  In v0.7.0 through v0.9.0, some contractions could retain output
  atom pairs outside the requested irreducible sector
  ([#101](https://github.com/AESM-Group/LibRPA/pull/101),
  [#107](https://github.com/AESM-Group/LibRPA/pull/107)).
- Fixed a `map::at` failure in RPA energy calculations with
  `parallel_routing = rtau` and multiple q points on multiple MPI ranks
  ([#81](https://github.com/AESM-Group/LibRPA/pull/81)).
- The G0W0 driver now stops if a file-based head correction is requested
  and the dielectric file is missing. In v0.5.0 through v0.9.0 the driver
  could silently omit the correction even with `replace_w_head = true`
  ([#106](https://github.com/AESM-Group/LibRPA/pull/106)).
- Cleared cached native head and wing data when the lattice, atoms,
  k mesh or velocities change and when a QSGW task starts on the same
  handler
  ([#106](https://github.com/AESM-Group/LibRPA/pull/106),
  [#110](https://github.com/AESM-Group/LibRPA/pull/110)).
- Fixed stale EXX and G0W0 projections after a QSGW restart or update.
  In v0.9.0, API calls on the same handler could return projections
  for the previous mean field
  ([#142](https://github.com/AESM-Group/LibRPA/pull/142)).
- Fixed a crash in v0.3.0 through v0.9.0 when greenX rejected a minimax
  grid size, for example five points. LibRPA now returns the error before
  copying the grid or transform matrices
  ([#128](https://github.com/AESM-Group/LibRPA/pull/128)).
- Rejected duplicate or nonfinite GW time and frequency nodes before
  building the response
  ([#135](https://github.com/AESM-Group/LibRPA/pull/135)).
- Fixed Wc cleanup in spinor GW. The complex LibRI object now releases
  Wc after processing both time signs and all spinor channels
  ([#135](https://github.com/AESM-Group/LibRPA/pull/135)).
- Allowed rectangular BLACS process grids for GPU calculations of the
  Gamma head-only correction
  ([#120](https://github.com/AESM-Group/LibRPA/pull/120)).
- Handled MPI ranks with no local columns during matrix assembly and
  ranks with no local Wc elements during the cosine transform
  ([#105](https://github.com/AESM-Group/LibRPA/pull/105),
  [#65](https://github.com/AESM-Group/LibRPA/pull/65),
  [#111](https://github.com/AESM-Group/LibRPA/pull/111)).
- Corrected the real ScaLAPACK symmetric eigensolver argument lists
  and stopped RPA calculations when the Gamma LU factorization fails,
  including in Release builds
  ([#107](https://github.com/AESM-Group/LibRPA/pull/107)).
- Corrected the redistribution of row-major tiles in parallel Matrix
  Market output (v0.3.0 through v0.9.0) and ELSI CSC output (v0.5.0
  through v0.9.0). Initialized all fields in the CSC header
  ([#112](https://github.com/AESM-Group/LibRPA/pull/112)).
- Fixed Sigma_c restart on MPI subcommunicators. In v0.7.0 through
  v0.9.0 the reader assigned files by global rank and could miss blocks.
  For indexed checkpoints, the reader ignores leftover files from higher
  ranks and rejects missing files or files from a different run
  ([#65](https://github.com/AESM-Group/LibRPA/pull/65)).
- Coordinated MPI output so that rank-local messages no longer interrupt
  result tables. Propagated EXX Coulomb preparation errors to all ranks
  before proceeding to collective operations
  ([#79](https://github.com/AESM-Group/LibRPA/pull/79),
  [#126](https://github.com/AESM-Group/LibRPA/pull/126)).
- Fixed compilation with Intel C++ Compiler Classic, MPI linkage of
  the Fortran bindings and tests, and CPU builds of LibDDLA on macOS
  ([#84](https://github.com/AESM-Group/LibRPA/pull/84),
  [#107](https://github.com/AESM-Group/LibRPA/pull/107)).
- Matched the MKL threading layer to the C++ compiler and MKL BLACS to
  the MPI implementation. Passed the OpenMP runtime to ELPA builds and
  added checks for conflicting OpenMP runtimes
  ([#92](https://github.com/AESM-Group/LibRPA/pull/92),
  [#99](https://github.com/AESM-Group/LibRPA/pull/99)).
- Kept selected LibRI, LibComm and cereal headers ahead of `CPATH`.
  Excluded the top-level `.git` entry of user-supplied source trees from
  version checks and patched copies so that clones and submodules at
  the pinned revision are recognized
  ([#92](https://github.com/AESM-Group/LibRPA/pull/92),
  [#102](https://github.com/AESM-Group/LibRPA/pull/102)).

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

[Unreleased]: https://github.com/AESM-Group/LibRPA/compare/v0.10.0...HEAD
[0.10.0]: https://github.com/AESM-Group/LibRPA/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/AESM-Group/LibRPA/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/AESM-Group/LibRPA/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/AESM-Group/LibRPA/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/AESM-Group/LibRPA/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/AESM-Group/LibRPA/compare/v0.4.0-gw-benchmark...v0.5.0
[0.4.0-gw-benchmark]: https://github.com/AESM-Group/LibRPA/compare/v0.3.0...v0.4.0-gw-benchmark
[0.3.0]: https://github.com/AESM-Group/LibRPA/compare/v0.01...v0.3.0
[0.01]: https://github.com/AESM-Group/LibRPA/releases/tag/v0.01
