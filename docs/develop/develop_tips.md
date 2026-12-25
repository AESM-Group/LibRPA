# Development Tips

## Git collaborative workflow

The recommended workflow is:

1. Fork the repository.
2. Create a topic branch for your changes.
3. Rebase your branch on `master` when it is ready for review.
4. Resolve any conflicts locally.
5. Open a pull request and complete the template.
6. Address review comments. Resolve each review thread with a fix or a reason.
7. Merge with a squash merge.

### Pull requests

Use any style for individual commit messages as long as they clearly describe
the changes. We recommend the Conventional Commits format for pull request
titles because the title becomes the subject of the squash commit on `master`.

We strongly recommend one topic per pull request because a single `git revert`
undoes the entire pull request. You may include minor unrelated fixes if you
identify them clearly. Where practical, give each fix its own commit.

Keep a pull request small enough to read. If it adds more than 1000 lines of
production code, split it or give the reason in the description. Do not count
dependency snapshots, data, or generated files. Keep each test in the pull
request whose behavior it protects.

If the complete work adds more than 3000 lines, open a design issue first with
the Design issue template. The issue gives the physical definition, the inputs,
the file formats, the validation plan, and the planned pull requests.

The `Risk tier` workflow counts the added lines of production code and gives a
warning above these limits. It does not count `thirdparty/`, `regression_tests/`,
documentation, tests, and the generated Fortran stub module.

### Agent review

The author runs an agent review before requesting a human review, for example
with `/code-review high <pull request number>` in Claude Code. Agent reviews
are advisory and do not count as CI checks.

Record the status of each agent review in the pull request template as
`completed`, `failed`, or `not run`. A failed review with no findings does
not show that the change is correct. If the agent review did not complete,
the human reviewer examines the full change.

Limit automatic agent reviews to three rounds per pull request, including the
initial review. Human reviews do not count toward this limit. Reaching the
limit does not imply approval.

After the third round, the author and a maintainer examine the approach and
any unresolved findings. The maintainer may request another round, for
example if the implementation has changed substantially or a question about
numerical correctness remains open. Each additional round requires an
explicit request from a maintainer.

## Continuous integration

`scheduler.yml` runs on each pull request and each push to `master`.
For pull requests, it calls `risk-tier.yml` first. After Risk tier passes,
it calls `checks.yml` and determines whether the changed files need a build.
CI build jobs start only after Checks passes and the path filter selects a build.
Checks, Risk tier, and the build workflows are reusable and have no independent
event triggers.

| Workflow | What it does |
| :------- | :----------- |
| `scheduler.yml` | Controls event triggers, concurrency, path filtering, and job dependencies |
| `checks.yml` | Checks the runtime option definitions, the Fortran stub module, and the Python scripts |
| `risk-tier.yml` | Gives the minimum risk tier and checks the PR description. See "Risk tiers" |
| `ci-oneapi.yml` | Builds LibRPA with oneAPI and runs the unit tests and the regression tests |
| `ci-gpu.yml` | Builds and installs CPU+CUDA and CPU+HIP in toolkit containers; compiles tests and links an installed consumer without GPU execution |
| `deploy-ghpages-doc.yml` | Builds the documentation independently |

If Risk tier fails, Checks and CI build jobs are skipped. If Checks fails,
CI build jobs are skipped. A push to `master` skips Risk tier because it has no
PR description. Editing a PR description
runs the checks again and can start the build after the tier is corrected.
For a description edit, Build selection reuses a successful run only when
oneAPI and both GPU build/install jobs passed for the same PR head and
merge commit. A changed base therefore needs a new build.
Skipped, failed, and cancelled jobs do not count as successful builds. If the
Actions API cannot verify an earlier success, the build runs again.

The GPU checks use the NVIDIA HPC SDK CUDA 12.6 and ROCm 5.7 containers,
with explicit `sm_70` and `gfx90a` compilation targets so configuration does
not need a visible GPU. Both enable LibRI GPU contractions, managed LibDDLA,
the driver, C++ tests and Fortran bindings. They build shared libraries,
install them, link a consumer against installed headers/libraries, and check
installed dynamic dependencies. They do not run CTest, the driver, or the
consumer. Numerical GPU validation still requires a GPU-equipped environment.

CI build jobs are skipped when a change has only these files:

- Files in `docs/` and `.md` files.
- The scripts in `utilities/` used only for CI checks and scheduling:
  `check_*.py`, `test_*.py`, and `convert_fortran_module_to_stub.py`.

`utilities/check_ci_changes.py` defines these exclusions. It compares a PR head
with its merge base, or the commits before and after a push. If an excluded
script becomes part of a build test, update these rules.

Checks, Risk tier, and dependent build jobs share one workflow run.
The `CI result` job ends each run. It fails if a job fails, and it accepts a
skipped build only when the changes need none. Branch rules require only
`CI result`, because a skipped build reports no check under its own name.

When you push a new commit to a pull request, the runs for the earlier commit
stop. On `master`, a run that started does not stop, and a new run waits in a
queue until it ends. If more commits arrive during this time, only the latest
one stays in the queue.

## Risk tiers

The change sets the tier, not the author. A reviewer or an agent can raise the
tier, but cannot lower it.

| Tier | Change | Review |
| :--- | :----- | :----- |
| L | Documentation, or new tests that add no files to `regression_tests/refs/`, with no H condition | The author can merge after CI passes |
| M | Other changes with no H condition | One reviewer other than the author examines the intent, the evidence, and the agent findings |
| H | At least one H condition | One area owner other than the author examines the change and its numerical evidence |

`.github/CODEOWNERS` gives the area owners. GitHub requests a review from the
owners of the changed files.

The H conditions are in two groups. The paths and the lines of the diff show
the conditions in the first group:

- A change to an existing file in `regression_tests/refs/`.
- A removed or changed line in `regression_tests/testsuite.xml`.
- A change to a comparator in `regression_tests/backend/comparisons/`.
- A change to a script in `regression_tests/verification/`.
- A removed or changed line in `include/` or `binding/fortran/`.
- A change to `.github/`, `thirdparty/`, or `src/mpi/`.
- A change to `REVIEW.md`, `CLAUDE.md`, `AGENTS.md`, or `CONTRIBUTING.md`.
- An added, removed, or changed `install(` command in a CMake file.

A person or an agent must examine the change for the conditions in the second
group:

- A change to an installed file outside `include/`, such as a CMake package
  file.
- A change to an input, output, or restart file format.
- A change to a default value.
- A change to a convention: basis, matrix order, transpose or conjugate,
  normalization, units, k or q mapping, or parallel data ownership.
- A change to the value of an existing computed result, such as an energy, a
  self-energy, a screened interaction, or a density. A new quantity that does
  not change the existing results does not meet this condition.

If a change alters an existing computed result, the description gives the
equation that the code implements: an equation in a paper, or a derivation in
`docs/theory/`. If no paper gives the derivation, write it in `docs/theory/`.
The reviewer compares the code with this equation, not with the old code.

`utilities/check_risk_tier.py` checks the first group and reports the
minimum tier for committed changes. If you change the first group, update
the script and this list together. Before opening a pull request, run
the script with the target branch as `--base`.

```bash
python utilities/check_risk_tier.py --base upstream/master
```

The `Risk tier` workflow runs the script on each pull request and writes the
result to the job summary. The workflow fails if the description has no tier, or
gives a tier lower than the minimum tier. Correct the `Tier:` line, and the
workflow runs again. Do not merge a pull request while this check fails.

The reviewer examines the change for the second group. If the change meets a
condition in this group, the author changes the tier to H.

A maintainer can merge an M pull request without a reviewer if all these
conditions are true:

- No reviewer responded in 24 hours.
- The pull request has no more than 300 changed lines of production code.
- The pull request has no unresolved finding that requires a change before
  merging.

A reviewer then examines the merged change in the next 7 days.

## Testing and validation

### Numerical evidence

Give evidence that supports the claim. Each type of evidence has limits.

| Evidence | It supports | It does not support |
| :------- | :---------- | :------------------ |
| Build and link | The interfaces build in the tested configuration | Correct results |
| Small model or analytic comparison | A specific formula, convention, limit, or branch | All production paths |
| Driver or API regression | Behavior on the tested path and inputs | Material convergence or general accuracy |
| Comparison of MPI layouts, symmetry paths, or restarts | Agreement between the compared paths | The absence of an error that the paths share |
| Material benchmark or convergence study | A result for the tested systems and accuracy | Systems that were not tested |

The standard depends on the type of change:

- A refactor keeps the behavior, so existing references do not change. If it
  changes the order of operations, give the floating-point difference that it
  allows.
- A method change needs independent evidence. Agreement with the old results
  does not show that the new method is correct.

When using a model to demonstrate a numerical error, check that the
calculation can produce the inputs to the model. For example, consider the
momentum transfer $q=k-k'$ in a GW calculation. Along one reciprocal
lattice direction, let a uniform mesh have $N$ points and a shift $s$
in units of the mesh spacing. The points with indices $n$ and $n'$ have
fractional coordinates $k=(n+s)/N$ and $k'=(n'+s)/N$. The common shift
cancels, so $q=(n-n')/N$ modulo one.

The shifted mesh with points $1/4$ and $3/4$ therefore gives a Γ-centered
transfer mesh with points $0$ and $1/2$. A test that supplies $1/4$ and
$3/4$ directly as transfers can check a Fourier transform at those points.
To establish a phase error in the GW calculation, show how the error
arises for the transfers that the calculation actually uses.

### Regression tests and verification scripts

Choose the test according to where the expected result comes from.

- For a **regression test**, store reference outputs in
  `regression_tests/refs/<case>/`. Register the case in
  `regression_tests/testsuite.xml`, specify the quantities to check and
  select a comparator from `regression_tests/backend/comparisons/` or add one.
- For a **verification script**, compare results produced in the same job.
  For example, compare two MPI layouts, a continuous run with a restarted
  run, or a quantity with a value derived independently from other output.
  Put the script in `regression_tests/verification/`. It keeps no reference
  outputs. Its tolerances determine whether the check passes, so changing
  the script is an [H condition](#risk-tiers).

Both use inputs in `regression_tests/testcases/<case>/`. Check which cases
and scripts share an input before changing it. Use the smallest case that
still exercises the condition. For example, if a bug requires a rank with
an empty local block, verify that the matrix size and MPI layout actually
produce one.

Generate reference outputs from actual runs. Record the generating commit
in the case's `refhash` label in `testsuite.xml`. If you extract or convert
values, document the input files, commands and units in the case's `README.md`
so another developer can reproduce them. Never edit numerical values by hand.
Keep existing references when the results agree within tolerance. Give the
physical reason for each reference change. See `regression_tests/README.md`
for the procedure.

### Running tests

Run the checks that need no build from the repository root.

```bash
python utilities/check_librpa_options.py
python -m unittest discover -s utilities -p 'test_*.py'
python -m unittest discover -s regression_tests/backend/comparisons -p 'test_cmp_*.py'
PYTHONPATH="$PWD/regression_tests:$PWD" python -m unittest discover -s regression_tests/backend -p 'test_*.py'
```

CMake prepares the dependencies during configuration. For an offline build,
[download the archives in advance](../user_guide/install.md#offline-installation).
After [building with tests enabled](../user_guide/install.md#run-tests),
run `ctest --test-dir build --output-on-failure` for the unit tests.
Add `-R '^test_meanfield_mpi$'` to select the four-rank mean-field test.

For driver regressions, run the following commands in `regression_tests/`.
The first command lists the cases selected for a LibRI build on four ranks.
The second runs them and compares the outputs with the stored references.

```bash
./run_regression.py list --use-libri -n 4
./run_regression.py full ../build/chi0_main.exe --use-libri -n 4 -d workspace_np4 -o np4.log
```

Choose a fresh workspace and log file for each run. The `-f` option reuses
a workspace and can overwrite previous results. Omit `--use-libri` for a
build without LibRI. To select a single case, append
`--only g0w0_aims_Si_sym_libri` to both commands. Build and runtime filters
still apply. Check the names and number of cases that ran, since the runner
can return success even when it selected no tests.

## Numerical errors

A revert does not correct results that users already calculated. If a fix
corrects a wrong number, record these items in the `Fixed` section of
`CHANGELOG.md`:

- The affected versions.
- The input conditions that cause the error.
- The size of the error, if it is known.

## Fortran binding

After changing `binding/fortran/librpa_f03.f90`, regenerate the stub from
the main module. Run the following command from the repository root.

```bash
(cd binding/fortran && ../../utilities/convert_fortran_module_to_stub.py librpa_f03.f90 librpa_f03_stubs.f90)
```

The Fortran binding is off by default. This example enables it in a separate
build directory and runs the binding tests with LibRI.

```bash
cmake -B build_fortran -DLIBRPA_ENABLE_FORTRAN_BIND=ON -DLIBRPA_ENABLE_TEST=ON -DLIBRPA_USE_LIBRI=ON
cmake --build build_fortran -j 8
ctest --test-dir build_fortran -R '^test_f03_binding' --output-on-failure
```

## Code style

LibRPA does not enforce a strict project-wide code style. However, the repository
does provide a `.clang-format` file for formatting C and C++ code with
`clang-format`.

The goal is to avoid spending review time on personal formatting preferences,
such as whether an opening brace should be placed on a new line. The
`.clang-format` settings naturally encode some preferences, but the main purpose
is to make formatting mechanical and consistent.

Use `clang-format` for new C and C++ code. Avoid reformatting old code unless you
are making substantial changes in the same area, or unless the commit is
explicitly dedicated to formatting cleanup. This keeps functional diffs focused
and easier to review. Modern editors with language-server support should be able
to pick up the repository formatting rules automatically.

For naming, follow these general conventions:

- Use `UpperCamelCase` for classes and structs.
- Use `snake_case` for variables, object instances, functions, and namespaces.
- Use `SCREAMING_SNAKE_CASE` for constants.

## Profiling

When profiling the driver, set `output_level = critical` to reduce output
overhead while keeping essential results and the timing report visible.

## Source code structure of LibRPA

```
.
|-- binding
|   `-- fortran       : Fortran bindings and binding tests
|-- cmake             : CMake find modules and build helper scripts
|-- docs              : Sphinx/MyST user and developer documentation
|-- driver            : Command-line driver, input parsing, and data readers
|   |-- reader        : Shared input readers and the experimental LibBSE file interface
|   `-- tasks         : Driver task implementations
|-- examples
|   `-- build         : Example build scripts for common platforms
|-- include           : Public C and C++ API headers
|-- regression_tests  : Regression suite definitions, test cases, and references
|-- src               : Source code for the library target
|   |-- api           : Public API implementation and handler/dataset glue
|   |-- core          : Physics objects and algorithms: basis, RPA, EXX, GW, symmetry
|   |   `-- qsgw      : Fixed-basis QSGW task, checkpoints and numerical operations
|   |-- elpa          : ELPA eigensolver integration
|   |-- gpu           : Optional CUDA/HIP device and linear-algebra adapters
|   |-- interface     : Thin interfaces to external codes, e.g. BLAS, LAPACK, and ScaLAPACK 
|   |-- io            : Filesystem, ELSI/GW I/O, and stream-printing helpers
|   |-- math          : Utilities of matrix, vector, interpolation, fitting, etc.
|   |-- mpi           : MPI, BLACS, and k-point/process-grid helpers
|   |-- utils         : Constants, errors, profiling, memory, and configured build information
|   `-- test          : C++ unit and MPI tests for library components
|-- thirdparty        : Dependency manifest, patches, and managed source cache
`-- utilities         : Standalone conversion, consistency-check, and maintenance tools
```

The public API path is `include/librpa*.h(pp)`, implemented under `src/api`.
The driver path is `driver/main.cpp` with tasks implemented under `driver/tasks`
and input preparation in `driver/read_data.cpp`. Shared input readers live in
`driver/reader` and receive their handler, options, and parsing state explicitly.
The `librpa_file_reader` target contains only these readers and links to `rpa_lib`;
it is available with `LIBRPA_ENABLE_DRIVER=OFF`. It is always a static library
with position-independent code and is not installed. The driver may use its private
headers, and a file reader API is exposed through `include/file_reader.hpp`.

`include/file_reader.hpp` is an experimental interface for LibBSE built from a
LibRPA source tree. It returns `librpa_int::Dataset` and includes headers under
`src/`, so it is an exception to the rules on public headers and on including
`src/core` below. It is not installed and is not part of the stable public API.
Do not add new users of it; new external programs should use the public API.

## A few C++ guidelines

General coding guidelines:

- Avoid forward declarations for concrete classes and structs; include the
  header that provides the necessary definition.
- Prefer RAII, standard containers, references, and `const` correctness; make
  ownership and mutation explicit.
- Treat MPI layout, rank ownership, and collectives as part of the program
  behavior; check both serial and representative multi-rank cases when they may
  be affected.
- Use clear, explicit control flow for indexing, basis mappings, matrix layouts,
  and symmetry logic. Add a short comment when the physical or parallel
  assumption is not obvious from the code.

Below are a few specific guidelines for LibRPA:

- Library components (non-test code under `src/`) should remain host-agnostic:
  they must not assume that input data follows the convention of any particular
  host program. The host should communicate its conventions through the public
  API, for example via `set_basis_convention`; LibRPA internals should use only the
  parsed convention values when interpreting input data. The standalone driver follows
  the same rule by reading conventions from input files and passing them through
  the API. For user convenience, input files may still provide producer presets,
  such as a program name, as shorthand for a known set of conventions.
- When adding code in `src/core`, consider whether reusable pieces belong in
  utility components such as `src/math`, `src/mpi`, `src/io`, or `src/utils`;
  implement those pieces in the appropriate place and assemble the core
  algorithm under `src/core`.
- Source files outside `src/core` should not include headers from `src/core`.
  - Unit tests in `src/test` may include these headers.
  - In `src/api`, only the C API implementation, the code that manages
    `Dataset` instances, and their internal helpers may include these headers.
- Implement public behavior in the C API first. The C++ API
  (`src/api/librpa.cpp`) and Fortran bindings (`binding/fortran`) should wrap
  that C layer.
- Keep the C++ linear-algebra wrappers `la_connector.h/.cpp`,
  `lapack_connector.h` and `scalapack_connector.h` together in `src/math`.
  They may use LibRPA matrix, MPI-grid and utility types. Keep raw external
  declarations under `src/interface`, grouped by backend: `blas_lapack`,
  `scalapack`, `ddla`, `elpa`, `mpi`, and `greenx`; these declarations must
  not depend on LibRPA internal types. Keep application and input-option
  policy outside the wrappers.
- In principle, do not read input files in library code (`src/`). Restart
  check-point files generated by the library itself are the only exception.
- Use `src/io/stl_io_helper.h` when printing STL containers.
- Driver code (`driver/`) should not directly modify internal objects owned by
  a `LibrpaHandler`. Input parsing and output retrieval should go through
  public APIs. The only exception is an early task prototype; in that case,
  helper functions that mutate internal objects should remain `static` in the
  prototype task source, `driver/tasks/{proto}.cpp`.

## MPI data ownership

For a calculation using `KPointBlacsParallelContext`, first identify the
group that owns a k-point. Then use the matrix descriptor to find the
elements owned by each rank in that group. The context is defined in
`src/mpi/kpoint_blacs_parallel_context.h`.

1. `kpoint_owner(ik)` gives the index of the group assigned k-point `ik`.
   Compare it with `kpoint_group_id()` or call `owns_kpoint(ik)`. All ranks
   in a group see the same list of k-points in `kpoints_local()`.
2. `comm_blacs_h` connects the ranks within a k-point group. They share
   a BLACS grid. `comm_kpoint_h` connects ranks with the same `blacs_rank()`
   across groups. For example, with `CONTIGUOUS_BLACS` and two groups of two
   ranks, global rank 0 shares `comm_blacs_h` with rank 1 and
   `comm_kpoint_h` with rank 2.
3. Use the matrix's `ArrayDesc` in `src/mpi/base_blacs.h`. For a new matrix,
   `create_array_desc()` constructs the descriptor on the group's grid.
   `m_loc()` and `n_loc()` give the local dimensions. A global element
   `(i, j)` belongs to this rank if both `indx_g2l_r(i)` and `indx_g2l_c(j)`
   return nonnegative local indices.

### An empty local block

In `src/test/test_meanfield_mpi.cpp`, the test
`test_dmat_kblacs_reduced_kstar_matches_symmetry_restore` assigns one
k-point to a single group of four ranks. The wavefunction matrix has one
row and one column. All four ranks own the k-point, but only one owns
the matrix element. The test keeps a copy of the source wavefunction on
every rank, so the presence of a buffer cannot establish ownership.

To count the empty blocks, each rank contributes 1 if either local
dimension is zero and 0 otherwise. All four ranks call `MPI_Allreduce`
with `MPI_SUM` on `mpi_comm_global_h.comm`. With four ranks, the result
`empty_local_wfc_ranks` is 3. A rank with an empty local block must skip
the element access but still join the reduction. Returning early would
leave the other ranks waiting.

The same rule applies to collective output. `lib_printf_coll` gathers
messages and calls a barrier on the global communicator. Every rank must
reach the call, even if it has no text to print. For a different
communicator, use `printf_comm_root` for shared text and `printf_comm_coll`
for per-rank text.

## Common development tasks

### Adding new runtime options

1. For a driver-only option, add the field to `DriverParams` in
   `driver/driver.h` and set its default in `driver/driver.cpp`.
   For a library option, add it to `LibrpaOptions` in `include/librpa_options.h`
   and set its default in `librpa_init_options()` in `src/api/options.cpp`.
   The C++ class `librpa::Options` inherits the C fields.
2. For a library option, match the C field order and types in
   `LibrpaOptions_c` in `binding/fortran/librpa_f03.f90`. Update the
   high-level `LibrpaOptions` type and both directions of `sync_opts()`,
   then [regenerate the stub and test the binding](#fortran-binding).
3. For a keyword in `librpa.in`, add parsing and validation in
   `driver/inputfile.cpp` and update the option listing in `driver/driver.cpp`.
   Check that the calculation uses the supplied value and that omitting
   the keyword gives the documented default.
4. Document the field in its header. Register `driver.name` or `api.name`
   in the appropriate block of `docs/user_guide/runtime_parameters.yml`.
   Run `python utilities/check_librpa_options.py` from the repository root
   to check the C and Fortran definitions and wrapper. Run
   `make -B -C docs runtime_parameters` and check the generated entry in
   `docs/user_guide/runtime_parameters.md`.

#### Names, types and documentation

- Prefer `output_` or `use_` for a `LibrpaSwitch` option. Use another verb
  when it is more precise, as in `read_sigc_mat_rf`.
- For an option with a few possible values, use an `int` with the prefix
  `option_` or define an `enum` in `include/librpa_enums.h`. Register a new
  enum among the integer types in `parse_c_field_kind` in
  `utilities/check_librpa_options.py`.
- Keep option names short, preferably at most 25 characters.
- The Doxygen comments in `driver/driver.h` and `include/librpa_options.h`
  supply the explanation, default value, status, version information and
  any deprecation notice for the generated documentation.

### Extending the public API

1. Declare the C function in the appropriate `include/librpa_*.h` header
   and implement it under `src/api/`. Document units, dimensions, storage
   order, ownership and collective calls where applicable. Register new
   sources in `src/CMakeLists.txt` and new public headers in `include/librpa.h`
   and the top-level CMake install list.
2. Wrap the C function in `include/librpa.hpp` and `src/api/librpa.cpp`.
   For the [Fortran binding](#fortran-binding), update the `bind(c)`
   interface and high-level procedure. For an example across all three
   languages, follow `librpa_get_exx_pot_kgrid`. Update the
   [API guide](../user_guide/api_usage.md) where applicable.
3. Exercise each affected interface with the same input. Check the returned
   values against an independent result. For a matrix, choose data that
   distinguish a transpose or conjugation error.

### Adding a driver task

1. Add a `task_t` value and declare the task function in `driver/task.h`.
   In `driver/task.cpp`, register the lowercase keyword in `map_lowstr_task`,
   the description in `map_task_lowstr` and the function in `map_task_func_impl`.
2. Check which inputs `driver/main.cpp` reads before it calls the task.
   Implement the task under `driver/tasks/` using the public API. Add the
   source to `driver/CMakeLists.txt`.
3. Document the task and its required inputs in the
   [driver guide](../user_guide/driver_usage.md). Run a small case through
   `librpa.in` and [test the computed result](#regression-tests-and-verification-scripts).

### Adding a dependency

1. Identify the targets and build configurations that need the dependency.
   Check its license and document the selection options and prerequisites.
2. For a CMake-managed source, declare the component in
   `thirdparty/manifest.cmake`. Follow the [component update procedure](thirdparty.md#updating-a-component)
   for hashes, patches, license records and source preparation.
3. Link the dependency to the targets that use it. Test the affected build
   and numerical paths. For an optional dependency, also build without it.
   If a [parent project](thirdparty.md#parent-project-integration) can supply
   the target, test that configuration too.
