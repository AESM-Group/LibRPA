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

On a pull request, CI checks the [risk tier](#risk-tiers) before running
the other checks. If the tier is missing or too low, correct the pull
request description. CI runs again when you edit it.

Wait for `CI result` to pass before merging. Documentation-only changes
can skip the library builds. See [Continuous integration](ci.md) for
the build selection rules and the tests each job runs.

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

- A refactor preserves behavior. Keep the existing reference values and
  quantify any differences due to the order of floating-point operations.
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

Keep the existing reference values when the results agree within tolerance.
Explain each reference update. If numerical values change, give the physical
reason. If only the file format or layout changes, show that the decoded
values are unchanged. See the [reference update guidelines](https://github.com/AESM-Group/LibRPA/blob/master/regression_tests/README.md#reference-update-guidelines)
for the procedure.

### Running tests

Run the checks that need no build from the repository root.

```bash
python utilities/check_librpa_options.py
python -m unittest discover -s utilities -p 'test_*.py'
python -m unittest discover -s regression_tests/backend/comparisons -p 'test_cmp_*.py'
PYTHONPATH="$PWD/regression_tests:$PWD" python -m unittest discover -s regression_tests/backend -p 'test_*.py'
```

See the [installation guide](../user_guide/install.md#run-tests) for unit
tests and the [regression test guide](https://github.com/AESM-Group/LibRPA/blob/master/regression_tests/README.md#run-automatic-regression-test-and-analysis)
for driver regressions.

### Profiling

When profiling the driver, set `output_level = critical` to reduce output
overhead while keeping essential results and the timing report visible.

## Reporting numerical errors

A revert does not correct results that users already calculated. If a fix
corrects a wrong number, record these items in the `Fixed` section of
`CHANGELOG.md`:

- The affected versions.
- The input conditions that cause the error.
- The size of the error, if it is known.

## Source code structure

| Path | Responsibility |
| :--- | :------------- |
| `include/` | Public C and C++ interfaces |
| `binding/fortran/` | Fortran wrappers and binding tests |
| `src/api/` | API implementation and dataset management |
| `src/core/` | Physical models and numerical algorithms |
| `src/math/`, `src/mpi/` | Numerical and parallel infrastructure |
| `src/interface/` | Interfaces to external libraries |
| `src/io/`, `src/utils/` | I/O and shared utilities |
| `driver/` | Input preparation, readers and standalone tasks |
| `src/test/`, `driver/test/` | Unit and MPI tests |
| `regression_tests/` | Driver regressions and verification scripts |

### Library and driver

Keep library code under `src/` independent of the driver and of any
particular host program. The host specifies its conventions through the
public API, for example with `set_basis_convention`. The driver reads
these conventions from input files and passes them through the same API.
An input file may use a producer name as shorthand for a set of conventions.

Implement algorithms in `src/core/` and put reusable operations in
`src/math/`, `src/mpi/`, `src/io/` or `src/utils/` as appropriate.
Keep headers from `src/core/` internal to that directory. Unit tests
in `src/test/` may include them. In `src/api/`, only the C API implementation,
code that manages `Dataset` instances and their internal helpers may
include them.

The driver starts in `driver/main.cpp`, prepares inputs in `driver/read_data.cpp`
and runs tasks in `driver/tasks/`. Keep input file parsing in the driver,
except for restart files written by the library itself. Use the public
API to supply input and retrieve results. Only an early task prototype
may modify objects owned by a `LibrpaHandler` directly. Keep such helpers
`static` in the prototype's source file under `driver/tasks/`.

Shared readers in `driver/reader/` receive their handler, options and
parsing state explicitly. The `librpa_file_reader` target links to `rpa_lib`
and builds as a static library with position-independent code even with
`LIBRPA_ENABLE_DRIVER=OFF`. The driver may use its private headers.
LibRPA does not install `librpa_file_reader`.

### Public interfaces

Declare public functions in `include/librpa_*.h` and implement them in
the C API under `src/api/`. The C++ API (`include/librpa.hpp` and
`src/api/librpa.cpp`) and the Fortran bindings wrap the C API.

`include/file_reader.hpp` exposes an experimental interface for LibBSE
built from a LibRPA source tree. Its `read_dataset_from_files()` function
returns a shared pointer to `librpa_int::Dataset`. The header includes
`src/core/coulmat.h` as an exception to the rule above.
It is outside the stable public API and is not installed. Use the public
API for new external programs.

### External library interfaces

Keep raw declarations under `src/interface/`, grouped by backend and
independent of LibRPA types. The C++ linear algebra wrappers
(`la_connector.h`, `la_connector.cpp`, `lapack_connector.h` and
`scalapack_connector.h`) belong in `src/math/` and may use LibRPA matrix,
MPI grid and utility types. Keep application logic and input options
outside the wrappers.

## Coding guidelines

### Formatting and naming

Use the repository's `.clang-format` for new C and C++ code. Avoid
reformatting existing code unless you substantially modify the same
area or dedicate a separate commit to formatting.

- Use `UpperCamelCase` for classes and structs.
- Use `snake_case` for variables, object instances, functions, and namespaces.
- Use `SCREAMING_SNAKE_CASE` for constants.

### C++ conventions

- Include the header that defines a concrete class or struct instead of
  forward-declaring it.
- Prefer RAII, standard containers, references and `const` correctness.
  Make ownership and mutation explicit.
- Use clear, explicit control flow for indexing, basis mappings, matrix layouts,
  and symmetry logic. Add a short comment when the physical or parallel
  assumption is not obvious from the code.
- Use `src/io/stl_io_helper.h` when printing STL containers.

## MPI data ownership and collective operations

Data ownership determines which ranks may access a matrix element.
Communicator membership determines which ranks must join a collective.
When changing either, compare results on one rank and on a representative
multi-rank layout where both are supported.

### K-point and matrix ownership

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

### Errors on individual ranks

If one rank throws an exception while preparing data for a collective,
the other ranks may enter the collective and wait indefinitely.

For example, `gather_symmetry_ibz_blocks_collective()` in
`src/core/coulmat.cpp` uses `collective_all_stage()` to pack the local
Coulomb matrix blocks before summing them across ranks. If packing fails
on any rank, all ranks throw an exception before entering the matrix sum.

Every rank in the communicator must call `collective_all_stage()`.
The helper propagates exceptions only after the local operation finishes
or throws. Any collectives inside that operation must still be reached
by all participating ranks in the same order.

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
   then [regenerate the stub and test the binding](#updating-the-fortran-binding).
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
   For the [Fortran binding](#updating-the-fortran-binding), update the `bind(c)`
   interface and high-level procedure. For an example across all three
   languages, follow `librpa_get_exx_pot_kgrid`. Update the
   [API guide](../user_guide/api_usage.md) where applicable.
3. Exercise each affected interface with the same input. Check the returned
   values against an independent result. For a matrix, choose data that
   distinguish a transpose or conjugation error.

### Updating the Fortran binding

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

### Adding cached data

1. Identify the inputs on which the cached data depend and the operations
   that can change them.
2. When an input changes, invalidate the cached data and any results derived
   from them. For compute objects owned by a `Dataset`, see
   `Dataset::invalidate_compute_objects()` in `src/api/dataset.cpp`.
3. Test the invalidation by first computing a result to populate the cache.
   Change an input that affects the result and repeat the calculation on the
   same handler. Compare the result with that from a fresh handler initialized
   with the updated inputs.

### Adding a dependency

Explain why the existing LibRPA utilities and dependencies are
insufficient. If performance motivates the new dependency, compare it
with the existing implementation on representative workloads at the
same numerical accuracy.

1. Identify the targets and build configurations that need the dependency.
   Check its license and document the selection options and prerequisites.
2. For a CMake-managed source, declare the component in
   `thirdparty/manifest.cmake`. Follow the [component update procedure](thirdparty.md#updating-a-component)
   for hashes, patches, license records and source preparation.
3. Link the dependency to the targets that use it. Test the affected build
   and numerical paths. For an optional dependency, also build without it.
   If a [parent project](thirdparty.md#parent-project-integration) can supply
   the target, test that configuration too.

### Updating the documentation

When changing documented behavior, update the corresponding documentation
in the same pull request. Check whether existing examples and instructions
still apply.

Choose the file according to the purpose of the material and its intended
readers. Extend an existing section when it already covers the topic. When
adding a section, read the surrounding headings and choose a position and
heading level that preserve the logical flow of the document.

For changes to the manual, build the documentation and check the affected
pages, including equations, cross-references and navigation.
