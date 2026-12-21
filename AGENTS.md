# LibRPA

LibRPA is a C++ library for many-body perturbation theory with numerical atomic
orbitals. It has C and Fortran interfaces and a standalone driver. The most
serious failure is a plausible but incorrect result.

## Making changes

- Preserve local edits, build directories and calculation results. Report
  problems outside the scope of the task separately.
- Leave changes unstaged unless asked to stage or commit them. Stage only the
  files or hunks relevant to the task.
- Keep [library code](docs/develop/develop_tips.md#a-few-c-guidelines)
  independent of the driver and host-specific conventions.
- Follow the checklist for [runtime options](docs/develop/develop_tips.md#adding-new-runtime-options),
  [public APIs and wrappers](docs/develop/develop_tips.md#extending-the-public-api),
  [driver tasks](docs/develop/develop_tips.md#adding-a-driver-task) or
  [dependencies](docs/develop/develop_tips.md#adding-a-dependency).
- After changing `binding/fortran/librpa_f03.f90`,
  [regenerate the stub and test the binding](docs/develop/develop_tips.md#fortran-binding).

## MPI

- Check [which ranks own the data](docs/develop/develop_tips.md#mpi-data-ownership).
  Every rank in a communicator must join its collectives, even with no local data.
- Use `lib_printf_root` for shared output and `lib_printf_coll` for per-rank
  output. Interleaved output can break the tables parsed by regression tests.
- For MPI changes, compare results on one and several ranks where both
  layouts are supported.

## Build and test

Run these commands from the repository root, using a fresh build directory
if `build` already contains another configuration.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Debug -DLIBRPA_USE_LIBRI=ON -DLIBRPA_ENABLE_TEST=ON
cmake --build build -j 8
ctest --test-dir build --output-on-failure
```

- See [Running tests](docs/develop/develop_tips.md#running-tests) for checks
  that need no build and for driver regressions. Use a fresh regression
  workspace by default. Confirm which cases ran.
- Give the command and its output when reporting that a check passed.

## Numerical evidence

- Give each bug fix a test that fails without it. Choose a
  [regression test or verification script](docs/develop/develop_tips.md#regression-tests-and-verification-scripts)
  according to where the expected result comes from.
- For refactors, keep existing references and quantify any differences from
  reordering floating-point operations. For method changes, give
  [independent evidence](docs/develop/develop_tips.md#numerical-evidence).
- Generate references from actual runs. Never edit numerical values by hand.
  Give the physical reason for each reference change.
- Never change references, tolerances, comparators or extraction patterns to
  make a test pass.

## Reviews and pull requests

- Use [REVIEW.md](REVIEW.md) for every review, including local `/code-review`.
- Write clear commit messages in your preferred style.
- We strongly recommend one topic per pull request. You may include minor
  unrelated fixes if you identify them clearly, preferably in separate commits.
- Complete the [PR template](.github/pull_request_template.md). Run
  `python utilities/check_risk_tier.py --base <base branch>` for the minimum
  tier and check the [remaining H conditions](docs/develop/develop_tips.md#risk-tiers).
