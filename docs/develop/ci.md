# Continuous integration

The `scheduler.yml` workflow runs when you open, reopen, update or edit a
pull request and when you push to `master`. It schedules the checks and
builds in a single run. The documentation builds independently.

## Checks and builds

For a pull request, the scheduler first checks the [risk tier](develop_tips.md#risk-tiers).
If that check fails, the remaining checks and builds are skipped. A push
to `master` skips the risk tier check because it has no pull request
description.

The scheduler then runs `Checks` and `Build selection` in parallel. The
oneAPI and GPU jobs start only if both succeed and the changes require
a build. The scheduler calls the following reusable workflows.

| Workflow | What it checks |
| :------- | :------------- |
| `risk-tier.yml` | Compares the tier in the pull request description with the minimum tier for the changes and warns when the added production code exceeds the size limits. |
| `checks.yml` | Checks the runtime option definitions and the Fortran stub module, then runs the Python tests. |
| `ci-oneapi.yml` | Builds LibRPA with and without LibRI and runs unit tests, driver regressions and verification scripts. |
| `ci-gpu.yml` | Builds and installs LibRPA with CUDA and HIP and links a program against each installation. |

`CI result` reports the overall status of the workflow. It checks that
all required jobs succeeded, including both builds when `Build selection`
requested them. The separate `deploy-ghpages-doc.yml` workflow builds
the manual.

## Build selection

For a pull request, `utilities/check_ci_changes.py` compares the head
commit with its merge base. For a push, it compares the commits before
and after the push. The scheduler skips the builds if all changes are
confined to the following files.

- Files under `docs/` and files with the `.md` extension.
- Scripts directly under `utilities/` that match `check_*.py`, `test_*.py`
  or `convert_fortran_module_to_stub.py`.

If a build job starts using an excluded script, update the selection
rules so that changes to the script trigger the build.

Editing the pull request description runs the checks again. For changes
that require a build, the scheduler can reuse an earlier successful run
only if the oneAPI, CUDA and HIP jobs all passed for the same pull request
head and merge commit. A change to the base branch can therefore trigger
a new build. If the Actions API cannot verify an earlier success, the
scheduler runs the builds again.

## GPU builds

The CUDA and HIP jobs use the NVIDIA HPC SDK CUDA 12.6 and ROCm 5.7
containers, respectively. They target `sm_70` and `gfx90a` explicitly so
that configuration can proceed without a visible GPU.

Both jobs enable LibRI GPU contractions, managed LibDDLA, the driver,
C++ tests and Fortran bindings. They install shared libraries, link a
program against the installed headers and libraries, and check its
dynamic dependencies. They do not run CTest, the driver or the linked
program. Numerical validation requires a machine with a GPU.

## Concurrent runs

A new run for a pull request cancels the previous run for that pull
request. On `master`, the current run finishes before the next one starts.
If several pushes arrive while it runs, only the latest stays in the queue.
