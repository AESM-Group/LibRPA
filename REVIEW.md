# LibRPA review guide

This guide applies to human reviewers and review agents. Authors and human
reviewers can skip the [last section](#instructions-for-review-agents).
The [development tips](docs/develop/develop_tips.md#agent-review) explain
how authors should handle agent reviews.

## Severity of findings

The most serious failure in LibRPA is a plausible but incorrect result.
Assess the consequences of the problem, then decide whether the current
pull request needs to address it.

### Important

Use Important for a consequential problem that requires a change before merging.
Explain what could go wrong and why the fix cannot wait. Citing a development
rule alone is insufficient.

An Important finding usually falls into one of three categories.

- The change can give an incorrect result, cause an invalid memory access,
  make a parallel calculation fail, or break a public interface.
- The change compromises the separation of components. For example, building
  the library now requires headers from the standalone driver.
- The evidence leaves a central claim of the pull request unverified.
  For example, tests with only real matrices cannot distinguish a transpose
  from a conjugate transpose.

When requesting another test, explain which claim remains unverified and
what consequential error the existing checks would miss. Showing that a
particular change to the code leaves all tests passing does not by itself
justify an Important finding.

### Important (separate PR)

Use this label for a verified, consequential problem that can be fixed
independently. It does not block the current pull request.

For example, suppose a routine reads the first element of a local array
even when the array is empty. If the bug already affects a supported MPI
layout and the pull request leaves that path unchanged, the fix can go in
a separate pull request. If a new caller can pass an empty array, the
author must address that case before merging.

### Nit

A Nit suggests a minor improvement that can wait until after the merge.
Small deviations from development conventions usually warrant at most a Nit.
Examples include an opportunity to reuse a helper, a minor omission in the
documentation, or a minor unrelated fix that is hard to distinguish from
the main change.

Omit suggestions of little practical benefit.

## Review checklist

Check the items that apply to the change. Use the severity criteria above
to decide which issues to report and how to rank them.

- Interface conventions: basis (AO, ABF, Coulomb), row or column order, transpose
  or conjugate, normalization, units, k or q mapping, Bloch phase.
- Parallel errors:
  - Data ownership or double counting.
  - A root-only failure that blocks other ranks.
  - `int` overflow in descriptors.
  - A `lib_printf_coll` call that some ranks do not reach.
- Numerical failures: overflow or NaN for valid input, empty blocks.
- Tests that do not protect the claim: a test of a separate reference
  implementation, a check of column count without values, a parser that drops
  part of a number.
- Unexplained reference updates. For changes to numerical values, check
  the physical reason. For changes to the file format or layout alone,
  check that the decoded values are unchanged.
- Changes to tolerances or comparators without a physical reason.
- A change to an existing computed result that does not give the equation that
  the code implements. Compare the code with this equation, not with the old
  code.
- A refactor that changes existing reference values, or a method change
  whose only evidence is agreement with the old results.
- Code in `src/` that depends on `driver/`, and other breaks of the rules in
  `docs/develop/develop_tips.md`.
- New inputs, file formats, units, switches, or changed defaults without
  documentation.
- New documentation sections that fall outside the scope of the file or
  interrupt the logical flow of the surrounding headings.
- New code that repeats an existing helper. Give the name of the helper.
- A pull request that declares a lower risk tier than its changes need.
- Text that an agent left in the code, such as report labels.

## Evidence

Compare the proposed code with the base revision of the pull request. If a
numerical error was introduced and corrected entirely within the same pull
request, there is no need to assess its impact on earlier versions. Check
that the final result is correct and that a test would catch the error if
it recurred.

Before reporting a numerical error, show how a supported input can trigger
it. Trace the input from its producer to the affected calculation and check
the physical and mathematical relations between the variables. A synthetic
example can establish a property of an individual operation. It establishes
an error in a calculation only if the calculation can produce those conditions.

- Give the file and line on the actual execution path. Do not guess from a name.
- For each finding, give the trigger, the consequence, and the change to make.
- Before calling a guard unnecessary, show the upstream invariant.
- Separate a demonstrated error from a conditional concern.
- For a bug fix, find the root cause and examine similar code for the same bug.
- Tag a bug as Pre-existing if the pull request did not add it.
- Check that the evidence supports the claim. See
  [Numerical evidence](docs/develop/develop_tips.md#numerical-evidence).

## Instructions for review agents

### Scope

- Do not comment on formatting handled by `clang-format`.
- Review changes to dependency manifests, build scripts and local patches
  under `thirdparty/`. Exclude downloaded upstream sources.
- Exclude `regression_tests/testcases/` except for inputs changed by the
  pull request. Check which cases and verification scripts use a changed
  input.

### Review rounds

- Do not repeat a finding already raised in a review thread. Revisit a finding
  assigned to a separate pull request only if new evidence changes its
  relevance to the current pull request.
- After the second round, examine only the new changes, the open findings, and
  the affected callers.
- Stop automatic reviews after the third round. Each additional round requires
  an explicit request from a maintainer. Reaching the limit does not imply
  approval.

### Reporting

Before reporting a finding, try to disprove it. Examine the strongest
available counterevidence and decide whether the proposed change is
necessary and proportionate to the consequences.

- Group all instances of the same error in one finding.
- Report at most three Nits.
- Start the summary with separate counts for Important, Important (separate PR),
  and Nit. If nothing needs to change before merging, say so.
