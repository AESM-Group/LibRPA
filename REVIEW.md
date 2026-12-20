# LibRPA review guide

This guide applies to human reviewers and review agents. Authors and human
reviewers can skip the [last section](#instructions-for-review-agents).
The [development tips](docs/develop/develop_tips.md#agent-review) explain
how authors should handle agent reviews.

## Severity of findings

The most serious failure in LibRPA is a plausible but incorrect result.
Rank findings by the consequences of merging the pull request as it stands.

### Important

Mark a finding as Important if the author should address it before merging.
Explain what could go wrong and why the fix cannot wait. Citing a development
rule alone is insufficient.

An Important finding usually falls into one of three categories.

- The change can give an incorrect result, cause an invalid memory access,
  make a parallel calculation fail, or break a public interface.
- The change compromises the separation of components. For example, building
  the library now requires headers from the standalone driver.
- The evidence leaves a central claim of the pull request unverified.
  Identify an error that the available checks would miss. For example,
  tests with only real matrices cannot distinguish a transpose from a
  conjugate transpose.

### Nit

A Nit is a suggestion that can wait until after the merge. Minor deviations
from development conventions usually warrant at most a Nit. Examples include
an opportunity to reuse a helper, a minor omission in the documentation, or
unrelated cleanup that does not complicate the review or a later revert.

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
- Changes to existing references, tolerances, or comparators without a physical
  reason.
- A change to an existing computed result that does not give the equation that
  the code implements. Compare the code with this equation, not with the old
  code.
- A refactor that changes existing references, or a method change whose only
  evidence is agreement with the old results.
- Code in `src/` that depends on `driver/`, and other breaks of the rules in
  `docs/develop/develop_tips.md`.
- New inputs, file formats, units, switches, or changed defaults without
  documentation.
- New code that repeats an existing helper. Give the name of the helper.
- A pull request that declares a lower risk tier than its changes need.
- Text that an agent left in the code, such as report labels.

## Evidence

Compare the proposed code with the base revision of the pull request. If a
numerical error was introduced and corrected entirely within the same pull
request, there is no need to assess its impact on earlier versions. Check
that the final result is correct and that a test would catch the error if
it recurred.

- Give the file and line on the actual execution path. Do not guess from a name.
- For each finding, give the trigger, the consequence, and the change to make.
- Before calling a guard unnecessary, show the upstream invariant.
- Separate a demonstrated error from a conditional concern.
- For a bug fix, find the root cause and examine similar code for the same bug.
- Tag a bug as Pre-existing if the pull request did not add it.
- Check that the evidence supports the claim. See "Numerical evidence" in
  `docs/develop/develop_tips.md`.

## Instructions for review agents

### Scope

- Do not comment on formatting handled by `clang-format`.
- Exclude the contents of `regression_tests/testcases/` and `thirdparty/`
  from the review.

### Review rounds

- Do not repeat a finding already raised in a review thread.
- After the second round, examine only the new changes, the open findings, and
  the affected callers.
- Stop automatic reviews after the third round. Each additional round requires
  an explicit request from a maintainer. Reaching the limit does not imply
  approval.

### Reporting

- Group all instances of the same error in one finding.
- Report at most three Nits.
- Start the summary with the number of Important findings and the number of
  Nits. If there is nothing to fix, say so.
