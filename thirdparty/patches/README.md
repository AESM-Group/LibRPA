# Third-party patches

Local patches cover small, focused changes. Upstream changes are preferred for dependencies that we maintain and for large changes.
The [local patch policy](../../docs/develop/thirdparty.md#local-patch-for-upstream) describes their scope and maintenance.

Patch paths are relative to each upstream archive's top-level directory and use `-p1`.
Each patch retains the upstream license. Links in the table identify related upstream submissions where available.

| Patch | Purpose |
| --- | --- |
| LibComm/0001-wait-for-receive-task.patch | Wait explicitly for the receive task, which avoids the unused-result warning of `std::async`. |
| LibComm/0002-optional-rank-ordered-copy-merge.patch | Enable source-ordered accumulation for CPU GW while keeping asynchronous MPI receives. Adapted from [LibComm #8](https://github.com/abacusmodeling/LibComm/pull/8) for `12457e7` with the existing receive patch. |
| LibRI/0001-deterministic-threaded-contractions.patch | Order CPU contractions and enable whole-output ownership. Backport of [LibRI #30](https://github.com/abacusmodeling/LibRI/pull/30) for the older header layout at `589f6f8`. |
| ELPA/0001-macos-thread-affinity.patch | Avoid Linux CPU-affinity APIs on macOS. |
| greenX/0001-librpa-build-integration.patch | Select LibRPA components, use relative install paths, and preserve compiler-specific flags. |
| [LibDDLA/0001-macos-cpu-portability.patch](LibDDLA/0001-macos-cpu-portability.patch) | On macOS, resolve optional BLAS thread controls at runtime and label the fallback resource counters as process-wide. |

cereal uses unmodified upstream headers. The managed LibRI patch covers its
CPU fine-grained contraction path. An externally supplied LibRI target needs
equivalent changes to reproduce the same threaded sums. GW exact-key MPI
accumulation also needs the ordered-merge capability from LibComm.
The two GW patches let the pinned LGPL-3.0 headers provide these capabilities
until a compatible release is available. The LibComm backport uses C++17
optional slots for decoded contributions. The LibRI backport includes the
generated headers consumed by LibRPA. Update the pins and remove the
corresponding patches together when the upstream APIs are available.

LibDDLA uses its release
archive with the portability patch above. Compatibility requirements are in
[third-party maintenance](../../docs/develop/thirdparty.md#backend-dependency-compatibility).
