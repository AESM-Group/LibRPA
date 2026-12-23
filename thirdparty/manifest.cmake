# Pinned archives and reference tree hashes (see docs/develop/thirdparty.md).

librpa_thirdparty_declare(LibRI
  VERSION 589f6f8c6df3916575a1ba41e840de919d40d345
  URL "https://github.com/abacusmodeling/LibRI/archive/589f6f8c6df3916575a1ba41e840de919d40d345.tar.gz"
  ARCHIVE "LibRI-589f6f8.tar.gz"
  ARCHIVE_SHA256 da1c47ee9bd7404d9819fbf00c44f64b6da5594f8779cf8b3a1f4ccfc2b51097
  HASH_SUBDIR include
  TREE_SHA256 a92734eb01f92f819345570e9184d71c879c8f11344d41c0262677ad3e0fb562
  LICENSE LGPL-3.0)

librpa_thirdparty_declare(LibComm
  VERSION 12457e7ebd2092dfb6b5d6d0e1fd956c1eb12c53
  URL "https://github.com/abacusmodeling/LibComm/archive/12457e7ebd2092dfb6b5d6d0e1fd956c1eb12c53.tar.gz"
  ARCHIVE "LibComm-12457e7.tar.gz"
  ARCHIVE_SHA256 39abea1dd9389b48608aedfd27881d6a67e1d2a06ee49b25fd138b9cac1dd1c0
  HASH_SUBDIR include
  PATCHES LibComm/0001-wait-for-receive-task.patch
  PRISTINE_SHA256 79a2fd32e9d83a25f3b41d5546c47af33d66f54bd81ff79dbc0c24109422ea36
  TREE_SHA256 7974339ca1c8a94964f36089d5d09e3dacb2738c1c4ef720d455fa8ce82d0afe
  LICENSE LGPL-3.0)

librpa_thirdparty_declare(cereal
  VERSION d81e2f7df7b334fee057e53017388d02e555a836
  URL "https://github.com/USCiLab/cereal/archive/d81e2f7df7b334fee057e53017388d02e555a836.tar.gz"
  ARCHIVE "cereal-d81e2f7.tar.gz"
  ARCHIVE_SHA256 0f2d26b5c6c2f0188f3e065625dff31c5ca034ba6e9e5e6b1034803660c0aa04
  HASH_SUBDIR include
  TREE_SHA256 30f13370b11d85cf9121ad414f2d2f57ffd648367c25c25e8a68262b28ed10b8
  LICENSE BSD-3-Clause)

librpa_thirdparty_declare(LibDDLA
  VERSION 0.0.7
  URL "https://github.com/userchba/LibDDLA/archive/0a65e570d3d3bc70e4d53a7e992b2de60abc884c.tar.gz"
  ARCHIVE "LibDDLA-0.0.7.tar.gz"
  ARCHIVE_SHA256 ef872aa94a4ca7733d51e85b8f2ba4becd0536eafb92629b99246ba945b2b63d
  PATCHES LibDDLA/0001-macos-cpu-portability.patch
  PRISTINE_SHA256 5876cfbd423bfba6ebc4d64d65bbcae068cb55bfd20d54d34387a7f4bf80b7c5
  TREE_SHA256 6341a8b110533b2b8438e9e2c3a661dddcc62f8739972b7f9824c109ea4353d0
  LICENSE LGPL-3.0)

librpa_thirdparty_declare(greenX
  VERSION c90d131873eeec68406c335dc22ae8ad4b445dd8
  URL "https://github.com/nomad-coe/greenX/archive/c90d131873eeec68406c335dc22ae8ad4b445dd8.tar.gz"
  ARCHIVE "greenX-c90d131.tar.gz"
  ARCHIVE_SHA256 f8276bb332e8b5c17903ad9d53ff3e67a6eb577a2b99654c0e204f4968eaba35
  PATCHES greenX/0001-librpa-build-integration.patch
  PRISTINE_SHA256 2e62f2a2869deb2e084aab49965f9398dacacb05f7fd0e4975898c4f486de930
  TREE_SHA256 9edacf36b8fc53b131c7f0651e3986e969d7638b17df3ad05309333ad44f104a
  LICENSE Apache-2.0)

librpa_thirdparty_declare(ELPA
  VERSION 2026.02.002
  URL "https://elpa.mpcdf.mpg.de/software/tarball-archive/Releases/2026.02.002/elpa-2026.02.002.tar.gz"
  ARCHIVE "ELPA-2026.02.002.tar.gz"
  ARCHIVE_SHA256 02e3c59fec53cd8eb66a4cc15fa4fbf190cf9654227223fb8ad55713e9427932
  PATCHES ELPA/0001-macos-thread-affinity.patch
  PRISTINE_SHA256 745b54b9ae98d3a3a2cd5372ad015f95128606d7594cb7dad6fa323299c38118
  TREE_SHA256 8b23f037eb2a7a533ddb4fa0c0b97cb4d63fb0ca98954ed5ee0308e9cd6e4381
  LICENSE LGPL-3.0)

librpa_thirdparty_declare(voro
  VERSION 0.5.0
  URL "https://github.com/chr1shr/voro/archive/d894604cd6da130d35185fc7a4df0b1a39c0f8d2.tar.gz"
  ARCHIVE "voro-0.5.0.tar.gz"
  ARCHIVE_SHA256 8716be08d01407a9dd9daad8a9536932b35c22205cc77a6fae69f0f9eb1a3124
  TREE_SHA256 3da87a53760e3f9a85bf07f17c5edaf558692fed3d737263785416595f211cb1
  LICENSE BSD-3-Clause)
