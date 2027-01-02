#include <ddla/ddla.h>
#include <complex>

using H = ddla::DdlaHandle_t;
using Z = std::complex<double>;
template <class T>
using Krylov = void (*)(const H&, char, int, int, const char*, int, T*, const int*,
                        double*, T*, const int*, double, int, int&, double, int*, int*);
template <class T>
using LocalLogdet = void (*)(const H&, int, const T*, int, Z&);
template <class T>
using DistributedLogdet = void (*)(const H&, int, const T*, const int*, Z&);
template <class A, class B>
using MixedGemm = void (*)(const H&, char, char, int, int, int, const Z&,
                           const A*, int, const B*, int, const Z&, Z*, int);
template <class A, class B>
using MixedBatch = void (*)(const H&, char, char, int*, int*, int*, Z,
                            const A* const*, int*, const B* const*, int*, Z, Z**, int*, int);
template <class A, class B, class E>
using MixedTwoStage = void (*)(const H&, char, char, int*, int*, int*, Z,
                               const A* const*, int*, const B* const*, int*, Z, Z**, int*,
                               char, char, int*, int*, int*, Z, const E* const*, int*, int*,
                               Z, Z**, int*, bool, int, const int*, int);

int main()
{
    // Volatile pointer stores preserve link references even in optimized builds.
    Krylov<double> volatile krylov_real = &ddla::pheevd_krylov<double>;
    Krylov<Z> volatile krylov_complex = &ddla::pheevd_krylov<Z>;
    LocalLogdet<double> volatile local_real = &ddla::diag_logdet<double>;
    LocalLogdet<Z> volatile local_complex = &ddla::diag_logdet<Z>;
    DistributedLogdet<double> volatile distributed_real = &ddla::pdiag_logdet<double>;
    DistributedLogdet<Z> volatile distributed_complex = &ddla::pdiag_logdet<Z>;
    MixedGemm<double, Z> volatile gemm_rc = &ddla::gemm<double>;
    MixedGemm<Z, double> volatile gemm_cr = &ddla::gemm<double>;
    MixedBatch<double, Z> volatile batch_rc = &ddla::gemmVbatched<double>;
    MixedBatch<Z, double> volatile batch_cr = &ddla::gemmVbatched<double>;
    MixedTwoStage<double, Z, double> volatile two_rc_r = &ddla::gemmVbatched2s<double>;
    MixedTwoStage<Z, double, double> volatile two_cr_r = &ddla::gemmVbatched2s<double>;
    MixedTwoStage<double, Z, Z> volatile two_rc_c = &ddla::gemmVbatched2s<double>;
    MixedTwoStage<Z, double, Z> volatile two_cr_c = &ddla::gemmVbatched2s<double>;
    return !(krylov_real && krylov_complex && local_real && local_complex && distributed_real && distributed_complex &&
             gemm_rc && gemm_cr && batch_rc && batch_cr && two_rc_r && two_cr_r && two_rc_c && two_cr_c);
}
