#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <map>
#include <type_traits>
#include <vector>

#include "../core/bvk_fft.h"
#include "../math/spatial_fft.h"
#include "../utils/constants.h"

using namespace librpa_int;

namespace
{
using Z = std::complex<double>;
using Q = Vector3_Order<double>;
using R = Vector3_Order<int>;

template <class Matrix>
void check_bvk_projection(const std::vector<Q> &ks)
{
    // R = +2 and R = -2 are both images of the same BvK translation; their
    // phases must be averaged with equal weight.
    const std::vector<R> rs{{0,0,0}, {1,0,0}, {2,0,0}};
    const AtomPairBvKRemap<atom_t> remap(std::map<atom_t, Q>{{0,{0,0,0}}}, rs,
                                         {4,1,1}, Matrix3::IDENTITY);
    assert(remap.at({0,0}).at(rs.back()).size() == 2);
    std::map<R, Matrix> blocks;
    for (const R &r : rs)
    {
        Matrix &block = blocks[r];
        block = Matrix(3, 13, r.x ? MAJOR::COL : MAJOR::ROW);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 13; ++j)
            {
                block(i,j) = i + j * .2 + r.x;
                if constexpr (std::is_same_v<Matrix, Matz>) block(i,j) += Z(0., i - r.x);
            }
    }
    const Matrix boundary = blocks.at(rs.back()).copy();
    constexpr SpatialFFT::Kind kind =
        std::is_same_v<Matrix, Matd> ? SpatialFFT::Kind::real_r_to_q
                                     : SpatialFFT::Kind::complex_r_to_q;
    SpatialFFT fft(kind, *SpatialFFT::mesh_period(ks), Matrix3::IDENTITY, ks);
    std::map<std::pair<atom_t, int>, Matz> result;
    project_bvk_pair(fft, remap, {0,0}, blocks, 3, 13, 4, result);
    for (int ik = 0; ik < 4; ++ik)
    {
        const Matz &out = result.at({0,ik});
        assert(out.is_row_major());
        const double angle = TWO_PI * ks[ik].x;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 13; ++j)
            {
                assert(blocks.at(rs.back())(i,j) == boundary(i,j));
                const Z ref = blocks.at(rs[0])(i,j) + std::polar(1., angle) * blocks.at(rs[1])(i,j)
                            + std::cos(2 * angle) * boundary(i,j);
                assert(std::abs(out(i,j) - ref) < 1.e-12);
            }
    }
}


}  // namespace

int main()
{
    // The first mesh cancels the boundary contribution at every k point;
    // the second gives a nonzero average and catches lost/unweighted images.
    for (const std::vector<Q> &ks :
         {std::vector<Q>{{.375,0,0}, {-.375,0,0}, {.125,0,0}, {-.125,0,0}},
          std::vector<Q>{{1./16,0,0}, {5./16,0,0}, {-7./16,0,0}, {-3./16,0,0}}})
    {
        check_bvk_projection<Matd>(ks);
        check_bvk_projection<Matz>(ks);
    }
    std::cout << "BvK boundary-image projection passed\n";
}
