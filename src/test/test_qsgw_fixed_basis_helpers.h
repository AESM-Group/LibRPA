#pragma once

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "../core/meanfield.h"
#include "../core/qsgw/vxc_projection.h"

namespace librpa_int::qsgw::test_helpers
{

struct MixedOrderAoFixture
{
    MeanField reference;
    std::vector<double> wfc_ri;
    Matz v_old;
    Matz v_new;
};

inline MixedOrderAoFixture build_mixed_order_ao_fixture()
{
    MixedOrderAoFixture fx{
        MeanField(1, 1, 2, 8, 1),
        std::vector<double>(32, 0.0),
        Matz(8, 8, MAJOR::ROW),
        Matz(8, 8, MAJOR::ROW),
    };
    fx.reference.get_eigenvals()[0](0, 0) = -0.5;
    fx.reference.get_eigenvals()[0](0, 1) = 0.5;
    fx.reference.get_weight()[0](0, 0) = 2.0;
    fx.reference.get_weight()[0](0, 1) = 0.0;
    fx.reference.get_efermi() = 0.0;

    const double r[4] = {256.0, 0.5, -256.0, 0.5};
    ComplexMatrix wfc(2, 8);
    for (int i = 0; i < 4; ++i)
    {
        fx.wfc_ri[2 * i] = r[i];
        fx.wfc_ri[2 * (8 + 4 + i)] = r[i];
        wfc(0, i) = r[i];
        wfc(1, 4 + i) = r[i];
    }
    fx.reference.get_eigenvectors()[0][0][0] = std::move(wfc);

    const double s13_m = 1.0 - std::ldexp(1.0, -18);
    const double t_m = std::ldexp(1.0, -37);
    auto make_minus_s = [&]()
    {
        Matz m(8, 8, MAJOR::ROW);
        for (int i = 0; i < 8; ++i) m(i, i) = -1.0;
        m(0, 2) = m(2, 0) = -s13_m;
        m(4, 6) = m(6, 4) = -s13_m;
        return m;
    };
    fx.v_old = make_minus_s();
    fx.v_old(7, 7) -= t_m;
    fx.v_new = make_minus_s();
    fx.v_new(1, 1) -= t_m;
    fx.v_new(5, 5) -= t_m;
    return fx;
}

// Rewrite a newly written checkpoint's version header without the +1000 projection-convention
// offset to simulate a genuine pre-BLAS legacy checkpoint on disk.
inline void strip_vxc_projection_tag(const std::filesystem::path& path)
{
    constexpr std::streamoff version_offset = 11;  // strlen("LIBRPA_QSGW")
    constexpr std::uint32_t tag = 1000u;
    std::fstream io(path, std::ios::binary | std::ios::in | std::ios::out);
    if (!io)
        throw std::runtime_error("Cannot open checkpoint to rewrite version: " + path.string());
    io.seekg(version_offset);
    std::uint32_t encoded = 0;
    io.read(reinterpret_cast<char*>(&encoded), sizeof(encoded));
    if (!io || encoded < tag || encoded >= 2u * tag)
        throw std::runtime_error("Unexpected checkpoint version tag");
    encoded -= tag;
    io.seekp(version_offset);
    io.write(reinterpret_cast<const char*>(&encoded), sizeof(encoded));
    if (!io) throw std::runtime_error("Failed rewriting checkpoint version");
}

}  // namespace librpa_int::qsgw::test_helpers
