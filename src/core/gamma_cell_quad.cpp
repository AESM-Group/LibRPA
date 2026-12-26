#include "gamma_cell_quad.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

#include "pbc.h"
#include "../utils/error.h"

#ifdef LIBRPA_USE_VORO
#include "voro++.hh"
#endif

namespace librpa_int
{

namespace
{

struct TriNode
{
    double l0;
    double l1;
    double l2;
    double w;
};

// Exact 16-point degree-8 S3-symmetric strictly positive triangle quadrature
// rule on barycentric coordinates (l0, l1, l2) with sum(w) = 1.
// All 45 monomials x^p y^q (p + q <= 8) integrate to < 6e-17 error.
const std::array<TriNode, 16> &degree8_symmetric_triangle_rule()
{
    static const std::array<TriNode, 16> rule = []()
    {
        std::array<TriNode, 16> nodes{};
        std::size_t idx = 0;
        auto add_sym1 = [&](double w)
        {
            constexpr double third = 1.0 / 3.0;
            nodes[idx++] = {third, third, third, w};
        };
        auto add_sym3 = [&](double a, double w)
        {
            const double c = 1.0 - 2.0 * a;
            nodes[idx++] = {a, a, c, w};
            nodes[idx++] = {a, c, a, w};
            nodes[idx++] = {c, a, a, w};
        };
        auto add_sym6 = [&](double a, double b, double w)
        {
            const double c = 1.0 - a - b;
            nodes[idx++] = {a, b, c, w};
            nodes[idx++] = {a, c, b, w};
            nodes[idx++] = {b, a, c, w};
            nodes[idx++] = {b, c, a, w};
            nodes[idx++] = {c, a, b, w};
            nodes[idx++] = {c, b, a, w};
        };

        add_sym1(0.14431560767778762);
        add_sym3(0.050547228317031803, 0.032458497623198204);
        add_sym3(0.17056930775176196, 0.10321737053471861);
        add_sym3(0.45929258829272446, 0.095091634267284411);
        add_sym6(0.72849239295540968, 0.0083947774099579018, 0.027230314174434785);
        return nodes;
    }();
    return rule;
}

#ifdef LIBRPA_USE_VORO
struct Triangle3D
{
    Vector3<double> v0;
    Vector3<double> v1;
    Vector3<double> v2;
};

// Strictly rotation-, reflection-, and vertex-permutation-invariant adaptive
// subdivision. Only bisects a single edge when it is uniquely the longest
// (emax > 1.05 * emid) so floating-point ties under arbitrary 3D rotations
// never alter the split topology; otherwise applies a symmetric 1-to-4 midpoint
// split whenever the angular span from the origin exceeds acos(0.72).
void subdivide_face_triangle(const Vector3<double> &v0, const Vector3<double> &v1,
                             const Vector3<double> &v2, int depth, int max_depth,
                             std::vector<Triangle3D> &out)
{
    constexpr double kMaxAspect = 2.2;
    constexpr double kUniqueEdgeRatio = 1.05;
    constexpr double kMinCosTol = 0.72;

    if (depth >= max_depth)
    {
        out.push_back({v0, v1, v2});
        return;
    }

    const double e01 = (v1 - v0).norm();
    const double e12 = (v2 - v1).norm();
    const double e20 = (v0 - v2).norm();
    std::array<std::pair<double, int>, 3> edges{{{e01, 0}, {e12, 1}, {e20, 2}}};
    std::sort(edges.begin(), edges.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });
    const double emin = edges[0].first;
    const double emid = edges[1].first;
    const double emax = edges[2].first;

    const double n0 = v0.norm();
    const double n1 = v1.norm();
    const double n2 = v2.norm();
    if (!(n0 > 0.0) || !(n1 > 0.0) || !(n2 > 0.0))
    {
        out.push_back({v0, v1, v2});
        return;
    }
    const Vector3<double> u0 = v0 / n0;
    const Vector3<double> u1 = v1 / n1;
    const Vector3<double> u2 = v2 / n2;
    const double min_cos = std::min({u0 * u1, u1 * u2, u2 * u0});

    if (emin > 0.0 && emax > kMaxAspect * emin && emax > kUniqueEdgeRatio * emid)
    {
        const int longest = edges[2].second;
        if (longest == 0)
        {
            const Vector3<double> m = (v0 + v1) * 0.5;
            subdivide_face_triangle(v0, m, v2, depth + 1, max_depth, out);
            subdivide_face_triangle(m, v1, v2, depth + 1, max_depth, out);
        }
        else if (longest == 1)
        {
            const Vector3<double> m = (v1 + v2) * 0.5;
            subdivide_face_triangle(v0, v1, m, depth + 1, max_depth, out);
            subdivide_face_triangle(v0, m, v2, depth + 1, max_depth, out);
        }
        else
        {
            const Vector3<double> m = (v2 + v0) * 0.5;
            subdivide_face_triangle(v0, v1, m, depth + 1, max_depth, out);
            subdivide_face_triangle(m, v1, v2, depth + 1, max_depth, out);
        }
        return;
    }

    if (min_cos < kMinCosTol)
    {
        const Vector3<double> m01 = (v0 + v1) * 0.5;
        const Vector3<double> m12 = (v1 + v2) * 0.5;
        const Vector3<double> m20 = (v2 + v0) * 0.5;
        subdivide_face_triangle(v0, m01, m20, depth + 1, max_depth, out);
        subdivide_face_triangle(m01, v1, m12, depth + 1, max_depth, out);
        subdivide_face_triangle(m20, m12, v2, depth + 1, max_depth, out);
        subdivide_face_triangle(m01, m12, m20, depth + 1, max_depth, out);
        return;
    }

    out.push_back({v0, v1, v2});
}
#endif

} // namespace

bool has_voronoi_gamma_cell_quadrature() noexcept
{
#ifdef LIBRPA_USE_VORO
    return true;
#else
    return false;
#endif
}

std::vector<Vector3<double>> gamma_cell_reduced_vectors(const PeriodicBoundaryData &pbc,
                                                        bool planar)
{
    const int d = planar ? 2 : 3;
    const auto &g = pbc.G;
    if (pbc.period.x <= 0 || pbc.period.y <= 0 || (!planar && pbc.period.z <= 0))
        throw LIBRPA_INVALID_ARGUMENT("Gamma-cell mesh periods must be positive");

    // Fractional reciprocal coordinates multiply G from the left (pbc.cpp).
    std::array<Vector3<double>, 4> v{};
    v[1] = Vector3<double>(g.e11, g.e12, planar ? 0.0 : g.e13) / double(pbc.period.x);
    v[2] = Vector3<double>(g.e21, g.e22, planar ? 0.0 : g.e23) / double(pbc.period.y);
    if (!planar) v[3] = Vector3<double>(g.e31, g.e32, g.e33) / double(pbc.period.z);
    for (int i = 1; i <= d; ++i) v[0] -= v[i];

    // Selling reduction. Each step keeps sum(v) = 0 and decreases the sum
    // of squared lengths. Ignore roundoff at right angles.
    const double tol = 16.0 * std::numeric_limits<double>::epsilon();
    for (int step = 0;; ++step)
    {
        int a = -1, b = -1;
        double largest = 0.0;
        for (int i = 0; i < d; ++i)
            for (int j = i + 1; j <= d; ++j)
            {
                const double product = v[i] * v[j];
                if (product > largest && product > tol * v[i].norm() * v[j].norm())
                {
                    largest = product;
                    a = i;
                    b = j;
                }
            }
        if (a < 0) break;
        if (step == 1000000)
            throw LIBRPA_RUNTIME_ERROR("Gamma-cell lattice reduction did not converge");
        for (int k = 0; k <= d; ++k)
            if (k != a && k != b) v[k] += v[a] * (planar ? 2.0 : 1.0);
        v[a] = -v[a];
    }

    std::vector<Vector3<double>> reduced;
    reduced.reserve((1 << d) - 1);
    for (int mask = 1; mask < (1 << d); ++mask)
    {
        Vector3<double> lattice_vector(0.0, 0.0, 0.0);
        for (int i = 0; i < d; ++i)
            if (mask & (1 << i)) lattice_vector += v[i + 1];
        const double norm2 = lattice_vector.norm2();
        if (!(norm2 > 0.0) || !std::isfinite(norm2))
            throw LIBRPA_RUNTIME_ERROR("Gamma-cell lattice basis is degenerate");
        reduced.push_back(lattice_vector);
    }
    return reduced;
}

std::vector<Vector3<double>> gamma_cell_planes(const PeriodicBoundaryData &pbc, bool planar)
{
    const auto reduced = gamma_cell_reduced_vectors(pbc, planar);
    std::vector<Vector3<double>> planes;
    planes.reserve(reduced.size());
    for (const auto &vec : reduced)
    {
        const double norm2 = vec.norm2();
        planes.push_back(vec * (2.0 / norm2));
    }
    return planes;
}

GammaCellQuadrature build_voronoi_gamma_cell_quadrature(const PeriodicBoundaryData &pbc,
                                                        const int max_subdivision_depth)
{
#ifndef LIBRPA_USE_VORO
    (void)pbc;
    (void)max_subdivision_depth;
    throw LIBRPA_RUNTIME_ERROR(
        "Voronoi Gamma-cell quadrature requires LibRPA built with -DLIBRPA_USE_VORO=ON");
#else
    if (max_subdivision_depth < 0)
        throw LIBRPA_INVALID_ARGUMENT("Voronoi subdivision depth must be non-negative");
    if (pbc.period.x <= 0 || pbc.period.y <= 0 || pbc.period.z <= 0)
        throw LIBRPA_INVALID_ARGUMENT("3D Voronoi Gamma-cell quadrature requires positive k-mesh periods");

    const auto &g = pbc.G;
    const Vector3<double> b0(g.e11 / double(pbc.period.x), g.e12 / double(pbc.period.x),
                             g.e13 / double(pbc.period.x));
    const Vector3<double> b1(g.e21 / double(pbc.period.y), g.e22 / double(pbc.period.y),
                             g.e23 / double(pbc.period.y));
    const Vector3<double> b2(g.e31 / double(pbc.period.z), g.e32 / double(pbc.period.z),
                             g.e33 / double(pbc.period.z));
    const double vol_gamma = std::abs(b0 * (b1 ^ b2));
    if (!(vol_gamma > 0.0) || !std::isfinite(vol_gamma))
        throw LIBRPA_RUNTIME_ERROR("3D reciprocal Gamma-cell volume is non-positive or non-finite");

    // Normalize by vol_gamma^(1/3) so the Voronoi cell always has unit volume,
    // ensuring complete scale invariance of Voro++ geometric tolerances.
    const double scale = std::cbrt(vol_gamma);
    const auto reduced = gamma_cell_reduced_vectors(pbc, false);

    double sum_norm = 0.0;
    double max_norm = 0.0;
    for (const auto &vec : reduced)
    {
        const double n = vec.norm() / scale;
        sum_norm += n;
        max_norm = std::max(max_norm, n);
    }
    const double box_half = 2.0 * (max_norm + sum_norm);
    if (!(box_half > 0.0) || !std::isfinite(box_half))
        throw LIBRPA_RUNTIME_ERROR("Invalid Voronoi bounding box for Gamma cell");

    voro::voronoicell cell(4.0 * box_half * box_half);
    cell.init(-box_half, box_half, -box_half, box_half, -box_half, box_half);
    for (const auto &vec : reduced)
    {
        const double gx = vec.x / scale;
        const double gy = vec.y / scale;
        const double gz = vec.z / scale;
        const double g2 = gx * gx + gy * gy + gz * gz;
        if (!cell.plane(gx, gy, gz, g2) || !cell.plane(-gx, -gy, -gz, g2))
            throw LIBRPA_RUNTIME_ERROR("Voro++ plane cut unexpectedly emptied the Gamma Wigner-Seitz cell");
    }

    const double cell_volume = cell.volume();
    if (!std::isfinite(cell_volume) || std::abs(cell_volume - 1.0) > 1.0e-8)
        throw LIBRPA_RUNTIME_ERROR(
            "Voro++ Gamma Wigner-Seitz cell volume disagrees with exact reciprocal mesh volume");

    std::vector<double> raw_verts;
    std::vector<int> face_verts;
    cell.vertices(0.0, 0.0, 0.0, raw_verts);
    cell.face_vertices(face_verts);
    const std::size_t n_verts = raw_verts.size() / 3;
    std::vector<Vector3<double>> verts(n_verts);
    for (std::size_t i = 0; i != n_verts; ++i)
    {
        verts[i] = Vector3<double>(raw_verts[3 * i], raw_verts[3 * i + 1], raw_verts[3 * i + 2]);
        if (std::abs(verts[i].x) > 0.9 * box_half || std::abs(verts[i].y) > 0.9 * box_half ||
            std::abs(verts[i].z) > 0.9 * box_half)
            throw LIBRPA_RUNTIME_ERROR("Voro++ Gamma cell touched its enclosing bounding box");
    }

    const auto &tri_rule = degree8_symmetric_triangle_rule();
    std::vector<Triangle3D> leaf_tris;
    std::size_t pos = 0;
    while (pos < face_verts.size())
    {
        const int order = face_verts[pos++];
        if (order < 3 || pos + static_cast<std::size_t>(order) > face_verts.size())
            throw LIBRPA_RUNTIME_ERROR("Malformed Voro++ face vertex list");

        Vector3<double> centroid(0.0, 0.0, 0.0);
        for (int k = 0; k < order; ++k) centroid += verts[static_cast<std::size_t>(face_verts[pos + k])];
        centroid /= static_cast<double>(order);

        for (int k = 0; k < order; ++k)
        {
            const auto &va = verts[static_cast<std::size_t>(face_verts[pos + k])];
            const auto &vb = verts[static_cast<std::size_t>(face_verts[pos + ((k + 1) % order)])];
            subdivide_face_triangle(centroid, va, vb, 0, max_subdivision_depth, leaf_tris);
        }
        pos += static_cast<std::size_t>(order);
    }

    GammaCellQuadrature quad;
    const std::size_t reserve_n = leaf_tris.size() * tri_rule.size();
    quad.qx.reserve(reserve_n);
    quad.qy.reserve(reserve_n);
    quad.qz.reserve(reserve_n);
    quad.rho.reserve(reserve_n);

    double total_weight = 0.0;
    for (const auto &tri : leaf_tris)
    {
        // Since the cell was rescaled to unit volume (V = 1), the tetrahedron
        // volume fraction from the origin to triangle (v0, v1, v2) is directly
        // |v0 . (v1 x v2)| / 6, and radial integration over t in [0, 1] gives
        // the exact measure rho_s = V_T * w_s for any homogeneous degree-0 f(u).
        const double tet_vol = std::abs(tri.v0 * (tri.v1 ^ tri.v2)) / 6.0;
        if (!(tet_vol > 0.0) || !std::isfinite(tet_vol)) continue;

        for (const auto &node : tri_rule)
        {
            const Vector3<double> p = tri.v0 * node.l0 + tri.v1 * node.l1 + tri.v2 * node.l2;
            const double r = p.norm();
            if (!(r > 0.0) || !std::isfinite(r))
                throw LIBRPA_RUNTIME_ERROR("Degenerate Voronoi quadrature direction");
            const double w = tet_vol * node.w;
            quad.qx.push_back(p.x / r);
            quad.qy.push_back(p.y / r);
            quad.qz.push_back(p.z / r);
            quad.rho.push_back(w);
            total_weight += w;
        }
    }

    if (quad.rho.empty() || !std::isfinite(total_weight) || std::abs(total_weight - 1.0) > 1.0e-8)
        throw LIBRPA_RUNTIME_ERROR("Voronoi Gamma-cell quadrature weights failed volume check");

    quad.raw_volume_ratio = total_weight;
    return quad;
#endif
}

} // namespace librpa_int
