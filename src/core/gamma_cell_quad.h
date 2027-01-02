#pragma once

#include <vector>

#include "librpa_enums.h"
#include "../math/vector3.h"

namespace librpa_int
{

class PeriodicBoundaryData;

struct GammaCellQuadrature
{
    std::vector<double> qx;
    std::vector<double> qy;
    std::vector<double> qz;
    std::vector<double> rho;
    double raw_volume_ratio = 1.0;
};

// Returns true when LibRPA was built with Voro++ (-DLIBRPA_USE_VORO=ON).
bool has_voronoi_gamma_cell_quadrature() noexcept;

// Selling-reduced Voronoi-relevant reciprocal mesh vectors (3 pairs in 2D, 7 in 3D).
std::vector<Vector3<double>> gamma_cell_reduced_vectors(const PeriodicBoundaryData &pbc,
                                                        bool planar);

// Plane vectors 2*g/|g|^2 for ray-to-boundary intersection 1/r(u) = max |u . plane|.
std::vector<Vector3<double>> gamma_cell_planes(const PeriodicBoundaryData &pbc,
                                               bool planar);

// Build exact 3D Wigner-Seitz Voronoi polyhedron face quadrature using Voro++.
// Every face is centroid-triangulated, adaptively subdivided in a strictly
// rotation- and vertex-order-invariant manner, and integrated with an exact
// 16-point degree-8 S3-symmetric positive-weight triangle rule.
// Throws LIBRPA_RUNTIME_ERROR if built with -DLIBRPA_USE_VORO=OFF.
GammaCellQuadrature build_voronoi_gamma_cell_quadrature(const PeriodicBoundaryData &pbc,
                                                        int max_subdivision_depth = 3);

} // namespace librpa_int
