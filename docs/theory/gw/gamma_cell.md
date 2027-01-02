# The integration cell at $\Gamma$

The optical limit depends on the direction of approach. The cell determines
how much each direction contributes. This note describes the cell used by
`diele_func::calculate_q_gamma`.

## Mesh and cell

LibRPA stores reciprocal basis vectors in the rows of $G$. The mapping in
`pbc.cpp` sends a fractional row $f$ to $fG$. For mesh periods $N_i$ the
reciprocal mesh therefore has basis $B=\operatorname{diag}(1/N_i)G$ and
points $g=nB$ for integer rows $n$. The planar calculation uses the in-plane
components of the first two rows. All quantities in the radius calculation
use the internal reciprocal units, before the conversion to physical wave
numbers in strict 2D.

A point $q$ in the Wigner–Seitz cell satisfies $|q|^2\leq |q-g|^2$ for
every lattice vector. Combining $g$ and $-g$ gives the inverse radius along
a unit vector $u$,

$$
\frac{1}{r(u)}=\max_{g\ne 0}\left|u\cdot\frac{2g}{|g|^2}\right|.
$$

Using the columns of $G$ can change the radii while preserving the volume.
Even with the right orientation, a fixed index shell can miss a face. For
example, if $b_1=(1,0)$ and $b_2=(3,1/5)$, the upper face at $q_y=1/10$
comes from $b_2-3b_1$.

## Finding the planes

Append $v_0=-\sum_{i=1}^d b_i$ to the mesh basis $v_i=b_i$. Reduce this
superbase until all distinct pairs have nonpositive dot products. For a
pair $a,b$ with positive dot product, negate $v_a$, keep $v_b$, and add
the old $v_a$ to each of the other two vectors in 3D. In 2D add twice the
old $v_a$ to the one remaining vector. These reversible integer operations
preserve the lattice and the zero sum. They decrease $\sum_i |v_i|^2$ by
$2v_a\cdot v_b$ in 3D or $4v_a\cdot v_b$ in 2D. A bounded ball contains
finitely many lattice points, so this process terminates in exact arithmetic.
The code treats right angles within roundoff as orthogonal and raises an
error if the reduction fails to converge.

For a subset $S$, let $v_S=\sum_{i\in S} v_i$. Any mesh vector is a sum
of such vectors for nested sets. To see this, subtract the minimum integer
coefficient from every coefficient, using $\sum_i v_i=0$. For each positive
integer level, collect the indices whose new coefficients reach that level.
For $S\subseteq T$ we have $v_S\cdot v_T=-v_S\cdot v_{T^c}\geq0$.
Consequently, if $2q\cdot v_S\leq |v_S|^2$ for each subset, summing these
inequalities gives $2q\cdot g\leq |g|^2$ for every $g$. Opposite subsets
give the same pair of planes. The nonempty subsets omitting $v_0$ therefore
suffice, with three pairs in 2D and seven in 3D.

## Normalizing the 3D angular quadrature weights

Let $h$ denote the unit head direction in the retained Coulomb space, $P$
its full retained projector, $D$ the lifted inverse on the regular body,
$Z$ the weighted wing and $H$ the Cartesian dielectric head. Set $A=DZ$
and $L=H-Z^\dagger A$. Inverting the head/body block for direction $u$
and averaging opposite directions cancels the terms odd in $u$. The even
inverse is

$$
D+\frac{hh^\dagger+Auu^T A^\dagger}{u^T L u}.
$$

For solid-angle weights $w_j$ and cell volume $V_\Gamma$, radial integration
gives raw weights $\rho_j=w_j r(u_j)^3/(3V_\Gamma)$ whose numerical sum
$S=\sum_j \rho_j = V_{\Gamma,\text{num}} / V_\Gamma$ need not equal one on a
finite Lebedev grid because $r(u)$ is piecewise smooth across polyhedral
edges. If unnormalized weights are used while the caller subtracts the
retained projector $P$, then zero response ($D=P-hh^\dagger, A=0, L=I$)
leaves a spurious vacuum correlation $(S-1)hh^\dagger$. Conversely,
subtracting $S$ from the head without normalizing removes the error at
$L=I$ but shifts an isotropic dielectric $L=\varepsilon I$ by
$-(S-1)(1-1/\varepsilon)$ instead of $(S-1)/\varepsilon$, magnifying the
volume error by $\varepsilon-1$ in semiconductors and producing negative
screened heads in the metallic limit $\varepsilon\to\infty$ when $S>1$.

Normalizing the quadrature weights by the numerical cell volume,

$$
\tilde{\rho}_j = \frac{w_j r(u_j)^3}{\sum_i w_i r(u_i)^3} = \frac{\rho_j}{\sum_i \rho_i},
\qquad \sum_j \tilde{\rho}_j = 1,
$$

applies the same probability measure to both the head and the wing-induced
body correction:

$$
D+\sum_j \tilde{\rho}_j\frac{hh^\dagger+Au_j u_j^T A^\dagger}{u_j^T L u_j}.
$$

The normalized weights integrate every constant exactly. At zero response
the averaged inverse equals $P$, so subtracting $P$ gives $W_c=0$.
For $L=\varepsilon I$ and $A=0$, the coefficient of $hh^\dagger$ in the
averaged inverse is $1/\varepsilon$, including the limit
$\varepsilon\to\infty$. With the external Coulomb square root $C$,
the head contributes $(1/\varepsilon-1)C hh^\dagger C$ to $W_c$.
The head and wing-induced body terms use the same measure as in cRPA.

For anisotropic systems ($u^T L u$ varying with direction), a residual
Lebedev angular error remains across cell edges; eliminating it requires
face-based Voronoi quadrature. The raw volume ratio $S$ is retained as a
diagnostic, and strict 2D keeps its separate analytic radial average.

## Selectable quadrature methods and Voronoi face quadrature (Voro++)

The runtime option `gamma_cell_quad` (API enum `LibrpaGammaCellQuad`) keeps all
three 3D Gamma-cell quadrature methods available:

- `lebedev_norm` (`LIBRPA_GAMMA_QUAD_LEBEDEV_NORM`, default): 5810-point
  Lebedev spherical grid intersected with the Selling-reduced Wigner–Seitz
  planes, with weights normalized by their numerical volume sum $S$.
- `lebedev_raw` (`LIBRPA_GAMMA_QUAD_LEBEDEV_RAW`): the same Lebedev ray
  intersections without dividing by $S$.
- `voronoi` (`LIBRPA_GAMMA_QUAD_VORONOI`, requires `LIBRPA_USE_VORO=ON`):
  constructs the exact 3D Wigner–Seitz Voronoi polyhedron by cutting a
  scale-normalized enclosing box (`vol_gamma = 1`) with all 14 Selling-reduced
  half-spaces $\pm g_k$ via Voro++.

For any homogeneous degree-0 integrand $F(\hat{q})$ on the Wigner–Seitz
polyhedron $\Omega_\Gamma$, decomposing each convex polygonal face $f$ into
triangles $T = (v_0, v_1, v_2)$ from its centroid splits $\Omega_\Gamma$ into
origin-apexed tetrahedra with exact volume fraction
$V_T / V_\Gamma = |v_0 \cdot (v_1 \times v_2)| / (6 V_\Gamma)$. Writing
$q(t, \lambda) = t (\lambda_0 v_0 + \lambda_1 v_1 + \lambda_2 v_2)$ for
$t \in [0, 1]$ integrates $t^2\,dt$ analytically to $1/3$, leaving a smooth
2D integral over each face triangle with constant Jacobian:

$$
\frac{1}{V_\Gamma} \int_{\Omega_\Gamma} F(\hat{q})\, d^3 q
  = \sum_{f} \sum_{T \subset f} \frac{V_T}{V_\Gamma}
    \sum_s w_s^{\text{tri}}\, F\!\left(\frac{p_s}{|p_s|}\right).
$$

Because polyhedral ridges and corners lie strictly on triangle boundaries,
the integrand is analytic on every triangle interior. LibRPA applies a
rotation- and permutation-invariant adaptive subdivision (bisecting uniquely
dominant long edges and symmetrically 1-to-4 splitting wide angular spans)
together with an exact 16-point degree-8 $S_3$-symmetric strictly-positive
triangle rule. This yields an exact volume ratio $\sum \rho = 1$ to machine
precision, exact 3D rotational invariance, and high-order convergence on
anisotropic cells while reusing the identical downstream CPU and GPU
head/wing kernels.
