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
