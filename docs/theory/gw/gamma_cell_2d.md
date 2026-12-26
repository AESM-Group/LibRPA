# Planar integration at $\Gamma$

The optical angular average depends on the boundary of the mesh cell
in each direction. LibRPA maps a fractional row $f$ to $fG$ in
`pbc.cpp`. In strict 2D, divide the in-plane components of each of the
first two rows of $G$ by the corresponding mesh period $N_i$. These
rows $b_i$ generate the planar mesh in internal reciprocal units.

The Wigner–Seitz cell obeys $|q|^2\le |q-g|^2$ for every mesh vector $g$.
Combining opposite neighbors gives the radius along a unit vector $u$,

$$
\frac{1}{r(u)} = \max_{g\ne 0}\left|u\cdot\frac{2g}{|g|^2}\right|.
$$

For $b_1=(1,0)$ and $b_2=(3,0.2)$ the face at $q_y=0.1$ comes from
$b_2-3b_1$. A search over indices from $-1$ to $1$ misses it.

## Finding the bounding planes

Start with $v_1=b_1$, $v_2=b_2$ and $v_0=-v_1-v_2$. For a pair with
$v_a\cdot v_b>0$, negate $v_a$ and add twice its old value to the
remaining vector. This reversible integer operation preserves both the
lattice and the zero sum. It decreases the sum of squared lengths by
$4v_a\cdot v_b$. Only finitely many lattice vectors have bounded length,
so in exact arithmetic the reduction reaches an obtuse superbase.
The code treats right angles within roundoff as orthogonal.

To see why three pairs suffice, express any mesh vector as an integer
combination of the three $v_i$. Subtract the smallest coefficient from
each, leaving $m v_i+n v_j$ with $m\ge n\ge 0$ after relabeling.
This equals $(m-n)v_i+n(-v_k)$ for the remaining index $k$. The two
directions have nonnegative dot product. Adding their individual
bisector inequalities therefore gives $2q\cdot g\le |g|^2$.
The three pairs are represented by $v_1$, $v_2$ and $v_1+v_2$.

`calculate_q_gamma` evaluates the inverse-radius formula on the three
pairs returned by `gamma_cell_planes`. The strict-2D kernel converts
the resulting radii to physical wave numbers. The [3D calculation](gamma_cell.md)
shares the plane construction and uses seven pairs and a volume measure.
