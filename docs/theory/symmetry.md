# Crystal symmetry

Directly solving the electronic structure of a macroscopic solid is computationally prohibitive.
Following the description of crystals in crystallography,
we instead model the solid by periodically repeating a finite unit cell in space.

Although real crystals are finite, this idealization provides
an accurate description of their bulk properties.
The resulting translational symmetry allows us to reduce the
electronic-structure problem to a set of independent problems
within a single unit cell, one for each wave vector in the Brillouin zone (BZ).

Many crystals possess additional symmetries, such as rotations,
reflections and inversion.
These symmetries relate different wave vectors in reciprocal
space and different atom pairs in real space, allowing us to
further reduce the computational cost by considering only
symmetry-inequivalent wave vectors and atom pairs {cite:p}`CaoY25`.

## Translational symmetry

### Direct and reciprocal lattices

A crystal is invariant under translations by any Bravais
lattice vector
$$
\mathbf R=\sum_{\alpha=1}^3 n_\alpha\mathbf a_\alpha,
\qquad n_\alpha\in\mathbb Z,
$$
where $\mathbf a_\alpha$ are the primitive lattice vectors.
The corresponding primitive reciprocal lattice vectors
$\mathbf b_\alpha$ are defined by
$$
\mathbf a_\alpha\cdot\mathbf b_\beta=2\pi\delta_{\alpha\beta}.
$$
Their integer linear combinations form the reciprocal lattice.

It is often convenient to express atomic positions and wave
vectors in **fractional coordinates**, using the primitive
vectors of the direct and reciprocal lattices as the respective
bases.
Arranging the lattice vectors in columns, we define
$$
A=(\mathbf a_1,\mathbf a_2,\mathbf a_3),
\qquad
B=(\mathbf b_1,\mathbf b_2,\mathbf b_3)=2\pi A^{-{\rm T}}.
$$
The Cartesian and fractional coordinates are then related by
$$
\mathbf r=A\mathbf r_{\rm frac},
\qquad
\mathbf k=B\mathbf k_{\rm frac}.
$$
Since $B^{\rm T}A=2\pi I$, we have
$$
\mathbf k\cdot\mathbf r
=2\pi\mathbf k_{\rm frac}^{\rm T}\mathbf r_{\rm frac}.
$$
In particular, for any reciprocal lattice vector $\mathbf G$
and direct lattice vector $\mathbf R$,
$\mathbf G\cdot\mathbf R$ is an integer multiple of $2\pi$.

### Bloch's theorem

The translation operator $\hat T_{\mathbf R}$ acts on a wave function as
$$
(\hat T_{\mathbf R}\psi)(\mathbf r)
=\psi(\mathbf r-\mathbf R).
$$
The translation operators commute with one another and with
the periodic one-electron Hamiltonian.
We can therefore choose the one-electron eigenstates of the
Hamiltonian to be simultaneous eigenstates of all lattice translations.
Since the translation operators are unitary and satisfy
$\hat T_{\mathbf R_1}\hat T_{\mathbf R_2}
=\hat T_{\mathbf R_1+\mathbf R_2}$,
their eigenvalues can be written as
$$
\hat T_{\mathbf R}\psi_{n\mathbf k}
=e^{-i\mathbf k\cdot\mathbf R}\psi_{n\mathbf k},
$$
where $\mathbf k$ labels the translational symmetry of the state
and $n$ distinguishes states at the same $\mathbf k$.
Equivalently,
$$
\psi_{n\mathbf k}(\mathbf r+\mathbf R)
=e^{i\mathbf k\cdot\mathbf R}\psi_{n\mathbf k}(\mathbf r),
$$ (symmetry-bloch-theorem)
and we can thus express a Bloch state as
$\psi_{n\mathbf k}(\mathbf r)
=e^{i\mathbf k\cdot\mathbf r}u_{n\mathbf k}(\mathbf r)$,
where $u_{n\mathbf k}$ has the periodicity of the crystal.
This is **Bloch's theorem**.
For a given $\mathbf k$, we therefore need to determine the
wave function only within a single primitive cell.
Its values in all other cells follow from Eq. {eq}`symmetry-bloch-theorem`.

The wave vector $\mathbf k$, however, is not unique.
For any reciprocal lattice vector $\mathbf G$, we have
$$
e^{i(\mathbf k+\mathbf G)\cdot\mathbf R}
=e^{i\mathbf k\cdot\mathbf R},
$$
since $\mathbf G\cdot\mathbf R$ is an integer multiple of $2\pi$.
Thus $\mathbf k$ and $\mathbf k+\mathbf G$ specify the same
translation eigenvalues.
It suffices to consider wave vectors within a single primitive
cell of the reciprocal lattice, conventionally chosen to be
the **first Brillouin zone**, the Wigner–Seitz cell of the
reciprocal lattice.

For an infinite crystal, $\mathbf k$ varies continuously within the first BZ.
The evaluation of physical quantities such as the electron
density and the total energy per unit cell therefore involves
integration over the BZ.
In practice, we approximate these integrals by weighted sums
over a finite set of wave vectors.
Consider a uniform, unshifted mesh of $N_k=N_1N_2N_3$ points,
$$
\mathbf k=\sum_{\alpha=1}^3
\frac{m_\alpha}{N_\alpha}\mathbf b_\alpha,
\qquad m_\alpha=0,\ldots,N_\alpha-1.
$$
Any wave vector outside the first BZ can be folded back
into it by subtracting a suitable reciprocal lattice vector.
Since $\mathbf a_\alpha\cdot\mathbf b_\beta =2\pi\delta_{\alpha\beta}$, every mesh point satisfies
$$
e^{i\mathbf k\cdot\mathbf L}=1
$$
for any translation $\mathbf L$ of the supercell spanned by
$N_1\mathbf a_1$, $N_2\mathbf a_2$ and $N_3\mathbf a_3$.
It follows from Eq. {eq}`symmetry-bloch-theorem` that
$$
\psi_{n\mathbf k}(\mathbf r+\mathbf L)
=\psi_{n\mathbf k}(\mathbf r).
$$
Thus sampling the BZ on this mesh is equivalent to imposing
**Born–von Karman periodic boundary conditions** on a
supercell containing $N_k$ primitive cells.
The corresponding Bloch phases satisfy the orthogonality relations
$$
\begin{aligned}
\frac{1}{N_k}\sum_{\mathbf R}
e^{i(\mathbf k-\mathbf k')\cdot\mathbf R}
&=\delta_{\mathbf k,\mathbf k'},\\
\frac{1}{N_k}\sum_{\mathbf k}
e^{i\mathbf k\cdot(\mathbf R-\mathbf R')}
&=\delta_{\mathbf R,\mathbf R'}.
\end{aligned}
$$ (symmetry-phase-orthogonality)
The sums run over the $N_k$ cells of the supercell and
the $N_k$ wave vectors of the corresponding mesh, respectively.

### Translationally invariant operators

Bloch's theorem follows from the translational invariance of
the Hamiltonian. The same symmetry also constrains the matrix
representations of other operators, such as the one-particle
density operator and the Green's function.
An operator $\hat F$ is **translationally invariant** if
$\hat T_{\mathbf R}\hat F\hat T_{\mathbf R}^{-1}=\hat F$
for every lattice translation.
Its kernel $F(\mathbf r,\mathbf r')=\langle\mathbf r|\hat F|\mathbf r'\rangle$
then satisfies
$$
F(\mathbf r+\mathbf R,\mathbf r'+\mathbf R)
=F(\mathbf r,\mathbf r').
$$
Thus the kernel depends on the cell indices of its two spatial
arguments only through their relative displacement.

The same property holds for the matrix elements between
[numerical atomic orbitals](nao.md) (NAOs).
Since $|\varphi_{a\mathbf R}\rangle
=\hat T_{\mathbf R}|\varphi_{a\mathbf 0}\rangle$, we have
$$
\begin{aligned}
\langle\varphi_{a\mathbf R_1}|\hat F|
\varphi_{b\mathbf R_2}\rangle
&=\langle\varphi_{a\mathbf 0}|
\hat T_{\mathbf R_1}^{-1}\hat F\hat T_{\mathbf R_2}
|\varphi_{b\mathbf 0}\rangle\\
&=\langle\varphi_{a\mathbf 0}|\hat F|
\varphi_{b,\mathbf R_2-\mathbf R_1}\rangle\\
&=:F_{ab}(\mathbf R_2-\mathbf R_1).
\end{aligned}
$$ (symmetry-matrix-r)
It therefore suffices to place the first orbital in the
reference cell and retain only the relative cell displacement
$\mathbf R=\mathbf R_2-\mathbf R_1$.

In reciprocal space, translational invariance leads to a
block-diagonal representation of $\hat F$.
Using the [Bloch sums in the cell phase convention](nao.md#bloch-sums-and-band-coefficients),
we obtain
$$
\begin{aligned}
\langle\varphi_{a\mathbf k}|\hat F|
\varphi_{b\mathbf k'}\rangle
&=\frac{1}{N_k}\sum_{\mathbf R_1\mathbf R_2}
e^{i(\mathbf k'\cdot\mathbf R_2-\mathbf k\cdot\mathbf R_1)}
F_{ab}(\mathbf R_2-\mathbf R_1)\\
&=\frac{1}{N_k}\sum_{\mathbf R_1}
e^{i(\mathbf k'-\mathbf k)\cdot\mathbf R_1}
\sum_{\mathbf R}e^{i\mathbf k'\cdot\mathbf R}F_{ab}(\mathbf R)\\
&=\delta_{\mathbf k,\mathbf k'}F_{ab}(\mathbf k),
\end{aligned}
$$
where the last equality follows from the orthogonality of
the Bloch phases, Eq. {eq}`symmetry-phase-orthogonality`.
The real-space and reciprocal-space matrices are related by
the lattice Fourier transform,
$$
\begin{aligned}
F_{ab}(\mathbf k)
&=\sum_{\mathbf R}e^{i\mathbf k\cdot\mathbf R}F_{ab}(\mathbf R),\\
F_{ab}(\mathbf R)
&=\frac{1}{N_k}\sum_{\mathbf k}
e^{-i\mathbf k\cdot\mathbf R}F_{ab}(\mathbf k).
\end{aligned}
$$ (symmetry-lattice-fourier)

In particular, the Hamiltonian and overlap matrices are both
block diagonal in $\mathbf k$, allowing us to solve the
Kohn–Sham (KS) equation independently at each wave vector.

### Lattice Fourier transforms on uniform meshes

On the uniform mesh introduced above, we label the wave vectors
by $\mathbf m=(m_1,m_2,m_3)$ and the cells of the Born–von Karman
supercell by $\mathbf n=(n_1,n_2,n_3)$.
Since $\mathbf a_\alpha\cdot\mathbf b_\beta=2\pi\delta_{\alpha\beta}$,
we have
$$
\mathbf k_{\mathbf m}\cdot\mathbf R_{\mathbf n}
=2\pi\sum_{\alpha=1}^3\frac{m_\alpha n_\alpha}{N_\alpha}.
$$
Thus, for each pair of orbitals, Eq. {eq}`symmetry-lattice-fourier`
is a three-dimensional discrete Fourier transform.
We can evaluate it by successive one-dimensional fast Fourier
transforms (FFTs) along the three lattice directions.

Now suppose we shift all the mesh points by the same vector
$\boldsymbol\delta$.
For a given atom pair, we may choose a lattice image
$\mathbf R_{\mathbf n}+\mathbf L$ outside the supercell,
where $\mathbf L$ is a supercell translation.
Since $e^{i\mathbf k_{\mathbf m}\cdot\mathbf L}=1$, the Bloch phase becomes
$$
e^{i(\mathbf k_{\mathbf m}+\boldsymbol\delta)\cdot(\mathbf R_{\mathbf n}+\mathbf L)}
=e^{i\mathbf k_{\mathbf m}\cdot\mathbf R_{\mathbf n}}
 e^{i\boldsymbol\delta\cdot(\mathbf R_{\mathbf n}+\mathbf L)}.
$$
We can therefore use the same FFT as for the unshifted mesh
if we first multiply each real-space matrix element by the
second phase factor.
We can reduce each cell index modulo $N_\alpha$ for the FFT,
but we must evaluate the shift phase at the actual lattice image.
For the inverse transform, we first apply the inverse FFT to
the matrices on the shifted mesh and then multiply each result
by $e^{-i\boldsymbol\delta\cdot(\mathbf R_{\mathbf n}+\mathbf L)}$.

The common shift cancels in the momentum transfer
$\mathbf q=(\mathbf k'+\boldsymbol\delta)-(\mathbf k+\boldsymbol\delta)
=\mathbf k'-\mathbf k$.
Thus the $\mathbf q$ mesh is unshifted.
For example, we transform the density response $\chi_0$ from
$\mathbf R$ to $\mathbf q$ with the phase $e^{i\mathbf q\cdot\mathbf R}$.
For the inverse transform of the bare and screened Coulomb
interactions, the corresponding factor is
$e^{-i\mathbf q\cdot\mathbf R}/N_q$, where $N_q$ is the number
of points on the full $\mathbf q$ mesh.

## Space-group symmetry

Although translational symmetry allows us to solve the KS
equation independently at each $\mathbf k$,
the solutions at different wave vectors may be related by other symmetries of the crystal.

### Symmetry operations

The set of all spatial symmetry operations that leave a crystal
unchanged forms its **space group** {cite:p}`DresselhausMS08`.
In addition to lattice translations, these operations may
include rotations, reflections, inversion and their
combinations with translations.

We denote a space-group operation by $g=\{W|\mathbf t\}$
(Seitz notation), where $W$ is an orthogonal transformation
in Cartesian coordinates and $\mathbf t$ is a translation vector.
We adopt the active convention, in which the operation moves
points and transforms wave functions while the coordinate axes
remain fixed. Its actions on a position vector and a scalar
wave function are, respectively,
$$
\begin{aligned}
g\mathbf r&=W\mathbf r+\mathbf t,\\
(\hat g\psi)(\mathbf r)
&=\psi(g^{-1}\mathbf r)
=\psi\big(W^{-1}(\mathbf r-\mathbf t)\big).
\end{aligned}
$$ (symmetry-operation)
The inverse in the second expression ensures that the value
of the original function at $\mathbf r$ is carried to the
transformed position $g\mathbf r$.
Since the operation preserves the volume element, $\hat g$ is unitary.

The composition and inverse of space-group operations are
$$
\begin{aligned}
\{W_1|\mathbf t_1\}\{W_2|\mathbf t_2\}
&=\{W_1W_2|W_1\mathbf t_2+\mathbf t_1\},\\
\{W|\mathbf t\}^{-1}
&=\{W^{-1}|-W^{-1}\mathbf t\}.
\end{aligned}
$$
In particular, for a pure lattice translation $\{I|\mathbf R\}$, we have
$$
g\{I|\mathbf R\}g^{-1}=\{I|W\mathbf R\}.
$$
Since $W\mathbf R$ is again a lattice vector, the lattice
translations form a normal subgroup of the space group.
The distinct orthogonal transformations $W$ of all space-group
operations form the **point group** of the crystal.

Symmetry operations are commonly specified in fractional
coordinates, whereas the rotation of atomic orbitals is most
conveniently formulated in Cartesian coordinates.
Substituting $\mathbf r=A\mathbf r_{\rm frac}$ into
Eq. {eq}`symmetry-operation`, we obtain
$$
W=AW_{\rm frac}A^{-1},
\qquad
\mathbf t=A\mathbf t_{\rm frac}.
$$ (symmetry-cartesian)
The matrix $W_{\rm frac}$ maps lattice vectors to lattice vectors
and has integer entries and determinant $\pm1$.
Although $W^{\rm T}W=I$, the corresponding matrix in fractional
coordinates satisfies
$$
W_{\rm frac}^{\rm T}(A^{\rm T}A)W_{\rm frac}=A^{\rm T}A,
$$
where $A^{\rm T}A$ is the metric tensor of the direct lattice.
Thus $W_{\rm frac}$ need not be orthogonal in the ordinary
Euclidean sense.

### Symmetry-equivalent atoms and wave vectors

A space-group operation $g=\{W|\mathbf t\}$ maps each atom $I$
in the reference cell to a symmetry-equivalent atom $I'$,
possibly in a different cell,
$$
g\boldsymbol\tau_I
=W\boldsymbol\tau_I+\mathbf t
=\boldsymbol\tau_{I'}+\mathbf L_I,
$$ (symmetry-atom-map)
where $\boldsymbol\tau_{I'}$ is the position of atom $I'$
in the reference cell and $\mathbf L_I$ is the lattice vector
specifying the cell containing the image of atom $I$.
For an atom in an arbitrary cell $\mathbf R$, we thus have
$$
g(\boldsymbol\tau_I+\mathbf R)
=\boldsymbol\tau_{I'}+W\mathbf R+\mathbf L_I.
$$
Both the atom mapping $I\to I'$ and the cell shift
$\mathbf L_I$ depend on $g$.

How does the same operation transform a Bloch state?
Since the wave vector is determined by the translation
eigenvalues, we examine the action of a lattice translation
on $\hat g\psi_{n\mathbf k}$.
Using the composition rule for space-group operations, we have
$$
\hat T_{\mathbf R}\hat g =\hat g\hat T_{W^{-1}\mathbf R}.
$$
Applying both sides to $\psi_{n\mathbf k}$ gives
$$
\begin{aligned}
\hat T_{\mathbf R}\hat g\psi_{n\mathbf k}
&=\hat g\hat T_{W^{-1}\mathbf R}\psi_{n\mathbf k}\\
&=e^{-i\mathbf k\cdot W^{-1}\mathbf R}\hat g\psi_{n\mathbf k}\\
&=e^{-i(W^{-{\rm T}}\mathbf k)\cdot\mathbf R}
\hat g\psi_{n\mathbf k}.
\end{aligned}
$$
Thus $\hat g\psi_{n\mathbf k}$ is a Bloch state with wave
vector $W^{-{\rm T}}\mathbf k$. We choose its representative
$\mathbf k'$ in the first BZ such that
$$
W^{-{\rm T}}\mathbf k=\mathbf k'+\mathbf G,
$$ (symmetry-k-map)
where $\mathbf G$ is a reciprocal lattice vector.
$\mathbf k$ and $\mathbf k'$ are thus called symmetry-equivalent wave vectors.
Only the point-group operation $W$ determines the transformed
wave vector, although the translation $\mathbf t$ also affects
the transformed wave function.

In Cartesian coordinates, $W^{-{\rm T}}=W$.
In fractional coordinates, Eq. {eq}`symmetry-k-map` instead reads
$$
W_{\rm frac}^{-{\rm T}}\mathbf k_{\rm frac}
=\mathbf k'_{\rm frac}+\mathbf G_{\rm frac}.
$$
The inverse transpose follows from the invariance of the
Bloch phase under simultaneous transformations of the direct
and reciprocal lattice vectors,
$$
(W_{\rm frac}^{-{\rm T}}\mathbf k_{\rm frac})^{\rm T}
(W_{\rm frac}\mathbf R_{\rm frac})
=\mathbf k_{\rm frac}^{\rm T}\mathbf R_{\rm frac}.
$$

If the Hamiltonian is invariant under $\hat g$, then
$$
\hat H\hat g\psi_{n\mathbf k}
=\hat g\hat H\psi_{n\mathbf k}
=\epsilon_{n\mathbf k}\hat g\psi_{n\mathbf k}.
$$
Thus $\hat g\psi_{n\mathbf k}$ is an eigenstate of the
Hamiltonian at $\mathbf k'$ with the same energy $\epsilon_{n\mathbf k}$.
It therefore suffices to solve the KS equation at one
representative of each set of symmetry-equivalent wave vectors.

### Stars and little groups

Let $\mathcal G$ denote the group of spatial symmetries of
the Hamiltonian.
The set of distinct wave vectors in the first BZ that are
symmetry equivalent to $\mathbf K$ forms its **star**,
denoted by $\star(\mathbf K)$.
The operations that map $\mathbf K$ back to itself, possibly
up to a reciprocal lattice vector, form its **little group**,
$$
\mathcal G_{\mathbf K}
=\left\{g=\{W|\mathbf t\}\in\mathcal G:
W^{-{\rm T}}\mathbf K=\mathbf K+\mathbf G
\text{ for some }\mathbf G\right\}.
$$
Two operations $g_1$ and $g_2$ map $\mathbf K$ to the
same member of its star if and only if $g_2^{-1}g_1$ belongs to
$\mathcal G_{\mathbf K}$.
For example, every spatial symmetry operation leaves the
$\Gamma$ point $\mathbf k=\mathbf 0$ unchanged, so its star
contains only one member.
For a finite BZ mesh, we consider only symmetry operations that map the mesh onto itself.
Selecting one representative $\mathbf K$ from each star
gives the **irreducible Brillouin zone** (IBZ) mesh.

## Symmetry transformations in atom-centered bases

Although the band energies are identical at symmetry-equivalent
wave vectors, the corresponding Hamiltonian matrices generally
differ.
Similarly, in real space, matrix blocks associated with
symmetry-equivalent atom pairs need not be identical.
To reconstruct one from the other, we first need to establish
how space-group operations transform the basis functions
{cite:p}`ZhangZ22,CaoY25`.

### Transformation of atom-centered basis functions

A space-group operation transforms both the center of an NAO and its orientation.
The former is given by Eq. {eq}`symmetry-atom-map`.
Since the operation preserves distances, the radial part
remains unchanged, and we need only consider the transformation
of the spherical harmonics about the atomic center.

For a proper rotation $W$, the transformation of the complex
spherical harmonics $Y_{lm}$ is given by the **Wigner $D$ matrix**
{cite:p}`RoseME57`,
$$
Y_{lm}(W^{-1}\hat{\mathbf x})
=\sum_{m'=-l}^l
Y_{lm'}(\hat{\mathbf x})D^l_{m'm}(W),
$$
where $\hat{\mathbf x}$ is a unit vector relative to the
atomic center.
The matrix $D^l(W)$ is unitary and mixes only harmonics
with the same angular momentum $l$.

Writing the Cartesian rotation matrix $W$ in terms of
Euler angles as $W=R_z(\alpha)R_y(\beta)R_z(\gamma)$, we have
$$
\begin{aligned}
D^l_{m'm}(W)
&=\langle lm'|
e^{-i\alpha\hat L_z}e^{-i\beta\hat L_y}e^{-i\gamma\hat L_z}
|lm\rangle\\
&=e^{-im'\alpha}d^l_{m'm}(\beta)e^{-im\gamma},
\end{aligned}
$$
where $d^l_{m'm}(\beta)=\langle lm'|e^{-i\beta\hat L_y}|lm\rangle$
is the Wigner small $d$ matrix.
Here $R_z$ and $R_y$ rotate vectors about fixed Cartesian axes.

An improper operation has $\det W=-1$ and can be decomposed
into inversion and the proper rotation $-W$.
Since $Y_{lm}(-\hat{\mathbf x})=(-1)^lY_{lm}(\hat{\mathbf x})$,
its representation is
$$
D^l(W)=(-1)^lD^l(-W),
\qquad \det W=-1.
$$

Electronic-structure programs commonly use
real spherical harmonics
$\mathcal Y_{lm}$ instead of complex ones.
For each $l$, we define the unitary change of basis $U^l$ by
$$
\mathcal Y_{lm}
=\sum_{m'}Y_{lm'}U^l_{m'm},
\qquad
U^l_{m'm}:=\langle Y_{lm'}|\mathcal Y_{lm}\rangle.
$$
Applying the rotation to this expansion and transforming back
to real spherical harmonics gives {cite:p}`BlancoMA97`
$$
\begin{aligned}
\mathcal Y_{lm}(W^{-1}\hat{\mathbf x})
&=\sum_{m'}\mathcal Y_{lm'}(\hat{\mathbf x})T^l_{m'm}(W),\\
T^l(W)&=(U^l)^\dagger D^l(W)U^l.
\end{aligned}
$$ (symmetry-rsh)
The matrices $T^l(W)$ are real and orthogonal.
Different electronic-structure programs may adopt different
signs and orderings of the real spherical harmonics.
These conventions enter the rotation matrices through $U^l$.

For example, consider a rotation by $\pi/2$ about the $z$ axis,
taking $(x,y,z)$ to $(-y,x,z)$.
Choosing the angular parts of $(p_x,p_y,p_z)$ proportional
to $(x,y,z)/r$, we obtain
$p_x\to p_y$, $p_y\to-p_x$ and $p_z\to p_z$.
In the ordered basis $(p_x,p_y,p_z)$, we therefore have
$$
T^1(W)=
\begin{pmatrix}
0&-1&0\\
1&0&0\\
0&0&1
\end{pmatrix}.
$$
Each column gives the expansion coefficients of the transformed
orbital in the original angular basis.
In the complex basis ordered by $m=-1,0,1$, the same rotation
is represented by $D^1(W)=\operatorname{diag}(i,1,-i)$.

We now apply Eq. {eq}`symmetry-rsh` to a real NAO
$\varphi_{Ii\mathbf R}$ with $i=(\kappa,l,m)$.
Under $g=\{W|\mathbf t\}$, its center moves from
$\boldsymbol\tau_I+\mathbf R$ to
$\boldsymbol\tau_{I'}+W\mathbf R+\mathbf L_I$.
The displacement from the original center in the transformed
wave function is
$$
\begin{aligned}
g^{-1}\mathbf r-\boldsymbol\tau_I-\mathbf R
&=W^{-1}\big[
\mathbf r-(W\boldsymbol\tau_I+\mathbf t)-W\mathbf R
\big]\\
&=W^{-1}\big[
\mathbf r-\boldsymbol\tau_{I'}-W\mathbf R-\mathbf L_I
\big].
\end{aligned}
$$
Since $W$ preserves lengths, the radial function remains
unchanged, while the angular part transforms according to
Eq. {eq}`symmetry-rsh`.

Assuming identical basis sets on symmetry-equivalent atoms,
we obtain
$$
\hat g|\varphi_{Ii\mathbf R}\rangle
=\sum_{i'}
|\varphi_{I'i',W\mathbf R+\mathbf L_I}\rangle
[T_I(W)]_{i'i},
$$ (symmetry-nao)
where the atomic rotation matrix is
$$
[T_I(W)]_{i'i}
=\delta_{\kappa'\kappa}\delta_{l'l}T^l_{m'm}(W).
$$
It consists of one angular block for each radial function
and angular momentum shell on atom $I$.

The same construction applies to the real auxiliary basis
functions (ABFs) used in the [resolution of identity](ri.md) (RI).
We denote their atomic rotation matrices by $T_I^{\rm aux}(W)$.
The NAO and ABF rotation matrices generally have different
dimensions because the two bases contain different sets of shells.

### Operator matrices in real space

Consider a translationally invariant one-electron operator
$\hat F$ that is also invariant under $\hat g$,
$$
\hat g\hat F\hat g^{-1}=\hat F.
$$
Using the unitarity of $\hat g$ and the invariance of $\hat F$, we obtain
$$
\begin{aligned}
\langle\varphi_a|\hat F|\varphi_b\rangle
&=\langle\hat g\varphi_a| \hat g\hat F\hat g^{-1}|\hat g\varphi_b\rangle =\langle\hat g\varphi_a|\hat F|\hat g\varphi_b\rangle.
\end{aligned}
$$ (symmetry-invariance)
We group the matrix elements in Eq. {eq}`symmetry-matrix-r`
into atomic blocks,
$$
[F_{IJ}(\mathbf R)]_{ij}
:=\langle\varphi_{Ii\mathbf 0}|\hat F|
\varphi_{Jj\mathbf R}\rangle.
$$
The operation $g$ maps the two atomic centers according to
$$
(I,\mathbf 0),(J,\mathbf R)
\longrightarrow
(I',\mathbf L_I),(J',W\mathbf R+\mathbf L_J).
$$
Translating both centers by $-\mathbf L_I$ places the first
in the reference cell and leaves the second in cell
$$
\mathbf R'=W\mathbf R+\mathbf L_J-\mathbf L_I.
$$ (symmetry-pair-map)
The transformed cell displacement $\mathbf R'$ depends on
both atoms of the pair.
Consequently, different atomic blocks of $F(\mathbf R)$ may
be mapped to different lattice displacements.
In contrast, the interatomic displacement transforms simply as
$$
\boldsymbol\tau_{J'}+\mathbf R'-\boldsymbol\tau_{I'}
=W(\boldsymbol\tau_J+\mathbf R-\boldsymbol\tau_I).
$$

Substituting Eq. {eq}`symmetry-nao` into
Eq. {eq}`symmetry-invariance` gives
$$
F_{IJ}(\mathbf R)
=T_I^\dagger(W)F_{I'J'}(\mathbf R')T_J(W).
$$
Using the unitarity of the atomic rotation matrices, we obtain
the forward transformation
$$
F_{I'J'}(\mathbf R')
=T_I(W)F_{IJ}(\mathbf R)T_J^\dagger(W).
$$ (symmetry-operator-r)
This relation allows us to reconstruct matrix blocks on
symmetry-equivalent atom pairs from a single representative.

The same argument extends to two-electron operators.
Since the Coulomb interaction depends only on the distance
between the two electrons, it is invariant under a simultaneous
symmetry operation on both coordinates.
The two-electron product states $|ac\rangle$ therefore transform
under $\hat g\otimes\hat g$.

Temporarily including the cell labels in the atomic indices,
we group the electron repulsion integrals (ERIs) in
Eq. {eq}`four-center-eri` into blocks $\mathcal V_{IK,JL}$
with row indices $(i,k)$ on atoms $(I,K)$ and column indices
$(j,l)$ on atoms $(J,L)$,
$$
[\mathcal V_{IK,JL}]_{ik,jl}
:=\langle Ii,Kk|\hat v|Jj,Ll\rangle.
$$
Applying Eq. {eq}`symmetry-nao` to each orbital gives
$$
\mathcal V_{I'K',J'L'}
=(T_I\otimes T_K)\mathcal V_{IK,JL}
(T_J\otimes T_L)^\dagger,
$$ (symmetry-eri-r)
where each atomic center transforms according to
Eq. {eq}`symmetry-atom-map` with its cell translation included.

In the RI representation, the Coulomb matrix
$V_{\mu\nu}=(P_\mu|P_\nu)$ instead has only two basis indices.
Its atomic blocks therefore transform according to
Eq. {eq}`symmetry-operator-r` with the NAO rotations replaced
by $T_I^{\rm aux}$ and $T_J^{\rm aux}$.
For operations preserving the electronic state, the screened
Coulomb matrix $W$ obeys the same transformation law at each
frequency.

### Transformation of Bloch sums

The transformation of a Bloch sum introduces an additional
phase that depends on the Bloch phase convention.
To accommodate different conventions, we write
$$
|\varphi_{Ii\mathbf k}\rangle
=\frac{1}{\sqrt{N_k}}\sum_{\mathbf R}
e^{i\zeta\mathbf k\cdot(\mathbf R+b\boldsymbol\tau_I)}
|\varphi_{Ii\mathbf R}\rangle,
\qquad
\zeta=\pm1,\quad b=0,1.
$$ (symmetry-bloch-sum)
Here $b=0$ and $b=1$ correspond to the **cell phase convention**
and the **orbital-center phase convention**, respectively.
Unless otherwise specified, we use $(\zeta,b)=(1,0)$,
as in the [definition of NAO Bloch sums](nao.md#bloch-sums-and-band-coefficients).

Applying Eq. {eq}`symmetry-nao` to the Bloch sum gives
$$
\begin{aligned}
\hat g|\varphi_{Ii\mathbf k}\rangle
=&\frac{1}{\sqrt{N_k}}\sum_{\mathbf R}
e^{i\zeta\mathbf k\cdot(\mathbf R+b\boldsymbol\tau_I)}\\
&\quad{}\times\sum_{i'}
|\varphi_{I'i',W\mathbf R+\mathbf L_I}\rangle
[T_I(W)]_{i'i}.
\end{aligned}
$$
To express the result in terms of Bloch sums at $\mathbf k'$,
we change the summation variable to $\mathbf R'=W\mathbf R+\mathbf L_I$.
Using Eq. {eq}`symmetry-k-map`, we obtain
$$
\begin{aligned}
e^{i\zeta\mathbf k\cdot\mathbf R}
&=e^{i\zeta(\mathbf k'+\mathbf G)\cdot(\mathbf R'-\mathbf L_I)}\\
&=e^{i\zeta\mathbf k'\cdot\mathbf R'} e^{-i\zeta\mathbf k'\cdot\mathbf L_I},
\end{aligned}
$$
since $\mathbf R'-\mathbf L_I$ is a lattice vector.
Factoring out the Bloch phase
$e^{i\zeta\mathbf k'\cdot(\mathbf R'+b\boldsymbol\tau_{I'})}$
leaves an atom-dependent factor
$$
P_I(g,\mathbf k)
:=\exp\left\{-i\zeta\left[
\mathbf k'\cdot\mathbf L_I
+b\big(\mathbf k'\cdot\boldsymbol\tau_{I'}
-\mathbf k\cdot\boldsymbol\tau_I\big)
\right]\right\}.
$$ (symmetry-bloch-phase)

Collecting the orbital and phase transformations, we obtain
$$
\hat g|\varphi_{a\mathbf k}\rangle
=\sum_{a'}|\varphi_{a'\mathbf k'}\rangle
M_{a'a}(g,\mathbf k),
$$ (symmetry-bloch-transform)
where $a=(I,i)$ and $a'=(I',i')$.
For each atom $I$, the only nonzero block in the corresponding
block column of $M$ is
$$
M_{I'I}(g,\mathbf k)=P_I(g,\mathbf k)T_I(W).
$$ (symmetry-matrix-m)
The transformation matrix $M$ is unitary because it consists
of an atom permutation, orthogonal shell rotations and phase
factors of unit magnitude.
It contains the expansion coefficients of the transformed
Bloch sums, not the matrix elements of $\hat g$ between them.
Indeed, for a nonorthogonal basis,
$$
\langle\varphi_{a'\mathbf k'}|\hat g|
\varphi_{a\mathbf k}\rangle
=[S(\mathbf k')M(g,\mathbf k)]_{a'a}.
$$

In the positive cell phase convention, Eq. {eq}`symmetry-bloch-phase`
reduces to {cite:p}`CaoY25`
$$
P_I(g,\mathbf k)=e^{-i\mathbf k'\cdot\mathbf L_I}.
$$
For example, in one dimension, inversion takes an atom at
fractional coordinate $1/2$ to its image at $-1/2$, giving
$L_I=-1$.
For $k=1/4\to k'=-1/4$ in fractional coordinates,
even the Bloch sum of an $s$ orbital acquires a phase
$P_I=e^{-2\pi i k'L_I}=-i$.
From Eq. {eq}`symmetry-bloch-sum`, shifting $\mathbf k$ by
a reciprocal lattice vector $\mathbf G$ multiplies the Bloch
sum on atom $I$ by $e^{i\zeta b\mathbf G\cdot\boldsymbol\tau_I}$.
To represent the same wave function, the expansion coefficients
must acquire the inverse phase,
$$
c_n^{Ii}(\mathbf k+\mathbf G)
=Q_I(\mathbf G)c_n^{Ii}(\mathbf k),
\qquad
Q_I(\mathbf G):=e^{-i\zeta b\mathbf G\cdot\boldsymbol\tau_I}.
$$ (symmetry-reciprocal-phase)
In the cell phase convention, $Q_I=1$ for all atoms.

In the orbital-center phase convention ($b=1$),
Eqs. {eq}`symmetry-atom-map` and {eq}`symmetry-k-map` give
$$
P_I(g,\mathbf k)
=e^{-i\zeta(W^{-{\rm T}}\mathbf k)\cdot\mathbf t} Q_{I'}^*(\mathbf G).
$$
The first factor is common to all atoms and cancels in the
transformation of operator matrices at a fixed wave vector.
The second arises from folding $\mathbf k'+\mathbf G$
back to $\mathbf k'$ in the first BZ.

### Operator matrices in reciprocal space

In the Bloch basis, substituting Eq. {eq}`symmetry-bloch-transform`
into Eq. {eq}`symmetry-invariance` gives
$$
F(\mathbf k)
=M^\dagger(g,\mathbf k)F(\mathbf k')M(g,\mathbf k).
$$
The forward transformation is therefore
$$
F(\mathbf k')
=M(g,\mathbf k)F(\mathbf k)M^\dagger(g,\mathbf k).
$$ (symmetry-operator-k)
Unlike Eq. {eq}`symmetry-operator-r`, which relates individual
atomic blocks at possibly different lattice displacements,
Eq. {eq}`symmetry-operator-k` relates the entire matrices at
two symmetry-equivalent wave vectors.

The two transformation laws are connected by the lattice
Fourier transform.
For the general Bloch convention in Eq. {eq}`symmetry-bloch-sum`,
the matrix elements between Bloch sums acquire an additional
phase from the difference between the two atomic positions,
$$
F_{IJ}(\mathbf k)
=e^{i\zeta b\mathbf k\cdot(\boldsymbol\tau_J-\boldsymbol\tau_I)}
\sum_{\mathbf R}e^{i\zeta\mathbf k\cdot\mathbf R}F_{IJ}(\mathbf R).
$$ (symmetry-general-fourier)
Here the second orbital carries the lattice translation
$\mathbf R$, as in Eq. {eq}`symmetry-matrix-r`.
Translating the first orbital instead replaces $\mathbf R$
by $-\mathbf R$ and reverses the sign of the lattice Fourier
exponent without changing the Bloch phase convention.

In the positive cell phase convention, substituting
Eqs. {eq}`symmetry-pair-map` and {eq}`symmetry-operator-r`
gives
$$
\begin{aligned}
F_{I'J'}(\mathbf k')
&=\sum_{\mathbf R}
e^{i\mathbf k'\cdot(W\mathbf R+\mathbf L_J-\mathbf L_I)}
T_I F_{IJ}(\mathbf R)T_J^\dagger\\
&=e^{-i\mathbf k'\cdot\mathbf L_I}
T_I F_{IJ}(\mathbf k)T_J^\dagger
e^{i\mathbf k'\cdot\mathbf L_J}.
\end{aligned}
$$
Here we have used $e^{i\mathbf k'\cdot W\mathbf R}=e^{i\mathbf k\cdot\mathbf R}$,
which follows from Eq. {eq}`symmetry-k-map`.
The difference of the cell shifts in real space thus gives
rise to the phase factors $P_I$ and $P_J^*$ in
Eq. {eq}`symmetry-operator-k`.

For the two-electron matrix in a product basis of Bloch sums,
we label its four wave vectors in the same order as the
orbital indices in $\langle ac|\hat v|bd\rangle$.
Simultaneous translation of both electrons imposes momentum
conservation,
$$
\mathbf k_a+\mathbf k_c
=\mathbf k_b+\mathbf k_d+\mathbf G.
$$
Under a space-group operation, all four wave vectors transform
according to Eq. {eq}`symmetry-k-map`.
Writing $M_a=M(g,\mathbf k_a)$ and similarly for the other
three wave vectors, the reciprocal-space counterpart of
Eq. {eq}`symmetry-eri-r` is
$$
\begin{aligned}
&\mathcal V(\mathbf k_a',\mathbf k_c';\mathbf k_b',\mathbf k_d')\\
&\qquad=(M_a\otimes M_c)
\mathcal V(\mathbf k_a,\mathbf k_c;\mathbf k_b,\mathbf k_d)
(M_b\otimes M_d)^\dagger.
\end{aligned}
$$

In the RI formulation, we express the ERI as the Coulomb
integral $(\rho_{ba}|\rho_{cd})$ between two orbital pair
densities, as in Eq. {eq}`eri-ri-general`.
Momentum conservation implies that the two pair densities
carry the same momentum transfer up to a reciprocal lattice vector,
$$
\mathbf q=\mathbf k_a-\mathbf k_b
=\mathbf k_d-\mathbf k_c+\mathbf G.
$$
The corresponding Coulomb matrix in the auxiliary basis
therefore transforms according to Eq. {eq}`symmetry-operator-k`,
$$
V(\mathbf q')
=M^{\rm aux}(g,\mathbf q)V(\mathbf q)
[M^{\rm aux}(g,\mathbf q)]^\dagger,
$$ (symmetry-coulomb-k)
where $M^{\rm aux}$ is obtained from Eq. {eq}`symmetry-matrix-m`
by replacing $T_I$ with $T_I^{\rm aux}$.

## Exploiting space-group symmetry

The transformation laws derived above allow us to restrict
calculations in reciprocal space to symmetry-inequivalent
wave vectors and those in real space to symmetry-inequivalent
atom pairs.
In both cases, we can reconstruct the remaining matrices or
matrix blocks from their representatives.

### Brillouin-zone reduction

For a symmetry-invariant scalar $F(\mathbf k)$, such as
a band energy, all members of a star contribute equally
to the BZ average on a uniform mesh.
Grouping the wave vectors by their stars, we obtain
$$
\frac{1}{N_k}\sum_{\mathbf k\in{\rm BZ}}F(\mathbf k)
=\sum_{\mathbf K\in{\rm IBZ}}w_{\mathbf K}F(\mathbf K),
\qquad
w_{\mathbf K}=\frac{|\star(\mathbf K)|}{N_k}.
$$ (symmetry-scalar-sum)
Since the stars partition the full mesh,
$\sum_{\mathbf K}w_{\mathbf K}=1$.

For an operator matrix, however, the individual elements
generally differ across a star.
We must therefore account for the transformation in
Eq. {eq}`symmetry-operator-k` when evaluating the BZ sum.
Let $g_{\mathbf k}$ be an operation taking the representative
$\mathbf K$ to the member $\mathbf k$, and write
$M_{\mathbf k}=M(g_{\mathbf k},\mathbf K)$.
The choice of $g_{\mathbf k}$ need not be unique.
Two such operations differ by an operation in the little
group of $\mathbf K$, under which $F(\mathbf K)$ is invariant.
They therefore give the same reconstructed matrix.

Substituting Eq. {eq}`symmetry-operator-k` into the inverse
lattice Fourier transform in Eq. {eq}`symmetry-lattice-fourier` gives
$$
F(\mathbf R)
=\frac{1}{N_k}\sum_{\mathbf K\in{\rm IBZ}}
\sum_{\mathbf k\in\star(\mathbf K)}
e^{-i\mathbf k\cdot\mathbf R}
M_{\mathbf k}F(\mathbf K)M_{\mathbf k}^\dagger.
$$ (symmetry-fourier-sum)
Each member contributes its own matrix transformation and
Fourier phase.
We can evaluate the sum directly from the representatives,
without storing the reconstructed matrices on the full mesh.

Even when the matrix elements are identical across a star,
the Fourier phases can differ.
Consider a one-dimensional mesh $0,\frac14,\frac12,-\frac14$
in fractional coordinates.
Under inversion, the three stars are $\{0\}$, $\{\frac12\}$
and $\{\frac14,-\frac14\}$, with weights $\frac14$, $\frac14$
and $\frac12$, respectively.

For a displacement of one cell, the inverse Fourier phase is
$e^{-2\pi i k}$.
If a matrix element has the same value $F$ at $k=\pm\frac14$,
the contribution of this pair is
$$
\frac14\left(e^{-i\pi/2}F+e^{i\pi/2}F\right)=0.
$$
Using the star weight with the phase at $k=\frac14$ alone
would instead give $-iF/2$.

### Irreducible real-space sectors

For a uniform, unshifted BZ mesh, the symmetry operations
preserving the mesh are precisely those whose rotational
parts preserve the Born–von Karman supercell lattice.
We can therefore use the same operations to group the
ordered atom pairs $(I,J,\mathbf R)$ into stars of symmetry-equivalent pairs.
If the transformed displacement $\mathbf R'$ in
Eq. {eq}`symmetry-pair-map` lies outside the supercell,
we fold it back by subtracting a supercell translation.
The **irreducible real-space sector** contains one representative
of each such star {cite:p}`CaoY25`.

We construct the sector by successively selecting an unassigned
pair as a representative and generating its star.
For each distinct member, we record one operation mapping
the representative to it.

We then evaluate the required matrix blocks only for the
representatives and reconstruct the remaining blocks using
Eq. {eq}`symmetry-operator-r`.

For a Hermitian operator, we can additionally exploit
$$
F_{JI}(-\mathbf R)=F_{IJ}^\dagger(\mathbf R).
$$
This relation follows from Hermiticity and translational
invariance, independently of whether a space-group operation
relates the two ordered pairs.

Unlike BZ reduction, real-space sector reduction can be effective
even in a $\Gamma$-only calculation.
Consider silicon in the diamond structure.
Inversion about the midpoint of the bond between the two
atoms in the primitive cell interchanges them.
With $\Gamma$-only sampling, the supercell contains just one
primitive cell, and the four ordered atom pairs form two stars,
$$
\{(1,1),(2,2)\},\qquad \{(1,2),(2,1)\}.
$$
Thus only two of the four atomic blocks need to be evaluated
independently {cite:p}`CaoY25`.

### Bloch states and density matrices

Both the Hamiltonian and overlap matrices obey
Eq. {eq}`symmetry-operator-k`.
Consequently, if $c_n(\mathbf k)$ solves the generalized
KS eigenvalue equation, then
$$
\begin{aligned}
H(\mathbf k')M(g,\mathbf k)c_n(\mathbf k)
&=M(g,\mathbf k)H(\mathbf k)c_n(\mathbf k)\\
&=\epsilon_{n\mathbf k}
S(\mathbf k')M(g,\mathbf k)c_n(\mathbf k).
\end{aligned}
$$
Moreover, since
$$
M^\dagger(g,\mathbf k)S(\mathbf k')M(g,\mathbf k)
=S(\mathbf k),
$$
the transformed states remain orthonormal.
We can therefore obtain a complete set of KS eigenstates
at $\mathbf k'$ without solving the KS equation again.

For a nondegenerate band, the transformed coefficients and
those obtained by independent diagonalization at $\mathbf k'$
can differ only by a phase,
$$
c_n(\mathbf k')=e^{i\theta_n}M(g,\mathbf k)c_n(\mathbf k).
$$ (symmetry-band-coeff)
For degenerate bands, the two sets of eigenvectors can instead
differ by a unitary transformation within the degenerate subspace.

If the band coefficients are stored in a matrix $C$ with
bands in rows and orbitals in columns,
$C_{na}(\mathbf k)=c_n^a(\mathbf k)$, choosing the transformed
states themselves as the basis at $\mathbf k'$ gives
$$
C(\mathbf k')=C(\mathbf k)M^{\rm T}(g,\mathbf k).
$$
The transpose, rather than the Hermitian conjugate, follows
from arranging the coefficient vectors as rows.

The density matrix, however, is independent of the choice
of eigenvectors within equally occupied subspaces.
To see this, we write the density matrix as in
Eq. {eq}`exx-density-matrix-k`, suppressing the spin index,
$$
D(\mathbf k)
=\sum_n f_{n\mathbf k}c_n(\mathbf k)c_n^\dagger(\mathbf k).
$$
For a nondegenerate band, the arbitrary phase in
Eq. {eq}`symmetry-band-coeff` cancels in the outer product.
For a degenerate subspace with common occupation $f$,
let $X$ collect the coefficient vectors as columns.
Any unitary mixing $U$ leaves its contribution unchanged,
$$
f(XU)(XU)^\dagger=fXX^\dagger.
$$
Thus, provided that the occupations respect the symmetry,
we obtain {cite:p}`CaoY25`
$$
D(\mathbf k')
=M(g,\mathbf k)D(\mathbf k)M^\dagger(g,\mathbf k).
$$ (symmetry-density-k)

The noninteracting Green's function in Eq. {eq}`rpa-green-k`
has the same expansion, with the occupations replaced by
the band weights $g_{n\mathbf k}(i\tau)$.
Since these weights depend only on the band energies and
occupations, we likewise obtain
$$
G^0(\mathbf k',i\tau)
=M(g,\mathbf k)G^0(\mathbf k,i\tau)M^\dagger(g,\mathbf k).
$$ (symmetry-green-k)
The corresponding real-space density matrix and Green's function
obey Eq. {eq}`symmetry-operator-r`.

Note that $D$ and $G^0$ contain expansion coefficients
of the corresponding kernels, whereas $H$ and $S$ contain
matrix elements between Bloch sums.
Despite this distinction in a nonorthogonal basis, both
types of matrices obey the same transformation laws because
$M$ is unitary.

### RI coefficients

In the [RI-LVL approximation](ri.md#local-approximation-to-ri-v),
we can reduce the storage of RI coefficients by retaining
only those for symmetry-inequivalent atom pairs and
reconstructing the others as needed {cite:p}`CaoY25`.

For real NAOs, a spatial symmetry operation acts on an
orbital pair density according to
$$
\hat g(\varphi_a\varphi_b)
=(\hat g\varphi_a)(\hat g\varphi_b).
$$
The orbital pair therefore transforms with the tensor product
of the two NAO rotation matrices, while its auxiliary-basis
expansion transforms with the ABF rotation matrix.

Consider the center-resolved RI-LVL coefficients in
Eq. {eq}`exx-ri-lvl-expansion`.
For an orbital pair on atoms $I$ and $J$, we arrange the
coefficients on atom $I$ into a matrix with auxiliary indices
in rows and orbital pairs in columns,
$$
[\tilde C_{IJ}(\mathbf R)]_{\mu,ij}
:=\tilde C^\mu_{Ii,Jj}(\mathbf R),
\qquad \mu\in I.
$$
Under a space-group operation, the local fitting space on
the two centers is mapped onto that of the transformed pair.
Since the Coulomb metric is invariant, the fitting residual
$\delta\rho$ satisfies
$$
(\hat g\delta\rho|\hat g\delta\rho)
=(\delta\rho|\delta\rho).
$$
Thus, if the fit is unique, transforming the fitted pair
density is equivalent to fitting the transformed pair density.
In the former case, we rotate the auxiliary functions;
in the latter, we rotate the two NAOs.
Equating the resulting expansion coefficients gives
$$
T_I^{\rm aux}\tilde C_{IJ}(\mathbf R)
=\tilde C_{I'J'}(\mathbf R')(T_I\otimes T_J),
$$
where $\mathbf R'$ is given by Eq. {eq}`symmetry-pair-map`.
Using the orthogonality of the NAO rotations, we obtain
{cite:p}`CaoY25`
$$
\tilde C_{I'J'}(\mathbf R')
=T_I^{\rm aux}\tilde C_{IJ}(\mathbf R)
(T_I\otimes T_J)^\dagger.
$$ (symmetry-ri-coeff)
For the contribution on the other center, we interchange
$(I,i)$ and $(J,j)$ and replace $\mathbf R$ by $-\mathbf R$.
For an on-site pair, the equal splitting of the fitted
coefficients between the two orbital-center contributions
preserves the same transformation law.

The coefficients $\tilde C$ refer to individual orbital
pairs. Equation {eq}`symmetry-ri-coeff` also holds for the
folded coefficients $\overline C$ in Eq. {eq}`rpa-ri-folded`,
since symmetry operations preserving the supercell lattice
map the images of a pair onto those of the transformed pair.

### Exact exchange

For a local density-dependent potential, it suffices to
symmetrize the electron density in real space.
The nonlocal [exchange operator](exx.md#fock-exchange-operator),
however, depends on the full one-particle density matrix.
We must therefore account for the transformation of the
density matrix itself {cite:p}`CaoY25`.

We first solve the KS equations in the IBZ and construct
the density matrices $D_\sigma(\mathbf K)$.
Using Eqs. {eq}`symmetry-density-k` and {eq}`symmetry-fourier-sum`,
we obtain $D_\sigma(\mathbf R)$ by summing the contributions
of all members of each star.

Temporarily including the cell labels in the basis indices,
we write Eq. {eq}`exx-ri` for real NAOs and ABFs as
$$
\Sigma^{\rm x}_{ad,\sigma}
\simeq-\sum_{bc}\sum_{\mu\nu}
C^\mu_{ab}D^{bc}_\sigma V_{\mu\nu}C^\nu_{cd}.
$$
Under a symmetry operation, the rotation matrices associated
with the contracted indices $b,c,\mu,\nu$ cancel by
orthogonality, leaving only the rotations of the free
indices $a$ and $d$.
Thus the exchange matrix obeys Eq. {eq}`symmetry-operator-r`.

We can therefore restrict the atomic pairs associated with
$a$ and $d$ to the irreducible real-space sector, while
$b$ and $c$ still run over all pairs contributing to
the selected output block.
Any further symmetry reduction of the internal sum must
account for the subgroup that leaves the output pair
unchanged, rather than the full space group {cite:p}`CaoY25`.

Finally, we reconstruct the exchange matrix on the remaining
atom pairs using Eq. {eq}`symmetry-operator-r` and transform
it to the wave vectors required for the next diagonalization.
The cost saving in constructing the exchange matrix is not
generally proportional to the reduction in the number of
atom pairs. Some contractions
can be shared by several output blocks, and many pairs may
already have been excluded by numerical screening
{cite:p}`CaoY25`.

The same reasoning applies to the space-time evaluation of
the GW correlation self-energy.
At each imaginary-time node, Eq. {eq}`gw-sigma-ri` has the
same contraction structure as the exchange matrix, with
$D_\sigma$ and $V$ replaced by $G^0_\sigma(i\tau)$ and
$W^{\rm c}(i\tau)$, respectively.

### Density response and screened interaction

In the conventional evaluation of the independent-particle
response, Eq. {eq}`rpa-band-sum`, a transition connects
states at $\mathbf k$ and $\mathbf k+\mathbf q$.
A spatial symmetry operation transforms both wave vectors,
$$
(\mathbf k,\mathbf k+\mathbf q)
\longrightarrow
(\mathbf k',\mathbf k'+\mathbf q'),
\qquad
W^{-{\rm T}}\mathbf q=\mathbf q'+\mathbf G.
$$
The transition energies and occupation factors are unchanged.
For nondegenerate bands, the transformation of the two
Bloch states gives
$$
\rho_{n\mathbf k',m,\mathbf k'+\mathbf q'}
=e^{i(\theta_m-\theta_n)}
\hat g\rho_{n\mathbf k,m,\mathbf k+\mathbf q},
$$
where the spin index is implicit.
Since the RI fit preserves the spatial symmetry, as shown
in Eq. {eq}`symmetry-ri-coeff`, the transition density
coefficients defined in Eq. {eq}`rpa-transition-density`
transform as
$$
D_{nm}(\mathbf k',\mathbf q')
=e^{i(\theta_m-\theta_n)}
M^{\rm aux}(g,\mathbf q)D_{nm}(\mathbf k,\mathbf q).
$$
The arbitrary phase cancels in the outer product
$D_{nm}D_{nm}^\dagger$.
For degenerate bands, the corresponding unitary mixing
cancels upon summation over the complete degenerate
subspaces, provided the occupations are equal within each
subspace.
Substituting into Eq. {eq}`rpa-band-sum` therefore gives
$$
\chi_0(\mathbf q',i\omega)
=M^{\rm aux}(g,\mathbf q)\chi_0(\mathbf q,i\omega)
[M^{\rm aux}(g,\mathbf q)]^\dagger.
$$ (symmetry-response-k)
We can therefore evaluate $\chi_0(\mathbf q,i\omega)$
only at irreducible momentum transfers $\mathbf Q$.
For each fixed $\mathbf Q$, we can further reduce the
internal $\mathbf k$ sum using the little group
$\mathcal G_{\mathbf Q}$.
Even within this group, the contributions from equivalent
$\mathbf k$ points generally differ by a transformation
of their auxiliary indices and cannot be replaced by
scalar star weights alone.

In the space-time formulation, the contraction in
Eq. {eq}`rpa-chi0-ri` leaves the two auxiliary indices
$\mu$ and $\nu$ free, in contrast to the two NAO indices in exact exchange.
By the same argument, the atomic blocks of
$\chi_0(\mathbf R,i\tau)$ transform according to Eq. {eq}`symmetry-operator-r` with the ABF rotations.
We can therefore evaluate the response in the irreducible
real-space sector and reconstruct the remaining blocks
before applying the double Fourier transform in Eq. {eq}`rpa-chi0-fourier`.

Since $V$ and $\chi_0$ transform with the same unitary matrix,
so do their product $\Pi=V\chi_0$, the dielectric matrix
and the screened interaction.
In particular, writing $M=M^{\rm aux}(g,\mathbf q)$,
we have
$$
\begin{aligned}
\Pi(\mathbf q',i\omega)&=M\Pi(\mathbf q,i\omega)M^\dagger,\\
W^{\rm c}(\mathbf q',i\omega)
&=MW^{\rm c}(\mathbf q,i\omega)M^\dagger.
\end{aligned}
$$

The trace and determinant are invariant under unitary
similarity transformations.
The integrand of the RPA correlation energy in
Eq. {eq}`rpa-energy` is therefore constant over each
$\mathbf q$ star, allowing us to use Eq. {eq}`symmetry-scalar-sum`
with weights $w_{\mathbf Q}=|\star(\mathbf Q)|/N_q$.
By contrast, the inverse lattice Fourier transform of
$W^{\rm c}$ requires the matrix and Fourier phase of each
star member, as in Eq. {eq}`symmetry-fourier-sum`.

The [long-wavelength correction](screened_interaction.md#long-wavelength-correction-to-the-dielectric-matrix)
also involves velocity matrix elements, which transform as polar vectors.
When summing over symmetry-equivalent $\mathbf k$ points,
we therefore transform both Cartesian indices of the head
tensor in Eq. {eq}`screened-head-tensor` with $W$.
For the wing in Eq. {eq}`screened-wing-vector`, we transform
the Cartesian index with $W$ and the auxiliary index with
$M^{\rm aux}(g,\mathbf 0)$.

## Time reversal and spin

Spatial symmetry alone does not account for all equivalences
between electronic states.
Time reversal can relate states at opposite wave vectors even
in crystals without inversion symmetry.
Conversely, magnetic order can break spatial symmetries of
the atomic structure.
To identify the operations available for symmetry reduction,
we must also consider their action on the spin degrees of freedom.

### Time-reversal symmetry

The time-reversal operator $\hat\Theta$ is antiunitary.
For complex coefficients $a$ and $b$, it satisfies
$$
\begin{aligned}
\hat\Theta(a\psi+b\phi)
&=a^*\hat\Theta\psi+b^*\hat\Theta\phi,\\
\langle\hat\Theta\psi|\hat\Theta\phi\rangle
&=\langle\phi|\psi\rangle.
\end{aligned}
$$
For a spinless particle, time reversal can be represented by
complex conjugation $\mathcal K$ in the position representation.
For a spin-$1/2$ particle, it also reverses the spin,
$$
\hat\Theta=i\sigma_y\mathcal K,
\qquad
\hat\Theta^2=-I,
$$
where $\sigma_y$ is the second Pauli matrix.

Time reversal commutes with lattice translations but,
owing to its antiunitarity, complex conjugates their
eigenvalues. Applying it to a Bloch state gives
$$
\hat T_{\mathbf R}\hat\Theta\psi_{n\mathbf k}
=\hat\Theta\hat T_{\mathbf R}\psi_{n\mathbf k}
=e^{i\mathbf k\cdot\mathbf R}\hat\Theta\psi_{n\mathbf k}.
$$
Thus time reversal maps $\mathbf k$ to $-\mathbf k$.

If the Hamiltonian is invariant under time reversal, the two
states have the same energy.
For spin-$1/2$ particles, antiunitarity and $\hat\Theta^2=-I$
give
$$
\langle\hat\Theta\psi|\psi\rangle
=\langle\hat\Theta\psi|\hat\Theta^2\psi\rangle
=-\langle\hat\Theta\psi|\psi\rangle.
$$
Thus a state and its time-reversed partner are orthogonal.
At a time-reversal-invariant wave vector satisfying
$-\mathbf k=\mathbf k+\mathbf G$, this gives a
**Kramers degeneracy** within the same wave-vector block:
each energy level is at least twofold degenerate.

For a time-reversal-invariant system with collinear spins
and no spin mixing, we can choose corresponding spatial
orbitals such that
$$
\begin{aligned}
\epsilon_{n,-\mathbf k,\bar\sigma}
&=\epsilon_{n\mathbf k\sigma},\\
\psi_{n,-\mathbf k,\bar\sigma}(\mathbf r)
&=e^{i\theta_n}\psi_{n\mathbf k\sigma}^*(\mathbf r),
\end{aligned}
$$
where $\bar\sigma$ denotes the opposite spin.
This is the relation used to combine occupied–empty and
empty–occupied transitions in Eq. {eq}`rpa-band-sum-separated`.

For real localized orbitals, the Bloch sums satisfy
$\varphi_{a,-\mathbf k}=\varphi_{a\mathbf k}^*$,
so the corresponding expansion coefficients satisfy
$$
c_{n\bar\sigma}(-\mathbf k) = e^{i\theta_n}c_{n\sigma}^*(\mathbf k).
$$
The phase again cancels in the outer product, giving
$$
\begin{aligned}
D_{\bar\sigma}(-\mathbf k)
&=D_\sigma^*(\mathbf k),\\
G^0_{\bar\sigma}(-\mathbf k,i\tau)
&=[G^0_\sigma(\mathbf k,i\tau)]^*.
\end{aligned}
$$ (symmetry-tr-green)
For the Green's function, this follows from the reality of
the band weights $g_{n\mathbf k\sigma}(i\tau)$ in
Eq. {eq}`rpa-green-band`.

In imaginary frequency, complex conjugation also changes
the sign of the Fourier exponent.
Using $G^0_\sigma(\mathbf k,-i\omega)
=[G^0_\sigma(\mathbf k,i\omega)]^\dagger$, we obtain
$$
G^0_{\bar\sigma}(-\mathbf k,i\omega)
=[G^0_\sigma(\mathbf k,-i\omega)]^*
=[G^0_\sigma(\mathbf k,i\omega)]^{\rm T}.
$$
The same relation holds for the correlation self-energy.

For the charge response, time reversal allows us to pair
occupied–empty and empty–occupied transitions, as in Eq. {eq}`rpa-band-sum-paired`.
The resulting frequency dependence is even in $\omega$,
and so is that of the screened interaction.
In a real auxiliary basis, we therefore obtain
$$
\begin{aligned}
\chi_0(-\mathbf q,i\omega)
&=\chi_0^*(\mathbf q,i\omega),\\
W^{\rm c}(-\mathbf q,i\omega)
&=[W^{\rm c}(\mathbf q,i\omega)]^*.
\end{aligned}
$$

Complex conjugation within a single spin channel should be
distinguished from physical time reversal.
For example, a collinear magnetic Hamiltonian without
spin–orbit coupling or orbital magnetic fields can be real
in each spin channel.
In that case, complex conjugation relates $\mathbf k$ and
$-\mathbf k$ within the same channel, even though physical
time reversal is broken by the magnetization.

### Spin rotations and spin–orbit coupling

When the Hamiltonian mixes the two spin components, we can
no longer treat them as independent channels.
We instead represent each one-electron state by a two-component
spinor and consider how symmetry operations transform both
its spatial and spin degrees of freedom.

A rotation of the spin by an angle $\theta$ about a unit
vector $\hat{\mathbf n}$ is represented by the unitary matrix
$$
U_s(\hat{\mathbf n},\theta)
=\exp\left(-\frac{i\theta}{2}
\hat{\mathbf n}\cdot\boldsymbol\sigma\right)
=\cos\frac{\theta}{2}\,I
-i\sin\frac{\theta}{2}\,
\hat{\mathbf n}\cdot\boldsymbol\sigma,
$$
where $\boldsymbol\sigma=(\sigma_x,\sigma_y,\sigma_z)$
is the vector of Pauli matrices.
The corresponding rotation of the spin expectation value
is a three-dimensional proper rotation $R_s$.
The two spinor matrices $U_s$ and $-U_s$ represent the same
rotation $R_s$.

In the absence of spin–orbit coupling (SOC) and other
interactions coupling spin to the crystal axes, the orbital
and spin transformations can be specified independently.
For a combined spatial and spin operation, the transformed
spinor is
$$
\psi'(\mathbf r)
=U_s\psi\big(W^{-1}(\mathbf r-\mathbf t)\big).
$$
Whether this operation is a symmetry of the electronic
state depends on its action on the spin configuration.

With SOC, the spin and spatial transformations are coupled.
Since spin is an axial vector, its rotation under the spatial
operation $W$ is
$$
R_s=(\det W)W.
$$
For a proper rotation, the spin and spatial vectors rotate
in the same way.
Under inversion, a polar vector changes sign, whereas the
spin remains unchanged.

Arranging the spinor coefficients as
$(c_\uparrow^{\rm T},c_\downarrow^{\rm T})^{\rm T}$, with
one orbital coefficient vector for each spin component,
the combined unitary representation is
$$
\mathcal M(g,\mathbf k)=U_s\otimes M(g,\mathbf k).
$$
Here we suppress the explicit dependence of $\mathcal M$ on the spin rotation.
For an operator invariant under the combined spatial and
spin operation, the spinor matrix therefore satisfies
$$
F(\mathbf k')
=\mathcal M(g,\mathbf k)F(\mathbf k)
\mathcal M^\dagger(g,\mathbf k).
$$ (symmetry-spinor)
In particular, the density matrix, exchange matrix and
self-energy now contain four spin blocks,
$$
F=
\begin{pmatrix}
F_{\uparrow\uparrow}&F_{\uparrow\downarrow}\\
F_{\downarrow\uparrow}&F_{\downarrow\downarrow}
\end{pmatrix}.
$$
A general spin rotation mixes these blocks.

For spinor states, the transition density is the inner
product of the two spinors at each position,
$$
\rho_{nm}(\mathbf r)
=\psi_n^\dagger(\mathbf r)\psi_m(\mathbf r).
$$
Since $U_s^\dagger U_s=I$, the spin rotations cancel
in this product.
The charge response and screened Coulomb interaction
therefore require only the spatial transformation of the ABFs.

### Magnetic and spin space groups

In a magnetic crystal, an operation preserving the atomic
positions need not preserve the magnetization
$\mathbf m(\mathbf r)$.
It may nevertheless become a symmetry when combined with
time reversal or a spin rotation.

For a spatial operation $g=\{W|\mathbf t\}$ accompanied by
a spin rotation $R_s$ and possibly time reversal, invariance
of the magnetization requires
$$
\mathbf m(W\mathbf r+\mathbf t)
=\eta R_s\mathbf m(\mathbf r),
\qquad
\eta=
\begin{cases}
+1,&\text{without time reversal},\\
-1,&\text{with time reversal}.
\end{cases}
$$ (symmetry-magnetization)
The corresponding wave-vector mapping is
$$
\eta W^{-{\rm T}}\mathbf k=\mathbf k'+\mathbf G.
$$ (symmetry-magnetic-k)

When the spin transforms as an axial vector under spatial
operations, $R_s=(\det W)W$, the spatial symmetries with
or without time reversal form the **magnetic space group**.
This is the appropriate description in the presence of SOC.
For example, in a collinear antiferromagnet, a translation
interchanging two sublattices with opposite magnetizations
can be a symmetry when combined with time reversal, even
though neither operation alone preserves the magnetic order.
Since Bloch's theorem relies on pure translations that
preserve the Hamiltonian, the magnetic primitive cell
can be larger than that of the atomic structure.

When spin rotations are independent of spatial rotations,
additional symmetries are possible.
The symmetry operations of a magnetic structure can then
be described by a **spin space group**, in which the spin
operation is specified independently of the spatial operation
{cite:p}`LitvinDB74`.
For example, the same exchange of antiferromagnetic sublattices
can be accompanied by a spin rotation through $\pi$ about
an axis perpendicular to the magnetization.
Unlike the combination with time reversal, this is a unitary
operation and does not introduce an additional reversal of
the wave vector.

For an antiunitary operation, we apply time reversal first,
followed by the spatial and spin rotations.
Since $\hat\Theta=i\sigma_y\mathcal K$, complex conjugation
acts on both the expansion coefficients and the Bloch sums.
For real localized orbitals, the latter changes the wave
vector from $\mathbf k$ to $-\mathbf k$.
The transformed spinor coefficients are therefore
$$
\begin{aligned}
c'(\mathbf k') &= \mathcal M_-(g,\mathbf k)c^*(\mathbf k),\\
\mathcal M_-(g,\mathbf k) &=(U_s i\sigma_y)\otimes M(g,-\mathbf k).
\end{aligned}
$$
For a static invariant operator or density matrix, we obtain
$$
F(\mathbf k')
=\mathcal M_-(g,\mathbf k)F^*(\mathbf k)
\mathcal M_-^\dagger(g,\mathbf k).
$$ (symmetry-antiunitary)
In real space, the corresponding transformation uses the
atomic rotations in Eq. {eq}`symmetry-operator-r`, including
the spin transformation and complex conjugation.

For a Green's function or self-energy, the same antiunitary
transformation applies at fixed imaginary time.
Fourier transformation then gives
$$
F(\mathbf k',i\omega)
=\mathcal M_-(g,\mathbf k)F^*(\mathbf k,-i\omega)
\mathcal M_-^\dagger(g,\mathbf k).
$$
Thus the distinction between unitary and antiunitary operations
affects both the mapping of wave vectors and the reconstruction
of frequency-dependent matrices.

For scalar charge quantities, the spin rotation drops out.
For an antiunitary symmetry mapping $\mathbf q$ to $\mathbf q'$
according to Eq. {eq}`symmetry-magnetic-k`, the charge
response satisfies
$$
\chi_0(\mathbf q',i\omega)
=M^{\rm aux}(g,-\mathbf q)
[\chi_0(\mathbf q,-i\omega)]^*
[M^{\rm aux}(g,-\mathbf q)]^\dagger.
$$
In a magnetic system, invariance under a combined antiunitary
operation does not in general imply evenness of the response
in imaginary frequency at fixed $\mathbf q$.
Consequently, the reduction of the imaginary-time Fourier
transform to a cosine transform in Eq. {eq}`rpa-chi0-fourier`
requires additional symmetry.

When constructing stars and irreducible real-space sectors
with these extended symmetries, we must record the spatial
operation, the spin transformation and whether the operation
is antiunitary for each member.
