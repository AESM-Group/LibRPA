# Crystal symmetry

A space-group operation relates Bloch states at symmetry-equivalent
wave vectors. In real space, the same operation relates matrix blocks
on different atom pairs. These relations allow us to restrict
Brillouin-zone (BZ) sampling and real-space matrix construction
to irreducible sets of wave vectors and atom pairs, respectively
{cite:p}`CaoY25`.

While the band energies are identical at symmetry-equivalent
wave vectors, the corresponding matrix representations of the
density operator, Green's function and screened Coulomb interaction
generally differ.
In an atom-centered basis, reconstructing these matrices requires
permuting the atomic centers, rotating the basis functions within
each angular momentum shell and accounting for the phases of
the Bloch sums.

We first consider spatial symmetry operations acting on the orbital
degrees of freedom. We discuss time reversal and the transformation
of spin degrees of freedom separately at the end of the chapter.

## Translational symmetry

### Bloch's theorem

A crystal is invariant under translations by its Bravais lattice
vectors $\mathbf R$.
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
=e^{i\mathbf k\cdot\mathbf R}\psi_{n\mathbf k}(\mathbf r).
$$ (symmetry-bloch-theorem)
This is **Bloch's theorem**.
We can thus express a Bloch state as
$\psi_{n\mathbf k}(\mathbf r)
=e^{i\mathbf k\cdot\mathbf r}u_{n\mathbf k}(\mathbf r)$,
where $u_{n\mathbf k}$ has the periodicity of the crystal.

Wave vectors differing by a reciprocal lattice vector $\mathbf G$
give the same translation eigenvalues, since
$e^{i\mathbf G\cdot\mathbf R}=1$.
We therefore restrict $\mathbf k$ to the first Brillouin zone.

We impose Born–von Karman periodic boundary conditions on a
supercell containing $N_k$ primitive cells. Equation
{eq}`symmetry-bloch-theorem` then requires
$$
e^{i\mathbf k\cdot\mathbf L}=1
$$
for every supercell translation $\mathbf L$.
This gives a uniform, unshifted mesh of $N_k$ distinct wave vectors in the first BZ.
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

An operator $\hat F$ is translationally invariant if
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
where we have introduced $\mathbf R=\mathbf R_2-\mathbf R_1$
and used Eq. {eq}`symmetry-phase-orthogonality`.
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

For the density response and Coulomb interaction, the corresponding
blocks are labeled by the momentum transfer $\mathbf q$,
as in Eq. {eq}`rpa-lattice-fourier`.
Thus a perturbation with wave vector $\mathbf q$ induces a density
change with the same wave vector. At the one-electron level,
the perturbation couples Bloch states at $\mathbf k$ and
$\mathbf k+\mathbf q$, as expressed by the momentum conservation
condition in Eq. {eq}`rpa-momentum`.

## Space-group symmetry

### Symmetry operations

In addition to lattice translations, a crystal can be invariant
under rotations, reflections, inversion and their combinations
with translations.
Together these operations form the **space group** of the crystal
{cite:p}`DresselhausMS08`.

We denote a space-group operation by $g=\{W|\mathbf t\}$,
where $W$ is an orthogonal transformation in Cartesian coordinates
and $\mathbf t$ is a translation.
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
The pure lattice translations $\{I|\mathbf R\}$ form a normal
subgroup of the space group, since
$$
g\{I|\mathbf R\}g^{-1}=\{I|W\mathbf R\}.
$$
The distinct orthogonal transformations $W$ form the
**point group** of the crystal.
The translation $\mathbf t$ of a general space-group operation
need not be a lattice vector, as in screw rotations and glide
reflections.

It is often convenient to specify crystal structures and their
symmetry operations in fractional coordinates.
Let
$$
A=(\mathbf a_1,\mathbf a_2,\mathbf a_3),
\qquad
B=(\mathbf b_1,\mathbf b_2,\mathbf b_3)=2\pi A^{-{\rm T}}
$$
be the matrices of direct and reciprocal lattice vectors,
respectively, with the vectors arranged in columns.
The Cartesian and fractional coordinates are related by
$$
\mathbf r=A\mathbf r_{\rm frac},
\qquad
\mathbf k=B\mathbf k_{\rm frac}.
$$
Consequently,
$\mathbf k\cdot\mathbf r
=2\pi\mathbf k_{\rm frac}^{\rm T}\mathbf r_{\rm frac}$.

If the symmetry operation in fractional coordinates is specified
by $W_{\rm frac}$ and $\mathbf t_{\rm frac}$, its Cartesian
representation is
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
We use the Cartesian matrix $W$ when rotating the angular parts
of atomic orbitals.

### Symmetry-equivalent atoms and wave vectors

A space-group operation maps each atom $I$ in the reference cell
to an equivalent atom $I'$ in a possibly different cell.
We define the *cell shift* $\mathbf L_I$ by
$$
W\boldsymbol\tau_I+\mathbf t
=\boldsymbol\tau_{I'}+\mathbf L_I.
$$ (symmetry-atom-map)
The image of atom $I$ in an arbitrary cell $\mathbf R$
therefore lies on atom $I'$ in cell $W\mathbf R+\mathbf L_I$.
The atom mapping and the cell shifts depend on the operation $g$.

To find the corresponding transformation of a wave vector,
we use the relation
$$
\hat T_{\mathbf R}\hat g
=\hat g\hat T_{W^{-1}\mathbf R},
$$
which follows from the composition of space-group operations.
Applying both sides to a Bloch state gives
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
The translation $\mathbf t$ does not affect the transformed
wave vector, but it enters the transformation of the Bloch
state through the cell shifts.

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
The Hamiltonians at symmetry-equivalent wave vectors therefore
have identical spectra.

### Stars and little groups

The **star** of a wave vector $\mathbf K$, denoted by
$\star(\mathbf K)$, consists of all distinct wave vectors in
the first BZ obtained from $\mathbf K$ by symmetry operations.
The **little group** of $\mathbf K$ consists of the operations
that leave $\mathbf K$ unchanged,
$$
\mathcal G_{\mathbf K}
=\left\{g=\{W|\mathbf t\}\in\mathcal G:
W^{-{\rm T}}\mathbf K=\mathbf K+\mathbf G
\text{ for some }\mathbf G\right\},
$$
where $\mathcal G$ is the group of symmetry operations under
consideration.

Two operations $g_1$ and $g_2$ generate the
same member if and only if $g_2^{-1}g_1$ belongs to
$\mathcal G_{\mathbf K}$.
The number of distinct members is therefore
$$
|\star(\mathbf K)|=[\mathcal G:\mathcal G_{\mathbf K}],
$$
where the right-hand side is the number of cosets of the
little group in $\mathcal G$.
For example, every spatial symmetry operation leaves the
$\Gamma$ point $\mathbf k=\mathbf 0$ unchanged, so its star
contains only one member.

For symmetry reduction, we retain only operations that
preserve the Hamiltonian and the electronic state.
On a finite mesh, these operations must also preserve the mesh.
For the unshifted mesh considered here, this additional
condition is equivalent to preserving the lattice of
Born–von Karman supercell translations.
For example, a rotation interchanging two equivalent crystal
axes need not preserve a mesh with different sampling densities
along these axes.

We select one representative $\mathbf K$ from each star to
form the irreducible Brillouin zone (IBZ) mesh.
We use $\mathbf Q$ and $\star(\mathbf Q)$ analogously for
the momentum-transfer mesh.

## Symmetry transformations in atom-centered bases

To reconstruct a matrix at a symmetry-equivalent wave vector
or atom pair, we need the representation of the symmetry
operation in the corresponding basis.
We first establish how an operation transforms individual
basis functions and then derive the transformation laws for
operator matrices {cite:p}`CaoY25`.

### Rotations of atom-centered basis functions

A spatial rotation preserves the distance from an atomic
center and therefore acts only on the angular part of an NAO.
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

For an active rotation written in terms of Euler angles as
$W=R_z(\alpha)R_y(\beta)R_z(\gamma)$, we have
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
If instead we rotate the coordinate axes by $W$ while keeping
a vector fixed, its coordinates transform by $W^{-1}$.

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
The choice of signs and ordering of the real spherical harmonics
enters only through $U^l$.
If two programs use real harmonics related by a
signed permutation matrix $B^l$, so that
$\widetilde{\mathcal Y}_l=\mathcal Y_l B^l$ with the harmonics arranged
in a row, their rotation matrices are related by
$$
\widetilde T^l(W)=(B^l)^{\rm T}T^l(W)B^l.
$$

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

### Bloch sums

The transformation of a Bloch sum involves an additional phase
because a symmetry operation can move an atomic center into
a different cell.

To accommodate different Bloch phase conventions, we write
$$
|\varphi_{Ii\mathbf k}\rangle
=\frac{1}{\sqrt{N_k}}\sum_{\mathbf R}
e^{i\zeta\mathbf k\cdot(\mathbf R+b\boldsymbol\tau_I)}
|\varphi_{Ii\mathbf R}\rangle,
\qquad
\zeta=\pm1,\quad b=0,1.
$$ (symmetry-bloch-sum)
The parameter $\zeta$ determines the sign of the Bloch exponent,
while $b=0$ and $b=1$ correspond to the **cell phase convention**
and the **orbital-center phase convention**, respectively.
Unless otherwise specified, we use $(\zeta,b)=(1,0)$,
as in Eq. {eq}`rpa-bloch`.

Changing $b$ multiplies each Bloch sum by an atom-dependent
phase without changing its translation eigenvalue.
Changing $\zeta$ reverses the correspondence between the
wave-vector label and the translation eigenvalue, which becomes
$e^{-i\zeta\mathbf k\cdot\mathbf R}$.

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
we introduce $\mathbf R'=W\mathbf R+\mathbf L_I$.
Using Eq. {eq}`symmetry-k-map`, we have
$$
\begin{aligned}
\mathbf k\cdot\mathbf R
&=(\mathbf k'+\mathbf G)\cdot(\mathbf R'-\mathbf L_I)\\
&\equiv\mathbf k'\cdot\mathbf R'
-\mathbf k'\cdot\mathbf L_I\pmod{2\pi}.
\end{aligned}
$$
The part of the phase depending on $\mathbf R'$ forms the
new Bloch sum, leaving an atom-dependent factor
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
For the mapping $k=1/4\to k'=-1/4$ in fractional coordinates,
the phase is $e^{-i\pi/2}=-i$, even for an $s$ orbital.

In the orbital-center phase convention ($b=1$),
Eqs. {eq}`symmetry-atom-map` and {eq}`symmetry-k-map`
allow us to separate the phase into two factors,
$$
P_I(g,\mathbf k)
=e^{-i\zeta(W^{-{\rm T}}\mathbf k)\cdot\mathbf t}
 e^{i\zeta\mathbf G\cdot\boldsymbol\tau_{I'}}.
$$
The first factor is common to all atoms and cancels between
the bra and ket when transforming an operator matrix at a
fixed wave vector. The second arises from folding the
transformed wave vector back into the first BZ.
If $\mathbf G=\mathbf 0$, the phase is therefore independent
of the atomic center.

Shifting $\mathbf k$ by $\mathbf G$ multiplies the Bloch sum
on atom $I$ by $e^{i\zeta b\mathbf G\cdot\boldsymbol\tau_I}$.
To represent the same physical state, its expansion coefficients
must acquire the inverse phase,
$$
c^{Ii}_n(\mathbf k+\mathbf G)
=Q_I(\mathbf G)c^{Ii}_n(\mathbf k),
\qquad
Q_I(\mathbf G):=e^{-i\zeta b\mathbf G\cdot\boldsymbol\tau_I}.
$$ (symmetry-reciprocal-phase)
Thus the wave-vector labels used to evaluate $M$ must be
consistent with those of the input and output coefficients.
For $b=0$, all $Q_I$ are unity.

Applying Eq. {eq}`symmetry-bloch-transform` successively
to two operations $g_1$ and $g_2$ gives
$$
M(g_2g_1,\mathbf k)
=M(g_2,\mathbf k')M(g_1,\mathbf k),
$$
where $g_1$ maps $\mathbf k$ to $\mathbf k'$ and the same
reciprocal representatives are used throughout.
In particular,
$$
M(g^{-1},\mathbf k')=M^\dagger(g,\mathbf k).
$$

### Operator matrices in real space

Consider a translationally invariant one-electron operator
$\hat F$ that is also invariant under $\hat g$,
$$
\hat g\hat F\hat g^{-1}=\hat F.
$$
Since $\hat g$ is unitary, its matrix elements satisfy
$$
\langle\varphi_a|\hat F|\varphi_b\rangle
=\langle\hat g\varphi_a|\hat F|\hat g\varphi_b\rangle.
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
The transformed displacement therefore depends on both atoms
of the pair, not only on $\mathbf R$.
In contrast, the actual vector joining the two atomic centers
transforms simply as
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

For the electron repulsion integrals in Eq. {eq}`four-center-eri`,
the product states $|\varphi_a\varphi_c\rangle$ transform
with the tensor product of the two one-electron transformations.
Temporarily including the cell labels in the atomic indices,
we group the integrals into blocks $\mathcal V_{IK,JL}$
with row indices $(i,k)$ on atoms $(I,K)$ and column indices
$(j,l)$ on atoms $(J,L)$,
$$
[\mathcal V_{IK,JL}]_{ik,jl}
:=\langle Ii,Kk|\hat v|Jj,Ll\rangle.
$$
Since the Coulomb interaction depends only on the distance
between the two electrons, it is invariant under a simultaneous
spatial operation on both coordinates.
We thus obtain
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

### RI coefficients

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
Thus, for a unique fit, rotating the fitted pair density
is equivalent to fitting the rotated pair density, giving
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

We can therefore store the RI-LVL coefficients only for
symmetry-inequivalent pairs and reconstruct the rest as needed.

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
The difference of the cell shifts in real space generates
precisely the two Bloch phase factors in
Eq. {eq}`symmetry-operator-k`.

The sign of the lattice Fourier exponent also depends on
which orbital carries the translation in the definition of
the real-space matrix.
For example, with $b=0$, translational invariance gives
$$
\begin{aligned}
F_{ab}(\mathbf k)
&=\sum_{\mathbf R}e^{i\zeta\mathbf k\cdot\mathbf R}
\langle\varphi_{a\mathbf 0}|\hat F|\varphi_{b\mathbf R}\rangle\\
&=\sum_{\mathbf R}e^{-i\zeta\mathbf k\cdot\mathbf R}
\langle\varphi_{a\mathbf R}|\hat F|\varphi_{b\mathbf 0}\rangle.
\end{aligned}
$$
The two expressions use the same Bloch convention.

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
Writing the ERI as $(\rho_{ba}|\rho_{cd})$, the two pair
densities carry the same momentum transfer,
$$
\mathbf q=\mathbf k_a-\mathbf k_b
=\mathbf k_d-\mathbf k_c+\mathbf G.
$$
The Coulomb matrix coupling their auxiliary-basis expansions
therefore belongs to the $\mathbf q$ block and transforms as
$$
V(\mathbf q')
=M^{\rm aux}(g,\mathbf q)V(\mathbf q)
[M^{\rm aux}(g,\mathbf q)]^\dagger,
$$ (symmetry-coulomb-k)
where $M^{\rm aux}$ is constructed from the ABF rotations
and their Bloch phases.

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
We can therefore obtain the Bloch coefficients at $\mathbf k'$
without solving the KS equation again.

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

To see how the arbitrary choice of eigenvectors cancels,
we write the density matrix at a given wave vector as in
Eq. {eq}`exx-density-matrix-k`, suppressing the spin index,
$$
D(\mathbf k)
=\sum_n f_{n\mathbf k}c_n(\mathbf k)c_n^\dagger(\mathbf k).
$$
For nondegenerate bands, substituting
Eq. {eq}`symmetry-band-coeff` cancels the arbitrary phases
in each outer product. Since symmetry-related states have
the same occupation, we obtain {cite:p}`CaoY25`
$$
D(\mathbf k')
=M(g,\mathbf k)D(\mathbf k)M^\dagger(g,\mathbf k).
$$ (symmetry-density-k)
For a degenerate subspace with common occupation $f$,
collecting the coefficient vectors into the columns of $B$
shows that any unitary mixing $U$ leaves its contribution
unchanged,
$$
f(BU)(BU)^\dagger=fBB^\dagger.
$$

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

Although $D$ and $G^0$ are matrices of expansion coefficients,
whereas $H$ and $S$ consist of operator matrix elements,
they obey the same transformation laws.
For matrix elements, invariance gives
$F(\mathbf k)=M^\dagger F(\mathbf k')M$.
For expansion coefficients, transforming the basis functions
in the kernel expansion gives $D(\mathbf k')=MD(\mathbf k)M^\dagger$
directly.
The two forward transformations coincide because $M$ is unitary.

The unitarity of $M$ does not imply that the Bloch sums are
orthogonal.
Instead, their overlap matrices satisfy
$$
M^\dagger(g,\mathbf k)S(\mathbf k')M(g,\mathbf k)
=S(\mathbf k),
$$
which ensures that the transformed Bloch states retain their
normalization and mutual orthogonality.

## Exploiting space-group symmetry

### Brillouin-zone reduction

On a uniform mesh, grouping the wave vectors by their stars
gives
$$
\frac{1}{N_k}\sum_{\mathbf k\in{\rm BZ}}F(\mathbf k)
=\frac{1}{N_k}\sum_{\mathbf K\in{\rm IBZ}}
\sum_{\mathbf k\in\star(\mathbf K)}F(\mathbf k).
$$
If $F$ is a scalar invariant under the symmetry operations,
every member of a star gives the same contribution.
The BZ average then reduces to
$$
\frac{1}{N_k}\sum_{\mathbf k\in{\rm BZ}}F(\mathbf k)
=\sum_{\mathbf K\in{\rm IBZ}}w_{\mathbf K}F(\mathbf K),
\qquad
w_{\mathbf K}=\frac{|\star(\mathbf K)|}{N_k}.
$$ (symmetry-scalar-sum)
Since the stars partition the full mesh,
$\sum_{\mathbf K}w_{\mathbf K}=1$.

For an operator matrix, the individual elements generally
change across a star.
Let $g_{\mathbf k}$ be an operation taking the representative
$\mathbf K$ to the member $\mathbf k$, and write
$M_{\mathbf k}=M(g_{\mathbf k},\mathbf K)$.
The choice of $g_{\mathbf k}$ need not be unique.
Two such operations differ by an operation in the little
group of $\mathbf K$, under which $F(\mathbf K)$ is invariant.
They therefore give the same reconstructed matrix.

In the positive cell phase convention, the inverse lattice
Fourier transform becomes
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

Using Eq. {eq}`symmetry-pair-map`, we group the ordered
atom pairs $(I,J,\mathbf R)$ in the Born–von Karman supercell
into stars of symmetry-equivalent pairs.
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
For example, the two atoms in the primitive cell of diamond
silicon are symmetry equivalent.
At $\Gamma$-only sampling, the on-site pairs $(1,1)$ and $(2,2)$
are equivalent, as are the ordered pairs $(1,2)$ and $(2,1)$.
Thus only two of the four atomic blocks need to be evaluated
independently {cite:p}`CaoY25`.

### Exact exchange

The construction of the [exact-exchange matrix](exx.md)
illustrates how the reciprocal-space and real-space reductions
complement each other {cite:p}`CaoY25`.

Unlike a local density-dependent potential, the nonlocal
exchange operator requires the full one-particle density
matrix, not only its diagonal in real space.

We first solve the KS equations at the irreducible wave vectors
and construct the density matrices $D(\mathbf K)$.
Using Eqs. {eq}`symmetry-density-k` and {eq}`symmetry-fourier-sum`,
we obtain the real-space density matrix from the contributions
of all members of each star.

To construct the exchange matrix, we can now restrict the
RI contractions in Eq. {eq}`exx-ri` to the irreducible
real-space sector.
Temporarily including the cell labels in the basis indices,
we write the contraction for real NAOs and ABFs as
$$
\Sigma^{\rm x}_{ad,\sigma}
\simeq-\sum_{bc}\sum_{\mu\nu}
C^\mu_{ab}D^{bc}_\sigma V_{\mu\nu}C^\nu_{cd}.
$$
The irreducible-sector restriction applies to the atomic
centers of the free indices $a$ and $d$.
In this reduction, the internal density-matrix indices
$b$ and $c$ still run over all pairs contributing to the
selected output block.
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
Thus a general operation relates contributions to the response
at different momentum transfers.
At fixed $\mathbf q$, only operations in the little group
of $\mathbf q$ preserve the momentum transfer and can be used
directly to reduce the internal $\mathbf k$ sum.
Even within this little group, contributions from equivalent
$\mathbf k$ points generally differ by a transformation of
their auxiliary indices and cannot be replaced by scalar
star weights alone.

For symmetry-related transitions, the transition energies
and occupation factors are unchanged.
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
In the space-time formulation, $\chi_0(\mathbf R,i\tau)$
obeys Eq. {eq}`symmetry-operator-r` in the auxiliary basis.
We can therefore restrict the contraction in
Eq. {eq}`rpa-chi0-ri` to symmetry-inequivalent pairs of
ABF centers rather than NAO centers as in exact exchange.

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
also requires the transformation of velocity matrix elements.
Since velocity is a polar vector, its components transform
with the Cartesian matrix $W$ of $g=\{W|\mathbf t\}$.
Let $X(\mathbf k)$ denote the contribution at $\mathbf k$
to the head tensor in Eq. {eq}`screened-head-tensor`,
excluding the integration weight and the identity matrix.
Similarly, let $A(\mathbf k)$ denote the contribution at
$\mathbf k$ to Eq. {eq}`screened-wing-vector`, excluding
the integration weight, with auxiliary indices in rows
and Cartesian directions in columns.
Both quantities include the sums over the relevant bands
and spin channels.
Suppressing the frequency argument, we obtain
$$
\begin{aligned}
X(\mathbf k')&=WX(\mathbf k)W^{\rm T},\\
A(\mathbf k')&=M^{\rm aux}(g,\mathbf 0)
A(\mathbf k)W^{\rm T}.
\end{aligned}
$$ (symmetry-head-wing)
Thus the head carries two Cartesian indices, whereas the
wing carries one auxiliary and one Cartesian index.

For example, if both the electronic state and the sampling
mesh have cubic symmetry, the resulting head tensor must
be proportional to the identity matrix.
Individual $\mathbf k$-point contributions need not have
this symmetry; it is recovered by summing over complete stars.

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

Since time reversal commutes with spatial translations,
applying it to the translation eigenvalue equation gives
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
so the density matrix and imaginary-time Green's function obey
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
For the charge response and screened interaction of a
time-reversal-invariant system, evenness in imaginary
frequency allows us to replace $-i\omega$ by $i\omega$.
In a real auxiliary basis, we therefore have
$$
\begin{aligned}
\chi_0(-\mathbf q,i\omega)
&=\chi_0^*(\mathbf q,i\omega),\\
W^{\rm c}(-\mathbf q,i\omega)
&=[W^{\rm c}(\mathbf q,i\omega)]^*.
\end{aligned}
$$

The velocity operator is odd under time reversal,
$\hat\Theta\hat{\mathbf v}\hat\Theta^{-1}=-\hat{\mathbf v}$.
The head and wing contributions in Eq. {eq}`symmetry-head-wing`
therefore satisfy
$$
X(-\mathbf k)=X^*(\mathbf k),
\qquad
A(-\mathbf k)=-A^*(\mathbf k).
$$
The two velocity matrix elements in the head give cancelling
minus signs, whereas the wing contains only one.
Since each $X(\mathbf k)$ is Hermitian, summation over the
full mesh gives a real symmetric head tensor.
The wing vector in Eq. {eq}`screened-wing-vector` is purely
imaginary in the real auxiliary basis.

Complex conjugation within a single spin channel should be
distinguished from physical time reversal.
For example, a collinear magnetic Hamiltonian without
spin–orbit coupling or orbital magnetic fields can be real
in each spin channel.
In that case, complex conjugation relates $\mathbf k$ and
$-\mathbf k$ within the same channel, even though physical
time reversal is broken by the magnetization.

### Spin rotations and spin–orbit coupling

A rotation of the spin by an angle $\theta$ about a unit
vector $\hat{\mathbf n}$ acts on a two-component spinor
through the unitary matrix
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
The charge response and the screened Coulomb interaction,
on the other hand, act on scalar charge densities and require
only the spatial transformation of the ABFs.

### Magnetic space groups and spin groups

In a magnetic crystal, an operation preserving the atomic
positions need not preserve the magnetization
$\mathbf m(\mathbf r)$.
It may nevertheless become a symmetry when combined with
time reversal or a spin rotation.

Bloch's theorem uses the pure translations preserving the
magnetic Hamiltonian. The corresponding primitive cell can
therefore be larger than that of the atomic structure.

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

To include antiunitary operations in the matrix transformations,
we apply time reversal first, followed by the spatial and
spin rotations.
For real localized orbitals, complex conjugation changes the
Bloch label from $\mathbf k$ to $-\mathbf k$.
The unitary part of the combined operation is therefore
$$
\mathcal M_-(g,\mathbf k)
=(U_s i\sigma_y)\otimes M(g,-\mathbf k).
$$
The spatial matrix is evaluated using the mapping from
$-\mathbf k$ to $\mathbf k'$ in Eq. {eq}`symmetry-magnetic-k`.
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

When constructing stars and irreducible real-space sectors
with these extended symmetries, we must record the spatial
operation, the spin transformation and whether the operation
is antiunitary for each member.
