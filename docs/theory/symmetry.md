# Crystal symmetry

A space-group operation relates Bloch states at symmetry-equivalent
wave vectors. In real space the same operation relates matrix blocks
on different atom pairs. These relations allow both Brillouin-zone
(BZ) sums and real-space contractions to be reduced to an irreducible
set of points or pairs {cite:p}`CaoY25`.

## Translational symmetry

TBA

## Stars of k and q points

The **star** of $\mathbf K$ consists of all distinct mesh points
related to $\mathbf K$ by symmetry, modulo reciprocal lattice vectors.
One representative of each star is retained in the irreducible
Brillouin zone (IBZ). The operations must preserve both the mesh and
the electronic state. For example, a rotation that preserves the
atomic positions can change the spin arrangement in a magnet.

A spatial operation $(W,\mathbf t)$ takes $\mathbf r$ to
$W\mathbf r+\mathbf t$. The wave vector transforms with $W^{-T}$
because $(W^{-T}\mathbf k)\cdot(W\mathbf r)=\mathbf k\cdot\mathbf r$.
Time reversal introduces an additional minus sign. For an operation
that maps a member $\mathbf k$ to its representative $\mathbf K$,
the two wave vectors satisfy

$$
W^{-T}(\eta\mathbf k)=\mathbf K+\mathbf G,\qquad
\eta=\begin{cases}
+1 & \text{unitary},\\
-1 & \text{antiunitary}.
\end{cases}
$$

Here $\mathbf G$ is a reciprocal lattice vector. Reconstructing a member
from the representative requires the inverse map. It permutes the
atoms, rotates the orbitals within each shell, and supplies the
Bloch phases. An antiunitary
operation also conjugates the spatial result. For spinors the
transformation can mix spin components.

Electronic states carry momenta $\mathbf k$, whereas the response and
the Coulomb interaction carry momentum transfers $\mathbf q$. A
perturbation at $\mathbf q$ couples states at $\mathbf k$ and
$\mathbf k+\mathbf q$. The k sum gives the response at a given $\mathbf q$.
The q sum then enters the correlation energy or the transform of the
screened interaction to real space. The two meshes can be reduced
independently.

## Brillouin-zone reduction

Symmetry preserves the transition energy but rotates the velocity and
the auxiliary functions. The contribution of a star member therefore
depends on the symmetry operation that relates it to its representative.
For a symmetry-reduced mesh, both
the head and the wing sums take the form

$$
\sum_{\mathbf k\in{\rm BZ}}g(\mathbf k)
=\sum_{\mathbf K\in{\rm IBZ}}\sum_{\mathbf k\in\star(\mathbf K)}g(\mathbf k),
\qquad
\sum_{\mathbf K\in{\rm IBZ}}|\star(\mathbf K)|=N_k.
$$

On a uniform mesh, each member carries weight $1/N_k$. A scalar
that is constant over the star can be evaluated at the representative
with weight $|\star(\mathbf k)|/N_k$. For the head, however, the
tensor $v^\alpha_{mn}v^\beta_{nm}$ must be rotated for each member
before averaging. For the wing, the auxiliary functions must also
be transformed.

(moved from `screen_interaction.md`)

Even for symmetry-equivalent q points, the Fourier phases generally
differ. Given $W^{\rm c}$ at the irreducible points, the remaining
members of each star
enter the Fourier sum with their own phases and rotated matrix elements.
At a fixed imaginary frequency, grouping the $N_q$ points of the full
mesh by their representatives $\mathbf Q$ gives

$$
\begin{aligned}
W^{\rm c}(\mathbf R)
 &=\frac{1}{N_q}\sum_{\mathbf q}W^{\rm c}(\mathbf q)e^{-i\mathbf q\cdot\mathbf R}\\
 &=\sum_{\mathbf Q\in{\rm IBZ}}\frac{|S(\mathbf Q)|}{N_q}
 \left[\frac{1}{|S(\mathbf Q)|}\sum_{\mathbf q\in S(\mathbf Q)}
 W^{\rm c}(\mathbf q)e^{-i\mathbf q\cdot\mathbf R}\right].
\end{aligned}
$$

The expression in brackets is a star average. For each member, the
auxiliary indices are rotated and the corresponding Fourier phase is
applied. Multiplication by the star weight $|S(\mathbf Q)|/N_q$ gives
each member weight $1/N_q$.

## Scalar sums and matrix sums

If a scalar $F$ is constant on each star $S(\mathbf Q)$, the BZ average
on a uniform mesh of $N_q$ points is

$$
\frac{1}{N_q}\sum_{\mathbf q}F(\mathbf q)
=\sum_{\mathbf Q\in{\rm IBZ}}
\frac{|S(\mathbf Q)|}{N_q} F(\mathbf Q).
$$

This applies to the trace and log determinant in the
RPA energy. A matrix in a fixed orbital
basis generally changes across a star. In a Fourier sum, each member
also carries its own phase.

Consider a one-dimensional mesh $0,\frac14,\frac12,-\frac14$ in
fractional coordinates. Inversion leaves $0$ and $\frac12$ unchanged
modulo a reciprocal lattice vector and pairs $\frac14$ with $-\frac14$.
The three stars thus have weights $\frac14,\frac14,\frac12$.
For a lattice translation of one cell, the Fourier phase is
$e^{-2\pi i q}$. If the matrix element has the same value $F$ at
$q=\pm\frac14$, the contribution of this pair to the Fourier sum is

$$
\frac{1}{4}\left(e^{-i\pi/2}F+e^{i\pi/2}F\right)=0.
$$

Using the star weight with the phase at $q=\frac14$ alone would
give $-iF/2$. The
real-space screened interaction
therefore requires a sum over reconstructed members, each with weight
$1/N_q$. The same distinction between star and member weights applies
to the k sums in the dielectric head and wing.

## Real-space atom pairs

A symmetry operation can move the two atoms of a pair into different
cells. Let atom $I$ map to atom $I'$ in cell $\mathbf L_I$, so that
$W\boldsymbol\tau_I+\mathbf t=\boldsymbol\tau_{I'}+\mathbf L_I$.
Then the pair $(I,\mathbf 0),(J,\mathbf R)$ maps to
$(I',\mathbf L_I),(J',W\mathbf R+\mathbf L_J)$. Translating both
centers back by $\mathbf L_I$ puts the first in the reference cell and
leaves the second in cell

$$
\mathbf R'=W\mathbf R+\mathbf L_J-\mathbf L_I.
$$

For example, if both atoms move into the same cell under the operation
and $\mathbf R=\mathbf 0$, their common shift cancels. If only the
second atom crosses a cell boundary, its cell shift must be retained.
This mapping groups the triples $(I,J,\mathbf R)$ into stars
{cite:p}`CaoY25`. The other blocks in a star follow by rotating both
indices of the representative block. Exchange and the self-energy
require orbital rotations, while the density response and screened
interaction require rotations of the auxiliary functions. A general
spin rotation of the exchange or self-energy matrix couples all four
spin blocks.

## Bloch phases in k-star reconstruction

The cell shift $\mathbf L_I$ also enters the reconstruction of Bloch
states. Moving an orbital to a different cell changes its phase in the
Bloch sum, even when the orbital itself is unchanged.

### Bloch phase convention

The phase in a Bloch sum can depend on the lattice translation
$\mathbf R$ alone or on the full position of the orbital center
$\mathbf R+\boldsymbol\tau_I$. Let $b=0$ in the first convention and
$b=1$ in the second. With $\zeta=\pm1$ denoting the sign in the
exponent, the Bloch orbital on atom $I$ is

$$
|I,\mathbf k\rangle = \frac{1}{\sqrt{N_k}}\sum_{\mathbf R}
 e^{i\zeta\mathbf k\cdot(\mathbf R+b\boldsymbol\tau_I)}|I,\mathbf R\rangle,
$$

where the orbital index is suppressed because only the center enters
the phase. The NAO Bloch sums
correspond to $(\zeta,b)=(+1,0)$. For $b=0$, translational invariance gives

$$
\begin{aligned}
H_{IJ}(\mathbf k)
&=\sum_{\mathbf R}e^{i\zeta\mathbf k\cdot\mathbf R}
 \langle I,\mathbf 0|\hat H|J,\mathbf R\rangle\\
&=\sum_{\mathbf R}e^{-i\zeta\mathbf k\cdot\mathbf R}
 \langle I,\mathbf R|\hat H|J,\mathbf 0\rangle,
\end{aligned}
$$

so the sign of the Fourier phase depends on which orbital carries the
translation. Interchanging the translated and untranslated centers reverses the
sign in the exponential without changing the Bloch convention.

### From the representative to a member

Consider the operation that takes a member $\mathbf k$ to its
representative $\mathbf K$ and atom $I$ to atom $J$ in cell $\mathbf L_I$.
Writing $\mathbf p=\eta\mathbf k$ to include possible time reversal gives

$$
W\boldsymbol\tau_I+\mathbf t=\boldsymbol\tau_J+\mathbf L_I,\qquad
W^{-T}\mathbf p=\mathbf K+\mathbf G.
$$

An orbital initially in cell $\mathbf R$ moves to
$\mathbf R'=W\mathbf R+\mathbf L_I$. Substituting this relation into
the Bloch phase and dropping the integer multiple of $2\pi$ from
$\mathbf G\cdot(\mathbf R'-\mathbf L_I)$ gives

$$
\begin{aligned}
\mathbf p\cdot(\mathbf R+b\boldsymbol\tau_I)
&=\mathbf K\cdot(\mathbf R'+b\boldsymbol\tau_J)
-\mathbf K\cdot\mathbf L_I\\
&\quad+b(\mathbf p\cdot\boldsymbol\tau_I-\mathbf K\cdot\boldsymbol\tau_J)
\pmod{2\pi}.
\end{aligned}
$$

The first term on the right is the phase of the representative Bloch
sum. The remaining terms are independent of $\mathbf R'$. To recover
the member from the representative, the rotation from atom $J$ back
to atom $I$ must be multiplied by the inverse phase

$$
P_I=\exp\{i\zeta[\mathbf K\cdot(\mathbf L_I+b\boldsymbol\tau_J)
                 -b\mathbf p\cdot\boldsymbol\tau_I]\}.
$$

For the NAO convention $(\zeta,b)=(+1,0)$ this reduces to
$P_I=e^{i\mathbf K\cdot\mathbf L_I}$. In fractional coordinates the
dot product includes a factor of $2\pi$. This phase is attached to
the orbital coefficient because the atom has changed cells.
On the four-point mesh above, for example, inversion takes an atom
at $1/2$ to its image at $-1/2$, so $L_I=-1$. To reconstruct
$k=-1/4$ from $K=1/4$, the phase is $e^{-i\pi/2}=-i$, even for
an $s$ orbital.

Let $M_{JI}$ be the block of the transformation matrix $M$ that
rotates the orbitals on $J$ back to $I$ and multiplies them by $P_I$.
With bands in rows and orbitals in columns of the coefficient matrix
$C$, the spatial transformation acts from the right, $C'=CM$.
For a diagonal matrix $f$ of occupations, the
density matrix therefore transforms as

$$
D'= (CM)^T f (CM)^* = M^T D M^*,\qquad D=C^T f C^*.
$$

The same rule holds for the
imaginary-time Green's function
with the occupations replaced by $g_{n\mathbf k}(\tau)$. For scalar
states, time reversal conjugates the entire spatial result, giving
$(CM)^*$ and $M^\dagger D^* M$. For spinors, the transformation also
includes the spin rotation and the spin flip under time reversal.

When differentiating the reconstructed states with respect to
$\mathbf k$, the derivative also acts on $P_I$. At fixed reciprocal
lattice vector $\mathbf G$, the relation
$\mathbf K=W^{-T}\eta\mathbf k-\mathbf G$ gives the Cartesian derivative

$$
\nabla_{\mathbf k}P_I=i\zeta\eta P_I
[W^{-1}(\mathbf L_I+b\boldsymbol\tau_J)-b\boldsymbol\tau_I].
$$

### Equivalent reciprocal labels

Shifting $\mathbf k$ by a reciprocal vector $\mathbf G$ multiplies the
Bloch orbital on atom $I$ by $e^{i\zeta b\mathbf G\cdot\boldsymbol\tau_I}$.
To leave the physical state unchanged, the coefficient must acquire the
inverse factor $Q_I(\mathbf G)=e^{-i\zeta b\mathbf G\cdot\boldsymbol\tau_I}$.
Suppose $\mathbf K_{\rm in}$ differs from the representative $\mathbf K$
by a reciprocal lattice vector, and likewise $\mathbf k_{\rm out}$
from the member $\mathbf k$. The coefficient on atom $J$ first acquires
the factor $Q_J(\mathbf K-\mathbf K_{\rm in})$. After the spatial
transformation and any time reversal, the coefficient on atom $I$
acquires the factor $Q_I(\mathbf k_{\rm out}-\mathbf k)$. If this last
factor is absorbed into $M$ before time reversal, it enters as its
complex conjugate. Both factors are unity for $b=0$.
