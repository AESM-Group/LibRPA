# Numerical atomic orbitals

## Definition

A numerical atomic orbital (NAO) is the product of a tabulated radial
function and a spherical harmonic {cite:p}`BlumV09`. An orbital centered on
atom $I$ in cell $\mathbf R$ is written as

$$
\varphi_{Ii\mathbf R}(\mathbf r)
= u_{I\kappa l}(|\mathbf x|)\,Y_{lm}(\widehat{\mathbf x}),
\qquad i=(\kappa,l,m).
$$

Here $\mathbf x=\mathbf r-\boldsymbol\tau_I-\mathbf R$ is the displacement
from the orbital center to $\mathbf r$. The index $\kappa$ distinguishes
radial functions with the same angular momentum $l$. Each radial function
contributes a shell of $2l+1$ orbitals, one for each value of $m$.
For example, two $s$ shells and one $p$ shell give five orbitals on an atom.

## Radial part

Gaussian- and Slater-type orbitals have fixed analytic radial forms.
For an NAO, the radial function is tabulated on a grid and typically
truncated at a cutoff radius $r_{\rm cut}$. Two such orbitals can
overlap only if the distance between their centers is less than the
sum of their cutoff radii.

The NAO basis on atom $I$ is defined by the set of angular momenta $l$
and the radial functions $u_{I\kappa l}$ chosen for each $l$. The
construction of these functions depends on the program. For example,
FHI-aims obtains the radial functions of free atoms and ions by solving
the radial Schrödinger equation in the corresponding Kohn–Sham potential
{cite:p}`BlumV09`. For hydrogen-like functions, it uses a Coulomb
potential with an effective charge $Z_{\rm eff}$. A confinement potential
ensures that the radial functions vanish at the cutoff. ABACUS imposes
the same boundary condition by expanding each radial function in
spherical Bessel functions $j_l(qr)$ with wave numbers $q$ chosen so
that $j_l(qr_{\rm cut})=0$ {cite:p}`ChenM10`.

## Angular part

The spherical harmonics $Y_{lm}$ are generally complex. To avoid complex
arithmetic in real-space integrals, DFT programs commonly use real
spherical harmonics (RSH). For each $l$, the RSH are related to the
complex spherical harmonics (CSH) by a unitary transformation. The
transformation matrix depends on the ordering and signs of the RSH,
which can differ between programs.

## Bloch sums and band coefficients

Consider a Born–von Karman supercell of $N_k$ primitive cells and the
corresponding uniform mesh of $N_k$ wave vectors. At each $\mathbf k$,
a basis for the Bloch states is formed by combining translated copies
of each NAO. In the cell phase convention used by FHI-aims and
ABACUS, the Bloch sum for orbital $a$ is

$$
\varphi_{a\mathbf k}(\mathbf r)
= \frac{1}{\sqrt{N_k}}\sum_{\mathbf R}
 e^{i\mathbf k\cdot\mathbf R}\varphi_{a\mathbf R}(\mathbf r).
$$

Here $a=(I,i)$ labels orbital $i$ on atom $I$. The phase factors
$e^{i\mathbf k\cdot\mathbf R}$ generally make the Bloch sums complex
even for real NAOs. A normalized one-electron state in band $n$ is
expanded in these Bloch sums as

$$
\psi_{n\mathbf k}(\mathbf r)
= \sum_a c^{a}_{n}(\mathbf k)\,\varphi_{a\mathbf k}(\mathbf r).
$$

Since NAOs on different centers can overlap, their Bloch sums are
generally nonorthogonal. The coefficient vector $c_n(\mathbf k)$
therefore satisfies the generalized eigenvalue equation

$$
H(\mathbf k)c_n(\mathbf k)
= \epsilon_{n\mathbf k} S(\mathbf k)c_n(\mathbf k),
$$

where $\epsilon_{n\mathbf k}$ is the energy of band $n$ at $\mathbf k$
and $H(\mathbf k)$ is the mean-field Hamiltonian matrix in the basis
of Bloch sums. The overlap matrix $S(\mathbf k)$ has elements

$$
S_{ab}(\mathbf k)
= \langle\varphi_{a\mathbf k}|\varphi_{b\mathbf k}\rangle.
$$

The same overlap matrix enters the orthonormality condition for the
Bloch states,

$$
\sum_{ab} c^{a*}_{n}(\mathbf k) S_{ab}(\mathbf k)c^{b}_{m}(\mathbf k)
=\delta_{nm}.
$$
