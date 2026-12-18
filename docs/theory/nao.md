# Numerical atomic orbitals

## Definition

A numerical atomic orbital (NAO) is the product of a tabulated radial
function and a spherical harmonic {cite:p}`BlumV09`.
For an orbital centered on atom $I$ at position $\boldsymbol{\tau}_I$
in the reference cell and translated by the lattice vector $\mathbf R$,
$$
\varphi_{Ii\mathbf R}(\mathbf r)
= u_{I\kappa l}(|\mathbf x|)\,Y_{lm}(\widehat{\mathbf x}),
\qquad
\mathbf x=\mathbf r-\boldsymbol{\tau}_I-\mathbf R,
\qquad i=(\kappa,l,m).
$$
The index $\kappa$ distinguishes radial functions with the same angular momentum $l$.
Each radial function generates a shell of $2l+1$ orbitals,
one for each $m=-l,\ldots,l$.
For example, two $s$ shells and one $p$ shell give five orbitals on an atom.

## Radial part

Unlike Gaussian- and Slater-type orbitals,
which have prescribed analytic radial forms,
NAOs use radial functions tabulated on a grid.
These functions typically vanish at and beyond a cutoff radius $r_{\rm cut}$.
Two orbitals with finite cutoffs can have a nonzero overlap
only if the distance between their centers is less than the sum of their cutoff radii.

The basis on atom $I$ is specified by the angular momenta $l$
and the radial functions $u_{I\kappa l}$ selected for each $l$.
How these functions are constructed depends on the program.
FHI-aims, for example, generates free-atom and ionic radial functions
by solving the radial Schrödinger equation in the corresponding Kohn–Sham potential {cite:p}`BlumV09`.
It can also generate hydrogen-like functions using a Coulomb potential with an effective charge $Z_{\rm eff}$ and
uses a confinement potential to make the radial functions vanish at the cutoff.
ABACUS imposes the cutoff boundary condition by expanding each radial function
in spherical Bessel functions $j_l(qr)$, with wave numbers $q$ chosen so that $j_l(qr_{\rm cut})=0$ {cite:p}`ChenM10`.

## Angular part

The standard complex spherical harmonics are generally complex-valued.
Electronic-structure programs commonly use real spherical harmonics instead
so that the localized orbitals are real.
For each $l$, a unitary transformation relates the two sets of $2l+1$ harmonics.
The transformation matrix depends on the ordering and sign conventions for the real
harmonics, which can differ between programs.

## Bloch sums and band coefficients

Consider a Born–von Karman supercell containing $N_k$ primitive cells and the
corresponding uniform mesh of $N_k$ wave vectors.
At each $\mathbf k$, translated copies of an NAO are combined into a Bloch sum.
In the cell phase convention used by FHI-aims and ABACUS, the phase
depends on the lattice translation $\mathbf R$:
$$
\varphi_{a\mathbf k}(\mathbf r)
= \frac{1}{\sqrt{N_k}}\sum_{\mathbf R}
 e^{i\mathbf k\cdot\mathbf R}\varphi_{a\mathbf R}(\mathbf r),
\qquad a=(I,i).
$$
Here the sum runs over the $N_k$ cells of the supercell.
Even when the localized orbitals are real,
the phase factors generally make the Bloch sums complex.
A one-electron state in band $n$ is expanded as
$$
\psi_{n\mathbf k}(\mathbf r)
= \sum_a c^{a}_{n}(\mathbf k)\,\varphi_{a\mathbf k}(\mathbf r).
$$

The Bloch sums are generally nonorthogonal.
Their overlap matrix has elements
$$
S_{ab}(\mathbf k)
= \langle\varphi_{a\mathbf k}\mid\varphi_{b\mathbf k}\rangle.
$$
With $H(\mathbf k)$ denoting the mean-field Hamiltonian matrix in this basis,
the coefficient vector $c_n(\mathbf k)$ satisfies the generalized eigenvalue equation
$$
H(\mathbf k)c_n(\mathbf k)
= \epsilon_{n\mathbf k} S(\mathbf k)c_n(\mathbf k),
$$
where $\epsilon_{n\mathbf k}$ is the energy of band $n$ at $\mathbf k$.
At a fixed $\mathbf k$, orthonormality of the band states therefore requires
$$
\sum_{ab} c^{a*}_{n}(\mathbf k) S_{ab}(\mathbf k)c^{b}_{m}(\mathbf k)
=\delta_{nm}.
$$
