# Screened Coulomb interaction

The presence of an external charge in an electronic system induces
a redistribution of the electron density.
The resulting electrostatic potential modifies the interaction
between the external charge and another test charge.
This phenomenon is known as *electronic screening*.
Since the electronic response depends on both the spatial and
temporal variations of the perturbation, the **screened Coulomb
interaction** $W$ is generally nonlocal and frequency dependent.

The screened interaction is a central quantity in GW calculations
of quasiparticle energies and in the construction of effective
interactions for low-energy models.
Within the random-phase approximation (RPA), we can construct
$W$ from the bare Coulomb interaction and the
independent-particle density response [$\chi_0$](chi0.md).

## Microscopic dielectric function

Consider a weak external perturbing potential
$\delta v_{\rm ext}(\mathbf r,i\omega)$.
The induced change in the electron density gives rise to an
additional Hartree potential.
The total perturbing potential is therefore

$$
\delta v_{\rm tot}
=\delta v_{\rm ext}+v\delta n,
$$

where $v$ is the bare Coulomb interaction.
Here and in the following, we suppress the frequency argument
and use operator notation, with spatial integrations implied.

The **microscopic dielectric function**
$\varepsilon(\mathbf r,\mathbf r';i\omega)$ relates the external
and total perturbing potentials through

$$
\delta v_{\rm ext}(\mathbf r,i\omega)
=\int d\mathbf r'\,
\varepsilon(\mathbf r,\mathbf r';i\omega)
\delta v_{\rm tot}(\mathbf r',i\omega).
$$
In terms of the irreducible polarization function at full interaction strength, $P:=P_{\lambda=1}$,
the induced density change is
$$
\delta n=P\delta v_{\rm tot}.
$$
Substituting this relation into the expression for the total
potential, we obtain
$$
\delta v_{\rm ext}=(I-vP)\delta v_{\rm tot},
$$
and hence
$$
\varepsilon=I-vP.
$$
Within RPA, the irreducible polarization function is approximated by the independent-particle density response, $P=\chi_0$.

To introduce the screened Coulomb interaction, consider an
external test charge density $\rho_{\rm ext}$ producing the
bare potential $\delta v_{\rm ext}=v\rho_{\rm ext}$.
We define $W$ as the operator that maps the external charge
density to the total perturbing potential,

$$
\delta v_{\rm tot}=W\rho_{\rm ext}.
$$

Since $\delta v_{\rm tot}=\varepsilon^{-1}\delta v_{\rm ext}$,
we obtain

$$
W=\varepsilon^{-1}v.
$$

Equivalently, the screened Coulomb interaction satisfies the Dyson equation
$$
W=v+vPW.
$$
We can also express $W$ in terms of the reducible density response $\chi:=\chi_{\lambda=1}$.
Using $\delta n=\chi\delta v_{\rm ext}$, we obtain
$$
\delta v_{\rm tot}=(I+v\chi)\delta v_{\rm ext}.
$$
It follows that
$$
\varepsilon^{-1}=I+v\chi,
\qquad
W=v+v\chi v.
$$
The second term describes the interaction mediated by the
induced electron density.


## Dielectric matrix in the auxiliary basis

We expand the independent-particle density response in
auxiliary basis functions (ABFs) $P_\mu$.
Temporarily including the cell labels in the auxiliary indices,
we define the matrix elements of the bare and screened Coulomb interactions as
$$
V_{\mu\nu}:=\langle P_\mu|v|P_\nu\rangle,
\qquad
W_{\mu\nu}:=\langle P_\mu|W|P_\nu\rangle.
$$
Substituting the auxiliary-basis expansion of $\chi_0$,
Eq. {eq}`rpa-response-expansion` at $\lambda=0$,
into the RPA Dyson equation for $W$, we obtain
$$
\begin{aligned}
W_{\mu\nu}
&=V_{\mu\nu}+\langle P_\mu|v\chi_0 W|P_\nu\rangle\\
&=V_{\mu\nu}+\sum_{\kappa\lambda}
\langle P_\mu|v|P_\kappa\rangle
\chi_{0,\kappa\lambda}
\langle P_\lambda|W|P_\nu\rangle\\
&=V_{\mu\nu}+\sum_{\kappa\lambda}
V_{\mu\kappa}\chi_{0,\kappa\lambda}W_{\lambda\nu}.
\end{aligned}
$$
Here $V$ and $W$ are matrices of operator matrix elements,
whereas $\chi_0$ is a matrix of expansion coefficients.

Restoring the cell labels and applying the lattice Fourier
transform, Eq. {eq}`rpa-lattice-fourier`, we obtain an
independent matrix Dyson equation at each momentum transfer
$\mathbf q$ and imaginary frequency $i\omega$,
$$
W=V+V\chi_0 W.
$$
Introducing the **dielectric matrix**
$$
\varepsilon(\mathbf q,i\omega)
:=I-V(\mathbf q)\chi_0(\mathbf q,i\omega),
$$
we obtain
$$
W=\varepsilon^{-1}V.
$$

The Coulomb matrix $V$ is Hermitian and positive semidefinite.
For a time-reversal-invariant reference, $\chi_0$ is Hermitian
and negative semidefinite on the imaginary-frequency axis.
Their product $V\chi_0$, however, is not necessarily Hermitian.
Moreover, some matrix elements of $\varepsilon$ can diverge
in the [long-wavelength limit](#long-wavelength-limit) even for an insulator.
To address both issues, we introduce the
**symmetrized dielectric matrix**
$$
\tilde\varepsilon:=I-V^{1/2}\chi_0 V^{1/2},
$$
where $V^{1/2}$ is the positive semidefinite square root of $V$.
This symmetrization has been widely used in GW calculations
in different frameworks {cite:p}`ShishkinM06,JiangH13,WilhelmJ17,RenX21`.
Since
$$
\begin{aligned}
\varepsilon V^{1/2} &= V^{1/2}\tilde\varepsilon \\
\varepsilon^{-1}V^{1/2} &= V^{1/2}\tilde\varepsilon^{-1},
\end{aligned}
$$
we can evaluate the screened Coulomb matrix as
$$
W=V^{1/2}\tilde\varepsilon^{-1}V^{1/2}.
$$
The matrix to be inverted is now Hermitian and positive definite,
allowing us to use efficient numerical methods such as Cholesky factorization.
Since $\chi_0$ is negative semidefinite, for any nonzero vector
$x$ and $y=V^{1/2}x$, we have
$$
x^\dagger\tilde\varepsilon x
=\lVert x\rVert^2-y^\dagger\chi_0 y
\geq\lVert x\rVert^2>0.
$$
The eigenvalues of $\tilde\varepsilon^{-1}$ therefore lie in
$(0,1]$.
Subtracting the bare Coulomb interaction gives the induced or correlation
part of the screened interaction,
$$
W^{\rm c}:=W-V
=V^{1/2}(\tilde\varepsilon^{-1}-I)V^{1/2},
$$
which is negative semidefinite on the imaginary-frequency axis.
In GW calculations, $V$ and $W^{\rm c}$ give rise to the exchange
and correlation parts of the self-energy, respectively.

## Long-wavelength correction to the dielectric matrix

In a three-dimensional periodic system, the long-range nature
of the Coulomb interaction gives rise to a divergence proportional
to $1/q^2$ as $q=|\mathbf q|\to0$.
For an insulator, however, the corresponding components of the
independent-particle density response vanish in this limit.
The two effects compensate each other in the symmetrized
dielectric matrix, yielding finite but generally
direction-dependent limits.

A direct evaluation of $\chi_0$ at $\mathbf q=\mathbf 0$ does
not retain the leading-order terms needed to obtain these limits.
We therefore evaluate the long-wavelength behavior of the
relevant matrix elements analytically
{cite:p}`RenX21,ZhangMY26`.

### Long-wavelength limit

In a plane-wave basis, it is convenient to partition the
dielectric matrix into three blocks.
The *head* corresponds to $\mathbf G=\mathbf G'=\mathbf 0$,
the *wings* to exactly one zero reciprocal lattice vector,
and the *body* to two nonzero reciprocal lattice vectors.

In the auxiliary basis, an analogous partition can be obtained
by diagonalizing the Coulomb matrix.
A single eigenvalue diverges as $\mathbf q\to\mathbf 0$,
while the remaining eigenvalues stay finite.
The corresponding eigenvector plays the role of the
$\mathbf G=\mathbf 0$ plane wave.
For a three-dimensional insulator, the independent-particle
response and the square root of the Coulomb matrix have the
following asymptotic behavior:
$$
\chi_0=
\begin{pmatrix}
O(q^2)&O(q)\\
O(q)&O(1)
\end{pmatrix},
\qquad
V^{1/2}=
\begin{pmatrix}
O(q^{-1})&0\\
0&O(1)
\end{pmatrix}.
$$
The ordinary and symmetrized dielectric matrices therefore
behave as
$$
\varepsilon=
\begin{pmatrix}
O(1)&O(q^{-1})\\
O(q)&O(1)
\end{pmatrix},
\qquad
\tilde\varepsilon=
\begin{pmatrix}
O(1)&O(1)\\
O(1)&O(1)
\end{pmatrix}.
$$
Symmetrization distributes the Coulomb singularity between
the two sides of the response matrix, so that all blocks remain finite as $q\to0$,
as illustrated in {numref}`dielectric-blocks`.

```{figure} ../assets/theory_screening.png
:name: dielectric-blocks
:alt: The response head vanishes as q squared and each wing as q. Two factors of one over q cancel the head scaling, and one cancels the wing scaling.
:width: 100%

Long-wavelength limit of the independent-particle response and the
symmetrized dielectric matrix for a three-dimensional insulator.
```

At fixed $i\omega$ and $\hat{\mathbf q}$, denote the limiting head by
$h$, the vertical wing by $\mathbf w$, and the body by $\mathcal B$.
Block inversion gives

$$
\tilde\varepsilon =
\begin{pmatrix} h & \mathbf w^\dagger \\ \mathbf w & \mathcal B \end{pmatrix},
\qquad
(\tilde\varepsilon^{-1})_{00}
=\frac{1}{h-\mathbf w^\dagger\mathcal B^{-1}\mathbf w}.
$$

The **macroscopic dielectric function** is given by
$$
\varepsilon_{\rm M}(\hat{\mathbf q},i\omega)
=\frac{1}{(\tilde\varepsilon^{-1})_{00}}
=h-\mathbf w^\dagger\mathcal B^{-1}\mathbf w.
$$
Even when the external perturbation varies slowly on the
scale of the unit cell, the induced density can exhibit
microscopic variations due to the inhomogeneity of the
electronic ground state.
The resulting microscopic electric fields in turn modify
the macroscopic response.
These **local-field effects** {cite:p}`AdlerSL62,WiserN63`
are accounted for by the term
$\mathbf w^\dagger\mathcal B^{-1}\mathbf w$.
Neglecting the wings amounts to neglecting local-field
effects, giving $\varepsilon_{\rm M}=h$.
Since $\mathcal B$ is positive definite, local-field effects
reduce or leave unchanged the macroscopic dielectric function
on the imaginary-frequency axis.

### Head tensor

For $\mathbf q=q\hat{\mathbf q}$, the directional head is
$$
h(\hat{\mathbf q},i\omega)
=\lim_{q\to0}\tilde\varepsilon_{00}(q\hat{\mathbf q},i\omega)
=\hat q_{\alpha}\,\tilde\varepsilon^{\alpha\beta}(i\omega)\,\hat q_{\beta}.
$$
The tensor $\tilde\varepsilon^{\alpha\beta}$ describes the directional
dependence of the macroscopic dielectric function in the absence of local-field effects.
To evaluate it, we project the transition densities onto
the $\mathbf G=\mathbf 0$ plane wave.
Consider a transition from an occupied state $(n,\mathbf k)$ to an empty state $(m,\mathbf k+\mathbf q)$.
The plane-wave projection of the transition density reads
$$
\langle\mathbf q|\rho_{n\mathbf k,m,\mathbf k+\mathbf q}\rangle
=\frac{M_{nm}(\mathbf k,\mathbf q)}{\sqrt{N_k\Omega}},
$$
where
$$
\begin{aligned}
M_{nm}(\mathbf k,\mathbf q)
&:=\langle\psi_{n\mathbf k}|e^{-i\mathbf q\cdot\mathbf r}
|\psi_{m,\mathbf k+\mathbf q}\rangle
=\langle u_{n\mathbf k}|u_{m,\mathbf k+\mathbf q}\rangle,
\end{aligned}
$$
$\Omega$ is the primitive-cell volume, and $u_{n\mathbf k}$
is the cell-periodic part of the Bloch state.
Expanding $M_{nm}(\mathbf k,\mathbf q)$ with respect to $\mathbf q$
and using the orthogonality of the states at fixed $\mathbf k$, we obtain
$$
M_{nm}(\mathbf k,\mathbf q)
=\mathbf q\cdot
\langle u_{n\mathbf k}|\nabla_{\mathbf k}u_{m\mathbf k}\rangle
+O(q^2).
$$
Differentiating the eigenvalue equation for $u_{m\mathbf k}$
with respect to $\mathbf k$ and projecting onto
$u_{n\mathbf k}$ gives
$$
\langle u_{n\mathbf k}|\nabla_{\mathbf k}u_{m\mathbf k}\rangle
=\frac{\langle u_{n\mathbf k}|\nabla_{\mathbf k}H_{\mathbf k}|u_{m\mathbf k}\rangle}
{\epsilon_{m\mathbf k}-\epsilon_{n\mathbf k}}
=\frac{\mathbf v_{nm}(\mathbf k)}{\Delta_{mn}(\mathbf k)},
$$
where $\mathbf v_{nm}$ is the velocity matrix element,
and $\Delta_{mn}(\mathbf k):=\epsilon_{m\mathbf k}-\epsilon_{n\mathbf k}$.
We therefore obtain
$$
M_{nm}(\mathbf k,\mathbf q)
=\frac{\mathbf q\cdot\mathbf v_{nm}(\mathbf k)}
{\Delta_{mn}(\mathbf k)}+O(q^2).
$$ (screened-transition-head)

Using Eq. {eq}`rpa-band-sum-paired`, we obtain the head of the independent-particle response[^head-normalization],
$$
\begin{aligned}
\chi_{0,00}(\mathbf q,i\omega)
={}&-\sum_\sigma g_\sigma\sum_{\mathbf k}w_{\mathbf k}
\sum_{n\in{\rm occ}}\sum_{m\in{\rm vir}}
\frac{2(\epsilon_{m,\mathbf k+\mathbf q}-\epsilon_{n\mathbf k})}
{(\epsilon_{m,\mathbf k+\mathbf q}-\epsilon_{n\mathbf k})^2+\omega^2}
|M_{nm}(\mathbf k,\mathbf q)|^2.
\end{aligned}
$$
Since $M_{nm}=O(q)$, the response head vanishes as $q^2$,
canceling the divergence of $V_{00}=4\pi/(\Omega q^2)$.
Substituting Eq. {eq}`screened-transition-head` into
$\tilde\varepsilon_{00}=1-V_{00}\chi_{0,00}$
and taking the long-wavelength limit gives the head tensor
$$
\begin{aligned}
\tilde\varepsilon^{\alpha\beta}(i\omega)
={}&\delta_{\alpha\beta}
+\frac{4\pi}{\Omega}
\sum_\sigma g_\sigma\sum_{\mathbf k}w_{\mathbf k}
\sum_{n\in{\rm occ}}\sum_{m\in{\rm vir}}
\frac{2v^\alpha_{nm}(\mathbf k)v^\beta_{mn}(\mathbf k)}
{\Delta_{mn}(\mathbf k)
[\Delta_{mn}^2(\mathbf k)+\omega^2]}.
\end{aligned}
$$ (screened-head-tensor)

The spin index on the energies and velocities is implicit.
The factor of two comes from combining the forward and reverse
transitions, independently of the spin multiplicity $g_\sigma$.
Since $v^\beta_{mn}=(v^\beta_{nm})^*$, projection along
$\hat{\mathbf q}$ gives $|\hat{\mathbf q}\cdot\mathbf v_{mn}|^2$ in
the numerator.
Therefore, each transition makes a nonnegative contribution to the projected head.

### Wing vector

The evaluation of the wing is similar to that of the head.
For the vertical wing, however, we expand the transition density
in ABFs instead of projecting it onto the $\mathbf G=\mathbf 0$ plane wave,
while retaining the plane-wave projection for its complex conjugate.
The corresponding mixed response is
$$
\begin{aligned}
\chi_{0,\mu0}(\mathbf q,i\omega)
={}&-\sum_\sigma g_\sigma\sum_{\mathbf k}w_{\mathbf k}
\sum_{n\in{\rm occ}}\sum_{m\in{\rm vir}}
\frac{2\Delta_{mn}(\mathbf k)}
{\Delta_{mn}^2(\mathbf k)+\omega^2}\\
&\qquad{}\times D^\mu_{\sigma nm}(\mathbf k,\mathbf 0)
M_{nm}^*(\mathbf k,\mathbf q)+O(q^2).
\end{aligned}
$$
Since $M_{nm}=O(q)$, we need only the values of the
transition density coefficients and energy differences
at $\mathbf q=\mathbf 0$ to obtain the linear term.

Upon substitution of Eq. {eq}`screened-transition-head`,
the transition energy in the numerator cancels that in
the denominator of $M_{nm}^*$, giving
$$
\chi_{0,\mu0}(\mathbf q,i\omega)
=-2q_\alpha
\sum_\sigma g_\sigma\sum_{\mathbf k}w_{\mathbf k}
\sum_{n\in{\rm occ}}\sum_{m\in{\rm vir}}
\frac{D^\mu_{\sigma nm}(\mathbf k,\mathbf 0)
v^\alpha_{mn}(\mathbf k)}
{\Delta_{mn}^2(\mathbf k)+\omega^2}
+O(q^2).
$$
The linear dependence on $q$ cancels the divergence of
$\sqrt{V_{00}}=\sqrt{4\pi/\Omega}/q$.
Before applying the remaining Coulomb factor on the auxiliary
index, we define the wing vector for each Cartesian direction
$\alpha$ as
$$
\begin{aligned}
A^\alpha_\mu(i\omega)
&:=-\sqrt{\frac{4\pi}{\Omega}}
\lim_{q\to0}\frac{\chi_{0,\mu0}(q\mathbf e_\alpha,i\omega)}{q}\\
&=2\sqrt{\frac{4\pi}{\Omega}}
\sum_\sigma g_\sigma\sum_{\mathbf k}w_{\mathbf k}
\sum_{n\in{\rm occ}}\sum_{m\in{\rm vir}}
\frac{D^\mu_{\sigma nm}(\mathbf k,\mathbf 0)
v^\alpha_{mn}(\mathbf k)}
{\Delta_{mn}^2(\mathbf k)+\omega^2},
\end{aligned}
$$ (screened-wing-vector)
where $\mathbf e_\alpha$ is the unit vector along direction $\alpha$.

Let $u_\lambda$ denote a Coulomb eigenvector with finite
eigenvalue $v_\lambda$, satisfying $Vu_\lambda=v_\lambda u_\lambda$.
Projecting $A^\alpha$ onto these eigenvectors and applying
the remaining Coulomb factor gives the vertical wing
$$
w_\lambda(\hat{\mathbf q},i\omega)
=\sqrt{v_\lambda}\sum_\alpha \hat q_\alpha\,
u_\lambda^\dagger A^\alpha(i\omega).
$$
The horizontal wing is its Hermitian conjugate $\mathbf w^\dagger$.

## Screened interaction in real space and imaginary time

In the space-time formulation of GW,
the self-energy involves $W^{\rm c}$ in real space and imaginary time.
We first perform the inverse lattice Fourier transform,
$$
W^{\rm c}(\mathbf R,i\omega)
=\frac{1}{N_q}\sum_{\mathbf q}
e^{-i\mathbf q\cdot\mathbf R}W^{\rm c}(\mathbf q,i\omega).
$$
Although the symmetrized dielectric matrix remains finite in the long-wavelength limit,
the two factors of $V^{1/2}$ in $W^{\rm c}$ generally give rise to a $1/q^2$ divergence in its head.
The $\mathbf q=\mathbf 0$ contribution to the lattice sum therefore requires separate treatment.

Since $W^{\rm c}$ is even in imaginary frequency,
the inverse Fourier transform to imaginary time reduces
to a cosine transform,
$$
W^{\rm c}(\mathbf R,i\tau)
=\frac{1}{\pi}\int_0^\infty d\omega\,
\cos(\omega\tau)W^{\rm c}(\mathbf R,i\omega).
$$
On the minimax grids, we approximate this transform by
{cite:p}`LiuP16,ZhangMY26`
$$
W^{\rm c}(\mathbf R,i\tau_l)
\simeq\sum_j\xi_{lj}\cos(\tau_l\omega_j)
W^{\rm c}(\mathbf R,i\omega_j),
$$ (screened-wc-discrete)
where the inverse cosine transformation weights $\xi_{lj}$ include the factor $1/\pi$.
The two transforms can be performed in either order.

[^head-normalization]: The two plane-wave projections contribute
    a factor $1/(N_k\Omega)$. We include $1/N_k$ in the integration
    weights $w_{\mathbf k}$ and associate $1/\Omega$ with the Coulomb factor.
    Accordingly, $\chi_{0,00}:=\Omega\langle\mathbf q|\chi_0|\mathbf q\rangle$. 
