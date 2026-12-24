# Quasiparticle energies in the GW approximation

Adding an electron to an interacting system or removing one
induces a redistribution of the surrounding electron density.
The added electron or hole, together with the response of the
other electrons, can often be described as a **quasiparticle**.
Its energy generally differs from the corresponding Kohn–Sham
(KS) eigenvalue.

The GW approximation accounts for this response through the
screened Coulomb interaction [$W$](screened_interaction.md)
and provides a practical approach to calculating quasiparticle
energies {cite:p}`HedinL65,AryasetiawanF98`.

## Self-energy and quasiparticle energies

### One-particle Green's function and self-energy

The noninteracting Green's function $G^0$ in Eq. {eq}`rpa-green-band`
describes the propagation of an electron or hole in the KS system.
For the interacting system, the corresponding one-particle
Green's function $G$ also accounts for the interaction of the
electron or hole with the other electrons.
The effects of exchange and correlation on its propagation
are described by the **self-energy** $\Sigma$, a generally
nonlocal and frequency-dependent operator.

Taking the KS system as the reference and keeping the Hartree
potential fixed, we relate the two Green's functions through
the Dyson equation {cite:p}`AryasetiawanF98`,
$$
G^{-1}(z)=[G^0(z)]^{-1}
-[\Sigma(z)-v_{\rm xc}],
$$ (gw-dyson)
where $z$ is the complex frequency measured relative to the
chemical potential $\mu$.
The inverse KS Green's function is
$$
\left[G^0(z)\right]^{-1}=z+\mu-\hat h^{\rm KS},
\qquad
\hat h^{\rm KS}=\hat t+v_{\rm ext}+v_{\rm H}+v_{\rm xc},
$$
where $\hat t$ is the one-electron kinetic energy operator.
Here we use operator notation and suppress the spin index.
The subtraction of the KS exchange-correlation potential
$v_{\rm xc}$ ensures that the self-energy replaces rather
than supplements the exchange and correlation already
included in the KS Hamiltonian.

### Quasiparticle equation

The poles of the interacting Green's function determine the
electron addition and removal energies.
To see how these energies are related to the KS eigenvalues,
consider the KS equation, suppressing the band, wave-vector
and spin indices,
$$
\hat{h}^{\rm KS}\psi^{\rm KS}
=\epsilon^{\rm KS}\psi^{\rm KS}.
$$
Substituting the inverse KS Green's function into
Eq. {eq}`gw-dyson`, we obtain
$$
G^{-1}(z)=z+\mu-\hat t-v_{\rm ext}-v_{\rm H}-\Sigma(z).
$$

A well-defined quasiparticle gives rise to a narrow peak
in the spectral function.
The Hermitian part of the retarded self-energy determines
the energy shift, while its anti-Hermitian part accounts
for the finite quasiparticle lifetime {cite:p}`AryasetiawanF98`.
Neglecting the latter when determining the peak position,
we obtain the **quasiparticle equation** from the condition
that the inverse Green's function have a zero eigenvalue,
$$
\left[\hat t+v_{\rm ext}+v_{\rm H}
+\operatorname{Re}\Sigma^{\rm R}(E^{\rm QP}-\mu)\right]
\psi^{\rm QP}
=E^{\rm QP}\psi^{\rm QP},
$$ (gw-qp-operator)
where $\Sigma^{\rm R}(\omega)=\Sigma(\omega+i0^+)$
and $\operatorname{Re}$ denotes the Hermitian part of the operator.
Compared with the KS equation, the static exchange-correlation
potential is replaced by the energy-dependent self-energy.

In practice, we often approximate the quasiparticle wave
function $\psi^{\rm QP}$ by the corresponding KS orbital $\psi^{\rm KS}$.
Projecting Eq. {eq}`gw-qp-operator` onto this orbital and
using the KS equation, we obtain the **diagonal quasiparticle equation**,
$$
E^{\rm QP}=\epsilon^{\rm KS}-v_{\rm xc} +\operatorname{Re}\Sigma^{\rm R}(E^{\rm QP}-\mu).
$$ (gw-qp)
Here $v_{\rm xc}$ and $\Sigma^{\rm R}$ denote the diagonal
matrix elements in the KS state $\psi^{\rm KS}$.
This approximation neglects the mixing of KS states through
the off-diagonal matrix elements of $\operatorname{Re}\Sigma^{\rm R}-v_{\rm xc}$.
The equation remains nonlinear because of the energy
dependence of the self-energy.
In the following, we omit the superscript $\rm KS$ on
the KS orbitals and their energies.

## GW approximation

To evaluate the quasiparticle energies, we need an approximation
to the self-energy.
In the **GW approximation**, we neglect vertex corrections
in the self-energy and the irreducible polarization function
{cite:p}`HedinL65,AryasetiawanF98`.
In real space and imaginary time, the resulting self-energy
is a pointwise product of the Green's function and the
screened Coulomb interaction,
$$
\Sigma_\sigma(\mathbf r,\mathbf r';i\tau)
=-G_\sigma(\mathbf r,\mathbf r';i\tau)
W(\mathbf r,\mathbf r';i\tau).
$$ (gw-self-energy)
The polarization function is given by the product of two
Green's functions, as in Eq. {eq}`rpa-chi0-gg`, but with
$G^0$ replaced by $G$.

### Exchange and correlation self-energies

The decomposition $W=V+W^{\rm c}$ in the auxiliary basis
corresponds in real space and imaginary time to
$$
W(\mathbf r,\mathbf r';i\tau)
=v(\mathbf r,\mathbf r')\delta(\tau)
+W^{\rm c}(\mathbf r,\mathbf r';i\tau),
$$
since the bare Coulomb interaction is instantaneous.
Substituting this decomposition into Eq. {eq}`gw-self-energy`,
we obtain
$$
\Sigma_\sigma(\mathbf r,\mathbf r';i\tau)
=\Sigma^{\rm x}_\sigma(\mathbf r,\mathbf r')\delta(\tau)
+\Sigma^{\rm c}_\sigma(\mathbf r,\mathbf r';i\tau).
$$

For the instantaneous interaction, the time-ordering prescription
requires the equal-time limit of the Green's function from negative imaginary times,
which gives the one-particle density matrix $\gamma_\sigma(\mathbf r,\mathbf r')$.
The **exchange self-energy** is therefore
$$
\begin{aligned}
\Sigma^{\rm x}_\sigma(\mathbf r,\mathbf r')
&=-\lim_{\tau\to0^-}G_\sigma(\mathbf r,\mathbf r';i\tau)
  v(\mathbf r,\mathbf r')\\
&=-\gamma_\sigma(\mathbf r,\mathbf r')v(\mathbf r,\mathbf r').
\end{aligned}
$$ (gw-sigma-x)
Its Fourier transform is independent of frequency.
In contrast, $W^{\rm c}$ gives rise to the dynamical **correlation self-energy**,
$$
\Sigma^{\rm c}_\sigma(\mathbf r,\mathbf r';i\tau)
=-G_\sigma(\mathbf r,\mathbf r';i\tau)
W^{\rm c}(\mathbf r,\mathbf r';i\tau).
$$ (gw-sigma-c)

### One-shot GW

Since the self-energy determines $G$ through the Dyson equation
and itself depends on $G$, the GW equations can be solved
self-consistently.
In **one-shot GW** ($G^0W^0$), we instead evaluate the self-energy
using the noninteracting Green's function $G^0$ of a fixed
mean-field reference {cite:p}`AryasetiawanF98,RenX21`.
The polarization function then reduces to $\chi_0$ in
Eq. {eq}`rpa-chi0-gg`, and the resulting screened interaction
$W^0$ is precisely the RPA screened interaction constructed
from the same reference.
Neither $G^0$ nor $W^0$ is updated with the resulting
quasiparticle energies.

For a KS reference, the equal-time limit of $G^0$ in
Eq. {eq}`rpa-green-band` gives the occupied-state density
matrix $\gamma_{0\sigma}$.
Equation {eq}`gw-sigma-x` thus recovers the
[Fock exchange operator](exx.md#fock-exchange-operator).
We can therefore evaluate $\Sigma^{\rm x}$ using the
existing exact-exchange formalism and concentrate on the
evaluation of $\Sigma^{\rm c}$.
In the following, we consider $G^0W^0$ and write $W^0=V+W^{\rm c}$.

As in the evaluation of the independent-particle response,
we assume a gapped, time-reversal-invariant KS reference
with collinear spins at zero temperature and use a full,
unshifted uniform $\mathbf k$ mesh.

## Conventional reciprocal-space approach

In the conventional reciprocal-space approach, we evaluate
the correlation self-energy directly in the KS band basis
by summing over intermediate states and momentum transfers {cite:p}`RenX21`.

### Correlation self-energy in the band basis

Fourier transforming Eq. {eq}`gw-sigma-c` from imaginary time
to imaginary frequency converts the pointwise product into
a frequency convolution,
$$
\Sigma^{\rm c}_\sigma(\mathbf r,\mathbf r';i\omega)
=-\int_{-\infty}^{\infty}\frac{d\omega'}{2\pi}\,
G^0_\sigma(\mathbf r,\mathbf r';i\omega-i\omega')
W^{\rm c}(\mathbf r,\mathbf r';i\omega').
$$ (gw-convolution)
The Fourier transform of the KS Green's function in
Eq. {eq}`rpa-green-band` gives
$g_{m\mathbf k\sigma}(i\omega)=1/(i\omega-e_{m\mathbf k\sigma})$.

Consider the diagonal matrix element of the correlation
self-energy for a KS state $(n,\mathbf k,\sigma)$.
For a momentum transfer $\mathbf q$ carried by $W^{\rm c}$,
the intermediate state in $G^0$ has wave vector
$\mathbf k-\mathbf q$.
Projecting Eq. {eq}`gw-convolution` onto the KS state
therefore gives a product of two transition densities,
one at each spatial coordinate.
Using their RI expansion, Eq. {eq}`rpa-transition-density`,
we obtain
$$
\begin{aligned}
\Sigma^{\rm c}_{n\mathbf k\sigma}(i\omega)
=-\sum_{\mathbf q}w_{\mathbf q}\sum_m
\int_{-\infty}^{\infty}\frac{d\omega'}{2\pi}\,
\frac{
D_{\sigma mn}^\dagger(\mathbf k-\mathbf q,\mathbf q)
W^{\rm c}(\mathbf q,i\omega')
D_{\sigma mn}(\mathbf k-\mathbf q,\mathbf q)
}{
i\omega-i\omega'-e_{m,\mathbf k-\mathbf q,\sigma}
}.
\end{aligned}
$$ (gw-band-sum)
Here $D_{\sigma mn}(\mathbf k-\mathbf q,\mathbf q)$
is the vector of expansion coefficients of the transition
density $\psi^*_{m,\mathbf k-\mathbf q,\sigma}\psi_{n\mathbf k\sigma}$.
Together with the weight $w_{\mathbf q}$, the numerator
gives the matrix element of $W^{\rm c}$ between this transition density and itself.

Unlike the occupied–empty band pairs entering
Eq. {eq}`rpa-band-sum-paired`, the intermediate states
in Eq. {eq}`gw-band-sum` include both occupied and empty
states, irrespective of the occupation of the target state.
They have the same spin as the target state.

### Computational cost

For each target state, intermediate state, momentum transfer
and integration frequency $i\omega'$, evaluating the quadratic
form $D^\dagger W^{\rm c}D$ costs $O(N_{\rm aux}^2)$.
Since this quantity is independent of the external frequency
$i\omega$, we can reuse it at all frequencies at which
the self-energy is requested.

For $N_{\rm target}$ target bands at each $\mathbf k$
and $N_{\rm band}=N_{\rm occ}+N_{\rm vir}$ intermediate bands,
the leading cost of these contractions is
$$
O(N_s N_k N_q N_{\rm target} N_{\rm band}
N_{\rm aux}^2 N_\omega),
$$
where $N_\omega$ is the number of frequency integration nodes
on the positive imaginary-frequency axis.

Let $N$ denote the number of atoms per unit cell.
For a fixed basis size per atom and a fixed frequency grid,
$N_{\rm band}$ and $N_{\rm aux}$ grow linearly with $N$.
The cost therefore scales as $O(N^4 N_k^2)$ when all bands are requested,
but as $O(N^3 N_k^2)$ for a fixed number of target bands.
The conventional construction of $\chi_0$, however, still
costs $O(N^4 N_k^2)$ in either case.

## Space-time method

The space-time method evaluates the correlation self-energy
directly from the product of $G^0$ and $W^{\rm c}$ in real
space and imaginary time, Eq. {eq}`gw-sigma-c`,
avoiding the frequency convolution in Eq. {eq}`gw-convolution`
{cite:p}`RojasHN95,LiuP16`.
The sum over intermediate bands is performed once when
constructing $G^0$, independently of the target states.
We project the resulting self-energy onto the target states
only at the end.

### Correlation self-energy in the NAO basis

We use the Green's function in Eq. {eq}`rpa-green-nao` and
the [screened interaction in real space and imaginary time](screened_interaction.md#screened-interaction-in-real-space-and-imaginary-time).
Temporarily including the cell labels in the orbital and
auxiliary indices, we project Eq. {eq}`gw-sigma-c` onto two NAOs,
$$
\begin{aligned}
\Sigma^{\rm c}_{ad,\sigma}(i\tau)
&:=\langle\varphi_a|\Sigma^{\rm c}_\sigma(i\tau)|\varphi_d\rangle\\
&=-\sum_{bc}G^0_{bc,\sigma}(i\tau)
\langle\rho_{ab}|W^{\rm c}(i\tau)|\rho_{cd}\rangle,
\end{aligned}
$$
where we have used the real NAOs to form the pair densities
at the two spatial coordinates.
Applying the RI expansion to both pair densities, we obtain
{cite:p}`ZhangMY26`
$$
\Sigma^{\rm c}_{ad,\sigma}(i\tau)
\simeq-\sum_{bc}\sum_{\mu\nu}
C^\mu_{ab}G^0_{bc,\sigma}(i\tau)
W^{\rm c}_{\mu\nu}(i\tau)C^\nu_{cd}.
$$ (gw-sigma-ri)
Here $G^0_{bc,\sigma}$ are expansion coefficients, whereas
$W^{\rm c}_{\mu\nu}$ and $\Sigma^{\rm c}_{ad,\sigma}$ are
matrix elements in the auxiliary and NAO bases, respectively.

Equation {eq}`gw-sigma-ri` has the same contraction structure
as the exchange matrix in Eq. {eq}`exx-ri`.
Restoring the cell labels, we can therefore reuse the
[RI-LVL expressions for exact exchange](exx.md#exchange-matrix-in-the-ri-lvl-approximation)
with the substitutions
$$
\begin{aligned}
D^{bc}_\sigma(\mathbf R)
&\longrightarrow G^0_{bc,\sigma}(\mathbf R,i\tau),\\
V_{\mu\nu}(\mathbf R)
&\longrightarrow W^{\rm c}_{\mu\nu}(\mathbf R,i\tau).
\end{aligned}
$$
The four contributions arising from the two-center expansion
in Eq. {eq}`exx-ri-lvl-expansion` retain the same orbital
indices and lattice displacements.
We evaluate these contractions separately for each spin
channel and imaginary-time node.

### Transformation to reciprocal space and imaginary frequency

With the first NAO in the reference cell and the second
in cell $\mathbf R$, we obtain the correlation self-energy
in reciprocal space and imaginary frequency by a double
Fourier transform,
$$
\Sigma^{\rm c}_{ad,\sigma}(\mathbf k,i\omega)
=\sum_{\mathbf R}e^{i\mathbf k\cdot\mathbf R}
\int_{-\infty}^\infty d\tau\,e^{i\omega\tau}
\Sigma^{\rm c}_{ad,\sigma}(\mathbf R,i\tau).
$$ (gw-sigma-fourier)
As in Eq. {eq}`rpa-chi0-fourier`, the two transforms
can be performed in either order.

Although $W^{\rm c}$ is even in imaginary time,
the positive- and negative-time branches of $G^0$ involve
empty and occupied states, respectively.
Unlike $\chi_0$, the correlation self-energy therefore
generally has both even and odd components in imaginary time.
Suppressing the spatial and spin indices, we define
$$
\Sigma^{\rm c}_\pm(i\tau) :=\frac12\left[\Sigma^{\rm c}(i\tau) \pm\Sigma^{\rm c}(-i\tau)\right].
$$
The Fourier transform then reduces to a cosine transform
of the even component and a sine transform of the odd
component {cite:p}`LiuP16`,
$$
\Sigma^{\rm c}(i\omega)=2\int_0^\infty d\tau\,
\left[\cos(\omega\tau)\Sigma^{\rm c}_+(i\tau)
+i\sin(\omega\tau)\Sigma^{\rm c}_-(i\tau)\right].
$$ (gw-sigma-cos-sin)

On the minimax grids, we approximate these transforms by {cite:p}`LiuP16,ZhangMY26`
$$
\Sigma^{\rm c}(i\omega_j)
\simeq\sum_l\left[
\gamma_{jl}\cos(\omega_j\tau_l)\Sigma^{\rm c}_+(i\tau_l)
+i\lambda_{jl}\sin(\omega_j\tau_l)\Sigma^{\rm c}_-(i\tau_l)
\right],
$$ (gw-sigma-discrete)
where $\gamma_{jl}$ are the cosine transformation weights
in Eq. {eq}`rpa-chi0-discrete` and $\lambda_{jl}$ are the
corresponding sine transformation weights.
Both sets of weights include the factor of two from the two time branches.

Finally, we project the self-energy onto the KS states
using the Bloch coefficients in Eq. {eq}`rpa-bloch`,
$$
\Sigma^{\rm c}_{nm,\sigma}(\mathbf k,i\omega)
=\sum_{ad}c^{a*}_{n\sigma}(\mathbf k)
\Sigma^{\rm c}_{ad,\sigma}(\mathbf k,i\omega)
c^d_{m\sigma}(\mathbf k).
$$ (gw-sigma-band)
For the diagonal quasiparticle equation, we need only
the elements with $n=m$.

With the same RI coefficients and exact Fourier transforms,
these diagonal elements are identical to those in
Eq. {eq}`gw-band-sum`.
The lattice Fourier transform recovers momentum conservation,
the time Fourier transform recovers the frequency convolution,
and the RI contractions with the Bloch coefficients recover
the transition density coefficients.

### Computational cost

At fixed atomic density, NAO cutoff radii and basis size
per atom, each NAO overlaps with only a bounded number
of other NAOs.
The RI-LVL approximation further restricts the auxiliary
indices to the two centers of each orbital pair.
Consequently, evaluating Eq. {eq}`gw-sigma-ri` for a given
pair of NAOs and lattice displacement costs $O(1)$ per
spin channel and imaginary-time node.
For all $O(N^2)$ NAO pairs and $N_k$ cells of the
Born–von Karman supercell, the total cost is
$$
O(N_s N_k N_\tau N^2).
$$

Using FFTs, we can perform the lattice Fourier transform
in Eq. {eq}`gw-sigma-fourier` at a cost of
$O(N_s N_\tau N^2 N_k\log N_k)$.
The discrete cosine and sine transforms in
Eq. {eq}`gw-sigma-discrete` together cost
$O(N_s N_k N_\omega N_\tau N^2)$.

Projecting the self-energy onto a single KS state in
Eq. {eq}`gw-sigma-band` costs $O(N^2)$.
Evaluating the diagonal elements for $N_{\rm target}$
bands at each $\mathbf k$ therefore costs
$$
O(N_s N_k N_\omega N_{\rm target} N^2).
$$
Unlike in the conventional reciprocal-space approach,
only this last step depends on the number of target bands.

The overall cost of the space-time $G^0W^0$ calculation
also includes constructing $G^0$ and $\chi_0$ and
evaluating $W^{\rm c}$.
The {ref}`construction of the Green's function <computational-cost-of-the-space-time-method>`
costs $O(N_s N_k N_\tau N^3)$, while the dense matrix
operations required to construct and invert the dielectric
matrix and evaluate $W^{\rm c}$ cost
$O(N_q N_\omega N_{\rm aux}^3)$.
For fixed time and frequency grids, the leading cost
in system size is therefore $O(N^3 N_k)$, compared with
$O(N^4 N_k^2)$ for the conventional approach.

## Coulomb singularity in the self-energy

Both the exchange and correlation self-energies involve
an integration over momentum transfers $\mathbf q$.
In three-dimensional periodic systems, the long range
of the Coulomb interaction gives rise to an integrable
singularity at $\mathbf q=\mathbf 0$.
Its numerical treatment is essential for the convergence
of quasiparticle energies with respect to the $\mathbf k$ mesh.

### Long-wavelength behavior

For an insulator, the
[symmetrized dielectric matrix](screened_interaction.md#long-wavelength-limit)
and its inverse remain finite as $q=|\mathbf q|\to0$.
However, the two Coulomb factors in
$W^{\rm c}=V^{1/2}(\tilde\varepsilon^{-1}-I)V^{1/2}$
give rise to singularities in its head and wings.
In the eigenbasis of the Coulomb matrix, we have
$$
V=
\begin{pmatrix}
O(q^{-2})&0\\
0&O(1)
\end{pmatrix},
\qquad
W^{\rm c}=
\begin{pmatrix}
O(q^{-2})&O(q^{-1})\\
O(q^{-1})&O(1)
\end{pmatrix}.
$$

To see how the singularity enters the self-energy,
consider the transition densities in Eq. {eq}`gw-band-sum`.
Their long-wavelength plane-wave projections satisfy
$$
\lim_{\mathbf q\to\mathbf 0}
M_{mn}(\mathbf k-\mathbf q,\mathbf q)
=\lim_{\mathbf q\to\mathbf 0}
\langle u_{m,\mathbf k-\mathbf q}|u_{n\mathbf k}\rangle
=\delta_{mn},
$$
where we assume a smooth choice of Bloch states near
$\mathbf k$ and suppress the spin index.
Unlike the occupied–empty transitions entering $\chi_0$,
the intermediate states in Eq. {eq}`gw-band-sum` include
the target band $m=n$.
Its transition density therefore retains a finite projection
onto the singular Coulomb mode, and the corresponding
integrand generally diverges as $1/q^2$.
The same singularity occurs in the exchange self-energy
when the target state is occupied.

In three dimensions, the volume element $q^2\,dq\,d\Omega_{\mathbf q}$
compensates this divergence.
The integral is therefore finite, but its integrand cannot
be evaluated directly at $\mathbf q=\mathbf 0$.
Simply omitting this point leads to slow convergence with
respect to the momentum-transfer mesh: the missing contribution
scales as $O(N_q^{-1/3})$ for a uniformly refined three-dimensional mesh.

In the space-time method, the same problem arises in the
inverse lattice Fourier transforms of $V$ and $W^{\rm c}$
needed for the real-space self-energy contractions.

### Truncated Coulomb interaction

The Coulomb singularity in reciprocal space originates from
the long-range tail of the interaction in real space.
We can therefore regularize the singularity by truncating
the Coulomb interaction beyond a finite distance.

Consider, for example, a spherical truncation with cutoff
radius $R_{\rm c}$,
$$
v_{\rm t}(r)=\frac{\Theta(R_{\rm c}-r)}{r},
$$
where $r=|\mathbf r-\mathbf r'|$ and $\Theta$ is the
Heaviside step function.
Its Fourier transform is
$$
\begin{aligned}
v_{\rm t}(q)
&=4\pi\int_0^{R_{\rm c}}dr\,r^2
\frac{\sin(qr)}{qr}\frac{1}{r}\\
&=\frac{4\pi}{q^2}[1-\cos(qR_{\rm c})].
\end{aligned}
$$
Since $1-\cos(qR_{\rm c})$ vanishes quadratically in $q$,
the Fourier transform has a finite long-wavelength limit,
$v_{\rm t}(0)=2\pi R_{\rm c}^2$.

In a periodic calculation, we increase the truncation radius
with the size of the Born–von Karman supercell.
As we refine the $\mathbf k$ mesh, the supercell grows
and the truncated interaction approaches the bare Coulomb
interaction at every fixed separation.

In the auxiliary basis, we define the **truncated Coulomb matrix**
$$
V_{{\rm t},\mu\nu}(\mathbf R)
:=\langle P_{\mu\mathbf 0}|v_{\rm t}|P_{\nu\mathbf R}\rangle.
$$
Its lattice Fourier transform, Eq. {eq}`rpa-lattice-fourier`,
is finite at $\mathbf q=\mathbf 0$.

### Averaged inverse dielectric matrix

Although Coulomb truncation removes the divergence of the
Coulomb matrix, the long-wavelength limit of the
symmetrized dielectric matrix generally depends on the
direction along which $\mathbf q$ approaches the origin.
We therefore still need to determine a representative
inverse dielectric matrix for the $\mathbf q=\mathbf 0$
point of the momentum-transfer mesh.
Following {cite:t}`GongH26`, we average the directional
limits of the inverse dielectric matrix around $\Gamma$.

In three dimensions, with `replace_w_head = true` and
`option_dielect_func = 3`, LibRPA takes the head along the
leading eigenvector of the Coulomb matrix used for screening.
With the default `use_fullcoul_eps = true`, this matrix is $V(\mathbf 0)$.
For `option_dielect_func = 53`, LibRPA instead takes the leading
eigenvector of the $s$ block of the screening Coulomb matrix,
projects it onto the retained Coulomb subspace and normalizes
the resulting vector.

Let $\gamma$ denote the region of the Brillouin zone
represented by the $\Gamma$ point of the momentum-transfer
mesh, and $V_\gamma$ its volume.
For a quantity $F$ depending only on the direction
$\hat{\mathbf q}$, we define its average over this region as
$$
\begin{aligned}
\langle F\rangle_\gamma
&:=\frac{1}{V_\gamma}\int_\gamma d^3\mathbf q\,
F(\hat{\mathbf q})\\
&=\frac{1}{3V_\gamma}\int d\Omega_{\hat{\mathbf q}}\,
q_\gamma^3(\hat{\mathbf q})F(\hat{\mathbf q}),
\end{aligned}
$$ (gw-gamma-average)
where $q_\gamma(\hat{\mathbf q})$ is the distance from
the origin to the boundary of $\gamma$ along
$\hat{\mathbf q}$.

Since the screened interaction depends on the inverse
dielectric matrix, we invert the limiting dielectric
matrix before averaging.
Suppressing the frequency argument, block inversion gives
$$
\tilde\varepsilon^{-1}(\hat{\mathbf q})
=\begin{pmatrix}
0&0\\
0&\mathcal B^{-1}
\end{pmatrix}
+\frac{1}{\varepsilon_{\rm M}(\hat{\mathbf q})}
\begin{pmatrix}
1\\
-\mathcal B^{-1}\mathbf w
\end{pmatrix}
\begin{pmatrix}
1&-\mathbf w^\dagger\mathcal B^{-1}
\end{pmatrix}.
$$
Here $\mathbf w=\mathbf w(\hat{\mathbf q})$ is odd under
$\hat{\mathbf q}\to-\hat{\mathbf q}$, whereas
$\varepsilon_{\rm M}$ is even and $\mathcal B$ is
independent of direction.
For an inversion-symmetric region $\gamma$, the wings
therefore vanish upon averaging, giving {cite:p}`GongH26`
$$
\overline{\tilde\varepsilon^{-1}}
:=\langle\tilde\varepsilon^{-1}\rangle_\gamma
=\begin{pmatrix}
\langle\varepsilon_{\rm M}^{-1}\rangle_\gamma&0\\
0&\mathcal B^{-1}
+\mathcal B^{-1}
\left\langle\frac{\mathbf w\mathbf w^\dagger}
{\varepsilon_{\rm M}}\right\rangle_\gamma
\mathcal B^{-1}
\end{pmatrix}.
$$ (gw-averaged-inverse)
Although the averaged wings vanish, their contributions
to both the head and the body survive.
Averaging the dielectric matrix before inversion would
incorrectly discard these local-field effects.

Finally, we transform the averaged inverse dielectric
matrix back to the auxiliary basis.
To regularize the correlation part of the screened
interaction, we replace the two external Coulomb factors
by their truncated counterparts (`use_fullcoul_wc = false`
by default),
$$
W_{\rm t}^{\rm c}(\mathbf 0,i\omega) :=V_{\rm t}^{1/2}(\mathbf 0)
\left[\overline{\tilde\varepsilon^{-1}}(i\omega)-I\right] V_{\rm t}^{1/2}(\mathbf 0).
$$ (gw-truncated-wc)
At nonzero momentum transfers, we use the same prescription
without averaging the inverse dielectric matrix.

## Evaluation of quasiparticle energies

### Self-energy on the real-frequency axis

The quasiparticle equation, Eq. {eq}`gw-qp`, requires the
retarded self-energy on the real-frequency axis.
There are several ways to evaluate the correlation contribution.
The **contour deformation** method replaces the real-frequency
integral by an integral along the imaginary axis and residue
contributions from the poles of $G^0$ crossed in deforming
the integration contour {cite:p}`LebegueS03`.
Alternatively, the **Hilbert transform** method evaluates
the self-energy directly on the real-frequency axis using
the spectral representation of $W^{\rm c}$ {cite:p}`ShishkinM06`.

In the conventional reciprocal-space and space-time formulations presented here,
we instead evaluate $\Sigma^{\rm c}(i\omega_j)$ at a discrete set of imaginary
frequencies and use [analytic continuation](analytic_continuation.md) to approximate
$\Sigma^{\rm c}(E-\mu+i0^+)$ from these samples
{cite:p}`RojasHN95,RenX12`.
The static exchange self-energy requires no continuation.

### Nonlinear and linearized quasiparticle equations

For a KS state of energy $\epsilon$, we define the energy-dependent correction
$$
\Delta\Sigma(E):= \Sigma^{\rm x} +\operatorname{Re}\Sigma^{\rm c}(E-\mu+i0^+)-v_{\rm xc}.
$$
The diagonal quasiparticle equation, Eq. {eq}`gw-qp`, then reads
$$
E^{\rm QP}=\epsilon+\Delta\Sigma(E^{\rm QP}).
$$ (gw-qp-nonlinear)
We can solve this nonlinear equation numerically without
updating $G^0$ or $W^0$.
Alternatively, we can linearize $\Delta\Sigma(E)$ about the KS energy,
$$
\Delta\Sigma(E)\simeq\Delta\Sigma(\epsilon)
+(E-\epsilon)\Delta\Sigma'(\epsilon).
$$
Substituting this expansion into Eq. {eq}`gw-qp-nonlinear`
and solving for $E^{\rm QP}$ gives the **linearized quasiparticle equation**,
$$
E^{\rm QP}\simeq\epsilon+Z\Delta\Sigma(\epsilon), \qquad Z:=\frac{1}{1-\Delta\Sigma'(\epsilon)}.
$$ (gw-qp-linearized)
The **renormalization factor** $Z$ accounts for the slope
of the correlation self-energy at the KS energy.

The two solutions have a simple graphical interpretation,
as illustrated in {numref}`quasiparticle-intersections`.
The nonlinear equation corresponds to the intersection of
$\Delta\Sigma(E)$ with the line $E-\epsilon$.
Linearization replaces the curve by its tangent at $E=\epsilon$.

```{figure} ../assets/theory_qp.png
:name: quasiparticle-intersections
:alt: The tangent to the self-energy correction at the mean-field energy intersects the diagonal at a smaller energy shift than the full curve.
:width: 94%

Graphical solution of the quasiparticle equation for a model with
one pole. In units of $\Lambda$, the shift is
$x=(E-\epsilon)/\Lambda$ and the correction is
$\Delta\Sigma(E)/\Lambda=1/(1+x)$. The positive solution is
$x=(\sqrt{5}-1)/2\simeq0.618$. The tangent gives $x=0.5$.
```

The nonlinear equation can have multiple solutions, not all
of which correspond to well-defined quasiparticles.
For a narrow, isolated peak, the quasiparticle spectral weight
is approximately $[1-\Delta\Sigma'(E^{\rm QP})]^{-1}$
{cite:p}`AryasetiawanF98`.
The factor $Z$ in Eq. {eq}`gw-qp-linearized` approximates
this weight by evaluating the derivative at $\epsilon$
instead of $E^{\rm QP}$.

Linearization is accurate when $\Delta\Sigma(E)$ varies
approximately linearly between $\epsilon$ and $E^{\rm QP}$.
For a static self-energy, the slope vanishes, $Z=1$,
and the two equations give the same energy.
