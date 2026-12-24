# Independent-particle density response

The independent-particle density response $\chi_0$ describes
the change in the electron density of a noninteracting system
induced by a weak perturbing potential.
It is a central quantity in the calculation of the
[RPA correlation energy](rpa.md) and the
[screened Coulomb interaction](screened_interaction.md).

Given the Kohn–Sham (KS) orbitals and their energies,
we can evaluate $\chi_0$ either by explicitly summing over band
transitions in reciprocal space or by using the space-time method.
The two approaches are formally equivalent.
For a fixed basis size per atom and fixed time and frequency grids,
their leading computational costs in system size are
$O(N^4 N_k^2)$ and $O(N^3 N_k)$, respectively,
where $N$ is the number of atoms per unit cell and
$N_k$ is the number of points on the full $\mathbf k$ mesh.

We consider a time-reversal-invariant periodic system with
collinear spins at zero temperature and assume a gapped
KS reference. We use a full, unshifted uniform $\mathbf k$ mesh
in both derivations. We discuss how crystal symmetry
[reduces the sums over wave vectors](symmetry.md#density-response-and-screened-interaction)
in a separate chapter.

## Conventional reciprocal-space approach

In a periodic system, a perturbation with wave vector $\mathbf q$
couples KS Bloch states at $\mathbf k$ and $\mathbf k+\mathbf q$.
In the conventional reciprocal-space approach,
we evaluate $\chi_0(\mathbf q,i\omega)$ by explicitly summing over such transitions {cite:p}`RenX21`.

Each transition contributes a product of a transition density
and its complex conjugate, multiplied by a frequency-dependent factor.
Using the [resolution of identity](ri.md), we expand the
transition densities in auxiliary basis functions (ABFs)
and obtain a matrix representation of $\chi_0$.
Since the transition densities are independent of frequency,
we can construct their expansion coefficients once and reuse
them at all frequencies.

### Adler–Wiser expression

To obtain the independent-particle density response, we perturb the KS Hamiltonian
by a weak time-dependent local potential $\delta v_{\rm ext}(\mathbf r,t)$
while keeping the ground-state Hartree and exchange-correlation potentials fixed.
For a perturbation proportional to $e^{-izt}$, with complex frequency $z$
in the upper half-plane, the induced density change has the same time
dependence. To first order in the perturbation, we have
$$
\delta n(\mathbf r,z) =
\int d\mathbf r'\,\chi_0(\mathbf r,\mathbf r';z)
\,\delta v_{\rm ext}(\mathbf r',z),
$$ (chi0-definition)
which defines the independent-particle density response $\chi_0$.

In the collinear-spin formalism considered here, a scalar
perturbation does not couple different spin channels.
We can therefore treat each spin channel $\sigma$ independently.

Let $\psi_{n\mathbf k\sigma}$ denote the ground-state KS Bloch
orbitals, normalized in the Born–von Karman supercell, with
energies $\epsilon_{n\mathbf k\sigma}$ and occupations
$f_{n\mathbf k\sigma}$.
The ground-state **one-particle density operator** for spin $\sigma$ is
$$
\hat\gamma_{0\sigma}
=\sum_{n\mathbf k} f_{n\mathbf k\sigma}
|\psi_{n\mathbf k\sigma}\rangle
\langle\psi_{n\mathbf k\sigma}|.
$$
At zero temperature, each occupation is either zero or one.
Thus $\hat\gamma_{0\sigma}$ is the projector onto the occupied
KS subspace of spin $\sigma$.
Its expansion coefficients in the numerical atomic orbital (NAO) basis
form the [density matrix](exx.md#fock-exchange-operator) used in exact exchange.

In the presence of the perturbation, the occupied orbitals
evolve in time, giving rise to a time-dependent one-particle
density operator $\hat\gamma_\sigma(t)$.
Its diagonal in real space determines the electron density,
$$
n(\mathbf r,t)
=\sum_\sigma g_\sigma
\langle\mathbf r|\hat\gamma_\sigma(t)|\mathbf r\rangle,
$$
where the spin multiplicity is $g_\sigma=1$ for each explicitly
treated spin channel and $g_\sigma=2$ for a single channel
representing two degenerate spin states.

The time-dependent density operator satisfies the equation
of motion
$$
i\partial_t\hat\gamma_\sigma
=[\hat h_{{\rm KS},\sigma}+\delta\hat v_{\rm ext},
  \hat\gamma_\sigma],
$$
where $\hat h_{{\rm KS},\sigma}$ is the ground-state KS
Hamiltonian for spin $\sigma$.
Since the ground-state density operator commutes with the ground-state KS Hamiltonian,
$[\hat h_{{\rm KS},\sigma},\hat\gamma_{0\sigma}]=0$,
we can write $\hat\gamma_\sigma=\hat\gamma_{0\sigma} + \delta\hat\gamma_\sigma$
and retain only terms linear in the perturbation to obtain
$$
i\partial_t\delta\hat\gamma_\sigma
=[\hat h_{{\rm KS},\sigma},\delta\hat\gamma_\sigma]
+[\delta\hat v_{\rm ext},\hat\gamma_{0\sigma}].
$$
Both $\hat h_{{\rm KS},\sigma}$ and $\hat\gamma_{0\sigma}$ are diagonal in the KS basis,
$$
\begin{aligned}
\hat h_{{\rm KS},\sigma}|\psi_{n\mathbf k\sigma}\rangle
&=\epsilon_{n\mathbf k\sigma}|\psi_{n\mathbf k\sigma}\rangle,\\
\hat\gamma_{0\sigma}|\psi_{n\mathbf k\sigma}\rangle
&=f_{n\mathbf k\sigma}|\psi_{n\mathbf k\sigma}\rangle.
\end{aligned}
$$
The perturbation, however, need not have the periodicity of
the crystal and can therefore couple Bloch states at different
wave vectors $\mathbf k$ and $\mathbf k'$.
Consequently, the induced change in the density operator
need not be diagonal in $\mathbf k$.

For a perturbation proportional to $e^{-izt}$, we write
$$
\delta\hat\gamma_\sigma(t)
=\delta\hat\gamma_\sigma(z)e^{-izt}
$$
and define its matrix elements in the KS basis as
$$
\delta\gamma_{mn,\sigma}(\mathbf k',\mathbf k;z)
:=
\langle\psi_{m\mathbf k'\sigma}|
\delta\hat\gamma_\sigma(z)
|\psi_{n\mathbf k\sigma}\rangle.
$$
Taking the corresponding matrix element of the linearized
equation of motion gives
$$
\begin{aligned}
z\,\delta\gamma_{mn,\sigma}(\mathbf k',\mathbf k;z)
={}&(\epsilon_{m\mathbf k'\sigma}-\epsilon_{n\mathbf k\sigma})
\delta\gamma_{mn,\sigma}(\mathbf k',\mathbf k;z)\\
&+(f_{n\mathbf k\sigma}-f_{m\mathbf k'\sigma})
\langle\psi_{m\mathbf k'\sigma}|
\delta\hat v_{\rm ext}(z)
|\psi_{n\mathbf k\sigma}\rangle.
\end{aligned}
$$
Solving for the first-order change in the density matrix gives
$$
\begin{aligned}
\delta\gamma_{mn,\sigma}(\mathbf k',\mathbf k;z)
={}&
\frac{f_{n\mathbf k\sigma}-f_{m\mathbf k'\sigma}}
{\epsilon_{n\mathbf k\sigma}-\epsilon_{m\mathbf k'\sigma}+z}
\langle\psi_{m\mathbf k'\sigma}| \delta\hat v_{\rm ext}(z) |\psi_{n\mathbf k\sigma}\rangle.
\end{aligned}
$$
The induced density change is therefore
$$
\begin{aligned}
\delta n(\mathbf r,z)
&=\sum_\sigma g_\sigma
\langle\mathbf r|\delta\hat\gamma_\sigma(z)|\mathbf r\rangle\\
&=\sum_\sigma g_\sigma\sum_{n\mathbf k,m\mathbf k'}
\psi_{n\mathbf k\sigma}^*(\mathbf r)
\psi_{m\mathbf k'\sigma}(\mathbf r)
\,\delta\gamma_{mn,\sigma}(\mathbf k',\mathbf k;z).
\end{aligned}
$$
We define the **transition density** from $(n,\mathbf k,\sigma)$
to $(m,\mathbf k',\sigma)$ as
$$
\rho_{n\mathbf k\sigma,m\mathbf k'\sigma}(\mathbf r)
:=\psi_{n\mathbf k\sigma}^*(\mathbf r)
  \psi_{m\mathbf k'\sigma}(\mathbf r).
$$
Its complex conjugate enters the matrix element of the
perturbation,
$$
\begin{aligned}
\langle\psi_{m\mathbf k'\sigma}|
\delta\hat v_{\rm ext}(z)|\psi_{n\mathbf k\sigma}\rangle
&=\int d\mathbf r'\,\psi_{m\mathbf k'\sigma}^*(\mathbf r')
\delta v_{\rm ext}(\mathbf r',z)\psi_{n\mathbf k\sigma}(\mathbf r')\\
&=\int d\mathbf r'\,\rho_{n\mathbf k\sigma,m\mathbf k'\sigma}^*(\mathbf r')
\delta v_{\rm ext}(\mathbf r',z).
\end{aligned}
$$

Substituting the solution for $\delta\gamma_{mn,\sigma}$ into the induced density change and
comparing with Eq. {eq}`chi0-definition`, we obtain the
**Adler–Wiser expression** {cite:p}`AdlerSL62,WiserN63,RenX21`
at imaginary frequency $z=i\omega$,
$$
\chi_0(\mathbf r,\mathbf r';i\omega)
=\sum_\sigma g_\sigma\sum_{n\mathbf k,m\mathbf k'}
\frac{f_{n\mathbf k\sigma}-f_{m\mathbf k'\sigma}}
{\epsilon_{n\mathbf k\sigma}-\epsilon_{m\mathbf k'\sigma}+i\omega}
\,\rho_{n\mathbf k\sigma,m\mathbf k'\sigma}(\mathbf r)
\rho_{n\mathbf k\sigma,m\mathbf k'\sigma}^*(\mathbf r').
$$ (rpa-adler-wiser)
Pairs of states with equal occupations are omitted from the sum.
For the remaining transitions, the KS gap ensures that the
energy denominators remain nonzero even in the static limit
$\omega=0$.

### RI expansion of transition densities

A transition density is an orbital pair density as defined
in Eq. {eq}`pair-density`, formed from two KS Bloch states
rather than two localized orbitals.
Expanding both Bloch states in NAOs expresses the transition
density as a linear combination of NAO pair densities.
We can therefore reuse the RI coefficients of the NAO pairs
without fitting each transition density separately.

Using the [cell phase convention](nao.md#bloch-sums-and-band-coefficients),
we expand a KS Bloch state as
$$
\psi_{n\mathbf k\sigma}(\mathbf r)
=\frac{1}{\sqrt{N_k}}\sum_{a\mathbf R}
c^a_{n\sigma}(\mathbf k)\,e^{i\mathbf k\cdot\mathbf R}
\varphi_{a\mathbf R}(\mathbf r).
$$ (rpa-bloch)
We use real NAOs and ABFs throughout, although the Bloch
coefficients and transition densities are generally complex.
On our full, unshifted uniform $\mathbf k$ mesh,
$e^{i\mathbf k\cdot\mathbf L}=1$ for every mesh point $\mathbf k$ and supercell translation $\mathbf L$.
The corresponding momentum-transfer mesh contains $N_q=N_k$ points.

To expand the transition density in ABFs, we first examine
its translational symmetry.
Writing the momentum transfer as $\mathbf q=\mathbf k'-\mathbf k$
modulo reciprocal lattice vectors, we obtain
$$
\begin{aligned}
\rho_{n\mathbf k\sigma,m\mathbf k'\sigma}(\mathbf r+\mathbf T)
&=e^{-i\mathbf k\cdot\mathbf T}
  e^{i\mathbf k'\cdot\mathbf T}\rho_{n\mathbf k\sigma,m\mathbf k'\sigma}(\mathbf r)\\
&=e^{i\mathbf q\cdot\mathbf T}\rho_{n\mathbf k\sigma,m\mathbf k'\sigma}(\mathbf r).
\end{aligned}
$$
Thus the transition density is itself a Bloch function with
wave vector $\mathbf q$, and the RI coefficients of equivalent
ABFs in different cells differ only by the corresponding
Bloch phase.

Writing $\mathbf k'=\mathbf k+\mathbf q$ and factoring out
$1/N_k$ from the normalization of the two Bloch states,
we define the **transition density coefficients**
$D^\mu_{\sigma nm}(\mathbf k,\mathbf q)$ by
$$
\begin{aligned}
\rho_{n\mathbf k\sigma,m\mathbf k'\sigma}(\mathbf r)
&=\psi^*_{n\mathbf k\sigma}(\mathbf r)
  \psi_{m,\mathbf k+\mathbf q,\sigma}(\mathbf r)\\
&\simeq\frac{1}{N_k}\sum_{\mu\mathbf T}
  e^{i\mathbf q\cdot\mathbf T}
  D^\mu_{\sigma nm}(\mathbf k,\mathbf q)
  P_{\mu\mathbf T}(\mathbf r).
\end{aligned}
$$ (rpa-transition-density)

To determine $D^\mu_{\sigma nm}$, we substitute
Eq. {eq}`rpa-bloch` for both Bloch states and apply the
[real-space RI expansion](exx.md#resolution-of-identity-in-real-space)
to each NAO pair density.
Using translational invariance to fix the first NAO in the
reference cell, we obtain
$$
D^\mu_{\sigma nm}(\mathbf k,\mathbf q)
=\sum_{ab}
c^{a*}_{n\sigma}(\mathbf k)c^b_{m\sigma}(\mathbf k+\mathbf q)
\sum_{\mathbf R\mathbf T}
e^{i(\mathbf k+\mathbf q)\cdot\mathbf R}
e^{-i\mathbf q\cdot\mathbf T}
C^{\mu\mathbf T}_{a\mathbf 0,b\mathbf R}.
$$ (rpa-transition-density-ri)
Here $C^{\mu\mathbf T}_{a\mathbf 0,b\mathbf R}$ is the
coefficient of $P_{\mu\mathbf T}$ in the RI expansion of
$\varphi_{a\mathbf 0}\varphi_{b\mathbf R}$.

In [localized RI (RI-LVL)](ri.md#local-approximation-to-ri-v),
each NAO pair density is expanded using only ABFs on its
two atomic centers.
Inserting Eq. {eq}`exx-ri-lvl-expansion` into Eq. {eq}`rpa-transition-density-ri`
and relabeling the summation indices in the second term,
we obtain, for an ABF $\mu$ on atom $I$,
$$
\begin{aligned}
D^\mu_{\sigma nm}(\mathbf k,\mathbf q)
=\sum_{a\in I}\sum_{b\mathbf R} \tilde{C}^\mu_{ab}(\mathbf R)
&\Big[
 c^{a*}_{n\sigma}(\mathbf k)c^b_{m\sigma}(\mathbf k+\mathbf q)
 e^{i(\mathbf k+\mathbf q)\cdot\mathbf R}\\
&\quad{}+
 c^{b*}_{n\sigma}(\mathbf k)c^a_{m\sigma}(\mathbf k+\mathbf q)
 e^{-i\mathbf k\cdot\mathbf R}
\Big].
\end{aligned}
$$ (rpa-transition-density-lvl)
The lattice sum in each term of Eq. {eq}`rpa-transition-density-lvl` depends on a single wave vector.
Introducing the lattice Fourier transform of the RI-LVL coefficients,
$$
\tilde C^\mu_{ab}(\mathbf k)
:=\sum_{\mathbf R}e^{i\mathbf k\cdot\mathbf R}
\tilde C^\mu_{ab}(\mathbf R),
$$
we have $\tilde C^\mu_{ab}(-\mathbf k) =[\tilde C^\mu_{ab}(\mathbf k)]^*$
because the real-space RI-LVL coefficients are real.
Substituting the Fourier transforms into
Eq. {eq}`rpa-transition-density-lvl`, we obtain
$$
\begin{aligned}
D^\mu_{\sigma nm}(\mathbf k,\mathbf q)
={}&\sum_{a\in I}\sum_b
\Big[
 c^{a*}_{n\sigma}(\mathbf k)
 c^b_{m\sigma}(\mathbf k+\mathbf q)
 \tilde C^\mu_{ab}(\mathbf k+\mathbf q)\\
&\qquad{}+
 c^{b*}_{n\sigma}(\mathbf k)
 c^a_{m\sigma}(\mathbf k+\mathbf q)
 [\tilde C^\mu_{ab}(\mathbf k)]^*
\Big].
\end{aligned}
$$ (rpa-transition-density-k)
We can compute $\tilde C^\mu_{ab}(\mathbf k)$ once for each
$\mathbf k$ and reuse it for all band pairs and spin channels.

### Density response as a sum over band transitions

We now substitute the RI expansion of the transition densities, Eq. {eq}`rpa-transition-density`,
into the Adler–Wiser expression, Eq. {eq}`rpa-adler-wiser`:
$$
\begin{aligned}
\chi_0(\mathbf r,\mathbf r';i\omega)
\simeq{}&
\frac{1}{N_k^2}
\sum_\sigma g_\sigma\sum_{n\mathbf k,m\mathbf k'}
\frac{f_{n\mathbf k\sigma}-f_{m\mathbf k'\sigma}}
{\epsilon_{n\mathbf k\sigma}-\epsilon_{m\mathbf k'\sigma}+i\omega}\\
&\times\sum_{\mu\nu}\sum_{\mathbf T\mathbf T'}
e^{i(\mathbf k'-\mathbf k)\cdot(\mathbf T-\mathbf T')}
D^\mu_{\sigma nm}(\mathbf k,\mathbf k'-\mathbf k)
D^{\nu*}_{\sigma nm}(\mathbf k,\mathbf k'-\mathbf k)
P_{\mu\mathbf T}(\mathbf r) P_{\nu\mathbf T'}^*(\mathbf r').
\end{aligned}
$$
The expansion coefficients depend on the two cell indices
only through their relative displacement
$\mathbf R=\mathbf T'-\mathbf T$.
Rearranging the sums, we can therefore write
$$
\chi_0(\mathbf r,\mathbf r';i\omega)
\simeq\sum_{\mu\nu}\sum_{\mathbf T\mathbf R}
P_{\mu\mathbf T}(\mathbf r)
\chi_{0,\mu\nu}(\mathbf R,i\omega)
P_{\nu,\mathbf T+\mathbf R}^*(\mathbf r'),
$$
where
$$
\begin{aligned}
\chi_{0,\mu\nu}(\mathbf R,i\omega)
={}&\frac{1}{N_k^2}
\sum_\sigma g_\sigma\sum_{n\mathbf k,m\mathbf k'}
\frac{f_{n\mathbf k\sigma}-f_{m\mathbf k'\sigma}}
{\epsilon_{n\mathbf k\sigma}-\epsilon_{m\mathbf k'\sigma}+i\omega}
e^{-i(\mathbf k'-\mathbf k)\cdot\mathbf R}
D^\mu_{\sigma nm}(\mathbf k,\mathbf k'-\mathbf k)
D^{\nu*}_{\sigma nm}(\mathbf k,\mathbf k'-\mathbf k).
\end{aligned}
$$
Each transition contributes a single Fourier component
$e^{-i(\mathbf k'-\mathbf k)\cdot\mathbf R}$.
To collect all transitions with momentum transfer $\mathbf q$,
we take the lattice Fourier transform,
$$
\begin{aligned}
\chi_{0,\mu\nu}(\mathbf q,i\omega)
={}&\sum_{\mathbf R}e^{i\mathbf q\cdot\mathbf R}
\chi_{0,\mu\nu}(\mathbf R,i\omega)\\
={}&\frac{1}{N_k^2}
\sum_\sigma g_\sigma\sum_{n\mathbf k,m\mathbf k'}
\frac{f_{n\mathbf k\sigma}-f_{m\mathbf k'\sigma}}
{\epsilon_{n\mathbf k\sigma}-\epsilon_{m\mathbf k'\sigma}+i\omega}
D^\mu_{\sigma nm}(\mathbf k,\mathbf k'-\mathbf k)
D^{\nu*}_{\sigma nm}(\mathbf k,\mathbf k'-\mathbf k)
\sum_{\mathbf R}e^{i(\mathbf q+\mathbf k-\mathbf k')\cdot\mathbf R}\\
={}&\frac{1}{N_k}
\sum_\sigma g_\sigma\sum_{n\mathbf k,m\mathbf k'}
\frac{f_{n\mathbf k\sigma}-f_{m\mathbf k'\sigma}}
{\epsilon_{n\mathbf k\sigma}-\epsilon_{m\mathbf k'\sigma}+i\omega}
D^\mu_{\sigma nm}(\mathbf k,\mathbf q)
D^{\nu*}_{\sigma nm}(\mathbf k,\mathbf q)
\delta_{\mathbf k',\mathbf k+\mathbf q},
\end{aligned}
$$
where we have used the orthogonality of the Bloch phases,
$$
\sum_{\mathbf R}e^{i(\mathbf q+\mathbf k-\mathbf k')\cdot\mathbf R}
=N_k\delta_{\mathbf k',\mathbf k+\mathbf q}.
$$ (rpa-momentum)
Thus only transitions satisfying $\mathbf k'=\mathbf k+\mathbf q$
modulo reciprocal lattice vectors contribute to the response.
Eliminating the sum over $\mathbf k'$, we obtain
$$
\chi_{0,\mu\nu}(\mathbf q,i\omega)
=\frac{1}{N_k}\sum_\sigma g_\sigma\sum_{\mathbf k}\sum_{nm}
\frac{f_{n\mathbf k\sigma}-f_{m,\mathbf k+\mathbf q,\sigma}}
{\epsilon_{n\mathbf k\sigma}-\epsilon_{m,\mathbf k+\mathbf q,\sigma}+i\omega}
D^\mu_{\sigma nm}(\mathbf k,\mathbf q)
D^{\nu*}_{\sigma nm}(\mathbf k,\mathbf q).
$$ (rpa-band-sum)
Each transition thus contributes the frequency-independent outer product $DD^\dagger$ multiplied by a frequency-dependent factor.

### Reduction to occupied-empty transitions

Since each state is either fully occupied or empty,
we can separate the sum in Eq. {eq}`rpa-band-sum` into
occupied–empty and empty–occupied transitions,
$$
\begin{aligned}
\chi_0(\mathbf q,i\omega)
={}&\frac{1}{N_k}\sum_\sigma g_\sigma\sum_{\mathbf k}
\sum_{n\in{\rm occ}}\sum_{m\in{\rm vir}}
\frac{D_{\sigma nm}(\mathbf k,\mathbf q)
D_{\sigma nm}^\dagger(\mathbf k,\mathbf q)}
{\epsilon_{n\mathbf k\sigma}-\epsilon_{m,\mathbf k+\mathbf q,\sigma}+i\omega}\\
&-\frac{1}{N_k}\sum_\sigma g_\sigma\sum_{\mathbf k'}
\sum_{n\in{\rm vir}}\sum_{m\in{\rm occ}}
\frac{D_{\sigma nm}(\mathbf k',\mathbf q)
D_{\sigma nm}^\dagger(\mathbf k',\mathbf q)}
{\epsilon_{n\mathbf k'\sigma}-\epsilon_{m,\mathbf k'+\mathbf q,\sigma}+i\omega}.
\end{aligned}
$$ (rpa-band-sum-separated)
In the second contribution, we interchange the band indices
$m \leftrightarrow n$, change the summation variable to $\mathbf k=-\mathbf k'-\mathbf q$,
and interchange the spin channels when treated explicitly.
Since the full, unshifted uniform mesh is invariant under
this change of variable, we obtain
$$
-\frac{1}{N_k}\sum_\sigma g_\sigma\sum_{\mathbf k}
\sum_{n\in{\rm occ}}\sum_{m\in{\rm vir}}
\frac{D_{\bar\sigma mn}(-\mathbf k-\mathbf q,\mathbf q)
D_{\bar\sigma mn}^\dagger(-\mathbf k-\mathbf q,\mathbf q)}
{\epsilon_{m,-\mathbf k-\mathbf q,\bar\sigma}-\epsilon_{n,-\mathbf k,\bar\sigma}+i\omega},
$$
where $\bar\sigma$ denotes the opposite spin.
By time-reversal symmetry,
$\epsilon_{n,-\mathbf k,\bar\sigma}=\epsilon_{n\mathbf k\sigma}$,
and we can choose the spatial orbitals
$\psi_{n,-\mathbf k,\bar\sigma}$ and $\psi_{n\mathbf k\sigma}^*$
to differ only by a phase.
Consequently, the transition densities
$\psi_{m,-\mathbf k-\mathbf q,\bar\sigma}^*\psi_{n,-\mathbf k,\bar\sigma}$
and $\psi_{n\mathbf k\sigma}^*\psi_{m,\mathbf k+\mathbf q,\sigma}$
also differ only by a phase, which cancels in the outer product[^trs-degenerate-out-prod]:
$$
D_{\bar\sigma mn}(-\mathbf k-\mathbf q,\mathbf q)
D_{\bar\sigma mn}^\dagger(-\mathbf k-\mathbf q,\mathbf q)
=D_{\sigma nm}(\mathbf k,\mathbf q)
D_{\sigma nm}^\dagger(\mathbf k,\mathbf q).
$$
The two contributions in Eq. {eq}`rpa-band-sum-separated`
now have identical numerators but opposite energy differences
in their denominators.
Factoring out the common outer product and writing
$\Delta=\epsilon_{m,\mathbf k+\mathbf q,\sigma}-\epsilon_{n\mathbf k\sigma}>0$,
we obtain
$$
\chi_0(\mathbf q,i\omega)
=\frac{1}{N_k}\sum_\sigma g_\sigma\sum_{\mathbf k}
\sum_{n\in{\rm occ}}\sum_{m\in{\rm vir}}
\left[
\frac{1}{i\omega-\Delta}-\frac{1}{i\omega+\Delta}
\right]
D_{\sigma nm}(\mathbf k,\mathbf q)
D_{\sigma nm}^\dagger(\mathbf k,\mathbf q).
$$
Combining the two fractions,
$$
\frac{1}{i\omega-\Delta}-\frac{1}{i\omega+\Delta}
=-\frac{2\Delta}{\Delta^2+\omega^2},
$$ (rpa-pair)
we arrive at
$$
\chi_{0,\mu\nu}(\mathbf q,i\omega)
=-\frac{1}{N_k}\sum_\sigma g_\sigma\sum_{\mathbf k}
\sum_{n\in{\rm occ}}\sum_{m\in{\rm vir}}
\frac{2\Delta}{\Delta^2+\omega^2}
D^\mu_{\sigma nm}(\mathbf k,\mathbf q)
D^{\nu*}_{\sigma nm}(\mathbf k,\mathbf q).
$$ (rpa-band-sum-paired)
Since each outer product $DD^\dagger$ is Hermitian and positive
semidefinite and its prefactor is negative,
$\chi_0(\mathbf q,i\omega)$ is Hermitian and negative semidefinite.

### Computational cost

By NAO locality and the RI-LVL approximation, only a bounded
number of NAO pairs contribute to each ABF at fixed atomic density,
cutoff radii, and basis size per atom.
Constructing the transition density coefficients for all
occupied–empty transitions in Eq. {eq}`rpa-transition-density-k`
therefore costs
$$
O(N_q N_k N_s N_{\rm occ} N_{\rm vir} N_{\rm aux}).
$$
For each transition, accumulating the outer product $DD^\dagger$
in Eq. {eq}`rpa-band-sum-paired` costs $O(N_{\rm aux}^2)$
at each imaginary frequency.
The total cost of accumulating the response matrices is therefore
$$
O(N_q N_k N_s N_{\rm occ} N_{\rm vir} N_{\rm aux}^2 N_\omega).
$$

With a fixed basis size per atom, $N_{\rm occ}$, $N_{\rm vir}$,
and $N_{\rm aux}$ grow linearly with the number of atoms $N$ per unit cell.
The two computational costs therefore scale as
$O(N^3 N_k^2)$ and $O(N^4 N_k^2 N_\omega)$, respectively.

## Space-time method

The quartic scaling of the conventional reciprocal-space approach originates from
accumulating the outer products of the transition density coefficients for all occupied–empty band pairs.
The **space-time method**, originally proposed for GW calculations {cite:p}`RojasHN95`,
evaluates the density response as a product of two noninteracting Green's functions in real space and imaginary time.
To see how this formulation avoids the explicit summation over band pairs,
we first introduce the imaginary-time Green's function of the KS system.

### Imaginary-time Green's function

The noninteracting Green's function of the KS system
in imaginary time is defined as {cite:p}`FetterA03`
$$
G^0_\sigma(\mathbf r,\mathbf r';i\tau)
=-\langle T_\tau\hat\psi_\sigma(\mathbf r,i\tau)
\hat\psi_\sigma^\dagger(\mathbf r',0)\rangle_0,
$$
where $\tau$ is real, $\hat\psi_\sigma$ and $\hat\psi_\sigma^\dagger$ are
the electron annihilation and creation field operators,
respectively, and $T_\tau$ orders them in imaginary time.
The expectation value $\langle\cdot\rangle_0$ is taken in the KS ground state.
The imaginary-time evolution of a field operator is defined by
$$
\hat\psi_\sigma(\mathbf r,i\tau)
=e^{\tau\hat K}\hat\psi_\sigma(\mathbf r)e^{-\tau\hat K},
\qquad
\hat K=\hat H_{\rm KS}-\mu\hat N,
$$
where $\hat H_{\rm KS}$ is the second-quantized KS Hamiltonian,
$\hat N$ is the particle-number operator, and $\mu$ is the
chemical potential, which we choose strictly inside the KS gap.
Introducing the KS energies relative to $\mu$,
$$
e_{n\mathbf k\sigma}
:=\epsilon_{n\mathbf k\sigma}-\mu,
$$
and expanding the field operators in KS orbitals, we obtain
$$
\begin{aligned}
G^0_\sigma(\mathbf r,\mathbf r';i\tau)
&=\sum_{n\mathbf k}
\psi_{n\mathbf k\sigma}(\mathbf r)\psi^*_{n\mathbf k\sigma}(\mathbf r')
g_{n\mathbf k\sigma}(i\tau),\\
g_{n\mathbf k\sigma}(i\tau)
&=e^{-e_{n\mathbf k\sigma}\tau}
\begin{cases}
-(1-f_{n\mathbf k\sigma}),&\tau>0,\\
f_{n\mathbf k\sigma},&\tau<0.
\end{cases}
\end{aligned}
$$ (rpa-green-band)
For $\tau>0$, only empty states contribute, whereas for
$\tau<0$, only occupied states contribute.
Since $e_{n\mathbf k\sigma}$ is positive for empty states
and negative for occupied states, both branches decay
exponentially with $|\tau|$.[^metal-green]

To express the independent-particle density response $\chi_0$ in terms of the Green's function,
we introduce the **irreducible polarization function** $P_\lambda$,
which is related to $\chi_0$ through the Dyson equation
$$
P_\lambda=\chi_0+\chi_0 f_{\rm xc}^\lambda P_\lambda.
$$
Within [RPA](rpa.md#density-response-in-rpa), we neglect
the exchange-correlation kernel $f_{\rm xc}^\lambda$, so that $P_\lambda=\chi_0$.
In imaginary time, the polarization bubble is given by
the product of two noninteracting Green's functions {cite:p}`FetterA03`,
$$
\chi_0(\mathbf r,\mathbf r';i\tau)
=P_\lambda^{\rm RPA}(\mathbf r,\mathbf r';i\tau)
=\sum_\sigma g_\sigma
G^0_\sigma(\mathbf r,\mathbf r';i\tau)
G^0_\sigma(\mathbf r',\mathbf r;-i\tau).
$$ (rpa-chi0-gg)
The opposite imaginary-time arguments in the two Green's functions 
ensure that one involves only occupied states and the other only empty states.
The two sums over bands and wave vectors can thus be performed
independently, after which the response is obtained by
pointwise multiplication and summation over spin channels.

To establish the connection with the Adler–Wiser expression,
we substitute Eq. {eq}`rpa-green-band` into
Eq. {eq}`rpa-chi0-gg` and obtain, for $\tau>0$,
$$
\begin{aligned}
\chi_0(\mathbf r,\mathbf r';i\tau)
={}&-\sum_\sigma g_\sigma
\left[\sum_{\mathbf k'}\sum_{m\in{\rm vir}}
\psi_{m\mathbf k'\sigma}(\mathbf r)
\psi^*_{m\mathbf k'\sigma}(\mathbf r')
e^{-e_{m\mathbf k'\sigma}\tau}\right]\\
&\qquad{}\times
\left[\sum_{\mathbf k}\sum_{n\in{\rm occ}}
\psi_{n\mathbf k\sigma}(\mathbf r')
\psi^*_{n\mathbf k\sigma}(\mathbf r)
e^{e_{n\mathbf k\sigma}\tau}\right].
\end{aligned}
$$ (rpa-chi0-factorized)
The orbital factors combine to give
$$
\begin{aligned}
&[\psi_{m\mathbf k'\sigma}(\mathbf r)
  \psi_{m\mathbf k'\sigma}^*(\mathbf r')]
 [\psi_{n\mathbf k\sigma}(\mathbf r')
  \psi_{n\mathbf k\sigma}^*(\mathbf r)]\\
&\qquad=
\rho_{n\mathbf k\sigma,m\mathbf k'\sigma}(\mathbf r)
\rho_{n\mathbf k\sigma,m\mathbf k'\sigma}^*(\mathbf r'),
\end{aligned}
$$
while the exponential factors combine to give
$$
e^{-e_{m\mathbf k'\sigma}\tau}e^{e_{n\mathbf k\sigma}\tau}
=e^{-(\epsilon_{m\mathbf k'\sigma}-\epsilon_{n\mathbf k\sigma})\tau}
=e^{-\Delta\tau},
$$
where $\Delta>0$ is the transition energy.
The dependence on the chemical potential $\mu$ therefore cancels.

For $\tau<0$, the occupied and empty states interchange
their roles in the two Green's functions.
It follows directly from Eq. {eq}`rpa-chi0-gg` that
$$
\chi_0(\mathbf r,\mathbf r';-i\tau)
=\chi_0(\mathbf r',\mathbf r;i\tau).
$$
In the presence of time-reversal symmetry, Onsager reciprocity
implies that the density response is symmetric under interchange
of its spatial arguments and is therefore even in $\tau$.
Pairing time-reversed transitions as in the
[reciprocal-space approach](#reduction-to-occupied-empty-transitions),
we obtain the time-dependent factor $-e^{-\Delta|\tau|}$ for each occupied–empty transition.
With the Fourier convention
$$
\chi_0(\mathbf r,\mathbf r';i\omega)
=\int_{-\infty}^\infty d\tau\,e^{i\omega\tau}
\chi_0(\mathbf r,\mathbf r';i\tau),
$$
the corresponding frequency-dependent factor is
$$
\begin{aligned}
-\int_{-\infty}^\infty d\tau\,
e^{i\omega\tau}e^{-\Delta|\tau|}
&=-2\int_0^\infty d\tau\,
e^{-\Delta\tau}\cos(\omega\tau)\\
&=-2\operatorname{Re}\frac{1}{\Delta-i\omega}
=-\frac{2\Delta}{\Delta^2+\omega^2}.
\end{aligned}
$$ (rpa-cosine-transform)
This is precisely the factor in Eq. {eq}`rpa-pair` obtained
by combining the occupied–empty and empty–occupied
contributions to the Adler–Wiser expression.

In the original space-time method {cite:p}`RojasHN95`,
the Green's function is evaluated on a real-space grid.
At fixed spatial resolution, both the number of grid points
and the number of KS states grow linearly with system size.
Constructing the Green's function for all pairs of grid
points therefore costs $O(N^3)$, whereas evaluating
the response from Eq. {eq}`rpa-chi0-gg` costs $O(N^2)$.
At fixed Brillouin-zone sampling and time and frequency grids,
the overall computational cost is thus reduced from
$O(N^4)$ to $O(N^3)$.

Despite the improved scaling, two numerical challenges remain.
In real space, resolving the rapid variations of the KS
orbitals, particularly near atomic nuclei in all-electron
calculations, requires a dense grid, leading to large
computational and storage costs.
In imaginary time, each transition contributes an exponential
with a characteristic decay time $1/\Delta$.
The uniform grid used in the original fast Fourier transform
(FFT) approach must be sufficiently fine to resolve the
rapid decay of high-energy transitions and sufficiently
long to capture the slow decay of low-energy transitions.

In LibRPA, we address both challenges.
For the first, we represent the Green's function in the NAO basis and
the density response in the auxiliary basis {cite:p}`ShiR24,ShiR25`.
For the second, we use nonuniform minimax grids
to perform the transformation between imaginary time and
imaginary frequency efficiently {cite:p}`KaltakM14,LiuP16`.

### Green's function in the NAO basis

We expand the Green's function in the same NAO basis used
to represent the KS orbitals.
Substituting the Bloch expansion, Eq. {eq}`rpa-bloch`, into Eq. {eq}`rpa-green-band`,
we obtain
$$
G^0_\sigma(\mathbf r,\mathbf r';i\tau)
=\sum_{ab}\sum_{\mathbf R_1\mathbf R_2}
\varphi_{a\mathbf R_1}(\mathbf r)
G^0_{ab,\sigma}(\mathbf R_2-\mathbf R_1,i\tau)
\varphi^*_{b\mathbf R_2}(\mathbf r').
$$ (rpa-green-nao)
To construct the expansion coefficients, we first perform the band sum at each $\mathbf k$,
$$
G^0_{ab,\sigma}(\mathbf k,i\tau)
=\sum_n c^a_{n\sigma}(\mathbf k)c^{b*}_{n\sigma}(\mathbf k)
g_{n\mathbf k\sigma}(i\tau).
$$ (rpa-green-k)
Since the NAOs are generally nonorthogonal, these expansion
coefficients differ from the matrix elements of the Green's
function between Bloch sums.
The Bloch phases of the two KS orbitals combine to give
$e^{-i\mathbf k\cdot(\mathbf R_2-\mathbf R_1)}$.
The expansion coefficients therefore depend on the two cell
indices only through their relative displacement
$\mathbf R=\mathbf R_2-\mathbf R_1$.
We obtain the real-space coefficients by the inverse lattice
Fourier transform,
$$
G^0_{ab,\sigma}(\mathbf R,i\tau)
=\frac{1}{N_k}\sum_{\mathbf k}e^{-i\mathbf k\cdot\mathbf R}
G^0_{ab,\sigma}(\mathbf k,i\tau).
$$ (rpa-green-fourier)
The construction of the Green's function differs from that
of the [density matrix in exact exchange](exx.md#real-space-formalism),
Eqs. {eq}`exx-density-matrix-k` and {eq}`exx-density-matrix-r`,
only in the replacement of the occupation numbers
$f_{n\mathbf k\sigma}$ by $g_{n\mathbf k\sigma}(i\tau)$.[^k-weight]
Since the latter reduce to the occupation numbers as
$\tau\to0^-$, we recover the density matrix in this limit,
$$
\lim_{\tau\to0^-}G^0_{ab,\sigma}(\mathbf R,i\tau) =D^{ab}_\sigma(\mathbf R).
$$

### Density response in the auxiliary basis

The product of two Green's functions in Eq. {eq}`rpa-chi0-gg`
involves a pair of NAOs at each spatial coordinate.
We can therefore use the same RI expansion of NAO pair
densities as in the [reciprocal-space approach](#ri-expansion-of-transition-densities).
Temporarily including the cell labels in the orbital and
auxiliary indices, we substitute Eq. {eq}`rpa-green-nao`
into Eq. {eq}`rpa-chi0-gg` and group the NAOs at each
spatial coordinate,
$$
\chi_0(\mathbf r,\mathbf r';i\tau)
=\sum_\sigma g_\sigma\sum_{abcd}
G^0_{ac,\sigma}(i\tau)G^0_{db,\sigma}(-i\tau)
[\varphi_a(\mathbf r)\varphi_b(\mathbf r)]
[\varphi_c(\mathbf r')\varphi_d(\mathbf r')].
$$
Applying the [RI approximation](ri.md#basic-idea) to both
orbital pair densities and collecting the coefficients of
$P_\mu(\mathbf r)P_\nu^*(\mathbf r')$, we obtain the
imaginary-time counterpart of Eq. {eq}`rpa-response-expansion`
for $\chi_0$, with expansion coefficients
$$
\chi_{0,\mu\nu}(i\tau)= \sum_\sigma g_\sigma \sum_{abcd}
C^\mu_{ab}G^0_{ac,\sigma}(i\tau)
G^0_{db,\sigma}(-i\tau)C^\nu_{cd}.
$$ (rpa-chi0-ri)

The contraction in Eq. {eq}`rpa-chi0-ri` closely resembles that of
the [exchange matrix](exx.md#resolution-of-identity-in-real-space) in Eq. {eq}`exx-ri`.
Both involve the same pair of RI coefficients $C^\mu_{ab}$ and $C^\nu_{cd}$,
but differ in how their indices are contracted, as illustrated in {numref}`exchange-and-response`.
For the exchange matrix, the Coulomb matrix contracts the
two auxiliary indices and the density matrix contracts two
orbital indices, leaving $a$ and $d$ free.
For the density response, the two Green's functions contract
all four orbital indices, leaving $\mu$ and $\nu$ free.
```{figure} ../assets/theory_contractions.png
:name: exchange-and-response
:alt: Exchange leaves the two orbital indices open, whereas the response leaves the two auxiliary indices open.
:width: 100%

Tensor contractions for the exchange matrix and the independent-particle
response. Each vertex represents an RI coefficient, and open ends
indicate the free matrix indices.
```

We now restore the cell labels in Eq. {eq}`rpa-chi0-ri`.
By translational symmetry, the response coefficients depend
on the cells of the two ABFs only through their relative displacement $\mathbf R$.
We therefore place the first ABF in the reference cell and the second in cell $\mathbf R$.
Using the displacement convention in Eq. {eq}`rpa-green-nao`,
we obtain
$$
\begin{aligned}
\chi_{0,\mu\nu}(\mathbf R,i\tau)
={}&\sum_\sigma g_\sigma\sum_{abcd}
\sum_{\mathbf R_a\mathbf R_b\mathbf R_c\mathbf R_d}
C^{\mu\mathbf 0}_{a\mathbf R_a,b\mathbf R_b}
C^{\nu\mathbf R}_{c\mathbf R_c,d\mathbf R_d}\\
&\qquad{}\times
G^0_{ac,\sigma}(\mathbf R_c-\mathbf R_a,i\tau)
G^0_{db,\sigma}(\mathbf R_b-\mathbf R_d,-i\tau).
\end{aligned}
$$ (rpa-chi0-cells)
The orbital cell indices run over the Born–von Karman supercell,
with displacements understood modulo supercell translations.
The interchanged spatial arguments in Eq. {eq}`rpa-chi0-gg`
account for the reversed order of the cell indices in the
second displacement, $\mathbf R_b-\mathbf R_d$.

In the general RI expansion, all four orbital cell indices are summed over independently.
As in [exact exchange](exx.md#exchange-matrix-in-the-ri-lvl-approximation),
the RI-LVL approximation allows us to eliminate two of
these lattice sums.

### RI-LVL approach

In the [RI-LVL approximation](ri.md#local-approximation-to-ri-v),
each ABF must share its atomic center with one of the two
NAOs in the corresponding orbital pair.
For fixed ABFs $\mu\in I$ in the reference cell and
$\nu\in J$ in cell $\mathbf R$, this fixes one orbital cell
index in each pair.
Substituting the two-center expansion,
Eq. {eq}`exx-ri-lvl-expansion`, into Eq. {eq}`rpa-chi0-cells`
therefore gives four contributions, each involving only
two lattice sums {cite:p}`ShiR24`.

Consider first the contribution in which $a$ and $c$ share
the atomic centers of $\mu$ and $\nu$, respectively.
Denoting the cell displacements of their partners $b$ and $d$
relative to these centers by $\mathbf R'$ and $\mathbf R''$,
respectively, we have
$$
\mathbf R_a=\mathbf 0,\qquad
\mathbf R_b=\mathbf R',\qquad
\mathbf R_c=\mathbf R,\qquad
\mathbf R_d=\mathbf R+\mathbf R''.
$$
The RI-LVL coefficients are then
$\tilde C^\mu_{ab}(\mathbf R')$ and $\tilde C^\nu_{cd}(\mathbf R'')$.
In the other three contributions, we interchange
$a\leftrightarrow b$, $c\leftrightarrow d$, or both,
together with their cell labels, so that $a$ and $c$ always
denote the orbitals on the two ABF centers.
Factoring out the common RI-LVL coefficients, we obtain
{cite:p}`ZhangMY26`
$$
\begin{aligned}
\chi_{0,\mu\nu}(\mathbf R,i\tau)
={}&
\sum_\sigma g_\sigma
\sum_{a\in I,c\in J}\sum_{bd}\sum_{\mathbf R'\mathbf R''}
\tilde{C}^\mu_{ab}(\mathbf R')\tilde{C}^\nu_{cd}(\mathbf R'')\\
&\quad{}\times\Big[
 G^0_{ac,\sigma}(\mathbf R,i\tau)
 G^0_{db,\sigma}(\mathbf R'-\mathbf R-\mathbf R'',-i\tau)\\
&\qquad{}+
 G^0_{bc,\sigma}(\mathbf R-\mathbf R',i\tau)
 G^0_{da,\sigma}(-\mathbf R-\mathbf R'',-i\tau)\\
&\qquad{}+
 G^0_{ad,\sigma}(\mathbf R+\mathbf R'',i\tau)
 G^0_{cb,\sigma}(\mathbf R'-\mathbf R,-i\tau)\\
&\qquad{}+
 G^0_{bd,\sigma}(\mathbf R+\mathbf R''-\mathbf R',i\tau)
 G^0_{ca,\sigma}(-\mathbf R,-i\tau)
\Big].
\end{aligned}
$$ (rpa-chi0-lvl)

The range of the two remaining lattice sums over $\mathbf R'$
and $\mathbf R''$ is determined by the spatial overlap of
the corresponding NAO pairs.
For a coarse $\mathbf k$ mesh, several periodic images of
an NAO in the Born–von Karman supercell may overlap with
the same NAO on an ABF center.
On the [unshifted mesh](#ri-expansion-of-transition-densities),
$e^{-i\mathbf k\cdot\mathbf L}=1$ for every mesh point
$\mathbf k$ and supercell translation $\mathbf L$.
It follows from Eq. {eq}`rpa-green-fourier` that
$G^0_{ab,\sigma}(\mathbf R+\mathbf L,i\tau)
=G^0_{ab,\sigma}(\mathbf R,i\tau)$.
Since equivalent images enter Eq. {eq}`rpa-chi0-lvl`
with identical Green's function factors, we can fold their
RI-LVL coefficients into the supercell,
$$
\overline C^\mu_{ab}(\mathbf R')
:=\sum_{\mathbf L}\tilde{C}^\mu_{ab}(\mathbf R'+\mathbf L).
$$ (rpa-ri-folded)
We can thus evaluate Eq. {eq}`rpa-chi0-lvl` either with
$\overline C$ and both lattice sums restricted to the supercell,
or with $\tilde C$ and the Green's function displacements
reduced modulo supercell translations.

### Density response in reciprocal space and imaginary frequency

To evaluate the [RPA correlation energy](rpa.md#integration-over-the-coupling-strength),
we need the density response $\chi_0(\mathbf q,i\omega)$.
We obtain it from Eq. {eq}`rpa-chi0-lvl` by a double Fourier transform,
$$
\begin{aligned}
\chi_{0,\mu\nu}(\mathbf q,i\omega)
&=\sum_{\mathbf R}e^{i\mathbf q\cdot\mathbf R}
\int_{-\infty}^\infty d\tau\,e^{i\omega\tau}
\chi_{0,\mu\nu}(\mathbf R,i\tau)\\
&=2\sum_{\mathbf R}e^{i\mathbf q\cdot\mathbf R}
\int_0^\infty d\tau\,\cos(\omega\tau)
\chi_{0,\mu\nu}(\mathbf R,i\tau),
\end{aligned}
$$ (rpa-chi0-fourier)
where we have used the [evenness of the response in imaginary time](#imaginary-time-greens-function).
Since the lattice sum and the time integral commute,
we can perform the two transforms in either order.

To verify the equivalence with the conventional approach,
we substitute Eqs. {eq}`rpa-green-k` and {eq}`rpa-green-fourier`
into Eq. {eq}`rpa-chi0-cells` and interchange the RI contractions
and band sums.
The RI contractions recover the transition density coefficients
in Eq. {eq}`rpa-transition-density-ri`, while the lattice Fourier
transform imposes momentum conservation, Eq. {eq}`rpa-momentum`.
Finally, the cosine transform of each exponential,
Eq. {eq}`rpa-cosine-transform`, recovers the frequency-dependent
factor in Eq. {eq}`rpa-band-sum-paired`.
The two approaches are therefore equivalent for the same
RI coefficients and exact Fourier transforms.

In the original space-time method {cite:p}`RojasHN95`,
the response is evaluated on uniform real-space and imaginary-time grids and transformed using FFTs.
In LibRPA, the spatial transform reduces to a lattice
Fourier transform of the auxiliary-basis coefficients,
whereas the time-to-frequency transform is performed
on nonuniform **minimax grids** {cite:p}`KaltakM14,LiuP16,AziziM23`.

The minimax grids are constructed for a given range of
transition energies $[\Delta_{\min},\Delta_{\max}]$,
corresponding to characteristic decay times between
$1/\Delta_{\max}$ and $1/\Delta_{\min}$.
For positive time nodes $\tau_l$ and frequency nodes $\omega_j$,
we approximate the cosine transform by
$$
\chi_{0,\mu\nu}(\mathbf q,i\omega_j)
\simeq\sum_l\gamma_{jl}\cos(\omega_j\tau_l) \chi_{0,\mu\nu}(\mathbf q,i\tau_l).
$$ (rpa-chi0-discrete)
The cosine transformation weights $\gamma_{jl}$ are chosen
to reproduce Eq. {eq}`rpa-cosine-transform` approximately
over the given range of transition energies and include
the factor of two from the two time branches.

(computational-cost-of-the-space-time-method)=
### Computational cost

For a fixed basis size per atom, the band sum in
Eq. {eq}`rpa-green-k` involves $O(N)$ bands for each of $O(N^2)$ NAO pairs.
Constructing the Green's function in reciprocal space
at $\pm i\tau_l$ for $N_\tau$ positive time nodes
therefore costs
$$
O(N_s N_k N_\tau N^3).
$$

As in the [conventional approach](#conventional-reciprocal-space-approach),
NAO locality and the RI-LVL approximation ensure that only
a bounded number of NAO pairs contribute to each ABF.
Evaluating Eq. {eq}`rpa-chi0-lvl` for a given pair of ABFs
and lattice displacement therefore costs $O(1)$ per spin
channel and time node.
Summing over all $O(N^2)$ ABF pairs and the $N_k$ cells of the supercell costs
$$
O(N_s N_k N_\tau N^2).
$$
The computational cost can be further reduced by exploiting
the spatial decay of the Green's function {cite:p}`ShiR24`.

Using FFTs, we can perform the lattice Fourier transforms
of the Green's function and the density response,
Eqs. {eq}`rpa-green-fourier` and {eq}`rpa-chi0-fourier`, at costs of
$O(N_s N_\tau N^2 N_k\log N_k)$ and
$O(N_\tau N^2 N_k\log N_k)$, respectively.
The discrete cosine transform in Eq. {eq}`rpa-chi0-discrete`
costs $O(N_q N_\omega N_\tau N^2)$.

Constructing the Green's function thus gives the leading cost in system size,
$O(N^3 N_k N_\tau)$, compared with $O(N^4 N_k^2 N_\omega)$ for the conventional reciprocal-space approach.
The reduced scaling with both $N$ and $N_k$ results from
performing the sums over occupied and empty states independently,
rather than explicitly enumerating all pairs of bands and wave vectors.

[^trs-degenerate-out-prod]: For degenerate states, we can choose time-reversed bases
    within the corresponding degenerate subspaces without affecting the sum of the outer products.

[^metal-green]: In metals, KS states can lie arbitrarily close
    to the chemical potential in the thermodynamic limit.
    At zero temperature, the Green's function therefore
    generally decays algebraically rather than exponentially
    in imaginary time {cite:p}`SchindlmayrA00`.
    The absence of a finite lower bound on the transition
    energies also complicates the construction of
    minimax grids.
    For a finite-temperature formulation based on minimax
    grids, see {cite:t}`KaltakM20`.

[^k-weight]: In LibRPA, the band sums for both the density matrix and
    the Green's function already include the $\mathbf k$-point weight
    $1/N_k$ on the full uniform mesh. The inverse transforms
    in Eqs. {eq}`exx-density-matrix-r` and {eq}`rpa-green-fourier` therefore require
    no further normalization.
