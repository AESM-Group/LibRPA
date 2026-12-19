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
$\mathcal O(N^4 N_k^2)$ and $\mathcal O(N^3 N_k)$, respectively,
where $N$ is the number of atoms per unit cell and
$N_k$ is the number of points on the full $\mathbf k$ mesh.

We consider a time-reversal-invariant periodic system with
collinear spins at zero temperature and assume a gapped
KS reference.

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
We assume a full, unshifted uniform $\mathbf k$ mesh, so that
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
\mathcal O(N_q N_k N_s N_{\rm occ} N_{\rm vir} N_{\rm aux}).
$$
For each transition, accumulating the outer product $DD^\dagger$
in Eq. {eq}`rpa-band-sum-paired` costs $\mathcal O(N_{\rm aux}^2)$
at each imaginary frequency.
The total cost of accumulating the response matrices is therefore
$$
\mathcal O(N_q N_k N_s N_{\rm occ} N_{\rm vir} N_{\rm aux}^2 N_\omega).
$$

With a fixed basis size per atom, $N_{\rm occ}$, $N_{\rm vir}$,
and $N_{\rm aux}$ grow linearly with the number of atoms $N$ per unit cell.
The two computational costs therefore scale as
$\mathcal O(N^3 N_k^2)$ and $\mathcal O(N^4 N_k^2)$, respectively.

## Space-time method

In the [conventional reciprocal-space approach](#conventional-reciprocal-space-approach),
we explicitly construct the transition density coefficients
and accumulate their outer products for all occupied–empty
band pairs.
The space-time method {cite:p}`RojasHN95,ShiR24,ShiR25` avoids
both operations by separating the occupied- and empty-state sums.

In Eq. {eq}`rpa-band-sum-paired`, the frequency-dependent
factor couples the energies of the two states, while momentum
conservation relates their wave vectors.
Transforming to imaginary time separates the energy dependence,
and working in real space allows us to sum over the two wave
vectors independently.

### Separation of the occupied- and empty-state sums

For an occupied–empty transition of energy $\Delta>0$,
we can express the frequency-dependent factor in
Eq. {eq}`rpa-pair` as a cosine transform,
$$
\begin{aligned}
-\frac{2\Delta}{\Delta^2+\omega^2}
&=-2\operatorname{Re}\frac{1}{\Delta-i\omega}\\
&=-2\int_0^\infty d\tau\,e^{-\Delta\tau}\cos(\omega\tau)\\
&=-\int_{-\infty}^\infty d\tau\,e^{i\omega\tau}e^{-\Delta|\tau|}.
\end{aligned}
$$ (rpa-cosine-transform)
With the Fourier convention
$$
\chi_0(\mathbf r,\mathbf r';i\omega)
=\int_{-\infty}^\infty d\tau\,e^{i\omega\tau}
\chi_0(\mathbf r,\mathbf r';\tau),
$$
the corresponding factor in imaginary time is therefore
$-e^{-\Delta|\tau|}$.

For a transition from an occupied state $(n,\mathbf k,\sigma)$
to an empty state $(m,\mathbf k',\sigma)$, we have
$\Delta=\epsilon_{m\mathbf k'\sigma}-\epsilon_{n\mathbf k\sigma}$.
Measuring the KS energies relative to a Fermi energy $E_F$
in the gap, $e_{n\mathbf k\sigma}=\epsilon_{n\mathbf k\sigma}-E_F$,
we can separate the energy dependence,
$$
e^{-\Delta\tau}
=e^{-(\epsilon_{m\mathbf k'\sigma}-\epsilon_{n\mathbf k\sigma})\tau}
=e^{-e_{m\mathbf k'\sigma}\tau}e^{e_{n\mathbf k\sigma}\tau},
\qquad \tau>0.
$$
Both factors decay with $\tau$, and their product is independent
of the choice of $E_F$ within the gap.

The orbital factors separate in the same way,
$$
\rho_{n\mathbf k\sigma,m\mathbf k'\sigma}(\mathbf r)
\rho_{n\mathbf k\sigma,m\mathbf k'\sigma}^*(\mathbf r')
=[\psi_{m\mathbf k'\sigma}(\mathbf r)\psi_{m\mathbf k'\sigma}^*(\mathbf r')]
[\psi_{n\mathbf k\sigma}(\mathbf r')\psi_{n\mathbf k\sigma}^*(\mathbf r)].
$$
Unlike Eq. {eq}`rpa-band-sum-paired`, the real-space
Adler–Wiser expression, Eq. {eq}`rpa-adler-wiser`, contains
independent sums over $\mathbf k$ and $\mathbf k'$.
Using time-reversal symmetry to
[restrict the sum to occupied–empty transitions](#reduction-to-occupied-empty-transitions)
and separating the energy and orbital factors, we obtain
$$
\begin{aligned}
\chi_0(\mathbf r,\mathbf r';\tau)
={}&-\sum_\sigma g_\sigma
\left[\sum_{\mathbf k'}\sum_{m\in{\rm vir}}
\psi_{m\mathbf k'\sigma}(\mathbf r)\psi^*_{m\mathbf k'\sigma}(\mathbf r')
e^{-e_{m\mathbf k'\sigma}\tau}\right]
\left[\sum_{\mathbf k}\sum_{n\in{\rm occ}}
\psi_{n\mathbf k\sigma}(\mathbf r')\psi^*_{n\mathbf k\sigma}(\mathbf r)
e^{e_{n\mathbf k\sigma}\tau}\right],
\qquad \tau>0.
\end{aligned}
$$ (rpa-chi0-factorized)
The double sum over occupied–empty pairs has thus been
replaced by a product of two independent sums.

### Imaginary-time Green's function

We can also derive Eq. {eq}`rpa-chi0-factorized` using the
noninteracting Green's function.
Following {cite:t}`ZhangMY26`, we define
$$
G^0_\sigma(\mathbf r,\mathbf r';\tau)
=-\langle T_\tau\hat\psi_\sigma(\mathbf r,\tau)
\hat\psi_\sigma^\dagger(\mathbf r',0)\rangle_0,
$$
where $T_\tau$ orders the field operators in imaginary time.
The imaginary-time evolution is generated by
$\hat H_{\rm KS}-E_F\hat N$, with $\hat H_{\rm KS}$ the
second-quantized KS Hamiltonian and $\hat N$ the particle-number
operator.

Expanding the field operators in KS orbitals gives
$$
\begin{aligned}
G^0_\sigma(\mathbf r,\mathbf r';\tau)
&=\sum_{n\mathbf k}
\psi_{n\mathbf k\sigma}(\mathbf r)\psi^*_{n\mathbf k\sigma}(\mathbf r')
g_{n\mathbf k\sigma}(\tau),\\
g_{n\mathbf k\sigma}(\tau)
&=e^{-e_{n\mathbf k\sigma}\tau}
\begin{cases}
-(1-f_{n\mathbf k\sigma}),&\tau>0,\\
f_{n\mathbf k\sigma},&\tau<0.
\end{cases}
\end{aligned}
$$ (rpa-green-band)
For $\tau>0$, only empty states contribute, whereas for
$\tau<0$, only occupied states contribute.

The imaginary-time density response is the negative
time-ordered correlation of density fluctuations.
For the noninteracting KS system, Wick's theorem gives
$$
\chi_0(\mathbf r,\mathbf r';\tau)
=\sum_\sigma g_\sigma
G^0_\sigma(\mathbf r,\mathbf r';\tau)
G^0_\sigma(\mathbf r',\mathbf r;-\tau).
$$ (rpa-chi0-gg)
Substituting Eq. {eq}`rpa-green-band` for both Green's functions,
we recover Eq. {eq}`rpa-chi0-factorized` for $\tau>0$.

### Green's function in the NAO basis

Substituting Eq. {eq}`rpa-bloch` into Eq. {eq}`rpa-green-band`,
we obtain the NAO expansion
$$
G^0_\sigma(\mathbf r,\mathbf r';\tau)
=\sum_{ab}\sum_{\mathbf R_1\mathbf R_2}
\varphi_{a\mathbf R_1}(\mathbf r)
G^0_{ab,\sigma}(\mathbf R_2-\mathbf R_1,\tau)
\varphi^*_{b\mathbf R_2}(\mathbf r').
$$ (rpa-green-nao)
At each $\mathbf k$, the sum over bands gives
$$
G^0_{ab,\sigma}(\mathbf k,\tau)
=\sum_n c^a_{n\sigma}(\mathbf k)c^{b*}_{n\sigma}(\mathbf k)
g_{n\mathbf k\sigma}(\tau).
$$ (rpa-green-k)
The Bloch phases combine to give
$e^{-i\mathbf k\cdot(\mathbf R_2-\mathbf R_1)}$.
With $\mathbf R=\mathbf R_2-\mathbf R_1$, the real-space
coefficients are therefore
$$
G^0_{ab,\sigma}(\mathbf R,\tau)
=\frac{1}{N_k}\sum_{\mathbf k}e^{-i\mathbf k\cdot\mathbf R}
G^0_{ab,\sigma}(\mathbf k,\tau).
$$ (rpa-green-fourier)
Since $g_{n\mathbf k\sigma}(0^-)=f_{n\mathbf k\sigma}$,
we recover the density matrix used in exact exchange,
Eqs. {eq}`exx-density-matrix-k` and {eq}`exx-density-matrix-r`,
$$
G^0_{ab,\sigma}(\mathbf R,0^-)=D^{ab}_\sigma(\mathbf R).
$$

### Density response in the auxiliary basis

Substituting Eq. {eq}`rpa-green-nao` into
Eq. {eq}`rpa-chi0-gg` and grouping the NAOs at each
spatial position, we obtain
$$
\chi_0(\mathbf r,\mathbf r';\tau)
=\sum_\sigma g_\sigma\sum_{abcd}
G^0_{ac,\sigma}(\tau)G^0_{db,\sigma}(-\tau)
[\varphi_a(\mathbf r)\varphi_b(\mathbf r)]
[\varphi_c(\mathbf r')\varphi_d(\mathbf r')].
$$
Here and in the following equation, the orbital and auxiliary
indices include the cell labels.
Within the [RI approximation](ri.md#basic-idea), we expand
both orbital pair densities and collect the coefficient of
$P_\mu(\mathbf r)P_\nu^*(\mathbf r')$,
$$
\chi_{0,\mu\nu}(\tau)=
\sum_\sigma g_\sigma\sum_{abcd}
C^\mu_{ab}G^0_{ac,\sigma}(\tau)
G^0_{db,\sigma}(-\tau)C^\nu_{cd}.
$$ (rpa-chi0-ri)

{numref}`exchange-and-response` compares the contractions in
Eqs. {eq}`exx-ri` and {eq}`rpa-chi0-ri`. In the exchange matrix,
the Coulomb interaction contracts the auxiliary indices and the
density matrix contracts two orbital indices, leaving two orbital
indices free. In the response matrix, the two Green's functions
contract all four orbital indices, leaving the two auxiliary
indices free.

```{figure} ../assets/theory_contractions.png
:name: exchange-and-response
:alt: Exchange leaves the two orbital indices open, whereas the response leaves the two auxiliary indices open.
:width: 100%

Tensor contractions for the exchange matrix and the independent-particle
response. Each vertex represents an RI coefficient, and open ends
indicate the free matrix indices.
```

By translational symmetry we can place the first ABF in the reference
cell and the second in cell $\mathbf R$. Restoring the orbital cell
labels in Eq. {eq}`rpa-chi0-ri` and using the displacement convention
in Eq. {eq}`rpa-green-nao` gives
$$
\begin{aligned}
\chi_{0,\mu\nu}(\mathbf R,\tau)
={}&\sum_\sigma g_\sigma\sum_{abcd}
\sum_{\mathbf R_a\mathbf R_b\mathbf R_c\mathbf R_d}
C^{\mu\mathbf 0}_{a\mathbf R_a,b\mathbf R_b}
C^{\nu\mathbf R}_{c\mathbf R_c,d\mathbf R_d}\\
&\qquad{}\times
G^0_{ac,\sigma}(\mathbf R_c-\mathbf R_a,\tau)
G^0_{db,\sigma}(\mathbf R_b-\mathbf R_d,-\tau).
\end{aligned}
$$ (rpa-chi0-cells)
The orbital cell indices run over the Born–von Karman supercell,
with displacements understood modulo supercell translations.
The reversed spatial arguments of the second Green's function
give the displacement $\mathbf R_b-\mathbf R_d$.

### RI-LVL approach

For $\mu\in I$ in the reference cell and $\nu\in J$ in cell
$\mathbf R$, we insert Eq. {eq}`exx-ri-lvl-expansion` into
Eq. {eq}`rpa-chi0-cells`.
Each of the two orbital products gives two contributions,
resulting in four terms {cite:p}`ShiR24`.

Consider first the contribution with $a\in I$ and $c\in J$. Let
$\mathbf R'$ and $\mathbf R''$ denote the lattice translations of
their partners relative to the respective ABF centers. Then
$$
\mathbf R_a=\mathbf 0,\qquad
\mathbf R_b=\mathbf R',\qquad
\mathbf R_c=\mathbf R,\qquad
\mathbf R_d=\mathbf R+\mathbf R''.
$$
The two displacements in Eq. {eq}`rpa-chi0-cells` become
$\mathbf R$ and $\mathbf R'-\mathbf R-\mathbf R''$.
In the other three contributions, we interchange
$a\leftrightarrow b$, $c\leftrightarrow d$, or both,
together with their cell labels, so that $a$ and $c$ always
denote the orbitals on the two ABF centers.
Factoring out the common RI-LVL coefficients, we obtain
{cite:p}`ZhangMY26`
$$
\begin{aligned}
\chi_{0,\mu\nu}(\mathbf R,\tau)
={}&
\sum_\sigma g_\sigma
\sum_{a\in I,c\in J}\sum_{bd}\sum_{\mathbf R'\mathbf R''}
\tilde{C}^\mu_{ab}(\mathbf R')\tilde{C}^\nu_{cd}(\mathbf R'')\\
&\quad{}\times\Big[
 G^0_{ac,\sigma}(\mathbf R,\tau)
 G^0_{db,\sigma}(\mathbf R'-\mathbf R-\mathbf R'',-\tau)\\
&\qquad{}+
 G^0_{bc,\sigma}(\mathbf R-\mathbf R',\tau)
 G^0_{da,\sigma}(-\mathbf R-\mathbf R'',-\tau)\\
&\qquad{}+
 G^0_{ad,\sigma}(\mathbf R+\mathbf R'',\tau)
 G^0_{cb,\sigma}(\mathbf R'-\mathbf R,-\tau)\\
&\qquad{}+
 G^0_{bd,\sigma}(\mathbf R+\mathbf R''-\mathbf R',\tau)
 G^0_{ca,\sigma}(-\mathbf R,-\tau)
\Big].
\end{aligned}
$$ (rpa-chi0-lvl)
The two remaining lattice sums run over translations
$\mathbf R'$ and $\mathbf R''$ for which the corresponding
NAO pairs overlap.
These translations may extend beyond the Born–von Karman
supercell.
On the [unshifted mesh](#ri-expansion-of-transition-densities),
Eq. {eq}`rpa-green-fourier` gives
$G^0_{ab,\sigma}(\mathbf R+\mathbf L,\tau)
=G^0_{ab,\sigma}(\mathbf R,\tau)$
for every supercell translation $\mathbf L$.
We can therefore fold equivalent images of the RI-LVL
coefficients into the supercell,
$$
\overline C^\mu_{ab}(\mathbf R')
:=\sum_{\mathbf L}\tilde{C}^\mu_{ab}(\mathbf R'+\mathbf L).
$$ (rpa-ri-folded)
We can thus evaluate Eq. {eq}`rpa-chi0-lvl` either with
$\overline C$ and both lattice sums restricted to the supercell,
or with $\tilde C$ and the Green's function displacements
reduced modulo supercell translations.

### Fourier transforms

We transform the real-space response to reciprocal space
at each imaginary time,
$$
\chi_{0,\mu\nu}(\mathbf q,\tau)
=\sum_{\mathbf R}e^{i\mathbf q\cdot\mathbf R}
\chi_{0,\mu\nu}(\mathbf R,\tau).
$$

As shown in Eq. {eq}`rpa-cosine-transform`, each paired
transition contributes a factor proportional to
$e^{-\Delta|\tau|}$.
The response is therefore even in $\tau$, and its Fourier
transform reduces to a cosine transform,
$$
\begin{aligned}
\chi_{0,\mu\nu}(\mathbf q,i\omega)
&=\int_{-\infty}^\infty d\tau\,e^{i\omega\tau}
\chi_{0,\mu\nu}(\mathbf q,\tau)\\
&=2\int_0^\infty d\tau\,\cos(\omega\tau)
\chi_{0,\mu\nu}(\mathbf q,\tau).
\end{aligned}
$$ (rpa-chi0-fourier)
Since the lattice sum and the time integral commute,
we can perform the two transforms in either order.

To verify the equivalence with the conventional approach,
we substitute Eqs. {eq}`rpa-green-k` and {eq}`rpa-green-fourier`
into Eq. {eq}`rpa-chi0-cells` and interchange the RI contractions
and band sums.
The RI contractions recover the transition density coefficients
in Eq. {eq}`rpa-transition-density-ri`, while the lattice Fourier
transform imposes momentum conservation, Eq. {eq}`rpa-momentum`.
For $\tau>0$, we thus obtain
$$
\chi_{0,\mu\nu}(\mathbf q,\tau)
=-\frac{1}{N_k}\sum_\sigma g_\sigma\sum_{\mathbf k}
\sum_{n\in{\rm occ}}\sum_{m\in{\rm vir}}
e^{-\Delta\tau}
D^\mu_{\sigma nm}(\mathbf k,\mathbf q)
D^{\nu*}_{\sigma nm}(\mathbf k,\mathbf q).
$$
Applying the cosine transform, Eq. {eq}`rpa-cosine-transform`,
recovers Eq. {eq}`rpa-band-sum-paired`.
The two approaches are therefore equivalent for the same
RI coefficients and exact Fourier transforms.

(minimax-grids)=
In practice, we evaluate the cosine transform on a discrete
imaginary-time grid.
For transition energies between $\Delta_{\min}$ and
$\Delta_{\max}$, the grid must resolve characteristic decay
times from $1/\Delta_{\max}$ to $1/\Delta_{\min}$.
**Minimax grids** are constructed for this range of transition
energies {cite:p}`KaltakM14`.

For positive time nodes $\tau_l$ and frequency nodes $\omega_j$,
we approximate the cosine transform of each exponential by
a weighted sum {cite:p}`LiuP16,ZhangMY26`,
$$
\sum_l T_{jl}e^{-\Delta\tau_l}
\simeq\frac{2\Delta}{\Delta^2+\omega_j^2},
\qquad
\Delta_{\min}\leq\Delta\leq\Delta_{\max}.
$$
The transformation matrix $T_{jl}$ incorporates the cosine
factor and the contributions from both time branches.
The discrete form of Eq. {eq}`rpa-chi0-fourier` then reads
$$
\chi_{0,\mu\nu}(\mathbf q,i\omega_j)
\simeq\sum_l T_{jl}\chi_{0,\mu\nu}(\mathbf q,\tau_l).
$$ (rpa-chi0-discrete)
LibRPA obtains the transformation matrix from GreenX.

(computational-cost-of-the-space-time-method)=
### Computational cost

For a fixed basis size per atom, Eq. {eq}`rpa-green-k`
involves a sum over $\mathcal O(N)$ bands for each of $\mathcal O(N^2)$
NAO pairs.
Constructing the Green's functions at $\pm\tau_l$ for
$N_\tau$ positive time nodes therefore costs
$$
\mathcal O(N_s N_k N_\tau N^3).
$$

As in the [conventional approach](#conventional-reciprocal-space-approach),
only a bounded number of NAO pairs contribute to each ABF.
Evaluating Eq. {eq}`rpa-chi0-lvl` for a given pair of ABFs
and lattice displacement therefore costs $\mathcal O(1)$ per spin
channel and time node.
Summing over all ABF pairs and the $N_k$ cells of the
supercell costs
$$
\mathcal O(N_s N_k N_\tau N^2),
$$
even without exploiting the spatial decay of the Green's
functions {cite:p}`ShiR24`.

Using fast Fourier transforms, the lattice transforms of
the Green's functions and the response cost
$\mathcal O(N_s N_\tau N^2 N_k\log N_k)$ and
$\mathcal O(N_\tau N^2 N_k\log N_k)$, respectively.
The discrete cosine transform in Eq. {eq}`rpa-chi0-discrete`
costs $\mathcal O(N_q N_\omega N_\tau N^2)$.

At fixed time and frequency grids, constructing the Green's
functions thus gives the leading cost in system size,
$\mathcal O(N^3 N_k)$, compared with $\mathcal O(N^4 N_k^2)$ for the
conventional reciprocal-space approach.

[^trs-degenerate-out-prod]: For degenerate states, we can choose time-reversed bases
    within the corresponding degenerate subspaces without affecting the sum of the outer products.
