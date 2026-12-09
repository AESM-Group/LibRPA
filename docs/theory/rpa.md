# Correlation energy from RPA

The Kohn–Sham (KS) system reproduces the ground-state density of
the interacting system. The two systems generally differ, however,
in how density fluctuations at two points are correlated. In the
random-phase approximation (RPA), we can calculate the correlation
energy from the density response of the KS system and the bare
Coulomb interaction $V$.

## From the density response to the correlation energy

Along the adiabatic connection, the electron–electron interaction
$\lambda V$ increases from zero to its full strength. The external
potential is adjusted at each $\lambda$ to keep the ground-state
density fixed. Let $\langle V\rangle_\lambda$ denote the expectation
value of the bare interaction in the ground state at coupling
strength $\lambda$. At $\lambda=0$, the KS determinant gives
$\langle V\rangle_0=E_{\rm H}+E_{\rm x}$. The correlation energy
is the coupling-strength average of the change from this reference
{cite:p}`GunnarssonO76`,

$$
E_{\rm c}=\int_0^1 d\lambda\,
\big(\langle V\rangle_\lambda-\langle V\rangle_0\big).
$$

At fixed density, the Hartree energy cancels in this difference.
What remains depends on how the interaction changes the correlations
between density fluctuations. The fluctuation–dissipation theorem
relates these correlations to the density response $\chi_\lambda$
on the imaginary frequency axis. Here $\chi_\lambda$ describes how
the density changes under an additional weak perturbation,
$\delta n=\chi_\lambda\delta v_{\rm ext}$. For a periodic system,
we thus obtain the adiabatic-connection fluctuation–dissipation
formula for the correlation energy per primitive cell
{cite:p}`ShiR24,ShiR25`,

$$
E_{\rm c}=-\sum_{\mathbf q} w_{\mathbf q}
\int_0^\infty\frac{d\omega}{2\pi}\int_0^1 d\lambda\,
\operatorname{Tr}\!\left[V(\mathbf q)
\big(\chi_\lambda(\mathbf q,i\omega)-\chi_0(\mathbf q,i\omega)\big)\right].
$$ (rpa-acfd)

Here $\mathbf q$ is the momentum transfer and the Brillouin-zone
weights satisfy $\sum_{\mathbf q}w_{\mathbf q}=1$. The KS orbitals
and their energies determine the independent-particle response
$\chi_0$. To evaluate Eq. {eq}`rpa-acfd`, we still need the
interacting response $\chi_\lambda$ at each coupling strength.

In RPA, the independent particles respond to the sum of the external
perturbation and the induced Hartree potential $\lambda V\delta n$.
Since the latter depends on the density change itself, we obtain a
self-consistent equation for the response,

$$
\delta n=\chi_0(\delta v_{\rm ext}+\lambda V\delta n),
\qquad
\chi_\lambda=\chi_0+\lambda\chi_0 V\chi_\lambda.
$$

In this approximation the integral over $\lambda$ can be evaluated
analytically. At fixed $\mathbf q$ and $i\omega$, let
$X=V(\mathbf q)\chi_0(\mathbf q,i\omega)$ in the auxiliary basis.
Multiplying the response equation from the left by $V$ and solving
for $V\chi_\lambda$ gives $V\chi_\lambda=(I-\lambda X)^{-1}X$.
Each eigenvalue $x$ of $X$ therefore contributes

$$
-\int_0^1 d\lambda\,\left(\frac{x}{1-\lambda x}-x\right)
=\ln(1-x)+x.
$$

Summing over the eigenvalues gives the RPA correlation energy,

$$
E_{\rm c}^{\rm RPA}
=\sum_{\mathbf q}w_{\mathbf q}\int_0^\infty\frac{d\omega}{2\pi}
\left[\ln\det(I-X)+\operatorname{Tr}X\right].
$$ (rpa-energy)

The term $\operatorname{Tr}X$ comes from subtracting $\chi_0$ in
Eq. {eq}`rpa-acfd`. It cancels the first-order term in the formal
expansion of $\ln\det(I-X)$. Each remaining term
$-\operatorname{Tr}(X^j)/j$ with $j\geq 2$ represents a direct ring
diagram. The trace closes a chain of $j$ independent-particle
responses linked by Coulomb interactions into a ring.

We can also check the sign of the correlation energy. On the
subspace where $V$ is positive definite, $X$ is similar to
$Y=V^{1/2}\chi_0 V^{1/2}$, so the two matrices have the same
eigenvalues. For a time-reversal invariant reference, $\chi_0$
is Hermitian and negative semidefinite on the imaginary axis.
The same holds for $Y$, so each eigenvalue $x\leq 0$ contributes
$\ln(1-x)+x\leq 0$ to the integrand.

## Conventional k-space method

To evaluate Eq. {eq}`rpa-energy`, we need $\chi_0(\mathbf q,i\omega)$
in the same auxiliary basis as the Coulomb matrix $V(\mathbf q)$.
In the conventional approach, we sum over transitions between
Bloch states {cite:p}`RenX21`. The transition densities are
independent of frequency, so only the energy denominators change
from one frequency to the next.

### Transition density

A perturbation with wave vector $\mathbf q$ couples an initial state
$(n,\mathbf k)$ to a final state $(m,\mathbf k+\mathbf q)$. In spin
channel $s$, the corresponding transition density is
$\psi^*_{sn\mathbf k}\psi_{sm,\mathbf k+\mathbf q}$. To expand this
product in the auxiliary basis, we first write each Bloch state in
terms of numerical atomic orbitals (NAOs) in a Born–von Karman
supercell of $N_k$ primitive cells,

$$
\psi_{sn\mathbf{k}}(\mathbf{r}) = \frac{1}{\sqrt{N_k}}
\sum_{a\mathbf R} c^a_{sn\mathbf k}\, e^{i\mathbf k\cdot\mathbf R}
\varphi_{a\mathbf R}(\mathbf r).
$$

The product carries the phase $e^{i\mathbf q\cdot\mathbf T}$ under a
lattice translation $\mathbf T$, since the two factors contribute
$e^{-i\mathbf k\cdot\mathbf T}$ and $e^{i(\mathbf k+\mathbf q)\cdot\mathbf T}$.
Its expansion in auxiliary basis functions $P_{\mu\mathbf T}$ therefore
has the form

$$
\psi^*_{sn\mathbf k}(\mathbf r)\psi_{sm,\mathbf k+\mathbf q}(\mathbf r)
\simeq \frac{1}{N_k}\sum_{\mu\mathbf T}
 e^{i\mathbf q\cdot\mathbf T}D^\mu_{snm}(\mathbf k,\mathbf q)
 P_{\mu\mathbf T}(\mathbf r).
$$

The Bloch phase fixes the coefficients in all cells once we know
them in the reference cell. In RI-LVL, an orbital pair contributes
to $P_{\mu\mathbf 0}$ on atom $I$ only if at least
one orbital is centered on $(I,\mathbf 0)$. Denote this orbital by
$a$ and its partner in cell $\mathbf R$ by $b$. Since $a$ can come
from either Bloch state, both orderings contribute to
$D^\mu_{snm}(\mathbf k,\mathbf q)$,

$$
\begin{aligned}
D^\mu_{snm}(\mathbf k,\mathbf q)
={}&\sum_{a\in I}\sum_{b\mathbf R}^{\prime}
 C^{\mu(\mathbf 0)}_{a(\mathbf 0),b(\mathbf R)}\\
&\times\left[
 c^{a*}_{sn\mathbf k}\,c^b_{sm,\mathbf k+\mathbf q}\,
 e^{i(\mathbf k+\mathbf q)\cdot\mathbf R}
 + c^{b*}_{sn\mathbf k}\,c^a_{sm,\mathbf k+\mathbf q}\,
 e^{-i\mathbf k\cdot\mathbf R}
\right].
\end{aligned}
$$

Orbital $b$ enters the final state in the first term and the complex
conjugate of the initial state in the second. The prime assigns
half weight to terms with $b\in I$ and $\mathbf R=\mathbf 0$, since
both orderings then cover the same one-center products. The Fourier
sums over $\mathbf R$ involve only the RI coefficients and the Bloch
phases and can be reused for all band pairs at fixed $\mathbf k$
and $\mathbf q$.

### Sum over band transitions

Each transition contributes to $\chi_0$ through the product of its
transition density at one position and the complex conjugate at
the other. In the auxiliary basis this gives the outer product
$DD^\dagger$. For states at $\mathbf k$ and $\mathbf k'$, the
conjugate factor in cell $\mathbf R$ carries the phase
$e^{-i(\mathbf k'-\mathbf k)\cdot\mathbf R}$ relative to the
reference cell. The lattice Fourier transform therefore selects
the transitions with momentum transfer $\mathbf q$,

$$
\sum_{\mathbf R} e^{i(\mathbf q+\mathbf k-\mathbf k')\cdot\mathbf R}
=N_k\,\delta_{\mathbf k',\mathbf k+\mathbf q},
$$ (rpa-momentum)

where the wave vectors are equal modulo a reciprocal lattice vector.
The factor $N_k$ cancels one of the two factors of $1/N_k$ from the
transition densities. For an explicit sum over spins, we include
the remaining factor in the occupation weight
$w_{sn\mathbf k}=f_{sn\mathbf k}/N_k$. If one channel represents
two degenerate spin states, its weight is doubled. The Adler–Wiser
expression for the response in the auxiliary basis then reads

$$
\chi_{0,\mu\nu}(\mathbf{q},i\omega) =
\sum_{s\mathbf{k}nm}
\frac{w_{sn\mathbf{k}}-w_{sm,\mathbf{k}+\mathbf{q}}}
{\epsilon_{sn\mathbf{k}}-\epsilon_{sm,\mathbf{k}+\mathbf{q}}+i\omega}
D^{\mu}_{snm}(\mathbf{k},\mathbf{q})
D^{\nu*}_{snm}(\mathbf{k},\mathbf{q}).
$$ (rpa-band-sum)

Transitions between equally occupied states make no contribution.
Consider an occupied–empty transition of energy
$\Delta=\epsilon_{sm,\mathbf k+\mathbf q}-\epsilon_{sn\mathbf k}>0$.
With time-reversal symmetry, we can pair this transition with
$(m,-\mathbf k-\mathbf q)\to(n,-\mathbf k)$ at the same $\mathbf q$.
Interchanging the initial and final states replaces the transition
density by its complex conjugate. Time reversal conjugates it again,
leaving the outer product $DD^\dagger$ unchanged. Both the occupation
difference and the energy difference change sign, so the frequency
factors combine to give

$$
\frac{1}{i\omega-\Delta}-\frac{1}{i\omega+\Delta}
=-\frac{2\Delta}{\Delta^2+\omega^2}.
$$ (rpa-pair)

Each outer product $DD^\dagger$ is positive semidefinite. Since its
weight after pairing is nonpositive, $\chi_0(\mathbf q,i\omega)$
is negative semidefinite on the imaginary axis.

### Computational cost

For an insulator, each occupied–empty pair contributes an
$N_{\rm aux}\times N_{\rm aux}$ matrix at each of the $N_\omega$
frequencies. Summing over $N_s$ spin channels, $N_k$ initial wave
vectors, and $N_q$ momentum transfers in Eq. {eq}`rpa-band-sum` costs
$O(N_q N_k N_s N_{\rm occ} N_{\rm unocc} N_{\rm aux}^2 N_\omega)$.
At fixed sampling and basis size per atom, $N_{\rm occ}$,
$N_{\rm unocc}$, and $N_{\rm aux}$ all grow linearly with the number
of atoms, so the cost grows as the fourth power of the system size.

## Space-time method

The energy difference $\Delta$ in Eq. {eq}`rpa-pair` couples the
sums over occupied and empty states. The space-time method separates
these sums by evaluating the response in real space and imaginary
time {cite:p}`RojasHN95,ShiR24,ShiR25`.

### Imaginary-time Green's function

The frequency factor for a transition of energy $\Delta$ is the
cosine transform of a decaying exponential,

$$
-\frac{2\Delta}{\Delta^2+\omega^2}
=-2\int_0^\infty d\tau\,e^{-\Delta\tau}\cos(\omega\tau).
$$

Consider a gapped system at zero temperature with the Fermi energy
$E_F$ in the gap. For an occupied state of energy $\epsilon_n$ and
an empty state of energy $\epsilon_m$, we can write

$$
e^{-\Delta\tau}
=e^{-(\epsilon_m-E_F)\tau}\,e^{(\epsilon_n-E_F)\tau},
\qquad \tau>0.
$$

Each factor depends on a single state and decays with $\tau$.
The choice of $E_F$ within the gap does not affect their product.
The orbital factors separate in the same way. In the product of
a transition density at position $1$ and its complex conjugate at
position $2$, the empty state contributes $\psi_m(1)\psi_m^*(2)$
and the occupied state $\psi_n(2)\psi_n^*(1)$.

In real space we can also sum over the two wave vectors independently,
since the momentum constraint in Eq. {eq}`rpa-momentum` arises only
when we Fourier transform back to $\mathbf q$. The separate sums
over empty and occupied states give the positive- and negative-time
branches of the noninteracting Green's function $G^0$. With the
sign convention of Eq. (4) in {cite:t}`ZhangMY26`, its NAO expansion
coefficients for one spin channel are

$$
\begin{aligned}
G^0_{ab}(\mathbf R,\tau)
 &=\frac{1}{N_k}\sum_{n\mathbf k} e^{-i\mathbf k\cdot\mathbf R}
 c^{a}_{n}(\mathbf k)c^{b*}_{n}(\mathbf k)\,g_{n\mathbf k}(\tau),\\
g_{n\mathbf k}(\tau)
 &=e^{-(\epsilon_{n\mathbf k}-E_F)\tau}
 \begin{cases}
 -(1-f_{n\mathbf k}), & \tau>0,\\
 f_{n\mathbf k}, & \tau<0.
 \end{cases}
\end{aligned}
$$

Here $a$ is in the reference cell and $b$ in cell $\mathbf R$.
As $\tau$ approaches zero from below, $g_{n\mathbf k}(\tau)$ tends
to $f_{n\mathbf k}$, so $G^0_{ab}(\mathbf R,0^-)$ is the density
matrix $D_{ab}(\mathbf R)$ for that spin channel.

### Independent-particle response

For $\tau>0$, $G^0(\tau)$ describes an electron in an empty state
and $G^0(-\tau)$ a hole in an occupied state. Their product includes
all occupied–empty pairs. The spatial arguments of the two Green's
functions appear in opposite order, just as in the orbital factors
of the transition densities. For collinear spins, the response is

$$
\chi_0(1,2;\tau)=
\sum_\sigma G^0_\sigma(1,2;\tau)\,G^0_\sigma(2,1;-\tau).
$$

The minus sign in the empty-state branch accounts for the sign in
Eq. {eq}`rpa-pair`. The spin sum gives a factor of two for a
spin-degenerate reference and becomes a trace over spin components
for spinors. At each position, the two Green's functions supply one
NAO each. Expanding the resulting orbital products with the RI
coefficients gives

$$
\chi_{0,\mu\nu}(\tau)\simeq
\sum_{\sigma}\sum_{abcd}
C^\mu_{ab}G^0_{ac,\sigma}(\tau)\,
G^0_{db,\sigma}(-\tau) C^\nu_{cd}.
$$

Here the orbital and auxiliary indices include cell indices.
In exact exchange, the Coulomb interaction connects the two
auxiliary functions, leaving two orbital indices free. In the
response, the two Green's functions contract all four orbital
indices, leaving the auxiliary indices $\mu$ and $\nu$ free.

```{figure} ../assets/theory_contractions.png
:name: exchange-and-response
:alt: Exchange leaves the two orbital indices open, whereas the response leaves the two auxiliary indices open.
:width: 100%

Contractions for exchange and the independent-particle response.
Each vertex represents an RI coefficient. The indices on the internal
lines are summed, and those on the open ends label the resulting matrix.
```

By translational symmetry we can place the first auxiliary function
in the reference cell and the second in cell $\mathbf R$. Reversing
$\tau$ in the product of Green's functions interchanges positions
$1$ and $2$ in $\chi_0$. For a time-reversal invariant reference,
the charge response is symmetric under this interchange, so
$\chi_0$ is even in $\tau$. The lattice and time Fourier transforms
then reduce to

$$
\chi_0(\mathbf q,i\omega)=
2\sum_{\mathbf R} e^{i\mathbf q\cdot\mathbf R}
\int_0^\infty d\tau\,\cos(\omega\tau)\,\chi_0(\mathbf R,\tau).
$$

The factor of two comes from the two time branches and is independent
of the spin multiplicity. The lattice sum selects the transitions
with momentum transfer $\mathbf q$, and the cosine transform recovers
the frequency factor in Eq. {eq}`rpa-pair` for each of them. We thus
obtain the response in Eq. {eq}`rpa-band-sum` without summing over
all occupied–empty pairs at each frequency.

In practice, the time grid must resolve the decay times $1/\Delta$
of the contributing transitions. On a minimax grid, the quadrature
nodes and weights are optimized for the corresponding range of
transition energies {cite:p}`KaltakM14`. The transformed response
$\chi_0(\mathbf q,i\omega)$ then enters the RPA correlation energy
in Eq. {eq}`rpa-energy`.
