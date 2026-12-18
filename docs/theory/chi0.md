# Independent-particle density response

The independent-particle density response $\chi_0$ describes
the linear response of a noninteracting electron system to
a weak external perturbation.
It is a central quantity in the calculation of the
[RPA correlation energy](rpa.md) and the
[screened Coulomb interaction](screened_interaction.md).

Given the Kohn–Sham (KS) orbitals and their energies, we can
construct $\chi_0$ either by explicitly summing over band
transitions in reciprocal space or by using the space-time
method. The two approaches are mathematically equivalent
but differ in their computational scaling.

We consider a time-reversal-invariant periodic system with
collinear spins at zero temperature and assume a gapped
KS reference.

## Conventional reciprocal-space approach

In the conventional approach, we express the density response
as a sum over transitions between Bloch states.
The transition densities, formed from products of two KS
orbitals, are independent of frequency, so only the energy
denominators change from one frequency to the next.

To evaluate Eq. {eq}`rpa-energy`, we need $\chi_0(\mathbf q,i\omega)$
in the same auxiliary basis as the Coulomb matrix $V(\mathbf q)$.
In the conventional approach, we sum over transitions between
Bloch states. The transition densities, formed from products of
two KS orbitals, are independent of frequency, so only the energy
denominators change from one frequency to the next.

### Adler–Wiser expression

In the collinear-spin formalism considered here, a scalar perturbation
couples only states in the same spin channel. Let $p=(n,\mathbf k,\sigma)$
and $p'=(m,\mathbf k',\sigma)$ label two such KS states.
The unperturbed one-particle density operator $\hat\gamma_0$
is diagonal in this basis, with occupations $f_p$ equal to zero
or one per spin state.

To obtain $\chi_0$, we perturb the KS Hamiltonian without updating
the self-consistent potential. We substitute
$\hat\gamma=\hat\gamma_0+\delta\hat\gamma$ into the equation of motion
$i\partial_t\hat\gamma=[\hat h_{\rm KS}+\delta v_{\rm ext},\hat\gamma]$
and keep terms to first order in $\delta v_{\rm ext}$.
For a perturbation proportional to $e^{-izt}$, with complex frequency
$z$ in the upper half-plane, the matrix element $\delta\gamma_{p'p}$
satisfies
$$
\begin{aligned}
z\,\delta\gamma_{p'p}
&=\langle p'|[\hat h_{\rm KS},\delta\hat\gamma]
 +[\delta v_{\rm ext},\hat\gamma_0]|p\rangle\\
&=(\epsilon_{p'}-\epsilon_p)\delta\gamma_{p'p}
 +(f_p-f_{p'})\langle p'|\delta v_{\rm ext}|p\rangle.
\end{aligned}
$$
The change in density is the diagonal of $\delta\hat\gamma$ in
real space, summed over spin. We use a multiplicity $g_\sigma=1$
for each explicit spin channel or $g_\sigma=2$ for a single channel
representing two degenerate spin states. Thus
$$
\delta n(\mathbf r,z)=
\sum_{\sigma}g_\sigma\sum_{n\mathbf k,m\mathbf k'}
\psi_p^*(\mathbf r)\psi_{p'}(\mathbf r)\,\delta\gamma_{p'p}(z).
$$
We define the transition density
$\rho_{pp'}(\mathbf r)=\psi_p^*(\mathbf r)\psi_{p'}(\mathbf r)$.
Its complex conjugate enters the matrix element of the perturbation,
$$
\begin{aligned}
\langle p'|\delta v_{\rm ext}|p\rangle
&=\int d\mathbf r'\,\psi_{p'}^*(\mathbf r')
\delta v_{\rm ext}(\mathbf r',z)\psi_p(\mathbf r')\\
&=\int d\mathbf r'\,\rho_{pp'}^*(\mathbf r')\delta v_{\rm ext}(\mathbf r',z).
\end{aligned}
$$
Substituting the solution for $\delta\gamma_{p'p}$ into $\delta n$
and collecting the coefficient of $\delta v_{\rm ext}(\mathbf r',z)$
at $z=i\omega$ gives the Adler–Wiser expression {cite:p}`RenX21`,
$$
\chi_0(\mathbf r,\mathbf r';i\omega)
=\sum_\sigma g_\sigma\sum_{n\mathbf k,m\mathbf k'}
\frac{f_p-f_{p'}}{\epsilon_p-\epsilon_{p'}+i\omega}
\,\rho_{pp'}(\mathbf r)\rho_{pp'}^*(\mathbf r').
$$ (rpa-adler-wiser)
Here the Bloch states are normalized in the Born–von Karman supercell.
We omit equally occupied pairs, whose occupation difference vanishes.
The KS gap ensures that the remaining denominators are finite even
at $\omega=0$.

### Transition density

To expand the transition density $\rho_{pp'}$ in ABFs, we first
recall the [cell phase convention](nao.md#bloch-sums-and-band-coefficients)
for the expansion of a Bloch state in numerical atomic orbitals (NAOs),
$$
\psi_{n\mathbf k\sigma}(\mathbf r)
=\frac{1}{\sqrt{N_k}}\sum_{a\mathbf R}
c^a_{n\sigma}(\mathbf k)\,e^{i\mathbf k\cdot\mathbf R}
\varphi_{a\mathbf R}(\mathbf r).
$$ (rpa-bloch)
We use real NAOs and ABFs throughout. The Bloch coefficients and
the transition densities are generally complex.

We work on the full, unshifted uniform $\mathbf k$ mesh of the
Born–von Karman supercell. For every mesh point $\mathbf k$ and
supercell translation $\mathbf L$,
$$
e^{i\mathbf k\cdot\mathbf L}=1.
$$
The mesh is closed under time reversal and under addition of any
allowed momentum transfer $\mathbf q$, modulo reciprocal lattice
vectors.

For $\mathbf k'=\mathbf k+\mathbf q$, the product of the two Bloch
phases under a lattice translation $\mathbf T$ is
$e^{-i\mathbf k\cdot\mathbf T}e^{i(\mathbf k+\mathbf q)\cdot\mathbf T}
=e^{i\mathbf q\cdot\mathbf T}$. Since the
[resolution-of-identity (RI) expansion](ri.md#basic-idea) respects
lattice translations, the expansion coefficients carry the same
phase. Factoring out $1/N_k$ from the normalization of the two
states, we define $D^\mu_{\sigma nm}$ by
$$
\psi^*_{n\mathbf k\sigma}(\mathbf r)
\psi_{m,\mathbf k+\mathbf q,\sigma}(\mathbf r)
\simeq \frac{1}{N_k}\sum_{\mu\mathbf T}
e^{i\mathbf q\cdot\mathbf T}D^\mu_{\sigma nm}(\mathbf k,\mathbf q)
P_{\mu\mathbf T}(\mathbf r).
$$ (rpa-transition-density)

We determine $D^\mu_{\sigma nm}$ by comparing the coefficients of
$P_{\mu\mathbf 0}$. Inserting Eq. {eq}`rpa-bloch` for both states
and applying the RI expansion to each orbital product gives
$$
\begin{aligned}
D^\mu_{\sigma nm}(\mathbf k,\mathbf q)
={}&\sum_{ab} c^{a*}_{n\sigma}(\mathbf k)c^b_{m\sigma}(\mathbf k+\mathbf q)\\
&\quad{}\times\sum_{\mathbf R_1\mathbf R_2}
e^{-i\mathbf k\cdot\mathbf R_1}
e^{i(\mathbf k+\mathbf q)\cdot\mathbf R_2}
C^{\mu\mathbf 0}_{a\mathbf R_1,b\mathbf R_2}.
\end{aligned}
$$
In [localized RI (RI-LVL)](ri.md#local-approximation-to-ri-v),
we use the two-center expansion of Eq. {eq}`exx-ri-lvl-expansion`.
For an ABF $\mu$ on atom $I$ in the reference cell, the two terms
correspond to taking the orbital on that center from the initial
or the final Bloch state. In the first term we set $\mathbf R_1=\mathbf 0$
and write $\mathbf R=\mathbf R_2$. In the second we set
$\mathbf R_2=\mathbf 0$, write $\mathbf R=\mathbf R_1$, and interchange
$a$ and $b$. By the symmetry of real orbital products, both terms
then involve the same coefficient $C^\mu_{ab}(\mathbf R)$,
$$
\begin{aligned}
D^\mu_{\sigma nm}(\mathbf k,\mathbf q)
=\sum_{a\in I}\sum_{b\mathbf R} C^\mu_{ab}(\mathbf R)
&\Big[
 c^{a*}_{n\sigma}(\mathbf k)c^b_{m\sigma}(\mathbf k+\mathbf q)
 e^{i(\mathbf k+\mathbf q)\cdot\mathbf R}\\
&\quad{}+
 c^{b*}_{n\sigma}(\mathbf k)c^a_{m\sigma}(\mathbf k+\mathbf q)
 e^{-i\mathbf k\cdot\mathbf R}
\Big].
\end{aligned}
$$ (rpa-transition-density-lvl)
The lattice sum over the RI coefficients in each term depends on
a single wave vector. We can therefore compute
$$
\mathcal C^\mu_{ab}(\mathbf k)
=\sum_{\mathbf R}e^{i\mathbf k\cdot\mathbf R}C^\mu_{ab}(\mathbf R)
$$
once for each $\mathbf k$ and reuse it for all band pairs.
Since $e^{i\mathbf k\cdot\mathbf L}=1$, we can sum over all supplied
translations or, equivalently, over the $N_k$ cells using the
[RI coefficients folded into the supercell](#independent-particle-response-in-ri-lvl).

The first term in Eq. {eq}`rpa-transition-density-lvl` uses
$\mathcal C^\mu_{ab}(\mathbf k+\mathbf q)$ and the second uses
$\mathcal C^\mu_{ab}(-\mathbf k)=[\mathcal C^\mu_{ab}(\mathbf k)]^*$,
since $C^\mu_{ab}(\mathbf R)$ is real.

### Sum over band transitions

For fixed $\sigma,n,m,\mathbf k,\mathbf q$, the coefficients
$D^\mu_{\sigma nm}(\mathbf k,\mathbf q)$ form a vector $D$ in the
auxiliary basis. In the product of a transition density and its
complex conjugate in Eq. {eq}`rpa-adler-wiser`, we factor out the
normalization and lattice phases of Eq. {eq}`rpa-transition-density`.
The remaining coefficients form the outer product
$$
[DD^\dagger]_{\mu\nu}
=D^\mu_{\sigma nm}(\mathbf k,\mathbf q)
 D^{\nu*}_{\sigma nm}(\mathbf k,\mathbf q).
$$

To see which transitions enter a given $\mathbf q$ block, we apply
Eq. {eq}`rpa-transition-density` to two arbitrary mesh points
$\mathbf k$ and $\mathbf k'$ with momentum transfer $\mathbf k'-\mathbf k$.
With the first ABF in the reference cell, the conjugate coefficient
of the second ABF in cell $\mathbf R$ carries the phase
$e^{-i(\mathbf k'-\mathbf k)\cdot\mathbf R}$.
The lattice Fourier transform in Eq. {eq}`rpa-lattice-fourier`
therefore gives
$$
\sum_{\mathbf R} e^{i\mathbf q\cdot\mathbf R}
 e^{-i(\mathbf k'-\mathbf k)\cdot\mathbf R}
=\sum_{\mathbf R}e^{i(\mathbf q+\mathbf k-\mathbf k')\cdot\mathbf R}
=N_k\,\delta_{\mathbf k',\mathbf k+\mathbf q}.
$$ (rpa-momentum)
The factor $N_k$ cancels one of the two factors of $1/N_k$ from
the transition densities. We include the remaining factor and the
spin multiplicity in the occupation weight
$$
w_{\sigma n\mathbf k}=\frac{g_\sigma}{N_k}f_{n\mathbf k\sigma}.
$$
We eliminate the sum over $\mathbf k'$ in Eq. {eq}`rpa-adler-wiser`
and retain only pairs with different occupations. Within the RI
approximation, the response is then
$$
\chi_{0,\mu\nu}(\mathbf q,i\omega)=
\sum_{\sigma\mathbf k nm}
\frac{w_{\sigma n\mathbf k}-w_{\sigma m,\mathbf k+\mathbf q}}
{\epsilon_{n\mathbf k\sigma}-\epsilon_{m,\mathbf k+\mathbf q,\sigma}+i\omega}
D^\mu_{\sigma nm}(\mathbf k,\mathbf q)
D^{\nu*}_{\sigma nm}(\mathbf k,\mathbf q).
$$ (rpa-band-sum)

### Pairing transitions at fixed momentum transfer

Consider a transition from an occupied state $p$ to an empty state
$p'$ with $\mathbf k'=\mathbf k+\mathbf q$ and energy
$\Delta=\epsilon_{p'}-\epsilon_p>0$.
Let $\bar p$ and $\bar p'$ denote the time-reversed partners of
these states. Time reversal maps both states to the opposite spin
channel, which is included in the spin sum. When we represent the
two degenerate spin states by a single channel, $g_\sigma=2$
accounts for both spins. The reverse transition between the partners,
$\bar p'\to\bar p$, has the same momentum transfer,
$-\mathbf k-(-\mathbf k-\mathbf q)=\mathbf q$.

Time reversal preserves the energies and occupations. Choosing
the partners consistently, the spatial orbitals obey
$\psi_{\bar p}=e^{i\theta_p}\psi_p^*$, so
$$
\rho_{\bar p'\bar p}(\mathbf r)
=e^{i(\theta_p-\theta_{p'})}\rho_{pp'}(\mathbf r).
$$
The phase cancels in $DD^\dagger$. Within degenerate subspaces,
unitary rotations leave the sum of the outer products unchanged,
so we can pair the contributions of the complete subspaces.

Both the occupation difference and the energy difference change
sign. Factoring out the common weight $g_\sigma/N_k$, the two
frequency factors combine to give
$$
\frac{1}{i\omega-\Delta}-\frac{1}{i\omega+\Delta}
=-\frac{2\Delta}{\Delta^2+\omega^2}.
$$ (rpa-pair)
We can therefore restrict the sum in Eq. {eq}`rpa-band-sum` to
occupied initial states and empty final states,
$$
\chi_{0,\mu\nu}(\mathbf q,i\omega)
=-\frac{1}{N_k}\sum_{\sigma\mathbf k}g_\sigma
\sum_{n\in{\rm occ}}\sum_{m\in{\rm unocc}}
\frac{2\Delta}{\Delta^2+\omega^2}
D^\mu_{\sigma nm}(\mathbf k,\mathbf q)
D^{\nu*}_{\sigma nm}(\mathbf k,\mathbf q).
$$ (rpa-band-sum-paired)
Here $\Delta=\epsilon_{m,\mathbf k+\mathbf q,\sigma}-\epsilon_{n\mathbf k\sigma}$
depends on the transition under consideration.

Each outer product is Hermitian and positive semidefinite because
$z^\dagger DD^\dagger z=|D^\dagger z|^2\geq 0$ for any vector $z$.
All prefactors of the outer products in Eq. {eq}`rpa-band-sum-paired`
are negative, so $\chi_0$ is Hermitian and negative semidefinite.
We used this property to determine the
[sign of the RPA correlation energy](rpa.md#integration-over-the-coupling-strength).

### Computational cost

Once the transition densities have been constructed, each
occupied–empty pair contributes an $N_{\rm aux}\times N_{\rm aux}$
matrix at each of the $N_\omega$ frequencies. On the full meshes,
summing over $N_s$ spin channels, $N_k$ initial wave vectors, and
$N_q$ momentum transfers costs
$\mathcal O(N_q N_k N_s N_{\rm occ} N_{\rm unocc} N_{\rm aux}^2 N_\omega)$.
We keep the sampling and basis size per atom fixed and retain all
states in the NAO basis. Then $N_{\rm occ}$, $N_{\rm unocc}$, and
$N_{\rm aux}$ all grow linearly with the number of atoms $N$ per
unit cell. Accumulating the response therefore costs
$\mathcal O(N^4)$.

## Space-time method

In Eq. {eq}`rpa-band-sum-paired`, the energy denominator couples the
occupied- and empty-state sums, and momentum conservation couples
the two wave vectors. In the space-time method
{cite:p}`RojasHN95,ShiR24,ShiR25`, we separate the energy dependence
by transforming to imaginary time. Working in real space then allows
us to sum over the two wave vectors independently.

### Separation of the occupied- and empty-state sums

For $\Delta>0$, integrating $e^{-(\Delta-i\omega)\tau}$ over
$\tau>0$ and taking the real part gives
$$
\int_0^\infty d\tau\,e^{-\Delta\tau}\cos(\omega\tau)
=\operatorname{Re}\frac{1}{\Delta-i\omega}
=\frac{\Delta}{\Delta^2+\omega^2}.
$$ (rpa-cosine-transform)
Thus the frequency factor in Eq. {eq}`rpa-pair` is $-2$ times the
cosine transform of a decaying exponential.
Choosing the Fermi energy $E_F$ in the gap and writing
$e_p=\epsilon_p-E_F$, we can factor the exponential as
$$
e^{-\Delta\tau}=e^{-e_{p'}\tau}\,e^{e_p\tau},
\qquad \tau>0.
$$
Each factor depends on a single state and decays with $\tau$.
The choice of $E_F$ within the gap does not affect their product.

The orbital factors separate in the same way.
Writing $1\equiv\mathbf r$ and $2\equiv\mathbf r'$ for the two spatial
positions, we have
$$
\begin{aligned}
\rho_{pp'}(1)\rho_{pp'}^*(2)
&=[\psi_p^*(1)\psi_{p'}(1)][\psi_p^*(2)\psi_{p'}(2)]^*\\
&=[\psi_{p'}(1)\psi_{p'}^*(2)][\psi_p(2)\psi_p^*(1)].
\end{aligned}
$$
In real space, the wave vectors $\mathbf k$ and $\mathbf k'$ in
Eq. {eq}`rpa-adler-wiser` are independent. The constraint in
Eq. {eq}`rpa-momentum` arises only when we transform to $\mathbf q$.
We can already pair the transitions in real space because
$\rho_{\bar p'\bar p}$ and $\rho_{pp'}$ differ only by an overall
phase, which cancels in the product at $1$ and $2$.

We define the imaginary-time response by
$$
\chi_0(1,2;i\omega)=\int_{-\infty}^\infty d\tau\,e^{i\omega\tau}
\chi_0(1,2;\tau).
$$
For a paired transition of energy $\Delta$, Eq. {eq}`rpa-cosine-transform`
gives
$$
\begin{aligned}
-\frac{2\Delta}{\Delta^2+\omega^2}
&=-2\int_0^\infty d\tau\,\cos(\omega\tau)e^{-\Delta\tau}\\
&=-\int_{-\infty}^\infty d\tau\,e^{i\omega\tau}e^{-\Delta|\tau|}.
\end{aligned}
$$
Thus the pair contributes $-e^{-\Delta|\tau|}\rho_{pp'}(1)\rho_{pp'}^*(2)$
per spin state in imaginary time. For $\tau>0$, separating the
energy and orbital factors gives
$$
\begin{aligned}
\chi_0(1,2;\tau)
={}&-\sum_\sigma g_\sigma
\left[\sum_{\mathbf k'}\sum_{m\in{\rm unocc}}
\psi_{m\mathbf k'\sigma}(1)\psi^*_{m\mathbf k'\sigma}(2)
e^{-e_{m\mathbf k'\sigma}\tau}\right]\\
&\quad{}\times
\left[\sum_{\mathbf k}\sum_{n\in{\rm occ}}
\psi_{n\mathbf k\sigma}(2)\psi^*_{n\mathbf k\sigma}(1)
e^{e_{n\mathbf k\sigma}\tau}\right],
\qquad \tau>0.
\end{aligned}
$$ (rpa-chi0-factorized)

### Imaginary-time Green's function

We define the noninteracting Green's function by
$$
G^0_\sigma(1,2;\tau)
=-\langle T_\tau\hat\psi_\sigma(1,\tau)
\hat\psi_\sigma^\dagger(2,0)\rangle_0,
$$
where $T_\tau$ orders the field operators in imaginary time.
Imaginary-time evolution is generated by $\hat H_{\rm KS}-E_F\hat N$,
where $\hat H_{\rm KS}$ is the second-quantized KS Hamiltonian and
$\hat N$ is the particle-number operator. The one-electron energies
entering $G^0$ are therefore
$e_{n\mathbf k\sigma}=\epsilon_{n\mathbf k\sigma}-E_F$.

For $\tau>0$, creating an electron at $2$ requires an empty state.
For $\tau<0$, time ordering interchanges the two fermion operators,
giving an extra minus sign, and the annihilation operator at $1$
acts on an occupied state. We denote the spectral factor of each
state by $g_{n\mathbf k\sigma}(\tau)$. Using the convention in
Eq. (4) of {cite:t}`ZhangMY26`, we have
$$
\begin{aligned}
G^0_\sigma(1,2;\tau)
&=\sum_{n\mathbf k}
\psi_{n\mathbf k\sigma}(1)\psi^*_{n\mathbf k\sigma}(2)
g_{n\mathbf k\sigma}(\tau),\\
g_{n\mathbf k\sigma}(\tau)
&=e^{-e_{n\mathbf k\sigma}\tau}
\begin{cases}
-(1-f_{n\mathbf k\sigma}),&\tau>0,\\
f_{n\mathbf k\sigma},&\tau<0.
\end{cases}
\end{aligned}
$$
In Eq. {eq}`rpa-chi0-factorized`, the first bracket together with
the minus sign gives $G^0_\sigma(1,2;\tau)$, and the second bracket
gives $G^0_\sigma(2,1;-\tau)$. At negative times, the first Green's
function contains the occupied-state sum and the second the
empty-state sum. This interchanges the two positions in the
positive-time expression. By [reciprocity](#fourier-transforms-of-the-response),
the charge response is unchanged. Thus, for $\tau\ne 0$,
$$
\chi_0(1,2;\tau)=
\sum_\sigma g_\sigma G^0_\sigma(1,2;\tau)\,G^0_\sigma(2,1;-\tau).
$$ (rpa-chi0-gg)
The reversed spatial arguments of the second Green's function
determine the order of the orbital indices in the response.

### NAO expansion of the Green's function

We now expand the Green's function in the NAO basis. By translational
invariance, its expansion coefficients depend only on the difference
between the two cell translations,
$$
G^0_\sigma(\mathbf r,\mathbf r';\tau)
=\sum_{ab}\sum_{\mathbf R_1\mathbf R_2}
\varphi_{a\mathbf R_1}(\mathbf r)
G^0_{ab,\sigma}(\mathbf R_2-\mathbf R_1,\tau)
\varphi^*_{b\mathbf R_2}(\mathbf r').
$$ (rpa-green-nao)
Substituting Eq. {eq}`rpa-bloch` for the two Bloch states, we first
sum over bands at fixed $\mathbf k$,
$$
G^0_{ab,\sigma}(\mathbf k,\tau)
=\sum_n c^a_{n\sigma}(\mathbf k)c^{b*}_{n\sigma}(\mathbf k)
g_{n\mathbf k\sigma}(\tau).
$$ (rpa-green-k)
Since the second state is conjugated, the product of the Bloch phases
is $e^{i\mathbf k\cdot\mathbf R_1}e^{-i\mathbf k\cdot\mathbf R_2}
=e^{-i\mathbf k\cdot\mathbf R}$ with $\mathbf R=\mathbf R_2-\mathbf R_1$.
The real-space coefficients are therefore
$$
G^0_{ab,\sigma}(\mathbf R,\tau)
=\frac{1}{N_k}\sum_{\mathbf k}e^{-i\mathbf k\cdot\mathbf R}
G^0_{ab,\sigma}(\mathbf k,\tau).
$$ (rpa-green-fourier)
Each Green's function contains its own factor $1/N_k$ from the
lattice transform, whereas the spin multiplicity $g_\sigma$ enters
only once, in Eq. {eq}`rpa-chi0-gg`. We therefore use the occupation
per spin state $f_{n\mathbf k\sigma}$ in $g_{n\mathbf k\sigma}(\tau)$.
The weight $w_{\sigma n\mathbf k}$ in Eq. {eq}`rpa-band-sum` already
includes both $g_\sigma$ and $1/N_k$.

As $\tau\to 0^-$, $g_{n\mathbf k\sigma}(\tau)$ tends to
$f_{n\mathbf k\sigma}$. Taking this limit in Eqs. {eq}`rpa-green-k`
and {eq}`rpa-green-fourier` gives the
[density matrix](exx.md#fock-exchange-operator) used in exact
exchange and its [inverse Fourier transform](exx.md#real-space-formalism).
With the convention adopted here,[^rpa-g-sign]
$$
G^0_{ab,\sigma}(\mathbf R,0^-)=D^{ab}_\sigma(\mathbf R).
$$

### Independent-particle response

To apply RI to Eq. {eq}`rpa-chi0-gg`, we first group the NAOs at
each position. Temporarily including the cell labels in both the
orbital and auxiliary indices, we write Eq. {eq}`rpa-green-nao` for
the two factors as
$$
\begin{aligned}
G^0_\sigma(1,2;\tau)
&=\sum_{ac}\varphi_a(1)G^0_{ac,\sigma}(\tau)\varphi_c^*(2),\\
G^0_\sigma(2,1;-\tau)
&=\sum_{db}\varphi_d(2)G^0_{db,\sigma}(-\tau)\varphi_b^*(1).
\end{aligned}
$$
Multiplying and rearranging gives
$$
\chi_0(1,2;\tau)=\sum_\sigma g_\sigma\sum_{abcd}
G^0_{ac,\sigma}(\tau)G^0_{db,\sigma}(-\tau)
[\varphi_b^*(1)\varphi_a(1)]
[\varphi_c^*(2)\varphi_d(2)].
$$
The bracketed products are $\rho_{ba}(1)$ and $\rho_{cd}(2)$
in the notation of Eq. {eq}`pair-density`. Since the NAOs and ABFs
are real, $\rho_{ba}=\rho_{ab}$, and the Coulomb-metric RI coefficients
can be chosen real. Fitting both products and collecting the
coefficient of $P_\mu(1)P_\nu^*(2)$, we obtain
$$
\chi_{0,\mu\nu}(\tau)\simeq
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
\simeq{}&\sum_\sigma g_\sigma\sum_{abcd}
\sum_{\mathbf R_a\mathbf R_b\mathbf R_c\mathbf R_d}
C^{\mu\mathbf 0}_{a\mathbf R_a,b\mathbf R_b}
C^{\nu\mathbf R}_{c\mathbf R_c,d\mathbf R_d}\\
&\qquad{}\times
G^0_{ac,\sigma}(\mathbf R_c-\mathbf R_a,\tau)
G^0_{db,\sigma}(\mathbf R_b-\mathbf R_d,-\tau).
\end{aligned}
$$ (rpa-chi0-cells)
Each orbital cell index runs over the Born–von Karman supercell.
The displacements are understood modulo the supercell translations.
In particular, $d$ is the first index of the negative-time Green's
function and $b$ the second, giving the displacement
$\mathbf R_b-\mathbf R_d$.

### Independent-particle response in RI-LVL

Let $\mu$ be on atom $I$ in the reference cell and $\nu$ on atom
$J$ in cell $\mathbf R$. We now apply Eq. {eq}`exx-ri-lvl-expansion`
to each orbital pair in Eq. {eq}`rpa-chi0-cells`. Each RI-LVL expansion
contains one contribution from each orbital center. Multiplying
the two expansions therefore gives four terms {cite:p}`ShiR24`.

For the first contribution, take $a\in I$ and $c\in J$. Let
$\mathbf R'$ and $\mathbf R''$ denote the lattice translations of
their partners relative to the respective ABF centers. Then
$$
\mathbf R_a=\mathbf 0,\qquad
\mathbf R_b=\mathbf R',\qquad
\mathbf R_c=\mathbf R,\qquad
\mathbf R_d=\mathbf R+\mathbf R''.
$$
The two displacements in Eq. {eq}`rpa-chi0-cells` become $\mathbf R$
and $\mathbf R'-\mathbf R-\mathbf R''$. For each of the other three
contributions, we relabel the dummy orbital and cell indices so
that $a$ and $c$ always denote the orbitals on the two ABF centers.
Exchanging $a\leftrightarrow b$, $c\leftrightarrow d$, or both
changes the orbital indices and displacement arguments of the
Green's functions. The four terms then share the same two RI
coefficients, giving {cite:p}`ZhangMY26`
$$
\begin{aligned}
\chi_{0,\mu\nu}(\mathbf R,\tau)
\simeq{}&
\sum_\sigma g_\sigma
\sum_{a\in I,c\in J}\sum_{bd}\sum_{\mathbf R'\mathbf R''}
C^\mu_{ab}(\mathbf R')C^\nu_{cd}(\mathbf R'')\\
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
Only two lattice sums remain. Each sum can be restricted to orbital
partners whose spatial supports overlap those of the corresponding
orbitals on $I$ or $J$.

If the RI coefficients include translations outside the supercell,
we can fold equivalent images into the supercell by defining
$$
\overline C^\mu_{ab}(\mathbf R')
=\sum_{\mathbf L}C^\mu_{ab}(\mathbf R'+\mathbf L),
$$
where $\mathbf R'$ lies in the supercell and $\mathbf L$ runs over
supercell translations. On the [unshifted mesh](#transition-density),
$e^{-i\mathbf k\cdot\mathbf L}=1$ for every $\mathbf k$, so
Eq. {eq}`rpa-green-fourier` gives
$G^0_{ab,\sigma}(\mathbf R+\mathbf L,\tau)=G^0_{ab,\sigma}(\mathbf R,\tau)$.
For example, in the first term of Eq. {eq}`rpa-chi0-lvl`,
$$
\begin{aligned}
&\sum_{\mathbf L} C^\mu_{ab}(\mathbf R'+\mathbf L)
G^0_{db,\sigma}(\mathbf R'+\mathbf L-\mathbf R-\mathbf R'',-\tau)\\
&\qquad=\overline C^\mu_{ab}(\mathbf R')
G^0_{db,\sigma}(\mathbf R'-\mathbf R-\mathbf R'',-\tau).
\end{aligned}
$$
The same argument applies to $\mathbf R''$ and to the other three
terms. If the electronic mesh were shifted by $\mathbf k_0$, adding
$\mathbf L$ to a Green's-function displacement would introduce a
phase $e^{-i\mathbf k_0\cdot\mathbf L}$ in Eq. {eq}`rpa-green-fourier`.
The simple image sum would then miss this phase.

LibRI folds the coefficients before the contraction. On the
unshifted mesh, the native LibRPA routine obtains the same sum
by retaining the supplied translations and reducing the
Green's-function displacements modulo the supercell translations
during the contraction.

### Fourier transforms of the response

Reversing $\tau$ in Eq. {eq}`rpa-chi0-gg` interchanges the positions
in the response, $\chi_0(1,2;-\tau)=\chi_0(2,1;\tau)$.
For real ABFs, interchanging the positions exchanges the two
auxiliary indices. Translating the new first ABF back to the
reference cell then gives
$$
\chi_{0,\mu\nu}(\mathbf R,-\tau)
=\chi_{0,\nu\mu}(-\mathbf R,\tau).
$$
Time reversal gives a second relation. For each state $p$ and its
time-reversed partner $\bar p$, the phase cancels in the product
$$
\psi_{\bar p}(1)\psi_{\bar p}^*(2)
=\psi_p^*(1)\psi_p(2)=\psi_p(2)\psi_p^*(1).
$$
Replacing every state in Eq. {eq}`rpa-chi0-factorized` by its
time-reversed partner therefore interchanges positions $1$ and $2$
in each bracket and leaves the sum over states and spins unchanged.
Thus the charge response is reciprocal,
$$
\chi_{0,\nu\mu}(-\mathbf R,\tau)=\chi_{0,\mu\nu}(\mathbf R,\tau).
$$
Together, the two relations imply that the response is even in $\tau$.

At each $\tau$, the lattice transform in Eq. {eq}`rpa-lattice-fourier`
gives
$$
\chi_{0,\mu\nu}(\mathbf q,\tau)
=\sum_{\mathbf R}e^{i\mathbf q\cdot\mathbf R}
\chi_{0,\mu\nu}(\mathbf R,\tau).
$$
Since this matrix is even in $\tau$, its time Fourier transform
reduces to a cosine transform,
$$
\begin{aligned}
\chi_{0,\mu\nu}(\mathbf q,i\omega)
&=\int_{-\infty}^\infty d\tau\,e^{i\omega\tau}
\chi_{0,\mu\nu}(\mathbf q,\tau)\\
&=2\int_0^\infty d\tau\,\cos(\omega\tau)
\chi_{0,\mu\nu}(\mathbf q,\tau).
\end{aligned}
$$ (rpa-chi0-fourier)
The factor of two comes from the two time branches and is independent
of the spin multiplicity. We can also transform in time first,
since the lattice sum and the time integral commute.

We can now check the equivalence of the two methods. Once the RI
coefficients of the orbital products are fixed, we can perform
the RI contraction and the band sums in either order. Inserting
the band expansions of the two Green's functions, we recover the same
two fitted transition densities as in Eq. {eq}`rpa-transition-density`.
For each occupied–empty pair, Eqs. {eq}`rpa-momentum` and
{eq}`rpa-cosine-transform` give
$$
\begin{aligned}
\frac{1}{N_k^2}\sum_{\mathbf R}
e^{i(\mathbf q+\mathbf k-\mathbf k')\cdot\mathbf R}
&=\frac{1}{N_k}\delta_{\mathbf k',\mathbf k+\mathbf q},\\
-2\int_0^\infty d\tau\,e^{-\Delta\tau}\cos(\omega\tau)
&=-\frac{2\Delta}{\Delta^2+\omega^2}.
\end{aligned}
$$
With the same RI approximation and exact Fourier transforms, the two
methods therefore give the same response, Eq. {eq}`rpa-band-sum-paired`.
The space-time method avoids summing explicitly over occupied–empty
pairs at each frequency. In practice, discretizing the time integral
introduces an additional approximation.

### Minimax grids

Let $\Delta_{\min}$ and $\Delta_{\max}$ denote the smallest and
largest occupied–empty transition energies included in the
calculation. The time grid must resolve decays with characteristic
times ranging from $1/\Delta_{\max}$ to $1/\Delta_{\min}$.
The minimax time and frequency grids are constructed for this
range of transition energies {cite:p}`KaltakM14`.

With the positive time points $\tau_l$ fixed, we choose the
coefficients $\gamma_{jl}$ for each target frequency $\omega_j$
so that the discrete cosine sum approximates the Fourier transform
of the even function $e^{-\Delta|\tau|}$ over the chosen range of
transition energies {cite:p}`LiuP16,ZhangMY26`,
$$
\sum_l\gamma_{jl}\cos(\omega_j\tau_l)e^{-\Delta\tau_l}
\simeq\frac{2\Delta}{\Delta^2+\omega_j^2}.
$$
Defining the transformation matrix by
$$
T_{jl}=\gamma_{jl}\cos(\omega_j\tau_l),
$$
we obtain the discrete form of Eq. {eq}`rpa-chi0-fourier`,
$$
\chi_{0,\mu\nu}(\mathbf q,i\omega_j)
\simeq\sum_l T_{jl}\chi_{0,\mu\nu}(\mathbf q,\tau_l).
$$ (rpa-chi0-discrete)
With this definition, $T_{jl}$ includes both the cosine and the
contributions from the two time branches. LibRPA obtains this
matrix from GreenX and uses it directly in Eq. {eq}`rpa-chi0-discrete`.
For the collinear-spin representations considered here, LibRPA
uses $g_\sigma=2/N_s$ in Eq. {eq}`rpa-chi0-gg`, where $N_s$ is the
number of explicitly represented spin channels. This factor is
independent of the two time branches.

### Computational cost of the space-time method

For a fixed basis size per atom, Eq. {eq}`rpa-green-k` involves
a sum over $\mathcal O(N)$ bands for each of $\mathcal O(N^2)$
orbital pairs. At fixed numbers of $\mathbf k$ points and
imaginary-time points, constructing the Green's functions thus
costs $\mathcal O(N^3)$.

At fixed atomic density, NAO cutoff radii, and basis size per atom,
each center has a bounded number of orbital partners with overlapping
spatial supports. The cost of Eq. {eq}`rpa-chi0-lvl` for a given pair
of auxiliary centers is then independent of $N$. Summing over all
pairs costs $\mathcal O(N^2)$ even without exploiting the spatial
decay of the Green's functions {cite:p}`ShiR24`.

Keeping the meshes and the numbers of time and frequency points
fixed, the Fourier transforms also scale as $\mathcal O(N^2)$.
The dense matrix factorizations in Eq. {eq}`rpa-energy-discrete`
still scale as $\mathcal O(N^3)$. Under these assumptions, the
overall cost of the space-time method scales as $\mathcal O(N^3)$,
compared with $\mathcal O(N^4)$ for the conventional method.

[^rpa-g-sign]: LibRPA's `MeanField::get_gf_cplx_imagtimes_Rs` returns
    the negative of the Green's function defined here for both time
    branches. Its limit as $\tau\to 0^-$ is therefore $-D^{ab}_\sigma(\mathbf R)$.
    The two minus signs cancel in Eq. {eq}`rpa-chi0-gg`.
