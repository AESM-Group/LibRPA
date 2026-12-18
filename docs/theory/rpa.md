# ACFDT-RPA correlation energy

By construction, the exact Kohn–Sham (KS) system reproduces the
ground-state density of the interacting system. The two systems
generally differ, however, in how density fluctuations at two
points are correlated. The adiabatic-connection fluctuation–dissipation
theory (ACFDT) relates these fluctuations to the density response
and provides an exact expression for the correlation energy {cite:p}`RenX12JMS`.
Within this framework, the random-phase approximation (RPA)
allows us to evaluate the correlation energy using only the
density response of the KS system and the Coulomb interaction.

## Adiabatic-connection fluctuation–dissipation theory

The adiabatic connection expresses the correlation energy as an
integral over the strength of the electron–electron interaction, and
the fluctuation–dissipation theorem allows us to express
the integrand in terms of the density response.
For simplicity, here we consider a time-reversal-invariant system
with collinear spins at zero temperature and assume a gapped KS reference.

### Adiabatic connection

The **adiabatic connection** is a continuous path from the
noninteracting KS system to the fully interacting system along
which the ground-state density $n$ remains fixed {cite:p}`GunnarssonO76`.
We construct this path using a family of Hamiltonians
$$
\hat H_\lambda
=\hat T+\hat V_{\rm ext}
+\lambda\hat V_{\rm ee}+\hat U_\lambda,
\qquad 0\leq\lambda\leq 1,
$$
where $\hat T$ is the kinetic energy operator, $\hat V_{\rm ext}$
is the physical external potential, and $\hat V_{\rm ee}$ is
the electron–electron interaction.
The additional local potential $\hat U_\lambda$ is adjusted
at each coupling strength $\lambda$ to preserve the ground-state
density. At $\lambda=0$, it is the sum of the exact Hartree and
exchange-correlation potentials, whereas at $\lambda=1$ it vanishes.

Let $E_\lambda$ denote the ground-state energy of $\hat H_\lambda$
and $\langle\cdot\rangle_\lambda$ the expectation value in its
ground state. By the Hellmann–Feynman theorem,
$$
\frac{dE_\lambda}{d\lambda}
=\left\langle\frac{\partial\hat H_\lambda}{\partial\lambda}
\right\rangle_\lambda
=\langle\hat V_{\rm ee}\rangle_\lambda
+\int d\mathbf r\,n(\mathbf r)
\frac{\partial u_\lambda(\mathbf r)}{\partial\lambda},
$$
where $u_\lambda(\mathbf r)$ is the local potential associated with $\hat U_\lambda$.
The sum of the kinetic and interaction energies is denoted by
$$
F_\lambda
:=\langle\hat T+\lambda\hat V_{\rm ee}\rangle_\lambda
=E_\lambda-\int d\mathbf r\,n(\mathbf r)
[v_{\rm ext}(\mathbf r)+u_\lambda(\mathbf r)].
$$
At the two endpoints, the KS energy decomposition gives
$$
\begin{aligned}
F_0 =& T_s, \\
F_1 =& T_s+E_{\rm H}+E_{\rm x}+E_{\rm c},
\end{aligned}
$$
where $T_s$ is the KS kinetic energy and $E_{\rm H}$,
$E_{\rm x}$, and $E_{\rm c}$ are the Hartree, exchange,
and correlation energies, respectively.
Since the density remains fixed along the adiabatic connection,
differentiating $F_\lambda$ with respect to $\lambda$ gives
$$
\frac{dF_\lambda}{d\lambda}
=\frac{dE_\lambda}{d\lambda}
-\int d\mathbf r\,n(\mathbf r)
\frac{\partial u_\lambda(\mathbf r)}{\partial\lambda}
=\langle\hat V_{\rm ee}\rangle_\lambda.
$$
For the KS Slater determinant, the expectation value of the
electron–electron interaction is
$\langle\hat V_{\rm ee}\rangle_0=E_{\rm H}+E_{\rm x}$.
Integrating over $\lambda$, we therefore obtain
$$
\begin{aligned}
E_{\rm c}
&=F_1-F_0-\langle\hat V_{\rm ee}\rangle_0\\
&=\int_0^1 d\lambda\,
\big(\langle\hat V_{\rm ee}\rangle_\lambda
    -\langle\hat V_{\rm ee}\rangle_0\big).
\end{aligned}
$$ (rpa-adiabatic-connection)

### Density fluctuations and linear response

To evaluate the difference in Eq. {eq}`rpa-adiabatic-connection`,
we decompose the density operator into its ground-state expectation value
and a fluctuation,
$$
\hat n(\mathbf r) = n(\mathbf r)+ \delta\hat n(\mathbf r), \qquad
\langle\delta\hat n(\mathbf r)\rangle_\lambda=0.
$$
In terms of the electron positions $\mathbf r_i$, the density
operator is
$$
\hat n(\mathbf r)=\sum_i\delta(\mathbf r-\mathbf r_i).
$$
Separating the terms with $i=j$ from those with $i\ne j$,
we obtain
$$
\begin{aligned}
\hat n(\mathbf r)\hat n(\mathbf r')
&=\sum_{ij}\delta(\mathbf r-\mathbf r_i)
             \delta(\mathbf r'-\mathbf r_j)\\
&=\sum_{i\ne j}\delta(\mathbf r-\mathbf r_i)
                \delta(\mathbf r'-\mathbf r_j)
 +\hat n(\mathbf r)\delta(\mathbf r-\mathbf r').
\end{aligned}
$$
Only the first term contributes to the electron–electron
interaction, and each pair occurs twice.
With the Coulomb interaction $v(\mathbf r,\mathbf r')=1/|\mathbf r-\mathbf r'|$,
we have
$$
\begin{aligned}
\langle\hat V_{\rm ee}\rangle_\lambda
&=\frac12\iint d\mathbf r\,d\mathbf r'\,v(\mathbf r,\mathbf r')
\left[\langle\hat n(\mathbf r)\hat n(\mathbf r')\rangle_\lambda
-n(\mathbf r)\delta(\mathbf r-\mathbf r')\right]\\
&=\frac12\iint d\mathbf r\,d\mathbf r'\,v(\mathbf r,\mathbf r')
\left[n(\mathbf r)n(\mathbf r')+S_\lambda(\mathbf r,\mathbf r')
-n(\mathbf r)\delta(\mathbf r-\mathbf r')\right],
\end{aligned}
$$
where we define the density fluctuation correlation function
$$
S_\lambda(\mathbf r,\mathbf r')
=\langle\delta\hat n(\mathbf r)\,\delta\hat n(\mathbf r')\rangle_\lambda.
$$
Since the ground-state density remains fixed along the adiabatic connection,
both $n(\mathbf r)n(\mathbf r')$ and $n(\mathbf r)\delta(\mathbf r-\mathbf r')$ are independent of $\lambda$.
They therefore cancel in the difference in Eq. {eq}`rpa-adiabatic-connection`, leaving
$$
\langle\hat V_{\rm ee}\rangle_\lambda-\langle\hat V_{\rm ee}\rangle_0
=\frac12\iint d\mathbf r\,d\mathbf r'\,v(\mathbf r,\mathbf r')
\left[S_\lambda(\mathbf r,\mathbf r')-S_0(\mathbf r,\mathbf r')\right].
$$

To evaluate the correlation energy, we therefore need the
correlation of density fluctuations $S_\lambda$ at each coupling
strength $\lambda$.
The **fluctuation–dissipation theorem** allows us to obtain $S_\lambda$ from
the linear response of the density to a weak time-dependent external perturbation.

At each fixed $\lambda$, we perturb $\hat H_\lambda$ by an additional local potential $\delta v_{\rm ext}(\mathbf r,t)$.
To first order in the perturbation, the induced density change is
$$
\delta n(\mathbf r,t)
=\int_{-\infty}^t dt'\int d\mathbf r'\,
\chi_\lambda(\mathbf r,\mathbf r';t-t')
\,\delta v_{\rm ext}(\mathbf r',t'),
$$
where $\chi_\lambda$ is the **density response function**.
Since the unperturbed system is stationary, the response depends
only on the time difference $t-t'$. The upper integration limit
expresses causality: the density at time $t$ cannot respond to
a perturbation applied at a later time.

For a perturbation proportional to $e^{-izt}$, with complex
frequency $z$ in the upper half-plane, the induced density
change has the same time dependence.
Substituting
$$
\begin{aligned}
\delta v_{\rm ext}(\mathbf r,t)
&=\delta v_{\rm ext}(\mathbf r,z)e^{-izt},\\
\delta n(\mathbf r,t)
&=\delta n(\mathbf r,z)e^{-izt}
\end{aligned}
$$
and changing the integration variable to $s=t-t'$ gives
$$
\delta n(\mathbf r,z)
=\int d\mathbf r'\,\chi_\lambda(\mathbf r,\mathbf r';z)
\,\delta v_{\rm ext}(\mathbf r',z),
$$
where
$$
\chi_\lambda(\mathbf r,\mathbf r';z)
=\int_0^\infty ds\,e^{izs}
\chi_\lambda(\mathbf r,\mathbf r';s).
$$
In particular, at imaginary frequencies $z=i\omega$ with
$\omega>0$, the oscillatory factor becomes a decaying exponential,
$$
\chi_\lambda(\mathbf r,\mathbf r';i\omega)
=\int_0^\infty ds\,e^{-\omega s}
\chi_\lambda(\mathbf r,\mathbf r';s).
$$

We assume that time-reversal symmetry is preserved along the
adiabatic connection. The charge response is then reciprocal,
$$
\chi_\lambda(\mathbf r,\mathbf r';i\omega)
=\chi_\lambda(\mathbf r',\mathbf r;i\omega).
$$
For this response, the zero-temperature fluctuation–dissipation
theorem gives {cite:p}`RenX12JMS`
$$
S_\lambda(\mathbf r,\mathbf r')
=-\frac{1}{\pi}\int_0^\infty d\omega\,
\chi_\lambda(\mathbf r,\mathbf r';i\omega).
$$
Since $v$ is symmetric, we can interchange the spatial arguments
of the response functions under the integral to write
$$
\begin{aligned}
\operatorname{Tr}\!\left[v(\chi_\lambda-\chi_0)\right]
&\quad=\iint d\mathbf r\,d\mathbf r'\,v(\mathbf r,\mathbf r')
\left[\chi_\lambda(\mathbf r',\mathbf r;i\omega)
-\chi_0(\mathbf r',\mathbf r;i\omega)\right].
\end{aligned}
$$
Combining the pair-counting factor $1/2$ with $-1/\pi$ gives
the general expression for the correlation energy within ACFDT,
$$
E_{\rm c}=-\int_0^\infty\frac{d\omega}{2\pi}\int_0^1 d\lambda\,
\operatorname{Tr}\!\left[v\big(\chi_\lambda(i\omega)-\chi_0(i\omega)\big)\right].
$$ (ec-general-acfd)

### Correlation energy in periodic systems

We now apply Eq. {eq}`ec-general-acfd` to periodic systems
and derive an expression for the correlation energy per unit cell.
Consider a Born–von Karman supercell containing $N_k$ unit cells.
Let $A$ denote a translationally invariant operator, such as
the Coulomb interaction $v$ or the density response $\chi_\lambda$.
By [translational symmetry](symmetry.md), its kernel depends on
the cell indices of its two spatial arguments only through their
relative displacement $\mathbf R$.
Fixing the first spatial argument in the reference cell,
we define the lattice Fourier transform
$$
A_{\mathbf q}(\mathbf r,\mathbf r')
=\sum_{\mathbf R}e^{i\mathbf q\cdot\mathbf R}
 A(\mathbf r,\mathbf r'+\mathbf R),
$$
where $\mathbf r$ and $\mathbf r'$ lie in the reference cell,
and the sum over $\mathbf R$ runs over the $N_k$ cells of the supercell.
The inverse transform reads
$$
A(\mathbf r,\mathbf r'+\mathbf R)
=\frac{1}{N_k}\sum_{\mathbf q}e^{-i\mathbf q\cdot\mathbf R}
 A_{\mathbf q}(\mathbf r,\mathbf r').
$$
The momentum transfer $\mathbf q$ runs over the corresponding
uniform mesh of $N_q=N_k$ points in the first Brillouin zone.

The lattice Fourier transform decomposes each operator into
independent blocks labeled by $\mathbf q$. In particular, a
perturbation with momentum transfer $\mathbf q$ induces a density
change with the same $\mathbf q$. Products of translationally
invariant operators $A$ and $B$ can therefore be evaluated
independently within each block,
$$
(AB)_{\mathbf q}=A_{\mathbf q}B_{\mathbf q}.
$$
Similarly, the trace of an operator can be evaluated independently within each block.
To see this, we write the trace of $A$ over the supercell as
$$
\operatorname{Tr}A
=\sum_{\mathbf R}\int_{\rm cell}d\mathbf r\,
 A(\mathbf r+\mathbf R,\mathbf r+\mathbf R)
=N_k\int_{\rm cell}d\mathbf r\,A(\mathbf r,\mathbf r),
$$
where the second equality follows from translational invariance.
Setting $\mathbf R=\mathbf 0$ and $\mathbf r'=\mathbf r$ in
the inverse Fourier transform gives
$$
A(\mathbf r,\mathbf r)
=\frac{1}{N_k}\sum_{\mathbf q}A_{\mathbf q}(\mathbf r,\mathbf r).
$$
Substituting this expression into the trace, we obtain
$$
\operatorname{Tr}A
=\sum_{\mathbf q}\int_{\rm cell}d\mathbf r\,
 A_{\mathbf q}(\mathbf r,\mathbf r)
=\sum_{\mathbf q}\operatorname{Tr}A_{\mathbf q}.
$$
Here the trace of each $\mathbf q$ block is taken over one unit cell.

For the operator product in Eq. {eq}`ec-general-acfd`,
the trace decomposition gives
$$
\operatorname{Tr}
\left[v\big(\chi_\lambda(i\omega)-\chi_0(i\omega)\big)\right]
=\sum_{\mathbf q}\operatorname{Tr}
\left[v_{\mathbf q}
\big(\chi_{\lambda,\mathbf q}(i\omega)
-\chi_{0,\mathbf q}(i\omega)\big)\right].
$$
Substituting this result into Eq. {eq}`ec-general-acfd` and
dividing by the number of unit cells, we obtain the correlation
energy per unit cell,
$$
E_{\rm c}=-\sum_{\mathbf q} w_{\mathbf q}
\int_0^\infty\frac{d\omega}{2\pi}\int_0^1 d\lambda\,
\operatorname{Tr}\!\left[v_{\mathbf q}
\big(\chi_{\lambda,\mathbf q}(i\omega)
-\chi_{0,\mathbf q}(i\omega)\big)\right].
$$ (ec-periodic-acfd)
On the full uniform mesh, dividing by the number of unit cells gives $w_{\mathbf q}=1/N_k=1/N_q$.
When space-group symmetry is used to reduce the mesh,
each representative carries the sum of the weights of its symmetry-equivalent points,
so that $\sum_{\mathbf q}w_{\mathbf q}=1$ in either case.

## Random-phase approximation

### Density response in RPA

Equation {eq}`ec-periodic-acfd` is exact. The KS orbitals and their energies
determine the independent-particle response $\chi_0$.
To evaluate the integral, we still need the interacting response $\chi_\lambda$
at each coupling strength.

The **random-phase approximation** (RPA) originated in the
collective description of the electron gas developed by
Bohm and Pines {cite:p}`PinesD52,BohmD53`.
The name reflects the assumption that contributions with
uncorrelated phases largely cancel, whereas coherent contributions
give rise to collective density oscillations.
A historical overview and a discussion of the different
formulations of RPA can be found in {cite:t}`RenX12JMS`.
Within time-dependent density functional theory (TDDFT),
RPA can be formulated as an approximation to the variation
of the effective KS potential.
In the following, we suppress the frequency argument and use
operator notation, with spatial integrations implied.

The interacting system and its time-dependent KS counterpart
reproduce the same induced density change,
$$
\delta n
=\chi_\lambda\delta v_{\rm ext}
=\chi_0\delta v_{\rm KS}.
$$
Since the ground-state density remains fixed along the adiabatic
connection, the same KS reference and hence the same $\chi_0$
apply at every coupling strength $\lambda$.
The variation of the effective KS potential consists of the
external perturbation and the induced Hartree and
exchange-correlation potentials,
$$
\delta v_{\rm KS}
=\delta v_{\rm ext}
+\lambda v\delta n
+f_{\rm xc}^\lambda\delta n,
$$
where $f_{\rm xc}^\lambda$ is the exchange-correlation kernel
at coupling strength $\lambda$. It describes the linear response
of the exchange-correlation potential to a change in density.
Substituting this expression into the KS density response gives
$$
\delta n=\chi_0
\left[\delta v_{\rm ext}
+(\lambda v+f_{\rm xc}^\lambda)\delta n\right].
$$
Using $\delta n=\chi_\lambda\delta v_{\rm ext}$ and noting
that the external perturbation is arbitrary, we obtain the
exact Dyson equation for the density response,
$$
\chi_\lambda
=\chi_0+\chi_0(\lambda v+f_{\rm xc}^\lambda)\chi_\lambda.
$$

In RPA, we neglect the exchange-correlation kernel,
$f_{\rm xc}^\lambda=0$, while retaining the induced Hartree
potential. The Dyson equation then reduces to
$$
\chi_\lambda=\chi_0+\lambda\chi_0 v\chi_\lambda.
$$ (rpa-dyson)
From here on, $\chi_\lambda$ denotes the RPA approximation
to the interacting response.
Iterating Eq. {eq}`rpa-dyson` gives the formal expansion
$$
\chi_\lambda
=\chi_0+\lambda\chi_0 v\chi_0
+\lambda^2\chi_0 v\chi_0 v\chi_0+\cdots.
$$
In many-body perturbation theory, each $\chi_0$ corresponds
to an independent-particle polarization bubble.
RPA thus sums chains of polarization bubbles connected by
the Coulomb interaction to all orders {cite:p}`RenX12JMS`.

### Response in the auxiliary basis

Within RPA, the integration over the coupling strength $\lambda$
in Eq. {eq}`ec-periodic-acfd` can be performed analytically,
independently of the choice of spatial basis.
Before carrying out this integration, we introduce a matrix
representation of the Dyson equation and the trace entering
the correlation energy.

In the atom-centered basis framework adopted by LibRPA,
the density response is expanded by a finite set of
[auxiliary basis functions](ri.md#basic-idea) (ABFs) $P_\mu$.
Temporarily including the cell labels in $\mu$ and $\nu$, we write
$$
\chi_\lambda(\mathbf r,\mathbf r';i\omega)
\simeq\sum_{\mu\nu}P_\mu(\mathbf r)
\chi_{\lambda,\mu\nu}(i\omega)P_\nu^*(\mathbf r').
$$ (rpa-response-expansion)
We use the same symbol $\chi_\lambda$ for the response kernel
and its matrix of expansion coefficients, distinguishing them
by their spatial arguments or basis indices.

Let $P$ map a coefficient vector $u$ to the corresponding function,
$$
(Pu)(\mathbf r)=\sum_\mu P_\mu(\mathbf r)u_\mu.
$$
The response operator in Eq. {eq}`rpa-response-expansion` can
then be represented by $P\chi_\lambda P^\dagger$.
For nonorthogonal ABFs, the expansion coefficients differ from
the projected matrix elements,
$$
\langle P_\mu|\chi_\lambda|P_\nu\rangle
\simeq(S\chi_\lambda S)_{\mu\nu},
\qquad S=P^\dagger P,
$$
where $S$ is the overlap matrix of the ABFs.
Substituting the response expansions into the operator product
in Eq. {eq}`rpa-dyson` gives
$$
(P\chi_0 P^\dagger)\,v\,(P\chi_\lambda P^\dagger)
=P\chi_0 V\chi_\lambda P^\dagger,
$$
where $V=P^\dagger vP$ is the Coulomb matrix with elements
$V_{\mu\nu}=(P_\mu|P_\nu)$.
The Dyson equation for the expansion coefficients therefore reads
$$
\chi_\lambda=\chi_0+\lambda\chi_0 V\chi_\lambda.
$$ (rpa-dyson-matrix)
For linearly independent ABFs, the expansion coefficients are
unique. Neither $S^{-1}$ nor $V^{-1}$ is required to obtain
this equation.
Similarly, cyclic permutation under the trace gives
$$
\operatorname{Tr}(vP\chi_\lambda P^\dagger)
=\operatorname{Tr}(P^\dagger vP\chi_\lambda)
=\operatorname{Tr}(V\chi_\lambda).
$$
The trace over spatial coordinates thus reduces to a trace
over auxiliary basis indices.

Restoring the cell labels, we apply the lattice Fourier transform
to both the response and Coulomb matrices,
$$
\begin{aligned}
\chi_{\lambda,\mu\nu}(\mathbf R,i\omega)
&:=\chi_{\lambda,\mu\mathbf 0,\nu\mathbf R}(i\omega),\\
\chi_{\lambda,\mu\nu}(\mathbf q,i\omega)
&=\sum_{\mathbf R}e^{i\mathbf q\cdot\mathbf R}
\chi_{\lambda,\mu\nu}(\mathbf R,i\omega),\\
V_{\mu\nu}(\mathbf q)
&=\sum_{\mathbf R}e^{i\mathbf q\cdot\mathbf R}
V_{\mu\nu}(\mathbf R).
\end{aligned}
$$ (rpa-lattice-fourier)
Here $V_{\mu\nu}(\mathbf R)$ is the real-space Coulomb matrix
defined in the [EXX formalism](exx.md#resolution-of-identity-in-real-space).
The Coulomb singularity in the
[long-wavelength limit](screened_interaction.md#long-wavelength-limit)
requires separate treatment.
The lattice Fourier transform reduces the matrix Dyson equation
to independent equations for each momentum transfer $\mathbf q$
and imaginary frequency $i\omega$.
The resulting matrices $V(\mathbf q)$ and
$\chi_\lambda(\mathbf q,i\omega)$ have dimension
$N_{\rm aux}\times N_{\rm aux}$, where $N_{\rm aux}$ is the
number of ABFs per unit cell.
In the following, we suppress the arguments $\mathbf q$ and
$i\omega$ unless needed.

### Integration over the coupling strength

We now return to the integration over $\lambda$ in Eq. {eq}`ec-periodic-acfd`.
The following derivation requires only the matrix form of the
RPA Dyson equation and does not depend on the particular choice of basis functions.

At fixed momentum transfer $\mathbf q$ and imaginary frequency $i\omega$, we define
$$
\Pi:=V\chi_0.
$$
Multiplying Eq. {eq}`rpa-dyson-matrix` from the left by $V$ gives
$$
\begin{aligned}
V\chi_\lambda&=\Pi+\lambda\Pi V\chi_\lambda,\\
(I-\lambda\Pi)V\chi_\lambda&=\Pi,
\end{aligned}
$$
where $I$ is the identity matrix.

To solve for $V\chi_\lambda$, we first examine the eigenvalues of $\Pi$.
For a time-reversal-invariant reference,
$\chi_0$ is Hermitian and negative semidefinite on the imaginary-frequency axis,
as we will see by [pairing transitions](chi0.md#pairing-transitions-at-fixed-momentum-transfer).
Although $\Pi=V\chi_0$ is not necessarily Hermitian, we can
introduce its symmetrized form
$$
\widetilde\Pi:=V^{1/2}\chi_0 V^{1/2},
$$
where $V^{1/2}$ is the positive semidefinite square root of the
Coulomb matrix $V$.
The matrix $\widetilde\Pi$ is Hermitian and negative semidefinite,
since for any vector $z$,
$$
z^\dagger\widetilde\Pi z
=(V^{1/2}z)^\dagger\chi_0(V^{1/2}z)\leq 0.
$$

To relate the eigenvalues of $\Pi$ and $\widetilde\Pi$,
let $A=V^{1/2}$ and $B=V^{1/2}\chi_0$.
Then $\Pi=AB$ and $\widetilde\Pi=BA$.
By Sylvester's determinant identity, for any scalar $t$,
$$
\det(I-t\Pi)=\det(I-t\widetilde\Pi).
$$
The two matrices therefore have the same eigenvalues, including
their multiplicities, even if $V$ is singular.
Thus all eigenvalues $p_j$ of $\Pi$ are real and nonpositive.

It follows that $1-\lambda p_j\geq 1$ for $0\leq\lambda\leq 1$,
so $I-\lambda\Pi$ is invertible throughout the integration interval.
We can therefore write
$$
V\chi_\lambda=(I-\lambda\Pi)^{-1}\Pi.
$$
The trace in Eq. {eq}`ec-periodic-acfd` becomes
$$
\begin{aligned}
\operatorname{Tr}[V(\chi_\lambda-\chi_0)]
&=\operatorname{Tr}[(I-\lambda\Pi)^{-1}\Pi-\Pi]\\
&=\sum_j\left(\frac{p_j}{1-\lambda p_j}-p_j\right).
\end{aligned}
$$

Since $\Pi$ is independent of $\lambda$, we can perform the
integration separately for each eigenvalue,
$$
-\int_0^1 d\lambda\,
\left(\frac{p_j}{1-\lambda p_j}-p_j\right)
=\ln(1-p_j)+p_j.
$$
Using
$$
\sum_j\ln(1-p_j)=\ln\det(I-\Pi),
\qquad
\sum_j p_j=\operatorname{Tr}\Pi,
$$
we obtain the RPA correlation energy per unit cell
{cite:p}`ShiR24,ShiR25`,
$$
E_{\rm c}^{\rm RPA}
=\sum_{\mathbf q}w_{\mathbf q}
\int_0^\infty\frac{d\omega}{2\pi}
\left[\ln\det(I-\Pi)+\operatorname{Tr}\Pi\right].
$$ (rpa-energy)
Here $\Pi=\Pi(\mathbf q,i\omega)=V(\mathbf q)\chi_0(\mathbf q,i\omega)$.
Since $\ln(1-p_j)+p_j\leq 0$ for every $p_j\leq 0$,
the RPA correlation energy is nonpositive.

The term $\operatorname{Tr}\Pi$ originates from the subtraction
of $\chi_0$ in Eq. {eq}`ec-periodic-acfd`.
It cancels the first-order term in the formal expansion of
the logarithm,
$$
\ln\det(I-\Pi)+\operatorname{Tr}\Pi
=-\sum_{n=2}^\infty\frac{1}{n}\operatorname{Tr}(\Pi^n).
$$
In many-body perturbation theory, the trace closes a chain
of $n$ polarization bubbles connected by Coulomb interactions
into a ring.
The RPA correlation energy thus sums the **direct ring diagrams**
to all orders starting from second order {cite:p}`RenX12JMS`.
This infinite-order resummation accounts for the dynamical
[screening of the Coulomb interaction](screened_interaction.md).

The perturbation series itself need not converge, since the
Taylor expansion of $\ln(1-p_j)$ diverges for $p_j<-1$.
The coupling-strength integration, however, remains well defined
for all $p_j\leq 0$, as does the resulting log-determinant
expression in Eq. {eq}`rpa-energy`.

## Numerical evaluation

The analytical integration over the coupling strength leaves
two numerical tasks in Eq. {eq}`rpa-energy`: constructing the
independent-particle response $\chi_0(\mathbf q,i\omega)$ and
evaluating the frequency integral.

The [independent-particle density response](chi0.md) can be
calculated either by explicitly summing over band transitions
or using the space-time method.
Both approaches yield the same response matrix in the auxiliary
basis, apart from numerical approximations.

### Frequency integration

To evaluate the frequency integral in Eq. {eq}`rpa-energy`,
we introduce a quadrature on the positive frequency axis
with nodes $\omega_j$ and weights $w_j^\omega$,
$$
\int_0^\infty d\omega\,F(\omega)
\simeq\sum_j w_j^\omega F(\omega_j).
$$
In the space-time method, the frequency nodes are obtained
from [minimax grids](chi0.md#minimax-grids).
With $\Pi_j(\mathbf q)=V(\mathbf q)\chi_0(\mathbf q,i\omega_j)$,
the energy is
$$
E_{\rm c}^{\rm RPA}\simeq\sum_{\mathbf q}w_{\mathbf q}
\sum_j\frac{w_j^\omega}{2\pi}
\left[\ln\det\big(I-\Pi_j(\mathbf q)\big)+\operatorname{Tr}\Pi_j(\mathbf q)\right].
$$ (rpa-energy-discrete)
LibRPA applies the factor $1/(2\pi)$ explicitly when accumulating
the energy.

### Computational cost

At each momentum transfer $\mathbf q$ and imaginary frequency
$i\omega_j$, constructing $\Pi_j(\mathbf q)$ by dense matrix
multiplication and evaluating the determinant in
Eq. {eq}`rpa-energy-discrete` by dense matrix factorization
both cost $\mathcal O(N_{\rm aux}^3)$.
The total cost of evaluating the correlation energy from
the response matrices is therefore
$\mathcal O(N_q N_\omega N_{\rm aux}^3)$.

To estimate the overall computational cost, let $N$ denote
the number of atoms per unit cell.
For a fixed basis size per atom, $N_{\rm aux}$ grows linearly
with $N$.
Keeping the Brillouin-zone sampling and frequency grid fixed,
the evaluation of the correlation energy from the response
matrices thus scales as $\mathcal O(N^3)$.

The overall scaling depends on how we construct $\chi_0$.
The [conventional reciprocal-space approach](chi0.md#conventional-reciprocal-space-approach)
requires $\mathcal O(N^4)$ operations, whereas the
[space-time method](chi0.md#space-time-method) reduces this
cost to $\mathcal O(N^3)$ {cite:p}`ShiR24,ShiR25`.
The resulting RPA correlation energy calculations therefore
scale as $\mathcal O(N^4)$ and $\mathcal O(N^3)$, respectively.
