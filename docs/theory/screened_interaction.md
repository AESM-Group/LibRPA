# Screened Coulomb interaction

An electron polarizes the surrounding electrons. A second electron
feels both the bare Coulomb potential of the first and the potential
induced by this redistribution of charge. Their sum is the
**screened Coulomb interaction** $W$.

## Dielectric matrix and correlation part

A test charge density $\rho_{\rm ext}$ produces the bare potential
$V\rho_{\rm ext}$. The electrons respond to the total potential
$W\rho_{\rm ext}$. At full interaction strength ($\lambda=1$), the
RPA response equation gives
$\delta n=\chi_0 W\rho_{\rm ext}$. Adding the induced potential
$V\delta n$ to the bare potential yields the Dyson equation for $W$ at
each momentum transfer $\mathbf q$ and imaginary frequency $i\omega$,

$$
W = V + V\chi_0 W,
$$

where $V$ is the bare Coulomb matrix. Solving for $W$ gives
$W=\varepsilon^{-1}V$ with $\varepsilon=I-V\chi_0$.
On the imaginary frequency axis, $V$ and $\chi_0$ are Hermitian for
a time-reversal invariant reference. Their product is Hermitian only
if they commute. For this reason it is convenient to introduce the
**symmetrized dielectric matrix** on the subspace where $V$ is positive
definite,

$$
\tilde{\varepsilon} = V^{-1/2}\varepsilon V^{1/2} = I-V^{1/2}\chi_0 V^{1/2},
$$

and hence $W=V^{1/2}\tilde{\varepsilon}^{-1}V^{1/2}$.
Since the response $\chi_0$ is negative
semidefinite, $\tilde{\varepsilon}$ is positive definite. To see
this, let $y=V^{1/2}x$ for any nonzero vector $x$. Then

$$
x^{\dagger}\tilde{\varepsilon}x
= \lVert x\rVert^2-y^{\dagger}\chi_0 y
\geq \lVert x\rVert^2>0.
$$

The eigenvalues of $\tilde{\varepsilon}^{-1}$ therefore lie in
$(0,1]$. Subtracting the bare interaction gives the correlation part
of the screened interaction,

$$
W^{\rm c}=W-V=V^{1/2}(\tilde{\varepsilon}^{-1}-I)V^{1/2}.
$$

Thus $W^{\rm c}$ is negative semidefinite on the imaginary axis.
In GW, $V$ gives the exchange self-energy and $W^{\rm c}$
gives the correlation self-energy.
To limit interactions between periodic images, the Coulomb kernel
can be truncated in the two outer factors while the full $V$ is
retained in $\tilde{\varepsilon}$ {cite:p}`RenX21,ZhangMY26`.
With $V_{\rm t}$ denoting the truncated Coulomb matrix, this gives

$$
W^{\mathrm{c}} = V_\mathrm{t}^{1/2}(\tilde{\varepsilon}^{-1}-I)V_\mathrm{t}^{1/2}.
$$

In constrained RPA (cRPA), transitions within a chosen subspace are
treated explicitly in a low-energy model. To avoid counting their
screening twice, their contribution $\chi_d$ is excluded from the
response. The remaining transitions give the partially screened
interaction $W_r=[I-V(\chi_0-\chi_d)]^{-1}V$. Its matrix elements
in the model subspace define the effective interaction $U$
{cite:p}`AryasetiawanF04`.

## Analytic head and wing

In a plane-wave basis, the **head** of the dielectric matrix has
$\mathbf G=\mathbf G'=0$, the **wings** have one zero reciprocal
vector, and the **body** has neither. In the auxiliary basis,
diagonalizing the Coulomb matrix isolates the single eigenvalue that
diverges as $\mathbf q\to0$ in three dimensions. Its
eigenvector plays the role of the $\mathbf G=0$ plane wave, and the
remaining eigenvectors span the body {cite:p}`RenX21,ZhangMY26`.

### Long-wavelength limit

For an insulator, the head and wings of $\chi_0$ vanish in this limit.
Each zero index also brings in a factor of $\sqrt{V_{00}}\propto 1/q$
in the symmetrized dielectric matrix, where $q=|\mathbf q|$. The
products have finite limits that can depend on the direction
$\hat{\mathbf q}$.

```{figure} ../assets/theory_screening.png
:name: dielectric-blocks
:alt: The response head vanishes as q squared and each wing as q. Two factors of one over q cancel the head scaling, and one cancels the wing scaling.
:width: 100%

Long-wavelength limit of the independent-particle response and the
symmetrized dielectric matrix for a three-dimensional insulator.
The head and wings can depend on the direction of approach to
$\Gamma$, whereas the body has a direction-independent limit.
```

At fixed $i\omega$ and $\hat{\mathbf q}$, denote the limiting head by
$h$, the lower wing by $\mathbf w$, and the body by $\mathcal B$.
Block inversion gives

$$
\tilde\varepsilon =
\begin{pmatrix} h & \mathbf w^\dagger \\ \mathbf w & \mathcal B \end{pmatrix},
\qquad
(\tilde\varepsilon^{-1})_{00}
=\frac{1}{h-\mathbf w^\dagger\mathcal B^{-1}\mathbf w}.
$$

The macroscopic dielectric function is the reciprocal of this
inverse matrix element. The term $\mathbf w^\dagger\mathcal B^{-1}\mathbf w$
accounts for the coupling of a long-wavelength perturbation to
microscopic variations of the induced field. Neglecting these
local-field effects gives $h$ alone.

### Head

With the cell-volume factor included in the Coulomb matrix, the
plane-wave head is $V_{00}=4\pi/(\Omega q^2)$, where $\Omega$ is the
primitive-cell volume. To evaluate the product $V_{00}\chi^0_{00}$,
the leading term of $\chi^0_{00}$ is needed before taking the limit.
For $\mathbf q=q\hat{\mathbf q}$, the directional head is

$$
h(\hat{\mathbf q},i\omega)
=\lim_{q\to0}\tilde\varepsilon_{00}(q\hat{\mathbf q},i\omega)
=\hat q_{\alpha}\,\tilde\varepsilon^{\alpha\beta}(i\omega)\,\hat q_{\beta}.
$$

Repeated Cartesian indices are summed. The tensor
$\tilde\varepsilon^{\alpha\beta}$ describes the head before local-field
corrections. To evaluate it, consider a transition from an occupied
band $n$ to an empty band $m$ with energy
$\Delta_{mn}(\mathbf k)=\epsilon_{m\mathbf k}-\epsilon_{n\mathbf k}$.
The transition density involves
states at $\mathbf k$ and $\mathbf k+\mathbf q$. For the term with
$m$ in the bra, the plane wave $e^{-i\mathbf q\cdot\mathbf r}$ cancels
the phase difference between the two Bloch states. Their cell-periodic
parts $u_{n\mathbf k}=e^{-i\mathbf k\cdot\mathbf r}\psi_{n\mathbf k}$
are orthogonal at $\mathbf q=0$. To first order in $\mathbf q$,

$$
\begin{aligned}
\langle\psi_{m\mathbf k}|e^{-i\mathbf q\cdot\mathbf r}|\psi_{n,\mathbf k+\mathbf q}\rangle
&=\langle u_{m\mathbf k}|u_{n,\mathbf k+\mathbf q}\rangle
\\
&=-\,\mathbf q\cdot\boldsymbol\xi_{mn}(\mathbf k)+O(q^2),
\\
\boldsymbol\xi_{mn}(\mathbf k)&=\frac{\mathbf v_{mn}(\mathbf k)}
{\Delta_{mn}(\mathbf k)}.
\end{aligned}
$$

To obtain the linear term, differentiate the eigenvalue equation for
$u_{n\mathbf k}$ with respect to $\mathbf k$ and project onto
$u_{m\mathbf k}$. This gives
$\langle u_{m\mathbf k}|\nabla_{\mathbf k}u_{n\mathbf k}\rangle=-\boldsymbol\xi_{mn}$,
where $\mathbf v_{mn}=\langle u_{m\mathbf k}|\nabla_{\mathbf k}H_{\mathbf k}|u_{n\mathbf k}\rangle$
is the velocity matrix element in atomic units.
The response contains a transition density and its
complex conjugate. The two linear factors give
$\chi^0_{00}=O(q^2)$, which cancels the $1/q^2$ divergence of $V_{00}$.
Summing over interband transitions with weights $w_{\mathbf k}=1/N_k$
on the full mesh gives the head tensor

$$
\tilde\varepsilon^{\alpha\beta}(i\omega)=\delta_{\alpha\beta}
+\frac{4\pi}{\Omega}\sum_{s}\sum_{n}\sum_{m}\sum_{\mathbf k}w_{\mathbf k}
\frac{\left(f_{n\mathbf k s}-f_{m\mathbf k s}\right)
2\,v^{\alpha}_{mn}(\mathbf k)v^{\beta}_{nm}(\mathbf k)}
{\Delta_{mn}(\mathbf k)\left[\Delta^2_{mn}(\mathbf k)+\omega^2\right]}.
$$

The sums run over spin channels $s$, occupied bands $n$, and empty
bands $m$. The spin index on the energies and velocities is implicit.
The factor of two comes from combining the forward and reverse
transitions. Since $v^\beta_{nm}=(v^\beta_{mn})^*$, projection along
$\hat{\mathbf q}$ gives $|\hat{\mathbf q}\cdot\mathbf v_{mn}|^2$ in
the numerator. Each transition therefore makes a nonnegative contribution
to the projected head.

### Wing

In a wing, only one transition density is projected onto $\mathbf G=0$.
The other is expanded in auxiliary functions and remains finite as
$\mathbf q\to0$. Thus $\chi^0_{\mu0}=O(q)$, and a single Coulomb
factor $\sqrt{V_{00}}=\sqrt{4\pi/\Omega}/q$ cancels this power of $q$.

For the band ordering in the head, the finite factor is the
transition density coefficient
$D^\mu_{smn}(\mathbf k,\mathbf 0)$. In a real auxiliary basis,
interchanging the bands conjugates this coefficient. In
$\chi^0_{\mu0}$ it multiplies the complex conjugate of the head
projection $-\mathbf q\cdot\mathbf v_{mn}/\Delta_{mn}$. Their product
is therefore $-\mathbf q\cdot\overline{D^\mu_{snm}\mathbf v_{mn}}/\Delta_{mn}$.

The paired response supplies a factor
$-2\Delta_{mn}/(\Delta_{mn}^2+\omega^2)$, which cancels the transition
energy in the denominator. The minus sign in
$\tilde\varepsilon=I-V^{1/2}\chi_0 V^{1/2}$ gives the sign of the
wing. For each Cartesian direction $\alpha$, the interband
contribution before applying the Coulomb factor on the body side is

$$
\begin{aligned}
A^{\alpha}_\mu(i\omega)
&=-2\sqrt{\frac{4\pi}{\Omega}}\sum_{s}\sum_{n<m}\sum_{\mathbf k\in{\rm BZ}}
\frac{w_{\mathbf k}}{\Delta^2_{mn}(\mathbf k)+\omega^2}
\\[-2pt]
&\quad\times\Big[
f_{n\mathbf k s}(1-f_{m\mathbf k s})\,\overline{p}
+f_{m\mathbf k s}(1-f_{n\mathbf k s})\,p
\Big],\\
p&=D^{\mu}_{snm}(\mathbf k,\mathbf 0)\,v^{\alpha}_{mn}(\mathbf k).
\end{aligned}
$$

The sum runs over band pairs with $\Delta_{mn}>0$. The weight
$w_{\mathbf k}=1/N_k$ includes the normalization of the Bloch sums.
For an occupied band $n$ and an empty band $m$, only the first term
in brackets survives.
When the bands are partially occupied, the two weights combine to give
the occupation difference in the sum over time-reversed partners.
Time reversal conjugates both matrix elements and changes the sign
of the velocity, so $p\to-\overline p$ while the occupations are
unchanged. Relabeling the second term by its time-reversed partner
then gives $[f_n(1-f_m)-f_m(1-f_n)]\overline p=(f_n-f_m)\overline p$
under the sum.

Projection onto the Coulomb eigenvectors $u_\lambda$ of the body,
with $V u_\lambda=v_\lambda u_\lambda$, gives the lower wing
$\mathbf w$ and its Hermitian conjugate $\mathbf w^\dagger$ in the
upper row. For a given direction, each component of $\mathbf w$ is

$$
w_\lambda(\hat{\mathbf q},i\omega)
=\sqrt{v_\lambda}\sum_\alpha \hat q_\alpha\,
u_\lambda^\dagger A^\alpha(i\omega).
$$

### Brillouin-zone reduction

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

## Transform to real space

In the space-time formulation of GW,
the self-energy involves $W^{\rm c}$ in real space and imaginary time.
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
each member weight $1/N_q$. A cosine transform
then gives $W^{\rm c}(\mathbf R,\tau)$ from
$W^{\rm c}(\mathbf R,i\omega)$.
