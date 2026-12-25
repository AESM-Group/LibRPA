# Analytic continuation

Many quantities in electronic-structure theory, such as the
Green's function, the screened Coulomb interaction and the
self-energy, vary smoothly along the imaginary-frequency axis
but can exhibit sharp features on the real-frequency axis.
It is therefore often more convenient to evaluate them
at imaginary frequencies.
In GW calculations, for example, we obtain the correlation
self-energy $\Sigma^{\rm c}(i\omega)$ at imaginary frequencies,
whereas the quasiparticle equation, Eq. {eq}`gw-qp`, requires
its retarded counterpart at real frequencies
{cite:p}`RojasHN95,LiuP16,ZhangMY26`.

These quantities are analytic functions of the complex
frequency $z$ in the upper half-plane.
Their values on the positive imaginary-frequency axis
therefore uniquely determine their values throughout this
half-plane and hence their retarded limits on the real axis.
This provides the basis for **analytic continuation**.

In practice, we have only a finite set of numerical samples.
We approximate the frequency dependence by a function
whose parameters are determined from these samples and
evaluate it near the real-frequency axis.

## Rational approximation

(overview-rational-approx)=
### Overview

The spectral representations of the Green's function and
the self-energy contain terms of the form $1/(z-a)$,
where $a$ is an excitation or intermediate-state energy.
This motivates the use of a **rational function**,
$$
R(z)=\frac{P(z)}{Q(z)},
$$
where $P$ and $Q$ are polynomials.
Unlike a polynomial, a rational function can represent
poles through the zeros of its denominator.

Given the samples $f_\ell=f(z_\ell)$ at imaginary-frequency
nodes $z_\ell=i\omega_\ell$, we seek a rational approximation
$R(z)\simeq f(z)$.
For a diagonal matrix element of the correlation self-energy,
the nonlinear quasiparticle equation, Eq. {eq}`gw-qp-nonlinear`,
requires $\operatorname{Re}R(E-\mu+i0^+)$ at a trial energy $E$.
The linearized equation, Eq. {eq}`gw-qp-linearized`, additionally
requires the derivative $\operatorname{Re}R'(\epsilon-\mu+i0^+)$
at the KS energy $\epsilon$.

The methods discussed below differ in how they determine $R$.
Padé interpolation reproduces the samples at prescribed nodes,
whereas the AAA algorithm selects interpolation nodes adaptively.
Ridge regression fits all samples while penalizing large
polynomial coefficients.

### Padé interpolation

In **multipoint Padé interpolation**, we determine the rational
function $R=P/Q$ by requiring $R(z_\ell)=f_\ell$ at $N$
distinct nodes {cite:p}`VidbergH77`.
An approximant of type $[m/n]$ has numerator and denominator
degrees at most $m$ and $n$, respectively.
Since a common scaling of $P$ and $Q$ leaves their ratio
unchanged, we choose $m+n+1=N$.
Here we use $m=\lfloor(N-1)/2\rfloor$ and
$n=\lfloor N/2\rfloor$.
For example, 16 samples give an approximant of type $[7/8]$.

One way to construct the interpolant is through a **continued fraction**,
$$
R(z)=\cfrac{a_0}{1+\cfrac{a_1(z-z_0)}{1+\cfrac{a_2(z-z_1)}{1+\cdots}}}.
$$
Each successive term introduces one additional interpolation
node without changing the values at the preceding nodes.
The coefficients are obtained recursively using Thiele's reciprocal differences,
$$
g_\ell^{(0)}=f_\ell,\qquad
g_\ell^{(p)}=
\frac{g_{p-1}^{(p-1)}-g_\ell^{(p-1)}}
     {(z_\ell-z_{p-1})g_\ell^{(p-1)}},
\qquad \ell\ge p\ge1,
$$
with $a_p=g_p^{(p)}$ for $p=0,\ldots,N-1$.
This recurrence assumes nonzero denominators. For example,
if a self-energy matrix element vanishes at every selected
node, the first reciprocal difference would give $0/0$.
LibRPA returns the zero interpolant directly in this case.

Alternatively, we can determine the interpolant by solving
a linear system using the **barycentric representation**.
Let $M=\lfloor N/2\rfloor$ and choose $M+1$ of the interpolation nodes as **support points** $s_r$.
We write
$$
R(z)=\frac{\sum_r w_r f(s_r)/(z-s_r)}
           {\sum_r w_r/(z-s_r)}.
$$ (ac-barycentric)
At each support point with nonzero weight $w_r$, the
singular factors cancel, giving $R(s_r)=f(s_r)$.
We determine the weights by imposing the interpolation conditions at the remaining nodes.
Multiplying $R(z_\ell)=f_\ell$ by the denominator in Eq. {eq}`ac-barycentric` gives
$$
\sum_r L_{\ell r}w_r=0,
\qquad
L_{\ell r}:=\frac{f_\ell-f(s_r)}{z_\ell-s_r},
$$ (ac-loewner)
where $L$ is the **Loewner matrix**.

Multiplying the numerator and denominator of
Eq. {eq}`ac-barycentric` by $\prod_r(z-s_r)$ gives two polynomials of degree at most $M$.
For odd $N=2M+1$, Eq. {eq}`ac-loewner` provides $M$ equations for $M+1$ weights,
whose common scale cancels in the ratio.
This gives an approximant of type $[M/M]$.

For even $N=2M$, only $M-1$ interpolation conditions remain.
We impose the additional constraint
$$
\sum_r w_r f(s_r)=0,
$$
which cancels the coefficient of $z^M$ in the numerator
and gives an approximant of type $[M-1/M]$.
The latter choice is particularly useful for the correlation
self-energy.
Since the static exchange contribution is treated separately,
$\Sigma^{\rm c}(z)$ vanishes at high frequencies.
With a denominator of degree $M$, the $[M-1/M]$ approximant
satisfies $R(z)=O(1/z)$ as $|z|\to\infty$,
consistent with this asymptotic behavior.

If a reciprocal difference breaks down, LibRPA accepts a
lower-order continued fraction only if it reproduces all
selected samples to numerical precision. Otherwise it tries
the barycentric construction.

### AAA approximation

Rather than interpolating all samples, we can often obtain
an accurate approximation with a rational function of lower degree.
The **AAA algorithm** (adaptive Antoulas–Anderson) {cite:p}`NakatsukasaY18`
uses the barycentric representation, Eq. {eq}`ac-barycentric`,
and selects the support points adaptively.

In the original algorithm, we start with the mean of the
sampled values as a constant approximation.[^aaa-initialization]
At each step, we choose the remaining node with the largest
error
$|R(z_\ell)-f_\ell|$ as the next support point.
After adding each support point, we update all barycentric
weights using the remaining samples.

With few support points, the interpolation conditions
$Lw=0$ in Eq. {eq}`ac-loewner` generally form an
overdetermined system.
Instead of satisfying them exactly, we solve the
least-squares problem
$$
\min_{\lVert w\rVert_2=1}\lVert Lw\rVert_2.
$$
Here we minimize the residuals obtained by clearing the denominator of $R$,
rather than the approximation errors $f_\ell-R(z_\ell)$ themselves.
The normalization excludes the trivial solution $w=0$
without changing the ratio in Eq. {eq}`ac-barycentric`.
A solution is given by the right singular vector of $L$
associated with its smallest singular value.

We repeat the selection and weight update until the maximum
error meets the prescribed tolerance or the number of support
points reaches a chosen limit.[^aaa-stopping]

### Ridge regression

When fitting a rational function, large polynomial coefficients
can make the fit sensitive to small errors in the samples.
**Ridge regression** {cite:p}`HoerlAE70` suppresses such
coefficients by adding a quadratic penalty to the
least-squares objective.

To make the penalty independent of the units of the frequency
and function values, we introduce the dimensionless variables
$u_\ell=z_\ell/s_x$ and $y_\ell=f_\ell/s_y$, where $s_x$ and $s_y$
are the largest magnitudes of the sample frequencies and values, respectively.
Before dividing, LibRPA replaces each scale smaller than $10^{-30}$
by one. Thus, for an identically zero matrix element, $y_\ell=0$
at every node.
For $p\leq N$ adjustable coefficients, we choose
$n_a=\lceil p/2\rceil$ and $n_b=p-n_a$ and write
$$
P(u)=\sum_{m=0}^{n_a-1}a_m u^m,
\qquad
Q(u)=1+\sum_{m=1}^{n_b}b_m u^m.
$$
Fixing the constant term of $Q$ to unity removes the
common scaling freedom of the two polynomials.

As in AAA, we clear the denominator to obtain a linear least-squares problem.
We determine the coefficients by minimizing
$$
\sum_\ell|P(u_\ell)-y_\ell Q(u_\ell)|^2
+\lambda\sum_{m=1}^{n_a-1}m^2|a_m|^2
+\lambda w_b\sum_{m=1}^{n_b}m^2|b_m|^2.
$$
The regularization parameter $\lambda$ controls the overall
strength of the penalty, while $w_b$ sets its relative
strength for the denominator.
The factor $m^2$ penalizes coefficients of higher powers
more strongly, leaving the constant $a_0$ unpenalized.
For zero data, $P=0$ and $Q=1$ make all three terms vanish
and hence minimize the objective.

Restoring the original scales gives the continued value and its
derivative,
$$
R(z)=s_y\frac{P(z/s_x)}{Q(z/s_x)},\qquad
R'(z)=\frac{s_y}{s_x}\frac{P'Q-PQ'}{Q^2}(z/s_x).
$$

## Sensitivity to pole positions

Numerical analytic continuation is an ill-posed problem.
A small error in the imaginary-frequency samples can lead
to a large error in the continued function near the real axis.
For rational approximations, this sensitivity can be
understood in terms of the positions of the poles.

Consider a function with a single real pole,
$f_a(z)=1/(z-a)$.
Shifting the pole by $\delta a$ changes the function by
$$
f_{a+\delta a}(z)-f_a(z)
=\frac{\delta a}{(z-a-\delta a)(z-a)}.
$$
On the imaginary axis, the distance from $z=i\omega$
to the pole is $\sqrt{\omega^2+a^2}$.
For $|\delta a|\ll|a|$, the relative change is therefore small.
Near the pole on the real axis, however, both factors
in the denominator can become small, amplifying the
effect of the shift.
{numref}`nearby-poles` illustrates this behavior for
$a=1$ and $\delta a=0.02$.
At $z=0$, the two values differ by less than 0.02. At
$z=1+0.01i$, their real parts are 0 and -40.

```{figure} ../assets/theory_continuation.png
:name: nearby-poles
:alt: Two nearly coincident curves on the imaginary axis have distinct zero crossings at 1 and 1.02 near the real axis.
:width: 100%

Real part of the model function $f_a(z)=1/(z-a)$ for two nearby
pole positions, in dimensionless units. The two curves nearly
coincide at $z=i\omega$ (left) but differ substantially at $z=\omega+i\eta$ (right),
where the broadening $\eta=0.01$ is half the separation of the poles.
```

In GW calculations, a small fitting error on the imaginary axis
therefore does not guarantee an accurate quasiparticle correction,
particularly when the energy of interest lies close to a pole of the self-energy.
The position of a pole also affects the derivative of the
self-energy and hence the renormalization factor $Z$ in Eq. {eq}`gw-qp-linearized`.
In quasiparticle self-consistent GW (QSGW), the continuation
of off-diagonal self-energy matrix elements is also required
{cite:p}`JiaB26`.

[^aaa-initialization]: LibRPA chooses the node with the largest $|f_\ell|$
    as the first support point. This is equivalent to starting
    with $R(z)=0$, for which the error at each node is $|f_\ell|$.
    If only one support point is allowed, LibRPA uses the first sample.

[^aaa-stopping]: LibRPA compares the maximum error over all samples
    with `anacon_aaa_tolerance` times $\max_\ell |f_\ell|$, using one
    as the scale if all samples vanish. To retain at least one row
    in the Loewner matrix, LibRPA stops when only one node remains
    unselected. It also stops if all unselected nodes have zero error,
    even if a support point with zero weight still contributes to the
    error. LibRPA keeps the current fit in either case. Each process
    logs only the first fit that fails to meet the tolerance.
