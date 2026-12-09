# Analytic continuation

The space-time method gives the
correlation self-energy at imaginary frequencies $i\omega_\ell$.
The quasiparticle equation requires
its real part at a real energy. Analytic continuation connects the
two frequency axes {cite:p}`ZhangMY26`.

## Sensitivity to pole positions

Analytic continuation from a finite set of samples is ill-posed. Two
functions can agree closely on the imaginary axis and differ sharply
near a pole on the real axis. This sensitivity matters in
QSGW, where the off-diagonal elements of the
self-energy must also be continued {cite:p}`JiaB26`.

```{figure} ../assets/theory_continuation.png
:name: nearby-poles
:alt: Two nearly coincident curves on the imaginary axis have distinct zero crossings at 1 and 1.02 near the real axis.
:width: 100%

Real part of the model function $f_a(z)=1/(z-a)$ for two nearby
pole positions, in dimensionless units. On the imaginary axis (left)
the curves nearly coincide. Close to the real axis (right), the
separation of the poles is twice the broadening $\eta=0.01$.
```

At $z=0$, the two values differ by less than $0.02$. At
$z=1+0.01i$, their real parts are $0$ and $-40$. A small fitting
error on the imaginary axis can therefore translate into a large
error in the quasiparticle correction near a pole.

## Rational approximation

A rational approximation $R(z)$ represents poles through zeros of its
denominator. Padé interpolation reproduces the values at prescribed
nodes, whereas the AAA algorithm selects the nodes adaptively.
Ridge regression fits all samples with a penalty on the coefficients.

### Padé interpolation

For a given state, let $f_\ell=\Sigma^{\rm c}(z_\ell)$ at
$z_\ell=i\omega_\ell$. The continued self-energy enters the
quasiparticle equation through $\operatorname{Re}R(E-E_F)$ at a
trial energy $E$. Its slope $\operatorname{Re}R'(\epsilon-E_F)$
determines the renormalization factor $Z$ in the linearized equation.
Padé interpolation imposes $R(z_\ell)=f_\ell$ at $N$ selected nodes.
In the Thiele representation, the interpolant is a continued fraction
of the form

$$
R(z)=\cfrac{a_0}{1+\cfrac{a_1(z-z_0)}{1+\cfrac{a_2(z-z_1)}{1+\cdots}}}.
$$

The first coefficient is $a_0=f_0$. For $\ell\ge p\ge1$, the remaining
coefficients follow from the recurrence

$$
g_\ell^{(0)}=f_\ell,\qquad
g_\ell^{(p)}=
\frac{g_{p-1}^{(p-1)}-g_\ell^{(p-1)}}
     {(z_\ell-z_{p-1})g_\ell^{(p-1)}},\qquad a_p=g_p^{(p)}.
$$

The numerator and denominator of an $N$-term fraction have degrees
at most $\lfloor(N-1)/2\rfloor$ and $\lfloor N/2\rfloor$, respectively.
For example, 16 samples give a Padé approximant of type $[7/8]$.
A zero sample or a repeated value can lead to division by zero in
the recurrence even when a rational interpolant exists.

The same interpolation conditions can be imposed in barycentric
form, where the weights are determined from a linear system.
Let $M=\lfloor N/2\rfloor$ and choose $M+1$ of the selected nodes as
support points $s_r$. In terms of their weights $w_r$, the interpolant is

$$
R(z)=\frac{\sum_r w_r f(s_r)/(z-s_r)}
           {\sum_r w_r/(z-s_r)}.
$$

At a support point with nonzero weight, the singular factors cancel and
the limit is $f(s_r)$. At each remaining node, imposing $R(z_\ell)=f_\ell$
and clearing the denominator gives

$$
\sum_r w_r\frac{f_\ell-f(s_r)}{z_\ell-s_r}=0.
$$

For odd $N=2M+1$, there are $M$ equations for $M+1$ weights. Their
common scale cancels in the ratio, giving type $[M/M]$. For even
$N=2M$, there are only $M-1$ equations. The additional constraint
$\sum_r w_r f(s_r)=0$ cancels the leading numerator coefficient, giving
type $[M-1/M]$.
With even $N$ and a denominator of degree $M$, the interpolant thus
decays at least as fast as $1/z$. To see this, eliminate one product
$w_L f(s_L)$ using the constraint and multiply the numerator and
denominator by $z-s_L$. This gives

$$
\begin{aligned}
\widetilde A(z)&=\sum_{r\ne L}
  \frac{w_r f(s_r)(s_r-s_L)}{z-s_r},\\
\widetilde B(z)&=w_L+\sum_{r\ne L}
  \frac{w_r(z-s_L)}{z-s_r},\qquad R(z)=\frac{\widetilde A(z)}{\widetilde B(z)}.
\end{aligned}
$$

Each term in $\widetilde A$ now decays as $1/z$, while
$\widetilde B$ tends to $\sum_r w_r$, which is nonzero for a
denominator of degree $M$. The resulting decay of $R(z)$ is
consistent with the high-frequency behavior of $\Sigma^{\rm c}$,
since the static exchange term is treated separately. For the same
reason, in constrained RPA,
the bare interaction $v$ is subtracted before continuing
$\Delta U=U-v$.

### AAA approximation

AAA (adaptive Antoulas–Anderson) {cite:p}`NakatsukasaY18` uses the same
barycentric form but selects support points adaptively. At each step,
the remaining samples index the rows of the Loewner matrix, and
the support points index its columns. Its entries are

$$
L_{\ell r}=\frac{f_\ell-f(s_r)}{z_\ell-s_r}.
$$

Each component of $Lw$ is the interpolation residual after clearing
the denominator of $R$. Padé interpolation requires $Lw=0$ at the
remaining nodes. With fewer support points, these equations generally
have no nonzero solution.
AAA minimizes $\lVert Lw\rVert_2$ subject to $\lVert w\rVert_2=1$
by choosing the right singular vector associated with the smallest
singular value.

The fit interpolates the support points with nonzero weights. At
the other nodes, the sample with the largest error
$|R(z_\ell)-f_\ell|$ becomes the next support point. The iteration
stops when this error falls below the prescribed tolerance or the
number of support points reaches a chosen limit.

### Ridge regression

Ridge regression fits all $N$ samples while penalizing large
coefficients. To give the penalty a consistent scale, write
$u_\ell=z_\ell/s_x$ and $y_\ell=f_\ell/s_y$, where $s_x$ and $s_y$
are the largest magnitudes of the sample frequencies and values,
respectively. A vanishing scale can be replaced by one.
For $p\leq N$ coefficients, let $n_a=\lceil p/2\rceil$ and $n_b=p-n_a$.
The scaled rational function has numerator
$P(u)=\sum_{m=0}^{n_a-1}a_m u^m$ and denominator
$Q(u)=1+\sum_{m=1}^{n_b}b_m u^m$. The coefficients minimize

$$
\sum_\ell|P(u_\ell)-y_\ell Q(u_\ell)|^2
+\lambda\sum_{m=1}^{n_a-1}m^2|a_m|^2
+\lambda w_b\sum_{m=1}^{n_b}m^2|b_m|^2.
$$

Using $P-yQ$ in place of $P/Q-y$ makes the residual linear in the
coefficients. The factor $m^2$ penalizes higher powers more strongly.
The parameter $\lambda$ sets the overall penalty and $w_b$ controls
the relative penalty on the denominator. The constant $a_0$ is
unpenalized. Setting $\lambda=0$ gives an unregularized fit.
Restoring the original scales gives the continued value and its
derivative,

$$
R(z)=s_y\frac{P(z/s_x)}{Q(z/s_x)},\qquad
R'(z)=\frac{s_y}{s_x}\frac{P'Q-PQ'}{Q^2}(z/s_x).
$$
