# Quasiparticle energy from GW method

Quasiparticle energies describe the addition or removal of an electron.
The self-energy accounts for the interaction of the added electron or
hole with the rest of the system. Neglecting vertex corrections gives
the GW approximation $\Sigma=iGW$ in real time, where $G$ is the
one-particle Green's function and $W$ is the screened Coulomb
interaction {cite:p}`HedinL65,AryasetiawanF98`.

## Correlation self-energy

In one-shot GW ($G^0W^0$), both the noninteracting Green's function
$G^0$ and the screened interaction $W^0$ are constructed from the
same mean-field orbitals and energies {cite:p}`ZhangMY26,GongH26`.
Writing $W^0=V+W^{\rm c}$ separates the self-energy into the static
exchange term $\Sigma^{\rm x}$ and the frequency-dependent
correlation term $\Sigma^{\rm c}$.

In the space-time method, the
independent-particle response
is even in frequency for a time-reversal invariant reference.
Since the bare Coulomb interaction is static, the
screening equation
preserves this symmetry. After the
inverse lattice transform,
$W^{\rm c}(\mathbf R,i\omega)$ is therefore still even in $\omega$,
and the inverse frequency transform reduces to a cosine integral,

$$
W^{\rm c}(\mathbf R,\tau)=\frac{1}{\pi}
\int_0^\infty d\omega\,\cos(\omega\tau) W^{\rm c}(\mathbf R,i\omega).
$$

In imaginary time, the frequency convolution in GW reduces to a
product. For two positions $1$ and $2$,
$\Sigma^{\rm c}(1,2;\tau)=-G^0(1,2;\tau)W^{\rm c}(1,2;\tau)$.
In the NAO basis, two RI coefficients connect the orbitals to the
auxiliary functions, as in the
exchange matrix.
Replacing the density matrix by $G^0(\tau)$ and the bare Coulomb
interaction by $W^{\rm c}(\tau)$ gives {cite:p}`ZhangMY26`

$$
\Sigma^{\rm c}_{ab,\sigma}(\tau)\simeq
-\sum_{cd}\sum_{\mu\nu}
C^\mu_{ac}\,G^0_{cd,\sigma}(\tau)\,W^{\rm c}_{\mu\nu}(\tau)\,C^\nu_{bd}.
$$

To obtain the band matrix $\Sigma^{\rm c}_{nm}(\mathbf k,i\omega)$,
the self-energy is Fourier transformed over lattice vectors and
imaginary time, then projected onto the mean-field states.
The positive- and negative-time branches of $G^0$ contain different
states. Consequently, even a diagonal element of $\Sigma^{\rm c}$ can
have an odd part in time. With
$\Sigma_\pm(\tau)=[\Sigma^{\rm c}(\tau)\pm\Sigma^{\rm c}(-\tau)]/2$,
the transform back to imaginary frequency is

$$
\Sigma^{\rm c}(i\omega)=2\int_0^\infty d\tau\,
\left[\cos(\omega\tau)\Sigma_+(\tau)
+i\sin(\omega\tau)\Sigma_-(\tau)\right].
$$

## Quasiparticle equation

A quasiparticle gives rise to a peak in the spectral function. The
real part of the self-energy shifts the peak, while its imaginary
part controls the width and hence the quasiparticle lifetime
{cite:p}`AryasetiawanF98`. For a narrow, isolated peak, the energy
is well approximated by the zero of the real part of the inverse
Green's function. For a mean-field state of energy $\epsilon$,
neglecting off-diagonal matrix elements gives

$$
G^{-1}(E)=E-\epsilon+v_{\rm xc}-\Sigma^{\rm x}-\Sigma^{\rm c}(E-E_F).
$$

All matrix elements refer to the same state. The mean-field
exchange-correlation potential $v_{\rm xc}$ is removed from $\epsilon$
to avoid counting it again in the self-energy. The frequency argument
of $\Sigma^{\rm c}$ is measured from the mean-field Fermi energy $E_F$.
The imaginary-frequency samples of $\Sigma^{\rm c}$ are
analytically continued to the real axis,
while the static exchange term needs no continuation. The condition
$\operatorname{Re}G^{-1}(E^{\rm QP})=0$ then gives the quasiparticle
equation

$$
E^{\rm QP}=\epsilon-v_{\rm xc}+\Sigma^{\rm x}
+\operatorname{Re}\Sigma^{\rm c}(E^{\rm QP}-E_F).
$$

The energy dependence of $\Sigma^{\rm c}$ makes this equation
nonlinear even with $G^0$ and $W^0$ held fixed. A first-order
expansion about $\epsilon-E_F$ gives the linearized quasiparticle
equation,

$$
\begin{aligned}
E^{\rm QP}&\simeq\epsilon+Z\left[\Sigma^{\rm x}
+\operatorname{Re}\Sigma^{\rm c}(\epsilon-E_F)-v_{\rm xc}\right],\\
Z&=\left[1-\left.\frac{\partial\operatorname{Re}\Sigma^{\rm c}(E)}
{\partial E}\right|_{E=\epsilon-E_F}\right]^{-1}.
\end{aligned}
$$

The renormalization factor $Z$ accounts for the slope of the
self-energy at the mean-field energy. To see its effect, write the
energy correction as
$\Delta\Sigma(E)=\Sigma^{\rm x}+\operatorname{Re}\Sigma^{\rm c}(E-E_F)-v_{\rm xc}$.
The quasiparticle energy is given by the intersection of
$\Delta\Sigma(E)$ with the line $E-\epsilon$. Linearization replaces
the curve by its tangent at $E=\epsilon$.

```{figure} ../assets/theory_qp.png
:name: quasiparticle-intersections
:alt: The tangent to the self-energy correction at the mean-field energy intersects the diagonal at a smaller energy shift than the full curve.
:width: 94%

Graphical solution of the quasiparticle equation for a model with
one pole. In units of an energy $\Lambda>0$, the shift is
$x=(E-\epsilon)/\Lambda$ and the correction is
$\Delta\Sigma(E)/\Lambda=1/(1+x)$. The positive solution is
$x=(\sqrt{5}-1)/2\simeq0.618$. The tangent gives $x=0.5$.
```

For a static self-energy the slope vanishes, $Z=1$, and the linearized
and nonlinear equations give the same energy.
Both equations neglect off-diagonal self-energy matrix elements,
which can mix nearly degenerate states.
Quasiparticle self-consistent GW
retains these elements in a static Hermitian potential.
