# Quasiparticle self-consistent GW

In one-shot GW, the mean-field
orbitals and energies used to construct $G^0$ and $W^0$ remain
fixed. Quasiparticle self-consistent GW (QSGW) updates both by
replacing the frequency-dependent self-energy with a static Hermitian
exchange-correlation potential {cite:p}`KotaniS07,JiaB26`.
Diagonalizing the resulting Hamiltonian gives the orbitals and
energies for the next iteration.

## Static correlation potential

The exchange self-energy is already static. The remaining task is to
construct a static correlation potential $V^c$ from the dynamical
correlation self-energy $\Sigma^{\rm c}_t$. At iteration $t$, the
current orbitals and energies determine the Green's function and
the screened interaction that enter $\Sigma^{\rm c}_t$.
For each wave vector, the matrix elements can be expressed in the
current eigenbasis or in the initial Kohn–Sham basis {cite:p}`JiaB26`.
In the fixed-basis formulation considered here, they are

$$
\Sigma^{\rm c}_{nm}(i\omega_\ell)
=\langle\psi_n^{(0)}|\Sigma^{\rm c}_t(i\omega_\ell)|\psi_m^{(0)}\rangle.
$$

The basis states $\psi_n^{(0)}$ remain fixed throughout the cycle.
The energy assigned to row $n$, however, is the current eigenvalue
with the same band index, measured from the current Fermi energy.
Denoting analytic continuation by
$\mathcal A$, define

$$
P_{nm}(z)=\mathcal{A}\{\Sigma^{\rm c}_{nm}(i\omega_\ell)\}(z),\qquad
e_n=\epsilon_n^{(t)}-E_F^{(t)}.
$$

At a given positive imaginary frequency, the self-energy matrix need
not be Hermitian. The elements $P_{nm}$ and $P_{mn}$ are therefore
continued separately. At a real energy $E$ relative to $E_F^{(t)}$,
the Hermitian part of the continued matrix is

$$
H_{nm}(E)=\frac{P_{nm}(E)+P_{mn}(E)^*}{2}.
$$

For a diagonal element, $H_{nn}(e_n)=\operatorname{Re}P_{nn}(e_n)$.
For an off-diagonal pair, evaluating each row at its own energy would
give $H_{nm}(e_n)$ and $H_{mn}(e_m)$. These are generally not complex
conjugates when $e_n\ne e_m$. Two common prescriptions use the same
energies for both elements {cite:p}`KotaniS07,JiaB26`,

$$
V^{c,A}_{nm}=\frac{H_{nm}(e_n)+H_{nm}(e_m)}2,
\qquad
V^{c,B}_{nm}=\begin{cases}H_{nn}(e_n),&n=m,\\H_{nm}(0),&n\ne m.\end{cases}
$$

**Mode A** averages the Hermitian part at the two state energies.
**Mode B** evaluates all off-diagonal elements at the Fermi energy,
which corresponds to $E=0$. Both give $V^c_{mn}=(V^c_{nm})^*$.

An exact analytic continuation commutes with a frequency-independent
basis rotation. Constructing the static potential is a separate step.
For example, a rotation can mix diagonal and off-diagonal elements,
which Mode B evaluates at different energies. Applying Mode B in the
current eigenbasis and rotating back can therefore give a different
potential from applying it directly in the fixed basis.

## Hamiltonian update

Replacing the DFT exchange-correlation potential by the static exchange
and correlation operators gives the effective Hamiltonian

$$
H_{\rm eff}=H_{\rm DFT}-V_{\rm xc}+\Sigma^{\rm x}+V^c+\Delta V_{\rm H},
$$

where $H_{\rm DFT}$ and $V_{\rm xc}$ refer to the initial Kohn–Sham
calculation. The change in the Hartree potential is
$\Delta V_{\rm H}=V_{\rm H}[D_t-D_{\rm DFT}]$, with $D_t$ and
$D_{\rm DFT}$ the current and initial density matrices.
Holding the Hartree potential at its initial value, as in
{cite:t}`JiaB26`, amounts to setting $\Delta V_{\rm H}=0$.

Diagonalizing $H_{\rm eff}$ gives the orbitals and energies for the
next iteration. The occupied states determine the new density matrix
and hence exchange. Both occupied and empty states enter
the response that determines
$W$. At self-consistency the resulting static potential reproduces
the Hamiltonian from which these states were obtained.
This Hamiltonian describes the mixing of quasiparticle states through
the off-diagonal elements of the potential. Satellite peaks in the
spectral function arise from the frequency dependence of the
self-energy and are absent from this static description.

### High-energy subspace truncation

In localized atomic-orbital calculations, high-lying virtual states are
discretized continuum-like combinations whose static correlation
matrix elements can suffer from basis incompleteness and analytic-continuation
sensitivity. To decouple those states from the low-energy active window
without reducing the complete fixed basis dimension $N$, the shifted-reference
truncation replaces each spin and wave-vector block of a candidate
Hamiltonian $H$ by

$$
\mathcal{C}(H) = P H P + Q(H_{\rm DFT} + \Delta I)Q,
$$

where $P$ projects onto the leading

$$
d = N_{\rm occ} + \min(N - N_{\rm occ},\, k_{\rm keep})
$$

initial Kohn–Sham states, $N_{\rm occ}$ counts the current eigenvalues
strictly below $E_F^{(t)}$, $k_{\rm keep} \ge 0$ is the number of retained
unoccupied states (`10` by default), $Q = I - P$, and $\Delta$ is a constant
energy shift (`2 eV` by default). Applying $\mathcal{C}$ when assembling
each update and again after Hamiltonian mixing keeps the excluded block
diagonal at $H_{\rm DFT} + \Delta I$ with zero coupling to the active
subspace throughout the cycle while retaining all $N$ states for subsequent
response and self-energy sums.
