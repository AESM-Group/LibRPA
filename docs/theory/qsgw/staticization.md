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

## Active window under the shifted-reference cut

For a live spectrum $\{\epsilon_i\}_{i=0}^{N-1}$ with Fermi energy $E_F$, let
$N_{\mathrm{occ}} = |\{i : \epsilon_i < E_F\}| \in [0, N]$ and let
$k = \texttt{qsgw\_unoccupied\_keep} \ge 0$ be the requested number of retained
unoccupied bands. The shifted-reference cut (`qsgw_cut_mode = 1`) retains the
leading square block of dimension

$$
d = N_{\mathrm{occ}} + \min(N - N_{\mathrm{occ}},\, k) \in [0, N].
$$

Because $0 \le N - N_{\mathrm{occ}} \le N$, subtracting $N_{\mathrm{occ}}$
from $N$ before taking the minimum avoids signed-integer overflow even when
$k = \texttt{INT\_MAX}$. For $d = N$, the excluded index set $\{d, \dots, N-1\}$
is empty, so the cut leaves every entry of the effective Hamiltonian unchanged.
For $d < N$, the cut replaces every entry with $\max(i,j) \ge d$ by
$\delta_{ij}(H^{(0)}_{ii} + \Delta_{\mathrm{cut}})$, independently of
$V^c_{ij}$. When full pre-cut matrix traces are not requested, static
continuation therefore fits only the $d \times d$ active block while keeping
complete input validation over all $N \times N$ elements.
