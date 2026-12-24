# Notation

The indices distinguish quantities that share a symbol. For example,
$D^{ab}_\sigma$ is a density matrix coefficient in the orbital basis,
while $D^\mu_{\sigma nm}$ is a transition density coefficient in the
auxiliary basis.

## Lattice and Brillouin zone

| Symbol | Definition |
| :--- | :--- |
| $\mathbf r$ | Position in real space |
| $\mathbf a_\alpha$, $\mathbf b_\alpha$ | Primitive direct and reciprocal lattice vectors, with $\mathbf a_\alpha\cdot\mathbf b_\beta=2\pi\delta_{\alpha\beta}$ |
| $A$, $B$ | Matrices of direct and reciprocal lattice vectors arranged in columns, $B=2\pi A^{-{\rm T}}$ |
| $\mathbf R$, $\mathbf T$ | Bravais lattice translations |
| $\mathbf L$ | Born–von Karman supercell translation |
| $\boldsymbol\tau_I$ | Position of atom $I$ in the reference cell |
| $\Omega$ | Volume of the primitive cell |
| $\mathbf k$, $\mathbf q$ | Wave vector of a Bloch state and momentum transfer |
| $\mathbf G$ | Reciprocal lattice vector |
| $\mathbf K$, $\mathbf Q$ | Representatives of $\mathbf k$- and $\mathbf q$-point stars in the irreducible Brillouin zone (IBZ) |
| $\star(\mathbf K)$, $\star(\mathbf Q)$ | Stars of symmetry-equivalent wave vectors |
| $N_k$, $N_q$ | Numbers of points on the full $\mathbf k$ and $\mathbf q$ meshes |
| $\lvert\star(\mathbf K)\rvert$, $\lvert\star(\mathbf Q)\rvert$ | Numbers of distinct mesh points in the two stars |
| $w_{\mathbf k}$, $w_{\mathbf q}$ | Integration weights on the full uniform meshes, $1/N_k$ and $1/N_q$ |
| $w_{\mathbf K}$, $w_{\mathbf Q}$ | Integration weights on the irreducible meshes, $\lvert\star(\mathbf K)\rvert/N_k$ and $\lvert\star(\mathbf Q)\rvert/N_q$ |
| $\alpha$, $\beta$ | Cartesian components or lattice-vector indices, depending on context |

## Crystal symmetry

| Symbol | Definition |
| :--- | :--- |
| $g=\{W\vert\mathbf t\}$ | Spatial symmetry operation taking $\mathbf r$ to $W\mathbf r+\mathbf t$ |
| $\mathcal G$, $\mathcal G_{\mathbf K}$ | Group of spatial symmetries under consideration and the little group of $\mathbf K$ |
| $\mathbf L_I$ | Cell shift of atom $I$ under $g$, as in Eq. {eq}`symmetry-atom-map` |
| $T_I$, $T_I^{\rm aux}$ | Atomic rotation matrices for NAOs and ABFs, respectively |
| $M(g,\mathbf k)$, $M^{\rm aux}(g,\mathbf q)$ | Transformation matrices of NAO and ABF Bloch sums under $g$ |
| $\hat\Theta$, $\mathcal K$ | Time-reversal and complex-conjugation operators |

## Orbitals and auxiliary functions

| Symbol | Definition |
| :--- | :--- |
| $I$, $J$ | Atom indices |
| $i$, $j$ | Indices of numerical atomic orbitals (NAOs) on their respective atoms |
| $a=(I,i)$, $b=(J,j)$ | Combined atom and orbital indices. In real-space sums, $a,b,c,d$ include the cell unless it is written separately. |
| $\varphi_{Ii\mathbf R}$, $\varphi_{a\mathbf k}$ | Numerical atomic orbital in cell $\mathbf R$ and its Bloch sum |
| $Y_{lm}$, $\mathcal Y_{lm}$ | Spherical harmonic and its real counterpart when the two bases are distinguished |
| $c^a_{n\sigma}(\mathbf k)$ | Coefficient of $\varphi_{a\mathbf k}$ in the Bloch state $\psi_{n\mathbf k\sigma}$ |
| $S_{ab}(\mathbf k)$ | Overlap of two Bloch sums |
| $H_{ab}(\mathbf k)$ | Mean-field Hamiltonian matrix element between two Bloch sums |
| $P_\mu$, $P_\nu$ | Atom-centered auxiliary basis functions (ABFs) |
| $P_{\mu\mathbf T}$ | Copy of $P_\mu$ in cell $\mathbf T$ |
| $P_{\mu\mathbf q}$ | Bloch sum of auxiliary function $P_\mu$ at momentum transfer $\mathbf q$ |
| $\rho_{ab}$ | Orbital product $\varphi_a^*\varphi_b$ |
| $N_{\rm aux}$ | Number of auxiliary functions per unit cell |
| $C^\mu_{ab}$, $C_{ab}$ | RI coefficient of $P_\mu$ in the fit of $\rho_{ab}$ and the vector of coefficients for the pair $ab$ |
| $C^{\mu\mathbf T}_{a\mathbf R,b\mathbf R'}$ | The same RI coefficient with the cells of the auxiliary function and the two orbitals shown explicitly |
| $C^\mu_{ab}(\mathbf k,\mathbf k')$ | RI coefficient of the Bloch orbital product $\varphi^*_{a\mathbf k}\varphi_{b\mathbf k'}$ in the auxiliary basis at momentum transfer $\mathbf k'-\mathbf k$ |
| $\tilde{C}^\mu_{ab}(\mathbf R)$ | Center-resolved RI-LVL coefficient on the center of $a$ for the orbital pair $a\mathbf 0,b\mathbf R$, as in Eq. {eq}`exx-ri-lvl-expansion` |
| $\tilde{C}^\mu_{ab}(\mathbf k)$ | Lattice Fourier transform of $\tilde C^\mu_{ab}(\mathbf R)$ with phase $e^{i\mathbf k\cdot\mathbf R}$ |
| $\overline C^\mu_{ab}(\mathbf R)$ | RI-LVL coefficient obtained by folding equivalent images into the Born–von Karman supercell, as in Eq. {eq}`rpa-ri-folded` |
| $\mathcal P_{ab}$ | Set of ABF indices on the two centers of orbital pair $ab$ |
| $D^{ab}_\sigma(\mathbf k)$ | Density matrix coefficient in the NAO Bloch basis, as in Eq. {eq}`exx-density-matrix-k` |
| $D^{ab}_\sigma(\mathbf R)$ | Coefficient of $\varphi_{a\mathbf 0}(\mathbf r)\varphi^*_{b\mathbf R}(\mathbf r')$ in the density matrix for spin $\sigma$ |

## One- and two-electron matrix elements

For two functions $f$ and $g$ of a single position, the overlap is
$\langle f|g\rangle=\int f^*(\mathbf r)g(\mathbf r)\,d\mathbf r$.
The integral operator $\hat v$ with kernel
$v(\mathbf r,\mathbf r')=1/|\mathbf r-\mathbf r'|$ maps $g$ to
its Coulomb potential. We write the Coulomb integral as

$$
(f|g)=\langle f|\hat v|g\rangle
=\iint d\mathbf r\,d\mathbf r'\,
f^*(\mathbf r)v(\mathbf r,\mathbf r')g(\mathbf r').
$$

For a one-electron state $\lvert a\rangle$, we have
$\langle\mathbf r|a\rangle=\varphi_a(\mathbf r)$. The two-electron
product state $\lvert ac\rangle$ has the wave function
$\langle\mathbf r,\mathbf r'|ac\rangle
=\varphi_a(\mathbf r)\varphi_c(\mathbf r')$.
Here $\hat v$ multiplies the wave function by $v(\mathbf r,\mathbf r')$.
When we write the electron repulsion integral (ERI) in parentheses,
we group the orbitals at each coordinate, with the orbital from the
bra first,

$$
\begin{aligned}
\langle ac|\hat v|bd\rangle
&=(ab|cd)=(\rho_{ba}|\rho_{cd})\\
&=\iint d\mathbf r\,d\mathbf r'\,
\varphi_a^*(\mathbf r)\varphi_b(\mathbf r)\,
v(\mathbf r,\mathbf r')\,
\varphi_c^*(\mathbf r')\varphi_d(\mathbf r').
\end{aligned}
$$

For example, the direct and exchange integrals are
$\langle ab|\hat v|ab\rangle=(aa|bb)$ and
$\langle ab|\hat v|ba\rangle=(ab|ba)$, respectively.

## Band states and transitions

| Symbol | Definition |
| :--- | :--- |
| $\psi_{n\mathbf k\sigma}$, $\epsilon_{n\mathbf k\sigma}$ | Bloch state and energy of band $n$ at $\mathbf k$ in spin channel $\sigma$. The spin index (also written $s$) is often implicit. |
| $u_{n\mathbf k}$ | Cell-periodic part of a Bloch state |
| $c_{n\sigma}(\mathbf k)$ | Column vector of NAO expansion coefficients of a Bloch state |
| $C(\mathbf k)$ | Matrix of band coefficients with bands in rows and orbitals in columns, $C_{na}(\mathbf k)=c_n^a(\mathbf k)$, suppressing spin |
| $\sigma$, $\bar\sigma$ | Spin channel and the opposite spin channel |
| $N_s$, $N_{\rm occ}$, $N_{\rm vir}$ | Numbers of explicitly represented spin channels, occupied bands, and empty bands |
| $\mu$, $e_{n\mathbf k\sigma}$ | Chemical potential and KS state energy relative to it, $e_{n\mathbf k\sigma}=\epsilon_{n\mathbf k\sigma}-\mu$ |
| $f_{n\mathbf k\sigma}$ | Occupation per spin state, $0\le f_{n\mathbf k\sigma}\le 1$ |
| $g_\sigma$ | Spin multiplicity, 1 for explicit spin channels and 2 for a single spin-degenerate channel |
| $\Delta$ | Energy of an occupied–empty transition, $\epsilon_{m\mathbf k'\sigma}-\epsilon_{n\mathbf k\sigma}>0$ |
| $v^\alpha_{mn}(\mathbf k)$ | Velocity matrix element $\langle\psi_{m\mathbf k}\vert v^\alpha\vert\psi_{n\mathbf k}\rangle$ along Cartesian direction $\alpha$ |
| $M_{nm}(\mathbf k,\mathbf q)$ | Overlap of the cell-periodic parts of Bloch states at $\mathbf k$ and $\mathbf k+\mathbf q$, as in Eq. {eq}`screened-transition-head` |
| $\rho_{n\mathbf k\sigma,m\mathbf k'\sigma}$ | Transition density $\psi^*_{n\mathbf k\sigma}\psi_{m\mathbf k'\sigma}$ |
| $D^\mu_{\sigma nm}(\mathbf k,\mathbf q)$ | Transition density coefficient for $\psi^*_{n\mathbf k\sigma}\psi_{m,\mathbf k+\mathbf q,\sigma}$ with the factor $1/N_k$ removed, as in Eq. {eq}`rpa-transition-density` |

## Response and screened interaction

| Symbol | Definition |
| :--- | :--- |
| $i\tau$, $i\omega$ | Imaginary time and imaginary frequency |
| $N_\tau$, $N_\omega$ | Numbers of positive imaginary-time nodes and imaginary-frequency nodes |
| $\gamma_{jl}$ | Cosine transformation weight from $i\tau_l$ to $i\omega_j$, as in Eq. {eq}`rpa-chi0-discrete` |
| $\xi_{lj}$ | Inverse cosine transformation weight from $i\omega_j$ to $i\tau_l$, as in Eq. {eq}`screened-wc-discrete` |
| $\lambda_{jl}$ | Sine transformation weight from $i\tau_l$ to $i\omega_j$, as in Eq. {eq}`gw-sigma-discrete` |
| $w_j^\omega$ | Weight at $\omega_j$ for integration over positive frequencies with measure $d\omega$ |
| $\hat\gamma_{0\sigma}$, $\hat\gamma_\sigma$ | One-particle density operators of the KS reference and the system under consideration, respectively |
| $\gamma_\sigma(\mathbf r,\mathbf r')$ | Real-space kernel of the one-particle density operator |
| $G^0$, $G$ | Noninteracting Green's function of the reference system and interacting Green's function |
| $g_{n\mathbf k\sigma}(i\tau)$ | Imaginary-time Green's function of a KS state, as in Eq. {eq}`rpa-green-band` |
| $G^0_{ab,\sigma}(\mathbf k,i\tau)$ | NAO expansion coefficient of the noninteracting Green's function at wave vector $\mathbf k$, as in Eq. {eq}`rpa-green-k` |
| $G^0_{ab,\sigma}(\mathbf R,i\tau)$ | NAO expansion coefficient of $G^0_\sigma$ for orbitals $a\mathbf 0$ and $b\mathbf R$, as in Eq. {eq}`rpa-green-nao` |
| $\chi_0$, $\chi^0$ | Independent-particle response |
| $\chi_{0,\mu\nu}(\mathbf R,i\tau)$ | Imaginary-time response coefficient for ABFs $\mu\mathbf 0$ and $\nu\mathbf R$, as in Eq. {eq}`rpa-chi0-cells` |
| $\chi_\lambda$ | Density response to an external potential with the Coulomb interaction scaled by $\lambda$ |
| $P_\lambda$ | Irreducible polarization function, the density response to the sum of the external and induced Hartree potentials |
| $f_{\rm xc}^\lambda$ | Exchange-correlation kernel at coupling strength $\lambda$ |
| $\Pi$, $\widetilde\Pi$ | $V\chi_0$ and its symmetrized form $V^{1/2}\chi_0 V^{1/2}$ |
| $\chi_d$ | Contribution to $\chi_0$ from transitions within the chosen subspace in constrained RPA |
| $V$, $V_{\mu\nu}(\mathbf q)$ | Bare Coulomb matrix and its elements in the auxiliary basis at momentum transfer $\mathbf q$ |
| $V_{\rm t}$ | Truncated Coulomb matrix |
| $\varepsilon$, $\tilde{\varepsilon}$ | Dielectric matrix $I-V\chi_0$ and its symmetrized form $I-V^{1/2}\chi_0 V^{1/2}$ |
| $h$, $\mathbf w$, $\mathcal B$ | Head, vertical wing, and body of the symmetrized dielectric matrix in the long-wavelength limit |
| $\varepsilon_{\rm M}$ | Macroscopic dielectric function including local-field effects |
| $W$, $W^{\rm c}$ | Screened Coulomb interaction and its induced part, $W^{\rm c}=W-V$ in the auxiliary basis |
| $W^0$ | RPA screened interaction constructed from $G^0$ in one-shot GW |
| $W_{\rm t}^{\rm c}$ | Correlation part of the screened interaction regularized using the truncated Coulomb matrix |
| $W_r$ | Partially screened interaction obtained with the response $\chi_0-\chi_d$ |
| $U$, $v$ | Matrix elements of $W_r$ and the bare Coulomb interaction in the model subspace |
| $E_{\rm c}^{\rm RPA}$ | RPA correlation energy per unit cell |

## Self-energy and quasiparticle energies

| Symbol | Definition |
| :--- | :--- |
| $z$ | Complex frequency, measured relative to $\mu$ for the one-particle Green's function and self-energy |
| $\Sigma^{\rm x}$, $\Sigma^{\rm c}$ | Exchange and correlation parts of the GW self-energy |
| $\Sigma^{\rm R}(\omega)$ | Retarded self-energy $\Sigma(\omega+i0^+)$ |
| $v_{\rm xc}$, $E^{\rm QP}$ | Diagonal matrix element of the mean-field exchange-correlation potential and quasiparticle energy |
| $\Delta\Sigma(E)$ | Energy-dependent correction $\Sigma^{\rm x}+\operatorname{Re}\Sigma^{\rm c}(E-\mu+i0^+)-v_{\rm xc}$ |
| $Z$ | Renormalization factor $[1-\Delta\Sigma'(\epsilon)]^{-1}$ in the linearized quasiparticle equation |
| $\psi_n^{(0)}$, $\epsilon_n^{(t)}$ | Initial Kohn–Sham basis state and eigenvalue at iteration $t$ of QSGW |
| $P_{nm}(z)$, $H_{nm}(E)$ | Continued correlation self-energy and its Hermitian part at real energy $E$, both in the initial Kohn–Sham basis |
| $V^{c,A}_{nm}$, $V^{c,B}_{nm}$ | Static correlation potentials in QSGW modes A and B |
| $H_{\rm eff}$, $\Delta V_{\rm H}$ | Effective QSGW Hamiltonian and change in the Hartree potential relative to the initial density |
