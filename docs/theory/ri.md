# Resolution of identity

Calculations of exact exchange and electron correlation require matrix
elements of the Coulomb interaction between two electrons. A basis of
$N$ orbitals gives $O(N^2)$ possible orbital products and hence
$O(N^4)$ two-electron integrals, which can be prohibitively expensive
to evaluate and store even for moderately sized systems. The resolution
of identity (RI), also called density fitting, reduces this cost by
expanding the products in a smaller auxiliary basis with a controllable
fitting error {cite:p}`RenX12`.

## Basic idea

In quantum chemistry and computational physics,
the evaluation of quantities such as the exchange energy involves **electron repulsion integrals** (ERIs) of the form
{cite:p}`SzaboA96{p. 67}`[^szabo-orbital-notation]

$$
\langle ac|\hat v|bd\rangle = (ab|cd)
=\iint d\mathbf r\,d\mathbf r'\,
\frac{\varphi_a^*(\mathbf r)\varphi_b(\mathbf r)\,
      \varphi_c^*(\mathbf r')\varphi_d(\mathbf r')}
     {|\mathbf r-\mathbf r'|}.
$$ (four-center-eri)
The four orbitals in Eq. {eq}`four-center-eri` enter as two products,
one at $\mathbf r$ and the other at $\mathbf r'$.
We call each such product an **orbital pair density**, defined as

$$
\rho_{ab}(\mathbf r) = \varphi^*_a(\mathbf r) \varphi_b(\mathbf r).
$$ (pair-density)
Since $\rho_{ab}=\rho^*_{ba}$, the ERI can be viewed as the Coulomb matrix element between two pair densities,

$$
\langle ac|\hat v|bd\rangle
=\iint d\mathbf r\,d\mathbf r'\,
\frac{\rho^*_{ba}(\mathbf r) \rho_{cd}(\mathbf r')}
     {|\mathbf r-\mathbf r'|}
= (\rho_{ba}|\rho_{cd}).
$$

Like the orbitals themselves, each product $\rho_{ab}$ depends on a
single position $\mathbf r$. A complete one-electron basis can therefore
represent every $\rho_{ab}$, and the set of all products is **overcomplete**
{cite:p}`GoerlingA08`. Consider, for example, a real-space grid of
$N$ points with basis functions $g_i(\mathbf r_j)=\delta_{ij}$.
Their pointwise products satisfy $g_i g_j=\delta_{ij}g_i$, so the
same $N$ functions represent all $N^2$ products exactly on the grid.
In a finite AO basis, products of nonoverlapping orbitals vanish.
Many of the remaining products are nearly linearly dependent,
particularly as the one-electron basis approaches completeness.

RI exploits this redundancy by approximating each product with a
set of auxiliary basis functions (ABFs) $P_\mu$,

$$
\rho_{ab}(\mathbf r)\simeq\tilde\rho_{ab}(\mathbf r)
=\sum_\mu C^\mu_{ab}P_\mu(\mathbf r).
$$
With $C_{ab}$ the vector of **RI coefficients** and
$V_{\mu\nu}=(P_\mu|P_\nu)$ the Coulomb matrix in the auxiliary basis,
the ERI is approximated as

$$
(ab|cd)\simeq(\tilde\rho_{ba}|\tilde\rho_{cd})
=\sum_{\mu\nu}C^{\mu*}_{ba}V_{\mu\nu}C^\nu_{cd}
=C_{ba}^{\dagger} V C_{cd}.
$$ (eri-ri-general)
In an atom-centered basis, the four orbitals in an ERI may be centered on four different atoms.
Within RI, these **four-center integrals** can be evaluated from the RI coefficients and the two-center Coulomb integrals $V_{\mu\nu}$.
With a fixed basis per atom, the number of ABFs $N_{\rm aux}$ grows approximately linearly with
$N$. The full coefficient array then has $O(N^2N_{\rm aux})=O(N^3)$
entries and the Coulomb matrix has $O(N_{\rm aux}^2)$ entries.

## Determination of the RI coefficients

With a finite auxiliary basis, we cannot in general reproduce the orbital product $\rho_{ab}$ exactly.
Once the one-electron and auxiliary bases are fixed,
the residual $\delta\rho_{ab}=\rho_{ab}-\tilde\rho_{ab}$ depends only on the RI coefficients.
To find the optimal coefficients, we need to quantify the fitting error in terms of the residual.

For this purpose, we introduce a metric $M$ and define the corresponding inner product of two functions $f$ and $g$ as

$$
\langle f,g\rangle_M :=
\iint d\mathbf r\,d\mathbf r' f^*(\mathbf r) M(\mathbf r, \mathbf r') g(\mathbf r').
$$
The RI coefficients are chosen to minimize the squared norm of the residual,
$\langle\delta\rho_{ab},\delta\rho_{ab}\rangle_M$.
Consider a variation of a single RI coefficient
$C^\mu_{ab} \to C^\mu_{ab} + t z$, where $t$ is real and $z$ is an arbitrary complex number.
The corresponding variation of the residual is
$\delta\rho_{ab} \to \delta\rho_{ab} - t z P_\mu$.
At the minimum, the squared norm of the residual must be
stationary with respect to $t$ at $t=0$, i.e.,

$$
\begin{aligned}
0
=& \left.\frac{d}{dt}
   \langle \delta\rho_{ab} - t z P_\mu,
           \delta\rho_{ab} - t z P_\mu \rangle_M
   \right|_{t=0} \\
=& -z^* \langle P_\mu, \delta\rho_{ab} \rangle_M
   -z \langle \delta\rho_{ab}, P_\mu \rangle_M \\
=& -2 \operatorname{Re}
   \left[ z^* \langle P_\mu, \delta\rho_{ab} \rangle_M \right].
\end{aligned}
$$
Since $z$ and the index $\mu$ are arbitrary, the residual must be
orthogonal to every auxiliary function included in the fit, i.e.,

$$
\langle P_\mu,\delta\rho_{ab}\rangle_M = \langle P_\mu,\rho_{ab}- \sum_\nu C^\nu_{ab} P_\nu \rangle_M = 0,
$$
which gives the linear equations

$$
\sum_\nu\langle P_\mu,P_\nu\rangle_M C^\nu_{ab}
=\langle P_\mu,\rho_{ab}\rangle_M.
$$ (ri-coeff)
Each integral on the right involves two orbitals and one ABF.
Thus we need only two- and three-center integrals,
which are easier to evaluate than four-center integrals.
With the coefficients obtained from Eq. {eq}`ri-coeff`,
the error in the inner product reads

$$
\begin{aligned}
\delta \langle \rho_{ab}, \rho_{cd}\rangle_M :=&
\langle \rho_{ab}, \rho_{cd}\rangle_M - \langle \tilde\rho_{ab}, \tilde\rho_{cd}\rangle_M \\
=& 
\langle \tilde\rho_{ab} + \delta\rho_{ab}, \tilde\rho_{cd} + \delta\rho_{cd}\rangle_M - \langle \tilde\rho_{ab}, \tilde\rho_{cd}\rangle_M \\
=&
\underbrace{\langle \tilde\rho_{ab}, \delta\rho_{cd}\rangle_M}_{0} + 
\underbrace{\langle \delta\rho_{ab}, \tilde\rho_{cd}\rangle_M}_{0} + 
\langle \delta\rho_{ab}, \delta\rho_{cd}\rangle_M \\
=&
\langle \delta\rho_{ab}, \delta\rho_{cd}\rangle_M.
\end{aligned}
$$ (ri-error-general-metric)
Both cross terms vanish due to the orthogonality condition derived above, since each fitted product is a linear combination of the auxiliary functions.
Therefore, the inner product error is quadratic in the residuals.

Two kinds of metrics are commonly used in RI {cite:p}`RenX12`.
The overlap metric, $M_S(\mathbf r, \mathbf r') = \delta(\mathbf r - \mathbf r')$,
leads to the ordinary inner product

$$
\langle f,g\rangle_S = \int d\mathbf r\,f^*(\mathbf r) g(\mathbf r) = \langle f | g\rangle.
$$
With the overlap matrix of auxiliary functions

$$
S_{\mu\nu}= \langle P_\mu | P_\nu\rangle,
$$
solving Eq. {eq}`ri-coeff` gives

$$
C^{\mu}_{ab} = \sum_{\nu} S^{-1}_{\mu\nu} \langle P_\nu | \rho_{ab}\rangle.
$$
Substituting these coefficients into Eq. {eq}`eri-ri-general`
and using the Hermiticity of $S$ gives

$$
\begin{aligned}
(ab|cd) \simeq&
\sum_{\mu\mu'\nu\nu'} \langle \rho_{ba} | P_{\mu'} \rangle S^{-1}_{\mu'\mu}
V_{\mu\nu}
S^{-1}_{\nu\nu'} \langle P_{\nu'} | \rho_{cd}\rangle
:= (ab|cd)_{\rm RI\text{-}SVS}.
\end{aligned}
$$
We refer to this formalism as **RI-SVS**, reflecting the matrix product $S^{-1}VS^{-1}$.

The other common choice is the Coulomb metric, $\langle f,g\rangle_V=(f|g)$.
In this case, Eq. {eq}`ri-coeff` gives

$$
C^{\mu}_{ab} = \sum_{\nu} V^{-1}_{\mu\nu} (P_\nu | \rho_{ab}).
$$
The approximate ERI is then given by

$$
\begin{aligned}
(ab|cd) \simeq&
\sum_{\mu\mu'\nu\nu'} ( \rho_{ba} | P_{\mu'} ) V^{-1}_{\mu'\mu}
V_{\mu\nu}
V^{-1}_{\nu\nu'} ( P_{\nu'} | \rho_{cd}) \\
=&\sum_{\nu\nu'} ( \rho_{ba} | P_{\nu} ) V^{-1}_{\nu\nu'} ( P_{\nu'} | \rho_{cd}) := (ab|cd)_{\rm RI\text{-}V}.
\end{aligned}
$$
The resulting expression is simpler than that in RI-SVS.
Since the three-center integrals are now coupled by $V^{-1}$ alone,
we call this formalism **RI-V**.

The advantage of RI-V is that the error in the ERI is quadratic
in the fitting residuals.
This can be seen directly by setting $M=V$ in Eq. {eq}`ri-error-general-metric`:

$$
\delta (ab|cd)
= (ab|cd)-(ab|cd)_{\rm RI\text{-}V}
= (\delta\rho_{ba}|\delta\rho_{cd}).
$$
In RI-SVS, on the other hand,
orthogonality in the overlap metric, $\langle P_\mu|\delta\rho_{ab}\rangle=0$, does not imply $(P_\mu|\delta\rho_{ab})=0$.
Terms linear in the residuals can therefore contribute to the error in the ERI.

## Local approximation to RI-V

The use of the Coulomb metric in RI-V ensures that the error in the ERIs is quadratic in the fitting residuals.
However, the Coulomb potential of an orbital product extends beyond the region where the orbitals overlap.
As a result, RI coefficients on distant atoms can be nonzero even when the product is localized.
The number of coefficients required for each orbital pair can therefore grow with the system size.
Consequently, the storage of RI coefficients formally scales as $O(N^3)$,
while the direct evaluation of all approximate ERIs via Eq. {eq}`eri-ri-general` scales as $O(N^6)$,
which can be reduced to $O(N^5)$ by reordering the tensor contractions.[^ri-scaling]
At fixed atomic density and NAO cutoff radii,
the number of overlapping orbital pairs grows only linearly with $N$.
Even when this locality is exploited, the storage and computational costs still scale as $O(N^2)$ and $O(N^3)$, respectively.

To reduce the computational cost, a local approximation can be introduced within the Coulomb metric.
Localized RI (LRI) retains the Coulomb metric but solves the fitting equations
for each orbital pair using only the ABFs on its two centers {cite:p}`IhrigAC15`.
For an orbital pair $ab$, let $\mathcal P_{ab}$ denote the set of indices of the ABFs centered on either of the atoms hosting $a$ and $b$.
The expansion of the pair density then reads

$$
\tilde\rho_{ab}(\mathbf r)
=\sum_{\mu\in\mathcal P_{ab}} C^\mu_{ab}P_\mu(\mathbf r).
$$
Following the same minimization procedure as in RI-V, we obtain

$$
\forall \mu\in \mathcal P_{ab}: 0= ( P_{\mu} | \delta\rho_{ab} ) = ( P_{\mu} | \rho_{ab} ) - \sum_{\nu\in \mathcal P_{ab}} V_{\mu\nu} C^{\nu}_{ab}.
$$
If we denote the inverse of the local Coulomb matrix by

$$
L_{ab} = [V_{\mu\nu}]^{-1}_{\mu,\nu \in \mathcal P_{ab}},
$$
we have
$$
C^\mu_{ab}=
\begin{cases}
\displaystyle\sum_{\nu\in\mathcal P_{ab}}
(L_{ab})_{\mu\nu}(P_\nu|\rho_{ab}),
&\mu\in\mathcal P_{ab},\\
0,&\text{otherwise}.
\end{cases}
$$
For on-site products, we split each fitted coefficient equally
between the two orbital-center contributions.

For a fixed number of basis functions per atom,
the size of each fit is independent of the total number of atoms.
Combined with the locality of NAOs, this reduces the storage of RI coefficients to $O(N)$
and the cost of evaluating all nonvanishing approximate ERIs to $O(N^2)$.
The $O(N^2)$ scaling arises because the Coulomb interaction still
couples fitted pair densities on distant atoms.

Since $\mathcal P_{ba}=\mathcal P_{ab}$, we have $L_{ba}=L_{ab}$.
Substituting the local coefficients into Eq. {eq}`eri-ri-general` and using the Hermiticity of $L_{ab}$, we obtain

$$
\begin{aligned}
(ab|cd)\,\simeq& \sum_{\mu\in\mathcal P_{ab}} \sum_{\nu\in\mathcal P_{cd}} C^{\mu*}_{ba}V_{\mu\nu}C^\nu_{cd}\\
=&
\sum_{\substack{\mu,\mu'\in\mathcal P_{ab}\\
                 \nu,\nu'\in\mathcal P_{cd}}}
(\rho_{ba}|P_{\mu'}) (L_{ab})_{\mu'\mu}
V_{\mu\nu}
(L_{cd})_{\nu\nu'} (P_{\nu'}|\rho_{cd})\\
:=&(ab|cd)_{\rm RI\text{-}LVL}.
\end{aligned}
$$
The resulting $L_{ab} V L_{cd}$ structure gives this approximation
its name, **RI-LVL** {cite:p}`IhrigAC15`.

Unlike in RI-V, the fitting residual in RI-LVL is guaranteed to be
orthogonal only to the ABFs on the centers of the corresponding orbital pair.
Consider, for example, one of the cross terms in Eq. {eq}`ri-error-general-metric`,

$$
\begin{aligned}
(\delta\rho_{ba}|\tilde\rho_{cd})
=&\sum_{\nu\in\mathcal P_{cd}}
C^\nu_{cd}(\delta\rho_{ba}|P_\nu)\\
=&\sum_{\nu\in\mathcal P_{cd}\setminus\mathcal P_{ab}}
C^\nu_{cd}(\delta\rho_{ba}|P_\nu).
\end{aligned}
$$
The same argument applies to the other cross term.
In RI-V, all orbital pairs are fitted in the same global auxiliary space,
ensuring that both cross terms vanish.
In RI-LVL, by contrast, the auxiliary space depends on the atomic centers of each orbital pair.
The quadratic error property is therefore guaranteed
only when the two orbital pairs reside on the same set of atomic centers,
i.e., $\mathcal P_{ab}=\mathcal P_{cd}$.
Otherwise, the error in the ERIs can contain terms linear in the fitting residuals.
This raises a natural question:
can the linear error terms be suppressed without sacrificing the computational advantages of RI-LVL?
This remains an active area of research.


[^szabo-orbital-notation]: Szabo and Ostlund use angle brackets for integrals
    over spin orbitals and parentheses for those over spatial orbitals
    (see their Table 2.2). Here we use spatial orbitals in both notations.
[^ri-scaling]: Constructing the intermediate $D^\mu_{cd}=\sum_\nu V_{\mu\nu}C^\nu_{cd}$ costs $O(N^4)$.
    Reusing this intermediate for all orbital pairs $ab$, the remaining
    contraction $\sum_\mu C^{\mu*}_{ba}D^\mu_{cd}$ costs $O(N^5)$.
    When NAO locality is exploited, both contractions cost $O(N^3)$.
