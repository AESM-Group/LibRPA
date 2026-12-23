# Exact exchange

## Fock exchange operator

For a periodic system, the total exchange energy per unit cell is obtained from
the diagonal matrix elements of the Fock or exact exchange (EXX) operator
$\hat\Sigma^{\rm x}_\sigma$,
$$
E_{\rm x}=\frac{1}{2 N_k}\sum_{\sigma n\mathbf k}
 f_{n\mathbf k\sigma}
\Sigma^{\rm x}_{nn,\sigma}(\mathbf k)
=\frac{1}{2 N_k}\sum_{\sigma n\mathbf k}
 f_{n\mathbf k\sigma}
 \langle\psi_{n\mathbf k\sigma}|\hat\Sigma^{\rm x}_\sigma|
 \psi_{n\mathbf k\sigma}\rangle.
$$ (exx-total-energy)
Here the Kohn–Sham (KS) orbitals $\psi_{n\mathbf k\sigma}$ are
normalized in a Born–von Karman supercell of $N_k$ unit cells.
The occupation number $f_{n\mathbf k\sigma}$ ranges
from 0 to 1, and the factor $1/2$ avoids double counting of electron
pairs.
The sum over $\sigma$ includes both spin channels, even when
they are degenerate.
In real space, the nonlocal exchange operator $\hat\Sigma^{\rm x}_\sigma$ is defined as
$$
\Sigma^{\rm x}_\sigma(\mathbf r,\mathbf r')
=- v(\mathbf r, \mathbf r')
\sum_{m\mathbf k'} f_{m\mathbf k'\sigma}\,
 \psi_{m\mathbf k'\sigma}(\mathbf r)
 \psi^*_{m\mathbf k'\sigma}(\mathbf r'),
$$
where $v(\mathbf r, \mathbf r') = 1/|\mathbf r-\mathbf r'|$ is the bare Coulomb interaction.
Projecting this expression onto the KS orbitals gives the exchange matrix element
$$
\begin{aligned}
\Sigma^{\rm x}_{nn',\sigma}(\mathbf k)
&=\langle\psi_{n\mathbf k\sigma}|\hat\Sigma^{\rm x}_\sigma|
  \psi_{n'\mathbf k\sigma}\rangle\\
&=-\sum_{m\mathbf k'}f_{m\mathbf k'\sigma}
  \langle n\mathbf k,m\mathbf k'|\hat v|
  m\mathbf k',n'\mathbf k\rangle_\sigma\\
&=-\sum_{m\mathbf k'}f_{m\mathbf k'\sigma}
  \iint d\mathbf r\,d\mathbf r'\,
  \frac{\psi^*_{n\mathbf k\sigma}(\mathbf r)
        \psi_{m\mathbf k'\sigma}(\mathbf r)
        \psi^*_{m\mathbf k'\sigma}(\mathbf r')
        \psi_{n'\mathbf k\sigma}(\mathbf r')}
       {|\mathbf r-\mathbf r'|}.
\end{aligned}
$$ (exx-ks)
Inserting the wave function expansion
$$
\psi_{n\mathbf k\sigma}(\mathbf r)
= \sum_{a} c^a_{n\sigma}(\mathbf k) \varphi_{a\mathbf k}(\mathbf r)
$$
leads to
$$
\begin{aligned}
\Sigma^{\rm x}_{nn',\sigma}(\mathbf k)
&=-\sum_{m\mathbf k'} f_{m\mathbf k'\sigma} \sum_{abcd}
  c^{a*}_{n\sigma}(\mathbf k)
  c^{b}_{m\sigma}(\mathbf k')
  c^{c*}_{m\sigma}(\mathbf k')
  c^{d}_{n'\sigma}(\mathbf k)
  \iint d\mathbf r\,d\mathbf r'\,
  \frac{\varphi^*_{a\mathbf k}(\mathbf r)
        \varphi_{b\mathbf k'}(\mathbf r)
        \varphi^*_{c\mathbf k'}(\mathbf r')
        \varphi_{d\mathbf k}(\mathbf r')}
       {|\mathbf r-\mathbf r'|} \\
&= -\sum_{ad}
  c^{a*}_{n\sigma}(\mathbf k)
  c^{d}_{n'\sigma}(\mathbf k)
  \sum_{bc} \sum_{m\mathbf k'} f_{m\mathbf k'\sigma}
  c^{b}_{m\sigma}(\mathbf k')
  c^{c*}_{m\sigma}(\mathbf k')
  \iint d\mathbf r\,d\mathbf r'\,
  \frac{\varphi^*_{a\mathbf k}(\mathbf r)
        \varphi_{b\mathbf k'}(\mathbf r)
        \varphi^*_{c\mathbf k'}(\mathbf r')
        \varphi_{d\mathbf k}(\mathbf r')}
       {|\mathbf r-\mathbf r'|} \\
&= -\sum_{ad}
  c^{a*}_{n\sigma}(\mathbf k)
  c^{d}_{n'\sigma}(\mathbf k)
  \sum_{bc} \sum_{\mathbf k'} D^{bc}_{\sigma}(\mathbf k')
  \iint d\mathbf r\,d\mathbf r'\,
  \frac{\varphi^*_{a\mathbf k}(\mathbf r)
        \varphi_{b\mathbf k'}(\mathbf r)
        \varphi^*_{c\mathbf k'}(\mathbf r')
        \varphi_{d\mathbf k}(\mathbf r')}
       {|\mathbf r-\mathbf r'|} \\
:&= \sum_{ad}
  c^{a*}_{n\sigma}(\mathbf k)
  c^{d}_{n'\sigma}(\mathbf k)
  \Sigma^{\rm x}_{ad,\sigma}(\mathbf k)
\end{aligned}
$$
where we use the definition of the density matrix
$$
D^{bc}_{\sigma}(\mathbf k) = \sum_{n} f_{n\mathbf k\sigma}
  c^{b}_{n\sigma}(\mathbf k)
  c^{c*}_{n\sigma}(\mathbf k),
$$ (exx-density-matrix-k)
and introduce the exchange operator in the one-electron basis
$$
\begin{aligned}
\Sigma^{\rm x}_{ad,\sigma}(\mathbf k) =&
  -\sum_{bc} \sum_{\mathbf k'} D^{bc}_{\sigma}(\mathbf k')
  \iint d\mathbf r\,d\mathbf r'\,
  \frac{\varphi^*_{a\mathbf k}(\mathbf r)
        \varphi_{b\mathbf k'}(\mathbf r)
        \varphi^*_{c\mathbf k'}(\mathbf r')
        \varphi_{d\mathbf k}(\mathbf r')}
       {|\mathbf r-\mathbf r'|} \\
=&
  -\sum_{bc} \sum_{\mathbf k'} D^{bc}_{\sigma}(\mathbf k')
  (a\mathbf k,b\mathbf k'|c\mathbf k',d\mathbf k).
\end{aligned}
$$ (exx-nao-k)

Defining the auxiliary Bloch sums with the same normalization
as the NAO Bloch sums,
$$
P_{\mu\mathbf q}(\mathbf r)
=\frac{1}{\sqrt{N_k}}\sum_{\mathbf T}
e^{i\mathbf q\cdot\mathbf T}P_{\mu\mathbf T}(\mathbf r),
$$
we write the resolution of identity (RI) expansion as
$$
\varphi^*_{c\mathbf k'}(\mathbf r) \varphi_{d\mathbf k}(\mathbf r)
\simeq \sum_{\mu} C^{\mu}_{cd}(\mathbf k', \mathbf k) P_{\mu,\mathbf k -\mathbf k'}(\mathbf r),
$$
and rewrite Eq. {eq}`exx-nao-k` as
$$
\begin{aligned}
\Sigma^{\rm x}_{ad,\sigma}(\mathbf k) \simeq&
  -\sum_{bc} \sum_{\mathbf q} D^{bc}_{\sigma}(\mathbf k - \mathbf q) \sum_{\mu\nu}
  C^{\mu*}_{ba}(\mathbf k - \mathbf q, \mathbf k)
  V_{\mu\nu}(\mathbf q)
  C^{\nu}_{cd}(\mathbf k - \mathbf q, \mathbf k)
\end{aligned}
$$  (exx-nao-k-ri)
where $V_{\mu\nu}(\mathbf q) = (\mu\mathbf q|\nu\mathbf q)$ and $\mathbf q = \mathbf k - \mathbf k'$.

## Real-space formalism

The reciprocal-space expression is straightforward to evaluate at any k-point.
However, the RI coefficients and the density matrix are generally much less sparse in reciprocal space than in real space,
making it difficult to exploit their sparsity to speed up the calculation.
We therefore turn to a real-space formulation of the exchange operator
{cite:p}`LevchenkoSV15,LinP21,KokottS24`.

We start again from Eq. {eq}`exx-nao-k`.
Recall that the Bloch sum for orbital $a$ is
$$
\varphi_{a\mathbf k}(\mathbf r)
= \frac{1}{\sqrt{N_k}}\sum_{\mathbf T}
 e^{i\mathbf k\cdot\mathbf T} \varphi_{a\mathbf T}(\mathbf r),
$$
where $\varphi_{a\mathbf T}$ denotes basis function $a$ in cell $\mathbf T$.
Substituting the Bloch sums into Eq. {eq}`exx-nao-k` gives
$$
\begin{aligned}
\Sigma^{\rm x}_{ad,\sigma}(\mathbf k)
=&
  -\frac{1}{N_k^2} \sum_{bc} \sum_{\mathbf k'} D^{bc}_{\sigma}(\mathbf k')
  \sum_{\mathbf T, \mathbf T', \mathbf R, \mathbf R'}
  e^{i\mathbf k\cdot(\mathbf T' - \mathbf T)}
  e^{i\mathbf k'\cdot(\mathbf R - \mathbf R')}
  \iint d\mathbf r\,d\mathbf r'\,
  \frac{\varphi^{*}_{a\mathbf T}(\mathbf r)
        \varphi_{b\mathbf R}(\mathbf r)
        \varphi^{*}_{c\mathbf R'}(\mathbf r')
        \varphi_{d\mathbf T'}(\mathbf r')}
       {|\mathbf r-\mathbf r'|} \\
=&
  -\frac{1}{N_k} \sum_{bc}
  \sum_{\mathbf T, \mathbf T', \mathbf R, \mathbf R'}
  e^{i\mathbf k\cdot(\mathbf T' - \mathbf T)}
  \left[
  \frac{1}{N_k} \sum_{\mathbf k'} e^{-i\mathbf k'\cdot(\mathbf R' - \mathbf R)} D^{bc}_{\sigma}(\mathbf k')
  \right]
  (a\mathbf T,b\mathbf R|c\mathbf R',d\mathbf T') \\
=&
  -\frac{1}{N_k} \sum_{bc}
  \sum_{\mathbf T, \mathbf T', \mathbf R, \mathbf R'}
  e^{i\mathbf k\cdot(\mathbf T' - \mathbf T)}
  D^{bc}_{\sigma}(\mathbf R' - \mathbf R)
  (a\mathbf T,b\mathbf R|c\mathbf R',d\mathbf T').
\end{aligned}
$$
We retain the complex conjugation signs on the real-space orbitals for clarity,
although the AOs are usually chosen to be real.
Here we have used the inverse Fourier transform for the density matrix
$$
\mathbf D_\sigma(\mathbf R)
=\frac{1}{N_k} \sum_{\mathbf k} e^{-i\mathbf k\cdot\mathbf R}
\mathbf D_\sigma(\mathbf k).
$$ (exx-density-matrix-r)

To simplify the expression, we use translational symmetry to eliminate one of the four lattice sums.
Making the substitutions $\mathbf R \to \mathbf R + \mathbf T$, $\mathbf R' \to \mathbf R' + \mathbf T$, and $\mathbf T' \to \mathbf T' + \mathbf T$, we obtain
$$
\begin{aligned}
\Sigma^{\rm x}_{ad,\sigma}(\mathbf k)
=&
  -\frac{1}{N_k} \sum_{bc}
  \sum_{\mathbf T, \mathbf T', \mathbf R, \mathbf R'}
  e^{i\mathbf k\cdot\mathbf T'}
  D^{bc}_{\sigma}(\mathbf R' - \mathbf R)
  (a\mathbf T,b\mathbf R + \mathbf T|c\mathbf R' + \mathbf T,d\mathbf T' + \mathbf T) \\
=&
  -\frac{1}{N_k} \sum_{bc}
  \sum_{\mathbf T, \mathbf T', \mathbf R, \mathbf R'}
  e^{i\mathbf k\cdot\mathbf T'}
  D^{bc}_{\sigma}(\mathbf R' - \mathbf R)
  (a\mathbf 0,b\mathbf R|c\mathbf R',d\mathbf T') \\
=&
  -\sum_{bc} \sum_{\mathbf T'}
  e^{i\mathbf k\cdot\mathbf T'}
  \sum_{\mathbf R, \mathbf R'}
  D^{bc}_{\sigma}(\mathbf R' - \mathbf R)
  (a\mathbf 0,b\mathbf R|c\mathbf R',d\mathbf T') \\
:=&
  \sum_{\mathbf T'}
  e^{i\mathbf k\cdot\mathbf T'}
  \Sigma^{\rm x}_{ad,\sigma}(\mathbf T').
\end{aligned}
$$
In the second equality, we used the translational invariance of the electron repulsion integral.
After the substitutions, the summand is independent of $\mathbf T$.
Therefore, the sum over $\mathbf T$ cancels a factor of $1/N_k$.
The final exchange matrix element in real space is
$$
\Sigma^{\rm x}_{ad,\sigma}(\mathbf R)
:= -\sum_{bc}
  \sum_{\mathbf R', \mathbf R''}
  D^{bc}_{\sigma}(\mathbf R'' - \mathbf R')
  (a\mathbf 0,b\mathbf R'|c\mathbf R'',d\mathbf R).
$$

## Resolution of identity in real space

We now apply the RI approximation to the four-center integral in real space.
The two orbital products are expanded as
$$
\begin{aligned}
\varphi_{a\mathbf 0}(\mathbf r) \varphi_{b\mathbf R'}(\mathbf r)
&\simeq \sum_{\mu\mathbf T}
 C^{\mu\mathbf T}_{a\mathbf 0,b\mathbf R'}
 P_{\mu\mathbf T}(\mathbf r), \\
\varphi_{c\mathbf R''}(\mathbf r') \varphi_{d\mathbf R}(\mathbf r')
&\simeq \sum_{\nu\mathbf T'}
 C^{\nu\mathbf T'}_{c\mathbf R'',d\mathbf R}
 P_{\nu\mathbf T'}(\mathbf r'),
\end{aligned}
$$
where $P_{\mu\mathbf T}$ denotes auxiliary basis function (ABF)
$\mu$ in cell $\mathbf T$.
In general, the expansions run over all ABFs in all unit cells.
Substituting these expansions into the four-center integral gives
$$
\begin{aligned}
(a\mathbf 0,b\mathbf R'|c\mathbf R'',d\mathbf R)
&\simeq
 \sum_{\mu\mathbf T}\sum_{\nu\mathbf T'}
 C^{\mu\mathbf T}_{a\mathbf 0,b\mathbf R'}
 C^{\nu\mathbf T'}_{c\mathbf R'',d\mathbf R}
 \iint d\mathbf r\,d\mathbf r'\,
 \frac{P_{\mu\mathbf T}(\mathbf r)
       P_{\nu\mathbf T'}(\mathbf r')}
      {|\mathbf r-\mathbf r'|} \\
&=
 \sum_{\mu\nu}\sum_{\mathbf T,\mathbf T'}
 C^{\mu\mathbf T}_{a\mathbf 0,b\mathbf R'}
 (\mu\mathbf T|\nu\mathbf T')
 C^{\nu\mathbf T'}_{c\mathbf R'',d\mathbf R}.
\end{aligned}
$$
Here $(\mu\mathbf T|\nu\mathbf T')$ is the two-center Coulomb
integral between two auxiliary basis functions.
By translational invariance, the two-center Coulomb integral
depends only on the relative displacement between the two cells,
$$
(\mu\mathbf T|\nu\mathbf T')
= (\mu\mathbf 0|\nu,\mathbf T'-\mathbf T)
= V_{\mu\nu}(\mathbf T'-\mathbf T),
$$
where the real-space Coulomb matrix is defined as
$$
V_{\mu\nu}(\mathbf R)
:= (\mu\mathbf 0|\nu\mathbf R)
= \iint d\mathbf r\,d\mathbf r'\,
  \frac{P_{\mu\mathbf 0}(\mathbf r)
        P_{\nu\mathbf R}(\mathbf r')}
       {|\mathbf r-\mathbf r'|}.
$$
Similarly, translational invariance allows us to fix the first
NAO of each orbital product in the reference cell,
$$
C^{\mu\mathbf T}_{a\mathbf R_1,b\mathbf R_2}
= C^{\mu(\mathbf T-\mathbf R_1)}_{a\mathbf 0,b(\mathbf R_2-\mathbf R_1)}.
$$
For the second orbital product, this gives
$$
C^{\nu\mathbf T'}_{c\mathbf R'',d\mathbf R}
= C^{\nu(\mathbf T'-\mathbf R'')}_{c\mathbf 0,d(\mathbf R-\mathbf R'')}.
$$
Combining these relations, we obtain
$$
\begin{aligned}
(a\mathbf 0,b\mathbf R'|c\mathbf R'',d\mathbf R)
&\simeq
 \sum_{\mu\nu}\sum_{\mathbf T,\mathbf T'}
 C^{\mu\mathbf T}_{a\mathbf 0,b\mathbf R'}
 V_{\mu\nu}(\mathbf T'-\mathbf T)
 C^{\nu(\mathbf T' - \mathbf R'')}_{c\mathbf 0,d(\mathbf R - \mathbf R'')}.
\end{aligned}
$$ (exx-ri-eri)
The real-space exchange matrix then reads
$$
\begin{aligned}
\Sigma^{\rm x}_{ad,\sigma}(\mathbf R)
\simeq {}&
 -\sum_{bc}\sum_{\mathbf R',\mathbf R''}
  \sum_{\mu\mathbf T}\sum_{\nu\mathbf T'}
  C^{\mu\mathbf T}_{a\mathbf 0,b\mathbf R'}
  D^{bc}_{\sigma}(\mathbf R''-\mathbf R')
  V_{\mu\nu}(\mathbf T'-\mathbf T)
  C^{\nu(\mathbf T' - \mathbf R'')}_{c\mathbf 0,d(\mathbf R - \mathbf R'')}.
\end{aligned}
$$ (exx-ri)

Equation {eq}`exx-ri` is the real-space counterpart of
Eq. {eq}`exx-nao-k-ri`.
Although translational invariance reduces the number of independent
lattice indices, the sums over the auxiliary basis functions and
their lattice vectors remain unrestricted.

To estimate the computational cost, let $N$ denote the number of
atoms per unit cell and assume a fixed $\mathbf k$-point sampling.
Both the number of NAOs and the number of ABFs then scale linearly
with $N$.
Neglecting sparsity, the storage of the three-index RI expansion
coefficients scales as $O(N^3)$, while a direct evaluation
of Eq. {eq}`exx-ri` for all exchange matrix elements scales as
$O(N^6)$.
By performing the tensor contractions successively, the
computational cost can be reduced to $O(N^4)$.

In principle, the computational cost can be further reduced by
exploiting the spatial locality of the NAOs and the resulting
sparsity of the RI expansion coefficients.
In particular, the product of two NAOs vanishes whenever their
spatial supports do not overlap.
However, in the conventional RI approximation with the Coulomb
metric (RI-V), each nonvanishing orbital product is fitted using
the entire auxiliary basis.
Owing to the long-range nature of the Coulomb interaction,
even a spatially localized orbital product can have non-negligible
expansion coefficients associated with ABFs on distant atoms.
Consequently, the sparsity with respect to the auxiliary basis
index may become computationally advantageous only for very
large systems.

An alternative approach is to impose locality explicitly in the
RI expansion rather than relying on the spatial decay of the
expansion coefficients.
In the following, we apply the localized RI approximation (RI-LVL)
to the exchange operator, restricting the Coulomb-metric fitting
of each orbital product to ABFs centered on the two atoms
associated with the product.

## Exchange matrix in the RI-LVL approximation

Let $a\in I$, $b\in J$, $c\in K$, and $d\in L$ denote NAOs
centered on atoms $I$, $J$, $K$, and $L$, respectively.
Applying the [RI-LVL approximation](ri.md#local-approximation-to-ri-v)
to an orbital pair density, we obtain
$$
\begin{aligned}
\varphi_{a\mathbf 0}(\mathbf r) \varphi_{b\mathbf R}(\mathbf r)
\simeq {}&
 \sum_{\mu\in I} \tilde{C}^\mu_{ab}(\mathbf R)
 P_{\mu\mathbf 0}(\mathbf r)
 + \sum_{\mu\in J} \tilde{C}^\mu_{ba}(-\mathbf R)
 P_{\mu\mathbf R}(\mathbf r),
\end{aligned}
$$ (exx-ri-lvl-expansion)
where we have used the permutation symmetry and translational
invariance of the RI coefficients.
Here $\tilde{C}^\mu_{ab}(\mathbf R)$ denotes the center-resolved
RI-LVL coefficient associated with the ABF $\mu$ on the center
of $a$ for the orbital pair $a\mathbf 0,b\mathbf R$.

Applying Eq. {eq}`exx-ri-lvl-expansion` to the two orbital products
in the four-center integral gives
$$
\begin{aligned}
\varphi_{a\mathbf 0}(\mathbf r) \varphi_{b\mathbf R'}(\mathbf r)
\simeq {}&
 \sum_{\mu\in I} \tilde{C}^\mu_{ab}(\mathbf R')
 P_{\mu\mathbf 0}(\mathbf r)
 + \sum_{\mu\in J} \tilde{C}^\mu_{ba}(-\mathbf R')
 P_{\mu\mathbf R'}(\mathbf r), \\
 \varphi_{c\mathbf R''}(\mathbf r')
 \varphi_{d\mathbf R}(\mathbf r')
 \simeq {}&
  \sum_{\nu\in K} \tilde{C}^\nu_{cd}(\mathbf R-\mathbf R'')
  P_{\nu\mathbf R''}(\mathbf r')
 + \sum_{\nu\in L} \tilde{C}^\nu_{dc}(\mathbf R''-\mathbf R)
 P_{\nu\mathbf R}(\mathbf r').
 \end{aligned}
$$
The two terms in each expansion give rise to four contributions
to the exchange matrix, corresponding to the Coulomb interactions
between ABFs on the atom pairs $(I,K)$, $(I,L)$, $(J,K)$,
and $(J,L)$,

$$
\begin{aligned}
\Sigma^{\rm x}_{ad,\sigma}(\mathbf R)
\simeq {}&
 -\sum_{bc}\sum_{\mathbf R',\mathbf R''}
 D^{bc}_{\sigma}(\mathbf R''-\mathbf R')
 \Bigg[
 \sum_{\mu\in I}\sum_{\nu\in K}
 \tilde{C}^\mu_{ab}(\mathbf R')
 V_{\mu\nu}(\mathbf R'')
 \tilde{C}^\nu_{cd}(\mathbf R-\mathbf R'') \\
&\qquad+
 \sum_{\mu\in I}\sum_{\nu\in L}
 \tilde{C}^\mu_{ab}(\mathbf R')
 V_{\mu\nu}(\mathbf R)
 \tilde{C}^\nu_{dc}(\mathbf R''-\mathbf R) \\
&\qquad+
 \sum_{\mu\in J}\sum_{\nu\in K}
 \tilde{C}^\mu_{ba}(-\mathbf R')
 V_{\mu\nu}(\mathbf R''-\mathbf R')
 \tilde{C}^\nu_{cd}(\mathbf R-\mathbf R'') \\
&\qquad+
 \sum_{\mu\in J}\sum_{\nu\in L}
 \tilde{C}^\mu_{ba}(-\mathbf R')
 V_{\mu\nu}(\mathbf R-\mathbf R')
 \tilde{C}^\nu_{dc}(\mathbf R''-\mathbf R)
 \Bigg].
\end{aligned}
$$ (exx-real-space)
Compared with Eq. {eq}`exx-ri`, the two independent lattice sums
over $\mathbf T$ and $\mathbf T'$ have been eliminated, and each
auxiliary basis index now runs over ABFs on a single atom.

Owing to the finite spatial extent of the NAOs, the number of
nonvanishing orbital products scales as $O(N)$ at fixed
atomic density.
Since each orbital product involves only $O(1)$ ABFs,
the storage of the RI coefficients scales as $O(N)$,
and the evaluation of Eq. {eq}`exx-real-space` scales as
$O(N^2)$.
The computational cost can be further reduced by exploiting the
spatial decay of the density matrix.

## Exchange matrix in the Kohn–Sham basis

Having evaluated the exchange matrix in real space using
Eq. {eq}`exx-real-space`, we first transform it back to reciprocal
space by a Fourier transform,

$$
\Sigma^{\rm x}_{ad,\sigma}(\mathbf k)
= \sum_{\mathbf R} e^{i\mathbf k\cdot\mathbf R}
  \Sigma^{\rm x}_{ad,\sigma}(\mathbf R).
$$ (exx-fourier)
We then transform the exchange matrix from the NAO basis to
the KS basis using the KS eigenvectors,

$$
\Sigma^{\rm x}_{nn',\sigma}(\mathbf k)
= \sum_{ad} c^{a*}_{n\sigma}(\mathbf k)
  \Sigma^{\rm x}_{ad,\sigma}(\mathbf k)
  c^{d}_{n'\sigma}(\mathbf k).
$$ (exx-ks-transform)
The diagonal matrix elements can be used to evaluate the total
exchange energy according to Eq. {eq}`exx-total-energy`.

An advantage of the real-space formulation is that the exchange
matrix can be evaluated at arbitrary $\mathbf k$ points, not
necessarily belonging to the $\mathbf k$-point mesh used for
the Brillouin zone integration.
In particular, for a band structure calculation, the real-space
exchange matrix needs to be constructed only once from the
density matrix on the integration mesh.
Only the Fourier transform and the subsequent basis transformation
need to be performed at each $\mathbf k$ point along the band path.
