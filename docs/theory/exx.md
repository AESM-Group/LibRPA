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
In real space, the nonlocal exchange operator $\hat\Sigma^{\rm x}_\sigma$ is defined as

$$
\Sigma^{\rm x}_\sigma(\mathbf r,\mathbf r')
=- v(\mathbf r, \mathbf r')
\sum_{m\mathbf k'} f_{m\mathbf k'\sigma}\,
 \psi_{m\mathbf k'\sigma}(\mathbf r)
 \psi^*_{m\mathbf k'\sigma}(\mathbf r')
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
$$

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

Using the resolution of identity (RI) expansion

$$
\varphi^*_{c\mathbf k'}(\mathbf r) \varphi_{d\mathbf k}(\mathbf r)
\simeq \sum_{\mu} C^{\mu}_{cd}(\mathbf k', \mathbf k) P_{\mu,\mathbf k -\mathbf k'}(\mathbf r),
$$

we can rewrite Eq. {eq}`exx-nao-k` as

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
\mathbf D(\mathbf R) =
\frac{1}{N_k} \sum_{\mathbf k} e^{-i\mathbf k\cdot\mathbf R} \mathbf D(\mathbf k).
$$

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

We now apply RI to the four-center integral in real space.
For real NAOs, $(ac|db)=(ac|bd)$. In the resolution of identity
(RI) approximation, we expand the two orbital products in auxiliary
basis functions $P_\mu$. Substituting
$\varphi_a\varphi_c\simeq\sum_\mu C^\mu_{ac}P_\mu$ and
$\varphi_b\varphi_d\simeq\sum_\nu C^\nu_{bd}P_\nu$ into the
four-center integral gives

$$
\Sigma^{\rm x}_{ab,\sigma}
 \simeq -\sum_{cd}\sum_{\mu\nu}
 C^\mu_{ac}D^\sigma_{cd}\,V_{\mu\nu}C^\nu_{bd},
$$ (exx-ri)

where $V_{\mu\nu}=(P_\mu|P_\nu)$.

## Real-space algorithm

The real-space algorithm evaluates Eq. {eq}`exx-ri` in blocks,
one for each pair of atoms. To identify the distinct blocks in a
periodic system, we restore the cell indices. Translating both
arguments of the exchange kernel by the same lattice vector leaves
it unchanged, since the translation only shifts the summation index
$\mathbf T$ in Eq. {eq}`exx-density-matrix`. We can therefore take
the cell of orbital $a$ as the origin and define the real-space
exchange matrix for each relative lattice vector $\mathbf R$,

$$
\begin{aligned}
\Sigma^{\rm x}_{ab,\sigma}(\mathbf R)
 &\equiv \langle\varphi_{a\mathbf 0}|\hat\Sigma^{\rm x}_\sigma|
          \varphi_{b\mathbf R}\rangle\\
 &=\langle\varphi_{a\mathbf T}|\hat\Sigma^{\rm x}_\sigma|
          \varphi_{b,\mathbf T+\mathbf R}\rangle.
\end{aligned}
$$

We denote the orbitals summed over in Eq. {eq}`exx-ri` by
$c(\mathbf R_c)$ and $d(\mathbf R_d)$. The argument of $D^\sigma_{cd}$
is then $\mathbf R_d-\mathbf R_c$, the displacement from the cell
of $c$ to that of $d$. Keeping the cell indices of the auxiliary
functions implicit in $\mu$ and $\nu$, we obtain

$$
\begin{aligned}
\Sigma^{\rm x}_{ab,\sigma}(\mathbf R)
 \simeq {}&-\sum_{cd}\sum_{\mathbf R_c\mathbf R_d}\sum_{\mu\nu}
 C^\mu_{a(\mathbf 0),c(\mathbf R_c)}\\
 &\quad\times D^\sigma_{cd}(\mathbf R_d-\mathbf R_c)\,
 V_{\mu\nu}C^\nu_{b(\mathbf R),d(\mathbf R_d)}.
\end{aligned}
$$ (exx-real-space)

For $a$ on atom $I$ and $b$ on atom $J$, these matrix elements
form the block connecting $(I,\mathbf 0)$ and $(J,\mathbf R)$.
The finite extent of the NAOs restricts the sums over $c$ and $d$
to orbitals that overlap $a$ and $b$, respectively. In a global
RI fit, the sums over $\mu$ and $\nu$ can still extend over the
entire system. In localized RI (LRI), each product is fitted using
only the auxiliary functions on its two centers {cite:p}`LinP21`.
For a fixed basis per atom and fixed atomic density, the cost of
evaluating a single block is then independent of system size.

The Coulomb interaction can couple orbital products on distant
atoms. In an insulator, however, the density matrix decays rapidly
with the distance between $c$ and $d$. Because of the two overlap
conditions, a cutoff on this distance also limits the separation
between $(I,\mathbf 0)$ and $(J,\mathbf R)$. With fixed cutoffs
on the orbital extent and density matrix range, the number of
retained blocks grows linearly with system size, as does the cost
of evaluating Eq. {eq}`exx-real-space` for a given density matrix.

## Exchange matrix in the Kohn–Sham basis

To recover the KS matrix elements in Eq. {eq}`exx-ks`, we first
transform the real-space blocks in Eq. {eq}`exx-real-space` to
the basis of Bloch sums. Since the first Bloch sum is complex
conjugated, the phase factors combine to give
$e^{-i\mathbf k\cdot\mathbf T}e^{i\mathbf k\cdot(\mathbf T+\mathbf R)}
=e^{i\mathbf k\cdot\mathbf R}$. The sum over the $N_k$ cells
$\mathbf T$ cancels the normalization factor $1/N_k$ from the two
Bloch sums. The remaining Fourier sum over $\mathbf R$ gives the
exchange matrix in the Bloch basis, which we then project onto the
KS orbitals,

$$
\begin{aligned}
\Sigma^{\rm x}_{ab,\sigma}(\mathbf k)
 &=\sum_{\mathbf R} e^{i\mathbf k\cdot\mathbf R}
   \Sigma^{\rm x}_{ab,\sigma}(\mathbf R),\\
\Sigma^{\rm x}_{nn',\sigma}(\mathbf k)
 &=\sum_{ab}c^{a*}_{n\sigma}(\mathbf k)
 \Sigma^{\rm x}_{ab,\sigma}(\mathbf k)c^{b}_{n'\sigma}(\mathbf k).
\end{aligned}
$$

For $n'=n$, the Bloch phase and the product of KS coefficients
are the complex conjugates of those in Eq. {eq}`exx-density-matrix`.
Inserting the diagonal matrix elements into Eq. {eq}`exx-total-energy`
and summing these factors over $n$ and $\mathbf k$ with weights
$f_{n\mathbf k\sigma}/N_k$, we recover $[D^\sigma_{ab}(\mathbf R)]^*$.
The total exchange energy can therefore be evaluated either in the
KS basis or directly in real space,

$$
\begin{aligned}
E_{\rm x}
 &=\frac{1}{2N_k}\sum_{\sigma n\mathbf k}
 f_{n\mathbf k\sigma}\,\Sigma^{\rm x}_{nn,\sigma}(\mathbf k)\\
 &=\frac{1}{2}\sum_{\sigma ab\mathbf R}
 [D^\sigma_{ab}(\mathbf R)]^*\,\Sigma^{\rm x}_{ab,\sigma}(\mathbf R).
\end{aligned}
$$

For a band structure calculation, we can use the same real-space
exchange matrix at every $\mathbf k$ point along a band path.
The occupied states on the integration mesh determine $D_\sigma$
and hence $\Sigma^{\rm x}_{ab,\sigma}(\mathbf R)$. Only the Fourier
phases and the KS coefficients in the projection need to be
evaluated at each point on the path.
