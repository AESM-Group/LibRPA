# Bloch phases in k-star reconstruction

Let $s$ denote `bloch_phase` and $b$ denote `bloch_ratom`. In Cartesian
coordinates, the Bloch orbital on atom $i$ is

$$
|i,\mathbf k\rangle = \frac{1}{\sqrt{N_k}}\sum_{\mathbf R}
 e^{is\mathbf k\cdot(\mathbf R+b\boldsymbol\tau_i)}|i,\mathbf R\rangle .
$$

The center of $|i,\mathbf R\rangle$ is $\boldsymbol\tau_i+\mathbf R$.
For $b=0$, translation invariance gives

$$
H_{ij}(\mathbf k)
=\sum_{\mathbf R}e^{is\mathbf k\cdot\mathbf R}
 \langle i,\mathbf 0|\hat H|j,\mathbf R\rangle
=\sum_{\mathbf R}e^{-is\mathbf k\cdot\mathbf R}
 \langle i,\mathbf R|\hat H|j,\mathbf 0\rangle .
$$

Thus the sign in a matrix Fourier transform determines $s$ only after
specifying which index carries the translation.

## From the representative to a member

The stored operation $g=(W,\mathbf t)$ maps the member back to the
representative $\mathbf K$. Write $\mathbf p=\eta\mathbf k$ with $\eta=1$
for a unitary operation and $\eta=-1$ for an antiunitary operation. The
spatial part satisfies

$$
W\boldsymbol\tau_i+\mathbf t=\boldsymbol\tau_j+\mathbf L_i,\qquad
W^{-T}\mathbf p=\mathbf K+\mathbf G .
$$

The orbital in cell $\mathbf R$ moves to cell
$\mathbf R'=W\mathbf R+\mathbf L_i$. Substituting in the Bloch sum gives

$$
\mathbf p\cdot(\mathbf R+b\boldsymbol\tau_i)
=\mathbf K\cdot(\mathbf R'+b\boldsymbol\tau_j)
-\mathbf K\cdot\mathbf L_i
+b(\mathbf p\cdot\boldsymbol\tau_i-\mathbf K\cdot\boldsymbol\tau_j)
\pmod{2\pi}.
$$

Here $\mathbf G\cdot(\mathbf R'-\mathbf L_i)$ is an integer multiple of
$2\pi$. Restoring coefficients reverses the stored map, so the block
$M_{ji}$ carries the inverse phase

$$
P_i=\exp\{is[\mathbf K\cdot(\mathbf L_i+b\boldsymbol\tau_j)
                 -b\mathbf p\cdot\boldsymbol\tau_i]\}.
$$

In fractional coordinates each dot product in the exponent includes
$2\pi$. At fixed folding vectors, the Cartesian derivative is

$$
\nabla_{\mathbf k}P_i=is\eta P_i
[W^{-1}(\mathbf L_i+b\boldsymbol\tau_j)-b\boldsymbol\tau_i].
$$

For band-by-AO coefficients $C$ the spatial action is $C'=CM$. A density
or Green function with real diagonal band weights $f$ therefore obeys

$$
D'= (CM)^T f (CM)^* = M^T D M^*,\qquad D=C^T f C^* .
$$

Scalar time reversal conjugates the entire spatial result, giving
$(CM)^*$ and $M^\dagger D^* M$. Spinors also require the spin rotation
and the time-reversal spin flip.

## Equivalent reciprocal labels

Shifting $\mathbf k$ by a reciprocal vector $\mathbf G$ multiplies the
basis by $e^{isb\mathbf G\cdot\boldsymbol\tau_i}$. The coefficient on that
atom acquires the inverse factor $Q_i(\mathbf G)$.

If the input label is $\mathbf K_{\rm in}$, first multiply the coefficient
on source atom $j$ by $Q_j(\mathbf K-\mathbf K_{\rm in})$. Apply the
spatial operation and any time reversal, then multiply the result on atom
$i$ by $Q_i(\mathbf k_{\rm out}-\mathbf k)$. When the target factor is
included in $M$ before time reversal, it enters conjugated. Both factors
are unity for $b=0$.
