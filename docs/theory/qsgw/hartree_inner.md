# Fixed-XC Hartree solve in QSGW

Let the immutable initial orbitals be $C_0$, with density $D_0$. All
Hamiltonians below are in the initial KS frame. Define the linear map
$P_k v=C_{0k}^\dagger(v_k\otimes I_s)C_{0k}$. The spatial potential uses
the bare three-dimensional auxiliary metric at zero transfer with the
macroscopic $G=0$ term removed.

At the start of outer step $t+1$ the field is $v_t=V_H[D_t-D_0]$.
Form the ordinary outer candidate from this field and the newly evaluated
static exchange and correlation. Denote its mixed and cut value by $B_t$.
Let $A_t$ retain active matrix elements and set the rest to zero, with
the active window determined on the entering state. For no cut $A_t=I$.
The inner fixed point is

$$
 H(v)= B_t + A_t P(v-v_t),\qquad
 F(v)=V_H[D(H(v))-D_0],\qquad v_*=F(v_*).
$$

The implementation reapplies the same cut after adding the field difference.
The cut is affine with a fixed shifted diagonal in the excluded space, so
this gives the expression above. It also keeps the new field at unit weight
when the outer step mixes XC. With no cut or mixing this reduces to

$$
 H_* = H_0 - V_{\rm xc,0} + \Sigma_{x,t}+V_{c,t} + P V_H[D(H_*)-D_0].
$$

Each grid diagonalization gives a unitary $U_k$. The weighted spin trace is
$D_{k,ab}=\sum_{ns} f_{nk}(C_{0k}U_k)_{as,n}(C_{0k}U_k)^*_{bs,n}$.
The physical occupations already include the integration weights. Refill
them at fixed total electron number on every trial. The path has zero
weight in this equation. It is evaluated by the same linear atom-pair
image interpolation used for the mesh Hartree operator.

The ordinary LibRI contraction evaluates the density difference on the mesh.
The solver interpolates its Hartree field to the band path before checking
the projected residual. No band-path occupation enters the density.

DIIS uses the real Frobenius product of the full mesh AO residuals
$r_i=F(v_i)-v_i$. Minimize the norm of $\sum c_i r_i$ at $\sum c_i=1$,
using six samples at most. Regularize the scaled Gram matrix by $10^{-13}I$.
An unsafe linear solve reverts to the latest damped step. The new trial is
$\sum c_i(v_i+0.2r_i)$. This norm changes the trajectory relative to
mixing auxiliary charges in the Coulomb norm. Only the unmixed residual,
including the projected operators, can accept a solution. The accepted
eigenpairs, checkpoint and exported Hamiltonian all use the same trial.
A subsequent outer step reconstructs the field from those eigenpairs.
