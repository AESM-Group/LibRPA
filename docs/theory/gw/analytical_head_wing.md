# Analytic head and wing of the dielectric matrix

The head and the wing are the blocks of the symmetrized dielectric matrix that
carry the $\mathbf G=\mathbf G'=0$ index. The Coulomb kernel diverges as
$4\pi/(\Omega q^2)$ at $\mathbf q\to0$, so neither block follows from the
auxiliary coefficients of the response on a regular $\mathbf q$ grid; LibRPA
replaces them by the analytic limits built from band velocities. This note
covers `replace_w_head = true` in three dimensions
(`use_2d_dielectric = false`): the head for `option_dielect_func` 3, 4 and 53,
the wing for 3 and 53, the discretized sums in `cal_head` and `cal_wing_mu`,
and the occupation normalization these sums need when the k list is symmetry
reduced. The body blocks and the inversion of the assembled matrix are in
[the screened-interaction note](correlation_screened_coulomb.md).

| Symbol | Definition |
| :--- | :--- |
| $\psi_{n\mathbf k s}$ | Bloch state of band $n$, spin channel $s$ |
| $\epsilon_{n\mathbf k}$ | band energy |
| $\Delta_{mn}(\mathbf k)=\epsilon_{m\mathbf k}-\epsilon_{n\mathbf k}$ | transition energy, $m$ empty, $n$ occupied |
| $v^{\alpha}_{mn}(\mathbf k)$ | velocity matrix element $\langle\psi_{m\mathbf k}|v^{\alpha}|\psi_{n\mathbf k}\rangle$ |
| $C^{\mu}_{mn}(\mathbf k)$ | auxiliary coefficient of the transition density $\psi^{*}_{m\mathbf k}\psi_{n\mathbf k}$ |
| $V_{\mu\nu}(\mathbf q)$ | Coulomb matrix in the auxiliary basis |
| $\chi^0$, $\tilde\varepsilon$ | independent-particle response and symmetrized dielectric matrix |
| $f_{n\mathbf k s}$ | occupation of one spin channel, $0\le f\le1$ |
| $w_{n\mathbf k}$ | stored occupation weight, see [the reduction](#brillouin-zone-reduction) |
| $N_k$, $n_{\rm ibz}$, $|\star(\mathbf k)|$ | full mesh size, reduced list size, star size |
| $\Omega$ | primitive cell volume |

$\alpha,\beta$ label Cartesian directions of the head and wing tensors in this
note; they are not spin or auxiliary labels.

## Head

### Continuum limit

The head is the $\mathbf G=\mathbf G'=0$ block. Its long-wavelength limit is the
longitudinal scalar

$$
\hat q_{\alpha}\,\tilde\varepsilon^{\alpha\beta}(i\omega)\,\hat q_{\beta}
=\lim_{\mathbf q\to0}\tilde\varepsilon_{00}(\mathbf q,i\omega),
$$

so a directional limit gives only the projection of the tensor along that
direction. Reconstructing the full tensor from directional limits would need
several of them; `cal_head` instead builds all nine components directly from
the velocity sum below. For a transition $n\mathbf k\to m\mathbf k$ the
$\mathbf G=0$ matrix element of the density vanishes at $\mathbf q=0$ by
orthogonality of the Bloch states and is linear in $\mathbf q$, because a
long-wavelength potential couples to the dipole of the transition:

$$
\langle\psi_{m\mathbf k}|e^{-i\mathbf q\cdot\mathbf r}|\psi_{n,\mathbf k+\mathbf q}\rangle
=\langle u_{m\mathbf k}|u_{n,\mathbf k+\mathbf q}\rangle
=-\,\mathbf q\cdot\boldsymbol\xi_{mn}(\mathbf k)+O(q^2),
\qquad
\boldsymbol\xi_{mn}(\mathbf k)=\frac{\mathbf v_{mn}(\mathbf k)}
{\Delta_{mn}(\mathbf k)},
$$

with $\mathbf v_{mn}(\mathbf k)=\langle u_{m\mathbf k}|
\partial_{\mathbf k}H_{\mathbf k}|u_{n\mathbf k}\rangle$ in atomic units and
$u_{n\mathbf k}$ the cell-periodic part of the Bloch state. The
operator $e^{-i\mathbf q\cdot\mathbf r}$ connects Bloch states whose momenta
differ by $\mathbf q$; a matrix element with the same $\mathbf k$ on both sides
would vanish identically for $\mathbf q\ne0$ instead of being linear in
$\mathbf q$.

The auxiliary coefficients $C^{\mu}_{mn}(\mathbf k)$ of the product density stay
finite at $\mathbf q=0$; the linear $\mathbf q$ sits in the $\mathbf G=0$
plane-wave element, not in the auxiliary expansion.

Inserting this into the response
[of the conventional RPA](../rpa/conventional.md#response) keeps a factor
$q^2$ in $\hat q_{\alpha}\chi^0_{00}(\mathbf q,i\omega)\hat q_{\beta}$, which
cancels the $1/q^2$ of $V_{00}(\mathbf q)=4\pi/(\Omega q^2)$ in
$\tilde\varepsilon=I-V^{1/2}\chi^0V^{1/2}$. With normalized k weights
$w_{\mathbf k}=1/N_k$ the head becomes

$$
\tilde\varepsilon^{\alpha\beta}(i\omega)=\delta_{\alpha\beta}
+\frac{4\pi}{\Omega}\sum_{s}\sum_{n}\sum_{m}\sum_{\mathbf k}w_{\mathbf k}
\frac{\left(f_{n\mathbf k s}-f_{m\mathbf k s}\right)
2\Delta_{mn}(\mathbf k)\,\xi^{\alpha}_{mn}(\mathbf k)\left[\xi^{\beta}_{mn}(\mathbf k)\right]^*}
{\Delta^2_{mn}(\mathbf k)+\omega^2},
$$

where $n$ runs over occupied and $m$ over empty states of the reference and
$v^{\beta}_{nm}=(v^{\beta}_{mn})^*$ for the Hermitian velocity operator. Writing
$\xi^{\beta}_{nm}$ with its own gap $\Delta_{nm}=-\Delta_{mn}$ would flip the
sign of the whole correction. The sign is the one required by a
negative-semidefinite $\chi^0$: the correction is positive along any direction
and $\tilde\varepsilon\succeq I$. The two frequency directions of the response
pair produce the factor two in the numerator; it is not a spin degeneracy.

### Implemented form

`cal_head` reads the velocity matrix elements instead of $\boldsymbol\xi$ and
uses $\xi=v/\Delta$:

$$
\tilde\varepsilon^{\alpha\beta}(i\omega)=\delta_{\alpha\beta}
+\frac{4\pi}{\Omega}\sum_{s}\sum_{n}\sum_{m}\sum_{\mathbf k}w_{\mathbf k}
\frac{\left(f_{n\mathbf k s}-f_{m\mathbf k s}\right)
2\,v^{\alpha}_{mn}(\mathbf k)v^{\beta}_{nm}(\mathbf k)}
{\Delta_{mn}(\mathbf k)\left[\Delta^2_{mn}(\mathbf k)+\omega^2\right]} .
$$

The code forms $e_{\rm gap}=\epsilon_{n\mathbf k}-\epsilon_{m\mathbf k}=-\Delta_{mn}$
and accumulates `head -= tmp`; the two negative signs cancel, so the stored block
has the plus sign above. `cal_factor("head")` supplies
$4\pi/\Omega$. The occupation difference is `headwing_transition_weight`,
$(w_n-w_m)n_{\rm spin}/2$ for collinear states and $w_n-w_m$ for spinors,
where $w$ is the stored weight and already carries the doubled occupation of
the spin-degenerate case; `headwing_spin_prefactor`, $2/n_{\rm spin}$ or $1$,
restores the missing spin partner of a non-polarized reference. For a fully
occupied valence band the product of the accumulated sum and
`headwing_spin_prefactor` is $4/N_k$ for both $n_{\rm spin}=1$ and
$n_{\rm spin}=2$, which is the two spin channels of the equation above times
$2/N_k$; a spinor transition carries $2/N_k$ because it is not spin degenerate.
The sum $\sum_s$ in the equation therefore always runs over the two spin
channels of the physical system: a non-polarized mean field stores one channel,
and $2/n_{\rm spin}$ supplies the second.

The spatial symmetry leaves $\Delta_{mn}$ invariant and rotates
$\mathbf v_{mn}$ together with the Cartesian labels, so
$v^{\alpha}_{mn}v^{\beta}_{nm}$ at a star member is the rotated tensor of the
representative.

## Wing

The wing carries one auxiliary index and one $\mathbf G=0$ index and is stored
for every $\mu$ and Cartesian direction. The stored block is finite. In
$\tilde\varepsilon=I-\sqrt V\chi^0\sqrt V$ the only divergent factor of the
$(\mu,0)$ element is $\sqrt{V_{00}}=\sqrt{4\pi/\Omega}/q$, and it multiplies
the $\mathbf q$-linear $\mathbf G=0$ response $\chi^0_{\mu0}$, the same dipole
matrix element as in the head, so the product stays finite. The limit
$\tilde\varepsilon_{\mu0}(\mathbf q,i\omega)\to
\hat q_{\alpha}\tilde\varepsilon^{\alpha}_{\mu0}(i\omega)$ therefore defines a
finite tensor $\tilde\varepsilon^{\alpha}_{\mu0}$, which the code stores
without the body Coulomb factor of the auxiliary index.
The code reads the transformed coefficient with the occupied band as the first
index and the empty band as the second,
$c^{\mu}_{nm}(\mathbf k)=C^{\mu}_{nm}(\mathbf k)$, the row and column of the
band-basis coefficient matrix; in the table's order this is
$c^{\mu}_{nm}=(C^{\mu}_{mn})^*$. It multiplies that element by
$v^{\alpha}_{mn}(\mathbf k)=\langle\psi_{m\mathbf k}|v^{\alpha}|\psi_{n\mathbf k}\rangle$.
Both Pauli-weighted orderings are accumulated with the same sign:

$$
\tilde\varepsilon^{\alpha}_{\mu0}(i\omega)
=-2\sqrt{\frac{4\pi}{\Omega}}\sum_{s}\sum_{n<m}\sum_{\mathbf k\in{\rm BZ}}
\frac{w_{\mathbf k}}{\Delta^2_{mn}(\mathbf k)+\omega^2}
\left[
f_{n\mathbf k s}\left(1-f_{m\mathbf k s}\right)
\overline{c^{\mu}_{nm}(\mathbf k)\,v^{\alpha}_{mn}(\mathbf k)}
+f_{m\mathbf k s}\left(1-f_{n\mathbf k s}\right)
c^{\mu}_{nm}(\mathbf k)\,v^{\alpha}_{mn}(\mathbf k)
\right],
$$

with $n<m$ the occupied-empty pair of the band loop and $w_{\mathbf k}=1/N_k$.
For a filled valence band and an empty conduction band the reverse ordering
vanishes identically, so the bracket is the conjugate product with the full
weight. Partial occupations keep both orderings: the implementation retains the
reverse Pauli-weighted term for metallic references instead of replacing the
bracket by the occupation difference used in the head.

The prefactor $2\sqrt{4\pi/\Omega}$ is the mixed-block analogue of
$4\pi/\Omega$: it carries one power of the $\mathbf G=0$ Coulomb normalization
instead of two, and `wing_mu_to_lambda` later contracts the block with the
$\sqrt V$ eigenbasis of the retained channels.

`cal_wing_mu` forms both Pauli factors from the member occupations
$f=s\,w_{n\mathbf k}n_{\rm spin}N_k/2$, where $s$ is the per-member scale of
the next section. A filled band must give $f=1$ there; otherwise the reverse
ordering does not vanish and the wing receives spurious weight.

## Brillouin-zone reduction

Both sums run over the full mesh. On a symmetry-reduced k list they are
evaluated as

$$
\sum_{\mathbf k\in{\rm BZ}}g(\mathbf k)
=\sum_{\mathbf k\in{\rm IBZ}}\sum_{\mathbf k_m\in\star(\mathbf k)}g(\mathbf k_m),
\qquad
\sum_{\mathbf k\in{\rm IBZ}}|\star(\mathbf k)|=N_k ,
$$

with the BZ weight $1/N_k$ attached to every member.

The occupations stored by the reader do not always have that normalization, and
their convention depends on the producer.

For the native ABACUS output of a symmetry-reduced run the occupation column
carries the star multiplicity, so that its mean over the reduced list is the
physical occupation: $\mathrm{occ}_{n\mathbf k}=2|\star(\mathbf k)|n_{\rm ibz}/N_k$ for
a filled band, one half of it per spin channel in a spin-polarized mean field.
The reader divides by the number of stored k points, so the spin-summed weight
is

$$
w_{n\mathbf k}=\frac{2|\star(\mathbf k)|}{N_k}
\quad\text{instead of}\quad \frac{2}{N_k},
$$

Each member may therefore take only $1/|\star(\mathbf k)|$ of the
representative's weight,

$$
s=\frac{1}{|\star(\mathbf k)|},
\qquad
s\,w_{n\mathbf k}=\frac{2}{N_k},
\qquad
\sum_{\mathbf k_m\in\star}s\,w_{n\mathbf k}=w_{n\mathbf k},
$$

and the star total equals the stored weight, which sums to two over the reduced
list. Rescaling by $n_{\rm ibz}/N_k$ instead would apply a second,
star-dependent factor, and the star total would come out as
$|\star(\mathbf k)|n_{\rm ibz}/N_k$ of its correct value: below one at
$\Gamma$, where the star is a single point ($29/512$ for an $8\times8\times8$
mesh of a cubic cell with $n_{\rm ibz}=29$), and above one at general points
where the star is large ($48\times29/512$ for a star of 48).
`cal_head_symmetric` and `cal_wing_symmetric` therefore use $1/|\star|$ in the
collinear case only when the stored occupations carry the star multiplicity,
selected by `ibz_occupations_star_weighted`. The native ABACUS input branch and
the public head/wing builder, whose occupations are set through
`librpa_set_wg_ekb_efermi`, set it; the uniform bundle and the
FHI-aims reader leave it false.

The PyATB velocity bundle follows the other convention: its `band_out` stores
the uniform occupation two at every point, and the reader keeps the IBZ
representatives with the uniform weight $2/n_{\rm ibz}$, with no star
multiplicity in the column. There the member scale stays the active-grid ratio
$n_{\rm iz}/N_k$, and each member again receives $2/N_k$; dividing by the star
size on top of it would undercount every multi-member star. The FHI-aims
reader, which also stores plain occupations, keeps the same uniform scale.

The reduced loop runs only when the star table belongs to the active k list and
its member count exceeds the list size (`can_sym` in `cal_head`); if the
symmetry restore cannot be built, the code falls back to the full-BZ loop.
Then $s=1$ and $w$ already equals $2/N_k$; a k list that is itself the full
Brillouin zone reaches the same sum without any rescaling.

## Occupation normalization of the spinor route

The SOC route rewrites its own copy of the occupations before the head and wing
are built (`normalize_ibz_star_weighted_occupations`,
`scale = N_k/(n_{\rm ibz}|\star|)`), so its stored weight becomes
$w=1/n_{\rm ibz}$ and the plain rescaling $n_{\rm ibz}/N_k$ is exactly the
per-member $1/N_k$. The collinear route has no such conversion: the native
ABACUS weights and the occupations set through `librpa_set_wg_ekb_efermi` keep
the star multiplicity and take the $1/|\star|$ scale, while the uniform bundle
and aims weights take $n_{\rm iz}/N_k$. All three therefore give $1/N_k$ per member for a
filled band, twice that when the transition is spin degenerate, and the
reductions are not interchangeable.

## What to check

The reduced sum must reproduce the full-BZ sum term by term, not only in
total. `cal_head_symmetric` prints the head of every processed member at the
first frequency node through `print_head_k_contribution`; that node is the
index-zero entry of the frequency list and need not be $\omega=0$. The same
per-k accumulation exists in the full-BZ loop. The print comes from the root
rank and covers only the members that rank owns, so a member-by-member
comparison runs on one MPI rank with k-point parallelism disabled; otherwise
compare the reduced tensors after the allreduce. A comparison that reuses the
reduced factor on both sides cannot detect a wrong occupation normalization.
