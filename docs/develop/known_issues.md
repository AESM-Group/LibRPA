# Known Issues

## Caveats

### QSGW API coverage

The experimental QSGW iteration is exposed through the C task API and its C++
ownership wrapper. Numerical state, updates and checkpoints live in core;
the driver parses producer inputs and presents borrowed outputs. The task
interface does not yet have a Fortran wrapper. See [API usage](../user_guide/api_usage.md#qsgw-task-api).

### RPA calculations without BLACS

For `task = rpa`, LibRPA prints `Calculating EcRPA without BLACS/ScaLAPACK`
when it uses `parallel_routing = rtau` or a build without LibRI.
To use the BLACS energy calculation, build with LibRI and set
`parallel_routing` to `atompair` or `libri`.

- **Overflow in the correlation energy.** Without BLACS, LibRPA forms
  $\det(I-V\chi_0)$ before taking its logarithm in Eq. {eq}`rpa-energy`.
  For a large auxiliary basis, the determinant can overflow even when
  its logarithm is finite. If the energy is infinite or `NaN`, repeat
  the calculation with BLACS, which sums the logarithms of the pivots.
- **Missing Coulomb blocks.** With `rtau`, a positive `vq_threshold`
  can filter out atom-pair blocks that LibRPA needs when forming
  $V\chi_0$. This can stop the calculation even if the omitted block
  is zero. Keep `vq_threshold = 0` with `rtau`.
- **Omitted Γ correction.** Without BLACS, the RPA energy excludes the
  [head and wing correction](../user_guide/conventional_rpa.md#head-and-wing-correction-at-γ)
  even when `replace_w_head = true` and `option_dielect_func = 3`.
  The driver can read the optical input and finish without warning.

### `nan` in GW output

A `nan` in `sigc` can indicate a failure of analytic continuation or of the
quasiparticle equation (QPE) solver. Check the rank-local log for
`Analytic continuation failed` and the corresponding source samples.
If continuation fails for a shared Hedin reference, all states that use
that shift at the same spin and k-point remain `nan`.
`override_qpe_solver_nan` can retain a returned unconverged iterate.
It cannot recover a result when continuation fails.

If the log reports `QPE solver failed`, the solver did not converge.
This occasionally happens for unoccupied states far above the Fermi level
(typically beyond 20 eV). To improve convergence, try a different QPE solver
or adjust the solver controls. See the runtime options
{ref}`option_qpe_solver <runtime-parameter-option-qpe-solver>`,
{ref}`qpe_solver_thres <runtime-parameter-qpe-solver-thres>`,
{ref}`qpe_solver_n_iter_max <runtime-parameter-qpe-solver-n-iter-max>`,
{ref}`qpe_solver_damp_factor <runtime-parameter-qpe-solver-damp-factor>`, and
{ref}`use_qpe_adaptive_damp <runtime-parameter-use-qpe-adaptive-damp>`.

When such cases occur only sporadically and not at consecutive k-points, they usually have little effect on the visual appearance of a plotted band structure, and may be ignored for plotting purposes.
If `nan` values occur in larger contiguous regions, the GW calculation should be examined more carefully.
This may indicate that the calculation has become unreliable, for example because the filtering threshold is too large or because the analytic continuation produces multiple nearby solutions.

### FHI-aims inputs for high-symmetry rotated cells

We have encountered a case where FHI-aims input generated from a high-symmetry but rotated primitive cell led to a discrepancy between LibRPA calculations with symmetry enabled and disabled.
In that case, the underlying FHI-aims eigenvalue output also differed between the standard and rotated cells.

When investigating EXX or GW symmetry discrepancies with FHI-aims input, be careful with high-symmetry rotated cells and compare against LibRPA results obtained without symmetry.
A relevant issue can be found in [FHI-aims' issue tracker](https://aims-git.rz-berlin.mpg.de/aims/FHIaims/-/work_items/854) (unpublic).

## Planned Improvements

- [ ] Adapt RPA force work by Mohammad in the [backup branch](https://github.com/AESM-Group/LibRPA/tree/master-backup-240416)
