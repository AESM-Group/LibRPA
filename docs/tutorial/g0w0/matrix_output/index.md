# *G*{sup}`0`*W*{sup}`0` matrix output and post-processing

In this tutorial, we export self-energy matrices from a one-shot $GW$ calculation
with LibRPA and use Python to read and analyze them. We first describe the
available matrix outputs and their input keywords, then compare the diagonal
elements of the correlation self-energy in the Kohn–Sham basis with the values
in LibRPA's text output. In the numerical atomic orbital basis, we reconstruct
the k-space matrices from real-space atom-pair blocks and examine how the block
norms decay with interatomic distance.

## Overview

In a $G^0W^0$ calculation, LibRPA can write the exact-exchange matrix $\Sigma^x$ and the
correlation self-energy matrix on the imaginary frequency axis $\Sigma^c(i\omega)$.
Both are available in the NAO basis (indices $i,j$, k-space and real-space)
and in the Kohn-Sham (KS) basis (indices $m,n$, k-space only).
The files are written under [`output_dir`](runtime-parameter-output-dir) in Hartree units.

**Exact-exchange matrices:**

| Quantity | Option | File name pattern |
|---|-----|---|
| $\Sigma^x_{ij}(\mathbf k)$ | `output_exx_mat_k` | `ExxK_kgrid_ispin_S_ik_K.bin` (k-grid) |
|                            |                    | `ExxK_band_P_ispin_S_ik_K.bin` (band) |
| $\Sigma^x_{mn}(\mathbf k)$ | `output_exx_ks_mat_k` | `Exx_k_mn_kgrid_ispin_S_ik_K.bin` (k-grid) |
|                            |                       | `Exx_k_mn_band_P_ispin_S_ik_K.bin` (band) |
| $\Sigma^x_{ij}(\mathbf R)$ | `output_exx_mat_r` | `ExxR_ispin_S_s_BK_myid_N.bin` |

**Correlation self-energy matrices** have an additional frequency index `F`:

| Quantity | Option | File name pattern |
|---|-----|---|
| $\Sigma^c_{ij}(\mathbf k,i\omega)$ | `output_gw_sigc_mat_kf` | `SigcKF_kgrid_ispin_S_ik_K_ifreq_F.bin` (k-grid) |
|                                    |                         | `SigcKF_band_P_ispin_S_ik_K_ifreq_F.bin` (band) |
| $\Sigma^c_{mn}(\mathbf k,i\omega)$ | `output_gw_sigc_ks_mat_kf` | `Sigc_fk_mn_kgrid_ispin_S_ik_K_ifreq_F.bin` (k-grid) |
|                                    |                            | `Sigc_fk_mn_band_P_ispin_S_ik_K_ifreq_F.bin` (band) |
| $\Sigma^c_{ij}(\mathbf R,i\omega)$ | `output_gw_sigc_mat_rf` | `SigcRF_ispin_S_s_BK_iomega_F_myid_N.bin` |

All indices are zero-based. `S`: spin. `K`: k point. `F`: frequency.
`P`: band k-point set (band files exist only when the dataset has a band path).
`s_BK`: bra and ket spinor indices (`s_00` without spinors). `N`: MPI rank.
With spinor wavefunctions, the k-space NAO file names also contain `_spinor_B_K` after `ispin_S`, for example `_spinor_0_1`.

## Example

To illustrate how these matrix files are generated and processed, we run the LibRPA driver
on primitive-cell Si. FHI-aims generates the first-principles dataset here, but the file
names, layouts, and post-processing of the LibRPA outputs also apply to other backends.

### Step 1: Files and prerequisites

A GW calculation requires LibRPA built with LibRI, and the dataset export requires FHI-aims
built with GreenX support. The Python examples use NumPy, and the plots use Matplotlib. For detailed
instructions on data preparation, please refer to the
[driver usage guide](../../../user_guide/driver_usage.md) and the
[FHI-aims interface documentation](https://fhi-aims.org/uploads/manual/Ch3/S36.html).

We use the directory structure shown below throughout this tutorial.
You can unpack the {download}`tutorial archive <matrix_output.tar.gz>` into `matrix_output/`
and find the two Python scripts and the calculation inputs.
The reference outputs are stored in this tutorial’s `references/` directory and
can be found in the repository folder.

```text
read_librpa.py
spatial_decay.py
inputs/
  si_k444/
    dataset/       # FHI-aims control.in and geometry.in
    librpa/        # LibRPA librpa.in with all output keywords
  si_k888/
    dataset/       # FHI-aims inputs for the 8×8×8 k-grid
    librpa/        # LibRPA librpa.in with the real-space keywords only
references/        # reference outputs with selected matrix files
```

### Step 2: Generate the dataset

The FHI-aims inputs `control.in` and `geometry.in` are in `inputs/si_k444/dataset/`.
The geometry is the same as in the [Si band tutorial](../band_basic_aims/index.md).

```{literalinclude} inputs/si_k444/dataset/geometry.in
:language: text
```

The general settings are:

```{literalinclude} inputs/si_k444/dataset/control.in
:language: text
:end-before: "# Species source:"
```

The provided input also contains the Si species block from the `lightdense` defaults.
We choose this small basis for the tutorial to keep the
LibRPA run short. For production results, a converged basis is needed.
`output librpa` directs FHI-aims to export the full dataset.
Besides the regular 4×4×4 k-grid, the dataset includes the L–Γ–X band path,
so LibRPA also writes the matrices and quasiparticle energies on the band k points.
The FHI-aims run is started with:

```bash
cd inputs/si_k444/dataset
mpirun -np 4 /path/to/aims.x > aims.out 2> aims.err
```

This calculation should finish within a minute.
Before starting LibRPA, it is worth checking in `aims.out` that the SCF converged, the
dataset was exported, and the run terminated normally.

### Step 3: Run LibRPA

The supplied `librpa.in` switches on every
matrix output of this tutorial in a single run:

```{literalinclude} inputs/si_k444/librpa/librpa.in
:language: ini
```

The first block holds the calculation settings.
[`input_preset`](runtime-parameter-input-preset) selects the file-name
convention of the code that wrote the dataset, and
[`option_dielect_func`](runtime-parameter-option-dielect-func) `= 0` uses the dielectric
data of the dataset directly. [`nfreq`](runtime-parameter-nfreq) matches `frequency_points` in `control.in`.
From the tutorial directory, start the LibRPA calculation with:

```bash
cd inputs/si_k444/librpa
mpirun -np 4 /path/to/chi0_main.exe > librpa.out 2> librpa.err
```

The run takes about 20 minutes on 4 MPI ranks. A successful run prints
`libRPA finished successfully` in `librpa.out` and leaves `librpa.err` empty.
You can find the tabulated GW output in `librpa.out` and the quasiparticle band
energies in `GW_band_spin_1.dat`. The corresponding Kohn–Sham and exact-exchange
energies are in `KS_band_spin_1.dat` and `EXX_band_spin_1.dat`.

### Step 4: k-space matrices in the NAO basis

We first examine the exchange and correlation self-energy matrices in the NAO basis.
Runtime keywords [`output_exx_mat_k`](runtime-parameter-output-exx-mat-k) and
[`output_gw_sigc_mat_kf`](runtime-parameter-output-gw-sigc-mat-kf) write
the exchange matrix $\Sigma^x_{ij}(\mathbf k)$ and the correlation matrix $\Sigma^c_{ij}(\mathbf k,i\omega)$, respectively.
For exchange, there is one file per k point; for correlation, there is one file per k point
and imaginary frequency $i\omega$.
The k points of the regular grid give the `kgrid` files, and those of the L–Γ–X path give
the `band_0` files, with `ik` running over the 26 band k points.
The frequency nodes (in atomic units) can be found in the `Frequency node & weight:` table of
the standard output `librpa.out`.

:::{dropdown} File format: k-space matrix files
:icon: info

Each file begins with two `int32` values: the matrix dimension $N$
and the scalar byte size `8`.
The $N^2$ matrix elements follow in
row-major order, with each complex element stored as a pair of `float64` values
(real and imaginary parts). The total file size is $8+16N^2$ bytes.
:::

The helper `read_librpa.py` provides functions to read these files.
From the tutorial directory, use the following example to read the exchange matrix
at the first k point of the regular grid, check its Hermiticity, and read the
corresponding correlation matrix at the first imaginary frequency.
If you are using the reference output instead of running your own calculation,
unpack `matrices.tar.gz` in `references/si_k444/librpa/` and set `out` to
`Path("references/si_k444/librpa/librpa.d")`.

```python
from pathlib import Path
import numpy as np
from read_librpa import read_dense

out = Path("inputs/si_k444/librpa/librpa.d")
sx = read_dense(out / "ExxK_kgrid_ispin_0_ik_0.bin")

print("NAO matrix shape:", sx.shape)  # (36, 36)
print("Exchange Hermiticity residual [Ha]:", np.max(np.abs(sx - sx.conj().T)))

sc = read_dense(out / "SigcKF_kgrid_ispin_0_ik_0_ifreq_0.bin")
assert sx.shape == sc.shape
```

### Step 5: k-space matrices in the KS basis

We now examine the same self-energy matrices in the Kohn–Sham (KS) basis.
[`output_exx_ks_mat_k`](runtime-parameter-output-exx-ks-mat-k) and
[`output_gw_sigc_ks_mat_kf`](runtime-parameter-output-gw-sigc-ks-mat-kf) write
$\Sigma^x_{mn}(\mathbf k)$ and $\Sigma^c_{mn}(\mathbf k,i\omega)$, the matrices between the
KS states $|m\mathbf k\rangle$ and $|n\mathbf k\rangle$.
As in Step 4, there are `kgrid` and `band_0` files, and they use the same file format as the k-space NAO files.

By default, LibRPA writes the matrices for all KS states. The output size therefore
scales quadratically with the number of states and linearly with the number of k points
(and frequencies for the correlation self-energy).
If you are interested only in states near the band gap, you can reduce the output size using
[`istate_output_mat_start`](runtime-parameter-istate-output-mat-start) and
[`istate_output_mat_end`](runtime-parameter-istate-output-mat-end).
These parameters select a range of states for both rows and columns of the matrix.
State indices start at zero, and the start index is included while the end index is excluded.
This only reduces the output and does not change the calculation.

For Si in this example, there are 36 KS states including 10 core states.
The valence band maximum and conduction band minimum correspond to state indices
13 and 14, respectively. To retain only the four highest valence states and the
four lowest conduction states (indices 10–17), set
`istate_output_mat_start = 10` and `istate_output_mat_end = 18`.
The examples below assume that the full matrices have been written.

If you only need the diagonal elements of the correlation self-energy,
[`output_gw_sigc_ks_kf`](runtime-parameter-output-gw-sigc-ks-kf) writes them to a text
file, `self_energy_omega.dat`. This file contains the diagonal elements for all
states, k points, and imaginary frequencies, regardless of the state range selected
for the matrix output. If a band path is specified, LibRPA also writes
`self_energy_omega_band_00000.dat` for the band k points.

:::{dropdown} File format: self_energy_omega.dat
:icon: info

The first line contains four integers `nfreq nspin nk nstate`.
The next `nfreq` lines list the imaginary-frequency nodes in Hartree.
Each remaining line contains the real and imaginary parts of one diagonal matrix element.
The elements are ordered by spin, k point, state, and frequency, with the frequency
index varying fastest.

The band file uses the same format. The accompanying `.kidx` file contains the
number of band k points, followed by the band k-point index (`ik`) of each entry.
:::

The following example reads the self-energy matrices in the KS basis and
checks the consistency between the binary matrix output and the diagonal entries in `self_energy_omega.dat`.

```python
from pathlib import Path
import numpy as np
from read_librpa import read_dense, read_ks_diagonal

out = Path("inputs/si_k444/librpa/librpa.d")
freqs, sigc_diag = read_ks_diagonal(out / "self_energy_omega.dat")
print("axes (spin, k, state, frequency):", sigc_diag.shape)  # (1, 64, 36, 16)

ik, ifreq = 0, 0
istart = 0
sc_mn = read_dense(out / f"Sigc_fk_mn_kgrid_ispin_0_ik_{ik}_ifreq_{ifreq}.bin")
diag = np.diag(sc_mn)
print("Max difference of the diagonals [Ha]:",
      np.max(np.abs(diag - sigc_diag[0, ik, istart:istart + len(diag), ifreq])))
sx_mn = read_dense(out / f"Exx_k_mn_kgrid_ispin_0_ik_{ik}.bin")
print("Exchange matrix shape:", sx_mn.shape)  # (36, 36)
```

The diagonal elements from the two files should agree up to the precision of the
text output.
If you have restricted the range of KS states in the matrix output, set `istart`
in the script to the value of `istate_output_mat_start`. This ensures that the
same states are compared.

We now examine the exchange matrix at Γ from the example above.
This matrix is real and symmetric.
As shown in {numref}`fig-exx-ks-gamma`, the two darkest cells correspond to diagonal elements of the core-state block, both with a value of −9.00 Ha.
The largest off-diagonal element, 0.724 Ha, appears at (0, 3) and (3, 0).

```{figure} exx_ks_gamma.png
:name: fig-exx-ks-gamma
:alt: Heatmap of the full 36 by 36 KS exchange matrix at Gamma, with a negative diagonal and equal off-diagonal entries reflected across it.

Exact exchange in the KS basis at Γ for primitive-cell Si. The dashed lines
separate core (0–9), valence (10–13), and conduction states (14–35). The color
scale is linear between $-0.05$ and $0.05$ Ha and logarithmic on either side.
```

:::{dropdown} Plot the KS exchange matrix with Matplotlib

The plot uses all 36 states. To reproduce it with the reference output, set
`out` to `Path("references/si_k444/librpa/librpa.d")` in the example above and use its `sx_mn`.

```python
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm

fig, ax = plt.subplots(figsize=(5.8, 5.1), layout="constrained")
scale = SymLogNorm(linthresh=0.05, vmin=-9, vmax=9, base=10)
image = ax.imshow(sx_mn.real, origin="upper", interpolation="nearest",
                  cmap="RdBu", norm=scale)
ax.set_title(r"$\Sigma^x_{mn}(\Gamma)$")
ax.set_xlabel(r"KS state $n$")
ax.set_ylabel(r"KS state $m$")
ax.set_xticks(range(0, 36, 5))
ax.set_yticks(range(0, 36, 5))
ax.tick_params(top=True, right=True, labeltop=True, labelbottom=False)
for boundary in (9.5, 13.5):
    ax.axhline(boundary, color="0.55", lw=0.7, ls="--")
    ax.axvline(boundary, color="0.55", lw=0.7, ls="--")
cbar = fig.colorbar(image, cax=ax.inset_axes([1.04, 0, 0.045, 1]),
                    ticks=[-9, -1, -0.1, 0, 0.1, 1, 9], format="%g")
cbar.set_label("Exchange matrix element (Ha)")
fig.savefig("exx_ks_gamma.png", dpi=180)
```
:::

### Step 6: Real-space matrices in the NAO basis

In addition to the k-space matrices, LibRPA can write the self-energy in real space
as a collection of atom-pair blocks.
[`output_exx_mat_r`](runtime-parameter-output-exx-mat-r) and
[`output_gw_sigc_mat_rf`](runtime-parameter-output-gw-sigc-mat-rf) write the real-space
matrices $\Sigma^x_{IJ}(\mathbf R)$ and $\Sigma^c_{IJ}(\mathbf R,i\omega)$, respectively.
Each block contains the matrix elements between the NAOs on atom $I$ in the reference
cell and those on atom $J$ in the cell translated by the lattice vector $\mathbf R$.

The atom-pair blocks are distributed among the MPI ranks. In our calculation,
each rank writes one exchange file and one correlation file per imaginary frequency.
Keep the files from all MPI ranks, as we will need them to reconstruct the k-space
matrices in Step 7.

:::{dropdown} File format: real-space block files
:icon: info

Every file starts with a header in native byte order:

| Field | Type | Meaning |
|---|---|---|
| Magic | `char[8]` | `LIBRPAIJ` |
| Byte-order marker | `uint32` | `0x01020304` |
| Version | `int32` | `1` |
| Kind | `int32` | `0` for exchange, `1` for correlation |
| Number of ranks, rank | two `int32` | Size of the writing MPI communicator and the rank of this file |
| Scalar type | `int32` | `0` double, `1` complex double, `2` float, `3` complex float |
| Run identifier | `uint64` | Nonzero, the same in all files of one output |
| Block count | `uint64` | Number of blocks in this file |
| Frequency | `double` | Correlation files only: imaginary frequency in Hartree |

The header occupies 48 bytes for exchange and 56 bytes for correlation.
An index table follows the header, with one record per atom-pair block.
Each record contains seven `int32` values (`R1`, `R2`, `R3`, `I`, `J`, number of rows,
number of columns) and a `uint64` byte offset locating the block data relative to
the start of the file. 
The integers `R1`, `R2`, and `R3` are the components of $\mathbf R$ in the basis of primitive lattice vectors.

The block data follow the index table in row-major order, with rows and columns
corresponding to the NAOs on atoms `I` and `J`, respectively.
:::

To read the real-space matrices, use `read_rspace_set` from `read_librpa.py`.
The function collects the atom-pair blocks from the files written by all four MPI ranks.
In the example below, we read the correlation blocks at the first imaginary frequency,
inspect the shapes and norms of the first six blocks, and then read the exchange blocks.

```python
from pathlib import Path
import numpy as np
from read_librpa import read_rspace_set

out = Path("inputs/si_k444/librpa/librpa.d")

header, sigc = read_rspace_set(out, "SigcRF_ispin_00_s_00_iomega_000_myid_*.bin")
print("omega =", header["omega"], "Ha;", len(sigc), "blocks from", header["nprocs"], "files")
for (R, atom_i, atom_j), matrix in sorted(sigc.items())[:6]:
    print(R, atom_i, atom_j, matrix.shape, np.linalg.norm(matrix))

header, sx = read_rspace_set(out, "ExxR_ispin_00_s_00_myid_*.bin")
print("exchange blocks:", len(sx), "dtype:", next(iter(sx.values())).dtype)
```

You should obtain 256 blocks for exchange and 256 for correlation at the first
imaginary frequency. This follows from the 4×4×4 k-grid: each integer component of
$\mathbf R$ runs from −2 to 1, giving 64 lattice translations. With two Si atoms
in the primitive cell, there are four ordered atom pairs for each translation,
so the total number of blocks is $64\times 2^2=256$.
Each Si atom has 18 NAOs, so all blocks have shape `(18, 18)`.
The exchange blocks are real, whereas the correlation blocks are complex.

```{warning}
Do not confuse `output_gw_sigc_mat_rf` with
[`output_gw_sigc_mat_rt`](runtime-parameter-output-gw-sigc-mat-rt).
The latter writes the even and odd parts of the imaginary-time self-energy used in
the Fourier transform, in a separate binary format intended for debugging.
To obtain $\Sigma^c_{IJ}(\mathbf R,i\omega)$, use `output_gw_sigc_mat_rf`.
```

### Step 7: Reconstruct k-space matrices from real space

Now that we have read the real-space blocks, we can use them to reconstruct the
k-space matrices from Step 4. At the k points of the original unshifted regular
grid, the Fourier transform of each atom-pair block is given by

$$
\Sigma_{IJ}(\mathbf k,z)=\sum_{\mathbf R} e^{i\,\mathbf k \cdot \mathbf R}
\Sigma_{IJ}(\mathbf R,z).
$$

Here $z=i\omega$ for the correlation self-energy and is omitted for exchange.
The following example reconstructs the correlation self-energy matrix at three
k points on the regular grid, using the blocks at the first imaginary frequency.
For each k point, we compare the reconstructed matrix with the matrix written
directly by LibRPA in the same calculation. If you are using the reference
matrices, use the same `out` as in Step 4 and set `dataset = out.parent` to
read `bz_sampling_out` from the unpacked archive.

```python
from pathlib import Path
import numpy as np
from read_librpa import assemble_nao, nao_sizes, read_dense, read_kfrac, read_rspace_set

out = Path("inputs/si_k444/librpa/librpa.d")
dataset = Path("inputs/si_k444/dataset")

kfrac = read_kfrac(dataset / "bz_sampling_out")

_, blocks = read_rspace_set(out, "SigcRF_ispin_00_s_00_iomega_000_myid_*.bin")
atom_sizes = nao_sizes(blocks)
print("NAOs on each atom:", atom_sizes)
for ik in (0, 34, 42):
    direct = read_dense(out / f"SigcKF_kgrid_ispin_0_ik_{ik}_ifreq_0.bin")
    assert sum(atom_sizes) == direct.shape[0]
    sigma_k = sum(
        np.exp(2j * np.pi * kfrac[ik] @ R) * assemble_nao(blocks, R, atom_sizes)
        for R in sorted({key[0] for key in blocks})
    )
    print(ik, kfrac[ik], "max abs error:", np.max(np.abs(sigma_k - direct)),
          "relative Frobenius error:",
          np.linalg.norm(sigma_k - direct) / np.linalg.norm(direct))
```

The function `nao_sizes` determines the number of NAOs on each atom from the
block dimensions. In this example, their sum should be 36, in agreement with
the dimension of the k-space matrix. Both the maximum absolute error and the
relative Frobenius error should be close to numerical precision.
You can repeat the same check for exchange by replacing the real-space and
k-space filenames in the script with `ExxR_ispin_00_s_00_myid_*.bin` and
`f"ExxK_kgrid_ispin_0_ik_{ik}.bin"`, respectively.

The reconstruction above is intended for k points on the original unshifted grid.
On this grid, translations that differ by a Born–von Kármán (BvK) supercell vector
give the same phase factor. At band k points outside the grid, however, the phase
factors can differ. Simply using the stored translations can therefore break
crystal symmetry, particularly for small BvK supercells. To interpolate the
matrices along a band path, LibRPA by default
[averages the phase factors](runtime-parameter-option-bvk-remap) over all equally
near periodic images of each atom pair.

### Step 8 (optional): Spatial decay on an 8×8×8 grid

In this optional step, we use the real-space output to investigate how the exchange
and correlation self-energy blocks decay with increasing distance between atoms.
We increase the k-grid from 4×4×4 to 8×8×8, which doubles the length of each BvK
supercell vector and gives 512 lattice translations. The basis set (`lightdense`)
and the number of minimax frequency points (16) remain unchanged.
You can either perform the 8×8×8 calculation yourself or use the supplied reference
matrices. If you only want to generate the plot, skip the two calculation commands
below and extract the reference matrices instead.

To perform the calculation, first run FHI-aims using the `control.in` and
`geometry.in` provided in `inputs/si_k888/dataset/`.
Run the following command from the tutorial directory:

```bash
cd inputs/si_k888/dataset
mpirun -np 4 /path/to/aims.x > aims.out 2> aims.err
```

Check the files exported by FHI-aims as in Step 2. Then return to the tutorial
directory and run LibRPA using the supplied `librpa.in`, which enables the
output of the real-space matrices.

```bash
cd inputs/si_k888/librpa
mpirun -np 4 /path/to/chi0_main.exe > librpa.out 2> librpa.err
```

If you prefer to use the reference results, unpack `matrices.tar.gz` in
`references/si_k888/librpa/`. It contains the exchange blocks and the correlation
blocks at the first imaginary frequency.

Once the real-space matrices are available, we can examine their spatial decay
by plotting the Frobenius norm of each block $\Sigma_{JI}(\mathbf R,z)$ against
the distance between atom $J$ in the reference cell and the closest periodic image
of atom $I$ under BvK periodicity.
The distance is $|\boldsymbol{\tau}_I-\boldsymbol{\tau}_J+\mathbf R|$
where $\mathbf R$ is the translation corresponding to that image.
Here $\boldsymbol{\tau}_I$ and $\boldsymbol{\tau}_J$ are the atomic positions in the
primitive cell.

With NumPy and Matplotlib installed, run `spatial_decay.py` from the tutorial
directory to generate `spatial_decay.png`.

```bash
python spatial_decay.py
```

If you are using the reference matrices, add `--reference` to this command.

```{figure} spatial_decay.png
:alt: Exchange and correlation block norms in silicon decrease by several orders of magnitude as the distance between the two Si sites increases.

Frobenius norms of the exchange (left) and correlation (right) self-energy
blocks in the NAO basis. The correlation self-energy is evaluated at the first
imaginary frequency, $\omega_0=0.005335$ Ha.
```

As shown in the figure, both the exchange and correlation block norms decrease by
several orders of magnitude as the distance between the atoms increases.
Blocks corresponding to the same distance can have different norms, depending
on the direction of the atom pair. For example, at 11.49 Å, the exchange block
norms range from $1.4\times10^{-4}$ to $1.4\times10^{-3}$ Ha.
