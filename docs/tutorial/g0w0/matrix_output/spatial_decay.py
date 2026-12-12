"""Plot the spatial decay of the Si self-energy in Step 8 of the tutorial."""

import argparse
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator
import numpy as np

from read_librpa import read_rspace_set


def pair_distances(geometry, keys):
    """Return the shortest periodic Si–Si distances in Å for the 8×8×8 grid."""
    # The supplied geometry lists three lattice vectors followed by two atom_frac rows.
    lattice = np.loadtxt(geometry, max_rows=3, usecols=(1, 2, 3))
    atoms = np.loadtxt(geometry, skiprows=3, usecols=(1, 2, 3))

    # In the nonorthogonal Si cell, the stored R need not give the shortest
    # distance. Search the central BvK supercell and its 26 neighbors.
    shifts = 8 * np.array(list(product((-1, 0, 1), repeat=3)))
    distances = []
    # For a block (R, J, I), atom J is in the reference cell and I is in cell R.
    for R, j, i in keys:
        dr = atoms[i] - atoms[j] + R
        distances.append(np.linalg.norm((dr + shifts) @ lattice, axis=1).min())
    return np.array(distances)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="plot the supplied reference matrices")
    args = parser.parse_args()
    root = Path("references" if args.reference else "inputs") / "si_k888"
    out = root / "librpa/librpa.d"
    _, sx = read_rspace_set(out, "ExxR_ispin_00_s_00_myid_*.bin")
    header, sc = read_rspace_set(out, "SigcRF_ispin_00_s_00_iomega_000_myid_*.bin")

    # Use the same block order for the distances and both sets of norms.
    keys = sorted(sx)
    if sx.keys() != sc.keys() or len(keys) != 8**3 * 2**2:
        raise ValueError("Expected all 2048 atom-pair blocks from the 8×8×8 Si calculation")
    distances = pair_distances(Path("inputs/si_k888/dataset/geometry.in"), keys)

    labels = (r"$\|\Sigma^x_{JI}(\mathbf{R})\|_{\mathrm{F}}$ (Ha)",
              r"$\|\Sigma^c_{JI}(\mathbf{R}, i\omega_0)\|_{\mathrm{F}}$ (Ha)")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained")
    for ax, label, blocks in zip(axes, labels, (sx, sc)):
        norms = [np.linalg.norm(blocks[key], "fro") for key in keys]
        ax.scatter(distances, norms, s=16, linewidths=0, color="#006b80")
        ax.set_yscale("log")
        ax.set_ylim(2.5e-7, 25)
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
        ax.set_xlim(-0.6, 22.5)
        ax.set_xticks(range(0, 21, 4))
        ax.set_xlabel(r"$|\boldsymbol{\tau}_I - \boldsymbol{\tau}_J + \mathbf{R}|$ (Å)", fontsize=13)
        ax.set_ylabel(label, fontsize=13)
        ax.tick_params(which="both", direction="in", top=True, right=True)
    axes[1].text(0.96, 0.94, rf"$\omega_0 = {header['omega']:.6f}$ Ha",
                 transform=axes[1].transAxes, ha="right", va="top", fontsize=11)
    fig.savefig("spatial_decay.png", dpi=180)


if __name__ == "__main__":
    main()
