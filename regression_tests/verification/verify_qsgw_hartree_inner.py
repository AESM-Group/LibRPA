#!/usr/bin/env python3
"""Check fixed-XC Hartree closure on the complex H2 mesh and off-mesh path."""
import argparse
import csv
import re
import subprocess
from pathlib import Path

import numpy as np

from verify_hartree_band import (check_projection, matrix_trace, numerical_rows,
                                 prepare, run)


EV = 27.211386245988


def verify_solution(directory, coefficients, keep=None):
    error, signal = check_projection(directory, coefficients)
    print(directory.name, "projection_Ha", error, "path_signal_Ha", signal)
    eigenvalues = np.loadtxt(directory / "qsgw_eigenvalues.dat")
    fermi = np.loadtxt(directory / "qsgw_iterations.dat")[:, 4]
    with (directory / "qsgw_qp.csv").open() as stream:
        qp = list(csv.DictReader(stream))
    peak = 0.
    change = 0.
    subtraction = 0.
    count = 0
    for channel in (0, 1):
        matrices = matrix_trace(directory, channel)
        # The entering Hartree potential must be removed from the static
        # operator before subtracting it in the quasiparticle equation.
        for row in qp:
            if row["channel"] != ("grid", "band")[channel]:
                continue
            t, k, b = int(row["state_index"]), int(row["kpoint"])-1, int(row["band"])-1
            h0 = matrices[0, "h0", 0, k]
            h = h0 if t == 0 else matrices[t, "mixed_h", 0, k]
            u = np.eye(10) if t == 0 else matrices[t, "rotation_u", 0, k]
            v = h - h0 + matrices[0, "vxc_dft", 0, k] - matrices[t, "delta_vh_entering", 0, k]
            expected = (u.conj().T @ v @ u)[b, b].real * EV
            value = float(row["vstatic_eV"])
            np.testing.assert_allclose(expected, value, atol=6e-11, rtol=0, equal_nan=False)
            subtraction = max(subtraction, abs(expected-value))
            count += 1
        for state in (1, 2):
            for k in range(3):
                # Reconstruct the operator with the output density. The
                # window is frozen using the entering eigenvalues.
                expected = (matrices[0, "h0", 0, k] - matrices[0, "vxc_dft", 0, k]
                            + matrices[state, "exx", 0, k] + matrices[state, "vc", 0, k]
                            + matrices[state, "delta_vh_updated", 0, k])
                if keep is not None:
                    previous = eigenvalues[(eigenvalues[:, 0] == state-1)
                                           & (eigenvalues[:, 1] == channel)
                                           & (eigenvalues[:, 3] == k), -1]
                    limit = np.count_nonzero(previous < fermi[state-1]) + keep
                    if previous.size != 10 or not 0 < limit < 10:
                        raise AssertionError("Expected a partial active window")
                    high = np.arange(limit, 10)
                    expected[limit:, :] = expected[:, limit:] = 0.
                    expected[high, high] = matrices[0, "h0", 0, k][high, high] + 2./EV
                actual = matrices[state, "mixed_h", 0, k]
                np.testing.assert_allclose(actual, expected, atol=1.01e-9/EV, rtol=0, equal_nan=False)
                peak = max(peak, float(np.max(abs(actual - expected))) * EV)
                if state == 1:
                    change = max(change, float(np.max(abs(actual - matrices[state, "raw_h", 0, k]))))
                rows = eigenvalues[(eigenvalues[:, 0] == state) & (eigenvalues[:, 1] == channel)
                                   & (eigenvalues[:, 3] == k)]
                np.testing.assert_allclose(np.linalg.eigvalsh(actual)*EV,
                                           rows[:, -1], atol=1e-8, rtol=0, equal_nan=False)
    if count != 2 * 2 * 3 * 10:
        raise AssertionError("Incomplete QP trace")
    print(directory.name, "static_subtraction_eV", subtraction)
    print(directory.name, "closure_eV", peak, "first_correction_Ha", change)
    if not np.isfinite(peak) or peak > 1.01e-9 or change < 1e-5:
        raise AssertionError("Missing or inconsistent fixed-XC Hartree feedback")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=4)
    args = parser.parse_args()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=False)
    exe = args.binary.resolve()
    text, coefficients = prepare(work)
    text, changed = re.subn(r"(?m)^qsgw_hartree_inner *= *false$", "", text)
    if changed != 1:
        raise AssertionError("Expected the historical lagged feedback fixture")
    serial = run(exe, work, text, "libri", 1, 2)
    parallel = run(exe, work, text, "parallel", args.ranks, 2)
    first = run(exe, work, text, "first", args.ranks, 1)
    resumed = run(exe, work, text, "resume", args.ranks, 2, str(first / "qsgw_checkpoint.bin"))
    for directory in (serial, parallel):
        verify_solution(directory, coefficients)
    cut = text.replace("qsgw_cut_mode = 0", "qsgw_cut_mode = 1\nqsgw_unoccupied_keep = 3")
    verify_solution(run(exe, work, cut, "cut", args.ranks, 2), coefficients, keep=3)
    for directory in (parallel, resumed):
        for filename in ("qsgw_eigenvalues.dat", "qsgw_qp.csv"):
            state = None if directory == parallel else (1 if filename.endswith(".csv") else 2)
            a = numerical_rows(serial, filename, state)
            b = numerical_rows(directory, filename, state)
            np.testing.assert_allclose(a, b, atol=1e-7, rtol=0, equal_nan=False)
            print(directory.name, filename, "max_difference_eV", np.max(abs(a-b)))
    for label, options, restart, message in [
        ("limit", "qsgw_hartree_max_iter = 1", None, "Hartree inner loop did not converge"),
        ("mismatch", "qsgw_hartree_inner = false", str(first / "qsgw_checkpoint.bin"),
         "Hartree inner loop setting differs"),
    ]:
        try:
            run(exe, work, text + "\n" + options + "\n", label, args.ranks, 2, restart)
        except subprocess.CalledProcessError:
            if message not in (work / label / "run.log").read_text():
                raise
            if (work / label / "qsgw_checkpoint.bin").exists():
                raise AssertionError("Failed solve published a checkpoint")
            if (work / label / "hrs1_nao_qsgw_iter_0001.csr").exists():
                raise AssertionError("Failed solve exported an unaccepted Hamiltonian")
            print(label, "rejected as expected")
        else:
            raise AssertionError("Unexpected success for " + label)


if __name__ == "__main__":
    main()
