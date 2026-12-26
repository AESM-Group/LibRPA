#!/usr/bin/env python3
"""Check fixed-XC Hartree closure on the complex H2 mesh and off-mesh path."""
import argparse
import csv
import re
import struct
import subprocess
from pathlib import Path

import numpy as np

from verify_hartree_band import (check_hr_operators, check_projection, hartree,
                                 matrix_trace, numerical_rows, prepare, run)


EV = 27.211386245988


def _read_v1_hartree_coulomb_q0(path):
    raw = path.read_bytes()
    marker, iq, naux, value_flag, natoms, nblocks = struct.unpack_from("<6i", raw, 0)
    if marker != -20129433 or iq != 1 or value_flag not in (0, 1):
        raise AssertionError(f"Unexpected Hartree q=0 Coulomb header in {path}")
    atom_naux = struct.unpack_from(f"<{natoms}i", raw, 24)
    offsets = np.cumsum((0, *atom_naux))
    pairs = [(i, j) for i in range(natoms) for j in range(i, natoms)]
    metric = np.zeros((naux, naux), dtype=np.complex128)
    pos = 24 + 4 * natoms
    for _ in range(nblocks):
        ipair, boff = struct.unpack_from("<iq", raw, pos)
        pos += 12
        i, j = pairs[ipair]
        ni, nj = atom_naux[i], atom_naux[j]
        dtype = np.complex128 if value_flag == 1 else np.float64
        block = np.frombuffer(raw, dtype=dtype, count=ni * nj, offset=boff).reshape(ni, nj)
        si, sj = slice(offsets[i], offsets[i + 1]), slice(offsets[j], offsets[j + 1])
        metric[si, sj] = block
        if i != j:
            metric[sj, si] = block.conj().T
    return atom_naux, metric


def _read_v1_hartree_cs(path, atom_nao, atom_naux):
    raw = path.read_bytes()
    marker, natom, _, nblocks, _ = struct.unpack_from("<iiiqq", raw, 0)
    if marker != -10267453 or natom != len(atom_nao):
        raise AssertionError(f"Unexpected Hartree Cs v1 header in {path}")
    records = []
    pos = 28
    for _ in range(nblocks):
        ia1, ia2, rx, ry, rz, _, boff = struct.unpack_from("<iiiiidq", raw, pos)
        pos += 36
        i, j = ia1 - 1, ia2 - 1
        ni, nj, nmu = atom_nao[i], atom_nao[j], atom_naux[i]
        # Binary v1 stores (ao_i, ao_j, aux_i) in C order; transpose to (aux_i, ao_i, ao_j).
        block = np.frombuffer(raw, dtype=np.float64, count=ni * nj * nmu, offset=boff)
        tensor = block.reshape(ni, nj, nmu).transpose(2, 0, 1)
        records.append((i, j, (rx, ry, rz), tensor))
    return records


def check_independent_hartree_field(directory, state=1):
    """Independently reconstruct Delta D from traced orbitals/occupations and
    evaluate Delta V_H(k) from the raw binary v1 metric and unwrapped Cs blocks.
    """
    dataset = directory.parent / "dataset"
    atom_naux, metric = _read_v1_hartree_coulomb_q0(
        dataset / "v1_coulomb_hartree_iq_1_rank0.dat")
    atom_nao = (5, 5)
    nao = sum(atom_nao)
    naux = sum(atom_naux)
    ao_offsets = np.cumsum((0, *atom_nao))
    aux_offsets = np.cumsum((0, *atom_naux))
    cs_records = _read_v1_hartree_cs(
        dataset / "v1_Cs_hartree_data_0.txt", atom_nao, atom_naux)

    matrices = matrix_trace(directory, 0)
    densities = {}
    for target in (0, state):
        d = np.zeros((3, nao, nao), dtype=np.complex128)
        for k in range(3):
            c = matrices[target, "wfc_spinor0", 0, k]
            occ = matrices[target, "occupation", 0, k][0, :nao].real
            if not np.isfinite(c).all() or not np.isfinite(occ).all():
                raise AssertionError("Nonfinite traced wavefunction or occupation")
            d[k] = (c.T * occ) @ c.conj()
        densities[target] = d
    delta_d = densities[state] - densities[0]

    q_tensor = np.zeros((3, naux, nao, nao), dtype=np.complex128)
    for k in range(3):
        kz = k / 3.0
        for i, j, (_, _, rz), tensor in cs_records:
            phase = np.exp(2j * np.pi * kz * rz)
            sa = slice(aux_offsets[i], aux_offsets[i + 1])
            si = slice(ao_offsets[i], ao_offsets[i + 1])
            sj = slice(ao_offsets[j], ao_offsets[j + 1])
            q_tensor[k, sa, si, sj] += phase * tensor
            q_tensor[k, sa, sj, si] += np.conj(phase) * tensor.transpose(0, 2, 1)

    aux_charge = np.einsum("kqcd,kdc->q", q_tensor, delta_d)
    aux_potential = metric @ aux_charge
    expected_ao = np.einsum("kpab,p->kab", q_tensor, aux_potential)

    reported_ao, _ = hartree(directory)
    error, signal = 0.0, 0.0
    for k in range(3):
        actual = reported_ao[state, "updated", k]
        np.testing.assert_allclose(expected_ao[k], actual, atol=2e-12, rtol=0, equal_nan=False)
        error = max(error, float(np.max(np.abs(expected_ao[k] - actual))))
        signal = max(signal, float(np.max(np.abs(expected_ao[k]))))
    if not np.isfinite(error) or error > 2e-12 or signal < 1e-5:
        raise AssertionError(
            f"Independent Hartree field mismatch: error={error}, signal={signal}")
    return error, signal


def verify_solution(directory, coefficients, keep=None):
    error, signal = check_projection(directory, coefficients)
    print(directory.name, "projection_Ha", error, "path_signal_Ha", signal)
    eigenvalues = np.atleast_2d(np.loadtxt(directory / "qsgw_eigenvalues.dat"))
    fermi = np.atleast_2d(np.loadtxt(directory / "qsgw_iterations.dat"))[:, 4]
    if (eigenvalues.ndim != 2 or eigenvalues.shape[1] != 9
            or not np.isfinite(eigenvalues).all() or not np.isfinite(fermi).all()):
        raise AssertionError("Malformed or nonfinite QSGW eigenvalue/iteration trace")
    with (directory / "qsgw_qp.csv").open() as stream:
        qp = list(csv.DictReader(stream))
    peak = 0.
    change = 0.
    subtraction = 0.
    seen_qp = set()
    for channel in (0, 1):
        matrices = matrix_trace(directory, channel)
        # The entering Hartree potential must be removed from the static
        # operator before subtracting it in the quasiparticle equation.
        for row in qp:
            if row["channel"] != ("grid", "band")[channel]:
                continue
            if int(row["solver_info"]) != 0:
                raise AssertionError("QP root failure")
            t, update = int(row["state_index"]), int(row["gw_update"])
            spin, k, b = int(row["spin"]), int(row["kpoint"])-1, int(row["band"])-1
            qp_key = (t, update, channel, spin, k, b)
            if qp_key in seen_qp:
                raise AssertionError(f"Duplicate QP entry: {qp_key}")
            seen_qp.add(qp_key)
            h0 = matrices[0, "h0", 0, k]
            h = h0 if t == 0 else matrices[t, "mixed_h", 0, k]
            u = np.eye(10) if t == 0 else matrices[t, "rotation_u", 0, k]
            v = h - h0 + matrices[0, "vxc_dft", 0, k] - matrices[t, "delta_vh_entering", 0, k]
            expected = (u.conj().T @ v @ u)[b, b].real * EV
            value = float(row["vstatic_eV"])
            np.testing.assert_allclose(expected, value, atol=6e-11, rtol=0, equal_nan=False)
            subtraction = max(subtraction, abs(expected-value))
        for state in (1, 2):
            for k in range(3):
                # Reconstruct the operator with the output density. The
                # window is frozen using the entering eigenvalues.
                expected = (matrices[0, "h0", 0, k] - matrices[0, "vxc_dft", 0, k]
                            + matrices[state, "exx", 0, k] + matrices[state, "vc", 0, k]
                            + matrices[state, "delta_vh_updated", 0, k])
                if keep is not None:
                    prev_rows = eigenvalues[(eigenvalues[:, 0] == state-1)
                                            & (eigenvalues[:, 1] == channel)
                                            & (eigenvalues[:, 2] == 0)
                                            & (eigenvalues[:, 3] == k)]
                    if prev_rows.shape != (10, 9) or not np.array_equal(prev_rows[:, 7].astype(int), np.arange(10)):
                        raise AssertionError("Incomplete entering eigenvalue block")
                    previous = prev_rows[:, -1]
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
                                   & (eigenvalues[:, 2] == 0) & (eigenvalues[:, 3] == k)]
                if rows.shape != (10, 9) or not np.array_equal(rows[:, 7].astype(int), np.arange(10)):
                    raise AssertionError("Incomplete updated eigenvalue block")
                np.testing.assert_allclose(np.linalg.eigvalsh(actual)*EV,
                                           rows[:, -1], atol=1e-8, rtol=0, equal_nan=False)
    expected_qp = {
        (t, t + 1, ch, 1, k, b)
        for t in (0, 1) for ch in (0, 1) for k in range(3) for b in range(10)
    }
    if seen_qp != expected_qp:
        raise AssertionError("Incomplete QP trace")
    grid_matrices = matrix_trace(directory, 0)
    expected_hr = {
        0: [grid_matrices[0, "h0", 0, k] for k in range(3)],
        1: [grid_matrices[1, "mixed_h", 0, k] for k in range(3)],
        2: [grid_matrices[2, "mixed_h", 0, k] for k in range(3)],
    }
    signal_hr = {
        1: [grid_matrices[1, "mixed_h", 0, k] - grid_matrices[1, "raw_h", 0, k]
            for k in range(3)],
    }
    hr_error, hr_mesh_error, hr_signal = check_hr_operators(
        directory, expected_hr, signal_hr, matrices=grid_matrices)
    if (not np.isfinite(hr_error) or hr_error > 2e-11 or
            not np.isfinite(hr_mesh_error) or hr_mesh_error > 2e-11 or hr_signal < 1e-5):
        raise AssertionError(
            f"Inner HR export mismatch: path={hr_error}, mesh={hr_mesh_error}, signal={hr_signal}")
    print(directory.name, "hr_grid_path_Ha", hr_error, "hr_mesh_Ha", hr_mesh_error,
          "hr_inner_signal_Ha", hr_signal)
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
    ind_error, ind_signal = check_independent_hartree_field(parallel, state=1)
    print(parallel.name, "independent_hartree_ao_Ha", ind_error,
          "independent_hartree_signal_Ha", ind_signal)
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
