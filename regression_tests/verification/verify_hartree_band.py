#!/usr/bin/env python3
"""Finite SciPy/ABACUS H2 path control for mesh-interpolated Hartree feedback.

The mesh is native ABACUS data. SciPy constructs three off-mesh path states
from its saved H(R)/S(R); zero path Vxc defines a numerical integration control,
not an ABACUS NSCF result or a material benchmark. GW/QSGW runs on those states.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "utilities"))
from restore_abacus_csr_precision import read_csr

PATH_K = (0.173, -0.219, 0.5)
HARTREE_NUMERIC_COLUMNS = (
    "re_Ha", "im_Ha", "re_eV", "im_eV",
    "ao_max_Ha", "ao_frobenius_Ha", "ks_max_Ha", "ks_frobenius_Ha", "ks_max_diagonal_Ha",
    "ao_max_eV", "ao_frobenius_eV", "ks_max_eV", "ks_frobenius_eV", "ks_max_diagonal_eV",
    "electrons", "density_delta_frobenius",
)
QP_NUMERIC_COLUMNS = (
    "kx", "ky", "kz", "occupation",
    "e0_eV", "vstatic_eV", "sigma_x_eV",
    "re_sigma_c_effective_eV", "im_sigma_c_eV", "eqp_eV",
)


def prepare(work):
    from scipy.linalg import eigh
    case = ROOT / "regression_tests/testcases/qsgw_abacus_H2_hartree"
    with tarfile.open(case / "dataset.tar.gz") as archive:
        archive.extractall(work)
    dataset = work / "dataset"
    hr = read_csr(dataset / "hrs1_nao.csr")
    sr = read_csr(dataset / "srs1_nao.csr")
    coefficients = []
    for index, q in enumerate(PATH_K, 1):
        def fourier(blocks):
            matrix = sum(np.exp(2j * np.pi * q * r[2]) * m for r, m in blocks.items())
            return np.triu(matrix) + np.triu(matrix, 1).conj().T
        energy, c = eigh(fourier(hr) / 2, fourier(sr))
        coefficients.append(c)
        (dataset / f"band_KS_eigenvector_k_{index:05d}.txt").write_bytes(
            np.asarray(c.T, dtype="=c16").tobytes())
        (dataset / f"band_KS_eigenvalue_k_{index:05d}.txt").write_text("".join(
            f"{band+1} 0 {2 if band == 0 else 0} {value:.17e} 0\n"
            for band, value in enumerate(energy)))
        (dataset / f"band_vxck{index}_nao.txt").write_text(
            "# rows 10\n# columns 10\n" + "".join(
                f"Row {i+1}\n" + " ".join("(0,0)" for _ in range(i, 10)) + "\n"
                for i in range(10)))
    (dataset / "band_kpath_info").write_text("10 10 1 3\n" + "".join(
        f"0 0 {q:.17e}\n" for q in PATH_K))
    return (case / "librpa/librpa.in").read_text(), coefficients


def run(binary, work, text, name, ranks, iterations, restart=None):
    directory = work / name
    directory.mkdir()
    overrides = {"qsgw_min_iter": "1", "qsgw_max_iter": str(iterations),
                 "option_bvk_remap": "1", "qsgw_restart_file": restart or "none"}
    lines = [line for line in text.splitlines()
             if line.split("=", 1)[0].strip() not in overrides]
    lines.extend(f"{key} = {value}" for key, value in overrides.items())
    (directory / "librpa.in").write_text("\n".join(lines) + "\n")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", I_MPI_CBWR="2", MKL_CBWR="COMPATIBLE")
    with (directory / "run.log").open("w") as log:
        subprocess.run(["mpirun", "-np", str(ranks), str(binary)], cwd=directory,
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
    return directory


def hartree(directory):
    with (directory / "qsgw_hartree.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise AssertionError("Empty qsgw_hartree.csv")
    matrices, path = {}, {}
    seen_ao, seen_ks, seen_diag, seen_summary = {}, {}, {}, set()
    for row in rows:
        for col in HARTREE_NUMERIC_COLUMNS:
            if not np.isfinite(float(row[col])):
                raise AssertionError(f"Nonfinite {col} in qsgw_hartree.csv")
        channel, kind = row["channel"], row["kind"]
        spin, k = int(row["spin"]), int(row["kpoint"]) - 1
        if channel not in ("grid", "band") or spin != 1 or not 0 <= k < 3:
            raise AssertionError(f"Invalid Hartree row key: channel={channel}, spin={spin}, k={k}")
        key = (int(row["state_index"]), row["phase"], k)
        raw_i, raw_j = int(row["row"]), int(row["column"])
        z = complex(float(row["re_Ha"]), float(row["im_Ha"]))
        if kind == "summary":
            if (raw_i, raw_j) != (0, 0) or (channel, key) in seen_summary:
                raise AssertionError(f"Invalid or duplicate Hartree summary row: {channel}, {key}")
            seen_summary.add((channel, key))
        elif kind == "ao" and channel == "grid":
            i, j = raw_i - 1, raw_j - 1
            if not (0 <= i < 10 and 0 <= j < 10):
                raise AssertionError(f"Out-of-range Hartree AO index: {(raw_i, raw_j)}")
            indices = seen_ao.setdefault(key, set())
            if (i, j) in indices:
                raise AssertionError(f"Duplicate Hartree AO index {(i, j)} for {key}")
            indices.add((i, j))
            matrices.setdefault(key, np.zeros((10, 10), complex))[i, j] = z
        elif kind == "ks" and channel == "grid":
            i, j = raw_i - 1, raw_j - 1
            if not (0 <= i < 10 and 0 <= j < 10):
                raise AssertionError(f"Out-of-range Hartree KS index: {(raw_i, raw_j)}")
            indices = seen_ks.setdefault(key, set())
            if (i, j) in indices:
                raise AssertionError(f"Duplicate Hartree KS index {(i, j)} for {key}")
            indices.add((i, j))
        elif kind == "ks_diagonal" and channel == "band":
            i, j = raw_i - 1, raw_j - 1
            if not (0 <= i < 10 and i == j):
                raise AssertionError(f"Invalid Hartree band diagonal index: {(raw_i, raw_j)}")
            indices = seen_diag.setdefault(key, set())
            if i in indices:
                raise AssertionError(f"Duplicate Hartree band diagonal index {i} for {key}")
            indices.add(i)
            path.setdefault(key, np.zeros(10, complex))[i] = z
        else:
            raise AssertionError(f"Unexpected Hartree channel/kind combination: {(channel, kind)}")
    if not matrices or not path:
        raise AssertionError("Missing grid AO or band KS-diagonal Hartree blocks")
    full_square = {(r, c) for r in range(10) for c in range(10)}
    full_diag = set(range(10))
    state_phases = {(s, p) for s, p, _ in matrices} | {(s, p) for s, p, _ in path}
    expected_grid_keys = {(s, p, k) for s, p in state_phases for k in range(3)}
    expected_band_keys = {(s, p, k) for s, p in state_phases for k in range(len(PATH_K))}
    if set(matrices) != expected_grid_keys or set(path) != expected_band_keys:
        raise AssertionError("Incomplete (state, phase, k) coverage in qsgw_hartree.csv")
    for key in expected_grid_keys:
        if (seen_ao.get(key) != full_square or seen_ks.get(key) != full_square
                or ("grid", key) not in seen_summary or not np.isfinite(matrices[key]).all()):
            raise AssertionError(f"Incomplete or nonfinite grid Hartree block for {key}")
    for key in expected_band_keys:
        if (seen_diag.get(key) != full_diag or ("band", key) not in seen_summary
                or not np.isfinite(path[key]).all()):
            raise AssertionError(f"Incomplete or nonfinite band Hartree diagonal for {key}")
    return matrices, path


def check_projection(directory, coefficients):
    matrices, path = hartree(directory)
    expected_keys = {
        (state, phase, k)
        for state, phase in ((0, "entering"), (1, "updated"), (1, "entering"), (2, "updated"))
        for k in range(len(PATH_K))
    }
    if set(path) != expected_keys or set(matrices) != expected_keys:
        raise AssertionError(f"Unexpected Hartree projection keys: grid={len(matrices)}, band={len(path)}")
    error, signal = 0.0, 0.0
    # For this 1x1x3 mesh and these atom coordinates, each nearest atom-pair
    # image is Rz=-1,0,+1. Its cardinal interpolant is analytic.
    for state, phase, k in sorted(expected_keys):
        actual = path[state, phase, k]
        expected = sum((1 + 2*np.cos(2*np.pi*(PATH_K[k] - mesh/3))) / 3 *
                       matrices[state, phase, mesh] for mesh in range(3))
        diagonal = np.diag(coefficients[k].conj().T @ expected @ coefficients[k])
        if not (np.isfinite(expected).all() and np.isfinite(diagonal).all()
                and np.isfinite(actual).all()):
            raise AssertionError(f"Nonfinite Hartree path projection at {(state, phase, k)}")
        error = max(error, float(np.max(np.abs(diagonal - actual))))
        signal = max(signal, float(np.max(np.abs(actual))))
    if not np.isfinite(error) or not np.isfinite(signal) or signal < 1e-5 or error > 2e-12:
        raise AssertionError(f"Hartree path projection: count={len(path)}, signal={signal}, error={error}")
    return error, signal


def matrix_trace(directory, selected_channel):
    if selected_channel not in (0, 1):
        raise AssertionError(f"Invalid matrix trace channel: {selected_channel}")
    matrices = {}
    seen = {}
    for line in (directory / "qsgw_matrices.dat").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 11:
            raise AssertionError(f"Malformed qsgw_matrices.dat line: {line}")
        state, channel, component, spin, k = (int(fields[0]), int(fields[1]),
                                             fields[2], int(fields[3]), int(fields[4]))
        freq_index = int(fields[5])
        freq_ha, re_val, im_val = float(fields[6]), float(fields[9]), float(fields[10])
        if not (np.isfinite(freq_ha) and np.isfinite(re_val) and np.isfinite(im_val)):
            raise AssertionError("Nonfinite value in qsgw_matrices.dat")
        if channel != selected_channel or freq_index != -1:
            continue
        n_rows = 1 if component == "occupation" else 10
        row_idx, col_idx = int(fields[7]), int(fields[8])
        if spin != 0 or not (0 <= k < 3 and 0 <= row_idx < n_rows and 0 <= col_idx < 10):
            raise AssertionError(
                f"Out-of-range matrix trace index: {(state, component, spin, k, row_idx, col_idx)}")
        key = (state, component, spin, k)
        indices = seen.setdefault(key, set())
        if (row_idx, col_idx) in indices:
            raise AssertionError(f"Duplicate matrix trace entry {(row_idx, col_idx)} for {key}")
        indices.add((row_idx, col_idx))
        block = matrices.setdefault(key, np.zeros((10, 10), complex))
        block[row_idx, col_idx] = complex(re_val, im_val)
    if not matrices:
        raise AssertionError(f"No static blocks found for channel {selected_channel}")
    for key, indices in seen.items():
        expected_count = 10 if key[1] == "occupation" else 100
        if len(indices) != expected_count or not np.isfinite(matrices[key]).all():
            raise AssertionError(f"Incomplete or nonfinite matrix block for {key}")
    return matrices


def check_feedback(directory):
    matrices = matrix_trace(directory, 1)
    assembly, subtraction, signal, spectrum = 0.0, 0.0, 0.0, 0.0
    eigenvalues = np.atleast_2d(np.loadtxt(directory / "qsgw_eigenvalues.dat"))
    if eigenvalues.ndim != 2 or eigenvalues.shape[1] != 9 or not np.isfinite(eigenvalues).all():
        raise AssertionError("Malformed or nonfinite qsgw_eigenvalues.dat")
    for iteration in (1, 2):
        for k in range(3):
            h0, vxc = matrices[0, "h0", 0, k], matrices[0, "vxc_dft", 0, k]
            delta = matrices[iteration - 1, "delta_vh_entering", 0, k]
            expected = h0 - vxc + matrices[iteration, "exx", 0, k] + matrices[iteration, "vc", 0, k] + delta
            raw_h = matrices[iteration, "raw_h", 0, k]
            if not (np.isfinite(expected).all() and np.isfinite(raw_h).all() and np.isfinite(delta).all()):
                raise AssertionError("Nonfinite band effective Hamiltonian block")
            assembly = max(assembly, float(np.max(np.abs(raw_h - expected))))
            rows = eigenvalues[(eigenvalues[:, 0] == iteration) & (eigenvalues[:, 1] == 1)
                               & (eigenvalues[:, 2] == 0) & (eigenvalues[:, 3] == k)]
            if rows.shape != (10, 9) or not np.array_equal(rows[:, 7].astype(int), np.arange(10)):
                raise AssertionError(f"Incomplete or duplicate band eigenvalues at {(iteration, k)}")
            spectrum = max(spectrum, float(np.max(np.abs(np.linalg.eigvalsh(expected)*27.211386245988 - rows[:, -1]))))
            signal = max(signal, float(np.max(np.abs(delta))))
    seen_band_qp = set()
    with (directory / "qsgw_qp.csv").open() as handle:
        for row in csv.DictReader(handle):
            for col in QP_NUMERIC_COLUMNS:
                if not np.isfinite(float(row[col])):
                    raise AssertionError(f"Nonfinite {col} in qsgw_qp.csv")
            if int(row["solver_info"]) != 0:
                raise AssertionError("QP root failure")
            if row["channel"] != "band":
                continue
            state, update = int(row["state_index"]), int(row["gw_update"])
            spin, k, b = int(row["spin"]) - 1, int(row["kpoint"]) - 1, int(row["band"]) - 1
            if state not in (0, 1) or update != state + 1 or spin != 0 or not (0 <= k < 3 and 0 <= b < 10):
                raise AssertionError(f"Invalid band QP index: {(state, update, spin, k, b)}")
            if (state, k, b) in seen_band_qp:
                raise AssertionError(f"Duplicate band QP entry: {(state, k, b)}")
            seen_band_qp.add((state, k, b))
            h0, vxc = matrices[0, "h0", 0, k], matrices[0, "vxc_dft", 0, k]
            delta = matrices[state, "delta_vh_entering", 0, k]
            h = h0 if state == 0 else matrices[state, "mixed_h", 0, k]
            u = np.eye(10) if state == 0 else matrices[state, "rotation_u", 0, k]
            expected = float(np.diag(u.conj().T @ (h - h0 + vxc - delta) @ u)[b].real)
            vstatic_ha = float(row["vstatic_eV"]) / 27.211386245988
            if not (np.isfinite(expected) and np.isfinite(vstatic_ha)):
                raise AssertionError("Nonfinite static QP subtraction")
            subtraction = max(subtraction, abs(expected - vstatic_ha))
    expected_band_qp = {(s, k, b) for s in (0, 1) for k in range(3) for b in range(10)}
    if seen_band_qp != expected_band_qp:
        raise AssertionError(f"Incomplete band QP entries: got {len(seen_band_qp)}")
    if (not np.isfinite([signal, assembly, subtraction, spectrum]).all()
            or signal < 1e-5 or assembly > 2e-12 or subtraction > 2e-12 or spectrum > 1e-8):
        raise AssertionError((signal, assembly, subtraction, spectrum))
    return {"band_assembly_Ha": assembly, "band_QP_subtraction_Ha": subtraction,
            "band_spectrum_eV": spectrum, "nonzero_feedback_Ha": signal}


def check_hr_operators(directory, expected_by_iter, signal_by_iter=None, matrices=None):
    """Compare exported Ry CSR files against expected grid KS operators (in Ha).

    Converts exported CSR matrices from Ry to Ha, checks direct mesh projections
    and the complete native-baseline interpolant on both mesh and off-mesh points.
    """
    if matrices is None:
        matrices = matrix_trace(directory, 0)
    native = read_csr(directory.parent / "dataset/hrs1_nao.csr")
    overlap = read_csr(directory.parent / "dataset/srs1_nao.csr")

    def fourier(blocks, q, scale=1):
        return sum(np.exp(2j*np.pi*q*r[2]) * m * scale for r, m in blocks.items())

    refs, duals = [], []
    for k in range(3):
        c = matrices[0, "wfc_spinor0", 0, k].T
        s = fourier(overlap, k/3)
        s = np.triu(s) + np.triu(s, 1).conj().T
        refs.append(c)
        duals.append(s @ c @ np.linalg.inv(c.conj().T @ s @ c))

    error, mesh_error, signal = 0.0, 0.0, 0.0
    for iteration, expected_list in expected_by_iter.items():
        exported = read_csr(directory / f"hrs1_nao_qsgw_iter_{iteration:04d}.csr")
        corrections, signal_ao = [], []
        for k, (c, dual, expected) in enumerate(zip(refs, duals, expected_list)):
            exported_k = fourier(exported, k/3, .5)
            projected_k = c.conj().T @ exported_k @ c
            if not (np.isfinite(projected_k).all() and np.isfinite(expected).all()):
                raise AssertionError("Nonfinite mesh HR projection")
            mesh_error = max(mesh_error, float(np.max(abs(projected_k - expected))))
            corrections.append(dual @ expected @ dual.conj().T - fourier(native, k/3, .5))
            if signal_by_iter is not None and iteration in signal_by_iter:
                signal_ao.append(dual @ signal_by_iter[iteration][k] @ dual.conj().T)
        for q in (0, 1/3, 2/3, *PATH_K):
            weights = [(1+2*np.cos(2*np.pi*(q-k/3)))/3 for k in range(3)]
            expected_ao = fourier(native, q, .5) + sum(w*m for w, m in zip(weights, corrections))
            value = fourier(exported, q, .5)
            if not (np.isfinite(expected_ao).all() and np.isfinite(value).all()):
                raise AssertionError("Nonfinite interpolated HR operator")
            error = max(error, float(np.max(abs(value-expected_ao))))
            if signal_ao:
                signal_block = sum(w*m for w, m in zip(weights, signal_ao))
                if not np.isfinite(signal_block).all():
                    raise AssertionError("Nonfinite Hartree HR signal")
                signal = max(signal, float(np.max(abs(signal_block))))
    return error, mesh_error, signal


def check_hr(directory):
    """Check serialized HR against independently assembled grid/path AO operators.

    In this 1x1x3 fixture the HR Fourier images are -1,0,+1. Comparing the complete
    native-baseline interpolant retains nonzero Hartree and EXX terms, rather
    than checking only eigenspectra or the exporter's own roundtrip residual.
    """
    matrices = matrix_trace(directory, 0)
    assembly = 0.0
    expected_by_iter, signal_by_iter = {}, {}
    for iteration in (0, 1, 2):
        expected_list, delta_list = [], []
        for k in range(3):
            h0 = matrices[0, "h0", 0, k]
            if iteration == 0:
                expected, delta = h0, np.zeros((10, 10), complex)
            else:
                delta = matrices[iteration-1, "delta_vh_entering", 0, k]
                expected = (h0 - matrices[0, "vxc_dft", 0, k]
                            + matrices[iteration, "exx", 0, k]
                            + matrices[iteration, "vc", 0, k] + delta)
                assembly = max(assembly, float(np.max(abs(
                    expected - matrices[iteration, "mixed_h", 0, k]))))
            expected_list.append(expected)
            delta_list.append(delta)
        expected_by_iter[iteration] = expected_list
        signal_by_iter[iteration] = delta_list
    error, mesh_error, signal = check_hr_operators(
        directory, expected_by_iter, signal_by_iter, matrices=matrices)
    if error > 2e-11 or mesh_error > 2e-11 or assembly > 2e-12 or signal < 1e-5:
        raise AssertionError(
            f"Hartree/EXX HR: error={error}, mesh={mesh_error}, assembly={assembly}, signal={signal}")
    return {"HR_grid_path_Ha": error, "HR_assembly_Ha": assembly,
            "HR_nonzero_Hartree_Ha": signal}


def numerical_rows(directory, filename, state=None):
    if filename.endswith(".csv"):
        with (directory / filename).open() as handle:
            data = list(csv.DictReader(handle))
        if state is not None:
            data = [r for r in data if int(r["state_index"]) == state]
        columns = ("e0_eV", "vstatic_eV", "sigma_x_eV", "re_sigma_c_effective_eV", "eqp_eV")
        expected_states = {state} if state is not None else {0, 1}
        expected_keys = {
            (s, s + 1, ch, 1, k, b)
            for s in expected_states
            for ch in ("grid", "band")
            for k in range(1, 4)
            for b in range(1, 11)
        }
        keyed = {}
        for r in data:
            for col in QP_NUMERIC_COLUMNS:
                if not np.isfinite(float(r[col])):
                    raise AssertionError(f"Nonfinite {col} in {filename}")
            if int(r["solver_info"]) != 0:
                raise AssertionError("QP root failure")
            key = (
                int(r["state_index"]), int(r["gw_update"]), r["channel"],
                int(r["spin"]), int(r["kpoint"]), int(r["band"]),
            )
            if key in keyed:
                raise AssertionError(f"Duplicate QP key in {filename}: {key}")
            keyed[key] = [float(r[c]) for c in columns]
        if set(keyed) != expected_keys:
            raise AssertionError(
                f"Incomplete or unexpected QP keys in {filename}: got {len(keyed)}, expected {len(expected_keys)}")
        result = np.array([keyed[k] for k in sorted(keyed)], dtype=float)
    else:
        lines = [line for line in (directory / filename).read_text().splitlines()
                 if line.strip() and not line.lstrip().startswith("#")]
        if not lines:
            raise AssertionError(f"Empty trajectory file {filename}")
        raw = np.atleast_2d(np.loadtxt(directory / filename))
        if raw.ndim != 2 or raw.shape[1] != 9 or not np.isfinite(raw).all():
            raise AssertionError(f"Malformed or nonfinite {filename}")
        if state is not None:
            raw = raw[raw[:, 0] == state]
        expected_states = {state} if state is not None else {0, 1, 2}
        expected_keys = {
            (s, ch, 0, k, b)
            for s in expected_states
            for ch in (0, 1)
            for k in range(3)
            for b in range(10)
        }
        keyed = {}
        for row in raw:
            int_cols = (0, 1, 2, 3, 7)
            if any(row[idx] != int(row[idx]) for idx in int_cols):
                raise AssertionError(f"Non-integer index column in {filename}")
            key = tuple(int(row[idx]) for idx in int_cols)
            if key in keyed:
                raise AssertionError(f"Duplicate eigenvalue key in {filename}: {key}")
            keyed[key] = row.tolist()
        if set(keyed) != expected_keys:
            raise AssertionError(
                f"Incomplete or unexpected keys in {filename}: got {len(keyed)}, expected {len(expected_keys)}")
        result = np.array([keyed[k] for k in sorted(keyed)], dtype=float)
    if not result.size or not np.isfinite(result).all():
        raise AssertionError("Missing or nonfinite trajectory")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=4)
    args = parser.parse_args()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=False)
    text, coefficients = prepare(work)
    serial = run(args.binary.resolve(), work, text, "serial", 1, 2)
    parallel = run(args.binary.resolve(), work, text, "parallel", args.ranks, 2)
    first = run(args.binary.resolve(), work, text, "first", args.ranks, 1)
    resumed = run(args.binary.resolve(), work, text, "resumed", args.ranks, 2,
                  str(first / "qsgw_checkpoint.bin"))
    error, signal = check_projection(serial, coefficients)
    errors = {"band_projection_Ha": error, "band_signal_Ha": signal,
              **check_feedback(serial), **check_hr(serial)}
    for name, directory, state in (("MPI", parallel, None), ("restart", resumed, 2)):
        for filename in ("qsgw_eigenvalues.dat", "qsgw_qp.csv"):
            # A resumed update enters state 1 and completes state 2.
            compare_state = 1 if filename.endswith(".csv") and state is not None else state
            a = numerical_rows(serial, filename, compare_state)
            b = numerical_rows(directory, filename, compare_state)
            delta = float(np.max(np.abs(a - b)))
            errors[f"{name}_{filename}_eV"] = delta
            if delta > 1e-7:
                raise AssertionError(errors)
    (work / "comparison.json").write_text(json.dumps(errors, indent=2) + "\n")
    print(json.dumps(errors, indent=2))


if __name__ == "__main__":
    main()
