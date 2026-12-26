import csv
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional on minimal runners without numpy
    np = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "regression_tests"))
if np is not None:
    from verification import verify_hartree_band as vhb


EV = 27.211386245988
HARTREE_HEADER = (
    "state_index,phase,channel,spin,kpoint,kind,row,column,re_Ha,im_Ha,re_eV,im_eV,"
    "ao_max_Ha,ao_frobenius_Ha,ks_max_Ha,ks_frobenius_Ha,ks_max_diagonal_Ha,"
    "ao_max_eV,ao_frobenius_eV,ks_max_eV,ks_frobenius_eV,ks_max_diagonal_eV,"
    "electrons,density_delta_frobenius"
)
QP_HEADER = (
    "state_index,gw_update,channel,spin,kpoint,kx,ky,kz,band,occupation,"
    "e0_eV,vstatic_eV,sigma_x_eV,re_sigma_c_effective_eV,im_sigma_c_eV,eqp_eV,solver_info"
)


def _write_valid_fixture(directory: Path):
    coefficients = [np.eye(10, dtype=complex) for _ in vhb.PATH_K]
    state_phases = ((0, "entering"), (1, "updated"), (1, "entering"), (2, "updated"))

    # 1. qsgw_hartree.csv satisfying exact analytic cardinal interpolation on PATH_K.
    ao_blocks = {}
    hartree_lines = [HARTREE_HEADER]
    for idx, (state, phase) in enumerate(state_phases):
        scale = 1.0e-3 * (idx + 1)
        for k in range(3):
            mat = np.diag(scale * (1.0 + 0.1 * k + 0.05 * np.arange(10))).astype(complex)
            ao_blocks[state, phase, k] = mat
            hartree_lines.append(
                f"{state},{phase},grid,1,{k + 1},summary,0,0," + ",".join(["0.0"] * 16)
            )
            for i in range(10):
                for j in range(10):
                    z = mat[i, j]
                    hartree_lines.append(
                        f"{state},{phase},grid,1,{k + 1},ao,{i + 1},{j + 1},"
                        f"{z.real:.17e},{z.imag:.17e},{z.real * EV:.17e},{z.imag * EV:.17e},"
                        + ",".join(["1.0e-3"] * 12)
                    )
            for i in range(10):
                for j in range(10):
                    z = mat[i, j]
                    hartree_lines.append(
                        f"{state},{phase},grid,1,{k + 1},ks,{i + 1},{j + 1},"
                        f"{z.real:.17e},{z.imag:.17e},{z.real * EV:.17e},{z.imag * EV:.17e},"
                        + ",".join(["1.0e-3"] * 12)
                    )
        for k, q in enumerate(vhb.PATH_K):
            interp = sum(
                (1.0 + 2.0 * np.cos(2.0 * np.pi * (q - mesh / 3.0))) / 3.0
                * ao_blocks[state, phase, mesh]
                for mesh in range(3)
            )
            diag = np.diag(coefficients[k].conj().T @ interp @ coefficients[k])
            hartree_lines.append(
                f"{state},{phase},band,1,{k + 1},summary,0,0," + ",".join(["0.0"] * 16)
            )
            for i in range(10):
                z = diag[i]
                hartree_lines.append(
                    f"{state},{phase},band,1,{k + 1},ks_diagonal,{i + 1},{i + 1},"
                    f"{z.real:.17e},{z.imag:.17e},{z.real * EV:.17e},{z.imag * EV:.17e},"
                    + ",".join(["1.0e-3"] * 12)
                )
    (directory / "qsgw_hartree.csv").write_text("\n".join(hartree_lines) + "\n")

    # 2. qsgw_matrices.dat, qsgw_eigenvalues.dat, and qsgw_qp.csv satisfying check_feedback.
    matrix_lines = [
        "# iter channel component spin kpoint frequency_index frequency_Ha row column real_value imag_value"
    ]
    eig_lines = ["# iter channel spin kpoint kx ky kz band energy_eV"]
    qp_lines = [QP_HEADER]

    def add_block(state, channel, component, k, mat):
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                z = mat[r, c]
                matrix_lines.append(
                    f"{state} {channel} {component} 0 {k} -1 0.0 {r} {c} "
                    f"{z.real:.17e} {z.imag:.17e}"
                )

    for channel in (0, 1):
        h0_by_k = [np.diag(-0.5 + 0.2 * np.arange(10) + 0.01 * k).astype(complex) for k in range(3)]
        vxc_by_k = [np.diag(-0.15 * np.ones(10)).astype(complex) for k in range(3)]
        delta_by_state_k = {
            s: [np.diag((2.0e-4 * (s + 1) + 1.0e-5 * k) * np.ones(10)).astype(complex) for k in range(3)]
            for s in (0, 1)
        }
        mixed_by_state_k = {0: h0_by_k}
        for k in range(3):
            add_block(0, channel, "h0", k, h0_by_k[k])
            add_block(0, channel, "vxc_dft", k, vxc_by_k[k])
            add_block(0, channel, "wfc_spinor0", k, np.eye(10, dtype=complex))
            occ = np.zeros((1, 10), dtype=complex)
            occ[0, 0] = 2.0 / 3.0
            add_block(0, channel, "occupation", k, occ)
            for b, val in enumerate(np.linalg.eigvalsh(h0_by_k[k]) * EV):
                eig_lines.append(f"0 {channel} 0 {k} 0.0 0.0 {k / 3.0:.6f} {b} {val:.17e}")
        for state in (0, 1):
            for k in range(3):
                add_block(state, channel, "delta_vh_entering", k, delta_by_state_k[state][k])
        for iteration in (1, 2):
            mixed_by_state_k[iteration] = []
            for k in range(3):
                exx = np.diag(-0.18 * np.ones(10)).astype(complex)
                vc = np.diag(-0.02 * iteration * np.ones(10)).astype(complex)
                raw = h0_by_k[k] - vxc_by_k[k] + exx + vc + delta_by_state_k[iteration - 1][k]
                mixed_by_state_k[iteration].append(raw)
                add_block(iteration, channel, "exx", k, exx)
                add_block(iteration, channel, "vc", k, vc)
                add_block(iteration, channel, "raw_h", k, raw)
                add_block(iteration, channel, "mixed_h", k, raw)
                add_block(iteration, channel, "rotation_u", k, np.eye(10, dtype=complex))
                add_block(iteration, channel, "wfc_spinor0", k, np.eye(10, dtype=complex))
                occ = np.zeros((1, 10), dtype=complex)
                occ[0, 0] = 2.0 / 3.0
                add_block(iteration, channel, "occupation", k, occ)
                for b, val in enumerate(np.linalg.eigvalsh(raw) * EV):
                    eig_lines.append(
                        f"{iteration} {channel} 0 {k} 0.0 0.0 {k / 3.0:.6f} {b} {val:.17e}"
                    )
        ch_name = "grid" if channel == 0 else "band"
        for state in (0, 1):
            for k in range(3):
                h = h0_by_k[k] if state == 0 else mixed_by_state_k[state][k]
                vstat_diag = np.diag(h - h0_by_k[k] + vxc_by_k[k] - delta_by_state_k[state][k]).real * EV
                eigs_ev = np.linalg.eigvalsh(h) * EV
                for b in range(10):
                    occ_val = 2.0 if b == 0 else 0.0
                    e0 = eigs_ev[b]
                    vs = vstat_diag[b]
                    sx = -0.18 * EV
                    sc = -0.02 * (state + 1) * EV
                    eqp = e0 - vs + sx + sc
                    qp_lines.append(
                        f"{state},{state + 1},{ch_name},1,{k + 1},0.0,0.0,0.0,{b + 1},{occ_val:.17e},"
                        f"{e0:.17e},{vs:.17e},{sx:.17e},{sc:.17e},0.0,{eqp:.17e},0"
                    )

    (directory / "qsgw_matrices.dat").write_text("\n".join(matrix_lines) + "\n")
    (directory / "qsgw_eigenvalues.dat").write_text("\n".join(eig_lines) + "\n")
    (directory / "qsgw_qp.csv").write_text("\n".join(qp_lines) + "\n")
    return coefficients


@unittest.skipIf(np is None, "numpy is required for verify_hartree_band parser checks")
class VerifyHartreeBandParserTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.coefficients = _write_valid_fixture(self.dir)

    def tearDown(self):
        self.tmp.cleanup()

    def test_valid_fixture_passes_all_parsers(self):
        err, sig = vhb.check_projection(self.dir, self.coefficients)
        self.assertLess(err, 1e-14)
        self.assertGreater(sig, 1e-4)
        feedback = vhb.check_feedback(self.dir)
        self.assertLess(feedback["band_assembly_Ha"], 1e-14)
        self.assertLess(feedback["band_QP_subtraction_Ha"], 1e-14)
        self.assertEqual(vhb.numerical_rows(self.dir, "qsgw_qp.csv").shape, (120, 5))
        self.assertEqual(vhb.numerical_rows(self.dir, "qsgw_qp.csv", state=1).shape, (60, 5))
        self.assertEqual(vhb.numerical_rows(self.dir, "qsgw_eigenvalues.dat").shape, (180, 9))
        self.assertEqual(vhb.numerical_rows(self.dir, "qsgw_eigenvalues.dat", state=2).shape, (60, 9))

    def test_nan_after_finite_hartree_rows_is_rejected(self):
        path = self.dir / "qsgw_hartree.csv"
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        # Corrupt the final band diagonal row so Python max(finite, nan) would hide it.
        for row in reversed(rows):
            if row["channel"] == "band" and row["kind"] == "ks_diagonal":
                row["re_Ha"] = "nan"
                break
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaises(AssertionError):
            vhb.check_projection(self.dir, self.coefficients)

    def test_duplicate_or_missing_hartree_indices_are_rejected(self):
        path = self.dir / "qsgw_hartree.csv"
        original = path.read_text().splitlines()
        # Duplicate one AO row while keeping all others intact.
        ao_line = next(line for line in original[1:] if ",grid,1,1,ao,1,1," in line)
        path.write_text("\n".join([*original, ao_line]) + "\n")
        with self.assertRaises(AssertionError):
            vhb.hartree(self.dir)
        # Drop one band diagonal entry.
        filtered = [line for line in original if ",band,1,3,ks_diagonal,10,10," not in line]
        path.write_text("\n".join(filtered) + "\n")
        with self.assertRaises(AssertionError):
            vhb.hartree(self.dir)
        # Drop one entire (state, phase, k) block.
        missing_k = [line for line in original if not line.startswith("2,updated,band,1,3,")]
        path.write_text("\n".join(missing_k) + "\n")
        with self.assertRaises(AssertionError):
            vhb.check_projection(self.dir, self.coefficients)

    def test_duplicate_or_incomplete_matrix_trace_is_rejected(self):
        path = self.dir / "qsgw_matrices.dat"
        lines = path.read_text().splitlines()
        sample = next(line for line in lines if line.startswith("1 1 raw_h 0 0 -1 "))
        path.write_text("\n".join([*lines, sample]) + "\n")
        with self.assertRaises(AssertionError):
            vhb.matrix_trace(self.dir, 1)
        path.write_text("\n".join(line for line in lines if line != sample) + "\n")
        with self.assertRaises(AssertionError):
            vhb.matrix_trace(self.dir, 1)

    def test_corrupted_qp_and_eigenvalue_keys_are_rejected(self):
        qp_path = self.dir / "qsgw_qp.csv"
        qp_lines = qp_path.read_text().splitlines()
        # Replace the last row with a duplicate of the previous row (preserving row count = 120).
        qp_path.write_text("\n".join([*qp_lines[:-1], qp_lines[-2]]) + "\n")
        with self.assertRaises(AssertionError):
            vhb.check_feedback(self.dir)
        with self.assertRaises(AssertionError):
            vhb.numerical_rows(self.dir, "qsgw_qp.csv")
        # Inject NaN into vstatic_eV on the last band row (preserving finite rows earlier).
        rows = list(csv.DictReader("\n".join(qp_lines).splitlines()))
        rows[-1]["vstatic_eV"] = "nan"
        with qp_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaises(AssertionError):
            vhb.check_feedback(self.dir)

        # Restore valid QP CSV and corrupt qsgw_eigenvalues.dat band index completeness.
        qp_path.write_text("\n".join(qp_lines) + "\n")
        eig_path = self.dir / "qsgw_eigenvalues.dat"
        eig_lines = eig_path.read_text().splitlines()
        eig_path.write_text("\n".join(eig_lines[:-1]) + "\n")
        with self.assertRaises(AssertionError):
            vhb.check_feedback(self.dir)
        with self.assertRaises(AssertionError):
            vhb.numerical_rows(self.dir, "qsgw_eigenvalues.dat", state=2)


if __name__ == "__main__":
    unittest.main()
