#!/usr/bin/env python3
"""Independent control of the bare chi0 export with full crystal symmetry and shrink.

Runs the bundled LiH k333 dataset (full 3x3x3 grid, use_shrink_abfs = t) twice with
output_chi0_rf = t: with use_symmetry_rpa = t (representative chi0(q) and Delta files)
and with all symmetry switches off. It checks

  chi0(q_target) = Delta X Delta^dagger,  X = chi0(q_rep), conj(chi0(q_rep)) if flag = 1,

against chi0(q_target) = sum_R exp(+2 pi i q.R) chi0(R) from the symmetry-off run.
That run keeps the input k-to-q mapping of bz_sampling_out: it computes chi0 directly
only at the q-points that are their own representative there (14 of 27 for LiH) and
fills their -q partners by conjugation. Only the directly computed targets are an
independent control; the script requires that they include rotated targets and at least
one time-reversal target. Both exports must have the full basis size of basis_out.
The original dataset and references are never modified. Requires NumPy.
"""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tarfile

import numpy as np

CASE = "g0w0_aims_LiH_k333_sym_shrink_libri"
# |chi0| is about 40 on this case; one and eight MPI ranks agree to about 3e-9.
CHI0_ABS_TOLERANCE = 1e-7


def read_square_matrix(matrix_path):
    """Read LIBRPA_CHI0_Q / LIBRPA_DELTA: magic, '<n> <target> <rep>', then mu nu re im."""
    with matrix_path.open() as matrix_file:
        matrix_file.readline()
        n_aux = int(matrix_file.readline().split()[0])
        square_matrix = np.zeros((n_aux, n_aux), dtype=complex)
        for matrix_line in matrix_file:
            mu, nu, real_part, imag_part = matrix_line.split()
            square_matrix[int(mu) - 1, int(nu) - 1] = complex(float(real_part), float(imag_part))
    return square_matrix


def read_rspace_export(rspace_dir, n_aux):
    """Return {R: dense chi0(R)} from the Chi0_Mu_I_Nu_J_iR_r_ifreq_0.mtx blocks."""
    name_pattern = re.compile(r"Chi0_Mu_(\d+)_Nu_(\d+)_iR_(\d+)_ifreq_0\.mtx")
    rspace_blocks = {}
    atom_sizes = {}
    for block_path in sorted(rspace_dir.glob("Chi0_Mu_*_ifreq_0.mtx")):
        atom_i, atom_j, _ = (int(x) for x in name_pattern.match(block_path.name).groups())
        with block_path.open() as block_file:
            block_file.readline()
            block_file.readline()
            lattice_text = block_file.readline().split("(")[1].split(")")[0]
            lattice_vector = tuple(int(x) for x in lattice_text.split())
            n_rows, n_cols, _ = (int(x) for x in block_file.readline().split())
            chi0_block = np.zeros((n_rows, n_cols), dtype=complex)
            for block_line in block_file:
                row, col, real_part, imag_part = block_line.split()
                chi0_block[int(row) - 1, int(col) - 1] = complex(float(real_part), float(imag_part))
        atom_sizes[atom_i] = n_rows
        atom_sizes[atom_j] = n_cols
        rspace_blocks[(atom_i, atom_j, lattice_vector)] = chi0_block
    atom_offsets = np.concatenate([[0], np.cumsum([atom_sizes[a] for a in sorted(atom_sizes)])])
    assert atom_offsets[-1] == n_aux, (atom_offsets[-1], n_aux)
    chi0_rspace = {}
    for (atom_i, atom_j, lattice_vector), chi0_block in rspace_blocks.items():
        chi0_r = chi0_rspace.setdefault(lattice_vector, np.zeros((n_aux, n_aux), dtype=complex))
        chi0_r[atom_offsets[atom_i]:atom_offsets[atom_i + 1],
               atom_offsets[atom_j]:atom_offsets[atom_j + 1]] = chi0_block
    return chi0_rspace


def chi0_q_from_rspace(chi0_rspace, q_frac):
    # Inverse of chi0(R) = (1/N_q) sum_q exp(-2 pi i q.R) chi0(q) on the BvK cell.
    chi0_q_direct = 0
    for lattice_vector, chi0_r in chi0_rspace.items():
        chi0_q_direct = chi0_q_direct + np.exp(2j * np.pi * np.dot(q_frac, lattice_vector)) * chi0_r
    return chi0_q_direct


def read_info_n_aux(info_path, magic):
    info_lines = info_path.read_text().splitlines()
    assert info_lines[0] == magic + " 1", info_lines[0]
    return int(info_lines[1].split()[1])


def read_basis_size(basis_path):
    """Total auxiliary basis size: third integer of the first line of basis_out."""
    return int(basis_path.read_text().split()[2])


def read_direct_qpoints(bz_sampling_path):
    """Fractional q-points that are their own representative in bz_sampling_out."""
    bz_lines = bz_sampling_path.read_text().splitlines()
    n_kpoints = int(bz_lines[1].split()[0])
    direct_qpoints = []
    for bz_line in bz_lines[2:2 + n_kpoints]:
        bz_fields = bz_line.split()
        # index, weight, fractional k (3), Cartesian k (3), IBZ label, representative index
        if int(bz_fields[9]) == int(bz_fields[0]):
            direct_qpoints.append(np.array([float(x) for x in bz_fields[2:5]]))
    return direct_qpoints


def is_direct_qpoint(q_frac, direct_qpoints):
    for direct_q in direct_qpoints:
        q_offset = q_frac - direct_q
        if np.abs(q_offset - np.round(q_offset)).max() < 1e-6:
            return True
    return False


def run_case(binary, work, name, symmetry, ranks):
    source = Path(__file__).resolve().parents[1] / "testcases" / CASE
    directory = work / name
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    with tarfile.open(source / "dataset.tar.gz") as dataset_archive:
        dataset_archive.extractall(directory)
    (directory / "librpa").mkdir()
    controls = (source / "librpa" / "librpa.in").read_text()
    controls = re.sub(r"(?m)^(use_symmetry_(?:exx|gw|rpa)) = t$", r"\1 = " + symmetry, controls)
    (directory / "librpa" / "librpa.in").write_text(controls + "output_chi0_rf = t\n")
    with (directory / "librpa" / "librpa.out").open("w") as output:
        subprocess.run(["mpirun", "-np", str(ranks), str(binary)], cwd=directory / "librpa",
                       stdout=output, check=True)
    return directory / "librpa" / "librpa.d" / "chi0_lowest"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=4)
    args = parser.parse_args()
    binary = args.binary.resolve()
    work = args.work_dir.resolve()

    symmetry_dir = run_case(binary, work, "symmetry_on", "t", args.ranks)
    direct_dir = run_case(binary, work, "symmetry_off", "f", args.ranks)

    # Both export paths write the full (unshrunk) auxiliary basis of the input, not the
    # compressed basis used by the GW calculation.
    dataset_dir = direct_dir.parents[2] / "dataset"
    n_aux_full = read_basis_size(dataset_dir / "basis_out")
    n_aux_shrink = read_basis_size(dataset_dir / "basis_out_shrink")
    assert n_aux_shrink < n_aux_full, (n_aux_shrink, n_aux_full)
    n_aux = read_info_n_aux(symmetry_dir / "chi0_q.info", "LIBRPA_CHI0_Q_GRID")
    assert n_aux == n_aux_full, (n_aux, n_aux_full)
    assert read_info_n_aux(direct_dir / "chi0_rf.info", "LIBRPA_CHI0_RF") == n_aux_full
    chi0_rspace = read_rspace_export(direct_dir, n_aux)
    direct_qpoints = read_direct_qpoints(dataset_dir / "bz_sampling_out")

    manifest_lines = (symmetry_dir / "rpa_symmetry_chi0.dat").read_text().splitlines()
    assert manifest_lines[0] == "LIBRPA_SYMMETRY_ALL 1", manifest_lines[0]
    manifest_rows = [line.split() for line in manifest_lines[3:] if line.strip()]
    assert len(manifest_rows) == int(manifest_lines[1].split()[1])
    n_reduced = sum(int(row[0]) != int(row[1]) for row in manifest_rows)
    n_time_reversal = sum(int(row[3]) == 1 for row in manifest_rows)
    assert n_reduced > 0 and n_time_reversal > 0, (n_reduced, n_time_reversal)

    representatives = {}
    worst_residual = 0.0
    worst_independent_residual = 0.0
    n_independent_rotated = 0
    n_independent_time_reversal = 0
    for row in manifest_rows:
        target_id, representative_id, conjugate_flag = int(row[0]), int(row[1]), int(row[3])
        q_target_frac = np.array([float(x) for x in row[4:7]])
        if representative_id not in representatives:
            representatives[representative_id] = read_square_matrix(
                symmetry_dir / f"chi0_q_{representative_id}.dat")
        chi0_rep = representatives[representative_id]
        delta = read_square_matrix(symmetry_dir / row[10])
        chi0_rep_effective = np.conj(chi0_rep) if conjugate_flag else chi0_rep
        chi0_restored = delta @ chi0_rep_effective @ delta.conj().T
        residual = np.abs(chi0_restored - chi0_q_from_rspace(chi0_rspace, q_target_frac)).max()
        worst_residual = max(worst_residual, residual)
        assert residual < CHI0_ABS_TOLERANCE, (target_id, representative_id, conjugate_flag, residual)
        # Targets computed directly by the symmetry-off run are the independent control.
        if target_id != representative_id and is_direct_qpoint(q_target_frac, direct_qpoints):
            worst_independent_residual = max(worst_independent_residual, residual)
            n_independent_rotated += 1
            n_independent_time_reversal += conjugate_flag
    assert n_independent_rotated > 0 and n_independent_time_reversal > 0, (
        n_independent_rotated, n_independent_time_reversal)
    print(f"chi0 symmetry export: n_aux {n_aux} (full basis_out; shrunk {n_aux_shrink}), "
          f"{len(manifest_rows)} targets ({n_reduced} rotated, {n_time_reversal} time-reversal); "
          f"symmetry-off run computes {len(direct_qpoints)} q directly")
    print(f"  independent targets: {n_independent_rotated} rotated, "
          f"{n_independent_time_reversal} time-reversal, "
          f"max |Delta X Delta^H - chi0(q)| = {worst_independent_residual:.3e}")
    print(f"  all targets (conjugate-filled partners included): "
          f"max {worst_residual:.3e} (tol {CHI0_ABS_TOLERANCE:.0e})")
    check_reused_export_directory(binary, symmetry_dir, args.ranks)


def check_reused_export_directory(binary, symmetry_dir, ranks):
    """A rerun with symmetry off into the used chi0_lowest must stop and keep the old files."""
    run_dir = symmetry_dir.parents[1]
    files_before = sorted(path.name for path in symmetry_dir.iterdir())
    controls_path = run_dir / "librpa.in"
    controls = controls_path.read_text()
    controls_path.write_text(re.sub(r"(?m)^(use_symmetry_(?:exx|gw|rpa)) = t$", r"\1 = f", controls))
    rerun = subprocess.run(["mpirun", "-np", str(ranks), str(binary)], cwd=run_dir,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    controls_path.write_text(controls)
    assert rerun.returncode != 0, "rerun into a used chi0 export directory did not stop"
    assert "already exists and is not an empty directory" in rerun.stdout, rerun.stdout[-2000:]
    assert sorted(path.name for path in symmetry_dir.iterdir()) == files_before
    assert not (symmetry_dir / "chi0_rf.info").exists()
    print("  reused export directory: rerun stopped, earlier export unchanged")


if __name__ == "__main__":
    main()
