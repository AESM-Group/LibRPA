#!/usr/bin/env python3
"""Compare native GW outputs across independent MPI, OpenMP and MKL runs.

Use one CPU executable and the bundled finite fixtures. No reference files,
tolerances or checkpoints from the regression suite are changed. The serial
reference is computed locally, so this does not certify different CPUs or builds.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile

import numpy as np

from verify_qsgw_restart import stage_input


CASES = {
    "si": "g0w0_aims_Si_libri",
    "water": "g0w0_aims_mole_H2O_libri",
    "qsgw-si": "qsgw_aims_Si_k333_headonly_libri",
    "qsgw-water": "qsgw_band_aims_mole_H2O_libri",
    "li": "g0w0_aims_Li_atom_libri",
    "h2": "g0w0_aims_mole_H2_libri",
    "he": "g0w0_aims_bccHe_sym_libri",
    "sym": "g0w0_aims_Si_sym_libri",
    "mgo": "g0w0_aims_MgO_sym_libri",
    "lih": "g0w0_aims_LiH_k333_sym_shrink_libri",
    "bn": "g0w0_band_abacus_BN_headwing_libri",
    "qsgw-hart": "qsgw_abacus_H2_hartree",
    "qsgw-wh": "qsgw_abacus_mole_H2O_libri",
    "qsgw-wa": "qsgw_aims_mole_H2O_libri",
    "band": "g0w0_band_aims_Si_libri",
    "nacl": "g0w0_band_aims_NaCl_read_sigc_mat_rf_libri",
    "bnsoc": "g0w0_band_abacus_BN_soc_libri",
    "bns": "g0w0_band_abacus_BN_headwing_nsingular_libri",
    "bnk": "g0w0_band_abacus_BN_headwing_sym_kpara_shrink_v1_libri",
    "bnn": "g0w0_band_abacus_BN_headwing_sym_kpara_shrink_v1_native_libri",
    "bnr": "g0w0_band_abacus_BN_shrink_v1_libri",
    "bny": "g0w0_band_abacus_BN_sym_shrink_libri",
    "mn": "g0w0_band_abacus_MnO2_nspin2_native_headwing_libri",
    "mnw": "g0w0_band_abacus_MnO2_nspin2_shrink_wing_libri",
    "mnk": "g0w0_band_abacus_MnO2_nspin2_sym_kpara_v1_libri",
    "gaas": "g0w0_band_aims_GaAs_soc_wing_libri",
    "liz": "g0w0_band_aims_LiH_ZB_sym_libri",
    "al": "g0w0_band_abacus_AlAs_headwing_shrink_soc_libri",
    "four": "g0w0_scipy_fourstate_soc_full_native_headwing",
    "gamma53": "g0w0_scipy_fourstate_soc_full_native_headwing_gamma53",
    "fouri": "g0w0_scipy_fourstate_soc_ibz_native_headwing",
}
DEFAULT_CASES = ("si", "water", "qsgw-si", "qsgw-water")
# The dataset determines whether the driver has a path. The directory
# name and the deprecated g0w0_band task alone do not identify it.
BAND_CASES = frozenset({"lih", "band", "nacl", "bnsoc", "bnk", "bnn", "bny",
                        "mn", "mnw", "gaas", "liz", "al", "qsgw-water"})
BAND_TABLES = ("GW", "EXX", "KS")


def layout(text):
    try:
        ranks, omp, mkl = map(int, text.split("x"))
        if min(ranks, omp, mkl) < 1:
            raise ValueError
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected RANKSxOMPxMKL, e.g. 4x2x1") from error
    return ranks, omp, mkl


def digest(path):
    state = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1048576), b""):
            state.update(block)
    return state.hexdigest()


def outputs(directory, qsgw, include_ao=False, *, expect_band):
    def band_files(folder, pattern):
        files = sorted(folder.glob(pattern))
        if expect_band and not files:
            raise RuntimeError(f"missing band output {pattern} in {folder}")
        return files

    data = directory / "librpa.d"
    if qsgw:
        names = ("qsgw_eigenvalues.dat", "qsgw_qp.csv", "qsgw_matrices.dat",
                 "qsgw_iterations.dat", "qsgw_checkpoint.bin")
        paths = [data / name for name in names]
        if (data / "qsgw_mixing.dat").is_file():
            paths.append(data / "qsgw_mixing.dat")
    else:
        paths = [directory / "energy_qp"]
        prefixes = ["Exx_k_mn_", "Sigc_fk_mn_"]
        if include_ao:
            prefixes.extend(["ExxK_", "SigcKF_"])
        for prefix in prefixes:
            matrices = sorted(data.glob(f"{prefix}kgrid*.bin"))
            if not matrices:
                raise RuntimeError(f"missing {prefix} matrix output in {data}")
            matrices.extend(band_files(data, f"{prefix}band_*.bin"))
            for path in matrices:
                n, precision = np.fromfile(path, dtype=np.int32, count=2)
                values = np.fromfile(path, dtype=np.complex128, offset=8)
                if (precision != 8 or n < 1 or path.stat().st_size != 8 + 16 * int(n)**2
                        or not np.isfinite(values).all()):
                    raise RuntimeError(f"invalid double precision matrix in {path}")
            paths.extend(matrices)
    tables = BAND_TABLES + ("QSGW",) if qsgw else BAND_TABLES
    for table in tables:
        paths.extend(band_files(data if qsgw else directory, f"{table}_band_spin_*.dat"))
    for path in paths:
        if not path.stat().st_size:
            raise RuntimeError(f"empty output {path}")
    return {path.name: digest(path) for path in paths}


def update_hashes(directory, first, last, hartree_resume=None, *, expect_band):
    """Hash common rows including phases, occupations and every printed QP field."""
    data = directory / "librpa.d"
    result = {}
    if expect_band:
        for step in range(first, last + 1):
            for table in BAND_TABLES + ("QSGW",):
                files = sorted(data.glob(f"{table}_band_spin_*_{step}.dat"))
                if not files:
                    raise RuntimeError(f"missing {table} band output for update {step} in {data}")
                result.update({path.name: digest(path) for path in files})
    for name in ("qsgw_qp.csv", "qsgw_eigenvalues.dat", "qsgw_iterations.dat", "qsgw_matrices.dat"):
        state = hashlib.sha256()
        steps = set()
        boundary = Counter()
        with (data / name).open("rb") as stream:
            for row in stream:
                if not row.strip() or row.startswith((b"#", b"state_index")):
                    continue
                index = (row.split(b",", 2)[1] if name.endswith(".csv")
                         else row.split(maxsplit=1)[0])
                step = int(index)
                if first <= step <= last:
                    state.update(row)
                    steps.add(step)
                    if hartree_resume and name == "qsgw_matrices.dat":
                        boundary[row] += 1
        if hartree_resume and name == "qsgw_matrices.dat":
            # The change in Hartree potential entering step two is computed
            # at its start. Its label is step one. A split run writes these
            # rows in the second file, after the saved state is echoed.
            incoming = 0
            with (hartree_resume / "librpa.d" / name).open("rb") as stream:
                for row in stream:
                    parts = row.split()
                    if not parts or parts[0] != str(last).encode():
                        continue
                    if parts[2] == b"delta_vh_entering":
                        state.update(row)
                        incoming += 1
                    elif boundary[row]:
                        boundary[row] -= 1
                    else:
                        raise RuntimeError(f"changed restored matrix row in {hartree_resume}")
            if not incoming:
                raise RuntimeError(f"missing Hartree boundary in {hartree_resume}")
        if steps != set(range(first, last + 1)):
            raise RuntimeError(f"missing iterations in {data / name}")
        result[name] = state.hexdigest()
    return result


def launch(args, fixture, home, name, arrangement, controls):
    ranks, omp, mkl = arrangement
    directory = home / name
    stage_input(fixture / "librpa" / "librpa.in", home / "dataset", directory,
                dict(controls, output_dir="librpa.d"))
    env = dict(os.environ, OMP_DYNAMIC="FALSE", OMP_NUM_THREADS=str(omp),
               MKL_NUM_THREADS=str(mkl))
    env.pop("MKL_DOMAIN_NUM_THREADS", None)
    with (directory / "run.log").open("w") as log:
        subprocess.run([args.mpiexec, "-n", str(ranks), str(args.binary)],
                       env=env, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=args.timeout)
    return directory


def verify(args, case):
    fixture = Path(__file__).resolve().parents[1] / "testcases" / CASES[case]
    home = args.work_dir / case
    home.mkdir()
    with tarfile.open(fixture / "dataset.tar.gz") as archive:
        archive.extractall(home, filter="data")
    qsgw = case.startswith("qsgw-")
    expect_band = case in BAND_CASES
    if qsgw:
        modes = [{"qsgw_write_iteration_matrices": "true"}]
        if args.cross_restart:
            modes[0].update(qsgw_min_iter="3", qsgw_max_iter="3")
            if case == "qsgw-water":
                modes[0].update(qsgw_mixing_beta="0.3", qsgw_unoccupied_keep="1",
                                qsgw_cut_shift_ha="0.05")
    else:
        modes = [{"output_gw_sigc_ks_mat_kf": "true", "output_exx_ks_mat_k": "true",
                  "output_energy_qp": "true"}]
        if args.include_ao:
            modes[0].update(output_exx_mat_k="true", output_gw_sigc_mat_kf="true")
        if case == "si" or args.both_k_modes:
            modes[0]["use_kpara_scf_eigvec"] = "true"
            modes.append(dict(modes[0], use_kpara_scf_eigvec="false"))
        if case == "nacl":
            for controls in modes:
                controls["restart_from_dir"] = str(fixture / "librpa" / "librpa.d_restart") + "/"

    results = {}
    reference = None
    failed = False
    for mode, controls in enumerate(modes):
        for index, (ranks, omp, mkl) in enumerate(args.layouts):
            for repeat in range(args.repeats):
                name = f"mode{mode}-{ranks}x{omp}x{mkl}-{repeat}"
                directory = launch(args, fixture, home, name, args.layouts[index], controls)
                observed = outputs(directory, qsgw, args.include_ao, expect_band=expect_band)
                if args.cross_restart and qsgw:
                    # Split after update one. Rotate the resume layout so every
                    # layout is tested as both checkpoint producer and consumer.
                    source = launch(args, fixture, home, name + "-initial", args.layouts[index],
                                    dict(controls, qsgw_min_iter="1", qsgw_max_iter="1"))
                    checkpoint = source / "librpa.d" / "qsgw_checkpoint.bin"
                    resume_layout = args.layouts[(index + 1) % len(args.layouts)]
                    resume = launch(args, fixture, home, name + "-resumed", resume_layout,
                                    dict(controls, qsgw_restart_file=str(checkpoint)))
                    observed["initial-checkpoint"] = digest(checkpoint)
                    resumed_data = resume / "librpa.d"
                    if ((resumed_data / "energy_qp_1").exists()
                            or not (resumed_data / "energy_qp_2").is_file()):
                        raise RuntimeError(f"expected resumed QP output to start at update 2 in {resume}")
                    updated = digest(resumed_data / "qsgw_checkpoint.bin")
                    if updated != observed["qsgw_checkpoint.bin"]:
                        raise RuntimeError(f"final checkpoint mismatch in {resume}")
                    for split, low, high in ((source, 1, 1), (resume, 2, 3)):
                        hartree = resume if case == "qsgw-hart" and split == source else None
                        match = update_hashes(split, low, high, hartree, expect_band=expect_band)
                        if match != update_hashes(directory, low, high, expect_band=expect_band):
                            raise RuntimeError(f"common QSGW rows differ in {split}")
                        observed.update({f"{low}-{high}/{k}": v for k, v in match.items()})
                if reference is None:
                    reference = observed
                different = sorted(k for k in reference.keys() | observed.keys()
                                   if reference.get(k) != observed.get(k))
                results[name] = {"sha256": observed, "different": different, "controls": controls}
                failed |= bool(different)
                print(f"{case} {name}  {len(different)} differing files, "
                      f"{len(observed)} compared", flush=True)
                (home / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--mpiexec", default="mpirun")
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--case", choices=CASES, action="append")
    cases.add_argument("--all-cases", action="store_true", help="run all bundled GW fixtures")
    parser.add_argument("--both-k-modes", action="store_true",
                        help="compare distributed and replicated wavefunctions on all selected G0W0 fixtures")
    parser.add_argument("--include-ao", action="store_true",
                        help="also check the native G0W0 AO-basis binary matrices")
    parser.add_argument("--cross-restart", action="store_true",
                        help="also split QSGW after one of three updates and resume on the next layout")
    parser.add_argument("--layout", type=layout, action="append",
                        help="additional RANKSxOMPxMKL layout, e.g. 4x2x1")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout < 1:
        parser.error("repeats and timeout must be positive")
    args.binary = args.binary.resolve(strict=True)
    args.work_dir = args.work_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=False)
    layouts = args.layout or [(4, 1, 1), (2, 2, 1), (1, 1, 4)]
    args.layouts = list(dict.fromkeys([(1, 1, 1), *layouts]))
    selected = list(dict.fromkeys(CASES if args.all_cases else args.case or DEFAULT_CASES))
    if args.cross_restart and (len(args.layouts) < 2 or not any(k.startswith("qsgw-") for k in selected)):
        parser.error("--cross-restart needs multiple layouts and a QSGW case")
    settings = {"binary": str(args.binary), "sha256": digest(args.binary),
                "cases": selected, "layouts": args.layouts, "repeats": args.repeats,
                "both_k_modes": args.both_k_modes, "include_ao": args.include_ao,
                "cross_restart": args.cross_restart,
                "environment": {key: os.getenv(key) for key in
                                ("OMP_PLACES", "OMP_PROC_BIND", "MKL_DYNAMIC", "MKL_CBWR",
                                 "I_MPI_CBWR", "I_MPI_PIN", "I_MPI_FABRICS")}}
    (args.work_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    failed = False
    for case in selected:
        failed |= verify(args, case)
    if failed:
        raise SystemExit("native GW outputs differ, see per-case results.json")


if __name__ == "__main__":
    main()
