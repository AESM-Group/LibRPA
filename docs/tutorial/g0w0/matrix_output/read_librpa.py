"""Read k points and self-energy matrices for the LibRPA tutorial.

All binary files use the native byte order of the machine that ran LibRPA.
Matrix elements are in Hartree. Matrix file indices are zero-based.
"""

import warnings
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# Brillouin-zone sampling
# ----------------------------------------------------------------------------


def read_kfrac(path):
    """Read fractional SCF k points from ``bz_sampling_out``.

    The result has shape ``(n_k, 3)`` in the order of the k-grid matrix files.
    The first integer on line 2 gives the number of SCF k points. Columns
    3 to 5 of each k-point row give the fractional coordinates.
    """
    with open(path) as stream:
        next(stream)  # k-grid dimensions
        n_k = int(next(stream).split()[0])
        kfrac = np.loadtxt(stream, usecols=(2, 3, 4), max_rows=n_k, ndmin=2)
    if len(kfrac) != n_k:
        raise ValueError(f"{path}: expected {n_k} k points, found {len(kfrac)}")
    return kfrac


# ----------------------------------------------------------------------------
# k-space dense matrices
# ----------------------------------------------------------------------------


def read_dense(path):
    """Read a dense k-space matrix file.

    Use it for the files ``ExxK_*``, ``SigcKF_*`` (NAO basis) and ``Exx_k_mn_*``,
    ``Sigc_fk_mn_*`` (KS basis). Returns the matrix as an (N, N) complex array.
    """
    path = Path(path)
    with open(path, "rb") as stream:
        n, scalar_bytes = np.fromfile(stream, dtype=np.int32, count=2)
        n = int(n)
        if n <= 0 or scalar_bytes != 8:
            raise ValueError(f"{path}: not a dense LibRPA matrix file")
        data = np.fromfile(stream, dtype=np.complex128, count=n * n)
        if data.size != n * n or stream.read(1):
            raise ValueError(f"{path}: file size does not match the matrix dimension {n}")
    return data.reshape(n, n)


# ----------------------------------------------------------------------------
# Real-space block files
# ----------------------------------------------------------------------------

_MAGIC = b"LIBRPAIJ"
_ENDIAN_MARKER = 0x01020304
_KINDS = {0: "ExxR", 1: "SigcRF"}
# dtype code in the header -> NumPy dtype
_DTYPES = {0: np.float64, 1: np.complex128, 2: np.float32, 3: np.complex64}

_HEADER = np.dtype(
    [
        ("magic", "S8"),
        ("endian", "<u4"),
        ("version", "<i4"),
        ("kind", "<i4"),
        ("nprocs", "<i4"),
        ("myid", "<i4"),
        ("dtype", "<i4"),
        ("run_id", "<u8"),
        ("n_blocks", "<u8"),
    ]
).newbyteorder("=")
_INDEX = np.dtype(
    [("R", "=i4", 3), ("I", "=i4"), ("J", "=i4"), ("rows", "=i4"), ("cols", "=i4"),
     ("offset", "=u8")]
)


def read_rspace(path):
    """Read one real-space block file.

    Returns ``(header, blocks)``. ``header`` is a dict with ``kind`` ("ExxR" or
    "SigcRF"), ``nprocs``, ``myid``, ``run_id``, ``n_blocks`` and ``omega`` (the
    imaginary frequency in Hartree for SigcRF, ``None`` for ExxR). ``blocks`` maps
    ``(R, I, J)`` to a ``(rows, cols)`` array, where ``R`` is the tuple of integer
    lattice-vector components and ``I``, ``J`` are atom indices. The array is real
    or complex as stored in the file.
    """
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) < _HEADER.itemsize or raw[:8] != _MAGIC:
        raise ValueError(f"{path}: not a LibRPA real-space matrix file")
    h = np.frombuffer(raw, dtype=_HEADER, count=1)[0]
    if h["endian"] != _ENDIAN_MARKER:
        raise ValueError(f"{path}: written on a machine with a different byte order")
    if h["version"] != 1:
        raise ValueError(f"{path}: unsupported file version {h['version']}")
    kind = _KINDS[int(h["kind"])]
    pos = _HEADER.itemsize
    omega = None
    if kind == "SigcRF":
        omega = float(np.frombuffer(raw, dtype="=f8", count=1, offset=pos)[0])
        pos += 8
    n_blocks = int(h["n_blocks"])
    table = np.frombuffer(raw, dtype=_INDEX, count=n_blocks, offset=pos)
    dtype = np.dtype(_DTYPES[int(h["dtype"])])

    blocks = {}
    for rec in table:
        rows, cols, offset = int(rec["rows"]), int(rec["cols"]), int(rec["offset"])
        matrix = np.frombuffer(raw, dtype=dtype, count=rows * cols, offset=offset)
        key = (tuple(int(x) for x in rec["R"]), int(rec["I"]), int(rec["J"]))
        blocks[key] = matrix.reshape(rows, cols)
    header = {
        "kind": kind,
        "nprocs": int(h["nprocs"]),
        "myid": int(h["myid"]),
        "run_id": int(h["run_id"]),
        "n_blocks": n_blocks,
        "omega": omega,
    }
    return header, blocks


def read_rspace_set(directory, pattern):
    """Merge the per-rank files of one real-space output.

    ``pattern`` is a glob such as ``"ExxR_ispin_00_s_00_myid_*.bin"`` or
    ``"SigcRF_ispin_00_s_00_iomega_000_myid_*.bin"``: it selects one spin/spinor
    channel (and one frequency for SigcRF) but all MPI ranks. To read several
    frequencies or spins, call the function once for each.

    The rank 0 header gives the number of ranks and the run identifier.
    All ranks from 0 through ``nprocs - 1`` must have the same run identifier
    and frequency. The reader warns about files from higher ranks left over
    from a previous run and excludes their blocks from the result.

    Returns ``(header, blocks)``, where ``header`` is the header of rank 0 and
    ``blocks[(R, I, J)]`` is the NAO matrix for one ordered atom pair.
    ``R`` is a tuple of three lattice-vector components, and ``I`` and ``J``
    are zero-based atom indices. Each block belongs to a single rank, so
    duplicate keys across ranks indicate an inconsistent file set.
    Use ``len(blocks)`` for the total count across all ranks, since
    ``header["n_blocks"]`` counts only the blocks in the file of rank 0.
    """
    files = {}
    for path in sorted(Path(directory).glob(pattern)):
        header, blocks = read_rspace(path)
        if header["myid"] in files:
            raise ValueError(
                f"{pattern} matches more than one file of rank {header['myid']}: "
                "select one spin channel, and one frequency for SigcRF"
            )
        files[header["myid"]] = (path, header, blocks)
    if 0 not in files:
        raise FileNotFoundError(f"no file of rank 0 matches {pattern} in {directory}")
    ref = files[0][1]
    merged = {}
    for myid in range(ref["nprocs"]):
        if myid not in files:
            raise FileNotFoundError(f"file of rank {myid} is missing (run of {ref['nprocs']} ranks)")
        path, header, blocks = files[myid]
        if header["run_id"] != ref["run_id"] or header["omega"] != ref["omega"]:
            raise ValueError(f"{path}: belongs to another run; remove the old output files")
        duplicates = merged.keys() & blocks.keys()
        if duplicates:
            raise ValueError(f"{path}: blocks already read from another file: {sorted(duplicates)[:3]}")
        merged.update(blocks)
    skipped = sorted(set(files) - set(range(ref["nprocs"])))
    if skipped:
        warnings.warn(
            f"skipped files of ranks {skipped}: left over from an earlier run with more ranks"
        )
    return ref, merged


def assemble_nao(blocks, R, atom_sizes):
    """Return the full NAO matrix of lattice vector ``R`` from the atom-pair blocks.

    ``atom_sizes[I]`` is the number of NAOs on atom ``I``. Atom pairs that are not
    stored are left as zero.
    """
    offsets = np.concatenate(([0], np.cumsum(atom_sizes)))
    sample = next(iter(blocks.values()))
    full = np.zeros((offsets[-1], offsets[-1]), dtype=sample.dtype)
    for (R_blk, i, j), matrix in blocks.items():
        if R_blk == tuple(R):
            full[offsets[i]:offsets[i + 1], offsets[j]:offsets[j + 1]] = matrix
    return full


def nao_sizes(blocks):
    """Return the number of NAOs on each atom, from the shapes of the stored blocks."""
    sizes = {}
    for (_, i, j), matrix in blocks.items():
        sizes[i], sizes[j] = matrix.shape
    return [sizes[i] for i in range(len(sizes))]


# ----------------------------------------------------------------------------
# KS diagonal of Sigma_c, text format
# ----------------------------------------------------------------------------


def read_ks_diagonal(path):
    """Read ``self_energy_omega.dat``.

    Returns ``(freqs, sigc)``. ``freqs`` holds the imaginary frequencies in Hartree.
    ``sigc`` is a complex array with axes (spin, k point, band, frequency).
    """
    with open(path) as stream:
        n_freq, n_spin, n_kpt, n_band = map(int, stream.readline().split())
        freqs = np.array([float(stream.readline()) for _ in range(n_freq)])
        values = np.loadtxt(stream, ndmin=2)
    sigc = (values[:, 0] + 1j * values[:, 1]).reshape(n_spin, n_kpt, n_band, n_freq)
    return freqs, sigc
