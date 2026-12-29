"""Offline tests for the frozen sparse-tau fixture generator."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HELPER = Path(__file__).with_name("generate_sparse_tau_fixture.py")


@unittest.skipUnless(
    importlib.util.find_spec("numpy") is not None
    and importlib.util.find_spec("sparse_ir") is not None,
    "numpy and sparse-ir are required by the fixture helper",
)
class SparseTauFixtureTest(unittest.TestCase):
    def test_layout_and_exclusive_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sparse_ir_tau_beta8_wmax2.dat"
            command = [sys.executable, str(HELPER), str(output)]
            first = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            content = output.read_bytes()
            tokens = content.decode("ascii").split()
            self.assertEqual(tokens[0], "LIBRPA_SPARSE_TAU_TEST_V1")
            ntau, nfreq = map(int, tokens[6:8])
            self.assertEqual((ntau, nfreq), (17, 16))
            # version, provenance, parameters, dimensions, times, complex rows
            self.assertEqual(len(tokens), 1 + 2 + 3 + 2 + ntau + 2 * nfreq * ntau)

            # A repeated invocation must fail before truncating the fixture.
            second = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual(output.read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
