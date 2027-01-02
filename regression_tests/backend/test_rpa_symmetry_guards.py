import pathlib
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET

from backend.validate import Validate


ROOT = pathlib.Path(__file__).resolve().parents[1]
CASE = "rpa_abacus_BN_headwing_sym_shrink_v1_libri"
PER_Q_RE = re.compile(
    r"^\|\s*\(\s*([^,]+?),\s*([^,]+?),\s*([^)]+?)\):\s*\(([^,]+),([^)]+)\)\s*$"
)


class TestRpaSymmetryGuards(unittest.TestCase):
    def _validator(self, name):
        case = ET.parse(ROOT / "testsuite.xml").find(
            ".//testcase[@directory='{}']".format(CASE))
        entry = case.find("validate[@name='{}']".format(name))
        self.assertIsNotNone(entry, "Missing per-q RPA guard: " + name)
        return Validate(name, "librpa.out", entry.get("comparison"), None, None,
                        entry.get("regex"), None, None)

    def _per_q_entries(self, text):
        entries = []
        for line in text.splitlines():
            match = PER_Q_RE.match(line)
            if match:
                entries.append({
                    "qx": float(match.group(1)),
                    "qy": float(match.group(2)),
                    "qz": float(match.group(3)),
                    "re_str": match.group(4).strip(),
                    "im_str": match.group(5).strip(),
                    "line": line,
                })
        self.assertGreaterEqual(len(entries), 2, "Expected at least two per-q EcRPA entries")
        return entries

    def _compare(self, name, mutate=None):
        reference_dir = ROOT / "refs" / CASE / "librpa"
        reference = (reference_dir / "librpa.out").read_text()
        content = reference if mutate is None else mutate(reference)
        if mutate is not None:
            self.assertNotEqual(content, reference, "Mutation did not change reference output")
        with tempfile.TemporaryDirectory() as tmp:
            (pathlib.Path(tmp) / "librpa.out").write_text(content)
            return self._validator(name).evaluate(tmp, str(reference_dir))[0]

    def test_unmodified_reference_passes(self):
        for name in ("Per-q EcRPA real parts", "Per-q EcRPA imaginary parts"):
            self.assertTrue(self._compare(name))

    def test_nonzero_imaginary_part_fails_with_unchanged_total(self):
        def mutate(text):
            entries = self._per_q_entries(text)
            gamma = next(e for e in entries if e["qx"] == 0.0 and e["qy"] == 0.0 and e["qz"] == 0.0)
            return text.replace(gamma["im_str"], "0.31", 1)

        self.assertFalse(self._compare("Per-q EcRPA imaginary parts", mutate))

    def test_cancelling_q_errors_fail_with_unchanged_total(self):
        def mutate(text):
            entries = self._per_q_entries(text)
            first_re = entries[0]["re_str"]
            second_re = entries[1]["re_str"]
            delta = 0.01
            new_first = "{:.16g}".format(float(first_re) + delta)
            new_second = "{:.16g}".format(float(second_re) - delta)
            return text.replace(first_re, new_first, 1).replace(second_re, new_second, 1)

        self.assertFalse(self._compare("Per-q EcRPA real parts", mutate))

    def test_nonfinite_imaginary_part_fails(self):
        def mutate(text):
            entries = self._per_q_entries(text)
            gamma = next(e for e in entries if e["qx"] == 0.0 and e["qy"] == 0.0 and e["qz"] == 0.0)
            return text.replace(gamma["im_str"], "nan", 1)

        self.assertFalse(self._compare("Per-q EcRPA imaginary parts", mutate))

    def test_missing_q_contribution_fails(self):
        def mutate(text):
            entries = self._per_q_entries(text)
            gamma_line = next(
                e["line"] for e in entries if e["qx"] == 0.0 and e["qy"] == 0.0 and e["qz"] == 0.0
            )
            return "\n".join(line for line in text.splitlines() if line != gamma_line)

        self.assertFalse(self._compare("Per-q EcRPA real parts", mutate))


if __name__ == "__main__":
    unittest.main()
