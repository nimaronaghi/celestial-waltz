"""Pairing and publication checks for the encounter sensitivity plot."""

import csv
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "examples" / "encounter" / "checks"


@unittest.skipUnless(find_spec("numpy") and find_spec("matplotlib"), "install the plot extra")
class TestSensitivityFigure(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        self.table = self.output / "sensitivity.csv"
        self.report = self.output / "sensitivity.json"
        for path in (self.table, self.report):
            shutil.copyfile(SOURCE / path.name, path)

    def test_render_with_input_directory_keeps_sources_and_reproduces_statistics(self):
        from celestial_waltz import sensitivity_figure as figure

        before = {p: p.read_bytes() for p in (self.table, self.report)}
        figure.main(["--input", str(self.output), "--output", str(self.output)])
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        report = json.loads((self.output / "sensitivity.figure.json").read_text(encoding="utf-8"))
        self.assertEqual(report["layout_warnings"], [])
        self.assertEqual(report["width_mm"], 183)
        self.assertEqual(report["png_dpi"], 600)
        self.assertEqual({s["file"] for s in report["sources"]}, {p.name for p in before})
        metadata = report["figure_metadata"]
        self.assertAlmostEqual(metadata["median_separation_change"], .0149941, places=7)
        self.assertAlmostEqual(metadata["median_radius_change_percent"], 58.87245, places=5)
        self.assertEqual(metadata["renderer_sha256"], hashlib.sha256(Path(figure.__file__).read_bytes()).hexdigest())

    def test_pair_by_both_seeds_and_reject_corruption(self):
        from celestial_waltz.sensitivity_figure import _measurements

        def rewrite(rows):
            with self.table.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            info = json.loads(self.report.read_text(encoding="utf-8"))
            info["data_sha256"][self.table.name] = hashlib.sha256(self.table.read_bytes()).hexdigest()
            self.report.write_text(json.dumps(info), encoding="utf-8")

        expected = _measurements(self.report, self.table)
        with self.table.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))[::-1]
        rewrite(rows)
        self.assertEqual(_measurements(self.report, self.table), expected)
        rows[0]["seed_b"] = "12345"
        rewrite(rows)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            _measurements(self.report, self.table)
        self.table.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            _measurements(self.report, self.table)
