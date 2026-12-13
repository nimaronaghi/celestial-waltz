"""Validate the release artwork and its connection to the numerical record."""

import hashlib
import json
from pathlib import Path
import re
import struct
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestPublishedFigures(unittest.TestCase):
    def test_print_geometry_caption_and_measurement_sources(self):
        files = [*ROOT.glob("examples/**/*.figure.json"), *ROOT.glob("images/*.figure.json")]
        self.assertEqual(len(files), 13)
        for path in files:
            with self.subTest(figure=path.stem):
                stem = path.name.removesuffix(".figure.json")
                meta = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(meta["layout_warnings"], [])
                self.assertEqual(meta["style_source_sha256"], sha(ROOT / "celestial_waltz/plotting.py"))
                self.assertEqual((meta["font"], meta["base_font_pt"], meta["axes_label_font_pt"]),
                                 ("STIXGeneral", 8, 9))
                self.assertEqual(meta["width_mm"], 183)
                self.assertEqual(meta["png_dpi"], 600)
                self.assertEqual(path.with_name(stem + ".caption.txt").read_text(encoding="utf-8").strip(),
                                 meta["caption"])
                for item in meta["sources"]:
                    source = path.parent / item["file"]
                    if stem in ("snapshots", "return") and not source.exists():
                        source = path.parent / "checks" / item["file"]
                    self.assertEqual(sha(source), item["sha256"])
                details = meta["figure_metadata"]
                if stem in ("benchmark", "validation"):
                    renderer = "benchmark.py" if stem == "benchmark" else "celestial_waltz/validation.py"
                    self.assertEqual(details["renderer_source_sha256"], sha(ROOT / renderer))
                elif path.parent.name == "images":
                    for file, expected in details["source_sha256"].items():
                        self.assertEqual(sha(ROOT / file), expected)
                else:
                    module = {"snapshots": "plate", "return": "plate", "checks": "passage_figure",
                              "sensitivity": "sensitivity_figure",
                              "profile": "profile"}.get(stem, "study_figures")
                    self.assertEqual(details["renderer_sha256"], sha(ROOT / "celestial_waltz" / (module + ".py")))

                # The same physical canvas is used in all three formats.
                sizes = (meta["width_mm"], meta["height_mm"])
                with path.with_name(stem + ".png").open("rb") as stream:
                    width, height = struct.unpack(">II", stream.read(24)[16:24])
                for px, mm in zip((width, height), sizes):
                    self.assertAlmostEqual(px, mm / 25.4 * 600, delta=1)
                svg = ElementTree.parse(path.with_name(stem + ".svg")).getroot()
                pdf = path.with_name(stem + ".pdf").read_bytes()
                self.assertIn(b"/FontFile2", pdf)
                self.assertNotIn(b"/Subtype /Type3", pdf)
                box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)", pdf)
                self.assertIsNotNone(box)
                for name, pt, mm in zip(("width", "height"), box.groups(), sizes):
                    self.assertAlmostEqual(float(pt), mm / 25.4 * 72, delta=1e-4)
                    self.assertAlmostEqual(float(svg.attrib[name].removesuffix("pt")), float(pt), delta=1e-4)
