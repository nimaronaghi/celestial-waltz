"""Projection geometry, group membership and raw coordinates of the gallery."""

import csv
from dataclasses import replace
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import generate_images as gallery


@unittest.skipUnless(find_spec("matplotlib"), "install the plot extra")
class TestIllustrations(unittest.TestCase):
    def test_seeded_pair_keeps_both_groups_and_equal_scales(self):
        from matplotlib.figure import Figure

        pair = next(case for case in gallery.GALLERY if case.initial == "two_galaxies")
        case = replace(pair, count_per_group=8, steps=3)
        points = gallery.simulate(case)
        self.assertEqual(points, gallery.simulate(case))
        self.assertEqual(len(points), 16)
        export = gallery.export_figure

        def check_axes(fig: Figure, *args, **kwargs):
            fig.canvas.draw()
            ax, detail = fig.axes
            self.assertEqual([len(s.get_offsets()) for s in ax.collections], [8, 8])
            origin, right, up = ax.transData.transform([(0, 0), (1, 0), (0, 1)])
            self.assertAlmostEqual(right[0] - origin[0], up[1] - origin[1])
            left, right = ax.get_xlim()
            bottom, top = ax.get_ylim()
            self.assertTrue(all(left < x < right and bottom < y < top for x, y, _ in points))
            x0, x1 = detail.get_xlim()
            y0, y1 = detail.get_ylim()
            self.assertAlmostEqual(x1 - x0, y1 - y0)
            count = sum(x0 <= x <= x1 and y0 <= y <= y1 for x, y, _ in points)
            self.assertEqual(count, kwargs["metadata"]["crop_particles"])
            self.assertGreaterEqual(count, len(points) // 2)
            return export(fig, *args, **kwargs)

        with tempfile.TemporaryDirectory() as root, patch.object(gallery, "export_figure", check_axes):
            out = Path(root)
            paths = gallery.render(case, points, out)
            report = json.loads(paths["figure.json"].read_text(encoding="utf-8"))
            self.assertEqual(report["width_mm"], 183)
            self.assertEqual(report["height_mm"], 94)
            self.assertEqual(report["figure_metadata"]["particles"], 16)
            self.assertEqual(report["figure_metadata"]["time"], .03)
            source, = report["sources"]
            table = out / source["file"]
            self.assertEqual(hashlib.sha256(table.read_bytes()).hexdigest(), source["sha256"])
            with table.open(encoding="utf-8", newline="") as f:
                saved = [tuple(float(row[key]) for key in "xyz") for row in csv.DictReader(f)]
            self.assertEqual(saved, points)

    def test_invalid_positions_fail_before_export(self):
        case = replace(gallery.GALLERY[0], count_per_group=2)
        with tempfile.TemporaryDirectory() as root:
            for points in [[(1, 2, 3)], [(1, 2), (2, 3)], [(1, 2, 3), (2, 3, float("nan"))]]:
                with self.assertRaises(ValueError):
                    gallery.render(case, points, Path(root))
            self.assertFalse(list(Path(root).iterdir()))
