"""Regressions for how the deposited observations appear in print."""

import csv
from importlib.util import find_spec
from pathlib import Path
from statistics import median
import unittest
from unittest.mock import patch

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@unittest.skipUnless(find_spec("matplotlib"), "install the plot extra")
class TestStudyFigures(unittest.TestCase):
    def test_split_medians_follow_launch_order_even_with_rotating_modes(self):
        from celestial_waltz import study_figures

        source = EXAMPLES / "cuda"
        with (source / "timings.csv").open(encoding="utf-8", newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["n"] == "32768" and r["kernel_ms"]]
        with patch.object(study_figures, "export_figure") as save:
            study_figures.plot_cuda(source, Path("."))
        speed, _, repeat, _ = save.call_args.args[0].axes
        # The split falls INSIDE repeat 3. Only the FP64 kernel in that repeat is early.
        self.assertEqual(rows[12]["repeat"], rows[13]["repeat"])
        self.assertEqual(rows[12]["mode"], "float64")
        self.assertEqual(len(speed.containers), 4)
        for bars in speed.containers:
            self.assertEqual(len(bars.lines[0].get_ydata()), 5)
        for marker, mode in (("o", "float32"), ("s", "kahan"), ("^", "mixed"), ("D", "float64")):
            points = [line for line in speed.lines
                      if line.get_marker() == marker and len(line.get_xdata()) == 1]
            clusters = [line for line in repeat.lines if line.get_marker() == marker]
            self.assertEqual(len(points), 2)
            self.assertEqual(len(clusters), 2)
            for i, indices in enumerate((range(13), range(13, 36))):
                selected = [k for k in indices if rows[k]["mode"] == mode]
                expected = median(32768**2 / float(rows[k]["kernel_ms"]) / 1e6 for k in selected)
                self.assertAlmostEqual(points[i].get_ydata()[0], expected, places=10)
                self.assertEqual(list(clusters[i].get_xdata()), selected)
                self.assertEqual(points[i].get_markerfacecolor() == "white", i == 0)

    def test_stable_measurements_and_a_lone_outlier_do_not_split_the_series(self):
        from celestial_waltz.study_figures import _timing_split

        modes = ["a", "b", "c", "d"] * 5
        self.assertIsNone(_timing_split([1.] * 20, modes))
        self.assertIsNone(_timing_split([1.] * 19 + [2.], modes))
        self.assertIsNone(_timing_split([1., 1.5] * 10, modes))
        self.assertEqual(_timing_split([1.] * 10 + [2.] * 10, modes), 10)

    def test_marginal_misses_are_reported_without_false_precision(self):
        from celestial_waltz import study_figures

        with patch.object(study_figures, "export_figure") as save:
            study_figures.plot_study(EXAMPLES / "softening", Path("."))
        caption = save.call_args.kwargs["caption"]
        self.assertIn("4,096 resamples", caption)
        self.assertIn("less than 0.01 percentage points above", caption)
        self.assertIn("about 0.02 percentage points below", caption)
        self.assertNotIn("0.0035", caption)
