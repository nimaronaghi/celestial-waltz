"""Recalculate reported precision costs and Plummer errors without a GPU."""

from collections import Counter
import csv
from math import sqrt
from pathlib import Path
from statistics import median
import unittest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def rows(name):
    with (EXAMPLES / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class TestReportedScales(unittest.TestCase):
    def test_precision_costs_and_timing_transition(self):
        times = rows("cuda/timings.csv")
        errors = rows("cuda/accuracy.csv")
        for n, measurements, ratios in [(4096, slice(None), (14.0, 1.38, 44.0)),
                                        (16384, slice(None), (36.1, 1.45, 56.1)),
                                        (32768, slice(13), (54.9, 1.70, 65.7)),
                                        (32768, slice(13, None), (54.9, 1.62, 69.1))]:
            error = {r["mode"]: float(r["relative_l2"]) for r in errors if int(r["n"]) == n}
            block = [r for r in times if int(r["n"]) == n][measurements]
            elapsed = {mode: median(float(r["kernel_ms"]) for r in block if r["mode"] == mode)
                       for mode in error}
            self.assertEqual((round(error["float32"] / error["kahan"], 1),
                              round(elapsed["kahan"] / elapsed["float32"], 2),
                              round(elapsed["float64"] / elapsed["float32"], 1)), ratios)

        # The FP64 launch came first in repeat 3 and was still in its early range.
        large = [r for r in times if r["n"] == "32768"]
        self.assertEqual(next(r["mode"] for r in large if r["repeat"] == "3"), "float64")
        for mode, split, limits in [("float32", 3, (2.36, 2.83, 4.46, 5.18)),
                                    ("kahan", 3, (3.79, 4.09, 7.12, 8.34)),
                                    ("mixed", 3, (51.77, 52.38, 104.78, 107.00)),
                                    ("float64", 4, (154.29, 157.12, 308.15, 316.19))]:
            values = [float(r["kernel_ms"]) for r in large if r["mode"] == mode]
            early, late = values[:split], values[split:]
            bounds = min(early), max(early), min(late), max(late)
            self.assertEqual(tuple(round(x, 2) for x in bounds), limits)

    def test_rms_error_as_fraction_of_exact_field(self):
        policies = {r["policy"]: r for r in rows("softening/policies.csv")
                    if r["n"] == "65536" and r["tail"] == "0.2"}
        for region, lower, percentages in [("outer", .8, [1.38, 1.28]),
                                           ("global", 0., [3.83, 3.92])]:
            # Integrate 3 y^2 |g|^2 between enclosed mass fractions lower and 1.
            y = lower**(1 / 3)
            field = (8 / 105 - 3 * (y**5 / 5 - 2 * y**7 / 7 + y**9 / 9)) / (1 - lower)
            losses = [float(policies[key][region + "_mse"]) for key in ("global", "budget5")]
            self.assertEqual([round(100 * sqrt(v / field), 2) for v in losses], percentages)

    def test_paired_interval_misses_by_size(self):
        changes = [r for r in rows("softening/comparison.csv") if r["policy"] != "global"]
        self.assertEqual(len(changes), 100)
        misses = Counter(int(r["n"]) for r in changes
                         if not float(r["low95"]) <= float(r["predicted_change"]) <= float(r["high95"]))
        self.assertEqual(misses, {1024: 7, 4096: 4, 16384: 1})
