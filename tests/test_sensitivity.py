"""Reproduce the resolution sweep and its isolated control on small CPU samples."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import nbody

try:
    import numpy as np
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    np = None

if np is not None:
    from celestial_waltz import encounter, sensitivity


@unittest.skipIf(np is None, "NumPy is optional")
class TestSensitivity(unittest.TestCase):
    def test_paired_settings_and_control(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)
            sensitivity.run(out, "cpu", base_count=5, pairs=2, intervals=3)
            info = json.loads((out / "sensitivity.json").read_text(encoding="utf-8"))
            table = out / "sensitivity.csv"
            self.assertEqual(info["data_sha256"][table.name],
                             hashlib.sha256(table.read_bytes()).hexdigest())
            with table.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 6)
            self.assertEqual(info["dt"], 1 / 48)
            self.assertEqual(info["seed_pairs"], [[2718, 2719], [2720, 2721]])
            for (a, b), group in zip(info["seed_pairs"], [rows[:3], rows[3:]]):
                self.assertEqual([(int(r["count_per_cloud"]), float(r["eps"])) for r in group],
                                 [(5, .08), (10, .08), (5, .12)])
                self.assertEqual({(int(r["seed_a"]), int(r["seed_b"])) for r in group}, {(a, b)})
                self.assertEqual([bool(r["isolated_r50_a"]) for r in group], [True, False, False])
                self.assertEqual(group[0]["initial_r50_a"], group[2]["initial_r50_a"])
            with self.assertRaisesRegex(ValueError, "empty"):
                sensitivity.run(out, "cpu")

    def test_encounter_and_isolation_against_direct_solver(self):
        count, seed, eps = 6, 22, .08
        row = sensitivity.sample(count, seed, eps, "cpu", 5, control=True)
        initial = np.column_stack(encounter.initial_state(count, seed))

        def radius(x):
            return np.median([np.linalg.norm(p - x.mean(axis=0)) for p in x])

        self.assertAlmostEqual(row["initial_r50_a"], radius(initial[:count, :3]), places=13)
        for size, name in [(count, "isolated_r50_a"), (2 * count, "final_r50_a")]:
            particles = [nbody.Particle(*p) for p in initial[:size].tolist()]
            solver = nbody.BarnesHutSimulation(particles=particles, mode="direct",
                                               integrator="leapfrog", dt=1 / 48, eps=eps)
            distances = []
            for step in range(6):
                if step:
                    for _ in range(4):
                        solver.step()
                x = np.array([(p.x, p.y, p.z) for p in solver.particles])
                if size > count:
                    distances.append(np.linalg.norm(x[:count].mean(0) - x[count:].mean(0)))
            self.assertAlmostEqual(row[name], radius(x[:count]), places=13)
        self.assertAlmostEqual(row["minimum_separation"], min(distances), places=13)
        self.assertEqual(row["time_of_minimum"], np.argmin(distances) / 12)
        self.assertAlmostEqual(row["final_separation"], distances[-1], places=13)
