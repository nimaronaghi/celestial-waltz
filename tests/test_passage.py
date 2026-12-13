"""Cross-check the movie, the extended run and the force-precision experiment."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import tempfile
import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from celestial_waltz import encounter, passage, trajectory_precision

ROOT = Path(__file__).resolve().parents[1]
FILM = ROOT / "examples" / "encounter"
DATA = FILM / "checks"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestEvidence(unittest.TestCase):
    def test_check_manifests(self):
        for name in ("passage", "sensitivity", "trajectory-precision"):
            info = read_json(DATA / (name + ".json"))
            for filename, expected in info["source_sha256"].items():
                folder = ROOT if filename == "nbody.py" else ROOT / "celestial_waltz"
                self.assertEqual(digest(folder / filename), expected, filename)
            for filename, expected in info.get("data_sha256", info.get("sha256")).items():
                self.assertEqual(digest(DATA / filename), expected, filename)
        movie = digest(FILM / "run.json")
        self.assertEqual(read_json(DATA / "passage.json")["input_sha256"], movie)
        precision = read_json(DATA / "trajectory-precision.json")
        self.assertEqual(precision["run_sha256"], movie)
        self.assertEqual(precision["positions_sha256"],
                         read_json(FILM / "run.json")["data_sha256"]["positions.npy"])

    def test_three_step_sizes_and_matching_epochs(self):
        coarse = read_csv(FILM / "diagnostics.csv")
        extended = read_csv(DATA / "passage.csv")
        comparison = read_csv(DATA / "convergence.csv")
        run = read_json(DATA / "passage.json")
        self.assertEqual(run["initial_sha256"], read_json(FILM / "run.json")["initial_sha256"])
        self.assertEqual(run["steps"], [1 / n for n in (48, 96, 192)])
        self.assertEqual(len(coarse), 289)
        self.assertEqual(len(comparison), 1801)
        self.assertEqual(len(extended), len(comparison))
        for i, (row, step) in enumerate(zip(extended, comparison, strict=True)):
            self.assertEqual(int(row["frame"]), i)
            self.assertEqual(step["frame"], row["frame"])
            self.assertEqual(float(step["time"]), i / 12)
            self.assertEqual(step["time"], row["time"])
            self.assertTrue(all(math.isfinite(float(x)) and float(x) >= 0
                                for x in (*row.values(), *step.values())))
        for original, follow, step in zip(coarse, extended, comparison):
            self.assertEqual(original["frame"], step["frame"])
            self.assertEqual(float(original["rms_position_difference"]), float(step["h_rms"]))
            for key in ("frame", "time", "separation", "fine_separation",
                        "relative_energy_error", "fine_relative_energy_error"):
                self.assertEqual(float(follow[key]), float(original[key]))
        for row in comparison[1:289]:
            ratio = float(row["h_rms"]) / float(row["half_rms"])
            self.assertAlmostEqual(math.log2(ratio), 2., delta=.005)

    def test_turnaround_and_late_center_dependence(self):
        rows = read_csv(DATA / "passage.csv")
        for prefix in ("", "fine_", "quarter_"):
            for key, lo, hi in (("separation", 76, 78), ("inner_separation", 64, 72)):
                largest = max(rows, key=lambda row: float(row[prefix + key]))
                self.assertTrue(lo < float(largest["time"]) < hi)
            early_return = rows[122 * 12]
            self.assertLess(float(early_return[prefix + "inner_separation"]), 1.)
            self.assertAlmostEqual(float(early_return[prefix + "separation"]), 8., delta=.05)
            late = [r for r in rows if float(r["time"]) >= 140]
            self.assertEqual(len(late), 121)
            self.assertLess(max(float(r[prefix + "inner_separation"]) for r in late), 1.)
            self.assertGreater(min(float(r[prefix + "separation"]) for r in late), 9.8)
        report = read_json(DATA / "checks.figure.json")
        for item in report["sources"]:
            self.assertEqual(digest(DATA / item["file"]), item["sha256"])
        self.assertEqual(digest(ROOT / "celestial_waltz" / "passage_figure.py"),
                         report["figure_metadata"]["renderer_sha256"])

    def test_four_accumulation_modes(self):
        data = read_csv(DATA / "trajectory-precision.csv")
        end = {}
        for mode in ("float32", "kahan", "mixed", "float64"):
            rows = [r for r in data if r["mode"] == mode]
            end[mode] = float(rows[-1]["rms_distance"])
            self.assertEqual([int(r["frame"]) for r in rows], list(range(289)))
            self.assertEqual(float(rows[0]["max_distance"]), 0.)
            for row in rows:
                self.assertTrue(0 <= float(row["rms_distance"]) <= float(row["max_distance"]))
                if mode == "float64":
                    self.assertEqual(float(row["max_distance"]), 0.)
        self.assertAlmostEqual(end["float32"] / end["kahan"], 6.36, delta=.005)
        dt_shift = float(read_csv(FILM / "diagnostics.csv")[-1]["rms_position_difference"])
        self.assertAlmostEqual(dt_shift / end["float32"], 101.6, delta=.05)

    def test_eight_matched_seeds_and_controls(self):
        data = read_csv(DATA / "sensitivity.csv")
        self.assertEqual(len(data), 24)
        changes, sizes = [], []
        for seed in range(2718, 2734, 2):
            samples = {(int(r["count_per_cloud"]), float(r["eps"])): r for r in data
                       if int(r["seed_a"]) == seed and int(r["seed_b"]) == seed + 1}
            self.assertEqual(set(samples), {(1024, .08), (1024, .12), (2048, .08)})
            original, other = samples[1024, .08], samples[1024, .12]
            changes.append(float(other["minimum_separation"]) - float(original["minimum_separation"]))
            sizes.append(float(original["final_r50_a"]) / float(original["isolated_r50_a"]) - 1)
        self.assertGreater(min(changes), 0)
        self.assertGreater(min(sizes), 0)
        self.assertAlmostEqual(median(changes), .015, delta=.00005)
        self.assertAlmostEqual(median(sizes), .589, delta=.0005)


@unittest.skipUnless(np is not None, "install the study extra for particle checks")
class TestStates(unittest.TestCase):
    def test_actual_stills_have_particle_states_and_matching_energy(self):
        info = read_json(FILM / "run.json")
        rows = read_csv(FILM / "diagnostics.csv")
        states = read_csv(DATA / "passage.csv")
        frames = [0, 138, 288, 924, 1464, 1800]
        self.assertEqual(read_json(DATA / "passage.json")["saved_frames"], frames)
        for index in frames:
            with np.load(DATA / f"frame-{index:03d}.npz", allow_pickle=False) as frame:
                x, v, m = (frame[key] for key in ("positions", "velocities", "masses"))
            self.assertEqual(x.shape, (16384, 3))
            self.assertEqual(v.shape, x.shape)
            np.testing.assert_array_equal(m, np.full(len(x), 1. / 8192))
            if not index:
                packed = np.column_stack((x, v, m)).astype("<f8")
                self.assertEqual(hashlib.sha256(packed.tobytes()).hexdigest(), info["initial_sha256"])
            stats = encounter.diagnostics(x, v, m, "cpu", info["eps"])
            if index < len(rows):
                for key in ("kinetic", "potential", "energy", "separation"):
                    self.assertAlmostEqual(stats[key], float(rows[index][key]), delta=1e-12)
            initial = float(rows[0]["energy"])
            self.assertAlmostEqual(abs(stats["energy"] / initial - 1),
                                   float(states[index]["relative_energy_error"]), delta=1e-11)
            self.assertAlmostEqual(stats["separation"], float(states[index]["separation"]), delta=1e-11)
            self.assertAlmostEqual(passage.separation(x, inner=True),
                                   float(states[index]["inner_separation"]), delta=1e-11)

    def test_clipping_rejects_a_remote_outlier(self):
        cloud = np.zeros((100, 3))
        cloud[-1, 0] = 1e5
        np.testing.assert_array_equal(passage.inner_center(cloud), np.zeros(3))
        x = np.concatenate((cloud, np.ones_like(cloud)))
        self.assertAlmostEqual(passage.separation(x, inner=True), math.sqrt(3))
        self.assertGreater(passage.separation(x), 900)

    def test_point_mass_extrapolation_from_the_last_movie_frame(self):
        # Deliberately replace each equal-mass cloud by a point at its mean.
        # The resulting Kepler ellipse tests a rough prediction in the text.
        with np.load(DATA / "frame-288.npz", allow_pickle=False) as frame:
            def relative(key):
                a, b = np.split(frame[key], 2)
                return b.mean(axis=0) - a.mean(axis=0)
            r, v = relative("positions"), relative("velocities")
        mu = 2.
        radius = np.linalg.norm(r)
        energy = np.dot(v, v) / 2 - mu / radius
        self.assertAlmostEqual(energy, -.1552136062)
        self.assertGreater(np.dot(r, v), 0)  # outward branch
        a = -mu / (2 * energy)
        e = math.sqrt(1 - np.linalg.norm(np.cross(r, v))**2 / (mu * a))
        anomaly = math.acos((1 - radius / a) / e)
        mean_anomaly = anomaly - e * math.sin(anomaly)
        motion = math.sqrt(mu / a**3)
        apocenter = 24 + (math.pi - mean_anomaly) / motion
        pericenter = 24 + (2 * math.pi - mean_anomaly) / motion
        self.assertAlmostEqual(apocenter, 48.4011, places=4)
        self.assertAlmostEqual(pericenter, 84.7290, places=4)
        self.assertAlmostEqual(a * (1 + e), 12.0774, places=4)
        self.assertAlmostEqual(a * (1 - e), .8081, places=4)
        samples = read_csv(DATA / "passage.csv")
        # At the predicted pericenter the original centroids are still far apart.
        self.assertGreater(float(samples[round(pericenter * 12)]["separation"]), 15.)

    def test_replay_integrator_matches_cpu(self):
        initial = encounter.initial_state(7, 37)
        def force(x, m):
            return encounter.acceleration(x, m, "cpu", encounter.EPS)
        expected = encounter.evolve(initial, "cpu", 5, 4)
        actual = trajectory_precision.integrate(initial, force, 1 / 48, 4, 5)
        for (positions, _), replayed in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(positions, replayed)

    def test_small_run_and_endpoint_guards(self):
        from celestial_waltz.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "sim", Path(tmp) / "check"
            self.assertEqual(main(["encounter", "--count", "6", "--intervals", "12",
                                   "--refine", "--output", str(source)]), 0)
            with self.assertRaises(ValueError):
                passage.follow(source, output, "cpu", until=0)
            with self.assertRaisesRegex(ValueError, "snapshot times"):
                passage.follow(source, output, "cpu", until=2, save_times=(3,))
            self.assertEqual(main(["passage", "--input", str(source), "--output", str(output),
                                   "--backend", "cpu", "--until", "2", "--save-times", "2"]), 0)
            self.assertEqual(len(read_csv(output / "passage.csv")), 25)
            self.assertEqual(len(read_csv(output / "convergence.csv")), 25)
            self.assertTrue((output / "frame-024.npz").is_file())
            (source / "checks").mkdir()
            (source / "checks" / "frame-000.npz").write_bytes((output / "frame-024.npz").read_bytes())
            with self.assertRaisesRegex(ValueError, "initial conditions"):
                passage.follow(source, Path(tmp) / "mismatch", "cpu", until=2)
            with self.assertRaises(ValueError):
                passage.follow(source, output, "cpu", until=2)
            with self.assertRaisesRegex(ValueError, "CUDA FP64"):
                trajectory_precision.run(source, Path(tmp) / "bad")
