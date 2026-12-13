"""Independent checks of the Plummer encounter and its recorded diagnostics."""

import csv
import hashlib
import io
import json
import math
import random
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
    from celestial_waltz import encounter


@unittest.skipIf(np is None, "NumPy is optional")
class TestEncounter(unittest.TestCase):
    def test_independent_unit_mass_clouds_and_velocity_scaling(self):
        count, seed = 13, 72
        rng_state = random.getstate()
        x, v, m = encounter.initial_state(count, seed)
        self.assertEqual(random.getstate(), rng_state)
        np.testing.assert_allclose(m, np.full(2 * count, 1 / count))
        for i, sign in enumerate((-1, 1)):
            group = slice(i * count, (i + 1) * count)
            np.testing.assert_allclose(x[group].mean(0), np.multiply(sign, encounter.OFFSET),
                                       atol=1e-14)
            np.testing.assert_allclose(v[group].mean(0), np.multiply(sign, encounter.BULK),
                                       atol=1e-14)
            # Pair differences remove all bulk offsets. The original sampler
            # assumes M = count so its internal speeds need rescaling.
            raw = nbody.generate_plummer_sphere(count, rng=random.Random(seed + i))
            pos = np.array([(p.x, p.y, p.z) for p in raw])
            vel = np.array([(p.vx, p.vy, p.vz) for p in raw])
            np.testing.assert_allclose(np.diff(x[group], axis=0), np.diff(pos, axis=0),
                                       rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(np.diff(v[group], axis=0), np.diff(vel, axis=0) / math.sqrt(count),
                                       rtol=1e-13, atol=1e-14)

    def test_potential_counts_distinct_coincident_pairs_once(self):
        x = np.array([[0., 0., 0.], [0., 0., 0.], [3., 0., 0.]])
        m = np.array([2., 3., 5.])
        # Softened pair radii are 4, 5 and 5. Self terms have no place in U.
        self.assertAlmostEqual(encounter.potential(x, m, "cpu", 4), -6 / 4 - 25 / 5)
        self.assertEqual(encounter.potential(x[:1], m[:1], "cpu", 4), 0)

    def test_cpu_evolution_and_diagnostics_match_direct_core(self):
        initial = encounter.initial_state(6, 17)
        x0, v0, m = (a.copy() for a in initial)
        eps, substeps, intervals = 0.17, 3, 5
        particles = [nbody.Particle(*row) for row in np.column_stack((x0, v0, m)).tolist()]
        core = nbody.BarnesHutSimulation(particles=particles, mode="direct", integrator="leapfrog",
                                         dt=1 / (encounter.SAMPLES_PER_UNIT * substeps), eps=eps)
        frames = list(encounter.evolve(initial, "cpu", intervals, substeps, eps))
        self.assertEqual(len(frames), intervals + 1)
        for k, (x, v) in enumerate(frames):
            if k:
                for _ in range(substeps):
                    core.step()
            p = core.particles
            np.testing.assert_allclose(x, [(q.x, q.y, q.z) for q in p], rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(v, [(q.vx, q.vy, q.vz) for q in p], rtol=1e-13, atol=1e-14)
            stats = encounter.diagnostics(x, v, m, "cpu", eps)
            self.assertAlmostEqual(stats["energy"], nbody.compute_total_energy(p, eps=eps), places=13)
            np.testing.assert_allclose(stats["momentum"], nbody.compute_total_momentum(p), atol=1e-14)
            np.testing.assert_allclose(stats["angular"], nbody.compute_total_angular_momentum(p),
                                       rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(stats["center"], np.zeros(3), atol=1e-14)
        for original, after in zip((x0, v0, m), initial):
            np.testing.assert_array_equal(after, original)

    def test_second_order_at_fixed_physical_time_for_softened_binary(self):
        # G = M = separation = 1. The corresponding softened circular
        # frequency satisfies omega^2 = (1 + eps^2)^(-3/2).
        eps = 0.4
        omega = (1 + eps**2)**(-0.75)
        m = np.array([0.75, 0.25])
        x = np.array([[-0.25, 0., 0.], [0.75, 0., 0.]])
        v = np.zeros_like(x)
        v[:, 1] = omega * x[:, 0]
        angle = 2 * omega
        exact = x[:, :1] * np.array([math.cos(angle), math.sin(angle), 0])
        errors = []
        for substeps in (1, 2, 4):
            states = encounter.evolve((x, v, m), "cpu", 2 * encounter.SAMPLES_PER_UNIT, substeps, eps)
            final, _ = list(states)[-1]
            errors.append(np.linalg.norm(final - exact))
        self.assertLess(errors[-1], 1e-4)
        for coarse, fine in zip(errors, errors[1:]):
            self.assertAlmostEqual(math.log2(coarse / fine), 2, delta=0.03)

    def test_cli_records_reproducible_matched_epochs_and_hashes(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            out = Path(root) / "encounter"
            args = ["--backend", "cpu", "--count", "5", "--seed", "13", "--intervals", "4",
                    "--substeps", "2", "--refine", "--output", str(out)]
            self.assertEqual(encounter.main(args), 0)
            meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
            initial = encounter.initial_state(5, 13)
            packed = np.column_stack(initial).astype("<f8").tobytes()
            self.assertEqual(meta["initial_sha256"], hashlib.sha256(packed).hexdigest())
            for key, value in dict(seeds=[13, 14], count_per_cloud=5, intervals=4, substeps=2,
                                   G=1, scale=1, mass_per_cloud=1, eps=encounter.EPS,
                                   backend="cpu", precision="float64", refined=True,
                                   integrator="kick-drift-kick", samples_per_unit=encounter.SAMPLES_PER_UNIT,
                                   dt=1 / (2 * encounter.SAMPLES_PER_UNIT)).items():
                self.assertEqual(meta[key], value, key)
            for name in ("positions.npy", "diagnostics.csv"):
                self.assertEqual(meta["data_sha256"][name], hashlib.sha256((out / name).read_bytes()).hexdigest())
            frames = np.load(out / "positions.npy", allow_pickle=False)
            self.assertEqual(frames.shape, (5, 10, 3))
            np.testing.assert_array_equal(frames[0], initial[0])
            with (out / "diagnostics.csv").open(encoding="utf-8", newline="") as f:
                rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
            self.assertEqual(len(rows), len(frames))
            self.assertEqual(meta["closest_sample"], np.argmin([r["separation"] for r in rows]))
            fine = list(encounter.evolve(initial, "cpu", 4, 4))
            for k, row in enumerate(rows):
                self.assertEqual(row["frame"], k)
                self.assertAlmostEqual(row["time"], k / encounter.SAMPLES_PER_UNIT)
                a, b = frames[k].reshape(2, 5, 3).mean(axis=1)
                self.assertAlmostEqual(row["separation"], np.linalg.norm(b - a))
                rms = np.linalg.norm(frames[k] - fine[k][0]) / math.sqrt(10)
                self.assertAlmostEqual(row["rms_position_difference"], rms, places=14)
                error = abs(row["energy"] / rows[0]["energy"] - 1)
                self.assertAlmostEqual(row["relative_energy_error"], error, places=14)
            self.assertGreater(rows[-1]["rms_position_difference"], 0)
            with self.assertRaises(ValueError):
                encounter.run(out, backend="cpu", count=5, seed=13, intervals=4, substeps=2)

    def test_invalid_configuration(self):
        for count, seed in ((1, 42), (2, -1)):
            with self.assertRaises(ValueError):
                encounter.initial_state(count, seed)
        initial = encounter.initial_state(2, 42)
        for backend, intervals, substeps, eps in (("cpu", 0, 1, 1), ("cpu", 1, 0, 1),
                                                  ("unknown", 1, 1, 1), ("cpu", 1, 1, 0)):
            with self.assertRaises(ValueError):
                next(encounter.evolve(initial, backend, intervals, substeps, eps))


@unittest.skipIf(np is None, "NumPy is optional")
class TestCudaEncounter(unittest.TestCase):
    def setUp(self):
        try:
            import cupy as cp
        except (ImportError, OSError) as error:
            self.skipTest(f"CuPy unavailable: {error}")
        try:
            if not cp.cuda.runtime.getDeviceCount():
                self.skipTest("no CUDA device")
        except cp.cuda.runtime.CUDARuntimeError as error:
            self.skipTest(f"CUDA runtime unavailable: {error}")

    def test_matched_2048_particle_trajectory(self):
        initial = encounter.initial_state(1024, 2718)
        cpu = encounter.evolve(initial, "cpu", 3, 4)
        gpu = encounter.evolve(initial, "cuda", 3, 4)
        for (x, v), (gx, gv) in zip(cpu, gpu, strict=True):
            np.testing.assert_allclose(gx, x, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(gv, v, rtol=1e-13, atol=1e-13)

    def test_potential_including_partial_block(self):
        rng = np.random.default_rng(27)
        x = rng.normal(size=(129, 3))
        x[-1] = x[0]
        m = rng.uniform(0.01, 0.02, len(x))
        cpu = encounter.potential(x, m, "cpu", 0.2)
        self.assertAlmostEqual(encounter.potential(x, m, "cuda", 0.2), cpu, delta=1e-13)
        packed = np.asfortranarray(x)
        self.assertAlmostEqual(encounter.potential(packed, m, "cuda", 0.2), cpu, delta=1e-13)


if __name__ == "__main__":
    unittest.main()
