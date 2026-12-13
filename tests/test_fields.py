"""Direct force checks. CUDA tests require a real device and never emulate it."""

import math
import unittest

from nbody import BarnesHutSimulation, Particle

try:
    import numpy as np
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    np = None

if np is not None:
    from celestial_waltz.fields import CudaField, TILE, cpu_field


@unittest.skipIf(np is None, "NumPy is optional")
class TestCpuField(unittest.TestCase):
    def test_pair_at_external_probe_and_at_source(self):
        # Vector (3, 4, 0) with eps^2=11 gives softened radius 6.
        sources = [[[5, 3, -2, 7]]]
        probes = [[[2, -1, -2], [5, 3, -2]]]
        field = cpu_field(sources, probes, [math.sqrt(11)])
        self.assertEqual(field.shape, (1, 1, 2, 3))
        self.assertEqual(field.dtype, np.float64)
        np.testing.assert_allclose(field[0, 0, 0], [21 / 216, 28 / 216, 0], rtol=1e-14)
        np.testing.assert_array_equal(field[0, 0, 1], [0, 0, 0])

    def test_source_probes_match_core_with_coincidences_and_unequal_masses(self):
        sources = np.array([
            [[0, 0, 0, 0.5], [0, 0, 0, 2], [1, 2, -3, 3]],
            [[0, 0, 0, 2], [2, 1, 4, 3], [-3, 4, -2, 5]],
        ])
        original = sources.copy()
        eps = [0.02, 0.5, 2.0]
        field = cpu_field(sources, sources[:, :, :3], eps)
        for batch, rows in enumerate(original):
            particles = [Particle(x, y, z, 0, 0, 0, mass=m) for x, y, z, m in rows.tolist()]
            for k, length in enumerate(eps):
                sim = BarnesHutSimulation(particles=particles, mode="direct", eps=length)
                np.testing.assert_allclose(field[batch, k], sim.accelerations(),
                                           rtol=1e-13, atol=1e-15)
        np.testing.assert_array_equal(sources, original)

    def test_cpu_partial_blocks_add_to_existing_sums(self):
        # Both the source count and target count exceed one full CPU block.
        sources = np.zeros((1, 1025, 4))
        sources[0, :, 3] = 1 / 1024
        sources[0, :1024, 0] = 3
        sources[0, -1] = [0, 3, 0, 2]
        probes = np.zeros((1, 65, 3))
        probes[0, -1, 0] = 3
        field = cpu_field(sources, probes, [4])[0, 0]
        np.testing.assert_allclose(field[:-1], np.tile([3, 6, 0], (64, 1)) / 125)
        np.testing.assert_allclose(field[-1], np.array([-6, 6, 0]) / 34**1.5)

    def test_invalid_inputs(self):
        src, target = np.ones((1, 2, 4)), np.zeros((1, 3, 3))
        for s, p in [(src[0], target), (src[:, :, :3], target), (src, target[0]),
                     (src, target[:, :, :2]), (src, target.repeat(2, axis=0)),
                     (src[:, :0], target), (src, target[:, :0]), (src[:0], target[:0]),
                     (src, target + np.inf), (src * np.nan, target)]:
            with self.assertRaises(ValueError):
                cpu_field(s, p, [1])
        for length in ([], [[1]], [1, 0], [-1], [np.nan], [np.inf], [1e-200], [1e200]):
            with self.subTest(eps=length), self.assertRaises(ValueError):
                cpu_field(src, target, length)
        for mass in (0, -1, np.inf, np.nan):
            src[0, 1, 3] = mass
            with self.subTest(mass=mass), self.assertRaises(ValueError):
                cpu_field(src, target, [1])


@unittest.skipIf(np is None, "NumPy is optional")
class TestCudaField(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cupy as cp
        except (ImportError, OSError) as error:
            raise unittest.SkipTest(f"CuPy unavailable: {error}") from error
        try:
            if not cp.cuda.runtime.getDeviceCount():
                raise unittest.SkipTest("no CUDA device")
        except cp.cuda.runtime.CUDARuntimeError as error:
            raise unittest.SkipTest(f"CUDA runtime unavailable: {error}") from error

    def test_partial_source_and_probe_tiles_in_multiple_batches(self):
        rng = np.random.default_rng(1234)
        n = 2 * TILE + 3
        sources = rng.normal(size=(2, n, 4))
        sources[:, :, 3] = rng.uniform(0.2, 1, size=(2, n)) / n
        probes = rng.normal(size=(2, TILE + 1, 3))
        probes[:, 0] = sources[:, 0, :3]
        eps = [0.02, 0.17, 1]
        expected = cpu_field(sources, probes, eps)
        for mode, dtype, rtol, atol in [
            ("float32", np.float32, 3e-5, 5e-7),
            ("kahan", np.float32, 3e-5, 5e-7),
            ("mixed", np.float64, 3e-5, 5e-7),
            ("float64", np.float64, 2e-13, 2e-14),
        ]:
            with self.subTest(precision=mode):
                solver = CudaField(sources, probes, eps, precision=mode)
                actual = solver.evaluate()
                self.assertEqual(actual.dtype, dtype)
                self.assertEqual(actual.shape, (2, 3, TILE + 1, 3))
                np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
                # Every lane with a valid target must overwrite the resident output.
                solver.output.fill(np.nan)
                np.testing.assert_array_equal(solver.evaluate(), actual)

    def test_kahan_recovers_a_series_of_sub_ulp_terms(self):
        # Each addition of 2^-26 to 1 rounds away in a plain single sum.
        sources = [[[1, 0, 0, 1]] + [[1, 0, 0, 2**-26]] * 128]
        args = (sources, [[[0, 0, 0]]], [2**-14])
        plain = CudaField(*args, "float32").evaluate()[0, 0, 0, 0]
        compensated = CudaField(*args, "kahan").evaluate()[0, 0, 0, 0]
        self.assertEqual(plain, 1)
        self.assertEqual(compensated, 1 + 2**-19)

    def test_mixed_accumulator_resolves_small_term_between_opposing_forces(self):
        # In FP32, 1 + 2^-30 rounds to 1. The mixed accumulator should
        # retain this contribution before the final subtraction.
        sources = [[[1, 0, 0, 1], [1, 0, 0, 2**-30], [-1, 0, 0, 1]]]
        field = CudaField(sources, [[[0, 0, 0]]], [2**-14], precision="mixed").evaluate()
        expected = 2**-30 / (1 + 2**-28)**1.5
        np.testing.assert_allclose(field[0, 0, 0], [expected, 0, 0], rtol=1e-6, atol=0)

    def test_cuda_rejects_unknown_precision_and_underflow(self):
        for mode, eps in [("float16", 1), ("mixed", 1e-30), ("float32", 1e-30)]:
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                CudaField([[[0, 0, 0, 1]]], [[[1, 0, 0]]], [eps], precision=mode)


if __name__ == "__main__":
    unittest.main()
