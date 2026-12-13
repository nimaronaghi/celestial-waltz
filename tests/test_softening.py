"""Independent identities and quadrature checks for the Plummer field study."""

import math
import unittest

try:
    import numpy as np
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    np = None

if np is not None:
    from celestial_waltz.softening import Risk, grid, integrate, moments


@unittest.skipIf(np is None, "NumPy is optional")
class TestMoments(unittest.TestCase):
    def test_central_field_and_linear_response(self):
        # At eps=1 and r=0, E|g|^2 = 3/2 B(5/2,3). Differentiating
        # the vector force at the centre and averaging over isotropic
        # directions gives dg_r/dr = -3/2 B(3/2,7/2).
        h = 1e-5
        mean, second = moments([0, h], 1)
        self.assertEqual(mean[0], 0)
        self.assertAlmostEqual(second[0], 8 / 105, places=13)
        self.assertAlmostEqual(mean[1] / h, -15 * math.pi / 256, delta=2e-10)

    def test_independent_angular_and_radial_quadrature(self):
        # Integrate directly over source radius s = tan(u) measured from
        # the model centre, and uniform direction cosine z. Production
        # code instead removes the angles about the probe analytically.
        z, w = np.polynomial.legendre.leggauss(64)
        u = math.pi / 4 * (1 + z[:, None])
        s = np.tan(u)
        dm = 3 * np.sin(u)**2 * np.cos(u) * (math.pi / 4) * w[:, None]
        weights = dm * w / 2
        self.assertAlmostEqual(weights.sum(), 1.0, places=13)
        for r, eps in [(0.6, 0.4), (1, 0.8), (2, 1.5)]:
            with self.subTest(r=r, eps=eps):
                d2 = r**2 + s**2 - 2 * r * s * z
                radial = (s * z - r) / (d2 + eps**2)**1.5
                norm2 = d2 / (d2 + eps**2)**3
                mean, second = moments([r], eps)
                self.assertAlmostEqual(mean[0], (weights * radial).sum(), delta=1e-12)
                self.assertAlmostEqual(second[0], (weights * norm2).sum(), delta=1e-12)

    def test_nonphysical_parameters(self):
        for r, eps in [(-1, 1), (np.nan, 1), (np.inf, 1), (1, 0), (1, -0.1),
                       (1, np.inf), (1, np.nan)]:
            with self.subTest(r=r, eps=eps), self.assertRaises(ValueError):
                moments([r], eps)
        with self.assertRaises(ValueError):
            moments([1], 1, order=7)


@unittest.skipIf(np is None, "NumPy is optional")
class TestRisk(unittest.TestCase):
    def test_global_bias_at_large_softening(self):
        # As eps grows the estimated field vanishes. The remaining loss
        # is the Plummer average of r^2/(1+r^2)^3, exactly 8/105.
        risk = integrate([1e6])
        self.assertAlmostEqual((risk.weights @ risk.bias2)[0], 8 / 105, places=12)

    def test_partition_does_not_change_mass_weighted_moments(self):
        eps = [1 / 64, 0.05, 0.1, 0.4, 1]
        a, b = integrate(eps, tail=0.2), integrate(eps, tail=0.35)
        np.testing.assert_allclose(a.weights, [0.2, 0.6, 0.2])
        np.testing.assert_allclose(b.weights, [0.35, 0.3, 0.35])
        for x, y in [(a.bias2, b.bias2), (a.variance, b.variance)]:
            np.testing.assert_allclose(a.weights @ x, b.weights @ y, rtol=1e-8, atol=0)

    def test_quadrature_refinement_including_smallest_softening(self):
        eps = grid(per_octave=4)
        self.assertEqual(len(eps), 25)
        np.testing.assert_allclose(eps[::4], [1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1])
        a, b = integrate(eps), integrate(eps, order=96)
        np.testing.assert_allclose(a.bias2, b.bias2, rtol=1e-5, atol=0)
        np.testing.assert_allclose(a.variance, b.variance, rtol=1e-5, atol=0)
        for n in (256, 1024, 65536):
            self.assertEqual(a.choices(n), b.choices(n))

    def test_finite_sample_scaling_and_distinct_optima(self):
        # Deliberately distinguish the mass-weighted optimum (index 1)
        # from the minimax ratio (index 2) and outer optimum (index 3).
        target = np.array([[30, 1, 3, 6, 30], [30, 10, 11, 12, 30], [30, 8, 4, 2, 30]])
        bias2 = np.full_like(target, 0.5, dtype=float)
        risk = Risk(np.arange(1, 6), np.array([0.2, 0.6, 0.2]), bias2, 8 * (target - bias2))
        np.testing.assert_allclose(risk.loss(8), target)
        np.testing.assert_allclose(risk.loss(16) - bias2, (target - bias2) / 2)
        self.assertEqual(risk.choices(8), {"inner": 1, "middle": 1, "outer": 3,
                                           "global": 1, "balanced": 2})
        for n in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                risk.loss(n)

    def test_invalid_grids_and_inadequate_search_interval(self):
        for density in (0, -1, True, 1.5):
            with self.subTest(per_octave=density), self.assertRaises(ValueError):
                grid(density)
        for eps in ([], [[1]], [1, 1], [0.5, 0.1], [0, 1], [1, np.inf]):
            with self.subTest(eps=eps), self.assertRaises(ValueError):
                integrate(eps)
        for tail in (0, 0.5, 0.9, np.nan):
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                integrate([1], tail=tail)
        with self.assertRaisesRegex(ValueError, "boundary"):
            integrate([0.5, 1]).choices(1024)


if __name__ == "__main__":
    unittest.main()
