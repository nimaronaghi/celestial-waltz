"""Fixed-N force risk for independent probes in a unit Plummer model.

The source angles are integrated analytically in probe-centred coordinates.
See docs/force-resolution.md for the derivation and scope of the loss.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss

SHELLS = ("inner", "middle", "outer")
COUNTS = (256, 1024, 4096, 16384, 65536)


def _nodes(order):
    if order < 8:
        raise ValueError("use at least eight Gauss nodes per interval")
    x, w = leggauss(order)
    return (1 + x) / 2, w / 2


def _geometry(radius, order):
    """Separation nodes and angular weights, including 3/2 from the density."""
    t, w = _nodes(order)
    r = np.asarray(radius, dtype=float).reshape(-1, 1)
    if not np.isfinite(r).all() or (r < 0).any():
        raise ValueError("radii must be finite and nonnegative")
    # Resolve the narrow kernel at s=0 and the source density peak near s=r.
    # The cubic map clusters nodes near zero. Split the finite gap to a
    # distant probe at r/2 and resolve both ends in hyperbolic coordinates.
    size = (len(r), order)
    parts = [np.broadcast_to(t**3, size)]
    weights = [np.broadcast_to(3 * t**2 * w, size)]
    mid = np.maximum(1, r / 2)
    a = np.arcsinh(1.)
    width = np.arcsinh(mid) - a
    parts.append(np.sinh(a + width * t))
    weights.append(w * width * np.cosh(a + width * t))
    span = np.arcsinh(np.maximum(r - mid, 0))
    parts.append(r - np.sinh(span * t))
    weights.append(w * span * np.cosh(span * t))
    start = np.arctan(np.maximum(1 - r, 0))
    offset = np.tan(start + (np.pi / 2 - start) * t)
    parts.append(r + offset)
    weights.append(w * (np.pi / 2 - start) * (1 + offset**2))
    s = np.hstack(parts)
    jac = 1.5 * np.hstack(weights)
    c, d = np.hypot(1, r - s), np.hypot(1, r + s)
    p, q = c * d, c + d
    i0 = 4 * (q**2 - p) / (3 * q * p**3)
    i1 = -16 * r * s * (q**2 + p) / (3 * q**3 * p**3)
    return s**2, jac * s**3 * i1, jac * s**4 * i0


def _moments(geometry, eps):
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("the second moment requires positive finite softening")
    s2, first, second = geometry
    inv3 = (s2 + eps * eps) ** -1.5
    mean = (first * inv3).sum(axis=1)
    return mean, (second * inv3**2).sum(axis=1)


def moments(radius, eps, order=64):
    """Signed radial mean and total second moment for one unit source.

    Fixed-order quadrature. Check order refinement at extreme radii or
    softenings, especially when subtracting nearly equal moments.
    """
    return _moments(_geometry(radius, order), eps)


@dataclass(frozen=True)
class Risk:
    """Conditional squared bias and single-source variance by shell and epsilon."""

    eps: np.ndarray
    weights: np.ndarray
    bias2: np.ndarray
    variance: np.ndarray

    def loss(self, n):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0:
            raise ValueError("source count must be a positive integer")
        return self.bias2 + self.variance / n

    def choices(self, n):
        """Grid minima and the least worst fractional excess over shell minima."""
        loss = self.loss(n)
        local = loss.argmin(axis=1)
        ratios = loss / loss.min(axis=1, keepdims=True)
        indices = dict(zip(SHELLS, local))
        indices["global"] = (self.weights @ loss).argmin()
        indices["balanced"] = ratios.max(axis=0).argmin()
        if any(i in (0, len(self.eps) - 1) for i in indices.values()):
            raise ValueError("minimum at grid boundary, expand the softening range")
        return indices


def integrate(eps, *, order=48, tail=0.2):
    """Integrate over probes with enclosed mass in [0,t], [t,1-t], [1-t,1]."""
    eps = np.asarray(eps, dtype=float)
    if eps.ndim != 1 or not eps.size or not np.all(np.diff(eps) > 0):
        raise ValueError("supply a nonempty increasing vector of softenings")
    if not 0 < tail < 0.5:
        raise ValueError("tail fraction must lie between 0 and 0.5")
    # The substitution y = F(r)^(1/3) removes a fractional power at the origin.
    edges = np.array([0, tail, 1 - tail, 1])
    widths = np.diff(edges)
    y_edges = np.cbrt(edges)
    t, w = _nodes(order)
    dy = np.diff(y_edges)[:, None]
    y = y_edges[:-1, None] + dy * t
    weight = 3 * y**2 * w * dy / widths[:, None]
    r = (y / np.sqrt(1 - y**2)).ravel()
    exact = -r / (1 + r**2) ** 1.5
    geometry = _geometry(r, order)
    bias2 = np.empty((3, len(eps)))
    variance = np.empty_like(bias2)
    for j, value in enumerate(eps):
        mean, second = _moments(geometry, value)
        bias2[:, j] = (weight * ((mean - exact)**2).reshape(3, -1)).sum(axis=1)
        variance[:, j] = (weight * (second - mean**2).reshape(3, -1)).sum(axis=1)
    if not np.isfinite(bias2 + variance).all() or (variance < 0).any():
        raise ArithmeticError("unresolved moments, check scale and quadrature order")
    return Risk(eps, widths, bias2, variance)


def grid(per_octave=64):
    """Log grid from 1/64 to 1 in units of the Plummer scale length."""
    if isinstance(per_octave, bool) or not isinstance(per_octave, int) or per_octave < 1:
        raise ValueError("steps per octave must be a positive integer")
    return np.exp2(np.arange(-6 * per_octave, 1) / per_octave)
