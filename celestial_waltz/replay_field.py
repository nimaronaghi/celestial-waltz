"""One persistent, fixed-mass CUDA self-gravity workspace per replay mode."""

import numpy as np

from .fields import PRECISIONS, TILE, _inputs, _kernel


class ReplayField:
    """Use on one device and stream. The host evolves x and v in FP64."""

    def __init__(self, masses, eps, precision):
        if precision not in PRECISIONS:
            raise ValueError(f"unknown precision {precision}")
        masses = np.asarray(masses)
        if masses.ndim != 1 or not masses.size or masses.size > 2**31 - TILE:
            raise ValueError("expected a nonempty mass vector within CUDA grid limits")
        n = masses.size
        real = np.float64 if precision == "float64" else np.float32
        acc = np.float32 if PRECISIONS[precision][1] == "float" else np.float64

        # Check static inputs once with exactly the same casting, squaring and
        # numerical range tests as CudaField. Positions are checked on each call.
        self._host = np.zeros((n, 3), dtype=real)
        packed = np.column_stack((self._host, masses))
        sources, _, soft2 = _inputs(packed[None], self._host[None], [eps], real)
        self._limit = np.finfo(real).max ** (1 / 3) / 8

        import cupy as cp

        self.kernel = _kernel(precision)
        self.grid = ((n + TILE - 1) // TILE, 1, 1)
        self.sources = cp.empty((n, 4), dtype=real)
        self.sources[:, 3] = cp.asarray(sources[0, :, 3], blocking=True)
        self.probes = cp.empty((n, 3), dtype=real)
        self.output = cp.empty((n, 3), dtype=acc)
        self.args = (self.sources, self.probes, cp.asarray(soft2, blocking=True),
                     self.output, np.int32(n), np.int32(n))

    def evaluate(self, positions):
        """Upload each position once and reuse it as both source and target."""
        x = np.asarray(positions)
        if x.shape != self._host.shape:
            raise ValueError("expected one xyz position per mass")
        if x.dtype != self._host.dtype or not x.flags.c_contiguous:
            with np.errstate(over="ignore"):
                np.copyto(self._host, x, casting="same_kind")
            x = self._host
        # A NaN or infinity fails this comparison, including after FP32 conversion.
        if not (-self._limit <= x.min() and x.max() <= self._limit):
            raise ValueError("require finite positions in natural units")
        self.probes.set(x)
        self.sources[:, :3] = self.probes
        self.kernel(self.grid, (TILE,), self.args)
        result = self.output.get()
        if not np.isfinite(result).all():
            raise ArithmeticError("nonfinite CUDA force, check units and softening")
        return result
