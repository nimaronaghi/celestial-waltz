"""Batched Plummer-softened acceleration in units G=1, for strictly positive eps.

Sources are packed (x,y,z,m) rows, probes are (x,y,z) rows. Batches are
independent. Probing at source positions gives ordinary N-body accelerations
since a softened self term vanishes. No trajectories or energies are implied.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

TILE = 128
PRECISIONS = {"float32": ("float", "float"), "kahan": ("float", "float"),
              "mixed": ("float", "double"), "float64": ("double", "double")}


def _inputs(sources, probes, eps, dtype):
    s, p, e = (np.ascontiguousarray(x, dtype=dtype) for x in (sources, probes, eps))
    if (s.ndim != 3 or s.shape[2] != 4 or p.ndim != 3 or p.shape[2] != 3
            or len(s) != len(p) or not s.size or not p.size):
        raise ValueError("expected (B,N,4) sources and (B,M,3) probes with B,N,M > 0")
    if e.ndim != 1 or not e.size or (e <= 0).any():
        raise ValueError("supply positive softening lengths")
    if not all(np.isfinite(a).all() for a in (s, p, e)) or (s[:, :, 3] <= 0).any():
        raise ValueError("require finite coordinates and softening, and positive finite masses")
    with np.errstate(over="ignore", under="ignore"):
        squared = e**2
    if not np.isfinite(squared).all() or (squared == 0).any():
        raise ValueError("squared softening is out of range")
    # Reject extreme scales before intermediate powers can overflow to infinity
    # and silently turn a resolved interaction into a zero acceleration.
    limit = np.finfo(dtype).max ** (1 / 3) / 8
    extent = max(np.abs(s[:, :, :3]).max(), np.abs(p).max(), e.max())
    max_mass = s[:, :, 3].max()
    if (extent > limit or max_mass > limit
            or e.min() < max(1, np.cbrt(max_mass)) / limit):
        raise ValueError("rescale positions, masses or softening to natural units")
    return s, p, squared


def cpu_field(sources, probes, eps):
    """Independent blocked NumPy FP64 implementation. Output shape (B,E,M,3)."""
    sources, probes, eps2 = _inputs(sources, probes, eps, np.float64)
    out = np.zeros((len(sources), len(eps2), probes.shape[1], 3))
    for b, (src, points) in enumerate(zip(sources, probes)):
        for i in range(0, len(points), 64):
            target = points[i:i + 64]
            for j in range(0, len(src), 1024):
                part = src[j:j + 1024]
                delta = part[None, :, :3] - target[:, None, :]
                r2 = np.einsum("ijk,ijk->ij", delta, delta)
                for k, soft in enumerate(eps2):
                    weight = part[:, 3] / (r2 + soft)**1.5
                    out[b, k, i:i + 64] += np.einsum("ij,ijk->ik", weight, delta)
    if not np.isfinite(out).all():
        raise ArithmeticError("nonfinite force, check units and softening")
    return out


@lru_cache(maxsize=len(PRECISIONS))
def _kernel(precision):
    import cupy as cp

    real, acc = PRECISIONS[precision]
    inv_sqrt = "rsqrtf" if real == "float" else "rsqrt"
    header = (f"#define TILE {TILE}\n#define INV_SQRT {inv_sqrt}\nusing Real = {real};\n"
              f"using Acc = {acc};\nusing Body = {real}4;\n")
    if precision == "kahan":
        header += "#define COMPENSATED\n"
    source = Path(__file__).with_name("gravity.cu").read_text(encoding="utf-8")
    return cp.RawKernel(header + source, "gravity")


class CudaField:
    """Resident buffers. Serialize launches on one device and stream per instance."""

    def __init__(self, sources, probes, eps, precision="float64"):
        import cupy as cp

        if precision not in PRECISIONS:
            raise ValueError(f"unknown precision {precision}")
        dtype = np.float64 if precision == "float64" else np.float32
        s, p, e = _inputs(sources, probes, eps, dtype)
        b, n, m = len(s), s.shape[1], p.shape[1]
        if max(n, m) > 2**31 - TILE or max(len(e), b) > 65535:
            raise ValueError("fixture exceeds CUDA grid limits")
        self.grid = ((m + TILE - 1) // TILE, len(e), b)
        self.kernel = _kernel(precision)
        acc = PRECISIONS[precision][1]
        self.output = cp.empty((b, len(e), m, 3), dtype=np.float32 if acc == "float" else np.float64)
        self.args = (cp.asarray(s, blocking=True), cp.asarray(p, blocking=True),
                     cp.asarray(e, blocking=True), self.output, np.int32(n), np.int32(m))

    def launch(self):
        """Evaluate all fields into the same output buffer on the current stream."""
        self.kernel(self.grid, (TILE,), self.args)

    def evaluate(self):
        """Launch, copy out and check results. No implicit CPU fallback."""
        self.launch()
        result = self.output.get()
        if not np.isfinite(result).all():
            raise ArithmeticError("nonfinite CUDA force, check units and softening")
        return result
