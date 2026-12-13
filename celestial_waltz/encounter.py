"""Evolve two interacting Plummer samples and record diagnostics for a film."""

import argparse
import hashlib
import json
import math
import random
from functools import lru_cache
from pathlib import Path

import numpy as np

import nbody
from .fields import CudaField, cpu_field
from .study import digest, environment, save_csv

SAMPLES_PER_UNIT = 12
EPS = 0.08
OFFSET = (5., 1.65, 0.)
BULK = (-0.39, 0., 0.)


def initial_state(count, seed):
    """Return x, v, m in two contiguous groups. Each cloud has G=M=a=1."""
    if count < 2 or seed < 0:
        raise ValueError("use at least two particles per cloud and a nonnegative seed")
    states = []
    for i, sign in enumerate((-1, 1)):
        particles = nbody.generate_plummer_sphere(count, rng=random.Random(seed + i))
        state = np.array([(p.x, p.y, p.z, p.vx, p.vy, p.vz) for p in particles])
        # The original sampler uses mass 1 per particle, so its escape speed
        # assumes total mass count. Rescale before imposing bulk motion.
        state[:, 3:] /= math.sqrt(count)
        state -= state.mean(axis=0)
        state += sign * np.array(OFFSET + BULK)
        states.append(state)
    both = np.concatenate(states)
    return both[:, :3].copy(), both[:, 3:].copy(), np.full(2 * count, 1 / count)


def acceleration(x, mass, backend, eps):
    args = (np.column_stack((x, mass))[None], x[None], [eps])
    if backend == "cuda":
        return CudaField(*args, precision="float64").evaluate()[0, 0]
    if backend == "cpu":
        return cpu_field(*args)[0, 0]
    raise ValueError("expected cpu or cuda")


def evolve(initial, backend, intervals, substeps, eps=EPS):
    """Full-step states at common epochs, using one new field per KDK step."""
    if substeps < 1 or intervals < 1:
        raise ValueError("intervals and substeps must be positive")
    x, v, m = (a.copy() for a in initial)
    h = 1. / (SAMPLES_PER_UNIT * substeps)
    a = acceleration(x, m, backend, eps)
    yield x.copy(), v.copy()
    for _ in range(intervals):
        for _ in range(substeps):
            v += (h / 2) * a
            x += h * v
            a = acceleration(x, m, backend, eps)
            v += (h / 2) * a
        yield x.copy(), v.copy()


@lru_cache(maxsize=1)
def _potential_kernel():
    """One thread per target. Keep only the N partial sums, excluding self."""
    import cupy as cp

    return cp.RawKernel(r'''
    extern "C" __global__ void binding(const double4 *p, double *out, int n, double eps2) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        const double4 a = p[i];
        double sum = 0;
        for (int j = 0; j < n; ++j) {
            const double4 b = p[j];
            const double x = b.x - a.x, y = b.y - a.y, z = b.z - a.z;
            if (j != i) sum += b.w * rsqrt(x*x + y*y + z*z + eps2);
        }
        out[i] = -0.5 * a.w * sum;
    }''', "binding")


def potential(x, m, backend, eps):
    """Pair potential matching the softened force, with G=1."""
    if backend == "cuda":
        import cupy as cp

        data = cp.asarray(np.column_stack((x, m)), dtype=cp.float64, order="C", blocking=True)
        out = cp.empty(len(m), dtype=cp.float64)
        _potential_kernel()(((len(m) + 127) // 128,), (128,),
                            (data, out, np.int32(len(m)), np.float64(eps * eps)))
        return float(out.get().sum())
    if backend != "cpu":
        raise ValueError("expected cpu or cuda")
    energy = 0.
    for i in range(len(m) - 1):
        dr = x[i + 1:] - x[i]
        energy -= m[i] * np.sum(m[i + 1:] / np.sqrt((dr**2).sum(axis=1) + eps**2))
    return float(energy)


def diagnostics(x, v, m, backend, eps=EPS):
    """Moments in the simulation frame. No particles are removed at the crop."""
    mass = m[:, None]
    left, right = np.split(x, 2)  # equal masses within each group
    centers = np.stack((left.mean(axis=0), right.mean(axis=0)))
    kinetic = float(.5 * np.sum(mass * v**2))
    binding = potential(x, m, backend, eps)
    return dict(centers=centers, separation=np.linalg.norm(centers[0] - centers[1]),
                kinetic=kinetic, potential=binding, energy=kinetic + binding,
                momentum=(mass * v).sum(axis=0), angular=(mass * np.cross(x, v)).sum(axis=0),
                center=(mass * x).sum(axis=0) / m.sum())


def measure(state, m, backend, initial):
    stats = diagnostics(*state, m, backend)
    row = {k: stats[k] for k in ("separation", "kinetic", "potential", "energy")}
    for i, label in enumerate(("a", "b")):
        for axis, coord in zip("xyz", stats["centers"][i]):
            row[label + "_" + axis] = coord
    row["relative_energy_error"] = abs(stats["energy"] - initial["energy"]) / abs(initial["energy"])
    for key in ("momentum", "angular", "center"):
        row[key + "_drift"] = np.linalg.norm(stats[key] - initial[key])
    return row


def run(output, *, backend, count, seed, intervals, substeps, refine=False):
    """Write reusable raw positions and scalar diagnostics. Refine at matched times."""
    if output.exists() and any(output.iterdir()):
        raise ValueError("choose an empty directory for a new encounter")
    if intervals < 1 or substeps < 1:
        raise ValueError("intervals and substeps must be positive")
    initial = initial_state(count, seed)
    x, v, mass = initial
    start = diagnostics(*initial, backend)
    metadata = environment(["encounter.py", "fields.py", "gravity.cu", "study.py"], backend == "cuda")
    metadata["source_sha256"]["nbody.py"] = digest(Path(nbody.__file__))
    metadata.update(backend=backend, precision="float64", count_per_cloud=count,
                    mass_per_cloud=1., scale=1., G=1., eps=EPS, seeds=[seed, seed + 1],
                    initial_center_b=list(OFFSET), initial_velocity_b=list(BULK),
                    integrator="kick-drift-kick", substeps=substeps, intervals=intervals,
                    samples_per_unit=SAMPLES_PER_UNIT, dt=1. / (SAMPLES_PER_UNIT * substeps),
                    refined=refine, initial_sha256=hashlib.sha256(
                        np.column_stack((x, v, mass)).astype("<f8").tobytes()).hexdigest())
    output.mkdir(parents=True, exist_ok=True)
    positions = output / "positions.npy"
    frames = np.lib.format.open_memmap(positions, mode="w+", dtype="<f8",
                                       shape=(intervals + 1, len(x), 3))
    rows = []
    if refine:
        fine = evolve(initial, backend, intervals, substeps * 2)
    for k, state in enumerate(evolve(initial, backend, intervals, substeps)):
        frames[k] = state[0]
        row = dict(frame=k, time=k / SAMPLES_PER_UNIT, **measure(state, mass, backend, start))
        if refine:
            reference = next(fine)
            other = measure(reference, mass, backend, start)
            row.update({"fine_" + key: value for key, value in other.items()})
            row["separation_difference"] = abs(row["separation"] - other["separation"])
            row["rms_position_difference"] = np.sqrt(np.mean(np.sum(
                (state[0] - reference[0])**2, axis=1)))
        if not np.isfinite(list(row.values())).all():
            raise ArithmeticError(f"nonfinite diagnostics at sample {k}")
        rows.append(row)
        if k % 48 == 0:
            print(f"Sample {k}/{intervals}   separation {row['separation']:.5f}   "
                  f"relative energy error {row['relative_energy_error']:.3g}", flush=True)
    frames.flush()
    del frames
    table = output / "diagnostics.csv"
    save_csv(table, rows)
    metadata["closest_sample"] = int(np.argmin([r["separation"] for r in rows]))
    metadata["data_sha256"] = {p.name: digest(p) for p in (table, positions)}
    (output / "run.json").write_text(json.dumps(metadata, allow_nan=False, indent=2) + "\n",
                                     encoding="utf-8")
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/encounter"))
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--count", type=int, default=64, help="particles per cloud")
    parser.add_argument("--seed", type=int, default=2718)
    parser.add_argument("--intervals", type=int, default=288, help="intervals of 1/12 code time")
    parser.add_argument("--substeps", type=int, default=4)
    parser.add_argument("--refine", action="store_true", help="track a second run at half the step")
    run(**vars(parser.parse_args(argv)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
