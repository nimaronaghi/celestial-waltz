"""Record an off-center encounter using the package's Plummer sampler and direct fields."""

import argparse
import csv
import math
from pathlib import Path
import random

import numpy as np

from celestial_waltz.fields import CudaField, cpu_field
from nbody import generate_plummer_sphere


def initial_state(count):
    groups = []
    for seed, sign in [(2718, -1), (2719, 1)]:
        particles = generate_plummer_sphere(count, rng=random.Random(seed))
        state = np.array([(p.x, p.y, p.z, p.vx, p.vy, p.vz) for p in particles])
        # The sampler uses mass one per particle. Here each *group* has mass one.
        state[:, 3:] /= math.sqrt(count)
        state -= state.mean(axis=0)
        state += sign * np.array([5., 1.65, 0., -0.39, 0., 0.])
        groups.append(state)
    both = np.vstack(groups)
    return both[:, :3].copy(), both[:, 3:].copy()


def simulate(count, backend):
    x, v = initial_state(count)
    mass = np.full(len(x), 1 / count)

    def acceleration():
        # A single batch lets particles in both groups interact with each other.
        args = np.column_stack((x, mass))[None], x[None], [0.08]
        if backend == "cuda":
            return CudaField(*args, precision="float64").evaluate()[0, 0]
        return cpu_field(*args)[0, 0]

    dt = 1 / 48
    a = acceleration()
    yield x.copy()
    for _ in range(288):
        for _ in range(4):
            v += (dt / 2) * a
            x += dt * v
            a = acceleration()
            v += (dt / 2) * a
        yield x.copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--count", type=int, default=128, help="particles per group")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 2:
        parser.error("choose at least two particles per group")
    args.output.mkdir(parents=True, exist_ok=True)
    frames = np.lib.format.open_memmap(args.output / "positions.npy", mode="w+",
                                      dtype=np.float64, shape=(289, 2 * args.count, 3))
    with (args.output / "separation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["frame", "time", "centroid_distance"])
        for index, positions in enumerate(simulate(args.count, args.backend)):
            frames[index] = positions
            a, b = np.split(positions, 2)
            distance = np.linalg.norm(a.mean(axis=0) - b.mean(axis=0))
            writer.writerow([index, index / 12, distance])
            if index % 48 == 0:
                print(f"Recorded frame {index} of 288", flush=True)
    frames.flush()


if __name__ == "__main__":
    main()
