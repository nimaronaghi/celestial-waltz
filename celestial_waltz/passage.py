"""Follow a filmed encounter beyond the movie and test a third timestep."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import encounter
from .study import digest, environment, save_csv


def inner_center(group):
    """Trim the farthest 20% repeatedly down to 10% of one original group."""
    limit = max(1, len(group) // 10)
    while len(group) > limit:
        radius2 = ((group - group.mean(axis=0)) ** 2).sum(axis=1)
        keep = max(limit, 4 * len(group) // 5)
        group = group[np.argsort(radius2, kind="stable")[:keep]]
    return group.mean(axis=0)


def separation(positions, inner=False):
    a, b = np.split(positions, 2)
    if inner:
        return np.linalg.norm(inner_center(a) - inner_center(b))
    return np.linalg.norm(a.mean(axis=0) - b.mean(axis=0))


def compare(x, y):
    r2 = ((x - y) ** 2).sum(axis=1)
    median, p95 = np.quantile(np.sqrt(r2), [.50, .95])
    return np.sqrt(r2.mean()), median, p95


def follow(source, output, backend, until, save_times=()):
    """Use the same seed, solver and cadence as the input run."""
    info = json.loads((source / "run.json").read_text(encoding="utf-8"))
    rate = encounter.SAMPLES_PER_UNIT
    if (info["samples_per_unit"] != rate or info["eps"] != encounter.EPS
            or until * rate < info["intervals"] or not info["refined"]):
        raise ValueError("need a refined encounter with matching cadence and softening, within duration")
    if output.exists() and any(output.iterdir()):
        raise ValueError("choose an empty output directory")
    if any(t < 0 or t > until for t in save_times):
        raise ValueError("snapshot times must lie inside the run")
    archive = source / "checks" / "frame-000.npz"
    if archive.is_file():
        with np.load(archive, allow_pickle=False) as data:
            initial = tuple(data[key] for key in ("positions", "velocities", "masses"))
    else:
        initial = encounter.initial_state(info["count_per_cloud"], info["seeds"][0])
    signature = hashlib.sha256(np.column_stack(initial).astype("<f8").tobytes()).hexdigest()
    if signature != info["initial_sha256"]:
        raise ValueError("initial conditions differ from the recorded state")
    output.mkdir(parents=True, exist_ok=True)
    count = info["intervals"]
    steps = info["substeps"]
    mass = initial[2]
    start = encounter.diagnostics(*initial, backend)
    coarse = encounter.evolve(initial, backend, until * rate, steps)
    fine = encounter.evolve(initial, backend, until * rate, steps * 2)
    quarter = encounter.evolve(initial, backend, until * rate, steps * 4)
    snaps = sorted({0, info["closest_sample"], count, *(t * rate for t in save_times)})
    metadata = environment(["passage.py", "encounter.py", "fields.py", "gravity.cu", "study.py"],
                           backend == "cuda")
    metadata["source_sha256"]["nbody.py"] = digest(Path(encounter.nbody.__file__))
    metadata.update(backend=backend, until=until, input_sha256=digest(source / "run.json"),
                    saved_frames=snaps, samples_per_unit=rate, initial_sha256=signature,
                    steps=[1 / (rate * steps * factor) for factor in (1, 2, 4)])
    rows, extended = [], []
    for i, (state, half, small) in enumerate(zip(coarse, fine, quarter, strict=True)):
        x, v = state
        if i in snaps:
            np.savez(output / f"frame-{i:03d}.npz", positions=x, velocities=v, masses=mass)
        row = dict(frame=i, time=i / rate)
        for key, a, b in (("h", x, half[0]), ("half", half[0], small[0])):
            for label, value in zip(("rms", "median", "p95"), compare(a, b)):
                row[f"{key}_{label}"] = value
        record = dict(frame=i, time=i / rate)
        for prefix, data in (("", state), ("fine_", half), ("quarter_", small)):
            stats = encounter.diagnostics(*data, mass, backend)
            record[prefix + "separation"] = stats["separation"]
            record[prefix + "inner_separation"] = separation(data[0], inner=True)
            record[prefix + "relative_energy_error"] = (
                abs(stats["energy"] - start["energy"]) / abs(start["energy"]))
        if not np.isfinite([*record.values(), *row.values()]).all():
            raise ArithmeticError(f"nonfinite state at frame {i}")
        rows.append(row)
        extended.append(record)
        if i % (rate * 5) == 0 or i == until * rate:
            print(f"t={i/rate:g}   d={record['separation']:.5f}   "
                  f"inner={record['inner_separation']:.5f}   "
                  f"RMS shifts {row['h_rms']:.4g} {row['half_rms']:.4g}", flush=True)
            save_csv(output / "convergence.csv", rows)
            save_csv(output / "passage.csv", extended)
    metadata["sha256"] = {p.name: digest(p) for p in sorted(output.iterdir())}
    (output / "passage.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("examples/encounter"))
    parser.add_argument("--output", type=Path, default=Path("results/passage"))
    parser.add_argument("--backend", choices=("cuda", "cpu"), required=True)
    parser.add_argument("--until", type=int, default=150, help="integer end time in simulation units")
    parser.add_argument("--save-times", nargs="+", type=int, default=(),
                        help="additional integer times for full snapshots")
    args = parser.parse_args(argv)
    follow(args.input, args.output, args.backend, args.until, args.save_times)


if __name__ == "__main__":
    main()
