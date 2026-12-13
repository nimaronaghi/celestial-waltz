"""Check seed, particle-count and softening sensitivity of a Plummer passage."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import encounter
from .study import digest, environment, save_csv

SUBSTEPS = 4
BASE_SEED = 2718


def radius50(group):
    """Median 3D distance from the centroid, retaining the original membership."""
    return np.median(np.linalg.norm(group - group.mean(axis=0), axis=1))


def sample(count, seed, eps, backend, intervals, *, control):
    initial = encounter.initial_state(count, seed)
    distances = []
    for x, _ in encounter.evolve(initial, backend, intervals, SUBSTEPS, eps):
        distances.append(np.linalg.norm(x[:count].mean(axis=0) - x[count:].mean(axis=0)))
    closest = int(np.argmin(distances))
    row = dict(seed_a=seed, seed_b=seed + 1, count_per_cloud=count, eps=eps,
               minimum_separation=distances[closest],
               time_of_minimum=closest / encounter.SAMPLES_PER_UNIT,
               final_separation=distances[-1], initial_r50_a=radius50(initial[0][:count]),
               final_r50_a=radius50(x[:count]))
    if control:
        # Keep the same masses, bulk motion and internal velocities as group A.
        alone = tuple(a[:count] for a in initial)
        for isolated, _ in encounter.evolve(alone, backend, intervals, SUBSTEPS, eps):
            pass
        row["isolated_r50_a"] = radius50(isolated)
    if not np.isfinite(distances).all() or not np.isfinite(list(row.values())).all():
        raise ArithmeticError("nonfinite encounter measurements")
    row.setdefault("isolated_r50_a", None)
    return row


def run(output, backend, *, base_count=1024, pairs=8, intervals=288):
    """Share each seed pair across settings. Run the isolated control at baseline."""
    if base_count < 2 or pairs < 1 or intervals < 1:
        raise ValueError("need at least two particles per group, one pair and one interval")
    if output.exists() and any(output.iterdir()):
        raise ValueError("choose an empty output directory")
    configs = [(base_count, encounter.EPS), (base_count * 2, encounter.EPS), (base_count, .12)]
    seeds = list(range(BASE_SEED, BASE_SEED + 2 * pairs, 2))
    metadata = environment(["sensitivity.py", "encounter.py", "fields.py", "gravity.cu", "study.py"],
                           backend == "cuda")
    metadata["source_sha256"]["nbody.py"] = digest(Path(encounter.nbody.__file__))
    metadata.update(backend=backend, precision="float64", integrator="kick-drift-kick",
                    intervals=intervals, substeps=SUBSTEPS, samples_per_unit=encounter.SAMPLES_PER_UNIT,
                    dt=1 / (SUBSTEPS * encounter.SAMPLES_PER_UNIT), G=1., mass_per_cloud=1., scale=1.,
                    initial_center_b=list(encounter.OFFSET), initial_velocity_b=list(encounter.BULK),
                    seed_pairs=[[a, a + 1] for a in seeds],
                    settings=[dict(count_per_cloud=n, eps=e, isolated_control=(i == 0))
                              for i, (n, e) in enumerate(configs)])
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        for i, (count, eps) in enumerate(configs):
            rows.append(sample(count, seed, eps, backend, intervals, control=(i == 0)))
        print(f"Completed seeds {seed} and {seed + 1}", flush=True)
    table = output / "sensitivity.csv"
    save_csv(table, rows)
    metadata["data_sha256"] = {table.name: digest(table)}
    (output / "sensitivity.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", type=Path, default=Path("results/sensitivity"))
    args = parser.parse_args(argv)
    run(args.output, args.backend)


if __name__ == "__main__":
    main()
