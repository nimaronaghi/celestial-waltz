"""Change only the force calculation in a replay of a saved FP64 encounter."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import encounter
from .fields import CudaField, PRECISIONS
from .study import digest, environment, save_csv


def integrate(initial, force, dt, stride, intervals):
    """Keep all state updates in FP64, including the multiplication by dt/2."""
    x, v, mass = (np.array(a, dtype=np.float64, copy=True) for a in initial)
    yield x
    a = force(x, mass).astype(np.float64)
    for _ in range(intervals):
        for _ in range(stride):
            v += (dt / 2) * a
            x += dt * v
            a = force(x, mass).astype(np.float64)
            v += (dt / 2) * a
        yield x  # borrowed until the next step


def trace(initial, info, reference, precision):
    def force(x, m):
        sources = np.column_stack((x, m))[None]
        field = CudaField(sources, x[None], [info["eps"]], precision=precision)
        return field.evaluate()[0, 0]

    for i, x in enumerate(integrate(initial, force, info["dt"], info["substeps"], info["intervals"])):
        d2 = np.sum((x - reference[i])**2, axis=1)
        if not np.isfinite(d2).all():
            raise ArithmeticError(f"nonfinite difference at frame {i}")
        yield dict(frame=i, time=i / info["samples_per_unit"], mode=precision,
                   rms_distance=np.sqrt(d2.mean()), max_distance=np.sqrt(d2.max()))


def run(source, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("choose an empty output directory")
    info = json.loads((source / "run.json").read_text(encoding="utf-8"))
    states = source / "positions.npy"
    if (info["precision"] != "float64" or info["backend"] != "cuda"
            or digest(states) != info["data_sha256"]["positions.npy"]):
        raise ValueError("expected a matching CUDA FP64 trajectory")
    initial = encounter.initial_state(info["count_per_cloud"], info["seeds"][0])
    signature = hashlib.sha256(np.column_stack(initial).astype("<f8").tobytes()).hexdigest()
    if signature != info["initial_sha256"]:
        raise ValueError("initial state differs, regenerate the reference on this platform")
    ref = np.load(states, mmap_mode="r", allow_pickle=False)
    if ref.shape != (info["intervals"] + 1, 2 * info["count_per_cloud"], 3):
        raise ValueError("wrong reference shape")
    meta = environment(["trajectory_precision.py", "encounter.py", "fields.py", "gravity.cu",
                        "study.py"], cuda=True)
    meta["source_sha256"]["nbody.py"] = digest(Path(encounter.nbody.__file__))
    meta.update(run_sha256=digest(source / "run.json"), initial_sha256=signature,
                positions_sha256=digest(states), state_precision="float64")
    rows = []
    for name in PRECISIONS:
        rows.extend(trace(initial, info, ref, name))
        print(f"{name} final RMS offset {rows[-1]['rms_distance']:.6g}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    table = output / "trajectory-precision.csv"
    save_csv(table, rows)
    meta["data_sha256"] = {table.name: digest(table)}
    (output / "trajectory-precision.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/encounter"))
    parser.add_argument("--output", type=Path, default=Path("results/trajectory-precision"))
    args = parser.parse_args(argv)
    run(args.input, args.output)


if __name__ == "__main__":
    main()
