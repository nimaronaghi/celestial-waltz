"""Recompute FP32 input effects on two published Plummer force fixtures.

From a checkout with .[cuda] installed, run python examples/cuda/input_rounding.py.
All error columns are Euclidean norms over every target and Cartesian component
divided by the norm of the unrounded NumPy FP64 reference. A single name means
that field minus the reference. The word "minus" in a column name denotes the
difference of two fields before taking the norm. These norms do not add.

The CPU calculations keep eps in FP64 except where eps2_32 denotes the actual
squared softening passed to the mixed kernel. Masses 1/N are exact in FP32.
Rounding only one coordinate array can introduce a nonzero diagonal term.
The no_self columns subtract that term from the corresponding CPU sum.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from celestial_waltz import fields
from celestial_waltz.study import digest, sample_positions


DIRECTORY = Path(__file__).resolve().parent


def measure(n, benchmark, published):
    """Check fixture identity first, then use the same source order in every call."""
    rng = np.random.default_rng([benchmark["seed"], n])
    source = np.full((1, n, 4), 1. / n)
    source[0, :, :3] = sample_positions(rng, n)
    signature = hashlib.sha256(source.astype("<f8").tobytes()).hexdigest()
    if signature != benchmark["fixture_sha256"][str(n)]:
        raise ValueError(f"N={n} fixture differs from benchmark.json")
    eps = benchmark["eps"]
    target = source[:, :, :3].copy()
    src32 = source.astype(np.float32).astype(np.float64)
    tgt32 = src32[:, :, :3].copy()
    reference = fields.cpu_field(source, target, [eps])
    norm = np.linalg.norm(reference)

    def relative(a, b=reference):
        return float(np.linalg.norm(a - b) / norm)

    fp64 = fields.CudaField(source, target, [eps], "float64").evaluate()
    job = fields.CudaField(source, target, [eps], "mixed")
    mixed = job.evaluate()
    for mode, actual in [("mixed", mixed), ("float64", fp64)]:
        expected = published[n, mode]
        if not np.isclose(relative(actual), expected, rtol=1e-6, atol=1e-14):
            raise ValueError(f"N={n} {mode} relative error does not reproduce accuracy.csv")

    targets_only = fields.cpu_field(source, tgt32, [eps])
    sources_only = fields.cpu_field(src32, target, [eps])
    both = fields.cpu_field(src32, tgt32, [eps])
    # cpu_field takes eps, whereas the CUDA kernel receives its square.
    soft = float(job.args[2].get()[0])
    if np.sqrt(soft)**2 != soft:
        raise ValueError("cannot reproduce the mixed squared softening in FP64")
    both_soft = fields.cpu_field(src32, tgt32, [np.sqrt(soft)])

    delta = target - tgt32
    diagonal = delta / n / ((delta**2).sum(axis=-1, keepdims=True) + eps**2)**1.5
    return dict(n=n, fixture_sha256=signature, eps=eps, mixed_eps_squared=soft,
                targets_only=relative(targets_only), sources_only=relative(sources_only),
                targets_no_self=relative(targets_only - diagonal),
                sources_no_self=relative(sources_only + diagonal),
                both=relative(both), both_eps2_32=relative(both_soft),
                mixed=relative(mixed), cuda_fp64=relative(fp64),
                mixed_minus_both=relative(mixed, both),
                mixed_minus_both_eps2_32=relative(mixed, both_soft))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/input_rounding.csv"))
    path = parser.parse_args().output
    if path.exists():
        parser.error("choose a new output file")

    import cupy as cp

    manifest = DIRECTORY / "benchmark.json"
    benchmark = json.loads(manifest.read_text(encoding="utf-8"))
    table = DIRECTORY / "accuracy.csv"
    if digest(table) != benchmark["data_sha256"][table.name]:
        raise ValueError("accuracy.csv checksum mismatch")
    for name in ("fields.py", "gravity.cu", "study.py"):
        if digest(Path(fields.__file__).with_name(name)) != benchmark["source_sha256"][name]:
            raise ValueError(f"installed {name} differs from benchmark.json")
    with table.open(encoding="utf-8", newline="") as f:
        published = {(int(r["n"]), r["mode"]): float(r["relative_l2"]) for r in csv.DictReader(f)}

    device = cp.cuda.Device()
    details = dict(gpu=cp.cuda.runtime.getDeviceProperties(device.id)["name"].decode(),
                   SingleToDoublePrecisionPerfRatio=device.attributes["SingleToDoublePrecisionPerfRatio"],
                   cupy=cp.__version__, numpy=np.__version__, benchmark_sha256=digest(manifest),
                   script_sha256=digest(Path(__file__)))
    rows = []
    for n in (4096, 16384):
        print(f"Checking all {n} targets on {details['gpu']}", flush=True)
        rows.append({**measure(n, benchmark, published), **details})
    # Open exclusively only after both checks succeed. Leave published tables alone.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
