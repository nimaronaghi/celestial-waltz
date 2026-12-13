"""Benchmark square direct force calls, including an independent CPU reference."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from .fields import CudaField, PRECISIONS, TILE, cpu_field
from .study import digest, environment, sample_positions, save_csv

COUNTS = (1024, 2048, 4096, 8192, 16384, 32768)
CPU_LIMIT = 4096
WARMUPS = 2


def _metrics(values, reference):
    diff = values.astype(float) - reference
    return dict(relative_l2=np.linalg.norm(diff) / np.linalg.norm(reference),
                max_abs_vector=np.linalg.norm(diff, axis=-1).max())


def _measure(job, inputs, precision):
    """Device interval and a separate warm host-to-host call, both in ms."""
    import cupy as cp

    a, b = cp.cuda.Event(), cp.cuda.Event()
    cp.cuda.get_current_stream().synchronize()
    a.record()
    job.launch()
    b.record()
    b.synchronize()
    resident = cp.cuda.get_elapsed_time(a, b)
    tic = perf_counter()
    result = CudaField(*inputs, precision).evaluate()
    elapsed = 1000 * (perf_counter() - tic)
    return resident, elapsed, result


def benchmark(output, *, counts=COUNTS, seed=42, repeats=9, eps=0.05):
    """Alternate implementations on one Plummer draw per N. Exclude warmup."""
    if repeats < 2 or not counts or min(counts) < 2 or len(set(counts)) != len(counts):
        raise ValueError("require at least two repeats and unique counts of at least two")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"choose an empty benchmark directory: {output}")
    metadata = environment(["cuda_benchmark.py", "fields.py", "gravity.cu", "study.py"], True)
    metadata.update(counts=counts, seed=seed, repeats=repeats, eps=eps, tile=TILE,
                    warmups=WARMUPS, cpu_limit=CPU_LIMIT, processor=platform.processor(),
                    thread_env={k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS",
                                                              "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                    fixture_sha256={}, cpu_reference="all targets at every N")
    rows, checks = [], []
    for n in counts:
        print(f"Benchmarking {n} x {n} ordered pairs", flush=True)
        rng = np.random.default_rng([seed, n])
        src = np.full((1, n, 4), 1. / n)
        src[0, :, :3] = sample_positions(rng, n)
        positions = src[:, :, :3].copy()
        inputs = (src, positions, [eps])
        metadata["fixture_sha256"][n] = hashlib.sha256(src.astype("<f8").tobytes()).hexdigest()
        reference = cpu_field(*inputs)
        jobs = {mode: CudaField(*inputs, mode) for mode in PRECISIONS}
        modes = list(jobs)
        if n <= CPU_LIMIT:
            modes.append("numpy64")
        for rep in range(-WARMUPS, repeats):
            shift = rep % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                if mode == "numpy64":
                    tic = perf_counter()
                    cpu_field(*inputs)
                    elapsed = 1000 * (perf_counter() - tic)
                    resident = None
                else:
                    job = jobs[mode]
                    resident, elapsed, result = _measure(job, inputs, mode)
                    if rep == 0:
                        checks.append(dict(n=n, mode=mode, targets=n,
                                           device_array_bytes=sum(a.nbytes for a in job.args[:4]),
                                           **_metrics(result, reference)))
                if rep >= 0:
                    rows.append(dict(n=n, mode=mode, repeat=rep, kernel_ms=resident, wall_ms=elapsed))
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "timings.csv", rows)
    save_csv(output / "accuracy.csv", checks)
    metadata["data_sha256"] = {p.name: digest(p) for p in sorted(output.glob("*.csv"))}
    (output / "benchmark.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", nargs="+", type=int, default=COUNTS)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eps", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=Path("results/cuda"))
    args = parser.parse_args(argv)
    benchmark(**vars(args))
    print(f"Saved CUDA measurements to {args.output}")
    return 0
