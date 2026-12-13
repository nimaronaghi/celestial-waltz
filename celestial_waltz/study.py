"""Reproduce the Plummer force-resolution study, with optional direct sampling."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from . import __version__
from .fields import CudaField, cpu_field
from .softening import COUNTS, SHELLS, grid, integrate

MAIN_TAIL = 0.20
POLICIES = (*SHELLS, "global", "budget5", "balanced")
WEIGHTS = np.array([MAIN_TAIL, 1 - 2 * MAIN_TAIL, MAIN_TAIL])
BOOTSTRAPS = 4096


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(files, cuda=False):
    result = dict(package=__version__, python=platform.python_version(),
                  platform=platform.platform(), numpy=np.__version__,
                  source_sha256={f: digest(Path(__file__).with_name(f)) for f in files})
    if cuda:
        import cupy as cp

        device = cp.cuda.Device()
        runtime = cp.cuda.runtime
        result.update(cupy=cp.__version__, gpu=runtime.getDeviceProperties(device.id)["name"].decode(),
                      compute_capability=device.compute_capability, driver_api=runtime.driverGetVersion(),
                      runtime=runtime.runtimeGetVersion())
    return result


def sample_positions(rng, shape, lo=0., hi=1.):
    """Isotropic positions conditional on an enclosed-mass interval."""
    u = rng.uniform(lo, hi, shape)
    y = np.cbrt(u)
    r = y / np.sqrt(1 - y**2)
    z = rng.uniform(-1., 1., shape)
    angle = rng.uniform(0., 2 * np.pi, shape)
    xy = r * np.sqrt(1 - z**2)
    return np.stack((xy * np.cos(angle), xy * np.sin(angle), r * z), axis=-1)


def fixture(seed, n, index, probes):
    """One independent source cloud and an independent probe set per shell."""
    rng = np.random.default_rng([seed, n, index])
    sources = np.full((n, 4), 1. / n)
    sources[:, :3] = sample_positions(rng, n)
    edges = np.array([0., MAIN_TAIL, 1 - MAIN_TAIL, 1.])
    points = np.vstack([sample_positions(rng, probes, a, b)
                        for a, b in zip(edges, edges[1:])])
    return sources, points


def policies(risk, n):
    """Keep shell, whole-system and constrained objectives on the same grid."""
    indices = risk.choices(n)
    loss = risk.loss(n)
    global_loss = risk.weights @ loss
    worst = (loss / loss.min(axis=1, keepdims=True)).max(axis=0)
    for percent in (1, 5, 10):
        valid = global_loss <= (1 + percent / 100) * global_loss.min()
        indices[f"budget{percent}"] = np.where(valid, worst, np.inf).argmin()
    return indices


def summarize(risk, counts, tail):
    rows = []
    for n in counts:
        loss = risk.loss(n)
        whole = risk.weights @ loss
        excess = loss / loss.min(axis=1, keepdims=True) - 1
        for policy, i in policies(risk, n).items():
            row = dict(n=n, tail=tail, policy=policy, eps=risk.eps[i],
                       global_mse=whole[i], global_excess=whole[i] / whole.min() - 1,
                       worst_excess=excess[:, i].max())
            for k, shell in enumerate(SHELLS):
                row[shell + "_mse"] = loss[k, i]
                row[shell + "_excess"] = excess[k, i]
            rows.append(row)
    return rows


def theory(output, counts, quick):
    order, density = (32, 32) if quick else (64, 256)
    eps = grid(density)
    risk = integrate(eps, order=order)
    rows = []
    for i, value in enumerate(eps):
        row = dict(eps=value)
        for k, shell in enumerate(SHELLS):
            row[shell + "_bias2"] = risk.bias2[k, i]
            row[shell + "_variance"] = risk.variance[k, i]
        rows.append(row)
    save_csv(output / "moments.csv", rows)
    table = summarize(risk, counts, MAIN_TAIL)
    for tail in (0.1, 0.3):
        table.extend(summarize(integrate(eps, order=order, tail=tail), counts, tail))
    save_csv(output / "policies.csv", table)

    # Change only one numerical control at a time.
    refined = integrate(eps, order=2 * order)
    dense = integrate(grid(2 * density), order=order)
    checks = []
    for n in counts:
        change = np.max(np.abs(risk.loss(n) / refined.loss(n) - 1))
        for name, i in policies(risk, n).items():
            checks.append(dict(n=n, policy=name, eps=eps[i],
                               twice_order_eps=eps[policies(refined, n)[name]],
                               twice_grid_eps=dense.eps[policies(dense, n)[name]],
                               max_relative_mse_change=change))
    save_csv(output / "refinement.csv", checks)
    return risk, dict(nodes=order, steps_per_octave=density, counts=counts,
                      tails=[0.1, MAIN_TAIL, 0.3], principal_tail=MAIN_TAIL)


def direct_samples(risk, n, seed, realizations, probes, backend):
    """Return per-cloud losses. All policies see precisely the same draws."""
    indices = policies(risk, n)
    eps = risk.eps[[indices[name] for name in POLICIES]]
    errors = []
    batch = 32 if backend == "cuda" else 1
    for start in range(0, realizations, batch):
        pairs = [fixture(seed, n, i, probes) for i in range(start, min(start + batch, realizations))]
        sources, points = map(np.stack, zip(*pairs))
        if backend == "cuda":
            field = CudaField(sources, points, eps).evaluate()
        else:
            field = cpu_field(sources, points, eps)
        exact = -points / (1 + (points**2).sum(axis=-1, keepdims=True))**1.5
        err = ((field - exact[:, None])**2).sum(axis=-1)
        errors.append(err.reshape(len(pairs), len(eps), 3, probes).mean(axis=-1))
    return np.concatenate(errors)


def evaluate_samples(risk, n, samples, seed):
    """Paired bootstrap of ratios of means, resampling whole realizations."""
    draws = len(samples)
    rng = np.random.default_rng([seed, n, 0xB007])
    ids = rng.integers(draws, size=(BOOTSTRAPS, draws))
    indices = policies(risk, n)
    predictions = risk.loss(n)[:, [indices[p] for p in POLICIES]].T
    base = POLICIES.index("global")
    rows = []
    for j, region in enumerate((*SHELLS, "global")):
        measured = samples[:, :, j] if j < 3 else samples @ WEIGHTS
        expected = predictions[:, j] if j < 3 else predictions @ WEIGHTS
        means = measured.mean(axis=0)
        reference = measured[:, base][ids].mean(axis=1)
        for k, name in enumerate(POLICIES):
            ratios = measured[:, k][ids].mean(axis=1) / reference - 1
            lower, upper = np.quantile(ratios, [0.025, 0.975])
            rows.append(dict(n=n, region=region, policy=name, predicted_mse=expected[k],
                             sampled_mse=means[k], se=measured[:, k].std(ddof=1) / np.sqrt(draws),
                             predicted_change=expected[k] / expected[base] - 1,
                             sampled_change=means[k] / means[base] - 1,
                             low95=lower, high95=upper))
    return rows


def run(output, backend="theory", *, quick=False, seed=1729, realizations=None, probes=None):
    counts = (256, 1024) if quick else COUNTS
    if backend not in ("theory", "cpu", "cuda"):
        raise ValueError("backend must be theory, cpu or cuda")
    if realizations is None:
        realizations = 8 if quick else 512
    if probes is None:
        probes = 16 if quick else 128
    if seed < 0 or realizations < 2 or probes < 1:
        raise ValueError("require a nonnegative seed, at least two clouds and one probe per shell")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"use an empty output directory to keep runs separate: {output}")
    output.mkdir(parents=True, exist_ok=True)
    files = ["study.py", "softening.py", "fields.py", "gravity.cu"]
    metadata = environment(files, backend == "cuda")
    risk, params = theory(output, counts, quick)
    metadata.update(params, backend=backend, quick=quick)
    if backend != "theory":
        raw, comparison = [], []
        for n in counts:
            print(f"Sampling {realizations} clouds of {n} sources on {backend}", flush=True)
            samples = direct_samples(risk, n, seed, realizations, probes, backend)
            comparison.extend(evaluate_samples(risk, n, samples, seed))
            for i, cloud in enumerate(samples):
                for name, loss in zip(POLICIES, cloud):
                    raw.append(dict(n=n, cloud=i, policy=name, **dict(zip(SHELLS, loss))))
        save_csv(output / "clouds.csv", raw)
        save_csv(output / "comparison.csv", comparison)
        metadata.update(realizations=realizations, probes_per_shell=probes,
                        precision="float64", seed=seed, bootstraps=BOOTSTRAPS,
                        ordered_interactions=sum(counts) * realizations * probes * 3 * len(POLICIES))
    metadata["data_sha256"] = {p.name: digest(p) for p in sorted(output.glob("*.csv"))}
    (output / "study.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("theory", "cpu", "cuda"), default="theory",
                        help="optionally check predictions with FP64 particle ensembles")
    parser.add_argument("--quick", action="store_true", help="two small fixtures for smoke testing")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--realizations", type=int)
    parser.add_argument("--probes", type=int, help="random probes per shell and realization")
    parser.add_argument("--output", type=Path, default=Path("results/softening"))
    args = parser.parse_args(argv)
    run(**vars(args))
    print(f"Saved study to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
