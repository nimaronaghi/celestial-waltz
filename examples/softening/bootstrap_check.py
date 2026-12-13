"""How sensitive are the two borderline interval misses to resampling alone?"""

import csv
from pathlib import Path

import numpy as np


def read(name):
    with Path(__file__).with_name(name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def paired_interval(base, alternative, n, seed):
    rng = np.random.default_rng([seed, n, 0xB007])
    indices = rng.integers(len(base), size=(4096, len(base)))
    change = alternative[indices].mean(axis=1) / base[indices].mean(axis=1) - 1
    return np.quantile(100 * change, [.025, .975])


def main():
    raw = read("clouds.csv")
    comparison = read("comparison.csv")
    for n, edge in ((1024, 1), (4096, 0)):
        row, = (r for r in comparison if int(r["n"]) == n and
                r["policy"] == "budget5" and r["region"] == "global")
        prediction = 100 * float(row["predicted_change"])
        pairs = []
        for policy in ("global", "budget5"):
            rows = [r for r in raw if int(r["n"]) == n and r["policy"] == policy]
            if [int(r["cloud"]) for r in rows] != list(range(512)):
                raise ValueError("expected all 512 clouds in matched order")
            losses = np.array([[float(r[k]) for k in ("inner", "middle", "outer")]
                               for r in rows])
            pairs.append(losses @ [.2, .6, .2])

        original = paired_interval(*pairs, n, 1729)
        np.testing.assert_allclose(original, [100 * float(row[k]) for k in ("low95", "high95")],
                                   atol=1e-12, rtol=0)
        bounds = np.array([paired_interval(*pairs, n, seed) for seed in range(32)])
        inside = (bounds[:, 0] <= prediction) & (prediction <= bounds[:, 1])
        print(f"N={n}  original gap={abs(original[edge] - prediction):.4f} pp  "
              f"endpoint SD={bounds[:, edge].std(ddof=1):.4f} pp  "
              f"intervals containing prediction={inside.sum()}/{len(inside)}")


if __name__ == "__main__":
    main()
