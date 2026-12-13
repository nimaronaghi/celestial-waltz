"""End-to-end studies and independently replayable scientific artifacts."""

import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from celestial_waltz.cli import main

try:
    import numpy as np
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    np = None

if np is not None:
    from celestial_waltz.softening import COUNTS, grid, integrate
    from celestial_waltz.study import POLICIES, evaluate_samples, fixture, policies, run

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "softening"


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class TestPublishedData(unittest.TestCase):
    def test_measurement_integrity_and_complete_gpu_repeats(self):
        for subdir, manifest in (("softening", "study.json"), ("cuda", "benchmark.json")):
            base = ROOT / "examples" / subdir
            meta = json.loads((base / manifest).read_text(encoding="utf-8"))
            for name, digest in meta["data_sha256"].items():
                self.assertEqual(hashlib.sha256((base / name).read_bytes()).hexdigest(), digest)
        times = read(ROOT / "examples" / "cuda" / "timings.csv")
        for row in read(ROOT / "examples" / "cuda" / "accuracy.csv"):
            self.assertEqual(row["targets"], row["n"])
            matching = [r for r in times if r["n"] == row["n"] and r["mode"] == row["mode"]]
            self.assertEqual(sorted(int(r["repeat"]) for r in matching), list(range(meta["repeats"])))
            self.assertTrue(all(float(r["kernel_ms"]) > 0 and float(r["wall_ms"]) > 0 for r in matching))


@unittest.skipIf(np is None, "NumPy is optional")
class TestStudy(unittest.TestCase):
    def test_seed_and_enclosed_mass_strata(self):
        sources, probes = fixture(234, 256, 0, 17)
        for a, b in zip((sources, probes), fixture(234, 256, 0, 17)):
            np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(sources, fixture(234, 256, 1, 17)[0]))
        self.assertEqual(sources[:, 3].sum(), 1)
        r = np.linalg.norm(probes, axis=-1)
        quantiles = (r / np.hypot(1, r))**3
        np.testing.assert_array_equal(np.digitize(quantiles, [.2, .8]), np.repeat([0, 1, 2], 17))

    def test_budget_is_both_feasible_and_best_among_feasible(self):
        risk = integrate(grid())
        for n in COUNTS:
            loss = risk.loss(n)
            global_mse = risk.weights @ loss
            regret = (loss / loss.min(axis=1)[:, None]).max(axis=0) - 1
            for pct in (1, 5, 10):
                i = policies(risk, n)[f"budget{pct}"]
                valid = global_mse <= global_mse.min() * (1 + pct / 100)
                self.assertTrue(valid[i])
                self.assertEqual(regret[i], regret[valid].min())

    def test_bootstrap_resamples_paired_clouds(self):
        risk = integrate(grid(8))
        scale = np.arange(1, len(POLICIES) + 1)
        samples = np.arange(1, 31).reshape(10, 1, 3) * scale[None, :, None]
        rows = evaluate_samples(risk, 256, samples, seed=43)
        for row in rows:
            expected = scale[POLICIES.index(row["policy"])] / scale[POLICIES.index("global")] - 1
            for name in ("low95", "high95", "sampled_change"):
                self.assertAlmostEqual(row[name], expected)

    def test_cli_cpu_end_to_end_and_rejects_stale_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["softening", "--quick", "--backend", "cpu",
                                       "--output", tmp, "--realizations", "3"]), 0)
            raw = read(out / "clouds.csv")
            self.assertEqual(len(raw), 2 * 3 * len(POLICIES))
            self.assertEqual(len(read(out / "comparison.csv")), 2 * 4 * len(POLICIES))
            with self.assertRaisesRegex(ValueError, "empty"):
                run(out, quick=True)
            from celestial_waltz.study_figures import _load
            (out / "policies.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                _load(out, "study.json", ["policies.csv"])

    def test_reconstruct_each_published_mean_from_clouds(self):
        raw = read(DATA / "clouds.csv")
        for row in read(DATA / "comparison.csv"):
            group = [r for r in raw if r["n"] == row["n"] and r["policy"] == row["policy"]]
            self.assertEqual(len(group), 512)
            region = row["region"]
            if region == "global":
                values = [.2 * float(r["inner"]) + .6 * float(r["middle"]) + .2 * float(r["outer"])
                          for r in group]
            else:
                values = [float(r[region]) for r in group]
            self.assertAlmostEqual(np.mean(values), float(row["sampled_mse"]), places=14)
            self.assertAlmostEqual(np.std(values, ddof=1) / np.sqrt(len(group)), float(row["se"]), places=14)
