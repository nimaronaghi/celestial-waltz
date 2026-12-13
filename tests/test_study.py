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
    def test_rounding_check_uses_same_fixtures_and_cuda_errors(self):
        base = ROOT / "examples" / "cuda"
        manifest = base / "benchmark.json"
        fixtures = json.loads(manifest.read_text(encoding="utf-8"))["fixture_sha256"]
        reference = {(r["n"], r["mode"]): float(r["relative_l2"])
                     for r in read(base / "accuracy.csv")}
        rows = read(base / "input_rounding.csv")
        self.assertEqual([r["n"] for r in rows], ["4096", "16384"])
        for row in rows:
            n = row["n"]
            self.assertEqual(row["fixture_sha256"], fixtures[n])
            for key, path in (("script_sha256", base / "input_rounding.py"),
                              ("benchmark_sha256", manifest)):
                self.assertEqual(row[key], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(float(row["mixed"]), reference[n, "mixed"])
            self.assertEqual(float(row["cuda_fp64"]), reference[n, "float64"])
            # The signed vector errors sum. Their norms obey both triangle bounds.
            inputs, residual, total = (float(row[key]) for key in
                                       ("both_eps2_32", "mixed_minus_both_eps2_32", "mixed"))
            self.assertLessEqual(abs(inputs - residual), total)
            self.assertLessEqual(total, inputs + residual)

    def test_replication_uses_same_theory_and_independent_draws(self):
        directory = DATA / "replication"
        original, repeat = (json.loads((p / "study.json").read_text(encoding="utf-8"))
                            for p in (DATA, directory))
        for key in ("counts", "nodes", "source_sha256", "principal_tail", "precision",
                    "steps_per_octave", "realizations", "probes_per_shell", "bootstraps"):
            self.assertEqual(original[key], repeat[key])
        self.assertNotEqual(original["seed"], repeat["seed"])
        for name in ("policies.csv", "moments.csv", "refinement.csv"):
            self.assertEqual((DATA / name).read_bytes(), (directory / name).read_bytes())
        self.assertNotEqual(original["data_sha256"]["clouds.csv"], repeat["data_sha256"]["clouds.csv"])
        for base, expected in ((DATA, 12), (directory, 1)):
            rows = [r for r in read(base / "comparison.csv") if r["policy"] != "global"]
            self.assertEqual(len(rows), 100)
            misses = [r for r in rows if not float(r["low95"]) <=
                      float(r["predicted_change"]) <= float(r["high95"])]
            self.assertEqual(len(misses), expected)
            if base == directory:
                self.assertEqual((misses[0]["n"], misses[0]["region"], misses[0]["policy"]),
                                 ("4096", "middle", "outer"))

    def test_measurement_integrity_and_complete_gpu_repeats(self):
        for subdir, manifest in (("softening", "study.json"),
                                 ("softening/replication", "study.json"),
                                 ("cuda", "benchmark.json")):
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
    def test_paired_budget_intervals_from_raw_clouds(self):
        for directory, seed in ((DATA, 1729), (DATA / "replication", 1730)):
            report = json.loads((directory / "study.json").read_text(encoding="utf-8"))
            self.assertEqual(report["seed"], seed)
            self.assertEqual(report["realizations"], 512)
            self.assertEqual(report["bootstraps"], 4096)
            raw = read(directory / "clouds.csv")
            for row in read(directory / "comparison.csv"):
                if row["policy"] != "budget5" or row["region"] not in ("outer", "global"):
                    continue
                def series(policy):
                    rows = [r for r in raw if r["n"] == row["n"] and r["policy"] == policy]
                    self.assertEqual([int(r["cloud"]) for r in rows], list(range(512)))
                    values = np.array([[float(r[k]) for k in ("inner", "middle", "outer")]
                                       for r in rows])
                    return values[:, 2] if row["region"] == "outer" else values @ [.2, .6, .2]

                base, alt = series("global"), series("budget5")
                rng = np.random.default_rng([seed, int(row["n"]), 0xB007])
                draws = rng.integers(512, size=(4096, 512))
                differences = alt[draws].mean(axis=1) / base[draws].mean(axis=1) - 1
                expected = [float(row["low95"]), float(row["high95"])]
                np.testing.assert_allclose(np.percentile(differences, [2.5, 97.5]), expected,
                                           rtol=0, atol=2e-14)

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
        for directory in (DATA, DATA / "replication"):
            self._check_means(directory)

    def _check_means(self, directory):
        raw = read(directory / "clouds.csv")
        for row in read(directory / "comparison.csv"):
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
