import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from celestial_waltz.cli import main
from celestial_waltz.validation import generate_report, orbit_experiment


class TestExperiments(unittest.TestCase):
    def test_seeded_cli_serializes_repeatable_states(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"run-{index}.json" for index in range(2)]
            for path in paths:
                with contextlib.redirect_stdout(io.StringIO()):
                    code = main(["simulate", "--particles", "8", "--steps", "3",
                                 "--seed", "42", "--mode", "direct", "--output", str(path)])
                self.assertEqual(code, 0)
            first, second = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
            self.assertEqual(first["particles"], second["particles"])
            self.assertEqual(first["config"], second["config"])
            self.assertEqual(first["config"]["seed"], 42)
            self.assertEqual(first["config"]["initial"], "plummer")
            self.assertEqual(len(first["particles"]), 8)
            self.assertIn("diagnostics", first)

    def test_optional_commands_explain_missing_dependencies(self):
        missing = ModuleNotFoundError("No module named 'numpy'", name="numpy")
        with patch("celestial_waltz.cli.import_module", side_effect=missing):
            for command, dependencies in (("encounter", "study"), ("film", "film"),
                                          ("trajectory-precision", "cuda"), ("plate", "study,plot")):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    self.assertEqual(main([command, "--help"]), 0)
                self.assertIn(f'.[{dependencies}]', output.getvalue())
                self.assertIn(f'celestial-waltz[{dependencies}] @ git+', output.getvalue())
            error = io.StringIO()
            with contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
                main(["encounter", "--backend", "cuda"])
            self.assertIn(".[cuda]", error.getvalue())

    def test_invalid_simulation_does_not_write_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "invalid.json"
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(["simulate", "--dt", "0", "--output", str(output)])
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(output.exists())

    def test_validation_has_raw_data_and_passes_physical_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            report = generate_report(directory, orbits=1)
            self.assertTrue(report["passed"], report["checks"])
            self.assertEqual(len(report["experiments"]), 10)
            self.assertEqual(report["problem"]["steps_per_orbit"], [64, 128, 256, 512, 1024])
            self.assertEqual(report["acceptance_criteria"]["invariants_evaluated_at_steps_per_orbit"],
                             [256, 512, 1024])
            for name in ("report.json", "convergence.csv", "leapfrog_trajectory.csv", "rk4_trajectory.csv"):
                self.assertTrue((Path(directory) / name).is_file())
            for name in ("leapfrog", "rk4"):
                self.assertEqual(len(report["observed_orders"][name]), 4)
                with (Path(directory) / f"{name}_trajectory.csv").open(newline="", encoding="utf-8") as f:
                    trajectory = list(csv.DictReader(f))
                self.assertEqual(len(trajectory), 1025)
                finest = next(r for r in report["experiments"]
                              if r["integrator"] == name and r["steps_per_orbit"] == 1024)
                self.assertEqual(float(trajectory[-1]["position_error"]), finest["final_position_error"])
            self.assertAlmostEqual(report["observed_orders"]["leapfrog"][-1], 2.0, delta=0.1)
            self.assertAlmostEqual(report["observed_orders"]["rk4"][-1], 4.0, delta=0.2)

    def test_finer_runs_cannot_hide_a_conservation_regression(self):
        def inject_drift(method, steps, orbits):
            summary, rows = orbit_experiment(method, steps, orbits)
            if method == "leapfrog" and steps == 256:
                summary["max_relative_energy_error"] = 1e-3
            return summary, rows

        with tempfile.TemporaryDirectory() as directory:
            with patch("celestial_waltz.validation.orbit_experiment", side_effect=inject_drift):
                report = generate_report(directory, orbits=1)
            self.assertFalse(report["passed"])
            self.assertEqual([k for k, ok in report["checks"].items() if not ok], ["leapfrog_energy"])

    def test_analytic_start_and_orbit_period(self):
        summary, rows = orbit_experiment("rk4", 256, 1)
        self.assertEqual(rows[0]["position_error"], 0.0)
        self.assertLess(summary["final_position_error"], 1e-6)
        self.assertAlmostEqual(rows[-1]["analytic_x"], -0.5)
        self.assertAlmostEqual(rows[-1]["analytic_y"], 0.0)

    def test_validation_cli_returns_failure_when_checks_fail(self):
        with patch("celestial_waltz.validation.generate_report", return_value={"passed": False}):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["validate"]), 1)


if __name__ == "__main__":
    unittest.main()
