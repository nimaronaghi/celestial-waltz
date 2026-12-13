# Contributing

Use Python 3.10 or newer and a virtual environment. Install with
`python -m pip install -e .`; add `.[plot]` for figures or `.[gpu]` for tensor tests.

Before proposing a change:

1. Run `python -m unittest discover -s tests -v`.
2. Run `python -m celestial_waltz validate --output results/two-body`.
3. For numerical changes, state the assumptions and demonstrate an analytic
   result, convergence, or agreement with an independent reference.
4. For optimizations, preserve the input fixture, report accuracy and repeated
   raw timings, and distinguish setup, transfer, and computation costs.

Prefer physical invariants, known solutions, boundary cases and reproducibility
over tests that only check execution. Do not assert wall-clock speed thresholds.
Document optional dependencies and hardware needed for checks you could not run.

For changes to field estimation, install `.[study,plot]` and run
`celestial-waltz softening --quick --backend cpu --output results/check` in
a fresh directory. On a CUDA machine also test the installed wheel outside
the checkout. Include partial source and target tiles and unequal masses.
Keep experiment manifests paired with their original data. See the
[study](docs/force-resolution.md) and [benchmark protocol](docs/cuda.md).

Issues should include versions, full configuration and seed, a reproduction
command, expected behavior, and observed result. Pull requests should explain
the problem, design choice, and validation. Keep changes focused; exclude large
datasets and virtual environments from Git.
