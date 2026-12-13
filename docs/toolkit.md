# Simulation toolkit

[Project overview](../README.md) · [Setup](#install-the-cpu-core-and-optional-plotting) · [Python example](#run-a-seeded-simulation) · [Tests](#development)

Use `simulate` to choose a force solver and integrator in the [CPU simulator](../nbody.py).
Use `encounter` to follow the two clusters shown in the README. It fixes
the integrator and initial geometry so you can compare runs at the same
times. Run `python -m celestial_waltz --help` to list all commands.

| Task | Command | Installation from the repository root |
|---|---|---|
| [Check an orbit](#verify-a-circular-binary) or [run a simulation](#run-a-seeded-simulation) | `validate`, `simulate` | `python -m pip install -e .` |
| [Compare the CPU solvers](#measure-cpu-accuracy-and-runtime) and plot the results | `benchmark --plot` | `python -m pip install -e ".[plot]"` |
| [Estimate force errors](force-resolution.md#cpu-predictions-and-a-small-particle-check) or [redraw the saved figures](figure-guide.md#redraw-existing-results) | `softening`, `study-figures`, `plate` | `python -m pip install -e ".[study,plot]"` |
| [Make a small movie on the CPU](encounter.md#make-a-small-movie-on-the-cpu) | `encounter`, then `film` | `python -m pip install -e ".[film]"` |
| [Run the full encounter](encounter.md#run-the-full-experiment-on-cuda) or [time the CUDA kernel](cuda.md#run-and-inspect) | `encounter --backend cuda`, `cuda-benchmark` | `python -m pip install -e ".[cuda,film]"` |

The `cuda` extra uses CuPy to compile the [CUDA C++ kernel](../celestial_waltz/gravity.cu).
The `gpu` extra installs the separate [PyTorch solver](#optional-visualization-and-tensors).
The published encounter and GPU benchmarks use the CuPy implementation.

## Install the CPU core and optional plotting

Use Python 3.10 or later. Run the commands for your platform from the
repository root.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[plot]"
.\.venv\Scripts\celestial-waltz.exe validate --plot
```

**Linux or macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[plot]'
.venv/bin/celestial-waltz validate --plot
```

The `plot` extra is optional. `pip install -e .` installs the dependency-free
CPU core. Validation without `--plot` still writes all numerical results.
For the shorter commands below, [activate the environment](numerical-methods.md#setup)
or use the same executable paths as above. From a checkout, the core
commands also work as `python -m celestial_waltz ...` without installation.

## Verify a circular binary

![Analytic two-body validation](../examples/validation/validation.png)

Leapfrog and RK4 are compared against an analytic orbit. Reference slopes
are guides. Exact zeros are omitted on logarithmic axes.
[Numerical methods](numerical-methods.md) · [Caption](../examples/validation/validation.caption.txt) · [Vector PDF](../examples/validation/validation.pdf) · [Experiment data](../examples/validation/report.json)

```bash
celestial-waltz validate --output results/two-body --plot
```

This evolves an equal-mass circular binary for three orbits at 64, 128, 256,
512 and 1,024 steps per orbit. It estimates the convergence order of leapfrog
and RK4 from the final position error at each resolution. The three finest
runs for each method must also pass the energy and momentum checks. A failing
check returns a nonzero exit status.

Outputs include `report.json`, `convergence.csv`, and raw trajectories at the
finest resolution. With `--plot`, the command also writes PDF, SVG, and 600 dpi
PNG figures, a standalone caption, and a figure provenance manifest. Use
a fresh output directory for each experiment to keep previous runs intact.

## Run a seeded simulation

```bash
celestial-waltz simulate --initial plummer --particles 100 --steps 100 --dt 0.001 --seed 42 --mode bh --integrator leapfrog --output results/simulation.json
```

The JSON file contains configuration, final particle states, package/Python
versions, and conservation diagnostics. Reusing a seed reproduces the initial
conditions. Wall-clock timings vary. `--particles` is the count **per galaxy**
when `--initial two_galaxies` is selected.

```python
from celestial_waltz import BarnesHutSimulation, Particle

sim = BarnesHutSimulation(
    particles=[
        Particle(-0.5, 0, 0, 0, -0.5, 0, mass=0.5),
        Particle(0.5, 0, 0, 0, 0.5, 0, mass=0.5),
    ],
    dt=0.01, eps=0, mode="direct", integrator="leapfrog",
)
diagnostics = sim.run(1000, verbose=False)
print(sim.particles[0])
print(diagnostics["relative_energy_error"])
```

This pair starts one unit apart with total mass one. The example uses
unsoftened gravity (`eps=0`) and reports the change in energy between the
start and end of the run. The [orbit check](numerical-methods.md#supply-your-own-particles)
also tracks the largest error along the way. The simulator copies the
supplied particles, so you can reuse them for another run.
Legacy imports such as `from nbody import BarnesHutSimulation` continue to work.
The installed package exposes [benchmarking](../celestial_waltz/benchmark.py),
[recording](../celestial_waltz/recorder.py) and the
[PyTorch solver](../celestial_waltz/gpu_sim.py) as `celestial_waltz.benchmark`,
`celestial_waltz.recorder` and `celestial_waltz.gpu_sim`. The short script
names remain available in a source checkout.

## Measure CPU accuracy and runtime

```bash
celestial-waltz benchmark --counts 32 64 128 256 512 1024 2048 4096 --repeats 5 --seed 42 --theta 0.5 --output results/benchmark --plot
```

Both solvers receive the same seeded positions and masses. Total mass stays
fixed as particle count changes. The benchmark measures **acceleration
evaluation**, including tree construction, and records repeated timings and
force error against direct summation. It excludes integration, rendering, and
GPU execution. Raw timings and environment metadata are saved for inspection.
Vary `--theta` to study accuracy versus cost. For a quick check, shorten
the particle list to `--counts 32 64 128`.

![CPU force-evaluation runtime and accuracy](../examples/force-benchmark/benchmark.png)

**When does the tree pay off?** On the Intel Core i7-14650HX laptop, direct
summation had the lower median through 1,024 particles. Barnes–Hut was faster
at 2,048 and 4,096. Each size used one set of positions. The bars span the
middle half of five timings per solver on that set. The second panel shows
its Barnes–Hut force error relative to direct summation. See the
[timing table](numerical-methods.md#force-accuracy-and-timing-experiment),
[full caption](../examples/force-benchmark/benchmark.caption.txt),
[vector PDF](../examples/force-benchmark/benchmark.pdf), and
[raw timings](../examples/force-benchmark/raw_timings.csv).

## Scientific figures

This command redraws the two experiments from their saved measurements.

```bash
celestial-waltz figures --validation examples/validation --benchmark examples/force-benchmark --output results/figures
```

The separate output directory preserves the original figures. Rendering
preserves the CSV and JSON measurements and their solver
identity. Each figure manifest records source-file hashes, rendering-code
hashes, physical dimensions, and the plotting environment.

The shared house style uses fixed journal-scale dimensions, mathematical
labels, restrained colors, and distinct markers and line patterns. PDF embeds
fonts, SVG retains editable text and PNG is exported at 600 dpi. Captions state
the model, parameters, normalization, aggregation, and limitations. The
[figure guide](figure-guide.md) explains the design and how to adapt it to
a specific journal's requirements.

## Model and scope

- Units are dimensionless with **G = 1**. A conversion to years requires a
  choice of physical mass and length scales.
- Both CPU solvers use the same Plummer-softened interaction. `eps=0` selects
  unsoftened gravity. Coincident particles then raise an error.
- Barnes–Hut uses cell width divided by unsoftened distance for its opening
  criterion. `theta=0` opens every internal node. Nodes containing the target
  are opened to avoid including its own mass in an approximation.
- Leapfrog is the default. The legacy `euler` option is **symplectic Euler
  (kick then drift)**, and `rk4` is classical fourth-order Runge–Kutta.
- The CLI defaults to `plummer`, which samples the isotropic continuum Plummer
  distribution in positions and velocities. Finite sampling and softened forces
  limit the accuracy of this equilibrium approximation. Generated particles
  have mass one, so total mass grows with N.
- The spiral, legacy `kuzmin` and two-galaxy generators supply **illustrative
  initial states**. Their equilibrium has not been validated. The historical
  `kuzmin` initializer samples exponential radii.
- Approximate tree forces do not guarantee exact momentum conservation.
  Direct two-body verification does not validate arbitrary galaxy trajectories,
  close encounters, or scientific conclusions about real galaxies.

The [physics verification report](physics-verification.md) explains the
force–potential consistency checks, eccentric unequal-mass Kepler tests,
conservation and symmetry checks, Plummer sampling, and supported physical scope.

## Optional visualization and tensors

Launch the original Tkinter viewer from the source checkout.

```bash
python galaxy_gui.py
```

The [figure guide](figure-guide.md) includes four CPU illustrations with
full and magnified views. The [original animation](../images/galaxy_collision_big.gif)
uses a rotating camera. Use the [measured encounter](encounter.md) to inspect
fixed-scale motion and diagnostics.

Install the experimental tensor backend with `python -m pip install -e ".[gpu]"`.
This small example uses PyTorch on CPU. For CUDA, use a compatible PyTorch
build and change `--device cpu` to `--device cuda`.

```bash
python -m celestial_waltz.gpu_sim --particles 32 --iterations 2 --seed 42 --mode bh --device cpu
```

Its direct solver allocates quadratic pairwise tensors. Its tree traverses Python
objects, so GPU use alone does not imply a speedup. Optional tests compare tensor
and reference calculations on CPU. The [tiled GPU benchmark](cuda.md) uses
the separate CuPy backend and custom CUDA C++ code.

## Development

```bash
python -m unittest discover -s tests -v
```

Tests cover analytic forces, conservation, timestep convergence, tree agreement,
unequal-mass eccentric orbits, multiscale separations, Plummer distribution
moments, collision centers, seeded runs, CLI output, and benchmarks.
New tests cover exact force moments, quadrature refinement, shell budgets,
paired resampling, published means, CUDA tile boundaries and cancellation.
Figure tests check physical export sizes, median/IQR calculations, preservation
of raw measurements, and plotting-state isolation. Film tests check decoded
frames and the measured encounter. Optional tests skip when their dependencies
are absent. [GitHub Actions](../.github/workflows/tests.yml) runs the core
suite on Windows and Linux with Python 3.10 through 3.13. Separate jobs test
PyTorch on CPU, redraw scientific figures, check the installed CLI outside
the checkout and compile the four CUDA precision variants to PTX with NVRTC.
Running the kernels and comparing their numerical results requires NVIDIA hardware.

See [CONTRIBUTING.md](../CONTRIBUTING.md) and [CHANGELOG.md](../CHANGELOG.md).
This project uses the [MIT license](../LICENSE).
