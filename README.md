# Celestial Waltz

[![Tests](https://github.com/nimaronaghi/celestial-waltz/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/nimaronaghi/celestial-waltz/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-21638b)](pyproject.toml)
[![CUDA C++](https://img.shields.io/badge/CUDA-C%2B%2B-38744b)](celestial_waltz/gravity.cu)
[![MIT license](https://img.shields.io/badge/license-MIT-526274)](LICENSE)

**How accurately can a finite set of particles reproduce a smooth gravitational field?**
Celestial Waltz is a Python and CUDA C++ toolkit for testing Newtonian gravity.
It pairs analytic solutions and independent CPU calculations with measured GPU
performance, from a two-body orbit to ensembles of 65,536 particles.

[One-page overview (PDF)](docs/Celestial-Waltz.pdf) · [Research findings](docs/force-resolution.md) · [GPU engineering](docs/cuda.md) · [Literature review](docs/literature/README.md) · [Quick start](#quick-start)

![A Plummer particle cloud and the change in local squared acceleration error with stronger softening](examples/softening/profile.png)

*Left, one simulated cloud. Right, the predicted change in mean squared acceleration
error when the softening length rises from 0.05227 to 0.06133 scale radii.
The improvement at the center and in the outskirts comes at a cost in between.*
[Radial data](examples/softening/radial.csv) · [Figure code](celestial_waltz/profile.py)

## Finding · The whole-sphere average hides the outskirts

Gravitational softening limits how strongly a nearby particle influences the
computed force. Too little leaves a noisy estimate. Too much distorts the
underlying field. A single length chosen to minimize the average squared
error can give little weight to the weak field in the outskirts.

At **65,536 particles**, the outer fifth by mass contributed only **0.19%**
of the globally minimized error. Allowing up to 5% more expected error
across the sphere lets us choose a length that better protects each region.
The calculation predicts **13.44% less outer mean squared error** at a
**4.88% global cost**. A direct CUDA check on 512 independent clouds
measured **13.32% less** and **4.77% more**, respectively.

![Expected shell penalties and independent GPU estimates with paired uncertainty intervals](examples/softening/resolution.png)

The full experiment covers five particle counts, 2,560 clouds and
**102.98 billion** probe–source interactions. The 5% limit is an ensemble
criterion. Individual clouds can exceed it. These results describe static
force recovery in an idealized Plummer sphere. Long-term stability requires
a separate dynamical test.

[Derivation and uncertainty](docs/force-resolution.md) · [Quadrature code](celestial_waltz/softening.py) · [Raw measurements](examples/softening/clouds.csv) · [Prior work](docs/literature/softening.md)

## GPU engineering · Accuracy at a measured cost

The [CUDA kernel](celestial_waltz/gravity.cu) reuses shared-memory tiles of
128 sources. Each thread accumulates one target's acceleration, avoiding
an entire matrix of particle pairs. The [Python interface](celestial_waltz/fields.py)
supports independent probes, particle targets, multiple softening lengths
and batches of independent systems.

| Question | Result on an RTX 5060 Laptop GPU |
|---|---|
| What does compensated summation buy? | At 32,768 particles, **54.9× lower relative error** than plain FP32 at **1.64×** the median kernel time. |
| What fits in memory? | At that size the FP32 input and output arrays occupy **1.25 MiB**. A full displacement tensor alone would occupy **12 GiB**. |
| Does double precision agree across devices? | At 4,096 particles, relative error was **1.84 × 10⁻¹⁵** against blocked NumPy FP64. Median time including transfers was **4.15 ms** versus **421.80 ms** for that CPU implementation. |

![CUDA performance and all-target accuracy across four precision modes](examples/cuda/precision.png)

Each point uses one matched snapshot. Timing bars show the interquartile
range of nine repeats. Variability was largest at 32,768 particles.
The benchmark times force evaluation only. The scientific ensemble used FP64.

[Protocol and hardware](docs/cuda.md) · [Raw timings](examples/cuda/timings.csv) · [Accuracy](examples/cuda/accuracy.csv) · [GPU tests](tests/test_fields.py)

## Quick start

From a checkout, use Python 3.10+ in an activated virtual environment.
The following commands run a small CPU study and redraw both published
figures from the saved measurements. No graphics card is needed.

```bash
python -m pip install -e ".[study,plot]"
celestial-waltz softening --quick --backend cpu --output results/smoke
celestial-waltz study-figures --study examples/softening --cuda examples/cuda --output results/figures
```

For the full study on a compatible NVIDIA GPU, use a fresh environment
and empty output directories.

```bash
python -m pip install -e ".[cuda,plot]"
celestial-waltz softening --backend cuda --output results/ensemble
celestial-waltz cuda-benchmark --output results/cuda
celestial-waltz study-figures --study results/ensemble --cuda results/cuda
```

The [reproduction guide](docs/force-resolution.md#reproduce-or-extend-the-experiment)
also covers theory-only runs. The original PyTorch backend remains available
through the separate `gpu` extra.

## Simulation toolkit

The standard-library CPU core includes direct summation, a Barnes–Hut
octree, leapfrog, symplectic Euler and RK4. The [physics verification
report](docs/physics-verification.md) covers analytic orbits, force–potential
consistency, conservation and initial-condition sampling.

### Install the CPU core and optional plotting

Python 3.10 or later is required. From this repository on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[plot]"
.\.venv\Scripts\celestial-waltz.exe validate --plot
```

On Linux or macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[plot]'
.venv/bin/celestial-waltz validate --plot
```

The `plot` extra is optional. `pip install -e .` installs the dependency-free
CPU core; validation without `--plot` still writes all numerical results.
After activating the environment, the commands below are available directly.
They also work as `python -m celestial_waltz ...`.

### Verify a circular binary

![Analytic two-body validation](examples/validation/validation.png)

Leapfrog and RK4 are compared against an analytic orbit. Reference slopes
are guides. Exact zeros are omitted on logarithmic axes.
[Numerical methods](docs/numerical-methods.md) · [Caption](examples/validation/validation.caption.txt) · [Vector PDF](examples/validation/validation.pdf) · [Experiment data](examples/validation/report.json)

```bash
celestial-waltz validate --output results/two-body --plot
```

This evolves an equal-mass circular binary for three orbits at 64, 128, and 256
steps per orbit. It compares numerical trajectories with the analytic orbit,
measures energy and momentum errors, and estimates the convergence order of
leapfrog and RK4. A failing check returns a nonzero exit status.

Outputs include `report.json`, `convergence.csv`, and raw trajectories at the
finest resolution. With `--plot`, the command also writes PDF, SVG, and 600 dpi
PNG figures, a standalone caption, and a figure provenance manifest. To run a
new experiment and replace the checked-in measurements:

```bash
celestial-waltz validate --output examples/validation --plot
```

### Run a seeded simulation

```bash
celestial-waltz simulate --particles 100 --steps 100 --seed 42 --mode bh --integrator leapfrog --output results/simulation.json
```

The JSON file contains configuration, final particle states, package/Python
versions, and conservation diagnostics. Reusing a seed reproduces the initial
conditions; wall-clock timings vary. `--particles` is the count **per galaxy**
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
```

Supplied particles are copied so an experiment does not modify its input fixture.
Legacy imports such as `from nbody import BarnesHutSimulation` continue to work.

### Measure CPU accuracy and runtime

```bash
celestial-waltz benchmark --counts 32 64 128 256 --repeats 5 --seed 42 --theta 0.5 --output results/benchmark --plot
```

Both solvers receive the same seeded positions and masses. Total mass stays
fixed as particle count changes. The benchmark measures **acceleration
evaluation**, including tree construction, and records repeated timings and
force error against direct summation. It excludes integration, rendering, and
GPU execution. Raw timings and environment metadata are saved for inspection.
Vary `--theta` to study accuracy versus cost. Small systems may favor direct
summation; no speedup is assumed. `python benchmark.py` also works.

![CPU force-evaluation runtime and accuracy](examples/force-benchmark/benchmark.png)

**CPU force-evaluation cost and accuracy.** Runtime markers show
medians and bars span the 25th–75th percentiles of repeated timings. These bars
describe execution variability. The second panel shows deterministic force
error relative to direct summation. Direct summation is faster for these small
recorded systems; no asymptotic speedup is inferred. See the
[full caption](examples/force-benchmark/benchmark.caption.txt),
[vector PDF](examples/force-benchmark/benchmark.pdf), and
[raw timings](examples/force-benchmark/raw_timings.csv).

## Scientific figures

Regenerate figures from saved measurements without rerunning either experiment:

```bash
celestial-waltz figures --validation examples/validation --benchmark examples/force-benchmark
```

Add `--output results/figures` to put the new exports in a separate directory.
Rendering preserves the original CSV/JSON measurements and their solver
identity. Each figure manifest records source-file hashes, rendering-code
hashes, physical dimensions, and the plotting environment.

The shared house style uses fixed journal-scale dimensions, mathematical
labels, restrained colors, and distinct markers and line patterns. PDF embeds
fonts; SVG retains editable text; PNG is exported at 600 dpi. Captions state
the model, parameters, normalization, aggregation, and limitations. The
[figure guide](docs/figure-guide.md) explains the design and how to adapt it to
a specific journal's requirements.

## Model and scope

- Units are dimensionless with **G = 1**. Time is not automatically in Myr.
- Both CPU solvers use the same Plummer-softened interaction. `eps=0` selects
  unsoftened gravity; coincident particles then raise an error.
- Barnes–Hut uses cell width divided by unsoftened distance for its opening
  criterion. `theta=0` opens every internal node. Nodes containing the target
  are opened to avoid including its own mass in an approximation.
- Leapfrog is the default. The legacy `euler` option is **symplectic Euler
  (kick then drift)**, and `rk4` is classical fourth-order Runge–Kutta.
- The `plummer` initializer samples the isotropic continuum Plummer distribution
  in positions and velocities. A finite sample with softened forces is not an
  exact equilibrium. Generated particles have mass one, so total mass grows with N.
- Spiral, legacy `kuzmin`, and two-galaxy generators are **illustrative initial
  states**, not validated equilibrium galaxy models.
  `kuzmin` retains its historical API name but samples exponential radii
  rather than the analytic Kuzmin distribution.
- Approximate tree forces do not guarantee exact momentum conservation.
  Direct two-body verification does not validate arbitrary galaxy trajectories,
  close encounters, or scientific conclusions about real galaxies.

The [physics verification report](docs/physics-verification.md) explains the
force–potential consistency checks, eccentric unequal-mass Kepler tests,
conservation and symmetry checks, Plummer sampling, and supported physical scope.

## Optional visualization and tensors

The original Tkinter viewer is available from the source checkout:

```bash
python galaxy_gui.py
```

Historical galaxy images and animation scripts remain as illustrations. They
are not evidence of the corrected solver's accuracy.

The experimental tensor backend requires PyTorch (`pip install -e '.[gpu]'`;
choose an appropriate PyTorch build for CUDA). A modest demonstration is:

```bash
python gpu_sim.py --particles 1000 --iterations 100 --mode bh
```

Its direct solver allocates quadratic pairwise tensors. Its tree traverses Python
objects, so GPU use alone does not imply a speedup. Optional tests compare tensor
and reference calculations on CPU; actual CUDA execution requires suitable hardware.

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
of raw measurements, and plotting-state isolation. Tensor and figure tests skip
when their optional dependencies are absent. GitHub Actions runs Windows/Linux
on Python 3.10/3.12 with separate PyTorch CPU and scientific figure jobs.
Actual CUDA tests require local NVIDIA hardware. Hosted CI checks the CPU
reference, packaged CUDA source and replay of saved GPU measurements.

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).
This project uses the [MIT license](LICENSE).
