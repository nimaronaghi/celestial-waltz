# Celestial Waltz

[![Tests](https://github.com/nimaronaghi/celestial-waltz/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/nimaronaghi/celestial-waltz/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-21638b)](pyproject.toml)
[![CUDA C++](https://img.shields.io/badge/CUDA-C%2B%2B-38744b)](celestial_waltz/gravity.cu)
[![MIT license](https://img.shields.io/badge/license-MIT-526274)](LICENSE)

**A gravitational N-body simulator built with Python and CUDA C++.**
Watch two clusters pass through each other, then measure how much the timestep
and the GPU's arithmetic change the result. The project pairs a Python reference
solver with custom CUDA kernels, reproducible experiments and automated tests.

[One-page overview (PDF)](docs/Celestial-Waltz.pdf) · [Simulation walkthrough](docs/encounter.md) · [Scientific figures](docs/figure-guide.md) · [Research](docs/force-resolution.md) · [GPU benchmarks](docs/cuda.md) · [Quick start](#quick-start)

[![Blue and gold particle clouds approach, overlap and separate in a fixed wide-angle view](examples/cluster-passage/preview.webp)](https://raw.githubusercontent.com/nimaronaghi/celestial-waltz/main/examples/cluster-passage/passage.mp4)

**Two clusters, 16,384 particles.** Each color follows the same particles
throughout the run. The bar spans two scale radii. In the [annotated
view](docs/encounter.md), a circle and square mark each group's center of
mass. The graph tracks their three-dimensional separation, including
particles that leave the picture.

[Download wide-screen movie (12 s, 18 MB)](https://raw.githubusercontent.com/nimaronaghi/celestial-waltz/main/examples/cluster-passage/passage.mp4) · [Download annotated movie (1080p, 14 MB)](https://raw.githubusercontent.com/nimaronaghi/celestial-waltz/main/examples/encounter/encounter.mp4) · [Three snapshots](examples/cluster-passage/sequence.png) · [Frame data](examples/encounter/diagnostics.csv)

## How much does the timestep change the movie?

The clouds approach from 10.53 scale radii apart to a sampled minimum of
**1.79**, then separate to **8.09** by the end of the movie. Halving the
timestep reduced peak sampled energy error by a factor of four. The two
measurements of center separation differed by less than 0.00016 scale
radii at every frame.

**What happens after the movie?** The groups turn back. At time 122, their
inner regions pass within one scale radius of each other again, while the
centers of all the original particles are still about eight radii apart.
Distant particles pull the averages away from the dense centers. All three
timesteps show that contrast, though individual particle paths diverge.

[Follow the encounter to time 150](docs/encounter.md#beyond-the-film) · [During the movie (PDF)](examples/encounter/snapshots.pdf) · [After the movie (PDF)](examples/encounter/return.pdf) · [Particle data](examples/encounter/checks/)

| Implementation | How it is checked |
|---|---|
| [Leapfrog evolution](celestial_waltz/encounter.py) with GPU forces and CPU state updates | [Three timesteps](docs/encounter.md#numerical-checks), a softened circular orbit and an independent direct solver |
| [CUDA C++ kernel](celestial_waltz/gravity.cu) with shared-memory tiles and four precision modes | [All-target comparison](examples/cuda/accuracy.csv) against blocked NumPy FP64 |
| [CPU simulator](nbody.py) with direct gravity, Barnes–Hut, leapfrog and RK4 | [Analytic orbits, symmetry, conservation and convergence tests](docs/physics-verification.md) |
| [Rendering pipeline](celestial_waltz/film.py) with a fixed camera and data overlays | [Checksums, centroid reconstruction and frame decoding](tests/test_film.py) |

**Keeping close pairs distinct.** Two particles in a [tree regression test](tests/test_physics.py)
are only 10⁻⁷ units apart, with a third 10¹⁰ units away. Shifting the origin
to build the tree can round the close pair to the same location. The solver
keeps the original coordinates for pair forces.

**When does the tree pay off?** In this [CPU benchmark](docs/numerical-methods.md#force-accuracy-and-timing-experiment),
direct summation was faster through 1,024 particles. Barnes–Hut was faster at
2,048 and 4,096. The crossover depends on the particle distribution, tree
opening criterion and machine.

## GPU performance and precision

**Does more accurate summation change the motion?** Four replays of the
16,384-particle encounter vary only how the GPU computes forces. All
position and velocity updates stay in double precision (FP64).
Kahan summation carries a rounding correction into the next addition.
It reduced the final root mean square position difference from the
double-precision replay by a factor of **6.36** compared with ordinary
single precision. At the last frame, halving the timestep
from 1/48 to 1/96 changed positions about **102 times more** than switching
from double to ordinary single precision for forces.

[Trajectory comparison](docs/encounter.md#how-much-does-gpu-precision-matter) · [All four replays](examples/encounter/checks/trajectory-precision.csv)

The direct kernel loads 128 source particles at a time. Each thread sums
one target's acceleration without materializing an entire matrix of pairs.
At 32,768 particles the FP32 input and output arrays occupy **1.25 MiB**.
A displacement tensor alone would take **12 GiB**. The [replay code](celestial_waltz/replay_field.py)
keeps mass and softening on the GPU, reuses its buffers and uploads
positions once per force evaluation.

On a separate 16,384-particle benchmark on an RTX 5060 Laptop GPU,
compensated FP32 summation reduced relative force error by a factor of
**36.1** at **1.45×** the median kernel time.
At 4,096 particles, an FP64 force call including transfers took **4.15 ms**
versus **421.80 ms** for this project's blocked NumPy FP64 implementation.
These medians measure force calls. A complete simulation also pays for
integration, diagnostics and storage.

![Performance and agreement with the CPU reference across four CUDA modes](examples/cuda/precision.png)

Through 16,384 particles, bars in panel (a) span the middle half of nine
repeats on one snapshot per size. At 32,768, [timings shifted sharply during the run](docs/cuda.md#timing-shift-within-the-largest-fixture).
Open and filled symbols show the early and late medians separately.

[Measurement protocol](docs/cuda.md) · [Raw timings](examples/cuda/timings.csv) · [GPU literature](docs/literature/gpu.md)

## What the average misses

A nearby particle can dominate a force estimate. Softening reduces that
noise but distorts the average field. A separate **static** experiment
asks how to pick a single softening length for a smooth Plummer sphere
when accuracy in the outskirts matters. We compare the estimate with the
known gravitational field at independently drawn test points. The errors
on the particles that generate the field follow a [different formula](docs/literature/softening.md).

![Absolute and percentage changes in predicted force error by distance from the center](examples/softening/profile.png)

The [calculation](celestial_waltz/softening.py) separates bias from sampling
noise. A [grid search](celestial_waltz/study.py) chooses one length for the
whole sphere to minimize the worst percentage penalty relative to each
region's own best result, subject to a whole-sphere error budget.

At 65,536 particles, the outer fifth by mass contributed only 0.19% of the
minimum whole-sphere error. Allowing up to 5% more **expected** mean squared
acceleration error across the sphere improved the outskirts. The effect
varies with radius. Averaged over equal amounts of mass, the absolute
increase in the inner fifth is about 130 times the decrease in the outer fifth.

| Change at 65,536 particles | Prediction | First 512 clouds | New 512 clouds |
|---|---:|---:|---:|
| Outer-fifth mean squared error | −13.44% | −13.32% | −13.49% |
| Whole-sphere mean squared error | +4.88% | +4.77% | +5.13% |

Each run spans five particle counts, 2,560 clouds and 17.16 billion
probe–source pairs evaluated at six softening lengths. The [independent
draw](docs/force-resolution.md#does-the-result-survive-a-new-draw)
shows how even a 512-cloud sample can exceed the 5% budget. Both runs
measure field recovery at one instant.

[Check the numbers without a GPU](docs/force-resolution.md#check-the-reported-changes-without-a-gpu) · [Derivation and uncertainty](docs/force-resolution.md) · [Raw measurements](examples/softening/clouds.csv) · [Three-part literature review](docs/literature/README.md)

## Quick start

The CPU core needs only Python 3.10 or later.

```bash
git clone https://github.com/nimaronaghi/celestial-waltz.git
cd celestial-waltz
python -m celestial_waltz validate --output results/two-body
```

Open `results/two-body/report.json` for the convergence and conservation
checks. In the [saved binary orbit](examples/validation/validation.png),
the final position error fell by a factor of four as leapfrog went from
512 to 1,024 steps per orbit. For the commands below, [activate a virtual
environment](docs/numerical-methods.md#setup) in the checkout.

**Make a small movie on CPU.** These commands simulate 64 particles per
cloud, repeat at half the step and render a video, GIF and three stills.
This smaller run gives different trajectories. Choose fresh directories.

```bash
python -m pip install -e ".[film]"
celestial-waltz encounter --count 64 --refine --output results/small
celestial-waltz film --input results/small --output results/small-film
```

**Reproduce the GPU results.** Install `.[cuda,film]` on a compatible NVIDIA
system. The [movie recipe](docs/encounter.md#reproduction), [benchmark
commands](docs/cuda.md#run-and-inspect) and [force study](docs/force-resolution.md#reproduce-or-extend-the-experiment)
specify the settings for each calculation. The original PyTorch backend
remains available with `.[gpu]`.

[Run a simulation](docs/numerical-methods.md#run-a-simulation) · [Toolkit and API examples](docs/toolkit.md) · [Numerical methods](docs/numerical-methods.md) · [Tests](tests/) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
