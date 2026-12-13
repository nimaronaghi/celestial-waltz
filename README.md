# Celestial Waltz

[![Tests](https://github.com/nimaronaghi/celestial-waltz/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/nimaronaghi/celestial-waltz/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-21638b)](pyproject.toml)
[![CUDA C++](https://img.shields.io/badge/CUDA-C%2B%2B-38744b)](celestial_waltz/gravity.cu)
[![MIT license](https://img.shields.io/badge/license-MIT-526274)](LICENSE)

**A gravitational N-body simulator with a numerical check behind every frame.**
Celestial Waltz uses Python and CUDA C++ to follow thousands of interacting
particles, measure errors against known solutions and test where GPU
acceleration pays off.

[One-page overview (PDF)](docs/Celestial-Waltz.pdf) · [Simulation walkthrough](docs/encounter.md) · [Research](docs/force-resolution.md) · [GPU benchmarks](docs/cuda.md) · [Quick start](#quick-start)

[![Blue and gold particle clouds approach, overlap and separate as a graph follows their centers of mass](examples/encounter/preview.gif)](examples/encounter/encounter.mp4)

**Two clusters, 16,384 particles.** Each color follows the same particles
throughout the run. The rings mark their centers of mass. The graph tracks
the actual three-dimensional distance between those centers, including
particles that leave the picture.

[Watch the 1080p movie](https://raw.githubusercontent.com/nimaronaghi/celestial-waltz/main/examples/encounter/encounter.mp4) · [Start](examples/encounter/start.png) · [Closest sample](examples/encounter/closest.png) · [End](examples/encounter/end.png) · [Frame data](examples/encounter/diagnostics.csv)

## How reliable is the motion?

The clouds approach from 10.53 scale radii apart to a sampled minimum of
**1.79**, then separate to **8.09**. Halving the timestep placed the closest
sample at the same time and reduced peak sampled energy error by a factor
of four. The centroid distances from the two runs differed by less than
0.00016 scale radii at every recorded frame.

This is an idealized encounter over 24 simulation time units. Whether the
clusters eventually merge is an open question for this run.

| Implementation | How it is checked |
|---|---|
| [Leapfrog evolution](celestial_waltz/encounter.py) with GPU forces and CPU state updates | [Paired timesteps](docs/encounter.md#numerical-checks), a softened circular orbit and a separate direct solver |
| [CUDA C++ kernel](celestial_waltz/gravity.cu) with shared-memory tiles and four precision modes | [All-target comparison](examples/cuda/accuracy.csv) against blocked NumPy FP64 |
| [CPU simulator](nbody.py) with direct gravity, Barnes–Hut, leapfrog and RK4 | [Analytic orbits, symmetry, conservation and convergence tests](docs/physics-verification.md) |
| [Rendering pipeline](celestial_waltz/film.py) with a fixed camera and data overlays | [Checksums, centroid reconstruction and frame decoding](tests/test_film.py) |

## GPU performance and precision

The direct kernel loads 128 source particles at a time. Each thread sums
one target's acceleration without materializing an entire matrix of pairs.
At 32,768 particles the FP32 input and output arrays occupy **1.25 MiB**.
A displacement tensor alone would take **12 GiB**.

On an RTX 5060 Laptop GPU, compensated FP32 summation reduced relative force
error by a factor of **54.9** at **1.64×** the kernel time on that snapshot.
At 4,096 particles, an FP64 force call including transfers took **4.15 ms**
versus **421.80 ms** for this project's blocked NumPy FP64 implementation.
These medians measure force calls. A complete simulation also pays for
integration, diagnostics and storage.

![Performance and agreement with the CPU reference across four CUDA modes](examples/cuda/precision.png)

The bars span the middle half of nine timed repeats. Variability was largest
at 32,768 particles. Each size uses one shared snapshot.

[Measurement protocol](docs/cuda.md) · [Raw timings](examples/cuda/timings.csv) · [GPU literature](docs/literature/gpu.md)

## Research question · Where does smoothing help?

A nearby particle can dominate a force estimate. Softening reduces that
noise but distorts the average field. A separate **static** experiment
asks how to pick a single softening length for a smooth Plummer sphere
when accuracy in the outskirts matters.

![Simulated Plummer cloud and predicted local error change as softening increases](examples/softening/profile.png)

At 65,536 particles, the outer fifth by mass contributed only 0.19% of the
minimum whole-sphere error. Allowing up to 5% more **expected** mean squared
acceleration error across the sphere improved the outskirts. The effect
varies with radius, as the curve above shows.

| Change from the whole-sphere optimum | Predicted | Measured on 512 clouds |
|---|---:|---:|
| Outer-fifth mean squared error | −13.44% | −13.32% |
| Whole-sphere mean squared error | +4.88% | +4.77% |

The full calculation spans 2,560 independent clouds and 102.98 billion
probe–source interactions. Individual realizations can exceed the 5%
budget. The experiment concerns field recovery at one instant.

[Derivation and uncertainty](docs/force-resolution.md) · [Raw measurements](examples/softening/clouds.csv) · [Three-part literature review](docs/literature/README.md)

## Quick start

From a checkout, use Python 3.10+ in an activated virtual environment.
The CPU core has no third-party runtime dependencies.

```bash
python -m pip install -e .
celestial-waltz validate --output results/two-body
```

**Make a small movie on CPU.** These commands simulate 64 particles per
cloud, repeat at half the step and render a video, GIF and three stills.
Choose fresh directories for new runs.

```bash
python -m pip install -e ".[film]"
python -m celestial_waltz.encounter --count 64 --refine --output results/small
python -m celestial_waltz.film --input results/small --output results/small-film
```

**Reproduce the GPU results.** Install `.[cuda,film]` on a compatible NVIDIA
system. The [movie recipe](docs/encounter.md#reproduction), [benchmark
commands](docs/cuda.md#run-and-inspect) and [force study](docs/force-resolution.md#reproduce-or-extend-the-experiment)
specify the settings for each calculation. The original PyTorch backend
remains available with `.[gpu]`.

[Toolkit and API examples](docs/toolkit.md) · [Numerical methods](docs/numerical-methods.md) · [Tests](tests/) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
