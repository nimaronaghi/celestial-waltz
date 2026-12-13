# Celestial Waltz

Celestial Waltz is a **gravitational N-body simulator** written in Python
and CUDA C++. It tracks how particles move under their mutual gravity and
tests how much the predicted motion depends on the timestep and numerical
precision.

In the example below, 16,384 particles represent two star clusters.
Runs at three different timesteps all show a second close passage,
even as the predicted paths of individual particles diverge.

[One-page overview (PDF)](docs/Celestial-Waltz.pdf) · [Quick start](#quick-start) · [Figures and data](docs/figure-guide.md)

[![Blue and gold star clusters approach, overlap and move apart in a fixed view.](examples/cluster-passage/preview.webp)](https://raw.githubusercontent.com/nimaronaghi/celestial-waltz/main/examples/cluster-passage/passage.mp4)

Each color follows one cluster's original particles. The bar spans two
scale radii, a measure of each cluster's initial size. The centers of mass
are 1.79 scale radii apart at the closest recorded frame and 8.09 apart
when the movie ends.

[Wide-screen movie (12 s, 18 MB)](https://raw.githubusercontent.com/nimaronaghi/celestial-waltz/main/examples/cluster-passage/passage.mp4) · [Annotated movie (14 MB)](https://raw.githubusercontent.com/nimaronaghi/celestial-waltz/main/examples/encounter/encounter.mp4) · [Three stills](examples/cluster-passage/sequence.png) · [Frame measurements](examples/encounter/diagnostics.csv)

## What happens after the movie?

The movie stops at simulation time 24. In the [longer run](docs/encounter.md#beyond-the-film),
the centers of mass reach their greatest separation around time 77. As the
clusters fall back together, particles left far behind pull each group's
average position away from its dense center.

![The upper panels track all original members of each cluster. The lower panels track their inner regions. The two estimates diverge as the clusters return.](examples/encounter/return.png)

In the middle column, both panels count all visible particles at time 122.
The circle and square in the top panel mark the two groups' centers of mass,
**7.99 scale radii** apart. The lower panel zooms in and marks the centers
of the [inner tenth of each group](celestial_waltz/passage.py), just
**0.70 scale radii** apart. Both distances use all three dimensions.
Whether the clusters eventually merge remains open.

## Timestep or precision?

The [leapfrog integrator](celestial_waltz/encounter.py) updates positions and
velocities on the CPU in double precision. Each thread in the [CUDA kernel](celestial_waltz/gravity.cu)
sums the gravitational pull on one particle. Threads share tiles of 128
source particles so the GPU can evaluate every pair without storing a
matrix of all the interactions.

At the last movie frame, halving the timestep from 1/48 to 1/96 changed
particle positions about **102 times as much** as switching only the force
calculation from double to single precision. Each comparison measures the
root mean square distance between matching particles and their positions
in the original run. The exact trajectories are unknown.

[Calculate the ratio from two CSV files](docs/encounter.md#check-the-last-frame) · [See how agreement changes over time](docs/encounter.md#does-the-trajectory-converge)

## Force accuracy and cost

These experiments hold positions fixed to separate errors in the force
calculation from those that accumulate as particles move.

| Experiment | Result |
|---|---|
| [Grouping distant particles](docs/numerical-methods.md#force-accuracy-and-timing-experiment) | Direct summation was faster through 1,024 particles on the tested CPU. The Barnes–Hut tree was faster at 2,048 and 4,096, including construction time. |
| [GPU rounding](docs/cuda.md#what-does-precision-cost) | On a 16,384-particle snapshot, Kahan summation cut single-precision acceleration error by a factor of 36.1 relative to the same double-precision CPU reference. Median kernel time rose from 0.696 to 1.012 ms on an RTX 5060 Laptop GPU. |
| [Gravitational softening](docs/force-resolution.md) | Weakening the pull of close neighbors reduced mean squared acceleration error by about 13% in the outer fifth by mass and raised it by about 5% overall. [Two samples](docs/force-resolution.md#check-the-reported-changes-without-a-gpu) of 512 Plummer spheres each gave similar results at 65,536 particles per sphere. |

## Quick start

These checks need only Python 3.10 or later. Use `python3` if that's the
name of your Python interpreter.

```bash
git clone https://github.com/nimaronaghi/celestial-waltz.git
cd celestial-waltz
python -m celestial_waltz validate --output results/two-body
python -m unittest tests.test_passage.TestEvidence -v
```

`validate` follows two equal masses for three orbits and compares their
motion with the [analytic solution](docs/numerical-methods.md#analytic-circular-binary-experiment).
Look for `Validation passed` and open `results/two-body/report.json`.
The [five tests](tests/test_passage.py) check the saved encounter data,
including the return passage and the precision comparison.

To make a smaller movie on the CPU, [activate a virtual environment](docs/numerical-methods.md#setup)
and use fresh output directories.

```bash
python -m pip install -e ".[film]"
celestial-waltz encounter --backend cpu --count 64 --refine --output results/small
celestial-waltz film --input results/small --output results/small-film
```

Open `results/small-film/encounter.mp4`. This run uses 64 particles per
cluster, so the paths differ from the movie above. The `--refine` option
repeats the calculation at half the timestep and saves both sets of
measurements in `results/small/diagnostics.csv`.

[Reproduce the full encounter](docs/encounter.md#reproduction) · [Python API and CLI](docs/toolkit.md) · [Physics tests](docs/physics-verification.md) · [Literature review](docs/literature/README.md)

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
