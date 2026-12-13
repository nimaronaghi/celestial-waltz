# Celestial Waltz

Celestial Waltz simulates how particles move under gravity. A Python N-body
solver tracks their orbits, and a CUDA C++ kernel computes gravitational
forces on the GPU.

[![Two simulated star clusters, one blue and one gold, approach, overlap and separate. A fixed scale bar and simulation clock mark the passage.](examples/cluster-passage/preview.webp)](examples/cluster-passage/passage.mp4?raw=1)

**Two clusters, 16,384 particles.** Each color follows the particles of one
cluster through the encounter. At `t = 11.5`, their centers of mass reach
the smallest recorded separation, 1.79 scale radii. The bar spans two
scale radii. Time is in simulation units.

[Download the movie (MP4, 12 s, 18 MB)](examples/cluster-passage/passage.mp4?raw=1) · [Three snapshots](examples/cluster-passage/sequence.png) · [Simulation setup](examples/cluster-passage/README.md) · [Frame data](examples/cluster-passage/separation.csv)

The experiments below use a known gravitational field, an exact orbit and
a double-precision CPU reference to measure how sampling, time integration
and rounding affect the results.

[One-page overview (PDF)](docs/Celestial-Waltz.pdf) · [Quick start](#quick-start) · [Literature review](docs/literature/README.md)

## What the average misses

In a simulated star cluster, a single nearby particle can dominate the
estimated gravitational pull. *Softening* weakens that pull at short
distances. Too little leaves the estimate noisy. Too much distorts the
field we're trying to recover.

The [force study](docs/force-resolution.md) uses a Plummer sphere, an
idealized cluster whose field is known exactly. With 65,536 particles and
the softening length that minimizes average error, the outer fifth of the
mass contributes just **0.19% of the expected mean squared error**. That
makes the average a poor guide if you care about the outskirts.

![A Plummer sphere and the predicted change in squared acceleration error with stronger softening. Error falls near the center and in the outskirts and rises in between.](examples/softening/profile.png)

*The left panel shows one simulated cloud. The curve predicts where stronger
softening helps. Error falls near the center and in the outskirts, but
rises in between.* [Radial data](examples/softening/radial.csv)

What if we allow up to 5% more expected error overall? The
[calculation](celestial_waltz/softening.py) separates bias from sampling
noise to find the best softening length for each of three regions.
The [search](celestial_waltz/study.py) then chooses one length for the
whole sphere by minimizing the largest percentage penalty relative to
each region's own best result.

The GPU evaluated both lengths on the same 512 independent clouds of
65,536 particles each. The figure and table compare the new length
(0.06133 scale radii) with the original optimum (0.05227).

| Change in mean squared acceleration error | Predicted | Measured | 95% interval |
|---|---:|---:|---:|
| Outer fifth by mass | −13.44% | **−13.32%** | −13.55% to −13.10% |
| Whole sphere | +4.88% | **+4.77%** | +4.41% to +5.14% |

The [intervals](docs/force-resolution.md#direct-check-on-the-gpu) come from
resampling clouds, keeping both measurements for each cloud together.
Individual clouds can exceed the 5% limit. These results describe forces at
fixed positions. Long-term orbital stability requires a separate test.

[Check the numbers without a GPU](docs/force-resolution.md#check-the-reported-changes-without-a-gpu) · [Compare all five particle counts](examples/softening/comparison.csv)

## How the solvers handle rounding

**Keeping close pairs distinct.** The [CPU solver](nbody.py) can sum every
pair directly or group distant particles in a Barnes–Hut tree. In one
[regression test](tests/test_physics.py), two particles are 10⁻⁷ units apart
and a third is 10¹⁰ units away. Shifting the origin to build the tree can
round the close pair to the same position. The solver keeps the original
coordinates for pair forces.

**Preserving small contributions.** The [CUDA kernel](celestial_waltz/gravity.cu)
shares tiles of 128 sources across threads. Each thread sums the pull on one
target without storing every particle pair. Kahan summation carries a rounding
correction into the next addition. On a [32,768-particle snapshot](docs/cuda.md#largest-fixture),
the relative error against a double-precision CPU reference was **54.9×
smaller** with Kahan summation than with ordinary single precision. Median
kernel time excluding transfers rose from **4.48 to 7.33 ms** over nine
repeats on an RTX 5060 Laptop GPU. The force study used double precision.

## Quick start

The orbit check needs only Python 3.10 or later. Use `python3` if that's
the name of your Python 3 interpreter.

```bash
git clone https://github.com/nimaronaghi/celestial-waltz.git
cd celestial-waltz
python -m celestial_waltz validate --output results/two-body
```

The solver follows two equal masses for three orbits. Open
`results/two-body/report.json` for eight checks on convergence and conservation.
In the [saved run](examples/validation/convergence.csv), doubling the steps per
orbit from 128 to 256 cut leapfrog's final position error from 0.756% to
0.189% of the initial separation. [View the orbit and errors](examples/validation/validation.png).

To try the field study on a CPU, [activate a virtual environment](docs/numerical-methods.md#setup)
and run these commands from the repository root.

```bash
python -m pip install -e ".[study,plot]"
celestial-waltz softening --quick --backend cpu --output results/smoke
python -m celestial_waltz.profile --output results/profile
```

The quick run writes `results/smoke/comparison.csv`. Use an empty directory
for each run. The last command uses the saved settings from the full study
to rebuild the figure above in `results/profile/`.

[Run a simulation](docs/numerical-methods.md#run-a-simulation) · [Reproduce the study](docs/force-resolution.md#reproduce-or-extend-the-experiment) · [Redraw the figures](docs/figure-guide.md) · [Compare CPU solvers](docs/numerical-methods.md#force-accuracy-and-timing-experiment)

Run the [tests](tests/) with `python -m unittest discover -s tests -v`.
The [physics report](docs/physics-verification.md) explains what they check.

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
