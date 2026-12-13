# Close passage of two Plummer spheres

[Overview](../README.md) · [Return passage](#beyond-the-film) · [Check the last frame](#check-the-last-frame) · [Reproduction](#reproduction)

Two spherical particle clouds pass close to each other under their mutual gravity. The colors retain the identity of each particle's starting cloud. Watch the circle and square as the bright centers move past one another. The markers follow the centers of mass of **all** the particles of each original group, including those outside the frame.

[![The two groups pass each other beside a graph of their three-dimensional separation](../examples/encounter/preview.gif)](https://raw.githubusercontent.com/nimaronaghi/celestial-waltz/main/examples/encounter/encounter.mp4)

| Frame | Code time | Separation in scale radii | Full resolution |
|---:|---:|---:|---|
| 0 | 0 | 10.53043 | [Initial state](../examples/encounter/start.png) |
| 138 | 11.5 | 1.78952 | [Smallest sampled separation](../examples/encounter/closest.png) |
| 288 | 24 | 8.09133 | [Final state](../examples/encounter/end.png) |

The image shows the $x,y$ plane. The graph uses the three-dimensional distance $d=\lVert\bar{\mathbf x}_A-\bar{\mathbf x}_B\rVert$. Its faint line shows the complete recorded history and its bright line tracks playback. The video uses all 289 saved positions at 24 frames per second. The [GitHub preview](../examples/encounter/preview.gif) takes every third frame, including the closest sample, then pauses before looping. The [wide-screen version](../examples/cluster-passage/README.md) rotates the image 34° clockwise. Its separate [distance table](../examples/cluster-passage/separation.csv) matches every one of the 289 samples in the annotated movie. Both views show the same experiment.

[Download the annotated movie (1080p, 14 MB)](https://raw.githubusercontent.com/nimaronaghi/celestial-waltz/main/examples/encounter/encounter.mp4) · [Measurements](../examples/encounter/diagnostics.csv) · [Run configuration](../examples/encounter/run.json)

### A comparison on one count scale

![Three projected particle-count maps at times 0, 11.5 and 24 with a common scale](../examples/encounter/snapshots.png)

Each square cell has side $a/8$ and counts particles of both groups together. The shared color bar counts particles on a square-root scale. The three panels use the same square field, slightly wider than the movie. The circle and square refer to group A and group B. [Vector PDF](../examples/encounter/snapshots.pdf) · [Caption and visible counts](../examples/encounter/snapshots.caption.txt)

### What can we infer?

The two groups approach, overlap in projection and separate again over the interval shown. The calculation tracks a fixed membership for each group. A particle can travel with the opposite group and still contribute to its original centroid. Centroid separation alone cannot tell us whether the two cores will eventually merge or which particles remain bound.

This film is one realization in dimensionless units. A [smaller ensemble with isolated controls](#sensitivity-to-the-initial-sample) tests how much the outcome depends on the initial draw. The [static force study](force-resolution.md) measures an independent quantity using a different ensemble. Its 5% budget does not apply to this film. See the [dynamics review](literature/dynamics.md) for the distinction.

## Beyond the film

**The groups turn back.** We restarted from the [archived initial state](../examples/encounter/checks/frame-000.npz) and followed all 16,384 particles through $t=150$ at three timesteps. Each run records 1,801 samples, one every $1/12$ time unit. The first 289 distances at the movie step and half step reproduce the film diagnostics exactly.

![Separation of the original groups and their inner regions through time 150, alongside RMS particle offsets over the movie](../examples/encounter/checks/checks.png)

[Distance and energy history](../examples/encounter/checks/passage.csv) · [Vector figure](../examples/encounter/checks/checks.pdf) · [Figure caption](../examples/encounter/checks/checks.caption.txt)

**Why extend the run?** As a rough check, approximate each group by a unit point mass. The orbital energy per unit reduced mass would be $v_{\rm rel}^2/2-2/d$. The group means of the [initial velocities](../examples/encounter/checks/frame-000.npz) give $+0.1143$ in code units. The [velocities at time 24](../examples/encounter/checks/frame-288.npz) give $-0.1552$. The sign change suggests looking for a return.

The [point-mass extrapolation](../tests/test_passage.py) from $t=24$ gives an orbital semimajor axis of $6.443a$ and eccentricity 0.875. It predicts a maximum separation of $12.08a$ at time 48.40 and the next minimum of $0.81a$ at time 84.73. At the latter time the full-group centroids are still more than **15** radii apart. Extended mass, internal motions and distant debris invalidate a fixed Kepler ellipse for the two tagged groups. The sign of the diagnostic alone cannot establish capture.

**Where is the center?** The film uses the mean of every position with the same original tag. To reduce the influence of distant debris, a second estimate repeatedly finds the mean and keeps the nearest 80% of the remaining group until 819 particles remain. Membership is recalculated from scratch at each output. This adapts the [shrinking-sphere approach of Power et al. (2003, §2.4)](https://arxiv.org/pdf/astro-ph/0201544#page=6) by trimming on particle count. It estimates an inner center without a binding-energy cut.

At frame 138 the inner centers are **1.606** scale radii apart while the full centroids are **1.790** apart. At the end of the film those distances are **8.136** and **8.091**. A difference between these measures is expected when the mass distribution is asymmetric. The inner estimate can also fluctuate as particles enter or leave the retained subset.

| Time | Full $h$ | Full $h/2$ | Full $h/4$ | Inner $h$ | Inner $h/2$ | Inner $h/4$ |
|---:|---:|---:|---:|---:|---:|---:|
| 68 | 16.201 | 16.199 | 16.198 | 15.111 | 15.117 | 15.116 |
| 77 | 16.423 | 16.421 | 16.420 | 14.792 | 14.792 | 14.785 |
| 122 | 7.994 | 7.998 | 7.995 | 0.697 | 0.703 | 0.690 |
| 145 | 10.220 | 10.222 | 10.204 | 0.101 | 0.387 | 0.446 |
| 150 | 10.396 | 10.413 | 10.436 | 0.136 | 0.272 | 0.300 |

All distances are in units of $a$. The full centroids reach a sampled maximum near $t=77$ at $16.42a$, then a local minimum near $t=123.17$ at $7.83$–$7.85a$. The inner centers turn back earlier. Their separation stays between $15.00a$ and $15.13a$ across the broad peak from $t=64$ to 72. The exact peak time is sensitive to trimming.

![Projected counts at times 77, 122 and 150 with full centroids above and inner centers below. The last two lower panels zoom in on the central region.](../examples/encounter/return.png)

[Later snapshots in PDF](../examples/encounter/return.pdf) · [Caption and visible counts](../examples/encounter/return.caption.txt)

**What persists across timesteps?** At time 122 the inner estimates are about $0.70a$ apart, while the full centroids are about $8a$ apart. At every one of the 121 samples from time 140 to 150, all three runs put the inner centers within $0.94a$ and the full centroids more than $9.83a$ apart. This contrast survives refinement. The exact late trajectory does not. At time 145 the inner distances differ by more than a factor of four. Over the full run, the largest spread across steps is $0.492a$ for the inner estimate and $0.040a$ for the full centroids.

Compare panels (c) and (f) at time 150. The top row marks the full centroids. The bottom row shows the inner centers over the same projected counts, with a tighter view in (e) and (f). Cell size and color scale stay fixed. In (f), the inner centers are $0.135a$ apart in projection and $0.136a$ in three dimensions. Two finite samples of a single concentration can also yield different centers. These markers alone cannot establish that two distinct cores survive. Testing for a permanent merger would require identifying bound material and following the system longer.

## From initial conditions to movie frames

1. Draw two independent sets of 8,192 positions and velocities with the repository's [isotropic Plummer sampler](../nbody.py) and seeds 2718 and 2719. Use $G=1$, Plummer scale $a=1$, and mass **one per cloud**. Each particle has mass $1/8192$. The original sampler assumes unit particle mass, so divide its internal velocities by $\sqrt{8192}$.
2. Remove each finite sample's mean position and velocity once. Offset A to $(-5,-1.65,0)$ with bulk velocity $(0.39,0,0)$ and B to the opposite state. Each cloud starts from an isolated continuum distribution. The companion, finite sampling and softened force preclude exact equilibrium.
3. Evolve all 16,384 particles as **one interacting system** with Plummer softening $\varepsilon=0.08a$. This fixed value is an illustrative choice. The time unit is $\sqrt{a^3/(GM_{\rm cloud})}$. No conversion to years is assumed.
4. Use kick–drift–kick leapfrog with $h=1/48$. The CPU updates positions and velocities in FP64. Each drift supplies fresh source and target coordinates to the [tiled CUDA acceleration kernel](../celestial_waltz/gravity.cu). A second CUDA kernel evaluates the pair potential for diagnostics at recorded times. Positions and accelerations cross the host/device boundary. The [standalone kernel timings](cuda.md) cannot be used as movie production times.
5. Save the initial state and every fourth full step. Rerun at $h/2$, recording every eighth step. Compare matching times without interpolation. The movie always shows the original step size.

The [renderer](../celestial_waltz/film.py) uses a fixed camera at 78 pixels per scale radius on a 1,320 by 1,080 pixel field. Each point deposits its weight into four neighboring pixels. Gaussian smoothing at three display scales and a fixed nonlinear intensity map let us see faint particles and bright cores together. The colors saturate and have different brightness responses. Compare positions and measured distances, not intensities. There is no luminosity or temperature calibration. Particles can cross the edge of the picture.

## Numerical checks

The energy diagnostic includes kinetic energy and the matching softened interaction between distinct pairs,

$$
E = \frac{1}{2}\sum_i m_i \lVert\mathbf v_i\rVert^2 -
\sum_{i<j}\frac{Gm_i m_j}{\sqrt{\lVert\mathbf x_i-\mathbf x_j\rVert^2+\varepsilon^2}}.
$$

| Quantity over the 289 epochs | $h=1/48$ | $h=1/96$ |
|---|---:|---:|
| Time of smallest sampled centroid separation | 11.5 | 11.5 |
| Separation there, in $a$ | 1.789523 | 1.789503 |
| Maximum relative energy error | $2.2002\times10^{-5}$ | $5.4996\times10^{-6}$ |
| Maximum absolute momentum drift | $5.67\times10^{-15}$ | $6.34\times10^{-15}$ |
| Maximum absolute angular momentum drift | $1.58\times10^{-14}$ | $1.98\times10^{-14}$ |

Halving the step reduces the largest sampled relative energy error by a factor of 4.00. At $h/4$, the sampled minimum is $1.789498a$ and the maximum relative energy error through time 24 is $1.3748\times10^{-6}$. The two coarser centroid separations differ by at most $1.5131\times10^{-4}a$ after rounding. The largest root mean square (RMS) position difference across matched particles is $9.06\times10^{-4}a$. The agreement is specific to the sampling cadence, this time interval and this initial state. The continuous minimum may fall between samples. Neither run is an exact solution.

**Reading the data.** Each [CSV row](../examples/encounter/diagnostics.csv) contains the time, both centroids, instantaneous separation, kinetic and potential energies, total energy and conservation checks. The relative energy error is $\lvert E(t)-E(0)\rvert/\lvert E(0)\rvert$. Drift columns store norms of differences from the initial vectors in code units. The `fine_` columns use the smaller step. The final two columns compare the two runs. [Tests](../tests/test_encounter.py) compare a smaller encounter to the original direct integrator and a softened binary to a known orbit.

### Does the trajectory converge?

To test position convergence independently of energy, a third run uses $h/4=1/192$ through time 150. For each pair of runs, take the RMS of the 3D distances between particles with the same index. Call this $D(h,h/2)$. A second-order method should give $p=\log_2[D(h,h/2)/D(h/2,h/4)]$ near two when the leading discretization term dominates.

| Time | $D(h,h/2)/a$ | $D(h/2,h/4)/a$ | Step diagnostic $p$ |
|---:|---:|---:|---:|
| 4 | $5.519\times10^{-5}$ | $1.379\times10^{-5}$ | 2.0004 |
| 11.5 | $2.052\times10^{-4}$ | $5.128\times10^{-5}$ | 2.0003 |
| 24 | $9.060\times10^{-4}$ | $2.258\times10^{-4}$ | 2.0043 |
| 77 | 0.09535 | 0.03131 | 1.6064 |
| 122 | 0.85175 | 0.53636 | 0.6672 |
| 150 | 3.54175 | 2.72207 | 0.3798 |

The timestep diagnostic ranges from 2.0003 to 2.0043 over the 288 nonzero movie times. Individual differences grow during the movie. At the final movie frame the median particle offset between the first two steps is $3.94\times10^{-4}a$ and the 95th percentile is $1.46\times10^{-3}a$. These are percentiles across particles, not confidence limits.

**Energy and particle agreement tell different stories.** Through time 150 the maximum relative energy errors are $2.37\times10^{-5}$, $6.24\times10^{-6}$ and $1.60\times10^{-6}$ as the timestep decreases. Yet by time 150 even the two finest trajectories differ by $2.72a$ RMS. The ratio in panel (d) has left the regime where it can estimate the formal convergence order. Energy conservation alone cannot justify precise predictions for individual particles this late.

[All matched samples](../examples/encounter/checks/convergence.csv) · [Integrator and center estimates](../celestial_waltz/passage.py)

## How much does GPU precision matter?

The [replay experiment](../celestial_waltz/trajectory_precision.py) compares the same particles at the same times, starting from the same FP64 initial state. Each mode evolves along its own trajectory. Only the force calculation varies. Positions, velocities and both kicks remain in FP64. The reference is the movie trajectory at $h=1/48$. Repeating the FP64 calculation on the same GPU reproduced all 289 saved position arrays exactly.

| Force calculation | RMS displacement at $t=24$, in $a$ | Largest individual displacement there, in $a$ |
|---|---:|---:|
| FP32 | $8.919\times10^{-6}$ | $2.217\times10^{-4}$ |
| FP32 with Kahan summation | $1.403\times10^{-6}$ | $3.077\times10^{-5}$ |
| FP32 pairs, FP64 sums | $1.417\times10^{-6}$ | $3.733\times10^{-5}$ |
| FP64 replay | 0 | 0 |

Compensation reduced the RMS difference from FP64 by a factor of 13.05 at the first nonzero time, 5.42 at the closest movie sample and **6.36** at the last frame. The mixed and compensated trajectories are similarly close to the reference. In comparison, halving the step in FP64 gave an RMS shift **101.6 times** the plain FP32 shift. For this observable and time interval, the timestep has the larger effect. This comparison gives no universal precision threshold or long-term error bound.

**How the replay moves data.** Each [replay workspace](../celestial_waltz/replay_field.py) retains masses, squared softening, source, target and output buffers on the GPU. After each drift the CPU uploads the coordinates once. The GPU copies them into the packed source array and returns accelerations to the CPU. Repeating all four modes with this change reproduced the previous CSV byte for byte, across 1,156 rows. This optimization applies to the precision replays. The original film and long integration use the general field evaluator described above.

[Every epoch](../examples/encounter/checks/trajectory-precision.csv) · [Precision settings and checksums](../examples/encounter/checks/trajectory-precision.json) · [Separate timing benchmark](cuda.md)

### Check the last frame

The last frame gives a way to compare timestep and rounding effects using
only the Python standard library. Both comparisons start from the same
reference trajectory, with double-precision forces and a timestep of 1/48.

- [diagnostics.csv](../examples/encounter/diagnostics.csv) compares that
  trajectory with a second run at 1/96. The column `rms_position_difference`
  measures the offset between matching particles.
- [trajectory-precision.csv](../examples/encounter/checks/trajectory-precision.csv)
  keeps the timestep at 1/48 and varies the force calculation. Its
  `rms_distance` column uses the same particles, units and reference.

Run this from the repository root. Select the matching frame explicitly
because the replay table contains a separate sequence for each mode.

```python
import csv
from pathlib import Path

folder = Path("examples/encounter")
with (folder / "diagnostics.csv").open(newline="") as file:
    last = list(csv.DictReader(file))[-1]
with (folder / "checks/trajectory-precision.csv").open(newline="") as file:
    shifts = {
        row["mode"]: float(row["rms_distance"])
        for row in csv.DictReader(file) if row["frame"] == last["frame"]
    }

step = float(last["rms_position_difference"])
print("Frame", last["frame"], "at time", last["time"])
print(f"Half step / FP32  {step / shifts['float32']:.1f}")
print(f"FP32 / Kahan      {shifts['float32'] / shifts['kahan']:.2f}")
```

```text
Frame 288 at time 24.0
Half step / FP32  101.6
FP32 / Kahan      6.36
```

The first ratio compares two changes to the simulation. The second isolates
the effect of compensating the single-precision sums. Both ratios refer to
position differences at one time. The [kernel benchmark](cuda.md#what-does-precision-cost)
measures acceleration on a separate, fixed set of positions.

## Sensitivity to the initial sample

The [sensitivity experiment](../celestial_waltz/sensitivity.py) repeats the first 24 units at $h=1/48$ with eight seed pairs (2718/2719 through 2732/2733). Each pair is used in all three configurations. Changing particle count redraws the finite cloud. At fixed count, changing softening preserves every initial coordinate and velocity.

| Particles per group | $\varepsilon/a$ | Median minimum separation | Range across eight runs | Median separation at $t=24$ |
|---:|---:|---:|---:|---:|
| 1,024 | 0.08 | 1.780 | 1.728 to 1.908 | 8.259 |
| 2,048 | 0.08 | 1.767 | 1.676 to 1.892 | 8.194 |
| 1,024 | 0.12 | 1.795 | 1.745 to 1.926 | 8.349 |

All distances use the original groups' 3D centroids in units of $a$. Increasing softening at 1,024 raised the sampled minimum in all eight pairs. The median paired increase was $0.0150a$. The range across different seeds is much wider. These smaller runs illustrate sensitivity and do not estimate the uncertainty of the 8,192-per-group result.

**An isolated control.** At 1,024 and $\varepsilon=0.08a$, evolve group A alone from the identical state. Measure $R_{50}$ as the median 3D distance to that group's own centroid. At $t=24$, this radius was larger with the companion in all eight comparisons. The median of $R_{50,\rm encounter}/R_{50,\rm isolated}-1$ was **58.9%**, with a range of 40.8% to 62.7%. This measure includes debris and any particles that changed hosts. It cannot establish the size of a gravitationally bound remnant.

![Eight matched seed pairs comparing two softening lengths and the radius of group A with and without a companion](../examples/encounter/checks/sensitivity.png)

[Figure caption](../examples/encounter/checks/sensitivity.caption.txt) · [Vector PDF](../examples/encounter/checks/sensitivity.pdf) · [24 encounters and eight controls](../examples/encounter/checks/sensitivity.csv) · [Seeds and parameters](../examples/encounter/checks/sensitivity.json)

## Reproduction

Run the commands from the repository root in an [activated environment](numerical-methods.md#setup).
Choose new or empty output directories. The checkout includes all 289 rows
of movie diagnostics and six complete particle snapshots. Only the full
movie render and the precision replay need the positions at every frame.

### Check the published frames without a GPU

These commands use the archived snapshots and tables. No additional data
download is needed.

```bash
python -m pip install -e ".[film]"
python -m unittest tests.test_film tests.test_passage -v
celestial-waltz plate --output results/plots
celestial-waltz passage-figure --output results/plots
```

The [particle tests](../tests/test_passage.py) recalculate total energy
and both center estimates from the six snapshots. The [media tests](../tests/test_film.py)
decode the movie and compare the stills with matching and adjacent frames.
Open `results/plots/return.png` for the two center estimates and
`results/plots/checks.png` for the timestep comparisons. The
[figure guide](figure-guide.md) covers the other exports.

### Make a small movie on the CPU

With the same `film` installation, try 64 particles per group. The smaller
sample changes the initial conditions and the resulting trajectory.

```bash
celestial-waltz encounter --backend cpu --count 64 --refine --output results/small
celestial-waltz film --input results/small --output results/small-film
```

Open `results/small-film/encounter.mp4` or `closest.png` in the same folder.
The simulation saves positions for the original timestep in
`results/small/positions.npy`. With `--refine`, the `fine_` columns in
`results/small/diagnostics.csv` show the second run at half the timestep.

### Reuse the archived trajectory

With the `film` extra installed, you can render the full 16,384-particle
movie on the CPU without repeating the simulation. Create `results/download/`
and put the following files there.

| File | Source |
|---|---|
| `positions.npy` | [Release download, 108 MiB](https://github.com/nimaronaghi/celestial-waltz/releases/download/encounter-data-v1/positions.npy) |
| `run.json` | Copy the [run configuration](../examples/encounter/run.json) from `examples/encounter/` |
| `diagnostics.csv` | Copy the [frame measurements](../examples/encounter/diagnostics.csv) from the same directory |

```bash
celestial-waltz film --input results/download --output results/render
```

The [renderer](../celestial_waltz/film.py) checks the file hashes in
`run.json` and recomputes the centers and separations. The original
[film manifest](../examples/encounter/film.json) records media hashes,
software versions and still indices.

To replay the four force modes, use a [CUDA-capable system](cuda.md#run-and-inspect).
Create `results/download/checks/` and copy the [initial snapshot](../examples/encounter/checks/frame-000.npz)
there as `frame-000.npz`. This gives the replay the archived velocities
and masses as well as positions.

```bash
python -m pip install -e ".[cuda,film]"
celestial-waltz trajectory-precision --input results/download --output results/download-precision
```

To repeat just the **long integration**, the checkout already contains
everything needed for the initial state. With the CUDA installation above,
run the following without downloading `positions.npy`.

```bash
celestial-waltz passage --input examples/encounter --backend cuda --until 150 --save-times 77 122 150 --output results/long-run
```

### Run the full experiment on CUDA

The following commands start from the original seeds. The published run
used an RTX 5060 Laptop GPU. Floating-point results can vary across systems.

```bash
python -m pip install -e ".[cuda,film]"
celestial-waltz encounter --backend cuda --count 8192 --seed 2718 --intervals 288 --substeps 4 --refine --output results/encounter
celestial-waltz film --input results/encounter --output results/film
celestial-waltz trajectory-precision --input results/encounter --output results/trajectory-precision
celestial-waltz passage --input results/encounter --backend cuda --until 150 --save-times 77 122 150 --output results/passage
celestial-waltz sensitivity --backend cuda --output results/sensitivity
```

The simulation writes `positions.npy`, `diagnostics.csv` and `run.json`.
The manifest records the initial state hash, solver hashes and environment.
The replay and passage commands check that initial state before integrating.
They regenerate it from the seeds when the input has no archived snapshot.
Compare the results with the [saved follow-up calculations](../examples/encounter/checks/).

For a smaller device comparison, run
`python -m unittest tests.test_encounter.TestCudaEncounter -v`.
The [trajectory test](../tests/test_encounter.py) evolves 2,048 particles
through 12 full steps on both devices. All recorded position and velocity
components must agree at relative and absolute tolerances of $10^{-13}$.
