# Close passage of two Plummer spheres

[Overview](../README.md) · [1080p movie](../examples/encounter/encounter.mp4) · [Measurements](../examples/encounter/diagnostics.csv) · [Run configuration](../examples/encounter/run.json)

Two spherical particle clouds pass close to each other under their mutual gravity. The colors retain the identity of each particle's starting cloud. Watch the rings as the bright centers move past one another. The rings follow the centers of mass of **all** the particles of each original group, including those outside the frame.

[![Two Plummer spheres, their projected centroids and the measured three-dimensional separation at closest recorded passage](../examples/encounter/closest.png)](../examples/encounter/encounter.mp4)

| Frame | Code time | Separation in scale radii | Full resolution |
|---:|---:|---:|---|
| 0 | 0 | 10.53043 | [Initial state](../examples/encounter/start.png) |
| 138 | 11.5 | 1.78952 | [Smallest sampled separation](../examples/encounter/closest.png) |
| 288 | 24 | 8.09133 | [Final state](../examples/encounter/end.png) |

The image shows the $x,y$ plane. The graph uses the three-dimensional distance $d=\lVert\bar{\mathbf x}_A-\bar{\mathbf x}_B\rVert$. Its faint line shows the complete recorded history and its bright line tracks playback. The video uses all 289 saved positions at 24 frames per second. The [GitHub preview](../examples/encounter/preview.gif) takes every third frame, including the closest sample, then pauses before looping. Time always advances within a run.

### What can we infer?

The two groups approach, overlap in projection and separate again over the interval shown. The calculation tracks a fixed membership for each group. A particle can travel with the opposite group and still contribute to its original centroid. Centroid separation alone cannot tell us whether the two cores will eventually merge or which particles remain bound.

This is one seeded dynamical illustration in dimensionless units. A controlled comparison of structural changes would need isolated runs, more realizations and resolution tests. The [static force study](force-resolution.md) measures an independent quantity using a different ensemble. Its 5% budget does not apply to this film. See the [dynamics review](literature/dynamics.md) for the distinction.

## From initial conditions to movie frames

1. Draw two independent sets of 8,192 positions and velocities with the repository's [isotropic Plummer sampler](../nbody.py) and seeds 2718 and 2719. Use $G=1$, Plummer scale $a=1$, and mass **one per cloud**. Each particle has mass $1/8192$. The original sampler assumes unit particle mass, so divide its internal velocities by $\sqrt{8192}$.
2. Remove each finite sample's mean position and velocity once. Offset A to $(-5,-1.65,0)$ with bulk velocity $(0.39,0,0)$ and B to the opposite state. Each cloud starts from an isolated continuum distribution. The companion, finite sampling and softened force preclude exact equilibrium.
3. Evolve all 16,384 particles as **one interacting system** with Plummer softening $\varepsilon=0.08a$. This fixed value is an illustrative choice. The time unit is $\sqrt{a^3/(GM_{\rm cloud})}$. No conversion to years is assumed.
4. Use kick–drift–kick leapfrog with $h=1/48$. The CPU updates positions and velocities in FP64. Each drift supplies fresh source and target coordinates to the [tiled CUDA acceleration kernel](../celestial_waltz/gravity.cu). A second CUDA kernel evaluates the pair potential for diagnostics at recorded times. Positions and accelerations cross the host/device boundary. The [standalone kernel timings](cuda.md) cannot be used as movie production times.
5. Save the initial state and every fourth full step. Rerun at $h/2$, recording every eighth step. Compare matching times without interpolation. The movie always shows the original step size.

The [renderer](../celestial_waltz/film.py) uses a fixed camera at 78 pixels per scale radius on a 1,320 by 1,080 pixel field. Each point deposits its weight into four neighboring pixels. Gaussian smoothing at three display scales and a fixed nonlinear intensity map let us see faint particles and bright cores together. The two colors are display choices, with no physical luminosity or temperature calibration. The model has no walls at the edge of the picture.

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

Halving the step reduces the largest sampled relative energy error by a factor of 4.00. The two centroid separations differ by at most $1.514\times10^{-4}a$. The largest RMS position difference across matched particles is $9.06\times10^{-4}a$. The agreement is specific to the sampling cadence, this time interval and this initial state. The continuous minimum may fall between samples. Neither run is an exact solution.

**Reading the data.** Each [CSV row](../examples/encounter/diagnostics.csv) contains the time, both centroids, instantaneous separation, kinetic and potential energies, total energy and conservation checks. The relative energy error is $\lvert E(t)-E(0)\rvert/\lvert E(0)\rvert$. Drift columns store norms of differences from the initial vectors in code units. The `fine_` columns use the smaller step. The final two columns compare the two runs. [Tests](../tests/test_encounter.py) compare a smaller encounter to the original direct integrator and a softened binary to a known orbit.

## Reproduction

From an activated Python environment in the checkout, use fresh output directories. A small CPU example exercises the integration, time series, encoding and stills with 128 particles.

```bash
python -m pip install -e ".[film]"
python -m celestial_waltz.encounter --backend cpu --count 64 --refine --output results/small
python -m celestial_waltz.film --input results/small --output results/small-film
```

To reproduce the published configuration on a compatible NVIDIA GPU, use the following commands. The original run used an RTX 5060 Laptop GPU. The renderer can also run on a CPU-only machine with the saved simulation directory.

```bash
python -m pip install -e ".[cuda,film]"
python -m celestial_waltz.encounter --backend cuda --count 8192 --seed 2718 --intervals 288 --substeps 4 --refine --output results/encounter
python -m celestial_waltz.film --input results/encounter --output results/film
```

The simulation writes `positions.npy`, `diagnostics.csv` and `run.json`. The full 108 MiB position array stays local. Its digest is recorded alongside the initial state hash, solver hashes and environment. Reproduction on other hardware may differ in floating-point details. Before rendering, the code checks the saved measurement hashes and independently reconstructs both centroids and separations from the particles. The [film manifest](../examples/encounter/film.json) records media hashes, software versions and still indices. The [media tests](../tests/test_film.py) decode the movie and compare the three stills with their matching video and GIF frames.
