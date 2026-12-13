# Changelog

## Unreleased

- Reuse device buffers for the four trajectory replays and support initial
  states from the archive. Compare input rounding with arithmetic error
  and separate early and late measurements at 32,768 particles.
- Extend the CPU benchmark to 4,096 particles. Make Plummer the default
  model for `simulate` and move helper modules under `celestial_waltz`.
- Test Python 3.10 through 3.13 on Linux and Windows. Compile each CUDA
  mode to PTX on a CPU runner and exercise the installed command line.
- Standardize thirteen scientific figures with STIX text and math, external
  captions, embedded PDF fonts, editable SVGs and 600 dpi previews. Add
  count maps with two center definitions, a paired control figure, the gallery coordinates
  and automated layout checks.
- Repeat the full Plummer force study with 2,560 new clouds. Publish all
  paired estimates and check both sets of intervals from the raw samples.
- Extend the circular-orbit verification through 1,024 steps per period.
- Retire the empty recorder output and the duplicate animation in the root.
  Keep the original illustration under `images/`.
- Add a two-cloud encounter movie and time series. Reproduce the same
  leapfrog calculation on NumPy or CUDA, and compare a second timestep
  at identical epochs. Render a movie with the optional `film` extra.
- Track three timesteps and two center definitions to time 150 at all
  1,801 epochs. Add 24 smaller encounters and eight isolated controls.
- Replay the encounter with four CUDA force modes at fixed host precision.
  Compare matched particles and publish the displacement history.
- Check six complete particle snapshots, rendering and conservation
  diagnostics on CPU in CI. Verify GPU trajectories locally.
- Document the timing shift at the largest benchmark size and report
  static force errors relative to the RMS field strength.

## 0.3.0 — Plummer force resolution and CUDA gravity

- Compute expected acceleration error by mass shell with a fixed-count
  bias and variance calculation. Compare global, minimax and constrained
  softening choices and record quadrature and grid refinement.
- Add blocked NumPy and tiled CUDA field evaluation for independent probes
  or particle targets, with FP32, compensated FP32, mixed and FP64 sums.
- Publish paired particle ensembles, bootstrap intervals, GPU timings,
  numerical checks, figure generation and a three-part literature review.
- Keep the dependency-free core and existing PyTorch solver available.
  Install the optional `study` or `cuda` extras for the new computations.

## 0.2.0 — Numerical verification and reproducible experiments

- Correct direct-force accumulation, mass-weighted tree centers, dynamic tree
  bounds, and self-interaction handling for close or coincident particles.
- Build trees in a local coordinate frame and restore state after failed CPU steps.
- Preserve physical close-pair separations independently of tree partition
  coordinates, including systems with very distant outliers.
- Replace the Plummer toy velocity prescription with the isotropic continuum
  distribution, and center/deboost collision components before placing them.
- Verify softened force–potential consistency, eccentric unequal-mass Kepler
  motion, invariants, symmetry, time reversal, and initial-state distributions.
- Make GUI timestep/softening displays match actual code units and cull invisible
  particles instead of pinning them to image boundaries.
- Centralize acceleration dispatch, remove per-step Python thread pools, and
  support copied particle fixtures and explicit random seeds.
- Use leapfrog by default; retain symplectic Euler and RK4.
- Add robust energy, momentum and angular momentum diagnostics.
- Correct tensor force direction and tree handling; add optional parity tests.
- Add an installable package and simulation, validation and benchmark commands.
- Add analytic two-body reports, repeated force benchmarks, raw results and metadata.
- Replace smoke-only checks with numerical regression tests and configure CI.
- Document model limitations and illustrative galaxy initial conditions.
- Add a shared scientific figure style with fixed physical dimensions, vector
  PDF/SVG and 600 dpi PNG exports, standalone captions, and provenance manifests.
- Plot timing medians and interquartile ranges alongside force accuracy;
  preserve zero and undefined measurements without artificial log-axis floors.
- Add a `figures` command to redraw saved data without rerunning experiments,
  export regression tests, and research-style methods and figure documentation.
