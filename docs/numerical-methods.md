# Numerical methods and verification

[Project overview](../README.md) · [Run a simulation](#run-a-simulation) · [Orbit check](#analytic-circular-binary-experiment) · [CPU benchmark](#force-accuracy-and-timing-experiment) · [Physics tests](physics-verification.md)

The [CPU simulator](../nbody.py) evolves particles under Newtonian gravity.
Two experiments isolate different sources of error. The circular binary
uses direct forces so we can see how the timestep affects an orbit. The
benchmark holds positions fixed so we can measure the cost and error of
grouping distant particles in a tree.

## Setup

Start in the repository root with Python 3.10 or later. The core has no
third-party runtime dependencies. An editable install adds the
`celestial-waltz` command. Create and activate an environment for your shell.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux or macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the CPU simulator and plotting dependencies in the active environment.

```bash
python -m pip install -e ".[plot]"
```

Use `python -m pip install -e .` for the core alone and omit `--plot`.
The [simulation toolkit](toolkit.md#install-the-cpu-core-and-optional-plotting)
also shows how to use the virtual environment without activating it.
For the [field study](force-resolution.md#reproduce-or-extend-the-experiment),
install `.[study,plot]` to include NumPy. All CLI examples also work with
`python -m celestial_waltz` in place of `celestial-waltz`.

## Run a simulation

```bash
celestial-waltz simulate --initial plummer --particles 64 --steps 100 --dt 0.001 --seed 42 --mode bh --output results/simulation.json
```

Open `results/simulation.json` to inspect the configuration, final particle
states and changes in energy, momentum and angular momentum. The seed fixes
the initial draw. The elapsed time depends on the machine. Try `--mode direct`
with the same seed and a different output file to compare the two solvers.
The default integrator is leapfrog. Use `--integrator rk4` or
`--integrator euler` to change it.

Each generated particle has mass one, so this example has total mass 64.
The [static field study](force-resolution.md#what-was-compared) keeps total
mass fixed at one. Both use dimensionless units. The CLI defaults to the
Plummer model. The `spiral`, `kuzmin` and
`two_galaxies` options produce illustrative starting states. For
`two_galaxies`, `--particles` counts particles **per galaxy**.
See [initial conditions and units](physics-verification.md#other-initial-conditions-and-units)
for the physical assumptions. The [filmed encounter](encounter.md) uses a
different normalization with unit mass per group.

### Supply your own particles

This example uses the same initial state as the circular orbit check below.
It matches the finest resolution in the [saved trajectory](../examples/validation/leapfrog_trajectory.csv).
`BarnesHutSimulation` copies its input particles, so you can reuse the pair
when comparing timesteps or integrators. See the [toolkit](toolkit.md#run-a-seeded-simulation)
for another example and the older `nbody` imports.

```python
from math import tau
from celestial_waltz import BarnesHutSimulation, Particle

pair = [
    Particle(-0.5, 0, 0, 0, -0.5, 0, mass=0.5),
    Particle(0.5, 0, 0, 0, 0.5, 0, mass=0.5),
]
steps_per_period = 1024
sim = BarnesHutSimulation(
    particles=pair, dt=tau / steps_per_period, eps=0, mode="direct", integrator="leapfrog"
)
diagnostics = sim.run(3 * steps_per_period, verbose=False)
print(sim.particles[0])
print(diagnostics["relative_energy_error"])
```

The printed energy error compares the endpoints. In the saved run, the
relative error after three periods is $4.66\times10^{-15}$. The maximum
along the same trajectory is $3.54\times10^{-10}$. The
[validation report](../examples/validation/report.json) checks the maximum
so that a return close to the initial energy cannot hide earlier deviations.

### Viewer and optional tensor solver

Run `python galaxy_gui.py` from a checkout with Tkinter and a graphical
display. The [notebook](../example.ipynb) shows how to launch the viewer
and save particle positions with [SimulationRecorder](../celestial_waltz/recorder.py).
The [supplementary illustrations](figure-guide.md#supplementary-illustrations-from-the-original-simulator)
show how to interpret the historical starting states.

The [PyTorch solver](../celestial_waltz/gpu_sim.py) uses symplectic Euler. Install it with
`python -m pip install -e ".[gpu]"`. To exercise its tree on the CPU, run
`python -m celestial_waltz.gpu_sim --particles 32 --iterations 2 --seed 42 --mode bh --device cpu`.
The script runs silently. The direct mode allocates pairwise tensors and
the tree traverses Python objects. The [CUDA field benchmark](cuda.md)
uses a separate CuPy kernel and the `cuda` extra.

## Equations and numerical implementation

All quantities use consistent dimensionless units with $G=1$. For
$\mathbf r_{ij}=\mathbf x_j-\mathbf x_i$, the acceleration is

$$
\mathbf a_i = G\sum_{j\ne i}
\frac{m_j\mathbf r_{ij}}{\left(|\mathbf r_{ij}|^2+\varepsilon^2\right)^{3/2}}.
$$

The energy diagnostic uses the matching pair potential,

$$
U=-G\sum_{i<j}\frac{m_i m_j}
{\sqrt{|\mathbf r_{ij}|^2+\varepsilon^2}},\qquad
E=U+\frac12\sum_i m_i|\mathbf v_i|^2.
$$

Softening changes the force law. The circular-orbit experiment therefore uses
$\varepsilon=0$ when comparing with an unsoftened Kepler solution. Distinct
particles at exactly the same position require positive softening. An
unsoftened coincidence raises an error.

Direct summation evaluates each pair once and updates both accelerations.
The Barnes–Hut octree groups distant sources at their mass-weighted center of
mass. A node is accepted when its full width divided by the unsoftened distance
to that center is less than $\theta$. A node containing the target is always
opened. Setting $\theta=0$ opens every internal node. Leaf buckets evaluate their source
particles directly and exclude the target by identity. Bounds follow the
current particle distribution, and tree geometry is evaluated relative to the
root midpoint to reduce sensitivity to large world-coordinate offsets. Original
pair separations and anchored mass-center differences are retained for forces,
so tree recentering cannot erase a resolved close pair near a distant outlier.
Approximate tree forces need not conserve pairwise momentum exactly.

The default integrator is kick–drift–kick leapfrog. Classical RK4 and
velocity-first symplectic Euler are also available. All use the same acceleration
dispatch. If a CPU integration step encounters a numerical error, its position
and velocity changes are rolled back. Simulation time advances and the recorder
writes the new state only after the solver accepts a finite result.

## Analytic circular-binary experiment

Two particles have masses $m_1=m_2=1/2$, separation $d_0=1$, and opposite
tangential speeds $1/2$. The total mass is $M=1$, angular frequency is
$\omega=\sqrt{GM/d_0^3}=1$, and orbital period is $P=2\pi$. The first particle's
analytic trajectory is

$$
\mathbf x_1(t)=\left[-\frac12\cos t,-\frac12\sin t,0\right].
$$

Leapfrog and RK4 evolve this fixture with direct summation for three periods,
using 64, 128, 256, 512 and 1,024 steps per period. The experiment measures the
first particle's position error and the errors in energy, linear momentum and
angular momentum after each completed step. At the finest resolution the saved
trajectories include all 3,073 states per method, including the initial state.
Figure axes use $t/P$, the normalized timestep
$h=\Delta t/P$, positions divided by $d_0$, and the trajectory error
$|\mathbf x_1-\mathbf x_{1,\mathrm{analytic}}|/d_0$. Here $d_0=1$, so
normalization leaves the stored position-error values unchanged.

The observed order compares final position errors at the same physical time.

$$
p_{\mathrm{obs}}=\log_2\left[\frac{e(h)}{e(h/2)}\right].
$$

The [saved report](../examples/validation/report.json) checks all four adjacent
timestep pairs for each integrator. Conservation tests cover 256, 512 and 1,024
steps per period. The thresholds apply to this fixture and duration.

| Quantity | Acceptance criterion |
|---|---:|
| Leapfrog observed order | At least 1.8 |
| RK4 observed order | At least 3.6 |
| Maximum $\lvert E(t)-E(0)\rvert/\lvert E(0)\rvert$ | Below $10^{-4}$ |
| Maximum $\lVert\mathbf P(t)\rVert$ | Below $10^{-12}$ in code units |
| Maximum $\lVert\mathbf L(t)-\mathbf L(0)\rVert$ | Below $10^{-6}$ in code units |

Initial momentum is zero, so its norm is also its absolute drift. Momentum and
angular momentum are retained in the report even though the principal figure
focuses on trajectory and energy errors.

### Recorded results

All eight checks pass. Each row gives the final position errors after three
periods. The order columns compare each row with the one above it.

| Steps per period | Leapfrog error / $d_0$ | Leapfrog order | RK4 error / $d_0$ | RK4 order |
|---:|---:|---:|---:|---:|
| 64 | $3.0166\times10^{-2}$ | — | $5.3788\times10^{-5}$ | — |
| 128 | $7.5629\times10^{-3}$ | 1.9959 | $2.3082\times10^{-6}$ | 4.5424 |
| 256 | $1.8920\times10^{-3}$ | 1.9990 | $1.1133\times10^{-7}$ | 4.3738 |
| 512 | $4.7309\times10^{-4}$ | 1.9998 | $5.9285\times10^{-9}$ | 4.2310 |
| 1,024 | $1.1828\times10^{-4}$ | 1.9999 | $3.3840\times10^{-10}$ | 4.1309 |

The [measurements](../examples/validation/convergence.csv) show both orders
approaching their expected values. The two finest refinements bring RK4's
observed order closer to four. At 1,024 steps per period the maximum relative
energy errors were $3.5435\times10^{-10}$ for leapfrog and
$4.5581\times10^{-12}$ for RK4. RK4 uses more force evaluations per step,
so this comparison fixes the timestep while allowing computational cost to vary.

The plotted order guides use
$g_p(h)=0.4\,e(h_{\min})(h/h_{\min})^p$, with $p=2$ for leapfrog and $p=4$
for RK4. Each guide is offset below that method's finest-resolution error for
visual separation. The observed orders come directly from the numerical errors.

![Circular-orbit verification](../examples/validation/validation.png)

The orbit panel alone cannot resolve small phase errors. The accompanying
trajectory-error panel exposes those deviations, while convergence and energy
panels assess different numerical properties. Exact zeros remain in the saved
data. The logarithmic axes omit them and retain every positive measurement.

## Force accuracy and timing experiment

The [CPU benchmark](../celestial_waltz/benchmark.py) doubles the particle
count from 32 to 4,096. At each of the eight sizes it draws one set of
positions uniformly from $[-1,1]^3$ with seed 42, sets velocities to zero
and assigns mass $1/N$ to each particle. Both solvers receive the same
unchanged positions, with $\theta=0.5$ and $\varepsilon=0.05$. Reusing
the seed means larger samples contain the positions of smaller ones.

Each solver receives one untimed warmup followed by five timed acceleration
evaluations. Solver order alternates between repeats. Timings include
Barnes–Hut construction and acceleration evaluation. They exclude initialization,
integration, error calculation, plotting and file I/O.
The figure shows median wall-clock time and the interquartile range of repeated
timings. That range describes execution variability. Quantifying physical
uncertainty would require a different experiment.

For accelerations $\mathbf a_i^{\rm BH}$ and $\mathbf a_i^{\rm direct}$, the
reported force-error ratio is

$$
\eta=\sqrt{\frac{\sum_i|\mathbf a_i^{\rm BH}-\mathbf a_i^{\rm direct}|^2}
{\sum_i|\mathbf a_i^{\rm direct}|^2}}.
$$

Panel (b) shows one Barnes–Hut error per fixture as $100\eta$ percent. The raw
CSV and JSON store $\eta$ as a fraction and retain the direct reference's zero
self-error. Global normalization avoids division by individual
near-zero accelerations. A zero reference and zero approximation give zero
error. A nonzero approximation with a zero reference gives an undefined ratio.
This experiment measures forces at fixed positions. Trajectory errors also
depend on the integration method and timestep.

### Recorded results

The saved run used an Intel Core i7-14650HX laptop with CPython 3.12.14 on
Windows 11. Processor details, clock resolution, fixture hashes, package
version and the solver source hash are in
[metadata.json](../examples/force-benchmark/metadata.json). All repeated timings
are in [raw_timings.csv](../examples/force-benchmark/raw_timings.csv).

| $N$ | Direct median (ms) | Barnes–Hut median (ms) | Barnes–Hut force error (%) |
|---:|---:|---:|---:|
| 32 | 0.309 | 2.447 | 0.773 |
| 64 | 1.137 | 7.282 | 0.549 |
| 128 | 4.455 | 20.772 | 0.929 |
| 256 | 17.982 | 61.627 | 0.773 |
| 512 | 73.390 | 161.744 | 0.631 |
| 1,024 | 287.578 | 418.703 | 0.529 |
| 2,048 | 1,155.570 | 1,065.335 | 0.439 |
| 4,096 | 4,770.443 | 3,152.127 | 0.375 |

**The observed crossover lies between 1,024 and 2,048 particles.** Direct
summation had the lower median at the first six counts. Barnes–Hut had the
lower median at the last two, even including tree construction. At 4,096
particles the tree took 3.15 seconds against 4.77 seconds for direct
summation, with a relative RMS force error of 0.375%.

This bracket applies to the two Python implementations, this machine and
these particular samples. We did not test intermediate counts. The force
error was below 1% at all eight sizes, but different clustering or opening
angles can change both runtime and accuracy. The [CUDA benchmark](cuda.md)
uses a separate, blocked NumPy reference on Plummer particles.

![CPU force accuracy and runtime](../examples/force-benchmark/benchmark.png)

## Reproduction and scope

After [setup](#setup), redraw the figures from the saved experiment files.
The command writes new exports to `results/figures` and leaves the archived
measurements and figures in place.

```bash
celestial-waltz figures --validation examples/validation --benchmark examples/force-benchmark --output results/figures
```

To collect new numerical results, use fresh output directories.

```bash
celestial-waltz validate --output results/two-body --plot
celestial-waltz benchmark --counts 32 64 128 256 512 1024 2048 4096 --repeats 5 --seed 42 --theta 0.5 --output results/force-benchmark --plot
```

The [figure guide](figure-guide.md) maps the exports to their source tables
and explains physical sizing, export formats, captions and provenance.
Figure manifests record both the solver and rendering code so that you can
distinguish a redraw from a new numerical experiment.
For the validation run, check `report.json` and `convergence.csv` first. A
failed validation returns a nonzero exit status. The benchmark records each
timing in `raw_timings.csv` and the configuration and summaries in
`metadata.json`. Use a different `--theta` to see how the tree's opening
criterion affects accuracy and cost.

The circular binary tests a smooth two-body problem. It does not verify
arbitrary many-body trajectories, close encounters, long-duration dynamics, or
equilibrium galaxy models. The Plummer initializer now samples the isotropic
continuum distribution function, with separate radial and velocity-moment tests.
Finite-particle and softened equilibrium require further assessment. The spiral,
legacy `kuzmin`, and collision initializers remain illustrative. The
[physics verification report](physics-verification.md) documents these distinctions,
eccentric-orbit checks, and fixes to initial conditions. Real-galaxy inference and
claims of research novelty are outside the evidence presented here.

## Related methods and reporting guidance

[REBOUND's gravity solvers](https://rebound.hanno-rein.de/gravity/) and
[leapfrog documentation](https://rebound.hanno-rein.de/integrators/leapfrog/)
provide established comparison targets for future independent verification.
The present results use analytic two-body motion and direct summation as their
references. The [JOSS review criteria](https://joss.readthedocs.io/en/latest/review_criteria.html)
provide a useful checklist for installation, documentation, examples, and
objective verification. Their inclusion here implies no publication or endorsement.
