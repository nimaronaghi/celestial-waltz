# From a force measurement to a dynamical claim

**Which softening length keeps an isolated sphere in equilibrium?** Even for
a Plummer sphere, the answer depends on whether we measure acceleration,
density or velocity, and how long we follow the system. A particularly useful
comparison comes from [Rodionov & Sotnikova (2005), §§3–4.1, Figs. 2–4](https://arxiv.org/pdf/astro-ph/0504573).
They evolved 10,000 particles with a tree and leapfrog, varied the softening,
and compared changes in radial and speed histograms with the scatter between
independent initial samples.

| Criterion in that study | Softening in their virial units | Softening divided by Plummer radius $a$ |
|---|---:|---:|
| Minimum instantaneous mean integrated squared force error, their reference value | ≈0.05 | ≈0.085 |
| Good preservation of both histograms over the shorter interval $t\leq 100$ | ≈0.01–0.02 | ≈0.017–0.034 |

The conversion divides their lengths by $a=3\pi/16$ in units with
$G=M=1$ and initial continuum energy $-1/4$. The time limit uses their units.
At the larger softening the spatial distribution stayed close to its initial
form for longer, while the velocity distribution adjusted early. At the
smaller softenings, resolving the shorter encounters mattered. Their
recommendation depended on the duration and diagnostics.

Celestial Waltz asks a related [force estimation question](softening.md)
at a single instant. Its [calculation](../../celestial_waltz/softening.py)
compares a mass-weighted minimum with a choice that limits how much any
radial shell loses relative to its own minimum. Both use one fixed softening
for the whole model. A particle in a live system can visit several shells
in one orbit. Bounding the loss in each shell leaves open the question of
how the force errors accumulate along such a path.

## Which error is being measured?

| Comparison | Controlled variables | What the residual measures |
|---|---|---|
| Two direct implementations | Identical particles, targets, units and kernel | Arithmetic and implementation differences |
| Tree against direct summation | Same finite snapshot and softening | Grouping and arithmetic errors |
| Particle field against analytic Plummer gravity | Same total mass and scale, many independent source draws | Sampling noise and smoothing bias, plus any numerical error |
| Timestep refinement | Same initial sample, force law and final physical time | Time discretization until another error dominates |
| Evolved profiles across resolutions | Same intended continuum model, matched epochs and observables | Combined effects of sampling, relaxation, smoothing and numerical evolution |

These residuals need different references. For example, a direct sum can
agree with a second implementation to roundoff while both produce a poor
estimate of the smooth central field. More generally, the vector residual
against a continuum field equals the sum of the residual against a discrete
reference and that reference's residual against the continuum. Squaring the
sum introduces a cross term. Adding reported RMS errors in quadrature
requires evidence that this term averages to zero.

[Dehnen & Read (2011)](https://arxiv.org/abs/1105.1082) distinguish two roles
for a particle. In collisional stellar dynamics it may represent an individual
star whose encounters drive the evolution. In a collisionless model it samples
a smooth distribution, so encounters between simulation particles can create
unwanted relaxation. The Plummer probe experiment addresses the second
interpretation.

Even a mathematical convergence result answers a different question.
[Lazarovici & Pickl (2017)](https://arxiv.org/abs/1502.04608) studied the
three-dimensional Vlasov–Poisson limit with a short-distance cutoff scaling
as $N^{-1/3+\delta}$. [Feistl-Held & Pickl (2026)](https://link.springer.com/article/10.1007/s10955-026-03687-y)
treated smaller cutoffs scaling as $N^{-5/12+\delta}$ for sufficiently small
positive $\delta$. These are probabilistic results under assumptions on the
initial data, force regularization and time interval. Their exponents describe
admissible sequences in a proof. They give no finite-sample optimum for the
Plummer kernel used here.

## What a tree can hide

[Barnes & Hut (1986)](https://www.nature.com/articles/324446a0) made force
calculations cheaper by recursively grouping distant sources. The
[CPU implementation](../../nbody.py) replaces an accepted group with a
monopole and opens every group containing the target. The latter rule
prevents self-interaction. Three accuracy questions remain.

1. **How large are the outliers?** [Salmon & Warren (1994)](https://doi.org/10.1006/jcph.1994.1050)
   constructed configurations where a geometric opening criterion produces
   very large errors. A single RMS value can conceal these tails. Conversely,
   near a cancellation point a tiny absolute error can dominate the local
   fractional error. [Dehnen (2014), §§3–5](https://arxiv.org/pdf/1405.2255)
   considers normalizing by a sum of individual force magnitudes. Useful
   companions to the [global error ratio](../numerical-methods.md) are
   percentiles of absolute error in units of $GM/a^2$, broken down by radius.
2. **Does the whole system accelerate?** Independent target walks can accept
   different groups in opposite directions. [Dehnen (2000)](https://arxiv.org/abs/astro-ph/0003209)
   treats pairs of cells symmetrically to enforce equal and opposite forces.
   For the present one-sided tree, measure the net force and torque about
   the centre of mass on the source particles themselves. Massless field
   probes have no reciprocal force, so a probe residual cannot test this
   symmetry.
3. **Do errors persist across steps?** [Springel et al. (2021)](https://arxiv.org/pdf/2010.03567)
   measured correlations in GADGET-4 (Figs. 25–27)
   between successive force-error directions and tested random root
   placement. [Barnes (2026), Treecode2 I, §§3–4](https://academic.oup.com/mnras/article/547/1/stag272/8475338)
   shows how averaging over root position, orientation and size suppresses
   bulk forces and torques on static systems. The current CPU tree follows
   the bounding box. Translating every particle and recomputing that box
   leaves their relative geometry essentially unchanged. A more revealing
   test rotates a snapshot, evaluates the tree, rotates accelerations back
   and compares them with the original direct sum.

The third question matters even when the first two checks look good. With a
fixed step $h$ and force errors $\mathbf e_k$ evaluated along a prescribed
path, the mean squared accumulated velocity kick is

$$
\mathbb E\left\lVert h\sum_k \mathbf e_k\right\rVert^2
=h^2\sum_{k,\ell}\mathbb E[\mathbf e_k\cdot\mathbf e_\ell].
$$

An ensemble of snapshots at one time estimates one diagonal term. Persistent
errors in the same direction can accumulate coherently. In a live simulation
the path also changes, so the identity alone cannot predict the resulting
orbit error.

## The Plummer core and the choice of timestep

For the [Plummer model (1911)](https://academic.oup.com/mnras/article/71/5/460/972150),
the [analytic potential](../physics-verification.md) gives a useful local
check. Expanding about the origin yields

$$
\mathbf g(\mathbf r)=-\frac{GM}{a^3}\mathbf r
+O\left(\frac{GM r^3}{a^5}\right),\qquad
\omega_{\rm core}^2=\frac{GM}{a^3}.
$$

Acceleration vanishes at the centre while the orbital frequency stays
finite. A timestep proportional to the inverse square root of the acceleration
magnitude can become excessively long there. [Grudić & Hopkins (2020), Figs. 2–4](https://arxiv.org/pdf/1910.06349)
used the local force gradient
to estimate the dynamical time and found a particular advantage in their
Plummer test. They used spline softening with a *Plummer-equivalent* length.
Their central timescale argument applies here, while their numerical
tolerances depend on the solver and kernel.

The repository's [binary experiments](../numerical-methods.md) already report
position and energy errors separately. [Rein, Brown & Tamayo (2019)](https://arxiv.org/abs/1908.03468)
give a striking reason for doing so. In their 20 Myr Solar System test,
symplectic correctors reduced energy error by roughly three orders of
magnitude without a corresponding improvement in secular frequencies.
Their planetary integrator differs from the fixed-step leapfrog used here.
The transferable lesson is to measure the observable itself. For a difficult
small-system test, [Rein & Spiegel's IAS15 (2015)](https://arxiv.org/abs/1409.4779)
provides an independent adaptive, high-order comparison if the force law,
initial conditions and output times match.

Over longer periods the comparison also depends on what constitutes
agreement. [El-Zant, Everitt & Kassem (2019)](https://arxiv.org/abs/1804.06920)
studied reversibility and step refinement in small spherical systems. They
found an early stage of exponential divergence and later differences between
phase mixing and diffusion of orbital integrals. Individual trajectory
errors are informative over short, well-resolved intervals. At later times
use distributions of several physical observables across realizations.

## How to test equilibrium and relaxation separately

[Barnes (2012), §4.3](https://arxiv.org/pdf/1205.2729) compared initial
velocities drawn from distribution functions for the original and the
smoothed potentials in cusped models. Smoothing changes the potential in
which the particles must be stationary. In Celestial Waltz the isotropic
Plummer sampler uses the original continuum potential. Evolving it with
positive softening can induce an initial adjustment even when the force
calculation and time integration are accurate.

There is a simple check specific to the implemented pair law. Let $K$ be
kinetic energy in the centre-of-mass frame and $I$ the mass-weighted sum
of squared distances from that centre for a finite isolated sample.
Differentiating $I$ twice and pairing the forces gives

$$
\tfrac12\ddot I=2K+W_\varepsilon,\qquad
W_\varepsilon=-G\sum_{i<j}
\frac{m_i m_j r_{ij}^2}{(r_{ij}^2+\varepsilon^2)^{3/2}}.
$$

Here $W_\varepsilon$ is the force virial. Each term equals the corresponding
[pair potential energy](../physics-verification.md) times
$r_{ij}^2/(r_{ij}^2+\varepsilon^2)$. Only at zero softening do these sums
coincide for distinct particles. Use $2K/|W_\varepsilon|$ for the virial
diagnostic and $K+U_\varepsilon$ for energy conservation. A ratio near one
can coexist with changes in the velocity distribution. The identity is
for the exact pair force. For a tree, also compute the virial directly
from the accelerations it actually returned.

Two studies help distinguish the transient response from subsequent
relaxation. [Vasiliev (2015), §5.1 and Fig. 1](https://arxiv.org/pdf/1411.1757)
evolved a $10^5$-particle Plummer sphere for 100 time units with $G=M=a=1$,
grouped particles into 100 energy bins and estimated diffusion from the
growth of squared changes in individual energies and angular momenta.
Temporal smoothing of the field strongly suppressed fluctuations in that
experiment. [Sellwood (2015), Fig. 4 and §§5.2–5.3](https://arxiv.org/pdf/1504.06500)
found only mild dependence on the force method for his live spherical
models, with energy diffusion scaling roughly as $N^{-1}$ for inhomogeneous
models and closer to $N^{-1/2}$ for a uniform sphere. These comparisons
vary different aspects of the calculation. Changing the spatial force
solver can preserve large-scale fluctuations that averaging the field
over time suppresses.

## A follow-up experiment for this code

The following design would test the transfer from static accuracy to
dynamics. It is a proposal, separate from the saved measurements.

1. **Fix the physical model.** Use $G=M=a=1$. For the existing unit-mass
   Plummer initializer, assign each particle mass $1/N$ and divide the
   generated velocities by $\sqrt N$. Use the same initial draw at every
   softening for each seed. Record the centre and bulk velocity.
2. **Resolve the time evolution.** Include the global and balanced choices
   and bracket both with additional softenings. For each softening use
   direct forces and compare steps $h$,
   $h/2$ and $h/4$ at matched times in units of $\sqrt{a^3/(GM)}$. Retain
   a small-system reference before varying the opening angle or precision.
3. **Track distinct observables.** Measure radii enclosing 10, 50 and 90
   per cent of the mass, speed quantiles, virial ratio, energy drift and
   net momentum. Compare early adjustment and later diffusion separately.
   Include the scatter between two independent initial draws as a baseline
   for profile differences.
4. **Estimate uncertainty across systems.** Compare matched differences
   across independent seeds, keeping all outputs from one realization
   together when resampling. Check whether the softening preferred by the
   force statistic also preserves each profile over the chosen duration.

## Limits on galaxy interpretation

The same need to specify the observable appears in larger calculations.
[Power et al. (2003)](https://arxiv.org/abs/astro-ph/0201544) varied
particle number, force accuracy, softening and timesteps in a cold dark
matter halo and evaluated circular velocity as a function of radius.
[Ludlow, Schaye & Bower (2019)](https://academic.oup.com/mnras/article/488/3/3663/5528322)
found about 10% convergence of median circular velocity profiles for
$t_{\rm relax}/t_{\rm H}\gtrsim 0.177$ under their resolution and timestep
conditions. For the different question of tidal mass loss,
[Chiang, van den Bosch & Schive (2026)](https://astro.theoj.org/article/155367-universal-numerical-convergence-criteria-for-subhalo-tidal-evolution)
reported a requirement of at least 20 Plummer-equivalent softening lengths
across the instantaneous tidal **radius** in their tree simulations. An
isolated sphere has neither a cosmological expansion history nor a host
tidal field. These thresholds belong to those experiments.

Finally, [Yurin & Springel (2014)](https://arxiv.org/abs/1402.1623)
iteratively adjusted velocities so the time-averaged orbital density
reproduced the target galaxy. For the repository's illustrative disks,
the first comparable check would be an isolated control for each progenitor.
Only then could we distinguish changes caused by an encounter from changes
the disk would undergo on its own.

---

**Review scope.** This targeted review covers 22 works published from 1911
through 2026. Searches combined Plummer equilibrium, energy diffusion,
Vlasov–Poisson cutoffs, tree force correlations, timestep criteria and halo
convergence. Selection favoured papers with an explicit reference solution,
error statistic or convergence condition. Links lead to articles or author
manuscripts, with section and figure numbers referring to the linked version.
The review separates results from other codes from the
[checks implemented here](../physics-verification.md).
