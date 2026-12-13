# How much gravitational softening is enough?

At $N=10{,}000$, classic fits put the best Plummer softening near 8% of
the sphere's scale radius. **Best for which part of the sphere?** The
fits average over the mass distribution. A weak field in the outskirts
can contribute little to that average even when the choice of softening
makes its local error considerably worse.

The [force-resolution experiment](../force-resolution.md) asks how much
global accuracy one must give up to keep each of three mass shells close
to its own best result. The comparisons below separate established
results from this particular choice of objective. All forces here are
accelerations, or forces per unit test mass.

## Two different Plummer scales

The [Plummer model (1911)](https://doi.org/10.1093/mnras/71.5.460)
describes the distribution of mass in the whole system. Its scale
radius $a$ sets the shape of the density and the smooth Newtonian field.
In units $G=M=a=1$ these are

$$
\rho(r)=\frac{3}{4\pi}(1+r^2)^{-5/2},
\qquad
\mathbf g(\mathbf x)=-\frac{\mathbf x}{(1+r^2)^{3/2}}.
$$

The **softening length** $\varepsilon$ sets how a *single source*
contributes to a computed field. [Aarseth (1963)](https://doi.org/10.1093/mnras/126.3.223)
modified short-range forces in early cluster integrations.
[Barnes (2012)](https://arxiv.org/abs/1205.2729) explains the equivalent
density-smoothing view. The Plummer pair kernel gives the field of a
Plummer cloud of scale $\varepsilon$ centered on each sampled point.
The ensemble mean is then the field of the original density convolved
with that cloud. Simply adding $\varepsilon^2$ to $a^2$ in the analytic
field generally gives a different model.

This distinction matters for a convergence test. If $\varepsilon$ stays
fixed while $N$ grows, the sampled field converges to the smoothed field.
The discrepancy from $\mathbf g$ can persist at arbitrarily high particle
count. Comparing two solvers on the same softened particles, as in the
[tree benchmark](../numerical-methods.md), addresses a separate error.

## Which error does the experiment minimize?

[Merritt (1996), equations 2–5](https://arxiv.org/pdf/astro-ph/9511146)
compared two ways of averaging the squared vector residual. Their ensemble
means are usually called MISE and MASE. The choice of target matters at
finite $N$.

| Quantity | Where gravity is evaluated | What is averaged |
|---|---|---|
| Mean integrated squared error (MISE) | At points independent of the sampled sources | Squared vector error integrated with the analytic mass density, then averaged over source draws |
| Mean average squared error (MASE) | At the sampled particles themselves | Squared vector error averaged over particles with self-force excluded, then over draws |
| Shell mean squared error | At independent points within a specified mass interval | The conditional version of MISE within that shell |

An exact identity explains the distinction. Let $\mathbf K$ be the
acceleration at a fixed target $\mathbf x$ from one random unit source
with positive softening. Write $\boldsymbol\mu=\mathbb E\mathbf K$ and
$V=\mathbb E\lVert\mathbf K\rVert^2-\lVert\boldsymbol\mu\rVert^2$,
including all three components. With $N$ independent sources of mass
$1/N$, the mean squared error at an independent probe is

$$
L_{\rm probe}(\mathbf x)
=\lVert\boldsymbol\mu-\mathbf g\rVert^2+\frac{V}{N}.
$$

For a particle at the same location there are $N-1$ independent
contributors, each still of mass $1/N$. Conditioning on its position gives

$$
L_{\rm particle}(\mathbf x)
=\left\lVert\left(1-\frac1N\right)\boldsymbol\mu-\mathbf g\right\rVert^2
+\frac{N-1}{N^2}V.
$$

Integrating the first expression gives MISE and the second gives MASE
under these sampling conventions. A solver that rescales the remaining
masses, recenters every sample or creates correlated pairs changes this
calculation. Averaging a radial **component** alone also discards
transverse fluctuations. Spherical symmetry makes the mean force radial
but leaves the transverse variance.

A useful limit follows directly from the density above. At the origin,
$\mathbf g=\boldsymbol\mu=0$ by symmetry. With $\varepsilon=1$,

$$
L_{\rm probe}(0)=\frac{3}{N}\int_0^\infty
\frac{r^4}{(1+r^2)^{11/2}}\,dr=\frac{8}{105N}.
$$

At zero softening, the mean squared error diverges at any probe with
positive smooth density. A separation $s$ contributes a factor $s^{-4}$
from squaring the Newtonian force and only $s^2\,ds$ from the volume
element. A particular realization can still return a finite force.

## Quantitative comparison with the classic fits

[Merritt (1996), §3](https://arxiv.org/pdf/astro-ph/9511146) used a
radial grid and independent realizations. [Athanassoula et al. (1998)](https://doi.org/10.1046/j.1365-8711.1998.01102.x)
expanded the particle range on GRAPE hardware and examined roundoff,
direct summation and tree grouping. [Athanassoula et al. (2000), §§2–3,
5 and 7](https://arxiv.org/pdf/astro-ph/9912467) compared different
density profiles, kernels and error measures. Their Plummer model
retained 99.9% of the mass before normalization. Their Table 1 also
reports a rescaling by half-mass radius, so the choice of row matters.

The last column below evaluates each published fit at $N=10^4$. Lengths
use $a=1$. Loss is in squared acceleration units with no extra multiplier.

| Source and estimator | Fitted optimal length | Fitted minimum loss | Length and loss at $10^4$ |
|---|---:|---:|---:|
| Merritt (1996), eq. 7, MISE | $1.1N^{-0.28}$ | $0.21N^{-0.66}$ | 0.0834 and 0.000481 |
| Athanassoula et al. (1998), radial MISE as summarized in §3.2 of the 2000 paper | $0.98N^{-0.26}$ | $0.22N^{-0.68}$ | 0.0894 and 0.000419 |
| Athanassoula et al. (2000), Table 3, radial MISE, $p=2$ | $0.79N^{-0.25}$ | $0.36N^{-0.72}$ | 0.0790 and 0.000475 |
| Athanassoula et al. (2000), Table 1, unscaled Plummer MASE | $0.84N^{-0.25}$ | $0.32N^{-0.72}$ | 0.0840 and 0.000422 |
| Celestial Waltz, untruncated MISE | Grid minimum | Numerical quadrature | **0.0833 and 0.000438** |

These fits span different ranges. Merritt's Plummer examples run from
30 to 30,000 particles. The 1998 radial fit covered 30 to 300,000. The
2000 Table 1 fits used six counts from 1,000 to 300,000. Even for one
kernel, a power law over a finite range can drift as the range changes.

At $N=1{,}000$ Merritt's Fig. 1 discussion gives a minimum near 0.16
with roughly 60% of the error from variance. The calculation below gives
0.1523 and 66.4%. At $N=10{,}000$ it gives 0.0833 and 71.4%. These are
checks of scale and trend. Differences in truncation, quadrature,
sampling, grid resolution and the fitting procedure limit the precision
of comparisons with published curves.

Run this comparison with NumPy from the repository root. It applies
the [quadrature code](../../celestial_waltz/softening.py) to two
historical particle counts on the full study grid.

```python
from celestial_waltz.softening import grid, integrate

curve = integrate(grid(256), order=64)
for n in (1000, 10000):
    mse = curve.weights @ curve.loss(n)
    j = mse.argmin()
    fraction = (curve.weights @ curve.variance)[j] / (n * mse[j])
    print(n, curve.eps[j], mse[j], fraction)
```

## A single length for several regions

[Zhan (2006), §§2–4](https://arxiv.org/pdf/astro-ph/0507237) derived
semi-analytic acceleration moments using a Poisson approximation and
compared them with direct sums. The paper asks what happens when the
priority is one small radius. In its $10^5$-particle Hernquist example,
tuning to $r=0.01$ reduced the reported local error from 55% to 30%,
while the average rose from 6.7% to 7.2%. These are the paper's
fractional errors in a cusped model. Its figures show how a small
change to an average can conceal a large local difference.

One technical detail matters when adapting Zhan's equation 7. For
independent Poisson counts of mean total count $N$ and particle mass
$1/N$, the variance term is $\mathbb E\lVert\mathbf K\rVert^2/N$.
Conditioning on exactly $N$ sources removes the contribution
$\lVert\boldsymbol\mu\rVert^2/N$ from fluctuations in total count.
The probe calculation above includes this subtraction.

The effect also appears across components. [Price & Monaghan (2007),
§4.3.2 and Fig. 4](https://arxiv.org/pdf/astro-ph/0610872) placed two
equal-mass Plummer spheres of scale radii 1 and 0.1 together. The
compact component dominated the total squared error. Tuning a fixed
spline length to it raised the diffuse component's error by more than
an order of magnitude relative to that component's own minimum.
Adaptive softening recovered much of the difference.

Celestial Waltz keeps **one constant length** and varies the decision
rule. Let $L_s(\varepsilon)$ be the probe loss in shell $s$ and
$L_s^*$ its minimum on the same grid. Compare the mass-weighted
minimum with

$$
\underset{\varepsilon}{\operatorname{argmin}}\quad
\max_s\left(\frac{L_s(\varepsilon)}{L_s^*}-1\right).
$$

This is a finite **minimax relative regret** criterion, a decision rule
also studied by [Assavapokee et al. (2008)](https://doi.org/10.1016/j.cor.2006.10.013).
Here the scenarios are mass shells. An excess of 0.21 means 21% higher
mean squared error than that shell's own best setting, equivalent to
10% higher RMS error. It says nothing about the error of the worst
individual particle. A shell with very small absolute errors can
determine the result, so both the global cost and shell losses matter.
The comparison applies to the selected boundaries and grid.

For example, in the [saved quadrature results](../../examples/softening/policies.csv)
at $N=4096$, the inner and outer shells each contain 20% of the mass.
At the global optimum the outer shell accounts for only **0.21%**
of the integrated squared error, computed as $0.2L_{\rm outer}/L_{\rm global}$.
Its own loss is 46.2% above its minimum. Imposing a 5% cap on the
global increase and minimizing the largest shell excess reduces that
excess to 27.4%, at a global cost of 4.84%. The unconstrained balanced
choice gets to 16.5% at a cost of 15.5%. This shows why a large
regional improvement and a small change in the whole-system score
can both be real.

The contribution here is the quantified cost of this compromise for
a fixed-$N$ Plummer ensemble with independent probes. Earlier work
already established the bias–variance tradeoff, radial optimization
and the tension between components. The criterion is one way of
expressing a scientific priority. A study focused only on the core
could rationally choose a different loss.

## Changing the kernel changes the problem

[Dehnen (2001), §§2–3](https://arxiv.org/pdf/astro-ph/0011568)
explains why the empirical quarter-power fits warrant care. For a smooth
density and a kernel with a finite, nonzero leading bias coefficient,
the small-length approximation to the integrated loss has the form

$$
A\varepsilon^4+\frac{B}{N\varepsilon}.
$$

Minimization gives $\varepsilon_{\rm opt}\propto N^{-1/5}$, with
variance four times squared bias at the minimum. The coefficient in
this expansion diverges for the long-tailed Plummer kernel. Dehnen
reports a local empirical slope near 3.3 for integrated squared bias at
$\varepsilon\sim0.01$ in scale-radius units. Neither 3.3 nor a fitted
quarter power is a general Plummer scaling law.

Two practical comparisons clarify what a different kernel would change.

- **Match a physical property.** The spline in
  [Garrison et al. (2021), *Abacus*, Fig. 4](https://arxiv.org/pdf/2110.11392)
  uses a support radius of about $2.16\varepsilon_{\rm P}$ to match the
  small-separation orbital time of Plummer softening. Other splines can
  have other conversion factors. Comparing kernel names and numerical
  lengths alone leaves the effective resolution ambiguous.
- **Match the observable.** [Vasiliev (2013), §6.3 and Fig. 15](https://arxiv.org/pdf/1307.8116)
  found a clear minimum in integrated relative force error for a
  spatially varying Plummer length in frozen Dehnen models. The
  potential error favored zero softening in the same comparison.
  [De Rijcke, Fouvry & Dehnen (2019)](https://arxiv.org/abs/1812.07001)
  found that kernels designed to cancel leading bias improved estimates
  of unstable spiral frequencies in razor-thin disks. Those frequencies
  probe collective dynamics in a different geometry.

## From local estimates to adaptive dynamics

Local optima can motivate an adaptive model. They do not define its
equations of motion. If a softening length depends on position, the
gradient of the interaction potential includes the derivative of that
length. Using each target's preferred value independently can also
break the symmetry between a pair of particles.

[Price & Monaghan (2007), §§2–3](https://arxiv.org/pdf/astro-ph/0610872)
derived a conservative density-dependent formulation with an extra
force term. [Iannuzzi & Dolag (2011)](https://arxiv.org/abs/1107.2942)
implemented this approach in GADGET and measured stronger small-scale
clustering. [Das, Deb & Baruah (2021)](https://doi.org/10.3847/1538-4357/abe94d)
tested individual lengths using an additional local factor multiplying
$(m_i/\rho_i)^{1/3}$ in Plummer configurations and reported weaker
sensitivity to the number of neighbors. These experiments address
different tests of a proposed rule, from static error to its effect on
structure formation.

[Hopkins et al. (2023), Figs. 1–3 and Appendix D](https://arxiv.org/pdf/2212.06851)
generalized conservative adaptation to different species, gravity-based
rules and timestep criteria. Their Plummer tests show longer adaptive
lengths in the outskirts. Mean fractional acceleration errors varied
weakly among their reasonable prescriptions and depended strongly on
enclosed particle count. This can coexist with a large fractional
increase in a shell's *squared* loss. They measure a different norm,
sample the particles and change the force rule.

The strongest reason to run a separate dynamics test comes from
[Mostoghiu Paun et al. (2025)](https://arxiv.org/abs/2507.16930).
Tidal adaptation improved idealized filament force accuracy, yet
spurious halo counts changed little in their cosmological runs with
optimized initial conditions. The distinction matters in several
other settings.

| Target observable | Relevant evidence | Implication for interpretation |
|---|---|---|
| Inner density and circular speed | [Zhang et al. (2019)](https://arxiv.org/abs/1810.07055) improved resolution with smaller lengths in their halo suite, then saw excess central density at very small lengths. | Check both sides of a candidate minimum. |
| Halo rotation curves | [Mansfield & Avestruz (2021)](https://arxiv.org/abs/2008.08591) found softening-dependent differences across simulation suites and modeled population-level biases. | Calibrate the observable under the intended simulation settings. |
| Two-point correlation function | [Garrison, Joyce & Eisenstein (2021)](https://arxiv.org/abs/2102.08972) found a mass-resolution limit beyond which finer force resolution brought little benefit in their self-similar tests. | Particle count and force resolution constrain different errors. |
| Tidal survival | [van den Bosch & Ogiya (2018)](https://arxiv.org/abs/1801.05427) identified excessive mass loss from inadequate force resolution and amplification of sampling noise. [Chiang et al. (2026)](https://arxiv.org/abs/2510.26901) also found spurious survival in poorly mass-resolved systems. | Assess the distribution of outcomes over independent realizations. |

The companion [dynamics review](dynamics.md) develops tests for this
repository's integrators, equilibrium initialization and relaxation.

---

**Scope and search.** This targeted review covers 22 works published
from 1911 to 2026. Searches in December 2026 combined
*Plummer*, *optimal softening*, *force MISE*, *MASE*, *radial bias*,
*acceleration variance*, *adaptive softening*, *minimax relative regret*
and *numerical convergence*. Citation trails from Merritt, Athanassoula,
Dehnen, Zhan and Hopkins guided follow-up. The comparison prioritizes
studies that state the kernel, target, error measure or observable.
Section and table references follow the linked versions. This selection
cannot establish priority for a method.
