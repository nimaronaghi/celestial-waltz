# Literature review · Numerical gravity from field estimates to CUDA

[Project overview](../../README.md) · [New calculation](../force-resolution.md) · [Hardware measurements](../cuda.md)

**How do we know the acceleration we compute is accurate enough?** Answering that question requires separate checks of the physics represented by a particle sample, the algorithms used to evolve it, and the arithmetic running on the hardware. The chapters below synthesize about 60 distinct research works and technical chapters, from Plummer's 1911 model through studies and preprints available in December 2026.

| Chapter | Central question | What it contributes to this project |
|---|---|---|
| [1 · Gravitational softening](softening.md) | How much smoothing recovers the underlying field? | Four published scaling fits, the difference between particle and independent probe errors, fixed counts versus Poisson noise, kernel choice and adaptive schemes |
| [2 · Dynamics and convergence](dynamics.md) | When does an accurate snapshot support a dynamical claim? | Tree errors and correlations, relaxation, force and timestep convergence, equilibrium, limits of transferring halo criteria to an isolated model |
| [3 · GPU algorithms and precision](gpu.md) | How should a faster calculation be judged? | Direct tiles, summation, numerical precision, GPU trees and multipoles, measurement boundaries and fair comparisons |

## Evidence that shaped the experiment

| Established result | Decision in Celestial Waltz |
|---|---|
| [Merritt (1996)](https://arxiv.org/abs/astro-ph/9511146) and [Athanassoula et al. (2000)](https://arxiv.org/abs/astro-ph/9912467) found an intermediate softening that minimizes force error. [Dehnen (2001)](https://arxiv.org/abs/astro-ph/0011568) showed why kernel shape matters. | Retain the repository's Plummer interaction and benchmark the global optimum against the published fits. Avoid transplanting a compact-kernel exponent. |
| [Zhan (2006)](https://arxiv.org/abs/astro-ph/0507237) studied local force accuracy. [Price & Monaghan (2007)](https://arxiv.org/abs/astro-ph/0610872) showed why one scale can serve two components poorly. | Quantify the cost of protecting three mass shells while retaining one constant softening. Compare global, minimax and budget-constrained choices on the same grid. |
| [Rodionov & Sotnikova (2005)](https://arxiv.org/abs/astro-ph/0504573) found different choices for instantaneous force accuracy and long-term structural stability. [Barnes (2012)](https://arxiv.org/abs/1205.2729) linked softening to smooth density and equilibrium. | Keep velocities, orbital evolution and galaxy inference out of this force experiment. Report bias and variance against an unsoftened continuum of known mass. |
| [Nyland, Harris & Prins (2007)](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda) tiled all-pairs gravity. [Higham (1993)](https://doi.org/10.1137/0914050) studied summation errors. [Garrison et al. (2021)](https://arxiv.org/abs/2110.11392) investigated precision in a production gravity code. | Reuse source tiles, test compensated and mixed accumulation, compare all targets against blocked CPU sums and publish both GPU-resident and host-to-host times. |

## What this work adds

The [experiment](../force-resolution.md) combines an exact fixed-count error identity with numerical quadrature, an explicit bound on the expected cost to the whole sphere, and a paired direct particle check. Its quantitative result is specific to the loss, kernel, shell boundaries and particle counts. The [CUDA study](../cuda.md) measures the accuracy and time of four accumulation strategies in one implementation.

The bias–variance tradeoff, local optimization, compensated summation and GPU tiling all have prior art. The project contributes reproducible calculations and measured comparisons. The review cannot establish priority or a universal prescription.

## How sources were selected

This is a targeted narrative review. Searches covered arXiv, NASA ADS records, journal articles, author manuscripts and technical documentation, with citation trails from the closest analytical and numerical studies. Each chapter describes its search terms and scope. Papers were selected for an identifiable model, reference, error metric, convergence test or implementation decision. Open manuscripts are linked where possible. Some recent results are preprints. Repeated studies across chapters provide different comparisons and do not count as independent replications.

The chapters compare results directly only where definitions and units are compatible. Hardware speedups are specific to the named implementations. A single pooled error or speedup across these papers would obscure differences in the force law, target observable, precision and timing boundary.
