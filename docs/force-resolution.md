# A single softening length for a Plummer sphere

[Overview](../README.md) · [Check the numbers](#check-the-reported-changes-without-a-gpu) · [Reproduce the study](#reproduce-or-extend-the-experiment) · [Literature](literature/README.md) · [CUDA benchmark](cuda.md) · [Data](../examples/softening/)

**How much does a small increase in average error help the outskirts?**
A Plummer sphere is a model star cluster with a known gravitational field.
Representing it with particles makes the field noisy. A softening length
sets the distance over which the simulation weakens the pull of close
neighbors. Increasing that length smooths the noise but also changes the
average field.

For a sphere with 65,536 particles, the length that minimizes overall
mean squared acceleration error is 0.05227 scale radii on the search grid.
Allowing up to 5% more expected error across the sphere lets us choose
0.06133 to reduce the largest percentage penalty across three regions.
Each choice uses one length throughout the sphere.

| Change in mean squared acceleration error | Prediction | [512 clouds, seed 1729](../examples/softening/comparison.csv) | [512 clouds, seed 1730](../examples/softening/replication/comparison.csv) |
|---|---:|---:|---:|
| Outer fifth by mass | −13.44% | −13.32% | −13.49% |
| Whole sphere | +4.88% | +4.77% | +5.13% |

The 5% limit applies to the expected error. The two samples fall on
opposite sides of that limit. Across [all five particle counts](#predictions),
the predicted reduction in the outer fifth is **12.5–13.4%** in mean
squared error, or about 6.4–7.0% in root mean squared error.

The outer fifth receives 20% of the weight in the average, but its absolute
acceleration errors are small. At 65,536 particles it accounts for only
**0.19%** of the integrated loss at the global optimum. Yet its error is
**57.7% above the minimum achievable in that shell**. With the 5% budget
this penalty falls to 36.5%. Both penalties use the shell minimum as their
denominator. The 13.4% reduction compares the two settings directly.

![Worst regional penalty and paired tests of the 5% budget](../examples/softening/resolution.png)

[Full caption](../examples/softening/resolution.caption.txt) · [Vector PDF](../examples/softening/resolution.pdf) · [Predictions](../examples/softening/policies.csv) · [Particle estimates and intervals](../examples/softening/comparison.csv)

## What was compared

The reference is the **smooth Newtonian acceleration** at independent test
points in a single snapshot. The [encounter](encounter.md) instead follows
moving particles that also generate the forces. Its softening length and
timestep require separate checks.

Use $G=M=a=1$, with $a$ the Plummer scale radius. Draw $N$ independent positions without truncation, recentering or rescaling, and assign mass $1/N$ to each. This normalization differs from the simulation initializer's unit particle masses. The cumulative mass fraction and exact acceleration are

$$
F(r)=\frac{r^3}{(1+r^2)^{3/2}},\qquad
\mathbf g(\mathbf x)=-\frac{\mathbf x}{(1+r^2)^{3/2}}.
$$

Partition the smooth mass into the inner 20%, middle 60% and outer 20%. The boundaries are $r/a \simeq 0.721$ and $2.497$. In each shell $s$, let $L_s$ denote the expected squared **vector** acceleration residual of the softened particle estimate, averaged over both source clouds and independent probes drawn from that shell. This is absolute squared error in units of $(GM/a^2)^2$. Transverse fluctuations count even when the expected acceleration is radial.

- **Global** minimizes $L=0.2L_1+0.6L_2+0.2L_3$, the mass-weighted mean integrated squared error (MISE).
- **Minimax** minimizes the largest fractional excess $R=\max_s (L_s/L_s^*-1)$, where $L_s^*$ is each shell's best grid value. The saved tables call this `balanced`.
- **Budget** minimizes $R$ subject to $L\le(1+b)L^*$. The 1%, 5% and 10% budgets are explicit design choices. They have no universal physical status.

All minima use the same 1,537 lengths $\varepsilon/a=2^{k/256}$, $k=-1536,\ldots,0$. Ties use the smallest length. The [search](../celestial_waltz/study.py) rejects an endpoint optimum. No particle realization is used to tune a length. Each shell optimum serves as a benchmark only. Mixing different softenings in a trajectory would require a separate force law and conservation analysis.

## Predictions

The final two columns compare the 5% setting with the global optimum. A positive number means more squared error. All displayed lengths are rounded.

| $N$ | Global $\varepsilon/a$ | 5% setting | Minimax | Outer change | Global change |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.22313 | 0.26391 | 0.27935 | −12.48% | +5.00% |
| 1,024 | 0.15150 | 0.17822 | 0.19488 | −12.62% | +4.90% |
| 4,096 | 0.10483 | 0.12299 | 0.13817 | −12.84% | +4.84% |
| 16,384 | 0.07352 | 0.08649 | 0.09877 | −13.38% | +4.98% |
| 65,536 | 0.05227 | 0.06133 | 0.07079 | −13.44% | +4.88% |

Minimax goes further. At the largest $N$ it lowers the worst excess to 21.2% while increasing global MISE by 19.9%. The relevant choice depends on the scientific target. Use the global optimum if whole-sphere MISE is the only objective.

### How large is the error compared with gravity?

At 65,536 particles the 13.44% reduction in outer mean squared error takes the **RMS error from 1.38% to 1.28% of the outer shell's RMS acceleration**. Across the whole sphere the corresponding ratio rises from **3.83% to 3.92%**. This normalization gives the accuracy change a physical scale while retaining the same loss function.

For a region $s$ between enclosed mass fractions $u_0$ and $u_1$, set $y=F(r)^{1/3}$. Then $\lVert\mathbf g\rVert=y(1-y^2)$ and $dF=3y^2\,dy$. The mean squared exact field is

$$
S_s=\frac{3}{u_1-u_0}
\left[\frac{y^5}{5}-\frac{2y^7}{7}+\frac{y^9}{9}\right]_{u_0^{1/3}}^{u_1^{1/3}}.
$$

This gives $S_s=0.00560476$ for the outer fifth and $8/105$ for the whole sphere. The percentages use $\sqrt{L_s/S_s}$, taking the two averages separately before division. A pointwise relative error would weight weak-field probes differently. [Recalculate the ratios from the saved predictions](../tests/test_reported_scales.py)

### Where the change happens

![Absolute error at both softenings and its percentage change at each radius](../examples/softening/profile.png)

Both panels use **three-dimensional** radius. The dotted lines mark the shell boundaries. At $N=65{,}536$ the whole-sphere optimum is $\varepsilon/a=0.05227$ and the 5% budget selects $0.06133$. For the first setting, the local mean squared error drops by a factor of about 910 between the center and $4a$. Panel (b) shows the percentage change at each radius. To calculate the total change, weight the absolute losses in panel (a) by the mass at each radius and integrate over the full sphere.

In the inner fifth the increase in mean squared error is $1.855\times10^{-5}$, about 130 times the decrease of $1.432\times10^{-7}$ in the outer fifth, in squared acceleration units. Both shells carry equal mass. The calculation includes the 8.69% of the total mass beyond the plotted range, about 43% of the outer fifth.

[Radial data](../examples/softening/radial.csv) · [Vector PDF](../examples/softening/profile.pdf) · [Code](../celestial_waltz/profile.py)

The two curves of local loss cross, and the percentage change passes through zero, near $r/a=0.31$ and $1.20$. At the center symmetry forces the mean acceleration to vanish, so the 18% reduction there comes entirely from lower variance. Farther out, the larger softening increases the bias enough to raise total loss. The percentage increase peaks at about **+9.8%** near $0.645a$. Increasing softening helps again in the outskirts. A shell average thus conceals opposite changes even within the inner fifth.

### Dependence on the shell boundaries

Repeat the optimization with equal inner and outer fractions of 10% or 30%, retaining the intervening mass as the middle shell. At $N=65{,}536$ the outer reduction changes from 13.44% to **14.08%** or **12.01%**, respectively. The penalty of the global choice relative to that shell's own minimum changes much more, from 57.7% to **114.1%** or **31.5%**. These are sensitivity calculations by quadrature. Only the 20/60/20 split has a matching particle ensemble.

## A fixed-count calculation independent of the particle sums

For a random unit source $\mathbf X$ and fixed probe $\mathbf x$, define

$$
\mathbf K = \frac{\mathbf X-\mathbf x}
{(\lVert\mathbf X-\mathbf x\rVert^2+\varepsilon^2)^{3/2}}.
$$

Write $\mu$ for its mean component along the outward radial direction, and $Q=\mathbb E\lVert\mathbf K\rVert^2$. Isotropy cancels the mean transverse components. For an average of exactly $N$ independent contributions, the pointwise squared error in expectation is

$$
\ell(r,\varepsilon,N)=
\left(\mu+\frac{r}{(1+r^2)^{3/2}}\right)^2
+\frac{Q-\mu^2}{N}.
$$

The subtraction in the variance matters for fixed counts. The [softening review](literature/softening.md) compares this with Poisson counts and with probes placed directly on particles. The same saved [bias and variance coefficients](../examples/softening/moments.csv) predict all five resolutions.

To reduce the integrals, put the origin at the probe, let $s$ be its separation from the source and $u$ the direction cosine with respect to the outward radial direction. For the density $\rho(R)=3(1+R^2)^{-5/2}/(4\pi)$ define

$$
I_j = \int_{-1}^1 \frac{u^j\,du}{(1+r^2+s^2+2rsu)^{5/2}},\qquad
c=\sqrt{1+(r-s)^2},\quad d=\sqrt{1+(r+s)^2}.
$$

Substitution of the denominator's base as the integration variable and factoring the difference of the endpoint powers gives, for $p=cd$ and $q=c+d$,

$$
I_0=\frac{4(q^2-p)}{3qp^3},\qquad
I_1=-\frac{16rs(q^2+p)}{3q^3p^3}.
$$

These forms extend continuously to $rs=0$. The remaining one-dimensional integrals are

$$
\mu=\frac32\int_0^\infty \frac{s^3 I_1}{(s^2+\varepsilon^2)^{3/2}}\,ds,\qquad
Q=\frac32\int_0^\infty \frac{s^4 I_0}{(s^2+\varepsilon^2)^3}\,ds.
$$

[The implementation](../celestial_waltz/softening.py) uses 64-point Gauss–Legendre rules on each interval. The cubic map $s=t^3$ resolves close sources on $[0,1]$. For $r>1$, split the gap from 1 to $r$ at $\max(1,r/2)$, using inverse hyperbolic sine coordinates from the respective ends. Integrate the remaining tail in $\arctan(s-r)$. Finally average $\ell$ over each shell using $y=F(r)^{1/3}$ and mass element $3y^2\,dy$, divided by shell mass.

**Numerical checks.** At $r=0,\ \varepsilon=1$ the exact loss is $8/(105N)$. [Tests](../tests/test_softening.py) also check the central derivative, independent angular quadrature around the model center and invariance to how the mass integral is partitioned. In the principal study, doubling quadrature order changed shell losses by at most $2.37\times10^{-13}$ in relative terms and left all choices unchanged. Doubling grid density changed selected lengths by at most 0.136%. These are [refinement differences](../examples/softening/refinement.csv), without a rigorous error bound.

## Direct check on the GPU

The [CUDA kernel](../celestial_waltz/gravity.cu) sums physical pair contributions in FP64, without using any of the analytic angular integrals. For each $N$ we draw 512 independent clouds and 128 random probes per shell per cloud. Across the five sizes each run uses **17,163,091,968 probe–source pairs**. Each pair is evaluated at six softenings (the three shell minima, global, 5% and minimax) for **102,978,551,808 force contributions**. Reusing the same coordinates makes comparisons between settings paired. Only the smooth target field and the selected lengths connect these sums to the predictions.

The first run uses random seed 1729. The following changes are ratios of ensemble means minus one, relative to the global choice. Parentheses are pointwise 95% intervals from 4,096 paired percentile bootstrap resamples. The resampling unit is an entire cloud with all probes and settings. Treating shared probes as independent would understate uncertainty.

| $N$ | Outer MSE change | Whole-sphere MSE change |
|---:|---:|---:|
| 256 | −12.28% (−12.71, −11.85) | +4.87% (4.37, 5.39) |
| 1,024 | −12.91% (−13.32, −12.51) | +4.41% (3.88, 4.90) |
| 4,096 | −12.59% (−12.89, −12.28) | +5.27% (4.86, 5.67) |
| 16,384 | −13.43% (−13.71, −13.15) | +4.86% (4.46, 5.23) |
| 65,536 | −13.32% (−13.55, −13.10) | +4.77% (4.41, 5.14) |

All five outer intervals in this table contain their predictions. Across all six settings and four reported regions including the whole sphere, all 120 absolute sample means lie within 1.93 estimated standard errors of their predictions. Paired changes are a stricter test. **12 of 100** non-baseline intervals miss the predicted change, with seven misses at 1,024, four at 4,096 and one at 16,384. These include the whole-sphere 5% comparisons at 1,024 and 4,096. Intervals at a given size share draws, so misses can cluster. They have no simultaneous coverage guarantee.

**How stable are the interval endpoints?** Holding the original 512 clouds at each size fixed, we [repeated just the bootstrap](../examples/softening/bootstrap_check.py) with seeds 0 through 31 and 4,096 resamples per seed. At 1,024 particles the original upper endpoint missed by less than 0.01 percentage points, and its standard deviation across repeats was 0.010 percentage points. The prediction fell inside 24 of 32 intervals. At 4,096 particles the lower endpoint missed by about 0.02 percentage points, with a standard deviation of 0.009. None of the 32 intervals included the prediction. Resampling alone can change the first classification. These repeats measure numerical uncertainty in the endpoints for the same clouds. A fresh ensemble tests a different source of variation.

Run `python examples/softening/bootstrap_check.py` in a checkout with NumPy to verify the original endpoints and reproduce the comparison.

The budget applies to the ratio of **expected** losses. Of 2,560 paired clouds, all showed lower measured outer loss, yet only 1,186 met the 5% threshold on their own measured global loss. The sample at 4,096 also illustrates how even the finite ensemble can exceed 5%. The [raw cloud table](../examples/softening/clouds.csv) preserves those fluctuations.

### Does the result survive a new draw?

We repeated the full calculation after seeing the misses, changing only the seed from 1729 to 1730. The second run uses 2,560 new source clouds, new probes and new bootstrap samples. The policy grid, quadrature results and selected lengths are byte-identical. This checks sensitivity to sampling. Both runs share the same code and hardware.

| $N$ | Replication, outer change (95% interval) | Replication, whole-sphere change (95% interval) |
|---:|---:|---:|
| 256 | −12.46% (−12.91, −12.04) | +4.58% (4.05, 5.12) |
| 1,024 | −12.70% (−13.09, −12.33) | +4.93% (4.45, 5.40) |
| 4,096 | −12.59% (−12.91, −12.28) | +5.09% (4.64, 5.53) |
| 16,384 | −13.58% (−13.86, −13.29) | +4.88% (4.48, 5.27) |
| 65,536 | −13.49% (−13.73, −13.27) | +5.13% (4.79, 5.48) |

The two earlier whole-sphere misses disappear. All ten intervals here include their predictions. Across all 100 non-baseline comparisons in the repeat, one interval misses, for the middle shell at 4,096 with the outer-optimal softening. Different draws move several related estimates together. Two runs give limited information about long-run coverage.

At 65,536, the two sample means bracket the 5% threshold. Neither contradicts the predicted **4.88%** increase. In the repeat, only 1,174 of 2,560 individual clouds met the global threshold, while all 2,560 showed lower measured outer loss. The figure displays the two estimates separately.

[Second run](../examples/softening/replication/study.json) · [Per-cloud losses](../examples/softening/replication/clouds.csv) · [Predictions and intervals](../examples/softening/replication/comparison.csv) · [Checks using raw draws](../tests/test_study.py)

## Check the reported changes without a GPU

The [first comparison table](../examples/softening/comparison.csv) and
[replication table](../examples/softening/replication/comparison.csv) store
changes as fractions. Filter both to `n=65536` and `policy=budget5`, then
select `region=outer` and `region=global`. Multiply `predicted_change` and
`sampled_change` by 100 to recover the percentages above. The `global`
region means the whole sphere. The `global` policy is the baseline
softening length.

The following Python example uses only the standard library. Run it from the
repository root to reconstruct both estimates from the individual clouds
for [seed 1729](../examples/softening/clouds.csv) and
[seed 1730](../examples/softening/replication/clouds.csv). Average the errors
first, then compare those averages. Averaging individual clouds' percentage
changes would give a different statistic.

```python
import csv
from pathlib import Path
from statistics import mean

def average_errors(rows, policy):
    outer, whole = [], []
    for row in rows:
        if row["policy"] == policy:
            a, b, c = (float(row[key]) for key in ("inner", "middle", "outer"))
            outer.append(c)
            whole.append(0.2 * a + 0.6 * b + 0.2 * c)
    return mean(outer), mean(whole)

study = Path("examples/softening")
for seed, folder in [(1729, study), (1730, study / "replication")]:
    with (folder / "clouds.csv").open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["n"] == "65536"]
    baseline = average_errors(rows, "global")
    alternative = average_errors(rows, "budget5")
    for region, before, after in zip(("Outer fifth", "Whole sphere"), baseline, alternative):
        print(seed, region, f"{after / before - 1:+.2%}")
```

```text
1729 Outer fifth -13.32%
1729 Whole sphere +4.77%
1730 Outer fifth -13.49%
1730 Whole sphere +5.13%
```

## Reproduce or extend the experiment

Use an [activated environment](numerical-methods.md#setup) in the repository
root. Each `softening` run needs a new or empty output directory.

### CPU predictions and a small particle check

```bash
python -m pip install -e ".[study,plot]"
celestial-waltz softening --output results/theory
celestial-waltz softening --quick --backend cpu --output results/smoke
```

The default run needs only NumPy to compute predictions for all five particle counts.
It writes the bias and variance terms (`moments.csv`), chosen lengths
(`policies.csv`), refinement checks (`refinement.csv`) and settings
(`study.json`). It does not draw particles.

The quick run uses a coarser grid and eight clouds each at 256 and 1,024
particles. It adds `clouds.csv` and `comparison.csv` so you can check the
sampling and analysis steps.

To redraw the published results on the CPU, use the saved study. The
resolution plot compares predictions with measured changes and needs a
sampled study. The radial profile uses only the policy table and settings,
so it also works with `--study results/theory`. See the
[figure guide](figure-guide.md) for the export formats.

```bash
celestial-waltz study-figures --study examples/softening --output results/figures
celestial-waltz profile --study examples/softening --output results/profile
```

### Full particle check on an NVIDIA GPU

With a [compatible driver](cuda.md#run-and-inspect), run the following
in a fresh environment. The [first run](../examples/softening/study.json)
and [replication](../examples/softening/replication/study.json) used an
RTX 5060 Laptop GPU. Both manifests record source hashes, data digests,
versions and parameters. The plotting command reads the second run from
the `replication` subdirectory.

```bash
python -m pip install -e ".[cuda,plot]"
celestial-waltz softening --backend cuda --seed 1729 --realizations 512 --probes 128 --output results/ensemble
celestial-waltz softening --backend cuda --seed 1730 --realizations 512 --probes 128 --output results/ensemble/replication
celestial-waltz study-figures --study results/ensemble --output results/ensemble-figures
```

### Other particle counts

For a new $N$, use the [saved coefficients](../examples/softening/moments.csv)
to compute each shell's loss as `bias2 + variance / N`. To repeat the search
in Python, pass the result of `integrate(grid(256), order=64)` to
`policies(risk, n)` as `risk`. Check the search range and quadrature again
outside the tested domain.

**Scope.** The bias–variance tradeoff and radius-dependent accuracy are established in [prior work](literature/softening.md). This study quantifies a particular decision rule, its cost, and its sensitivity in a fixed-count model. Tests of relaxation, equilibrium or galaxy evolution require time integration, timestep refinement and more observables. The [dynamics review](literature/dynamics.md) outlines those checks.
