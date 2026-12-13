# GPU gravity at a specified accuracy

[Project overview](../../README.md) · [Force resolution study](../force-resolution.md) · [Softening literature](softening.md)

For a given set of source particles, can a faster force calculation change
the conclusion about softening? Two comparisons answer different parts of
this question. A high-precision **discrete sum** checks the solver on a
particular sample. The **smooth Plummer field** checks how well that sample
and the chosen force law represent the intended mass distribution. Both
comparisons can use the same probe positions.

The distinction matters in a galaxy core. Many large contributions nearly
cancel there. A direct solver can accumulate substantial *relative* roundoff
in a small net acceleration, while finite sampling alone produces a nonzero
acceleration even at the symmetry center. The smooth field at the center is
zero, so a pointwise percentage error there is undefined.

## Three experiments closest to this one

| Experiment | Reference and result | What transfers here |
| --- | --- | --- |
| [Dehnen (2014), §3.2 and Fig. 3](https://arxiv.org/pdf/1405.2255#page=4) | Sapporo 1.6 evaluated two Plummer realizations with $10^5$ and $10^6$ equal masses. Against double-precision direct summation, typical relative errors were around $10^{-7}$, with a pronounced tail at small radii. | Check accuracy by radius. The quoted errors apply to that mixed-precision library and its particle targets. |
| [Garrison et al. (2021), Abacus, Figs. 12–14](https://arxiv.org/pdf/2110.11392#page=13) | In a $512^3$ cosmological run, the direct near field had median fractional error $9.2\times10^{-7}$ and 99th percentile $1.7\times10^{-5}$. The authors traced an increase at high force to loss of small contributions in a large single-precision sum. | A second failure mode occurs even at large accelerations. A median alone can conceal both tails. |
| [Stücker & Foldal (2026), JZ-FMM preprint, appendix B](https://arxiv.org/pdf/2609.09307#page=18) | A $256\times256$ plane of massless probes in a million-particle Gaussian system revealed spatial patterns aligned with the tree. The authors used Plummer softening and compared single-precision multipoles with double-precision direct sums. | Probes can isolate structure in solver errors. A Plummer *kernel* also works on Gaussian *sources*. Celestial Waltz uses Plummer sources and additionally has an analytic continuum reference. |

These studies vary the reference, sampling locations and error norm. Their
reported numbers would make poor pass thresholds for a different solver.
The corresponding statistical question goes back at least to
[Dehnen (2001)](https://arxiv.org/abs/astro-ph/0011568), who examined force
bias and fluctuations as functions of sampling density, kernel and softening.
A direct sum retains both of those effects even in exact arithmetic.

## How much work does a field evaluation require?

For $N$ sources at $\mathbf x_j$ and $M$ independent probes at $\mathbf y_i$,
the implementation has to reduce a rectangular array of vector contributions
to just $M$ vectors,

$$
\mathbf a_i =
\sum_{j=1}^{N}
Gm_j\frac{\mathbf x_j-\mathbf y_i}
{\bigl(\lVert\mathbf x_j-\mathbf y_i\rVert^2+\varepsilon^2\bigr)^{3/2}}.
$$

The work is $MN$ directed interactions. At fixed probe count it grows
linearly with the source count. For a self-gravitating system the targets
are the sources, the diagonal drops out, and a symmetric algorithm can
visit $N(N-1)/2$ unordered pairs. A throughput comparison needs the count
convention and both array sizes.

| Implementation | Pair data held at once | Main trade-off |
| --- | --- | --- |
| Full tensor broadcasting | $MN$ vectors, plus scalar and vector intermediates | Simple to inspect. For $M=N=16{,}384$, displacements alone occupy 3 GiB in FP32 or 6 GiB in FP64. |
| Array blocks of $B_t$ targets and $B_s$ sources | At most $B_t B_s$ vectors per block, plus intermediates | Bounds temporary storage if blocks are released after reduction. More blocks can increase launch and memory traffic costs. |
| Fused CUDA tile with $p$ targets and $p$ sources | $O(p)$ particle records and accumulators per thread block | Reuses source data across targets. Register use, synchronization and the number of active blocks constrain the choice of $p$. |

The estimates exclude resident inputs, results and allocator caches. The
[original tensor step](https://github.com/nimaronaghi/celestial-waltz/blob/c9be67d365204c7a8c973a7f59d830d8d800d461/gpu_sim.py)
shows the full-array pattern. [Nyland, Harris & Prins (2007), §31.3](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda)
show how a CUDA block reuses $2p$ particle descriptions for $p^2$ interactions.
[Charlier et al. (2021), KeOps](https://www.jmlr.org/papers/v22/20-275.html)
generalized this idea to formula-defined reductions, generating kernels
that avoid writing an entire interaction matrix to device memory. Both
approaches still evaluate every requested pair.

In Celestial Waltz the [NumPy reference](../../celestial_waltz/fields.py)
uses array blocks. The [CUDA kernel](../../celestial_waltz/gravity.cu)
shares 128 sources across up to 128 probes. Each active thread sums one
probe's acceleration in source order. The other grid dimensions cover
independent realizations and softening values. For $B$ realizations and
$K$ softenings, a full launch evaluates $BKMN$ directed interactions.
Double the number of softenings and the number of evaluations doubles,
even when the source coordinates never leave device memory.

One thread per target can leave a GPU underused when $M$ is small, even
for very large $N$. [Bédorf, Gaburov & Portegies Zwart (2015), Sapporo2,
§§2–4](https://link.springer.com/article/10.1186/s40668-015-0012-z)
partition sources and combine partial forces, and benchmark a grid of source
and target counts. Another option for an ensemble study is to run independent
realizations concurrently, keeping the sums separate. [Grimm & Stadel
(2014), GENGA](https://arxiv.org/abs/1404.2324) demonstrate parallel
integration of independent planetary systems alongside a test-particle mode.

## Where precision is lost

1. **Encoding positions.** If two nearby coordinates round to the same FP32
   value, an FP64 accumulator cannot recover the separation. [Gaburov, Harfst
   & Portegies Zwart (2009), Sapporo](https://arxiv.org/pdf/0902.4463#page=6)
   used a pair of single-precision numbers to retain positional information
   when forming differences. A practical stress test translates a small
   system by a large common offset before casting and compares its field.
2. **Evaluating a pair.** Squaring, adding the softening term and computing
   an inverse power each introduce rounding. Fused multiply-add rounds once
   for the product and addition together. Different evaluation sequences can
   therefore produce different last bits, as [NVIDIA's floating-point
   guide, §2.3](https://docs.nvidia.com/cuda/floating-point/index.html)
   illustrates.
3. **Adding the pairs.** [Higham (1993)](https://doi.org/10.1137/0914050)
   analyzes recursive, pairwise and compensated sums. A balanced reduction
   shortens the addition path from linear to logarithmic depth. Compensation
   tracks low-order information otherwise discarded. Neither can fix
   quantized input positions. Changing block size or permuting the same
   sources can expose sensitivity to summation order.

To separate input rounding from arithmetic, generate coordinates and masses
once in FP64. Compare an FP64 sum on the originals with an FP64 sum on
inputs rounded to FP32 and then widened. Compare that second field with
the FP32 result. The first difference measures input effects. The second
isolates pair arithmetic and reduction. Hold $G$ and $\varepsilon$
fixed at representable values or account for their rounding too.

The [input-rounding check](../cuda.md#how-much-error-comes-from-rounding-the-inputs)
applies this comparison to mixed precision. At 16,384 particles the relative
change from rounded coordinates and squared softening was $3.09\times10^{-8}$.
With those inputs matched, the remaining difference from the mixed kernel
was $3.20\times10^{-8}$. Both effects matter for this snapshot.

The [mixed mode](../../celestial_waltz/fields.py) addresses the last stage.
It keeps FP32 inputs and pair arithmetic but uses FP64 accumulators. If an
input separation has already rounded to zero, both FP32 and mixed mode
see the same coincident pair.

The [four-mode benchmark](../cuda.md) also tests compensated FP32. At
32,768 sources its relative error was within a factor of 1.18 of mixed
precision on the same snapshot. The [timings](../cuda.md#timing-shift-within-the-largest-fixture)
shifted during this fixture. In the early group, median kernel times were
4.02 ms for compensated FP32 and 51.79 ms for mixed precision. In the late
group they were 7.35 ms and 105.90 ms. Compensation took less device time
in both groups. These comparisons depend on the device and input
distribution. The comparison with FP64 includes coordinate rounding as
well as arithmetic error.

### Can precision change a grid minimum?

The following diagnostic follows from the reverse triangle inequality.
It can be applied to paired numerical fields independently of the
[quadrature calculation](../../celestial_waltz/softening.py). Stack the
three components over the **same** probes and source realizations. Use a
common weighted RMS norm, with fixed positive weights summing to one over
the vectors. Let $A$ denote the analytic field and $A_b(e)$ the sampled
field at softening $e$ in precision $b$. Then

$$
E_b(e)=\lVert A_b(e)-A\rVert,\qquad
D(e)=\lVert A_{32}(e)-A_{64}(e)\rVert,\qquad
\lvert E_{32}(e)-E_{64}(e)\rvert\le D(e).
$$

Suppose $e_0$ minimizes $E_{64}$ on a finite grid. It also uniquely
minimizes $E_{32}$ on those samples whenever

$$
E_{64}(e_0)+D(e_0) <
\min_{e\ne e_0}\bigl[E_{64}(e)-D(e)\bigr].
$$

Squaring the RMS errors preserves the ordering. For example, errors 0.030
and 0.031 with both discrepancies below 0.0002 are safely separated.
Overlapping bounds leave the ordering open. This check requires paired
discrepancies at every candidate and a common normalization. It gives no
guarantee for a new random sample, an unsampled softening or a minimax
score with separately fitted shell denominators.

The [Plummer study](../../celestial_waltz/study.py) selects
softenings by deterministic quadrature and uses FP64 particle sums to
check those choices. The bound above is useful when **selecting** from
sampled fields, a different task from checking predetermined values.

## When direct summation is part of a larger solver

### Dynamics and time stepping

[Belleman, Bédorf & Portegies Zwart (2008)](https://arxiv.org/abs/0707.0438)
offloaded force work while integrating on the CPU. [Capuzzo-Dolcetta,
Spera & Punzo (2013), HiGPUs](https://arxiv.org/abs/1207.2367) combined
a sixth-order Hermite scheme and block steps with MPI, OpenMP and accelerators.
Such solvers predict states and evaluate force derivatives for active
particles. A single static acceleration evaluation omits that work.

Two precision experiments illustrate why the chosen observable matters.
In [Sapporo2, Fig. 6 and discussion](https://arxiv.org/pdf/1510.04068#page=12),
the faster double-single force kernel produced **slower complete Plummer
integrations** than full double precision. The adaptive algorithm took
smaller steps. In [Brasser et al. (2023)](https://arxiv.org/abs/2309.08217),
switching GENGA's distant forces to FP32 cut runtime by roughly a factor of
three on the tested consumer GPUs. Close encounters and the Kepler solver
retained FP64. Energy errors were similar while angular momentum uncertainty
increased by about two orders of magnitude from a small baseline.

For dense clusters, [Nitadori & Aarseth (2012), NBODY6-GPU](https://arxiv.org/abs/1205.1222)
assigned regular forces to GPUs and frequent neighbor updates to CPUs, with
special treatment for close encounters. [Arnold, Baumgardt & Wang (2021),
§3.1](https://arxiv.org/pdf/2110.11658#page=3) later used a GPU tree for
distant forces and CPU Hermite integration for close interactions. Their
equal-mass Plummer test uses zero softening and regularization. Its goal
is to follow encounters that a collisionless field estimate smooths away.

### Tree traversal and multipoles

The [PyTorch tree](../../celestial_waltz/gpu_sim.py) branches in Python on tensor
values. On CUDA, reading such a value on the host can force a wait for device
work. Three designs show how much of the algorithm can move to the device.

| Implementation | Division of work | Implication for a benchmark |
| --- | --- | --- |
| [Gaburov et al. (2010), Octgrav](https://arxiv.org/abs/1005.5384) | CPU construction and moments, GPU traversal and force evaluation | Include construction and transfer when measuring a new snapshot. |
| [Bédorf et al. (2012), Bonsai](https://arxiv.org/pdf/1106.1900#page=7) | GPU sparse octree construction and traversal for groups of targets | Report grouping and opening criteria. Grouping changes the interactions selected. |
| [Miki & Umemura (2017), GOTHIC](https://arxiv.org/abs/1610.07279) | GPU tree with hierarchical steps and runtime tuning | Report active counts and distributions. At $2^{24}$ particles on a GTX TITAN X, the authors reported 0.30 s per step for an Andromeda model and 0.44 s for an NFW sphere. |

In a fast multipole method, a local expansion can serve many targets in
one cell. [Dehnen (2014), Fig. 12](https://arxiv.org/pdf/1405.2255#page=14)
compared a multicore implementation with GPU direct summation at comparable
force accuracy. [JZ-FMM, §4.4](https://arxiv.org/pdf/2609.09307#page=11)
compares GPU and hybrid implementations on a common Hernquist distribution,
using compensated FP64 direct forces as the reference. The useful comparison
is elapsed time **at a specified error**, with build costs and the force
distribution disclosed. An opening angle alone does not fix the accuracy
across codes.

Direct kernels also serve local interactions in larger methods.
[Frontiere et al. (2025), CRK-HACC, Fig. 2](https://arxiv.org/pdf/2510.03557#page=4)
describe a long-range FP64 Fourier solver and a short-range GPU solver that
can run in FP32 on neighboring leaves. [Ragagnin et al. (2026),
OpenGadget3](https://arxiv.org/abs/2606.17145) tested progressively more
physics. Their reported per-chip gains of roughly 3–5× for individual
modules became roughly 2–3× for complex runs. That gap reflects the work
outside the accelerated modules.

## Reading a timing result

- **Name the baseline.** A comparison with a Python loop measures those
  implementations. [Tanikawa et al., Phantom-GRAPE](https://arxiv.org/abs/1203.4037)
  illustrate how explicit SIMD can change CPU throughput on the same chip.
  Record CPU threads, device, software versions, data type and dimensions.
- **Identify the clock and the boundary.** For elapsed host time, synchronize
  before starting and after the last device operation. CUDA events on the
  relevant stream measure a device interval. State whether validation,
  allocation, copies, compilation and integration are inside the interval.
  See [NVIDIA's timing guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#timing)
  and [PyTorch CUDA semantics](https://docs.pytorch.org/docs/2.12/notes/cuda.html#asynchronous-execution).
- **Separate startup, memory and steady state.** Warm up every configuration.
  Record whether the memory figure counts live arrays, a cached pool or the
  whole process. [CuPy's performance guide](https://docs.cupy.dev/en/stable/user_guide/performance.html)
  explains context creation and compilation, and its [memory guide](https://docs.cupy.dev/en/stable/user_guide/memory.html)
  explains retained blocks.
- **Keep raw repeats.** Report times and their spread before forming ratios.
  A timing interquartile range describes run variability. Sampling uncertainty
  in a force estimate requires independent source realizations, since probes
  viewing the same realization share its noise. See [Hoefler & Belli (2015),
  rules 1–10](https://spcl.inf.ethz.ch/Teaching/2015-dphpc/hoefler-scientific-benchmarking.pdf).

## Search scope

This targeted review was checked on 12 December 2026. Searches of arXiv,
publisher sites and technical documentation combined *direct gravitational
N-body CUDA*, *Plummer force errors Sapporo*, *GPU tree traversal*,
*massless probes FMM*, *compensated summation*, *consumer GPU mixed
precision* and *scientific benchmarking*. Selection favored primary reports
that identify the workload, the accuracy reference or the implementation
decision. Technical documentation supplies API details. Preprint links
provide open versions where possible. The numerical examples above are
reported by their authors and span different hardware, force laws and timing
boundaries. They are unsuitable for pooling into one speedup estimate.
