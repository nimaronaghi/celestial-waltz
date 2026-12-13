# Direct gravity on a laptop GPU

[Overview](../README.md) · [CUDA source](../celestial_waltz/gravity.cu) · [Benchmark](../celestial_waltz/cuda_benchmark.py) · [GPU literature](literature/gpu.md)

**How much does compensated summation help?** On a 16,384-particle
Plummer snapshot, a correction term for each acceleration component
reduced the relative error from $1.88\times10^{-6}$ to $5.21\times10^{-8}$.
That is a **36.1-fold reduction** for **1.45× the median kernel time**.
Using FP64 sums with the same FP32 pair arithmetic reduced the error
further to $4.53\times10^{-8}$ at 18.9× the FP32 kernel time.

These comparisons use a single laptop and one realization at each size.
At 32,768 particles the time per call [changed abruptly during the run](#timing-shift-within-the-largest-fixture).
The plot separates the two ranges.

![CUDA throughput, errors, measurement order and gains from changing the accumulator](../examples/cuda/precision.png)

Panel (a) shows median resident throughput. At 32,768 particles, open
markers show early measurements and filled markers show later ones.
Panel (b) compares each field with the CPU reference. Panel (c) tracks
the sequence of resident measurements at the largest size. A value of
two means that mode took twice as long as its first timed call. Panel (d)
divides ordinary FP32 error by each alternative's error to separate the
two nearly coincident curves in panel (b).

[Caption](../examples/cuda/precision.caption.txt) · [Vector PDF](../examples/cuda/precision.pdf) · [Timings](../examples/cuda/timings.csv) · [All-target accuracy](../examples/cuda/accuracy.csv) · [Environment and hashes](../examples/cuda/benchmark.json)

## What runs on the GPU

The [Python interface](../celestial_waltz/fields.py) checks inputs and specializes a [CUDA C++ kernel](../celestial_waltz/gravity.cu) through CuPy and NVRTC. A block loads 128 packed source records into shared memory. Each active thread owns a target, loops over those sources and carries three sums across tiles. The final partial block still participates in both barriers. Two additional grid dimensions distribute softening lengths and independent source clouds. No device-to-host synchronization occurs inside the pair loop.

For $B$ clouds, $N$ sources, $M$ targets and $E$ softenings, work is $BEMN$. The live input and output arrays hold $4BN+3BM+E$ input scalars and $3BEM$ output scalars. A single square FP32 call at $N=32{,}768$ therefore needs **1,310,724 bytes** for these arrays. Materializing only the $N\times N\times3$ displacement tensor would require **12 GiB**. The array count excludes shared memory, registers, CUDA context, allocator pools and host buffers. It is not a measurement of peak process memory.

| Mode | Positions and pair arithmetic | Accumulation | Output |
|---|---|---|---|
| `float32` | FP32 | Plain FP32 | FP32 |
| `kahan` | FP32 | Compensated FP32 | FP32 |
| `mixed` | FP32 | FP64 | FP64 |
| `float64` | FP64 | FP64 | FP64 |

Kahan summation tracks the rounding residual from the previous addition and corrects the next input. The implementation uses [explicit round-to-nearest intrinsics](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html) for those additions and subtractions. Compensation cannot reconstruct separations already lost when positions were cast to FP32. A [small-term test](../tests/test_fields.py) adds 128 contributions of $2^{-26}$ after a contribution of one. The ordinary FP32 result stays at one while compensation recovers $1+2^{-19}$. The [GPU review](literature/gpu.md) discusses cancellation, precision and the limits of this test.

## Measurement protocol

- **Machine.** NVIDIA GeForce RTX 5060 Laptop GPU, compute capability 12.0, CUDA runtime 12.9, Windows 11, Intel Core i7-14650HX, Python 3.12.14, NumPy 2.5.5 and CuPy 14.2.0. OpenBLAS was limited to one thread. The laptop also drove a display. Clocks and thermals were uncontrolled.
- **Fixtures.** One independent seed stream per $N$ using `default_rng([42, N])`. Untruncated Plummer positions, $G=M=a=1$, equal masses $1/N$ and $\varepsilon=0.05$. All modes receive the same FP64 host arrays before precision conversion. Each launch requests all $N^2$ directed interactions including the zero diagonal. Positive softening keeps self terms finite.
- **Timing.** Two warmups and nine recorded repeats per configuration with rotating mode order. CUDA events enclose a resident kernel launch. A **separate** wall-clock call includes input checks, casting, buffer setup, transfers in both directions, kernel execution and finite-output checks. A blocking copy completes before that clock stops. Both measurements exclude cold compilation, fixture generation, accuracy calculation and I/O. The two timing columns are separate calls and need not have identical scheduling conditions.
- **Reference.** The blocked NumPy FP64 implementation evaluates every target at every size, including the largest. Only $N\le4096$ receives repeated CPU timing. The accuracy table uses the result of the first recorded host-to-host call. The error is the Euclidean norm of the difference across all components divided by the norm of the reference. The reference is itself floating-point. The saved table also reports the maximum absolute vector error. One realization per size cannot establish a distribution-independent bound.

### What does precision cost?

Each row uses the same positions across modes. The error ratio compares
the two fields evaluated in the accuracy check. Time ratios divide the
medians of resident kernel times within each indicated set of measurements.

| Particles | Resident measurements | FP32 error / Kahan error | Kahan time / FP32 time | FP64 time / FP32 time |
|---:|---|---:|---:|---:|
| 4,096 | All nine per mode | 14.0× | 1.38× | 44.0× |
| 16,384 | All nine per mode | 36.1× | 1.45× | 56.1× |
| 32,768 | Early, indices 0–12 | 54.9× | 1.70× | 65.7× |
| 32,768 | Late, indices 13–35 | 54.9× | 1.62× | 69.1× |

At 16,384 particles, median kernel times were 0.696 ms for FP32, 1.012 ms
for Kahan, 13.12 ms for mixed precision and 39.04 ms for FP64.
On this GPU, CuPy reported `SingleToDoublePrecisionPerfRatio = 64`.
[NVIDIA defines the device attribute](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-runtime-api/group__CUDART__TYPES.html)
as the ratio of FP32 to FP64 arithmetic throughput. That hardware
asymmetry matters even in mixed mode, which accumulates three FP64 sums
per target. Actual kernel times also depend on instruction mix, memory
access and scheduling.

The [force-resolution study](force-resolution.md) uses FP64 to limit
roundoff while measuring sampling error. That workload has independent
probes and several softenings. The [trajectory experiment](encounter.md#how-much-does-gpu-precision-matter)
tests how force precision affects motion over many steps.

### Largest fixture

At 32,768 particles each call evaluates 1,073,741,824 directed pairs.
The two times in each column are **early and late medians**, in that
order. The host calls are grouped by the index of their associated
resident measurement. Accuracy was recorded once per mode, before the
timing shift, so both timing rows above use the same error ratio.

| Method | Resident calls, early / late | Kernel time, ms | Host-to-host time, ms | Relative error |
|---|---:|---:|---:|---:|
| FP32 | 3 / 6 | 2.36 / 4.53 | 3.55 / 5.79 | $2.69\times10^{-6}$ |
| FP32 Kahan | 3 / 6 | 4.02 / 7.35 | 5.16 / 9.49 | $4.89\times10^{-8}$ |
| Mixed | 3 / 6 | 51.79 / 105.90 | 53.25 / 107.00 | $4.15\times10^{-8}$ |
| FP64 | 4 / 5 | 155.12 / 313.14 | 157.15 / 314.44 | $4.96\times10^{-15}$ |

### Timing shift within the largest fixture

The [raw timing rows](../examples/cuda/timings.csv) preserve execution
order. Number the 36 resident measurements at this size from zero. The
[figure code](../celestial_waltz/study_figures.py) divides each kernel
time by that mode's first recorded time. The largest upward jump occurs
between indices 12 and 13. The two ranges are disjoint, **0.83–1.08**
before the jump and **1.58–2.20** from index 13 onward. Every mode
appears at least three times in each range.

The boundary falls within repeat 3, which starts with FP64 at index 12.
Its resident kernel took 154.29 ms. The separate host-to-host call
immediately afterward took 243.03 ms. FP32 at index 13 and the other
two modes had entered their slower ranges by their turns in that repeat.

| Method | Early repeats | Kernel range, ms | Late repeats | Kernel range, ms |
|---|---:|---:|---:|---:|
| FP32 | 0–2 | 2.36–2.83 | 3–8 | 4.46–5.18 |
| FP32 Kahan | 0–2 | 3.79–4.09 | 3–8 | 7.12–8.34 |
| Mixed | 0–2 | 51.77–52.38 | 3–8 | 104.78–107.00 |
| FP64 | 0–3 | 154.29–157.12 | 4–8 | 308.15–316.19 |

The cause remains unknown. The benchmark did not record power, clocks
or temperature. A longer run with hardware telemetry and interleaved
particle counts could separate elapsed-time effects from scaling with
particle count. The split summarizes this one observed sequence.

Within each repeat, dividing Kahan time by FP32 time gives 1.34–1.73×
for repeats 0–2 and 1.59–1.68× for repeats 3–8. The
[regression tests](../tests/test_reported_scales.py) reconstruct the
time ranges from the saved rows.

### Same precision, same timing boundary

These are ratios of medians for full FP64 calls, including GPU transfers. The CPU baseline is this project's vectorized NumPy calculation with $64\times1024$ blocking. It does not represent a tuned native parallel CPU code. At 4,096 the GPU's relative difference is $1.84\times10^{-15}$.

| Particles | CPU median, ms | CUDA median, ms | CPU / CUDA |
|---:|---:|---:|---:|
| 1,024 | 26.31 | 0.659 | 39.9× |
| 2,048 | 109.13 | 1.268 | 86.1× |
| 4,096 | 421.80 | 4.151 | 101.6× |

## How much error comes from rounding the inputs?

Mixed precision accumulates in FP64, but first rounds the coordinates
and computes pair contributions in FP32. To separate these effects, the
[input-rounding experiment](../examples/cuda/input_rounding.py) regenerates
the two published snapshots from their seeds and checks their SHA-256
digests. It then repeats the blocked CPU calculation after casting selected
inputs to FP32 and back to FP64. All masses $1/N$ are exactly representable
for these two counts.

For every row, the denominator is the norm of the **unrounded CPU FP64**
field over all targets. The numerator is the norm of the difference
from that field, except in the final row, which compares the two fields
specified there. All CPU rows use $\varepsilon=0.05$ in FP64 unless
they explicitly match the mixed kernel's squared softening.

| Field or comparison | 4,096 particles | 16,384 particles |
|---|---:|---:|
| CPU, targets rounded, self term removed | $3.91\times10^{-8}$ | $2.61\times10^{-8}$ |
| CPU, sources rounded, self term removed | $3.40\times10^{-8}$ | $1.61\times10^{-8}$ |
| CPU, both coordinate arrays rounded | $4.98\times10^{-8}$ | $3.08\times10^{-8}$ |
| CPU, both arrays rounded and squared softening matched | $5.00\times10^{-8}$ | $3.09\times10^{-8}$ |
| CUDA, FP64 | $1.84\times10^{-15}$ | $3.50\times10^{-15}$ |
| CUDA, mixed | $6.16\times10^{-8}$ | $4.53\times10^{-8}$ |
| Mixed minus CPU with both arrays and squared softening matched | $3.53\times10^{-8}$ | $3.20\times10^{-8}$ |

**Why remove the self term?** Here each particle serves as both a target
and a source. Rounding just one of those positions gives the particle a
spurious displacement from itself. At 4,096 particles the relative error
for rounded targets reaches $6.55\times10^{-7}$ with that term included.
The first two rows subtract the induced contribution. Rounding both
arrays preserves a zero diagonal automatically. The [full table](../examples/cuda/input_rounding.csv)
includes both versions of the one-sided checks.

The mixed kernel receives $\varepsilon^2=0.002500000176951289$ after the
FP32 cast and square. Matching that value and the rounded coordinates
leaves a residual that includes pair arithmetic and summation differences.
At 16,384 particles its magnitude is comparable with the input effect.
These norms do not add because the error vectors can reinforce or cancel
one another. The two snapshots cannot establish a general error bound.

## Run and inspect

To [redraw the saved benchmark](figure-guide.md#redraw-existing-results),
you only need the `study` and `plot` extras. Measuring a new run requires
an NVIDIA GPU and a compatible driver. The [CuPy component wheels](https://docs.cupy.dev/en/stable/install.html)
supply the CUDA 12 libraries. Use a [fresh environment](numerical-methods.md#setup)
with a single CuPy distribution. The `gpu` extra installs the separate
PyTorch solver.

Start with the field tests and a small benchmark. Neither 257 nor 513
is a multiple of the 128-source tile size, so each run exercises a
partially filled final tile.

```bash
python -m pip install -e ".[cuda,plot]"
python -m unittest discover -s tests -p test_fields.py -v
celestial-waltz cuda-benchmark --counts 257 513 --repeats 3 --output results/cuda-smoke
```

For the six recorded sizes and nine repeats per mode, use the defaults
below. Set `OPENBLAS_NUM_THREADS=1` in your shell to match the recorded
CPU thread setting. Choose a new or empty benchmark directory each time.

```bash
celestial-waltz cuda-benchmark --output results/cuda
celestial-waltz study-figures --cuda results/cuda --output results/cuda-figures
```

Compare `accuracy.csv` with the [saved errors](../examples/cuda/accuracy.csv)
and check the fixture hashes in `benchmark.json`. In `timings.csv`,
`kernel_ms` measures the resident kernel. Use `wall_ms` for the comparison
with the CPU because it includes GPU transfers. Timings vary between runs.

To repeat the [input-rounding check](#how-much-error-comes-from-rounding-the-inputs)
from the repository root, use the same CUDA environment and a new output
filename. The script checks the installed solver sources and published
accuracy table against `benchmark.json` before evaluating either fixture.

```bash
python examples/cuda/input_rounding.py --output results/input_rounding.csv
```

The script also compares both CUDA relative errors with their published
values at `rtol=1e-6` and `atol=1e-14`. Both matched exactly on the original
laptop. Differences in random sampling, platform math or CUDA compilation
can prevent exact reproduction elsewhere.

### Evaluate an independent target from Python

```python
import numpy as np
from celestial_waltz.fields import CudaField, cpu_field

# One batch, two unequal sources, one independent target, two softenings.
sources = np.array([[[-1., 0., 0., .25], [1., 0., 0., .75]]])
targets = np.zeros((1, 1, 3))
args = (sources, targets, [.05, .10])
reference = cpu_field(*args)
actual = CudaField(*args, precision="float64").evaluate()
np.testing.assert_allclose(actual, reference, rtol=1e-13, atol=1e-15)
```

Output shape is `(clouds, softenings, targets, 3)`. Use `sources[:, :, :3]` as targets for self-gravity. The interface assumes $G=1$, finite values in natural units, strictly positive masses and strictly positive softening. For repeated timing, `launch()` is asynchronous and overwrites one resident output on the current stream. Use a single device and stream per instance. The [PyTorch simulation](../celestial_waltz/gpu_sim.py) retains its direct and tree time-stepping paths, including support for distinct particles at zero softening. The [original entry point](../gpu_sim.py) still works.
