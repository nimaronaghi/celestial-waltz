# Direct gravity on a laptop GPU

[Overview](../README.md) · [CUDA source](../celestial_waltz/gravity.cu) · [Benchmark](../celestial_waltz/cuda_benchmark.py) · [GPU literature](literature/gpu.md)

**Can single precision retain small contributions in a long gravitational sum?** On a 32,768-particle Plummer snapshot, adding one correction term per component reduced relative acceleration error from $2.69\times10^{-6}$ to $4.89\times10^{-8}$. The compensated kernel took 7.33 ms versus 4.48 ms for ordinary FP32. The same pair arithmetic with FP64 accumulation achieved $4.15\times10^{-8}$ in 104.78 ms.

These times are medians from one laptop and one fixture per size. **The largest fixture has two distinct timing ranges** within the nine repeats. The [repeat analysis](#timing-shift-within-the-largest-fixture) explains why the throughput curve alone cannot establish a scaling limit. Transfers, timesteps, tree building and rendering have different costs.

![Throughput and accuracy of four CUDA accumulation modes](../examples/cuda/precision.png)

Panel (a) reports resident throughput. The four unconnected points at 32,768 retain every repeat in their summaries. The timings changed abruptly during that fixture, so a line to those points would be misleading. Panel (b) compares each field against the CPU calculation. Panel (c) shows the order of the 36 kernel measurements on the largest fixture, indexed from zero. A value of two means that mode took twice as long as its first measured call. Panel (d) separates the two lower-error FP32 alternatives by plotting the ratio of ordinary FP32 error to each alternative's error.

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

Each row compares modes on the same particle positions. The error column divides the ordinary FP32 error by the compensated error. Time ratios use the nine-repeat medians of resident kernel times.

| Particles | FP32 error / Kahan error | Kahan time / FP32 time | FP64 time / FP32 time |
|---:|---:|---:|---:|
| 4,096 | 14.0× | 1.38× | 44.0× |
| 16,384 | 36.1× | 1.45× | 56.1× |
| 32,768 | 54.9× | 1.64× | 68.9× |

At 16,384 particles the measured medians were 0.696 ms for FP32 and 39.04 ms for FP64. The [force-resolution study](force-resolution.md) uses FP64 to limit roundoff while measuring sampling error. It evaluates a different workload with independent probes and several softenings, so its timing ratios could differ. The benchmark alone cannot determine the precision needed for a trajectory.

### Largest fixture

For 32,768 particles each call evaluates 1,073,741,824 directed pairs. Brackets show the 25th and 75th percentiles of kernel times. The last column uses all 32,768 targets.

| Method | Kernel median [IQR], ms | Host-to-host median, ms | Relative error |
|---|---:|---:|---:|
| FP32 | 4.48 [2.83, 4.53] | 5.72 | $2.69\times10^{-6}$ |
| FP32 Kahan | 7.33 [4.09, 7.37] | 9.32 | $4.89\times10^{-8}$ |
| Mixed | 104.78 [52.38, 105.99] | 106.24 | $4.15\times10^{-8}$ |
| FP64 | 308.15 [155.58, 313.14] | 312.21 | $4.96\times10^{-15}$ |

### Timing shift within the largest fixture

The [raw timings](../examples/cuda/timings.csv) are in execution order. In repeat 3 (counting from zero), FP64 ran first. Its resident kernel still took 154.29 ms, followed by a separate host-to-host call of 243.03 ms. The other three kernels had already slowed by their turns in the same repeat. The table splits the observed kernel ranges at this transition.

| Method | Earlier repeats | Range, ms | Later repeats | Range, ms |
|---|---:|---:|---:|---:|
| FP32 | 0–2 | 2.36–2.83 | 3–8 | 4.46–5.18 |
| FP32 Kahan | 0–2 | 3.79–4.09 | 3–8 | 7.12–8.34 |
| Mixed | 0–2 | 51.77–52.38 | 3–8 | 104.78–107.00 |
| FP64 | 0–3 | 154.29–157.12 | 4–8 | 308.15–316.19 |

For FP64, five of nine times fall in the slower range, so the pooled median is the fastest of those five. The apparent throughput drop at the largest size is sensitive to the number of repeats in each range. Power, temperature and clock telemetry were unavailable. Separating workload size from elapsed time would require interleaving sizes and recording hardware state during longer runs.

The compensation cost is easier to interpret within each repeat. Dividing Kahan time by FP32 time gives 1.34–1.73× for repeats 0–2 and 1.59–1.68× for repeats 3–8. The [regression tests](../tests/test_reported_scales.py) reconstruct the timing ranges and mode ratios from the tables.

### Same precision, same timing boundary

These are ratios of medians for full FP64 calls, including GPU transfers. The CPU baseline is this project's vectorized NumPy calculation with $64\times1024$ blocking. It does not represent a tuned native parallel CPU code. At 4,096 the GPU's relative difference is $1.84\times10^{-15}$.

| Particles | CPU median, ms | CUDA median, ms | CPU / CUDA |
|---:|---:|---:|---:|
| 1,024 | 26.31 | 0.659 | 39.9× |
| 2,048 | 109.13 | 1.268 | 86.1× |
| 4,096 | 421.80 | 4.151 | 101.6× |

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

Output shape is `(clouds, softenings, targets, 3)`. Use `sources[:, :, :3]` as targets for self-gravity. The interface assumes $G=1$, finite values in natural units, strictly positive masses and strictly positive softening. For repeated timing, `launch()` is asynchronous and overwrites one resident output on the current stream. Use a single device and stream per instance. The [legacy PyTorch simulation](../gpu_sim.py) retains its direct and tree time-stepping paths, including support for distinct particles at zero softening.
