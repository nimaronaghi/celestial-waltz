# Direct gravity on a laptop GPU

[Overview](../README.md) · [CUDA source](../celestial_waltz/gravity.cu) · [Benchmark](../celestial_waltz/cuda_benchmark.py) · [GPU literature](literature/gpu.md)

**Can single precision retain small contributions in a long gravitational sum?** On a 32,768-particle Plummer snapshot, adding one correction term per component reduced relative acceleration error from $2.69\times10^{-6}$ to $4.89\times10^{-8}$. The compensated kernel took 7.33 ms versus 4.48 ms for ordinary FP32. The same pair arithmetic with FP64 accumulation achieved $4.15\times10^{-8}$ in 104.78 ms.

This is one machine, one fixture per size and a force calculation. Transfers, timesteps, tree building and rendering have different costs. The [force-resolution study](force-resolution.md) uses FP64 throughout to keep arithmetic error small relative to the physical sampling error.

![Throughput and accuracy of four CUDA accumulation modes](../examples/cuda/precision.png)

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
- **Reference.** The blocked NumPy FP64 implementation evaluates every target at every size, including the largest. Only $N\le4096$ receives repeated CPU timing. The error is the Euclidean norm of the difference across all components divided by the norm of the reference. The reference is itself floating-point. The saved table also reports the maximum absolute vector error. One realization per size cannot establish a distribution-independent bound.

### Largest fixture

For 32,768 particles each call evaluates 1,073,741,824 directed pairs. Brackets show the 25th and 75th percentiles of kernel times. The last column uses all 32,768 targets.

| Method | Kernel median [IQR], ms | Host-to-host median, ms | Relative error |
|---|---:|---:|---:|
| FP32 | 4.48 [2.83, 4.53] | 5.72 | $2.69\times10^{-6}$ |
| FP32 Kahan | 7.33 [4.09, 7.37] | 9.32 | $4.89\times10^{-8}$ |
| Mixed | 104.78 [52.38, 105.99] | 106.24 | $4.15\times10^{-8}$ |
| FP64 | 308.15 [155.58, 313.14] | 312.21 | $4.96\times10^{-15}$ |

The large timing spread and fall in throughput at 32,768 occur across modes. The run lacks clock and power telemetry to identify a cause. At that size Kahan reduces the relative error by **54.9×** for **1.64×** the median resident time of FP32. The two more accurate FP32-input curves nearly overlap in the figure.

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
