# A close passage of two star clusters

[Project overview](../../README.md) · [Download full movie (MP4)](https://raw.githubusercontent.com/nimaronaghi/celestial-waltz/main/examples/cluster-passage/passage.mp4) · [Frame measurements](separation.csv)

Follow the blue particles from the upper left to the upper right. The two
clouds overlap in projection, then separate. A few blue particles travel
with the gold group and vice versa. The colors track each particle's
starting group throughout the run.

![The two clusters at the start, at their closest recorded passage and at the end. Their centers are 10.53, 1.79 and 8.09 scale radii apart.](sequence.png)

The camera looks down the z-axis at a fixed scale. Time `t` is in simulation
units. The distance `d` is the **three-dimensional** separation of the two
groups' centers of mass, in units of the starting Plummer scale radius `a`.
It includes every particle, even those outside the frame.

At frame 138 (`t = 11.5`), the centers are 1.79 scale radii apart. This is
the smallest separation in the [289 recorded samples](separation.csv).
A closer passage could occur between samples. The movie follows one
realization through `t = 24`. The [annotated movie](../../docs/encounter.md) shows the same 289 measurements
alongside the motion. A [longer run](../../docs/encounter.md#beyond-the-film)
follows three timesteps through time 150. The centers turn back, although
the calculation cannot establish a permanent merger.

## From particles to pixels

The [example](simulate.py) draws two independent sets of 8,192 particles
with the [Plummer sampler](../../nbody.py), using seeds 2718 and 2719.
Each cluster has mass one, so each particle has mass 1/8,192. The sampler
assumes unit particle masses. Dividing the internal velocities by the
square root of 8,192 accounts for the change in total mass.

After removing each sample's mean position and velocity, the script puts
the blue group at `(−5, −1.65, 0)` with velocity `(0.39, 0, 0)` and the
gold group at the opposite position and velocity. Both groups interact
in one system with `G = a = 1`. The example uses a fixed softening length
of `0.08 a` for this encounter. The [static force study](../../docs/force-resolution.md)
addresses a different question.

The script advances positions and velocities using kick–drift–kick
leapfrog with a timestep of 1/48. The [CUDA kernel](../../celestial_waltz/gravity.cu)
computes direct accelerations in double precision. The movie shows the
initial positions and every fourth step at 24 frames per second. The
README preview takes every other movie frame and pauses at the end.

The [renderer](render.py) rotates the projected view clockwise by 34°
and spreads each point over neighboring pixels. A fixed brightness curve
makes the sparse outskirts visible alongside the dense cores. Brightness
and color have no physical calibration.

## Reproduce the movie

From the repository root in a [fresh virtual environment](../../docs/numerical-methods.md#setup),
use an NVIDIA GPU with a [compatible driver](../../docs/cuda.md#run-and-inspect)
to reproduce the full run.

```bash
python -m pip install -e ".[cuda,film]"
python examples/cluster-passage/simulate.py --backend cuda --count 8192 --output results/wide-passage
python examples/cluster-passage/render.py --input results/wide-passage --output results/movie
```

For a smaller CPU example, use the [NumPy reference](../../celestial_waltz/fields.py)
with 128 particles per cluster. This changes the initial draw and the
trajectory.

```bash
python -m pip install -e ".[film]"
python examples/cluster-passage/simulate.py --backend cpu --count 128 --output results/small-passage
python examples/cluster-passage/render.py --input results/small-passage --output results/small-movie
```

Use fresh output directories. The first script writes `positions.npy` and
`separation.csv`. The second exports the MP4, the animated WebP, the
three-panel sequence and three full-size PNGs. It needs no GPU. The
full position array occupies about 108 MiB. Floating-point results and
encoded files can vary with hardware and software versions.
