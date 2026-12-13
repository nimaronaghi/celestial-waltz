# Scientific figures

[Project](../README.md) · [Encounter](encounter.md) · [Numerical verification](physics-verification.md) · [Softening study](force-resolution.md) · [GPU measurements](cuda.md)

Select a figure title for the 600 dpi PNG. The PDF embeds the fonts and preserves vector axes, labels, symbols and lines. The SVG retains editable text. Each caption travels separately from the artwork.

| Figure | Manuscript artwork | Evidence |
|---|---|---|
| [Three frames on one count scale](../examples/encounter/snapshots.png) | [PDF](../examples/encounter/snapshots.pdf) · [SVG](../examples/encounter/snapshots.svg) | [Caption](../examples/encounter/snapshots.caption.txt) · [Inputs](../examples/encounter/snapshots.figure.json) |
| [Return passage and numerical sensitivity](../examples/encounter/checks/checks.png) | [PDF](../examples/encounter/checks/checks.pdf) · [SVG](../examples/encounter/checks/checks.svg) | [Caption](../examples/encounter/checks/checks.caption.txt) · [Inputs](../examples/encounter/checks/checks.figure.json) |
| [CUDA performance and precision](../examples/cuda/precision.png) | [PDF](../examples/cuda/precision.pdf) · [SVG](../examples/cuda/precision.svg) | [Caption](../examples/cuda/precision.caption.txt) · [Inputs](../examples/cuda/precision.figure.json) |
| [Where smoothing helps](../examples/softening/profile.png) | [PDF](../examples/softening/profile.pdf) · [SVG](../examples/softening/profile.svg) | [Caption](../examples/softening/profile.caption.txt) · [Inputs](../examples/softening/profile.figure.json) |
| [Regional error and uncertainty](../examples/softening/resolution.png) | [PDF](../examples/softening/resolution.pdf) · [SVG](../examples/softening/resolution.svg) | [Caption](../examples/softening/resolution.caption.txt) · [Inputs](../examples/softening/resolution.figure.json) |
| [Circular-orbit verification](../examples/validation/validation.png) | [PDF](../examples/validation/validation.pdf) · [SVG](../examples/validation/validation.svg) | [Caption](../examples/validation/validation.caption.txt) · [Inputs](../examples/validation/validation.figure.json) |
| [CPU runtime and force error](../examples/force-benchmark/benchmark.png) | [PDF](../examples/force-benchmark/benchmark.pdf) · [SVG](../examples/force-benchmark/benchmark.svg) | [Caption](../examples/force-benchmark/benchmark.caption.txt) · [Inputs](../examples/force-benchmark/benchmark.figure.json) |
| [Isolated Plummer sample](../images/plummer_sphere.png) | [PDF](../images/plummer_sphere.pdf) · [SVG](../images/plummer_sphere.svg) | [Caption](../images/plummer_sphere.caption.txt) · [Inputs](../images/plummer_sphere.figure.json) |
| [Disk with exponential starting radii](../images/kuzmin_disk.png) | [PDF](../images/kuzmin_disk.pdf) · [SVG](../images/kuzmin_disk.svg) | [Caption](../images/kuzmin_disk.caption.txt) · [Inputs](../images/kuzmin_disk.figure.json) |
| [Toy spiral after evolution](../images/spiral_galaxy.png) | [PDF](../images/spiral_galaxy.pdf) · [SVG](../images/spiral_galaxy.svg) | [Caption](../images/spiral_galaxy.caption.txt) · [Inputs](../images/spiral_galaxy.figure.json) |
| [Interaction of two toy spirals](../images/galaxy_collision.png) | [PDF](../images/galaxy_collision.pdf) · [SVG](../images/galaxy_collision.svg) | [Caption](../images/galaxy_collision.caption.txt) · [Inputs](../images/galaxy_collision.figure.json) |

The last four entries illustrate the older initial conditions. Each left panel includes every particle. The companion panel magnifies a square centered on the coordinate-wise median. Both axes have the same length per code unit. The titles report how many particle centers lie inside the crop. See [the saved coordinates](../images/) and [gallery generator](../generate_images.py). The filenames retain the historical names of the examples. In particular, the disk uses exponential initial radii.

## Redraw existing results

Run the following in a checkout. The commands read the deposited tables, particle states and parameters. They leave the archived experiments in place. The profile command also evaluates a one-dimensional radius grid from the same saved policy choices.

```bash
python -m pip install -e ".[plot,study]"
celestial-waltz figures --validation examples/validation --benchmark examples/force-benchmark --output results/figures
celestial-waltz study-figures --study examples/softening --cuda examples/cuda --output results/figures
celestial-waltz profile --output results/figures
celestial-waltz plate --output results/figures
celestial-waltz passage-figure --output results/figures
python generate_images.py --from-csv images --output results/gallery
```

Omit `--from-csv images` to rerun the four CPU examples. To recreate the film and its time series, see the [encounter recipe](encounter.md#reproduction). The video uses larger, light-on-dark type for playback. The [three-panel figure](../examples/encounter/snapshots.pdf) uses square cells, a common count scale and a white background for print.

## Physical layout and typography

All eleven figures use the same [Matplotlib style and exporter](../celestial_waltz/plotting.py). The double-column canvas is 183 mm wide. Heights vary to fit each panel arrangement. Keep the aspect ratio fixed during placement.

| Property | Print setting |
|---|---|
| Lettering and equations | STIXGeneral and STIX math |
| Tick labels and keys | 8 pt |
| Axis labels and panel headings | 9 pt |
| Frame and major ticks | 0.65 pt, inward on all sides |
| Minor ticks and guides | 0.5 pt |
| Ordinary series | 1.25 pt, with distinct markers or dash patterns |
| Density fields | Equal-area bins and square-root count scales |
| Raster copies | 600 dpi at the recorded dimensions |

The [AAS Graphics Guide](https://journals.aas.org/graphics-guide/) discusses single-page vector artwork, minimum stroke widths, accessible color and a static counterpart for an animation. [MNRAS instructions for authors](https://academic.oup.com/mnras/pages/General_Instructions) emphasize checking lettering at final size, around 8 pt. These choices aim for legibility in an astronomy manuscript. Check the target journal’s exact column width and requirements before submission. Reducing a wide multi-panel figure to a single column would make its labels too small.

### Checks before using a figure

- The [layout check](../celestial_waltz/figure_checks.py) looks for clipped text, intersecting tick labels, and legends covering lines or point centers. Each figure manifest records any warnings. The [release test](../tests/test_published_figures.py) checks the shipped dimensions, captions, renderer and measurement hashes.
- Inspect the final PDF in color and grayscale. A layout check cannot assess a dense point field, the visibility of a faint line or every mathematical glyph. Near-coincident data are separated with distinct markers, paired offsets within count categories, or a second panel showing a ratio. Any offset is described in the caption.
- SVG viewers need STIXGeneral installed. Confirm the spacing again after importing into design software. Use the PDF for stable placement.
- Keep each export with its `.caption.txt` and `.figure.json` files. The experiment reports identify the solver that generated the measurements. The figure manifests identify the code that rendered them.

## Reading the validation figure

The four panels answer complementary questions:

| Panel | Quantity | Interpretation |
|---|---|---|
| (a) Orbit | $x/d_0$ versus $y/d_0$ at 256 steps per period | Gross geometry compared with the analytic circle |
| (b) Trajectory error | $\lVert\delta\mathbf r\rVert/d_0$ versus $t/P$ | Deviations that are hidden by overlapping orbit curves |
| (c) Convergence | Final $\lVert\delta\mathbf r\rVert/d_0$ versus $h=\Delta t/P$ | Error change as the timestep is reduced |
| (d) Energy | $\lvert E(t)-E(0)\rvert/\lvert E(0)\rvert$ versus $t/P$ | Conservation behavior over the recorded interval |

Here $d_0$ is the initial separation, $P$ is the analytic period,
$\Delta t$ is the integration timestep, and $h=\Delta t/P$ is dimensionless.
The residual is the position-error norm for the first particle, not a fit
residual or an observational error bar. The reference curves use

$$
g_p(h)=0.4\,e(h_{\min})\left(\frac{h}{h_{\min}}\right)^p,
$$

with $p=2$ for leapfrog and $p=4$ for RK4. Here $e(h_{\min})$ is the respective
method's measured error at the finest normalized timestep. The factor 0.4
places each guide below its corresponding data for visual separation. These
curves are not fitted slopes. Pairwise observed orders are calculated from the
saved errors and reported separately.

Exactly zero errors are masked on logarithmic axes; no positive floor is
inserted. This includes the initially exact state and any later exact-zero
samples. The values remain zero in the source tables. Such omissions must be
mentioned in the caption, since an artificial floor could otherwise be mistaken
for numerical precision or a measured error plateau.

**Caption for the recorded validation example.** Circular-binary verification
with direct Newtonian gravity. Two particles of mass $1/2$ have total mass
$M=1$, initial separation $d_0=1$, opposite tangential speeds $1/2$, $G=1$, and
zero softening. The analytic period is $P=2\pi$. Leapfrog and classical RK4 are
integrated for $3P$ at 64, 128, and 256 steps per period. (a) The first particle's
orbit compared with the analytic solution, with staggered samples from the last period at 256 steps per period.
(b) Its position-error norm divided by $d_0$ at the same resolution.
(c) Final position error at $3P$ versus $h=\Delta t/P$; the $h^2$ and $h^4$
guides are normalized to 0.4 times the corresponding finest-resolution error,
not fitted to the data. (d) Absolute relative energy error at 256 steps
per period. Exact zeros are omitted from logarithmic displays and retained in
the data. Package version 0.2.0; the saved report records Python 3.12.14 and
identifies the solver by SHA256. This smooth two-body check does not validate
arbitrary galaxy trajectories.

Use the generated caption when rendering another duration or dataset: the
example text above describes only the checked-in three-period experiment.

## Reading the force benchmark

The timing panel uses the median of repeated measurements, with the 25th–75th
percentile interval calculated from the raw samples by linear interpolation.
This is an interquartile range, not a standard error or confidence interval.
The five repeats time the same fixture; they are not five independent draws
from a particle distribution. A narrow interval establishes repeatability
within that run, not portability to another machine.

The accuracy panel displays normalized RMS acceleration error as a percentage,
$100\eta$, where

$$
\eta=\sqrt{\frac{\sum_i|\mathbf a_i^{\rm BH}-\mathbf a_i^{\rm direct}|^2}
{\sum_i|\mathbf a_i^{\rm direct}|^2}}.
$$

CSV and JSON files retain the fractional ratio. Direct summation is the force
reference, so its self-comparison has zero error. These deterministic force
errors do not acquire uncertainty bars from repeated wall-clock measurements.
A timing curve over four small particle counts does not by itself establish
an asymptotic complexity or a larger-$N$ crossover.

**Caption for the recorded benchmark example.** CPU force-evaluation cost and
accuracy for $N=32,64,128,256$ equal-mass particles, sampled uniformly in
$[-1,1]^3$ with seed 42 and zero velocities. Total mass is one, $G=1$,
softening is $\varepsilon=0.05$, and the Barnes–Hut opening parameter is
$\theta=0.5$. Both solvers receive the same unchanged positions and masses at
each $N$. (a) Median acceleration-evaluation time from five repeats after one
untimed warmup; intervals span the linearly interpolated 25th and 75th
percentiles and describe execution variability. Solver order alternates across
repeats. Timing includes Barnes–Hut construction and excludes initialization,
integration, error calculation, plotting, and file I/O. (b) Barnes–Hut RMS
acceleration error relative to direct summation, expressed as a percentage.
Measurements used CPython 3.12.14 on Windows 11; the saved metadata provides
the processor identifier, clock information, fixture hashes, and solver-source
hash. These measurements assess the recorded implementation and machine;
they do not imply a general tree speedup or an error bound for other systems.

## Provenance and editing

The saved experiment reports identify the solver version and source hash. The
figure metadata identifies the input files and rendering code used for that
export. These identities answer different questions: which implementation
produced the numbers, and which renderer turned those numbers into a figure.
A figure redraw must preserve the former rather than substitute the current
solver's identity for an older experiment.

Make plotting changes in code and rerender. If a journal requires external
layout edits, retain the generated originals and record those edits separately.
Do not change data values to improve visual agreement, suppress inconvenient
samples, or relabel runtime variability as physical uncertainty. Preserve raw
values and explain any normalization, omission, or aggregation in the caption.
