# Scientific figures

[Project](../README.md) · [Encounter](encounter.md) · [Numerical verification](physics-verification.md) · [Softening study](force-resolution.md) · [GPU measurements](cuda.md)

Select a figure title for the 600 dpi PNG. The PDF embeds the fonts and preserves vector axes, labels, symbols and lines. The SVG retains editable text. Each caption travels separately from the artwork.

| Figure | Manuscript artwork | Evidence |
|---|---|---|
| [Three epochs during the film](../examples/encounter/snapshots.png) | [PDF](../examples/encounter/snapshots.pdf) · [SVG](../examples/encounter/snapshots.svg) | [Caption](../examples/encounter/snapshots.caption.txt) · [Inputs](../examples/encounter/snapshots.figure.json) |
| [Three epochs after the film](../examples/encounter/return.png) | [PDF](../examples/encounter/return.pdf) · [SVG](../examples/encounter/return.svg) | [Caption](../examples/encounter/return.caption.txt) · [Inputs](../examples/encounter/return.figure.json) |
| [Return passage and numerical sensitivity](../examples/encounter/checks/checks.png) | [PDF](../examples/encounter/checks/checks.pdf) · [SVG](../examples/encounter/checks/checks.svg) | [Caption](../examples/encounter/checks/checks.caption.txt) · [Inputs](../examples/encounter/checks/checks.figure.json) |
| [Eight pairs of encounters and controls](../examples/encounter/checks/sensitivity.png) | [PDF](../examples/encounter/checks/sensitivity.pdf) · [SVG](../examples/encounter/checks/sensitivity.svg) | [Caption](../examples/encounter/checks/sensitivity.caption.txt) · [Inputs](../examples/encounter/checks/sensitivity.figure.json) |
| [CUDA performance and precision](../examples/cuda/precision.png) | [PDF](../examples/cuda/precision.pdf) · [SVG](../examples/cuda/precision.svg) | [Caption](../examples/cuda/precision.caption.txt) · [Inputs](../examples/cuda/precision.figure.json) |
| [Local error by radius](../examples/softening/profile.png) | [PDF](../examples/softening/profile.pdf) · [SVG](../examples/softening/profile.svg) | [Caption](../examples/softening/profile.caption.txt) · [Inputs](../examples/softening/profile.figure.json) |
| [Regional error and uncertainty](../examples/softening/resolution.png) | [PDF](../examples/softening/resolution.pdf) · [SVG](../examples/softening/resolution.svg) | [Caption](../examples/softening/resolution.caption.txt) · [Inputs](../examples/softening/resolution.figure.json) |
| [Circular-orbit verification](../examples/validation/validation.png) | [PDF](../examples/validation/validation.pdf) · [SVG](../examples/validation/validation.svg) | [Caption](../examples/validation/validation.caption.txt) · [Inputs](../examples/validation/validation.figure.json) |
| [Direct and Barnes–Hut CPU timings and force error](../examples/force-benchmark/benchmark.png) | [PDF](../examples/force-benchmark/benchmark.pdf) · [SVG](../examples/force-benchmark/benchmark.svg) | [Caption](../examples/force-benchmark/benchmark.caption.txt) · [Inputs](../examples/force-benchmark/benchmark.figure.json) |

[Download all 13 figures and captions as a ZIP](https://github.com/nimaronaghi/celestial-waltz/releases/download/encounter-data-v1/Celestial-Waltz-Figures.zip). The bundle includes the supplementary examples below.

### Supplementary illustrations from the original simulator

| Figure | Manuscript artwork | Evidence |
|---|---|---|
| [Isolated Plummer sample](../images/plummer_sphere.png) | [PDF](../images/plummer_sphere.pdf) · [SVG](../images/plummer_sphere.svg) | [Caption](../images/plummer_sphere.caption.txt) · [Inputs](../images/plummer_sphere.figure.json) |
| [Dispersal from a disk seed](../images/kuzmin_disk.png) | [PDF](../images/kuzmin_disk.pdf) · [SVG](../images/kuzmin_disk.svg) | [Caption](../images/kuzmin_disk.caption.txt) · [Inputs](../images/kuzmin_disk.figure.json) |
| [Dispersal from a spiral seed](../images/spiral_galaxy.png) | [PDF](../images/spiral_galaxy.pdf) · [SVG](../images/spiral_galaxy.svg) | [Caption](../images/spiral_galaxy.caption.txt) · [Inputs](../images/spiral_galaxy.figure.json) |
| [Two-group dispersal](../images/galaxy_collision.png) | [PDF](../images/galaxy_collision.pdf) · [SVG](../images/galaxy_collision.svg) | [Caption](../images/galaxy_collision.caption.txt) · [Inputs](../images/galaxy_collision.figure.json) |

Each left panel includes every particle. The right panel magnifies a square centered on the coordinate-wise median. Both axes have the same length per code unit. The titles report the number of particles in each field. See [the saved coordinates](../images/) and [gallery generator](../generate_images.py).

The historical filenames describe initial conditions. The disk starts with exponential radii. The disk and spiral examples assign speeds using a central point mass and then evolve the particles under distributed self-gravity with a coarse step. They illustrate dispersal. They establish neither equilibrium nor the cause of the dispersal. The [Plummer encounter](encounter.md) includes separate timestep and force-precision tests.

## Redraw existing results

Run the following from the repository root in an [activated environment](numerical-methods.md#setup). The commands read the deposited tables, particle states and parameters. They leave the archived experiments in place. The profile command also evaluates a one-dimensional radius grid from the same saved policy choices.

```bash
python -m pip install -e ".[plot,study]"
celestial-waltz figures --validation examples/validation --benchmark examples/force-benchmark --output results/figures
celestial-waltz study-figures --study examples/softening --cuda examples/cuda --output results/figures
celestial-waltz profile --output results/figures
celestial-waltz plate --output results/figures
celestial-waltz passage-figure --output results/figures
celestial-waltz sensitivity-figure --output results/figures
python generate_images.py --from-csv images --output results/gallery
```

These commands also work on a CPU without CuPy. Keep `--output` when using the figure and study renderers to avoid overwriting tracked exports. The circular-orbit and CPU benchmark plots use subfolders `validation/` and `benchmark/`. The profile calculation writes `radial.csv` with the expected losses at 801 radii for the saved pair of lengths.

Omit `--from-csv images` to rerun the four CPU examples. To recreate the film and its time series, see the [encounter recipe](encounter.md#reproduction). The video uses larger, light-on-dark type for playback. The [film epochs](../examples/encounter/snapshots.pdf) and [later epochs](../examples/encounter/return.pdf) use square cells, a common count scale and a white background for print.

## Physical layout and typography

All thirteen figures use the same [Matplotlib style and exporter](../celestial_waltz/plotting.py). The double-column canvas is 183 mm wide. Heights vary to fit each panel arrangement. Keep the aspect ratio fixed during placement.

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

## Reading the encounter snapshots

The [movie snapshots](../examples/encounter/snapshots.pdf) and the top row of
the [follow-up figure](../examples/encounter/return.pdf) use the same field
of view, extending from $-9a$ to $9a$ on each axis. Here $a$ is the Plummer
scale radius. Each square cell counts particles from both groups in projection.
The circle marks group A and the square marks group B. Their centers and
three-dimensional distance $d$ use every member of each original group,
including particles outside the frame.

The bottom row of the follow-up changes **which centers the symbols track**.
For each group the [estimate](../celestial_waltz/passage.py) repeatedly
retains the nearest 80% of particles to the current mean in three dimensions,
stopping at 819 of the original 8,192. The label $d_{\rm in}$ gives the
distance between those inner centers. The background still counts both
groups in cells of side $a/8$ with the same color scale.

At $t=77$ the lower panel retains the full field. At $t=122$ and $150$ it
crops each axis to $[-a,a]$. Compare the two rows at $t=122$. The full-group
centers are $7.99a$ apart and the inner centers are $0.70a$ apart.
The zoom keeps the symbols at their measured coordinates.
The [trajectory checks](encounter.md#beyond-the-film) explain why these late
distances depend on the center definition and timestep.

## Reading the CUDA benchmark

In [panel (a)](../examples/cuda/precision.pdf), each count through 16,384
has nine resident kernel measurements per mode. Symbols show median throughput
and bars show its interquartile range. The two rightmost columns both
represent **32,768 particles**. Open markers give the early median and
filled markers the late median. Each median uses only its own observations.

Panel (c) shows all 36 resident timings in execution order, divided by
the first measured time for each mode. The largest jump separates indices
0–12 from 13–35. Because the order rotates, the early group contains four
FP64 measurements and three of each other mode. The late group contains
five FP64 measurements and six of each other mode. This change over time
at a single count limits conclusions about scaling. The
[raw timing analysis](cuda.md#timing-shift-within-the-largest-fixture)
explains the measurement boundaries and the missing hardware telemetry.

Panel (b) compares each force calculation to the same blocked NumPy FP64
reference at each size. Panel (d) separates the nearly overlapping
compensated and mixed-precision results. A ratio above one means that
the alternative has lower error than ordinary FP32.

## Reading the validation figure

Each panel tests a different property of the numerical orbit.

| Panel | Quantity | Interpretation |
|---|---|---|
| (a) Orbit | $x/d_0$ versus $y/d_0$ at 1,024 steps per period | Gross geometry compared with the analytic circle |
| (b) Trajectory error | $\lVert\delta\mathbf r\rVert/d_0$ versus $t/P$ | Deviations that are hidden by overlapping orbit curves |
| (c) Convergence | Final $\lVert\delta\mathbf r\rVert/d_0$ versus $h=\Delta t/P$ | Error change as the timestep is reduced |
| (d) Energy | $\lvert E(t)-E(0)\rvert/\lvert E(0)\rvert$ versus $t/P$ | Conservation behavior over the recorded interval |

Here $d_0$ is the initial separation, $P$ is the analytic period,
$\Delta t$ is the integration timestep, and $h=\Delta t/P$ is dimensionless.
The residual is the norm of the first particle's position error relative
to its analytic orbit. The reference curves use

$$
g_p(h)=0.4\,e(h_{\min})\left(\frac{h}{h_{\min}}\right)^p,
$$

with $p=2$ for leapfrog and $p=4$ for RK4. Here $e(h_{\min})$ is the respective
method's measured error at the finest normalized timestep. The factor 0.4
places each guide below its corresponding data for visual separation.
The observed orders come from adjacent pairs of saved errors.

At 64, 128, 256, 512 and 1,024 steps per period, leapfrog gives successive orders of 1.9959, 1.9990, 1.9998 and 1.9999. RK4 gives 4.5424, 4.3738, 4.2310 and 4.1309. The estimates approach the expected orders of two and four as the step decreases. Panels (a), (b) and (d) use the finest trajectory. Exact zeros stay in the source data and are omitted from logarithmic axes. The [generated caption](../examples/validation/validation.caption.txt) specifies the setup and normalization.

## Reading the force benchmark

The [CPU benchmark](../celestial_waltz/benchmark.py) uses one seeded set
of positions at each of eight particle counts from 32 to 4,096. Panel (a)
shows the median of five measurements per solver and the 25th–75th percentile
range, calculated by linear interpolation. This spread measures timing
variability on the same input. The direct series sits **3 pt left** of the
count and Barnes–Hut **3 pt right** to separate nearby markers and bars.
Both solvers used the exact particle count on the tick.

On the Intel Core i7-14650HX laptop, direct summation had the lower median
through 1,024 particles. Barnes–Hut had the lower median at 2,048 and 4,096.
These observations bracket the crossover for this run between 1,024 and
2,048. The connecting lines serve as visual guides. Read the
[measured values](numerical-methods.md#force-accuracy-and-timing-experiment)
for comparisons near the crossover.

The accuracy panel displays normalized RMS acceleration error as a percentage,
$100\eta$, where

$$
\eta=\sqrt{\frac{\sum_i|\mathbf a_i^{\rm BH}-\mathbf a_i^{\rm direct}|^2}
{\sum_i|\mathbf a_i^{\rm direct}|^2}}.
$$

CSV and JSON files retain the fractional ratio. Direct summation is the force
reference, so its self-comparison has zero error. These deterministic force
errors do not acquire uncertainty bars from repeated wall-clock measurements.
Panel (b) shows a separate Barnes–Hut error for each fixture. The
[caption](../examples/force-benchmark/benchmark.caption.txt) specifies the
particles, opening parameter and timing boundaries.

## Provenance and editing

The saved experiment reports identify the solver version and source hash. The
figure metadata identifies the input files and rendering code used for that
export. These records let a reader distinguish the original solver from a later redraw of its measurements.

Make plotting changes in code and rerender. If a journal requires external
layout edits, retain the generated originals and record those edits separately.
Do not change data values to improve visual agreement, suppress inconvenient
samples, or relabel runtime variability as physical uncertainty. Preserve raw
values and explain any normalization, omission, or aggregation in the caption.
