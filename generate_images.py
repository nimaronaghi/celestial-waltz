"""Regenerate the four illustrative x-y projections using the CPU solver.

Run `python generate_images.py --output images` from a checkout with the plot extra.
Each figure is accompanied by its full x, y, z coordinates in particle order.
"""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import math
import json
from statistics import median
from pathlib import Path

import nbody
from celestial_waltz.plotting import COLORS, export_figure, figure_size, label_panel, publication_style, style_axes

SEED = 42
DT = 0.01
THETA = 0.5
EPS = 0.05


@dataclass(frozen=True)
class Illustration:
    initial: str
    stem: str
    title: str
    count_per_group: int
    steps: int
    description: str


GALLERY = (
    Illustration("spiral", "spiral_galaxy", "Toy spiral after evolution", 500, 300,
                 "The initial spiral uses approximate point-mass orbital speeds."),
    Illustration("plummer", "plummer_sphere", "Plummer sphere at initialization", 500, 0,
                 "The isolated Plummer sampler uses a scale radius of one."),
    Illustration("kuzmin", "kuzmin_disk", "Disk with exponential initial radii", 500, 200,
                 "Initial radii follow an exponential distribution with mean one. "
                 "The filename retains the historical Kuzmin label."),
    Illustration("two_galaxies", "galaxy_collision", "Two interacting toy spirals", 300, 200,
                 "Blue circles and vermilion triangles identify the first and second original "
                 "groups in particle order. The initial centroid separation is four and "
                 "the initial relative speed is one."),
)


def simulate(case):
    """Preserve the gallery's historical sampling and integration settings."""
    sim = nbody.BarnesHutSimulation(num_particles=case.count_per_group, dt=DT, theta=THETA,
                                   eps=EPS, mode="bh", integrator="leapfrog",
                                   initial=case.initial, seed=SEED)
    for _ in range(case.steps):
        sim.step()
    return [(p.x, p.y, p.z) for p in sim.particles]


def render(case, points, output):
    """Plot all particles on a square field with identical x and y scales."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator

    groups = 2 if case.initial == "two_galaxies" else 1
    if len(points) != case.count_per_group * groups or not all(
            len(xyz) == 3 and all(map(math.isfinite, xyz)) for xyz in points):
        raise ValueError("expected one finite position per particle")
    output.mkdir(parents=True, exist_ok=True)
    table = output / (case.stem + ".csv")
    with table.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("x", "y", "z"))
        writer.writerows(points)
    t = case.steps * DT
    caption = (f"{case.title}. Illustrative projection of {len(points)} unit-mass particles "
               f"in code units with G = 1, seed {SEED} and t = {t:g}. {case.description} ")
    if groups == 2:
        caption += f"Each group contains {case.count_per_group} particles. "
    if case.steps:
        caption += (f"The Barnes-Hut solver used opening angle {THETA:g}, softening {EPS:g} "
                    f"and {case.steps} leapfrog steps of size {DT:g}. "
                    "The snapshot illustrates a nonequilibrium model without a convergence test.")
    else:
        caption += "The positions are shown as sampled, with zero integration steps."
    sources = [Path(__file__), Path(nbody.__file__)]
    metadata = dict(title=case.title, initial=case.initial, seed=SEED, time=t, steps=case.steps,
                    particles=len(points), particles_per_group=case.count_per_group, G=1,
                    particle_mass=1, projection="xy",
                    source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    if case.steps:
        metadata.update(mode="bh", integrator="leapfrog", dt=DT, theta=THETA, eps=EPS)
    x, y, _ = zip(*points)
    mx, my = median(x), median(y)
    radius = median(math.hypot(a - mx, b - my) for a, b in zip(x, y))
    half = 0.55 * max(max(x) - min(x), max(y) - min(y))
    if not half or not radius:
        raise ValueError("a nondegenerate central region is required")
    close = sum(abs(a - mx) <= radius and abs(b - my) <= radius for a, b in zip(x, y))
    metadata.update(center_xy=[mx, my], crop_half_width=radius, crop_particles=close)
    caption += (f" Panel a covers all particles. Panel b shows {close} particle centers "
                "inside a square about the coordinate-wise median. Its half-width is the "
                "median projected distance from that point. The two panels have different "
                "ranges and retain equal horizontal and vertical units.")
    with publication_style():
        fig = Figure(figsize=figure_size(height_mm=94))
        FigureCanvasAgg(fig)
        try:
            overview, detail = fig.subplots(1, 2)
            fig.subplots_adjust(left=.083, bottom=.152, top=.91, right=.968, wspace=.276)
            for ax in (overview, detail):
                style_axes(ax, grid=False)
                for i, (key, marker) in enumerate([("direct", "o"), ("bh", "^")][:groups]):
                    group = slice(i * case.count_per_group, (i + 1) * case.count_per_group)
                    ax.scatter(x[group], y[group], color=COLORS[key], marker=marker,
                               s=(7 if i else 5) if ax is overview else (11 if i else 8),
                               linewidths=0, alpha=0.8)
                ax.set_aspect("equal", adjustable="box")
                for axis in (ax.xaxis, ax.yaxis):
                    axis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
                    axis.set_minor_locator(AutoMinorLocator(2))
                ax.set_xlabel(r"$x$ (code units)")
                ax.set_ylabel(r"$y$ (code units)")
            label_panel(overview, "a", case.title)
            overview.set_title(fr"$t = {t:g}$", loc="right", pad=7)
            label_panel(detail, "b", "Central field")
            detail.set_title(f"{close} of {len(points)} particles", loc="right", pad=7)
            cx, cy = (min(x) + max(x)) / 2, (min(y) + max(y)) / 2
            overview.set(xlim=(cx-half, cx+half), ylim=(cy-half, cy+half))
            detail.set(xlim=(mx-radius, mx+radius), ylim=(my-radius, my+radius))
            return export_figure(fig, output / case.stem, caption=caption,
                                 data_sources=[table], metadata=metadata)
        finally:
            fig.clear()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("images"))
    parser.add_argument("--from-csv", type=Path, help="redraw the recorded particle coordinates")
    args = parser.parse_args(argv)
    for case in GALLERY:
        if args.from_csv:
            table = args.from_csv / (case.stem + ".csv")
            manifest = json.loads(table.with_suffix(".figure.json").read_text(encoding="utf-8"))
            if hashlib.sha256(table.read_bytes()).hexdigest() != manifest["sources"][0]["sha256"]:
                raise ValueError(f"incorrect digest for {table}")
            with table.open(encoding="utf-8", newline="") as f:
                points = [tuple(float(row[k]) for k in "xyz") for row in csv.DictReader(f)]
        else:
            points = simulate(case)
        paths = render(case, points, args.output)
        print(f"Saved {paths['pdf']}", flush=True)


if __name__ == "__main__":
    main()
