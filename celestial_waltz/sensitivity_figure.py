"""Plot paired changes in closest approach and group size from saved encounters."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from .plotting import (BLUE, INK, ORANGE, export_figure, figure_size, label_panel,
                       publication_style, style_axes)
from .study import digest


def _measurements(report, table):
    info = json.loads(report.read_text(encoding="utf-8"))
    if digest(table) != info["data_sha256"][table.name]:
        raise ValueError(f"measurement checksum mismatch for {table.name}")
    if (info["scale"] != 1 or info["intervals"] != 288 or info["samples_per_unit"] != 12
            or info["dt"] != 1 / 48):
        raise ValueError("expected unit scale, h = 1/48 and 289 samples through t = 24")
    pairs = sorted(tuple(p) for p in info["seed_pairs"])
    if (len(pairs) != 8 or len({a for a, b in pairs}) != len(pairs)
            or any(b != a + 1 for a, b in pairs)):
        raise ValueError("expected eight distinct seed pairs with consecutive seeds")
    # Join by both group seeds and softening, independent of row order.
    selected = {}
    with table.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["count_per_cloud"]) != 1024:
                continue
            key = (int(row["seed_a"]), int(row["seed_b"]), float(row["eps"]))
            if key in selected:
                raise ValueError("duplicate seed and softening")
            selected[key] = row
    if set(selected) != {(a, b, e) for a, b in pairs for e in (.08, .12)}:
        raise ValueError("incomplete or inconsistent set of paired runs")
    measurements = []
    for a, b in pairs:
        base, other = selected[a, b, .08], selected[a, b, .12]
        if float(base["initial_r50_a"]) != float(other["initial_r50_a"]):
            raise ValueError("initial radii disagree across softenings")
        values = (float(base["minimum_separation"]), float(other["minimum_separation"]),
                  float(base["isolated_r50_a"]), float(base["final_r50_a"]))
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("expected positive finite distances")
        measurements.append((a, *values))
    return measurements


def plot(directory, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator

    sources = [directory / "sensitivity.json", directory / "sensitivity.csv"]
    rows = _measurements(*sources)
    seeds, d08, d12, isolated, paired = zip(*rows)
    delta = [y - x for x, y in zip(d08, d12)]
    growth = [100 * (y / x - 1) for x, y in zip(isolated, paired)]
    caption = (
        "Each row uses one pair of Plummer clouds with 1,024 particles each. The second seed "
        "is one greater than the first. Points joined by a line share the initial sample. "
        "Distances are in Plummer scale radii a. Panel a uses the minimum 3D separation of "
        "the original groups’ centroids at 289 times from 0 to 24 spaced by 1/12, with "
        "integration step 1/48. Raising softening from 0.08a to 0.12a changed the minimum "
        f"by a median of {median(delta):+.4f}a across pairs. Panel b compares the median 3D "
        "distance of group A particles from their own centroid at t = 24 for softening 0.08a. "
        f"The median paired change with a companion relative to isolation was {median(growth):+.1f}% "
        f"(range {min(growth):+.1f}% to {max(growth):+.1f}%). This radius includes debris. "
        "These descriptive comparisons cannot quantify uncertainty in the movie with "
        "8,192 particles per cloud."
    )
    with publication_style():
        fig = Figure(figsize=figure_size("double", height_mm=88))
        FigureCanvasAgg(fig)
        left, right = fig.subplots(1, 2, sharey=True)
        fig.subplots_adjust(left=.084, right=.974, top=.894, bottom=.212, wspace=.105)
        label_panel(left, "a", "Softening and closest approach")
        label_panel(right, "b", "Effect of the companion at $t = 24$")
        left.set_xlabel(r"Minimum sampled separation, $d_{\min}/a$")
        right.set_xlabel(r"Median distance from the centroid, $R_{50}/a$")
        left.set_ylabel("Seed of group A")
        positions = range(len(seeds))
        left.set_yticks(positions, [str(seed) for seed in seeds])
        left.set_ylim(len(seeds) - .4, -.6)
        for ax, start, end, labels in (
                (left, d08, d12, (r"$\varepsilon/a = 0.08$", r"$\varepsilon/a = 0.12$")),
                (right, isolated, paired, ("Isolated", "With companion"))):
            style_axes(ax)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.margins(x=.08)
            ax.hlines(positions, start, end, color=INK, linewidth=1)
            ax.plot(start, positions, "o", color=BLUE, ms=5, label=labels[0])
            ax.plot(end, positions, "s", color=ORANGE, mfc="white", ms=5, mew=1.2, label=labels[1])
            center = ax.get_position().x0 + ax.get_position().width / 2
            fig.legend(*ax.get_legend_handles_labels(), loc="lower center",
                       bbox_to_anchor=(center, .012), ncol=2, handlelength=1.1, handletextpad=.5)
        return export_figure(fig, output / "sensitivity", caption=caption, data_sources=sources,
                             metadata=dict(title="Paired comparisons of eight Plummer encounters",
                                           renderer_sha256=digest(Path(__file__)),
                                           median_separation_change=median(delta),
                                           median_radius_change_percent=median(growth)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("examples/encounter/checks"))
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args(argv)
    plot(args.input, args.output)


if __name__ == "__main__":
    main()
