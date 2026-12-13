"""Draw a static three-epoch plate from the film's full particle snapshots."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .plotting import (BLUE, ORANGE, count_scale, export_figure, figure_size, label_panel,
                       publication_style, style_axes)
from .study import digest


def occupancy(points):
    """Counts per square cell of side a/8. No weighting or display smoothing."""
    counts, _, _ = np.histogram2d(*points[:, :2].T, bins=144, range=[(-9, 9)] * 2)
    return counts.T


def plate(directory, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import matplotlib.patheffects as effects

    sources = [directory / "run.json", directory / "checks" / "passage.json",
               directory / "diagnostics.csv"]
    info, follow = [json.loads(p.read_text(encoding="utf-8")) for p in sources[:2]]
    if (follow["input_sha256"] != digest(sources[0])
            or info["data_sha256"]["diagnostics.csv"] != digest(sources[2])):
        raise ValueError("inconsistent encounter and snapshot provenance")
    with sources[2].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    sets = []
    for index in (0, info["closest_sample"], info["intervals"]):
        path = directory / "checks" / f"frame-{index:03d}.npz"
        if digest(path) != follow["sha256"][path.name]:
            raise ValueError(f"snapshot checksum mismatch for {path.name}")
        sources.append(path)
        with np.load(path, allow_pickle=False) as archive:
            x = archive["positions"]
        if x.shape != (info["count_per_cloud"] * 2, 3) or not np.isfinite(x).all():
            raise ValueError("invalid snapshot")
        c = np.stack([group.mean(axis=0) for group in np.split(x, 2)])
        expected = [[float(rows[index][g + "_" + k]) for k in "xyz"] for g in "ab"]
        if not np.allclose(c, expected, atol=1e-12, rtol=1e-11):
            raise ValueError("snapshot and measured centers disagree")
        sets.append((float(rows[index]["time"]), c, occupancy(x)))
    counts = [int(hist.sum()) for _, _, hist in sets]
    scale = count_scale(max(hist.max() for _, _, hist in sets))
    with publication_style():
        fig = Figure(figsize=figure_size(height_mm=86))
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 3, sharey=True)
        fig.subplots_adjust(left=.072, bottom=.292, right=.978, top=.911, wspace=.105)
        for i, (ax, (time, centers, hist)) in enumerate(zip(axes, sets)):
            style_axes(ax, grid=False)
            image = ax.imshow(hist, extent=(-9, 9, -9, 9), origin="lower",
                              interpolation="nearest", **scale)
            ax.set(xticks=range(-8, 9, 4), yticks=range(-8, 9, 4), xlabel="$x/a$")
            if not i:
                ax.set_ylabel("$y/a$")
            label_panel(ax, "abc"[i], ("Initial state", "Closest sample", "End of film")[i])
            ax.set_title(f"$t={time:g}$", loc="right", pad=7)
            for center, label, color, symbol in zip(centers, ("Group A", "Group B"),
                                                     (BLUE, ORANGE), ("o", "s")):
                ax.plot(*center[:2], label=label, color=color, marker=symbol, ms=5,
                        markerfacecolor="none", mew=1.1, ls="none",
                        path_effects=[effects.withStroke(linewidth=2.5, foreground="white")])
        fig.legend(*axes[0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.238, .09),
                   ncol=2, columnspacing=1.5, handlelength=1.1, handletextpad=.4)
        bar = fig.colorbar(image, cax=fig.add_axes([.657, .123, .310, .036]),
                           orientation="horizontal")
        bar.set_ticks(np.arange(int(np.sqrt(scale["norm"].vmax)) + 1)**2)
        fig.text(.626, .14, "Particles per cell", ha="right", va="center")
        caption = (
            f"Projected positions of two interacting Plummer spheres with {len(x):,} equal-mass "
            "particles in total. Each panel uses the same fixed x-y window and square-root "
            f"count scale. Cells have side a/8. The panels contain {counts[0]:,}, {counts[1]:,} "
            f"and {counts[2]:,} particles. Open circles and squares mark the projected centers "
            "of all members of the original groups, including particles outside the field. "
            "Panel b is the minimum sampled three-dimensional centroid distance during the movie. "
            "Times use the simulation's dimensionless units.")
        return export_figure(fig, output / "snapshots", data_sources=sources, caption=caption,
                             metadata=dict(title="Two Plummer spheres in projection",
                                           renderer_sha256=digest(Path(__file__)),
                                           visible_particles=counts, bins_per_side=144,
                                           extent_a=[-9, 9], maximum_count=scale["norm"].vmax))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("examples/encounter"))
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args(argv)
    plate(args.input, args.output)


if __name__ == "__main__":
    main()
