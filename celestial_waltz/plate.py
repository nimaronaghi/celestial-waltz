"""Plot the film and, when available, three later snapshots on a common count scale."""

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


def _table(path, expected_hash):
    if digest(path) != expected_hash:
        raise ValueError(f"measurement checksum mismatch for {path.name}")
    with path.open(encoding="utf-8", newline="") as handle:
        return {int(row["frame"]): row for row in csv.DictReader(handle)}


def _snapshots(directory):
    from .passage import separation

    checks = directory / "checks"
    sources = [directory / "run.json", checks / "passage.json", directory / "diagnostics.csv"]
    info, follow = [json.loads(p.read_text(encoding="utf-8")) for p in sources[:2]]
    rate = info["samples_per_unit"]
    if (follow["input_sha256"] != digest(sources[0])
            or follow.get("samples_per_unit", rate) != rate
            or follow.get("steps", [info["dt"]])[0] != info["dt"]):
        raise ValueError("inconsistent encounter and snapshot provenance")
    rows = _table(sources[2], info["data_sha256"]["diagnostics.csv"])
    movie = [0, info["closest_sample"], info["intervals"]]
    if movie[1] != min(rows, key=lambda i: float(rows[i]["separation"])):
        raise ValueError("closest sample disagrees with measurements")
    later = sorted(i for i in follow["saved_frames"] if i > movie[-1])
    selected = [t * rate for t in (77, 122, 150)]
    if set(selected).issubset(later):
        later = selected
    elif len(later) != 3:
        later = []
    extended = {}
    if later:
        sources.append(checks / "passage.csv")
        extended = _table(sources[-1], follow["sha256"]["passage.csv"])
    sets = []
    for index in movie + later:
        row = (rows if index in movie else extended).get(index)
        if row is None or float(row["time"]) != index / rate:
            raise ValueError(f"inconsistent measurement time for frame {index}")
        path = checks / f"frame-{index:03d}.npz"
        if digest(path) != follow["sha256"].get(path.name):
            raise ValueError(f"snapshot checksum mismatch for {path.name}")
        sources.append(path)
        with np.load(path, allow_pickle=False) as archive:
            x = archive["positions"]
            masses = archive["masses"]
        if x.shape != (info["count_per_cloud"] * 2, 3) or not np.isfinite(x).all():
            raise ValueError("invalid snapshot")
        if masses.shape != (len(x),) or not np.all(masses == 1 / info["count_per_cloud"]):
            raise ValueError("expected equal particle masses and unit mass per group")
        c = np.stack([group.mean(axis=0) for group in np.split(x, 2)])
        if index in movie:
            expected = [[float(row[g + "_" + k]) for k in "xyz"] for g in "ab"]
            if not np.allclose(c, expected, atol=1e-12, rtol=1e-11):
                raise ValueError("snapshot and measured centers disagree")
        elif not np.isclose(separation(x, inner=True), float(row["inner_separation"]),
                            atol=1e-12, rtol=1e-11):
            raise ValueError("snapshot and measured inner separation disagree")
        distance = np.linalg.norm(c[0] - c[1])
        if not np.isclose(distance, float(row["separation"]), atol=1e-12, rtol=1e-11):
            raise ValueError("snapshot and measured separation disagree")
        sets.append((index, float(row["time"]), distance, c, occupancy(x)))
    return info, sources, sets


def plate(directory, output):
    """Validate all inputs before either export, including those setting the count scale."""
    info, sources, snapshots = _snapshots(directory)
    scale = count_scale(max(hist.max() for *_, hist in snapshots))
    paired = len(snapshots) == 6
    paths = _render(output / "snapshots", info, sources, snapshots[:3], scale, paired)
    if paired:
        _render(output / "return", info, sources, snapshots[3:], scale, paired)
    return paths


def _render(stem, info, sources, snapshots, scale, paired):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import matplotlib.patheffects as effects

    counts = [int(hist.sum()) for *_, hist in snapshots]
    late = stem.name == "return"
    with publication_style():
        fig = Figure(figsize=figure_size(height_mm=86))
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 3, sharey=True)
        fig.subplots_adjust(left=.072, bottom=.292, right=.978, top=.911, wspace=.105)
        for i, (ax, (_, time, distance, centers, hist)) in enumerate(zip(axes, snapshots)):
            style_axes(ax, grid=False)
            image = ax.imshow(hist, extent=(-9, 9, -9, 9), origin="lower",
                              interpolation="nearest", **scale)
            ax.set(xticks=range(-8, 9, 4), yticks=range(-8, 9, 4), xlabel="$x/a$")
            if not i:
                ax.set_ylabel("$y/a$")
            label_panel(ax, "abc"[i], f"$t={time:g}$")
            ax.set_title(f"$d/a={distance:.2f}$", loc="right", pad=7)
            for center, label, color, symbol in zip(centers, ("Group A", "Group B"),
                                                     (BLUE, ORANGE), ("o", "s")):
                ax.plot(*center[:2], label=label, color=color, marker=symbol, ms=5,
                        markerfacecolor="none", mew=1.1, ls="none",
                        path_effects=[effects.withStroke(linewidth=2.5, foreground="white")])
        fig.legend(*axes[0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.238, .09),
                   ncol=2, columnspacing=1.5, handlelength=1.1, handletextpad=.4)
        bar = fig.colorbar(image, cax=fig.add_axes([.657, .123, .310, .036]),
                           orientation="horizontal")
        limit = int(np.sqrt(scale["norm"].vmax))
        bar.set_ticks(np.rint(np.linspace(0, limit, min(limit + 1, 10)))**2)
        bar.ax.tick_params(axis="x", direction="out", length=2)
        fig.text(.626, .14, "Particles per cell", ha="right", va="center")
        title = "Two Plummer groups after the film" if late else "Two Plummer groups during the film"
        scope = "Both triptychs" if paired else "All three panels"
        epochs = ("These are selected times in the longer integration."
                  if late else "The panels show the initial state, the smallest sampled "
                  "centroid separation within the movie and the final movie frame.")
        caption = (
            f"{title}. {epochs} The times t use dimensionless simulation units at the original "
            f"timestep h = {info['dt']:.6g}. The simulation follows {2 * info['count_per_cloud']:,} "
            "equal-mass particles. Each cell of side a/8 counts particles from both groups "
            f"in projection. {scope} use the same x-y window and square-root color scale. "
            f"The panels contain {counts[0]:,}, {counts[1]:,} and {counts[2]:,} visible particles "
            "from left to right. Circles mark the projected centroid of original group A and "
            "squares that of B. Both centroids and their three-dimensional separation d use "
            "all original members, even those outside the window. The unit a is the Plummer "
            "scale radius.")
        return export_figure(fig, stem, data_sources=sources, caption=caption,
                             metadata=dict(title=title, frames=[s[0] for s in snapshots],
                                           times=[s[1] for s in snapshots], dt=info["dt"],
                                           separation_a=[float(s[2]) for s in snapshots],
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
