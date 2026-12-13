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
    from .passage import inner_center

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
        groups = np.split(x, 2)
        c = np.stack([group.mean(axis=0) for group in groups])
        inner = None
        if index in movie:
            expected = [[float(row[g + "_" + k]) for k in "xyz"] for g in "ab"]
            if not np.allclose(c, expected, atol=1e-12, rtol=1e-11):
                raise ValueError("snapshot and measured centers disagree")
        else:
            inner = np.stack([inner_center(group) for group in groups])
            if not np.isclose(np.linalg.norm(inner[0] - inner[1]), float(row["inner_separation"]),
                              atol=1e-12, rtol=1e-11):
                raise ValueError("snapshot and measured inner separation disagree")
        distance = np.linalg.norm(c[0] - c[1])
        if not np.isclose(distance, float(row["separation"]), atol=1e-12, rtol=1e-11):
            raise ValueError("snapshot and measured separation disagree")
        sets.append((index, float(row["time"]), distance, c, inner, occupancy(x)))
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


def _inner_window(centers):
    """Zoom by cropping whole histogram cells. Retain the original field as a fallback."""
    outer = np.abs(centers[:, :2]).max()
    return next((r for r in (1, 2, 4) if outer <= .9 * r), 9)


def _markers(ax, centers, bound):
    """Keep exact coordinates, nesting the symbols if their projections nearly coincide."""
    import matplotlib.patheffects as effects

    visible = (np.abs(centers[:, :2]) < bound).all(axis=1)
    width_pt = ax.get_position().width * ax.figure.get_figwidth() * 72
    gap = np.linalg.norm(centers[0, :2] - centers[1, :2]) * width_pt / (2 * bound)
    nested = bool(visible.all() and gap < 7)
    sizes = (10 + 2 * gap, 3.5) if nested else (5, 5)
    for i, (label, color, symbol) in enumerate(zip(("Group A", "Group B"),
                                                   (BLUE, ORANGE), ("o", "s"))):
        x, y = centers[i, :2] if visible[i] else ([], [])
        ax.plot(x, y, label=label, color=color, marker=symbol, ms=sizes[i],
                markerfacecolor="none", mew=1.1, ls="none",
                path_effects=[effects.withStroke(linewidth=2.5, foreground="white")])
    return nested, visible.tolist()


def _render(stem, info, sources, snapshots, scale, paired):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    counts = [int(hist.sum()) for *_, hist in snapshots]
    late = stem.name == "return"
    with publication_style():
        fig = Figure(figsize=figure_size(height_mm=155 if late else 86))
        FigureCanvasAgg(fig)
        if late:
            axes, details = fig.subplots(2, 3)
            fig.subplots_adjust(left=.070, bottom=.154, right=.978, top=.947,
                                wspace=.265, hspace=.36)
        else:
            axes = fig.subplots(1, 3, sharey=True)
            fig.subplots_adjust(left=.072, bottom=.292, right=.978, top=.911, wspace=.105)
        inner_views, marks = [], {}
        for i, (ax, (_, time, distance, centers, inner, hist)) in enumerate(zip(axes, snapshots)):
            style_axes(ax, grid=False)
            image = ax.imshow(hist, extent=(-9, 9, -9, 9), origin="lower",
                              interpolation="nearest", **scale)
            ax.set(xticks=range(-8, 9, 4), yticks=range(-8, 9, 4), xlabel="$x/a$")
            if not i:
                ax.set_ylabel("$y/a$")
            letter = "abc"[i]
            label_panel(ax, letter, ("Full, " if late else "") + f"$t={time:g}$")
            ax.set_title(f"$d/a={distance:.2f}$", loc="right", pad=7)
            marks[letter] = _markers(ax, centers, 9)
            if late:
                detail = details[i]
                style_axes(detail, grid=False)
                r = _inner_window(inner)
                region = slice(72 - 8 * r, 72 + 8 * r)
                crop = hist[region, region]
                detail.imshow(crop, extent=(-r, r, -r, r), origin="lower",
                              interpolation="nearest", **scale)
                ticks = range(-8, 9, 4) if r == 9 else np.linspace(-r, r, 5)
                detail.set(xticks=ticks, yticks=ticks, xlabel="$x/a$")
                detail.tick_params(axis="x", pad=6.5)
                if not i:
                    detail.set_ylabel("$y/a$")
                letter = "def"[i]
                d = np.linalg.norm(inner[0] - inner[1])
                label_panel(detail, letter, f"Inner, $t={time:g}$")
                detail.set_title(fr"$d_{{\rm in}}/a={d:.2f}$", loc="right", pad=7)
                marks[letter] = _markers(detail, inner, r)
                inner_views.append(dict(centers_a=inner.tolist(), separation_a=float(d),
                                        projected_separation_a=float(np.linalg.norm(
                                            inner[0, :2] - inner[1, :2])),
                                        extent_a=[-r, r], visible_particles=int(crop.sum())))
        footer = 86 / 155 if late else 1
        fig.legend(*axes[0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.238, .09 * footer),
                   ncol=2, columnspacing=1.5, handlelength=1.1, handletextpad=.4)
        bar = fig.colorbar(image, cax=fig.add_axes([.657, .123 * footer, .310, .036 * footer]),
                           orientation="horizontal")
        limit = int(np.sqrt(scale["norm"].vmax))
        bar.set_ticks(np.rint(np.linspace(0, limit, min(limit + 1, 10)))**2)
        bar.ax.tick_params(axis="x", direction="out", length=2)
        fig.text(.626, .14 * footer, "Particles per cell", ha="right", va="center")
        title = "Two Plummer groups after the film" if late else "Two Plummer groups during the film"
        scope = "The film panels and the full views after the film" if paired else "All three panels"
        epochs = ("The top row shows three times in the longer integration."
                  if late else "The panels show the initial state, the smallest sampled "
                  "centroid separation within the movie and the final movie frame.")
        caption = (
            f"{title}. {epochs} The times t use dimensionless simulation units at the original "
            f"timestep h = {info['dt']:.6g}. The simulation follows {2 * info['count_per_cloud']:,} "
            "equal-mass particles. Each cell of side a/8 counts particles from both groups "
            f"in projection. {scope} use the same x-y window and square-root color scale. "
            f"Panels a to c contain {counts[0]:,}, {counts[1]:,} and {counts[2]:,} visible particles "
            "from left to right. Circles mark the projected centroid of original group A and "
            "squares that of B. Both centroids and their three-dimensional separation d use "
            "all original members, even those outside the window. The unit a is the Plummer "
            "scale radius.")
        extra = {}
        if late:
            n = max(1, info["count_per_cloud"] // 10)
            windows = ", ".join(f"±{view['extent_a'][1]}a" for view in inner_views)
            caption += (
                f" In panels d to f the symbols mark the centers of the inner {n:,} members "
                "of each original group. Each pass retains roughly the nearest 80% by 3D "
                "distance from the current mean until the last pass reaches the target count. "
                "The label d_in gives their 3D separation. The lower views span "
                f"{windows} on both axes, from left to right. They show the same counts "
                "from both groups with unchanged cells and color scale. In panel f the inner "
                f"centers are {inner_views[-1]['projected_separation_a']:.3f}a apart in projection "
                f"and {inner_views[-1]['separation_a']:.3f}a apart in 3D. A small inner "
                "separation alone cannot distinguish two cores from sampling variation "
                "within a single core.")
            extra.update(inner_views=inner_views, inner_count=n,
                         inner_source_sha256=digest(Path(__file__).with_name("passage.py")))
        nested = [key for key in sorted(marks) if marks[key][0]]
        if nested:
            caption += (f" Nested markers in {', '.join(nested)} identify nearly coincident "
                        "projections. Their centers retain the measured coordinates. Overlap "
                        "in projection can hide separation along the line of sight.")
        if any(not all(visible) for _, visible in marks.values()):
            caption += " Centers on or outside the window boundary have no marker."
        return export_figure(fig, stem, data_sources=sources, caption=caption,
                             metadata=dict(title=title, frames=[s[0] for s in snapshots],
                                           times=[s[1] for s in snapshots], dt=info["dt"],
                                           separation_a=[float(s[2]) for s in snapshots],
                                           renderer_sha256=digest(Path(__file__)),
                                           visible_particles=counts, bins_per_side=144,
                                           extent_a=[-9, 9], maximum_count=scale["norm"].vmax,
                                           nested_panels=nested, **extra))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("examples/encounter"))
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args(argv)
    plate(args.input, args.output)


if __name__ == "__main__":
    main()
