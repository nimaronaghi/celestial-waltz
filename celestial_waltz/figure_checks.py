"""Check publication layouts in display coordinates on the current figure canvas."""

from itertools import combinations


def _visible(artist):
    import numpy as np

    alpha = artist.get_alpha()
    return artist.get_visible() and (alpha is None or np.any(alpha))


def _decorations(fig):
    from matplotlib.legend import Legend
    from matplotlib.text import Text

    for artist in [*fig.texts, *fig.legends]:
        yield "figure", artist
    for index, ax in enumerate(fig.axes, start=1):
        if not _visible(ax):
            continue
        panel = f"axes {index}"
        # Only direct children. A legend is a single box containing its own text.
        for artist in ax.get_children():
            if isinstance(artist, (Text, Legend)):
                yield panel, artist
        for axis in (ax.xaxis, ax.yaxis):
            if not ax.axison or not _visible(axis):
                continue
            yield panel, axis.label
            yield panel, axis.get_offset_text()
            # Locators routinely provide extra ticks outside the drawn interval.
            low, high = sorted(axis.get_view_interval())
            for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                if _visible(tick) and low <= tick.get_loc() <= high:
                    yield panel, tick.label1
                    yield panel, tick.label2


def _covers_data(ax, box):
    from matplotlib.collections import PathCollection
    from matplotlib.colors import to_rgba
    from matplotlib.transforms import Bbox

    overlap = Bbox.intersection(ax.bbox, box)
    if overlap is None:
        return False
    for line in ax.lines:
        if not _visible(line):
            continue
        path = line.get_transform().transform_path(line.get_path())
        if (line.get_linestyle() != "None" and line.get_linewidth() > 0
                and to_rgba(line.get_color(), line.get_alpha())[3]):
            if path.intersects_bbox(overlap, filled=False):
                return True
        if line.get_marker() not in (None, "None", "", " ") and line.get_markersize() > 0:
            if any(overlap.contains(x, y) for x, y in path.vertices):
                return True
    for collection in ax.collections:
        if isinstance(collection, PathCollection) and _visible(collection):
            points = collection.get_offset_transform().transform(collection.get_offsets())
            alpha = collection.get_alpha()
            if getattr(alpha, "ndim", 0) and len(alpha) == len(points):
                points = points[alpha > 0]
            if any(overlap.contains(x, y) for x, y in points):
                return True
    return False


def check_layout(fig):
    """List clipping and overlap problems for visible text, ticks and legends.

    Allow 0.75 pt for bounding-box rounding. Legend checks use line paths and
    point centres, so visual review is still needed for fills and other marks.
    """
    from matplotlib.colors import to_rgba
    from matplotlib.legend import Legend
    from matplotlib.transforms import Bbox

    fig.draw_without_rendering()
    tolerance = .75 * fig.dpi / 72
    canvas = fig.bbox.padded(tolerance)
    boxes, problems = [], []
    for panel, artist in _decorations(fig):
        legend = isinstance(artist, Legend)
        if not _visible(artist):
            continue
        if not legend and (not artist.get_text().strip() or
                           not to_rgba(artist.get_color(), artist.get_alpha())[3]):
            continue
        name = panel + (" legend" if legend else f" {artist.get_text()!r}")
        box = artist.get_window_extent()
        if artist.get_clip_on() and artist.get_clip_box() is not None:
            clipped = Bbox.intersection(artist.get_clip_box(), box)
            if clipped is None:
                continue
            if max(box.width - clipped.width, box.height - clipped.height) > tolerance:
                problems.append(f"{name} is clipped by the axes")
            box = clipped
        if not (canvas.contains(box.x0, box.y0) and canvas.contains(box.x1, box.y1)):
            problems.append(f"{name} is clipped by the canvas")
        boxes.append((name, box))
        if legend and any(_covers_data(ax, box) for ax in fig.axes if _visible(ax)):
            problems.append(f"{name} covers plotted data")

    for (a, first), (b, second) in combinations(boxes, 2):
        overlap = Bbox.intersection(first, second)
        if overlap is not None and min(overlap.width, overlap.height) > tolerance:
            problems.append(f"{a} overlaps {b}")
    return problems
