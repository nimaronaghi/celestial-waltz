"""Plot the measured separation and matched-particle offsets without a GPU."""

import argparse
import csv
import json
import math
from pathlib import Path

from .plotting import (BLUE, INK, ORANGE, TEAL, export_figure, figure_size, label_panel,
                       positive_or_nan, publication_style, style_axes)
from .study import digest


def plot(directory, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import LogLocator

    sources = []

    def table(filename, manifest):
        report = directory / manifest
        data = directory / filename
        info = json.loads(report.read_text(encoding="utf-8"))
        if digest(data) != info.get("data_sha256", info.get("sha256"))[filename]:
            raise ValueError(f"measurement checksum mismatch for {filename}")
        sources.extend([report, data])
        with data.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle)), info

    history, follow = table("passage.csv", "passage.json")
    precision, modes = table("trajectory-precision.csv", "trajectory-precision.json")
    if follow["input_sha256"] != modes["run_sha256"]:
        raise ValueError("different reference trajectories")
    steps, _ = table("convergence.csv", "passage.json")
    times = [float(r["time"]) for r in history]
    samples = [float(r["time"]) for r in precision if r["mode"] == "float64"]
    rate = follow["samples_per_unit"]
    if (len(samples) < 2 or not times
            or [float(r["time"]) for r in steps] != times
            or times != [i / rate for i in range(len(history))]
            or times[:len(samples)] != samples):
        raise ValueError("need identical times in the film and follow-up tables")

    with publication_style():
        fig = Figure(figsize=figure_size(height_mm=161))
        FigureCanvasAgg(fig)
        grid = fig.add_gridspec(2, 2, left=.082, right=.971, top=.945, bottom=.148,
                                wspace=.30, hspace=.76)
        orbit, shift, zoom, ratio = (fig.add_subplot(cell) for cell in grid)
        cut = int(.8 * (len(history) - 1))
        for ax in (orbit, shift, zoom, ratio):
            style_axes(ax)
            start = times[cut] if ax is zoom else 0
            stop = samples[-1] if ax is shift else times[-1]
            ax.set_xticks([start + (stop - start) * i / 6 for i in range(7)])
            ax.set_xlim(start, stop)
            ax.tick_params(axis="x", pad=5)
            ax.set_xlabel("Time (code units)")
        for ax in (orbit, ratio):
            ax.axvspan(0, samples[-1], color="#e2eff6", label="Film")

        label_panel(orbit, "a", "Two definitions of center")
        for key, label, color, line in (
                ("separation", "Full groups", BLUE, "-"),
                ("inner_separation", "Inner regions", ORANGE, "--")):
            series = [[float(r[prefix + key]) for r in history]
                      for prefix in ("", "fine_", "quarter_")]
            orbit.plot(times, series[-1], label=label, c=color, ls=line)
            orbit.fill_between(times, list(map(min, zip(*series))), list(map(max, zip(*series))),
                               color=INK, alpha=.3, linewidth=0,
                               label="Step range" if key == "inner_separation" else None)
        orbit.set_ylim(bottom=0)
        orbit.set_ylabel("3D separation, $d/a$")

        label_panel(shift, "b", "Particle offsets during the film")
        for key, label, color, style in (
                ("h_rms", "$h$ vs. $h/2$", INK, "-"),
                ("half_rms", "$h/2$ vs. $h/4$", "#657a90", "--")):
            shift.plot(samples, positive_or_nan(float(r[key]) for r in steps[:len(samples)]),
                       label=label, c=color, ls=style)
        for mode, label, color, style in (("float32", "FP32", BLUE, "-."),
                                          ("kahan", "Kahan", ORANGE, ":")):
            rows = [r for r in precision if r["mode"] == mode]
            if [float(r["time"]) for r in rows] != samples:
                raise ValueError("precision comparison needs identical sample times")
            shift.plot(samples, positive_or_nan(float(r["rms_distance"]) for r in rows),
                       c=color, ls=style, lw=1.5, label=label)
        shift.set_yscale("log")
        shift.yaxis.set_minor_locator(LogLocator(subs=[2., 5.]))
        shift.set_ylabel("RMS offset, $D/a$")

        label_panel(zoom, "c", "Inner separation at three timesteps")
        for j, (prefix, label, color, style, symbol) in enumerate((
                ("", "$h$", BLUE, "-", "o"), ("fine_", "$h/2$", ORANGE, "--", "s"),
                ("quarter_", "$h/4$", INK, "-.", "^"))):
            zoom.plot(times[cut:], [float(r[prefix + "inner_separation"]) for r in history[cut:]],
                      label=label, color=color, ls=style, lw=.95, marker=symbol, ms=3.2,
                      markevery=(j * rate // 2, 2 * rate), mfc="white", mew=.8)
        pad = .017 * (times[-1] - times[cut])
        zoom.set_xlim(times[cut] - pad, times[-1] + pad)
        zoom.set_ylim(bottom=-.02 * zoom.get_ylim()[1])
        zoom.set_ylabel("3D separation, $d/a$")

        label_panel(ratio, "d", "Timestep diagnostic over the full run")
        apparent = [math.log2(a / b) if min(a, b) > 0 else math.nan
                    for a, b in ((float(r["h_rms"]), float(r["half_rms"])) for r in steps)]
        ratio.plot(times, apparent, c=TEAL, label="Measured")
        ratio.axhline(2, color=INK, ls=":", lw=1.1, label="Second order")
        ratio.set_ylabel(r"$\log_2\, [D(h,h/2)/D(h/2,h/4)]$")
        for ax, center, y in ((orbit, .275, .527), (shift, .777, .527),
                              (zoom, .275, .012), (ratio, .777, .012)):
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(center, y),
                       ncol=len(labels), columnspacing=.85, handlelength=1.7, handletextpad=.4)

        return export_figure(fig, output / "checks", data_sources=list(dict.fromkeys(sources)),
            metadata=dict(title="A two-cloud passage and its numerical sensitivity",
                          renderer_sha256=digest(Path(__file__))),
            caption=f"All three FP64 runs have {rate} samples per code time unit up to "
                    f"t = {times[-1]:g}, with h = {follow['steps'][0]:.7g}. Blue shading marks "
                    f"the movie through t = {samples[-1]:g}. Panel a shows full centroids and "
                    "inner centers after iterative trimming to the central tenth. Curves use "
                    "h/4 and the gray bands span all three steps, often within the line width. "
                    "Panel b shows RMS offsets D between matched particles for successive FP64 "
                    "step halvings and for plain and compensated FP32 forces relative to FP64 "
                    "at fixed h. State updates use FP64. Panel c enlarges the final fifth, "
                    "with staggered symbols every two time units. Panel d compares the log "
                    "ratio of successive offsets with the second-order expectation. Once this "
                    "ratio departs from two, the early convergence estimate cannot be "
                    "extrapolated. Initial zero offsets and the undefined ratio are omitted.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("examples/encounter/checks"))
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args(argv)
    plot(args.input, args.output)


if __name__ == "__main__":
    main()
