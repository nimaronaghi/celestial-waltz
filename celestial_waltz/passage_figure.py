"""Plot the measured separation and matched-particle offsets without a GPU."""

import argparse
import csv
import json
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
    samples = [float(row["time"]) for row in steps]

    with publication_style():
        fig = Figure(figsize=figure_size(height_mm=132))
        FigureCanvasAgg(fig)
        grid = fig.add_gridspec(2, 2, left=.081, right=.973, top=.925, bottom=.172,
                                wspace=.31, hspace=.29, height_ratios=(1.55, 1))
        orbit, shift, sensitivity, ratio = (fig.add_subplot(cell) for cell in grid)
        times = [float(row["time"]) for row in history]
        for ax in (orbit, shift, sensitivity, ratio):
            style_axes(ax)
            last = times[-1] if ax in (orbit, sensitivity) else samples[-1]
            ax.set_xticks([last * i / 6 for i in range(7)])
            ax.set_xlim(0, last)
            if ax in (sensitivity, ratio):
                ax.set_xlabel("Time (code units)")
            else:
                ax.tick_params(labelbottom=False)

        label_panel(orbit, "a", "Return passage")
        label_panel(sensitivity, "c", "Step sensitivity of each center estimate")
        for ax in (orbit, sensitivity):
            ax.axvspan(0, samples[-1], color="#e8f2f8", label="Film")
        for key, label, color, line in (
                ("separation", "Full groups", BLUE, "-"),
                ("inner_separation", "Inner regions", ORANGE, "--")):
            orbit.plot(times, [float(r[key]) for r in history], label=label, c=color, ls=line)
            change = [abs(float(r[key]) - float(r["fine_" + key])) for r in history]
            sensitivity.plot(times, change, c=color, ls=line)
        orbit.set_ylim(bottom=0)
        orbit.set_ylabel("3D separation, $d/a$")
        sensitivity.set_ylim(bottom=-.025 * sensitivity.get_ylim()[1])
        sensitivity.set_ylabel(r"$|d_h-d_{h/2}|/a$")

        label_panel(shift, "b", "Particle offsets during the film")
        for key, label, color, style in (
                ("h_rms", "$h$ vs. $h/2$", INK, "-"),
                ("half_rms", "$h/2$ vs. $h/4$", "#657a90", "--")):
            shift.plot(samples, positive_or_nan(float(r[key]) for r in steps),
                       label=label, c=color, ls=style)
        offsets = {}
        for mode in ("float32", "kahan", "mixed"):
            rows = [r for r in precision if r["mode"] == mode]
            if [float(r["time"]) for r in rows] != samples:
                raise ValueError("precision comparison needs identical sample times")
            offsets[mode] = [float(r["rms_distance"]) for r in rows]
        shift.plot(samples, positive_or_nan(offsets["float32"]), c=BLUE, ls="-.", label="FP32")
        shift.plot(samples, positive_or_nan(offsets["kahan"]), c=ORANGE, ls=":", lw=1.6, label="Kahan")
        shift.set_yscale("log")
        shift.yaxis.set_minor_locator(LogLocator(subs=[2., 5.]))
        shift.set_ylabel("RMS offset, $D/a$")
        label_panel(ratio, "d", "Kahan relative to mixed accumulation")
        delta = [100 * (k / m - 1) if m else float("nan")
                 for k, m in zip(offsets["kahan"], offsets["mixed"])]
        ratio.axhline(0, color=INK, lw=.7)
        ratio.plot(samples, delta, c=TEAL)
        ratio.set_ylabel(r"$100\,(D_{\rm Kahan}/D_{\rm mixed}-1)$ (%)")
        for ax, center, n in ((orbit, .273, 3), (shift, .782, 4)):
            fig.legend(*ax.get_legend_handles_labels(), loc="lower center",
                       bbox_to_anchor=(center, .018), ncol=n, columnspacing=.95,
                       handlelength=1.8, handletextpad=.42)

        return export_figure(fig, output / "checks", data_sources=list(dict.fromkeys(sources)),
            metadata=dict(title="A two-cloud passage and its numerical sensitivity",
                          renderer_sha256=digest(Path(__file__))),
            caption="Panel a shows the distance between full groups and between inner centers "
                    "at the movie step h. The inner estimate repeatedly trims each original "
                    "group to its central tenth. Shading marks the movie interval. Panel c "
                    "shows the absolute change in each separation under step halving. "
                    "Panel b shows the RMS distance between matched particles for successive "
                    "FP64 step halvings and for two FP32 force modes relative to FP64 at fixed h. "
                    "All state updates use FP64. Panel d resolves the nearly equal Kahan and mixed "
                    "offsets as their percentage difference relative to mixed. Initial zero "
                    "offsets are omitted on the log axis and the ratio is undefined there.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("examples/encounter/checks"))
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args(argv)
    plot(args.input, args.output)


if __name__ == "__main__":
    main()
