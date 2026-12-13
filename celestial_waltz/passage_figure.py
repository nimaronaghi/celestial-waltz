"""Plot the measured separation and matched-particle offsets without a GPU."""

import argparse
import csv
import json
from pathlib import Path

from .plotting import export_figure, figure_size, label_panel, positive_or_nan, publication_style
from .study import digest


def plot(directory, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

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
        fig = Figure(figsize=figure_size(height_mm=89))
        FigureCanvasAgg(fig)
        left, right = fig.subplots(1, 2)
        fig.subplots_adjust(left=.078, right=.975, top=.865, bottom=.27, wspace=.3)
        for ax in [left, right]:
            ax.spines[["right", "top"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#8192a0")
            ax.tick_params(direction="out", top=False, right=False, which="both")
            ax.grid(axis="y", color="#dce4ea", linewidth=.55)
            ax.set_xlabel("Time (code units)")

        label_panel(left, "a", "Separation beyond the film")
        times = [float(row["time"]) for row in history]
        left.axvspan(0, samples[-1], color="#e8f2f8", label="Film interval")
        for key, label, color, line in (
                ("separation", "All members", "#006BA6", "-"),
                ("inner_separation", "Inner estimate", "#BA4C00", "--")):
            left.plot(times, [float(r[key]) for r in history], label=label, c=color, ls=line, lw=1.5)
        left.set_xlim(0, times[-1])
        left.set_ylim(bottom=0)
        left.set_ylabel("3D distance ($a$)")
        left.legend(loc="upper center", bbox_to_anchor=(.5, -.23), ncol=2, columnspacing=1.)

        label_panel(right, "b", "Position differences during the film")
        for key, label, color, style in (
                ("h_rms", "$h$ vs. $h/2$", "#24394D", "-"),
                ("half_rms", "$h/2$ vs. $h/4$", "#638299", "--")):
            right.plot(samples, positive_or_nan(float(r[key]) for r in steps), label=label,
                       lw=1.4, c=color, ls=style)
        for mode, label, color, style in (
                ("float32", "FP32", "#BA4C00", "-"),
                ("kahan", "Kahan", "#006BA6", "-"),
                ("mixed", "Mixed", "#00816A", ":")):
            rows = [r for r in precision if r["mode"] == mode]
            if [float(r["time"]) for r in rows] != samples:
                raise ValueError("precision comparison needs identical sample times")
            right.plot(samples, positive_or_nan(float(r["rms_distance"]) for r in rows),
                       label=label, c=color, ls=style, lw=1.6)
        right.set_yscale("log")
        right.set_xlim(0, samples[-1])
        right.set_xticks([samples[-1] * j / 6 for j in range(7)])
        right.set_ylabel("RMS difference ($a$)")
        right.legend(loc="upper center", bbox_to_anchor=(.5, -.23), ncol=3, columnspacing=1.,
                     handlelength=1.8)

        return export_figure(fig, output / "checks", data_sources=list(dict.fromkeys(sources)),
            metadata=dict(title="A two-cloud passage and its numerical sensitivity",
                          renderer_sha256=digest(Path(__file__))),
            caption="Left, distances between the original groups at the movie timestep. The inner "
                    "estimate repeatedly trims each group to its central tenth. Right, RMS 3D "
                    "position differences for matched particles. The two upper curves compare "
                    "successive FP64 timesteps. The three lower curves vary the force calculation "
                    "against FP64 at fixed h with FP64 state updates. Kahan and mixed nearly "
                    "coincide. Zero initial differences are omitted on the log scale.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("examples/encounter/checks"))
    parser.add_argument("--output", type=Path, default=Path("results/figures"))
    args = parser.parse_args(argv)
    plot(args.input, args.output)


if __name__ == "__main__":
    main()
