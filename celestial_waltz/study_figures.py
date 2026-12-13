"""Plot verified saved measurements without importing CuPy or rerunning gravity."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .plotting import (BLUE, INK, ORANGE, TEAL, export_figure, figure_size, label_panel,
                       publication_style, style_axes)
from .study import digest


def _load(directory, manifest, names):
    path = directory / manifest
    meta = json.loads(path.read_text(encoding="utf-8"))
    tables = []
    for name in names:
        file = directory / name
        if name not in meta["data_sha256"] or digest(file) != meta["data_sha256"][name]:
            raise ValueError(f"missing measurement or checksum mismatch for {name}")
        with file.open(encoding="utf-8", newline="") as stream:
            tables.append(list(csv.DictReader(stream)))
    return meta, tables, [path] + [directory / name for name in names]


def _canvas(height):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=figure_size(height_mm=height))
    FigureCanvasAgg(fig)
    return fig


def _export(fig, stem, sources, title, caption):
    return export_figure(fig, stem, caption=caption, data_sources=sources, metadata={
        "title": title, "renderer_sha256": digest(Path(__file__))})


def plot_study(directory, output):
    from matplotlib.ticker import MaxNLocator

    meta, (policies, comparison), sources = _load(
        directory, "study.json", ["policies.csv", "comparison.csv"])
    counts, tail = meta["counts"], meta["principal_tail"]
    with publication_style():
        fig = _canvas(103)
        spec = fig.add_gridspec(2, 2, left=.085, bottom=.235, right=.973, top=.902,
                                wspace=.31, hspace=.48, width_ratios=[1.02, 1])
        ax = fig.add_subplot(spec[:, 0])
        style_axes(ax)
        for policy, text, color, mark, line in [
            ("global", "Global", BLUE, "o", "-"),
            ("budget5", "5% budget", ORANGE, "s", "--"),
            ("balanced", "Minimax", TEAL, "^", "-."),
        ]:
            rows = [r for r in policies if float(r["tail"]) == tail and r["policy"] == policy]
            values = [100 * float(r["worst_excess"]) for r in rows]
            ax.plot(range(len(counts)), values, color=color, label=text, marker=mark,
                    linestyle=line, mfc="white")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.09)
        label_panel(ax, "a", "Penalty in the worst affected shell")
        ax.set_xticks(range(len(counts)), [f"{n:,}" for n in counts])
        ax.margins(x=.095)
        ax.set_xlabel("Source particles, $N$")
        ax.set_ylabel("MSE above the shell’s own minimum (%)")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.175), ncol=3,
                  columnspacing=1., handlelength=1.9, handletextpad=.45)

        for k, region in enumerate(("outer", "global")):
            ax = fig.add_subplot(spec[k, 1])
            style_axes(ax)
            rows = [r for r in comparison if r["region"] == region and r["policy"] == "budget5"]
            fit, obs, low, high = (100 * np.array([float(r[key]) for r in rows])
                                   for key in ("predicted_change", "sampled_change", "low95", "high95"))
            x = np.arange(len(counts))
            # Offset the paired estimates within each count category.
            ax.plot(x - .09, fit, color=INK, marker="D", ms=3.0, label="Prediction")
            ax.vlines(x + .09, low, high, color=ORANGE, lw=1.05)
            for v in (low, high):
                ax.plot(x + .09, v, linestyle="none", marker="_", ms=5, color=ORANGE)
            ax.plot(x + .09, obs, marker="o", ms=3.8, mfc="white", mec=ORANGE, mew=1.1,
                    linestyle="none", label=f"{meta['backend'].upper()} sample")
            label_panel(ax, "bc"[k], "5% budget, " + ("outer shell" if k == 0 else "whole sphere"))
            ax.set_ylabel("MSE change (%)")
            ax.set_xlim(-.38, len(counts) - .62)
            ax.margins(y=.14)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.set_xticks(x, [f"{n:,}" for n in counts] if k else [])
            if k:
                ax.set_xlabel("Source particles, $N$")
                ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(.5, -.43),
                          columnspacing=1.2, handlelength=1.9, handletextpad=.45)
        caption = (
            f"Plummer force recovery with a single softening length, G=M=a=1. "
            f"The inner and outer shells each contain {100*tail:g}% of the smooth mass. "
            "Panel a shows the largest fractional excess of mean squared vector acceleration "
            "error (MSE) over each shell’s own grid minimum. Minimax minimizes this excess. "
            "The budget limits the expected whole-sphere increase to 5%. Panels b and c compare "
            "that budget with the whole-sphere optimum. Lines are finite-N predictions. "
            f"Points are ratios of ensemble means from {meta['realizations']} independent "
            f"{meta['backend'].upper()} source clouds per N and {meta['probes_per_shell']} probes "
            "per shell per cloud. Predictions and samples are offset within each N category. "
            "Bars show pointwise 95% paired bootstrap intervals. "
            "These static fields do not establish dynamical equilibrium.")
        return _export(fig, output / "resolution", sources, "Plummer force resolution", caption)


def plot_cuda(directory, output):
    meta, (raw, errors), sources = _load(directory, "benchmark.json", ["timings.csv", "accuracy.csv"])
    ns = np.array(sorted(meta["counts"]))
    with publication_style():
        fig = _canvas(135)
        (speed, error), (repeat, gain) = fig.subplots(2, 2)
        fig.subplots_adjust(left=.084, bottom=.177, right=.972, top=.922, wspace=.31, hspace=.54)
        for ax in (speed, error, repeat, gain):
            style_axes(ax)
            ax.margins(x=.085, y=.11)
            if ax is not repeat:
                ax.set_xticks(range(len(ns)), [f"{n:,}" for n in ns])
                ax.set_xlabel("Number of particles, $N$")
        speed.set_yscale("log")
        error.set_yscale("log")
        # Use actual run order, including the change of order between rounds.
        sequence = [r["mode"] for r in raw if int(r["n"]) == ns[-1] and r["kernel_ms"]]
        repeat.set_xlabel("Resident measurement index")
        repeat.set_xticks(range(0, len(sequence), max(1, (len(sequence) + 7) // 8)))
        repeat.margins(x=.035)
        base = None
        for mode, label, color, marker, line in [
            ("float32", "FP32", BLUE, "o", "-"),
            ("kahan", "FP32 with Kahan summation", ORANGE, "s", "--"),
            ("mixed", "FP32 with FP64 sums", TEAL, "^", "-."),
            ("float64", "FP64", INK, "D", ":"),
        ]:
            times = np.array([[float(r["kernel_ms"]) for r in raw
                               if int(r["n"]) == n and r["mode"] == mode] for n in ns])
            p25, median, p75 = np.quantile(ns[:, None]**2 / times / 1e6, [.25, .5, .75], axis=1)
            relative = np.array([next(float(r["relative_l2"]) for r in errors
                                      if r["mode"] == mode and int(r["n"]) == n) for n in ns])
            style = dict(color=color, marker=marker, ls=line, mfc="white")
            # Keep paired points legible at shared counts, without changing y values.
            centers = np.arange(len(ns))
            speed.errorbar(centers + (-.085 if mode in ("float32", "mixed") else .085),
                           median, yerr=[median - p25, p75 - median], capsize=2, **style)
            bias = {"kahan": -.10, "mixed": .10}.get(mode, 0.)
            error.plot(centers + bias, relative, label=label, **style)
            order = [i for i, name in enumerate(sequence) if name == mode]
            repeat.plot(order, times[-1] / times[-1, 0], color=color, marker=marker,
                        linestyle="none", mfc="white")
            if mode == "float32":
                base = relative
            elif mode in ("kahan", "mixed"):
                y = np.divide(base, relative, out=np.full_like(base, np.nan), where=relative > 0)
                gain.vlines(centers + bias, 0, y, colors=color, linewidth=.9)
                gain.plot(centers + bias, y, color=color, marker=marker, ls="none", mfc="white")
        gain.set_ylim(bottom=0)
        label_panel(speed, "a", "Resident kernel throughput")
        label_panel(error, "b", "Agreement with the CPU reference")
        label_panel(repeat, "c", f"Timing variation at $N = {ns[-1]:,}$".replace(",", r"{,}"))
        label_panel(gain, "d", "Effect of changing the accumulator")
        speed.set_ylabel(r"Throughput ($10^9$ pairs s$^{-1}$)")
        error.set_ylabel("Relative $L_2$ acceleration error")
        repeat.set_ylabel("Kernel time / first kernel time")
        gain.set_ylabel("FP32 error / alternative error")
        fig.legend(*error.get_legend_handles_labels(), ncol=4, loc="lower center",
                   bbox_to_anchor=(.5, .015), columnspacing=1.8, handletextpad=.5)
        caption = (
            f"{meta['gpu']}, direct Plummer sums at softening {meta['eps']}, G=M=a=1. "
            "Panel a counts N² ordered interactions including the zero diagonal. "
            f"Markers and bars show median and interquartile range across {meta['repeats']} "
            "resident CUDA event measurements. Compilation, validation, transfers and integration "
            "are excluded. Panel b compares all acceleration components with a blocked NumPy FP64 "
            "reference for one shared seeded realization per N. Panel c divides each mode's kernel "
            "times on the largest fixture by its first timed repeat. Indices give the order of "
            "resident GPU measurements from zero. Panel d resolves the two nearly coincident "
            "curves in b by dividing the ordinary FP32 error by each alternative's error. "
            "Markers in a, b and d are offset within each particle count for legibility. Higher ratios indicate "
            "closer agreement with the same reference. These are discrete force comparisons.")
        return _export(fig, output / "precision", sources, "CUDA throughput and precision", caption)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, help="sampled study directory")
    parser.add_argument("--cuda", type=Path, help="CUDA benchmark directory")
    parser.add_argument("--output", type=Path, help="destination, defaults to the input directories")
    args = parser.parse_args(argv)
    if not (args.study or args.cuda):
        parser.error("provide --study and/or --cuda")
    if args.study:
        plot_study(args.study, args.output or args.study)
    if args.cuda:
        plot_cuda(args.cuda, args.output or args.cuda)
    return 0
