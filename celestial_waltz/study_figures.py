"""Plot verified saved measurements without importing CuPy or rerunning gravity."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .plotting import export_figure, figure_size, label_panel, publication_style
from .study import digest

BLUE, ORANGE, INK, TEAL = "#006BA6", "#BA4C00", "#253950", "#00816A"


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


def _tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", top=False, right=False, which="both")
    ax.spines[["bottom", "left"]].set_color("#778899")
    ax.grid(axis="y", color="#dce4ea", linewidth=0.5)


def _export(fig, stem, sources, title, caption):
    return export_figure(fig, stem, caption=caption, data_sources=sources, metadata={
        "title": title, "renderer_sha256": digest(Path(__file__))})


def plot_study(directory, output):
    meta, (policies, comparison), sources = _load(
        directory, "study.json", ["policies.csv", "comparison.csv"])
    counts, tail = meta["counts"], meta["principal_tail"]
    with publication_style():
        fig = _canvas(86)
        spec = fig.add_gridspec(2, 2, left=.084, bottom=.17, right=.974, top=.86,
                                wspace=.34, hspace=.58, width_ratios=[1.10, 1])
        ax = fig.add_subplot(spec[:, 0])
        _tidy(ax)
        for policy, text, color, mark, line in [
            ("global", "Whole-sphere optimum", BLUE, "o", "-"),
            ("budget5", "5% budget", ORANGE, "s", "--"),
            ("balanced", "Minimax", TEAL, "^", "-."),
        ]:
            rows = [r for r in policies if float(r["tail"]) == tail and r["policy"] == policy]
            values = [100 * float(r["worst_excess"]) for r in rows]
            ax.plot(range(len(counts)), values, color=color, label=text, marker=mark,
                    linestyle=line, lw=1.65, ms=4.8)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.09)
        label_panel(ax, "a", "Penalty in the worst affected shell")
        ax.set_xticks(range(len(counts)), [f"{n:,}" for n in counts])
        ax.margins(x=.095)
        ax.set_xlabel("Source particles, $N$")
        ax.set_ylabel("MSE above the shell’s own minimum (%)")
        ax.legend(loc="upper left", borderaxespad=.12)

        for k, region in enumerate(("outer", "global")):
            ax = fig.add_subplot(spec[k, 1])
            _tidy(ax)
            rows = [r for r in comparison if r["region"] == region and r["policy"] == "budget5"]
            fit, obs, low, high = (100 * np.array([float(r[key]) for r in rows])
                                   for key in ("predicted_change", "sampled_change", "low95", "high95"))
            x = np.arange(len(counts))
            ax.plot(x, fit, color=INK, lw=1.25, marker=".", label="Prediction")
            ax.vlines(x, low, high, color=ORANGE, lw=1.05)
            for v in (low, high):
                ax.plot(x, v, linestyle="none", marker="_", ms=5, color=ORANGE)
            ax.plot(x, obs, marker="o", ms=3.8, mfc="white", mec=ORANGE, mew=1.1,
                    linestyle="none", label=f"{meta['backend'].upper()} sample")
            label_panel(ax, "bc"[k], "5% budget, " + ("outer shell" if k == 0 else "whole sphere"))
            ax.set_ylabel("MSE change (%)")
            ax.margins(x=.095, y=.17)
            ax.set_xticks(x, [f"{n:,}" for n in counts] if k else [])
            if k:
                ax.set_xlabel("Source particles, $N$")
            else:
                ax.legend(loc="lower left", ncol=2, columnspacing=.9, handlelength=1.25,
                          handletextpad=.3, borderaxespad=.1)
        caption = (
            f"Plummer force recovery with a single softening length, G=M=a=1. "
            f"The inner and outer shells each contain {100*tail:g}% of the smooth mass. "
            "Panel a shows the largest fractional excess of mean squared vector acceleration "
            "error (MSE) over each shell’s own grid minimum. Minimax minimizes this excess. "
            "The budget limits the expected whole-sphere increase to 5%. Panels b and c compare "
            "that budget with the whole-sphere optimum. Lines are finite-N predictions. "
            f"Points are ratios of ensemble means from {meta['realizations']} independent "
            f"{meta['backend'].upper()} source clouds per N and {meta['probes_per_shell']} probes "
            "per shell per cloud. Bars show pointwise 95% paired bootstrap intervals. "
            "These static fields do not establish dynamical equilibrium.")
        return _export(fig, output / "resolution", sources, "Plummer force resolution", caption)


def plot_cuda(directory, output):
    meta, (raw, errors), sources = _load(directory, "benchmark.json", ["timings.csv", "accuracy.csv"])
    ns = np.array(sorted(meta["counts"]))
    with publication_style():
        fig = _canvas(85)
        left, right = fig.subplots(1, 2)
        fig.subplots_adjust(left=.088, bottom=.18, right=.975, top=.80, wspace=.32)
        for ax in (left, right):
            _tidy(ax)
            ax.set_yscale("log")
            ax.set_xscale("log", base=2)
            ax.set_xticks(ns, [f"{n:,}" for n in ns], rotation=25, ha="right")
            ax.set_xlabel("Source and target count, $N$")
            ax.margins(x=.06, y=.10)
        for mode, label, color, marker, line in [
            ("float32", "FP32", BLUE, "o", "-"),
            ("kahan", "FP32 with Kahan summation", ORANGE, "s", "--"),
            ("mixed", "FP32 with FP64 sums", TEAL, "^", "-."),
            ("float64", "FP64", INK, "D", ":"),
        ]:
            times = np.array([[float(r["kernel_ms"]) for r in raw
                               if int(r["n"]) == n and r["mode"] == mode] for n in ns])
            p25, median, p75 = np.quantile(ns[:, None]**2 / times / 1e6, [.25, .5, .75], axis=1)
            relative = [next(float(r["relative_l2"]) for r in errors
                             if r["mode"] == mode and int(r["n"]) == n) for n in ns]
            style = dict(color=color, marker=marker, ls=line, lw=1.35, ms=4.3, mfc="white", mew=1.)
            left.errorbar(ns, median, yerr=[median - p25, p75 - median], capsize=2, **style)
            right.plot(ns, relative, label=label, **style)
        label_panel(left, "a", "Throughput with data on the GPU")
        label_panel(right, "b", "Agreement with the CPU reference")
        left.set_ylabel("Billion ordered interactions per second")
        right.set_ylabel("Relative $L_2$ acceleration error")
        fig.legend(*right.get_legend_handles_labels(), ncol=4, loc="upper center",
                   bbox_to_anchor=(.5, .985), columnspacing=1.6, handletextpad=.5)
        caption = (
            f"{meta['gpu']}, direct Plummer sums at softening {meta['eps']}, G=M=a=1. "
            "Panel a counts N² ordered interactions including the zero diagonal. "
            f"Markers and bars show median and interquartile range across {meta['repeats']} "
            "resident CUDA event measurements. Compilation, validation, transfers and integration "
            "are excluded. Panel b compares all acceleration components with a blocked NumPy FP64 "
            "reference for one shared seeded realization per N. Lower is better. These are "
            "roundoff comparisons on discrete fields, separate from continuum sampling error.")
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
