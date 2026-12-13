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


def _export(fig, stem, sources, title, caption, *, source_base=None):
    metadata = {"title": title, "renderer_sha256": digest(Path(__file__))}
    return export_figure(fig, stem, caption=caption, data_sources=sources, source_base=source_base,
                         metadata=metadata)


def _study_runs(directory):
    """Only combine independent samples of the same numerical experiment."""
    tables = ["policies.csv", "comparison.csv"]
    meta, (policies, comparison), sources = _load(directory, "study.json", tables)
    runs = [(meta, comparison)]
    replica = directory / "replication"
    if replica.exists():
        other, (other_policies, measurements), extra = _load(replica, "study.json", tables)
        if other["seed"] == meta["seed"]:
            raise ValueError("replication requires a different seed")
        for key in ("counts", "nodes", "steps_per_octave", "tails", "principal_tail", "quick",
                    "realizations", "probes_per_shell", "bootstraps", "backend", "precision",
                    "ordered_interactions", "source_sha256"):
            if other[key] != meta[key]:
                raise ValueError(f"replication configuration mismatch for {key}")
        if policies != other_policies:
            raise ValueError("replication must use identical softening policies")
        runs.append((other, measurements))
        sources.extend(extra)
    return policies, runs, sources


def _budget_values(comparison, region, counts):
    """Keep the estimates and paired interval endpoints in the same units and order."""
    rows = [r for r in comparison if r["region"] == region and r["policy"] == "budget5"]
    if [int(row["n"]) for row in rows] != counts:
        raise ValueError(f"unmatched particle counts in {region} comparisons")
    fields = ("predicted_change", "sampled_change", "low95", "high95")
    return 100 * np.array([[float(row[key]) for row in rows] for key in fields])


def plot_study(directory, output):
    from matplotlib.ticker import MaxNLocator

    policies, runs, sources = _study_runs(directory)
    meta = runs[0][0]
    counts, tail = meta["counts"], meta["principal_tail"]
    replicated = len(runs) == 2
    symbols = [(ORANGE, "o", "First run" if replicated else f"{meta['backend'].upper()} sample"),
               (TEAL, "^", "Replication")]
    samples = (f"Circles show the first run (seed {meta['seed']}) and triangles the replication "
               f"(seed {runs[1][0]['seed']}). " if replicated else
               f"Circles show the sample (seed {meta['seed']}). ")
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

        interval_notes = []
        x = np.arange(len(counts))
        offsets = .18 * (np.arange(len(runs) + 1) - len(runs) / 2)
        for k, region in enumerate(("outer", "global")):
            ax = fig.add_subplot(spec[k, 1])
            style_axes(ax)
            for j, (_, comparison) in enumerate(runs):
                estimate, obs, low, high = _budget_values(comparison, region, counts)
                if j == 0:
                    fit = estimate
                    ax.plot(x + offsets[0], fit, color=INK, marker="D", ms=3.1, ls="none",
                            label="Prediction")
                elif not np.array_equal(fit, estimate):
                    raise ValueError("replication predictions disagree")
                color, marker, label = symbols[j]
                positions = x + offsets[j + 1]
                ax.vlines(positions, low, high, color=color, lw=1.0)
                for v in (low, high):
                    ax.plot(positions, v, ls="none", marker="_", ms=4.5, color=color)
                ax.plot(positions, obs, marker=marker, ms=4, mfc="white", mec=color, mew=1.,
                        ls="none", label=label)
                for n, value, lower, upper in zip(counts, fit, low, high):
                    if not lower <= value <= upper:
                        gap = max(lower - value, value - upper)
                        amount = "less than 0.01" if gap < .01 else f"about {gap:.2f}"
                        side = "below" if value < lower else "above"
                        name = "whole-sphere" if k else "outer-shell"
                        which = ("replication " if j else "first-run ") if replicated else ""
                        interval_notes.append(
                            f"At N = {n:,} the {name} prediction lies {amount} "
                            f"percentage points {side} the {which}interval. ")
                if j == 1 and region == "global":
                    interval_notes.append(
                        f"At N = {counts[-1]:,} the replicated whole-sphere estimate is "
                        f"{obs[-1]:+.2f}% against a prediction of {fit[-1]:+.2f}%. ")
            label_panel(ax, "bc"[k], "5% budget, " + ("outer shell" if k == 0 else "whole sphere"))
            ax.set_ylabel("MSE change (%)")
            ax.set_xlim(-.38, len(counts) - .62)
            ax.margins(y=.14)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.set_xticks(x, [f"{n:,}" for n in counts] if k else [])
            if k:
                ax.set_xlabel("Source particles, $N$")
                ax.legend(loc="upper center", ncol=1 + len(runs), bbox_to_anchor=(.5, -.43),
                          columnspacing=1.2, handlelength=1.1, handletextpad=.45)
        caption = (
            f"Plummer force recovery with a single softening length, G=M=a=1. "
            f"The inner and outer shells each contain {100*tail:g}% of the smooth mass. "
            "Panel a shows the largest fractional excess of mean squared vector acceleration "
            "error (MSE) over each shell’s own grid minimum. Minimax minimizes this excess. "
            "The budget limits the expected whole-sphere increase to 5%. A finite sample can "
            "exceed it. Panels b and c compare that budget with the whole-sphere optimum. "
            "Diamonds show predictions at the "
            f"softening selected separately on the grid for each N. {samples}"
            f"Each {meta['backend'].upper()} run measures percentage changes in ensemble means "
            f"from {meta['realizations']} independent source clouds per N and "
            f"{meta['probes_per_shell']} probes per shell per cloud. "
            "Predictions and samples are offset within each N category. "
            "Bars show pointwise 95% paired bootstrap intervals. Their endpoints are estimates "
            f"from {meta['bootstraps']:,} resamples and can vary with the draw. {''.join(interval_notes)}"
            "These static fields do not establish dynamical equilibrium.")
        return _export(fig, output / "resolution", sources, "Plummer force resolution", caption,
                       source_base=directory)


def _timing_split(ratios, modes):
    """Locate a sustained gap in normalized resident times in acquisition order."""
    split = int(np.argmax(np.diff(ratios))) + 1
    early, late = ratios[:split], ratios[split:]
    # Require non-overlapping ranges and repeated observations of every mode on both sides.
    if (round(max(early), 2) >= round(min(late), 2) or
            any(part.count(mode) < 2 for part in (modes[:split], modes[split:]) for mode in set(modes))):
        return None
    return split


def plot_cuda(directory, output):
    from matplotlib.lines import Line2D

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
        largest = [r for r in raw if int(r["n"]) == ns[-1] and r["kernel_ms"]]
        sequence = [r["mode"] for r in largest]
        first, ratios = {}, []
        for row in largest:
            time = float(row["kernel_ms"])
            ratios.append(time / first.setdefault(row["mode"], time))
        ratios = np.asarray(ratios)
        split = _timing_split(ratios, sequence)
        connected = len(ns) if split is None else len(ns) - 1
        summary = (f"Markers and bars give the median and interquartile range of throughput "
                   f"over {meta['repeats']} resident CUDA event measurements per mode. ")
        if split is not None:
            labels = [f"{n:,}" for n in ns[:-1]] + ["Early", "Late"]
            speed.set_xticks(range(len(labels)), labels)
            speed.set_xlabel(f"Number of particles, $N$ (early and late at {ns[-1]:,})")
            repeat.axvline(split - .5, color=INK, lw=.75, ls="--")
            repeat.text(.045, .9, "Early", transform=repeat.transAxes, ha="left", va="center")
            repeat.text(.955, .1, "Late", transform=repeat.transAxes, ha="right", va="center")
            summary = (f"For smaller counts, markers and bars show median throughput and the "
                       f"interquartile range over {meta['repeats']} resident runs per mode. "
                       if connected else "")
            summary += (
                f"At N = {ns[-1]:,}, open and filled markers give separate medians for the early "
                f"(indices 0–{split-1}) and late (indices {split}–{len(sequence)-1}) measurements "
                "in panel c. The largest increase between adjacent normalized times separates two "
                f"observed ranges, {min(ratios[:split]):.2f}–{max(ratios[:split]):.2f} and "
                f"{min(ratios[split:]):.2f}–{max(ratios[split:]):.2f}. "
                "The change within a single particle count limits conclusions about scaling. ")
        repeat.set_xlabel("Resident measurement index")
        repeat.set_xticks(range(0, len(sequence), max(1, (len(sequence) + 7) // 8)))
        repeat.margins(x=.035)
        base = None
        handles = []
        for mode, label, color, marker, line in [
            ("float32", "FP32", BLUE, "o", "-"),
            ("kahan", "FP32 with Kahan summation", ORANGE, "s", "--"),
            ("mixed", "FP32 with FP64 sums", TEAL, "^", "-."),
            ("float64", "FP64", INK, "D", ":"),
        ]:
            times = np.array([[float(r["kernel_ms"]) for r in raw
                               if int(r["n"]) == n and r["mode"] == mode] for n in ns])
            throughput = ns[:, None]**2 / times / 1e6
            relative = np.array([next(float(r["relative_l2"]) for r in errors
                                      if r["mode"] == mode and int(r["n"]) == n) for n in ns])
            style = dict(color=color, marker=marker, mfc="white")
            handles.append(Line2D([], [], label=label, ls=line, **style))
            # Keep paired points legible at shared counts, without changing y values.
            centers = np.arange(len(ns))
            if connected:
                positions = centers[:connected] + (-.085 if mode in ("float32", "mixed") else .085)
                p25, median, p75 = np.quantile(throughput[:connected], [.25, .5, .75], axis=1)
                speed.errorbar(positions, median, yerr=[median - p25, p75 - median], capsize=2,
                               ls=line, **style)
            bias = {"kahan": -.10, "mixed": .10}.get(mode, 0.)
            # Put all connecting lines behind the open symbols of both close series.
            error.plot(centers + bias, relative, color=color, ls=line, zorder=1.8)
            error.plot(centers + bias, relative, ls="none", **style)
            order = np.flatnonzero(np.array(sequence) == mode)
            if split is None:
                repeat.plot(order, ratios[order], ms=3.35, ls="none", **style)
            else:
                # Split by the actual measurement index. Mode order rotates between repeats.
                for j, mask in enumerate((order < split, order >= split)):
                    symbols = dict(style, mfc=color if j else "white")
                    speed.plot(connected + j, np.median(throughput[-1, mask]), ms=4.6,
                               ls="none", **symbols)
                    repeat.plot(order[mask], ratios[order[mask]], ms=3.35, ls="none", **symbols)
            if mode == "float32":
                base = relative
            elif mode in ("kahan", "mixed"):
                y = np.divide(base, relative, out=np.full_like(base, np.nan), where=relative > 0)
                gain.vlines(centers + bias, 0, y, colors=color, linewidth=.9)
                gain.plot(centers + bias, y, ls="none", **style)
        gain.set_ylim(bottom=0)
        label_panel(speed, "a", "Resident kernel throughput")
        label_panel(error, "b", "Agreement with the CPU reference")
        label_panel(repeat, "c", f"Timing variation at $N = {ns[-1]:,}$".replace(",", r"{,}"))
        label_panel(gain, "d", "Effect of changing the accumulator")
        speed.set_ylabel(r"Throughput ($10^9$ pairs s$^{-1}$)")
        error.set_ylabel("Relative $L_2$ acceleration error")
        repeat.set_ylabel("Kernel time / first kernel time")
        gain.set_ylabel("FP32 error / alternative error")
        fig.legend(handles=handles, ncol=4, loc="lower center",
                   bbox_to_anchor=(.5, .015), columnspacing=1.8, handletextpad=.5)
        caption = (
            f"{meta['gpu']}, direct Plummer sums at softening {meta['eps']}, G=M=a=1. "
            f"Panel a counts N² ordered interactions including the zero diagonal. {summary}"
            "Compilation, validation, transfers and integration "
            "are excluded. Panel b compares all acceleration components with a blocked NumPy FP64 "
            "reference for one shared seeded realization per N. Panel c divides each mode's kernel "
            "times on the largest fixture by its first timed repeat. Indices give the order of "
            "resident GPU measurements from zero. "
            "Panel d resolves the two nearly coincident curves in b by dividing the ordinary "
            "FP32 error by each alternative's error. Higher ratios in d indicate closer agreement "
            "with the same reference. Markers in a, b and d are offset within each particle "
            "count for legibility. These are discrete force comparisons.")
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
