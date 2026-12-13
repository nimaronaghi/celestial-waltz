"""Plot absolute and fractional Plummer errors on the same radial grid."""

import argparse
import json
from pathlib import Path

import numpy as np

from .softening import moments
from .study import digest, save_csv
from .study_figures import _load


def radial_loss(radius, eps, n, order):
    mu, second = moments(radius, eps, order)
    bias = mu + radius / (1 + radius**2)**1.5
    return bias**2 + (second - mu**2) / n


def profile(directory, output):
    """Evaluate both fixed policies at the largest saved count, in radial slices."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from .plotting import (BLUE, INK, ORANGE, export_figure, figure_size,
                           label_panel, publication_style, style_axes)

    config, (policies,), inputs = _load(directory, "study.json", ["policies.csv"])
    n = max(config["counts"])
    eps = {r["policy"]: float(r["eps"]) for r in policies
           if int(r["n"]) == n and float(r["tail"]) == config["principal_tail"]}
    radius = np.linspace(0, 4, 801)
    losses = [radial_loss(radius, eps[key], n, config["nodes"]) for key in ("global", "budget5")]
    change = 100 * (losses[1] / losses[0] - 1)
    output.mkdir(parents=True, exist_ok=True)
    data = output / "radial.csv"
    save_csv(data, [dict(radius=r, global_mse=a, budget5_mse=b)
                    for r, a, b in zip(radius, *losses)])

    tail = config["principal_tail"]
    shell_radii = 1 / np.sqrt(np.array([tail, 1 - tail])**(-2/3) - 1)
    beyond = 1 - radius[-1]**3 / (1 + radius[-1]**2)**1.5
    headline = next(r for r in policies if int(r["n"]) == n and r["policy"] == "budget5"
                    and float(r["tail"]) == tail)
    caption = (f"Expected squared vector acceleration error in a Plummer sphere, N = {n:,}. "
               f"Global and 5% budget softenings are {eps['global']:.5f}a and {eps['budget5']:.5f}a. "
               "Panel a uses a logarithmic error scale and staggered symbols on a common radial "
               "grid. Panel b shows the local ratio of budget to global MSE minus one in percent. "
               "The central change is a variance reduction where the mean force vanishes. "
               "Dotted lines denote mass-shell boundaries. The display ends at 4a, leaving "
               f"{100*beyond:.2f}% of the sphere's mass outside the plot. The study includes "
               "this tail. Integrating absolute losses over the full mass distribution gives "
               f"a {100*float(headline['global_excess']):.2f}% increase for the budget policy.")
    with publication_style():
        fig = Figure(figsize=figure_size(height_mm=86))
        FigureCanvasAgg(fig)
        absolute, relative = fig.subplots(1, 2)
        fig.subplots_adjust(left=.088, bottom=.253, right=.97, top=.888, wspace=.31)
        for ax in (absolute, relative):
            style_axes(ax)
            for boundary in shell_radii:
                ax.axvline(boundary, ls=":", color=INK, lw=.85)
            ax.set(xlabel="Three-dimensional radius, $r/a$", xlim=(0, 4))
        label_panel(absolute, "a", "Local mean squared error")
        absolute.set_yscale("log")
        absolute.set_ylabel(r"Acceleration MSE $/\, (GM/a^2)^2$")
        absolute.plot(radius, losses[0], marker="o", mfc="white", ms=4, markevery=(20, 80),
                      color=BLUE, label="Global optimum")
        absolute.plot(radius, losses[1], marker="s", mfc="white", ms=4, markevery=(60, 80),
                      color=ORANGE, ls="--", label="5% budget")
        label_panel(relative, "b", "Budget relative to global optimum")
        relative.axhline(0, color=INK, lw=.8)
        relative.plot(radius, change, color=BLUE)
        relative.set(ylabel="Change in local MSE (%)",
                     ylim=(min(-17, change.min() * 1.12), max(12, change.max() * 1.12)))
        from matplotlib.lines import Line2D
        handles, labels = absolute.get_legend_handles_labels()
        fig.legend([*handles, Line2D([], [], ls=":", color=INK, lw=.85)],
                   [*labels, "Mass-shell boundaries"], ncol=3, loc="lower center",
                   bbox_to_anchor=(.5, .02))
        export_figure(fig, output / "profile", caption=caption, data_sources=[*inputs, data],
                      metadata=dict(title="Plummer force error by radius",
                                    renderer_sha256=digest(Path(__file__))))
    details = dict(n=n, baseline=eps["global"],
                   alternative=eps["budget5"], order=config["nodes"],
                   caption=caption,
                   sha256={p.name: digest(p) for p in [*inputs, data, Path(__file__)]})
    (output / "profile.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("examples/softening"))
    parser.add_argument("--output", type=Path, default=Path("results/profile"))
    args = parser.parse_args(argv)
    profile(args.study, args.output)


if __name__ == "__main__":
    main()
