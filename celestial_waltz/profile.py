"""Render a particle projection and a local risk curve for the README."""

import argparse
import json
from pathlib import Path

import numpy as np

from .softening import moments
from .study import digest, fixture, save_csv
from .study_figures import _load


def radial_loss(radius, eps, n, order):
    mu, second = moments(radius, eps, order)
    bias = mu + radius / (1 + radius**2)**1.5
    return bias**2 + (second - mu**2) / n


def profile(directory, output):
    """Evaluate both fixed policies at the largest saved count, in radial slices."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from .plotting import (BLUE, INK, ORANGE, count_scale, export_figure, figure_size,
                           label_panel, publication_style, style_axes)

    config, (policies,), inputs = _load(directory, "study.json", ["policies.csv"])
    n = max(config["counts"])
    if "seed" not in config:
        raise ValueError("the particle projection needs a sampled study")
    eps = {r["policy"]: float(r["eps"]) for r in policies
           if int(r["n"]) == n and float(r["tail"]) == config["principal_tail"]}
    radius = np.linspace(0, 4, 801)
    losses = [radial_loss(radius, eps[key], n, config["nodes"]) for key in ("global", "budget5")]
    change = 100 * (losses[1] / losses[0] - 1)
    sources, _ = fixture(config["seed"], n, 0, config["probes_per_shell"])
    output.mkdir(parents=True, exist_ok=True)
    data = output / "radial.csv"
    save_csv(data, [dict(radius=r, global_mse=a, budget5_mse=b)
                    for r, a, b in zip(radius, *losses)])

    # Use fixed, equal-area cells in the projected plane. The risk curve uses
    # spherical radii, not bins of this particular two-dimensional projection.
    counts, _, _ = np.histogram2d(*sources[:, :2].T, bins=128, range=[(-4, 4)] * 2)
    boundaries = np.array([config["principal_tail"], 1 - config["principal_tail"]])
    shell_radii = 1 / np.sqrt(boundaries**(-2/3) - 1)
    caption = (f"Plummer projection and local force error for N = {n:,}. "
               f"Panel a shows input cloud 0, seed {config['seed']}, with {int(counts.sum()):,} "
               "particles inside the square. Color encodes counts in cells of side a/16 on "
               "a square-root scale. Panel b shows the fractional change in ensemble mean "
               "squared acceleration error at 3D radius r when replacing the global optimum "
               f"(ε/a = {eps['global']:.5f}) with the 5% budget setting (ε/a = {eps['budget5']:.5f}). "
               "Negative values mean lower error. Vertical dotted lines mark the two mass-shell "
               "boundaries. These are predictions for independent probes, not fits to the projection.")
    with publication_style():
        fig = Figure(figsize=figure_size(height_mm=88))
        FigureCanvasAgg(fig)
        cloud = fig.add_axes([.075, .20, .345, .717])
        style_axes(cloud, grid=False)
        cloud.tick_params(pad=5.5)
        shade = cloud.imshow(counts.T, origin="lower", extent=(-4, 4, -4, 4), interpolation="nearest",
                             **count_scale(counts.max()))
        cloud.set(xticks=range(-4, 5, 2), yticks=range(-4, 5, 2), xlabel="$x/a$", ylabel="$y/a$")
        label_panel(cloud, "a", "Projected Plummer sphere")
        bar = fig.colorbar(shade, cax=fig.add_axes([.438, .20, .013, .717]))
        bar.set_ticks(np.linspace(0, np.sqrt(shade.norm.vmax), 6)**2 if shade.norm.vmax > 144
                      else np.arange(int(np.sqrt(shade.norm.vmax)) + 1)**2)
        bar.set_label("Particles per cell")
        ax = fig.add_axes([.616, .20, .36, .717])
        style_axes(ax)
        label_panel(ax, "b", "Local effect of stronger softening")
        for boundary in shell_radii:
            ax.axvline(boundary, ls=":", color=INK, lw=.9)
        ax.axhline(0, color=INK, lw=.7)
        for higher, color in ((True, ORANGE), (False, BLUE)):
            mask = (change >= 0) == higher
            ax.fill_between(radius, 0, change, where=mask, interpolate=True, color=color, alpha=.16)
        ax.plot(radius, change, color=INK)
        ax.set(xlabel="Three-dimensional radius, $r/a$", ylabel="Change in local MSE (%)",
               xlim=(0, 4), ylim=(min(-17, change.min() * 1.12), max(12, change.max() * 1.12)))
        export_figure(fig, output / "profile", caption=caption, data_sources=[*inputs, data],
                      metadata=dict(title="Plummer force error by radius",
                                    renderer_sha256=digest(Path(__file__))))
    details = dict(n=n, seed=config["seed"], cloud=0, baseline=eps["global"],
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
