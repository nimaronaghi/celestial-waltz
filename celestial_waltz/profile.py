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
    from matplotlib.ticker import PercentFormatter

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

    bg, fg, dim = "#081729", "#f3f7fc", "#b6c8df"
    blue, orange = "#6CDEEB", "#ffb45e"
    fig = Figure(figsize=(12, 4.25), facecolor=bg)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, .36, 1], facecolor=bg, aspect="equal")
    ax.set_xlim(-4, 4)
    ax.set_ylim(-4, 4)
    ax.axis("off")
    x, y = sources[:, :2].T
    ax.scatter(x, y, s=.72, color="#87d9ff", alpha=.31, linewidths=0, rasterized=True)
    ax.plot([-3.5, -2.5], [-3.48, -3.48], color=fg, lw=1.5)
    ax.text(-3, -3.32, "$a$", ha="center", color=fg, size=11)
    fig.text(.388, .883, f"PLUMMER SPHERE     /     {n:,} PARTICLES", color=blue,
             size=10, weight="bold")
    fig.text(.388, .777, "Where does stronger softening help?", color=fg, size=21, weight="bold")
    fig.text(.388, .689, "Change in expected squared force error at each radius", color=dim, size=12)
    ax = fig.add_axes([.447, .16, .51, .464], facecolor=bg)
    ax.set_xlim(0, 4)
    ax.set_ylim(min(-20, change.min() * 1.12), max(12, change.max() * 1.12))
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.tick_params(colors=dim, labelsize=10, length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#2a3b52", lw=.65)
    ax.axhline(0, color=dim, lw=.85)
    for positive, color in ((True, orange), (False, blue)):
        mask = (change >= 0) == positive
        ax.fill_between(radius, 0, change, where=mask, interpolate=True, color=color, alpha=.12)
        ax.plot(radius, np.where(mask, change, np.nan), color=color, lw=2.3, solid_capstyle="round")
    ax.set_xlabel("Radius in Plummer scale lengths", color=dim, size=11, labelpad=7)
    ax.text(3.96, 2, "Higher error", ha="right", color=orange, size=11)
    ax.text(3.96, -4.8, "Lower error", ha="right", color=blue, size=11)
    fig.savefig(output / "profile.png", dpi=180, facecolor=bg)
    details = dict(n=n, seed=config["seed"], cloud=0, baseline=eps["global"],
                   alternative=eps["budget5"], order=config["nodes"],
                   caption="Left, x-y projection cropped to ±4 scale lengths. Right, "
                           "ensemble prediction at 3D radius r for a 5% whole-sphere MSE "
                           "budget, relative to the global grid optimum.",
                   sha256={p.name: digest(p) for p in [*inputs, data, Path(__file__)]})
    (output / "profile.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("examples/softening"))
    parser.add_argument("--output", type=Path, default=Path("results/profile"))
    args = parser.parse_args()
    profile(args.study, args.output)


if __name__ == "__main__":
    main()
