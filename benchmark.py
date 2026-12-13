"""Compatibility entry point for a source checkout. Use celestial_waltz.benchmark."""

from celestial_waltz.benchmark import (
    benchmark, main, make_particles, plot_benchmark, plot_results,
    relative_rms_force_error, run_benchmark, write_results,
)


if __name__ == "__main__":
    raise SystemExit(main())
