"""Compatibility entry point for the original PyTorch simulation."""

from celestial_waltz.gpu_sim import (
    BHNode, _bh_force, _build_tree, generate_spiral_galaxy, main, run, step_bh, step_direct,
)


if __name__ == "__main__":
    main()
