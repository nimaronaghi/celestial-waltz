"""Guard replay input identity and compare CUDA workspaces with fresh calls."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    np = None
else:
    from celestial_waltz import encounter, trajectory_precision as replay
    from celestial_waltz.fields import CudaField, PRECISIONS, TILE
    from celestial_waltz.replay_field import ReplayField


@unittest.skipIf(np is None, "NumPy is optional")
class TestReplayInputs(unittest.TestCase):
    def test_snapshot_takes_priority_and_corruption_cannot_trigger_fallback(self):
        x, v, m = encounter.initial_state(5, 29)
        packed = np.column_stack((x, v, m)).astype("<f8").tobytes()
        info = dict(count_per_cloud=5, seeds=[29, 30], initial_sha256=hashlib.sha256(packed).hexdigest())
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            initial, origin = replay.load_initial(folder, info)
            self.assertEqual(origin, "seed")
            np.testing.assert_array_equal(initial[0], x)
            archive = folder / "checks" / "frame-000.npz"
            archive.parent.mkdir()
            with patch.object(encounter, "initial_state", side_effect=AssertionError("sampled again")):
                np.savez(archive, positions=x, velocities=v, masses=m)
                archived, origin = replay.load_initial(folder, info)
                self.assertEqual(origin, "checks/frame-000.npz")
                for a, b in zip(archived, initial, strict=True):
                    np.testing.assert_array_equal(a, b)
                # The packed bytes alone cannot distinguish a column from a vector.
                np.savez(archive, positions=x, velocities=v, masses=m[:, None])
                with self.assertRaisesRegex(ValueError, "shape"):
                    replay.load_initial(folder, info)
                np.savez(archive, positions=x, velocities=-v, masses=m)
                with self.assertRaisesRegex(ValueError, "recorded state"):
                    replay.load_initial(folder, info)
                np.savez(archive, positions=x, velocities=v, masses=m.astype(np.float32))
                with self.assertRaisesRegex(ValueError, "FP64"):
                    replay.load_initial(folder, info)

    def test_static_guards_apply_before_allocating_device_memory(self):
        for m, eps, mode in [([], .1, "float64"), ([[1]], .1, "kahan"), ([0], .1, "mixed"),
                             ([np.inf], .1, "float64"), ([1], 1e-30, "mixed"),
                             ([1], 1e-12, "kahan"), ([1], .1, "float16")]:
            with self.subTest(m=m, eps=eps, mode=mode), self.assertRaises(ValueError):
                ReplayField(m, eps, mode)


@unittest.skipIf(np is None, "NumPy is optional")
class TestCudaReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cupy as cp
        except (ImportError, OSError) as error:
            raise unittest.SkipTest(f"CuPy unavailable: {error}") from error
        try:
            if not cp.cuda.runtime.getDeviceCount():
                raise unittest.SkipTest("no CUDA device")
        except cp.cuda.runtime.CUDARuntimeError as error:
            raise unittest.SkipTest(f"CUDA runtime unavailable: {error}") from error

    def test_reuse_buffers_and_match_independent_allocations_bitwise(self):
        rng = np.random.default_rng(74)
        n = 2 * TILE + 3
        m = rng.uniform(0.01, 0.02, size=n)
        x = rng.normal(size=(n, 3))
        y = np.asfortranarray(rng.normal(size=(n, 3)))
        y[0] = y[-1]
        for mode in PRECISIONS:
            with self.subTest(mode=mode):
                field = ReplayField(m, .08, mode)
                pointers = [a.data.ptr for a in field.args[:4]]
                for pos in (x, y, x[::-1]):
                    old = CudaField(np.column_stack((pos, m))[None], pos[None], [.08], mode)
                    expected = old.evaluate()[0, 0]
                    actual = field.evaluate(pos)
                    self.assertEqual(actual.dtype, expected.dtype)
                    self.assertEqual(actual.tobytes(), expected.tobytes())
                    self.assertEqual([a.data.ptr for a in field.args[:4]], pointers)
                    np.testing.assert_array_equal(field.sources.get(), old.args[0][0].get())
                    np.testing.assert_array_equal(field.probes.get(), old.args[1][0].get())

    def test_dynamic_guard_after_cast(self):
        field = ReplayField([1., 2.], .05, "mixed")
        for x in (np.ones((3, 3)), np.ones((2, 4)), np.full((2, 3), np.nan),
                  np.full((2, 3), 1e60), np.full((2, 3), -1e13)):
            with self.assertRaises(ValueError):
                field.evaluate(x)

    def test_replay_matches_old_full_trajectory_in_all_modes(self):
        initial = encounter.initial_state(TILE // 2 + 1, 93)
        info = dict(dt=1 / 24, substeps=2, samples_per_unit=12, intervals=4, eps=.08)
        for mode in PRECISIONS:
            def force(x, m):
                sources = np.column_stack((x, m))[None]
                return CudaField(sources, x[None], [.08], mode).evaluate()[0, 0]

            states = replay.integrate(initial, force, 1 / 24, 2, 4)
            reference = [x.copy() for x in states]
            rows = list(replay.trace(initial, info, reference, mode))
            self.assertEqual([r["max_distance"] for r in rows], [0.] * 5, mode)

    def test_snapshot_replay_manifest(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            source, output = Path(tmp) / "sim", Path(tmp) / "replay"
            encounter.run(source, backend="cuda", count=5, seed=91, intervals=2, substeps=2)
            x, v, m = encounter.initial_state(5, 91)
            archive = source / "checks" / "frame-000.npz"
            archive.parent.mkdir()
            np.savez(archive, positions=x, velocities=v, masses=m)
            replay.run(source, output)
            meta = json.loads((output / "trajectory-precision.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["initial_source"], "checks/frame-000.npz")
            self.assertEqual(meta["snapshot_sha256"], hashlib.sha256(archive.read_bytes()).hexdigest())
            module = Path(replay.__file__).with_name("replay_field.py")
            self.assertEqual(meta["source_sha256"][module.name], hashlib.sha256(module.read_bytes()).hexdigest())
