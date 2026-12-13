"""Check the two projected particle plates against a small independent archive."""

from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from celestial_waltz.figure_checks import check_layout

HAS_PLOT = all(find_spec(name) for name in ("numpy", "matplotlib"))


def fixture(root, *, extended=True, corrupt=None):
    """Sparse frame IDs make accidental CSV row indexing fail."""
    import numpy as np
    from celestial_waltz.study import digest, save_csv

    checks = root / "checks"
    checks.mkdir()
    movie, later = [], []
    frames = [(0, 5), (138, 1), (288, 3)]
    if extended:
        frames.extend([(924, 8), (1464, 0), (1800, 2)])
    for i, offset in frames:
        group = np.zeros((4, 3))
        if offset:
            group[:, 0] = [-2, -1, 1, 2]
        group += [offset, 0, .5]
        # At frame 1464 the groups overlap in projection but differ by 1 in z.
        np.savez(checks / f"frame-{i:03d}.npz", positions=np.vstack((group, -group)),
                 masses=np.full(8, .25))
        row = dict(frame=i, time=i / 12, separation=float(np.hypot(2 * offset, 1)))
        if i <= 288:
            row.update(a_x=offset, a_y=0, a_z=.5, b_x=-offset, b_y=0, b_z=-.5)
            movie.append(row)
        else:
            # A stable trim selects the first point of each tied innermost pair.
            inner = offset - 1 if offset else 0
            row.update(inner_separation=float(np.hypot(2 * inner, 1)), fine_separation=99.)
            later.append(row)
        if corrupt and i == corrupt[0]:
            row[corrupt[1]] += 1
    diagnostics = root / "diagnostics.csv"
    save_csv(diagnostics, movie)
    if later:
        save_csv(checks / "passage.csv", later)
    info = dict(samples_per_unit=12, dt=1/48, closest_sample=138, intervals=288,
                count_per_cloud=4, data_sha256={diagnostics.name: digest(diagnostics)})
    run = root / "run.json"
    run.write_text(json.dumps(info), encoding="utf-8")
    follow = dict(input_sha256=digest(run), saved_frames=[i for i, _ in frames],
                  steps=[1/48, 1/96, 1/192], samples_per_unit=12,
                  sha256={p.name: digest(p) for p in checks.iterdir()})
    (checks / "passage.json").write_text(json.dumps(follow), encoding="utf-8")


@unittest.skipUnless(HAS_PLOT, "install the plot and study extras")
class TestPlate(unittest.TestCase):
    def test_shared_count_scale_and_checked_frames(self):
        import numpy as np
        from celestial_waltz.cli import main

        with tempfile.TemporaryDirectory() as tmp, patch("celestial_waltz.plate.export_figure") as save:
            fixture(Path(tmp))
            self.assertEqual(main(["plate", "--input", tmp, "--output", tmp]), 0)
            self.assertEqual([call.args[1].name for call in save.call_args_list], ["snapshots", "return"])
            for call in save.call_args_list:
                self.assertEqual(check_layout(call.args[0]), [])
                meta = call.kwargs["metadata"]
                self.assertEqual(meta["maximum_count"], 9)
                for ax in call.args[0].axes[:3]:
                    self.assertEqual(ax.images[0].get_clim(), (0, 9))
                paths = call.kwargs["data_sources"]
                self.assertEqual(sum(path.suffix == ".npz" for path in paths), 6)
                self.assertIn(Path(tmp) / "checks" / "passage.csv", paths)
            first, last = [call.kwargs["metadata"] for call in save.call_args_list]
            self.assertEqual(first["frames"], [0, 138, 288])
            self.assertEqual(last["frames"], [924, 1464, 1800])
            self.assertEqual(last["times"], [77, 122, 150])
            self.assertEqual(last["visible_particles"], [6, 8, 8])
            self.assertEqual(last["separation_a"][1], 1)
            self.assertNotIn("inner_views", first)
            self.assertEqual(last["inner_count"], 1)
            self.assertEqual(last["nested_panels"], ["b", "e"])
            self.assertIn("line of sight", save.call_args.kwargs["caption"])
            axes = save.call_args.args[0].axes
            for i, (inner_x, radius) in enumerate([(7, 9), (0, 1), (1, 2)]):
                view = last["inner_views"][i]
                np.testing.assert_allclose(view["centers_a"], [[inner_x, 0, .5], [-inner_x, 0, -.5]])
                self.assertAlmostEqual(view["separation_a"], np.hypot(2 * inner_x, 1))
                self.assertEqual(view["projected_separation_a"], 2 * inner_x)
                self.assertEqual(view["extent_a"], [-radius, radius])
                detail = axes[i + 3]
                points = [line.get_xydata()[0] for line in detail.lines]
                np.testing.assert_allclose(points, [[inner_x, 0], [-inner_x, 0]])
                # A zoom must preserve the original counts and normalization.
                crop = slice(72 - 8 * radius, 72 + 8 * radius)
                full = axes[i].images[0]
                self.assertIs(full.norm, detail.images[0].norm)
                np.testing.assert_array_equal(detail.images[0].get_array(), full.get_array()[crop, crop])

    def test_close_markers_stay_at_their_positions_and_outside_centers_are_hidden(self):
        import numpy as np
        from matplotlib.figure import Figure
        from celestial_waltz.plate import _inner_window, _markers

        ax = Figure().subplots()
        centers = np.array([[.2, -.1, .3], [.201, -.1, -.3]])
        nested, visible = _markers(ax, centers, 1)
        self.assertTrue(nested)
        self.assertEqual(visible, [True, True])
        self.assertGreater(ax.lines[0].get_markersize(), ax.lines[1].get_markersize())
        np.testing.assert_allclose([line.get_xydata()[0] for line in ax.lines], centers[:, :2])
        centers[0, 0] = 10
        self.assertEqual(_inner_window(centers), 9)
        ax.clear()
        self.assertEqual(_markers(ax, centers, 9), (False, [False, True]))
        self.assertFalse(len(ax.lines[0].get_xydata()))
        np.testing.assert_allclose(ax.lines[1].get_xydata()[0], centers[1, :2])

    def test_movie_only(self):
        from celestial_waltz.plate import plate

        with tempfile.TemporaryDirectory() as tmp, patch("celestial_waltz.plate.export_figure") as save:
            fixture(Path(tmp), extended=False)
            plate(Path(tmp), Path(tmp))
            save.assert_called_once()
            self.assertEqual(save.call_args.args[1].name, "snapshots")
            self.assertEqual(save.call_args.kwargs["metadata"]["maximum_count"], 4)

    def test_reject_inconsistent_measurements_before_either_export(self):
        from celestial_waltz.plate import plate

        for frame, field in [(138, "b_x"), (924, "time"), (1464, "separation"),
                             (1800, "inner_separation")]:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                fixture(Path(tmp), corrupt=(frame, field))
                with patch("celestial_waltz.plate.export_figure") as save, self.assertRaises(ValueError):
                    plate(Path(tmp), Path(tmp))
                save.assert_not_called()

    def test_reject_modified_late_snapshot(self):
        from celestial_waltz.plate import plate

        with tempfile.TemporaryDirectory() as tmp:
            fixture(Path(tmp))
            (Path(tmp) / "checks" / "frame-924.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                plate(Path(tmp), Path(tmp))
