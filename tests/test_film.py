"""Check the publication against the raw measurements and the actual video."""

import csv
import hashlib
from importlib.util import find_spec
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "examples" / "encounter"
MEDIA = all(find_spec(p) for p in ("numpy", "PIL", "imageio_ffmpeg", "matplotlib", "scipy"))


class TestSavedEncounter(unittest.TestCase):
    def test_wide_and_annotated_views_match_at_every_epoch(self):
        wide = ROOT / "examples" / "cluster-passage" / "separation.csv"
        with wide.open(encoding="utf-8", newline="") as f:
            distance = list(csv.DictReader(f))
        with (PUBLISHED / "diagnostics.csv").open(encoding="utf-8", newline="") as f:
            annotated = list(csv.DictReader(f))
        self.assertEqual(len(distance), 289)
        for left, right in zip(distance, annotated, strict=True):
            self.assertEqual(int(left["frame"]), int(right["frame"]))
            self.assertEqual(float(left["time"]), float(right["time"]))
            self.assertEqual(float(left["centroid_distance"]), float(right["separation"]))

    def test_manifests_match_sources_and_publication(self):
        report = json.loads((PUBLISHED / "film.json").read_text(encoding="utf-8"))
        run = json.loads((PUBLISHED / "run.json").read_text(encoding="utf-8"))
        package = ROOT / "celestial_waltz"
        self.assertEqual(set(run["source_sha256"]),
                         {"encounter.py", "fields.py", "gravity.cu", "study.py", "nbody.py"})
        for name, sha in run["source_sha256"].items():
            path = (ROOT if name == "nbody.py" else package) / name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), sha, name)
        self.assertEqual(hashlib.sha256((package / "film.py").read_bytes()).hexdigest(),
                         report["renderer_sha256"])
        self.assertEqual(set(report["sha256"]), {"start.png", "closest.png", "end.png",
                                                 "encounter.mp4", "preview.gif",
                                                 "run.json", "diagnostics.csv"})
        for name, sha in report["sha256"].items():
            self.assertEqual(hashlib.sha256((PUBLISHED / name).read_bytes()).hexdigest(), sha, name)
        self.assertEqual(run["data_sha256"]["diagnostics.csv"], report["sha256"]["diagnostics.csv"])

    def test_frames_timesteps_and_published_metrics(self):
        report = json.loads((PUBLISHED / "film.json").read_text(encoding="utf-8"))
        run = json.loads((PUBLISHED / "run.json").read_text(encoding="utf-8"))
        with (PUBLISHED / "diagnostics.csv").open(encoding="utf-8", newline="") as f:
            rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
        self.assertEqual(report["epochs"], len(rows))
        self.assertEqual(report["fps"], 24)
        self.assertEqual(report["stills"], {"start": 0, "closest": 138, "end": 288})
        self.assertTrue(run["refined"])
        self.assertEqual(run["intervals"] + 1, len(rows))
        self.assertEqual(run["count_per_cloud"], 8192)
        self.assertEqual(run["dt"], 1 / 48)
        self.assertEqual(run["dt"] * run["substeps"], 1 / run["samples_per_unit"])
        self.assertEqual(len(rows), 289)
        self.assertEqual(rows[0]["energy"], rows[0]["fine_energy"])
        self.assertEqual(rows[0]["rms_position_difference"], 0)
        for j, row in enumerate(rows):
            self.assertTrue(all(map(math.isfinite, row.values())), j)
            self.assertEqual(row["frame"], j)
            self.assertEqual(row["time"], j / 12)
            self.assertEqual(row["separation_difference"],
                             abs(row["separation"] - row["fine_separation"]))
            self.assertGreaterEqual(row["rms_position_difference"], 0)
            for prefix in ("", "fine_"):
                a, b = [[row[prefix + g + "_" + k] for k in "xyz"] for g in "ab"]
                self.assertAlmostEqual(math.dist(a, b), row[prefix + "separation"], places=12)
                self.assertLess(math.hypot(*[(x + y) / 2 for x, y in zip(a, b)]), 3e-14)
                e = row[prefix + "kinetic"] + row[prefix + "potential"]
                self.assertEqual(e, row[prefix + "energy"])
                e0 = rows[0][prefix + "energy"]
                error = abs(e - e0) / abs(e0)
                self.assertAlmostEqual(error, row[prefix + "relative_energy_error"], places=15)
                for key in ("momentum_drift", "angular_drift", "center_drift"):
                    self.assertTrue(0 <= row[prefix + key] < 3e-14, (j, prefix + key))
        for prefix in ("", "fine_"):
            j = min(range(len(rows)), key=lambda i: rows[i][prefix + "separation"])
            self.assertEqual(j, run["closest_sample"])
            self.assertEqual(j, report["stills"]["closest"])
        peak = max(r["relative_energy_error"] for r in rows)
        fine = max(r["fine_relative_energy_error"] for r in rows)
        self.assertAlmostEqual(peak / fine, 4, delta=.01)
        self.assertLess(max(r["separation_difference"] for r in rows), 1.52e-4)
        self.assertLess(max(r["rms_position_difference"] for r in rows), 9.07e-4)


@unittest.skipUnless(MEDIA, "install the film extra to verify the encoder and pixels")
class TestFilm(unittest.TestCase):
    def test_particle_snapshots_match_published_images(self):
        import numpy as np
        from PIL import Image
        from celestial_waltz import film

        for frame, name in [(0, "start"), (138, "closest"), (288, "end")]:
            with np.load(PUBLISHED / "checks" / f"frame-{frame:03d}.npz") as state:
                image = np.asarray(film.projection(state["positions"]), dtype=np.int16)
            # Omit the text labels and the scale bar. Centroid markers account
            # for a small residual because they are added after projection.
            with Image.open(PUBLISHED / (name + ".png")) as saved:
                actual = np.asarray(saved)[100:950, :film.FIELD]
                self.assertLess(abs(image[100:950] - actual).mean(), .25, name)

    def test_refuse_edited_measurements(self):
        from celestial_waltz import encounter, film

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            encounter.run(folder, backend="cpu", count=4, seed=8, intervals=2, substeps=2)
            info, rows, frames = film.load_run(folder)
            self.assertEqual(len(rows), 3)
            self.assertEqual(film.draw_frame(info, rows, frames[0], 0).size, (1920, 1080))
            del frames
            (folder / "diagnostics.csv").write_text("invalid", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                film.load_run(folder)

    def assert_frame_alignment(self, frames, index, name):
        from PIL import Image
        import numpy as np

        height, width, _ = frames[index].shape
        with Image.open(PUBLISHED / (name + ".png")) as still:
            self.assertEqual(still.size, (1920, 1080))
            reference = np.asarray(still.resize((width, height)), dtype=np.int16)
        self.assertLess(abs(reference - frames[index]).mean(), 4, name)
        # A static sidebar can hide a one-frame offset. Compare only the particle
        # field and require a clear advantage over the best adjacent frame.
        field = width * 1320 // 1920
        errors = {j: abs(reference[:, :field] - frame[:, :field]).mean()
                  for j, frame in frames.items() if abs(index - j) <= 1}
        nearest = min(value for j, value in errors.items() if j != index)
        self.assertLess(errors[index], .7 * nearest, (name, errors))

    def test_decode_all_frames_and_compare_stills(self):
        from PIL import Image
        import imageio_ffmpeg
        import numpy as np

        keyframes = {0: "start", 138: "closest", 288: "end"}
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-nostats",
                   "-xerror", "-i", str(PUBLISHED / "encounter.mp4"), "-fps_mode", "passthrough",
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        video = {}
        frame_size = 1920 * 1080 * 3
        with tempfile.TemporaryFile() as log:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log) as decoder:
                for i in range(289):
                    raw = decoder.stdout.read(frame_size)
                    self.assertEqual(len(raw), frame_size, i)
                    if any(abs(i - j) <= 1 for j in keyframes):
                        video[i] = np.frombuffer(raw, dtype=np.uint8).reshape(1080, 1920, 3)
                self.assertEqual(decoder.stdout.read(1), b"")
            log.seek(0)
            metadata = log.read().decode("utf-8", errors="replace")
        self.assertEqual(decoder.returncode, 0, metadata)
        self.assertRegex(metadata, r"Video: h264\b.*\b1920x1080\b.*\b24 fps\b")
        for frame, name in keyframes.items():
            self.assert_frame_alignment(video, frame, name)
        with Image.open(PUBLISHED / "preview.gif") as preview:
            self.assertEqual(preview.n_frames, 97)
            self.assertEqual(preview.size, (768, 432))
            for frame, name in keyframes.items():
                index = frame // 3
                nearby = {}
                for j in range(max(0, index - 1), min(preview.n_frames, index + 2)):
                    preview.seek(j)
                    nearby[j] = np.asarray(preview.convert("RGB"))
                self.assert_frame_alignment(nearby, index, name)
