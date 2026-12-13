"""Check the publication against the raw measurements and the actual video."""

import csv
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "examples" / "encounter"
MEDIA = all(find_spec(p) for p in ("numpy", "PIL", "imageio_ffmpeg", "matplotlib", "scipy"))


class TestSavedEncounter(unittest.TestCase):
    def test_frames_timesteps_and_published_metrics(self):
        report = json.loads((PUBLISHED / "film.json").read_text(encoding="utf-8"))
        run = json.loads((PUBLISHED / "run.json").read_text(encoding="utf-8"))
        for name, sha in report["sha256"].items():
            self.assertEqual(hashlib.sha256((PUBLISHED / name).read_bytes()).hexdigest(), sha)
        self.assertEqual(run["data_sha256"]["diagnostics.csv"], report["sha256"]["diagnostics.csv"])
        with (PUBLISHED / "diagnostics.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(report["epochs"], len(rows))
        self.assertEqual(report["stills"], {"start": 0, "closest": 138, "end": 288})
        self.assertEqual(run["count_per_cloud"], 8192)
        self.assertEqual(run["dt"], 1 / 48)
        self.assertEqual(len(rows), 289)
        for j, row in enumerate(rows):
            self.assertEqual(float(row["time"]), j / 12)
            for prefix in ("", "fine_"):
                d2 = sum((float(row[prefix + "a_" + k]) - float(row[prefix + "b_" + k]))**2
                         for k in "xyz")
                self.assertAlmostEqual(d2**0.5, float(row[prefix + "separation"]), places=12)
                e = float(row[prefix + "kinetic"]) + float(row[prefix + "potential"])
                error = abs(e / float(rows[0]["energy"]) - 1)
                self.assertAlmostEqual(error, float(row[prefix + "relative_energy_error"]), places=13)
        for prefix in ("", "fine_"):
            j = min(range(len(rows)), key=lambda i: float(rows[i][prefix + "separation"]))
            self.assertEqual(j, run["closest_sample"])
        peak = max(float(r["relative_energy_error"]) for r in rows)
        fine = max(float(r["fine_relative_energy_error"]) for r in rows)
        self.assertAlmostEqual(peak / fine, 4, delta=.01)
        self.assertLess(max(float(r["separation_difference"]) for r in rows), 1.52e-4)


@unittest.skipUnless(MEDIA, "install the film extra to verify the encoder and pixels")
class TestFilm(unittest.TestCase):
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

    def test_decode_all_frames_and_compare_stills(self):
        from PIL import Image
        import imageio_ffmpeg
        import numpy as np

        frames = imageio_ffmpeg.read_frames(str(PUBLISHED / "encounter.mp4"))
        meta = next(frames)
        self.assertEqual(meta["size"], (1920, 1080))
        self.assertEqual(meta["fps"], 24)
        self.assertEqual(meta["codec"], "h264")
        keyframes = {0: "start", 138: "closest", 288: "end"}
        total = 0
        for i, raw in enumerate(frames):
            total += 1
            if i in keyframes:
                video = np.frombuffer(raw, dtype=np.uint8).reshape(1080, 1920, 3)
                with Image.open(PUBLISHED / (keyframes[i] + ".png")) as still:
                    difference = abs(np.asarray(still, dtype=float) - video)
                    self.assertLess(difference.mean(), 5)
        self.assertEqual(total, 289)
        with Image.open(PUBLISHED / "preview.gif") as preview:
            self.assertEqual(preview.n_frames, 97)
            self.assertEqual(preview.size, (768, 432))
            for frame, name in keyframes.items():
                preview.seek(frame // 3)
                with Image.open(PUBLISHED / (name + ".png")) as still:
                    reference = np.asarray(still.resize(preview.size), dtype=float)
                self.assertLess(abs(reference - np.asarray(preview.convert("RGB"))).mean(), 6)
