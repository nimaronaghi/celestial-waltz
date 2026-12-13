"""Draw a fixed-scale encounter movie from checked, full-step simulation output."""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import shutil
import subprocess

import imageio_ffmpeg
import matplotlib
import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont
import scipy
from scipy.ndimage import gaussian_filter

from .study import digest

WIDTH, HEIGHT = 1920, 1080
FIELD = 1320
SCALE = 78
FPS = 24
BG, CARD, TEXT, MUTED = "#050b16", "#0c1726", "#f6f9ff", "#a2b7cf"
CYAN, GOLD, GRID = "#6cdfff", "#ffb666", "#2b4058"


@lru_cache(maxsize=24)
def font(size, bold=False):
    name = "STIXGeneralBol.ttf" if bold else "STIXGeneral.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def load_run(folder):
    with (folder / "run.json").open(encoding="utf-8") as handle:
        info = json.load(handle)
    for name in ("positions.npy", "diagnostics.csv"):
        if info["data_sha256"][name] != digest(folder / name):
            raise ValueError(f"measurement checksum mismatch for {name}")
    positions = np.load(folder / "positions.npy", mmap_mode="r", allow_pickle=False)
    with (folder / "diagnostics.csv").open(encoding="utf-8", newline="") as handle:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
    if (positions.shape != (len(rows), 2 * info["count_per_cloud"], 3)
            or len(rows) != info["intervals"] + 1 or len(rows) < 2):
        raise ValueError("inconsistent frame dimensions")
    for i, row in enumerate(rows):
        if row["frame"] != i or row["time"] != i / info["samples_per_unit"]:
            raise ValueError("inconsistent sample time")
        centers = np.array([a.mean(axis=0) for a in np.split(positions[i], 2)])
        saved = np.array([[row[g + "_" + k] for k in "xyz"] for g in "ab"])
        if (not np.allclose(saved, centers, rtol=1e-11, atol=1e-12) or
                not np.isclose(np.linalg.norm(centers[0] - centers[1]), row["separation"],
                               rtol=1e-11, atol=1e-12)):
            raise ValueError(f"centroid mismatch in frame {i}")
    if info["closest_sample"] != int(np.argmin([r["separation"] for r in rows])):
        raise ValueError("closest sample disagrees with measurements")
    return info, rows, positions


def project(x, y):
    return FIELD / 2 + SCALE * x, HEIGHT / 2 - SCALE * y


def intensity(group):
    """Bilinear point deposition and three fixed-width display kernels."""
    x, y = project(group[:, 0], group[:, 1])
    mask = (x >= 0) & (y >= 0) & (x < FIELD - 1) & (y < HEIGHT - 1)
    x, y = x[mask], y[mask]
    i, j = x.astype(int), y.astype(int)
    raw = np.zeros((HEIGHT, FIELD), dtype=np.float32)
    for dx in (0, 1):
        for dy in (0, 1):
            np.add.at(raw, (j + dy, i + dx), (1 - abs(x - i - dx)) * (1 - abs(y - j - dy)))
    small = raw.reshape(HEIGHT // 6, 6, FIELD // 6, 6).mean(axis=(1, 3))
    halo = gaussian_filter(small, 0.9) * 4 + gaussian_filter(small, 4) * 7
    glow = np.asarray(Image.fromarray(halo).resize((FIELD, HEIGHT), Image.Resampling.BILINEAR))
    return 4.9 * gaussian_filter(raw, 0.88) + glow


def projection(frame):
    a, b = map(intensity, np.split(frame, 2))
    img = np.empty((HEIGHT, FIELD, 3), dtype=np.uint8)
    for i, (base, cool, warm) in enumerate(((5, .22, 1.35), (11, .92, .51), (22, 1.55, .14))):
        img[:, :, i] = 255 - (255 - base) * np.exp(-cool * a - warm * b)
    return Image.fromarray(img)


def _trace(draw, rows, index):
    left, right, top, bottom = FIELD + 109, WIDTH - 68, 556, 732
    ceiling = 2 * max(1, int(np.ceil(max(r["separation"] for r in rows) / 2)))
    points = [(left + (right - left) * i / (len(rows) - 1),
               bottom - (bottom - top) * row["separation"] / ceiling)
              for i, row in enumerate(rows)]
    draw.rectangle((left, top, right, bottom), outline=MUTED, width=2)
    draw.text((FIELD + 30, (top + bottom) / 2), "d/a", font=font(24), fill=TEXT, anchor="mm")
    duration = rows[-1]["time"]
    for j in range(5):
        y = bottom - j * (bottom - top) / 4
        x = left + (right - left) * j / 4
        if 0 < j < 4:
            draw.line((left, y, right, y), fill=GRID, width=2)
        for dx, tick in ((left, 8), (right, -8)):
            draw.line((dx, y, dx + tick, y), fill=MUTED, width=2)
        for dy, tick in ((top, 8), (bottom, -8)):
            draw.line((x, dy, x, dy + tick), fill=MUTED, width=2)
        draw.text((left - 15, y), f"{j * ceiling / 4:g}", font=font(26), fill=TEXT, anchor="rm")
        draw.text((x, bottom + 12), f"{j * duration / 4:.3g}", font=font(26), fill=TEXT, anchor="mt")
    draw.line(points, fill="#617489", width=4, joint="curve")
    x, y = points[index]
    draw.line((x, top, x, bottom), fill="#6a839b", width=2)
    if index:
        draw.line(points[:index + 1], fill=CYAN, width=5, joint="curve")
    draw.ellipse((x - 9, y - 9, x + 9, y + 9), fill=TEXT, outline=CYAN, width=3)
    draw.text(((left + right) / 2, bottom + 51), "Time (code units)",
              font=font(27), fill=TEXT, anchor="mt")


def draw_frame(info, rows, frame, index):
    """Left is a fixed x-y projection. Right uses 3D, uncropped measurements."""
    canvas = Image.new("RGB", (WIDTH, HEIGHT), CARD)
    canvas.paste(projection(frame))
    draw = ImageDraw.Draw(canvas)
    row = rows[index]
    for g, color in (("a", CYAN), ("b", GOLD)):
        x, y = project(row[g + "_x"], row[g + "_y"])
        if 16 <= x < FIELD - 16 and 16 <= y < HEIGHT - 16:
            mark = draw.ellipse if g == "a" else draw.rectangle
            mark((x - 14, y - 14, x + 14, y + 14), outline=BG, width=5)
            mark((x - 12, y - 12, x + 12, y + 12), outline=color, width=3)
    # The scale bar spans two Plummer radii in image coordinates.
    for x in (55, 55 + 2 * SCALE):
        draw.line((x, 1009, x, 1025), fill=TEXT, width=3)
    draw.line((55, 1017, 55 + 2 * SCALE, 1017), fill=TEXT, width=3)
    draw.text((55 + SCALE, 973), "2 a", font=font(26, True), fill=TEXT, anchor="ma",
              stroke_width=2, stroke_fill=BG)
    draw.text((54, 44), "x-y projection", font=font(31), fill=TEXT, stroke_width=2, stroke_fill=BG)
    draw.text((FIELD - 50, 44), f"t = {row['time']:.2f}", font=font(37, True), fill=TEXT,
              anchor="ra", stroke_width=2, stroke_fill=BG)
    left = FIELD + 54

    def label(y, value, size, color=TEXT, bold=False):
        draw.text((left, y), value, font=font(size, bold), fill=color)

    label(51, "CELESTIAL WALTZ", 25, CYAN, True)
    label(103, "Close passage", 57, TEXT, True)
    label(181, "Two Plummer spheres", 34, MUTED)
    for dx, name, color in ((0, "Group A", CYAN), (249, "Group B", GOLD)):
        mark = draw.ellipse if not dx else draw.rectangle
        mark((left + dx, 262, left + dx + 18, 280), outline=color, width=4)
        draw.text((left + dx + 33, 254), name, font=font(26), fill=TEXT)
    label(302, "Markers show each group’s center of mass.", 25, MUTED)
    for y in (368, 843):
        draw.line((left, y, WIDTH - 54, y), fill=GRID, width=2)
    label(408, "3D centroid separation, d", 30, MUTED)
    label(452, f"{row['separation']:.2f} a", 54, TEXT, True)
    _trace(draw, rows, index)
    label(878, f"{len(frame):,} particles    /    {info['backend'].upper()} FP64", 29, TEXT, True)
    label(932, f"Leapfrog     Δt = {info['dt']:.5f}", 30, MUTED)
    label(981, f"Relative energy error    {row['relative_energy_error']:.1e}", 28, MUTED)
    return canvas


def film(folder, output):
    """Encode an H.264 movie, a reduced GIF preview and three full-size stills."""
    if output.exists() and any(output.iterdir()):
        raise ValueError("choose an empty destination to keep media and measurements together")
    info, rows, positions = load_run(folder)
    output.mkdir(parents=True, exist_ok=True)
    video = output / "encounter.mp4"
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-",
           "-an", "-c:v", "libx264", "-threads", "4", "-preset", "medium", "-crf", "22",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    stills = {"start": 0, "closest": info["closest_sample"], "end": len(rows) - 1}
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        with writer.stdin:
            for i, state in enumerate(positions):
                picture = draw_frame(info, rows, state, i)
                writer.stdin.write(picture.tobytes())
                for name, step in stills.items():
                    if i == step:
                        picture.save(output / (name + ".png"))
                if i % 48 == 0:
                    print(f"Rendered {i+1}/{len(rows)}", flush=True)
    if writer.returncode:
        raise RuntimeError(f"video encoder exited with {writer.returncode}")
    # Retain every third frame and give the final state a short pause.
    filters = (r"select=not(mod(n\,3)),setpts=N/(8*TB),scale=768:-2:flags=lanczos,split[a][b];"
               r"[a]palettegen=max_colors=112[p];[b][p]paletteuse=dither=none")
    subprocess.run([ffmpeg, "-v", "error", "-i", str(video), "-filter_complex", filters,
                    "-fps_mode", "vfr", "-loop", "0", "-final_delay", "80",
                    str(output / "preview.gif")], check=True)
    for name in ("run.json", "diagnostics.csv"):
        shutil.copyfile(folder / name, output / name)
    report = dict(epochs=len(rows), fps=FPS, stills=stills, projection="xy", pixels_per_a=SCALE,
                  field_pixels=[FIELD, HEIGHT], matplotlib=matplotlib.__version__,
                  pillow=PIL.__version__, scipy=scipy.__version__, numpy=np.__version__,
                  ffmpeg=imageio_ffmpeg.get_ffmpeg_version(), renderer_sha256=digest(Path(__file__)),
                  sha256={p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()})
    (output / "film.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/encounter"))
    parser.add_argument("--output", type=Path, default=Path("results/film"))
    args = parser.parse_args(argv)
    film(args.input, args.output)


if __name__ == "__main__":
    main()
