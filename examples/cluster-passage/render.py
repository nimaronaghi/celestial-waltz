"""Draw the fixed-view sky projection from positions.npy. No time interpolation."""

import argparse
from functools import lru_cache
from pathlib import Path
import subprocess

import imageio_ffmpeg
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

WIDTH, HEIGHT, SCALE = 1920, 896, 116
ANGLE = np.deg2rad(34)
BACKGROUND = (4, 9, 19)
INK = "#d8e4f2"


@lru_cache(maxsize=8)
def font(size, style=""):
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / f"DejaVuSans{style}.ttf"
    return ImageFont.truetype(str(path), size)


def light(group):
    """Deposit equal weights at subpixel positions, then soften the display only."""
    x, y = group[:, :2].T
    u = WIDTH / 2 + SCALE * (np.cos(ANGLE) * x + np.sin(ANGLE) * y)
    v = HEIGHT / 2 + SCALE * (np.sin(ANGLE) * x - np.cos(ANGLE) * y)
    visible = (u >= 0) & (v >= 0) & (u < WIDTH - 1) & (v < HEIGHT - 1)
    u, v = u[visible], v[visible]
    i, j = u.astype(int), v.astype(int)
    weights = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    for dx in (0, 1):
        for dy in (0, 1):
            np.add.at(weights, (j + dy, i + dx), (1 - abs(u - i - dx)) * (1 - abs(v - j - dy)))

    small = weights.reshape(HEIGHT // 4, 4, WIDTH // 4, 4).mean(axis=(1, 3))
    halo = (3 * gaussian_filter(small, 0.9) + 6 * gaussian_filter(small, 4)
            + 8 * gaussian_filter(small, 12))
    glow = Image.fromarray(halo).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
    return 5.4 * gaussian_filter(weights, 0.82) + np.asarray(glow)


def render(frame, index, labels=True):
    cool, warm = map(light, np.split(frame, 2))
    rgb = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for channel, (c, w) in enumerate(((0.305, 1.35), (0.75, 0.58), (1.58, 0.23))):
        rgb[:, :, channel] = 255 - (255 - BACKGROUND[channel]) * np.exp(-c * cool - w * warm)
    image = Image.fromarray(rgb)
    if not labels:
        return image
    draw = ImageDraw.Draw(image)
    y = HEIGHT - 58
    style = dict(fill=INK, anchor="ls", stroke_width=2, stroke_fill=BACKGROUND)
    draw.text((55, y), "t", font=font(38, "-Oblique"), **style)
    draw.text((80, y), f"= {index / 12:.2f}", font=font(34), **style)
    left, right = WIDTH - 56 - 2 * SCALE, WIDTH - 56
    draw.line((left, y, right, y), fill=BACKGROUND, width=7)
    draw.line((left, y, right, y), fill=INK, width=3)
    for x in (left, right):
        draw.line((x, y - 8, x, y + 8), fill=INK, width=3)
    draw.text(((left + right) / 2, y - 18), "2 a", font=font(30), anchor="ms",
              fill=INK, stroke_width=2, stroke_fill=BACKGROUND)
    return image


def sequence(frames, distances):
    """Show the same field at the start, nearest recorded passage and end."""
    width, height, gap = 900, 420, 8
    plate = Image.new("RGB", (3 * width + 2 * gap, height + 92), "#0c1523")
    draw = ImageDraw.Draw(plate)
    for column, index in enumerate([0, int(np.argmin(distances)), len(frames) - 1]):
        left = column * (width + gap)
        view = render(frames[index], index, labels=False)
        plate.paste(view.resize((width, height), Image.Resampling.LANCZOS), (left, 0))
        draw.text((left + 38, height + 46), f"t = {index / 12:.2f}",
                  font=font(38), anchor="lm", fill=INK)
        draw.text((left + width - 38, height + 46), f"d = {distances[index]:.2f} a",
                  font=font(38), anchor="rm", fill=INK)
    return plate


def export(frames, output):
    distances = [np.linalg.norm(a.mean(axis=0) - b.mean(axis=0))
                 for a, b in (np.split(frame, 2) for frame in frames)]
    stills = {0: "start", int(np.argmin(distances)): "closest", len(frames) - 1: "end"}
    sequence(frames, distances).save(output / "sequence.png")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format",
               "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", "24", "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "slow",
               "-threads", "6", "-movflags", "+faststart", str(output / "passage.mp4")]
    preview = []
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for i, frame in enumerate(frames):
            picture = render(frame, i)
            if i in stills:
                picture.save(output / (stills[i] + ".png"))
            if i % 2 == 0:
                preview.append(picture.resize((960, 448), Image.Resampling.LANCZOS))
            encoder.stdin.write(picture.tobytes())
            if i % 48 == 0:
                print(f"Rendered frame {i} of {len(frames) - 1}", flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("MP4 encoding failed")
    # Use the even frames, including the closest sample. Pause before restarting.
    durations = [round(i * 1000 / 12) - round((i - 1) * 1000 / 12)
                 for i in range(1, len(preview))]
    preview[0].save(output / "preview.webp", save_all=True, append_images=preview[1:],
                    duration=durations + [900], loop=0, quality=74, method=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = np.load(args.input / "positions.npy", mmap_mode="r", allow_pickle=False)
    if (data.ndim != 3 or data.shape[::2] != (289, 3) or data.shape[1] % 2
            or data.shape[1] < 4 or not np.isfinite(data).all()):
        parser.error("expected 289 frames of two equal groups of 3D positions")
    args.output.mkdir(parents=True, exist_ok=True)
    export(data, args.output)
