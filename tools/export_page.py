"""Copies one finished run into docs/, the folder GitHub Pages serves, and draws the pictures in shots/.

    python tools/export_page.py runs/tiny

Needs a run that tools/prove.py has measured (runs/<name>/measure.json).
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import shutil
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tinydreamer.sprites import atlas, dataset  # noqa: E402

BG = (14, 13, 22)


def denoise_strip(frames: np.ndarray, count: int = 16) -> Image.Image:
    """One row per recorded moment, `count` monsters per row, 32x32 each, no gaps: the page cuts it up."""
    f = frames[:, :count]  # moments, monsters, 32, 32, 3
    rows = [np.concatenate(list(moment), axis=1) for moment in f]
    return Image.fromarray(np.concatenate(rows, axis=0))


def canvas(title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (1280, 800), BG)
    d = ImageDraw.Draw(img)
    d.text((40, 24), title, fill=(235, 235, 245))
    d.text((40, 44), subtitle, fill=(160, 160, 180))
    return img, d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    args = p.parse_args()
    run = pathlib.Path(args.run)
    docs, shots = ROOT / "docs", ROOT / "shots"
    docs.mkdir(exist_ok=True)
    shots.mkdir(exist_ok=True)
    info = json.loads((run / "run.json").read_text())
    measure = json.loads((run / "measure.json").read_text())
    frames = np.load(run / "denoise.npz")["frames"]
    samples = np.load(run / "samples.npy")
    training = dataset(64, first_seed=0)

    Image.fromarray(atlas(training)).save(docs / "training.png")
    Image.fromarray(atlas(samples)).save(docs / "samples.png")
    denoise_strip(frames).save(docs / "denoise.png")
    shutil.copy(run / "loss.csv", docs / "loss.csv")
    (docs / "run.json").write_text(json.dumps({**info, "measure": measure, "denoise_moments": int(len(frames))}, indent=2))

    # Pictures of the real outputs at 1280x800.
    img, d = canvas("TinyDreamer: 64 monsters the trained model drew from noise",
                    f"{info['mode']} run, {info['steps']:,} training steps on {info['device']}, {info['parameters']:,} parameters")
    img.paste(Image.fromarray(atlas(samples, columns=16, scale=2, gap=2)).resize((1180, 296), Image.NEAREST), (50, 90))
    img.paste(Image.fromarray(atlas(training[:32], columns=16, scale=2, gap=2)).resize((1180, 150), Image.NEAREST), (50, 470))
    d.text((50, 450), "for comparison: training monsters made by code", fill=(160, 160, 180))
    img.save(shots / "1-samples.png")

    img, d = canvas("One drawing, from pure noise to a monster", f"{len(frames)} recorded moments of the {info['diffusion_steps']} denoising steps; 8 of the 64 monsters")
    pick = np.linspace(0, len(frames) - 1, 10).round().astype(int)
    for col, k in enumerate(pick):
        for row in range(8):
            tile = Image.fromarray(frames[k, row]).resize((96, 96), Image.NEAREST)
            img.paste(tile, (60 + col * 118, 90 + row * 86 if False else 90 + row * 85))
    img = img.crop((0, 0, 1280, 800))
    img.save(shots / "2-denoise.png")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps, losses = zip(*[(int(r["step"]), float(r["loss"])) for r in csv.DictReader(open(run / "loss.csv"))])
    fig, (ax, tab) = plt.subplots(1, 2, figsize=(12.8, 8.0), dpi=100, gridspec_kw={"width_ratios": [1.1, 1]})
    fig.patch.set_facecolor("#0e0d16")
    ax.set_facecolor("#0e0d16")
    ax.plot(steps, losses, color="#9ad1ff")
    ax.set_yscale("log")
    ax.set_xlabel("training step", color="w")
    ax.set_ylabel("loss (mean squared error of the predicted noise)", color="w")
    ax.tick_params(colors="w")
    ax.set_title(f"Training loss, {info['mode']} run on {info['device']}", color="w")
    tab.axis("off")
    rows = measure["rows"]
    cell = [[name, f"{r['symmetry']:.3f}", f"{r['clean_background']:.3f}", f"{r['median_colours']:g}", str(r["near_copies"])] for name, r in rows.items()]
    t = tab.table(cellText=cell, colLabels=["batch of 64", "symmetry", "clean edge", "colours", "copies"], loc="center", cellLoc="left")
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 2.2)
    for c in t.get_celld().values():
        c.set_facecolor("#1b1a28")
        c.set_edgecolor("#33324a")
        c.get_text().set_color("w")
    tab.set_title("Measured by tools/prove.py", color="w")
    fig.tight_layout()
    fig.savefig(shots / "3-loss-and-measures.png", facecolor=fig.get_facecolor())
    print(f"wrote docs/ and shots/ from {run}")


if __name__ == "__main__":
    main()
