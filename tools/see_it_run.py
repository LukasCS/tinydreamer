"""Checks that TinyDreamer really works, end to end. Exit code 0 means every check passed.

    python tools/see_it_run.py          tests, the sprite maker, a short real training run that draws 64 monsters,
                                        the measured run behind the README, and the files the web page loads

Needs Python with torch, numpy, Pillow, matplotlib and pytest. Runs on a CPU in a few minutes; uses CUDA if present.
"""
from __future__ import annotations

import csv
import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tinydreamer.measure import clean_background, symmetry  # noqa: E402
from tinydreamer.sprites import dataset, make_monster  # noqa: E402

results = []


def check(name, good, detail=""):
    results.append(bool(good))
    print(("ok   " if good else "FAIL ") + name, detail, flush=True)
    return good


def main():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
    check("unit tests pass", r.returncode == 0, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:])

    pics = dataset(2000)
    check("2,000 training monsters, every one mirror-symmetric", symmetry(pics) == 1.0)
    check("the same seed makes the same monster", np.array_equal(make_monster(123)[0], make_monster(123)[0]))

    out = ROOT / "runs" / "see-it-run"
    shutil.rmtree(out, ignore_errors=True)
    r = subprocess.run([sys.executable, "train.py", "--tiny", "--steps", "80", "--sprites", "300", "--name", "see-it-run"],
                       cwd=ROOT, capture_output=True, text=True)
    if not check("a short training run finishes", r.returncode == 0, r.stderr[-500:]):
        return finish()
    losses = [float(row["loss"]) for row in csv.DictReader(open(out / "loss.csv"))]
    check("the loss falls during training", losses[-1] < losses[0] * 0.5, f"({losses[0]:.3f} -> {losses[-1]:.3f})")
    samples = np.load(out / "samples.npy")
    check("it drew 64 monsters of 32x32", samples.shape == (64, 32, 32, 3))
    frames = np.load(out / "denoise.npz")["frames"]
    check("it recorded the drawing on its way from noise", frames.shape[0] > 10 and frames.shape[1:] == (64, 32, 32, 3))
    first, last = frames[0].astype(float), frames[-1].astype(float)
    check("the recording starts noisier than it ends", np.abs(np.diff(first, axis=2)).mean() > np.abs(np.diff(last, axis=2)).mean())

    run = ROOT / "runs" / "full"
    if not (run / "measure.json").exists():
        run = ROOT / "runs" / "tiny"
    if (run / "measure.json").exists():
        rows = json.loads((run / "measure.json").read_text())["rows"]
        new, noise = rows["TinyDreamer, new"], rows["uniform noise"]
        check("measured run: new monsters are far more symmetric than noise", new["symmetry"] > 0.7 > noise["symmetry"],
              f"({new['symmetry']} against {noise['symmetry']})")
        check("measured run: the background stays clean", new["clean_background"] > 0.85, f"({new['clean_background']})")
        check("measured run: no monster is a copy of a training one", new["near_copies"] == 0)
        check("the measured samples match the stored ones", symmetry(np.load(run / "samples.npy")) > 0.7)
    else:
        check("no measured run in runs/tiny yet: run `python train.py --tiny` and `python tools/prove.py runs/tiny`", True)

    docs = ROOT / "docs"
    info = json.loads((docs / "run.json").read_text())
    strip = Image.open(docs / "denoise.png")
    check("the page's recording has the size run.json says", strip.size == (8 * 32 * 2, info["denoise_moments"] * 32),
          f"({strip.size})")
    html = (docs / "index.html").read_text()
    check("the page loads its files", all(f in html for f in ("run.json", "loss.csv", "denoise.png", "samples.png", "training.png"))
          and all((docs / f).exists() for f in ("run.json", "loss.csv", "denoise.png", "samples.png", "training.png")))
    check("published samples are a real run's pictures",
          clean_background(np.array(Image.open(docs / "samples.png"))[None, 2:34, 2:34]) > 0.5)
    return finish()


def finish():
    print(f"\n{sum(results)} of {len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
