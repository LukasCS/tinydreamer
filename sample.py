"""Draw new monsters with a trained TinyDreamer.

    python sample.py runs/tiny/model.pt --count 64 --out new.png
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch
from PIL import Image

from tinydreamer.model import Config, Diffusion, UNet, to_images
from tinydreamer.sprites import atlas


def load(path: str, device: str = "cpu", averaged: bool = True) -> tuple[UNet, Diffusion]:
    state = torch.load(path, map_location=device, weights_only=False)
    cfg = Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in state["config"].items()})
    model = UNet(cfg).to(device).eval()
    model.load_state_dict(state["ema" if averaged else "model"])
    return model, Diffusion(cfg.steps, device)


def draw_outputs(model: UNet, diffusion: Diffusion, run: pathlib.Path, device="cpu") -> float:
    """The pictures a run keeps: samples.png and samples.npy (64 monsters, seed 7) and denoise.npz (the same drawing
    recorded about 40 times on its way from noise). Returns the seconds the drawing took."""
    g = torch.Generator(device=device).manual_seed(7)
    t0 = time.time()
    x, frames = diffusion.sample(model, 64, generator=g, keep_every=max(1, diffusion.steps // 40), device=device)
    seconds = time.time() - t0
    images = to_images(x)
    Image.fromarray(atlas(images)).save(run / "samples.png")
    np.save(run / "samples.npy", images)
    np.savez_compressed(run / "denoise.npz", frames=np.stack([to_images(f) for f in frames]))
    return seconds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="new.png")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--redraw-run", action="store_true",
                   help="instead: redraw the run folder's samples.png, samples.npy and denoise.npz from this checkpoint")
    args = p.parse_args()
    model, diffusion = load(args.checkpoint, args.device)
    if args.redraw_run:
        run = pathlib.Path(args.checkpoint).parent
        seconds = draw_outputs(model, diffusion, run, args.device)
        info = json.loads((run / "run.json").read_text())
        info["sample_seconds_for_64"] = round(seconds, 1)
        (run / "run.json").write_text(json.dumps(info, indent=2))
        print(f"redrew {run} in {seconds:.1f} s")
        return
    g = torch.Generator(device=args.device).manual_seed(args.seed)
    x, _ = diffusion.sample(model, args.count, generator=g, device=args.device)
    Image.fromarray(atlas(to_images(x))).save(args.out)
    print(f"wrote {args.count} monsters to {args.out}")


if __name__ == "__main__":
    main()
