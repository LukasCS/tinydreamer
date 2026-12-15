"""Draw new monsters with a trained TinyDreamer.

    python sample.py runs/tiny/model.pt --count 64 --out new.png
"""
from __future__ import annotations

import argparse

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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="new.png")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    model, diffusion = load(args.checkpoint, args.device)
    g = torch.Generator(device=args.device).manual_seed(args.seed)
    x, _ = diffusion.sample(model, args.count, generator=g, device=args.device)
    Image.fromarray(atlas(to_images(x))).save(args.out)
    print(f"wrote {args.count} monsters to {args.out}")


if __name__ == "__main__":
    main()
