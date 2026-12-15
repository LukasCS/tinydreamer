"""Re-measures every number in the README's table for one trained run.

    python tools/prove.py runs/tiny            draws 64 new monsters from runs/tiny/model.pt and measures them
    python tools/prove.py runs/full --count 512

Next to the new monsters it measures three batches that need no model: monsters the training never saw (seeds from
1,000,000), training monsters themselves, and uniform noise. It writes <run>/measure.json and prints the table.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sample import load  # noqa: E402
from tinydreamer.measure import report  # noqa: E402
from tinydreamer.model import to_images  # noqa: E402
from tinydreamer.sprites import dataset  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    run = pathlib.Path(args.run)
    info = json.loads((run / "run.json").read_text())

    model, diffusion = load(str(run / "model.pt"), args.device)
    g = torch.Generator(device=args.device).manual_seed(args.seed)
    t0 = time.time()
    x, _ = diffusion.sample(model, args.count, generator=g, device=args.device)
    seconds = time.time() - t0
    generated = to_images(x)

    training = dataset(info["sprites"], first_seed=0)
    rng = np.random.default_rng(args.seed)
    batches = {
        "TinyDreamer, new": generated,
        "unseen monsters (made by code)": dataset(args.count, first_seed=1_000_000),
        "training monsters": training[rng.choice(len(training), args.count, replace=False)],
        "uniform noise": rng.integers(0, 256, size=(args.count, 32, 32, 3), dtype=np.uint8),
    }
    rows = {name: report(images, training) for name, images in batches.items()}
    result = {"run": str(run), "count": args.count, "seed": args.seed, "sample_seconds": round(seconds, 1),
              "device": args.device, "rows": rows}
    (run / "measure.json").write_text(json.dumps(result, indent=2))

    print(f"{args.count} pictures per batch, drawn in {seconds:.1f} s on {args.device}\n")
    cols = ["symmetry", "clean_background", "median_colours", "nearest_training_distance_median", "near_copies"]
    print("| batch | " + " | ".join(cols) + " |")
    print("|---|" + "---:|" * len(cols))
    for name, r in rows.items():
        print(f"| {name} | " + " | ".join(str(r[c]) for c in cols) + " |")


if __name__ == "__main__":
    main()
