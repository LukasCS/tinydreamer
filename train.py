"""Train TinyDreamer from nothing.

    python train.py --tiny            on a CPU: small model, 2,000 sprites, 2,500 steps (about 20 minutes on 4 cores)
    python train.py                   on an NVIDIA GPU: the full model, 50,000 sprites, 60,000 steps, bf16

Writes runs/<name>/: model.pt (weights and their running average), loss.csv, samples.png (64 new monsters from
the averaged weights) and denoise.npz (one drawing recorded every few steps, for the page).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import pathlib
import platform
import time

import numpy as np
import torch

from tinydreamer.model import Config, Diffusion, UNet, from_images
from tinydreamer.sprites import dataset


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiny", action="store_true", help="small model and data, for a CPU")
    p.add_argument("--steps", type=int, help="training steps")
    p.add_argument("--batch", type=int, help="pictures per step")
    p.add_argument("--sprites", type=int, help="how many training sprites to make")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--name", help="folder name under runs/")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--compile", action="store_true", help="torch.compile the model (GPU)")
    p.add_argument("--save-every", type=int, default=5000, help="save a resumable checkpoint every N steps (0: never)")
    args = p.parse_args()
    tiny = args.tiny
    args.steps = args.steps or (2500 if tiny else 60000)
    args.batch = args.batch or (64 if tiny else 256)
    args.sprites = args.sprites or (2000 if tiny else 50000)
    args.lr = args.lr or (1e-3 if tiny else 2e-4)
    args.name = args.name or ("tiny" if tiny else "full")
    return args


def main():
    args = parse()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    cfg = Config.tiny() if args.tiny else Config()
    out = pathlib.Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    # Training sprites use seeds from 0; seeds from 1,000,000 are kept apart for the memorisation check in prove.py.
    data = from_images(dataset(args.sprites, first_seed=0)).to(device)
    print(f"made {args.sprites} sprites in {time.time() - t0:.1f} s", flush=True)

    model = UNet(cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    diffusion = Diffusion(cfg.steps, device)
    params = sum(p.numel() for p in model.parameters())
    print(f"model: {params:,} parameters, {cfg}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    warmup = min(500, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * (0.5 * (1 + np.cos(np.pi * min(s, args.steps) / args.steps)) * 0.9 + 0.1)
    )
    step_fn = torch.compile(model) if args.compile else model
    use_bf16 = device.type == "cuda"
    ema_decay = 0.995 if args.tiny else 0.9995

    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    running, first, done_seconds = None, 1, 0.0
    ckpt_path = out / "checkpoint.pt"
    if ckpt_path.exists():  # a run that was stopped carries on from its last save point
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ck["steps"] == args.steps and ck["batch"] == args.batch:
            model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
            opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); gen.set_state(ck["gen"].cpu())
            running, first, done_seconds = ck["running"], ck["step"] + 1, ck["seconds"]
            print(f"resumed from step {ck['step']} ({done_seconds:.0f} s already trained)", flush=True)
    log = open(out / "loss.csv", "a" if first > 1 else "w", newline="")
    writer = csv.writer(log)
    if first == 1:
        writer.writerow(["step", "loss", "seconds"])
    start = time.time() - done_seconds
    for step in range(first, args.steps + 1):
        idx = torch.randint(0, len(data), (args.batch,), generator=gen).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            loss = diffusion.loss(step_fn, data[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            d = min(ema_decay, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
        running = loss.item() if running is None else 0.98 * running + 0.02 * loss.item()
        if step % 50 == 0 or step == 1:
            writer.writerow([step, f"{loss.item():.5f}", f"{time.time() - start:.1f}"])
            log.flush()
        if step % 250 == 0 or step == args.steps:
            print(f"step {step}/{args.steps}  loss {running:.4f}  {time.time() - start:.0f} s", flush=True)
        if args.save_every and step % args.save_every == 0 and step < args.steps:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "gen": gen.get_state(), "running": running, "step": step,
                        "seconds": time.time() - start, "steps": args.steps, "batch": args.batch}, ckpt_path.with_suffix(".tmp"))
            ckpt_path.with_suffix(".tmp").replace(ckpt_path)
    train_seconds = time.time() - start
    log.close()

    torch.save({"config": cfg.__dict__, "model": model.state_dict(), "ema": ema.state_dict(), "steps": args.steps}, out / "model.pt")
    ckpt_path.unlink(missing_ok=True)  # the run is finished: a later run with the same name starts fresh

    # 64 new monsters, and one drawing recorded every few steps.
    from sample import draw_outputs

    sample_seconds = draw_outputs(ema, diffusion, out, device)
    info = {
        "mode": "tiny" if args.tiny else "full",
        "device": str(device),
        "cpu_threads": torch.get_num_threads(),
        "machine": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "parameters": params,
        "sprites": args.sprites,
        "steps": args.steps,
        "batch": args.batch,
        "final_loss_running": round(running, 5),
        "train_seconds": round(train_seconds, 1),
        "sample_seconds_for_64": round(sample_seconds, 1),
        "diffusion_steps": cfg.steps,
    }
    (out / "run.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
