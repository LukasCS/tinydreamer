# TinyDreamer

A diffusion model written from scratch in PyTorch that learns to draw 32x32 pixel monsters. It starts from pure noise and removes it step by step until a monster is left.

**See it:** https://lukascs.github.io/tinydreamer/ (the recorded drawing of the GPU run, its 64 new monsters, the measures and the loss curve)

The training pictures are not taken from anywhere. `tinydreamer/sprites.py` draws them with code: four body families (blob, beetle, bat, ghost), eyes, teeth, horns, wings and legs, a few colours and a dark outline, always mirror-symmetric. So the data is original, free of any licence question, and the model can be checked against rules that the code knows to be true.

## Why it proves the skill

- The whole diffusion pipeline is written here, not taken from a library: the cosine noise schedule, the U-Net with time embedding, residual blocks and attention at 8x8, the training loss, the running average of the weights, and the sampler.
- The results are measured, not just shown. `tools/prove.py` draws new monsters and scores them on three things the sprite code guarantees (mirror symmetry, a clean background frame, few colours) and checks that none is a copy of a training monster. It runs the same measures on unseen code-made monsters, on the training monsters and on random noise, so each number has something to be compared with.
- It scales from a laptop CPU check to a real GPU run with one switch: `--tiny` for a CPU, no switch for the full model with bf16 and optional `torch.compile`.

## Run it

```
pip install torch numpy pillow matplotlib pytest
python tools/see_it_run.py
```

`see_it_run.py` runs the tests, makes 2,000 monsters and checks that each is symmetric, trains for 80 steps, draws 64 monsters and checks the recording of the drawing, then checks the measured run and the files the web page loads. It prints `ok` or `FAIL` for each check and exits with 0 only when all pass.

The measured runs:

```
python train.py --compile                 # NVIDIA GPU: 6,472,195 parameters, 50,000 sprites, 60,000 steps, batch 256, bf16
python tools/prove.py runs/full           # draws 64 new monsters and measures them
python tools/export_page.py runs/full     # copies the run into docs/ and draws shots/

python train.py --tiny                    # CPU: 628,299 parameters, 2,000 sprites, 2,500 steps
python tools/prove.py runs/tiny
```

`train.py` saves a checkpoint every 5,000 steps (`--save-every`, in `runs/<name>/checkpoint.pt`); started again with the same steps and batch, it carries on from the last one.

## Measured numbers: the GPU run

One run on an NVIDIA GeForce RTX 5090 Laptop GPU (24 CPU threads, Windows, Python 3.13.15, torch 2.14.1+cu130), from `runs/full/run.json`, `runs/full/loss.csv` and `runs/full/measure.json`.

`python train.py --compile`

| | |
|---|---|
| Parameters | 6,472,195 |
| Training | 60,000 steps, batch 256, 50,000 sprites, 5,605 s (93 minutes) |
| Loss (`loss.csv`) | 0.1338 at step 250, 0.0065 at step 60,000 |
| Drawing 64 monsters | 16.9 s at the end of training, 26.3 s in `prove.py` (1,000 denoising steps) |

The first attempt of this run was stopped by the operating system at step 42,750 because the laptop ran low on memory. The numbers above are from the second attempt, which ran all 60,000 steps.

`python tools/prove.py runs/full` (64 pictures per row, seed 11, on cuda)

| Pictures (64 each) | Symmetry | Clean background | Median colours | Median distance to nearest training monster | Near copies |
|---|---|---|---|---|---|
| TinyDreamer, new | 1.000 | 0.974 | 7 | 14.2 | 0 |
| Unseen monsters made by code | 1.000 | 0.969 | 6 | 13.9 | 0 |
| Training monsters | 1.000 | 0.969 | 6 | 0.0 | 64 |
| Uniform noise | 0.006 | 0.007 | 441.5 | 89.7 | 0 |

How to read it:

- Symmetry is the share of pixels that match their mirror pixel (within 24 of 255 per channel). The 64 new monsters are as symmetric as the code-made ones: 1.000, against 0.006 for noise.
- Clean background is the share of the 2-pixel frame that is the background colour: 0.974 for the new monsters, 0.969 for code-made ones.
- Median colours counts distinct colours after rounding each channel to steps of 32. The new monsters use 7, the code 6, noise 441.5. The tiny CPU model used 35 because its colour edges were soft; the full model, with 7, is close to the code's 6.
- Near copies are pictures closer than 3 (root mean square, 0 to 255) to any of the 50,000 training monsters. None of the 64 new monsters is a copy, and their median distance to the nearest training monster (14.2) is about that of unseen code-made monsters (13.9): the model draws new monsters, not remembered ones.

## Measured numbers: the CPU run

One run on a CPU (4 threads, x86_64, Python 3.13.18, torch 2.15.0), no GPU.

`python train.py --tiny`: 628,299 parameters, 2,500 steps of batch 64 in 1,310 s, running loss 0.161 at step 250 and 0.0362 at step 2,500, 64 monsters drawn in 45.3 s (400 denoising steps).

`python tools/prove.py runs/tiny --count 64` (seed 11)

| Pictures (64 each) | Symmetry | Clean background | Median colours | Median distance to nearest training monster | Near copies |
|---|---|---|---|---|---|
| TinyDreamer, new | 0.822 | 0.941 | 35 | 31.2 | 0 |
| Unseen monsters made by code | 1.000 | 0.969 | 6 | 17.2 | 0 |
| Training monsters | 1.000 | 0.973 | 6 | 0.0 | 64 |
| Uniform noise | 0.006 | 0.007 | 441.5 | 90.3 | 0 |

The small model learned symmetry (0.822) but not hard colour edges (35 colours); the GPU run above closes both gaps.

## Checks

`python tools/see_it_run.py`: 15 of 15 checks passed on the laptop (with the GPU run's files in `runs/full`). `python -m pytest -q`: 11 passed, among them a check that the blockwise nearest-picture distance (on the GPU or in NumPy) equals the plain formula. The first version of that measure tried to hold 64 x 50,000 x 3,072 differences at once (36.6 GiB) and failed on the full run; it now works through the training set in blocks.

## What you can look at

- `docs/index.html` ([live](https://lukascs.github.io/tinydreamer/)): a static page that plays the recorded drawing of 8 monsters from noise, shows the 64 new monsters next to training monsters, the measures table and the loss curve of the GPU run. It loads only files in `docs/`, so it works on GitHub Pages.
- `shots/`: three 1280x800 pictures drawn from the GPU run's real outputs (new monsters, the denoising recording, the loss curve with the measures).

## Tested versions

GPU run: Python 3.13.15, torch 2.14.1+cu130, numpy 2.5.5, Pillow 13.0.0, matplotlib 3.11.2, pytest 9.2.0, on Windows 11 with an RTX 5090 Laptop GPU. CPU run: Python 3.13.18, torch 2.15.0 (CPU), on Linux x86_64. GitHub Actions runs `see_it_run.py` on Ubuntu 24.04 with the CPU build of torch.

## Not run yet

- `torch.compile` timing against the same run without it: not measured.
- The model weights are not published (`runs/` is not in the repository).

## Screenshots

![Samples](shots/1-samples.png)

![Denoise](shots/2-denoise.png)

![Loss and measures](shots/3-loss-and-measures.png)
