# TinyDreamer

A diffusion model written from scratch in PyTorch that learns to draw 32x32 pixel monsters. It starts from pure noise and removes it step by step until a monster is left.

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

The full measured run:

```
python train.py --tiny                    # CPU: 628,299 parameters, 2,000 sprites, 2,500 steps
python tools/prove.py runs/tiny           # draws 64 new monsters and measures them
python tools/export_page.py runs/tiny     # copies the run into docs/ and draws shots/
```

On an NVIDIA GPU: `python train.py --compile` (6,472,195 parameters, 50,000 sprites, 60,000 steps, batch 256, bf16).

## Measured numbers

All from one run on a CPU (4 threads, x86_64, Python 3.13.18, torch 2.15.0), no GPU.

`python train.py --tiny`

| | |
|---|---|
| Parameters | 628,299 |
| Training | 2,500 steps, batch 64, 1,310 s |
| Loss (running average) | 0.161 at step 250, 0.0362 at step 2,500 |
| Drawing 64 monsters | 45.3 s (400 denoising steps) |

`python tools/prove.py runs/tiny --count 64` (seed 11)

| Pictures (64 each) | Symmetry | Clean background | Median colours | Median distance to nearest training monster | Near copies |
|---|---|---|---|---|---|
| TinyDreamer, new | 0.822 | 0.941 | 35 | 31.2 | 0 |
| Unseen monsters made by code | 1.000 | 0.969 | 6 | 17.2 | 0 |
| Training monsters | 1.000 | 0.973 | 6 | 0.0 | 64 |
| Uniform noise | 0.006 | 0.007 | 441.5 | 90.3 | 0 |

How to read it:

- Symmetry is the share of pixels that match their mirror pixel (within 24 of 255 per channel). The model learned symmetry from the data: 0.822 against 0.006 for noise.
- Clean background is the share of the 2-pixel frame that is the background colour. 0.941 is close to the code-made monsters' 0.969.
- Median colours counts distinct colours after rounding each channel to steps of 32. The new monsters use more colours (35) than the code (6) because their colour edges are soft. This is where the tiny CPU model is weakest; the full GPU run is meant to bring it down.
- Near copies are pictures closer than 3 (root mean square, 0 to 255) to any training monster. None of the 64 new monsters is a copy, and their median distance (31.2) is larger than that of unseen code-made monsters (17.2), so the model draws new monsters rather than remembered ones.

`python tools/see_it_run.py`: 15 of 15 checks passed. `python -m pytest -q`: 10 passed.

## What you can look at

- `docs/index.html`: a static page that plays the recorded drawing of 8 monsters from noise, shows the 64 new monsters next to training monsters, the measures table and the loss curve. It loads only files in `docs/`, so it works on GitHub Pages.
- `shots/`: three 1280x800 pictures drawn from the run's real outputs (new monsters, the denoising recording, the loss curve with the measures).

## Tested versions

Python 3.13.18, torch 2.15.0 (CPU), numpy 2.5.5, Pillow 13.0.0, matplotlib 3.11.2, pytest 9.2.0, on Linux x86_64.

## Not run yet

- The full model on a GPU (`python train.py --compile`): not run yet, because the machine this was built on has no GPU. bf16 and `torch.compile` are written but have not been run.
- Timing on the RTX 5090: not run yet.
- The web page has not been opened in a browser yet; its files and sizes are checked by `see_it_run.py`, but no screenshot of the page exists.
