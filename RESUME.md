TinyDreamer - a diffusion model written from scratch that draws 32x32 pixel monsters | Python, PyTorch, NumPy

- Wrote a denoising diffusion model from scratch (cosine schedule, U-Net with attention, weight averaging, clipped sampler) and trained a 628,299-parameter version for 2,500 steps on a CPU, taking the loss from 0.161 to 0.036.
- Measured the output instead of only showing it: 64 new monsters scored 0.822 on mirror symmetry against 0.006 for noise, kept a 94% clean background, and none was a copy of a training picture.
- Generated the entire training set with code (4 monster families, 2,000 sprites, all perfectly symmetric), so the data is original and every quality rule can be checked automatically.

Skills: diffusion models, PyTorch, U-Net design, training loops, model evaluation, procedural generation, test automation
