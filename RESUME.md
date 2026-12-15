TinyDreamer - a diffusion model written from scratch that draws 32x32 pixel monsters | Python, PyTorch, CUDA, NumPy

- Wrote a denoising diffusion model from scratch (cosine schedule, U-Net with attention, weight averaging, clipped sampler) and trained a 6,472,195-parameter version on an RTX 5090 laptop GPU for 60,000 steps (batch 256, bf16, torch.compile) in 5,605 s, with resumable checkpoints.
- Measured the output instead of only showing it: 64 new monsters scored 1.000 on mirror symmetry (noise 0.006), 0.974 on a clean background and 7 median colours against 6 for code-made monsters, and none was a copy of the 50,000 training pictures.
- Generated the entire training set with code (4 monster families, all perfectly symmetric), so the data is original and every quality rule can be checked automatically; rewrote the copy check to run in blocks on the GPU after the plain version needed 36.6 GiB.

Skills: diffusion models, PyTorch, CUDA GPU training, U-Net design, training loops, model evaluation, procedural generation, test automation
