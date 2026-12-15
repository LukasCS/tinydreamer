  {
    slug: 'tinydreamer',
    row: 14,
    skill: 'Diffusion models',
    name: 'TinyDreamer',
    tagline: 'A diffusion model written from scratch that draws 32x32 pixel monsters.',
    summary: [
      'The noise schedule, the U-Net with attention, the training loop, the running average of the weights and the sampler are all written in the project, in PyTorch. It starts from pure noise and removes it step by step until a monster is left.',
      'The training monsters are drawn by code: four body families, eyes, teeth, horns and wings, always mirror-symmetric. So the data is original, and the rules it follows can be measured on what the model draws.',
    ],
    kinds: ['learning'],
    stack: ['Python', 'PyTorch', 'NumPy'],
    noLive: 'The model needs Python and PyTorch. The page in docs/ plays a recorded drawing from a real run.',
    checks: [
      'A CPU run: 628,299 parameters, 2,500 steps in 1,310 s, loss from 0.161 to 0.036.',
      '64 new monsters scored 0.822 on mirror symmetry against 0.006 for noise, kept 94% of the background clean, and none was a copy of a training monster.',
      '15 of 15 checks in tools/see_it_run.py, 10 tests. The full GPU run is not run yet.',
    ],
    shots: [
      { file: 'tinydreamer-1', alt: '64 monsters drawn by the model from noise, next to monsters made by code.' },
      { file: 'tinydreamer-2', alt: 'Eight monsters appearing out of noise over 400 denoising steps.' },
      { file: 'tinydreamer-3', alt: 'The training loss falling and the table of measures against code-made monsters and noise.' },
    ],
  },
