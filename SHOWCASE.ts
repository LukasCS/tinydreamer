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
    stack: ['Python', 'PyTorch', 'CUDA', 'NumPy'],
    live: { url: 'https://lukascs.github.io/tinydreamer/', label: 'Watch a recorded drawing', embed: true },
    checks: [
      'A GPU run on an RTX 5090 laptop: 6,472,195 parameters, 60,000 steps of 256 pictures in 5,605 s.',
      '64 new monsters scored 1.000 on mirror symmetry against 0.006 for noise, 0.974 on a clean background, 7 colours against 6 for code-made monsters, and none was a copy of the 50,000 training monsters.',
      '15 of 15 checks in tools/see_it_run.py, 11 tests. A CPU run of the small model (628,299 parameters) reached 0.822 on symmetry.',
    ],
    shots: [
      { file: 'tinydreamer-1', alt: '64 monsters drawn by the model from noise, next to monsters made by code.' },
      { file: 'tinydreamer-2', alt: 'Eight monsters appearing out of noise over 1,000 denoising steps.' },
      { file: 'tinydreamer-3', alt: 'The training loss falling and the table of measures against code-made monsters and noise.' },
    ],
  },
