"""Original 32x32 pixel monsters, made by code.

Every training picture of TinyDreamer comes from this file. Nothing is copied from a game: a monster is a random
body grown from a seed on the left half of the grid and mirrored, given legs, horns or wings, one to three eyes and
a mouth, coloured from a random hue with a light and a dark shade, and outlined.

    python -m tinydreamer.sprites --count 64 --out data/preview.png     an atlas of 64 monsters
"""
from __future__ import annotations

import argparse
import colorsys
import pathlib

import numpy as np

SIZE = 32
BACKGROUND = np.array([24, 22, 34], dtype=np.uint8)  # the dark blue-grey behind every monster
OUTLINE = np.array([12, 10, 18], dtype=np.uint8)
FAMILIES = ("blob", "beetle", "bat", "ghost")


def _shades(rng: np.random.Generator):
    """A base colour with a light and a dark shade, and an accent colour on the other side of the colour wheel."""
    hue = rng.random()
    sat = 0.45 + 0.4 * rng.random()
    val = 0.6 + 0.3 * rng.random()

    def rgb(h, s, v):
        return np.array([round(c * 255) for c in colorsys.hsv_to_rgb(h % 1.0, min(s, 1), min(v, 1))], dtype=np.uint8)

    return {
        "base": rgb(hue, sat, val),
        "light": rgb(hue + 0.02, sat * 0.7, val + 0.25),
        "dark": rgb(hue - 0.03, sat * 1.1, val * 0.55),
        "accent": rgb(hue + 0.45 + 0.1 * rng.random(), 0.7, 0.95),
    }


def _grow_half(rng: np.random.Generator, family: str) -> np.ndarray:
    """The body's left half as a boolean mask of 32 rows by 16 columns, column 15 touching the mirror line."""
    half = np.zeros((SIZE, SIZE // 2), dtype=bool)
    if family == "blob":
        top, bottom, width = rng.integers(8, 13), rng.integers(24, 28), rng.integers(9, 14)
    elif family == "beetle":
        top, bottom, width = rng.integers(6, 10), rng.integers(22, 26), rng.integers(10, 15)
    elif family == "bat":
        top, bottom, width = rng.integers(10, 14), rng.integers(20, 24), rng.integers(5, 8)
    else:  # ghost
        top, bottom, width = rng.integers(5, 9), rng.integers(25, 29), rng.integers(8, 12)
    for row in range(top, bottom):
        t = (row - top) / max(1, bottom - top - 1)
        if family == "blob":
            w = width * np.sqrt(max(0.0, 1 - (2 * t - 1.2) ** 2)) + 2
        elif family == "beetle":
            w = width * (0.55 + 0.45 * np.sin(np.pi * t))
        elif family == "bat":
            w = width * (0.7 + 0.3 * np.sin(np.pi * t))
        else:
            w = width * (0.75 + 0.25 * np.sin(np.pi * min(t * 1.6, 1.0)))
        w = int(round(w + rng.normal(0, 0.8)))
        w = max(2, min(SIZE // 2, w))
        half[row, SIZE // 2 - w :] = True
    # Random bites and bumps so no two bodies are the same shape.
    for _ in range(rng.integers(3, 8)):
        r, c = rng.integers(top, bottom), rng.integers(2, SIZE // 2)
        half[max(0, r - 1) : r + 2, max(0, c - 1) : c + 1] = rng.random() < 0.55
    half[top:bottom, -1] = True  # the body never splits at the mirror line
    if family == "ghost":  # a wavy hem
        for c in range(SIZE // 2):
            if (c + rng.integers(0, 2)) % 3 == 0:
                half[bottom - 1 : bottom + 1, c] = False
    return half


def _add_parts(rng: np.random.Generator, half: np.ndarray, family: str) -> np.ndarray:
    """Legs, horns and wings, still on the left half."""
    rows = np.where(half.any(axis=1))[0]
    top, bottom = rows.min(), rows.max()
    if family in ("blob", "beetle"):
        legs = 1 if family == "blob" else rng.integers(2, 4)
        for leg in range(legs):
            c = SIZE // 2 - 3 - leg * rng.integers(3, 5)
            if c < 1:
                break
            length = rng.integers(2, 5)
            half[bottom + 1 : min(SIZE - 1, bottom + 1 + length), c : c + 2] = True
    if family == "bat":  # a wing from the shoulder outward
        shoulder = top + rng.integers(1, 4)
        span = rng.integers(9, 14)
        for i in range(span):
            c = SIZE // 2 - 6 - i
            if c < 0:
                break
            drop = int(i * 0.5 + rng.integers(0, 2))
            half[max(0, shoulder - 2 + i // 4) : min(SIZE, shoulder + 3 + drop), c] = True
    if rng.random() < 0.6:  # horns or ears
        c = SIZE // 2 - rng.integers(3, 7)
        height = rng.integers(2, 5)
        for i in range(height):
            half[max(0, top - 1 - i), c - i // 2 : c - i // 2 + 2] = True
    return half


def make_monster(seed: int) -> tuple[np.ndarray, str]:
    """One monster as a 32x32x3 uint8 array, and the name of its family. The same seed always gives the same one."""
    rng = np.random.default_rng(seed)
    family = FAMILIES[seed % len(FAMILIES)]
    half = _add_parts(rng, _grow_half(rng, family), family)
    mask = np.concatenate([half, half[:, ::-1]], axis=1)
    colours = _shades(rng)

    img = np.empty((SIZE, SIZE, 3), dtype=np.uint8)
    img[:] = BACKGROUND
    img[mask] = colours["base"]
    # Light from the top left: a pixel whose upper neighbour is empty is light, whose lower neighbour is empty is dark.
    up = np.zeros_like(mask)
    up[1:] = mask[:-1]
    down = np.zeros_like(mask)
    down[:-1] = mask[1:]
    img[mask & ~up] = colours["light"]
    img[mask & ~down] = colours["dark"]
    rows = np.where(mask.any(axis=1))[0]
    top, bottom = rows.min(), rows.max()
    belly = top + (bottom - top) * 2 // 3
    if rng.random() < 0.5:  # a belly patch in the accent colour
        img[belly - 1 : belly + 2, 13:19][mask[belly - 1 : belly + 2, 13:19]] = colours["light"]

    # Eyes: one, two or three, white with a dark pupil, kept symmetric.
    eye_row = top + max(2, (bottom - top) // 4)
    eyes = rng.choice([1, 2, 2, 2, 3])
    spots = {1: [16], 2: [16 - rng.integers(3, 6)], 3: [16, 16 - rng.integers(4, 7)]}[eyes]
    for c in spots:
        columns = [15] if c == 16 else [c - 1, SIZE - c - 1]
        for col in columns:
            img[eye_row : eye_row + 2, col : col + 2] = (240, 240, 230)
            mask[eye_row : eye_row + 2, col : col + 2] = True
            if c == 16:
                img[eye_row + 1, 15:17] = OUTLINE
            else:  # the pupils look toward the middle, so the face stays symmetric
                img[eye_row + 1, col + (1 if col < 16 else 0)] = OUTLINE
    # A mouth with teeth.
    mouth_row = eye_row + rng.integers(3, 6)
    if mouth_row < bottom:
        half_w = rng.integers(1, 5)
        img[mouth_row, 16 - half_w : 16 + half_w] = OUTLINE
        if rng.random() < 0.6:
            for c in range(16 - half_w + 1, 16, 2):  # teeth, mirrored
                img[mouth_row, [c, SIZE - 1 - c]] = (240, 240, 230)
        if rng.random() < 0.4:  # a tongue
            img[mouth_row + 1, 15:17] = colours["accent"]

    # Outline: every empty pixel next to the body.
    grown = mask.copy()
    grown[1:] |= mask[:-1]
    grown[:-1] |= mask[1:]
    grown[:, 1:] |= mask[:, :-1]
    grown[:, :-1] |= mask[:, 1:]
    img[grown & ~mask] = OUTLINE
    return img, family


def dataset(count: int, first_seed: int = 0) -> np.ndarray:
    """`count` monsters as an array of shape (count, 32, 32, 3)."""
    return np.stack([make_monster(first_seed + i)[0] for i in range(count)])


def atlas(images: np.ndarray, columns: int = 8, scale: int = 4, gap: int = 2) -> np.ndarray:
    """Pictures side by side on one sheet, each scaled up with hard pixel edges."""
    n = len(images)
    rows = (n + columns - 1) // columns
    cell = SIZE * scale + gap
    sheet = np.zeros((rows * cell + gap, columns * cell + gap, 3), dtype=np.uint8)
    sheet[:] = (8, 8, 12)
    for i, img in enumerate(images):
        r, c = divmod(i, columns)
        big = img.repeat(scale, axis=0).repeat(scale, axis=1)
        sheet[gap + r * cell : gap + r * cell + SIZE * scale, gap + c * cell : gap + c * cell + SIZE * scale] = big
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0, help="seed of the first monster")
    parser.add_argument("--out", default="data/preview.png")
    args = parser.parse_args()
    from PIL import Image

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(atlas(dataset(args.count, args.seed))).save(out)
    print(f"wrote {args.count} monsters to {out}")


if __name__ == "__main__":
    main()
