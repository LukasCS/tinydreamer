import numpy as np
import torch

from tinydreamer.measure import clean_background, colours, nearest_distance, symmetry
from tinydreamer.model import Config, Diffusion, UNet, from_images, to_images
from tinydreamer.sprites import BACKGROUND, FAMILIES, dataset, make_monster


def test_same_seed_same_monster_and_different_seeds_differ():
    a, fa = make_monster(42)
    b, fb = make_monster(42)
    assert np.array_equal(a, b) and fa == fb
    pictures = dataset(300)
    flat = pictures.reshape(300, -1)
    assert len({row.tobytes() for row in flat}) == 300


def test_monsters_are_symmetric_framed_and_use_few_colours():
    pictures = dataset(500)
    assert symmetry(pictures) == 1.0
    assert clean_background(pictures) > 0.9
    assert colours(pictures) <= 12
    assert {make_monster(i)[1] for i in range(8)} == set(FAMILIES)


def test_every_monster_has_a_body_and_background():
    for img in dataset(200):
        body = (np.abs(img.astype(int) - BACKGROUND.astype(int)).max(axis=2) > 0).sum()
        assert 120 < body < 32 * 32 - 100


def test_noise_scores_low_on_the_measures():
    noise = np.random.default_rng(0).integers(0, 256, size=(64, 32, 32, 3), dtype=np.uint8)
    assert symmetry(noise) < 0.05
    assert clean_background(noise) < 0.05
    assert colours(noise) > 300


def test_nearest_distance_finds_exact_copies():
    pictures = dataset(20)
    assert nearest_distance(pictures[:5], pictures).max() == 0
    assert nearest_distance(dataset(5, 1_000_000), pictures).min() > 3


def _naive_nearest(images, reference):
    a = images.reshape(len(images), -1).astype(np.float64)
    b = reference.reshape(len(reference), -1).astype(np.float64)
    return np.abs(a[:, None, :] - b[None]).mean(axis=2).min(axis=1)


def test_nearest_distance_in_blocks_equals_the_naive_formula(monkeypatch):
    # 2,100 references cross the 2,048 block of the torch path and the 1,024 block of the NumPy path.
    rng = np.random.default_rng(3)
    images = rng.integers(0, 256, size=(37, 4, 4, 3), dtype=np.uint8)
    reference = rng.integers(0, 256, size=(2100, 4, 4, 3), dtype=np.uint8)
    reference[1500] = images[7]
    want = _naive_nearest(images, reference)
    got = nearest_distance(images, reference)
    assert got.shape == (37,) and got[7] == 0
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-3)
    monkeypatch.setitem(__import__("sys").modules, "torch", None)  # the NumPy path, used when torch is missing
    np.testing.assert_allclose(nearest_distance(images, reference), want, rtol=1e-5, atol=1e-3)


def test_image_round_trip():
    pictures = dataset(4)
    assert np.array_equal(to_images(from_images(pictures)), pictures)


def test_schedule_runs_from_signal_to_noise():
    d = Diffusion(400)
    assert d.abar[0] > 0.99 and d.abar[-1] < 0.01
    assert torch.all(d.abar[1:] < d.abar[:-1])
    x0 = torch.zeros(2, 3, 32, 32)
    noise = torch.ones_like(x0)
    t = torch.tensor([0, 399])
    xt = d.add_noise(x0, t, noise)
    assert xt[0].abs().max() < 0.2 and xt[1].mean() > 0.99


def test_unet_shapes_for_both_sizes():
    for cfg in (Config.tiny(), Config()):
        m = UNet(cfg)
        x = torch.randn(2, 3, 32, 32)
        assert m(x, torch.tensor([0, cfg.steps - 1])).shape == x.shape


def test_a_few_steps_on_one_batch_lower_the_loss():
    torch.manual_seed(0)
    cfg = Config.tiny()
    m = UNet(cfg)
    d = Diffusion(cfg.steps)
    x0 = from_images(dataset(16))
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)

    def fixed_loss():
        g = torch.Generator().manual_seed(1)
        t = torch.randint(0, cfg.steps, (16,), generator=g)
        noise = torch.randn(x0.shape, generator=g)
        return torch.nn.functional.mse_loss(m(d.add_noise(x0, t, noise), t), noise)

    with torch.no_grad():
        before = fixed_loss().item()
    for _ in range(40):
        loss = d.loss(m, x0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        after = fixed_loss().item()
    assert after < before * 0.6


def test_sampling_returns_pictures_in_range_and_frames():
    cfg = Config.tiny()
    cfg.steps = 20
    m = UNet(cfg).eval()
    d = Diffusion(cfg.steps)
    x, frames = d.sample(m, 2, generator=torch.Generator().manual_seed(0), keep_every=5)
    assert x.shape == (2, 3, 32, 32) and x.min() >= -1 and x.max() <= 1
    assert len(frames) == 5
