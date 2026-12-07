"""핵심 가정 검증. Colab에서: !pytest -q tests"""
import random
import sys
import os

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import aligned_random_crop, augment
from src.losses import SRLoss, edge_loss, freq_loss, naive_fft_loss
from src.model import SRCNN, count_params


def test_parseval_alpha0_equals_mse():
    x, y = torch.rand(2, 3, 96, 96), torch.rand(2, 3, 96, 96)
    mse = torch.nn.functional.mse_loss(x, y)
    assert torch.allclose(freq_loss(x, y, alpha=0.0), mse, rtol=1e-4)


def test_magnitude_fft_not_larger_than_mse():
    x, y = torch.rand(2, 3, 96, 96), torch.rand(2, 3, 96, 96)
    assert naive_fft_loss(x, y) <= torch.nn.functional.mse_loss(x, y) + 1e-6


def test_weighted_fft_emphasizes_high_freq():
    base = torch.rand(1, 1, 64, 64)
    yy, xx = torch.meshgrid(torch.arange(64.), torch.arange(64.), indexing='ij')
    low = base + 0.1 * torch.sin(2 * np.pi * xx / 64)         # 저주파 오차
    high = base + 0.1 * torch.sin(2 * np.pi * 28 * xx / 64)   # 고주파 오차
    assert freq_loss(high, base, 1.0) > 5 * freq_loss(low, base, 1.0)


def test_losses_zero_and_finite_grad():
    x = torch.rand(2, 3, 32, 32, requires_grad=True)
    t = x.detach().clone()
    for loss in (edge_loss(x, t), freq_loss(x, t), naive_fft_loss(x, t)):
        assert loss.item() < 1e-8
        loss.backward()
        assert torch.isfinite(x.grad).all()


def test_crop_alignment():
    lr = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    hr = np.repeat(np.repeat(lr, 4, axis=0), 4, axis=1)   # LR 픽셀 하나 = HR 4x4 블록
    rng = random.Random(0)
    for _ in range(20):
        hp, lp = aligned_random_crop(hr, lr, 96, 4, rng)
        hp, lp = augment(hp, lp, rng)
        assert np.array_equal(hp, np.repeat(np.repeat(lp, 4, axis=0), 4, axis=1))


def test_model_shape_and_params():
    m = SRCNN(4)
    assert m(torch.rand(1, 3, 24, 24)).shape == (1, 3, 96, 96)
    assert count_params(m) == 20099


def test_calibration_positive():
    class Fake:
        def __len__(self): return 10
        def sample(self, i, rng):
            hr = torch.rand(3, 96, 96)
            return torch.nn.functional.avg_pool2d(hr[None], 4)[0], hr
    k = SRLoss(0.1, 0.1).calibrate(Fake(), 'cpu', n_batches=2, batch=4)
    assert k['edge'] > 0 and k['freq'] > 0
