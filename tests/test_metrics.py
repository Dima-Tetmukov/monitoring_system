import numpy as np

from app.metrics import calculate_psnr, calculate_ssim


def test_identical_frames_have_high_quality():
    frame = np.full((64, 64, 3), 128, dtype=np.uint8)
    assert calculate_psnr(frame, frame) == 99.0
    assert calculate_ssim(frame, frame) > 0.999


def test_different_frames_have_lower_quality():
    a = np.zeros((64, 64, 3), dtype=np.uint8)
    b = np.full((64, 64, 3), 50, dtype=np.uint8)
    assert calculate_psnr(a, b) < 20
    assert 0 <= calculate_ssim(a, b) < 1
