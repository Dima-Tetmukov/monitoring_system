from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import psutil

try:
    import pynvml  # type: ignore
except Exception:  # pragma: no cover
    pynvml = None


@dataclass
class ResourceSnapshot:
    cpu_percent: float | None
    gpu_percent: float | None
    ram_mb: float | None
    vram_mb: float | None


def calculate_psnr(reference: np.ndarray, image: np.ndarray) -> float:
    if reference.shape != image.shape:
        image = cv2.resize(image, (reference.shape[1], reference.shape[0]))
    ref = reference.astype(np.float32)
    img = image.astype(np.float32)
    mse = float(np.mean((ref - img) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(20.0 * math.log10(255.0 / math.sqrt(mse)))


def calculate_ssim(reference: np.ndarray, image: np.ndarray) -> float:
    if reference.shape != image.shape:
        image = cv2.resize(image, (reference.shape[1], reference.shape[0]))
    x = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).astype(np.float64)
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
    mu_x2, mu_y2 = mu_x * mu_x, mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2
    sigma_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2
    sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy
    numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    score = float(np.mean(numerator / (denominator + 1e-12)))
    return max(0.0, min(1.0, score))


def get_resource_snapshot() -> ResourceSnapshot:
    process = psutil.Process()
    cpu = psutil.cpu_percent(interval=None)
    ram_mb = process.memory_info().rss / (1024 * 1024)
    gpu = None
    vram = None
    if pynvml is not None:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gpu = float(util.gpu)
            vram = float(mem.used / (1024 * 1024))
        except Exception:
            gpu = None
            vram = None
    return ResourceSnapshot(cpu, gpu, ram_mb, vram)
