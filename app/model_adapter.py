from __future__ import annotations

from abc import ABC, abstractmethod

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None


class FrameAdapter(ABC):
    @abstractmethod
    def process(self, frame: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class IdentityAdapter(FrameAdapter):
    def process(self, frame: np.ndarray) -> np.ndarray:
        return frame.copy()


class CVEnhanceAdapter(FrameAdapter):
    def process(self, frame: np.ndarray) -> np.ndarray:
        smooth = cv2.bilateralFilter(frame, 5, 25, 25)
        blur = cv2.GaussianBlur(smooth, (0, 0), 1.0)
        return cv2.addWeighted(smooth, 1.35, blur, -0.35, 0)


class TorchProcessingAdapter(FrameAdapter):
    """PyTorch-адаптер с детерминированным сверточным слоем повышения резкости.

    Обученная PyTorch/TorchScript-модель может быть подключена с сохранением
    общего интерфейса обработки кадра.
    """

    def __init__(self):
        if torch is None or nn is None:
            raise RuntimeError("PyTorch не установлен. Установите полные зависимости или выберите другой режим обработки.")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.layer = nn.Conv2d(3, 3, kernel_size=3, padding=1, groups=3, bias=False).to(self.device)
        kernel = torch.tensor([[0.0, -0.5, 0.0], [-0.5, 3.0, -0.5], [0.0, -0.5, 0.0]])
        with torch.no_grad():
            self.layer.weight[:] = kernel.view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        self.layer.eval()

    def process(self, frame: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).to(self.device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
        with torch.no_grad():
            out = self.layer(tensor).clamp(0, 1)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        arr = (out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def build_adapter(name: str) -> FrameAdapter:
    mapping = {
        "identity": IdentityAdapter,
        "cv_enhance": CVEnhanceAdapter,
        "torch_processing": TorchProcessingAdapter,
    }
    cls = mapping.get(name)
    if cls is None:
        raise ValueError(f"Неизвестный режим обработки: {name}")
    return cls()
