from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://monitoring:monitoring@127.0.0.1:5432/monitoring",
)
APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT = int(os.getenv("APP_PORT", "8000"))

DEFAULT_THRESHOLDS = {
    "min_fps_ratio": float(os.getenv("MIN_FPS_RATIO", "0.90")),
    "max_latency_ms": float(os.getenv("MAX_LATENCY_MS", "50")),
    "max_cpu_percent": float(os.getenv("MAX_CPU_PERCENT", "90")),
    "max_gpu_percent": float(os.getenv("MAX_GPU_PERCENT", "95")),
    "max_ram_mb": float(os.getenv("MAX_RAM_MB", "8192")),
    "max_vram_mb": float(os.getenv("MAX_VRAM_MB", "8192")),
}
