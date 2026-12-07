from __future__ import annotations

import csv
import io
import time
from datetime import datetime
from pathlib import Path

import cv2
from sqlalchemy import func, select

from .config import DEFAULT_THRESHOLDS, UPLOAD_DIR
from .db import SessionLocal
from .metrics import calculate_psnr, calculate_ssim, get_resource_snapshot
from .model_adapter import build_adapter
from .models import Event, MLModel, Metric, MonitoringSession, Setting


def initialize_defaults() -> None:
    db = SessionLocal()
    try:
        if db.scalar(select(func.count()).select_from(MLModel)) == 0:
            db.add(
                MLModel(
                    name="Нейросетевая постобработка",
                    version="1.0",
                    framework="PyTorch",
                    adapter="torch_processing",
                    description="Интеллектуальная постобработка кадров видеопотока средствами PyTorch.",
                )
            )
        for key, value in DEFAULT_THRESHOLDS.items():
            if db.get(Setting, key) is None:
                db.add(Setting(key=key, value=str(value)))
        db.commit()
    finally:
        db.close()


def get_thresholds(db) -> dict[str, float]:
    values = DEFAULT_THRESHOLDS.copy()
    for row in db.scalars(select(Setting)).all():
        try:
            values[row.key] = float(row.value)
        except (TypeError, ValueError):
            pass
    return values


def create_event(db, session_id: int | None, level: str, kind: str, message: str, value=None, threshold=None):
    db.add(Event(session_id=session_id, level=level, kind=kind, message=message, value=value, threshold=threshold))


def evaluate_thresholds(db, session: MonitoringSession, metric: Metric, source_fps: float) -> None:
    t = get_thresholds(db)
    min_fps = max(1.0, source_fps * t["min_fps_ratio"])
    checks = [
        (metric.fps < min_fps, "warning", "low_fps", f"FPS обработки снизился до {metric.fps:.1f}", metric.fps, min_fps),
        (metric.latency_ms > t["max_latency_ms"], "warning", "high_latency", f"Задержка достигла {metric.latency_ms:.1f} мс", metric.latency_ms, t["max_latency_ms"]),
    ]
    if metric.cpu_percent is not None:
        checks.append((metric.cpu_percent > t["max_cpu_percent"], "warning", "high_cpu", f"Загрузка CPU достигла {metric.cpu_percent:.1f}%", metric.cpu_percent, t["max_cpu_percent"]))
    if metric.gpu_percent is not None:
        checks.append((metric.gpu_percent > t["max_gpu_percent"], "warning", "high_gpu", f"Загрузка GPU достигла {metric.gpu_percent:.1f}%", metric.gpu_percent, t["max_gpu_percent"]))
    if metric.ram_mb is not None:
        checks.append((metric.ram_mb > t["max_ram_mb"], "warning", "high_ram", f"Использование RAM достигло {metric.ram_mb:.0f} МБ", metric.ram_mb, t["max_ram_mb"]))
    if metric.vram_mb is not None:
        checks.append((metric.vram_mb > t["max_vram_mb"], "warning", "high_vram", f"Использование VRAM достигло {metric.vram_mb:.0f} МБ", metric.vram_mb, t["max_vram_mb"]))
    for condition, level, kind, message, value, threshold in checks:
        if condition and metric.frame_index % 30 == 0:
            create_event(db, session.id, level, kind, message, value, threshold)


def process_video_task(session_id: int, file_path: str, reference_path: str | None = None) -> None:
    """
    Обработка сеанса мониторинга.
    session_id — идентификатор сеанса в БД
    file_path — путь к исходному видеофайлу
    reference_path — путь к эталонному видеофайлу (необязательно)
    """
    db = SessionLocal()
    cap = None
    ref_cap = None
    writer = None
    try:
        session = db.get(MonitoringSession, session_id)
        if not session:
            return
        model = db.get(MLModel, session.model_id)
        if not model:
            session.status = "failed"
            session.note = "Модель не найдена"
            db.commit()
            return

        adapter = build_adapter(model.adapter)
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            raise RuntimeError("Не удалось открыть видеофайл")

        if reference_path:
            ref_cap = cv2.VideoCapture(reference_path)
            if not ref_cap.isOpened():
                ref_cap = None

        source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Создаём файл для записи обработанного ролика в формате MP4 (H.264)
        processed_path = UPLOAD_DIR / f"processed_{session_id}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        writer = cv2.VideoWriter(str(processed_path), fourcc, source_fps, (width, height))
        if not writer.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(processed_path), fourcc, source_fps, (width, height))

        session.source_fps = source_fps
        session.resolution = f"{width}x{height}"
        session.total_frames = total
        session.status = "running"
        session.started_at = datetime.utcnow()
        create_event(db, session.id, "info", "session_started", "Сеанс мониторинга запущен")
        db.commit()

        frame_idx = 0
        dropped = 0
        start_session = time.perf_counter()
        budget_ms = 1000.0 / max(source_fps, 1.0)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            reference_frame = None
            if ref_cap is not None:
                ref_ok, reference_frame = ref_cap.read()
                if not ref_ok:
                    reference_frame = None

            t0 = time.perf_counter()
            processed = adapter.process(frame)
            model_end = time.perf_counter()

            # Записываем обработанный кадр в файл
            writer.write(processed)

            if reference_frame is not None:
                psnr = calculate_psnr(reference_frame, processed)
                ssim = calculate_ssim(reference_frame, processed)
            else:
                psnr = calculate_psnr(frame, processed)
                ssim = calculate_ssim(frame, processed)

            snap = get_resource_snapshot()
            t1 = time.perf_counter()
            processing_ms = (model_end - t0) * 1000.0
            latency_ms = (t1 - t0) * 1000.0
            fps = 1000.0 / max(processing_ms, 0.001)
            if processing_ms > budget_ms:
                dropped += max(1, int(processing_ms // budget_ms) - 1)

            metric = Metric(
                session_id=session.id,
                frame_index=frame_idx,
                elapsed_s=time.perf_counter() - start_session,
                processing_ms=processing_ms,
                fps=fps,
                latency_ms=latency_ms,
                psnr=psnr,
                ssim=ssim,
                cpu_percent=snap.cpu_percent,
                gpu_percent=snap.gpu_percent,
                ram_mb=snap.ram_mb,
                vram_mb=snap.vram_mb,
            )
            db.add(metric)
            session.processed_frames = frame_idx
            session.dropped_frames = dropped
            evaluate_thresholds(db, session, metric, source_fps)
            if frame_idx % 10 == 0:
                db.commit()

        session.status = "completed"
        session.ended_at = datetime.utcnow()
        session.processed_frames = frame_idx
        session.dropped_frames = dropped
        session.processed_name = processed_path.name
        create_event(db, session.id, "info", "session_completed", f"Сеанс завершён: обработано {frame_idx} кадров")
        db.commit()
    except Exception as exc:
        session = db.get(MonitoringSession, session_id)
        if session:
            session.status = "failed"
            session.ended_at = datetime.utcnow()
            session.note = str(exc)
            create_event(db, session.id, "error", "processing_error", f"Ошибка обработки: {exc}")
            db.commit()
    finally:
        if cap is not None:
            cap.release()
        if ref_cap is not None:
            ref_cap.release()
        if writer is not None:
            writer.release()
        db.close()


def session_summary(db, session_id: int) -> dict:
    metrics = db.scalars(select(Metric).where(Metric.session_id == session_id).order_by(Metric.frame_index)).all()
    if not metrics:
        return {"count": 0}

    def avg(name: str):
        vals = [getattr(m, name) for m in metrics if getattr(m, name) is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    return {
        "count": len(metrics),
        "avg_fps": avg("fps"),
        "avg_processing_ms": avg("processing_ms"),
        "avg_latency_ms": avg("latency_ms"),
        "avg_psnr": avg("psnr"),
        "avg_ssim": avg("ssim"),
        "avg_cpu": avg("cpu_percent"),
        "avg_gpu": avg("gpu_percent"),
        "avg_ram_mb": avg("ram_mb"),
        "avg_vram_mb": avg("vram_mb"),
    }


def export_session_csv(db, session_id: int) -> str:
    """Экспорт результатов сеанса в CSV-формате для Excel."""
    session = db.get(MonitoringSession, session_id)
    if not session:
        return ""

    model = db.get(MLModel, session.model_id) if session.model_id else None
    metrics = db.scalars(
        select(Metric).where(Metric.session_id == session_id).order_by(Metric.frame_index)
    ).all()

    buf = io.StringIO()
    buf.write('\ufeff')
    writer = csv.writer(buf, delimiter=';')

    def fmt_num(value, decimals=2):
        if value is None:
            return "N/A"
        formatted = f"{value:.{decimals}f}"
        return formatted.replace('.', ',')

    writer.writerow(["ОТЧЕТ МОНИТОРИНГА"])
    writer.writerow([])
    writer.writerow(["Модель", model.name if model else "Неизвестна"])
    writer.writerow(["Версия", model.version if model else "-"])
    writer.writerow(["Фреймворк", model.framework if model else "-"])
    writer.writerow(["Исходный файл", session.source_name])
    if session.reference_name:
        writer.writerow(["Эталонный файл", session.reference_name])
    writer.writerow(["Разрешение", session.resolution])
    writer.writerow(["FPS источника", fmt_num(session.source_fps, 1)])
    writer.writerow(["Статус", session.status])
    writer.writerow(["Начало", session.started_at.strftime("%Y-%m-%d %H:%M:%S") if session.started_at else "-"])
    writer.writerow(["Окончание", session.ended_at.strftime("%Y-%m-%d %H:%M:%S") if session.ended_at else "-"])
    writer.writerow(["Всего кадров", str(session.total_frames)])
    writer.writerow(["Обработано", str(session.processed_frames)])
    writer.writerow(["Пропущено", str(session.dropped_frames)])
    writer.writerow([])

    writer.writerow(["ПОКАДРОВЫЕ МЕТРИКИ"])
    writer.writerow([])
    writer.writerow([
        "Кадр №", "Время (с)", "Обработка (мс)", "Производительность (кадр/с)",
        "Задержка (мс)", "PSNR (дБ)", "SSIM (0-1)", "CPU (%)", "GPU (%)", "RAM (МБ)", "VRAM (МБ)"
    ])

    for m in metrics:
        writer.writerow([
            str(m.frame_index),
            fmt_num(m.elapsed_s, 2),
            fmt_num(m.processing_ms, 2),
            fmt_num(m.fps, 1),
            fmt_num(m.latency_ms, 2),
            fmt_num(m.psnr, 2) if m.psnr is not None else "N/A",
            fmt_num(m.ssim, 3) if m.ssim is not None else "N/A",
            fmt_num(m.cpu_percent, 1) if m.cpu_percent is not None else "N/A",
            fmt_num(m.gpu_percent, 1) if m.gpu_percent is not None else "N/A",
            fmt_num(m.ram_mb, 1) if m.ram_mb is not None else "N/A",
            fmt_num(m.vram_mb, 1) if m.vram_mb is not None else "N/A",
        ])

    writer.writerow([])

    if metrics:
        writer.writerow(["СВОДНАЯ СТАТИСТИКА"])
        writer.writerow([])

        def calc_stats(name: str):
            vals = [getattr(m, name) for m in metrics if getattr(m, name) is not None]
            if not vals:
                return None, None, None
            return round(min(vals), 2), round(max(vals), 2), round(sum(vals) / len(vals), 2)

        stats = [
            ("Время обработки (мс)", "processing_ms"),
            ("Производительность (кадр/с)", "fps"),
            ("Задержка (мс)", "latency_ms"),
            ("PSNR (дБ)", "psnr"),
            ("SSIM", "ssim"),
            ("CPU (%)", "cpu_percent"),
            ("GPU (%)", "gpu_percent"),
            ("RAM (МБ)", "ram_mb"),
            ("VRAM (МБ)", "vram_mb"),
        ]

        writer.writerow(["Показатель", "Минимум", "Максимум", "Среднее"])
        for label, field in stats:
            min_val, max_val, avg_val = calc_stats(field)
            if min_val is not None:
                writer.writerow([label, fmt_num(min_val, 2), fmt_num(max_val, 2), fmt_num(avg_val, 2)])
            else:
                writer.writerow([label, "N/A", "N/A", "N/A"])

    return buf.getvalue()