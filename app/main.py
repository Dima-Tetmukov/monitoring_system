from __future__ import annotations

import json
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import desc, select
from sqlalchemy.orm import Session, selectinload

from .config import BASE_DIR, UPLOAD_DIR
from .db import Base, engine, get_db
from .models import Event, MLModel, Metric, MonitoringSession, Setting
from .services import export_session_csv, get_thresholds, initialize_defaults, process_video_task, session_summary

@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    initialize_defaults()
    yield


app = FastAPI(
    title="Система мониторинга интеллектуальных моделей",
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "app" / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "app" / "templates")

STATUS_LABELS = {
    "queued": "в очереди",
    "running": "выполняется",
    "completed": "завершён",
    "failed": "ошибка",
}
EVENT_KIND_LABELS = {
    "session_started": "Сеанс запущен",
    "session_completed": "Сеанс завершён",
    "low_fps": "Снижение FPS",
    "high_latency": "Превышение задержки",
    "high_cpu": "Высокая загрузка CPU",
    "high_gpu": "Высокая загрузка GPU",
    "high_ram": "Высокое использование RAM",
    "high_vram": "Высокое использование видеопамяти",
    "processing_error": "Ошибка обработки",
}
LEVEL_LABELS = {
    "info": "информация",
    "warning": "предупреждение",
    "error": "ошибка",
}
ADAPTER_LABELS = {
    "identity": "Без изменения кадра",
    "cv_enhance": "Обработка OpenCV",
    "torch_processing": "Нейросетевая обработка",
}
FRAMEWORK_LABELS = {
    "Internal": "Встроенный",
    "OpenCV": "OpenCV",
    "PyTorch": "PyTorch",
}

templates.env.globals.update(
    status_label=lambda value: STATUS_LABELS.get(value, value),
    event_kind_label=lambda value: EVENT_KIND_LABELS.get(value, value),
    level_label=lambda value: LEVEL_LABELS.get(value, value),
    adapter_label=lambda value: ADAPTER_LABELS.get(value, value),
    framework_label=lambda value: FRAMEWORK_LABELS.get(value, value),
)


def render(request: Request, name: str, **context):
    context.update({"request": request})
    return templates.TemplateResponse(request=request, name=name, context=context)


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request, db: Session = Depends(get_db)):
    sessions = db.scalars(
        select(MonitoringSession)
        .options(selectinload(MonitoringSession.model))
        .order_by(desc(MonitoringSession.id))
        .limit(8)
    ).all()
    latest = sessions[0] if sessions else None
    summary = session_summary(db, latest.id) if latest else {}
    events = db.scalars(select(Event).order_by(desc(Event.id)).limit(8)).all()
    models = db.scalars(select(MLModel).where(MLModel.active.is_(True)).order_by(MLModel.name)).all()
    return render(request, "dashboard.html", sessions=sessions, latest=latest, summary=summary, events=events, models=models)


@app.get("/sessions", response_class=HTMLResponse)
def sessions_page(request: Request, db: Session = Depends(get_db)):
    sessions = db.scalars(
        select(MonitoringSession)
        .options(selectinload(MonitoringSession.model))
        .order_by(desc(MonitoringSession.id))
    ).all()
    models = db.scalars(select(MLModel).where(MLModel.active.is_(True)).order_by(MLModel.name)).all()
    return render(request, "sessions.html", sessions=sessions, models=models)


@app.post("/sessions/start")
async def start_session(
    background_tasks: BackgroundTasks,
    model_id: int = Form(...),
    video: UploadFile = File(...),
    reference: UploadFile = File(None),
    db: Session = Depends(get_db)
):
    """Создание нового сеанса мониторинга с поддержкой эталонного видеофайла."""
    model = db.get(MLModel, model_id)
    if not model or not model.active:
        raise HTTPException(status_code=404, detail="Модель не найдена")

    # Сохраняем исходный видеофайл
    suffix = Path(video.filename or "video.mp4").suffix.lower() or ".mp4"
    target = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    with target.open("wb") as out:
        shutil.copyfileobj(video.file, out)

    # Сохраняем эталонный файл, если он загружен
    reference_path = None
    if reference and reference.filename:
        ref_suffix = Path(reference.filename).suffix.lower() or ".mp4"
        # Формат имени: UUID_оригинальное_имя.mp4
        reference_path = UPLOAD_DIR / f"{uuid.uuid4().hex}_{reference.filename}"
        with reference_path.open("wb") as out:
            shutil.copyfileobj(reference.file, out)

    # Создаём запись сеанса — сохраняем оригинальное имя файла
    session = MonitoringSession(
        model_id=model.id,
        source_name=video.filename or target.name,
        reference_name=reference.filename if reference and reference.filename else None,
        status="queued"
    )
    db.add(session)
    db.commit()
    db.refresh(session)

    # Запускаем обработку в фоновом потоке
    background_tasks.add_task(
        process_video_task,
        session.id,
        str(target),
        str(reference_path) if reference_path else None
    )
    return RedirectResponse(url=f"/sessions/{session.id}", status_code=303)


@app.get("/sessions/{session_id}", response_class=HTMLResponse)
def session_detail(session_id: int, request: Request, db: Session = Depends(get_db)):
    session = db.scalar(
        select(MonitoringSession)
        .options(selectinload(MonitoringSession.model))
        .where(MonitoringSession.id == session_id)
    )
    if not session:
        raise HTTPException(status_code=404, detail="Сеанс не найден")
    events = db.scalars(select(Event).where(Event.session_id == session_id).order_by(desc(Event.id)).limit(50)).all()
    summary = session_summary(db, session_id)
    return render(request, "session_detail.html", session=session, events=events, summary=summary)


@app.get("/sessions/{session_id}/preview", response_class=HTMLResponse)
def preview_session(session_id: int, request: Request, db: Session = Depends(get_db)):
    """Страница предпросмотра: эталонный и обработанный ролики."""
    session = db.scalar(
        select(MonitoringSession)
        .options(selectinload(MonitoringSession.model))
        .where(MonitoringSession.id == session_id)
    )
    if not session:
        raise HTTPException(status_code=404, detail="Сеанс не найден")

    # Проверяем наличие файлов (ищем по окончанию имени для эталона)
    source_exists = (UPLOAD_DIR / session.source_name).exists()
    processed_exists = (UPLOAD_DIR / session.processed_name).exists() if session.processed_name else False

    # Для эталона ищем файл, который заканчивается на сохранённое имя
    reference_exists = False
    if session.reference_name:
        for file in UPLOAD_DIR.iterdir():
            if file.name.endswith(session.reference_name):
                reference_exists = True
                break

    return render(
        request,
        "preview.html",
        session=session,
        reference_exists=reference_exists,
        processed_exists=processed_exists,
    )


@app.get("/files/{filename}")
def get_file(filename: str):
    """Отдача видеофайла для просмотра в браузере."""
    # Ищем файл, который заканчивается на запрошенное имя
    for file in UPLOAD_DIR.iterdir():
        if file.name.endswith(filename) or file.name == filename:
            return FileResponse(file, media_type="video/mp4", filename=file.name)
    raise HTTPException(status_code=404, detail="Файл не найден")


@app.get("/models", response_class=HTMLResponse)
def models_page(request: Request, db: Session = Depends(get_db)):
    models = db.scalars(select(MLModel).order_by(desc(MLModel.id))).all()
    return render(request, "models.html", models=models)


@app.post("/models")
def add_model(name: str = Form(...), version: str = Form("1.0"), framework: str = Form("PyTorch"), adapter: str = Form("identity"), description: str = Form(""), db: Session = Depends(get_db)):
    if adapter not in {"identity", "cv_enhance", "torch_processing"}:
        raise HTTPException(status_code=400, detail="Неизвестный адаптер")
    db.add(MLModel(name=name, version=version, framework=framework, adapter=adapter, description=description, active=True))
    db.commit()
    return RedirectResponse(url="/models", status_code=303)


@app.post("/models/{model_id}/toggle")
def toggle_model(model_id: int, db: Session = Depends(get_db)):
    model = db.get(MLModel, model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Модель не найдена")
    model.active = not model.active
    db.commit()
    return RedirectResponse(url="/models", status_code=303)


@app.get("/events", response_class=HTMLResponse)
def events_page(request: Request, db: Session = Depends(get_db)):
    events = db.scalars(select(Event).order_by(desc(Event.id)).limit(500)).all()
    return render(request, "events.html", events=events)


@app.get("/settings", response_class=HTMLResponse)
def settings_page(request: Request, db: Session = Depends(get_db)):
    return render(request, "settings.html", thresholds=get_thresholds(db))


@app.post("/settings")
def update_settings(
    min_fps_ratio: float = Form(...), max_latency_ms: float = Form(...), max_cpu_percent: float = Form(...),
    max_gpu_percent: float = Form(...), max_ram_mb: float = Form(...), max_vram_mb: float = Form(...),
    db: Session = Depends(get_db),
):
    values = locals().copy()
    values.pop("db")
    for key, value in values.items():
        setting = db.get(Setting, key)
        if setting:
            setting.value = str(value)
        else:
            db.add(Setting(key=key, value=str(value)))
    db.commit()
    return RedirectResponse(url="/settings", status_code=303)


@app.get("/api/sessions/{session_id}")
def api_session(session_id: int, db: Session = Depends(get_db)):
    session = db.get(MonitoringSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Сеанс не найден")
    return {
        "id": session.id,
        "status": session.status,
        "source_name": session.source_name,
        "source_fps": session.source_fps,
        "resolution": session.resolution,
        "processed_frames": session.processed_frames,
        "total_frames": session.total_frames,
        "dropped_frames": session.dropped_frames,
        "model": {"name": session.model.name, "version": session.model.version},
        "summary": session_summary(db, session_id),
    }


@app.get("/api/sessions/{session_id}/metrics")
def api_metrics(session_id: int, limit: int = 400, db: Session = Depends(get_db)):
    rows = db.scalars(select(Metric).where(Metric.session_id == session_id).order_by(desc(Metric.frame_index)).limit(min(max(limit, 1), 2000))).all()
    rows = list(reversed(rows))
    return [
        {
            "frame": m.frame_index,
            "elapsed_s": round(m.elapsed_s, 3),
            "processing_ms": round(m.processing_ms, 3),
            "fps": round(m.fps, 2),
            "latency_ms": round(m.latency_ms, 3),
            "psnr": None if m.psnr is None else round(m.psnr, 3),
            "ssim": None if m.ssim is None else round(m.ssim, 4),
            "cpu": m.cpu_percent,
            "gpu": m.gpu_percent,
            "ram_mb": None if m.ram_mb is None else round(m.ram_mb, 2),
            "vram_mb": None if m.vram_mb is None else round(m.vram_mb, 2),
        }
        for m in rows
    ]


@app.get("/api/sessions/{session_id}/export.csv")
def export_csv(session_id: int, db: Session = Depends(get_db)):
    session = db.get(MonitoringSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Сеанс не найден")
    content = export_session_csv(db, session_id)
    return Response(content=content, media_type="text/csv; charset=utf-8", headers={"Content-Disposition": f'attachment; filename="session_{session_id}.csv"'})


@app.get("/health")
def health():
    return JSONResponse({"status": "ok"})