from __future__ import annotations

import csv
import io
import json
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import gpu, jobs
from .db import DATA, execute, init_db, one, query, utcnow
from .engine import engine
from .live import live
from .plates import display_plate, format_br, normalize

STATIC = Path(__file__).resolve().parent / "static"
MAX_IMAGE = 25 * 1024 * 1024
MAX_VIDEO = 500 * 1024 * 1024
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

DET_SELECT = """
SELECT d.*, j.title AS job_title, j.kind AS job_kind, j.source AS job_source,
       a.label AS allow_label
FROM detections d
LEFT JOIN jobs j ON j.id = d.job_id
LEFT JOIN allowlist a ON a.plate = d.plate
"""


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    execute(
        """UPDATE jobs
           SET status = 'error', progress = 1.0,
               message = 'Interrompido pelo servidor',
               error = 'O servidor foi reiniciado antes de concluir.',
               finished_at = ?
           WHERE status IN ('queued', 'downloading', 'processing')""",
        (utcnow(),),
    )
    jobs.start_worker()
    threading.Thread(target=engine.warmup, name="alpr-warmup", daemon=True).start()
    yield
    live.stop()


app = FastAPI(title="VASCO", version="1.0.0", lifespan=lifespan)


# --------------------------------------------------------------------------- #
# Serialização
# --------------------------------------------------------------------------- #

def serialize_detection(row: dict) -> dict:
    crop = row.get("crop_file")
    snap = row.get("snapshot_file")
    return {
        "id": row["id"],
        "job_id": row["job_id"],
        "plate": row["plate"],
        "plate_format": row.get("plate_format") or "outro",
        "confidence": round(float(row["confidence"]), 4),
        "votes": row.get("votes") or 1,
        "first_seen": round(float(row.get("first_seen") or 0), 2),
        "last_seen": round(float(row.get("last_seen") or 0), 2),
        "bbox": json.loads(row["bbox"]) if row.get("bbox") else None,
        "crop_url": f"/media/crops/{crop}" if crop else None,
        "snapshot_url": f"/media/snapshots/{snap}" if snap else None,
        "note": row.get("note") or "",
        "reviewed": bool(row.get("reviewed")),
        "created_at": row["created_at"],
        "job_title": row.get("job_title"),
        "job_kind": row.get("job_kind"),
        "job_source": row.get("job_source"),
        "allowed": row.get("allow_label") is not None,
        "allow_label": row.get("allow_label"),
    }


def serialize_job(job: dict) -> dict:
    annotated = job.get("annotated_file")
    return {
        "id": job["id"],
        "kind": job["kind"],
        "source": job.get("source"),
        "title": job.get("title"),
        "status": job["status"],
        "progress": round(float(job.get("progress") or 0), 4),
        "message": job.get("message"),
        "duration": job.get("duration"),
        "interval": job.get("interval"),
        "max_duration": job.get("max_duration"),
        "frames_total": job.get("frames_total") or 0,
        "frames_done": job.get("frames_done") or 0,
        "detections": job.get("detections") or 0,
        "error": job.get("error"),
        "created_at": job.get("created_at"),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "annotated_url": f"/media/annotated/{annotated}" if annotated else None,
    }


# --------------------------------------------------------------------------- #
# Estatísticas
# --------------------------------------------------------------------------- #

@app.get("/api/stats")
def stats() -> dict:
    now_local = datetime.now().astimezone()
    start_local = (now_local - timedelta(hours=11)).replace(
        minute=0, second=0, microsecond=0
    )
    start_utc = start_local.astimezone(timezone.utc).isoformat(timespec="seconds")
    today_local = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
    today_utc = today_local.astimezone(timezone.utc).isoformat(timespec="seconds")

    total = one("SELECT COUNT(*) c FROM detections")["c"]
    unique = one("SELECT COUNT(DISTINCT plate) c FROM detections")["c"]
    avg_row = one("SELECT AVG(confidence) a FROM detections")
    avg_conf = float(avg_row["a"] or 0) if avg_row else 0.0
    jobs_done = one("SELECT COUNT(*) c FROM jobs WHERE status = 'done'")["c"]
    videos = one(
        "SELECT COUNT(*) c FROM jobs WHERE status = 'done' AND kind IN ('youtube','video')"
    )["c"]
    allowed = one(
        "SELECT COUNT(*) c FROM detections d JOIN allowlist a ON a.plate = d.plate"
    )["c"]
    today = one(
        "SELECT COUNT(*) c FROM detections WHERE created_at >= ?", (today_utc,)
    )["c"]
    active = one(
        "SELECT COUNT(*) c FROM jobs WHERE status IN ('queued','downloading','processing')"
    )["c"]

    buckets = one(
        """SELECT
             SUM(CASE WHEN confidence >= 0.90 THEN 1 ELSE 0 END) alta,
             SUM(CASE WHEN confidence >= 0.75 AND confidence < 0.90 THEN 1 ELSE 0 END) media,
             SUM(CASE WHEN confidence >= 0.60 AND confidence < 0.75 THEN 1 ELSE 0 END) baixa,
             SUM(CASE WHEN confidence < 0.60 THEN 1 ELSE 0 END) critica
           FROM detections"""
    ) or {}
    bucket_list = [
        {"key": "alta", "label": "Alta · ≥ 90%", "count": buckets.get("alta") or 0, "color": "#41d99b"},
        {"key": "media", "label": "Boa · 75–89%", "count": buckets.get("media") or 0, "color": "#c8f55a"},
        {"key": "baixa", "label": "Média · 60–74%", "count": buckets.get("baixa") or 0, "color": "#f5c451"},
        {"key": "critica", "label": "Baixa · < 60%", "count": buckets.get("critica") or 0, "color": "#ff6b7a"},
    ]

    hourly = []
    for i in range(12):
        start = start_local + timedelta(hours=i)
        hourly.append({"label": start.strftime("%Hh"), "start": start, "count": 0})
    rows = query(
        "SELECT created_at FROM detections WHERE created_at >= ?", (start_utc,)
    )
    for row in rows:
        dt = datetime.fromisoformat(row["created_at"]).astimezone()
        for bucket in hourly:
            if bucket["start"] <= dt < bucket["start"] + timedelta(hours=1):
                bucket["count"] += 1
                break

    top = query(
        """SELECT plate, COUNT(*) n FROM detections
           GROUP BY plate ORDER BY n DESC, MAX(created_at) DESC LIMIT 6"""
    )

    recent = query(DET_SELECT + " ORDER BY d.id DESC LIMIT 8")

    return {
        "total": total,
        "unique": unique,
        "avg_confidence": round(avg_conf, 4),
        "jobs_done": jobs_done,
        "videos": videos,
        "allowed": allowed,
        "today": today,
        "active_jobs": active,
        "hourly": [{"label": h["label"], "count": h["count"]} for h in hourly],
        "buckets": bucket_list,
        "top": [{"plate": r["plate"], "count": r["n"]} for r in top],
        "recent": [serialize_detection(r) for r in recent],
    }


# --------------------------------------------------------------------------- #
# Detecções
# --------------------------------------------------------------------------- #

@app.get("/api/detections")
def list_detections(
    plate: str = "",
    job_id: str = "",
    allowed: bool = False,
    limit: int = Query(12, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> dict:
    where: list[str] = []
    params: list = []
    plate = normalize(plate)
    if plate:
        where.append("d.plate LIKE ?")
        params.append(f"%{plate}%")
    if job_id:
        where.append("d.job_id = ?")
        params.append(job_id)
    if allowed:
        where.append("a.plate IS NOT NULL")

    clause = (" WHERE " + " AND ".join(where)) if where else ""
    total = one(
        "SELECT COUNT(*) c FROM detections d "
        "LEFT JOIN allowlist a ON a.plate = d.plate" + clause,
        tuple(params),
    )["c"]
    rows = query(
        DET_SELECT + clause + " ORDER BY d.id DESC LIMIT ? OFFSET ?",
        tuple(params) + (limit, offset),
    )
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [serialize_detection(r) for r in rows],
    }


@app.get("/api/detections/export.csv")
def export_detections(
    plate: str = "", job_id: str = "", allowed: bool = False
) -> Response:
    where: list[str] = []
    params: list = []
    plate = normalize(plate)
    if plate:
        where.append("d.plate LIKE ?")
        params.append(f"%{plate}%")
    if job_id:
        where.append("d.job_id = ?")
        params.append(job_id)
    if allowed:
        where.append("a.plate IS NOT NULL")
    clause = (" WHERE " + " AND ".join(where)) if where else ""

    rows = query(DET_SELECT + clause + " ORDER BY d.id DESC", tuple(params))
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";")
    writer.writerow([
        "Placa", "Formato", "Confianca", "Votos", "Origem", "Processamento",
        "Video (s)", "Criado em", "Autorizado", "Observacao",
    ])
    for row in rows:
        writer.writerow([
            display_plate(row["plate"]),
            row.get("plate_format") or "",
            f"{float(row['confidence']):.3f}",
            row.get("votes") or 1,
            row.get("job_kind") or "",
            row.get("job_title") or "",
            f"{float(row.get('first_seen') or 0):.1f}",
            row.get("created_at") or "",
            "sim" if row.get("allow_label") else "nao",
            (row.get("note") or "").replace("\n", " "),
        ])

    body = "\ufeff" + buffer.getvalue()
    return Response(
        content=body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="deteccoes.csv"'},
    )


@app.get("/api/detections/{detection_id}")
def get_detection(detection_id: int) -> dict:
    row = one(DET_SELECT + " WHERE d.id = ?", (detection_id,))
    if not row:
        raise HTTPException(404, "Detecção não encontrada")
    return serialize_detection(row)


class DetectionPatch(BaseModel):
    note: str | None = None
    reviewed: bool | None = None


@app.patch("/api/detections/{detection_id}")
def patch_detection(detection_id: int, body: DetectionPatch) -> dict:
    fields: dict = {}
    if body.note is not None:
        fields["note"] = body.note[:1000]
    if body.reviewed is not None:
        fields["reviewed"] = 1 if body.reviewed else 0
    if fields:
        cols = ", ".join(f"{k} = ?" for k in fields)
        execute(
            f"UPDATE detections SET {cols} WHERE id = ?",
            tuple(fields.values()) + (detection_id,),
        )
    return get_detection(detection_id)


@app.delete("/api/detections/{detection_id}")
def delete_detection(detection_id: int) -> dict:
    row = one("SELECT crop_file, snapshot_file FROM detections WHERE id = ?", (detection_id,))
    if not row:
        raise HTTPException(404, "Detecção não encontrada")
    for key, folder in (
        ("crop_file", DATA / "media" / "crops"),
        ("snapshot_file", DATA / "media" / "snapshots"),
    ):
        if row.get(key):
            try:
                (folder / row[key]).unlink(missing_ok=True)
            except OSError:
                pass
    execute("DELETE FROM detections WHERE id = ?", (detection_id,))
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Jobs
# --------------------------------------------------------------------------- #

@app.get("/api/jobs")
def list_jobs(limit: int = Query(30, ge=1, le=100)) -> dict:
    rows = query("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,))
    return {"items": [serialize_job(r) for r in rows]}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(404, "Processamento não encontrado")
    dets = query(DET_SELECT + " WHERE d.job_id = ? ORDER BY d.id DESC", (job_id,))
    data = serialize_job(job)
    data["items"] = [serialize_detection(r) for r in dets]
    return data


class YoutubeRequest(BaseModel):
    url: str = Field(min_length=8, max_length=500)
    interval: float = Field(1.0, ge=0.5, le=10.0)
    max_duration: float = Field(180.0, ge=10.0, le=3600.0)


@app.post("/api/jobs/youtube")
def create_youtube_job(body: YoutubeRequest) -> dict:
    url = body.url.strip()
    if not url.startswith(("http://", "https://")):
        raise HTTPException(400, "Informe uma URL válida do YouTube")
    job_id = jobs.create_job(
        "youtube",
        url,
        title="Vídeo do YouTube",
        interval=body.interval,
        max_duration=body.max_duration,
    )
    jobs.enqueue(job_id)
    return serialize_job(jobs.get_job(job_id))


@app.post("/api/jobs/upload")
async def upload_job(
    file: UploadFile = File(...),
    interval: float = Form(1.0),
    max_duration: float = Form(180.0),
) -> dict:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in IMAGE_EXT | VIDEO_EXT:
        raise HTTPException(400, "Formato não suportado. Use JPG, PNG, WEBP, MP4, MOV ou MKV.")
    is_image = suffix in IMAGE_EXT
    limit = MAX_IMAGE if is_image else MAX_VIDEO

    path = DATA / "uploads" / f"{uuid.uuid4().hex}{suffix}"
    size = 0
    try:
        with path.open("wb") as handle:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(
                        413,
                        f"Arquivo muito grande (limite de {limit // (1024 * 1024)} MB).",
                    )
                handle.write(chunk)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    if size == 0:
        path.unlink(missing_ok=True)
        raise HTTPException(400, "Arquivo vazio.")

    interval = min(10.0, max(0.5, float(interval)))
    max_duration = min(3600.0, max(10.0, float(max_duration)))

    if is_image:
        job_id = jobs.create_job(
            "image",
            file.filename or path.name,
            title=file.filename or path.name,
            video_path=str(path),
            status="processing",
            interval=1.0,
            max_duration=0.0,
        )
        try:
            await run_in_threadpool(jobs.process_image_job, job_id, path)
        except Exception as exc:  # noqa: BLE001
            jobs.update_job(
                job_id,
                status="error",
                progress=1.0,
                message="Falha ao analisar a imagem",
                error=str(exc)[:500],
                finished_at=utcnow(),
            )
        return get_job(job_id)

    job_id = jobs.create_job(
        "video",
        file.filename or path.name,
        title=file.filename or path.name,
        video_path=str(path),
        interval=interval,
        max_duration=max_duration,
    )
    jobs.enqueue(job_id)
    return serialize_job(jobs.get_job(job_id))


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    job = jobs.get_job(job_id)
    if job and job["kind"] == "live":
        live.stop()
        return {"ok": True}
    if not jobs.cancel_job(job_id):
        raise HTTPException(409, "Este processamento não pode ser cancelado")
    return {"ok": True}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict:
    if not jobs.delete_job(job_id):
        raise HTTPException(409, "Cancele e aguarde a parada antes de remover este processamento")
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Ao vivo
# --------------------------------------------------------------------------- #

class LiveStartRequest(BaseModel):
    source: str = Field(pattern="^(webcam|url|file)$")
    value: str = Field("", max_length=1000)
    interval: float = Field(0.2, ge=0.08, le=2.0)
    min_conf: float = Field(0.45, ge=0.2, le=0.95)
    detect_plates: bool = True
    detect_people: bool = True
    detect_gender: bool = True


class LiveOptionsRequest(BaseModel):
    detect_plates: bool | None = None
    detect_people: bool | None = None
    detect_gender: bool | None = None


@app.post("/api/live/start")
def start_live(body: LiveStartRequest) -> dict:
    try:
        return live.start(
            body.source,
            body.value,
            body.interval,
            body.min_conf,
            body.detect_plates,
            body.detect_people,
            body.detect_gender,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/api/live/options")
def live_options(body: LiveOptionsRequest) -> dict:
    return live.set_options(
        body.detect_plates, body.detect_people, body.detect_gender
    )


@app.post("/api/live/stop")
def stop_live() -> dict:
    return live.stop()


@app.get("/api/live/status")
def live_status() -> dict:
    return live.status()


@app.get("/api/live/stream")
def live_stream(
    w: int = 854,
    q: int = 70,
    fps: float = 12.0,
) -> StreamingResponse:
    if not live.is_active():
        raise HTTPException(409, "Nenhuma transmissão ativa")
    return StreamingResponse(
        live.mjpeg(width=w, quality=q, fps=fps),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/live/frame")
def live_frame(w: int = 854, q: int = 70) -> Response:
    if not live.is_active():
        raise HTTPException(409, "Nenhuma transmissão ativa")
    jpeg = live.frame(width=w, quality=q)
    if jpeg is None:
        raise HTTPException(404, "Nenhum quadro disponível ainda")
    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
    )


@app.get("/api/live/cameras")
def live_cameras() -> dict:
    return {"items": live.list_cameras()}


@app.get("/api/live/videos")
def live_videos() -> dict:
    return {"items": live.list_videos()}


# --------------------------------------------------------------------------- #
# Lista de acesso
# --------------------------------------------------------------------------- #

@app.get("/api/allowlist")
def list_allowlist() -> dict:
    rows = query("SELECT * FROM allowlist ORDER BY created_at DESC")
    return {"items": rows}


class AllowRequest(BaseModel):
    plate: str = Field(min_length=4, max_length=12)
    label: str = Field("", max_length=120)


@app.post("/api/allowlist")
def add_allow(body: AllowRequest) -> dict:
    plate, _ = format_br(body.plate)
    if not (5 <= len(plate) <= 8):
        raise HTTPException(400, "Placa inválida")
    execute(
        """INSERT INTO allowlist (plate, label, created_at) VALUES (?, ?, ?)
           ON CONFLICT(plate) DO UPDATE SET label = excluded.label""",
        (plate, body.label.strip(), utcnow()),
    )
    return {"ok": True, "plate": plate}


@app.delete("/api/allowlist/{plate}")
def remove_allow(plate: str) -> dict:
    plate = normalize(plate)
    execute("DELETE FROM allowlist WHERE plate = ?", (plate,))
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Infra
# --------------------------------------------------------------------------- #

@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "engine": engine.ready,
        "device": gpu.device_label(),
        "time": utcnow(),
    }


app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/media", StaticFiles(directory=DATA / "media"), name="media")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
