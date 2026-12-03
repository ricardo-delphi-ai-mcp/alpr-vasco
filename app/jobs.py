from __future__ import annotations

import queue
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

from .db import DATA, execute, one, query, utcnow
from .engine import engine
from .plates import display_plate

VIDEOS = DATA / "videos"
UPLOADS = DATA / "uploads"
CROPS = DATA / "media" / "crops"
SNAPSHOTS = DATA / "media" / "snapshots"
ANNOTATED = DATA / "media" / "annotated"

TRACK_GAP = 4.0  # segundos sem ver a mesma placa para considerar uma nova passagem
ACCENT_BGR = (90, 245, 200)
PERSON_BGR = (242, 213, 89)      # ciano (#59d5f2)
WOMAN_BGR = (210, 154, 245)      # rosa (#f59ad2)
PERSON_UNKNOWN_BGR = (150, 150, 150)

QUEUE: "queue.Queue[str]" = queue.Queue()
_WORKER: threading.Thread | None = None


# --------------------------------------------------------------------------- #
# CRUD básico de jobs
# --------------------------------------------------------------------------- #

def create_job(
    kind: str,
    source: str,
    *,
    title: str | None = None,
    video_path: str | None = None,
    interval: float = 1.0,
    max_duration: float = 180.0,
    status: str = "queued",
) -> str:
    job_id = uuid.uuid4().hex[:10]
    execute(
        """INSERT INTO jobs
           (id, kind, source, title, status, progress, message, video_path,
            interval, max_duration, created_at)
           VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?)""",
        (
            job_id, kind, source, title or source, status,
            "Aguardando na fila" if status == "queued" else "Iniciando",
            video_path, interval, max_duration, utcnow(),
        ),
    )
    return job_id


def get_job(job_id: str) -> dict | None:
    return one("SELECT * FROM jobs WHERE id = ?", (job_id,))


def update_job(job_id: str, **fields) -> None:
    if not fields:
        return
    cols = ", ".join(f"{key} = ?" for key in fields)
    execute(f"UPDATE jobs SET {cols} WHERE id = ?", tuple(fields.values()) + (job_id,))


def enqueue(job_id: str) -> None:
    QUEUE.put(job_id)


def cancel_job(job_id: str) -> bool:
    job = get_job(job_id)
    if not job or job["status"] not in ("queued", "downloading", "processing"):
        return False
    update_job(
        job_id,
        status="canceled",
        message="Cancelado pelo usuário",
        finished_at=utcnow(),
    )
    return True


def delete_job(job_id: str) -> bool:
    job = get_job(job_id)
    if not job:
        return False
    if job["status"] in ("downloading", "processing"):
        return False

    for row in _query_files(job_id):
        _safe_unlink(row)
    if job.get("video_path"):
        _safe_unlink(Path(job["video_path"]))
    if job.get("annotated_file"):
        _safe_unlink(ANNOTATED / job["annotated_file"])
    execute("DELETE FROM jobs WHERE id = ?", (job_id,))
    return True


def _query_files(job_id: str) -> list[Path]:
    rows = query(
        "SELECT crop_file, snapshot_file FROM detections WHERE job_id = ?", (job_id,)
    )
    files: list[Path] = []
    for row in rows:
        if row["crop_file"]:
            files.append(CROPS / row["crop_file"])
        if row["snapshot_file"]:
            files.append(SNAPSHOTS / row["snapshot_file"])
    return files


# --------------------------------------------------------------------------- #
# Worker em background
# --------------------------------------------------------------------------- #

def start_worker() -> None:
    global _WORKER
    if _WORKER and _WORKER.is_alive():
        return
    _WORKER = threading.Thread(target=_worker_loop, name="alpr-worker", daemon=True)
    _WORKER.start()


def _worker_loop() -> None:
    while True:
        job_id = QUEUE.get()
        try:
            job = get_job(job_id)
            if not job or job["status"] == "canceled":
                continue
            if job["kind"] == "youtube":
                _run_youtube_job(job_id, job)
            elif job["kind"] == "video":
                _process_video(
                    job_id,
                    Path(job["video_path"]),
                    float(job["interval"] or 1.0),
                    float(job["max_duration"] or 180.0),
                    job.get("title") or "",
                )
        except Exception as exc:  # noqa: BLE001
            current = get_job(job_id)
            if current and current["status"] == "canceled":
                continue
            update_job(
                job_id,
                status="error",
                progress=1.0,
                message="Falha no processamento",
                error=str(exc)[:600],
                finished_at=utcnow(),
            )
        finally:
            QUEUE.task_done()


def _is_canceled(job_id: str) -> bool:
    row = one("SELECT status FROM jobs WHERE id = ?", (job_id,))
    return not row or row["status"] == "canceled"


# --------------------------------------------------------------------------- #
# YouTube
# --------------------------------------------------------------------------- #

def _run_youtube_job(job_id: str, job: dict) -> None:
    import yt_dlp

    update_job(
        job_id,
        status="downloading",
        progress=0.02,
        message="Baixando vídeo do YouTube...",
        started_at=utcnow(),
    )

    last = [0.0]

    def hook(data: dict) -> None:
        now = time.time()
        if now - last[0] < 0.6:
            return
        last[0] = now
        if data.get("status") != "downloading":
            return
        total = data.get("total_bytes") or data.get("total_bytes_estimate") or 0
        done = data.get("downloaded_bytes") or 0
        frac = (done / total) if total else 0.0
        update_job(
            job_id,
            progress=0.02 + 0.13 * frac,
            message=f"Baixando vídeo... {frac * 100:.0f}%",
        )

    opts = {
        "outtmpl": str(VIDEOS / f"{job_id}.%(ext)s"),
        "format": "bv*[ext=mp4][height<=720]/b[ext=mp4][height<=720]/bv*/b",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
        "retries": 3,
        "windowsfilenames": True,
    }

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(job["source"], download=True)
        path: Path | None = None
        for item in info.get("requested_downloads") or []:
            candidate = item.get("filepath")
            if candidate and Path(candidate).exists():
                path = Path(candidate)
                break
        if path is None:
            candidate = Path(ydl.prepare_filename(info))
            if candidate.exists():
                path = candidate
        if path is None:
            matches = sorted(VIDEOS.glob(f"{job_id}.*"))
            path = matches[0] if matches else None

    if path is None:
        raise RuntimeError("Download concluído, mas o arquivo de vídeo não foi encontrado.")
    if _is_canceled(job_id):
        _safe_unlink(path)
        return

    title = info.get("title") or job.get("title") or job["source"]
    update_job(
        job_id,
        title=title,
        video_path=str(path),
        duration=float(info.get("duration") or 0),
        status="processing",
        progress=0.15,
        message="Vídeo baixado. Iniciando análise...",
    )
    _process_video(
        job_id,
        path,
        float(job["interval"] or 1.0),
        float(job["max_duration"] or 180.0),
        title,
    )


# --------------------------------------------------------------------------- #
# Vídeo
# --------------------------------------------------------------------------- #

def _process_video(
    job_id: str,
    path: Path,
    interval: float,
    max_duration: float,
    title: str,
) -> None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("Não foi possível abrir o arquivo de vídeo.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total_frames / fps) if total_frames else 0.0
    limit = max(1.0, min(max_duration, duration or max_duration))
    total_samples = int(limit / interval) + 1

    update_job(
        job_id,
        status="processing",
        progress=0.15,
        message="Analisando quadros...",
        duration=duration,
        frames_total=total_samples,
        frames_done=0,
        title=title or (get_job(job_id) or {}).get("title"),
    )

    tracks: dict[str, dict] = {}
    next_t = 0.0
    index = 0
    last_progress = 0.0
    last_cancel_check = 0.0
    found = 0

    while True:
        now = time.time()
        if now - last_cancel_check > 1.0:
            last_cancel_check = now
            if _is_canceled(job_id):
                cap.release()
                return

        ok, frame = cap.read()
        if not ok:
            break
        t = index / fps
        if t > limit:
            break

        frame_h, frame_w = frame.shape[:2]
        if frame_w > 1280:
            frame = cv2.resize(frame, (1280, int(frame_h * 1280 / frame_w)))

        if t + 1e-6 >= next_t:
            for det in engine.predict(frame):
                if _handle_detection(job_id, frame, t, det, tracks):
                    found += 1
            next_t += interval

            if now - last_progress > 0.5:
                last_progress = now
                frac = min(1.0, t / limit)
                update_job(
                    job_id,
                    progress=0.15 + 0.85 * frac,
                    frames_done=min(total_samples, int(t / interval) + 1),
                    detections=found,
                    message=f"Analisando {t:.0f}s de {limit:.0f}s — {found} placa(s)",
                )
        index += 1

    cap.release()

    if _is_canceled(job_id):
        return

    total = one("SELECT COUNT(*) c FROM detections WHERE job_id = ?", (job_id,))["c"]
    update_job(
        job_id,
        status="done",
        progress=1.0,
        frames_done=total_samples,
        detections=total,
        message=f"{total} placa(s) detectada(s)" if total else "Nenhuma placa detectada",
        finished_at=utcnow(),
    )


def _handle_detection(
    job_id: str, frame: np.ndarray, t: float, det: dict, tracks: dict[str, dict]
) -> bool:
    plate = det["plate"]
    track = tracks.get(plate)

    if track is not None and t - track["last_seen"] <= TRACK_GAP:
        track["votes"] += 1
        track["last_seen"] = t
        if det["confidence"] > track["confidence"]:
            old_crop, old_snap = track["crop_file"], track["snapshot_file"]
            track["crop_file"] = _save_crop(job_id, frame, det["box"])
            track["snapshot_file"] = _save_snapshot(job_id, frame, det)
            track["confidence"] = det["confidence"]
            track["bbox"] = det["box"]
            execute(
                """UPDATE detections
                   SET confidence = ?, votes = ?, last_seen = ?, bbox = ?,
                       crop_file = ?, snapshot_file = ?
                   WHERE id = ?""",
                (
                    det["confidence"], track["votes"], t, _bbox_json(det["box"]),
                    track["crop_file"], track["snapshot_file"], track["id"],
                ),
            )
            _safe_unlink(CROPS / old_crop if old_crop else None)
            _safe_unlink(SNAPSHOTS / old_snap if old_snap else None)
        else:
            execute(
                "UPDATE detections SET votes = ?, last_seen = ? WHERE id = ?",
                (track["votes"], t, track["id"]),
            )
        return False

    crop_file = _save_crop(job_id, frame, det["box"])
    snapshot_file = _save_snapshot(job_id, frame, det)
    det_id = execute(
        """INSERT INTO detections
           (job_id, plate, plate_format, confidence, votes, first_seen, last_seen,
            bbox, crop_file, snapshot_file, created_at)
           VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?)""",
        (
            job_id, plate, det["format"], det["confidence"], t, t,
            _bbox_json(det["box"]), crop_file, snapshot_file, utcnow(),
        ),
    )
    tracks[plate] = {
        "id": det_id,
        "first_seen": t,
        "last_seen": t,
        "votes": 1,
        "confidence": det["confidence"],
        "crop_file": crop_file,
        "snapshot_file": snapshot_file,
        "bbox": det["box"],
    }
    return True


# --------------------------------------------------------------------------- #
# Imagem
# --------------------------------------------------------------------------- #

def process_image_job(job_id: str, path: Path) -> int:
    update_job(
        job_id,
        status="processing",
        progress=0.2,
        message="Analisando imagem...",
        started_at=utcnow(),
    )
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError("Formato de imagem não suportado.")

    h, w = image.shape[:2]
    scale = min(1.0, 1600 / max(w, h))
    if scale < 1.0:
        image = cv2.resize(image, (int(w * scale), int(h * scale)))

    detections = engine.predict(image)
    annotated = image.copy()
    for det in detections:
        crop_file = _save_crop(job_id, image, det["box"])
        snapshot_file = _save_snapshot(job_id, image, det)
        execute(
            """INSERT INTO detections
               (job_id, plate, plate_format, confidence, votes, first_seen, last_seen,
                bbox, crop_file, snapshot_file, created_at)
               VALUES (?, ?, ?, ?, 1, 0, 0, ?, ?, ?, ?)""",
            (
                job_id, det["plate"], det["format"], det["confidence"],
                _bbox_json(det["box"]), crop_file, snapshot_file, utcnow(),
            ),
        )
        _draw_detection(annotated, det)

    annotated_file = f"{job_id}.jpg"
    cv2.imwrite(str(ANNOTATED / annotated_file), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])

    total = len(detections)
    update_job(
        job_id,
        status="done",
        progress=1.0,
        annotated_file=annotated_file,
        detections=total,
        frames_total=1,
        frames_done=1,
        duration=0,
        message=f"{total} placa(s) detectada(s)" if total else "Nenhuma placa detectada",
        finished_at=utcnow(),
    )
    return total


# --------------------------------------------------------------------------- #
# Utilitários de imagem
# --------------------------------------------------------------------------- #

def _save_crop(job_id: str, frame: np.ndarray, box: tuple[int, int, int, int]) -> str:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    pad_x = max(4, int((x2 - x1) * 0.12))
    pad_y = max(3, int((y2 - y1) * 0.18))
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        crop = frame[max(0, box[1]):box[3], max(0, box[0]):box[2]]
    if crop.shape[1] > 480:
        ratio = 480 / crop.shape[1]
        crop = cv2.resize(crop, (480, max(1, int(crop.shape[0] * ratio))))
    name = f"{job_id}_{uuid.uuid4().hex[:8]}.jpg"
    cv2.imwrite(str(CROPS / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return name


def _save_snapshot(job_id: str, frame: np.ndarray, det: dict) -> str:
    snapshot = frame.copy()
    _draw_detection(snapshot, det)
    h, w = snapshot.shape[:2]
    if w > 1000:
        snapshot = cv2.resize(snapshot, (1000, int(h * 1000 / w)))
    name = f"{job_id}_{uuid.uuid4().hex[:8]}.jpg"
    cv2.imwrite(str(SNAPSHOTS / name), snapshot, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return name


def _draw_detection(image: np.ndarray, det: dict) -> None:
    x1, y1, x2, y2 = det["box"]
    cv2.rectangle(image, (x1, y1), (x2, y2), ACCENT_BGR, 2)
    label = f"{display_plate(det['plate'])}  {det['confidence'] * 100:.0f}%"
    scale = max(0.5, min(1.0, image.shape[1] / 1400))
    thickness = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    ty = y1 - 8 if y1 - th - 12 > 0 else y2 + th + 8
    cv2.rectangle(
        image,
        (x1, ty - th - 6),
        (x1 + tw + 10, ty + base + 2),
        ACCENT_BGR,
        -1,
    )
    cv2.putText(
        image, label, (x1 + 5, ty),
        cv2.FONT_HERSHEY_SIMPLEX, scale, (15, 22, 10), thickness, cv2.LINE_AA,
    )


def _draw_person(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    label: str,
    gender: str | None,
) -> None:
    x1, y1, x2, y2 = box
    if gender == "men":
        color = PERSON_BGR
    elif gender == "women":
        color = WOMAN_BGR
    else:
        color = PERSON_UNKNOWN_BGR
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    scale = max(0.42, min(0.68, image.shape[1] / 1600))
    thickness = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    ty = y1 - 7 if y1 - th - 10 > 0 else y1 + th + 8
    cv2.rectangle(
        image,
        (x1, ty - th - 5),
        (x1 + tw + 9, ty + base + 2),
        color,
        -1,
    )
    text_color = (18, 24, 12) if gender in ("men", "women") else (12, 14, 16)
    cv2.putText(
        image, label, (x1 + 4, ty),
        cv2.FONT_HERSHEY_SIMPLEX, scale, text_color, thickness, cv2.LINE_AA,
    )


def _bbox_json(box: tuple[int, int, int, int]) -> str:
    return f"[{box[0]}, {box[1]}, {box[2]}, {box[3]}]"


def _safe_unlink(path: Path | str | None) -> None:
    if not path:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass
