"""Transmissão ao vivo: captura contínua, inferência e gravação em tempo real."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from . import jobs
from .db import DATA, execute, one, query, utcnow
from .engine import engine
from .people import people_engine

VIDEOS = DATA / "videos"
UPLOADS = DATA / "uploads"
CROPS = DATA / "media" / "crops"
SNAPSHOTS = DATA / "media" / "snapshots"

LIVE_GAP = 6.0          # segundos sem ver a placa para abrir uma nova passagem
ACTIVE_WINDOW = 4.0     # segundos que a placa continua listada "na cena"
MAX_EVENTS = 24
MAX_WIDTH = 1024        # largura de exibição/inferência
PEOPLE_INTERVAL = 1.0   # segundos entre detecções de pessoas
GENDER_INTERVAL = 1.5   # segundos entre estimativas de gênero
PEOPLE_ACTIVE = 2.5     # segundos que uma pessoa continua "na cena"
PEOPLE_TRACK_GAP = 8.0  # segundos sem ver a pessoa para encerrar a trajetória
YOUTUBE_RE = re.compile(r"(youtube\.com|youtu\.be)", re.IGNORECASE)
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #

def _plate_distance(a: str, b: str) -> int:
    """Distância de edição entre duas leituras (para agrupar ruído de OCR)."""
    if a == b:
        return 0
    if len(a) >= 4 and len(b) >= 4 and (a.startswith(b) or b.startswith(a)):
        return 1
    if abs(len(a) - len(b)) > 1:
        return 99
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (char_a != char_b),
                )
            )
        previous = current
    return previous[-1]


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Interseção sobre união entre duas caixas (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def _resolve_file(value: str) -> Path:
    value = (value or "").strip()
    if not value:
        raise ValueError("Escolha um arquivo de vídeo.")
    candidate = Path(value)
    if candidate.is_absolute():
        try:
            candidate.resolve().relative_to(DATA.resolve())
        except ValueError as exc:
            raise ValueError("Arquivo fora da pasta de dados do projeto.") from exc
    else:
        candidate = VIDEOS / value
        if not candidate.exists():
            candidate = UPLOADS / value
    if not candidate.exists() or not candidate.is_file():
        raise ValueError("Arquivo de vídeo não encontrado.")
    if candidate.suffix.lower() not in VIDEO_EXT:
        raise ValueError("Formato de vídeo não suportado.")
    return candidate


def list_videos() -> list[dict]:
    items: list[dict] = []
    for folder in (VIDEOS, UPLOADS):
        if not folder.exists():
            continue
        for path in folder.iterdir():
            if path.is_file() and path.suffix.lower() in VIDEO_EXT:
                try:
                    stat = path.stat()
                except OSError:
                    continue
                items.append(
                    {
                        "name": path.name,
                        "folder": folder.name,
                        "size": stat.st_size,
                        "mtime": stat.st_mtime,
                    }
                )
    items.sort(key=lambda item: item["mtime"], reverse=True)
    return items[:40]


def list_cameras(max_index: int = 4) -> list[dict]:
    found: list[dict] = []
    for index in range(max_index):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        try:
            if not cap.isOpened():
                continue
            ok, _ = cap.read()
            if ok:
                found.append({"index": index, "label": f"Câmera {index}"})
        except Exception:  # noqa: BLE001
            continue
        finally:
            cap.release()
    return found


# --------------------------------------------------------------------------- #
# Sessão ao vivo
# --------------------------------------------------------------------------- #

class LiveSession:
    def __init__(
        self,
        source_type: str,
        value: str,
        interval: float,
        min_conf: float,
        detect_plates: bool = True,
        detect_people: bool = True,
        detect_gender: bool = True,
    ) -> None:
        self.source_type = source_type
        self.value = value
        self.interval = max(0.08, min(2.0, float(interval)))
        self.min_conf = max(0.2, min(0.95, float(min_conf)))
        self.detect_plates = bool(detect_plates)
        self.detect_people = bool(detect_people)
        self._gender_pref = bool(detect_gender) and self.detect_people
        self.detect_gender = self._gender_pref

        self.job_id = ""
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._cond = threading.Condition()

        self._status = "idle"
        self._message = "Pronto para transmitir"
        self._error: str | None = None
        self._source_label = value or "Webcam"
        self._started_at: str | None = None
        self._start_perf: float | None = None
        self._final_elapsed = 0.0
        self._frames = 0
        self._fps = 0.0
        self._resolution: tuple[int, int] | None = None
        self._insert_count = 0
        self._downloaded_path: Path | None = None

        self._tracks: dict[int, dict] = {}
        self._events: list[dict] = []
        self._boxes: list[tuple] = []
        self._last_detect = 0.0
        self._last_flush = 0.0
        self._last_job_update = 0.0

        self._annotated: np.ndarray | None = None
        self._frame_id = 0
        self._jpeg_cache: dict[tuple[int, int, int], bytes] = {}
        self._jpeg_lock = threading.Lock()

        self._people: dict[int, dict] = {}
        self._next_person = 1
        self._people_total = 0
        self._people_error: str | None = None
        self._last_people = 0.0
        self._last_gender = 0.0

        self._throttle = False
        self._loop = False
        self._eff_fps = 25.0
        self._step = 1
        self._next_tick = 0.0
        self._label = value or "Webcam"

    # ---------------------------------------------------------------- ciclo

    def create_job(self) -> str:
        source = self.value or self.source_type
        self.job_id = jobs.create_job(
            "live",
            source,
            title=f"Ao vivo · {source}",
            interval=self.interval,
            max_duration=0.0,
            status="processing",
        )
        self._started_at = utcnow()
        jobs.update_job(
            self.job_id,
            message="Preparando transmissão...",
            started_at=self._started_at,
        )
        return self.job_id

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="alpr-live", daemon=True)
        self._thread.start()

    @property
    def running(self) -> bool:
        return (
            self._thread is not None
            and self._thread.is_alive()
            and self._status in ("preparing", "live")
        )

    def stop(self, wait: bool = True) -> dict:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if (
            wait
            and self._thread is not None
            and self._thread.is_alive()
            and threading.current_thread() is not self._thread
        ):
            self._thread.join(timeout=3.0)
        if self._status in ("preparing", "live"):
            self._set(status="stopped", message="Transmissão encerrada")
            self._finish_job()
        return self.status()

    # --------------------------------------------------------------- status

    def _elapsed(self) -> float:
        if self._start_perf and self._status in ("preparing", "live"):
            return time.perf_counter() - self._start_perf
        return self._final_elapsed

    def status(self) -> dict:
        allow = {
            row["plate"]: row.get("label")
            for row in query("SELECT plate, label FROM allowlist")
        }
        with self._lock:
            elapsed = self._elapsed()
            active: list[dict] = []
            for track in self._tracks.values():
                plate = track["plate"]
                age = elapsed - track["last_seen"]
                if age <= ACTIVE_WINDOW:
                    active.append(
                        {
                            "id": track["id"],
                            "plate": plate,
                            "confidence": round(track["confidence"], 4),
                            "plate_format": track["format"],
                            "votes": track["votes"],
                            "age": round(max(0.0, age), 1),
                            "crop_url": f"/media/crops/{track['crop_file']}"
                            if track["crop_file"] else None,
                            "allowed": plate in allow,
                        }
                    )
            active.sort(key=lambda item: item["age"])

            events: list[dict] = []
            for event in self._events[:12]:
                events.append(
                    {
                        **event,
                        "age": round(max(0.0, elapsed - event["t"]), 1),
                        "allowed": event["plate"] in allow,
                    }
                )

            people_now = men = women = unknown = 0
            men_total = women_total = 0
            for track in self._people.values():
                label = self._gender_label(track)
                if label == "men":
                    men_total += 1
                elif label == "women":
                    women_total += 1
                if elapsed - track["last_seen"] <= PEOPLE_ACTIVE:
                    people_now += 1
                    if label == "men":
                        men += 1
                    elif label == "women":
                        women += 1
                    else:
                        unknown += 1

            return {
                "running": self.running,
                "status": self._status,
                "message": self._message,
                "error": self._error,
                "source_type": self.source_type,
                "source_label": self._source_label,
                "job_id": self.job_id,
                "fps": (
                    round(self._frames / elapsed, 1)
                    if elapsed > 0 and self._frames
                    else 0.0
                ),
                "frames": self._frames,
                "detections": self._insert_count,
                "plates_enabled": self.detect_plates,
                "elapsed": round(elapsed, 1),
                "resolution": list(self._resolution) if self._resolution else None,
                "active": active,
                "events": events,
                "people": {
                    "enabled": self.detect_people,
                    "gender": self.detect_gender,
                    "gender_pref": self._gender_pref,
                    "now": people_now,
                    "total": self._people_total,
                    "men": men,
                    "women": women,
                    "unknown": unknown,
                    "men_total": men_total,
                    "women_total": women_total,
                    "error": self._people_error,
                },
                "started_at": self._started_at,
            }

    # --------------------------------------------------------------- opções

    def set_options(
        self,
        detect_plates: bool | None = None,
        detect_people: bool | None = None,
        detect_gender: bool | None = None,
    ) -> dict:
        """Liga/desliga reconhecimentos durante a transmissão."""
        with self._lock:
            if detect_gender is not None:
                self._gender_pref = bool(detect_gender) and self.detect_people
                self.detect_gender = self._gender_pref
                if self.detect_gender:
                    self._last_gender = 0.0

            if detect_people is not None:
                new_people = bool(detect_people)
                if new_people != self.detect_people:
                    self.detect_people = new_people
                    self._last_people = 0.0
                    self._last_gender = 0.0
                    if not new_people:
                        self.detect_gender = False
                        self._people.clear()
                        self._people_total = 0
                        self._next_person = 1
                        self._people_error = None
                    else:
                        self.detect_gender = self._gender_pref

            if detect_plates is not None:
                new_plates = bool(detect_plates)
                if new_plates != self.detect_plates:
                    self.detect_plates = new_plates
                    self._last_detect = 0.0
                    if not new_plates:
                        self._boxes = []
                        self._tracks.clear()
        return self.status()

    # ------------------------------------------------------------ transmissão

    def mjpeg(
        self,
        width: int = 854,
        quality: int = 70,
        fps: float = 12.0,
    ) -> Iterator[bytes]:
        """Stream MJPEG leve: o frame anotado é redimensionado e comprimido
        por cliente, sem afetar o frame usado na inferência."""
        width = max(320, min(MAX_WIDTH, int(width)))
        quality = max(30, min(90, int(quality)))
        fps = max(2.0, min(30.0, float(fps)))
        min_gap = 1.0 / fps

        seen = -1
        last_sent = 0.0
        while True:
            with self._cond:
                if self._frame_id == seen:
                    self._cond.wait(timeout=0.5)
                frame = self._annotated
                frame_id = self._frame_id
                status = self._status
            if frame is None:
                if status in ("stopped", "error", "idle"):
                    break
                continue
            if frame_id == seen:
                if status in ("stopped", "error"):
                    break
                continue
            seen = frame_id

            wait = last_sent + min_gap - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
                with self._cond:
                    frame = self._annotated
                    frame_id = self._frame_id
                    status = self._status
                seen = frame_id
                if frame is None:
                    if status in ("stopped", "error", "idle"):
                        break
                    continue

            jpeg = self._encode_frame(frame_id, frame, width, quality)
            if jpeg is None:
                continue
            last_sent = time.perf_counter()
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(jpeg)).encode()
                + b"\r\n\r\n"
                + jpeg
                + b"\r\n"
            )
            if status in ("stopped", "error"):
                break

    def _encode_frame(
        self, frame_id: int, frame: np.ndarray, width: int, quality: int
    ) -> bytes | None:
        """Codifica (ou reaproveita) o JPEG de um frame para um dado preset.

        O cache evita recodificar o mesmo quadro quando vários espectadores
        usam a mesma qualidade.
        """
        key = (frame_id, width, quality)
        with self._jpeg_lock:
            cached = self._jpeg_cache.get(key)
        if cached is not None:
            return cached
        jpeg = self._render_jpeg(frame, width, quality)
        if jpeg is not None:
            with self._jpeg_lock:
                if len(self._jpeg_cache) > 24:
                    self._jpeg_cache.clear()
                self._jpeg_cache[key] = jpeg
        return jpeg

    @staticmethod
    def _render_jpeg(frame: np.ndarray, width: int, quality: int) -> bytes | None:
        height, current_width = frame.shape[:2]
        if current_width > width:
            frame = cv2.resize(
                frame,
                (width, max(1, int(height * width / current_width))),
                interpolation=cv2.INTER_AREA,
            )
        ok, jpeg = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality]
        )
        return jpeg.tobytes() if ok else None

    def frame(self, width: int = 854, quality: int = 70) -> bytes | None:
        """Um único quadro JPEG do último frame anotado (modo econômico)."""
        width = max(320, min(MAX_WIDTH, int(width)))
        quality = max(30, min(90, int(quality)))
        with self._cond:
            frame = self._annotated
            frame_id = self._frame_id
        if frame is None:
            return None
        return self._encode_frame(frame_id, frame, width, quality)

    # ------------------------------------------------------------- internos

    def _set(self, **fields) -> None:
        with self._lock:
            for key, value in fields.items():
                setattr(self, f"_{key}", value)

    def _publish(self, frame: np.ndarray) -> None:
        with self._cond:
            self._annotated = frame
            self._frame_id += 1
            self._cond.notify_all()

    def _prepare(self) -> tuple[cv2.VideoCapture, float, str] | None:
        if self.source_type == "webcam":
            try:
                index = int(self.value or 0)
            except ValueError as exc:
                raise ValueError("Índice de câmera inválido.") from exc
            self._set(message=f"Abrindo câmera {index}...")
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(index)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(
                    "Não foi possível abrir a webcam. Verifique se ela existe e "
                    "não está em uso por outro aplicativo."
                )
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)
            ok, _ = cap.read()
            if not ok:
                cap.release()
                raise RuntimeError("A webcam abriu, mas não entregou imagem.")
            self._throttle = False
            self._loop = False
            return cap, 30.0, f"Câmera {index}"

        if self.source_type == "file":
            path = _resolve_file(self.value)
            self._set(message=f"Abrindo {path.name}...")
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                cap.release()
                raise RuntimeError("Não foi possível abrir o arquivo de vídeo.")
            ok, _ = cap.read()
            if not ok:
                cap.release()
                raise RuntimeError("O arquivo de vídeo não entregou imagem.")
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._throttle = True
            self._loop = True
            return cap, fps, path.name

        url = (self.value or "").strip()
        if not url:
            raise ValueError("Informe a URL do vídeo ou stream.")
        if YOUTUBE_RE.search(url):
            return self._prepare_youtube(url)

        self._set(message="Conectando ao stream...")
        cap = cv2.VideoCapture(url)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                "Não foi possível abrir a URL. Verifique se o stream está ativo "
                "e se o formato é suportado (RTSP, HLS ou MP4)."
            )
        ok, _ = cap.read()
        if not ok:
            cap.release()
            raise RuntimeError("A URL abriu, mas não entregou imagem.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._throttle = total > 0
        self._loop = False
        label = url if len(url) <= 60 else url[:57] + "..."
        return cap, fps, label

    def _prepare_youtube(self, url: str) -> tuple[cv2.VideoCapture, float, str] | None:
        import yt_dlp

        self._set(message="Consultando o YouTube...")
        probe = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "format": "bv*[ext=mp4][height<=720]/b[ext=mp4][height<=720]/bv*/b",
        }
        with yt_dlp.YoutubeDL(probe) as ydl:
            info = ydl.extract_info(url, download=False)

        title = info.get("title") or "YouTube"
        if self._stop.is_set():
            return None

        if info.get("is_live"):
            direct = info.get("url")
            if not direct:
                candidates = [
                    fmt for fmt in (info.get("formats") or [])
                    if fmt.get("url") and fmt.get("vcodec") not in (None, "none")
                ]
                direct = candidates[-1]["url"] if candidates else None
            if not direct:
                raise RuntimeError("Não foi possível obter o endereço da transmissão ao vivo.")
            self._set(message="Conectando à transmissão do YouTube...")
            cap = cv2.VideoCapture(direct)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(
                    "O YouTube não liberou a transmissão para reprodução direta. "
                    "Tente novamente ou use uma URL RTSP/HLS."
                )
            self._throttle = False
            self._loop = False
            return cap, 30.0, title

        self._set(message="Baixando vídeo do YouTube...")
        outtmpl = str(VIDEOS / f"live_{self.job_id}.%(ext)s")
        last = [0.0]

        def hook(data: dict) -> None:
            if self._stop.is_set():
                raise RuntimeError("cancelado")
            now = time.time()
            if now - last[0] < 0.5 or data.get("status") != "downloading":
                return
            last[0] = now
            total = data.get("total_bytes") or data.get("total_bytes_estimate") or 0
            done = data.get("downloaded_bytes") or 0
            if total:
                self._set(
                    message=f"Baixando vídeo do YouTube... {done / total * 100:.0f}%"
                )

        opts = {
            **probe,
            "outtmpl": outtmpl,
            "progress_hooks": [hook],
            "retries": 3,
            "windowsfilenames": True,
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            downloaded = ydl.extract_info(url, download=True)
            path: Path | None = None
            for item in downloaded.get("requested_downloads") or []:
                candidate = item.get("filepath")
                if candidate and Path(candidate).exists():
                    path = Path(candidate)
                    break
            if path is None:
                candidate = Path(ydl.prepare_filename(downloaded))
                if candidate.exists():
                    path = candidate
            if path is None:
                matches = sorted(VIDEOS.glob(f"live_{self.job_id}.*"))
                path = matches[0] if matches else None

        if self._stop.is_set():
            if path:
                path.unlink(missing_ok=True)
            return None
        if path is None:
            raise RuntimeError("O download terminou, mas o arquivo não foi encontrado.")

        self._downloaded_path = path
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError("O vídeo baixado não pôde ser aberto.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        self._throttle = True
        self._loop = True
        return cap, fps, title

    def _run(self) -> None:
        cap: cv2.VideoCapture | None = None
        try:
            self._set(status="preparing", message="Preparando transmissão...")
            prepared = self._prepare()
            if prepared is None:
                return
            cap, fps, label = prepared
            if self._stop.is_set():
                return

            self._label = label
            self._start_perf = time.perf_counter()
            self._next_tick = self._start_perf
            self._eff_fps = min(max(fps or 25.0, 5.0), 30.0)
            self._step = max(1, int(round((fps or 25.0) / self._eff_fps)))
            if self.detect_people:
                self._set(message="Carregando detector de pessoas...")
                try:
                    people_engine.load_detector()
                except Exception as exc:  # noqa: BLE001
                    self._people_error = str(exc)[:200]
                    self.detect_people = False
                    self.detect_gender = False
                else:
                    if self.detect_gender:
                        self._set(message="Carregando modelos de gênero...")
                        if not people_engine.load_gender():
                            self._people_error = people_engine.gender_error
                            self.detect_gender = False
            self._set(status="live", message="Transmitindo ao vivo", source_label=label)
            jobs.update_job(
                self.job_id,
                status="processing",
                title=f"Ao vivo · {label}",
                message="Transmitindo ao vivo",
            )

            frame_index = 0
            fps_ema = 0.0
            last_frame_at = time.perf_counter()

            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    if self._loop and not self._stop.is_set():
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break

                frame_index += 1
                if self._throttle and self._step > 1 and frame_index % self._step:
                    continue

                if self._throttle:
                    self._next_tick += 1.0 / self._eff_fps
                    delay = self._next_tick - time.perf_counter()
                    if delay > 0:
                        if self._stop.wait(delay):
                            break
                    elif delay < -1.0:
                        self._next_tick = time.perf_counter()

                height, width = frame.shape[:2]
                if width > MAX_WIDTH:
                    frame = cv2.resize(
                        frame, (MAX_WIDTH, max(1, int(height * MAX_WIDTH / width)))
                    )

                now = time.perf_counter()
                session_t = now - self._start_perf

                if self.detect_plates and now - self._last_detect >= self.interval:
                    self._last_detect = now
                    detections = engine.predict(frame, min_conf=self.min_conf)
                    self._ingest(detections, frame, session_t)
                    self._boxes = [
                        (det["plate"], det["confidence"], det["box"], now)
                        for det in detections
                    ]

                if self.detect_people and now - self._last_people >= PEOPLE_INTERVAL:
                    self._last_people = now
                    try:
                        people = people_engine.detect(frame)
                        self._track_people(people, session_t)
                        self._people_error = None
                    except Exception as exc:  # noqa: BLE001
                        self._people_error = str(exc)[:200]
                        self.detect_people = False
                        self.detect_gender = False

                if self.detect_gender and now - self._last_gender >= GENDER_INTERVAL:
                    self._last_gender = now
                    try:
                        self._classify_people(frame, session_t)
                    except Exception as exc:  # noqa: BLE001
                        self._people_error = str(exc)[:200]
                        self.detect_gender = False

                annotated = frame.copy()
                for plate, confidence, box, seen_at in self._boxes:
                    if now - seen_at <= 2.0:
                        jobs._draw_detection(
                            annotated,
                            {"plate": plate, "confidence": confidence, "box": box},
                        )

                if self.detect_people:
                    with self._lock:
                        people_draw = [
                            (track["box"], self._gender_label(track), track["last_seen"])
                            for track in self._people.values()
                        ]
                    for box, gender, seen_at in people_draw:
                        if session_t - seen_at <= PEOPLE_ACTIVE:
                            label_person = "Pessoa"
                            if gender == "men":
                                label_person = "Homem"
                            elif gender == "women":
                                label_person = "Mulher"
                            jobs._draw_person(annotated, box, label_person, gender)

                delta = now - last_frame_at
                last_frame_at = now
                if delta > 0:
                    instant = 1.0 / delta
                    fps_ema = instant if fps_ema == 0 else fps_ema * 0.9 + instant * 0.1

                with self._lock:
                    self._frames = frame_index
                    self._fps = fps_ema
                    self._resolution = (annotated.shape[1], annotated.shape[0])

                self._publish(annotated)

                if now - self._last_job_update >= 1.0:
                    self._last_job_update = now
                    suffix = (
                        f" · {self._people_total} pessoa(s)"
                        if self.detect_people
                        else ""
                    )
                    jobs.update_job(
                        self.job_id,
                        status="processing",
                        frames_done=frame_index,
                        detections=self._insert_count,
                        message=(
                            f"Ao vivo — {self._insert_count} placa(s) lida(s){suffix}"
                        ),
                    )

            self._final_elapsed = (
                time.perf_counter() - self._start_perf if self._start_perf else 0.0
            )
            if self._stop.is_set():
                self._set(status="stopped", message="Transmissão encerrada")
            else:
                self._set(status="stopped", message="Fim da fonte de vídeo")
            self._finish_job()
        except Exception as exc:  # noqa: BLE001
            if self._stop.is_set():
                self._set(status="stopped", message="Transmissão encerrada")
                self._finish_job()
            else:
                message = str(exc)[:500] or "Falha na transmissão"
                self._set(status="error", message="Falha na transmissão", error=message)
                jobs.update_job(
                    self.job_id,
                    status="error",
                    progress=1.0,
                    message="Falha na transmissão",
                    error=message,
                    finished_at=utcnow(),
                )
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:  # noqa: BLE001
                    pass
            if self._downloaded_path:
                try:
                    self._downloaded_path.unlink(missing_ok=True)
                except OSError:
                    pass
                self._downloaded_path = None
            with self._cond:
                self._cond.notify_all()

    # ------------------------------------------------------------ gravação

    def _match_track(
        self,
        plate: str,
        box: tuple[int, int, int, int],
        session_t: float,
    ) -> dict | None:
        best: dict | None = None
        best_distance = 99
        for track in self._tracks.values():
            if session_t - track["last_seen"] > LIVE_GAP:
                continue
            distance = _plate_distance(plate, track["plate"])
            if distance < best_distance:
                best_distance = distance
                best = track
                if distance == 0:
                    break
        if best_distance <= 1:
            return best

        # Mesmo veículo com leitura de OCR diferente: compara a posição da placa.
        best_iou = 0.0
        for track in self._tracks.values():
            if session_t - track["last_seen"] > 2.0:
                continue
            score = _iou(box, track["box"])
            if score > best_iou:
                best_iou = score
                best = track
        return best if best_iou >= 0.3 else None

    # -------------------------------------------------------------- pessoas

    @staticmethod
    def _gender_label(track: dict) -> str | None:
        votes = track["gender_votes"]
        total = votes[0] + votes[1]
        if total <= 0 or track["observations"] <= 0:
            return None
        share = votes[0] / total
        if share >= 0.62:
            return "men"
        if share <= 0.38:
            return "women"
        return None

    def _track_people(self, detections: list[dict], session_t: float) -> None:
        with self._lock:
            for det in detections:
                box = det["box"]
                best = None
                best_iou = 0.0
                for track in self._people.values():
                    if session_t - track["last_seen"] > PEOPLE_TRACK_GAP:
                        continue
                    score = _iou(box, track["box"])
                    if score > best_iou:
                        best_iou = score
                        best = track

                if best is None or best_iou < 0.3:
                    track = {
                        "id": self._next_person,
                        "box": box,
                        "confidence": det["confidence"],
                        "first_seen": session_t,
                        "last_seen": session_t,
                        "gender_votes": [0.0, 0.0],
                        "age_votes": [0.0] * 9,
                        "observations": 0,
                    }
                    self._people[track["id"]] = track
                    self._next_person += 1
                    self._people_total += 1
                else:
                    best["box"] = box
                    best["last_seen"] = session_t
                    best["confidence"] = det["confidence"]

            stale = [
                person_id
                for person_id, track in self._people.items()
                if session_t - track["last_seen"] > PEOPLE_TRACK_GAP
            ]
            for person_id in stale:
                self._people.pop(person_id, None)

    def _classify_people(self, frame: np.ndarray, session_t: float) -> None:
        if not people_engine.gender_ready and not people_engine.load_gender():
            self._people_error = people_engine.gender_error
            self.detect_gender = False
            return

        with self._lock:
            active = [
                track
                for track in self._people.values()
                if session_t - track["last_seen"] <= PEOPLE_ACTIVE
            ]
            boxes = [track["box"] for track in active]
        if not boxes:
            return

        results = people_engine.classify(frame, boxes)
        with self._lock:
            for track, result in zip(active, results):
                if result is None:
                    continue
                gender = int(result["gender"])
                confidence = max(0.2, float(result["gender_confidence"]))
                track["gender_votes"][gender] += confidence
                track["age_votes"][int(result["age"])] += 1.0
                track["observations"] += 1

    def _ingest(self, detections: list[dict], frame: np.ndarray, session_t: float) -> None:
        now = time.perf_counter()
        with self._lock:
            for det in detections:
                plate = det["plate"]
                track = self._match_track(plate, det["box"], session_t)

                if track is not None:
                    track["votes"] += 1
                    track["last_seen"] = session_t
                    track["box"] = det["box"]
                    track["dirty"] = True
                    if det["confidence"] > track["confidence"] + 0.02:
                        crop_file = jobs._save_crop(self.job_id, frame, det["box"])
                        snapshot_file = jobs._save_snapshot(self.job_id, frame, det)
                        execute(
                            """UPDATE detections
                               SET plate = ?, plate_format = ?, confidence = ?, votes = ?,
                                   last_seen = ?, bbox = ?, crop_file = ?, snapshot_file = ?
                               WHERE id = ?""",
                            (
                                plate, det["format"], det["confidence"], track["votes"],
                                session_t, jobs._bbox_json(det["box"]),
                                crop_file, snapshot_file, track["id"],
                            ),
                        )
                        track.update(
                            plate=plate,
                            format=det["format"],
                            confidence=det["confidence"],
                            crop_file=crop_file,
                            snapshot_file=snapshot_file,
                            box=det["box"],
                            dirty=False,
                        )
                        for event in self._events:
                            if event["id"] == track["id"]:
                                event.update(
                                    plate=plate,
                                    plate_format=det["format"],
                                    confidence=round(det["confidence"], 4),
                                    crop_url=f"/media/crops/{crop_file}",
                                    snapshot_url=f"/media/snapshots/{snapshot_file}",
                                )
                                break
                    continue

                crop_file = jobs._save_crop(self.job_id, frame, det["box"])
                snapshot_file = jobs._save_snapshot(self.job_id, frame, det)
                det_id = execute(
                    """INSERT INTO detections
                       (job_id, plate, plate_format, confidence, votes,
                        first_seen, last_seen, bbox, crop_file, snapshot_file, created_at)
                       VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?)""",
                    (
                        self.job_id, plate, det["format"], det["confidence"],
                        session_t, session_t, jobs._bbox_json(det["box"]),
                        crop_file, snapshot_file, utcnow(),
                    ),
                )
                self._tracks[det_id] = {
                    "id": det_id,
                    "plate": plate,
                    "first_seen": session_t,
                    "last_seen": session_t,
                    "votes": 1,
                    "confidence": det["confidence"],
                    "format": det["format"],
                    "crop_file": crop_file,
                    "snapshot_file": snapshot_file,
                    "box": det["box"],
                    "dirty": False,
                }
                self._insert_count += 1
                self._events.insert(
                    0,
                    {
                        "id": det_id,
                        "plate": plate,
                        "confidence": round(det["confidence"], 4),
                        "plate_format": det["format"],
                        "t": session_t,
                        "crop_url": f"/media/crops/{crop_file}",
                        "snapshot_url": f"/media/snapshots/{snapshot_file}",
                    },
                )
                del self._events[MAX_EVENTS:]

            self._flush_locked(now)

    def _flush_locked(self, now: float) -> None:
        if now - self._last_flush < 1.2:
            return
        self._last_flush = now
        for track in self._tracks.values():
            if track.get("dirty"):
                execute(
                    "UPDATE detections SET votes = ?, last_seen = ? WHERE id = ?",
                    (track["votes"], track["last_seen"], track["id"]),
                )
                track["dirty"] = False

    def _finish_job(self) -> None:
        if not self.job_id:
            return
        row = one(
            "SELECT COUNT(*) c FROM detections WHERE job_id = ?", (self.job_id,)
        )
        total = int(row["c"]) if row else self._insert_count
        jobs.update_job(
            self.job_id,
            status="done",
            progress=1.0,
            frames_done=self._frames,
            detections=total,
            message=f"Sessão encerrada — {total} placa(s) lida(s)",
            finished_at=utcnow(),
        )


# --------------------------------------------------------------------------- #
# Gerenciador
# --------------------------------------------------------------------------- #

class LiveManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session: LiveSession | None = None

    def start(
        self,
        source_type: str,
        value: str,
        interval: float = 0.2,
        min_conf: float = 0.45,
        detect_plates: bool = True,
        detect_people: bool = True,
        detect_gender: bool = True,
    ) -> dict:
        if source_type not in ("webcam", "url", "file"):
            raise ValueError("Fonte inválida. Use webcam, url ou file.")
        value = (value or "").strip()
        if source_type == "url" and not value:
            raise ValueError("Informe a URL do vídeo ou stream.")
        if source_type == "file":
            _resolve_file(value)

        with self._lock:
            if self._session and self._session.running:
                self._session.stop(wait=True)
            session = LiveSession(
                source_type,
                value,
                interval,
                min_conf,
                detect_plates,
                detect_people,
                detect_gender,
            )
            session.create_job()
            self._session = session
            session.start()
            return session.status()

    def stop(self) -> dict:
        with self._lock:
            session = self._session
        if session is None:
            return self.status()
        return session.stop(wait=True)

    def set_options(
        self,
        detect_plates: bool | None = None,
        detect_people: bool | None = None,
        detect_gender: bool | None = None,
    ) -> dict:
        session = self._session
        if session is None or not session.running:
            return self.status()
        return session.set_options(detect_plates, detect_people, detect_gender)

    def is_active(self) -> bool:
        session = self._session
        return bool(session and session.running)

    def status(self) -> dict:
        session = self._session
        if session is None:
            return {
                "running": False,
                "status": "idle",
                "message": "Pronto para transmitir",
                "error": None,
                "source_type": None,
                "source_label": None,
                "job_id": None,
                "fps": 0.0,
                "frames": 0,
                "detections": 0,
                "plates_enabled": False,
                "elapsed": 0.0,
                "resolution": None,
                "active": [],
                "events": [],
                "people": {
                    "enabled": False,
                    "gender": False,
                    "gender_pref": False,
                    "now": 0,
                    "total": 0,
                    "men": 0,
                    "women": 0,
                    "unknown": 0,
                    "men_total": 0,
                    "women_total": 0,
                    "error": None,
                },
                "started_at": None,
            }
        return session.status()

    def mjpeg(
        self,
        width: int = 854,
        quality: int = 70,
        fps: float = 12.0,
    ) -> Iterator[bytes]:
        session = self._session
        if session is None:
            return iter(())
        return session.mjpeg(width=width, quality=quality, fps=fps)

    def frame(self, width: int = 854, quality: int = 70) -> bytes | None:
        session = self._session
        if session is None:
            return None
        return session.frame(width=width, quality=quality)

    def list_videos(self) -> list[dict]:
        return list_videos()

    def list_cameras(self, max_index: int = 4) -> list[dict]:
        return list_cameras(max_index)


live = LiveManager()
