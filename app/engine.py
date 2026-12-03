from __future__ import annotations

import logging
import threading

import numpy as np
from fast_alpr import ALPR

from . import gpu
from .plates import format_br

MIN_CONF = 0.45

LOGGER = logging.getLogger(__name__)


class AlprEngine:
    """Wrapper thread-safe em volta do fast-alpr (YOLOv9 + CCT OCR)."""

    def __init__(self) -> None:
        self._alpr: ALPR | None = None
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._alpr is not None

    def load(self) -> ALPR:
        if self._alpr is not None:
            return self._alpr
        with self._lock:
            if self._alpr is None:
                try:
                    self._alpr = self._build(gpu.providers())
                except Exception as exc:  # noqa: BLE001
                    if gpu.CUDA not in gpu.providers():
                        raise
                    LOGGER.warning(
                        "Falha ao iniciar o ALPR na GPU (%s); usando CPU.", exc
                    )
                    self._alpr = self._build([gpu.CPU])
        return self._alpr

    @staticmethod
    def _build(eps: list[str]) -> ALPR:
        return ALPR(
            detector_model="yolo-v9-t-384-license-plate-end2end",
            detector_providers=eps,
            ocr_model="cct-xs-v2-global-model",
            ocr_providers=eps,
        )

    def warmup(self) -> None:
        try:
            self.load()
            self.predict(np.zeros((96, 160, 3), dtype=np.uint8))
        except Exception:
            pass

    def predict(self, image: np.ndarray, min_conf: float = MIN_CONF) -> list[dict]:
        alpr = self.load()
        with self._lock:
            results = alpr.predict(image)

        found: list[dict] = []
        for r in results:
            raw = (r.ocr.text or "").strip()
            plate, plate_format = format_br(raw)
            if not (5 <= len(plate) <= 8):
                continue

            confs = r.ocr.confidence or []
            conf = float(np.mean(confs)) if len(confs) else 0.0
            if conf < min_conf:
                continue

            bb = r.detection.bounding_box
            x1, y1, x2, y2 = int(bb.x1), int(bb.y1), int(bb.x2), int(bb.y2)
            if x2 - x1 < 10 or y2 - y1 < 5:
                continue

            found.append(
                {
                    "plate": plate,
                    "raw": raw,
                    "format": plate_format,
                    "confidence": conf,
                    "box": (x1, y1, x2, y2),
                }
            )

        found.sort(key=lambda d: d["confidence"], reverse=True)
        return found


engine = AlprEngine()
