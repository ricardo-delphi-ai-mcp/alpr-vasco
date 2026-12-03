"""Detecção de pessoas e estimativa de gênero por rosto.

- Pessoas: RF-DETR nano (COCO, classe ``person``), já disponível via
  ``open-image-models`` (mesma dependência do fast-alpr).
- Rostos: YuNet (OpenCV Zoo, licença MIT).
- Gênero/idade: FairFace 7-class (CC BY 4.0, dchen236/FairFace).

Os modelos de rosto/gênero ficam em ``data/models`` e podem ser baixados com
``python scripts/download_people_models.py``. O RF-DETR é baixado
automaticamente na primeira execução pelo ``open-image-models``.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from . import gpu

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "data" / "models"
YUNET_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
FAIRFACE_PATH = MODEL_DIR / "fairface_7class.onnx"

LOGGER = logging.getLogger(__name__)

PERSON_CONF = 0.35
FACE_CONF = 0.6

# FairFace: 0 = masculino, 1 = feminino.
GENDER_NAMES = ("Homem", "Mulher")
AGE_NAMES = (
    "0-2", "3-9", "10-19", "20-29", "30-39",
    "40-49", "50-59", "60-69", "70+",
)


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


class PeopleEngine:
    """Wrapper thread-safe para detecção de pessoas e classificação de rostos."""

    def __init__(self) -> None:
        self._detector = None
        self._face = None
        self._gender = None
        self._lock = threading.Lock()
        self._gender_error: str | None = None

    # ------------------------------------------------------------------ modelos

    @property
    def detector_ready(self) -> bool:
        return self._detector is not None

    @property
    def gender_ready(self) -> bool:
        return self._gender is not None and self._face is not None

    @property
    def gender_error(self) -> str | None:
        return self._gender_error

    def load_detector(self):
        if self._detector is not None:
            return self._detector
        with self._lock:
            if self._detector is None:
                from open_image_models import create_detector

                try:
                    self._detector = create_detector(
                        "rf-detr-nano-384-coco",
                        conf_thresh=PERSON_CONF,
                        providers=gpu.providers(),
                    )
                except Exception as exc:  # noqa: BLE001
                    if gpu.CUDA not in gpu.providers():
                        raise
                    LOGGER.warning(
                        "Falha ao iniciar o detector de pessoas na GPU (%s); usando CPU.",
                        exc,
                    )
                    self._detector = create_detector(
                        "rf-detr-nano-384-coco",
                        conf_thresh=PERSON_CONF,
                        providers=[gpu.CPU],
                    )
        return self._detector

    def load_gender(self) -> bool:
        if self._gender is not None and self._face is not None:
            return True
        if not YUNET_PATH.exists() or not FAIRFACE_PATH.exists():
            self._gender_error = (
                "Modelos de rosto/gênero ausentes. Rode "
                "python scripts/download_people_models.py"
            )
            return False
        with self._lock:
            try:
                if self._face is None:
                    self._face = cv2.FaceDetectorYN.create(
                        str(YUNET_PATH), "", (320, 320), FACE_CONF, 0.3, 5000
                    )
                if self._gender is None:
                    try:
                        self._gender = ort.InferenceSession(
                            str(FAIRFACE_PATH), providers=gpu.providers()
                        )
                    except Exception as exc:  # noqa: BLE001
                        if gpu.CUDA not in gpu.providers():
                            raise
                        LOGGER.warning(
                            "Falha ao iniciar o FairFace na GPU (%s); usando CPU.", exc
                        )
                        self._gender = ort.InferenceSession(
                            str(FAIRFACE_PATH), providers=[gpu.CPU]
                        )
                self._gender_error = None
            except Exception as exc:  # noqa: BLE001
                self._gender_error = str(exc)[:200]
                self._face = None
                self._gender = None
                return False
        return True

    # --------------------------------------------------------------- detecção

    def detect(self, frame: np.ndarray) -> list[dict]:
        """Retorna pessoas detectadas no frame inteiro."""
        detector = self.load_detector()
        results = detector.predict(frame)
        height, width = frame.shape[:2]
        people: list[dict] = []
        for result in results:
            if result.label != "person":
                continue
            box = result.bounding_box
            x1 = max(0, min(width - 1, int(box.x1)))
            y1 = max(0, min(height - 1, int(box.y1)))
            x2 = max(0, min(width, int(box.x2)))
            y2 = max(0, min(height, int(box.y2)))
            if x2 - x1 < 18 or y2 - y1 < 36:
                continue
            people.append(
                {
                    "box": (x1, y1, x2, y2),
                    "confidence": float(result.confidence),
                }
            )
        people.sort(key=lambda item: item["confidence"], reverse=True)
        return people

    # ---------------------------------------------------------------- gênero

    def classify(
        self, frame: np.ndarray, person_boxes: list[tuple[int, int, int, int]]
    ) -> list[dict | None]:
        """Classifica o rosto de cada pessoa.

        Retorna uma lista alinhada a ``person_boxes``; ``None`` quando nenhum
        rosto confiável foi encontrado para aquela pessoa.
        """
        empty: list[dict | None] = [None] * len(person_boxes)
        if not person_boxes or not self.load_gender():
            return empty

        height, width = frame.shape[:2]
        self._face.setInputSize((width, height))
        try:
            _, faces = self._face.detect(frame)
        except Exception as exc:  # noqa: BLE001
            self._gender_error = str(exc)[:200]
            return empty
        if faces is None or not len(faces):
            return empty

        # Associa cada rosto à pessoa cujo centro/parte superior o contém.
        candidates: list[list[tuple[float, tuple[int, int, int, int]]]] = [
            [] for _ in person_boxes
        ]
        for raw in faces:
            fx, fy, fw, fh = (int(v) for v in raw[:4])
            score = float(raw[-1])
            if score < FACE_CONF or fw < 18 or fh < 18:
                continue
            cx, cy = fx + fw / 2, fy + fh / 2
            area = float(fw * fh)
            face_box = (fx, fy, fw, fh)
            for index, (x1, y1, x2, y2) in enumerate(person_boxes):
                box_w = max(1, x2 - x1)
                box_h = max(1, y2 - y1)
                if not (x1 - 0.15 * box_w <= cx <= x2 + 0.15 * box_w):
                    continue
                if not (y1 - 0.1 * box_h <= cy <= y1 + 0.55 * box_h):
                    continue
                candidates[index].append((area, face_box))

        chosen: list[tuple[int, int, int, int]] = []
        used: set[tuple[int, int, int, int]] = set()
        for options in candidates:
            options.sort(key=lambda item: item[0], reverse=True)
            picked = (0, 0, 0, 0)
            for _, face_box in options:
                if face_box in used:
                    continue
                picked = face_box
                used.add(face_box)
                break
            chosen.append(picked)

        crops: list[np.ndarray] = []
        indices: list[int] = []
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        for index, (fx, fy, fw, fh) in enumerate(chosen):
            if fw <= 0 or fh <= 0:
                continue
            pad = int(0.15 * max(fw, fh))
            x1 = max(0, fx - pad)
            y1 = max(0, fy - pad)
            x2 = min(width, fx + fw + pad)
            y2 = min(height, fy + fh + pad)
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue
            crop = frame[y1:y2, x1:x2]
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
            crop = crop.astype(np.float32) / 255.0
            crop = (crop - mean) / std
            crops.append(np.transpose(crop, (2, 0, 1)))
            indices.append(index)

        if not crops:
            return empty

        batch = np.stack(crops).astype(np.float32)
        try:
            _, gender_logits, age_logits = self._gender.run(
                None, {"input": batch}
            )
        except Exception as exc:  # noqa: BLE001
            self._gender_error = str(exc)[:200]
            return empty

        gender_probs = _softmax(gender_logits)
        age_probs = _softmax(age_logits)
        results: list[dict | None] = [None] * len(person_boxes)
        for row, person_index in enumerate(indices):
            gender = int(np.argmax(gender_probs[row]))
            results[person_index] = {
                "gender": gender,
                "gender_confidence": float(gender_probs[row][gender]),
                "age": int(np.argmax(age_probs[row])),
                "age_confidence": float(np.max(age_probs[row])),
            }
        return results


people_engine = PeopleEngine()
