r"""Baixa os modelos de pessoas/gênero usados pelo modo ao vivo.

Uso:
    .\.venv\Scripts\python.exe scripts\download_people_models.py

O detector de pessoas (RF-DETR nano) é baixado automaticamente pelo pacote
``open-image-models`` na primeira execução. Este script antecipa o download e
também baixa o YuNet (rostos) e o FairFace (gênero/idade).
"""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.request import urlretrieve

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "data" / "models"

FILES = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "fairface_7class.onnx": (
        "https://huggingface.co/kaitlynbassford/face-analyzer-weights/"
        "resolve/main/fairface_7class.onnx"
    ),
}


def download(name: str, url: str) -> None:
    dest = MODEL_DIR / name
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[ok] {name} já existe")
        return
    print(f"[..] baixando {name}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urlretrieve(url, tmp)
    tmp.replace(dest)
    print(f"[ok] {name} ({dest.stat().st_size / 1e6:.1f} MB)")


def main() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        try:
            download(name, url)
        except Exception as exc:  # noqa: BLE001
            print(f"[erro] {name}: {exc}")
            return 1

    print("[..] preparando RF-DETR (baixa ~114 MB na primeira vez)")
    try:
        from open_image_models import create_detector

        create_detector(
            "rf-detr-nano-384-coco",
            conf_thresh=0.35,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[erro] RF-DETR: {exc}")
        return 1
    print("[ok] modelos prontos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
