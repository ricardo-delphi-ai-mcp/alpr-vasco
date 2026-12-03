"""Benchmark rápido: ALPR e pessoas na GPU vs CPU.

Uso: .\\.venv\\Scripts\\python.exe scripts\\bench_gpu.py [imagem]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from app.engine import engine  # noqa: E402
from app.people import people_engine  # noqa: E402


def bench(label: str, fn, image, runs: int = 5) -> None:
    fn(image)  # aquecimento
    start = time.perf_counter()
    for _ in range(runs):
        fn(image)
    elapsed = (time.perf_counter() - start) / runs
    print(f"{label}: {elapsed * 1000:.1f} ms/frame ({1 / elapsed:.1f} fps)")


def main() -> None:
    image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "data" / "videos" / "teste2.mp4"
    if image_path.suffix.lower() in {".mp4", ".avi", ".mkv", ".mov"}:
        cap = cv2.VideoCapture(str(image_path))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"não consegui ler {image_path}")
    else:
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise SystemExit(f"não consegui ler {image_path}")

    alpr = engine.load()
    print("ALPR providers:", alpr.detector.detector.model.get_providers())
    print("OCR providers:", alpr.ocr.ocr_model.model.get_providers())
    bench("ALPR", engine.predict, frame)

    detector = people_engine.load_detector()
    print("Pessoas providers:", detector.model.get_providers())
    bench("Pessoas", people_engine.detect, frame)

    if people_engine.load_gender():
        print("Gênero providers:", people_engine._gender.get_providers())
        bench(
            "Gênero",
            lambda img: people_engine.classify(img, [(10, 10, 200, 400)]),
            frame,
        )


if __name__ == "__main__":
    main()
