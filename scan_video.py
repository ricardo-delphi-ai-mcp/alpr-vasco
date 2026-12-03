import sys
import cv2
from fast_alpr import ALPR

alpr = ALPR(
    detector_model="yolo-v9-t-384-license-plate-end2end",
    ocr_model="cct-xs-v2-global-model",
)

path = sys.argv[1]
step = int(sys.argv[2]) if len(sys.argv) > 2 else 2
cap = cv2.VideoCapture(path)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
dur = n / fps
print(f"{path}: fps={fps:.2f} dur={dur:.1f}s")

total = 0
for t in range(0, int(dur), step):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    if w > 1280:
        frame = cv2.resize(frame, (1280, int(h * 1280 / w)))
    hits = []
    for r in alpr.predict(frame):
        conf = sum(r.ocr.confidence) / max(1, len(r.ocr.confidence))
        if conf >= 0.45:
            hits.append(f"{r.ocr.text}({conf:.2f})")
    if hits:
        total += len(hits)
        print(f"t={t:4d}s  {', '.join(hits)}")
print("total hits:", total)
