import cv2
from fast_alpr import ALPR

alpr = ALPR(
    detector_model="yolo-v9-t-384-license-plate-end2end",
    ocr_model="cct-xs-v2-global-model",
)

for path in ["test_image.png", "placa_mercosul.jpg"]:
    img = cv2.imread(path)
    print(f"\n=== {path} {img.shape}")
    for r in alpr.predict(img):
        print("texto:", r.ocr.text)
        print("conf :", r.ocr.confidence)
        print("box  :", r.detection.bounding_box)
        print("tipo :", type(r.detection.bounding_box))
