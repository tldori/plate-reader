"""Full pipeline: detect plates and read characters with PyTorch."""
from pathlib import Path

import cv2
import numpy as np

from model.recognizer.ocr import PlateOCR

MODELS = Path(__file__).resolve().parent / "model"

TO_DIGIT = str.maketrans("DQUBSZGTALV", "00085267417")
TO_LETTER = {"0": "D", "8": "B", "5": "S", "2": "Z", "6": "G", "4": "A", "7": "T", "1": "L"}


def format_plate(lines: list[str]) -> str:
    """Apply Vietnamese layout rules (2 digits + series + number) and add separators."""
    raw = "".join(lines)
    if len(raw) < 7:
        return raw
    head = raw[:2].translate(TO_DIGIT)
    if len(lines) == 2 and len(lines[1]) >= 4:
        series, number = lines[0][2:], lines[1]
    else:
        size = 5 if len(raw) >= 8 else 4
        series, number = raw[2:-size], raw[-size:]
    if series:
        series = TO_LETTER.get(series[0], series[0]) + series[1:]
    if number[:-2].isdigit() or len(number) == 4:
        number = number.translate(TO_DIGIT)
    if len(number) == 5 and number.isdigit():
        number = f"{number[:3]}.{number[3:]}"
    return f"{head}{series}-{number}" if series else f"{head}-{number}"


class PlateRecognizer:
    def __init__(self, detector_path=MODELS / "detector" / "detector.pt", ocr_path=None):
        from ultralytics import YOLO

        self.detector = YOLO(str(detector_path))
        ocr_path = ocr_path or MODELS / "recognizer" / "model.pt"
        self.ocr = PlateOCR(str(ocr_path))

    def recognize(self, image: np.ndarray, min_conf: float = 0.35) -> list[dict]:
        """`image` is a BGR array. Returns one dict per detected plate."""
        result = self.detector.predict(image, imgsz=640, conf=min_conf, verbose=False)[0]
        height, width = image.shape[:2]
        candidates = list(zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()))
        kept = []
        for i, (box, conf) in enumerate(candidates):
            ax1, ay1, ax2, ay2 = box
            area = max(1.0, (ax2 - ax1) * (ay2 - ay1))
            contained = False
            for j, (other, other_conf) in enumerate(candidates):
                if i == j:
                    continue
                bx1, by1, bx2, by2 = other
                intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
                other_area = max(1.0, (bx2 - bx1) * (by2 - by1))
                if intersection / area > 0.72 and other_area > area * 1.2:
                    contained = True
                    break
            if not contained:
                kept.append((box, conf))

        plates = []
        for box, conf in kept:
            x1, y1, x2, y2 = box
            pad_x, pad_y = (x2 - x1) * 0.04, (y2 - y1) * 0.04
            x1, y1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
            x2, y2 = min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y))
            if x2 - x1 < 12 or y2 - y1 < 8:
                continue
            crop = image[y1:y2, x1:x2]
            lines, ocr_conf = self.ocr.read(crop)
            plates.append({
                "text": format_plate(lines),
                "raw_text": " / ".join(lines),
                "type": "Two-line" if len(lines) == 2 else "One-line",
                "det_conf": round(float(conf), 3),
                "ocr_conf": round(ocr_conf, 3),
                "box": [x1, y1, x2, y2],
                "crop": crop,
            })
        plates.sort(key=lambda p: (p["box"][1], p["box"][0]))
        return plates


def draw(image: np.ndarray, plates: list[dict]) -> np.ndarray:
    out = image.copy()
    thickness = max(2, round(max(image.shape[:2]) / 400))
    scale = max(0.6, max(image.shape[:2]) / 1600)
    for plate in plates:
        x1, y1, x2, y2 = plate["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), thickness)
        label = plate["text"] or "?"
        (w, h), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        top = max(0, y1 - h - base - 6)
        cv2.rectangle(out, (x1, top), (x1 + w + 8, top + h + base + 6), (0, 200, 0), -1)
        cv2.putText(out, label, (x1 + 4, top + h + 2), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (0, 0, 0), thickness)
    return out
