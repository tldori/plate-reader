"""Read characters from a cropped Vietnamese plate with the pretrained OCRX1 model."""
import cv2
import numpy as np
import sys
from pathlib import Path
from PIL import Image
import torch

ALPHABET = "0123456789ABCDEFGHKLMNPQRSTUVXYZ"  # class 0 is the CTC blank
HEIGHT, WIDTH = 32, 160
TWO_LINE_RATIO = 2.3  # plates narrower than this (width / height) have two lines


def prepare_line(gray: np.ndarray) -> np.ndarray:
    """Grayscale text line -> normalised 32x160x1 tensor (used by training too)."""
    h, w = gray.shape
    new_w = min(WIDTH, max(8, round(w * HEIGHT / h)))
    resized = cv2.resize(gray, (new_w, HEIGHT), interpolation=cv2.INTER_AREA)
    canvas = np.full((HEIGHT, WIDTH), np.median(resized), np.float32)
    canvas[:, :new_w] = resized
    canvas = (canvas - canvas.mean()) / (canvas.std() + 1e-5)
    return canvas[..., None].astype(np.float32)


def deskew(gray: np.ndarray) -> np.ndarray:
    """Rotate the plate so that text rows are horizontal.

    Tries angles in [-15, 15] degrees and keeps the one whose row profile has
    the sharpest changes.
    """
    h, w = gray.shape
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )
    core = np.zeros_like(binary)  # ignore the plate border
    core[h // 12 : h - h // 12, w // 10 : w - w // 10] = 1
    binary = binary * core

    def rotate(img, angle):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)

    def score(angle):
        profile = rotate(binary, angle).sum(axis=1, dtype=np.float64)
        return np.square(np.diff(profile)).sum()

    best = max(range(-15, 16), key=score)
    return rotate(gray, best) if best else gray


def rectify(gray: np.ndarray) -> np.ndarray:
    """Cut away the car body around a light plate and straighten it.

    Finds the bright region covering the centre of the crop. If there is no
    convincing one (dark or blue plates), the crop is returned unchanged.
    """
    h, w = gray.shape
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(hull)
    if rw < rh:  # make width the long side
        rw, rh, angle = rh, rw, angle - 90
    angle = (angle + 90) % 180 - 90
    area = cv2.contourArea(hull)
    if (abs(angle) > 30 or rw < 0.6 * w or rh < 0.3 * h or area < 0.35 * w * h
            or area < 0.75 * rw * rh):
        return gray
    matrix = cv2.getRotationMatrix2D((cx, cy), angle, 1)
    matrix[:, 2] += (rw / 2 - cx, rh / 2 - cy)
    return cv2.warpAffine(gray, matrix, (round(rw), round(rh)), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def split_lines(plate: np.ndarray) -> list[np.ndarray]:
    """Return the text lines of a BGR plate crop, top to bottom."""
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    scale = 240 / gray.shape[1]
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = rectify(gray)
    h, w = gray.shape
    if w / h >= TWO_LINE_RATIO:
        return [gray]

    gray = deskew(gray)
    ink = cv2.adaptiveThreshold(
        gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )[:, w // 10 : -w // 10].sum(axis=1)
    low, high = int(h * 0.40), int(h * 0.62)
    cut = low + int(np.argmin(ink[low:high]))  # emptiest row near the middle
    return [gray[: cut + 2], gray[cut - 2 :]]


class PlateOCR:
    def __init__(self, model_path: str):
        folder = Path(model_path).resolve().parent
        if not (folder / "config.json").is_file() or not (folder / "satrn.py").is_file():
            raise FileNotFoundError(f"OCR needs config.json and satrn.py beside {folder / 'model.pt'}")
        sys.path.insert(0, str(folder))
        try:
            from inference import load_model
            self.model, self.config = load_model(folder, "cpu")
        finally:
            sys.path.remove(str(folder))

    def read(self, plate: np.ndarray) -> tuple[list[str], float]:
        """Return the text of each line and the mean character confidence."""
        # OCRX1 expects the complete perspective crop, including both rows.
        rgb = cv2.cvtColor(plate, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        with torch.inference_mode():
            from inference import preprocess
            x, mask = preprocess(image, self.config)
            ids, logits = self.model.generate(x, mask)
            ids = ids[0].tolist()
            text = "".join(self.config["tokens"][i] for i in ids if i >= 3 and i != self.config["eos"])
            probs = torch.softmax(logits[0], dim=-1)
            scores = [float(probs[t, token]) for t, token in enumerate(ids) if token >= 3]
        return [text], float(np.mean(scores)) if scores else 0.0
