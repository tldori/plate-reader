"""PlateScan web application.  Run:  python app.py  ->  http://127.0.0.1:5000"""
import csv
import io
import re
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory

import analytics
import database
from pipeline import PlateRecognizer, draw

ROOT = Path(__file__).resolve().parent
UPLOADS = ROOT / "data" / "uploads"
MAX_FILES = 10
MAX_SIDE = 1920

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024
UPLOADS.mkdir(parents=True, exist_ok=True)
database.init()
recognizer = PlateRecognizer()
model_lock = threading.Lock()  # the models are shared by all requests


def save(image: np.ndarray) -> str:
    name = f"{uuid.uuid4().hex}.jpg"
    # write_bytes instead of cv2.imwrite: imwrite fails on non-ASCII Windows paths
    _, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    (UPLOADS / name).write_bytes(buffer.tobytes())
    return name


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/api/recognize")
def recognize():
    files = request.files.getlist("images")
    if not files or len(files) > MAX_FILES:
        return jsonify(error=f"Please upload between 1 and {MAX_FILES} images."), 400

    results = []
    for file in files:
        data = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            results.append({"filename": file.filename, "error": "This is not a readable image."})
            continue
        if max(image.shape[:2]) > MAX_SIDE:
            ratio = MAX_SIDE / max(image.shape[:2])
            image = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)

        start = time.perf_counter()
        with model_lock:
            plates = recognizer.recognize(image)
        elapsed = int((time.perf_counter() - start) * 1000)

        for plate in plates:
            plate["crop_file"] = save(plate.pop("crop"))
        result_file = save(draw(image, plates))
        ids = database.add_scan(file.filename or "pasted-image", save(image), result_file,
                                elapsed, plates)
        for plate, plate_id in zip(plates, ids):
            plate["id"] = plate_id
        results.append({"filename": file.filename, "result_file": result_file,
                        "processing_ms": elapsed, "plates": plates})
    return jsonify(results=results)


@app.patch("/api/plates/<int:plate_id>")
def correct_plate(plate_id):
    body = request.get_json(silent=True) or {}
    text = str(body.get("text", "")).strip().upper()
    if not re.fullmatch(r"[0-9A-Z][0-9A-Z .\-]{2,14}", text):
        return jsonify(error="Use 3-15 letters, digits, spaces, '.' or '-'."), 400
    if not database.update_text(plate_id, text):
        abort(404)
    return jsonify(text=text)


@app.delete("/api/plates/<int:plate_id>")
def remove_plate(plate_id):
    if not database.delete_plate(plate_id):
        abort(404)
    return "", 204


@app.get("/history")
def history():
    query = request.args.get("q", "")
    return render_template("history.html", plates=database.search(query), query=query)


@app.get("/analytics")
def stats():
    return render_template("analytics.html", stats=analytics.summary())


@app.get("/export.csv")
def export_csv():
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["id", "time", "plate", "layout", "detection_conf", "ocr_conf", "source"])
    for p in database.search():
        source = p["filename"]
        if source.startswith(("=", "+", "-", "@")):
            source = "'" + source  # stop spreadsheet formula injection
        writer.writerow([p["id"], p["created_at"], p["text"], p["type"], p["det_conf"],
                         p["ocr_conf"], source])
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=plates.csv"})


@app.get("/files/<name>")
def uploaded_file(name):
    return send_from_directory(UPLOADS, name)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
