# PlateScan — License Plate Recognition

Owner: Lê Quang Thiện - ITDSIU25043
PlateScan is a Flask web application that accepts vehicle images, detects license plates, recognizes their characters, stores results in SQLite, and displays scan history and analytics.

## Run the application

Python 3.12 is required (the project was checked with this version on Windows). Open PowerShell in the project directory (the folder where you downloaded or cloned this repository):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000. If Flask is already running, press `Ctrl+C` in its terminal before restarting it. Restart the server after changing code or models. Existing History records are not recognized again automatically.

Inference runs locally and does not call an external API. OCR does not require TensorFlow.

## Current pipeline

1. **Detect:** Ultralytics YOLO/PyTorch loads `model/detector/detector.pt` to locate license plates.
2. **Read:** OCRX1 SATRN-Small/PyTorch loads `model/recognizer/model.pt` with `config.json` and `satrn.py` to read cropped plates, including one-line and two-line layouts.
3. **Format:** applies Vietnamese license plate formatting rules.
4. **Store and analyze:** saves images, crops, results, and confidence scores to SQLite (`data/plates.db`). pandas summarizes the Analytics page, and results can be exported as CSV.

The two models have different roles: the detector locates a plate, and OCR reads the text in its crop. OCRX1 does not replace the detector. Accuracy depends on crop quality, image clarity, and viewing angle. Results can be corrected in the interface and saved.

## Main project structure

```text
app.py                 Flask application and API routes
pipeline.py            detection, OCR orchestration, and post-processing
model/detector/        YOLO detector checkpoint
model/recognizer/      OCRX1: model.pt, config.json, satrn.py, inference.py, ocr.py
database.py            SQLite storage
analytics.py           pandas-based summaries
templates/, static/    web interface
data/                  database and uploaded/cropped images (created at runtime)
```

## Models

- Detector checkpoint: `model/detector/detector.pt`.
- OCR checkpoint: OCRX1 SATRN-Small VNLP E50, stored in `model/recognizer/`.

## Known limitations

- The detector may produce overlapping or misaligned boxes, or miss some plates, especially motorcycle plates and strongly tilted images.
- OCRX1 may omit or confuse characters when a crop is small, blurry, tilted, or preprocessed differently from its training data.
- SQLite results are snapshots from the time of each scan. Updating a model does not change existing records; upload and scan an image again to create a new record.
- The app currently runs locally and has no authentication or access control. Do not expose it directly to the Internet.
