"""SQLite storage for scans and recognised plates."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "data" / "plates.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
    filename      TEXT    NOT NULL,
    image_file    TEXT    NOT NULL,
    result_file   TEXT    NOT NULL,
    processing_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS plates (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id   INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    text      TEXT    NOT NULL,
    raw_text  TEXT    NOT NULL,
    type      TEXT    NOT NULL,
    det_conf  REAL    NOT NULL,
    ocr_conf  REAL    NOT NULL,
    crop_file TEXT    NOT NULL,
    corrected INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_plates_text ON plates(text);
CREATE INDEX IF NOT EXISTS idx_plates_scan ON plates(scan_id);
"""

PLATE_QUERY = """
SELECT p.*, s.created_at, s.filename, s.result_file
FROM plates p JOIN scans s ON s.id = p.scan_id
"""


@contextmanager
def connect():
    DB_PATH.parent.mkdir(exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:  # commits, or rolls back on error
            yield connection
    finally:
        connection.close()


def init():
    with connect() as db:
        db.executescript(SCHEMA)


def add_scan(filename, image_file, result_file, processing_ms, plates) -> list[int]:
    with connect() as db:
        scan_id = db.execute(
            "INSERT INTO scans (filename, image_file, result_file, processing_ms) VALUES (?,?,?,?)",
            (filename, image_file, result_file, processing_ms),
        ).lastrowid
        return [
            db.execute(
                "INSERT INTO plates (scan_id, text, raw_text, type, det_conf, ocr_conf, crop_file)"
                " VALUES (?,?,?,?,?,?,?)",
                (scan_id, p["text"], p["raw_text"], p["type"], p["det_conf"], p["ocr_conf"],
                 p["crop_file"]),
            ).lastrowid
            for p in plates
        ]


def search(query: str = "") -> list[sqlite3.Row]:
    key = query.upper().replace("-", "").replace(".", "").replace(" ", "")
    with connect() as db:
        return db.execute(
            PLATE_QUERY + " WHERE replace(replace(p.text,'-',''),'.','') LIKE ? ORDER BY p.id DESC",
            (f"%{key}%",),
        ).fetchall()


def update_text(plate_id: int, text: str) -> bool:
    with connect() as db:
        return db.execute(
            "UPDATE plates SET text = ?, corrected = 1 WHERE id = ?", (text, plate_id)
        ).rowcount > 0


def delete_plate(plate_id: int) -> bool:
    with connect() as db:
        return db.execute("DELETE FROM plates WHERE id = ?", (plate_id,)).rowcount > 0
