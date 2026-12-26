"""Data analysis of the recognition history (pandas)."""
import pandas as pd

import database


def summary() -> dict:
    with database.connect() as db:
        plates = pd.read_sql_query(database.PLATE_QUERY, db)
        scans = pd.read_sql_query("SELECT * FROM scans", db)

    result = {
        "scans": len(scans),
        "plates": len(plates),
        "unique": int(plates["text"].nunique()) if len(plates) else 0,
        "avg_ms": int(scans["processing_ms"].mean()) if len(scans) else 0,
        "corrected": int(plates["corrected"].sum()) if len(plates) else 0,
        "charts": [],
    }
    if plates.empty:
        return result

    def chart(title, series):
        peak = max(int(series.max()), 1)
        rows = [(str(k), int(v), round(100 * v / peak, 1)) for k, v in series.items()]
        result["charts"].append({"title": title, "rows": rows})

    days = pd.to_datetime(plates["created_at"]).dt.strftime("%Y-%m-%d")
    chart("Plates per day (last 14 active days)", days.value_counts().sort_index().tail(14))
    chart("Plate layout", plates["type"].value_counts())
    codes = plates["text"].str.extract(r"^(\d{2})")[0].dropna()
    if len(codes):
        chart("Top province codes (first two digits)", codes.value_counts().head(8))
    bands = pd.cut(
        plates["ocr_conf"], [-0.01, 0.6, 0.8, 0.9, 0.95, 1.0],
        labels=["below 60%", "60-80%", "80-90%", "90-95%", "95-100%"],
    )
    chart("Reading confidence", bands.value_counts(sort=False))
    return result
