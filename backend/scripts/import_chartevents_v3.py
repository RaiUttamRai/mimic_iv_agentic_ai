
import csv
import gzip
import math
from datetime import datetime
from pathlib import Path

from sqlalchemy import text
from app.database import engine


PROJECT_DIR = Path(__file__).resolve().parents[2]
FILE_PATH = PROJECT_DIR / "dataset" / "icu" / "chartevents.csv.gz"

BATCH_SIZE = 5000

VITAL_ITEMS = {
    220045: "heart_rate",
    220210: "respiratory_rate",
    220277: "spo2",
    220179: "sbp",
    220180: "dbp",
    220181: "map",
}

CSV_COLUMNS = {
    "subject_id",
    "hadm_id",
    "stay_id",
    "charttime",
    "storetime",
    "itemid",
    "valuenum",
    "valueuom",
}

COPY_SQL = """
COPY chartevents_import_stage (
    subject_id, hadm_id, stay_id, charttime,
    storetime, itemid, valuenum, valueuom
)
FROM STDIN
"""

# The source CSV has no unique event identifier.
# Deduplication uses all imported event fields.
MERGE_SQL = """ 

INSERT INTO mimic.chartevent_v3 (
    subject_id, hadm_id, stay_id, charttime,
    storetime, itemid, valuenum, valueuom
)
SELECT DISTINCT
    s.subject_id, s.hadm_id, s.stay_id, s.charttime,
    s.storetime, s.itemid, s.valuenum, s.valueuom
FROM chartevents_import_stage s
WHERE NOT EXISTS (
    SELECT 1
    FROM mimic.chartevents_v3 t
    WHERE t.subject_id = s.subject_id
      AND t.hadm_id = s.hadm_id
      AND t.stay_id = s.stay_id
      AND t.charttime = s.charttime
      AND t.storetime IS NOT DISTINCT FROM s.storetime
      AND t.itemid = s.itemid
      AND t.valuenum IS NOT DISTINCT FROM s.valuenum
      AND t.valueuom IS NOT DISTINCT FROM s.valueuom
)
"""


def parse_datetime(value):
    value = (value or "").strip()
    return datetime.fromisoformat(value) if value else None


def load_cohort():
    # The cohort must contain one prediction window per ICU stay.
    query = text("""
        SELECT
            i.subject_id,
            i.hadm_id,
            i.stay_id,
            c.prediction_time,
            i.intime
        FROM mimic.icustays i
        JOIN ml.icu_cohort_v3 c
          ON i.subject_id = c.subject_id
         AND i.hadm_id = c.hadm_id
        WHERE i.stay_id IS NOT NULL
    """)

    cohort = {}

    with engine.connect() as conn:
        for row in conn.execute(query):
            key = str(row.stay_id)

            if key in cohort:
                raise ValueError(
                    f"Duplicate ICU stay in cohort: {key}"
                )

            cohort[key] = {
                "subject_id": str(row.subject_id),
                "hadm_id": str(row.hadm_id),
                "intime": row.intime,
                "prediction_time": row.prediction_time,
            }

    print(f"Loaded {len(cohort):,} ICU stays")
    return cohort


def save_batch(conn, batch):
    if not batch:
        return 0

    with conn.cursor() as cursor:
        cursor.execute("TRUNCATE chartevents_import_stage")

        with cursor.copy(COPY_SQL) as copy:
            for record in batch:
                copy.write_row(record)

        cursor.execute(MERGE_SQL)
        inserted = cursor.rowcount

    conn.commit()
    return inserted


def import_chartevents():
    if not FILE_PATH.exists():
        raise FileNotFoundError(FILE_PATH)

    cohort = load_cohort()

    scanned = 0
    selected = 0
    inserted = 0
    duplicates = 0
    malformed = 0
    batch = []

    raw_conn = engine.raw_connection()

    try:
        with raw_conn.cursor() as cursor:
            cursor.execute("""
                CREATE TEMP TABLE chartevents_import_stage (
                    subject_id BIGINT,
                    hadm_id BIGINT,
                    stay_id BIGINT,
                    charttime TIMESTAMP,
                    storetime TIMESTAMP,
                    itemid INTEGER,
                    valuenum DOUBLE PRECISION,
                    valueuom TEXT
                ) ON COMMIT PRESERVE ROWS
            """)
        raw_conn.commit()

        with gzip.open(
            FILE_PATH,
            "rt",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            reader = csv.DictReader(file)

            missing = CSV_COLUMNS - set(reader.fieldnames or [])
            if missing:
                raise ValueError(
                    f"Missing CSV columns: {sorted(missing)}"
                )

            print("Starting ICU vital-sign import...")

            for row in reader:
                scanned += 1

                try:
                    if None in row:
                        raise ValueError("Unexpected extra CSV fields")

                    item_text = (row.get("itemid") or "").strip()
                    if not item_text.isdecimal():
                        raise ValueError("Invalid itemid")

                    itemid = int(item_text)

                    if itemid not in VITAL_ITEMS:
                        continue

                    stay_id = (row.get("stay_id") or "").strip()
                    stay = cohort.get(stay_id)

                    if stay is None:
                        continue

                    if (
                        (row.get("subject_id") or "").strip()
                        != stay["subject_id"]
                        or (row.get("hadm_id") or "").strip()
                        != stay["hadm_id"]
                    ):
                        continue

                    charttime = parse_datetime(row["charttime"])
                    storetime = parse_datetime(row["storetime"])

                    if charttime is None or storetime is None:
                        continue

                    if not (
                        stay["intime"]
                        <= charttime
                        < stay["prediction_time"]
                    ):
                        continue

                    if storetime > stay["prediction_time"]:
                        continue

                    value_text = (row.get("valuenum") or "").strip()
                    if not value_text:
                        continue

                    value = float(value_text)
                    if not math.isfinite(value):
                        continue

                    record = (
                        int(row["subject_id"]),
                        int(row["hadm_id"]),
                        int(stay_id),
                        charttime,
                        storetime,
                        itemid,
                        value,
                        (row.get("valueuom") or "").strip() or None,
                    )

                except (ValueError, TypeError, KeyError) as exc:
                    malformed += 1
                    if malformed <= 10:
                        print(f"Malformed row {scanned}: {exc}")
                    continue

                batch.append(record)
                selected += 1

                if len(batch) >= BATCH_SIZE:
                    try:
                        new_rows = save_batch(raw_conn, batch)
                    except Exception:
                        raw_conn.rollback()
                        raise

                    inserted += new_rows
                    duplicates += len(batch) - new_rows
                    batch.clear()

                if scanned % 1_000_000 == 0:
                    print(
                        f"Scanned: {scanned:,} | "
                        f"Selected: {selected:,} | "
                        f"Inserted: {inserted:,} | "
                        f"Duplicates: {duplicates:,}",
                        flush=True,
                    )

            if batch:
                try:
                    new_rows = save_batch(raw_conn, batch)
                except Exception:
                    raw_conn.rollback()
                    raise

                inserted += new_rows
                duplicates += len(batch) - new_rows

        print("\nICU VITAL-SIGN IMPORT COMPLETED")
        print(f"Scanned records: {scanned:,}")
        print(f"Selected records: {selected:,}")
        print(f"New records inserted: {inserted:,}")
        print(f"Duplicates skipped: {duplicates:,}")
        print(f"Malformed records skipped: {malformed:,}")

    except Exception:
        raw_conn.rollback()
        raise
    finally:
        raw_conn.close()


if __name__ == "__main__":
    import_chartevents()
