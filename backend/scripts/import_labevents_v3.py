
import csv
import gzip
import math
from datetime import datetime
from pathlib import Path

from sqlalchemy import text
from app.database import engine


PROJECT_DIR = Path(__file__).resolve().parents[2]

FILE_PATH = (
    PROJECT_DIR / "dataset" / "hosp" / "labevents.csv.gz"
)

BATCH_SIZE = 5000

LAB_ITEMS = {
    50912: "creatinine",
    50813: "lactate",
    51222: "hemoglobin",
    51265: "platelets",
    51301: "wbc",
}

COLUMNS = [
    "labevent_id",
    "subject_id",
    "hadm_id",
    "itemid",
    "charttime",
    "storetime",
    "valuenum",
    "valueuom",
]

COPY_SQL = """
COPY labevents_import_stage (
    labevent_id,
    subject_id,
    hadm_id,
    itemid,
    charttime,
    storetime,
    valuenum,
    valueuom
)
FROM STDIN
"""

MERGE_SQL = """
INSERT INTO mimic.labevents_v3 (
    labevent_id,
    subject_id,
    hadm_id,
    itemid,
    charttime,
    storetime,
    valuenum,
    valueuom
)
SELECT
    labevent_id,
    subject_id,
    hadm_id,
    itemid,
    charttime,
    storetime,
    valuenum,
    valueuom
FROM labevents_import_stage
ON CONFLICT (labevent_id) DO NOTHING
"""


def parse_datetime(value):
    value = (value or "").strip()
    return datetime.fromisoformat(value) if value else None


def load_cohort():
    cohort = {}

    query = text("""
        SELECT
            subject_id,
            hadm_id,
            intime,
            prediction_time
        FROM ml.icu_cohort_v3
    """)

    with engine.connect() as conn:
        for row in conn.execute(query):
            key = (str(row.subject_id), str(row.hadm_id))

            if key in cohort:
                raise ValueError(
                    f"Duplicate cohort admission: {key}"
                )

            cohort[key] = (
                row.intime,
                row.prediction_time,
            )

    print(f"Loaded {len(cohort):,} cohort admissions")
    return cohort


def validate_database():
    with engine.connect() as conn:
        result = conn.execute(text("""
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = 'mimic'
              AND table_name = 'labevents_v3'
        """))

        available = {row[0] for row in result}

    missing = set(COLUMNS) - available

    if missing:
        raise ValueError(
            f"Missing database columns: {sorted(missing)}"
        )

    print("PostgreSQL table validation successful!")


def validate_csv(reader):
    actual = set(reader.fieldnames or [])
    missing = set(COLUMNS) - actual

    print("CSV columns:", reader.fieldnames)
    print("Missing columns:", sorted(missing))

    if missing:
        raise ValueError(
            f"Missing CSV columns: {sorted(missing)}"
        )

    print("CSV header validation successful!")


def save_batch(raw_conn, batch):
    if not batch:
        return 0

    with raw_conn.cursor() as cursor:
        # Clear staging rows from previous batch.
        cursor.execute(
            "TRUNCATE TABLE labevents_import_stage"
        )

        # Copy the selected rows into staging.
        with cursor.copy(COPY_SQL) as copy:
            for record in batch:
                copy.write_row(record)

        # Merge without duplicating existing records.
        cursor.execute(MERGE_SQL)
        inserted = cursor.rowcount

    # Commit both the staging and merge operations.
    raw_conn.commit()

    return inserted


def import_labevents():
    if not FILE_PATH.exists():
        raise FileNotFoundError(FILE_PATH)

    print("=" * 60)
    print("MIMIC-IV V3 LABORATORY IMPORT")
    print("=" * 60)

    validate_database()
    cohort = load_cohort()

    scanned = 0
    selected = 0
    inserted = 0
    duplicates = 0
    malformed = 0
    batch = []

    raw_conn = engine.raw_connection()

    try:
        # Temporary table belongs to this Python connection.
        with raw_conn.cursor() as cursor:
            cursor.execute("""
                CREATE TEMP TABLE labevents_import_stage
                (
                    LIKE mimic.labevents_v3
                    INCLUDING DEFAULTS
                )
                ON COMMIT PRESERVE ROWS
            """)

        raw_conn.commit()

        with gzip.open(
            FILE_PATH,
            "rt",
            encoding="utf-8-sig",
            newline="",
        ) as file:

            reader = csv.DictReader(file)
            validate_csv(reader)

            print("\nStarting laboratory import...")

            for row in reader:
                scanned += 1

                if scanned % 1_000_000 == 0:
                    print(
                        f"Scanned: {scanned:,} | "
                        f"Selected: {selected:,} | "
                        f"New inserts: {inserted:,} | "
                        f"Duplicates: {duplicates:,}",
                        flush=True,
                    )

                try:
                    # Detect malformed CSV records.
                    if None in row:
                        raise ValueError(
                            "Unexpected extra CSV fields"
                        )

                    itemid_text = (
                        row.get("itemid") or ""
                    ).strip()

                    if not itemid_text.isdecimal():
                        raise ValueError(
                            f"Invalid itemid: {itemid_text[:80]}"
                        )

                    itemid = int(itemid_text)

                    if itemid not in LAB_ITEMS:
                        continue

                    key = (
                        row["subject_id"],
                        row["hadm_id"],
                    )

                    if key not in cohort:
                        continue

                    intime, prediction_time = cohort[key]

                    charttime = parse_datetime(
                        row["charttime"]
                    )

                    storetime = parse_datetime(
                        row["storetime"]
                    )

                    if charttime is None or storetime is None:
                        continue

                    if not (
                        intime <= charttime < prediction_time
                    ):
                        continue

                    if storetime > prediction_time:
                        continue

                    value_text = (
                        row.get("valuenum") or ""
                    ).strip()

                    if not value_text:
                        continue

                    value = float(value_text)

                    if not math.isfinite(value):
                        continue

                    record = (
                        int(row["labevent_id"]),
                        int(row["subject_id"]),
                        int(row["hadm_id"]),
                        itemid,
                        charttime,
                        storetime,
                        value,
                        row["valueuom"] or None,
                    )

                except (ValueError, TypeError, KeyError) as exc:
                    malformed += 1

                    if malformed <= 20:
                        print(
                            f"Malformed record {scanned}: "
                            f"{exc}"
                        )

                    continue

                selected += 1
                batch.append(record)

                if len(batch) >= BATCH_SIZE:
                    try:
                        new_rows = save_batch(
                            raw_conn,
                            batch,
                        )
                    except Exception:
                        raw_conn.rollback()
                        raise

                    inserted += new_rows
                    duplicates += len(batch) - new_rows
                    batch.clear()

            # Save final incomplete batch.
            if batch:
                try:
                    new_rows = save_batch(
                        raw_conn,
                        batch,
                    )
                except Exception:
                    raw_conn.rollback()
                    raise

                inserted += new_rows
                duplicates += len(batch) - new_rows
                batch.clear()

        print("\n" + "=" * 60)
        print("LABORATORY IMPORT COMPLETED")
        print("=" * 60)

        print(f"Scanned records: {scanned:,}")
        print(f"Selected records: {selected:,}")
        print(f"New records inserted: {inserted:,}")
        print(f"Existing duplicates skipped: {duplicates:,}")
        print(f"Malformed records skipped: {malformed:,}")

    except Exception:
        raw_conn.rollback()
        raise

    finally:
        raw_conn.close()


if __name__ == "__main__":
    import_labevents()
