
import csv
import gzip
from pathlib import Path

from app.database import engine


# Project root directory
PROJECT_DIR = Path(__file__).resolve().parents[2]

# ICU dataset file location
FILE_PATH = (
    PROJECT_DIR / "dataset" / "icu" / "icustays.csv.gz"
)

COLUMNS = [
    "subject_id",
    "hadm_id",
    "stay_id",
    "first_careunit",
    "last_careunit",
    "intime",
    "outtime",
    "los",
]


def import_icustays():

    # Check whether file exists
    if not FILE_PATH.exists():
        raise FileNotFoundError(FILE_PATH)

    print("Importing ICU stays...")

    # Connect to PostgreSQL
    raw_connection = engine.raw_connection()

    try:
        with raw_connection.cursor() as cursor:

            # Read compressed CSV file
            with gzip.open(
                FILE_PATH,
                "rt",
                encoding="utf-8",
                newline="",
            ) as file:

                reader = csv.reader(file)
                header = next(reader)

                # Verify CSV columns
                if header != COLUMNS:
                    print("Expected columns:", repr(COLUMNS))
                    print("Actual columns:  ", repr(header)) 

                    for index, (expected, actual) in enumerate(
                         zip(COLUMNS, header), start=1
                    ):
                        if expected != actual:
                            print(
                                f"Column {index} mismatch: "
                                f"expected {expected!r}, got {actual!r}"
                            )
                    raise ValueError("CSV header does not match expected columns")


                # Import rows into PostgreSQL
                with cursor.copy("""
                    COPY mimic.icustays (
                        subject_id,
                        hadm_id,
                        stay_id,
                        first_careunit,
                        last_careunit,
                        intime,
                        outtime,
                        los
                    )
                    FROM STDIN
                """) as copy:

                    for row in reader:

                        # Convert empty strings to NULL
                        clean_row = [
                            None if value == "" else value
                            for value in row
                        ]

                        copy.write_row(clean_row)

        # Save imported records
        raw_connection.commit()

        print("ICU stays imported successfully!")

    except Exception:
        raw_connection.rollback()
        raise

    finally:
        raw_connection.close()


if __name__ == "__main__":
    import_icustays()
