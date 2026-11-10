
import csv
import gzip
import sys
from pathlib import Path

from psycopg import sql

# Project paths
BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent
DATASET_DIR = PROJECT_DIR / "dataset" / "hosp"

sys.path.insert(0, str(BACKEND_DIR))

from app.database import engine


FILES = [
    "patients.csv.gz",
    "admissions.csv.gz",
]


def import_file(filename):
    file_path = DATASET_DIR / filename
    table_name = filename.removesuffix(".csv.gz")

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # Read CSV column names
    with gzip.open(file_path, "rt", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        columns = next(reader)

    if not columns or len(columns) != len(set(columns)):
        raise ValueError(f"Invalid CSV headers in {filename}")

    print(f"Importing {filename}...")

    connection = engine.raw_connection()

    try:
        with connection.cursor() as cursor:

            cursor.execute(
                "CREATE SCHEMA IF NOT EXISTS mimic"
            )

            # Avoid overwriting existing data
            cursor.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.tables
                    WHERE table_schema = 'mimic'
                    AND table_name = %s
                )
                """,
                (table_name,)
            )

            if cursor.fetchone()[0]:
                raise RuntimeError(
                    f"mimic.{table_name} already exists. "
                    "Import skipped to protect existing data."
                )

            # Create table using CSV header
            column_definitions = sql.SQL(", ").join(
                sql.SQL("{} TEXT").format(
                    sql.Identifier(column)
                )
                for column in columns
            )

            create_query = sql.SQL(
                "CREATE TABLE {}.{} ({})"
            ).format(
                sql.Identifier("mimic"),
                sql.Identifier(table_name),
                column_definitions
            )

            cursor.execute(create_query)

            # Import compressed CSV directly
            copy_query = sql.SQL(
                "COPY {}.{} ({}) FROM STDIN "
                "WITH (FORMAT CSV, HEADER TRUE)"
            ).format(
                sql.Identifier("mimic"),
                sql.Identifier(table_name),
                sql.SQL(", ").join(
                    sql.Identifier(column)
                    for column in columns
                )
            )

            with gzip.open(file_path, "rb") as source:
                with cursor.copy(copy_query) as copy:
                    while True:
                        chunk = source.read(1024 * 1024)

                        if not chunk:
                            break

                        copy.write(chunk)

        connection.commit()
        print(f"Successfully imported {table_name}")

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


if __name__ == "__main__":
    for filename in FILES:
        import_file(filename)

    print("Import process completed!")
