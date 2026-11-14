
import csv
import gzip
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_DIR / "dataset"


FILES = [
    "hosp/patients.csv.gz",
    "hosp/admissions.csv.gz",
    "hosp/labevents.csv.gz",
    "hosp/d_labitems.csv.gz",
    "icu/icustays.csv.gz",
    "icu/chartevents.csv.gz",
    "icu/d_items.csv.gz",
]


def inspect_file(relative_path):
    path = DATASET_DIR / relative_path

    print("\n" + "=" * 60)
    print(f"File: {relative_path}")

    if not path.exists():
        print("STATUS: FILE NOT FOUND")
        return

    size_gb = path.stat().st_size / (1024 ** 3)

    print("STATUS: FOUND")
    print(f"Compressed size: {size_gb:.3f} GB")

    with gzip.open(
        path,
        mode="rt",
        encoding="utf-8",
        newline="",
    ) as file:

        reader = csv.reader(file)

        header = next(reader, None)

        if header is None:
            print("STATUS: EMPTY FILE")
            return

        print("\nColumns:")
        for index, column in enumerate(header, start=1):
            print(f"  {index}. {column}")

        # Only inspect one data row
        # Avoid printing patient-level data.
        first_row = next(reader, None)

        print(
            "\nContains data:",
            "YES" if first_row else "NO"
        )


def main():
    print("MIMIC-IV VERSION 3 DATA INSPECTION")

    for filename in FILES:
        inspect_file(filename)

    print("\nInspection completed!")


if __name__ == "__main__":
    main()
