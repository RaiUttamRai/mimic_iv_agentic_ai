
import csv
import gzip
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

FILE_PATH = (
    PROJECT_DIR
    / "dataset"
    / "icu"
    / "d_items.csv.gz"
)

SEARCH_TERMS = [
    "spo2",
    "o2 saturation",
    "oxygen saturation",
    "arterial blood pressure mean",
    "non invasive blood pressure mean",
]


def verify_items():
    if not FILE_PATH.exists():
        raise FileNotFoundError(FILE_PATH)

    print("Checking SpO2 and MAP item IDs\n")

    with gzip.open(
        FILE_PATH,
        "rt",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            label = (row.get("label") or "").lower()

            if any(
                term in label
                for term in SEARCH_TERMS
            ):
                print(
                    f"ID: {row['itemid']} | "
                    f"Label: {row['label']} | "
                    f"Unit: {row.get('unitname', '')} | "
                    f"Category: {row.get('category', '')}"
                )


if __name__ == "__main__":
    verify_items()
