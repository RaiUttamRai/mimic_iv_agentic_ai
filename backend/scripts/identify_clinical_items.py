
import csv
import gzip
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_DIR / "dataset"

LAB_FILE = DATASET_DIR / "hosp" / "d_labitems.csv.gz"
ICU_FILE = DATASET_DIR / "icu" / "d_items.csv.gz"

LAB_KEYWORDS = [
    "creatinine",
    "lactate",
    "white blood cells",
    "hemoglobin",
    "platelet",
]

ICU_KEYWORDS = [
    "heart rate",
    "respiratory rate",
    "spo2",
    "oxygen saturation",
    "systolic",
    "diastolic",
    "mean arterial pressure",
]


def search_items(file_path, keywords, label):
    print(f"\n{'=' * 65}")
    print(f"{label} ITEM IDs")
    print(f"{'=' * 65}")

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    matches = []

    with gzip.open(
        file_path,
        "rt",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        print("Available columns:", reader.fieldnames)

        for row in reader:
            item_label = (row.get("label") or "").lower()
            itemid = row.get("itemid")

            if any(
                keyword in item_label
                for keyword in keywords
            ):
                matches.append({
                    "itemid": itemid,
                    "label": row.get("label"),
                    "category": row.get("category", ""),
                    "fluid": row.get("fluid", ""),
                    "unitname": row.get("unitname", ""),
                })

    for item in matches:
        print(
            f"Item ID: {item['itemid']} | "
            f"Label: {item['label']} | "
            f"Category: {item['category']} | "
            f"Fluid: {item['fluid']} | "
            f"Unit: {item['unitname']}"
        )

    print(f"\nTotal matching items: {len(matches)}")

    return matches


def main():
    print("MIMIC-IV VERSION 3 CLINICAL ITEM IDENTIFICATION")

    search_items(
        LAB_FILE,
        LAB_KEYWORDS,
        "LABORATORY"
    )

    search_items(
        ICU_FILE,
        ICU_KEYWORDS,
        "ICU VITAL SIGN"
    )

    print("\nClinical item identification completed!")


if __name__ == "__main__":
    main()
