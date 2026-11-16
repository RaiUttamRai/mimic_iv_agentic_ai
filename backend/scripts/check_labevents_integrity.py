
import gzip
import zlib
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

FILE_PATH = (
    PROJECT_DIR
    / "dataset"
    / "hosp"
    / "labevents.csv.gz"
)


def check_integrity():
    if not FILE_PATH.exists():
        raise FileNotFoundError(FILE_PATH)

    print("Checking MIMIC-IV laboratory file...")
    print(f"File: {FILE_PATH}")
    print(
        f"Compressed size: "
        f"{FILE_PATH.stat().st_size / (1024**3):.3f} GB"
    )

    total_bytes = 0

    try:
        with gzip.open(FILE_PATH, "rb") as file:
            while True:
                chunk = file.read(8 * 1024 * 1024)

                if not chunk:
                    break

                total_bytes += len(chunk)

                if total_bytes // (1024**3) > (
                    total_bytes - len(chunk)
                ) // (1024**3):
                    print(
                        f"Decompressed: "
                        f"{total_bytes / (1024**3):.2f} GB",
                        flush=True
                    )

        print("\nSUCCESS: GZIP integrity check passed.")

    except (OSError, EOFError, zlib.error) as error:
        print("\nFAILED: GZIP integrity check.")
        print(f"Error: {error}")
        print(
            f"Successfully decompressed approximately "
            f"{total_bytes / (1024**3):.2f} GB "
            f"before the failure."
        )


if __name__ == "__main__":
    check_integrity()
