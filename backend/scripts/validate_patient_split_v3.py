
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import sklearn

from sqlalchemy import text
from sklearn.model_selection import GroupShuffleSplit

from app.database import engine
from app.ml.preprocessing_v3 import FEATURE_COLUMNS


# ============================================================
# CONFIGURATION
# ============================================================

BACKEND_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    BACKEND_DIR / "outputs" / "validation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DATASET_NAME = "ml.mortality_features_v3_clean"

TEST_SIZE = 0.15

VALIDATION_SIZE = 0.15 / 0.85

TEST_RANDOM_STATE = 42

VALIDATION_RANDOM_STATE = 43


# ============================================================
# LOAD DATASET
# ============================================================

def load_data():

    print("\nLOADING VERSION 3 DATASET")
    print("=" * 60)

    query = text("""
        SELECT *
        FROM ml.mortality_features_v3_clean
        ORDER BY subject_id, stay_id
    """)

    with engine.connect() as connection:

        df = pd.read_sql(
            query,
            connection
        )

    print(f"Total ICU stays: {len(df):,}")

    print(
        f"Unique patients: "
        f"{df['subject_id'].nunique():,}"
    )

    return df


# ============================================================
# VALIDATE DATASET
# ============================================================

def validate_dataset(df):

    print("\nDATASET VALIDATION")
    print("=" * 60)

    required_columns = [
        "subject_id",
        "stay_id",
        "mortality_target",
        *FEATURE_COLUMNS
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    assert not missing_columns, (
        f"Missing columns: {missing_columns}"
    )

    assert not df["subject_id"].isna().any(), (
        "Missing subject IDs detected."
    )

    assert not df["stay_id"].isna().any(), (
        "Missing stay IDs detected."
    )

    assert not df["stay_id"].duplicated().any(), (
        "Duplicate stay IDs detected."
    )

    assert not df["mortality_target"].isna().any(), (
        "Missing mortality targets detected."
    )

    assert df["mortality_target"].isin([0, 1]).all(), (
        "Invalid mortality targets detected."
    )

    assert len(df) > 0, (
        "Dataset is empty."
    )

    print("Required columns: PASSED")
    print("Subject identifiers: PASSED")
    print("Stay identifiers: PASSED")
    print("Duplicate stay check: PASSED")
    print("Mortality target validation: PASSED")

    return df


# ============================================================
# CREATE PATIENT-LEVEL SPLITS
# ============================================================

def create_patient_splits(df):

    print("\nCREATING PATIENT-LEVEL SPLITS")
    print("=" * 60)

    X = df[list(FEATURE_COLUMNS)]

    y = df["mortality_target"].astype(int)

    groups = df["subject_id"]

    # --------------------------------------------------------
    # First split: 85% development / 15% testing
    # --------------------------------------------------------

    test_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=TEST_RANDOM_STATE
    )

    train_val_idx, test_idx = next(
        test_splitter.split(
            X,
            y,
            groups=groups
        )
    )

    train_val_df = df.iloc[
        train_val_idx
    ].copy()

    test_df = df.iloc[
        test_idx
    ].copy()

    # --------------------------------------------------------
    # Second split: approximately 70% train / 15% validation
    # --------------------------------------------------------

    validation_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=VALIDATION_SIZE,
        random_state=VALIDATION_RANDOM_STATE
    )

    train_idx, val_idx = next(
        validation_splitter.split(
            train_val_df[list(FEATURE_COLUMNS)],
            train_val_df["mortality_target"],
            groups=train_val_df["subject_id"]
        )
    )

    train_df = train_val_df.iloc[
        train_idx
    ].copy()

    val_df = train_val_df.iloc[
        val_idx
    ].copy()

    print(f"Training stays: {len(train_df):,}")

    print(f"Validation stays: {len(val_df):,}")

    print(f"Testing stays: {len(test_df):,}")

    return train_df, val_df, test_df


# ============================================================
# VALIDATE PATIENT OVERLAP
# ============================================================

def validate_patient_overlap(
    train_df,
    val_df,
    test_df
):

    print("\nPATIENT OVERLAP VALIDATION")
    print("=" * 60)

    train_patients = set(
        train_df["subject_id"]
    )

    val_patients = set(
        val_df["subject_id"]
    )

    test_patients = set(
        test_df["subject_id"]
    )

    train_val_overlap = (
        train_patients & val_patients
    )

    train_test_overlap = (
        train_patients & test_patients
    )

    val_test_overlap = (
        val_patients & test_patients
    )

    overlap_results = {

        "train_validation_overlap":
            len(train_val_overlap),

        "train_test_overlap":
            len(train_test_overlap),

        "validation_test_overlap":
            len(val_test_overlap)
    }

    for name, count in overlap_results.items():

        print(f"{name}: {count}")

        assert count == 0, (
            f"Patient leakage detected: {name}"
        )

    print("\nPATIENT OVERLAP VALIDATION PASSED")

    return overlap_results


# ============================================================
# VALIDATE ICU STAY OVERLAP AND COVERAGE
# ============================================================

def validate_stay_overlap(
    original_df,
    train_df,
    val_df,
    test_df
):

    print("\nICU STAY VALIDATION")
    print("=" * 60)

    train_stays = set(train_df["stay_id"])

    val_stays = set(val_df["stay_id"])

    test_stays = set(test_df["stay_id"])

    original_stays = set(
        original_df["stay_id"]
    )

    overlap_results = {

        "train_validation_stay_overlap":
            len(train_stays & val_stays),

        "train_test_stay_overlap":
            len(train_stays & test_stays),

        "validation_test_stay_overlap":
            len(val_stays & test_stays)
    }

    for name, count in overlap_results.items():

        print(f"{name}: {count}")

        assert count == 0, (
            f"ICU stay leakage detected: {name}"
        )

    combined_stays = (
        train_stays | val_stays | test_stays
    )

    assert combined_stays == original_stays, (
        "Dataset coverage validation failed."
    )

    total_split_rows = (
        len(train_df)
        + len(val_df)
        + len(test_df)
    )

    assert total_split_rows == len(original_df), (
        "Split row counts do not match original dataset."
    )

    print(
        f"Original ICU stays: "
        f"{len(original_stays):,}"
    )

    print(
        f"Combined ICU stays: "
        f"{len(combined_stays):,}"
    )

    print("Dataset coverage: PASSED")

    return overlap_results


# ============================================================
# SUMMARISE EACH DATASET SPLIT
# ============================================================

def summarise_split(
    name,
    df,
    total_records,
    total_patients
):

    total_stays = len(df)

    unique_patients = df[
        "subject_id"
    ].nunique()

    survived = int(
        (df["mortality_target"] == 0).sum()
    )

    mortality_cases = int(
        (df["mortality_target"] == 1).sum()
    )

    assert survived > 0 and mortality_cases > 0, (
        f"{name} does not contain both target classes."
    )

    return {

        "split": name,

        "icu_stays": total_stays,

        "unique_patients": unique_patients,

        "survived": survived,

        "mortality_cases": mortality_cases,

        "mortality_rate_percentage": round(
            mortality_cases / total_stays * 100,
            4
        ),

        "stay_percentage": round(
            total_stays / total_records * 100,
            4
        ),

        "patient_percentage": round(
            unique_patients / total_patients * 100,
            4
        )
    }


def create_split_summary(
    original_df,
    train_df,
    val_df,
    test_df
):

    total_records = len(original_df)

    total_patients = original_df[
        "subject_id"
    ].nunique()

    summary = pd.DataFrame([

        summarise_split(
            "training",
            train_df,
            total_records,
            total_patients
        ),

        summarise_split(
            "validation",
            val_df,
            total_records,
            total_patients
        ),

        summarise_split(
            "testing",
            test_df,
            total_records,
            total_patients
        )
    ])

    print("\nDATASET SPLIT SUMMARY")
    print("=" * 60)

    print(
        summary.to_string(index=False)
    )

    return summary


# ============================================================
# CREATE SPLIT MANIFEST
# ============================================================

def create_split_manifest(
    train_df,
    val_df,
    test_df
):

    identifier_columns = [
        "subject_id",
        "stay_id"
    ]

    train_manifest = train_df[
        identifier_columns
    ].copy()

    train_manifest["split"] = "training"

    val_manifest = val_df[
        identifier_columns
    ].copy()

    val_manifest["split"] = "validation"

    test_manifest = test_df[
        identifier_columns
    ].copy()

    test_manifest["split"] = "testing"

    manifest = pd.concat(
        [
            train_manifest,
            val_manifest,
            test_manifest
        ],
        ignore_index=True
    )

    manifest = manifest.sort_values(
        ["subject_id", "stay_id"]
    ).reset_index(drop=True)

    return manifest


# ============================================================
# VALIDATE SPLIT REPRODUCIBILITY
# ============================================================

def validate_reproducibility(
    df,
    original_manifest
):

    print("\nREPRODUCIBILITY VALIDATION")
    print("=" * 60)

    train_df, val_df, test_df = (
        create_patient_splits(df)
    )

    repeated_manifest = create_split_manifest(
        train_df,
        val_df,
        test_df
    )

    pd.testing.assert_frame_equal(
        original_manifest,
        repeated_manifest
    )

    # Also test patient membership after changing row order
    shuffled_df = df.sample(
        frac=1,
        random_state=99
    ).reset_index(drop=True)

    train_df, val_df, test_df = (
        create_patient_splits(shuffled_df)
    )

    shuffled_manifest = create_split_manifest(
        train_df,
        val_df,
        test_df
    )

    pd.testing.assert_frame_equal(
        original_manifest,
        shuffled_manifest
    )

    print("Repeated split membership: PASSED")

    print("Shuffled row membership: PASSED")

    return True


# ============================================================
# GENERATE DATASET FINGERPRINT
# ============================================================

def generate_dataset_fingerprint(df):

    columns = [
        "subject_id",
        "stay_id",
        "mortality_target",
        *FEATURE_COLUMNS
    ]

    fingerprint_df = df[
        columns
    ].copy()

    for column in FEATURE_COLUMNS:

        fingerprint_df[column] = pd.to_numeric(
            fingerprint_df[column],
            errors="coerce"
        )

    fingerprint_df = fingerprint_df.sort_values(
        ["subject_id", "stay_id"]
    ).reset_index(drop=True)

    dataset_bytes = fingerprint_df.to_csv(
        index=False,
        na_rep="NaN",
        lineterminator="\n"
    ).encode("utf-8")

    return hashlib.sha256(
        dataset_bytes
    ).hexdigest()


# ============================================================
# SAVE VALIDATION RESULTS
# ============================================================

def save_validation_results(
    df,
    summary,
    manifest,
    patient_overlap,
    stay_overlap,
    reproducibility_passed
):

    print("\nSAVING VALIDATION RESULTS")
    print("=" * 60)

    summary_path = (
        OUTPUT_DIR / "v3_split_summary.csv"
    )

    manifest_path = (
        OUTPUT_DIR / "v3_candidate_split_manifest.csv"
    )

    metadata_path = (
        OUTPUT_DIR / "v3_split_metadata.json"
    )

    # Save aggregate statistics
    summary.to_csv(
        summary_path,
        index=False
    )

    # Save split identifiers locally
    manifest.to_csv(
        manifest_path,
        index=False
    )

    # Generate fingerprints
    manifest_hash = hashlib.sha256(
        manifest_path.read_bytes()
    ).hexdigest()

    dataset_hash = generate_dataset_fingerprint(
        df
    )

    metadata = {

        "generated_at":
            datetime.now(timezone.utc).isoformat(),

        "dataset":
            DATASET_NAME,

        "split_status":
            "reconstructed_candidate_split",

        "split_method":
            "GroupShuffleSplit",

        "group_column":
            "subject_id",

        "dataset_order":
            ["subject_id", "stay_id"],

        "total_icu_stays":
            len(df),

        "total_unique_patients":
            int(df["subject_id"].nunique()),

        "target_column":
            "mortality_target",

        "feature_columns":
            list(FEATURE_COLUMNS),

        "test_size":
            TEST_SIZE,

        "validation_size_within_development":
            VALIDATION_SIZE,

        "test_random_state":
            TEST_RANDOM_STATE,

        "validation_random_state":
            VALIDATION_RANDOM_STATE,

        "patient_overlap":
            patient_overlap,

        "stay_overlap":
            stay_overlap,

        "reproducibility_passed":
            reproducibility_passed,

        "dataset_sha256":
            dataset_hash,

        "manifest_sha256":
            manifest_hash,

        "pandas_version":
            pd.__version__,

        "scikit_learn_version":
            sklearn.__version__,

        "original_training_membership_verified":
            False,

        "limitations": [
            "The original training split was not saved.",
            "This manifest represents a reconstructed split.",
            "Matching split counts do not prove original membership.",
            "No model was retrained during this audit."
        ]
    }

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print(f"Summary saved: {summary_path}")

    print(f"Manifest saved: {manifest_path}")

    print(f"Metadata saved: {metadata_path}")

    print(f"Dataset SHA256: {dataset_hash}")

    print(f"Manifest SHA256: {manifest_hash}")


# ============================================================
# MAIN VALIDATION WORKFLOW
# ============================================================

def main():

    print("\nMIMIC-IV V3 PATIENT SPLIT VALIDATION")
    print("=" * 60)

    # Step 1: Load data
    df = load_data()

    # Step 2: Validate identifiers and target
    df = validate_dataset(df)

    # Step 3: Create patient-level splits
    train_df, val_df, test_df = (
        create_patient_splits(df)
    )

    # Step 4: Validate patient overlap
    patient_overlap = validate_patient_overlap(
        train_df,
        val_df,
        test_df
    )

    # Step 5: Validate ICU stay overlap
    stay_overlap = validate_stay_overlap(
        df,
        train_df,
        val_df,
        test_df
    )

    # Step 6: Generate split summary
    summary = create_split_summary(
        df,
        train_df,
        val_df,
        test_df
    )

    # Step 7: Generate split manifest
    manifest = create_split_manifest(
        train_df,
        val_df,
        test_df
    )

    # Step 8: Validate reproducibility
    reproducibility_passed = (
        validate_reproducibility(
            df,
            manifest
        )
    )

    # Step 9: Save validation outputs
    save_validation_results(
        df,
        summary,
        manifest,
        patient_overlap,
        stay_overlap,
        reproducibility_passed
    )

    print("\n" + "=" * 60)

    print("ALL PATIENT SPLIT VALIDATIONS PASSED")

    print("=" * 60)

    print(
        "Note: The reconstructed split has been "
        "validated, but original model training "
        "membership has not been independently verified."
    )


if __name__ == "__main__":

    main()
