
from sklearn.model_selection import GroupShuffleSplit


def split_patient_data(df, feature_columns):
    """
    Split data into:
    70% training patients
    15% validation patients
    15% testing patients

    No patient appears in multiple splits.
    """

    X = df[feature_columns]
    y = df["mortality_target"].astype(int)
    groups = df["subject_id"]

    # First split: 70% train, 30% temporary
    splitter1 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=42,
    )

    train_idx, temp_idx = next(
        splitter1.split(X, y, groups=groups)
    )

    # Split temporary group equally
    X_temp = X.iloc[temp_idx]
    y_temp = y.iloc[temp_idx]
    groups_temp = groups.iloc[temp_idx]

    splitter2 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=43,
    )

    val_local_idx, test_local_idx = next(
        splitter2.split(
            X_temp,
            y_temp,
            groups=groups_temp,
        )
    )

    val_idx = temp_idx[val_local_idx]
    test_idx = temp_idx[test_local_idx]

    # Confirm patient isolation
    train_patients = set(groups.iloc[train_idx])
    val_patients = set(groups.iloc[val_idx])
    test_patients = set(groups.iloc[test_idx])

    assert train_patients.isdisjoint(val_patients)
    assert train_patients.isdisjoint(test_patients)
    assert val_patients.isdisjoint(test_patients)

    print("\nPatient-grouped split completed")
    print(f"Train admissions: {len(train_idx):,}")
    print(f"Validation admissions: {len(val_idx):,}")
    print(f"Test admissions: {len(test_idx):,}")

    for name, idx in [
        ("Train", train_idx),
        ("Validation", val_idx),
        ("Test", test_idx),
    ]:
        print(
            f"{name} mortality rate: "
            f"{y.iloc[idx].mean() * 100:.2f}%"
        )

    return {
        "X_train": X.iloc[train_idx],
        "X_val": X.iloc[val_idx],
        "X_test": X.iloc[test_idx],
        "y_train": y.iloc[train_idx],
        "y_val": y.iloc[val_idx],
        "y_test": y.iloc[test_idx],
    }
