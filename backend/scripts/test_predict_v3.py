
import pandas as pd
from sqlalchemy import text

from app.database import engine
from app.ml.predict_v3 import MortalityPredictor
from app.ml.preprocessing_v3 import FEATURE_COLUMNS


def test_prediction():

    print("\nMIMIC-IV V3 MORTALITY PREDICTION TEST")

    # Load one real ICU stay from the feature table.
    # Do not use mortality_target as an input feature.
    columns = [
        "stay_id",
        "subject_id",
        *FEATURE_COLUMNS,
    ]

    query = text(f"""
        SELECT {", ".join(columns)}
        FROM ml.mortality_features_v3_clean
        ORDER BY stay_id
        LIMIT 1
    """)

    with engine.connect() as connection:
        df = pd.read_sql(query, connection)

    if df.empty:
        raise ValueError("No ICU records found.")

    row = df.iloc[0]

    stay_id = int(row["stay_id"])
    subject_id = int(row["subject_id"])

    features = {
        column: (
            None if pd.isna(row[column])
            else float(row[column])
        )
        for column in FEATURE_COLUMNS
    }

    print(f"\nICU Stay ID: {stay_id}")
    print(f"Subject ID: {subject_id}")

    print("\nClinical features:")
    for feature, value in features.items():
        print(f"{feature}: {value}")

    # Load the trained Random Forest model
    predictor = MortalityPredictor()

    # Generate mortality prediction
    result = predictor.predict(features)

    print("\nPREDICTION RESULT")
    print("--------------------------")

    for key, value in result.items():
        print(f"{key}: {value}")

    print("\nPrediction test completed successfully!")


if __name__ == "__main__":
    test_prediction()
