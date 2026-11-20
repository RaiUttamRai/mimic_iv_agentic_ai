from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NUMERICAL_FEATURES = [
    "heart_rate_mean",
    "heart_rate_min",
    "heart_rate_max",
    "resp_rate_mean",
    "spo2_mean",
    "map_mean",
    "lactate_mean",
    "creatinine_mean",
    "hemoglobin_mean",
    "platelets_mean",
    "wbc_mean",
]

FEATURE_COLUMNS = NUMERICAL_FEATURES.copy()


def create_preprocessor():
    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True,
                keep_empty_features=True,
            ),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
    ])

    return ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERICAL_FEATURES,
        ),
    ])