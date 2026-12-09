
from pathlib import Path


# Project directories
PROJECT_DIR = Path(__file__).resolve().parents[3]

BACKEND_DIR = PROJECT_DIR / "backend"

VALIDATION_DIR = (
    BACKEND_DIR / "outputs" / "validation"
)

EXPERIMENT_DIR = (
    PROJECT_DIR / "models" / "experiments" / "v3_1"
)


# Experiment configuration
EXPERIMENT_VERSION = "v3_1"

DATASET_NAME = "ml.mortality_features_v3_clean"

TARGET_COLUMN = "mortality_target"

GROUP_COLUMN = "subject_id"

OBSERVATION_WINDOW_HOURS = 24

RANDOM_STATE = 42

MODEL_SELECTION_METRIC = "average_precision"


# Saved validation files
SPLIT_MANIFEST_PATH = (
    VALIDATION_DIR / "v3_candidate_split_manifest.csv"
)

SPLIT_METADATA_PATH = (
    VALIDATION_DIR / "v3_split_metadata.json"
)


# Logistic Regression configuration
LOGISTIC_REGRESSION_PARAMS = {

    "max_iter": 1000,

    "random_state": RANDOM_STATE
}


# Random Forest configuration
RANDOM_FOREST_PARAMS = {

    "n_estimators": 200,

    "max_depth": 12,

    "min_samples_leaf": 10,

    "random_state": RANDOM_STATE,

    "n_jobs": -1
}
