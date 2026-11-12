from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import(
    OneHotEncoder,
    StandardScaler,
)
NUMERICAL_FEATURES = [
    'age_at_admission',
]
CATEGORICAL_FEATURES = [
    'gender',
    'admission_type',
    'admission_location',
    'insurance'
]
FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

def create_preprocessor():
    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline([
      (
        'imputer',
        SimpleImputer(
        strategy = 'constant',
        fill_value = 'Unknown',
        ),
      ),
      (
          'encoder',
          OneHotEncoder(handle_unknown=
                        'ignore'),
      ),
    ])

    preprocessor = ColumnTransformer([
        (
            'numeric',
            numeric_pipeline,
            NUMERICAL_FEATURES,
        ),
        (
            'categorical',
            categorical_pipeline,
            CATEGORICAL_FEATURES,
        ),
    ])
    return preprocessor