
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance

from app.ml.train_v3 import load_data, prepare_data


PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_DIR / "models"

MODEL_PATH = MODEL_DIR / "v3_random_forest.joblib"


def analyze_feature_importance():

    print("\nMIMIC-IV V3 FEATURE IMPORTANCE ANALYSIS")

    model = joblib.load(MODEL_PATH)

    df = load_data()

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = prepare_data(df)

    print("\nCalculating permutation importance...")

    result = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="average_precision",
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame({
        "feature": X_val.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })

    importance_df = importance_df.sort_values(
        by="importance_mean",
        ascending=False,
    )

    print("\nFEATURE IMPORTANCE RESULTS")
    print(importance_df.to_string(index=False))

    csv_path = MODEL_DIR / "v3_feature_importance.csv"

    importance_df.to_csv(csv_path, index=False)

    plot_df = importance_df.sort_values(
        by="importance_mean",
        ascending=True,
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        plot_df["feature"],
        plot_df["importance_mean"],
        xerr=plot_df["importance_std"],
    )

    plt.xlabel("Decrease in average precision when shuffled")
    plt.ylabel("Clinical features")
    plt.title("MIMIC-IV V3 Random Forest Feature Importance")

    plt.tight_layout()

    plot_path = MODEL_DIR / "v3_feature_importance.png"

    plt.savefig(plot_path, dpi=200)
    plt.show()

    print(f"\nCSV saved: {csv_path}")
    print(f"Plot saved: {plot_path}")


if __name__ == "__main__":
    analyze_feature_importance()
