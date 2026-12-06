
from pathlib import Path

import matplotlib

# Use a non-interactive backend
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import shap

from app.ml.explain_v3 import explain_mortality_v3


BACKEND_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = BACKEND_DIR / "outputs" / "shap"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


FEATURE_LABELS = {
    "heart_rate_mean": "Mean Heart Rate",
    "heart_rate_min": "Minimum Heart Rate",
    "heart_rate_max": "Maximum Heart Rate",
    "resp_rate_mean": "Respiratory Rate",
    "spo2_mean": "Oxygen Saturation (SpO2)",
    "map_mean": "Mean Arterial Pressure",
    "lactate_mean": "Lactate",
    "creatinine_mean": "Creatinine",
    "hemoglobin_mean": "Hemoglobin",
    "platelets_mean": "Platelets",
    "wbc_mean": "White Blood Cells"
}


def create_shap_visualizations(
    features: dict,
    patient_name: str
):

    print("\nSHAP VISUALIZATION STARTED")

    # Restrict the filename to safe characters
    if not patient_name or not all(
        char.isalnum() or char in "_-"
        for char in patient_name
    ):
        raise ValueError("Invalid patient name.")

    # Generate existing SHAP explanation
    result = explain_mortality_v3(features)

    contributions = result[
        "grouped_contributions"
    ]

    # Extract grouped SHAP values
    shap_values = np.array(
        [
            item["shap_value"]
            for item in contributions
        ]
    )

    # Extract readable feature names
    feature_names = [
        FEATURE_LABELS.get(
            item["feature"],
            item["feature"]
        )
        for item in contributions
    ]

    # Preserve original clinical values
    feature_values = np.array(
        [
            np.nan
            if item["original_value"] is None
            else item["original_value"]
            for item in contributions
        ],
        dtype=float
    )

    # Convert probability to percentage
    base_percentage = (
        result["base_probability"] * 100
    )

    # Convert contributions to percentage points
    shap_percentage_points = shap_values * 100

    # Construct grouped SHAP explanation
    explanation = shap.Explanation(
        values=shap_percentage_points,
        base_values=base_percentage,
        data=feature_values,
        feature_names=feature_names
    )

    # ---------------------------------------
    # 1. WATERFALL PLOT
    # ---------------------------------------

    waterfall_path = (
        OUTPUT_DIR
        / f"{patient_name}_waterfall.png"
    )

    plt.figure()

    shap.plots.waterfall(
        explanation,
        max_display=11,
        show=False
    )

    plt.title(
        "Mortality Prediction - SHAP Waterfall"
    )

    plt.xlabel(
        "Model output (%) / contributions (pp)"
    )

    plt.savefig(
        waterfall_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")

    print(
        "Waterfall plot saved:",
        waterfall_path
    )

    # ---------------------------------------
    # 2. FEATURE CONTRIBUTION BAR CHART
    # ---------------------------------------

    bar_path = (
        OUTPUT_DIR
        / f"{patient_name}_contributions.png"
    )

    # Sort from smallest to largest absolute value
    sorted_indices = np.argsort(
        np.abs(shap_percentage_points)
    )

    sorted_values = shap_percentage_points[
        sorted_indices
    ]

    sorted_names = [
        feature_names[index]
        for index in sorted_indices
    ]

    colors = [
        "#dc2626" if value > 0
        else "#16a34a" if value < 0
        else "#94a3b8"
        for value in sorted_values
    ]

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    bars = ax.barh(
        sorted_names,
        sorted_values,
        color=colors
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:+.2f}"
            for value in sorted_values
        ],
        padding=4
    )

    ax.set_xlabel(
        "SHAP Contribution (Percentage Points)"
    )

    ax.set_title(
        "Individual Clinical Feature Contributions\n"
        f"Predicted Mortality: "
        f"{result['mortality_percentage']:.2f}%"
    )

    ax.margins(x=0.2)

    ax.grid(
        axis="x",
        alpha=0.2
    )

    fig.tight_layout()

    fig.savefig(
        bar_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        "Contribution plot saved:",
        bar_path
    )

    # ---------------------------------------
    # 3. FORCE PLOT
    # ---------------------------------------

    force_path = (
        OUTPUT_DIR
        / f"{patient_name}_force.html"
    )

    force_plot = shap.force_plot(
        base_percentage,
        shap_percentage_points,
        features=feature_values,
        feature_names=feature_names,
        link="identity",
        matplotlib=False
    )

    shap.save_html(
        str(force_path),
        force_plot
    )

    print(
        "Force plot saved:",
        force_path
    )

    print("\nSHAP VISUALIZATION COMPLETED")

    return {
        "patient_name": patient_name,

        "mortality_percentage":
            result["mortality_percentage"],

        "baseline_percentage":
            result["base_percentage"],

        "waterfall_plot":
            str(waterfall_path),

        "contribution_plot":
            str(bar_path),

        "force_plot":
            str(force_path)
    }
