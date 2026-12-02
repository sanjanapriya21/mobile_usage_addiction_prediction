
import joblib
import pandas as pd

from pathlib import Path
from evidently import Report
from evidently.presets import DataDriftPreset


# Project paths
PROJECT_PATH = Path(__file__).resolve().parent.parent

REFERENCE_PATH = PROJECT_PATH / "data" / "sprint1_preprocessed_df.pkl"
CURRENT_PATH = PROJECT_PATH / "data" / "monitoring" / "inference_logs.csv"
REPORT_PATH = PROJECT_PATH / "reports" / "data_drift_report.html"


# Features used by the saved model
FEATURES = [
    "daily_usage_hours",
    "sleep_hours",
    "interllectual_performance",
    "social_interactions",
    "exercise_hours",
    "anxiety_level",
    "depression_level",
    "self_esteem",
    "screen_time_before_bed",
    "phone_checks_per_day",
    "apps_used_daily",
    "time_on_social_media",
    "time_on_gaming",
    "time_on_education",
    "weekend_usage_hours",
    "total_entertainment_hours",
    "entertainment_usage_ratio",
    "non_educational_usage_hours"
]


def create_engineered_features(df):

    df = df.copy()

    df["total_entertainment_hours"] = (
        df["time_on_social_media"] + df["time_on_gaming"]
    )

    df["entertainment_usage_ratio"] = (
        df["total_entertainment_hours"]
        / df["daily_usage_hours"].replace(0, 1)
    )

    df["non_educational_usage_hours"] = (
        df["daily_usage_hours"] - df["time_on_education"]
    )

    return df


def main():

    print("Loading reference training data...")

    reference_df = joblib.load(REFERENCE_PATH)

    print("Loading incoming prediction data...")

    if not CURRENT_PATH.exists():
        print("No incoming prediction data found.")
        return

    current_df = pd.read_csv(CURRENT_PATH)

    if len(current_df) < 30:
        print(
            f"Only {len(current_df)} prediction records found. "
            "Collect at least 30 records before generating the report."
        )
        return

    # Create the same engineered features
    reference_df = create_engineered_features(reference_df)
    current_df = create_engineered_features(current_df)

    # Keep only the model input features
    reference_df = reference_df[FEATURES].copy()
    current_df = current_df[FEATURES].copy()

    # Ensure numeric columns have numeric values
    for column in FEATURES:
        reference_df[column] = pd.to_numeric(
            reference_df[column], errors="coerce"
        )

        current_df[column] = pd.to_numeric(
            current_df[column], errors="coerce"
        )

    # Remove missing values
    reference_df = reference_df.dropna()
    current_df = current_df.dropna()

    if len(reference_df) == 0 or len(current_df) == 0:
        print("Not enough valid data to generate the drift report.")
        return

    print("Generating Evidently data drift report...")

    report = Report(
        metrics=[
            DataDriftPreset()
        ]
    )

    snapshot = report.run(
        current_data=current_df,
        reference_data=reference_df
    )

    # Save HTML report
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    snapshot.save_html(str(REPORT_PATH))

    print("Data drift report generated successfully!")
    print("Report location:", REPORT_PATH)


if __name__ == "__main__":
    main()
