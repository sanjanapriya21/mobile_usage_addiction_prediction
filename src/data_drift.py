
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

MIN_RECORDS = 30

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


def generate_drift_report():

    if not REFERENCE_PATH.exists():
        raise FileNotFoundError("Reference training dataset not found.")

    if not CURRENT_PATH.exists():
        raise FileNotFoundError("No incoming prediction records found.")

    reference_df = joblib.load(REFERENCE_PATH)
    current_df = pd.read_csv(CURRENT_PATH)

    if len(current_df) < MIN_RECORDS:
        raise ValueError(
            f"Only {len(current_df)} records found. "
            f"At least {MIN_RECORDS} records are required."
        )

    reference_df = create_engineered_features(reference_df)
    current_df = create_engineered_features(current_df)

    reference_df = reference_df[FEATURES].copy()
    current_df = current_df[FEATURES].copy()

    for column in FEATURES:
        reference_df[column] = pd.to_numeric(
            reference_df[column], errors="coerce"
        )
        current_df[column] = pd.to_numeric(
            current_df[column], errors="coerce"
        )

    reference_df = reference_df.dropna()
    current_df = current_df.dropna()

    if reference_df.empty or current_df.empty:
        raise ValueError("Not enough valid data to generate the report.")

    report = Report(metrics=[DataDriftPreset()])

    snapshot = report.run(
        current_data=current_df,
        reference_data=reference_df
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(REPORT_PATH))

    return len(current_df), REPORT_PATH


if __name__ == "__main__":
    try:
        count, report_path = generate_drift_report()
        print(f"Report generated using {count} valid records.")
        print("Report location:", report_path)

    except Exception as error:
        print("Drift report generation failed:", error)
