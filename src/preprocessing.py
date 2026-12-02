
import joblib
import pandas as pd

from pathlib import Path


# --------------------------------------------------
# 1. FIND AND LOAD SAVED MODEL
# --------------------------------------------------

PROJECT_PATH = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_PATH
    / "models"
    / "mobile_usage_addiction_final_model.pkl"
)

model_bundle = joblib.load(MODEL_PATH)

model = model_bundle["model"]

# Get feature names from the saved model bundle
selected_features = model_bundle["features"]

print("Model loaded successfully!")
print("Model name:", model_bundle["model_name"])
print("Number of selected features:", len(selected_features))


# --------------------------------------------------
# 2. PREPROCESS INPUT DATA
# --------------------------------------------------

def preprocess_input(input_data):

    input_df = pd.DataFrame(input_data).copy()

    # Create engineered features

    input_df["total_entertainment_hours"] = (
        input_df["time_on_social_media"]
        + input_df["time_on_gaming"]
    )

    input_df["entertainment_usage_ratio"] = (
        input_df["total_entertainment_hours"]
        / input_df["daily_usage_hours"].replace(0, 1)
    )

    input_df["non_educational_usage_hours"] = (
        input_df["daily_usage_hours"]
        - input_df["time_on_education"]
    )

    # Apply the same caps used in your earlier preprocessing,
    # if these caps were also applied to your training dataset.

    caps = {
        "exercise_hours": 3.00,
        "weekend_usage_hours": 11.45,
        "daily_usage_hours": 10.45,
        "screen_time_before_bed": 2.45
    }

    for column, limit in caps.items():

        if column in input_df.columns:

            input_df[column] = input_df[column].clip(
                upper=limit
            )

    # Check whether all required model features are available

    missing_features = [
        feature for feature in selected_features
        if feature not in input_df.columns
    ]

    if missing_features:

        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Keep features in the exact training order

    input_df = input_df[selected_features]

    return input_df


# --------------------------------------------------
# 3. PREDICTION FUNCTION
# --------------------------------------------------

def predict_addiction(input_data):

    input_df = pd.DataFrame([input_data])

    processed_input = preprocess_input(input_df)

    prediction = model.predict(processed_input)

    return float(prediction[0])
