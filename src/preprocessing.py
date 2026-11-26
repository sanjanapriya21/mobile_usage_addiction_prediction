
import joblib
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer


# Find the saved model
PROJECT_PATH = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_PATH
    / "models"
    / "mobile_usage_addiction_final_model.pkl"
)


# Load the saved model bundle
model_bundle = joblib.load(MODEL_PATH)

model = model_bundle["model"]
selected_features = model_bundle["selected_features"]


# Preprocessing function
def preprocess_input(input_data):

    input_df = pd.DataFrame(input_data)

    missing_features = [
        feature for feature in selected_features
        if feature not in input_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    input_df = input_df[selected_features].copy()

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

    return input_df


# Build ML Pipeline
ml_pipeline = Pipeline([
    (
        "preprocessing",
        FunctionTransformer(
            preprocess_input,
            validate=False
        )
    ),
    ("model", model)
])


# Prediction function
def predict_addiction(input_data):

    input_df = pd.DataFrame([input_data])

    prediction = ml_pipeline.predict(input_df)

    return float(prediction[0])
