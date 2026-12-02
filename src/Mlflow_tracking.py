
import warnings
import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import optuna
import pandas as pd

from optuna.integration.mlflow import MLflowCallback

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_PATH = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_PATH / "data" / "sprint1_preprocessed_df.pkl"
MODEL_PATH = PROJECT_PATH / "models" / "mobile_usage_addiction_final_model.pkl"
REPORTS_PATH = PROJECT_PATH / "reports"

REPORTS_PATH.mkdir(parents=True, exist_ok=True)

df = joblib.load(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# --------------------------------------------------
# 2. FIND TARGET COLUMN
# --------------------------------------------------

target_column = None

for column in df.columns:
    if column.strip().lower().replace(" ", "_") == "addiction_level":
        target_column = column
        break

if target_column is None:
    raise ValueError("Addiction_Level target column was not found.")

print("Target column:", target_column)


# --------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------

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


# --------------------------------------------------
# 4. SELECT FEATURES
# --------------------------------------------------

selected_features = [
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

missing_features = [
    feature for feature in selected_features
    if feature not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing features in dataset: {missing_features}"
    )

X = df[selected_features]
y = df[target_column]

print("Number of features:", len(selected_features))


# --------------------------------------------------
# 5. TRAIN TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# --------------------------------------------------
# 6. MLFLOW TRACKING AND FIVE EXPERIMENTS
# --------------------------------------------------

mlflow.set_tracking_uri(
    "sqlite:///D:/mobile_usage_addiction_prediction/mlflow.db"
)

experiment_names = {
    "Linear_Regression": "Linear_Regression",
    "Decision_Tree": "Decision_Tree",
    "Random_Forest": "Random_Forest",
    "Gradient_Boosting": "Gradient_Boosting",
    "SVR": "SVR"
}

experiment_ids = {}

for model_name, experiment_name in experiment_names.items():

    mlflow.set_experiment(experiment_name)

    experiment = mlflow.get_experiment_by_name(
        experiment_name
    )

    experiment_ids[model_name] = experiment.experiment_id

    print(
        experiment_name,
        "Experiment ID:",
        experiment.experiment_id
    )


# --------------------------------------------------
# 7. CROSS VALIDATION
# --------------------------------------------------

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 8. MODEL OBJECTIVE FUNCTIONS
# --------------------------------------------------

def objective(trial, model_name):

    if model_name == "Linear_Regression":

        params = {
            "fit_intercept": trial.suggest_categorical(
                "fit_intercept", [True, False]
            ),
            "positive": trial.suggest_categorical(
                "positive", [True, False]
            )
        }

        model = LinearRegression(**params)

    elif model_name == "Decision_Tree":

        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 30),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
            "max_features": trial.suggest_categorical(
                "max_features", [None, "sqrt", "log2"]
            )
        }

        model = DecisionTreeRegressor(
            **params,
            random_state=42
        )

    elif model_name == "Random_Forest":

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 300, step=50
            ),
            "max_depth": trial.suggest_int("max_depth", 5, 30),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
            "max_features": trial.suggest_categorical(
                "max_features", [1.0, "sqrt", "log2"]
            )
        }

        model = RandomForestRegressor(
            **params,
            random_state=42,
            n_jobs=-1
        )

    elif model_name == "Gradient_Boosting":

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 50, 250, step=50
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 15
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 8
            ),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0)
        }

        model = GradientBoostingRegressor(
            **params,
            random_state=42
        )

    elif model_name == "SVR":

        params = {
            "C": trial.suggest_float("C", 0.1, 100, log=True),
            "epsilon": trial.suggest_float("epsilon", 0.01, 1.0),
            "kernel": trial.suggest_categorical(
                "kernel", ["linear", "rbf"]
            ),
            "gamma": trial.suggest_categorical(
                "gamma", ["scale", "auto"]
            )
        }

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("svr", SVR(**params))
        ])

    else:
        raise ValueError("Unknown model name")

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=kf,
        scoring="r2",
        n_jobs=-1
    )

    return scores.mean()


# --------------------------------------------------
# 9. MODEL DEFINITIONS
# --------------------------------------------------

model_names = [
    "Linear_Regression",
    "Decision_Tree",
    "Random_Forest",
    "Gradient_Boosting",
    "SVR"
]


# --------------------------------------------------
# 10. OPTUNA HYPERPARAMETER OPTIMIZATION
# --------------------------------------------------

best_models = {}
comparison_results = []

for model_name in model_names:

    print("\n" + "=" * 50)
    print("Optimizing:", model_name)
    print("=" * 50)

    experiment_id = experiment_ids[model_name]

    study = optuna.create_study(
        direction="maximize",
        study_name=model_name
    )

    mlflow_callback = MLflowCallback(
        tracking_uri=mlflow.get_tracking_uri(),
        metric_name="cv_r2",
        mlflow_kwargs={
            "experiment_id": experiment_id,
            "nested": False
        }
    )

    study.optimize(
        lambda trial: objective(trial, model_name),
        n_trials=30,
        callbacks=[mlflow_callback]
    )

    best_params = study.best_params
    best_cv_score = study.best_value

    print("Best parameters:", best_params)
    print("Best CV R2:", best_cv_score)

    best_models[model_name] = {
        "params": best_params,
        "cv_score": best_cv_score
    }


# --------------------------------------------------
# 11. CREATE FINAL MODEL OBJECTS
# --------------------------------------------------

def create_model(model_name, params):

    if model_name == "Linear_Regression":
        return LinearRegression(**params)

    elif model_name == "Decision_Tree":
        return DecisionTreeRegressor(
            **params,
            random_state=42
        )

    elif model_name == "Random_Forest":
        return RandomForestRegressor(
            **params,
            random_state=42,
            n_jobs=-1
        )

    elif model_name == "Gradient_Boosting":
        return GradientBoostingRegressor(
            **params,
            random_state=42
        )

    elif model_name == "SVR":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svr", SVR(**params))
        ])

    else:
        raise ValueError("Unknown model name")


# --------------------------------------------------
# 12. SCIKIT-LEARN AUTOLOGGING
# --------------------------------------------------

mlflow.sklearn.autolog(
    log_models=False,
    log_input_examples=False,
    silent=True
)


# --------------------------------------------------
# 13. TRAIN, EVALUATE AND LOG ALL MODELS
# --------------------------------------------------

for model_name in model_names:

    print("\nTraining final model:", model_name)

    params = best_models[model_name]["params"]
    best_cv_score = best_models[model_name]["cv_score"]

    model = create_model(model_name, params)

    with mlflow.start_run(
        experiment_id=experiment_ids[model_name],
        run_name=f"{model_name}_Final_Model"
    ):

        mlflow.log_param("model_name", model_name)
        mlflow.log_param("target_column", target_column)
        mlflow.log_param("number_of_features", len(selected_features))
        mlflow.log_param("features", ", ".join(selected_features))

        mlflow.log_params(params)
        mlflow.log_metric("best_cv_r2", best_cv_score)

        model.fit(X_train, y_train)

        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        train_mae = mean_absolute_error(y_train, y_train_pred)
        train_rmse = mean_squared_error(y_train, y_train_pred) ** 0.5
        train_r2 = r2_score(y_train, y_train_pred)

        test_mae = mean_absolute_error(y_test, y_test_pred)
        test_rmse = mean_squared_error(y_test, y_test_pred) ** 0.5
        test_r2 = r2_score(y_test, y_test_pred)

        mlflow.log_metrics({
            "train_mae": train_mae,
            "train_rmse": train_rmse,
            "train_r2": train_r2,
            "test_mae": test_mae,
            "test_rmse": test_rmse,
            "test_r2": test_r2
        })

        # Use cloudpickle to avoid the skops trusted-type error
        mlflow.sklearn.log_model(
            sk_model=model,
            name=f"{model_name}_model",
            serialization_format="cloudpickle"
        )

        comparison_results.append({
            "model": model_name,
            "cv_r2": best_cv_score,
            "train_r2": train_r2,
            "test_r2": test_r2,
            "test_mae": test_mae,
            "test_rmse": test_rmse
        })

        # Save comparison CSV after every completed model
        results_df = pd.DataFrame(comparison_results)

        results_df = results_df.sort_values(
            by="test_r2",
            ascending=False
        )

        results_df.to_csv(
            REPORTS_PATH / "model_comparison.csv",
            index=False
        )

        print("CV R2:", best_cv_score)
        print("Training R2:", train_r2)
        print("Testing R2:", test_r2)
        print("Testing MAE:", test_mae)
        print("Testing RMSE:", test_rmse)

        print("Model comparison CSV updated successfully!")


# --------------------------------------------------
# 14. COMPARE MODELS
# --------------------------------------------------

results_df = pd.DataFrame(comparison_results)

results_df = results_df.sort_values(
    by="test_r2",
    ascending=False
)

print("\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 15. SAVE MODEL COMPARISON CSV
# --------------------------------------------------

results_df.to_csv(
    REPORTS_PATH / "model_comparison.csv",
    index=False
)

print("\nModel comparison CSV saved successfully!")

print(
    "Report path:",
    REPORTS_PATH / "model_comparison.csv"
)


# --------------------------------------------------
# 16. SAVE BEST MODEL LOCALLY
# --------------------------------------------------

best_model_name = results_df.iloc[0]["model"]

best_model_params = best_models[best_model_name]["params"]

best_model = create_model(
    best_model_name,
    best_model_params
)

best_model.fit(X_train, y_train)

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(
    {
        "model": best_model,
        "features": selected_features,
        "model_name": best_model_name
    },
    MODEL_PATH
)

print("\nBest model:", best_model_name)
print("Best model saved successfully!")
print("Model path:", MODEL_PATH)


# --------------------------------------------------
# 17. LOG COMPLETE BEST MODEL PACKAGE IN MLFLOW
# --------------------------------------------------

print("\nLogging complete best model package...")

with tempfile.TemporaryDirectory() as temp_dir:

    model_package_path = Path(temp_dir) / "best_model"

    mlflow.sklearn.save_model(
        sk_model=best_model,
        path=str(model_package_path),
        serialization_format="cloudpickle"
    )

    with mlflow.start_run(
        experiment_id=experiment_ids[best_model_name],
        run_name=f"{best_model_name}_Best_Model_Artifact"
    ):

        mlflow.log_param("best_model_name", best_model_name)

        mlflow.log_param(
            "number_of_features",
            len(selected_features)
        )

        mlflow.log_param(
            "features",
            ", ".join(selected_features)
        )

        mlflow.log_artifacts(
            str(model_package_path)
        )


# --------------------------------------------------
# 18. COMPLETION
# --------------------------------------------------

print("\n" + "=" * 50)
print("MLFLOW TRACKING COMPLETED SUCCESSFULLY!")
print("=" * 50)

print("Best model:", best_model_name)
print("Model saved at:", MODEL_PATH)

print(
    "Comparison report saved at:",
    REPORTS_PATH / "model_comparison.csv"
)
