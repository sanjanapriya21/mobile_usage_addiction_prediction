
import streamlit as st
import sys
import pandas as pd
import streamlit.components.v1 as components
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Mobile Addiction | MLOps Dashboard",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# 2. PROJECT PATHS AND MODEL
# --------------------------------------------------

PROJECT_PATH = Path(__file__).resolve().parent.parent

sys.path.append(str(PROJECT_PATH / "src"))

from preprocessing import predict_addiction

MODEL_PATH = PROJECT_PATH / "models" / "mobile_usage_addiction_final_model.pkl"
REPORT_PATH = PROJECT_PATH / "reports" / "model_comparison.csv"
DRIFT_REPORT_PATH = PROJECT_PATH / "reports" / "data_drift_report.html"

# Path for storing prediction inputs
INFERENCE_LOG_PATH = (
    PROJECT_PATH / "data" / "monitoring" / "inference_logs.csv"
)

# --------------------------------------------------
# 3. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0B1220;
    color: #F8FAFC;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background-color: #111C30;
}

.dashboard-title {
    font-size: 32px;
    font-weight: 700;
    color: #FFFFFF;
}

.dashboard-subtitle {
    color: #94A3B8;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-heading {
    font-size: 22px;
    font-weight: 600;
    color: #E2E8F0;
    margin-bottom: 15px;
}

.metric-card {
    background: #17243A;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #263852;
}

.metric-label {
    color: #94A3B8;
    font-size: 14px;
}

.metric-value {
    color: #FFFFFF;
    font-size: 25px;
    font-weight: 700;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background-color: #6366F1;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: 600;
    padding: 10px 20px;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background-color: #4F46E5;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 4. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 📱 Mobile Addiction Prediction System")

    st.markdown("---")

    st.markdown("### System Status")

    if MODEL_PATH.exists():
        st.success("Model file found")
    else:
        st.error("Model file not found")

    st.markdown("---")

    st.markdown("### Project Information")

    st.write("**Problem Type:** Regression")
    st.write("**Target:** Addiction Level")
    st.write("**Models:** 5 Regressors")
    st.write("**Experiment Tool:** MLflow")

    st.markdown("---")

    st.caption("Machine Learning Project")

# --------------------------------------------------
# 5. DASHBOARD HEADER
# --------------------------------------------------

st.markdown(
    '<div class="dashboard-title">Mobile Usage Addiction Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="dashboard-subtitle">'
    'Machine Learning based prediction and model performance dashboard'
    '</div>',
    unsafe_allow_html=True
)

# --------------------------------------------------
# 6. DASHBOARD TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Overview",
    "🔍 Live Prediction",
    "📊 Model Performance",
    "⚙️ MLflow Tracking",
    "📈 Data Drift Monitoring"
])

# --------------------------------------------------
# TAB 1: OVERVIEW
# --------------------------------------------------

with tab1:

    st.markdown(
        '<div class="section-heading">Dashboard Overview</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Problem Type</div>
            <div class="metric-value">Regression</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Algorithms</div>
            <div class="metric-value">05</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Experiment Tracking</div>
            <div class="metric-value">MLflow</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("About This Project")

    st.write("""
    This project predicts mobile usage addiction levels using
    Machine Learning regression algorithms.

    It uses mobile usage patterns, sleep, exercise, social
    interactions and other behavioural features to estimate
    the addiction level.
    """)

    st.subheader("Machine Learning Workflow")

    st.info(
        "Data Preparation → Feature Engineering → Model Training "
        "→ Optuna Optimization → MLflow Tracking → Prediction"
    )

# --------------------------------------------------
# TAB 2: LIVE PREDICTION
# --------------------------------------------------

with tab2:

    st.markdown(
        '<div class="section-heading">Live Addiction Prediction</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter the details below to estimate the addiction level."
    )

    with st.form("prediction_form"):

        st.subheader("📱 Mobile Usage Details")

        col1, col2, col3 = st.columns(3)

        with col1:

            daily_usage_hours = st.number_input(
                "Daily Usage Hours",
                min_value=0.0,
                value=5.0
            )

            phone_checks_per_day = st.number_input(
                "Phone Checks Per Day",
                min_value=0.0,
                value=50.0
            )

            apps_used_daily = st.number_input(
                "Apps Used Daily",
                min_value=0.0,
                value=10.0
            )

            screen_time_before_bed = st.number_input(
                "Screen Time Before Bed",
                min_value=0.0,
                value=1.0
            )

            weekend_usage_hours = st.number_input(
                "Weekend Usage Hours",
                min_value=0.0,
                value=6.0
            )

        with col2:

            time_on_social_media = st.number_input(
                "Time on Social Media",
                min_value=0.0,
                value=2.0
            )

            time_on_gaming = st.number_input(
                "Time on Gaming",
                min_value=0.0,
                value=1.0
            )

            time_on_education = st.number_input(
                "Time on Education",
                min_value=0.0,
                value=1.0
            )

            sleep_hours = st.number_input(
                "Sleep Hours",
                min_value=0.0,
                value=7.0
            )

            exercise_hours = st.number_input(
                "Exercise Hours",
                min_value=0.0,
                value=1.0
            )

        with col3:

            anxiety_level = st.number_input(
                "Anxiety Level",
                value=5.0
            )

            depression_level = st.number_input(
                "Depression Level",
                value=5.0
            )

            self_esteem = st.number_input(
                "Self Esteem",
                value=5.0
            )

            social_interactions = st.number_input(
                "Social Interactions",
                value=5.0
            )

            interllectual_performance = st.number_input(
                "Intellectual Performance",
                value=50.0
            )

        st.markdown("---")

        submit = st.form_submit_button(
            "🔍 Predict Addiction Level",
            use_container_width=True
        )

    if submit:

        input_data = {
            "daily_usage_hours": daily_usage_hours,
            "sleep_hours": sleep_hours,
            "interllectual_performance": interllectual_performance,
            "social_interactions": social_interactions,
            "exercise_hours": exercise_hours,
            "anxiety_level": anxiety_level,
            "depression_level": depression_level,
            "self_esteem": self_esteem,
            "screen_time_before_bed": screen_time_before_bed,
            "phone_checks_per_day": phone_checks_per_day,
            "apps_used_daily": apps_used_daily,
            "time_on_social_media": time_on_social_media,
            "time_on_gaming": time_on_gaming,
            "time_on_education": time_on_education,
            "weekend_usage_hours": weekend_usage_hours
        }

        try:

            # Make prediction
            result = predict_addiction(input_data)

            # Save prediction inputs for data drift monitoring
            try:

                INFERENCE_LOG_PATH.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                log_data = pd.DataFrame([{
                    **input_data,
                    "timestamp": pd.Timestamp.now(tz="UTC"),
                    "predicted_score": result
                }])

                log_data.to_csv(
                    INFERENCE_LOG_PATH,
                    mode="a",
                    header=not INFERENCE_LOG_PATH.exists(),
                    index=False
                )

                st.success("Prediction inputs saved for drift monitoring.")

            except Exception as log_error:

                st.warning(
                    f"Prediction completed, but input logging failed: {log_error}"
                )

            st.markdown("---")

            st.subheader("🎯 Prediction Result")

            st.metric(
                label="Predicted Addiction Level",
                value=f"{result:.2f}"
            )

            st.success("Prediction completed successfully!")

        except Exception as error:

            st.error(f"Prediction error: {error}")

# --------------------------------------------------
# TAB 3: MODEL PERFORMANCE
# --------------------------------------------------

with tab3:

    st.markdown(
        '<div class="section-heading">Model Performance Comparison</div>',
        unsafe_allow_html=True
    )

    if REPORT_PATH.exists():

        results_df = pd.read_csv(REPORT_PATH)

        st.subheader("Model Comparison Table")

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Performance Visualization")

        numeric_columns = results_df.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_columns:

            selected_metric = st.selectbox(
                "Select Performance Metric",
                numeric_columns
            )

            st.bar_chart(
                results_df.set_index(results_df.columns[0])[
                    selected_metric
                ]
            )

        else:

            st.info("No numeric performance metrics found.")

    else:

        st.warning(
            "Model comparison report is not available yet."
        )

        st.write(
            "Save your training results as "
            "`reports/model_comparison.csv` to display "
            "the model comparison here."
        )

# --------------------------------------------------
# TAB 4: MLFLOW TRACKING
# --------------------------------------------------

with tab4:

    st.markdown(
        '<div class="section-heading">MLflow Experiment Tracking</div>',
        unsafe_allow_html=True
    )

    st.write("""
    MLflow is used in this project to track machine learning
    experiments, hyperparameters, cross-validation scores,
    evaluation metrics and trained model artifacts.
    """)

    st.subheader("Experiment Configuration")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Optimization Tool**")
        st.write("Optuna")

        st.markdown("**Cross Validation**")
        st.write("5-Fold KFold")

        st.markdown("**Optimization Metric**")
        st.write("R² Score")

    with col2:

        st.markdown("**Experiment Tracking**")
        st.write("MLflow")

        st.markdown("**Hyperparameter Trials**")
        st.write("30 trials per model")

        st.markdown("**Model Algorithms**")

        st.write(
            "Linear Regression, Decision Tree, "
            "Random Forest, Gradient Boosting, SVR"
        )

    st.markdown("---")

    st.subheader("MLflow Tracking Database")

    mlflow_db = PROJECT_PATH / "mlflow.db"

    if mlflow_db.exists():

        st.success("MLflow database found.")

    else:

        st.warning("MLflow database not found.")

    st.markdown("### Open MLflow UI")

    st.code(
        'mlflow ui --backend-store-uri '
        '"sqlite:///D:/mobile_usage_addiction_prediction/mlflow.db" '
        '--port 5000',
        language="powershell"
    )

    st.markdown(
        "[Open MLflow Dashboard](http://localhost:5000)"
    )

# --------------------------------------------------
# TAB 5: DATA DRIFT MONITORING
# --------------------------------------------------

with tab5:

    st.markdown(
        '<div class="section-heading">Data Drift Monitoring</div>',
        unsafe_allow_html=True
    )

    st.write("""
    This section monitors changes in incoming mobile usage data
    compared with the reference training dataset.

    Evidently AI is used to detect changes in the data distribution.
    """)

    st.markdown("---")

    st.subheader("Incoming Prediction Data")

    if INFERENCE_LOG_PATH.exists():

        inference_df = pd.read_csv(INFERENCE_LOG_PATH)

        st.success(
            f"{len(inference_df)} prediction records saved."
        )

        st.dataframe(
            inference_df.tail(10),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No prediction inputs have been saved yet. "
            "Submit a prediction in the Live Prediction tab first."
        )

    st.markdown("---")

    st.subheader("Evidently Data Drift Report")

    if DRIFT_REPORT_PATH.exists():

        st.success("Data Drift Report found.")

        with open(
            DRIFT_REPORT_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            drift_html = file.read()

        components.html(
            drift_html,
            height=1000,
            scrolling=True
        )

    else:

        st.info(
            "The data drift report has not been generated yet."
        )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "Mobile Usage Addiction Prediction | "
    "Machine Learning & MLOps Dashboard"
)