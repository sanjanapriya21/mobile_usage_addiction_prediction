
import streamlit as st
import sys
from pathlib import Path

# Connect the app with the src folder
PROJECT_PATH = Path(__file__).resolve().parent.parent

sys.path.append(str(PROJECT_PATH / "src"))

from preprocessing import predict_addiction


# Page settings
st.set_page_config(
    page_title="Mobile Addiction Prediction",
    page_icon="📱",
    layout="wide"
)


# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}

.main-title {
    text-align: center;
    color: #253858;
    font-size: 36px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 17px;
    margin-bottom: 25px;
}

.section-title {
    color: #253858;
    font-size: 21px;
    font-weight: bold;
    padding-bottom: 8px;
}

div.stButton > button {
    background-color: #5267df;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #354bc2;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# Header
st.markdown(
    '<div class="main-title">📱 Mobile Usage Addiction Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Understand mobile usage patterns through Machine Learning</div>',
    unsafe_allow_html=True
)

st.info(
    "Enter the details below and click Predict to estimate the addiction level."
)


# Input form
with st.form("prediction_form"):

    st.markdown(
        '<div class="section-title">📊 Mobile Usage Details</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        daily_usage_hours = st.number_input(
            "Daily Usage Hours", min_value=0.0, value=5.0
        )

        phone_checks_per_day = st.number_input(
            "Phone Checks Per Day", min_value=0.0, value=50.0
        )

        apps_used_daily = st.number_input(
            "Apps Used Daily", min_value=0.0, value=10.0
        )

        screen_time_before_bed = st.number_input(
            "Screen Time Before Bed", min_value=0.0, value=1.0
        )

        weekend_usage_hours = st.number_input(
            "Weekend Usage Hours", min_value=0.0, value=6.0
        )

    with col2:
        time_on_social_media = st.number_input(
            "Time on Social Media", min_value=0.0, value=2.0
        )

        time_on_gaming = st.number_input(
            "Time on Gaming", min_value=0.0, value=1.0
        )

        time_on_education = st.number_input(
            "Time on Education", min_value=0.0, value=1.0
        )

        sleep_hours = st.number_input(
            "Sleep Hours", min_value=0.0, value=7.0
        )

        exercise_hours = st.number_input(
            "Exercise Hours", min_value=0.0, value=1.0
        )

    with col3:
        anxiety_level = st.number_input(
            "Anxiety Level", value=5.0
        )

        depression_level = st.number_input(
            "Depression Level", value=5.0
        )

        self_esteem = st.number_input(
            "Self Esteem", value=5.0
        )

        social_interactions = st.number_input(
            "Social Interactions", value=5.0
        )

        interllectual_performance = st.number_input(
            "Intellectual Performance", value=50.0
        )

    st.markdown("---")

    submit = st.form_submit_button(
        "🔍 Predict Addiction Level"
    )


# Prediction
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
        result = predict_addiction(input_data)

        st.markdown("---")
        st.subheader("🎯 Prediction Result")

        st.success(
            f"Predicted Addiction Level: {result:.2f}"
        )

    except Exception as error:
        st.error(f"Prediction error: {error}")


st.markdown("---")

st.caption(
    "Machine Learning Project | Mobile Usage Addiction Prediction"
)
